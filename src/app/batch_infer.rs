//! Headless batch cohort inference: recursive BIDS & plain-folder discovery, zero-decode
//! Preflight Readiness Matrix, streaming ONNX execution, companion `*_events.json`
//! provenance sidecars, and `batch_inference_qc.tsv` reporting.
//!
//! Pure off-UI-thread engine: no `egui` imports so every stage is unit-testable end-to-end.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::infer::manifest::ModelManifest;
use crate::infer::onnx::OnnxModel;
use crate::infer::runner::{resolve_graph_path, Pipeline, DEFAULT_BATCH};
use crate::infer::{ChannelRef, CompileOptions, Recording, SignalProvenance};
use crate::io::{Annotation, ChannelRefs, FiniteSource, SignalSource};
use crate::profile::{DatasetProfile, DryChannelMeta, ReferenceKind, ScaleMode};
use crate::signal::ChannelKind;

use super::infer_view::{write_atomic_text, DocPredictions};

/// Supported cohort recording extensions (case-insensitive).
const COHORT_EXTS: &[&str] = &["edf", "bdf", "vhdr", "xdf"];
/// BIDS non-raw top-level directories skipped during discovery.
const BIDS_SKIP_DIRS: &[&str] = &["derivatives", "sourcedata", "code", "stimuli"];
/// Maximum recursion depth for plain-folder and XDF discovery.
const MAX_SCAN_DEPTH: usize = 6;

/// One discovered recording inside a BIDS dataset or plain folder.
#[derive(Clone, Debug)]
pub(crate) struct CohortEntry {
    pub path:     PathBuf,
    pub rel_path: PathBuf,
    pub ext:      String,
    pub bids_rec: Option<crate::io::bids::Recording>,
}

/// Result of scanning a folder or BIDS dataset root for scorable recordings.
#[derive(Clone, Debug)]
pub(crate) struct CohortScan {
    pub root:    PathBuf,
    pub is_bids: bool,
    pub entries: Vec<CohortEntry>,
}

/// Where batch inference writes per-file `_events.tsv`, `_events.json`, and `batch_inference_qc.tsv`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum BatchOutputLayout {
    /// `<root>/derivatives/<pipeline>/<rel_parent>/<prefix>_events.{tsv,json}` (default for BIDS).
    BidsDerivatives { pipeline: String },
    /// `<dir>/<rel_parent>/<prefix>_events.{tsv,json}` (default for plain folders; non-destructive).
    OutputDir { dir: PathBuf },
    /// `<src_dir>/<prefix>_events.{tsv,json}` beside each source recording (merges existing events).
    BesideSource,
}

/// Which `DatasetProfile` to apply during cohort preflight and scoring.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) enum ProfileChoice {
    /// Auto-discover folder-local `phasic-profile.json` per recording directory.
    #[default]
    AutoFolder,
    /// Do not apply any dataset profile.
    None,
    /// Apply one explicit profile to every file in the cohort.
    Explicit(DatasetProfile),
}

/// Zero-decode contract readiness classification for one recording.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PreflightStatus {
    Ready,
    Adapted,
    Blocked,
}

/// One row of the zero-decode Preflight Readiness Matrix.
#[derive(Clone, Debug)]
pub(crate) struct PreflightRow {
    pub index:           usize,
    pub entry:           CohortEntry,
    pub status:          PreflightStatus,
    pub n_channels:      usize,
    pub sfreq:           Option<f32>,
    pub duration_s:      Option<f64>,
    pub windows:         Option<usize>,
    pub profile_name:    Option<String>,
    pub xdf_stream_id:   Option<crate::io::xdf::header::StreamId>,
    pub xdf_stream_name: Option<String>,
    pub adaptations:     Vec<String>,
    pub reason:          Option<String>,
    pub output_tsv:      PathBuf,
    pub output_json:     PathBuf,
    pub output_exists:   bool,
}

/// Outcome of scoring (or skipping) one cohort file during a batch run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FileRunStatus {
    Scored,
    SkippedBlocked,
    SkippedExisting,
    Failed,
    Cancelled,
}

impl FileRunStatus {
    pub fn as_tsv(self) -> &'static str {
        match self {
            Self::Scored          => "scored",
            Self::SkippedBlocked  => "skipped_blocked",
            Self::SkippedExisting => "skipped_existing",
            Self::Failed          => "failed",
            Self::Cancelled       => "cancelled",
        }
    }
}

/// Per-file summary written to `batch_inference_qc.tsv` and shown in the UI table.
#[derive(Clone, Debug)]
pub(crate) struct FileRunRecord {
    pub index:             usize,
    pub rel_path:          String,
    pub status:            FileRunStatus,
    pub error:             Option<String>,
    pub windows:           usize,
    pub events_written:    usize,
    pub profile_name:      Option<String>,
    pub adaptations:       Vec<String>,
    pub bad_overlap_pct:   Option<f32>,
    pub mean_confidence:   Option<f32>,
    pub mean_entropy_norm: Option<f32>,
    pub only_class:        Option<String>,
    pub trust_warnings:     Vec<String>,
    pub elapsed_s:          f64,
    pub execution_provider: Option<String>,
    pub events_tsv:         Option<String>,
    pub events_json:        Option<String>,
}

/// Live progress messages streamed from the batch worker to the UI.
#[derive(Clone, Debug)]
pub(crate) enum BatchInferMsg {
    FileStarted {
        pos:      usize,
        total:    usize,
        rel_path: String,
    },
    WindowProgress {
        done:  usize,
        total: usize,
    },
    FileDone(FileRunRecord),
    Finished {
        qc_path: PathBuf,
        records: Vec<FileRunRecord>,
        error:   Option<String>,
    },
}

/// Configuration for a batch cohort inference run.
#[derive(Clone, Debug)]
pub(crate) struct BatchInferOptions {
    pub manifest:       ModelManifest,
    pub manifest_path:  PathBuf,
    /// Optional explicit `.onnx` path for v1 manifests that declare no graph filename.
    pub graph_override: Option<PathBuf>,
    pub layout:         BatchOutputLayout,
    pub profile_choice: ProfileChoice,
    pub compile_opts:   CompileOptions,
    pub app_mains_hz:   f64,
    pub threshold:      f32,
    pub overwrite:      bool,
    pub batch_size:     usize,
    pub session_config: crate::infer::onnx::SessionConfig,
}

/// Scan `root` as either a BIDS dataset root (strictly when `root/dataset_description.json`
/// exists) or a plain folder (recursing up to depth 6 for `.edf`, `.bdf`, `.vhdr`, `.xdf`).
pub(crate) fn scan_cohort(root: &Path, exclude_dir: Option<&Path>) -> CohortScan {
    let is_bids = root.join("dataset_description.json").is_file();
    let exclude_canon = exclude_dir.and_then(|p| std::fs::canonicalize(p).ok().or_else(|| Some(p.to_path_buf())));
    let mut entries: Vec<CohortEntry> = Vec::new();

    if is_bids {
        if let Some(ds) = crate::io::bids::detect(root) {
            for rec in ds.recordings {
                if !rec.is_supported() {
                    continue;
                }
                let rel_path = rec.path.strip_prefix(root)
                    .map(Path::to_path_buf)
                    .unwrap_or_else(|_| rec.path.file_name().map(PathBuf::from).unwrap_or_default());
                let ext = rec.ext().to_ascii_lowercase();
                entries.push(CohortEntry {
                    path: rec.path.clone(),
                    rel_path,
                    ext,
                    bids_rec: Some(rec),
                });
            }
        }
        // Also pick up any `.xdf` files under a BIDS tree (outside derivatives/sourcedata/code/stimuli).
        let mut xdf_paths = Vec::new();
        walk_files(root, 0, true, exclude_canon.as_deref(), &["xdf"], &mut xdf_paths);
        for path in xdf_paths {
            let rel_path = path.strip_prefix(root)
                .map(Path::to_path_buf)
                .unwrap_or_else(|_| path.file_name().map(PathBuf::from).unwrap_or_default());
            entries.push(CohortEntry {
                path,
                rel_path,
                ext: "xdf".into(),
                bids_rec: None,
            });
        }
    } else {
        let mut found = Vec::new();
        walk_files(root, 0, false, exclude_canon.as_deref(), COHORT_EXTS, &mut found);
        for path in found {
            let ext = path.extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let rel_path = path.strip_prefix(root)
                .map(Path::to_path_buf)
                .unwrap_or_else(|_| path.file_name().map(PathBuf::from).unwrap_or_default());
            entries.push(CohortEntry { path, rel_path, ext, bids_rec: None });
        }
    }

    entries.sort_by(|a, b| {
        let ka = a.rel_path.to_string_lossy().to_ascii_lowercase();
        let kb = b.rel_path.to_string_lossy().to_ascii_lowercase();
        ka.cmp(&kb)
    });

    CohortScan {
        root: root.to_path_buf(),
        is_bids,
        entries,
    }
}

fn walk_files(
    dir:       &Path,
    depth:     usize,
    skip_bids: bool,
    exclude:   Option<&Path>,
    exts:      &[&str],
    out:       &mut Vec<PathBuf>,
) {
    if depth > MAX_SCAN_DEPTH {
        return;
    }
    if let Some(ex) = exclude {
        if dir == ex {
            return;
        }
        if let Ok(canon) = std::fs::canonicalize(dir) {
            if canon == ex {
                return;
            }
        }
    }
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for entry in rd.flatten() {
        let Ok(ft) = entry.file_type() else { continue };
        if ft.is_symlink() {
            continue;
        }
        let name = entry.file_name();
        let name_s = name.to_string_lossy();
        if name_s.starts_with('.') {
            continue;
        }
        let path = entry.path();
        if ft.is_dir() {
            if skip_bids && depth == 0 && BIDS_SKIP_DIRS.iter().any(|s| s.eq_ignore_ascii_case(&name_s)) {
                continue;
            }
            walk_files(&path, depth + 1, skip_bids, exclude, exts, out);
        } else if ft.is_file() {
            let ext = path.extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if exts.contains(&ext.as_str()) {
                out.push(path);
            }
        }
    }
}

/// Safe pipeline directory name for BIDS derivatives (`<root>/derivatives/<pipeline>/`).
pub(crate) fn sanitize_pipeline_name(raw: &str) -> String {
    let s = DatasetProfile::slug(raw);
    if s.is_empty() { "phasic-infer".into() } else { s }
}

/// Canonical `_events.tsv` filename for a recording path (strips `_eeg`/`_ieeg`/`_meg` suffix).
fn events_tsv_filename(path: &Path) -> String {
    crate::io::bids::sibling_events_path(path)
        .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
        .unwrap_or_else(|| {
            let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("recording");
            format!("{stem}_events.tsv")
        })
}

/// Resolve `(output_tsv, output_json)` for one cohort entry under `layout`.
pub(crate) fn resolve_output_paths(
    root:   &Path,
    layout: &BatchOutputLayout,
    entry:  &CohortEntry,
) -> (PathBuf, PathBuf) {
    let fname = events_tsv_filename(&entry.path);
    let tsv = match layout {
        BatchOutputLayout::BidsDerivatives { pipeline } => {
            let base = root.join("derivatives").join(sanitize_pipeline_name(pipeline));
            match entry.rel_path.parent() {
                Some(p) if !p.as_os_str().is_empty() => base.join(p).join(&fname),
                _ => base.join(&fname),
            }
        }
        BatchOutputLayout::OutputDir { dir } => {
            match entry.rel_path.parent() {
                Some(p) if !p.as_os_str().is_empty() => dir.join(p).join(&fname),
                _ => dir.join(&fname),
            }
        }
        BatchOutputLayout::BesideSource => {
            crate::io::bids::sibling_events_path(&entry.path)
                .unwrap_or_else(|| entry.path.with_file_name(&fname))
        }
    };
    let json = crate::io::bids::companion_events_json_path(&tsv);
    (tsv, json)
}

/// Path where the cohort `batch_inference_qc.tsv` summary table is written.
pub(crate) fn qc_report_path(root: &Path, layout: &BatchOutputLayout) -> PathBuf {
    match layout {
        BatchOutputLayout::BidsDerivatives { pipeline } => {
            root.join("derivatives")
                .join(sanitize_pipeline_name(pipeline))
                .join("batch_inference_qc.tsv")
        }
        BatchOutputLayout::OutputDir { dir } => dir.join("batch_inference_qc.tsv"),
        BatchOutputLayout::BesideSource      => root.join("batch_inference_qc.tsv"),
    }
}

/// Pick the primary signal stream from an XDF header scan: prefer `EEG` (breaking ties by
/// highest channel count), else the first signal stream.
fn pick_xdf_stream(
    streams: &[crate::io::xdf::header::StreamInfo],
) -> Option<&crate::io::xdf::header::StreamInfo> {
    let eeg = streams.iter()
        .filter(|s| s.is_signal() && s.stream_type.eq_ignore_ascii_case("EEG"))
        .max_by_key(|s| s.channel_count);
    eeg.or_else(|| streams.iter().find(|s| s.is_signal()))
}

/// Resolve the active `DatasetProfile` for `recording_path` using a per-directory cache
/// when `ProfileChoice::AutoFolder` is selected.
fn resolve_profile_for<'a>(
    recording_path: &Path,
    choice:         &'a ProfileChoice,
    folder_cache:   &'a mut HashMap<PathBuf, Option<DatasetProfile>>,
) -> Option<DatasetProfile> {
    match choice {
        ProfileChoice::None        => None,
        ProfileChoice::Explicit(p) => Some(p.clone()),
        ProfileChoice::AutoFolder  => {
            let dir = recording_path.parent()?.to_path_buf();
            if let Some(cached) = folder_cache.get(&dir) {
                return cached.clone();
            }
            let loaded = crate::paths::folder_profile_for(recording_path)
                .and_then(|p| DatasetProfile::load_file(&p).ok());
            folder_cache.insert(dir, loaded.clone());
            loaded
        }
    }
}

fn load_sidecars_for(entry: &CohortEntry) -> crate::io::bids::Sidecars {
    match &entry.bids_rec {
        Some(r) => r.load_sidecars(),
        None    => crate::io::bids::discover_sibling_sidecars(&entry.path).unwrap_or_default(),
    }
}

struct HeaderInfo {
    dry_channels:    Vec<DryChannelMeta>,
    electrodes:      Option<HashMap<String, crate::topo::Electrode>>,
    sfreq:           Option<f32>,
    n_samples:       Option<usize>,
    provenance:      SignalProvenance,
    xdf_stream_id:   Option<crate::io::xdf::header::StreamId>,
    xdf_stream_name: Option<String>,
    caveats:         Vec<String>,
}

/// Header-only metadata open (zero sample decoding).
fn inspect_header(entry: &CohortEntry, app_mains_hz: f64) -> Result<HeaderInfo, String> {
    let sc = load_sidecars_for(entry);
    let mut caveats = Vec::new();
    let (names, base_meta, sfreq, n_samples, xdf_stream_id, xdf_stream_name) = match entry.ext.as_str() {
        "edf" | "bdf" => {
            let r = crate::io::bdf::BdfReader::open(&entry.path).map_err(|e| e.to_string())?;
            let names = r.channel_names().to_vec();
            let base = r.channel_meta()
                .map(<[_]>::to_vec)
                .unwrap_or_else(|| names.iter().map(|n| crate::signal::ChannelMeta::eeg(n)).collect());
            (names, base, Some(r.sfreq()), Some(r.n_samples()), None, None)
        }
        "vhdr" => {
            let r = crate::io::brainvision::BrainVisionReader::open(&entry.path).map_err(|e| e.to_string())?;
            let names = r.channel_names().to_vec();
            let base = r.channel_meta()
                .map(<[_]>::to_vec)
                .unwrap_or_else(|| names.iter().map(|n| crate::signal::ChannelMeta::eeg(n)).collect());
            (names, base, Some(r.sfreq()), Some(r.n_samples()), None, None)
        }
        "xdf" => {
            let streams = crate::io::xdf::scan(&entry.path).map_err(|e| format!("{e:#}"))?;
            let st = pick_xdf_stream(&streams)
                .ok_or_else(|| "no numeric signal stream found in XDF file".to_string())?;
            let base = st.channel_meta();
            let names: Vec<String> = base.iter().map(|m| m.name.clone()).collect();
            let declared = st.declared_srate();
            let sf = if declared > 0.0 && declared.is_finite() {
                Some(declared as f32)
            } else {
                caveats.push("XDF rate undeclared in header — measured on read".into());
                None
            };
            caveats.push("XDF duration checked on read".into());
            (names, base, sf, None, Some(st.id), Some(st.name.clone()))
        }
        other => return Err(format!("unsupported format .{other}")),
    };

    let (resolved_meta, bids_bad) = if sc.channels.is_empty() {
        (base_meta, Vec::new())
    } else {
        crate::io::bids::resolve_channel_meta(&names, &base_meta, &sc.channels)
    };
    let electrodes = (!sc.electrodes.is_empty())
        .then(|| crate::topo::place_measured(&sc.electrodes));
    let ch_names: Vec<String> = resolved_meta.iter().map(|m| m.name.clone()).collect();
    let positions = crate::interp::positions_for(&ch_names, electrodes.as_ref());

    let dry_channels: Vec<DryChannelMeta> = resolved_meta.iter().enumerate().map(|(i, m)| {
        DryChannelMeta {
            name:          m.name.clone(),
            kind:          m.kind,
            unit:          m.unit.clone(),
            unit_declared: m.unit_declared,
            pos:           positions.get(i).copied().flatten(),
            scale:         1.0,
            source_idx:    Some(i),
        }
    }).collect();

    let mut prov = SignalProvenance::default();
    prov.merge_bids_filters(&sc.eeg.software_filters);
    if let Some(ref r_str) = sc.eeg.eeg_reference {
        prov.reference = crate::io::bids::infer_reference_kind(r_str);
    }
    prov.mains_hz = sc.eeg.power_line_frequency.or(Some(app_mains_hz));
    prov.bad_channels = bids_bad.iter()
        .filter_map(|&i| resolved_meta.get(i).map(|m| m.name.clone()))
        .collect();

    Ok(HeaderInfo {
        dry_channels,
        electrodes,
        sfreq,
        n_samples,
        provenance: prov,
        xdf_stream_id,
        xdf_stream_name,
        caveats,
    })
}

fn effective_reference(base: ReferenceKind, profile: Option<&DatasetProfile>) -> ReferenceKind {
    match profile.map(|p| p.reference) {
        Some(r) if r != ReferenceKind::Unknown => r,
        _ => base,
    }
}

/// Run zero-decode contract compilation across every file in `scan`.
pub(crate) fn preflight_cohort(
    scan:           &CohortScan,
    manifest:       &ModelManifest,
    layout:         &BatchOutputLayout,
    profile_choice: &ProfileChoice,
    compile_opts:   CompileOptions,
    app_mains_hz:   f64,
) -> Vec<PreflightRow> {
    let mut folder_cache: HashMap<PathBuf, Option<DatasetProfile>> = HashMap::new();
    let mut rows = Vec::with_capacity(scan.entries.len());

    for (index, entry) in scan.entries.iter().enumerate() {
        let (output_tsv, output_json) = resolve_output_paths(&scan.root, layout, entry);
        let output_exists = output_tsv.is_file();
        if manifest.is_embedding() {
            rows.push(PreflightRow {
                index,
                entry: entry.clone(),
                status: PreflightStatus::Blocked,
                n_channels: 0,
                sfreq: None,
                duration_s: None,
                windows: None,
                profile_name: None,
                xdf_stream_id: None,
                xdf_stream_name: None,
                adaptations: Vec::new(),
                reason: Some("Embedding model: extract embeddings or train a few-shot probe in the Infer pane".into()),
                output_tsv,
                output_json,
                output_exists,
            });
            continue;
        }
        let profile = resolve_profile_for(&entry.path, profile_choice, &mut folder_cache);
        let profile_name = profile.as_ref().filter(|p| p.is_active()).map(|p| p.name.clone());

        let hdr = match inspect_header(entry, app_mains_hz) {
            Ok(h) => h,
            Err(err) => {
                rows.push(PreflightRow {
                    index,
                    entry: entry.clone(),
                    status: PreflightStatus::Blocked,
                    n_channels: 0,
                    sfreq: None,
                    duration_s: None,
                    windows: None,
                    profile_name,
                    xdf_stream_id: None,
                    xdf_stream_name: None,
                    adaptations: Vec::new(),
                    reason: Some(err),
                    output_tsv,
                    output_json,
                    output_exists,
                });
                continue;
            }
        };

        let eff_channels = match profile.as_ref() {
            Some(p) if p.channels.is_active() =>
                crate::profile::apply_dry(&hdr.dry_channels, &p.channels, hdr.electrodes.as_ref()),
            _ => hdr.dry_channels.clone(),
        };
        let mut prov = hdr.provenance;
        prov.reference = effective_reference(prov.reference, profile.as_ref());
        if let Some(p_hz) = profile.as_ref().and_then(|p| p.mains_hz) {
            prov.mains_hz = Some(p_hz as f64);
        }

        let refs: Vec<ChannelRef<'_>> = eff_channels.iter().map(|c| ChannelRef {
            name:          c.name.as_str(),
            kind:          c.kind,
            unit:          c.unit.as_str(),
            unit_declared: c.unit_declared,
            pos:           c.pos,
            samples:       &[],
        }).collect();

        // For XDF files whose header omits rate or sample count, use placeholder values
        // solely to validate channel contracts without decoding.
        let eff_sf = hdr.sfreq.unwrap_or(manifest.input.sfreq_hz);
        let eff_n = hdr.n_samples.unwrap_or_else(|| {
            (manifest.input.window_s * eff_sf as f64).ceil().max(1.0) as usize
        });
        let rec = Recording::dry(&refs, eff_sf, eff_n, prov);

        let duration_s = match (hdr.sfreq, hdr.n_samples) {
            (Some(sf), Some(n)) if sf > 0.0 => Some(n as f64 / sf as f64),
            _ => None,
        };

        match manifest.compile_with(&rec, compile_opts) {
            Ok(plan) => {
                let mut adaptations = Vec::new();
                if let Some(ref pname) = profile_name {
                    adaptations.push(format!("profile \"{pname}\""));
                }
                adaptations.extend(plan.adaptations.iter().map(|a| a.to_string()));
                adaptations.extend(hdr.caveats);
                let status = if adaptations.is_empty() {
                    PreflightStatus::Ready
                } else {
                    PreflightStatus::Adapted
                };
                let windows = hdr.n_samples.map(|n| plan.n_windows(n));
                rows.push(PreflightRow {
                    index,
                    entry: entry.clone(),
                    status,
                    n_channels: eff_channels.len(),
                    sfreq: hdr.sfreq,
                    duration_s,
                    windows,
                    profile_name,
                    xdf_stream_id: hdr.xdf_stream_id,
                    xdf_stream_name: hdr.xdf_stream_name,
                    adaptations,
                    reason: None,
                    output_tsv,
                    output_json,
                    output_exists,
                });
            }
            Err(e) => {
                rows.push(PreflightRow {
                    index,
                    entry: entry.clone(),
                    status: PreflightStatus::Blocked,
                    n_channels: eff_channels.len(),
                    sfreq: hdr.sfreq,
                    duration_s,
                    windows: None,
                    profile_name,
                    xdf_stream_id: hdr.xdf_stream_id,
                    xdf_stream_name: hdr.xdf_stream_name,
                    adaptations: Vec::new(),
                    reason: Some(e.to_string()),
                    output_tsv,
                    output_json,
                    output_exists,
                });
            }
        }
    }

    rows
}

fn ensure_bids_derivative_description(root: &Path, pipeline: &str) -> Result<(), String> {
    let dir = root.join("derivatives").join(sanitize_pipeline_name(pipeline));
    std::fs::create_dir_all(&dir).map_err(|e| format!("could not create {}: {e}", dir.display()))?;
    let desc_path = dir.join("dataset_description.json");
    if desc_path.is_file() {
        return Ok(());
    }
    let body = serde_json::json!({
        "Name": format!("Phasic inference derivatives ({pipeline})"),
        "BIDSVersion": "1.9.0",
        "DatasetType": "derivative",
        "GeneratedBy": [{
            "Name": "Phasic",
            "Version": env!("CARGO_PKG_VERSION"),
        }],
    });
    let mut s = serde_json::to_string_pretty(&body).unwrap_or_else(|_| "{}".into());
    s.push('\n');
    write_atomic_text(&desc_path, &s)
        .map_err(|e| format!("could not write {}: {e}", desc_path.display()))
}

/// Format the cohort `batch_inference_qc.tsv` report.
pub(crate) fn format_batch_qc_tsv(records: &[FileRunRecord]) -> String {
    use std::fmt::Write as _;
    let mut out = String::from(
        "file\tstatus\twindows\tevents_written\tprofile\tadaptations\tbad_overlap_pct\t\
         mean_confidence\tmean_entropy_norm\tonly_class\ttrust_warnings\telapsed_s\t\
         execution_provider\tevents_tsv\tevents_json\terror\n"
    );
    let clean = |s: &str| -> String {
        let t: String = s.chars().map(|c| match c { '\t' | '\r' | '\n' => ' ', _ => c }).collect();
        let trimmed = t.trim();
        if trimmed.is_empty() { "n/a".into() } else { trimmed.to_string() }
    };
    for r in records {
        let prof = r.profile_name.as_deref().map(clean).unwrap_or_else(|| "n/a".into());
        let adapt = if r.adaptations.is_empty() {
            "n/a".into()
        } else {
            clean(&r.adaptations.join("; "))
        };
        let bad = r.bad_overlap_pct.map_or_else(|| "n/a".into(), |v| format!("{v:.2}"));
        let conf = r.mean_confidence.map_or_else(|| "n/a".into(), |v| format!("{v:.4}"));
        let ent = r.mean_entropy_norm.map_or_else(|| "n/a".into(), |v| format!("{v:.4}"));
        let only = r.only_class.as_deref().map(clean).unwrap_or_else(|| "n/a".into());
        let warns = if r.trust_warnings.is_empty() {
            "n/a".into()
        } else {
            clean(&r.trust_warnings.join("; "))
        };
        let ep = r.execution_provider.as_deref().map(clean).unwrap_or_else(|| "n/a".into());
        let tsv = r.events_tsv.as_deref().map(clean).unwrap_or_else(|| "n/a".into());
        let json = r.events_json.as_deref().map(clean).unwrap_or_else(|| "n/a".into());
        let err = r.error.as_deref().map(clean).unwrap_or_else(|| "n/a".into());
        let _ = writeln!(
            out,
            "{}\t{}\t{}\t{}\t{prof}\t{adapt}\t{bad}\t{conf}\t{ent}\t{only}\t{warns}\t{:.3}\t{ep}\t{tsv}\t{json}\t{err}",
            clean(&r.rel_path),
            r.status.as_tsv(),
            r.windows,
            r.events_written,
            r.elapsed_s,
        );
    }
    out
}

/// Run batch cohort inference using the manifest's on-disk ONNX graphs.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_batch_infer(
    root:          &Path,
    rows:          &[PreflightRow],
    selected:      &[usize],
    prior_records: &[FileRunRecord],
    opts:          &BatchInferOptions,
    cancel:        &AtomicBool,
    tx:            Option<&Sender<BatchInferMsg>>,
) -> (PathBuf, Vec<FileRunRecord>, Option<String>) {
    let manifest_dir = opts.manifest_path.parent().unwrap_or(Path::new(".")).to_path_buf();
    let graph_override = opts.graph_override.clone();
    let session_cfg = opts.session_config;
    run_batch_infer_with_loader(
        root,
        rows,
        selected,
        prior_records,
        opts,
        cancel,
        tx,
        |file| match (file.is_empty(), graph_override.as_ref()) {
            (true, Some(p)) => OnnxModel::from_path_with(p, session_cfg),
            (true, None)    => anyhow::bail!("manifest declares no graph file and no .onnx was provided"),
            _ => {
                let p = resolve_graph_path(&manifest_dir, file)?;
                OnnxModel::from_path_with(&p, session_cfg)
            }
        },
    )
}

/// Core batch runner with an injectable ONNX graph opener (used directly by unit tests
/// with in-memory ONNX graphs).
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_batch_infer_with_loader(
    root:          &Path,
    rows:          &[PreflightRow],
    selected:      &[usize],
    prior_records: &[FileRunRecord],
    opts:          &BatchInferOptions,
    cancel:        &AtomicBool,
    tx:            Option<&Sender<BatchInferMsg>>,
    mut open_graph: impl FnMut(&str) -> anyhow::Result<OnnxModel>,
) -> (PathBuf, Vec<FileRunRecord>, Option<String>) {
    let qc_path = qc_report_path(root, &opts.layout);
    let mut merged: BTreeMap<usize, FileRunRecord> = prior_records.iter()
        .map(|r| (r.index, r.clone()))
        .collect();

    if let BatchOutputLayout::BidsDerivatives { ref pipeline } = opts.layout {
        if let Err(e) = ensure_bids_derivative_description(root, pipeline) {
            let records: Vec<FileRunRecord> = merged.into_values().collect();
            if let Some(s) = tx {
                let _ = s.send(BatchInferMsg::Finished {
                    qc_path: qc_path.clone(),
                    records: records.clone(),
                    error:   Some(e.clone()),
                });
            }
            return (qc_path, records, Some(e));
        }
    }

    // Check if any selected row actually needs ONNX scoring before loading sessions.
    let needs_pipeline = !opts.manifest.is_python()
        && selected.iter().any(|&idx| {
            rows.get(idx).is_some_and(|r| {
                r.status != PreflightStatus::Blocked && (opts.overwrite || !r.output_tsv.is_file())
            })
        });

    let mut pipeline = if needs_pipeline {
        match Pipeline::load_with(&opts.manifest, &mut open_graph) {
            Ok(p) => Some(p),
            Err(e) => {
                let err = format!("failed to load model pipeline: {e:#}");
                let records: Vec<FileRunRecord> = merged.into_values().collect();
                if let Some(s) = tx {
                    let _ = s.send(BatchInferMsg::Finished {
                        qc_path: qc_path.clone(),
                        records: records.clone(),
                        error:   Some(err.clone()),
                    });
                }
                return (qc_path, records, Some(err));
            }
        }
    } else {
        None
    };

    let mut folder_cache: HashMap<PathBuf, Option<DatasetProfile>> = HashMap::new();
    let mut py_session: Option<crate::infer::python_runner::PythonBatchSession> = None;
    let total = selected.len();

    for (pos, &idx) in selected.iter().enumerate() {
        let Some(row) = rows.get(idx) else { continue };
        let rel_s = row.entry.rel_path.to_string_lossy().into_owned();

        if cancel.load(Ordering::Relaxed) {
            let rec = FileRunRecord {
                index: idx,
                rel_path: rel_s,
                status: FileRunStatus::Cancelled,
                error: Some("cancelled".into()),
                windows: 0,
                events_written: 0,
                profile_name: row.profile_name.clone(),
                adaptations: Vec::new(),
                bad_overlap_pct: None,
                mean_confidence: None,
                mean_entropy_norm: None,
                only_class: None,
                trust_warnings: Vec::new(),
                elapsed_s: 0.0,
                execution_provider: None,
                events_tsv: None,
                events_json: None,
            };
            if let Some(s) = tx { let _ = s.send(BatchInferMsg::FileDone(rec.clone())); }
            merged.insert(idx, rec);
            break;
        }

        if let Some(s) = tx {
            let _ = s.send(BatchInferMsg::FileStarted {
                pos,
                total,
                rel_path: rel_s.clone(),
            });
        }

        if row.status == PreflightStatus::Blocked {
            let rec = FileRunRecord {
                index: idx,
                rel_path: rel_s,
                status: FileRunStatus::SkippedBlocked,
                error: row.reason.clone(),
                windows: 0,
                events_written: 0,
                profile_name: row.profile_name.clone(),
                adaptations: Vec::new(),
                bad_overlap_pct: None,
                mean_confidence: None,
                mean_entropy_norm: None,
                only_class: None,
                trust_warnings: Vec::new(),
                elapsed_s: 0.0,
                execution_provider: None,
                events_tsv: None,
                events_json: None,
            };
            if let Some(s) = tx { let _ = s.send(BatchInferMsg::FileDone(rec.clone())); }
            merged.insert(idx, rec);
            continue;
        }

        if !opts.overwrite && row.output_tsv.is_file() {
            let rec = FileRunRecord {
                index: idx,
                rel_path: rel_s,
                status: FileRunStatus::SkippedExisting,
                error: None,
                windows: 0,
                events_written: 0,
                profile_name: row.profile_name.clone(),
                adaptations: Vec::new(),
                bad_overlap_pct: None,
                mean_confidence: None,
                mean_entropy_norm: None,
                only_class: None,
                trust_warnings: Vec::new(),
                elapsed_s: 0.0,
                execution_provider: None,
                events_tsv: Some(row.output_tsv.to_string_lossy().into_owned()),
                events_json: row.output_json.is_file()
                    .then(|| row.output_json.to_string_lossy().into_owned()),
            };
            if let Some(s) = tx { let _ = s.send(BatchInferMsg::FileDone(rec.clone())); }
            merged.insert(idx, rec);
            continue;
        }

        let profile = resolve_profile_for(&row.entry.path, &opts.profile_choice, &mut folder_cache);
        let rec = score_single_row(row, profile.as_ref(), opts, pipeline.as_mut(), &mut py_session, cancel, tx);
        let was_cancelled = rec.status == FileRunStatus::Cancelled;
        if let Some(s) = tx { let _ = s.send(BatchInferMsg::FileDone(rec.clone())); }
        merged.insert(idx, rec);
        if was_cancelled {
            break;
        }
    }

    let records: Vec<FileRunRecord> = merged.into_values().collect();
    let qc_err = write_qc_report(&qc_path, &records).err();
    if let Some(s) = tx {
        let _ = s.send(BatchInferMsg::Finished {
            qc_path: qc_path.clone(),
            records: records.clone(),
            error:   qc_err.clone(),
        });
    }
    (qc_path, records, qc_err)
}

fn write_qc_report(path: &Path, records: &[FileRunRecord]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("could not create {}: {e}", parent.display()))?;
    }
    let tsv = format_batch_qc_tsv(records);
    write_atomic_text(path, &tsv)
        .map_err(|e| format!("could not write {}: {e}", path.display()))
}

#[allow(clippy::too_many_arguments)]
fn score_single_row(
    row:        &PreflightRow,
    profile:    Option<&DatasetProfile>,
    opts:       &BatchInferOptions,
    pipeline:   Option<&mut Pipeline>,
    py_session: &mut Option<crate::infer::python_runner::PythonBatchSession>,
    cancel:     &AtomicBool,
    tx:         Option<&Sender<BatchInferMsg>>,
) -> FileRunRecord {
    let started = Instant::now();
    let rel_s = row.entry.rel_path.to_string_lossy().into_owned();
    let profile_name = profile.filter(|p| p.is_active()).map(|p| p.name.clone());

    match score_single_inner(row, profile, opts, pipeline, py_session, cancel, tx, started) {
        Ok(Some(rec)) => rec,
        Ok(None) => FileRunRecord {
            index: row.index,
            rel_path: rel_s,
            status: FileRunStatus::Cancelled,
            error: Some("cancelled".into()),
            windows: 0,
            events_written: 0,
            profile_name,
            adaptations: Vec::new(),
            bad_overlap_pct: None,
            mean_confidence: None,
            mean_entropy_norm: None,
            only_class: None,
            trust_warnings: Vec::new(),
            elapsed_s: started.elapsed().as_secs_f64(),
            execution_provider: None,
            events_tsv: None,
            events_json: None,
        },
        Err(e) => FileRunRecord {
            index: row.index,
            rel_path: rel_s,
            status: FileRunStatus::Failed,
            error: Some(e),
            windows: 0,
            events_written: 0,
            profile_name,
            adaptations: Vec::new(),
            bad_overlap_pct: None,
            mean_confidence: None,
            mean_entropy_norm: None,
            only_class: None,
            trust_warnings: Vec::new(),
            elapsed_s: started.elapsed().as_secs_f64(),
            execution_provider: None,
            events_tsv: None,
            events_json: None,
        },
    }
}

#[allow(clippy::too_many_arguments)]
fn score_single_inner(
    row:        &PreflightRow,
    profile:    Option<&DatasetProfile>,
    opts:       &BatchInferOptions,
    pipeline:   Option<&mut Pipeline>,
    py_session: &mut Option<crate::infer::python_runner::PythonBatchSession>,
    cancel:     &AtomicBool,
    tx:         Option<&Sender<BatchInferMsg>>,
    started:    Instant,
) -> Result<Option<FileRunRecord>, String> {
    let sc = load_sidecars_for(&row.entry);
    let (source, xdf_markers): (Arc<dyn FiniteSource>, Option<Vec<Annotation>>) =
        match row.entry.ext.as_str() {
            "edf" | "bdf" => (
                Arc::new(crate::io::bdf::BdfReader::open(&row.entry.path).map_err(|e| e.to_string())?),
                None,
            ),
            "vhdr" => (
                Arc::new(crate::io::brainvision::BrainVisionReader::open(&row.entry.path).map_err(|e| e.to_string())?),
                None,
            ),
            "xdf" => {
                let sid = match row.xdf_stream_id {
                    Some(id) => id,
                    None => {
                        let streams = crate::io::xdf::scan(&row.entry.path).map_err(|e| format!("{e:#}"))?;
                        pick_xdf_stream(&streams)
                            .ok_or_else(|| "no numeric signal stream found in XDF file".to_string())?
                            .id
                    }
                };
                let f = crate::io::xdf::read(&row.entry.path, &[sid]).map_err(|e| format!("{e:#}"))?;
                let stream = f.streams.into_iter().find(|s| s.id() == sid)
                    .ok_or_else(|| format!("stream {sid} not found in XDF file"))?;
                let origin = SignalSource::time_origin_s(&stream);
                let markers: Vec<Annotation> = f.markers.into_iter()
                    .map(|mut a| { a.onset_s -= origin; a })
                    .collect();
                (Arc::new(stream), Some(markers))
            }
            other => return Err(format!("unsupported format .{other}")),
        };

    if cancel.load(Ordering::Relaxed) {
        return Ok(None);
    }

    let existing_anns: Vec<Annotation> = if let Some(ev) = sc.events.clone() {
        ev
    } else if let Some(m) = xdf_markers {
        m
    } else {
        source.annotations()
    };

    let src_names = source.channel_names().to_vec();
    let base_meta = source.channel_meta()
        .map(<[_]>::to_vec)
        .unwrap_or_else(|| src_names.iter().map(|n| crate::signal::ChannelMeta::eeg(n)).collect());
    let (resolved_meta, bids_bad) = if sc.channels.is_empty() {
        (base_meta, Vec::new())
    } else {
        crate::io::bids::resolve_channel_meta(&src_names, &base_meta, &sc.channels)
    };
    let kind_overrides: Vec<ChannelKind> = resolved_meta.iter().map(|m| m.kind).collect();
    let electrodes = (!sc.electrodes.is_empty())
        .then(|| crate::topo::place_measured(&sc.electrodes));

    let source_scales: Option<Vec<f64>> = profile
        .filter(|p| !p.channels.scale.is_empty())
        .map(|p| {
            resolved_meta.iter()
                .map(|m| crate::profile::scale_factor_for(&m.name, &p.channels))
                .collect()
        });

    let mut data = crate::io::bake::bake_with_options(
        &*source,
        &crate::io::bake::BakeOptions {
            asr_channels:    None,
            interp:          None,
            montage:         None,
            is_csd:          false,
            detrend:         crate::dsp::DetrendMode::Off,
            detrend_scope:   crate::dsp::FilterScope::All,
            filters:         &[],
            filter_scope:    crate::dsp::FilterScope::All,
            resample_hz:     None,
            normalize:       crate::dsp::Normalize::Off,
            normalize_scope: crate::dsp::FilterScope::All,
            normalize_clamp: None,
            proj:            None,
            kind_overrides:  Some(&kind_overrides),
            channel_scales:  source_scales.as_deref(),
        },
    ).map_err(|e| format!("bake failed: {e}"))?;

    // Apply BIDS `channels.tsv` names & units onto baked channels so downstream matching
    // agrees 100% with zero-decode preflight.
    for (ch, meta) in data.channels.iter_mut().zip(&resolved_meta) {
        ch.name = meta.name.clone();
        ch.kind = meta.kind;
        if meta.unit_declared {
            ch.unit = meta.unit.clone();
        }
    }

    if cancel.load(Ordering::Relaxed) {
        return Ok(None);
    }

    let mut profile_notes = Vec::new();
    let profile_name = profile.filter(|p| p.is_active()).map(|p| p.name.clone());
    if let Some(p) = profile {
        if p.is_active() {
            profile_notes.push(format!("profile \"{}\"", p.name));
        }
        if p.channels.is_active() {
            let warns = crate::profile::apply_export_data(&mut data, &p.channels, ScaleMode::Skip);
            profile_notes.extend(warns);
        }
    }

    let mut prov = SignalProvenance::default();
    prov.merge_bids_filters(&sc.eeg.software_filters);
    if let Some(ref r_str) = sc.eeg.eeg_reference {
        prov.reference = crate::io::bids::infer_reference_kind(r_str);
    }
    prov.reference = effective_reference(prov.reference, profile);
    prov.mains_hz = profile.and_then(|p| p.mains_hz.map(f64::from))
        .or(sc.eeg.power_line_frequency)
        .or(Some(opts.app_mains_hz));
    prov.bad_channels = bids_bad.iter()
        .filter_map(|&i| resolved_meta.get(i).map(|m| m.name.clone()))
        .collect();
    let prov_snapshot = prov.clone();

    let (prep, adaptations) = {
        let ch_names: Vec<String> = data.channels.iter().map(|c| c.name.clone()).collect();
        let positions = crate::interp::positions_for(&ch_names, electrodes.as_ref());
        let refs = data.channel_refs_with_positions(&positions);
        let rec = Recording::new(&refs, data.sfreq, prov);
        let compiled = opts.manifest.compile_with(&rec, opts.compile_opts)
            .map_err(|e| e.to_string())?;
        let mut ad = profile_notes;
        ad.extend(compiled.adaptations.iter().map(|a| a.to_string()));
        let mut prep = compiled.prepare(&rec);
        if matches!(opts.manifest.input.segmentation, crate::infer::Segmentation::Triggered { .. }) {
            let n_ep = prep.apply_triggered_events(&existing_anns, &opts.manifest.input.segmentation);
            if n_ep == 0 {
                return Err("no matching event annotations fit within the recording".into());
            }
        }
        (prep, ad)
    };
    // Drop raw decoded buffers before streaming ONNX batches.
    drop(data);
    drop(source);

    if cancel.load(Ordering::Relaxed) {
        return Ok(None);
    }

    let batch = opts.batch_size.max(1);
    let mut tick = |done, total| {
        if let Some(s) = tx {
            let _ = s.send(BatchInferMsg::WindowProgress { done, total });
        }
        if cancel.load(Ordering::Relaxed) {
            std::ops::ControlFlow::Break(())
        } else {
            std::ops::ControlFlow::Continue(())
        }
    };
    let (scored, active_ep_label) = if opts.manifest.is_python() {
        let model_dir = opts.manifest_path.parent().unwrap_or(Path::new("."));
        let py_cancel = Arc::new(AtomicBool::new(cancel.load(Ordering::Relaxed)));
        let done = AtomicBool::new(false);
        let rel_str = row.entry.rel_path.to_string_lossy();
        let res = std::thread::scope(|s| {
            let py_c = Arc::clone(&py_cancel);
            let done_ref = &done;
            s.spawn(move || {
                while !done_ref.load(Ordering::Relaxed) {
                    if cancel.load(Ordering::Relaxed) {
                        py_c.store(true, Ordering::Relaxed);
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(50));
                }
            });
            let out = if opts.manifest.is_persistent_python() {
                if py_session.as_ref().is_none_or(|w| !w.is_alive()) {
                    *py_session = Some(
                        crate::infer::python_runner::PythonBatchSession::start(
                            &opts.manifest,
                            model_dir,
                            None,
                        )?
                    );
                }
                let sess = py_session.as_mut().expect("warm Python session started");
                let r = sess.score(&opts.manifest, model_dir, &prep, Some(&rel_str), &py_cancel, &mut tick);
                if r.is_err() || !sess.is_alive() {
                    *py_session = None;
                }
                r
            } else {
                crate::infer::python_runner::run_python_model(
                    &opts.manifest,
                    model_dir,
                    &prep,
                    Some(&rel_str),
                    None,
                    None,
                    &py_cancel,
                    &mut tick,
                )
            };
            done.store(true, Ordering::Relaxed);
            out
        });
        let out = res.map_err(|e| format!("{e:#}"))?;
        (out, Some("Python".to_string()))
    } else {
        let pipe = pipeline.ok_or_else(|| "ONNX pipeline not loaded".to_string())?;
        let ep_lbl = Some(pipe.execution_provider_label());
        let out = pipe.run_streaming(&prep, batch, &mut tick)
            .map_err(|e| format!("{e:#}"))?;
        (out, ep_lbl)
    };
    let Some(preds) = scored else {
        return Ok(None);
    };

    let presentation = opts.manifest.presentation(Some(&preds));
    let elapsed = started.elapsed();
    let mut dp = DocPredictions::new(
        opts.manifest.name.clone(),
        opts.manifest_path.clone(),
        presentation,
        0,
        preds,
        adaptations.clone(),
        elapsed,
        prep.n,
        None,
        prov_snapshot,
        profile_name.clone(),
    );
    dp.execution_provider = active_ep_label.clone();
    dp.threshold = opts.threshold.clamp(0.0, 1.0);
    let scored_bouts = dp.annotation_bouts_scored();
    let model_name = dp.model.as_str();

    let rows_to_write: Vec<(Annotation, Option<f32>, Option<&str>)> = match opts.layout {
        BatchOutputLayout::BesideSource => {
            // Merge existing recording annotations with new model bouts without duplicating.
            let mut merged_anns = existing_anns.clone();
            for (b, _) in &scored_bouts {
                if !merged_anns.iter().any(|e| {
                    (e.onset_s - b.onset_s).abs() < 1e-3
                        && (e.duration_s - b.duration_s).abs() < 1e-3
                        && e.text == b.text
                }) {
                    merged_anns.push(b.clone());
                }
            }
            merged_anns.sort_by(|a, b| a.onset_s.total_cmp(&b.onset_s));
            merged_anns.into_iter().map(|a| {
                let matched = scored_bouts.iter().find(|(b, _)| {
                    (b.onset_s - a.onset_s).abs() < 1e-3
                        && (b.duration_s - a.duration_s).abs() < 1e-3
                        && b.text == a.text
                });
                match matched {
                    Some((_, conf)) => (a, Some(*conf), Some(model_name)),
                    None            => (a, None, None),
                }
            }).collect()
        }
        BatchOutputLayout::BidsDerivatives { .. } | BatchOutputLayout::OutputDir { .. } => {
            scored_bouts.iter()
                .map(|(a, conf)| (a.clone(), Some(*conf), Some(model_name)))
                .collect()
        }
    };

    if let Some(parent) = row.output_tsv.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("could not create {}: {e}", parent.display()))?;
    }
    let tsv = crate::io::bids::format_events_tsv_with_provenance(&rows_to_write);
    write_atomic_text(&row.output_tsv, &tsv)
        .map_err(|e| format!("could not write {}: {e}", row.output_tsv.display()))?;

    let rel_s = row.entry.rel_path.to_string_lossy().into_owned();
    let prov_payload = dp.events_provenance(Some(&rel_s), &existing_anns);
    let trust = prov_payload.trust.clone();
    let json = prov_payload.to_events_json();
    write_atomic_text(&row.output_json, &json)
        .map_err(|e| format!("could not write {}: {e}", row.output_json.display()))?;

    Ok(Some(FileRunRecord {
        index:             row.index,
        rel_path:          rel_s,
        status:            FileRunStatus::Scored,
        error:             None,
        windows:           prep.n,
        events_written:    rows_to_write.len(),
        profile_name,
        adaptations,
        bad_overlap_pct:   Some(trust.bad_overlap_frac * 100.0),
        mean_confidence:   Some(trust.mean_confidence),
        mean_entropy_norm: Some(trust.mean_entropy_norm),
        only_class:        trust.only_class,
        trust_warnings:     trust.warnings,
        elapsed_s:          elapsed.as_secs_f64(),
        execution_provider: active_ep_label,
        events_tsv:         Some(row.output_tsv.to_string_lossy().into_owned()),
        events_json:        Some(row.output_json.to_string_lossy().into_owned()),
    }))
}

/// Default batch size helper exposed for UI callers.
pub(crate) const fn default_batch_size() -> usize { DEFAULT_BATCH }

/// Default pipeline slug for a model manifest name (e.g. `"BIOT Seizure"` → `"phasic-biot-seizure"`).
pub(crate) fn default_pipeline_name(model_name: &str) -> String {
    format!("phasic-{}", DatasetProfile::slug(model_name))
}

/// Convenience helper for `Duration` formatting in UI tables.
#[allow(dead_code)]
pub(crate) fn format_duration_short(secs: f64) -> String {
    let d = Duration::from_secs_f64(secs.max(0.0));
    let s = d.as_secs();
    if s >= 3600 {
        format!("{}h {:02}m", s / 3600, (s % 3600) / 60)
    } else if s >= 60 {
        format!("{}m {:02}s", s / 60, s % 60)
    } else {
        format!("{secs:.1}s")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsp::{Normalize, ResampleMethod};
    use crate::infer::graphs::mean_classifier_bytes;
    use crate::infer::manifest::{
        ChannelSelect, GroupSpec, InputSpec, OnMissing, OutputKind, OutputSpec, MANIFEST_VERSION,
    };
    use crate::infer::onnx::skip_without_runtime;
    use crate::infer::{Dtype, ModelReference};
    use crate::io::{ExportChannel, ExportData};

    fn test_manifest() -> ModelManifest {
        ModelManifest {
            version: MANIFEST_VERSION,
            name:    "Cohort Test Net".into(),
            backend: Default::default(),
            input:   InputSpec {
                sfreq_hz:  100.0,
                window_s:  1.0,
                hop_s:     1.0,
                pad_last:  false,
                normalize: Normalize::Off,
                clamp:     None,
                resample:  ResampleMethod::Polyphase,
                patch:     None,
                dtype:     Dtype::F32,
                reference: ModelReference::Any,
                ..InputSpec::default()
            },
            groups: vec![GroupSpec {
                name:       "eeg".into(),
                count:      Some(2),
                select:     ChannelSelect::Names { names: vec!["C3".into(), "C4".into()] },
                on_missing: OnMissing::Error,
                input_name: String::new(),
                optional:   false,
            }],
            min_groups: None,
            stages:     Vec::new(),
            output:     OutputSpec {
                kind:         OutputKind::Logits,
                dim:          2,
                labels:       vec!["neg".into(), "pos".into()],
                output_name:  String::new(),
                span_s:       None,
                presentation: None,
            },
            license: None, source: None, verified: None,
        }
    }

    fn write_test_bdf(path: &Path, names: &[&str], sfreq: f32, secs: usize) {
        if let Some(p) = path.parent() {
            std::fs::create_dir_all(p).unwrap();
        }
        let spr = sfreq as usize;
        let n = spr * secs;
        let channels: Vec<ExportChannel> = names.iter().enumerate().map(|(ci, &nm)| {
            let samples: Vec<f32> = (0..n)
                .map(|i| ((i as f32 * 0.07 + ci as f32).sin()) * 25.0 + 5.0)
                .collect();
            ExportChannel {
                name: nm.to_string(),
                kind: ChannelKind::Eeg,
                unit: "uV".into(),
                samples,
                bdf: None,
            }
        }).collect();
        let data = ExportData {
            channels,
            sfreq,
            samples_per_record: spr,
            record_duration_s:  1.0,
            start:              None,
            n_samples:          n,
        };
        crate::io::writer::write(path, &data, &[]).expect("write test bdf");
    }

    fn unique_tmp(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("phasic_batch_infer_{}_{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn resolve_output_paths_supports_bids_output_dir_and_beside_source() {
        let root = PathBuf::from("/cohort");
        let entry = CohortEntry {
            path:     PathBuf::from("/cohort/sub-01/eeg/sub-01_task-rest_eeg.bdf"),
            rel_path: PathBuf::from("sub-01/eeg/sub-01_task-rest_eeg.bdf"),
            ext:      "bdf".into(),
            bids_rec: None,
        };

        let (tsv, json) = resolve_output_paths(
            &root,
            &BatchOutputLayout::BidsDerivatives { pipeline: "Phasic BIOT".into() },
            &entry,
        );
        assert_eq!(tsv, PathBuf::from("/cohort/derivatives/phasic-biot/sub-01/eeg/sub-01_task-rest_events.tsv"));
        assert_eq!(json, PathBuf::from("/cohort/derivatives/phasic-biot/sub-01/eeg/sub-01_task-rest_events.json"));

        let (tsv2, json2) = resolve_output_paths(
            &root,
            &BatchOutputLayout::OutputDir { dir: PathBuf::from("/out") },
            &entry,
        );
        assert_eq!(tsv2, PathBuf::from("/out/sub-01/eeg/sub-01_task-rest_events.tsv"));
        assert_eq!(json2, PathBuf::from("/out/sub-01/eeg/sub-01_task-rest_events.json"));

        let (tsv3, json3) = resolve_output_paths(&root, &BatchOutputLayout::BesideSource, &entry);
        assert_eq!(tsv3, PathBuf::from("/cohort/sub-01/eeg/sub-01_task-rest_events.tsv"));
        assert_eq!(json3, PathBuf::from("/cohort/sub-01/eeg/sub-01_task-rest_events.json"));
    }

    #[test]
    fn plain_folder_preflight_and_end_to_end_batch_scores_ready_and_adapted_and_skips_blocked() {
        let tmp = unique_tmp("plain_e2e");
        let raw_dir = tmp.join("raw");
        let out_dir = tmp.join("out");

        // 1. Ready: exact C3, C4 @ 100 Hz.
        write_test_bdf(&raw_dir.join("a_ready.bdf"), &["C3", "C4"], 100.0, 3);
        // 2. Adapted: C3, C4 @ 200 Hz (auto-resampled 200 -> 100 Hz).
        write_test_bdf(&raw_dir.join("nested/b_adapted.bdf"), &["C3", "C4"], 200.0, 3);
        // 3. Blocked: missing C4.
        write_test_bdf(&raw_dir.join("c_blocked.bdf"), &["C3", "O1"], 100.0, 3);
        // 4. Adapted via folder-local `phasic-profile.json` renaming CH1/CH2 -> C3/C4.
        write_test_bdf(&raw_dir.join("profiled/d_renamed.bdf"), &["CH1", "CH2"], 100.0, 3);
        let mut prof = DatasetProfile::empty("Folder Rename");
        crate::profile::set_rename(&mut prof.channels, "CH1", Some("C3"));
        crate::profile::set_rename(&mut prof.channels, "CH2", Some("C4"));
        prof.save_file(&raw_dir.join("profiled").join(crate::profile::FOLDER_PROFILE_NAME)).unwrap();

        let manifest = test_manifest();
        let layout = BatchOutputLayout::OutputDir { dir: out_dir.clone() };
        let scan = scan_cohort(&raw_dir, Some(&out_dir));
        assert!(!scan.is_bids);
        assert_eq!(scan.entries.len(), 4);

        let rows = preflight_cohort(
            &scan, &manifest, &layout, &ProfileChoice::AutoFolder, CompileOptions::default(), 50.0,
        );
        assert_eq!(rows.len(), 4);
        let row_of = |name: &str| {
            rows.iter()
                .find(|r| r.entry.rel_path.to_string_lossy().replace('\\', "/") == name)
                .unwrap_or_else(|| panic!("missing preflight row for {name}"))
        };
        assert_eq!(row_of("a_ready.bdf").status, PreflightStatus::Ready);
        assert_eq!(row_of("nested/b_adapted.bdf").status, PreflightStatus::Adapted);
        assert_eq!(row_of("c_blocked.bdf").status, PreflightStatus::Blocked);
        assert_eq!(row_of("profiled/d_renamed.bdf").status, PreflightStatus::Adapted);

        if skip_without_runtime("plain_folder_preflight_and_end_to_end_batch") {
            let _ = std::fs::remove_dir_all(&tmp);
            return;
        }

        let graph = mean_classifier_bytes(2, 100);
        let opts = BatchInferOptions {
            manifest: manifest.clone(),
            manifest_path: tmp.join("manifest.json"),
            graph_override: None,
            layout: layout.clone(),
            profile_choice: ProfileChoice::AutoFolder,
            compile_opts: CompileOptions::default(),
            app_mains_hz: 50.0,
            threshold: 0.5,
            overwrite: true,
            batch_size: 2,
            session_config: crate::infer::onnx::SessionConfig::default(),
        };
        let cancel = AtomicBool::new(false);
        let (qc_path, records, err) = run_batch_infer_with_loader(
            &raw_dir,
            &rows,
            &[0, 1, 2, 3],
            &[],
            &opts,
            &cancel,
            None,
            |_| OnnxModel::from_bytes(&graph),
        );
        assert!(err.is_none(), "unexpected error: {err:?}");
        assert_eq!(records.len(), 4);
        let rec_of = |name: &str| {
            records.iter()
                .find(|r| r.rel_path.replace('\\', "/") == name)
                .unwrap_or_else(|| panic!("missing run record for {name}"))
        };
        assert_eq!(rec_of("a_ready.bdf").status, FileRunStatus::Scored);
        assert_eq!(rec_of("nested/b_adapted.bdf").status, FileRunStatus::Scored);
        assert_eq!(rec_of("c_blocked.bdf").status, FileRunStatus::SkippedBlocked);
        assert_eq!(rec_of("profiled/d_renamed.bdf").status, FileRunStatus::Scored);
        assert_eq!(rec_of("profiled/d_renamed.bdf").profile_name.as_deref(), Some("Folder Rename"));

        // Raw folder untouched (non-destructive output directory).
        assert!(!raw_dir.join("a_ready_events.tsv").exists());
        assert!(out_dir.join("a_ready_events.tsv").is_file());
        assert!(out_dir.join("a_ready_events.json").is_file());
        assert!(out_dir.join("nested/b_adapted_events.tsv").is_file());
        assert!(out_dir.join("nested/b_adapted_events.json").is_file());
        assert!(out_dir.join("profiled/d_renamed_events.tsv").is_file());
        assert!(out_dir.join("profiled/d_renamed_events.json").is_file());
        assert!(!out_dir.join("c_blocked_events.tsv").exists());
        assert!(qc_path.is_file());

        // Validate companion `_events.json` schema + `PhasicProvenance`.
        let json_txt = std::fs::read_to_string(out_dir.join("nested/b_adapted_events.json")).unwrap();
        let v: serde_json::Value = serde_json::from_str(&json_txt).expect("valid events.json");
        assert!(v.get("onset").is_some());
        assert!(v.get("confidence").is_some());
        assert_eq!(v["PhasicProvenance"]["model_name"], "Cohort Test Net");
        assert_eq!(v["PhasicProvenance"]["windows"], 3);
        assert!(
            v["PhasicProvenance"]["execution_provider"].as_str().is_some_and(|s| !s.is_empty()),
            "expected execution_provider in PhasicProvenance: {v}"
        );

        // Validate `batch_inference_qc.tsv`.
        let qc_txt = std::fs::read_to_string(&qc_path).unwrap();
        assert!(qc_txt.starts_with("file\tstatus\t") && qc_txt.contains("\texecution_provider\t"));
        assert!(qc_txt.contains("a_ready.bdf\tscored\t3"));
        assert!(qc_txt.contains("b_adapted.bdf\tscored\t3"));
        assert!(qc_txt.contains("c_blocked.bdf\tskipped_blocked\t0"));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn bids_tree_emits_derivatives_and_retry_failed_preserves_scored_rows() {
        let tmp = unique_tmp("bids_retry");
        std::fs::write(
            tmp.join("dataset_description.json"),
            r#"{"Name": "TestBIDS", "BIDSVersion": "1.9.0"}"#,
        ).unwrap();
        let sub1 = tmp.join("sub-01/eeg/sub-01_task-rest_eeg.bdf");
        let sub2 = tmp.join("sub-02/eeg/sub-02_task-rest_eeg.bdf");
        write_test_bdf(&sub1, &["C3", "C4"], 100.0, 2);
        write_test_bdf(&sub2, &["C3", "C4"], 100.0, 2);

        let manifest = test_manifest();
        let layout = BatchOutputLayout::BidsDerivatives { pipeline: default_pipeline_name(&manifest.name) };
        let scan = scan_cohort(&tmp, None);
        assert!(scan.is_bids);
        assert_eq!(scan.entries.len(), 2);

        let rows = preflight_cohort(
            &scan, &manifest, &layout, &ProfileChoice::None, CompileOptions::default(), 50.0,
        );
        assert_eq!(rows[0].status, PreflightStatus::Ready);
        assert_eq!(rows[1].status, PreflightStatus::Ready);

        if skip_without_runtime("bids_tree_emits_derivatives_and_retry_failed") {
            let _ = std::fs::remove_dir_all(&tmp);
            return;
        }

        // Corrupt sub-02 on disk after preflight so it fails mid-batch while sub-01 succeeds.
        std::fs::write(&sub2, b"corrupted").unwrap();

        let graph = mean_classifier_bytes(2, 100);
        let opts = BatchInferOptions {
            manifest: manifest.clone(),
            manifest_path: tmp.join("manifest.json"),
            graph_override: None,
            layout: layout.clone(),
            profile_choice: ProfileChoice::None,
            compile_opts: CompileOptions::default(),
            app_mains_hz: 50.0,
            threshold: 0.5,
            overwrite: true,
            batch_size: 2,
            session_config: crate::infer::onnx::SessionConfig::default(),
        };
        let cancel = AtomicBool::new(false);
        let (qc_path, first_records, err) = run_batch_infer_with_loader(
            &tmp, &rows, &[0, 1], &[], &opts, &cancel, None,
            |_| OnnxModel::from_bytes(&graph),
        );
        assert!(err.is_none());
        assert_eq!(first_records[0].status, FileRunStatus::Scored);
        assert_eq!(first_records[1].status, FileRunStatus::Failed);

        let deriv = tmp.join("derivatives/phasic-cohort-test-net");
        assert!(deriv.join("dataset_description.json").is_file());
        assert!(deriv.join("sub-01/eeg/sub-01_task-rest_events.tsv").is_file());
        assert!(deriv.join("sub-01/eeg/sub-01_task-rest_events.json").is_file());
        assert!(!deriv.join("sub-02/eeg/sub-02_task-rest_events.tsv").exists());

        // Repair sub-02 and retry ONLY failed index 1; sub-01's scored record must be preserved.
        write_test_bdf(&sub2, &["C3", "C4"], 100.0, 2);
        let (_qc_path2, retry_records, err2) = run_batch_infer_with_loader(
            &tmp, &rows, &[1], &first_records, &opts, &cancel, None,
            |_| OnnxModel::from_bytes(&graph),
        );
        assert!(err2.is_none());
        assert_eq!(retry_records.len(), 2);
        assert_eq!(retry_records[0].status, FileRunStatus::Scored);
        assert_eq!(retry_records[1].status, FileRunStatus::Scored);
        assert!(deriv.join("sub-02/eeg/sub-02_task-rest_events.tsv").is_file());
        let qc_txt = std::fs::read_to_string(&qc_path).unwrap();
        assert!(qc_txt.contains("sub-01_task-rest_eeg.bdf\tscored"));
        assert!(qc_txt.contains("sub-02_task-rest_eeg.bdf\tscored"));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn batch_infer_scores_local_python_model_and_writes_events_and_qc() {
        let tmp = unique_tmp("python_batch");
        let rec_path = tmp.join("sub_py.bdf");
        write_test_bdf(&rec_path, &["C3", "C4"], 100.0, 2);

        let model_dir = tmp.join("py_model");
        std::fs::create_dir_all(&model_dir).unwrap();
        std::fs::write(
            model_dir.join("predict.py"),
            r#"import array, json, os, sys
req = json.load(sys.stdin)
n = len(req["model"]["starts"])
out = array.array("f")
for i in range(n):
    out.extend([0.1, 3.5] if i % 2 == 1 else [3.5, 0.1])
if sys.byteorder != "little":
    out.byteswap()
with open(os.path.join(req["out_dir"], "scores.f32"), "wb") as f:
    out.tofile(f)
resp = {
    "protocol": "phasic-script/v1",
    "ok": True,
    "predictions": {
        "name": req["model"]["name"],
        "labels": req["model"]["labels"],
        "kind": "Logits",
        "values_file": "scores.f32",
        "shape": [n, 2],
    },
}
with open(os.path.join(req["out_dir"], "response.json"), "w", encoding="utf-8") as f:
    json.dump(resp, f)
"#,
        )
        .unwrap();

        let mut manifest = test_manifest();
        manifest.name = "Py Cohort Net".into();
        manifest.backend = crate::infer::manifest::ModelBackend::Python {
            script: "predict.py".into(),
            python: Some(if cfg!(windows) { "python" } else { "python3" }.into()),
            persistent: false,
        };

        let out_dir = tmp.join("out");
        let layout = BatchOutputLayout::OutputDir { dir: out_dir.clone() };
        let scan = scan_cohort(&tmp, Some(&out_dir));
        assert_eq!(scan.entries.len(), 1);
        let rows = preflight_cohort(
            &scan, &manifest, &layout, &ProfileChoice::None, CompileOptions::default(), 50.0,
        );
        assert_eq!(rows[0].status, PreflightStatus::Ready);

        let opts = BatchInferOptions {
            manifest,
            manifest_path: model_dir.join("manifest.json"),
            graph_override: None,
            layout,
            profile_choice: ProfileChoice::None,
            compile_opts: CompileOptions::default(),
            app_mains_hz: 50.0,
            threshold: 0.5,
            overwrite: true,
            batch_size: 2,
            session_config: crate::infer::onnx::SessionConfig::default(),
        };
        let cancel = AtomicBool::new(false);
        let (qc_path, records, err) = run_batch_infer_with_loader(
            &tmp, &rows, &[0], &[], &opts, &cancel, None,
            |_| unreachable!("Python backend must not open ONNX graphs"),
        );
        assert!(err.is_none(), "unexpected batch error: {err:?}");
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].status, FileRunStatus::Scored);
        assert!(out_dir.join("sub_py_events.tsv").is_file());
        assert!(out_dir.join("sub_py_events.json").is_file());
        assert!(qc_path.is_file());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn batch_infer_persistent_python_worker_reuses_single_process() {
        let tmp = unique_tmp("python_batch_persistent");
        let rec1 = tmp.join("sub_01.bdf");
        let rec2 = tmp.join("sub_02.bdf");
        write_test_bdf(&rec1, &["C3", "C4"], 100.0, 2);
        write_test_bdf(&rec2, &["C3", "C4"], 100.0, 2);

        let pid_log = tmp.join("worker_pids.txt");
        let model_dir = tmp.join("py_warm_model");
        std::fs::create_dir_all(&model_dir).unwrap();
        let pid_log_json = serde_json::to_string(&pid_log.to_string_lossy().into_owned()).unwrap();
        std::fs::write(
            model_dir.join("predict.py"),
            format!(
                r#"import os
import phasic

PID_LOG = {pid_log_json}

def predict_one(rec):
    with open(PID_LOG, "a", encoding="utf-8") as f:
        f.write(f"{{os.getpid()}}\n")
    n = len(rec.model["starts"])
    scores = [[0.1, 3.5] if i % 2 == 1 else [3.5, 0.1] for i in range(n)]
    rec.set_predictions(
        rec.model["labels"],
        values=scores,
        name=rec.model["name"],
        kind="Logits",
    )

if __name__ == "__main__":
    phasic.serve(predict_one)
"#
            ),
        )
        .unwrap();

        let mut manifest = test_manifest();
        manifest.name = "Py Warm Cohort Net".into();
        manifest.backend = crate::infer::manifest::ModelBackend::Python {
            script: "predict.py".into(),
            python: Some(if cfg!(windows) { "python" } else { "python3" }.into()),
            persistent: true,
        };

        let out_dir = tmp.join("out");
        let layout = BatchOutputLayout::OutputDir { dir: out_dir.clone() };
        let scan = scan_cohort(&tmp, Some(&out_dir));
        assert_eq!(scan.entries.len(), 2);
        let rows = preflight_cohort(
            &scan, &manifest, &layout, &ProfileChoice::None, CompileOptions::default(), 50.0,
        );
        assert_eq!(rows[0].status, PreflightStatus::Ready);
        assert_eq!(rows[1].status, PreflightStatus::Ready);

        let opts = BatchInferOptions {
            manifest,
            manifest_path: model_dir.join("manifest.json"),
            graph_override: None,
            layout,
            profile_choice: ProfileChoice::None,
            compile_opts: CompileOptions::default(),
            app_mains_hz: 50.0,
            threshold: 0.5,
            overwrite: true,
            batch_size: 2,
            session_config: crate::infer::onnx::SessionConfig::default(),
        };
        let cancel = AtomicBool::new(false);
        let (qc_path, records, err) = run_batch_infer_with_loader(
            &tmp, &rows, &[0, 1], &[], &opts, &cancel, None,
            |_| unreachable!("Python backend must not open ONNX graphs"),
        );
        assert!(err.is_none(), "unexpected batch error: {err:?}");
        assert_eq!(records.len(), 2);
        assert_eq!(records[0].status, FileRunStatus::Scored);
        assert_eq!(records[1].status, FileRunStatus::Scored);
        assert!(out_dir.join("sub_01_events.tsv").is_file());
        assert!(out_dir.join("sub_01_events.json").is_file());
        assert!(out_dir.join("sub_02_events.tsv").is_file());
        assert!(out_dir.join("sub_02_events.json").is_file());
        assert!(qc_path.is_file());

        let pid_lines: Vec<String> = std::fs::read_to_string(&pid_log)
            .unwrap()
            .lines()
            .map(|l| l.trim().to_string())
            .filter(|l| !l.is_empty())
            .collect();
        assert_eq!(pid_lines.len(), 2, "expected 2 invocations, got {pid_lines:?}");
        let unique: std::collections::HashSet<&str> = pid_lines.iter().map(String::as_str).collect();
        assert_eq!(unique.len(), 1, "expected persistent worker to reuse 1 PID, got {pid_lines:?}");

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
