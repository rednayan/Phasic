//! Headless BIDS batch runner: apply a portable [`Recipe`] to selected EEG
//! recordings in a BIDS dataset and write BIDS Derivatives 1.8+ outputs +
//! per-recording sidecars + provenance (`dataset_description.json`, `recipe.json`,
//! `methods.txt`, `batch_qc.tsv`).
//!
//! Everything here is UI-free and runs on bounded worker threads.  Per file it
//! mirrors the interactive pipeline 1-to-1 using the same shared helpers:
//! open (`edf`/`bdf`/`vhdr`) → BIDS sidecars (`resolve_channel_meta`) →
//! bad-channel detection (`AutoAndBids` / `AutoOnly` / `BidsOnly` + safety cap) →
//! ZapLine-plus (good scalp EEG) → ASR / rASR (good scalp EEG) →
//! spherical-spline bad-channel interpolation → portable Montage (`car_ref_mask`) →
//! Auto-ICA → modality-scoped IIR Filters (`bake_with_kinds`) → Resample →
//! Normalize → channel retention policy → write + BIDS sidecars.

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::app::edits::Edits;
use crate::interp::detect::{self, DetectInput};
use crate::io::bids::{Entities, Recording};
use crate::io::FiniteSource;
use crate::recipe::{
    BadChannelSource, BadSegmentAction, BatchFormat, ChannelPolicy, Recipe, RecipeMontage,
    StepKind, TrimMode, glob_match,
};
use crate::signal::{ChannelKind, ChannelMeta};

/// Where a batch run writes its outputs.
#[derive(Clone)]
pub(crate) enum OutputLayout {
    /// A BIDS derivatives tree: `<root>/derivatives/<pipeline>/sub-XX/[ses-YY/]eeg/…`.
    Derivatives,
    /// A single flat folder the user picked (files named from the source stem).
    Flat(PathBuf),
}

/// Execution options for [`run`].
#[derive(Clone)]
pub(crate) struct BatchOptions {
    pub layout:         OutputLayout,
    pub pipeline:       String,
    pub format:         BatchFormat,
    pub overwrite:      bool,
    pub write_sidecars: bool,
    /// `None` = Auto (`1` when ZapLine/ASR/ICA run since internal rayon saturates cores,
    /// `2` otherwise); `Some(k)` = explicit `1..=8` concurrent files.
    pub max_workers:    Option<usize>,
    pub app_mains_hz:   f64,
}

/// Per-recording numerical QC metrics collected during batch processing and
/// serialized to `batch_qc.tsv`.
#[derive(Clone, Debug, Default)]
pub(crate) struct FileQc {
    pub sfreq_in:             f32,
    pub sfreq_out:            f32,
    pub duration_s:           f64,
    pub duration_out_s:       f64,
    pub early_resampled:      bool,
    pub n_ch_in:              usize,
    pub n_ch_out:             usize,
    pub n_eeg:                usize,
    pub bad_bids:             usize,
    pub bad_auto:             usize,
    pub bad_interp:           usize,
    pub bad_unrepaired:       usize,
    pub bad_segments:         usize,
    pub zapline_removed:      Option<usize>,
    pub zapline_snr_before:   Option<f64>,
    pub zapline_snr_after:    Option<f64>,
    pub asr_calibrated:       Option<bool>,
    pub asr_clean_s:          Option<f64>,
    pub asr_modified_pct:     Option<f64>,
    pub asr_var_retained_pct: Option<f64>,
    pub ica_rejected:         Option<usize>,
    pub ica_var_removed_pct:  Option<f64>,
    pub warnings:             Vec<String>,
    pub elapsed_s:            f64,
    pub skipped_existing:     bool,
}

impl FileQc {
    /// Compact one-line summary for the batch progress table.
    pub fn compact_summary(&self) -> String {
        if self.skipped_existing {
            return "skipped (already exists)".to_string();
        }
        let mut parts = Vec::new();
        if self.bad_interp > 0 {
            parts.push(format!("{} bad interp", self.bad_interp));
        }
        if self.bad_unrepaired > 0 {
            parts.push(format!("{} unrep", self.bad_unrepaired));
        }
        if let Some(k) = self.zapline_removed {
            parts.push(format!("ZL -{k}"));
        }
        if let Some(mod_pct) = self.asr_modified_pct {
            if let Some(var_pct) = self.asr_var_retained_pct {
                parts.push(format!("ASR {mod_pct:.1}% · {var_pct:.0}% var"));
            } else {
                parts.push(format!("ASR {mod_pct:.1}%"));
            }
        } else if self.asr_calibrated == Some(false) {
            parts.push("ASR skipped".into());
        }
        if let Some(k) = self.ica_rejected {
            parts.push(format!("ICA -{k}"));
        }
        if self.bad_segments > 0 {
            parts.push(format!("{} BAD seg", self.bad_segments));
        }
        if self.elapsed_s > 0.0 {
            parts.push(format!("{:.1}s", self.elapsed_s));
        }
        parts.join(" · ")
    }
}

/// One recording's outcome.
#[derive(Clone)]
pub(crate) struct FileStatus {
    /// The recording's file name (for the progress list).
    pub name:   String,
    /// Original recording (retained so "Retry failed" can re-run failed items).
    pub recording: Recording,
    /// The written output path, or an error message.
    pub result: Result<PathBuf, String>,
    /// Quantitative QC summary for this file.
    pub qc:     FileQc,
}

/// Progress messages from the worker thread to the UI.
pub(crate) enum BatchMsg {
    Started { total: usize },
    File    { status: FileStatus },
    Done    { qc_path: Option<PathBuf>, cancelled: bool },
}

/// Fast preflight summary of a BIDS dataset (parsed from `_eeg.json` sidecars +
/// filenames only — no signal I/O).
#[derive(Clone, Debug, Default)]
pub(crate) struct DatasetSummary {
    pub supported:   usize,
    pub unsupported: usize,
    pub tasks:       Vec<String>,
    pub sessions:    Vec<String>,
    /// `(rounded_hz, count)` sorted ascending.
    pub powerlines:  Vec<(u32, usize)>,
    /// `(rounded_sfreq, count)` sorted ascending.
    pub sfreqs:      Vec<(u32, usize)>,
}

/// Scan a dataset's recordings for tasks, sessions, supported counts, and
/// `PowerLineFrequency` / `SamplingFrequency` heterogeneity.
pub(crate) fn scan_dataset_summary(recordings: &[Recording]) -> DatasetSummary {
    let mut supported = 0usize;
    let mut unsupported = 0usize;
    let mut tasks = std::collections::BTreeSet::new();
    let mut sessions = std::collections::BTreeSet::new();
    let mut pls: BTreeMap<u32, usize> = BTreeMap::new();
    let mut sfs: BTreeMap<u32, usize> = BTreeMap::new();

    for rec in recordings {
        if rec.is_supported() { supported += 1; } else { unsupported += 1; }
        if let Some(t) = &rec.entities.task { tasks.insert(t.clone()); }
        if let Some(s) = &rec.entities.ses  { sessions.insert(s.clone()); }
        if !rec.sidecars.eeg_json.is_empty() {
            let eeg = crate::io::bids::sidecar::parse_eeg_json(&rec.sidecars.eeg_json);
            if let Some(pl) = eeg.power_line_frequency.filter(|&v| v.is_finite() && v > 0.0) {
                *pls.entry(pl.round() as u32).or_insert(0) += 1;
            }
            if let Some(sf) = eeg.sampling_frequency.filter(|&v| v.is_finite() && v > 0.0) {
                *sfs.entry(sf.round() as u32).or_insert(0) += 1;
            }
        }
    }
    DatasetSummary {
        supported,
        unsupported,
        tasks:      tasks.into_iter().collect(),
        sessions:   sessions.into_iter().collect(),
        powerlines: pls.into_iter().collect(),
        sfreqs:     sfs.into_iter().collect(),
    }
}

/// Filter for the batch results table.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum ResultFilter {
    #[default]
    All,
    Warnings,
    Failed,
}

/// The batch dialog + run state on `App`: a config phase (`job` is `None`) then a
/// running/done phase (`job` is `Some`).
pub(crate) struct Batch {
    /// Index into `App.datasets` (revalidated at run time).
    pub dataset_idx:    usize,
    pub dataset_name:   String,
    /// The dataset root (derivatives are written under `root/derivatives/…`).
    pub root:           PathBuf,
    /// Pipeline / `desc-` label being edited in the dialog.
    pub pipeline_buf:   String,
    /// `true` = write a BIDS derivatives tree; `false` = a flat folder (`flat_dir`).
    pub derivatives:    bool,
    pub flat_dir:       Option<PathBuf>,
    pub format:         BatchFormat,
    pub overwrite:      bool,
    pub write_sidecars: bool,
    pub max_workers:    Option<usize>,
    /// Preflight dataset summary computed once when the dialog opens.
    pub summary:        DatasetSummary,
    /// Selected recording indices (into `ds.recordings`).
    pub selected:       HashSet<usize>,
    /// Optional quick task / session filters (`None` = all).
    pub filter_task:    Option<String>,
    pub filter_session: Option<String>,
    pub show_rec_list:  bool,
    /// The in-flight job, once Run is pressed.
    pub job:            Option<BatchJob>,
}

/// A running (or finished) batch job: the progress channel, cancel handle, and results.
pub(crate) struct BatchJob {
    pub rx:         std::sync::mpsc::Receiver<BatchMsg>,
    pub cancel:     Arc<AtomicBool>,
    pub started_at: Instant,
    pub out_dir:    PathBuf,
    pub qc_path:    Option<PathBuf>,
    pub total:      usize,
    pub statuses:   Vec<FileStatus>,
    pub done:       bool,
    pub cancelled:  bool,
    pub filter:     ResultFilter,
}

/// Run `recipe` over `recordings` using bounded worker concurrency and cooperative
/// cancellation, writing provenance (`dataset_description.json`, `recipe.json`,
/// `methods.txt`), outputs + optional BIDS Derivatives sidecars, and `batch_qc.tsv`.
pub(crate) fn run(
    recipe:     Recipe,
    recordings: Vec<Recording>,
    root:       PathBuf,
    opts:       BatchOptions,
    cancel:     Arc<AtomicBool>,
    tx:         Sender<BatchMsg>,
) {
    let supported: Vec<Recording> = recordings.into_iter().filter(|r| r.is_supported()).collect();
    let total = supported.len();
    let _ = tx.send(BatchMsg::Started { total });

    let out_root = provenance_dir(&root, &opts.layout, &opts.pipeline);
    let _ = write_provenance(&root, &opts.layout, &opts.pipeline, &recipe);

    // Pick bounded concurrency: heavy whole-recording ops (ZapLine, ASR, ICA) already
    // saturate all CPU cores internally via rayon and hold full-recording f64 buffers,
    // so running 1 file at a time in Auto mode prevents OOM & nested-rayon thrashing.
    let heavy = recipe.has_heavy_spatial_step();
    let cpus = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2);
    let n_workers = match opts.max_workers {
        Some(k) => k.clamp(1, 8),
        None    => if heavy { 1 } else { cpus.min(2).max(1) },
    }
    .min(total.max(1));

    let next_idx = AtomicUsize::new(0);
    let collected: Mutex<Vec<FileStatus>> = Mutex::new(Vec::with_capacity(total));

    std::thread::scope(|s| {
        for _ in 0..n_workers {
            let tx = tx.clone();
            let cancel = Arc::clone(&cancel);
            let recipe = &recipe;
            let supported = &supported;
            let root = &root;
            let opts = &opts;
            let next_idx = &next_idx;
            let collected = &collected;
            s.spawn(move || {
                loop {
                    if cancel.load(Ordering::Relaxed) { break; }
                    let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                    if idx >= supported.len() { break; }
                    let status = process_recording(recipe, &supported[idx], root, opts, &cancel);
                    if cancel.load(Ordering::Relaxed) && status.result.is_err() {
                        break;
                    }
                    collected.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
                        .push(status.clone());
                    if tx.send(BatchMsg::File { status }).is_err() {
                        cancel.store(true, Ordering::Relaxed);
                        break;
                    }
                }
            });
        }
    });

    let statuses = collected.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner);
    let qc_path = write_batch_qc(&out_root, &statuses).ok();
    let was_cancelled = cancel.load(Ordering::Relaxed);
    let _ = tx.send(BatchMsg::Done { qc_path, cancelled: was_cancelled });
}

/// Process one recording end-to-end, returning its status + QC (never panics).
fn process_recording(
    recipe: &Recipe,
    rec:    &Recording,
    root:   &Path,
    opts:   &BatchOptions,
    cancel: &Arc<AtomicBool>,
) -> FileStatus {
    let name = rec.file_name().to_string();
    let t0 = Instant::now();
    let mut qc = FileQc::default();
    let result = process_inner(recipe, rec, root, opts, cancel, &mut qc);
    qc.elapsed_s = t0.elapsed().as_secs_f64();
    FileStatus { name, recording: rec.clone(), result, qc }
}

/// Complete output of [`execute_pipeline`]: baked signal, remapped annotations,
/// resolved per-channel metadata, bad-channel repair/flag name sets, and QC metrics.
pub(crate) struct PipelineOutput {
    pub data:         crate::io::ExportData,
    pub anns:         Vec<crate::io::Annotation>,
    pub meta:         Vec<ChannelMeta>,
    pub interp_names: HashSet<String>,
    pub unrep_names:  HashSet<String>,
    pub qc:           FileQc,
}

/// Mutable state threaded sequentially through every enabled step in `recipe.steps`.
struct PipelineState {
    data:              crate::io::ExportData,
    anns:              Vec<crate::io::Annotation>,
    meta:              Vec<ChannelMeta>,
    visible:           Vec<bool>,
    bad:               HashSet<usize>,
    bids_bad:          HashSet<usize>,
    interp_names:      HashSet<String>,
    unrep_names:       HashSet<String>,
    replaced_channels: bool,
    saw_spatial_step:  bool,
    qc:                FileQc,
}

impl PipelineState {
    /// Drop channel indices in `to_drop` from `data.channels`, `meta`, and `visible`,
    /// remapping `bad` and `bids_bad` in lockstep so indices never drift.
    fn drop_indices(&mut self, to_drop: &HashSet<usize>) {
        if to_drop.is_empty() { return; }
        let n = self.data.channels.len();
        let mut old_to_new: Vec<Option<usize>> = vec![None; n];
        let mut new_ch = Vec::with_capacity(n);
        let mut new_meta = Vec::with_capacity(n);
        let mut new_vis = Vec::with_capacity(n);
        for (i, ch) in std::mem::take(&mut self.data.channels).into_iter().enumerate() {
            if !to_drop.contains(&i) {
                let ni = new_ch.len();
                old_to_new[i] = Some(ni);
                new_ch.push(ch);
                if let Some(m) = self.meta.get(i) { new_meta.push(m.clone()); }
                new_vis.push(self.visible.get(i).copied().unwrap_or(true));
            }
        }
        self.data.channels = new_ch;
        self.meta = new_meta;
        self.visible = new_vis;
        self.bad = self.bad.iter().filter_map(|&i| old_to_new.get(i).copied().flatten()).collect();
        self.bids_bad = self.bids_bad.iter().filter_map(|&i| old_to_new.get(i).copied().flatten()).collect();
    }

    fn channel_names(&self) -> Vec<String> {
        self.data.channels.iter().map(|c| c.name.clone()).collect()
    }

    fn eeg_mask(&self) -> Vec<bool> {
        self.data.channels.iter().map(|c| c.kind == ChannelKind::Eeg).collect()
    }

    fn clone_export_data(&self) -> crate::io::ExportData {
        crate::io::ExportData {
            channels: self.data.channels.iter().map(|c| crate::io::ExportChannel {
                name:    c.name.clone(),
                unit:    c.unit.clone(),
                kind:    c.kind,
                samples: c.samples.clone(),
                bdf:     c.bdf,
            }).collect(),
            sfreq:              self.data.sfreq,
            samples_per_record: self.data.samples_per_record,
            record_duration_s:  self.data.record_duration_s,
            start:              self.data.start.clone(),
            n_samples:          self.data.n_samples,
        }
    }
}

/// Sample evenly-spaced windows directly from in-memory `ExportChannel` slices
/// (up to `budget_s` in `window_s` chunks) for PREP bad-channel detection.
fn sample_in_memory_windows(
    channels: &[crate::io::ExportChannel],
    n_samples: usize,
    sfreq: f64,
    budget_s: f64,
    window_s: f64,
) -> (Vec<Vec<f64>>, Vec<usize>) {
    let n_ch = channels.len();
    if n_ch == 0 || n_samples == 0 || sfreq <= 0.0 {
        return (vec![Vec::new(); n_ch], Vec::new());
    }
    let dur = n_samples as f64 / sfreq;
    let ranges: Vec<(usize, usize)> = if dur <= budget_s {
        vec![(0, n_samples)]
    } else {
        let n_win = (budget_s / window_s).round().max(1.0) as usize;
        let win_n = ((window_s * sfreq).round() as usize).min(n_samples).max(1);
        let span = n_samples.saturating_sub(win_n);
        (0..n_win).map(|k| {
            let s = if n_win <= 1 { 0 } else { (k * span) / (n_win - 1) };
            (s, (s + win_n).min(n_samples))
        }).collect()
    };
    let mut out: Vec<Vec<f64>> = vec![Vec::new(); n_ch];
    let mut lens = Vec::with_capacity(ranges.len());
    for (a, b) in ranges {
        if b <= a { continue; }
        lens.push(b - a);
        for (c, ch) in channels.iter().enumerate() {
            if let Some(sl) = ch.samples.get(a..b) {
                out[c].extend(sl.iter().map(|&v| v as f64));
            }
        }
    }
    (out, lens)
}

/// Execute `recipe.steps` in exact sequential order on `source`, shared by both
/// headless BIDS batch export and interactive `Bake to tab`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn execute_pipeline(
    source:       &Arc<dyn FiniteSource>,
    recipe:       &Recipe,
    init_meta:    Vec<ChannelMeta>,
    init_visible: Vec<bool>,
    init_anns:    Vec<crate::io::Annotation>,
    bids_bad:     Vec<usize>,
    electrodes:   Option<&std::collections::HashMap<String, crate::topo::Electrode>>,
    file_line_hz: Option<f64>,
    app_mains_hz: f64,
    cancel:       Option<&AtomicBool>,
    on_step:      Option<&(dyn Fn(usize, usize, &str) + Sync)>,
) -> Result<PipelineOutput, String> {
    let cancelled = || cancel.is_some_and(|c| c.load(Ordering::Relaxed));
    if cancelled() { return Err("cancelled".into()); }

    let mut data = source.export();
    let n_ch = data.channels.len();
    let meta: Vec<ChannelMeta> = if init_meta.len() == n_ch {
        for (ch, m) in data.channels.iter_mut().zip(&init_meta) {
            ch.kind = m.kind;
            if ch.unit.is_empty() && !m.unit.is_empty() {
                ch.unit = m.unit.clone();
            }
        }
        init_meta
    } else {
        data.channels.iter().map(|c| {
            let mut m = ChannelMeta::resolve(&c.name, "", &c.unit, "");
            m.kind = c.kind;
            m
        }).collect()
    };
    let mut visible = init_visible;
    visible.resize(n_ch, true);

    let dur_in = if data.sfreq > 0.0 { data.n_samples as f64 / data.sfreq as f64 } else { 0.0 };
    let bids_bad_set: HashSet<usize> = bids_bad.into_iter().filter(|&i| i < n_ch).collect();
    let init_eeg = data.channels.iter().filter(|c| c.kind == ChannelKind::Eeg).count();
    let qc = FileQc {
        sfreq_in: data.sfreq,
        duration_s: dur_in,
        n_ch_in: n_ch,
        n_eeg: init_eeg,
        bad_bids: bids_bad_set.len(),
        ..Default::default()
    };

    let mut st = PipelineState {
        data,
        anns: init_anns,
        meta,
        visible,
        bad: HashSet::new(),
        bids_bad: bids_bad_set,
        interp_names: HashSet::new(),
        unrep_names: HashSet::new(),
        replaced_channels: false,
        saw_spatial_step: false,
        qc,
    };

    let line_hz = file_line_hz.unwrap_or(app_mains_hz.max(10.0));
    let total_steps = recipe.steps.iter().filter(|s| s.enabled).count();

    for (step_idx, step) in recipe.steps.iter().filter(|s| s.enabled).enumerate() {
        if cancelled() { return Err("cancelled".into()); }
        if let Some(cb) = on_step {
            cb(step_idx + 1, total_steps, step.kind.label());
        }
        match &step.kind {
            StepKind::ChannelSetup(cs) => {
                if !cs.is_active() { continue; }
                // 1. Retype
                for (i, ch) in st.data.channels.iter_mut().enumerate() {
                    for rule in &cs.retype {
                        if glob_match(&rule.pattern, &ch.name) {
                            ch.kind = rule.kind;
                            if let Some(m) = st.meta.get_mut(i) { m.kind = rule.kind; }
                        }
                    }
                }
                // 2. Scale
                for ch in &mut st.data.channels {
                    let mut fac = 1.0_f64;
                    for sr in &cs.scale {
                        if glob_match(&sr.pattern, &ch.name) { fac *= sr.factor; }
                    }
                    if (fac - 1.0).abs() > 1e-12 {
                        let f32_fac = fac as f32;
                        for v in &mut ch.samples { *v *= f32_fac; }
                        ch.bdf = None;
                    }
                }
                // 3. Derive virtual bipolar channels (`pos - neg`)
                if !cs.derive_bipolar.is_empty() {
                    let cur_names = st.channel_names();
                    for vb in &cs.derive_bipolar {
                        let p_idx = crate::ui::montage::find_electrode(&cur_names, &vb.pos);
                        let n_idx = crate::ui::montage::find_electrode(&cur_names, &vb.neg);
                        match (p_idx, n_idx) {
                            (Some(pi), Some(ni)) if pi < st.data.channels.len() && ni < st.data.channels.len() => {
                                let len = st.data.channels[pi].samples.len().min(st.data.channels[ni].samples.len());
                                let derived: Vec<f32> = (0..len)
                                    .map(|k| st.data.channels[pi].samples[k] - st.data.channels[ni].samples[k])
                                    .collect();
                                let unit = st.data.channels[pi].unit.clone();
                                let unit_s = if unit.is_empty() { "uV".to_string() } else { unit };
                                st.data.channels.push(crate::io::ExportChannel {
                                    name: vb.name.clone(),
                                    unit: unit_s.clone(),
                                    kind: vb.kind,
                                    samples: derived,
                                    bdf: None,
                                });
                                let mut m = ChannelMeta::resolve(&vb.name, "", &unit_s, "");
                                m.kind = vb.kind;
                                st.meta.push(m);
                                st.visible.push(true);
                            }
                            _ => {
                                st.qc.warnings.push(format!(
                                    "Virtual bipolar '{}' ({} − {}) skipped (electrodes missing)",
                                    vb.name, vb.pos, vb.neg,
                                ));
                            }
                        }
                    }
                }
                // 4. Rename
                for rr in &cs.rename {
                    for (i, ch) in st.data.channels.iter_mut().enumerate() {
                        if ch.name.trim().eq_ignore_ascii_case(rr.from.trim()) {
                            let to = rr.to.trim().to_string();
                            ch.name = to.clone();
                            if let Some(m) = st.meta.get_mut(i) { m.name = to; }
                        }
                    }
                }
                // 5. Drop
                if !cs.drop.is_empty() {
                    let to_drop: HashSet<usize> = st.data.channels.iter().enumerate()
                        .filter(|(_, ch)| cs.drop.iter().any(|p| glob_match(p, &ch.name)))
                        .map(|(i, _)| i)
                        .collect();
                    st.drop_indices(&to_drop);
                }
                st.qc.n_eeg = st.eeg_mask().iter().filter(|&&b| b).count();
            }

            StepKind::DetectBadChannels(d) => {
                st.saw_spatial_step = true;
                let names = st.channel_names();
                let eeg_mask = st.eeg_mask();
                let n_eeg = eeg_mask.iter().filter(|&&b| b).count();
                st.qc.n_eeg = n_eeg;
                let use_bids = matches!(d.source, BadChannelSource::AutoAndBids | BadChannelSource::BidsOnly);
                let use_auto = matches!(d.source, BadChannelSource::AutoAndBids | BadChannelSource::AutoOnly);
                if use_bids {
                    st.bad.extend(st.bids_bad.iter().copied());
                }
                if use_auto {
                    let positions = crate::interp::positions_for(&names, electrodes);
                    let (win_data, win_lens) = sample_in_memory_windows(
                        &st.data.channels, st.data.n_samples, st.data.sfreq as f64, 60.0, 20.0,
                    );
                    let metrics = detect::detect_with(&DetectInput {
                        names: &names, data: &win_data, fs: st.data.sfreq as f64,
                        positions: &positions, line_hz,
                        eligible: Some(&eeg_mask), window_lens: &win_lens,
                    }, d.thresholds);
                    let auto_bad = detect::suggested_bad_with(&metrics, d.criteria);
                    st.qc.bad_auto += auto_bad.len();
                    let max_allowed = ((n_eeg as f64) * d.max_bad_frac).ceil() as usize;
                    if n_eeg > 0 && auto_bad.len() > max_allowed {
                        st.qc.warnings.push(format!(
                            "Auto bad-channel detection flagged {}/{n_eeg} EEG channels (exceeds {:.0}% cap) — skipped auto-flagging",
                            auto_bad.len(), d.max_bad_frac * 100.0,
                        ));
                    } else {
                        st.bad.extend(auto_bad);
                    }
                }
            }

            StepKind::InterpolateBadChannels => {
                // If user placed Interpolate without DetectBadChannels, still honor BIDS bad flags.
                let mut bad_vec: Vec<usize> = if st.bad.is_empty() {
                    st.bids_bad.iter().copied().collect()
                } else {
                    st.bad.iter().copied().collect()
                };
                bad_vec.sort_unstable();
                if bad_vec.is_empty() { continue; }

                let names = st.channel_names();
                let eeg_mask = st.eeg_mask();
                let positions = crate::interp::positions_for(&names, electrodes);
                let bad_set: HashSet<usize> = bad_vec.iter().copied().collect();
                let n_good_pos = (0..names.len())
                    .filter(|i| eeg_mask[*i] && !bad_set.contains(i) && positions.get(*i).copied().flatten().is_some())
                    .count();
                let mut interp_idxs = Vec::new();
                let mut unrep_count = 0usize;
                for &b in &bad_vec {
                    if eeg_mask.get(b).copied().unwrap_or(false)
                        && n_good_pos >= 3
                        && positions.get(b).copied().flatten().is_some()
                    {
                        interp_idxs.push(b);
                        st.interp_names.insert(names[b].clone());
                        st.unrep_names.remove(&names[b]);
                    } else if let Some(nm) = names.get(b) {
                        unrep_count += 1;
                        st.unrep_names.insert(nm.clone());
                    }
                }
                if !interp_idxs.is_empty() {
                    let spec = crate::interp::InterpSpec { bad: interp_idxs.clone() };
                    let plan = spec.compile_scoped(&names, &positions, Some(&eeg_mask));
                    st.data.apply_montage(&plan);
                    for &b in &interp_idxs {
                        st.bad.remove(&b);
                        st.bids_bad.remove(&b);
                    }
                    st.qc.bad_interp += interp_idxs.len();
                }
                if unrep_count > 0 {
                    st.qc.warnings.push(format!(
                        "{unrep_count} bad channel(s) could not be spline-interpolated (no 3D position or <3 good neighbors)"
                    ));
                }
            }

            StepKind::DropBadChannels => {
                let to_drop = if st.bad.is_empty() { st.bids_bad.clone() } else { st.bad.clone() };
                st.drop_indices(&to_drop);
                st.qc.n_eeg = st.eeg_mask().iter().filter(|&&b| b).count();
            }

            StepKind::ZapLine(z) => {
                st.saw_spatial_step = true;
                let good_eeg: Vec<usize> = st.data.channels.iter().enumerate()
                    .filter(|(i, c)| c.kind == ChannelKind::Eeg && !st.bad.contains(i))
                    .map(|(i, _)| i)
                    .collect();
                let mut chs: Vec<Vec<f32>> = st.data.channels.iter_mut()
                    .map(|c| std::mem::take(&mut c.samples))
                    .collect();
                let spec = z.to_spec(true, file_line_hz, app_mains_hz);
                let zrep = zapline_clean_scoped_cancel(&mut chs, &good_eeg, st.data.sfreq as f64, spec, None, cancel)
                    .ok_or_else(|| "cancelled".to_string())?;
                for (i, (ch, samples)) in st.data.channels.iter_mut().zip(chs).enumerate() {
                    ch.samples = samples;
                    if good_eeg.contains(&i) { ch.bdf = None; }
                }
                if let Some(r) = zrep {
                    st.qc.zapline_removed = Some(r.removed_components.iter().copied().max().unwrap_or(0));
                    st.qc.zapline_snr_before = Some(r.snr_before_db);
                    st.qc.zapline_snr_after = Some(r.snr_after_db);
                } else {
                    st.qc.warnings.push("ZapLine-plus skipped (<3 good EEG channels or above Nyquist)".into());
                }
            }

            StepKind::Asr(a) => {
                st.saw_spatial_step = true;
                let fs = st.data.sfreq as f64;
                let total = st.data.n_samples;
                let dur = if fs > 0.0 { total as f64 / fs } else { 0.0 };
                let all_eeg: Vec<usize> = st.data.channels.iter().enumerate()
                    .filter(|(_, c)| c.kind == ChannelKind::Eeg)
                    .map(|(i, _)| i)
                    .collect();
                let good_eeg: Vec<usize> = all_eeg.iter().copied()
                    .filter(|i| !st.bad.contains(i))
                    .collect();
                let n_excluded_bad = all_eeg.len().saturating_sub(good_eeg.len());
                let n_excluded_other = st.data.channels.len().saturating_sub(all_eeg.len());
                let calib = if a.calib_start_s.is_some() {
                    let (cs, ce) = a.calib_range(dur);
                    let i0 = ((cs * fs) as usize).min(total);
                    let i1 = ((ce * fs) as usize).clamp(i0, total);
                    AsrCalibMode::Manual { start: i0, end: i1 }
                } else {
                    AsrCalibMode::AutoClean
                };
                let chs: Vec<Vec<f32>> = st.data.channels.iter_mut()
                    .map(|c| std::mem::take(&mut c.samples))
                    .collect();
                let Some((cleaned, rep)) = asr_clean_in_memory(
                    chs, &good_eeg, n_excluded_bad, n_excluded_other,
                    calib, fs, a.cutoff, a.metric,
                    crate::asr::AsrParams::default(), None, (0, 100), cancel, None,
                ) else {
                    return Err("cancelled".into());
                };
                for (i, (ch, samples)) in st.data.channels.iter_mut().zip(cleaned).enumerate() {
                    ch.samples = samples;
                    if good_eeg.contains(&i) { ch.bdf = None; }
                }
                st.qc.asr_calibrated = Some(rep.calibrated);
                if rep.calibrated {
                    if let crate::asr::AsrCalibSummary::AutoClean { clean_s, .. } = rep.calib {
                        st.qc.asr_clean_s = Some(clean_s);
                    }
                    let mod_pct = if rep.windows_total > 0 {
                        100.0 * rep.windows_modified as f64 / rep.windows_total as f64
                    } else { 0.0 };
                    st.qc.asr_modified_pct = Some(mod_pct);
                    st.qc.asr_var_retained_pct = Some(rep.var_retained_pct);
                    if rep.var_retained_pct < 80.0 {
                        st.qc.warnings.push(format!(
                            "ASR retained only {:.1}% variance (heavy artifact removal)",
                            rep.var_retained_pct,
                        ));
                    }
                } else {
                    st.qc.warnings.push(rep.note.unwrap_or_else(|| "ASR calibration failed".into()));
                }
            }

            StepKind::Montage(rm) => {
                let names = st.channel_names();
                let (spec_opt, warns) = rm.resolve(&names);
                st.qc.warnings.extend(warns);
                if let Some(spec) = spec_opt {
                    let positions = crate::interp::positions_for(&names, electrodes);
                    let car_mask: Vec<bool> = st.data.channels.iter().enumerate()
                        .map(|(i, c)| c.kind == ChannelKind::Eeg && !st.bad.contains(&i))
                        .collect();
                    let plan = spec.compile_full(&names, Some(&car_mask), Some(&positions));
                    let is_csd = spec.is_csd()
                        && car_mask.iter().zip(&positions).filter(|(&ok, p)| ok && p.is_some()).count() >= 4;
                    let replaces = spec.replaces_channels();
                    st.data.apply_montage(&plan);
                    if is_csd {
                        st.data.stamp_csd_units(&plan);
                        for (i, ch) in st.data.channels.iter().enumerate() {
                            if let Some(m) = st.meta.get_mut(i) { m.unit = ch.unit.clone(); }
                        }
                    }
                    if replaces {
                        st.meta = st.data.channels.iter().map(|c| {
                            let mut m = ChannelMeta::resolve(&c.name, "", &c.unit, "");
                            m.kind = c.kind;
                            m
                        }).collect();
                        st.visible = vec![true; st.data.channels.len()];
                        st.bad.clear();
                        st.bids_bad.clear();
                        st.replaced_channels = true;
                    } else if let RecipeMontage::Reference { drop_refs: true, .. } = rm {
                        if let crate::montage::MontageSpec::Reference { refs } = &spec {
                            let drop_set: HashSet<usize> = refs.iter().copied().collect();
                            st.drop_indices(&drop_set);
                        }
                    }
                }
            }

            StepKind::AutoIca(ica) => {
                st.saw_spatial_step = true;
                if !ica.reject.any() { continue; }
                let names = st.channel_names();
                let n_cur = names.len();
                let base_plan: Vec<crate::montage::MontageChannel> = names.iter().enumerate()
                    .map(|(i, n)| crate::montage::MontageChannel { name: n.clone(), terms: vec![(i, 1.0)] })
                    .collect();
                let fit_cols: Vec<usize> = {
                    let eeg: Vec<usize> = st.data.channels.iter().enumerate()
                        .filter(|(i, c)| c.kind == ChannelKind::Eeg && !st.bad.contains(i))
                        .map(|(i, _)| i)
                        .collect();
                    if eeg.len() >= 2 { eeg } else {
                        st.data.channels.iter().enumerate()
                            .filter(|(i, c)| c.kind.is_electrophys() && !st.bad.contains(i))
                            .map(|(i, _)| i)
                            .collect()
                    }
                };
                let aux_eog: Vec<usize> = st.data.channels.iter().enumerate()
                    .filter(|(_, c)| c.kind == ChannelKind::Eog)
                    .map(|(i, _)| i)
                    .collect();
                let aux_ecg: Vec<usize> = st.data.channels.iter().enumerate()
                    .filter(|(_, c)| c.kind == ChannelKind::Ecg)
                    .map(|(i, _)| i)
                    .collect();
                let fit_pos: Vec<Option<[f32; 2]>> = fit_cols.iter().map(|&c| {
                    let nm = &names[c];
                    electrodes.as_ref()
                        .and_then(|m| m.get(&crate::topo::match_key(nm)).copied())
                        .or_else(|| crate::topo::lookup(nm))
                        .map(|e| e.pos2)
                }).collect();
                let baked = crate::io::mem::BakedSource::new(
                    st.clone_export_data(), st.anns.clone(), st.meta.clone(),
                );
                if let Some(outcome) = crate::ica::fit_and_classify_auto(
                    &baked, &base_plan, &fit_cols, &aux_eog, &aux_ecg, &fit_pos,
                    &[], vec![true; n_cur], ica.method, ica.n_components,
                    line_hz, ica.thresholds, cancel,
                ) {
                    let n_ic = outcome.scores.len();
                    let max_allowed = ((n_ic as f64) * ica.max_reject_frac).floor().max(1.0) as usize;
                    let raw_rejected: Vec<usize> = outcome.scores.iter().enumerate()
                        .filter(|(_, sc)| ica.reject.matches(sc.class))
                        .map(|(i, _)| i)
                        .collect();
                    let rejected = if n_ic > 0 && raw_rejected.len() > max_allowed {
                        st.qc.warnings.push(format!(
                            "Auto-ICA flagged {}/{n_ic} ICs (exceeds {:.0}% safety cap) — skipped auto-rejection",
                            raw_rejected.len(), ica.max_reject_frac * 100.0,
                        ));
                        Vec::new()
                    } else {
                        raw_rejected
                    };
                    let var_rem: f64 = rejected.iter()
                        .filter_map(|&i| outcome.var_explained.get(i))
                        .sum::<f64>() * 100.0;
                    st.qc.ica_rejected = Some(rejected.len());
                    st.qc.ica_var_removed_pct = Some(var_rem);
                    if !outcome.converged {
                        st.qc.warnings.push(format!("ICA did not fully converge in {} iterations", outcome.n_iter));
                    }
                    if !rejected.is_empty() {
                        let ica_spec = crate::ica::IcaSpec { model: outcome.model, rejected };
                        let ica_plan = ica_spec.compile(&names);
                        st.data.apply_montage(&ica_plan);
                    }
                } else if cancelled() {
                    return Err("cancelled".into());
                } else {
                    st.qc.warnings.push("Auto-ICA skipped (too few channels or solver failed)".into());
                }
            }

            StepKind::Detrend(d) => {
                if d.mode.is_on() {
                    let dmask = d.scope.mask_kinds(st.data.channels.iter().map(|c| c.kind));
                    st.data.detrend(d.mode, Some(&dmask));
                }
            }

            StepKind::Filters(fs) => {
                let resolved = fs.resolve_filters(file_line_hz);
                let kinds: Vec<ChannelKind> = st.data.channels.iter().map(|c| c.kind).collect();
                let chain = crate::dsp::FilterChain::design_for_kinds(
                    &resolved, fs.default_scope, &kinds, st.data.sfreq,
                );
                if !chain.is_empty() {
                    st.data.apply_filter(&chain);
                }
            }

            StepKind::Resample(r) => {
                let fs_in = st.data.sfreq as f64;
                let fs_out = r.target_hz as f64;
                if fs_in > 0.0 && fs_out > 0.0 && (fs_out - fs_in).abs() > 0.5 {
                    use rayon::prelude::*;
                    // Demean in f64 before polyphase FIR resampling and restore mean afterward
                    // so large DC offsets (~50 mV BioSemi) never produce edge-ringing transients.
                    st.data.channels.par_iter_mut().for_each(|ch| {
                        if ch.samples.is_empty() { return; }
                        let mean = ch.samples.iter().map(|&v| v as f64).sum::<f64>() / ch.samples.len() as f64;
                        let x: Vec<f64> = ch.samples.iter().map(|&v| v as f64 - mean).collect();
                        let y = crate::dsp::resample(&x, fs_in, fs_out);
                        ch.samples = y.into_iter().map(|v| (v + mean) as f32).collect();
                        ch.bdf = None;
                    });
                    st.data.sfreq = r.target_hz;
                    st.data.n_samples = st.data.channels.first().map_or(0, |c| c.samples.len());
                    st.data.samples_per_record = 0;
                    st.data.record_duration_s = 0.0;
                    if !st.saw_spatial_step && r.target_hz < st.qc.sfreq_in {
                        st.qc.early_resampled = true;
                    }
                }
            }

            StepKind::BadSegments(bs) => {
                let seg_chs: Vec<&[f32]> = st.data.channels.iter().enumerate()
                    .filter(|(i, c)| c.kind == ChannelKind::Eeg && !st.bad.contains(i))
                    .map(|(_, c)| c.samples.as_slice())
                    .collect();
                let eval_chs: Vec<&[f32]> = if seg_chs.is_empty() {
                    st.data.channels.iter().map(|c| c.samples.as_slice()).collect()
                } else {
                    seg_chs
                };
                let detected = crate::interp::segments::detect_bad_segments(
                    &eval_chs, st.data.sfreq as f64, &bs.to_config(),
                );
                st.qc.bad_segments += detected.len();
                let mut bad_spans = Vec::with_capacity(detected.len());
                for (t0, t1, lbl) in detected {
                    bad_spans.push((t0, t1));
                    st.anns.push(crate::io::Annotation {
                        onset_s: t0,
                        duration_s: (t1 - t0).max(0.0),
                        text: lbl.to_string(),
                    });
                }
                st.anns.sort_by(|a, b| a.onset_s.total_cmp(&b.onset_s));
                if bs.action == BadSegmentAction::Excise && !bad_spans.is_empty() {
                    let cur_dur = if st.data.sfreq > 0.0 {
                        st.data.n_samples as f64 / st.data.sfreq as f64
                    } else { 0.0 };
                    let regions = crate::interp::segments::subtract_ranges((0.0, cur_dur), &bad_spans);
                    if !regions.is_empty() {
                        st.data = st.data.with_regions(&regions);
                        st.anns = crate::app::loader::remap_annotations(&st.anns, &regions);
                    } else {
                        st.qc.warnings.push("Bad-segment excision would remove entire recording — kept untrimmed".into());
                    }
                }
            }

            StepKind::Normalize(n) => {
                if n.mode.is_on() {
                    let nmask = n.scope.mask_kinds(st.data.channels.iter().map(|c| c.kind));
                    st.data.normalize_masked(n.mode, n.clamp, Some(&nmask));
                    for (i, &m) in nmask.iter().enumerate() {
                        if m {
                            if let Some(cm) = st.meta.get_mut(i) { cm.unit.clear(); }
                        }
                    }
                }
            }

            StepKind::Trim(t) => {
                let total_dur = if st.data.sfreq > 0.0 {
                    st.data.n_samples as f64 / st.data.sfreq as f64
                } else { 0.0 };
                let mut keep_span = (0.0_f64, total_dur);
                let mut trimmed = false;
                match t {
                    TrimMode::Off => {}
                    TrimMode::Edge { start_s, end_s } if *start_s > 0.0 || *end_s > 0.0 => {
                        let s0 = (*start_s).max(0.0);
                        let s1 = (total_dur - (*end_s).max(0.0)).max(0.0);
                        if s1 > s0 + 1e-3 {
                            keep_span = (s0, s1);
                            trimmed = true;
                        } else {
                            st.qc.warnings.push(format!(
                                "Edge trim ({start_s:.1} s + {end_s:.1} s) exceeds duration ({total_dur:.1} s) — kept full recording"
                            ));
                        }
                    }
                    TrimMode::EventWindow { start_marker, end_marker, pad_before_s, pad_after_s } => {
                        let find_first = |pat: &str| -> Option<f64> {
                            if pat.trim().is_empty() {
                                st.anns.first().map(|a| a.onset_s)
                            } else {
                                st.anns.iter().find(|a| glob_match(pat, &a.text)).map(|a| a.onset_s)
                            }
                        };
                        let find_last = |pat: &str| -> Option<f64> {
                            if pat.trim().is_empty() {
                                st.anns.last().map(|a| a.onset_s + a.duration_s.max(0.0))
                            } else {
                                st.anns.iter().rev().find(|a| glob_match(pat, &a.text))
                                    .map(|a| a.onset_s + a.duration_s.max(0.0))
                            }
                        };
                        match (find_first(start_marker), find_last(end_marker)) {
                            (Some(t0), Some(t1)) => {
                                let s0 = (t0 - *pad_before_s).clamp(0.0, total_dur);
                                let s1 = (t1 + *pad_after_s).clamp(0.0, total_dur);
                                if s1 > s0 + 1e-3 {
                                    keep_span = (s0, s1);
                                    trimmed = true;
                                } else {
                                    st.qc.warnings.push("Event-window crop collapsed to empty span — kept full recording".into());
                                }
                            }
                            _ => {
                                st.qc.warnings.push("Event-window marker(s) not found — kept full recording".into());
                            }
                        }
                    }
                    _ => {}
                }
                if trimmed {
                    st.data = st.data.with_regions(&[keep_span]);
                    st.anns = crate::app::loader::remap_annotations(&st.anns, &[keep_span]);
                }
            }
        }
    }

    // Any bad channel still flagged at the end (e.g. DetectBadChannels without Interpolate/Drop)
    // is recorded in `unrep_names` so `_channels.tsv` marks it `status = bad`.
    for &b in &st.bad {
        if let Some(ch) = st.data.channels.get(b) {
            st.unrep_names.insert(ch.name.clone());
        }
    }
    st.qc.bad_unrepaired = st.unrep_names.len();

    // Final channel retention policy (unless a bipolar montage already replaced channels).
    if !st.replaced_channels {
        let keep_idxs: Vec<usize> = match recipe.output.channel_policy {
            ChannelPolicy::BidsVisible => (0..st.data.channels.len())
                .filter(|&i| st.visible.get(i).copied().unwrap_or(true))
                .collect(),
            ChannelPolicy::All => (0..st.data.channels.len()).collect(),
            ChannelPolicy::EegOnly => st.data.channels.iter().enumerate()
                .filter(|(_, c)| c.kind == ChannelKind::Eeg)
                .map(|(i, _)| i)
                .collect(),
            ChannelPolicy::ElectrophysOnly => st.data.channels.iter().enumerate()
                .filter(|(_, c)| c.kind.is_electrophys())
                .map(|(i, _)| i)
                .collect(),
        };
        if !keep_idxs.is_empty() && keep_idxs.len() < st.data.channels.len() {
            let keep_set: HashSet<usize> = keep_idxs.into_iter().collect();
            let drop_set: HashSet<usize> = (0..st.data.channels.len())
                .filter(|i| !keep_set.contains(i))
                .collect();
            st.drop_indices(&drop_set);
        }
    }

    st.qc.sfreq_out = st.data.sfreq;
    st.qc.n_ch_out = st.data.channels.len();
    st.qc.duration_out_s = if st.data.sfreq > 0.0 {
        st.data.n_samples as f64 / st.data.sfreq as f64
    } else { 0.0 };

    Ok(PipelineOutput {
        data:         st.data,
        anns:         st.anns,
        meta:         st.meta,
        interp_names: st.interp_names,
        unrep_names:  st.unrep_names,
        qc:           st.qc,
    })
}

fn process_inner(
    recipe: &Recipe,
    rec:    &Recording,
    root:   &Path,
    opts:   &BatchOptions,
    cancel: &AtomicBool,
    qc:     &mut FileQc,
) -> Result<PathBuf, String> {
    if cancel.load(Ordering::Relaxed) {
        return Err("cancelled".into());
    }
    let out = output_path(root, &opts.layout, rec, &opts.pipeline, opts.format);
    if !opts.overwrite && out.is_file() {
        qc.skipped_existing = true;
        return Ok(out);
    }

    let source: Arc<dyn FiniteSource> = match rec.ext() {
        "bdf" | "edf" => Arc::new(
            crate::io::bdf::BdfReader::open(&rec.path).map_err(|e| e.to_string())?,
        ),
        "vhdr" => Arc::new(
            crate::io::brainvision::BrainVisionReader::open(&rec.path).map_err(|e| e.to_string())?,
        ),
        other => return Err(format!("unsupported format .{other}")),
    };
    let sc = rec.load_sidecars();
    let names = source.channel_names().to_vec();

    let mut edits = Edits::default();
    if !sc.channels.is_empty() { edits.seed_channels(&names, &sc.channels); }
    let init_anns = if let Some(events) = &sc.events {
        events.clone()
    } else {
        source.annotations()
    };
    let base_meta: Vec<ChannelMeta> = source.channel_meta()
        .map(<[_]>::to_vec)
        .unwrap_or_else(|| names.iter().map(|n| ChannelMeta::eeg(n)).collect());
    let (resolved_meta, bids_bad) = if sc.channels.is_empty() {
        (base_meta, Vec::new())
    } else {
        crate::io::bids::resolve_channel_meta(&names, &base_meta, &sc.channels)
    };
    let init_visible: Vec<bool> = match edits.visible_projection(names.len()) {
        Some(v) => {
            let vis_set: HashSet<usize> = v.into_iter().map(|(i, _)| i).collect();
            (0..names.len()).map(|i| vis_set.contains(&i)).collect()
        }
        None => vec![true; names.len()],
    };
    let electrodes = (!sc.electrodes.is_empty())
        .then(|| crate::topo::place_measured(&sc.electrodes));

    let pipe_out = execute_pipeline(
        &source,
        recipe,
        resolved_meta,
        init_visible,
        init_anns,
        bids_bad,
        electrodes.as_ref(),
        sc.eeg.power_line_frequency,
        opts.app_mains_hz,
        Some(cancel),
        None,
    )?;
    *qc = pipe_out.qc;

    if let Some(parent) = out.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    crate::io::writer::write(&out, &pipe_out.data, &pipe_out.anns).map_err(|e| e.to_string())?;

    if opts.write_sidecars {
        let _ = write_derivative_sidecars(
            &out, root, rec, &sc, &pipe_out.data, &pipe_out.anns, recipe,
            &pipe_out.interp_names, &pipe_out.unrep_names,
        );
    }

    Ok(out)
}

/// Calibration mode for [`asr_clean_scoped`] / [`asr_clean_in_memory`].
#[derive(Clone, Copy, Debug)]
pub(crate) enum AsrCalibMode {
    /// Automatic EEGLAB `clean_windows` selection across up to 300 s of the recording.
    AutoClean,
    /// User-specified manual `[start, end)` sample range.
    Manual { start: usize, end: usize },
}

/// Apply ZapLine / ZapLine-plus in place to the `eeg` source channels of `channels`,
/// leaving non-EEG channels completely untouched.  Shared with interactive `loader.rs`.
pub(crate) fn zapline_clean_scoped(
    channels: &mut [Vec<f32>],
    eeg:      &[usize],
    fs:       f64,
    spec:     super::edits::ZapLineSpec,
    progress: Option<&std::sync::atomic::AtomicU32>,
) -> Option<crate::dsp::ZapLineReport> {
    zapline_clean_scoped_cancel(channels, eeg, fs, spec, progress, None).flatten()
}

/// Cancellable variant of [`zapline_clean_scoped`]: returns `None` if cancelled,
/// `Some(None)` if skipped (disabled / < 3 EEG / above Nyquist), or `Some(Some(report))`.
pub(crate) fn zapline_clean_scoped_cancel(
    channels: &mut [Vec<f32>],
    eeg:      &[usize],
    fs:       f64,
    spec:     super::edits::ZapLineSpec,
    progress: Option<&std::sync::atomic::AtomicU32>,
    cancel:   Option<&AtomicBool>,
) -> Option<Option<crate::dsp::ZapLineReport>> {
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) { return None; }
    if !spec.enabled || eeg.len() < 3 || channels.is_empty() || fs <= 2.0 * spec.line_hz {
        return Some(None);
    }
    let rows: Vec<usize> = eeg.iter().copied().filter(|&c| c < channels.len()).collect();
    if rows.len() < 3 {
        return Some(None);
    }
    let eeg_f64: Vec<Vec<f64>> = rows.iter()
        .map(|&c| channels[c].iter().map(|&v| v as f64).collect())
        .collect();
    let cfg = crate::dsp::ZapLineConfig {
        line_hz:  spec.line_hz,
        n_remove: spec.n_remove,
        chunk_s:  if spec.adaptive { Some(30.0) } else { None },
        ..crate::dsp::ZapLineConfig::default()
    };
    let (cleaned, report) = crate::dsp::zapline_clean_with_cancel(&eeg_f64, fs, &cfg, progress, cancel)?;
    for (&c, clean_row) in rows.iter().zip(cleaned.iter()) {
        for (dst, &src) in channels[c].iter_mut().zip(clean_row.iter()) {
            *dst = src as f32;
        }
    }
    Some(Some(report))
}

#[cfg(test)]
pub(crate) fn eeg_indices(source: &Arc<dyn FiniteSource>, edits: &Edits) -> Vec<usize> {
    let base = source.channel_meta().map(<[_]>::to_vec)
        .unwrap_or_else(|| source.channel_names().iter()
            .map(|n| crate::signal::ChannelMeta::eeg(n)).collect());
    edits.effective_meta(&base).iter().enumerate()
        .filter(|(_, m)| m.kind == crate::signal::ChannelKind::Eeg)
        .map(|(i, _)| i)
        .collect()
}

fn auto_calib_ranges(total: usize, fs: f64) -> Vec<(usize, usize)> {
    let max_survey = (300.0 * fs) as usize;
    if total <= max_survey {
        return vec![(0, total)];
    }
    let n_blocks = 12usize;
    let blk_len = ((25.0 * fs) as usize).min(total / n_blocks).max(1);
    let stride = (total - blk_len) / (n_blocks - 1).max(1);
    (0..n_blocks).map(|k| {
        let s = (k * stride).min(total.saturating_sub(blk_len));
        (s, (s + blk_len).min(total))
    }).collect()
}

#[allow(clippy::too_many_arguments)]
fn asr_clean_rows(
    read_eeg:         &(impl Fn(usize, usize) -> Vec<Vec<f32>> + Sync),
    n_good:           usize,
    n_excluded_bad:   usize,
    n_excluded_other: usize,
    total:            usize,
    calib:            AsrCalibMode,
    fs:               f64,
    cutoff:           f64,
    metric:           crate::asr::AsrMetric,
    params:           crate::asr::AsrParams,
    progress:         Option<&std::sync::atomic::AtomicU32>,
    prog_range:       (u32, u32),
    cancel:           Option<&std::sync::atomic::AtomicBool>,
    on_progress:      Option<&(dyn Fn() + Sync)>,
) -> Option<(Option<Vec<Vec<f32>>>, crate::asr::AsrReport)> {
    let cancelled = || cancel.is_some_and(|c| c.load(Ordering::Relaxed));
    if cancelled() { return None; }

    let fallback_calib = match calib {
        AsrCalibMode::AutoClean => crate::asr::AsrCalibSummary::AutoClean {
            clean_s: 0.0, surveyed_s: (total as f64 / fs.max(1.0)).min(300.0),
        },
        AsrCalibMode::Manual { start, end } => crate::asr::AsrCalibSummary::Manual {
            start_s: start as f64 / fs.max(1.0), end_s: end as f64 / fs.max(1.0),
        },
    };
    if n_good < 2 {
        return Some((None, crate::asr::AsrReport {
            metric, n_eeg_cleaned: n_good, n_excluded_bad, n_excluded_other,
            calib: fallback_calib, windows_total: 0, windows_modified: 0,
            var_retained_pct: 100.0, calibrated: false,
            note: Some("Need ≥ 2 good scalp-EEG channels".into()),
        }));
    }

    let (p_lo, p_hi) = (prog_range.0.min(100), prog_range.1.min(100));
    let cal_done_pct = (p_lo + ((p_hi.saturating_sub(p_lo)) / 10).max(1)).min(p_hi);

    let (state_opt, calib_summary) = match calib {
        AsrCalibMode::AutoClean => {
            let ranges = auto_calib_ranges(total, fs);
            let mut blocks: Vec<Vec<Vec<f64>>> = Vec::with_capacity(ranges.len());
            for (a, b) in ranges {
                if cancelled() { return None; }
                let raw = read_eeg(a, b);
                blocks.push(raw.into_iter().map(|r| r.into_iter().map(|v| v as f64).collect()).collect());
            }
            match crate::asr::calibrate_auto_clean(&blocks, fs, cutoff, metric, cancel) {
                Some((st, clean_s, surveyed_s)) => (
                    Some(st),
                    crate::asr::AsrCalibSummary::AutoClean { clean_s, surveyed_s },
                ),
                None => {
                    if cancelled() { return None; }
                    (None, fallback_calib)
                }
            }
        }
        AsrCalibMode::Manual { start, end } => {
            let raw = read_eeg(start, end);
            let cal: Vec<Vec<f64>> = raw.into_iter()
                .map(|r| r.into_iter().map(|v| v as f64).collect())
                .collect();
            let st = crate::asr::calibrate_with_metric_cancel(&cal, fs, cutoff, metric, cancel);
            if st.is_none() && cancelled() { return None; }
            (st, fallback_calib)
        }
    };

    let Some(state) = state_opt else {
        return Some((None, crate::asr::AsrReport {
            metric, n_eeg_cleaned: n_good, n_excluded_bad, n_excluded_other,
            calib: calib_summary, windows_total: 0, windows_modified: 0,
            var_retained_pct: 100.0, calibrated: false,
            note: Some("Calibration failed — reference signal too flat or short".into()),
        }));
    };

    if let Some(pr) = progress { pr.store(cal_done_pct, Ordering::Relaxed); }
    if let Some(cb) = on_progress { cb(); }

    let (cleaned, stats) = crate::asr::clean_streaming_with_stats(
        &state, n_good, total, fs, params,
        |i0, i1| read_eeg(i0, i1),
        progress, (cal_done_pct, p_hi), cancel, on_progress,
    )?;

    let report = crate::asr::AsrReport {
        metric,
        n_eeg_cleaned: n_good,
        n_excluded_bad,
        n_excluded_other,
        calib: calib_summary,
        windows_total: stats.windows_total,
        windows_modified: stats.windows_modified,
        var_retained_pct: stats.var_retained_pct(),
        calibrated: true,
        note: None,
    };
    Some((Some(cleaned), report))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn asr_clean_scoped(
    source:           &Arc<dyn FiniteSource>,
    good_eeg:         &[usize],
    n_excluded_bad:   usize,
    n_excluded_other: usize,
    calib:            AsrCalibMode,
    fs:               f64,
    cutoff:           f64,
    metric:           crate::asr::AsrMetric,
    params:           crate::asr::AsrParams,
    progress:         Option<&std::sync::atomic::AtomicU32>,
    prog_range:       (u32, u32),
    cancel:           Option<&std::sync::atomic::AtomicBool>,
    on_progress:      Option<&(dyn Fn() + Sync)>,
) -> Option<(Vec<Vec<f32>>, crate::asr::AsrReport)> {
    let total = source.n_samples();
    let n     = source.channel_names().len();
    let all_eeg = good_eeg.len() == n;
    let reader = source.clone();
    let sel = good_eeg.to_vec();
    let read_eeg = move |i0: usize, i1: usize| -> Vec<Vec<f32>> {
        let all = reader.read_raw(i0, i1);
        if all_eeg { all } else { sel.iter().map(|&c| all[c].clone()).collect() }
    };
    let (cleaned_opt, report) = asr_clean_rows(
        &read_eeg, good_eeg.len(), n_excluded_bad, n_excluded_other,
        total, calib, fs, cutoff, metric, params, progress, prog_range, cancel, on_progress,
    )?;
    match cleaned_opt {
        Some(cleaned) if all_eeg => Some((cleaned, report)),
        Some(cleaned) => {
            let mut full = source.read_raw(0, total);
            crate::asr::scatter_cleaned(&mut full, good_eeg, &cleaned);
            Some((full, report))
        }
        None => Some((source.read_raw(0, total), report)),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn asr_clean_in_memory(
    mut full:         Vec<Vec<f32>>,
    good_eeg:         &[usize],
    n_excluded_bad:   usize,
    n_excluded_other: usize,
    calib:            AsrCalibMode,
    fs:               f64,
    cutoff:           f64,
    metric:           crate::asr::AsrMetric,
    params:           crate::asr::AsrParams,
    progress:         Option<&std::sync::atomic::AtomicU32>,
    prog_range:       (u32, u32),
    cancel:           Option<&std::sync::atomic::AtomicBool>,
    on_progress:      Option<&(dyn Fn() + Sync)>,
) -> Option<(Vec<Vec<f32>>, crate::asr::AsrReport)> {
    let total = full.first().map_or(0, Vec::len);
    let read_eeg = |i0: usize, i1: usize| -> Vec<Vec<f32>> {
        good_eeg.iter().map(|&c| full[c][i0..i1].to_vec()).collect()
    };
    let (cleaned_opt, report) = asr_clean_rows(
        &read_eeg, good_eeg.len(), n_excluded_bad, n_excluded_other,
        total, calib, fs, cutoff, metric, params, progress, prog_range, cancel, on_progress,
    )?;
    if let Some(cleaned) = cleaned_opt {
        crate::asr::scatter_cleaned(&mut full, good_eeg, &cleaned);
    }
    Some((full, report))
}

// ── Output Paths, Sidecars & Provenance ──────────────────────────────────────

pub(crate) fn provenance_dir(root: &Path, layout: &OutputLayout, pipeline: &str) -> PathBuf {
    match layout {
        OutputLayout::Derivatives => root.join("derivatives").join(pipeline),
        OutputLayout::Flat(folder) => folder.clone(),
    }
}

fn output_path(
    root:     &Path,
    layout:   &OutputLayout,
    rec:      &Recording,
    pipeline: &str,
    format:   BatchFormat,
) -> PathBuf {
    let ext = format.ext();
    match layout {
        OutputLayout::Derivatives => {
            let e = &rec.entities;
            let mut dir = root.join("derivatives").join(pipeline);
            if let Some(sub) = &e.sub { dir.push(format!("sub-{sub}")); }
            if let Some(ses) = &e.ses { dir.push(format!("ses-{ses}")); }
            dir.push("eeg");
            dir.join(format!("{}_desc-{pipeline}_eeg.{ext}", entity_stem(e)))
        }
        OutputLayout::Flat(folder) => {
            let stem = Path::new(rec.file_name()).file_stem()
                .and_then(|s| s.to_str()).unwrap_or("recording");
            folder.join(format!("{stem}_desc-{pipeline}.{ext}"))
        }
    }
}

/// Reassemble all BIDS entities (`sub..split`) into a filename stem.
fn entity_stem(e: &Entities) -> String {
    let mut parts = Vec::new();
    for (k, v) in [
        ("sub", &e.sub), ("ses", &e.ses), ("task", &e.task), ("acq", &e.acq),
        ("run", &e.run), ("recording", &e.recording), ("space", &e.space), ("split", &e.split),
    ] {
        if let Some(val) = v { parts.push(format!("{k}-{val}")); }
    }
    if parts.is_empty() { parts.push("recording".to_string()); }
    parts.join("_")
}

/// A BIDS-safe label (alphanumeric only) for the pipeline `desc-`/derivatives slug.
pub(crate) fn sanitize(label: &str) -> String {
    let s: String = label.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
    if s.is_empty() { "phasic".to_string() } else { s }
}

/// Write dataset-level provenance: `dataset_description.json` (BIDS Derivatives 1.8+),
/// `recipe.json`, and `methods.txt`.
fn write_provenance(root: &Path, layout: &OutputLayout, pipeline: &str, recipe: &Recipe) -> Result<(), String> {
    let dir = provenance_dir(root, layout, pipeline);
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    if matches!(layout, OutputLayout::Derivatives) {
        let dd = serde_json::json!({
            "Name": pipeline,
            "BIDSVersion": "1.8.0",
            "DatasetType": "derivative",
            "GeneratedBy": [{
                "Name": "Phasic",
                "Version": env!("CARGO_PKG_VERSION"),
                "Description": if recipe.description.is_empty() {
                    format!("Reproducible EEG preprocessing recipe: {}", recipe.name)
                } else {
                    recipe.description.clone()
                },
            }],
            "SourceDatasets": [{ "URL": root.file_name().and_then(|n| n.to_str()).unwrap_or("raw") }],
        });
        let json = serde_json::to_string_pretty(&dd).map_err(|e| e.to_string())?;
        std::fs::write(dir.join("dataset_description.json"), json).map_err(|e| e.to_string())?;
    }
    let recipe_json = serde_json::to_string_pretty(recipe).map_err(|e| e.to_string())?;
    std::fs::write(dir.join("recipe.json"), recipe_json).map_err(|e| e.to_string())?;
    std::fs::write(dir.join("methods.txt"), recipe.methods_text()).map_err(|e| e.to_string())?;
    Ok(())
}

/// Write BIDS Derivatives 1.8+ companion sidecars (`_eeg.json`, `_channels.tsv`,
/// `_events.tsv`) alongside a processed output recording.
#[allow(clippy::too_many_arguments)]
fn write_derivative_sidecars(
    out_path:     &Path,
    root:         &Path,
    rec:          &Recording,
    sc:           &crate::io::bids::Sidecars,
    data:         &crate::io::ExportData,
    anns:         &[crate::io::Annotation],
    recipe:       &Recipe,
    interp_names: &HashSet<String>,
    unrep_names:  &HashSet<String>,
) -> Result<(), String> {
    let dir = out_path.parent().ok_or_else(|| "missing output dir".to_string())?;
    let stem = out_path.file_stem().and_then(|s| s.to_str()).unwrap_or("recording");
    let prefix = stem.strip_suffix("_eeg").unwrap_or(stem);

    // 1. `_eeg.json`
    let mut n_eeg = 0usize;
    let mut n_eog = 0usize;
    let mut n_ecg = 0usize;
    let mut n_emg = 0usize;
    let mut n_misc = 0usize;
    for ch in &data.channels {
        match ch.kind {
            ChannelKind::Eeg => n_eeg += 1,
            ChannelKind::Eog => n_eog += 1,
            ChannelKind::Ecg => n_ecg += 1,
            ChannelKind::Emg => n_emg += 1,
            _                => n_misc += 1,
        }
    }
    let last_montage = recipe.steps.iter().rev().find_map(|s| match &s.kind {
        StepKind::Montage(m) if s.enabled => Some(m),
        _ => None,
    });
    let ref_desc = match last_montage {
        Some(m) => m.short_label(),
        None    => sc.eeg.eeg_reference.clone().unwrap_or_else(|| "n/a".into()),
    };
    let rel_src = rec.path.strip_prefix(root)
        .map(|p| format!("bids:raw:{}", p.to_string_lossy().replace('\\', "/")))
        .unwrap_or_else(|_| rec.file_name().to_string());
    let dur_s = if data.sfreq > 0.0 { data.n_samples as f64 / data.sfreq as f64 } else { 0.0 };
    let eeg_json = serde_json::json!({
        "TaskName": sc.eeg.task_name.as_deref().or(rec.entities.task.as_deref()).unwrap_or("n/a"),
        "SamplingFrequency": data.sfreq,
        "PowerLineFrequency": sc.eeg.power_line_frequency.map(|v| serde_json::json!(v)).unwrap_or_else(|| serde_json::json!("n/a")),
        "EEGReference": ref_desc,
        "Manufacturer": sc.eeg.manufacturer.as_deref().unwrap_or("n/a"),
        "RecordingDuration": dur_s,
        "RecordingType": "continuous",
        "EEGChannelCount": n_eeg,
        "EOGChannelCount": n_eog,
        "ECGChannelCount": n_ecg,
        "EMGChannelCount": n_emg,
        "MiscChannelCount": n_misc,
        "Sources": [rel_src],
        "SoftwareFilters": {
            "PhasicRecipe": {
                "Name": recipe.name,
                "ActiveStages": recipe.pipeline_chips(),
            }
        }
    });
    let json_txt = serde_json::to_string_pretty(&eeg_json).map_err(|e| e.to_string())?;
    std::fs::write(dir.join(format!("{prefix}_eeg.json")), json_txt).map_err(|e| e.to_string())?;

    // 2. `_channels.tsv`
    let mut ch_tsv = String::from("name\ttype\tunits\tsampling_frequency\tstatus\tstatus_description\n");
    for ch in &data.channels {
        let kind_str = match ch.kind {
            ChannelKind::Eeg   => "EEG",
            ChannelKind::Eog   => "EOG",
            ChannelKind::Ecg   => "ECG",
            ChannelKind::Emg   => "EMG",
            ChannelKind::Resp  => "RESP",
            ChannelKind::Ppg   => "PPG",
            ChannelKind::Eda   => "EDA",
            ChannelKind::Audio => "AUDIO",
            _                  => "MISC",
        };
        let unit_str = if ch.unit.is_empty() { "n/a" } else { ch.unit.as_str() };
        let (status, desc) = if unrep_names.contains(&ch.name) {
            ("bad", "uninterpolated")
        } else if interp_names.contains(&ch.name) {
            ("good", "interpolated")
        } else {
            ("good", "n/a")
        };
        ch_tsv.push_str(&format!(
            "{}\t{}\t{}\t{:.4}\t{}\t{}\n",
            ch.name, kind_str, unit_str, data.sfreq, status, desc,
        ));
    }
    std::fs::write(dir.join(format!("{prefix}_channels.tsv")), ch_tsv).map_err(|e| e.to_string())?;

    // 3. `_events.tsv` (when non-empty)
    if !anns.is_empty() {
        let mut ev_tsv = String::from("onset\tduration\ttrial_type\n");
        for a in anns {
            let txt = a.text.replace(['\t', '\r', '\n'], " ");
            ev_tsv.push_str(&format!("{:.6}\t{:.6}\t{}\n", a.onset_s, a.duration_s, txt));
        }
        std::fs::write(dir.join(format!("{prefix}_events.tsv")), ev_tsv).map_err(|e| e.to_string())?;
    }

    Ok(())
}

/// Write a deterministic per-recording QC report (`batch_qc.tsv`).
fn write_batch_qc(dir: &Path, statuses: &[FileStatus]) -> Result<PathBuf, String> {
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let mut rows: Vec<&FileStatus> = statuses.iter().collect();
    rows.sort_by(|a, b| crate::io::bids::natural_cmp(&a.name, &b.name));

    let mut out = String::from(
        "recording\tstatus\tsfreq_in\tsfreq_out\tduration_s\tduration_out_s\tearly_resampled\tn_ch_in\tn_ch_out\tn_eeg\t\
         bad_bids\tbad_auto\tbad_interp\tbad_unrepaired\tbad_segments\tzapline_removed\tzapline_snr_before_db\t\
         zapline_snr_after_db\tasr_calibrated\tasr_clean_s\tasr_modified_pct\tasr_var_retained_pct\t\
         ica_rejected\tica_var_removed_pct\twarnings\telapsed_s\toutput_path\terror\n"
    );
    let opt_u = |v: Option<usize>| v.map_or("n/a".into(), |x| x.to_string());
    let opt_f = |v: Option<f64>| v.map_or("n/a".into(), |x| format!("{x:.2}"));
    let opt_b = |v: Option<bool>| -> &'static str {
        v.map_or("n/a", |x| if x { "true" } else { "false" })
    };
    for s in rows {
        let status = match &s.result {
            Ok(_) if s.qc.skipped_existing => "skipped",
            Ok(_) if !s.qc.warnings.is_empty() => "warn",
            Ok(_) => "ok",
            Err(_) => "failed",
        };
        let path_str = s.result.as_ref().map(|p| p.display().to_string()).unwrap_or_else(|_| "n/a".into());
        let err_str = s.result.as_ref().err().cloned().unwrap_or_else(|| "n/a".into())
            .replace(['\t', '\r', '\n'], " ");
        let warns = if s.qc.warnings.is_empty() {
            "n/a".to_string()
        } else {
            s.qc.warnings.join("; ").replace(['\t', '\r', '\n'], " ")
        };
        out.push_str(&format!(
            "{}\t{}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.3}\t{}\t{}\n",
            s.name, status, s.qc.sfreq_in, s.qc.sfreq_out, s.qc.duration_s, s.qc.duration_out_s,
            if s.qc.early_resampled { "true" } else { "false" },
            s.qc.n_ch_in, s.qc.n_ch_out, s.qc.n_eeg,
            s.qc.bad_bids, s.qc.bad_auto, s.qc.bad_interp, s.qc.bad_unrepaired, s.qc.bad_segments,
            opt_u(s.qc.zapline_removed), opt_f(s.qc.zapline_snr_before), opt_f(s.qc.zapline_snr_after),
            opt_b(s.qc.asr_calibrated), opt_f(s.qc.asr_clean_s), opt_f(s.qc.asr_modified_pct),
            opt_f(s.qc.asr_var_retained_pct), opt_u(s.qc.ica_rejected), opt_f(s.qc.ica_var_removed_pct),
            warns, s.qc.elapsed_s, path_str, err_str,
        ));
    }
    let path = dir.join("batch_qc.tsv");
    std::fs::write(&path, out).map_err(|e| e.to_string())?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::bids::SidecarPaths;
    use crate::io::{Annotation, BdfEncoding, ExportChannel, ExportData, SignalSource};
    use crate::recipe::RecipeMontage;

    fn rec(entities: Entities, file: &str) -> Recording {
        Recording { path: PathBuf::from(file), entities, sidecars: SidecarPaths::default() }
    }

    fn default_opts(layout: OutputLayout, pipeline: &str) -> BatchOptions {
        BatchOptions {
            layout,
            pipeline: pipeline.into(),
            format: BatchFormat::Bdf,
            overwrite: true,
            write_sidecars: true,
            max_workers: Some(1),
            app_mains_hz: 50.0,
        }
    }

    #[test]
    fn derivatives_path_nests_by_subject_and_session() {
        let e = Entities {
            sub: Some("01".into()), ses: Some("test".into()),
            task: Some("rest".into()), run: Some("2".into()),
            suffix: Some("eeg".into()), ext: Some("bdf".into()), ..Entities::default()
        };
        let out = output_path(Path::new("/data/ds"), &OutputLayout::Derivatives,
            &rec(e, "sub-01_ses-test_task-rest_run-2_eeg.bdf"), "clean", BatchFormat::Bdf);
        assert_eq!(out, PathBuf::from(
            "/data/ds/derivatives/clean/sub-01/ses-test/eeg/sub-01_ses-test_task-rest_run-2_desc-clean_eeg.bdf"));
    }

    #[test]
    fn derivatives_path_preserves_recording_and_split_and_format() {
        let e = Entities {
            sub: Some("05".into()), recording: Some("a".into()), split: Some("01".into()),
            suffix: Some("eeg".into()), ext: Some("vhdr".into()), ..Entities::default()
        };
        let out = output_path(Path::new("/root"), &OutputLayout::Derivatives,
            &rec(e, "sub-05_recording-a_split-01_eeg.vhdr"), "p1", BatchFormat::BrainVision);
        assert_eq!(out, PathBuf::from(
            "/root/derivatives/p1/sub-05/eeg/sub-05_recording-a_split-01_desc-p1_eeg.vhdr"));
    }

    #[test]
    fn flat_path_uses_source_stem_and_chosen_ext() {
        let e = Entities { sub: Some("01".into()), ext: Some("edf".into()), ..Entities::default() };
        let out = output_path(Path::new("/ignored"), &OutputLayout::Flat(PathBuf::from("/out")),
            &rec(e, "sub-01_task-rest_eeg.edf"), "clean", BatchFormat::Bdf);
        assert_eq!(out, PathBuf::from("/out/sub-01_task-rest_eeg_desc-clean.bdf"));
    }

    #[test]
    fn sanitize_strips_delimiters_and_falls_back() {
        assert_eq!(sanitize("My Recipe v2!"), "MyRecipev2");
        assert_eq!(sanitize("___"), "phasic");
        assert_eq!(sanitize(""), "phasic");
    }

    #[test]
    fn entity_stem_falls_back_when_empty() {
        assert_eq!(entity_stem(&Entities::default()), "recording");
    }

    fn write_synthetic_bdf(path: &Path, n_ch: usize, n_samp: usize) {
        let enc = BdfEncoding { phys_min: -1000.0, phys_max: 1000.0,
                                dig_min: -8_388_608, dig_max: 8_388_607 };
        let channels = (0..n_ch).map(|c| {
            let samples = (0..n_samp).map(|i| ((i as f32) * 0.5).sin() * 100.0 + c as f32 * 10.0).collect();
            ExportChannel { name: format!("C{c}"), unit: "uV".into(), kind: Default::default(),
                            samples, bdf: Some(enc) }
        }).collect();
        let data = ExportData { channels, sfreq: 100.0, samples_per_record: 100,
                                record_duration_s: 1.0, start: None, n_samples: n_samp };
        crate::io::writer::write(path, &data, &[]).expect("write synthetic bdf");
    }

    fn bdf_recording(path: &Path) -> Recording {
        let e = Entities { sub: Some("01".into()), task: Some("rest".into()),
                           suffix: Some("eeg".into()), ext: Some("bdf".into()), ..Entities::default() };
        rec(e, path.to_str().unwrap())
    }

    #[test]
    fn asr_scopes_to_eeg_and_passes_non_eeg_through() {
        let enc = BdfEncoding { phys_min: -1000.0, phys_max: 1000.0,
                                dig_min: -8_388_608, dig_max: 8_388_607 };
        let n = 400usize;
        let eeg_samples: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.4).sin() * 50.0).collect();
        let spo2_samples: Vec<f32> = (0..n).map(|i| 95.0 + ((i as f32) * 0.1).sin() * 2.0).collect();
        let channels = vec![
            ExportChannel { name: "C3".into(),   unit: "uV".into(), kind: Default::default(),
                            samples: eeg_samples, bdf: Some(enc) },
            ExportChannel { name: "SpO2".into(), unit: "%".into(),  kind: Default::default(),
                            samples: spo2_samples, bdf: Some(enc) },
        ];
        let data = ExportData { channels, sfreq: 100.0, samples_per_record: 100,
                                record_duration_s: 1.0, start: None, n_samples: n };
        let path = std::env::temp_dir().join(format!("phasic_asr_scope_{}.bdf", std::process::id()));
        crate::io::writer::write(&path, &data, &[]).expect("write bdf");

        let reader: Arc<dyn FiniteSource> =
            Arc::new(crate::io::bdf::BdfReader::open(&path).expect("open bdf"));
        let edits = Edits::default();
        assert_eq!(eeg_indices(&reader, &edits), vec![0]);

        let total = reader.n_samples();
        let orig  = reader.read_raw(0, total);
        let (out, rep) = asr_clean_scoped(
            &reader, &[0], 0, 1,
            AsrCalibMode::Manual { start: 0, end: total }, 100.0, 20.0,
            crate::asr::AsrMetric::Euclidean,
            crate::asr::AsrParams::default(), None, (0, 100), None, None,
        ).expect("not cancelled");
        let _ = std::fs::remove_file(&path);

        assert!(!rep.calibrated);
        assert_eq!(out.len(), 2);
        assert_eq!(out[1], orig[1]);
    }

    #[test]
    fn asr_excludes_flagged_bad_channels_and_runs_after_zapline() {
        let enc = BdfEncoding { phys_min: -5000.0, phys_max: 5000.0,
                                dig_min: -8_388_608, dig_max: 8_388_607 };
        let fs = 200.0_f64;
        let n = 4000usize;
        let mut channels = Vec::new();
        for (c, name) in ["Fp1", "Fp2", "C3", "C4", "O1"].iter().enumerate() {
            let mut s: Vec<f32> = (0..n).map(|i| {
                let t = i as f64 / fs;
                let eeg = 15.0 * (2.0 * std::f64::consts::PI * (8.0 + c as f64) * t).sin()
                    + 40.0 * (2.0 * std::f64::consts::PI * 50.0 * t).sin();
                eeg as f32
            }).collect();
            if c == 4 {
                for (i, v) in s.iter_mut().enumerate() {
                    if i % 37 < 5 { *v += 1500.0; }
                }
            }
            channels.push(ExportChannel {
                name: (*name).into(), unit: "uV".into(), kind: Default::default(),
                samples: s, bdf: Some(enc),
            });
        }
        let data = ExportData {
            channels, sfreq: fs as f32, samples_per_record: 200,
            record_duration_s: 1.0, start: None, n_samples: n,
        };
        let path = std::env::temp_dir().join(format!("phasic_asr_bad_zap_{}.bdf", std::process::id()));
        crate::io::writer::write(&path, &data, &[]).expect("write bdf");
        let reader: Arc<dyn FiniteSource> =
            Arc::new(crate::io::bdf::BdfReader::open(&path).expect("open bdf"));
        let orig = reader.read_raw(0, n);

        let mut recipe = Recipe::default();
        recipe.add_step(StepKind::DetectBadChannels(crate::recipe::DetectBadStep {
            source: BadChannelSource::BidsOnly,
            ..Default::default()
        }));
        recipe.add_step(StepKind::ZapLine(crate::recipe::ZapLineStep {
            enabled: true,
            line_mode: crate::recipe::LineFreqMode::Fixed(50.0),
            adaptive: false,
            n_remove: Some(1),
        }));
        recipe.add_step(StepKind::Asr(super::super::edits::AsrSpec {
            enabled: true,
            cutoff: 20.0,
            ..Default::default()
        }));
        let init_meta: Vec<ChannelMeta> = reader.channel_names().iter().map(|n| ChannelMeta::eeg(n)).collect();
        let out = execute_pipeline(
            &reader, &recipe, init_meta, vec![true; 5], Vec::new(), vec![4],
            None, Some(50.0), 50.0, None, None,
        ).expect("ok");
        let _ = std::fs::remove_file(&path);

        assert_eq!(out.data.channels[4].samples, orig[4]);
        let rms_in: f64 = orig[0].iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
        let rms_out: f64 = out.data.channels[0].samples.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
        assert!(rms_out < 0.7 * rms_in);
    }

    #[test]
    fn process_inner_filters_and_montages_end_to_end() {
        let src = std::env::temp_dir().join(format!("phasic_batch_src_{}.bdf", std::process::id()));
        write_synthetic_bdf(&src, 3, 300);
        let out_dir = std::env::temp_dir().join(format!("phasic_batch_out_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&out_dir);

        let mut recipe = Recipe::default();
        recipe.add_step(StepKind::Montage(RecipeMontage::Average));
        recipe.add_step(StepKind::Filters(crate::recipe::FilterStep {
            filters: vec![crate::dsp::FilterSpec::new(
                crate::dsp::FilterKind::HighPass { cutoff_hz: 1.0, order: 4 },
            )],
            ..Default::default()
        }));
        let opts = default_opts(OutputLayout::Flat(out_dir.clone()), "clean");
        let cancel = AtomicBool::new(false);
        let mut qc = FileQc::default();
        let out = process_inner(&recipe, &bdf_recording(&src), Path::new("/ignored"), &opts, &cancel, &mut qc)
            .expect("pipeline runs");

        assert!(out.exists());
        let reader = crate::io::bdf::BdfReader::open(&out).expect("reopen output");
        assert_eq!(SignalSource::channel_names(&reader).len(), 3);
        assert_eq!(SignalSource::n_samples(&reader), 300);
        let raw = reader.read_raw(0, 300);
        assert!(raw.iter().all(|ch| ch.iter().all(|v| v.is_finite())));

        let _ = std::fs::remove_file(&src);
        let _ = std::fs::remove_dir_all(&out_dir);
    }

    #[test]
    fn batch_processes_brainvision_writes_sidecars_qc_and_skips_existing() {
        let dir = std::env::temp_dir().join(format!("phasic_batch_bv_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let eeg_dir = dir.join("sub-01/eeg");
        std::fs::create_dir_all(&eeg_dir).unwrap();
        let vhdr = eeg_dir.join("sub-01_task-rest_eeg.vhdr");

        let data = ExportData {
            channels: vec![
                ExportChannel { name: "Fp1".into(), unit: "uV".into(), kind: ChannelKind::Eeg,
                                samples: vec![10.0; 200], bdf: None },
                ExportChannel { name: "Cz".into(),  unit: "uV".into(), kind: ChannelKind::Eeg,
                                samples: vec![20.0; 200], bdf: None },
            ],
            sfreq: 100.0, samples_per_record: 0, record_duration_s: 0.0, start: None, n_samples: 200,
        };
        let anns = vec![Annotation { onset_s: 0.5, duration_s: 0.1, text: "stim".into() }];
        crate::io::brainvision::write(&vhdr, &data, &anns).unwrap();

        let rec_bv = Recording {
            path: vhdr.clone(),
            entities: Entities::parse("sub-01_task-rest_eeg.vhdr"),
            sidecars: SidecarPaths::default(),
        };
        let mut recipe = Recipe { name: "BV test".into(), ..Recipe::default() };
        recipe.add_step(StepKind::Montage(RecipeMontage::Average));
        let opts = BatchOptions {
            layout: OutputLayout::Derivatives,
            pipeline: "bvclean".into(),
            format: BatchFormat::BrainVision,
            overwrite: false,
            write_sidecars: true,
            max_workers: Some(1),
            app_mains_hz: 50.0,
        };
        let (tx, rx) = std::sync::mpsc::channel();
        run(recipe.clone(), vec![rec_bv.clone()], dir.clone(), opts.clone(), Arc::new(AtomicBool::new(false)), tx);

        let mut oks = 0;
        let mut qc_file = None;
        for msg in rx {
            match msg {
                BatchMsg::File { status } => if status.result.is_ok() { oks += 1; },
                BatchMsg::Done { qc_path, .. } => qc_file = qc_path,
                _ => {}
            }
        }
        assert_eq!(oks, 1, "BrainVision .vhdr must process cleanly in batch");
        let deriv = dir.join("derivatives/bvclean");
        assert!(deriv.join("dataset_description.json").exists());
        assert!(deriv.join("recipe.json").exists());
        assert!(deriv.join("methods.txt").exists());
        assert!(qc_file.as_ref().is_some_and(|p| p.exists()), "batch_qc.tsv must be written");
        let out_eeg = deriv.join("sub-01/eeg");
        assert!(out_eeg.join("sub-01_task-rest_desc-bvclean_eeg.vhdr").exists());
        assert!(out_eeg.join("sub-01_task-rest_desc-bvclean_eeg.json").exists());
        assert!(out_eeg.join("sub-01_task-rest_desc-bvclean_channels.tsv").exists());
        assert!(out_eeg.join("sub-01_task-rest_desc-bvclean_events.tsv").exists());

        // Second run with overwrite=false must skip existing output cleanly.
        let (tx2, rx2) = std::sync::mpsc::channel();
        run(recipe, vec![rec_bv], dir.clone(), opts, Arc::new(AtomicBool::new(false)), tx2);
        let skipped = rx2.into_iter().any(|m| matches!(m, BatchMsg::File { status } if status.qc.skipped_existing));
        assert!(skipped, "overwrite=false must skip existing outputs");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn run_processes_all_recordings_and_writes_provenance() {
        let src = std::env::temp_dir().join(format!("phasic_batch_run_src_{}.bdf", std::process::id()));
        write_synthetic_bdf(&src, 2, 200);
        let out_dir = std::env::temp_dir().join(format!("phasic_batch_run_out_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&out_dir);

        let mut recipe = Recipe::default();
        recipe.add_step(StepKind::Filters(crate::recipe::FilterStep {
            filters: vec![crate::dsp::FilterSpec::new(
                crate::dsp::FilterKind::LowPass { cutoff_hz: 30.0, order: 4 },
            )],
            ..Default::default()
        }));
        let opts = default_opts(OutputLayout::Flat(out_dir.clone()), "clean");
        let (tx, rx) = std::sync::mpsc::channel();
        run(recipe, vec![bdf_recording(&src)], PathBuf::from("/ignored"), opts, Arc::new(AtomicBool::new(false)), tx);

        let mut total = None;
        let mut oks = 0;
        let mut done = false;
        for msg in rx {
            match msg {
                BatchMsg::Started { total: t } => total = Some(t),
                BatchMsg::File { status } => if status.result.is_ok() { oks += 1; },
                BatchMsg::Done { .. } => done = true,
            }
        }
        assert_eq!(total, Some(1));
        assert_eq!(oks, 1);
        assert!(done);
        assert!(out_dir.join("recipe.json").exists());
        assert!(out_dir.join("methods.txt").exists());
        assert!(out_dir.join("batch_qc.tsv").exists());

        let _ = std::fs::remove_file(&src);
        let _ = std::fs::remove_dir_all(&out_dir);
    }

    #[test]
    fn batch_v3_channel_setup_multimodal_early_resample_detrend_trim_and_bad_segments() {
        use crate::recipe::*;
        let pid = std::process::id();
        let src = std::env::temp_dir().join(format!("phasic_batch_v3_{pid}.bdf"));
        let out_dir = std::env::temp_dir().join(format!("phasic_batch_v3_out_{pid}"));
        let _ = std::fs::create_dir_all(&out_dir);

        let sf = 200.0_f32;
        let n = 1200usize;
        let mut fp1: Vec<f32> = (0..n)
            .map(|i| 1000.0 + 10.0 * (2.0 * std::f32::consts::PI * 5.0 * i as f32 / sf).sin())
            .collect();
        fp1[640] += 600.0; // t = 3.2 s spike
        let exg1: Vec<f32> = (0..n).map(|i| 20.0 + (i as f32 * 0.05).sin() * 10.0).collect();
        let exg2: Vec<f32> = (0..n).map(|i| 5.0 + (i as f32 * 0.05).sin() * 2.0).collect();
        let status = vec![2048.0_f32; n];
        let export = ExportData {
            channels: vec![
                ExportChannel { name: "Fp1".into(), unit: "uV".into(), kind: ChannelKind::Eeg, samples: fp1, bdf: None },
                ExportChannel { name: "EXG1".into(), unit: "uV".into(), kind: ChannelKind::Misc, samples: exg1, bdf: None },
                ExportChannel { name: "EXG2".into(), unit: "uV".into(), kind: ChannelKind::Misc, samples: exg2, bdf: None },
                ExportChannel { name: "Status".into(), unit: "".into(), kind: ChannelKind::Misc, samples: status, bdf: None },
            ],
            sfreq: sf, samples_per_record: 200, record_duration_s: 1.0, start: None, n_samples: n,
        };
        let anns = vec![Annotation { onset_s: 2.0, duration_s: 0.0, text: "stim".into() }];
        crate::io::writer::write(&src, &export, &anns).expect("write v3 test bdf");

        let mut recipe = Recipe::default();
        let mut cs = ChannelSetupStep::default();
        cs.retype.push(RetypeRule { pattern: "EXG*".into(), kind: ChannelKind::Eog });
        cs.derive_bipolar.push(VirtualBipolar {
            name: "HEOG".into(), pos: "EXG1".into(), neg: "EXG2".into(), kind: ChannelKind::Eog,
        });
        cs.drop.push("EXG2".into());
        recipe.add_step(StepKind::ChannelSetup(cs));
        recipe.add_step(StepKind::Resample(ResampleStep { target_hz: 100.0 }));
        recipe.add_step(StepKind::Detrend(DetrendStep {
            mode: crate::dsp::DetrendMode::Mean,
            scope: crate::dsp::FilterScope::Eeg,
        }));
        recipe.add_step(StepKind::BadSegments(BadSegmentStep {
            enabled: true,
            ptp_max_uv: Some(200.0),
            flat_min_uv: None,
            window_s: 1.0,
            pad_s: 0.1,
            min_bad_ch: 1,
            action: BadSegmentAction::AnnotateOnly,
        }));
        recipe.add_step(StepKind::Normalize(NormalizeStep {
            mode: crate::io::Normalize::ZScore,
            scope: crate::dsp::FilterScope::Eeg,
            clamp: None,
        }));
        recipe.add_step(StepKind::Trim(TrimMode::Edge { start_s: 1.0, end_s: 1.0 }));
        recipe.output.channel_policy = ChannelPolicy::All;

        let mut opts = default_opts(OutputLayout::Flat(out_dir.clone()), "v3");
        opts.format = BatchFormat::BrainVision;
        let cancel = AtomicBool::new(false);
        let mut qc = FileQc::default();
        let out = process_inner(&recipe, &bdf_recording(&src), Path::new("/ignored"), &opts, &cancel, &mut qc)
            .expect("v3 batch pipeline runs");

        assert!(qc.early_resampled);
        assert!((qc.sfreq_out - 100.0).abs() < 0.5);
        assert_eq!(qc.bad_segments, 1, "expected 1 BAD_amp span at t=3.2 s");
        assert!((qc.duration_out_s - 4.0).abs() < 0.15, "expected ~4.0 s after 1s+1s edge trim, got {}", qc.duration_out_s);

        let bv = crate::io::brainvision::BrainVisionReader::open(&out).expect("reopen vhdr");
        let ch_names = bv.channel_names();
        assert!(ch_names.contains(&"HEOG".to_string()), "virtual bipolar HEOG must be present: {ch_names:?}");
        assert!(!ch_names.contains(&"EXG2".to_string()), "dropped EXG2 must be absent: {ch_names:?}");
        let st_idx = ch_names.iter().position(|n| n == "Status").unwrap();
        let st_vals = bv.read_raw(0, 20)[st_idx].clone();
        assert!((st_vals[5] - 2048.0).abs() < 5.0, "Status trigger must remain ~2048, got {}", st_vals[5]);

        let out_anns = bv.annotations();
        assert!(out_anns.iter().any(|a| a.text.contains("stim") && (a.onset_s - 1.0).abs() < 0.05),
                "stim must shift to 1.0 s: {out_anns:?}");
        assert!(out_anns.iter().any(|a| a.text.contains("BAD_amp")),
                "BAD_amp annotation must be written: {out_anns:?}");

        let _ = std::fs::remove_file(&src);
        let _ = std::fs::remove_dir_all(&out_dir);
    }

    #[test]
    fn batch_v4_multi_pass_car_to_csd_and_split_filters() {
        use crate::recipe::*;
        let fs = 200.0_f32;
        let n = 800usize;
        let ch_names = ["Fp1", "Fp2", "C3", "C4", "O1", "O2"];
        let channels: Vec<ExportChannel> = ch_names.iter().enumerate().map(|(c, &nm)| {
            let samples: Vec<f32> = (0..n).map(|i| {
                let t = i as f32 / fs;
                // DC + 10 Hz alpha + 60 Hz high-freq
                500.0
                    + 20.0 * (2.0 * std::f32::consts::PI * 10.0 * t + c as f32 * 0.4).sin()
                    + 15.0 * (2.0 * std::f32::consts::PI * 60.0 * t).sin()
            }).collect();
            ExportChannel { name: nm.into(), unit: "uV".into(), kind: ChannelKind::Eeg, samples, bdf: None }
        }).collect();
        let meta: Vec<ChannelMeta> = ch_names.iter().map(|nm| ChannelMeta::eeg(nm)).collect();
        let export = ExportData {
            channels, sfreq: fs, samples_per_record: 0, record_duration_s: 0.0, start: None, n_samples: n,
        };
        let src: Arc<dyn FiniteSource> = Arc::new(crate::io::mem::BakedSource::new(export, Vec::new(), meta.clone()));

        // Multi-pass pipeline: HP 1 Hz -> CAR -> CSD -> LP 30 Hz.
        let mut recipe = Recipe::default();
        recipe.add_step(StepKind::Filters(FilterStep {
            filters: vec![crate::dsp::FilterSpec::new(crate::dsp::FilterKind::HighPass { cutoff_hz: 1.0, order: 4 })],
            ..Default::default()
        }));
        recipe.add_step(StepKind::Montage(RecipeMontage::Average));
        recipe.add_step(StepKind::Montage(RecipeMontage::csd_default()));
        recipe.add_step(StepKind::Filters(FilterStep {
            filters: vec![crate::dsp::FilterSpec::new(crate::dsp::FilterKind::LowPass { cutoff_hz: 30.0, order: 4 })],
            ..Default::default()
        }));
        assert!(!recipe.is_live_compatible(), "2x Filters + 2x Montage must require baking");

        let out = execute_pipeline(&src, &recipe, meta, vec![true; 6], Vec::new(), Vec::new(), None, None, 50.0, None, None)
            .expect("multi-pass pipeline runs");
        assert_eq!(out.data.channels.len(), 6);
        assert!(out.data.channels.iter().all(|c| c.unit == "uV/m2"), "CSD must set uV/m2 units");
        assert!(out.data.channels.iter().all(|c| c.samples.iter().all(|v| v.is_finite())));
    }

    #[test]
    fn batch_v4_post_ica_interpolation_order() {
        use crate::recipe::*;
        let fs = 200.0_f32;
        let n = 800usize;
        let ch_names = ["Fp1", "Fp2", "C3", "C4", "O1"];
        let channels: Vec<ExportChannel> = ch_names.iter().enumerate().map(|(c, &nm)| {
            let samples: Vec<f32> = if c == 4 {
                vec![0.0; n] // O1 is flat bad channel
            } else {
                (0..n).map(|i| {
                    let t = i as f32 / fs;
                    25.0 * (2.0 * std::f32::consts::PI * (8.0 + c as f32) * t).sin()
                }).collect()
            };
            ExportChannel { name: nm.into(), unit: "uV".into(), kind: ChannelKind::Eeg, samples, bdf: None }
        }).collect();
        let meta: Vec<ChannelMeta> = ch_names.iter().map(|nm| ChannelMeta::eeg(nm)).collect();
        let export = ExportData {
            channels, sfreq: fs, samples_per_record: 0, record_duration_s: 0.0, start: None, n_samples: n,
        };
        let src: Arc<dyn FiniteSource> = Arc::new(crate::io::mem::BakedSource::new(export, Vec::new(), meta.clone()));

        // DetectBad -> CAR (excluding bad O1) -> InterpolateBadChannels (after CAR!)
        let mut recipe = Recipe::default();
        recipe.add_step(StepKind::DetectBadChannels(DetectBadStep {
            source: BadChannelSource::BidsOnly,
            ..Default::default()
        }));
        recipe.add_step(StepKind::Montage(RecipeMontage::Average));
        recipe.add_step(StepKind::InterpolateBadChannels);
        assert!(!recipe.is_canonical_order(), "Interpolate after Montage is non-canonical");

        let out = execute_pipeline(&src, &recipe, meta, vec![true; 5], Vec::new(), vec![4], None, None, 50.0, None, None)
            .expect("post-montage interpolation runs");
        assert!(out.interp_names.contains("O1"), "O1 must be marked interpolated");
        assert_eq!(out.qc.bad_interp, 1);
        // Reconstructed O1 must no longer be identically zero.
        let o1_rms: f64 = out.data.channels[4].samples.iter().map(|&v| (v as f64).powi(2)).sum::<f64>().sqrt();
        assert!(o1_rms > 1.0, "interpolated O1 should carry reconstructed signal, got RMS={o1_rms}");
    }
}
