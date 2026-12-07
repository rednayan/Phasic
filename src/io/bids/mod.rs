//! BIDS dataset model: detection, filename-entity parsing, recording
//! enumeration, and sidecar resolution via the BIDS *inheritance principle*.
//!
//! This layer is pure and dependency-free — no egui, no threads, no JSON
//! parsing.  It answers "what recordings does this dataset contain, and which
//! metadata files apply to each?" by resolving *paths* only; the sidecar
//! *contents* are parsed in `sidecar.rs` (Phase 3).  See [`detect`].

use std::path::{Path, PathBuf};

pub mod sidecar;
pub use sidecar::{
    companion_events_json_path, format_events_json_sidecar, format_events_tsv_with_provenance,
    infer_reference_kind, SoftwareFilterSummary,
};

/// Raw-signal extensions that start an EEG recording (a browser entry point).
/// BrainVision's `.vmrk`/`.eeg` and EEGLAB's `.fdt` are companion files, not
/// entries, so they are deliberately excluded here.
const ENTRY_EXTS: &[&str] = &["edf", "bdf", "vhdr", "set"];

/// The subset of [`ENTRY_EXTS`] with a working reader today.  Other
/// recordings are still listed but flagged unsupported until their readers land.
const SUPPORTED_EXTS: &[&str] = &["edf", "bdf", "vhdr"];

/// Top-level directories that are not part of the raw dataset; skipped when
/// walking so we don't enumerate processed copies or stimuli as recordings.
const SKIP_DIRS: &[&str] = &["derivatives", "sourcedata", "code", "stimuli"];

/// Maximum directory depth walked below the dataset root (guards pathological
/// trees; real BIDS recordings sit at `sub-*/[ses-*/]<datatype>/`).
const MAX_DEPTH: usize = 6;

/// The BIDS filename entities parsed from a file's name.  All are optional: a
/// recording carries `sub`+`task`+`suffix`, but an inherited sidecar higher in
/// the tree may specify only some (e.g. root-level `task-rest_eeg.json`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Entities {
    pub sub:       Option<String>,
    pub ses:       Option<String>,
    pub task:      Option<String>,
    pub acq:       Option<String>,
    pub run:       Option<String>,
    pub recording: Option<String>,
    pub space:     Option<String>,
    pub split:     Option<String>,
    /// The datatype suffix (`eeg`, `channels`, `events`, `electrodes`, …).
    pub suffix:    Option<String>,
    /// File extension (`edf`, `tsv`, `json`, …; compound like `tsv.gz` kept whole).
    pub ext:       Option<String>,
}

impl Entities {
    /// Parse a BIDS filename into entities.  Splits on `_` into `key-value`
    /// chunks; the final chunk without a `-` is the `suffix.ext`.  Unknown entity
    /// keys (`desc-`, …) are ignored — they don't affect which sidecar
    /// applies to a recording in this layer.
    pub fn parse(filename: &str) -> Self {
        let mut e = Entities::default();
        let tokens: Vec<&str> = filename.split('_').collect();
        let last = tokens.len().saturating_sub(1);
        for (i, tok) in tokens.iter().enumerate() {
            match tok.split_once('-') {
                Some((key, val)) => match key {
                    "sub"       => e.sub       = Some(val.to_string()),
                    "ses"       => e.ses       = Some(val.to_string()),
                    "task"      => e.task      = Some(val.to_string()),
                    "acq"       => e.acq       = Some(val.to_string()),
                    "run"       => e.run       = Some(val.to_string()),
                    "recording" => e.recording = Some(val.to_string()),
                    "space"     => e.space     = Some(val.to_string()),
                    "split"     => e.split     = Some(val.to_string()),
                    _ => {}
                },
                // A chunk with no `-` is the trailing `suffix.ext` (splitting on
                // the FIRST `.` keeps compound extensions like `tsv.gz` intact).
                None if i == last => {
                    let (suf, ext) = tok.split_once('.').unwrap_or((tok, ""));
                    if !suf.is_empty() { e.suffix = Some(suf.to_string()); }
                    if !ext.is_empty() { e.ext    = Some(ext.to_string()); }
                }
                None => {}
            }
        }
        e
    }

    /// A compact human label, e.g. `sub-01  ses-1  task-rest  run-2`.
    pub fn descriptor(&self) -> String {
        let mut parts = Vec::new();
        for (k, v) in [("sub", &self.sub), ("ses", &self.ses), ("task", &self.task),
                       ("acq", &self.acq), ("run", &self.run), ("recording", &self.recording),
                       ("space", &self.space), ("split", &self.split)] {
            if let Some(val) = v { parts.push(format!("{k}-{val}")); }
        }
        parts.join("  ")
    }

    /// Number of matching entities this file specifies (`sub`…`split`) — its
    /// specificity for the inheritance principle: more specific wins.
    fn specificity(&self) -> usize {
        [&self.sub, &self.ses, &self.task, &self.acq, &self.run,
         &self.recording, &self.space, &self.split]
            .iter().filter(|o| o.is_some()).count()
    }

    /// Whether this (candidate sidecar's) entities are a subset of `rec`'s and
    /// every shared entity matches — the entity half of the inheritance rule.
    /// An entity the candidate omits is a wildcard.
    fn subset_of(&self, rec: &Entities) -> bool {
        fn m(c: &Option<String>, r: &Option<String>) -> bool {
            match c { None => true, Some(cv) => r.as_deref() == Some(cv.as_str()) }
        }
        m(&self.sub, &rec.sub) && m(&self.ses, &rec.ses) && m(&self.task, &rec.task)
            && m(&self.acq, &rec.acq) && m(&self.run, &rec.run)
            && m(&self.recording, &rec.recording) && m(&self.space, &rec.space)
            && m(&self.split, &rec.split)
    }
}

/// The metadata files that apply to one recording, already resolved through the
/// inheritance principle.  TSV sidecars are single (nearest wins, no merge);
/// `eeg_json` is an ordered list (least→most specific) for deep-merge in Phase 3.
#[derive(Clone, Debug, Default)]
pub struct SidecarPaths {
    pub channels:    Option<PathBuf>,
    pub events:      Option<PathBuf>,
    pub electrodes:  Option<PathBuf>,
    pub coordsystem: Option<PathBuf>,
    pub eeg_json:    Vec<PathBuf>,
}

/// One EEG recording: its raw data file, parsed entities, and resolved sidecars.
#[derive(Clone, Debug)]
pub struct Recording {
    pub path:     PathBuf,
    pub entities: Entities,
    pub sidecars: SidecarPaths,
}

impl Recording {
    pub fn ext(&self) -> &str { self.entities.ext.as_deref().unwrap_or("") }
    /// Whether a reader exists for this recording's format today.
    pub fn is_supported(&self) -> bool { SUPPORTED_EXTS.contains(&self.ext()) }
    pub fn file_name(&self) -> &str {
        self.path.file_name().and_then(|n| n.to_str()).unwrap_or("")
    }

    /// Parse every resolved sidecar into a typed bundle for enrichment.  Cheap
    /// (KB-sized tables) so callers may run it inline; each parser is lenient, so
    /// a missing or malformed sidecar simply yields an empty/`None` field.
    pub fn load_sidecars(&self) -> Sidecars {
        let s = &self.sidecars;
        let mut loaded_files = Vec::new();
        if !s.eeg_json.is_empty()  { loaded_files.push("_eeg.json".to_string()); }
        if s.channels.is_some()    { loaded_files.push("_channels.tsv".to_string()); }
        if s.events.is_some()      { loaded_files.push("_events.tsv".to_string()); }
        if s.electrodes.is_some()  { loaded_files.push("_electrodes.tsv".to_string()); }
        Sidecars {
            channels:   s.channels.as_deref().map(sidecar::parse_channels).unwrap_or_default(),
            events:     s.events.as_deref().map(sidecar::parse_events),
            electrodes: s.electrodes.as_deref().map(sidecar::parse_electrodes).unwrap_or_default(),
            eeg:        sidecar::parse_eeg_json(&s.eeg_json),
            loaded_files,
        }
    }
}

/// The parsed sidecar metadata for one recording, layered onto its document on
/// open (channel names, events → annotations, electrode positions → topomap,
/// `_eeg.json` fields).  `events` is `None` when the recording has no
/// `events.tsv` (so the embedded annotation channel is used instead).
#[derive(Clone, Debug, Default)]
pub struct Sidecars {
    pub channels:     Vec<sidecar::ChannelMeta>,
    pub events:       Option<Vec<crate::io::Annotation>>,
    pub electrodes:   Vec<(String, [f64; 3])>,
    pub eeg:          sidecar::EegJson,
    /// Human-readable tags of sidecars loaded (`"_eeg.json"`, `"_channels.tsv"`, …).
    pub loaded_files: Vec<String>,
}

/// Strip a trailing BIDS modality suffix (`_eeg`, `_ieeg`, `_meg`) from a recording stem.
fn modality_prefix(stem: &str) -> &str {
    stem.strip_suffix("_eeg")
        .or_else(|| stem.strip_suffix("_ieeg"))
        .or_else(|| stem.strip_suffix("_meg"))
        .unwrap_or(stem)
}

/// Canonical sibling BIDS `_events.tsv` path for `path` (e.g. `tr03-0005.edf` →
/// `tr03-0005_events.tsv`; `sub-01_task-rest_eeg.bdf` → `sub-01_task-rest_events.tsv`).
/// Shared between sidecar auto-discovery and saving so both always agree.
pub fn sibling_events_path(path: &Path) -> Option<PathBuf> {
    let dir  = path.parent()?;
    let stem = path.file_stem()?.to_str()?;
    let prefix = modality_prefix(stem);
    Some(dir.join(format!("{prefix}_events.tsv")))
}

/// Look up BIDS sidecars for a standalone recording file (opened via *Open File…*
/// or CLI).  If the file sits inside a BIDS dataset (`dataset_description.json`
/// in an ancestor), resolves the full BIDS Inheritance Principle chain; otherwise
/// falls back to immediate sibling files (`_events.tsv`, `_channels.tsv`, …).
pub fn discover_sibling_sidecars(path: &Path) -> Option<Sidecars> {
    if let Some(ds) = detect(path) {
        let canon = std::fs::canonicalize(path).ok();
        if let Some(rec) = ds.recordings.iter().find(|r| {
            r.path == path
                || canon.as_ref().is_some_and(|c| std::fs::canonicalize(&r.path).ok().as_ref() == Some(c))
        }) {
            let sc = rec.load_sidecars();
            if !sc.loaded_files.is_empty() {
                return Some(sc);
            }
        }
    }

    let dir  = path.parent()?;
    let stem = path.file_stem()?.to_str()?;
    let prefix = modality_prefix(stem);

    let events_p     = sibling_events_path(path)?;
    let channels_p   = dir.join(format!("{prefix}_channels.tsv"));
    let electrodes_p = dir.join(format!("{prefix}_electrodes.tsv"));
    let eeg_json_p   = dir.join(format!("{prefix}_eeg.json"));

    let mut loaded_files = Vec::new();
    if eeg_json_p.is_file()   { loaded_files.push("_eeg.json".to_string()); }
    if channels_p.is_file()   { loaded_files.push("_channels.tsv".to_string()); }
    if events_p.is_file()     { loaded_files.push("_events.tsv".to_string()); }
    if electrodes_p.is_file() { loaded_files.push("_electrodes.tsv".to_string()); }
    if loaded_files.is_empty() {
        return None;
    }
    let json_list: Vec<PathBuf> = if eeg_json_p.is_file() { vec![eeg_json_p] } else { Vec::new() };
    Some(Sidecars {
        channels:   if channels_p.is_file() { sidecar::parse_channels(&channels_p) } else { Vec::new() },
        events:     if events_p.is_file() { Some(sidecar::parse_events(&events_p)) } else { None },
        electrodes: if electrodes_p.is_file() { sidecar::parse_electrodes(&electrodes_p) } else { Vec::new() },
        eeg:        sidecar::parse_eeg_json(&json_list),
        loaded_files,
    })
}

/// A detected BIDS dataset and its recordings.
#[derive(Clone, Debug)]
pub struct Dataset {
    pub root:              PathBuf,
    /// Dataset display name (from `dataset_description.json` `Name`, else folder name).
    pub name:              String,
    pub bids_version:      Option<String>,
    pub description:       PathBuf,
    pub participants:      Option<PathBuf>,
    /// Parsed `participants.tsv` keyed by `participant_id` (e.g. `"sub-pd13"`).
    pub participants_meta: std::collections::HashMap<String, std::collections::HashMap<String, String>>,
    pub recordings:        Vec<Recording>,
}

/// Detect the BIDS dataset that `path` belongs to.  `path` may be the dataset
/// root, any directory inside it (e.g. a `sub-*` folder), or a file inside it —
/// we walk up to the nearest ancestor containing `dataset_description.json`.
/// Returns `None` if there is no such ancestor.
pub fn detect(path: &Path) -> Option<Dataset> {
    let root = find_root(path)?;
    Some(build(root))
}

/// Walk up from `path` to the nearest directory holding `dataset_description.json`.
fn find_root(path: &Path) -> Option<PathBuf> {
    let start: &Path = if path.is_dir() { path } else { path.parent()? };
    let mut cur = Some(start);
    while let Some(dir) = cur {
        if dir.join("dataset_description.json").is_file() {
            return Some(dir.to_path_buf());
        }
        cur = dir.parent();
    }
    None
}

/// A file paired with its parsed entities (computed once during the walk).
struct IndexedFile {
    path:     PathBuf,
    entities: Entities,
}

/// Build the dataset model from a confirmed root directory.
fn build(root: PathBuf) -> Dataset {
    let mut files = Vec::new();
    collect_files(&root, &mut files, 0);

    let indexed: Vec<IndexedFile> = files.into_iter().map(|path| {
        let entities = path.file_name().and_then(|n| n.to_str())
            .map(Entities::parse).unwrap_or_default();
        IndexedFile { path, entities }
    }).collect();

    let mut recordings: Vec<Recording> = indexed.iter()
        .filter(|f| f.entities.suffix.as_deref() == Some("eeg")
                 && ENTRY_EXTS.contains(&f.entities.ext.as_deref().unwrap_or("")))
        .map(|f| {
            let dir = f.path.parent().unwrap_or(root.as_path());
            Recording {
                path:     f.path.clone(),
                entities: f.entities.clone(),
                sidecars: resolve_sidecars(&indexed, &f.entities, dir),
            }
        })
        .collect();
    // Natural numeric order so `sub-hc1, sub-hc2, …, sub-hc10` sort cleanly
    // instead of lexicographically (`sub-hc1, sub-hc10, sub-hc2`).
    recordings.sort_by(|a, b| natural_cmp(&a.path.to_string_lossy(), &b.path.to_string_lossy()));

    // Prefer the dataset's declared `Name`; fall back to the root directory name.
    let description = root.join("dataset_description.json");
    let desc = sidecar::parse_dataset_description(&description);
    let name = desc.name
        .filter(|n| !n.trim().is_empty())
        .or_else(|| root.file_name().and_then(|n| n.to_str()).map(str::to_string))
        .unwrap_or_else(|| "BIDS dataset".to_string());
    let participants = {
        let p = root.join("participants.tsv");
        p.is_file().then_some(p)
    };
    let participants_meta = participants
        .as_deref()
        .map(sidecar::parse_participants)
        .unwrap_or_default();
    Dataset {
        description,
        participants,
        participants_meta,
        name,
        bids_version: desc.bids_version,
        recordings,
        root,
    }
}

/// Recursively collect every file under `dir` (skipping non-raw and hidden
/// subtrees), depth-bounded.
fn collect_files(dir: &Path, out: &mut Vec<PathBuf>, depth: usize) {
    if depth > MAX_DEPTH { return; }
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for entry in rd.flatten() {
        let p = entry.path();
        if p.is_dir() {
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if name.starts_with('.') || SKIP_DIRS.contains(&name) { continue; }
            collect_files(&p, out, depth + 1);
        } else if p.is_file() {
            out.push(p);
        }
    }
}

fn resolve_sidecars(files: &[IndexedFile], rec: &Entities, rec_dir: &Path) -> SidecarPaths {
    SidecarPaths {
        channels:    resolve_one(files, rec, rec_dir, "channels",    "tsv"),
        events:      resolve_one(files, rec, rec_dir, "events",      "tsv"),
        electrodes:  resolve_one(files, rec, rec_dir, "electrodes",  "tsv"),
        coordsystem: resolve_one(files, rec, rec_dir, "coordsystem", "json"),
        eeg_json:    resolve_all(files, rec, rec_dir, "eeg",         "json"),
    }
}

/// Every file of the given `suffix`/`ext` that applies to `rec` under the
/// inheritance principle: its directory is an ancestor of (or equal to) the
/// recording's, and its entities are a subset that matches.
fn candidates<'a>(
    files: &'a [IndexedFile], rec: &Entities, rec_dir: &Path, suffix: &str, ext: &str,
) -> Vec<&'a IndexedFile> {
    files.iter().filter(|f| {
        f.entities.suffix.as_deref() == Some(suffix)
            && f.entities.ext.as_deref() == Some(ext)
            && f.entities.subset_of(rec)
            && f.path.parent().is_some_and(|d| rec_dir.starts_with(d))
    }).collect()
}

/// The single most-specific applicable file (nearest wins) — for TSV sidecars.
fn resolve_one(
    files: &[IndexedFile], rec: &Entities, rec_dir: &Path, suffix: &str, ext: &str,
) -> Option<PathBuf> {
    candidates(files, rec, rec_dir, suffix, ext).into_iter()
        .max_by_key(|f| (f.entities.specificity(), f.path.components().count()))
        .map(|f| f.path.clone())
}

/// All applicable files ordered least→most specific — for JSON sidecars that
/// deep-merge (Phase 3 applies them in this order so the nearest one wins).
fn resolve_all(
    files: &[IndexedFile], rec: &Entities, rec_dir: &Path, suffix: &str, ext: &str,
) -> Vec<PathBuf> {
    let mut c = candidates(files, rec, rec_dir, suffix, ext);
    c.sort_by_key(|f| (f.entities.specificity(), f.path.components().count()));
    c.into_iter().map(|f| f.path.clone()).collect()
}

/// Natural numeric string comparison (`sub-hc2` < `sub-hc10`, `run-2` < `run-10`).
pub fn natural_cmp(a: &str, b: &str) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    let (ab, bb) = (a.as_bytes(), b.as_bytes());
    let (mut i, mut j) = (0usize, 0usize);
    while i < ab.len() && j < bb.len() {
        if ab[i].is_ascii_digit() && bb[j].is_ascii_digit() {
            let (i0, j0) = (i, j);
            while i < ab.len() && ab[i].is_ascii_digit() { i += 1; }
            while j < bb.len() && bb[j].is_ascii_digit() { j += 1; }
            let sa = &a[i0..i];
            let sb = &b[j0..j];
            let ta = sa.trim_start_matches('0');
            let tb = sb.trim_start_matches('0');
            match ta.len().cmp(&tb.len()).then_with(|| ta.cmp(tb)) {
                Ordering::Equal => match sa.len().cmp(&sb.len()) {
                    Ordering::Equal => {}
                    ord => return ord,
                },
                ord => return ord,
            }
        } else {
            match ab[i].cmp(&bb[j]) {
                Ordering::Equal => { i += 1; j += 1; }
                ord => return ord,
            }
        }
    }
    ab.len().cmp(&bb.len())
}

/// Authoritative BIDS `_channels.tsv` resolution shared between interactive load
/// (`Document::apply_sidecars`) and headless BIDS batch processing (`batch::process_inner`).
/// Returns `(resolved_channel_meta, bad_indices_from_status_column)`.
pub fn resolve_channel_meta(
    names:   &[String],
    base:    &[crate::signal::ChannelMeta],
    sidecar: &[sidecar::ChannelMeta],
) -> (Vec<crate::signal::ChannelMeta>, Vec<usize>) {
    let mut out = Vec::with_capacity(names.len());
    let mut bad_indices = Vec::new();
    for (src, name) in names.iter().enumerate() {
        let fallback = base.get(src).cloned()
            .unwrap_or_else(|| crate::signal::ChannelMeta::eeg(name));
        if let Some(m) = sidecar.iter().find(|c| c.name.eq_ignore_ascii_case(name.trim())) {
            if m.bad {
                bad_indices.push(src);
            }
            let disp = if m.name.is_empty() { name.clone() } else { m.name.clone() };
            let kind_lc = m.kind.trim().to_ascii_lowercase();
            let resolved = if kind_lc == "trig" || kind_lc == "status" || kind_lc == "stim" {
                crate::signal::ChannelMeta {
                    name: disp,
                    kind: crate::signal::ChannelKind::Misc,
                    unit: String::new(),
                    unit_declared: true,
                    group: crate::signal::ChannelKind::Misc.group().to_string(),
                }
            } else if !m.kind.is_empty() || !m.units.is_empty() {
                let unit_str = if !m.units.is_empty() { m.units.as_str() } else { fallback.unit.as_str() };
                let mut r = crate::signal::ChannelMeta::resolve(&disp, "", &m.kind, unit_str);
                if m.kind.eq_ignore_ascii_case("EEG") {
                    r.kind = crate::signal::ChannelKind::Eeg;
                    r.group = crate::signal::ChannelKind::Eeg.group().to_string();
                }
                r
            } else {
                fallback
            };
            out.push(resolved);
        } else {
            out.push(fallback);
        }
    }
    (out, bad_indices)
}

/// Scalp-EEG reference eligibility mask shared by interactive view and batch processing:
/// selects scalp-EEG channels and excludes any bad channel that cannot be spline-interpolated
/// (lacks a 3D position or fewer than 3 good positioned EEG neighbors exist), so un-repaired
/// electrode noise never pollutes CAR / CSD / EEG re-referencing.
pub fn car_ref_mask(
    meta:      &[crate::signal::ChannelMeta],
    bad:       &[usize],
    positions: &[Option<[f32; 3]>],
) -> Vec<bool> {
    let mut mask: Vec<bool> = meta.iter()
        .map(|m| m.kind == crate::signal::ChannelKind::Eeg)
        .collect();
    if !bad.is_empty() {
        let bad_set: std::collections::HashSet<usize> = bad.iter().copied().collect();
        let n_good_pos = (0..meta.len())
            .filter(|i| mask[*i] && !bad_set.contains(i) && positions.get(*i).copied().flatten().is_some())
            .count();
        for &b in bad {
            if b < mask.len() && (n_good_pos < 3 || positions.get(b).copied().flatten().is_none()) {
                mask[b] = false;
            }
        }
    }
    mask
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_full_filename() {
        let e = Entities::parse("sub-01_ses-02_task-rest_acq-hi_run-3_eeg.edf");
        assert_eq!(e.sub.as_deref(),  Some("01"));
        assert_eq!(e.ses.as_deref(),  Some("02"));
        assert_eq!(e.task.as_deref(), Some("rest"));
        assert_eq!(e.acq.as_deref(),  Some("hi"));
        assert_eq!(e.run.as_deref(),  Some("3"));
        assert_eq!(e.suffix.as_deref(), Some("eeg"));
        assert_eq!(e.ext.as_deref(),    Some("edf"));
    }

    #[test]
    fn parse_optionals_absent_and_sidecar_json() {
        let e = Entities::parse("sub-05_task-oddball_eeg.json");
        assert_eq!(e.sub.as_deref(),  Some("05"));
        assert_eq!(e.task.as_deref(), Some("oddball"));
        assert!(e.ses.is_none() && e.run.is_none() && e.acq.is_none());
        assert_eq!(e.suffix.as_deref(), Some("eeg"));
        assert_eq!(e.ext.as_deref(),    Some("json"));

        // Root-level inherited sidecar with only a task entity.
        let root = Entities::parse("task-rest_eeg.json");
        assert!(root.sub.is_none());
        assert_eq!(root.task.as_deref(), Some("rest"));
        assert_eq!(root.specificity(), 1);
    }

    /// Build a throwaway BIDS tree on disk and return its root (caller removes it).
    fn make_dataset() -> PathBuf {
        let root = std::env::temp_dir()
            .join(format!("phasic_bids_{}_{}", std::process::id(), "ds"));
        let _ = std::fs::remove_dir_all(&root);
        let w = |rel: &str, body: &str| {
            let p = root.join(rel);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, body).unwrap();
        };
        w("dataset_description.json", "{}");
        w("participants.tsv", "participant_id\nsub-01\nsub-02\n");
        // Root-level inherited sidecar.
        w("task-rest_eeg.json", "{}");
        // sub-01: flat, no session.
        w("sub-01/eeg/sub-01_task-rest_eeg.edf", "x");
        w("sub-01/eeg/sub-01_task-rest_channels.tsv", "x");
        w("sub-01/eeg/sub-01_task-rest_events.tsv", "x");
        // sub-02: with a session and an overriding eeg.json next to the data.
        w("sub-02/ses-01/eeg/sub-02_ses-01_task-rest_eeg.edf", "x");
        w("sub-02/ses-01/eeg/sub-02_ses-01_task-rest_eeg.json", "{}");
        // A derivative copy that must NOT be enumerated as a recording.
        w("derivatives/pipeline/sub-01/eeg/sub-01_task-rest_eeg.edf", "x");
        root
    }

    #[test]
    fn detect_enumerates_recordings_and_resolves_sidecars() {
        let root = make_dataset();

        // Detect from a nested data file, not just the root.
        let nested = root.join("sub-01/eeg/sub-01_task-rest_eeg.edf");
        let ds = detect(&nested).expect("detect dataset from a nested file");
        assert_eq!(ds.root, root);
        assert!(ds.participants.is_some());

        // Two recordings — the derivatives copy is skipped.
        assert_eq!(ds.recordings.len(), 2, "derivatives must be excluded");

        let s1 = ds.recordings.iter()
            .find(|r| r.entities.sub.as_deref() == Some("01")).unwrap();
        assert!(s1.is_supported());
        assert!(s1.sidecars.channels.as_ref().unwrap().ends_with("sub-01_task-rest_channels.tsv"));
        assert!(s1.sidecars.events.is_some());
        // sub-01 inherits only the root eeg.json.
        assert_eq!(s1.sidecars.eeg_json.len(), 1);
        assert!(s1.sidecars.eeg_json[0].ends_with("task-rest_eeg.json"));

        let s2 = ds.recordings.iter()
            .find(|r| r.entities.sub.as_deref() == Some("02")).unwrap();
        assert_eq!(s2.entities.ses.as_deref(), Some("01"));
        // sub-02 sees the root sidecar AND its own — ordered least→most specific.
        assert_eq!(s2.sidecars.eeg_json.len(), 2);
        assert!(s2.sidecars.eeg_json[0].ends_with("task-rest_eeg.json"), "root first");
        assert!(s2.sidecars.eeg_json[1].ends_with("sub-02_ses-01_task-rest_eeg.json"), "own last");
        // sub-02 has no channels.tsv anywhere applicable.
        assert!(s2.sidecars.channels.is_none());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn natural_sort_orders_numeric_subject_ids() {
        let mut items = vec!["sub-hc10", "sub-hc2", "sub-hc1", "sub-hc20", "sub-hc18"];
        items.sort_by(|a, b| natural_cmp(a, b));
        assert_eq!(items, vec!["sub-hc1", "sub-hc2", "sub-hc10", "sub-hc18", "sub-hc20"]);
    }

    #[test]
    fn sibling_events_path_handles_plain_and_bids_names() {
        assert_eq!(
            sibling_events_path(Path::new("/data/tr03-0005.edf")),
            Some(PathBuf::from("/data/tr03-0005_events.tsv"))
        );
        assert_eq!(
            sibling_events_path(Path::new("/bids/sub-01/eeg/sub-01_task-rest_eeg.bdf")),
            Some(PathBuf::from("/bids/sub-01/eeg/sub-01_task-rest_events.tsv"))
        );
        assert_eq!(
            sibling_events_path(Path::new("/bids/sub-01/ieeg/sub-01_task-sz_ieeg.edf")),
            Some(PathBuf::from("/bids/sub-01/ieeg/sub-01_task-sz_events.tsv"))
        );
    }
}
