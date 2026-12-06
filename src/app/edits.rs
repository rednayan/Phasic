//! Non-destructive edit overlay for a `Document`.
//!
//! The signal `source` stays read-only; all user edits live here and are applied
//! at render time (and, later, baked into a new file on save).  Slice 1 covers
//! annotations; channels / crop / filters will join `Edits` in later slices.

use crate::io::Annotation;
use crate::dsp::{FilterKind, FilterSpec};
use crate::montage::MontageSpec;
use crate::interp::InterpSpec;
use crate::ica::{IcaModel, IcaSpec};
use crate::signal::{ChannelKind, ChannelMeta};
use std::sync::Arc;

/// A manual per-source-channel semantics override.
///
/// The inference in `crate::signal` covers devices that publish channel metadata, but
/// plenty ship bare `Ch1…ChN`, and no amount of guessing can then know which channel is
/// which.  This is the escape hatch: the user assigns the kind (and, if the default is
/// wrong, the unit) once, and — being an ordinary edit — it persists, undoes, and applies
/// offline to the recorded session too.  Sparse: only overridden channels appear.
#[derive(Clone)]
pub(crate) struct ChannelKindEdit {
    /// Source channel index this override applies to.
    pub src:  usize,
    pub kind: ChannelKind,
    /// Display/record unit; empty = the kind's conventional default.
    pub unit: String,
}

/// An editable annotation.  Carries a **stable `id`** so selection and drag
/// survive the re-sort that keeps `Edits::annotations` ordered by onset.
#[derive(Clone)]
pub(crate) struct AnnEdit {
    /// Stable selection id — survives the onset re-sort.
    pub id:         u64,
    pub onset_s:    f64,
    pub duration_s: f64,
    pub text:       String,
}

/// An editable channel: which source channel it maps to, its display/export
/// name, and whether it's shown.  Order within `Edits::channels` is the display
/// order, so reorder = moving entries and remove = `visible = false`.
#[derive(Clone)]
pub(crate) struct ChannelEdit {
    pub src:     usize,
    pub name:    String,
    pub visible: bool,
}

/// ASR (Artifact Subspace Reconstruction) cleaning parameters — an undoable edit.
/// `enabled` gates the feature; `cutoff` is the burst-rejection threshold in
/// standard deviations (EEGLAB default ~20; lower = more aggressive).  Unlike a
/// montage/ICA rejection, ASR is *time-varying* and cannot compile to a static
/// channel plan: when enabled, a background job cleans the whole recording and the
/// result is served as the document's decode source (see `Document::asr_source`).
#[derive(Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub(crate) struct AsrSpec {
    pub enabled:     bool,
    pub cutoff:      f64,
    /// Length (seconds) of the clean reference segment ASR calibrates on.
    pub calib_len_s: f64,
    /// Start (seconds) of the calibration segment; `None` = auto (20% into the
    /// recording), which usually lands past the settling transient on clean data.
    pub calib_start_s: Option<f64>,
    /// Covariance geometry: standard Euclidean ASR or Riemannian rASR (Blum et al. 2019).
    /// `#[serde(default)]` keeps v1 recipes backward-compatible (defaults to `Euclidean`).
    #[serde(default)]
    pub metric: crate::asr::AsrMetric,
}

impl AsrSpec {
    /// No cleaning when disabled ⇒ decode takes the untouched original source.
    pub fn is_empty(&self) -> bool { !self.enabled }

    /// The calibration segment `[start, end)` in seconds for a recording of
    /// `duration_s`, resolving the auto start (20% in) and clamping to the file so
    /// `end > start`.  Shared by the background job and the plot's shaded band.
    pub fn calib_range(&self, duration_s: f64) -> (f64, f64) {
        let start = self.calib_start_s.unwrap_or(duration_s * 0.2).clamp(0.0, (duration_s - 1.0).max(0.0));
        let end = (start + self.calib_len_s).min(duration_s).max((start + 1.0).min(duration_s));
        (start, end)
    }
}

impl Default for AsrSpec {
    fn default() -> Self {
        // Cutoff 20 = Chang et al. (2020) / EEGLAB clean_rawdata v2 standard
        // (preserves cortical activity while removing large bursts); 5 is aggressive.
        // Auto calibration selects clean 1 s windows across the recording.
        AsrSpec {
            enabled:       false,
            cutoff:        20.0,
            calib_len_s:   30.0,
            calib_start_s: None,
            metric:        crate::asr::AsrMetric::Euclidean,
        }
    }
}

/// ZapLine / ZapLine-plus spatial-spectral line-noise cleaning parameters — an
/// undoable edit.  Removes mains fundamental + harmonics via DSS across scalp-EEG
/// channels without creating a notch hole in the spectrum (de Cheveigné 2020;
/// Klug & Kloosterman 2022).  Materialized alongside ASR on the working signal.
#[derive(Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub(crate) struct ZapLineSpec {
    pub enabled:  bool,
    /// Mains fundamental frequency in Hz (50.0 or 60.0).
    pub line_hz:  f64,
    /// When `true`, use adaptive ZapLine-plus chunking with cosine crossfades to
    /// handle non-stationary noise topography; when `false`, use single-chunk ZapLine.
    pub adaptive: bool,
    /// Optional fixed number of DSS components to remove (`None` = automatic
    /// Klug & Kloosterman 2022 outlier + spectral-verified selection).
    #[serde(default)]
    pub n_remove: Option<usize>,
}

impl ZapLineSpec {
    /// Disabled ⇒ no line-noise cleaning pass.
    pub fn is_empty(&self) -> bool { !self.enabled }
}

impl Default for ZapLineSpec {
    fn default() -> Self {
        ZapLineSpec { enabled: false, line_hz: 50.0, adaptive: true, n_remove: None }
    }
}

/// The full set of edits layered over a document's read-only source.
#[derive(Clone, Default)]
pub(crate) struct Edits {
    /// Editable markers, kept sorted by onset.
    pub annotations: Vec<AnnEdit>,
    /// Monotonic id source for new annotations.
    pub next_id:     u64,
    /// Channel projection; `None` until first edited = identity over the source.
    pub channels:    Option<Vec<ChannelEdit>>,
    /// Manual per-channel semantics overrides (kind / unit), for streams whose channels we
    /// cannot infer.  Sparse — empty for anything that resolved on its own.
    pub ch_kinds:    Vec<ChannelKindEdit>,
    /// Named keep-regions, sorted by start.  Empty = export the whole recording;
    /// otherwise export keeps these regions concatenated in time order.
    pub crops:       Vec<CropRegion>,
    pub next_crop_id: u64,
    /// Signal filters applied (in order) to raw samples before enveloping /
    /// export.  Empty = no filtering (untouched fast path).
    pub filters:     Vec<FilterSpec>,
    /// Which channel modalities `filters` apply to when mixed modalities are present
    /// (default `Eeg`, matching MNE-Python `raw.filter(picks="data")`; automatically
    /// falls back to all channels if a recording has no EEG channels).
    pub filter_scope: crate::dsp::FilterScope,
    /// Active montage (re-reference / re-combine channels); `None` = raw
    /// recorded channels.  When set, it owns the displayed channel set.
    pub montage:     Option<MontageSpec>,
    /// Bad channels to reconstruct via spherical-spline interpolation; `None` =
    /// no interpolation.  Unlike montage, interpolation is transparent to the
    /// channel set (same count/order/names), so it is applied *before* the montage
    /// (raw → interpolate → montage) and does not own the displayed channels.
    pub interp:      Option<InterpSpec>,
    /// ICA artifact rejection: a fitted decomposition plus the components to
    /// remove; `None` = no cleaning.  Like a montage, when set it owns the
    /// displayed channel set (it is fit on, and composed over, the display
    /// channels).  Channel-preserving — cleaning changes samples, not the set.
    pub ica:         Option<IcaSpec>,
    /// ASR artifact cleaning; `None` (or a disabled spec) = no cleaning.  Applied
    /// *below* everything else (raw → ASR → ZapLine → interp → montage → filter → ICA)
    /// by materializing a cleaned source, so it does not participate in the channel
    /// plan and is transparent to the channel set (same count/order/names).
    pub asr:         Option<AsrSpec>,
    /// ZapLine / ZapLine-plus spatial-spectral mains-noise removal; `None` (or a
    /// disabled spec) = no cleaning.  Scoped to scalp-EEG channels (≥ 3) and
    /// materialized into the same cleaned source right after ASR.
    pub zapline:     Option<ZapLineSpec>,
    /// Signal-level preprocessing (resample / normalize) applied to the full
    /// recording at export time, after montage + filter.  Default = no-op.
    pub preprocess:  Preprocess,
}

fn default_normalize_scope() -> crate::dsp::FilterScope {
    crate::dsp::FilterScope::Exg
}

fn default_normalize_clamp() -> Option<f32> {
    Some(16.0)
}

/// Whole-recording preprocessing applied at export (and, later, as model input).
/// Order matches the DANCE minimal protocol: (detrend → montage → filter →) resample →
/// normalize.  Unlike filters/montage this does not affect the on-screen decode;
/// it is baked in only when the document is exported.
#[derive(Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub(crate) struct Preprocess {
    /// Per-channel DC offset / linear trend removal applied before IIR filtering.
    #[serde(default)]
    pub detrend: crate::dsp::DetrendMode,
    /// Modality scope for `detrend` (default `Eeg`).
    #[serde(default)]
    pub detrend_scope: crate::dsp::FilterScope,
    /// Resample the recording to this rate (Hz); `None` = keep the source rate.
    pub resample_hz: Option<f32>,
    /// When `true` in BIDS batch runs, downsample before ZapLine/ASR/ICA for speed.
    #[serde(default)]
    pub early_resample: bool,
    /// Per-channel normalization mode; `Off` = none.  Discards physical units —
    /// intended for model input, and chosen to match a target model's contract
    /// (robust IQR for DANCE, z-score for SleepFM).  Deserialises from the legacy
    /// `bool` too, so v1 recipes still load (see [`crate::io::Normalize`]).
    pub normalize: crate::io::Normalize,
    /// Modality scope for `normalize` (default `Exg`, protecting `Status`/triggers).
    #[serde(default = "default_normalize_scope")]
    pub normalize_scope: crate::dsp::FilterScope,
    /// Symmetric clamp bound `±c` applied after normalization (`None` = unclamped).
    #[serde(default = "default_normalize_clamp")]
    pub normalize_clamp: Option<f32>,
}

impl Default for Preprocess {
    fn default() -> Self {
        Self {
            detrend:         crate::dsp::DetrendMode::Off,
            detrend_scope:   crate::dsp::FilterScope::Eeg,
            resample_hz:     None,
            early_resample:  false,
            normalize:       crate::io::Normalize::Off,
            normalize_scope: default_normalize_scope(),
            normalize_clamp: default_normalize_clamp(),
        }
    }
}

/// A named keep-region with a stable id (survives the start-order re-sort).
#[derive(Clone)]
pub(crate) struct CropRegion {
    pub id:      u64,
    pub start_s: f64,
    pub end_s:   f64,
    pub name:    String,
}

impl Edits {
    /// The editable annotations as plain `io::Annotation`s, for the writer.
    pub fn annotations_io(&self) -> Vec<Annotation> {
        self.annotations.iter().map(|a| Annotation {
            onset_s:    a.onset_s,
            duration_s: a.duration_s,
            text:       a.text.clone(),
        }).collect()
    }

    /// Seed the editable annotations from a freshly parsed source set, assigning
    /// ids.  Called once when the background annotation parse completes.
    pub fn seed_annotations(&mut self, anns: &[Annotation]) {
        self.annotations = anns
            .iter()
            .enumerate()
            .map(|(i, a)| AnnEdit {
                id:         i as u64,
                onset_s:    a.onset_s,
                duration_s: a.duration_s,
                text:       a.text.clone(),
            })
            .collect();
        self.next_id = self.annotations.len() as u64;
    }

    /// Add a marker at `onset_s`, keeping the list onset-sorted.
    pub fn add_annotation(&mut self, onset_s: f64, text: String) {
        let _ = self.add_annotation_with_duration(onset_s, 0.0, text);
    }

    /// Add a marker with explicit `onset_s` and `duration_s`, keeping the list
    /// onset-sorted, and return its newly assigned stable id.
    pub fn add_annotation_with_duration(&mut self, onset_s: f64, duration_s: f64, text: String) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.annotations.push(AnnEdit {
            id,
            onset_s: onset_s.max(0.0),
            duration_s: duration_s.max(0.0),
            text,
        });
        self.sort();
        id
    }

    pub fn delete(&mut self, id: u64) {
        self.annotations.retain(|a| a.id != id);
    }

    pub fn set_text(&mut self, id: u64, text: String) {
        if let Some(a) = self.annotations.iter_mut().find(|a| a.id == id) {
            a.text = text;
        }
    }

    pub fn set_duration(&mut self, id: u64, duration_s: f64) {
        if let Some(a) = self.annotations.iter_mut().find(|a| a.id == id) {
            a.duration_s = duration_s.max(0.0);
        }
    }

    /// Move a marker's onset, re-sorting to preserve order (id stays stable).
    pub fn set_onset(&mut self, id: u64, onset_s: f64) {
        if let Some(a) = self.annotations.iter_mut().find(|a| a.id == id) {
            a.onset_s = onset_s.max(0.0);
        }
        self.sort();
    }

    /// Update both `onset_s` and `duration_s` atomically (for direct on-plot move/resize).
    pub fn set_span(&mut self, id: u64, onset_s: f64, duration_s: f64) {
        if let Some(a) = self.annotations.iter_mut().find(|a| a.id == id) {
            a.onset_s = onset_s.max(0.0);
            a.duration_s = duration_s.max(0.0);
        }
        self.sort();
    }

    /// Append imported annotations with fresh monotonic IDs and re-sort by onset.
    pub fn merge_annotations(&mut self, incoming: &[Annotation]) {
        for a in incoming {
            let id = self.next_id;
            self.next_id += 1;
            self.annotations.push(AnnEdit {
                id,
                onset_s: a.onset_s.max(0.0),
                duration_s: a.duration_s.max(0.0),
                text: a.text.clone(),
            });
        }
        self.sort();
    }

    /// Replace all annotations with `incoming` using fresh monotonic IDs.
    pub fn replace_annotations(&mut self, incoming: &[Annotation]) {
        self.annotations.clear();
        self.merge_annotations(incoming);
    }

    /// Rename every annotation whose label matches `from` to `to`, returning the count changed.
    pub fn rename_annotation_class(&mut self, from: &str, to: &str) -> usize {
        let mut n = 0;
        for a in &mut self.annotations {
            if a.text == from {
                a.text = to.to_string();
                n += 1;
            }
        }
        n
    }

    /// Delete every annotation whose label matches `target`, returning the count removed.
    pub fn delete_annotation_class(&mut self, target: &str) -> usize {
        let before = self.annotations.len();
        self.annotations.retain(|a| a.text != target);
        before - self.annotations.len()
    }

    fn sort(&mut self) {
        self.annotations
            .sort_by(|a, b| a.onset_s.partial_cmp(&b.onset_s).unwrap_or(std::cmp::Ordering::Equal));
    }

    // ── Channels ──────────────────────────────────────────────────────────────

    /// Initialise the channel list from the source names on first edit (identity:
    /// every channel visible, source order, source names).
    pub fn ensure_channels(&mut self, source_names: &[String]) {
        if self.channels.is_none() {
            self.channels = Some(source_names.iter().enumerate()
                .map(|(src, name)| ChannelEdit { src, name: name.clone(), visible: true })
                .collect());
        }
    }

    /// Seed the channel projection from BIDS `channels.tsv` metadata as the
    /// document's baseline (not an undoable edit).  Each source channel is matched
    /// to a sidecar row by name (case-insensitive); a match applies the sidecar's
    /// display name and hides the channel when its `type` is a non-EEG modality
    /// (EOG/ECG/EMG/trigger/…), giving a clean EEG-only default view.  Unmatched
    /// channels keep their source name and stay visible.
    pub fn seed_channels(
        &mut self,
        source_names: &[String],
        meta:         &[crate::io::bids::sidecar::ChannelMeta],
    ) {
        self.channels = Some(source_names.iter().enumerate().map(|(src, name)| {
            match meta.iter().find(|m| m.name.eq_ignore_ascii_case(name.trim())) {
                Some(m) => {
                    let visible = m.kind.is_empty() || m.kind.eq_ignore_ascii_case("EEG");
                    let disp = if m.name.is_empty() { name.clone() } else { m.name.clone() };
                    ChannelEdit { src, name: disp, visible }
                }
                None => ChannelEdit { src, name: name.clone(), visible: true },
            }
        }).collect());
    }

    pub fn set_channel_name(&mut self, i: usize, name: String) {
        if let Some(c) = self.channels.as_mut().and_then(|c| c.get_mut(i)) { c.name = name; }
    }

    // ── Channel semantics overrides ────────────────────────────────────────────
    /// Set (or replace) a source channel's manual kind/unit override.  An empty `unit`
    /// means "use the kind's default".
    pub fn set_channel_kind(&mut self, src: usize, kind: ChannelKind, unit: String) {
        match self.ch_kinds.iter_mut().find(|e| e.src == src) {
            Some(e) => { e.kind = kind; e.unit = unit; }
            None    => self.ch_kinds.push(ChannelKindEdit { src, kind, unit }),
        }
    }

    /// Drop a channel's override, letting it fall back to what the stream inferred.
    pub fn clear_channel_kind(&mut self, src: usize) {
        self.ch_kinds.retain(|e| e.src != src);
    }

    /// The override for a source channel, if any.
    pub fn channel_kind(&self, src: usize) -> Option<&ChannelKindEdit> {
        self.ch_kinds.iter().find(|e| e.src == src)
    }

    /// The effective per-channel semantics: the source-inferred `base` with any manual
    /// overrides layered on top.  A user-set kind carries its own unit (declared, so it
    /// encodes tightly), and re-derives its group from the chosen kind.
    pub fn effective_meta(&self, base: &[ChannelMeta]) -> Vec<ChannelMeta> {
        base.iter().enumerate().map(|(src, m)| {
            match self.channel_kind(src) {
                Some(o) => {
                    // A unit the user actually typed is trusted (encodes tightly); an unset
                    // one falls back to the kind's default for *display* but stays
                    // undeclared, so it is encoded generously — the user chose the kind, not
                    // necessarily the scale, and a wrong tight grid would clip the recording.
                    let declared = !o.unit.trim().is_empty();
                    let unit = if declared {
                        crate::signal::canonical_unit(&o.unit)
                    } else {
                        o.kind.default_unit().to_string()
                    };
                    ChannelMeta {
                        name: m.name.clone(),
                        kind: o.kind,
                        unit,
                        unit_declared: declared,
                        group: o.kind.group().to_string(),
                    }
                }
                None => m.clone(),
            }
        }).collect()
    }

    /// A cheap signature of the override set, so a document can tell when to re-derive its
    /// cached channel semantics + group scales.
    pub fn ch_kinds_sig(&self) -> u64 {
        let mut h = 0xcbf29ce484222325u64;                    // FNV-1a
        for e in &self.ch_kinds {
            for b in (e.src as u64).to_le_bytes().iter()
                .chain(std::slice::from_ref(&(e.kind as u8)))
                .chain(e.unit.as_bytes()) {
                h = (h ^ *b as u64).wrapping_mul(0x100000001b3);
            }
        }
        h
    }

    pub fn toggle_channel(&mut self, i: usize) {
        if let Some(c) = self.channels.as_mut().and_then(|c| c.get_mut(i)) { c.visible = !c.visible; }
    }

    /// Show or hide every channel at once.
    pub fn set_all_channels_visible(&mut self, visible: bool) {
        if let Some(c) = self.channels.as_mut() {
            for e in c.iter_mut() { e.visible = visible; }
        }
    }

    /// Move channel `from` to insertion index `to` (in the pre-move list).
    pub fn reorder_channel(&mut self, from: usize, to: usize) {
        if let Some(c) = self.channels.as_mut() {
            if from >= c.len() { return; }
            let insert = (if to > from { to - 1 } else { to }).min(c.len() - 1);
            if insert == from { return; }
            let e = c.remove(from);
            c.insert(insert, e);
        }
    }

    // ── Crop regions ────────────────────────────────────────────────────────

    /// Add a keep-region (normalised, clamped), returning its id.  Zero-width
    /// ranges are ignored (returns None).
    pub fn add_crop(&mut self, start: f64, end: f64, duration: f64, name: String) -> Option<u64> {
        let a = start.clamp(0.0, duration);
        let b = end.clamp(0.0, duration);
        let (lo, hi) = (a.min(b), a.max(b));
        if hi <= lo { return None; }
        let id = self.next_crop_id;
        self.next_crop_id += 1;
        self.crops.push(CropRegion { id, start_s: lo, end_s: hi, name });
        self.sort_crops();
        Some(id)
    }

    pub fn delete_crop(&mut self, id: u64) {
        self.crops.retain(|c| c.id != id);
    }

    pub fn set_crop_name(&mut self, id: u64, name: String) {
        if let Some(c) = self.crops.iter_mut().find(|c| c.id == id) { c.name = name; }
    }

    pub fn set_crop_start(&mut self, id: u64, start: f64, duration: f64) {
        let min_span = 0.01_f64.min(duration.max(0.0));
        if let Some(c) = self.crops.iter_mut().find(|c| c.id == id) {
            let max_start = (c.end_s.min(duration) - min_span).max(0.0);
            c.start_s = start.clamp(0.0, max_start);
        }
        self.sort_crops();
    }

    pub fn set_crop_end(&mut self, id: u64, end: f64, duration: f64) {
        let min_span = 0.01_f64.min(duration.max(0.0));
        if let Some(c) = self.crops.iter_mut().find(|c| c.id == id) {
            let min_end = (c.start_s + min_span).min(duration);
            c.end_s = end.clamp(min_end, duration);
        }
        self.sort_crops();
    }

    fn sort_crops(&mut self) {
        self.crops.sort_by(|a, b| a.start_s.partial_cmp(&b.start_s).unwrap_or(std::cmp::Ordering::Equal));
    }

    /// Keep-regions as `(start, end)` pairs in time order (for the writer).
    pub fn crop_ranges(&self) -> Vec<(f64, f64)> {
        self.crops.iter().map(|c| (c.start_s, c.end_s)).collect()
    }

    // ── Filters ─────────────────────────────────────────────────────────────

    /// Append a filter (enabled) to the chain.
    pub fn add_filter(&mut self, kind: FilterKind) {
        self.filters.push(FilterSpec::new(kind));
    }

    /// Replace the whole filter chain (the one-click EEG preset on / off).
    pub fn set_filters(&mut self, specs: Vec<FilterSpec>) {
        self.filters = specs;
    }

    pub fn delete_filter(&mut self, i: usize) {
        if i < self.filters.len() { self.filters.remove(i); }
    }

    pub fn toggle_filter(&mut self, i: usize) {
        if let Some(f) = self.filters.get_mut(i) { f.enabled = !f.enabled; }
    }

    /// Replace filter `i`'s kind/parameters (keeps its enabled state).
    pub fn set_filter_kind(&mut self, i: usize, kind: FilterKind) {
        if let Some(f) = self.filters.get_mut(i) { f.kind = kind; }
    }

    /// Set which channel modalities the filter chain applies to.
    pub fn set_filter_scope(&mut self, scope: crate::dsp::FilterScope) {
        self.filter_scope = scope;
    }

    // ── Bad-channel interpolation ───────────────────────────────────────────

    /// Replace the whole bad-channel set (from the review UI's toggles or an
    /// applied auto-detection result).  Clears the spec back to `None` when empty
    /// so the decode takes the untouched fast path.
    pub fn set_bad_channels(&mut self, mut bad: Vec<usize>) {
        bad.sort_unstable();
        bad.dedup();
        self.interp = if bad.is_empty() { None } else { Some(InterpSpec { bad }) };
    }

    // ── ICA artifact rejection ────────────────────────────────────────────────

    /// Set the rejected-component set for a fitted ICA `model`.  Clears the spec
    /// back to `None` when nothing is rejected so the decode takes the untouched
    /// fast path.
    pub fn set_ica_reject(&mut self, model: Arc<IcaModel>, mut rejected: Vec<usize>) {
        rejected.sort_unstable();
        rejected.dedup();
        self.ica = if rejected.is_empty() {
            None
        } else {
            Some(IcaSpec { model, rejected })
        };
    }

    // ── ASR artifact cleaning ─────────────────────────────────────────────────

    /// Set the ASR spec (enable/disable + cutoff).  Stored even when disabled so the
    /// chosen cutoff persists across toggles; the background job gates on `enabled`.
    pub(crate) fn set_asr(&mut self, spec: AsrSpec) {
        self.asr = Some(spec);
    }

    /// Set the ZapLine-plus spec (enable/disable + mains frequency + adaptive mode).
    /// Stored even when disabled so settings persist across toggles.
    pub(crate) fn set_zapline(&mut self, spec: ZapLineSpec) {
        self.zapline = Some(spec);
    }

    // ── Preprocessing ─────────────────────────────────────────────────────────

    /// Set the per-channel detrend mode applied on export.
    pub fn set_detrend(&mut self, mode: crate::dsp::DetrendMode) {
        self.preprocess.detrend = mode;
    }

    /// Set which channel modalities export detrending applies to.
    pub fn set_detrend_scope(&mut self, scope: crate::dsp::FilterScope) {
        self.preprocess.detrend_scope = scope;
    }

    /// Set (or clear) the export resample target rate in Hz.
    pub fn set_resample(&mut self, hz: Option<f32>) {
        self.preprocess.resample_hz = hz;
    }

    /// Set the per-channel normalization mode applied on export.
    pub fn set_normalize(&mut self, mode: crate::io::Normalize) {
        self.preprocess.normalize = mode;
    }

    /// Set which channel modalities export normalization applies to.
    pub fn set_normalize_scope(&mut self, scope: crate::dsp::FilterScope) {
        self.preprocess.normalize_scope = scope;
    }

    /// Set the symmetric post-normalization clamp bound (`None` = unclamped).
    pub fn set_normalize_clamp(&mut self, clamp: Option<f32>) {
        self.preprocess.normalize_clamp = clamp;
    }

    /// Whether a montage — or active ICA cleaning — replaces the display channel set.
    /// Only non-empty Bipolar derivations (and ICA back-projection) change channel
    /// count/names; channel-preserving montages (CAR, Reference, CSD) keep source
    /// channels 1-to-1 so user hide/reorder/rename projections still apply on top.
    pub fn montage_owns_channels(&self) -> bool {
        self.montage.as_ref().is_some_and(|m| m.replaces_channels())
            || self.ica.as_ref().is_some_and(|s| !s.is_empty())
    }

    /// The base hide/reorder/rename projection from `channels` — visible entries in
    /// display order — or `None` when channels haven't been edited (⇒ "all channels").
    /// `source_len` bounds-checks each entry's source index; pass `usize::MAX` to skip.
    /// The single expression of "visible channels → projection", shared by
    /// `channel_projection`, `spectrum_key`, `compile_display_base`, and the batch runner.
    pub fn visible_projection(&self, source_len: usize) -> Option<Vec<(usize, String)>> {
        self.channels.as_ref().map(|c| c.iter()
            .filter(|e| e.visible && e.src < source_len)
            .map(|e| (e.src, e.name.clone()))
            .collect())
    }

    /// Visible `(source_index, display_name)` pairs in display order.  Identity
    /// over `source_names` when channels haven't been edited, or when a montage/ICA
    /// owns the channel set (`source_names` are then already the derived channels).
    pub fn channel_projection(&self, source_names: &[String]) -> Vec<(usize, String)> {
        let identity = || source_names.iter().enumerate().map(|(i, n)| (i, n.clone())).collect();
        if self.montage_owns_channels() {
            return identity();
        }
        self.visible_projection(source_names.len()).unwrap_or_else(identity)
    }
}

#[cfg(test)]
mod ch_kind_tests {
    use super::*;
    use crate::signal::ChannelKind as K;

    fn bare(names: &[&str]) -> Vec<ChannelMeta> {
        // A stream that published no metadata: everything falls through to Misc.
        names.iter().map(|n| ChannelMeta::resolve(n, "", "", "")).collect()
    }

    /// A manual override replaces the inferred kind + group, and — because the user chose
    /// it — records the unit as declared so it encodes tightly.
    #[test]
    fn override_relabels_a_bare_channel() {
        let base = bare(&["Ch1", "Ch2", "Ch3"]);
        assert!(base.iter().all(|m| m.kind == K::Misc));   // nothing inferred

        let mut e = Edits::default();
        e.set_channel_kind(0, K::Accel, "mg".into());
        let eff = e.effective_meta(&base);

        assert_eq!(eff[0].kind, K::Accel);
        assert_eq!(eff[0].group, "accel");
        assert_eq!(eff[0].unit, "mg");
        assert!(eff[0].unit_declared);                     // typed → tight encoding
        assert_eq!(eff[0].phys_range(), 16_000.0);         // mg scales the grid
        assert_eq!(eff[1].kind, K::Misc);                  // untouched channels unchanged
    }

    /// Choosing a kind but *not* a unit must not clip: we get the kind's default unit for
    /// display, but the channel stays undeclared and so encodes generously.
    #[test]
    fn override_without_a_unit_stays_generous() {
        let base = bare(&["Ch1"]);
        let mut e = Edits::default();
        e.set_channel_kind(0, K::Accel, String::new());
        let eff = e.effective_meta(&base);

        assert_eq!(eff[0].unit, "g");                      // default, for the label
        assert!(!eff[0].unit_declared);
        assert!(eff[0].phys_range() >= 1e6, "an unset unit must not encode tightly");
    }

    /// Clearing an override falls back to inference, and the signature tracks changes so a
    /// document knows to re-derive.
    #[test]
    fn clear_reverts_and_signature_tracks_changes() {
        let base = bare(&["Ch1"]);
        let mut e = Edits::default();
        let s0 = e.ch_kinds_sig();

        e.set_channel_kind(0, K::Gyro, String::new());
        let s1 = e.ch_kinds_sig();
        assert_ne!(s0, s1, "an override must change the signature");
        assert_eq!(e.effective_meta(&base)[0].kind, K::Gyro);

        e.clear_channel_kind(0);
        assert_eq!(e.ch_kinds_sig(), s0, "clearing restores the original signature");
        assert_eq!(e.effective_meta(&base)[0].kind, K::Misc);
    }
}

#[cfg(test)]
mod filter_tests {
    use super::*;
    use crate::dsp::FilterChain;

    fn hp(cutoff_hz: f64, order: u32) -> FilterKind {
        FilterKind::HighPass { cutoff_hz, order }
    }

    #[test]
    fn add_toggle_set_delete() {
        let mut e = Edits::default();

        e.add_filter(hp(1.0, 2));
        assert_eq!(e.filters.len(), 1);
        assert!(e.filters[0].enabled);

        e.toggle_filter(0);
        assert!(!e.filters[0].enabled);

        e.set_filter_kind(0, hp(2.0, 4));
        assert!(matches!(e.filters[0].kind, FilterKind::HighPass { cutoff_hz, order }
            if (cutoff_hz - 2.0).abs() < 1e-9 && order == 4));
        // set_filter_kind keeps the (disabled) enabled state.
        assert!(!e.filters[0].enabled);

        e.delete_filter(0);
        assert!(e.filters.is_empty());
    }

    #[test]
    fn out_of_range_indices_are_ignored() {
        let mut e = Edits::default();
        e.add_filter(hp(1.0, 2));
        e.toggle_filter(5);          // no panic, no change
        e.set_filter_kind(9, hp(3.0, 2));
        e.delete_filter(7);
        assert_eq!(e.filters.len(), 1);
        assert!(e.filters[0].enabled);
    }

    /// A chain compiled from an all-disabled spec list is empty (the decode/
    /// export fast path), matching `Document::sync_filter_chain`'s contract.
    #[test]
    fn all_disabled_compiles_to_empty_chain() {
        let mut e = Edits::default();
        e.add_filter(hp(1.0, 2));
        e.toggle_filter(0); // now disabled
        let chain = FilterChain::design(&e.filters, 256.0);
        assert!(chain.is_empty());
    }

    #[test]
    fn annotation_bulk_merge_replace_and_span_edits() {
        let mut e = Edits::default();
        let id1 = e.add_annotation_with_duration(5.0, 2.0, "BAD_muscle".into());
        let id2 = e.add_annotation_with_duration(1.0, 0.0, "Spike".into());
        assert_eq!(e.annotations[0].id, id2);
        assert_eq!(e.annotations[1].id, id1);

        e.set_span(id1, 0.5, 3.5);
        assert_eq!(e.annotations[0].id, id1);
        assert!((e.annotations[0].duration_s - 3.5).abs() < 1e-9);

        e.merge_annotations(&[
            Annotation { onset_s: 2.0, duration_s: 0.0, text: "Spike".into() },
        ]);
        assert_eq!(e.annotations.len(), 3);
        assert_eq!(e.rename_annotation_class("Spike", "Sharp wave"), 2);
        assert_eq!(e.delete_annotation_class("Sharp wave"), 2);
        assert_eq!(e.annotations.len(), 1);

        e.replace_annotations(&[
            Annotation { onset_s: 10.0, duration_s: 30.0, text: "N2".into() },
        ]);
        assert_eq!(e.annotations.len(), 1);
        assert_eq!(e.annotations[0].text, "N2");
    }
}
