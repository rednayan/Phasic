//! Compiling a [`ModelManifest`] against a real recording, and building its tensor.
//!
//! Two steps, deliberately separated:
//!
//! - [`ModelManifest::compile`] validates the contract against the channels actually
//!   present and resolves every tensor row to a source channel (or to padding).  **All**
//!   fallibility lives here, so a UI can show the plan — and every adaptation it had to
//!   make — *before* anything runs.
//! - [`TensorPlan::run`] is total: it resamples, normalizes, assembles and windows.  It
//!   cannot fail, which is what keeps this a pure layer in the same sense as
//!   `montage::compile` / `interp::compile`.
//!
//! The fixed pipeline is `resample → normalize → select/pad → window → cast`, matching
//! `io::bake`'s order exactly (normalizing before resampling would change the very
//! statistics the normalization just fixed).

use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::path::{Component, Path};

use rayon::prelude::*;

use crate::dsp::{self, FilterKind, FilterScope, FilterSpec, Normalize, ResampleMethod};
use crate::profile::ReferenceKind;
use crate::signal::ChannelKind;
use super::manifest::{
    GroupSpec, InputRole, ModelManifest, ModelReference, NotchSpec, OnMissing, StageKind,
    WindowNorm, MANIFEST_VERSION,
};
use super::{window_starts, Dtype, PatchSpec, Tensor, TensorData, WindowSpec};

/// One borrowed channel of a recording — the pure input to the tensorizer.  Borrowed so
/// a caller can hand over an `io::ExportData` (via `ExportData::channel_refs`) without
/// copying a night of PSG.
pub struct ChannelRef<'a> {
    pub name:          &'a str,
    pub kind:          ChannelKind,
    /// Physical unit string (`"uV"`, `"V"`, `"mV"`, …); empty when undeclared.
    pub unit:          &'a str,
    /// Whether `unit` came explicitly from the source/sidecar rather than a kind default.
    pub unit_declared: bool,
    /// Resolved 3D unit-sphere electrode position (`[x, y, z]`), if available.
    pub pos:           Option<[f32; 3]>,
    pub samples:       &'a [f32],
}

impl<'a> ChannelRef<'a> {
    /// Minimal channel reference with undeclared unit and no 3D position (tests / simple callers).
    pub fn new(name: &'a str, kind: ChannelKind, samples: &'a [f32]) -> Self {
        Self { name, kind, unit: "", unit_declared: false, pos: None, samples }
    }
}

/// A recording as the tensorizer sees it: its channels, their shared rate, and — the
/// part a caller must not get wrong — which model-front-end steps are *already baked
/// into those samples*.
pub struct Recording<'a> {
    pub channels: &'a [ChannelRef<'a>],
    pub sfreq:    f32,
    /// Length of the longest channel, in samples — stated rather than measured off
    /// `channels`.
    ///
    /// This is what makes a **dry compile** possible.  [`ModelManifest::compile`] reads only
    /// names, kinds, the rate and this length; it never looks at a sample *value*.  Carrying
    /// the length here instead of deriving it from `samples.len()` lets a caller that has
    /// not decoded anything — the inference pane, deciding whether a model can run at all —
    /// pass empty slices with the real length and get back the identical `TensorPlan`.
    /// Because it is one code path rather than two, the verdict shown before a run cannot
    /// disagree with the run.
    pub n_samples: usize,
    pub applied:  Applied,
}

impl<'a> Recording<'a> {
    /// A recording over decoded samples; the length is taken from the longest channel.
    pub fn new(channels: &'a [ChannelRef<'a>], sfreq: f32, applied: Applied) -> Self {
        let n_samples = channels.iter().map(|c| c.samples.len()).max().unwrap_or(0);
        Self { channels, sfreq, n_samples, applied }
    }

    /// A recording described only by its channel metadata, for compiling a contract without
    /// decoding.  The `channels` must carry real names and kinds; their `samples` may be
    /// empty (see [`Recording::n_samples`]).
    ///
    /// Only [`ModelManifest::compile`] may be called on the result — [`TensorPlan::run`]
    /// would read samples that are not there and produce an empty tensor.
    pub fn dry(channels: &'a [ChannelRef<'a>], sfreq: f32, n_samples: usize,
               applied: Applied) -> Self {
        Self { channels, sfreq, n_samples, applied }
    }
}

/// Everything already applied to (or recorded about) a recording's samples before the
/// model tensorizer runs.
///
/// Populated from BIDS `_eeg.json` (`SoftwareFilters`, `EEGReference`, `PowerLineFrequency`),
/// `_channels.tsv`, document `Edits`, `DatasetProfile`, and baked-tab provenance so already-
/// curated recordings are never silently double-filtered, double-resampled, or double-normalized.
#[derive(Clone, PartialEq, Debug, serde::Serialize)]
pub struct SignalProvenance {
    pub resampled:             bool,
    /// Resampler used when `resampled` is true (`None` if unknown or not resampled).
    pub resample_method:       Option<ResampleMethod>,
    pub normalize:             Normalize,
    /// Which channels were normalized by `bake` (defaults to `FilterScope::All`).
    pub normalize_scope:       FilterScope,
    /// Clamp bound baked into normalized channels (`None` = unclamped).
    pub normalize_clamp:       Option<f32>,
    /// Spatial reference / montage already present on these samples (from document edits,
    /// baked tab provenance, BIDS `EEGReference`, or an active `DatasetProfile`).
    pub reference:             ReferenceKind,
    /// Effective prior high-pass / low-pass cutoffs in Hz `(hp, lp)` from BIDS `SoftwareFilters`,
    /// document `Edits.filters`, and baked-tab recipes.
    pub bandpass_hz:           (Option<f64>, Option<f64>),
    /// Frequencies (Hz) already notched (from BIDS `SoftwareFilters`, `Edits.filters`, ZapLine, or baked recipe).
    pub notches_hz:            Vec<f64>,
    /// Known mains frequency (Hz) from BIDS `PowerLineFrequency`, `DatasetProfile.mains_hz`, or app `mains_hz`.
    pub mains_hz:              Option<f64>,
    /// Declared recording voltage unit when uniform across EEG channels (`ChannelRef::unit` is authoritative per channel).
    pub unit:                  Option<String>,
    /// Channels already spline-interpolated by `Edits.interp` / baked recipe.
    pub interpolated_channels: Vec<String>,
    /// Channels flagged bad in `_channels.tsv` / edits that have *not* been interpolated.
    pub bad_channels:          Vec<String>,
    /// Whether ASR cleaning has already been applied.
    pub asr_applied:           bool,
    /// Whether ICA component rejection has already been applied.
    pub ica_applied:           bool,
}

/// Backwards-compatible alias for [`SignalProvenance`].
pub type Applied = SignalProvenance;

impl Default for SignalProvenance {
    fn default() -> Self {
        Self {
            resampled:             false,
            resample_method:       None,
            normalize:             Normalize::Off,
            normalize_scope:       FilterScope::All,
            normalize_clamp:       None,
            reference:             ReferenceKind::Unknown,
            bandpass_hz:           (None, None),
            notches_hz:            Vec::new(),
            mains_hz:              None,
            unit:                  None,
            interpolated_channels: Vec::new(),
            bad_channels:          Vec::new(),
            asr_applied:           false,
            ica_applied:           false,
        }
    }
}

impl SignalProvenance {
    /// Merge enabled `FilterSpec`s into `bandpass_hz` (tightest bounds) and deduplicated `notches_hz`.
    pub fn merge_filter_specs(&mut self, specs: &[FilterSpec]) {
        for s in specs.iter().filter(|s| s.enabled) {
            match s.kind {
                FilterKind::HighPass { cutoff_hz, .. } if cutoff_hz.is_finite() && cutoff_hz > 0.0 => {
                    self.bandpass_hz.0 = Some(self.bandpass_hz.0.map_or(cutoff_hz, |a| a.max(cutoff_hz)));
                }
                FilterKind::LowPass { cutoff_hz, .. } if cutoff_hz.is_finite() && cutoff_hz > 0.0 => {
                    self.bandpass_hz.1 = Some(self.bandpass_hz.1.map_or(cutoff_hz, |a| a.min(cutoff_hz)));
                }
                FilterKind::BandPass { low_hz, high_hz, .. } => {
                    if low_hz.is_finite() && low_hz > 0.0 {
                        self.bandpass_hz.0 = Some(self.bandpass_hz.0.map_or(low_hz, |a| a.max(low_hz)));
                    }
                    if high_hz.is_finite() && high_hz > 0.0 {
                        self.bandpass_hz.1 = Some(self.bandpass_hz.1.map_or(high_hz, |a| a.min(high_hz)));
                    }
                }
                FilterKind::Notch { freq_hz, .. } if freq_hz.is_finite() && freq_hz > 0.0 => {
                    self.add_notch(freq_hz);
                }
                _ => {}
            }
        }
    }

    /// Record a notched frequency (Hz), deduplicated within 0.1 Hz.
    pub fn add_notch(&mut self, freq_hz: f64) {
        if freq_hz.is_finite() && freq_hz > 0.0
            && !self.notches_hz.iter().any(|&x| (x - freq_hz).abs() <= 0.1)
        {
            self.notches_hz.push(freq_hz);
            self.notches_hz.sort_by(|a, b| a.total_cmp(b));
        }
    }

    /// Merge a BIDS `SoftwareFilterSummary` into `bandpass_hz` and `notches_hz`.
    pub fn merge_bids_filters(&mut self, sf: &crate::io::bids::SoftwareFilterSummary) {
        if let Some(hp) = sf.highpass_hz {
            if hp.is_finite() && hp > 0.0 {
                self.bandpass_hz.0 = Some(self.bandpass_hz.0.map_or(hp, |a| a.max(hp)));
            }
        }
        if let Some(lp) = sf.lowpass_hz {
            if lp.is_finite() && lp > 0.0 {
                self.bandpass_hz.1 = Some(self.bandpass_hz.1.map_or(lp, |a| a.min(lp)));
            }
        }
        for &f in &sf.notches_hz {
            self.add_notch(f);
        }
    }
}

/// Voltage unit base-10 exponent in Volts (`"V"` → `0`, `"mV"` → `-3`, `"uV"`/`"µV"` → `-6`, `"nV"` → `-9`).
fn voltage_unit_volts(unit: &str) -> Option<i32> {
    match unit.trim().to_ascii_lowercase().as_str() {
        "v" | "volt" | "volts"                           => Some(0),
        "mv" | "millivolt" | "millivolts"                => Some(-3),
        "uv" | "µv" | "μv" | "microvolt" | "microvolts"  => Some(-6),
        "nv" | "nanovolt" | "nanovolts"                  => Some(-9),
        _                                                => None,
    }
}

/// Multiplicative factor converting a voltage value from `from` into `to` (e.g. `"V"` → `"uV"` = `1e6`).
/// Returns `None` if either unit is empty or not a recognized voltage unit.
pub fn voltage_unit_scale(from: &str, to: &str) -> Option<f64> {
    Some(10.0_f64.powi(voltage_unit_volts(from)? - voltage_unit_volts(to)?))
}

/// Default maximum fraction of missing named channels (or unique monopolar poles for
/// bipolar auto-derivation) synthesized by spherical-spline interpolation before refusing.
pub const DEFAULT_MAX_INTERP_FRAC: f32 = 0.25;

/// Minimum number of positioned good scalp EEG electrodes required for a stable Perrin
/// spherical-spline interpolation fit.
pub const MIN_SPLINE_GOOD_ELECTRODES: usize = 4;

/// Optional user-controlled overrides passed to [`ModelManifest::compile_with`].
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct CompileOptions {
    /// When `true`, allow spherical-spline synthesis of missing named channels even on a
    /// group whose manifest sets `on_missing: Error` (still subject to `max_interp_frac`).
    pub allow_interpolate_on_error: bool,
    /// When `true`, bypass the `max_interp_frac` safety cap (still requires at least
    /// [`MIN_SPLINE_GOOD_ELECTRODES`] good positioned electrodes and known target positions).
    pub override_interp_cap: bool,
    /// Maximum fraction of missing named channels (or unique monopolar poles for bipolar
    /// auto-derivation) allowed for spline synthesis (`0.0..=1.0`; default `0.25`).
    pub max_interp_frac: f32,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self {
            allow_interpolate_on_error: false,
            override_interp_cap:        false,
            max_interp_frac:            DEFAULT_MAX_INTERP_FRAC,
        }
    }
}

/// How one tensor row is populated from the recording's source channels.
#[derive(Clone, Debug, PartialEq)]
pub enum RowSource {
    /// Zero-padded row (`channel_mask[r] = false`).
    Pad,
    /// Directly backed by one source channel (`rec.channels[idx]`).
    Direct(usize),
    /// Linear combination of source channels (`Σ w * rec.channels[idx]`), computed in `f64`
    /// before resampling and normalization (auto-bipolar, CAR, or spherical spline).
    Derived {
        label:        String,
        terms:        Vec<(usize, f64)>,
        interpolated: bool,
    },
}

impl RowSource {
    pub fn is_pad(&self) -> bool { matches!(self, Self::Pad) }
    pub fn is_derived(&self) -> bool { matches!(self, Self::Derived { .. }) }
    pub fn is_interpolated(&self) -> bool {
        matches!(self, Self::Derived { interpolated: true, .. })
    }
    pub fn as_direct(&self) -> Option<usize> {
        match self { Self::Direct(i) => Some(*i), _ => None }
    }
}

/// Why a manifest cannot be met by a recording.
///
/// The first error enum in the crate — the pure layers are otherwise total by design, but
/// "this model does not fit this file" is precisely the case that must never degrade into
/// a silently wrong tensor.  Carries structured fields (not a formatted string) so a UI
/// can render it however it likes; [`std::error::Error`] is implemented so the eventual
/// IO boundary can `?` it into `anyhow`.
#[derive(Clone, PartialEq, Debug)]
pub enum ContractError {
    /// The manifest declares a format this build does not know how to read.
    UnsupportedVersion { found: u32, supported: u32 },
    /// A group needed more channels of its kinds than the recording has.
    MissingChannels { group: String, wants: usize, found: usize, kinds: Vec<ChannelKind> },
    /// A group named specific channels that are not in the recording.
    MissingNamed { group: String, missing: Vec<String> },
    /// A **dynamically sized** group matched no channel at all.
    ///
    /// Always fatal, whatever the group's [`OnMissing`]: a dynamic group is as wide as
    /// what it matched, so with nothing matched there is no width to pad *to*.  Zero rows
    /// would collapse the tensor's channel axis and the model would score noise.
    EmptyGroup { group: String, kinds: Vec<ChannelKind>, named: usize },
    /// The manifest is well-formed but asks for something this build cannot do — as
    /// distinct from [`Self::UnsupportedVersion`], which is a *format* gap.
    UnsupportedPolicy { group: String, policy: OnMissing },
    /// The samples were already resampled by the edit chain, and the manifest wants a
    /// different rate again.  Resampling twice cascades two anti-alias filters.
    AlreadyResampled { baked_hz: f32, wants_hz: f32 },
    /// The edit chain baked in one normalization and the manifest wants another.
    NormalizeConflict { baked: Normalize, wants: Normalize },
    /// The manifest itself is internally inconsistent.
    BadSpec { what: &'static str, detail: String },
    /// Not even one full window of signal (and `pad_last` is off).
    TooShort { samples: usize, needs: usize },
    /// The recording's spatial reference / montage cannot satisfy the model's `reference`.
    ReferenceConflict { recording: ReferenceKind, wants: ModelReference },
    /// Missing named electrodes exceed the spline interpolation safety cap.
    InterpolationCapExceeded {
        group:         String,
        missing:       Vec<String>,
        missing_count: usize,
        total_count:   usize,
        max_frac:      f32,
    },
    /// Spline interpolation was requested (or opted into) but cannot be computed safely.
    CannotInterpolate { group: String, missing: Vec<String>, reason: String },
    /// Optional dynamic groups left fewer active groups than `min_groups`.
    TooFewGroups { found: usize, required: usize },
}

impl std::fmt::Display for ContractError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedVersion { found, supported } =>
                write!(f, "manifest version {found} is newer than this build supports ({supported})"),
            Self::MissingChannels { group, wants, found, kinds } =>
                write!(f, "group \"{group}\" needs {wants} channel(s) of kind {kinds:?}; \
                           the recording has {found}"),
            Self::MissingNamed { group, missing } =>
                write!(f, "group \"{group}\" needs channel(s) {} — not in the recording",
                       missing.join(", ")),
            Self::EmptyGroup { group, kinds, named } =>
                write!(f, "group \"{group}\" matched no channel in this recording \
                           (it accepts {named} name(s) and kind {kinds:?}) — this model \
                           needs every modality it was trained on"),
            Self::UnsupportedPolicy { group, policy } =>
                write!(f, "group \"{group}\" is short and asks for {policy:?}, \
                           which this build does not implement yet"),
            Self::AlreadyResampled { baked_hz, wants_hz } =>
                write!(f, "the signal was already resampled to {baked_hz} Hz; the model wants \
                           {wants_hz} Hz — resample once, not twice"),
            Self::NormalizeConflict { baked, wants } =>
                write!(f, "the signal is already normalized ({baked:?}) but the model wants \
                           {wants:?} — normalizing twice is not recoverable"),
            Self::BadSpec { what, detail } => write!(f, "invalid manifest: {what} ({detail})"),
            Self::TooShort { samples, needs } =>
                write!(f, "recording is {samples} sample(s) after resampling; one window needs \
                           {needs} (enable pad_last to keep a partial window)"),
            Self::ReferenceConflict { recording, wants } =>
                write!(f, "recording reference ({}) is incompatible with model requirement ({wants:?})",
                       recording.label()),
            Self::InterpolationCapExceeded { group, missing, missing_count, total_count, max_frac } => {
                let pct = (*missing_count as f32 * 100.0 / (*total_count).max(1) as f32).round() as u32;
                let cap = (*max_frac * 100.0).round() as u32;
                write!(f, "group \"{group}\" is missing {missing_count} of {total_count} electrode(s) \
                           ({pct}% > {cap}% spline cap): {}", missing.join(", "))
            }
            Self::CannotInterpolate { group, missing, reason } =>
                write!(f, "group \"{group}\" cannot spline-interpolate {} ({reason})",
                       missing.join(", ")),
            Self::TooFewGroups { found, required } =>
                write!(f, "only {found} channel group(s) matched; this model requires at least {required}"),
        }
    }
}

impl std::error::Error for ContractError {}

/// A non-fatal difference between what the model asked for and what the recording could
/// give.  Never silent: every one of these is surfaced so a user sees what was inferred
/// on their behalf.
#[derive(Clone, PartialEq, Debug)]
pub enum Adaptation {
    Resampled { from_hz: f32, to_hz: f32 },
    /// `clamp: None` means the contract asked for no clamping at all.
    Normalized { mode: Normalize, clamp: Option<f32> },
    /// The edit chain had already applied exactly this normalization, so it was not
    /// applied a second time.
    NormalizeSkipped { mode: Normalize },
    Padded { group: String, found: usize, target: usize },
    /// More channels matched than the group had rows for.  They are **not** discarded
    /// from the recording — a later group may still claim them — this group simply had
    /// no room.
    Truncated { group: String, found: usize, target: usize, dropped: Vec<String> },
    /// Bipolar pairs were derived from monopolar/CAR electrodes (`chA − chB`).
    BipolarDerived { group: String, derived: usize, total: usize },
    /// Scalp EEG rows were re-referenced (e.g. to Common Average Reference).
    ReReferenced { to: ModelReference, n_channels: usize },
    /// Missing named electrodes were synthesized via Perrin spherical-spline interpolation.
    Interpolated { group: String, channels: Vec<String>, total: usize, over_cap: bool },
    /// An optional dynamic group had no matching channels and will be zero-masked.
    GroupOmitted { group: String },
    /// Declared voltage units were auto-scaled to match `prep.unit`.
    UnitScaled { to: String, n_channels: usize },
    /// Ephemeral `prep` bandpass / notch filters scheduled before resampling.
    Filtered { summary: String },
    /// A `prep` filter was skipped because `SignalProvenance` shows it is already applied.
    FilterSkipped { what: String },
    /// Per-window normalization applied after slicing windows (`prep.window_norm`).
    WindowNormalized { mode: WindowNorm },
    /// Non-fatal provenance/QC advisory (e.g. narrower prior filter, Nyquist upsampling, ASR).
    ProvenanceWarning { detail: String },
}

impl std::fmt::Display for Adaptation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Resampled { from_hz, to_hz } => write!(f, "resampled {from_hz} → {to_hz} Hz"),
            Self::Normalized { mode, clamp } => match clamp {
                Some(c) => write!(f, "normalized ({mode:?}, clamp ±{c})"),
                None    => write!(f, "normalized ({mode:?}, unclamped)"),
            },
            Self::NormalizeSkipped { mode } =>
                write!(f, "already normalized ({mode:?}) — not applied twice"),
            Self::Padded { group, found, target } =>
                write!(f, "group \"{group}\": {found} of {target} channel(s) present, \
                           the rest zero-padded and masked"),
            Self::Truncated { group, found, target, dropped } =>
                write!(f, "group \"{group}\": {found} channel(s) matched but it has {target} \
                           row(s); not used here: {}", dropped.join(", ")),
            Self::BipolarDerived { group, derived, total } =>
                write!(f, "group \"{group}\": auto-derived {derived} of {total} bipolar pair(s) from monopolar"),
            Self::ReReferenced { to, n_channels } =>
                write!(f, "re-referenced to {to:?} across {n_channels} EEG channel(s)"),
            Self::Interpolated { group, channels, total, over_cap } => {
                let tail = if *over_cap { " (exceeds safety cap)" } else { "" };
                write!(f, "group \"{group}\": spline-interpolated {}/{total} electrode(s): {}{tail}",
                       channels.len(), channels.join(", "))
            }
            Self::GroupOmitted { group } =>
                write!(f, "group \"{group}\": optional modality absent — zero-masked"),
            Self::UnitScaled { to, n_channels } =>
                write!(f, "scaled {n_channels} channel(s) to {to}"),
            Self::Filtered { summary } =>
                write!(f, "filtered ({summary})"),
            Self::FilterSkipped { what } =>
                write!(f, "already filtered: {what} — skipped"),
            Self::WindowNormalized { mode } =>
                write!(f, "per-window normalized ({mode:?})"),
            Self::ProvenanceWarning { detail } =>
                write!(f, "warning: {detail}"),
        }
    }
}

/// A validated contract bound to one recording: every tensor row resolved, every
/// parameter converted to samples.  Produced by [`ModelManifest::compile`]; running it
/// cannot fail.
#[derive(Debug)]
pub struct TensorPlan {
    /// The rate the tensor is emitted at (the manifest's `sfreq_hz`).
    pub sfreq:       f32,
    /// Recording's source sample rate (needed to design ephemeral `prep_filters` before resampling).
    src_sfreq:       f32,
    /// `Some(source_rate)` when [`TensorPlan::run`] must resample; `None` when the
    /// recording is already at the target rate.
    resample_from:   Option<f32>,
    /// Which resampler to use — the manifest's, so a model trained on a specific
    /// preprocessing chain is fed by that chain and not merely a better one.
    resample_method: dsp::ResampleMethod,
    /// Per-source-channel voltage unit scaling factor (`1.0` = unchanged).
    source_unit_scales: Vec<f64>,
    /// Non-unity `(source_idx, factor)` pairs for Recipe synthesis.
    scaled_source_channels: Vec<(usize, f64)>,
    /// Ephemeral `prep` filters applied at `src_sfreq` before resampling.
    prep_filters:    Vec<FilterSpec>,
    prep_filter_scope: FilterScope,
    /// Effective channel kind per tensor row (for scoping `prep_filters`).
    row_kinds:       Vec<ChannelKind>,
    /// Normalization still to apply (summary across rows; [`Normalize::Off`] when all
    /// rows were already normalized by the edit chain).
    normalize:       Normalize,
    /// Per-row normalization to apply in [`TensorPlan::run`], respecting `Applied::normalize_scope`.
    row_normalize:   Vec<Normalize>,
    /// Clamp bound; `None` = no clamping, realised as an infinite bound so the clamp is a
    /// true identity rather than a silent truncation.
    clamp:           Option<f32>,
    /// Optional per-window normalization applied after windowing (`prep.window_norm`).
    window_norm:     Option<WindowNorm>,
    window:          WindowSpec,
    patch:           Option<PatchSpec>,
    dtype:           Dtype,
    /// One entry per tensor row: direct source channel, derived linear combination, or padding.
    rows:            Vec<RowSource>,
    /// Derived `(pos_src_idx, neg_src_idx)` pairs when `BipolarDerived` fired (for Recipe preview).
    derived_bipolar: Vec<(usize, usize)>,
    /// Group name → its contiguous row range, in manifest order.
    groups:          Vec<(String, Range<usize>)>,
    /// Everything the contract had to bend to fit this recording.
    pub adaptations: Vec<Adaptation>,
}

impl TensorPlan {
    /// The tensor's channel-axis width.
    pub fn n_rows(&self) -> usize { self.rows.len() }
    /// Whether the recording met the contract exactly, with nothing adapted.
    pub fn is_exact(&self) -> bool { self.adaptations.is_empty() }
    /// Group name → its contiguous row range, in manifest order.
    pub fn groups(&self) -> &[(String, Range<usize>)] { &self.groups }

    /// Samples per window on the tensor's own (post-resample) grid.
    pub fn window_len(&self) -> usize { self.window.len }

    /// How many windows this plan yields over a recording of `src_samples` **source**
    /// samples — the count before anything is decoded or allocated.
    ///
    /// Resamples the length exactly as [`TensorPlan::run`] will, so the forecast the pane
    /// shows before a run is the number the run produces, not an estimate of it.
    pub fn n_windows(&self, src_samples: usize) -> usize {
        let total = match self.resample_from {
            Some(from) => dsp::resampled_len_with(src_samples, from as f64,
                                                  self.sfreq as f64, self.resample_method),
            None       => src_samples,
        };
        super::n_windows(total, self.window)
    }

    /// How each tensor row is populated (`Direct`, `Derived`, or `Pad`).
    ///
    /// Available straight from a dry compile, so the inference pane can display exact
    /// source channels, bipolar derivations, and spline-interpolated electrodes before
    /// anything has been decoded.
    pub fn row_sources(&self) -> &[RowSource] { &self.rows }

    /// Ephemeral `prep` filters scheduled by this plan (empty when none or already applied).
    pub fn scheduled_filters(&self) -> &[FilterSpec] { &self.prep_filters }
    /// Modality scope of [`Self::scheduled_filters`].
    pub fn filter_scope(&self) -> FilterScope { self.prep_filter_scope }
    /// Target resample rate when resampling is scheduled (`None` if already at `sfreq`).
    pub fn resample_target_hz(&self) -> Option<f32> { self.resample_from.map(|_| self.sfreq) }
    /// Whether whole-channel normalization will run in [`Self::run`].
    pub fn applies_normalize(&self) -> bool { self.normalize.is_on() }
    /// Non-unity `(source_idx, factor)` declared-unit scaling scheduled by `prep.unit`.
    pub fn unit_scales(&self) -> &[(usize, f64)] { &self.scaled_source_channels }
    /// Per-window normalization scheduled by `prep.window_norm`.
    pub fn window_norm(&self) -> Option<WindowNorm> { self.window_norm }
    /// Direct `(pos_idx, neg_idx)` monopolar source pairs auto-derived for bipolar models.
    pub fn derived_bipolar_pairs(&self) -> &[(usize, usize)] { &self.derived_bipolar }
}

/// The tensor a model consumes, plus everything needed to interpret its output.
pub struct ModelInput {
    /// `[N, C, T]`, or `[N, C, n_patches, patch_len]` when the manifest asks for patching.
    pub tensor:       Tensor,
    /// Number of windows — the tensor's leading axis.
    pub n:            usize,
    /// Real (non-time-padded) sample count per window; `len == n`.
    pub valid_len:    Vec<usize>,
    /// Per channel-axis row: `true` for real signal, `false` for zero padding.
    pub channel_mask: Vec<bool>,
    /// Which source channel fed each row (`None` = padding).  This is what makes "never a
    /// silent substitution" checkable rather than aspirational.
    pub row_source:   Vec<Option<String>>,
    /// Per-row 3D unit-sphere coordinate (midpoint for bipolar derivations, `None` for pad/unknown).
    pub row_pos:      Vec<Option<[f32; 3]>>,
    /// Per-row 3D unit-sphere anode coordinate (positive pole for bipolar derivations).
    pub row_anode_pos: Vec<Option<[f32; 3]>>,
    /// Per-row resolved [`ChannelKind`].
    pub row_kind:     Vec<ChannelKind>,
    /// Optional event label per window (populated by `Segmentation::Triggered`).
    pub event_labels: Vec<Option<String>>,
    /// Group name → contiguous row range, in manifest order.  A multi-input ONNX graph
    /// slices axis 1 with these.
    pub groups:       Vec<(String, Range<usize>)>,
    /// Each window's start index **on the resampled grid**; `len == n`.
    pub starts:       Vec<usize>,
    /// Nominal window length in samples on the resampled grid (exact even with overlapping patches).
    pub window_len:   usize,
    /// The tensor's sample rate, so a window maps back to wall clock.
    pub sfreq:        f32,
    pub adaptations:  Vec<Adaptation>,
}

impl ModelInput {
    /// The row range a named group occupies on the channel axis.
    pub fn group_rows(&self, name: &str) -> Option<Range<usize>> {
        self.groups.iter().find(|(n, _)| n == name).map(|(_, r)| r.clone())
    }

    /// Slice one group's rows out of the channel axis as a standalone tensor — what a
    /// multi-input (multimodal) graph wants, one tensor per modality.  Shape matches the
    /// full tensor with axis 1 narrowed to the group's row count.  `None` if no group has
    /// that name.
    ///
    /// The concatenated tensor stays the single source of truth; this is a view of it, so
    /// windowing and padding can never disagree between modalities.
    pub fn group_tensor(&self, name: &str) -> Option<Tensor> {
        let rows = self.group_rows(name)?;
        let shape = &self.tensor.shape;
        let (c, inner) = (shape[1], shape[2..].iter().product::<usize>());
        let mut out_shape = shape.clone();
        out_shape[1] = rows.len();

        // Row-major `[N, C, inner]`: each window contributes one contiguous run per row.
        fn slice_group<T: Copy>(src: &[T], n: usize, c: usize, inner: usize, rows: Range<usize>) -> Vec<T> {
            let mut v = Vec::with_capacity(n * rows.len() * inner);
            for w in 0..n {
                for r in rows.clone() {
                    let base = (w * c + r) * inner;
                    v.extend_from_slice(&src[base..base + inner]);
                }
            }
            v
        }
        let data = match &self.tensor.data {
            TensorData::F32(src) => TensorData::F32(slice_group(src, self.n, c, inner, rows)),
            TensorData::F16(src) => TensorData::F16(slice_group(src, self.n, c, inner, rows)),
        };
        Some(Tensor { shape: out_shape, data })
    }

    /// Window `i`'s nominal span in the recording, in seconds — the epoch a prediction
    /// belongs to.  Nominal, so a zero-padded trailing window still reports a full-length
    /// span; [`Self::valid_len`] says how much of it was real.
    pub fn window_span_s(&self, i: usize) -> (f64, f64) {
        let sf = self.sfreq as f64;
        let start = self.starts.get(i).copied().unwrap_or(0) as f64 / sf;
        (start, start + self.window_len as f64 / sf)
    }
}

/// Compile `manifest` against `rec` and run it — the common path.  See
/// [`ModelManifest::compile`] when you want to inspect the plan first.
pub fn tensorize(rec: &Recording<'_>, manifest: &ModelManifest)
    -> Result<ModelInput, ContractError>
{
    Ok(manifest.compile(rec)?.run(rec))
}

/// Canonicalise legacy 10–20 electrode tokens (`T3/T4/T5/T6`) to modern 10–10 (`T7/T8/P7/P8`).
fn canonical_1020(tok: &str) -> &str {
    match tok {
        "t3" => "t7",
        "t4" => "t8",
        "t5" => "p7",
        "t6" => "p8",
        _    => tok,
    }
}

/// Strip an EDF+ modality prefix (`"EEG "`, `"EOG "`, `"EMG "`, `"ECG "`, `"EKG "`,
/// `"RESP "`, `"MISC "`) when followed by whitespace, so `"EEG FP1-F7"` matches `"FP1-F7"`.
fn strip_modality_prefix(name: &str) -> &str {
    let s = name.trim();
    for pfx in ["eeg ", "eog ", "emg ", "ecg ", "ekg ", "resp ", "misc "] {
        if s.as_bytes().get(..pfx.len()).is_some_and(|b| b.eq_ignore_ascii_case(pfx.as_bytes())) {
            return s[pfx.len()..].trim_start();
        }
    }
    s
}

/// Normalise a channel name for matching: lowercase, split on anything that is not
/// alphanumeric, and canonicalise legacy 10–20 tokens.  `"EEG C3-M2"` → `["eeg", "c3", "m2"]`.
/// Deliberately *not* `topo`'s electrode matcher, which knows the 10-20 name set and would
/// reject anything outside it.
fn name_tokens(name: &str) -> Vec<String> {
    name.split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(|s| canonical_1020(&s.to_ascii_lowercase()).to_string())
        .collect()
}

/// The whole name, normalised (with legacy 10–20 tokens canonicalised) — used for an exact
/// match before falling back to tokens, so a channel literally called `"M2"` wins over the
/// `"M2"` inside `"EEG C3-M2"`.
fn name_key(name: &str) -> String {
    name_tokens(name).concat()
}

/// Exact key after stripping an EDF+ modality prefix (e.g. `"EEG FP1-F7"` → `"fp1f7"`).
fn stripped_key(name: &str) -> String {
    name_key(strip_modality_prefix(name))
}

/// True when `file` is a safe relative path (non-empty, no `..`, no root/prefix, no `\` or NUL).
pub(crate) fn is_safe_relative_path(file: &str) -> bool {
    if file.is_empty() || file.contains('\0') || file.contains('\\') {
        return false;
    }
    let p = Path::new(file);
    if p.is_absolute() {
        return false;
    }
    let mut has_normal = false;
    for comp in p.components() {
        match comp {
            Component::Normal(_) => has_normal = true,
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return false,
        }
    }
    has_normal
}

/// Known single-electrode reference suffixes (`EEG FP1-REF`, `Fp1-LE`, `C3-A2`, etc.).
/// Two-part labels whose second part is NOT in this list (e.g. `FP1-F7`, `T3-T5`, `Pz-Oz`)
/// are treated as bipolar derivations rather than monopolar electrodes.
const REF_SUFFIXES: &[&str] = &[
    "ref", "le", "ar", "avg", "car", "gnd", "linked",
    "a1", "a2", "m1", "m2", "a1a2", "m1m2", "cz", "fcz", "pz",
];

/// Parse a requested bipolar pair like `"FP1-F7"` or `"EEG T3-T5"` into two distinct
/// non-empty pole names `(pos, neg)`.
fn parse_bipolar_pair(name: &str) -> Option<(&str, &str)> {
    let s = strip_modality_prefix(name);
    let (a, b) = s.split_once('-')?;
    let a = a.trim();
    let b = b.trim();
    if a.is_empty() || b.is_empty() || b.contains('-') {
        return None;
    }
    let ka = name_key(a);
    let kb = name_key(b);
    if ka.is_empty() || kb.is_empty() || ka == kb {
        return None;
    }
    Some((a, b))
}

/// Parse a recording channel name as a monopolar electrode + canonical reference suffix.
/// Returns `None` for two-pole bipolar derivations like `"FP1-F7"`, `"T3-T5"`, `"Pz-Oz"`.
fn parse_monopolar_label(name: &str) -> Option<(String, String)> {
    let s = strip_modality_prefix(name);
    if let Some((a, b)) = s.split_once('-') {
        let a = a.trim();
        let b = b.trim();
        if a.is_empty() || b.is_empty() || b.contains('-') {
            return None;
        }
        let ka = name_key(a);
        let kb = name_key(b);
        if ka.is_empty() || kb.is_empty() || ka == kb {
            return None;
        }
        if REF_SUFFIXES.contains(&kb.as_str()) {
            Some((ka, kb))
        } else {
            None
        }
    } else {
        let k = name_key(s);
        if k.is_empty() { None } else { Some((k, String::new())) }
    }
}

/// Heuristic fallback when `Applied.reference == Unknown`: true when at least half of
/// scalp EEG channels are two-pole bipolar derivations (e.g. CHB-MIT or Sleep-EDF).
fn looks_bipolar(rec: &Recording<'_>) -> bool {
    let mut eeg_total = 0usize;
    let mut eeg_bipolar = 0usize;
    for ch in rec.channels {
        if ch.kind != ChannelKind::Eeg { continue; }
        eeg_total += 1;
        let s = strip_modality_prefix(ch.name);
        if s.contains('-') && parse_monopolar_label(ch.name).is_none() {
            eeg_bipolar += 1;
        }
    }
    eeg_bipolar > 0 && eeg_bipolar * 2 >= eeg_total
}

fn effective_rec_reference(rec: &Recording<'_>) -> ReferenceKind {
    if rec.applied.reference != ReferenceKind::Unknown {
        rec.applied.reference
    } else if looks_bipolar(rec) {
        ReferenceKind::Bipolar
    } else {
        ReferenceKind::Unknown
    }
}

/// Dominant reference suffix among monopolar EEG channels (tie-break: `""` first, then lexicographic).
fn dominant_monopolar_ref(rec: &Recording<'_>) -> Option<String> {
    let mut counts: HashMap<String, usize> = HashMap::new();
    for ch in rec.channels {
        if ch.kind != ChannelKind::Eeg { continue; }
        if let Some((_, r)) = parse_monopolar_label(ch.name) {
            *counts.entry(r).or_insert(0) += 1;
        }
    }
    counts.into_iter()
        .max_by(|(ra, ca), (rb, cb)| {
            ca.cmp(cb)
                .then_with(|| rb.is_empty().cmp(&ra.is_empty()).reverse())
                .then_with(|| rb.cmp(ra))
        })
        .map(|(r, _)| r)
}

fn unit_pos_f64(p: [f32; 3]) -> Option<[f64; 3]> {
    let v = [p[0] as f64, p[1] as f64, p[2] as f64];
    if !v.iter().all(|x| x.is_finite()) { return None; }
    let norm = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if norm <= 1e-6 { return None; }
    Some([v[0] / norm, v[1] / norm, v[2] / norm])
}

/// Merge linear-combination terms by source index, dropping near-zero weights.
fn merge_terms(terms: impl IntoIterator<Item = (usize, f64)>) -> Vec<(usize, f64)> {
    let mut acc: HashMap<usize, f64> = HashMap::new();
    for (idx, w) in terms {
        *acc.entry(idx).or_insert(0.0) += w;
    }
    let mut out: Vec<(usize, f64)> = acc.into_iter()
        .filter(|&(_, w)| w.abs() > 1e-12)
        .collect();
    out.sort_by_key(|&(i, _)| i);
    out
}

/// Compute Perrin spherical-spline weights for `targets` (display names) from positioned
/// monopolar scalp EEG channels sharing `ref_suffix`.
fn build_spline_map(
    rec:        &Recording<'_>,
    targets:    &[String],
    ref_suffix: &str,
) -> Result<Vec<Vec<(usize, f64)>>, String> {
    let mut donor_idx: Vec<usize> = Vec::new();
    let mut donor_pts: Vec<[f64; 3]> = Vec::new();
    for (i, ch) in rec.channels.iter().enumerate() {
        if ch.kind != ChannelKind::Eeg { continue; }
        let Some((_, r)) = parse_monopolar_label(ch.name) else { continue };
        if r != ref_suffix { continue; }
        let raw_pos = ch.pos.or_else(|| crate::topo::lookup(strip_modality_prefix(ch.name)).map(|e| e.pos3));
        let Some(p) = raw_pos.and_then(unit_pos_f64) else { continue };
        // Deduplicate coinciding coordinates so the Perrin Gram matrix stays nonsingular.
        let dup = donor_pts.iter().any(|q| p[0] * q[0] + p[1] * q[1] + p[2] * q[2] > 1.0 - 1e-8);
        if dup { continue; }
        donor_idx.push(i);
        donor_pts.push(p);
    }
    if donor_pts.len() < MIN_SPLINE_GOOD_ELECTRODES {
        return Err(format!(
            "need at least {MIN_SPLINE_GOOD_ELECTRODES} positioned same-reference EEG electrodes \
             to spline-interpolate (found {})", donor_pts.len()
        ));
    }

    let mut target_pts: Vec<[f64; 3]> = Vec::with_capacity(targets.len());
    let mut unknown: Vec<&str> = Vec::new();
    for name in targets {
        let pos = crate::topo::lookup(strip_modality_prefix(name))
            .map(|e| e.pos3)
            .and_then(unit_pos_f64);
        match pos {
            Some(p) => target_pts.push(p),
            None    => unknown.push(name.as_str()),
        }
    }
    if !unknown.is_empty() {
        return Err(format!("no standard 3D electrode coordinates for {}", unknown.join(", ")));
    }

    let weights = crate::montage::spline::weights(&donor_pts, &target_pts);
    if weights.len() != targets.len() {
        return Err("spherical-spline solver failed to produce weights".into());
    }
    let mut out = Vec::with_capacity(targets.len());
    for (ti, w_row) in weights.into_iter().enumerate() {
        if w_row.len() != donor_idx.len() || w_row.iter().any(|w| !w.is_finite()) {
            return Err(format!("spherical-spline solver produced invalid weights for {}", targets[ti]));
        }
        let terms = merge_terms(donor_idx.iter().copied().zip(w_row));
        if terms.is_empty() {
            return Err(format!("spherical-spline solver produced empty weights for {}", targets[ti]));
        }
        out.push(terms);
    }
    Ok(out)
}

impl ModelManifest {
    /// Validate this contract against a recording and resolve every tensor row using
    /// default [`CompileOptions`].
    ///
    /// Returns a [`TensorPlan`] — whose [`run`](TensorPlan::run) cannot fail — or the one
    /// specific reason the recording cannot feed this model.
    pub fn compile(&self, rec: &Recording<'_>) -> Result<TensorPlan, ContractError> {
        self.compile_with(rec, CompileOptions::default())
    }

    /// Validate this contract against a recording with explicit [`CompileOptions`]
    /// (e.g. opt-in spline synthesis on `Error` manifests or safety-cap override).
    pub fn compile_with(
        &self,
        rec:  &Recording<'_>,
        opts: CompileOptions,
    ) -> Result<TensorPlan, ContractError> {
        if self.version == 0 || self.version > MANIFEST_VERSION {
            return Err(ContractError::UnsupportedVersion {
                found: self.version, supported: MANIFEST_VERSION });
        }
        let inp = &self.input;
        let bad = |what, detail: String| ContractError::BadSpec { what, detail };
        // Reject NaN, ±Inf, and non-positive values everywhere.
        let unset = |x: f64| !x.is_finite() || x <= 0.0;
        if unset(rec.sfreq as f64) {
            return Err(bad("rec.sfreq", format!("recording sample rate must be finite and > 0, got {}", rec.sfreq)));
        }
        if unset(inp.sfreq_hz as f64) {
            return Err(bad("sfreq_hz", format!("must be finite and > 0, got {}", inp.sfreq_hz)));
        }
        if unset(inp.window_s) {
            return Err(bad("window_s", format!("must be finite and > 0, got {}", inp.window_s)));
        }
        if unset(inp.hop_s) {
            return Err(bad("hop_s", format!("must be finite and > 0, got {}", inp.hop_s)));
        }
        if let Some(c) = inp.clamp {
            if unset(c as f64) {
                return Err(bad("clamp", format!("must be finite and > 0, got {c}")));
            }
        }
        if let Some(p) = inp.patch {
            if unset(p.len_s) || unset(p.hop_s) {
                return Err(bad("patch", format!(
                    "len_s ({}) and hop_s ({}) must be finite and > 0", p.len_s, p.hop_s)));
            }
        }
        if let Some(s) = self.output.span_s {
            if unset(s) {
                return Err(bad("output.span_s", format!("must be finite and > 0, got {s}")));
            }
        }
        if self.output.dim > 0 && !self.output.labels.is_empty()
            && self.output.dim != self.output.labels.len()
        {
            return Err(bad("output", format!(
                "output.dim ({}) does not match labels.len() ({})",
                self.output.dim, self.output.labels.len())));
        }
        if !opts.max_interp_frac.is_finite() || !(0.0..=1.0).contains(&opts.max_interp_frac) {
            return Err(bad("max_interp_frac", format!(
                "must be finite in 0.0..=1.0, got {}", opts.max_interp_frac)));
        }
        if self.groups.is_empty() {
            return Err(bad("groups", "a manifest needs at least one channel group".into()));
        }
        if let Some(m) = self.min_groups {
            if m == 0 || m > self.groups.len() {
                return Err(bad("min_groups", format!(
                    "min_groups ({m}) must be between 1 and groups.len() ({})", self.groups.len())));
            }
        }
        let any_optional = self.groups.iter().any(|g| g.optional);
        let mut seen_groups: HashSet<&str> = HashSet::with_capacity(self.groups.len());
        for g in &self.groups {
            if g.name.is_empty() {
                return Err(bad("groups", "group name must not be empty".into()));
            }
            if !seen_groups.insert(g.name.as_str()) {
                return Err(bad("groups", format!("duplicate group name \"{}\"", g.name)));
            }
            if g.count == Some(0) {
                return Err(bad("count", format!("group \"{}\" has count = 0", g.name)));
            }
            if g.optional && g.count.is_some() {
                return Err(bad("optional", format!(
                    "group \"{}\" has fixed count; use on_missing: Pad instead of optional", g.name)));
            }
            // Only a *positional* name list has to fit: it is a row layout, so more names
            // than rows means the manifest contradicts itself.  A name **set** is an alias
            // table and is expected to dwarf the row count (SleepFM lists 345 aliases for
            // 10 rows), and a dynamic group has no row count to exceed.
            if let (Some(n), false) = (g.count, g.names_are_a_set()) {
                if g.names().len() > n {
                    return Err(bad("count", format!(
                        "group \"{}\" names {} channel(s) but has only {n} row(s)",
                        g.name, g.names().len())));
                }
            }
        }
        // Per-group ONNX inputs (v1) are all-or-nothing.
        if self.stages.is_empty() && self.is_multi_input() {
            if any_optional {
                return Err(bad("optional",
                    "optional dynamic groups require a PerGroup → Sequence pipeline with masking".into()));
            }
            let unnamed: Vec<&str> = self.groups.iter()
                .filter(|g| g.input_name.is_empty()).map(|g| g.name.as_str()).collect();
            if !unnamed.is_empty() {
                return Err(bad("input_name", format!(
                    "some groups name an ONNX input and these do not: {}",
                    unnamed.join(", "))));
            }
        }
        // Validate v2 stages (safe relative graph paths, group references, topology).
        if !self.stages.is_empty() {
            let validate_graph = |stage_id: &str, gr: &super::manifest::GraphRef| -> Result<(), ContractError> {
                if !is_safe_relative_path(&gr.file) {
                    return Err(bad("stages", format!(
                        "stage \"{stage_id}\" has unsafe or empty graph path \"{}\"", gr.file)));
                }
                for b in &gr.inputs {
                    if let Some(ref gname) = b.group {
                        if !seen_groups.contains(gname.as_str()) {
                            return Err(bad("stages", format!(
                                "stage \"{stage_id}\" input \"{}\" references unknown group \"{gname}\"",
                                b.name)));
                        }
                    }
                }
                Ok(())
            };
            for (si, st) in self.stages.iter().enumerate() {
                match &st.kind {
                    StageKind::Windows { graph } => {
                        validate_graph(&st.id, graph)?;
                    }
                    StageKind::PerGroup { graph, single_channel } => {
                        validate_graph(&st.id, graph)?;
                        if let Some(sc) = single_channel {
                            validate_graph(&st.id, sc)?;
                        }
                    }
                    StageKind::Sequence { graph } => {
                        if si == 0 {
                            return Err(bad("stages", format!(
                                "stage \"{}\" is a Sequence stage and cannot be the first stage", st.id)));
                        }
                        if any_optional && !graph.inputs.iter().any(|b| matches!(b.role, InputRole::Mask { .. })) {
                            return Err(bad("optional",
                                "optional groups require a Mask input binding on the Sequence stage".into()));
                        }
                        validate_graph(&st.id, graph)?;
                    }
                }
            }
        }

        // ── Validate optional `qc_guidance` & `prep` specs ────────────────────────
        let mut effective_opts = opts;
        if let Some(qc) = &inp.qc_guidance {
            if let Some(cap) = qc.max_interpolated_frac {
                if !cap.is_finite() || !(0.0..=1.0).contains(&cap) {
                    return Err(bad("qc_guidance.max_interpolated_frac",
                        format!("must be finite in 0.0..=1.0, got {cap}")));
                }
                if (effective_opts.max_interp_frac - DEFAULT_MAX_INTERP_FRAC).abs() < 1e-6 {
                    effective_opts.max_interp_frac = cap;
                }
            }
        }
        if let Some(prep) = &inp.prep {
            if let Some((hp, lp)) = prep.bandpass_hz {
                if let Some(h) = hp {
                    if unset(h) {
                        return Err(bad("prep.bandpass_hz", format!("low_hz must be finite and > 0, got {h}")));
                    }
                }
                if let Some(l) = lp {
                    if unset(l) {
                        return Err(bad("prep.bandpass_hz", format!("high_hz must be finite and > 0, got {l}")));
                    }
                }
                if let (Some(h), Some(l)) = (hp, lp) {
                    if h >= l {
                        return Err(bad("prep.bandpass_hz", format!("low_hz ({h}) must be < high_hz ({l})")));
                    }
                }
            }
            if let Some(ord) = prep.filter_order {
                if ord == 0 {
                    return Err(bad("prep.filter_order", "filter_order must be >= 1".into()));
                }
            }
            if let Some(q) = prep.notch_q {
                if unset(q) {
                    return Err(bad("prep.notch_q", format!("must be finite and > 0, got {q}")));
                }
            }
            if let Some(NotchSpec::Fixed(freqs)) = &prep.notch {
                for &f in freqs {
                    if unset(f) {
                        return Err(bad("prep.notch", format!("notch frequency must be finite and > 0, got {f}")));
                    }
                }
            }
            if let Some(u) = prep.unit.as_deref().filter(|s| !s.trim().is_empty()) {
                if voltage_unit_volts(u).is_none() {
                    return Err(bad("prep.unit", format!("unrecognized voltage unit \"{u}\"")));
                }
            }
            if let Some(wn) = prep.window_norm {
                match wn {
                    WindowNorm::QuantileAbs { q, eps } => {
                        if !q.is_finite() || q <= 0.0 || q > 1.0 {
                            return Err(bad("prep.window_norm", format!("QuantileAbs q must be in (0, 1], got {q}")));
                        }
                        if !eps.is_finite() || eps < 0.0 {
                            return Err(bad("prep.window_norm", format!("QuantileAbs eps must be finite and >= 0, got {eps}")));
                        }
                    }
                    WindowNorm::MinMax { low, high } => {
                        if !low.is_finite() || !high.is_finite() || low >= high {
                            return Err(bad("prep.window_norm", format!("MinMax requires finite low < high, got [{low}, {high}]")));
                        }
                    }
                    WindowNorm::ZScore { clamp } | WindowNorm::Robust { clamp } => {
                        if let Some(c) = clamp {
                            if unset(c as f64) {
                                return Err(bad("prep.window_norm", format!("clamp must be finite and > 0, got {c}")));
                            }
                        }
                    }
                }
            }
        }

        // ── Spatial reference gate ────────────────────────────────────────────────
        let eff_ref = effective_rec_reference(rec);
        match inp.reference {
            ModelReference::Any => {}
            ModelReference::Monopolar | ModelReference::Average => {
                if matches!(eff_ref, ReferenceKind::Csd | ReferenceKind::Bipolar) {
                    return Err(ContractError::ReferenceConflict {
                        recording: eff_ref, wants: inp.reference });
                }
            }
            ModelReference::Bipolar => {
                if eff_ref == ReferenceKind::Csd {
                    return Err(ContractError::ReferenceConflict {
                        recording: eff_ref, wants: ModelReference::Bipolar });
                }
            }
        }

        let sf = inp.sfreq_hz;
        let mut adaptations = Vec::new();

        // ── Rate.  Equal rates are a no-op whatever the edit chain did; a *different*
        //    rate on already-resampled samples would cascade two anti-alias FIRs. ──
        let resample_from = if (rec.sfreq - sf).abs() < 1e-6 {
            None
        } else if rec.applied.resampled {
            return Err(ContractError::AlreadyResampled { baked_hz: rec.sfreq, wants_hz: sf });
        } else {
            adaptations.push(Adaptation::Resampled { from_hz: rec.sfreq, to_hz: sf });
            if rec.sfreq + 1e-3 < sf {
                adaptations.push(Adaptation::ProvenanceWarning {
                    detail: format!(
                        "upsampling {} → {} Hz cannot recover frequencies above Nyquist ({} Hz)",
                        rec.sfreq, sf, rec.sfreq * 0.5,
                    ),
                });
            }
            Some(rec.sfreq)
        };

        // ── QC guidance advisories (amber warnings, never hard errors) ────────────
        if let Some(qc) = &inp.qc_guidance {
            if qc.warn_if_asr_applied && rec.applied.asr_applied {
                adaptations.push(Adaptation::ProvenanceWarning {
                    detail: "ASR cleaning is already applied — this model's guidance warns ASR may alter target features".into(),
                });
            }
            if qc.warn_if_ica_applied && rec.applied.ica_applied {
                adaptations.push(Adaptation::ProvenanceWarning {
                    detail: "ICA component rejection is already applied — verify target components were preserved".into(),
                });
            }
            if qc.repair_bad_channels && !rec.applied.bad_channels.is_empty() {
                adaptations.push(Adaptation::ProvenanceWarning {
                    detail: format!(
                        "{} bad channel(s) un-interpolated: {}",
                        rec.applied.bad_channels.len(),
                        rec.applied.bad_channels.join(", "),
                    ),
                });
            }
        }

        // ── Rows.  Groups are resolved in order and a channel is claimed by the first
        //    group that takes it, so overlapping kind sets stay deterministic. ──
        //
        // But **a name beats a kind, whichever group asked first**.  Reserving the
        // named channels up front (exact matches across all groups first, then token
        // matches) is what makes that true.  Unclaimed / truncated reservations are
        // released after each group finishes so later groups may still claim them.
        let mut reserved = reserve_by_name(&self.groups, rec);
        let mut claimed = vec![false; rec.channels.len()];
        let mut rows: Vec<RowSource> = Vec::with_capacity(self.fixed_rows());
        let mut groups = Vec::with_capacity(self.groups.len());
        for (gi, g) in self.groups.iter().enumerate() {
            let start = rows.len();
            let picks = select_group(
                g, gi, &reserved, rec, inp.reference, eff_ref, effective_opts, &mut claimed, &mut adaptations,
            )?;
            // Release any reservation belonging to `gi` that `gi` did not actually claim
            // (e.g. truncated channels) so subsequent groups can use them.
            for (i, r) in reserved.iter_mut().enumerate() {
                if *r == Some(gi) && !claimed[i] {
                    *r = None;
                }
            }
            rows.extend(picks);
            groups.push((g.name.clone(), start..rows.len()));
        }

        // Enforce `min_groups` (default 1) after optional dynamic groups resolve.
        let non_empty_groups = groups.iter().filter(|(_, r)| !r.is_empty()).count();
        let required_min = self.min_groups.unwrap_or(1);
        if non_empty_groups < required_min {
            return Err(ContractError::TooFewGroups {
                found: non_empty_groups, required: required_min });
        }

        // ── Common Average Reference (when required and not already CAR) ──────────
        if inp.reference == ModelReference::Average && rec.applied.reference != ReferenceKind::CommonAverage {
            let donor_ref = dominant_monopolar_ref(rec).unwrap_or_default();
            let eeg_idxs: Vec<usize> = rec.channels.iter().enumerate()
                .filter(|(_, ch)| ch.kind == ChannelKind::Eeg)
                .filter(|(_, ch)| parse_monopolar_label(ch.name).is_some_and(|(_, r)| r == donor_ref))
                .map(|(i, _)| i)
                .collect();
            if eeg_idxs.len() < 2 {
                return Err(ContractError::ReferenceConflict {
                    recording: eff_ref, wants: ModelReference::Average });
            }
            let n = eeg_idxs.len();
            let w_car = -1.0 / n as f64;
            let mut applied_car = false;
            for row in &mut rows {
                match row {
                    RowSource::Direct(i) if rec.channels[*i].kind == ChannelKind::Eeg => {
                        let idx = *i;
                        let mut terms = Vec::with_capacity(n + 1);
                        terms.push((idx, 1.0));
                        for &j in &eeg_idxs { terms.push((j, w_car)); }
                        *row = RowSource::Derived {
                            label:        format!("{}−CAR", rec.channels[idx].name),
                            terms:        merge_terms(terms),
                            interpolated: false,
                        };
                        applied_car = true;
                    }
                    RowSource::Derived { label, terms, interpolated } if *interpolated => {
                        let mut combined = terms.clone();
                        for &j in &eeg_idxs { combined.push((j, w_car)); }
                        *terms = merge_terms(combined);
                        *label = format!("{label}−CAR");
                        applied_car = true;
                    }
                    _ => {}
                }
            }
            if applied_car {
                adaptations.push(Adaptation::ReReferenced {
                    to: ModelReference::Average, n_channels: n });
            }
        }

        // ── Normalization (per-row, respecting `Applied::normalize_scope` and `normalize_clamp`). ──
        // A channel that was NOT inside `normalize_scope` (e.g. Resp/SpO2 when the user
        // normalized EEG only) still needs the manifest's normalization, while channels
        // already normalized in-scope are checked for mode and irreversible-clamp conflicts.
        let baked_norm_mask: Vec<bool> = if rec.applied.normalize.is_on() {
            rec.applied.normalize_scope.mask_kinds(rec.channels.iter().map(|c| c.kind))
        } else {
            vec![false; rec.channels.len()]
        };
        let mut row_normalize = Vec::with_capacity(rows.len());
        let mut any_skipped = false;
        let mut any_to_apply = false;
        for src in &rows {
            match src {
                RowSource::Pad => {
                    row_normalize.push(Normalize::Off);
                }
                RowSource::Direct(i) => {
                    let baked_here = baked_norm_mask.get(*i).copied().unwrap_or(false);
                    if baked_here {
                        if rec.applied.normalize != inp.normalize {
                            return Err(ContractError::NormalizeConflict {
                                baked: rec.applied.normalize, wants: inp.normalize });
                        }
                        if let Some(bc) = rec.applied.normalize_clamp {
                            if inp.clamp.is_none_or(|wc| (wc - bc).abs() > 1e-6) {
                                return Err(ContractError::NormalizeConflict {
                                    baked: rec.applied.normalize, wants: inp.normalize });
                            }
                        }
                        if inp.normalize.is_on() { any_skipped = true; }
                        row_normalize.push(Normalize::Off);
                    } else {
                        if inp.normalize.is_on() { any_to_apply = true; }
                        row_normalize.push(inp.normalize);
                    }
                }
                RowSource::Derived { terms, .. } => {
                    // Linearly combining already-normalized channels mixes incompatible per-channel gains.
                    if terms.iter().any(|&(i, _)| baked_norm_mask.get(i).copied().unwrap_or(false)) {
                        return Err(ContractError::NormalizeConflict {
                            baked: rec.applied.normalize, wants: inp.normalize });
                    }
                    if inp.normalize.is_on() { any_to_apply = true; }
                    row_normalize.push(inp.normalize);
                }
            }
        }
        // If every row was padded (no real source channel), still check global conflict if baked.
        if rows.iter().all(RowSource::is_pad) && rec.applied.normalize.is_on()
            && rec.applied.normalize != inp.normalize
        {
            return Err(ContractError::NormalizeConflict {
                baked: rec.applied.normalize, wants: inp.normalize });
        }
        if any_skipped {
            adaptations.push(Adaptation::NormalizeSkipped { mode: inp.normalize });
        }
        if any_to_apply {
            adaptations.push(Adaptation::Normalized { mode: inp.normalize, clamp: inp.clamp });
        }
        let normalize = if any_to_apply { inp.normalize } else { Normalize::Off };

        // ── Ephemeral `prep` contract (voltage unit scaling, bandpass/notch diff, window norm) ──
        let mut source_unit_scales = vec![1.0_f64; rec.channels.len()];
        let mut scaled_source_channels: Vec<(usize, f64)> = Vec::new();
        let mut prep_filters: Vec<FilterSpec> = Vec::new();
        let mut prep_filter_scope = FilterScope::Eeg;
        let mut window_norm: Option<WindowNorm> = None;

        // Effective kind per tensor row (for modality-scoped ephemeral filtering).
        let row_kinds: Vec<ChannelKind> = rows.iter().map(|r| match r {
            RowSource::Pad => ChannelKind::Misc,
            RowSource::Direct(i) => rec.channels.get(*i).map_or(ChannelKind::Misc, |c| c.kind),
            RowSource::Derived { terms, .. } => terms.iter()
                .max_by(|(_, wa), (_, wb)| wa.abs().total_cmp(&wb.abs()))
                .and_then(|(i, _)| rec.channels.get(*i).map(|c| c.kind))
                .unwrap_or(ChannelKind::Eeg),
        }).collect();

        // Capture direct `(pos, neg)` monopolar pairs when auto-bipolar fired (for Recipe preview).
        let derived_bipolar: Vec<(usize, usize)> = if inp.reference == ModelReference::Bipolar {
            rows.iter().filter_map(|r| match r {
                RowSource::Derived { terms, interpolated: false, .. } if terms.len() == 2 => {
                    let pos = terms.iter().find(|&&(_, w)| (w - 1.0).abs() < 1e-6)?.0;
                    let neg = terms.iter().find(|&&(_, w)| (w + 1.0).abs() < 1e-6)?.0;
                    Some((pos, neg))
                }
                _ => None,
            }).collect()
        } else {
            Vec::new()
        };

        if let Some(prep) = &inp.prep {
            prep_filter_scope = prep.filter_scope;

            // 1. Declared voltage unit scaling (`prep.unit`).
            if let Some(target_u) = prep.unit.as_deref().filter(|s| !s.trim().is_empty()) {
                let scope_mask = prep.filter_scope.mask_kinds(rec.channels.iter().map(|c| c.kind));
                let mut touched_src: HashSet<usize> = HashSet::new();
                for r in &rows {
                    match r {
                        RowSource::Direct(i) => { touched_src.insert(*i); }
                        RowSource::Derived { terms, .. } => {
                            for &(i, _) in terms { touched_src.insert(i); }
                        }
                        RowSource::Pad => {}
                    }
                }
                let mut undeclared_n = 0usize;
                let mut non_voltage: Vec<String> = Vec::new();
                for (i, ch) in rec.channels.iter().enumerate() {
                    if !touched_src.contains(&i) || !scope_mask.get(i).copied().unwrap_or(false) {
                        continue;
                    }
                    if ch.unit_declared {
                        if let Some(fac) = voltage_unit_scale(ch.unit, target_u) {
                            if (fac - 1.0).abs() > 1e-9 {
                                source_unit_scales[i] = fac;
                                scaled_source_channels.push((i, fac));
                            }
                        } else {
                            non_voltage.push(format!("{} ({})", ch.name, ch.unit));
                        }
                    } else {
                        undeclared_n += 1;
                    }
                }
                if !scaled_source_channels.is_empty() {
                    adaptations.push(Adaptation::UnitScaled {
                        to: target_u.to_string(),
                        n_channels: scaled_source_channels.len(),
                    });
                }
                if undeclared_n > 0 {
                    adaptations.push(Adaptation::ProvenanceWarning {
                        detail: format!(
                            "{undeclared_n} channel(s) have undeclared units — skipped auto-scaling to {target_u}; check Signal QC"
                        ),
                    });
                }
                if !non_voltage.is_empty() {
                    adaptations.push(Adaptation::ProvenanceWarning {
                        detail: format!(
                            "non-voltage unit cannot be auto-scaled to {target_u}: {}",
                            non_voltage.join(", "),
                        ),
                    });
                }
            }

            // 2. Bandpass & notch provenance diff (skip already-applied, warn if narrower).
            let nyq = rec.sfreq as f64 * 0.5;
            let order = prep.filter_order.unwrap_or(4);
            let mut summary_parts: Vec<String> = Vec::new();
            let mut sched_hp: Option<f64> = None;
            let mut sched_lp: Option<f64> = None;
            if let Some((want_hp, want_lp)) = prep.bandpass_hz {
                let (prev_hp, prev_lp) = rec.applied.bandpass_hz;
                if let Some(w) = want_hp {
                    let tol = 0.05 * w.max(0.1);
                    if w >= nyq * 0.99 {
                        adaptations.push(Adaptation::ProvenanceWarning {
                            detail: format!("requested high-pass {w} Hz >= Nyquist ({nyq} Hz) — skipped"),
                        });
                    } else if let Some(p) = prev_hp {
                        if (p - w).abs() <= tol {
                            adaptations.push(Adaptation::FilterSkipped {
                                what: format!("high-pass {w} Hz (already {p} Hz)"),
                            });
                        } else if p > w + tol {
                            adaptations.push(Adaptation::ProvenanceWarning {
                                detail: format!("recording already high-passed at {p} Hz (narrower than model's {w} Hz)"),
                            });
                        } else {
                            sched_hp = Some(w);
                        }
                    } else {
                        sched_hp = Some(w);
                    }
                }
                if let Some(w) = want_lp {
                    let tol = 0.05 * w.max(1.0);
                    if w >= nyq * 0.99 {
                        adaptations.push(Adaptation::ProvenanceWarning {
                            detail: format!("requested low-pass {w} Hz >= Nyquist ({nyq} Hz) — skipped"),
                        });
                    } else if let Some(p) = prev_lp {
                        if (p - w).abs() <= tol {
                            adaptations.push(Adaptation::FilterSkipped {
                                what: format!("low-pass {w} Hz (already {p} Hz)"),
                            });
                        } else if p < w - tol {
                            adaptations.push(Adaptation::ProvenanceWarning {
                                detail: format!("recording already low-passed at {p} Hz (narrower than model's {w} Hz)"),
                            });
                        } else {
                            sched_lp = Some(w);
                        }
                    } else {
                        sched_lp = Some(w);
                    }
                }
            }
            match (sched_hp, sched_lp) {
                (Some(lo), Some(hi)) => {
                    prep_filters.push(FilterSpec::new(FilterKind::BandPass { low_hz: lo, high_hz: hi, order }));
                    summary_parts.push(format!("{lo}–{hi} Hz"));
                }
                (Some(lo), None) => {
                    prep_filters.push(FilterSpec::new(FilterKind::HighPass { cutoff_hz: lo, order }));
                    summary_parts.push(format!("HP {lo} Hz"));
                }
                (None, Some(hi)) => {
                    prep_filters.push(FilterSpec::new(FilterKind::LowPass { cutoff_hz: hi, order }));
                    summary_parts.push(format!("LP {hi} Hz"));
                }
                (None, None) => {}
            }

            if let Some(notch) = &prep.notch {
                let q = prep.notch_q.unwrap_or(30.0);
                let mut target_freqs: Vec<f64> = Vec::new();
                match notch {
                    NotchSpec::AutoMains { harmonics } => {
                        if let Some(base) = rec.applied.mains_hz.filter(|f| f.is_finite() && *f > 0.0) {
                            if base < nyq * 0.95 {
                                target_freqs.push(base);
                            }
                            if *harmonics {
                                let mut k = 2.0;
                                while base * k < nyq * 0.95 {
                                    target_freqs.push(base * k);
                                    k += 1.0;
                                }
                            }
                        } else {
                            adaptations.push(Adaptation::ProvenanceWarning {
                                detail: "mains frequency unknown — auto-notch skipped".into(),
                            });
                        }
                    }
                    NotchSpec::Fixed(freqs) => {
                        for &f in freqs {
                            if f < nyq * 0.95 {
                                target_freqs.push(f);
                            }
                        }
                    }
                }
                for f in target_freqs {
                    if rec.applied.notches_hz.iter().any(|&p| (p - f).abs() <= 0.5) {
                        adaptations.push(Adaptation::FilterSkipped {
                            what: format!("notch {f} Hz"),
                        });
                    } else {
                        prep_filters.push(FilterSpec::new(FilterKind::Notch { freq_hz: f, q }));
                        summary_parts.push(format!("notch {f} Hz"));
                    }
                }
            }
            if !prep_filters.is_empty() {
                adaptations.push(Adaptation::Filtered { summary: summary_parts.join(", ") });
            }

            // 3. Per-window normalization (`prep.window_norm`).
            if let Some(wn) = prep.window_norm {
                window_norm = Some(wn);
                adaptations.push(Adaptation::WindowNormalized { mode: wn });
            }
        }

        // ── Length.  `resampled_len` is exact, so this can never disagree with `run`. ──
        const MAX_WINDOW_SAMPLES: f64 = 100_000_000.0;
        let len_f = (inp.window_s * sf as f64).round();
        let hop_f = (inp.hop_s * sf as f64).round();
        if !len_f.is_finite() || len_f > MAX_WINDOW_SAMPLES {
            return Err(bad("window_s", format!("window sample count out of range ({len_f})")));
        }
        if !hop_f.is_finite() || hop_f > MAX_WINDOW_SAMPLES {
            return Err(bad("hop_s", format!("hop sample count out of range ({hop_f})")));
        }
        let len = len_f.max(1.0) as usize;
        let hop = hop_f.max(1.0) as usize;
        let src_total = rec.n_samples;
        let total = match resample_from {
            Some(from) => dsp::resampled_len_with(src_total, from as f64, sf as f64, inp.resample),
            None       => src_total,
        };
        if total == 0 || (total < len && !inp.pad_last) {
            return Err(ContractError::TooShort { samples: total, needs: len });
        }

        let patch = match inp.patch {
            Some(p) => {
                let plen_f = (p.len_s * sf as f64).round();
                let phop_f = (p.hop_s * sf as f64).round();
                if !plen_f.is_finite() || plen_f > MAX_WINDOW_SAMPLES
                    || !phop_f.is_finite() || phop_f > MAX_WINDOW_SAMPLES
                {
                    return Err(bad("patch", "patch sample count out of range".into()));
                }
                let plen = plen_f.max(1.0) as usize;
                let phop = phop_f.max(1.0) as usize;
                if plen > len {
                    return Err(bad("patch", format!(
                        "patch of {plen} sample(s) does not fit a {len}-sample window")));
                }
                Some(PatchSpec { len: plen, hop: phop })
            }
            None => None,
        };

        Ok(TensorPlan {
            sfreq: sf,
            src_sfreq: rec.sfreq,
            resample_from,
            resample_method: inp.resample,
            source_unit_scales,
            scaled_source_channels,
            prep_filters,
            prep_filter_scope,
            row_kinds,
            normalize,
            row_normalize,
            clamp: inp.clamp,
            window_norm,
            window: WindowSpec { len, hop, pad_last: inp.pad_last },
            patch, dtype: inp.dtype, rows, derived_bipolar, groups, adaptations,
        })
    }
}

/// Resolve one group's rows against the unclaimed channels, recording any adaptation and
/// enforcing its [`OnMissing`] policy.
#[allow(clippy::too_many_arguments)]
fn select_group(
    g:           &GroupSpec,
    gi:          usize,
    reserved:    &[Option<usize>],
    rec:         &Recording<'_>,
    model_ref:   ModelReference,
    eff_ref:     ReferenceKind,
    opts:        CompileOptions,
    claimed:     &mut [bool],
    adaptations: &mut Vec<Adaptation>,
) -> Result<Vec<RowSource>, ContractError> {
    match g.count {
        Some(n) => select_fixed(g, n, gi, reserved, rec, model_ref, eff_ref, opts, claimed, adaptations),
        None    => select_dynamic(g, gi, reserved, rec, claimed, adaptations),
    }
}

/// Which group, if any, names each channel outright — index into `groups`.
///
/// Computed in two passes before any group is resolved:
/// 1. Exact key match (whole normalized name or stripped EDF+ prefix) across ALL groups.
/// 2. Token match across ALL groups for still-unreserved channels.
///
/// That way an exact match in a later group always beats an incidental token match in an
/// earlier group.
fn reserve_by_name(groups: &[GroupSpec], rec: &Recording<'_>) -> Vec<Option<usize>> {
    let mut reserved = vec![None; rec.channels.len()];
    let group_keys: Vec<HashSet<String>> = groups.iter().map(|g| {
        g.names().iter().flat_map(|n| {
            let k1 = name_key(n);
            let k2 = stripped_key(n);
            [k1, k2].into_iter().filter(|k| !k.is_empty())
        }).collect()
    }).collect();

    // Pass 1: exact match across all groups.
    for (gi, keys) in group_keys.iter().enumerate() {
        if keys.is_empty() { continue; }
        for (i, ch) in rec.channels.iter().enumerate() {
            if reserved[i].is_none() && exact_in_name_set(ch.name, keys) {
                reserved[i] = Some(gi);
            }
        }
    }
    // Pass 2: token match across all groups.
    for (gi, keys) in group_keys.iter().enumerate() {
        if keys.is_empty() { continue; }
        for (i, ch) in rec.channels.iter().enumerate() {
            if reserved[i].is_none() && token_in_name_set(ch.name, keys) {
                reserved[i] = Some(gi);
            }
        }
    }
    reserved
}

/// A dynamically sized group: take **every** channel it matches and let that be its width.
fn select_dynamic(
    g:           &GroupSpec,
    gi:          usize,
    reserved:    &[Option<usize>],
    rec:         &Recording<'_>,
    claimed:     &mut [bool],
    adaptations: &mut Vec<Adaptation>,
) -> Result<Vec<RowSource>, ContractError> {
    let mut picks: Vec<usize> = Vec::new();

    // Positional selectors keep manifest order for their named channels (a row layout);
    // `AnyOf` is a membership test, so it follows recording order like kinds do.
    if !g.names_are_a_set() {
        for want in g.names() {
            if let Some(i) = find_named(want, gi, reserved, rec, claimed) {
                claimed[i] = true;
                picks.push(i);
            }
        }
        // Only kind fallbacks remain for a positional selector — do not re-match via
        // `reserved[i] == Some(gi)`, which would leak token-matched extras on `Names`.
        let kinds = g.kinds();
        if !kinds.is_empty() {
            for (i, ch) in rec.channels.iter().enumerate() {
                if !claimed[i] && reserved[i].is_none_or(|o| o == gi) && kinds.contains(&ch.kind) {
                    claimed[i] = true;
                    picks.push(i);
                }
            }
        }
    } else {
        for i in matched_in_recording_order(g, gi, reserved, rec, claimed) {
            claimed[i] = true;
            picks.push(i);
        }
    }

    if picks.is_empty() {
        if g.optional {
            adaptations.push(Adaptation::GroupOmitted { group: g.name.clone() });
            return Ok(Vec::new());
        }
        return Err(ContractError::EmptyGroup {
            group: g.name.clone(), kinds: g.kinds().to_vec(), named: g.names().len() });
    }
    Ok(picks.into_iter().map(RowSource::Direct).collect())
}

/// Unclaimed channels this group accepts, in **recording** order.
fn matched_in_recording_order(
    g:        &GroupSpec,
    gi:       usize,
    reserved: &[Option<usize>],
    rec:      &Recording<'_>,
    claimed:  &[bool],
) -> Vec<usize> {
    let kinds = g.kinds();
    (0..rec.channels.len())
        .filter(|&i| !claimed[i])
        .filter(|&i| match reserved[i] {
            Some(owner) if owner == gi => true,
            Some(_) => false,
            None => kinds.contains(&rec.channels[i].kind),
        })
        .collect()
}

fn exact_in_name_set(name: &str, keys: &HashSet<String>) -> bool {
    if keys.is_empty() { return false; }
    let k1 = name_key(name);
    if !k1.is_empty() && keys.contains(&k1) { return true; }
    let k2 = stripped_key(name);
    !k2.is_empty() && keys.contains(&k2)
}

fn token_in_name_set(name: &str, keys: &HashSet<String>) -> bool {
    if keys.is_empty() { return false; }
    name_tokens(name).iter().any(|t| !t.is_empty() && keys.contains(t))
}

/// A fixed-width group: `count` rows, filled per the selector and then per `on_missing`.
#[allow(clippy::too_many_arguments)]
fn select_fixed(
    g:           &GroupSpec,
    count:       usize,
    gi:          usize,
    reserved:    &[Option<usize>],
    rec:         &Recording<'_>,
    model_ref:   ModelReference,
    eff_ref:     ReferenceKind,
    opts:        CompileOptions,
    claimed:     &mut [bool],
    adaptations: &mut Vec<Adaptation>,
) -> Result<Vec<RowSource>, ContractError> {
    // A name *set* is not a row layout: fill from whatever matched, in recording order,
    // up to the declared width.
    if g.names_are_a_set() {
        let all = matched_in_recording_order(g, gi, reserved, rec, claimed);
        let take = all.len().min(count);
        for &i in &all[..take] {
            claimed[i] = true;
        }
        let mut picks: Vec<RowSource> = vec![RowSource::Pad; count];
        for (slot, &i) in picks.iter_mut().zip(&all[..take]) {
            *slot = RowSource::Direct(i);
        }
        if all.len() > count {
            adaptations.push(Adaptation::Truncated {
                group: g.name.clone(), found: all.len(), target: count,
                dropped: all[take..].iter().map(|&i| rec.channels[i].name.to_string()).collect() });
        }
        return finish_fixed(g, count, picks, Vec::new(), adaptations);
    }

    let mut picks: Vec<RowSource> = vec![RowSource::Pad; count];
    let mut unmatched_slots: Vec<(usize, String)> = Vec::new();

    // Named channels first, in manifest order — the row a model was trained on.  These
    // rows are *reserved*: a name that isn't in the recording leaves its row empty rather
    // than letting some other channel of the right kind slide into it.  Substituting O1
    // for a missing C3 is exactly the silent error a name selector exists to prevent.
    let named = g.names().len().min(count);
    for (slot, want) in g.names().iter().take(count).enumerate() {
        match find_named(want, gi, reserved, rec, claimed) {
            Some(i) => { claimed[i] = true; picks[slot] = RowSource::Direct(i); }
            None    => unmatched_slots.push((slot, want.clone())),
        }
    }

    let can_interp = g.on_missing == OnMissing::Interpolate
        || (g.on_missing == OnMissing::Error && opts.allow_interpolate_on_error);

    let mut missing_named: Vec<String> = Vec::new();
    if !unmatched_slots.is_empty() {
        if model_ref == ModelReference::Bipolar && eff_ref != ReferenceKind::Bipolar {
            // Auto-derive bipolar pairs `A-B` from monopolar/CAR EEG channels, optionally
            // spline-synthesizing missing monopolar poles *before* subtraction.
            // Build lookup of monopolar EEG channels not claimed by an earlier group.
            let mut mono_map: HashMap<String, (usize, String)> = HashMap::new();
            for (i, ch) in rec.channels.iter().enumerate() {
                if claimed[i] || ch.kind != ChannelKind::Eeg { continue; }
                if let Some((pole_key, ref_sfx)) = parse_monopolar_label(ch.name) {
                    mono_map.entry(pole_key).or_insert((i, ref_sfx));
                }
            }

            // Collect unique total poles across all parseable bipolar named slots in this group.
            let mut total_pole_keys: HashSet<String> = HashSet::new();
            for want in g.names().iter().take(count) {
                if let Some((a, b)) = parse_bipolar_pair(want) {
                    total_pole_keys.insert(name_key(a));
                    total_pole_keys.insert(name_key(b));
                }
            }

            // First pass: resolve pairs whose both poles exist with a matching reference suffix.
            let mut used_poles: Vec<usize> = Vec::new();
            let mut derived_count = 0usize;
            let mut need_interp_pairs: Vec<(usize, String, String, String)> = Vec::new();
            let mut unresolved_bipolar: Vec<String> = Vec::new();

            for (slot, want) in unmatched_slots {
                let Some((pos_raw, neg_raw)) = parse_bipolar_pair(&want) else {
                    missing_named.push(want);
                    continue;
                };
                let kp = name_key(pos_raw);
                let kn = name_key(neg_raw);
                match (mono_map.get(&kp), mono_map.get(&kn)) {
                    (Some(&(ip, ref rp)), Some(&(in_, ref rn))) if rp == rn => {
                        picks[slot] = RowSource::Derived {
                            label:        format!("{}−{}", rec.channels[ip].name, rec.channels[in_].name),
                            terms:        merge_terms([(ip, 1.0), (in_, -1.0)]),
                            interpolated: false,
                        };
                        used_poles.push(ip);
                        used_poles.push(in_);
                        derived_count += 1;
                    }
                    (Some(_), Some(_)) => {
                        // Mixed reference suffixes (e.g. Fp1-A1 vs F7-A2): refuse subtraction.
                        unresolved_bipolar.push(want);
                    }
                    _ => {
                        let pos_s = pos_raw.to_string();
                        let neg_s = neg_raw.to_string();
                        need_interp_pairs.push((slot, want, pos_s, neg_s));
                    }
                }
            }

            if !need_interp_pairs.is_empty() {
                if can_interp {
                    // Collect unique missing poles in stable first-seen order.
                    let mut missing_pole_keys: Vec<String> = Vec::new();
                    let mut missing_pole_names: Vec<String> = Vec::new();
                    let mut seen_missing: HashSet<String> = HashSet::new();
                    for (_, _, pos_raw, neg_raw) in &need_interp_pairs {
                        for raw in [pos_raw, neg_raw] {
                            let k = name_key(raw);
                            if !mono_map.contains_key(&k) && seen_missing.insert(k.clone()) {
                                missing_pole_keys.push(k);
                                missing_pole_names.push(raw.clone());
                            }
                        }
                    }

                    let total_count = total_pole_keys.len().max(1);
                    let missing_count = missing_pole_names.len();
                    let frac = missing_count as f32 / total_count as f32;
                    let over_cap = frac > opts.max_interp_frac + 1e-6;
                    if over_cap && !opts.override_interp_cap {
                        return Err(ContractError::InterpolationCapExceeded {
                            group: g.name.clone(),
                            missing: missing_pole_names,
                            missing_count,
                            total_count,
                            max_frac: opts.max_interp_frac,
                        });
                    }

                    let donor_ref = dominant_monopolar_ref(rec).unwrap_or_default();
                    // Verify every present pole paired with an interpolated pole shares `donor_ref`.
                    for (_, _, pos_raw, neg_raw) in &need_interp_pairs {
                        for raw in [pos_raw, neg_raw] {
                            if let Some((_, r)) = mono_map.get(&name_key(raw)) {
                                if r != &donor_ref {
                                    return Err(ContractError::CannotInterpolate {
                                        group: g.name.clone(),
                                        missing: missing_pole_names,
                                        reason: format!(
                                            "electrode {raw} uses reference \"{r}\" which differs \
                                             from spline donor reference \"{donor_ref}\""
                                        ),
                                    });
                                }
                            }
                        }
                    }

                    let spline_rows = build_spline_map(rec, &missing_pole_names, &donor_ref)
                        .map_err(|reason| ContractError::CannotInterpolate {
                            group: g.name.clone(),
                            missing: missing_pole_names.clone(),
                            reason,
                        })?;
                    let mut spline_by_key: HashMap<String, Vec<(usize, f64)>> = HashMap::new();
                    for (k, terms) in missing_pole_keys.into_iter().zip(spline_rows) {
                        spline_by_key.insert(k, terms);
                    }

                    for (slot, _want, pos_raw, neg_raw) in need_interp_pairs {
                        let kp = name_key(&pos_raw);
                        let kn = name_key(&neg_raw);
                        let (pos_terms, pos_lbl) = if let Some(&(ip, _)) = mono_map.get(&kp) {
                            used_poles.push(ip);
                            (vec![(ip, 1.0)], rec.channels[ip].name.to_string())
                        } else {
                            (spline_by_key[&kp].clone(), format!("interp({pos_raw})"))
                        };
                        let (neg_terms, neg_lbl) = if let Some(&(in_, _)) = mono_map.get(&kn) {
                            used_poles.push(in_);
                            (vec![(in_, 1.0)], rec.channels[in_].name.to_string())
                        } else {
                            (spline_by_key[&kn].clone(), format!("interp({neg_raw})"))
                        };
                        let combined = merge_terms(
                            pos_terms.into_iter()
                                .chain(neg_terms.into_iter().map(|(i, w)| (i, -w))),
                        );
                        picks[slot] = RowSource::Derived {
                            label:        format!("{pos_lbl}−{neg_lbl}"),
                            terms:        combined,
                            interpolated: true,
                        };
                        derived_count += 1;
                    }
                    adaptations.push(Adaptation::Interpolated {
                        group:    g.name.clone(),
                        channels: missing_pole_names,
                        total:    total_count,
                        over_cap,
                    });
                } else {
                    for (_, want, _, _) in need_interp_pairs {
                        unresolved_bipolar.push(want);
                    }
                }
            }

            for i in used_poles {
                claimed[i] = true;
            }
            if derived_count > 0 {
                adaptations.push(Adaptation::BipolarDerived {
                    group: g.name.clone(), derived: derived_count, total: count,
                });
            }
            missing_named.extend(unresolved_bipolar);
        } else if can_interp {
            // Monopolar / Any / Average spline synthesis for missing named electrodes.
            let missing_names: Vec<String> = unmatched_slots.iter().map(|(_, w)| w.clone()).collect();
            if matches!(eff_ref, ReferenceKind::Csd | ReferenceKind::Bipolar) {
                return Err(ContractError::CannotInterpolate {
                    group:   g.name.clone(),
                    missing: missing_names,
                    reason:  format!("cannot spline-interpolate {} recordings", eff_ref.label()),
                });
            }
            let total_count = named.max(1);
            let missing_count = missing_names.len();
            let frac = missing_count as f32 / total_count as f32;
            let over_cap = frac > opts.max_interp_frac + 1e-6;
            if over_cap && !opts.override_interp_cap {
                return Err(ContractError::InterpolationCapExceeded {
                    group: g.name.clone(),
                    missing: missing_names,
                    missing_count,
                    total_count,
                    max_frac: opts.max_interp_frac,
                });
            }
            let donor_ref = dominant_monopolar_ref(rec).unwrap_or_default();
            let spline_rows = build_spline_map(rec, &missing_names, &donor_ref)
                .map_err(|reason| ContractError::CannotInterpolate {
                    group: g.name.clone(),
                    missing: missing_names.clone(),
                    reason,
                })?;
            for ((slot, want), terms) in unmatched_slots.into_iter().zip(spline_rows) {
                picks[slot] = RowSource::Derived {
                    label:        format!("interp({want})"),
                    terms,
                    interpolated: true,
                };
            }
            adaptations.push(Adaptation::Interpolated {
                group:    g.name.clone(),
                channels: missing_names,
                total:    total_count,
                over_cap,
            });
        } else {
            for (_, want) in unmatched_slots {
                missing_named.push(want);
            }
        }
    }

    // Kinds fill the rows beyond the named ones, in recording order.
    let kinds = g.kinds();
    let mut matched_by_kind = Vec::new();
    if !kinds.is_empty() {
        for (i, ch) in rec.channels.iter().enumerate() {
            // Skip anything another group named — same rule as the set path.
            let free = !claimed[i] && reserved[i].is_none_or(|o| o == gi);
            if free && kinds.contains(&ch.kind) { matched_by_kind.push(i); }
        }
    }
    let mut fill = matched_by_kind.iter().copied();
    for slot in picks.iter_mut().skip(named) {
        if !slot.is_pad() { continue; }
        match fill.next() {
            Some(i) => { claimed[i] = true; *slot = RowSource::Direct(i); }
            None    => break,
        }
    }

    // More matched than there were rows: report what this group did not take.  They stay
    // unclaimed, so a later group may still use them.
    let left_over: Vec<String> = fill.map(|i| rec.channels[i].name.to_string()).collect();
    if !left_over.is_empty() {
        let filled = picks.iter().filter(|p| !p.is_pad()).count();
        adaptations.push(Adaptation::Truncated {
            group:  g.name.clone(),
            found:  filled + left_over.len(),
            target: count,
            dropped: left_over,
        });
    }

    finish_fixed(g, count, picks, missing_named, adaptations)
}

/// Apply a fixed-width group's [`OnMissing`] policy to whatever the selector managed to
/// fill.  Shared by both selectors so the policy can never mean two different things.
fn finish_fixed(
    g:             &GroupSpec,
    count:         usize,
    picks:         Vec<RowSource>,
    missing_named: Vec<String>,
    adaptations:   &mut Vec<Adaptation>,
) -> Result<Vec<RowSource>, ContractError> {
    let found = picks.iter().filter(|p| !p.is_pad()).count();
    if found < count {
        match g.on_missing {
            OnMissing::Error if !missing_named.is_empty() =>
                return Err(ContractError::MissingNamed {
                    group: g.name.clone(), missing: missing_named }),
            OnMissing::Error =>
                return Err(ContractError::MissingChannels {
                    group: g.name.clone(), wants: count, found, kinds: g.kinds().to_vec() }),
            // Unnamed kind shortfalls cannot be spline-interpolated — only named electrodes
            // have target scalp coordinates.
            OnMissing::Interpolate =>
                return Err(ContractError::UnsupportedPolicy {
                    group: g.name.clone(), policy: OnMissing::Interpolate }),
            OnMissing::Pad => adaptations.push(Adaptation::Padded {
                group: g.name.clone(), found, target: count }),
        }
    }
    Ok(picks)
}

/// Find an unclaimed channel satisfying a manifest's requested name.  Prefers a whole-name
/// or stripped-prefix match (`"M2"` → `"M2"`, `"FP1-F7"` → `"EEG FP1-F7"`) before a token
/// match (`"M2"` → `"EEG C3-M2"`), and never lets a token fallback steal a channel reserved
/// by a later group's exact match.
fn find_named(
    want:     &str,
    gi:       usize,
    reserved: &[Option<usize>],
    rec:      &Recording<'_>,
    claimed:  &[bool],
) -> Option<usize> {
    let key = name_key(want);
    let skey = stripped_key(want);
    if key.is_empty() && skey.is_empty() {
        return None;
    }
    let free = |i: &usize| !claimed[*i];
    let exact = |name: &str| {
        let k1 = name_key(name);
        let k2 = stripped_key(name);
        (!key.is_empty() && (k1 == key || k2 == key))
            || (!skey.is_empty() && (k1 == skey || k2 == skey))
    };
    (0..rec.channels.len()).filter(free)
        .find(|&i| exact(rec.channels[i].name))
        .or_else(|| (0..rec.channels.len())
            .filter(free)
            .filter(|&i| reserved[i].is_none_or(|o| o == gi))
            .find(|&i| {
                let toks = name_tokens(rec.channels[i].name);
                (!key.is_empty() && toks.contains(&key))
                    || (!skey.is_empty() && toks.contains(&skey))
            }))
}

/// Apply per-window, per-channel normalization to an `F32` windowed tensor in place,
/// Prepared continuous per-row signals ready to be sliced into window batches on demand
/// without allocating the full `[N_total, C, L]` tensor in RAM.
pub struct PreparedSignal {
    /// One prepared signal per contract row (`None` = zero-padded row, no allocation).
    channels:         Vec<Option<Vec<f32>>>,
    pub total_samples: usize,
    pub n:            usize,
    pub valid_len:    Vec<usize>,
    pub channel_mask: Vec<bool>,
    pub row_source:   Vec<Option<String>>,
    pub row_pos:      Vec<Option<[f32; 3]>>,
    pub row_anode_pos: Vec<Option<[f32; 3]>>,
    pub row_kind:     Vec<ChannelKind>,
    pub event_labels: Vec<Option<String>>,
    pub groups:       Vec<(String, Range<usize>)>,
    pub starts:       Vec<usize>,
    pub window_len:   usize,
    pub sfreq:        f32,
    pub adaptations:  Vec<Adaptation>,
    window:           WindowSpec,
    patch:            Option<PatchSpec>,
    dtype:            Dtype,
    window_norm:      Option<WindowNorm>,
    baseline_samples: Option<(usize, usize)>,
}

impl PreparedSignal {
    /// Number of rows on the channel axis (including zero-padded rows).
    pub fn n_rows(&self) -> usize { self.channels.len() }

    /// Borrow one prepared continuous row (`None` for a zero-padded row).
    pub fn row_slice(&self, row: usize) -> Option<&[f32]> {
        self.channels.get(row).and_then(|c| c.as_deref())
    }

    /// Borrow all prepared continuous rows (`None` for zero-padded rows).
    pub fn row_slices(&self) -> Vec<Option<&[f32]>> {
        self.channels.iter().map(|c| c.as_deref()).collect()
    }

    /// Replace sliding windows with event-locked epochs when `seg` is
    /// [`crate::infer::manifest::Segmentation::Triggered`].  Returns the resulting epoch count.
    pub fn apply_triggered_events(
        &mut self,
        anns: &[crate::io::Annotation],
        seg:  &crate::infer::manifest::Segmentation,
    ) -> usize {
        let crate::infer::manifest::Segmentation::Triggered {
            labels, tmin_s, tmax_s, baseline_s,
        } = seg else {
            return self.n;
        };
        if !tmin_s.is_finite() || !tmax_s.is_finite() || tmax_s <= tmin_s || self.sfreq <= 0.0 {
            self.starts.clear();
            self.valid_len.clear();
            self.event_labels.clear();
            self.n = 0;
            return 0;
        }
        let sf = self.sfreq as f64;
        let win_len = ((tmax_s - tmin_s) * sf).round().max(1.0) as usize;
        let mut starts = Vec::new();
        let mut event_labels = Vec::new();
        for ann in anns {
            let txt = ann.text.trim();
            if txt.is_empty() {
                continue;
            }
            let matched = if labels.is_empty() {
                !crate::infer::predict::is_bad_annotation(txt)
            } else {
                labels.iter().any(|l| l.trim().eq_ignore_ascii_case(txt))
            };
            if !matched {
                continue;
            }
            let s = ((ann.onset_s + tmin_s) * sf).round() as isize;
            if s < 0 {
                continue;
            }
            let su = s as usize;
            if su + win_len <= self.total_samples {
                starts.push(su);
                event_labels.push(Some(txt.to_string()));
            }
        }
        self.n = starts.len();
        self.starts = starts;
        self.valid_len = vec![win_len; self.n];
        self.window_len = win_len;
        self.window.len = win_len;
        self.event_labels = event_labels;
        self.baseline_samples = baseline_s.and_then(|(b0, b1)| {
            if !b0.is_finite() || !b1.is_finite() || b1 <= b0 {
                return None;
            }
            let lo = ((b0 - tmin_s) * sf).round().clamp(0.0, win_len as f64) as usize;
            let hi = ((b1 - tmin_s) * sf).round().clamp(0.0, win_len as f64) as usize;
            (hi > lo).then_some((lo, hi))
        });
        self.n
    }

    /// Slice `take` windows starting at `start`, narrowed to `rows` on the channel axis,
    /// applying any declared baseline correction and `window_norm` per `(window, row)`
    /// identically to [`TensorPlan::run`].
    pub fn slice_batch(&self, rows: &Range<usize>, start: usize, take: usize) -> Tensor {
        let actual_take = take.min(self.n.saturating_sub(start));
        let r_start = rows.start.min(self.channels.len());
        let r_end   = rows.end.min(self.channels.len()).max(r_start);
        let need_f32_post = self.window_norm.is_some() || self.baseline_samples.is_some();
        let build_dtype = if need_f32_post && self.dtype == Dtype::F16 {
            Dtype::F32
        } else {
            self.dtype
        };
        let mut tensor = super::window_range_opt(
            &self.channels,
            &self.starts,
            r_start..r_end,
            start,
            actual_take,
            self.window,
            self.patch,
            build_dtype,
        );
        if let Some((b0, b1)) = self.baseline_samples {
            apply_baseline_correction(
                &mut tensor,
                actual_take,
                &self.channel_mask[r_start..r_end],
                b0,
                b1,
            );
        }
        if let Some(wn) = self.window_norm {
            apply_window_norm(
                &mut tensor,
                actual_take,
                &self.channel_mask[r_start..r_end],
                &self.valid_len[start..start + actual_take],
                wn,
            );
        }
        if build_dtype != self.dtype && self.dtype == Dtype::F16 {
            if let TensorData::F32(vals) = tensor.data {
                tensor.data = TensorData::F16(vals.into_iter().map(super::f16_bits).collect());
            }
        }
        tensor
    }

    /// Window `i`'s nominal span in the recording, in seconds.
    pub fn window_span_s(&self, i: usize) -> (f64, f64) {
        let sf = self.sfreq as f64;
        let start = self.starts.get(i).copied().unwrap_or(0) as f64 / sf;
        (start, start + self.window_len as f64 / sf)
    }

    /// Materialise the entire `[N, C, ...]` [`ModelInput`] tensor at once.
    pub fn into_model_input(self) -> ModelInput {
        let tensor = self.slice_batch(&(0..self.channels.len()), 0, self.n);
        ModelInput {
            tensor,
            n:            self.n,
            valid_len:    self.valid_len,
            channel_mask: self.channel_mask,
            row_source:   self.row_source,
            row_pos:      self.row_pos,
            row_anode_pos: self.row_anode_pos,
            row_kind:     self.row_kind,
            event_labels: self.event_labels,
            groups:       self.groups,
            starts:       self.starts,
            window_len:   self.window_len,
            sfreq:        self.sfreq,
            adaptations:  self.adaptations,
        }
    }
}

/// Apply per-window, per-channel normalization in place on an `F32` tensor,
/// skipping padded rows (`!channel_mask[ri]`) and honoring `valid_len` for unpatched `[N, C, T]` windows.
fn apply_baseline_correction(
    tensor:       &mut Tensor,
    n_windows:    usize,
    channel_mask: &[bool],
    b0:           usize,
    b1:           usize,
) {
    let TensorData::F32(ref mut data) = tensor.data else { return };
    if tensor.shape.len() < 3 || b1 <= b0 { return; }
    let c = tensor.shape[1];
    let inner: usize = tensor.shape[2..].iter().product();
    if c == 0 || inner == 0 { return; }
    let lo = b0.min(inner);
    let hi = b1.min(inner);
    if hi <= lo { return; }
    let count = (hi - lo) as f64;

    for wi in 0..n_windows {
        for (ri, &is_real) in channel_mask.iter().enumerate().take(c) {
            if !is_real { continue; }
            let base = (wi * c + ri) * inner;
            let slice = &mut data[base..base + inner];
            let mean = slice[lo..hi].iter().map(|&v| v as f64).sum::<f64>() / count;
            let mean_f32 = mean as f32;
            for v in slice.iter_mut() {
                *v -= mean_f32;
            }
        }
    }
}

fn resolve_channel_coords(
    name:     &str,
    measured: Option<[f32; 3]>,
) -> (Option<[f32; 3]>, Option<[f32; 3]>) {
    if measured.is_some() {
        return (measured, measured);
    }
    let clean = name.trim();
    let stripped = clean
        .strip_prefix("EEG ")
        .or_else(|| clean.strip_prefix("eeg "))
        .unwrap_or(clean);
    // Check explicit two-electrode bipolar pairs (e.g. `FP1-F7`) before single-name lookup,
    // because `topo::lookup` strips `-<suffix>` and would otherwise return only the anode.
    if let Some((a, b)) = stripped.split_once('-') {
        let pa = crate::topo::lookup(a.trim()).map(|e| e.pos3);
        let pb = crate::topo::lookup(b.trim()).map(|e| e.pos3);
        if let (Some(va), Some(vb)) = (pa, pb) {
            let mid = [
                0.5 * (va[0] + vb[0]),
                0.5 * (va[1] + vb[1]),
                0.5 * (va[2] + vb[2]),
            ];
            return (Some(mid), Some(va));
        }
    }
    if let Some(e) = crate::topo::lookup(name) {
        return (Some(e.pos3), Some(e.pos3));
    }
    (None, None)
}

fn apply_window_norm(
    tensor:       &mut Tensor,
    n_windows:    usize,
    channel_mask: &[bool],
    valid_len:    &[usize],
    mode:         WindowNorm,
) {
    let TensorData::F32(ref mut data) = tensor.data else { return };
    if tensor.shape.len() < 3 { return; }
    let c = tensor.shape[1];
    let inner: usize = tensor.shape[2..].iter().product();
    let is_unpatched = tensor.shape.len() == 3;
    if c == 0 || inner == 0 { return; }

    for wi in 0..n_windows {
        let active_len = if is_unpatched {
            valid_len.get(wi).copied().unwrap_or(inner).min(inner)
        } else {
            inner
        };
        if active_len == 0 { continue; }
        for (ri, &is_real) in channel_mask.iter().enumerate().take(c) {
            if !is_real { continue; }
            let base = (wi * c + ri) * inner;
            let slice = &mut data[base..base + active_len];
            match mode {
                WindowNorm::ZScore { clamp } =>
                    dsp::normalize::zscore(slice, clamp.unwrap_or(f32::INFINITY)),
                WindowNorm::Robust { clamp } =>
                    dsp::normalize::robust(slice, clamp.unwrap_or(f32::INFINITY)),
                WindowNorm::QuantileAbs { q, eps } =>
                    dsp::normalize::quantile_abs(slice, q, eps),
                WindowNorm::MinMax { low, high } =>
                    dsp::normalize::minmax(slice, low, high),
            }
        }
    }
}

impl TensorPlan {
    /// Prepare continuous per-row signals without allocating the full `[N_total, C, ...]`
    /// windowed tensor.  Feed the result to `Pipeline::run_streaming` to keep peak RAM
    /// proportional to batch size rather than total window count.
    pub fn prepare(&self, rec: &Recording<'_>) -> PreparedSignal {
        let prep_chain = if self.prep_filters.is_empty() {
            None
        } else {
            Some(dsp::FilterChain::design_for_kinds(
                &self.prep_filters, self.prep_filter_scope, &self.row_kinds, self.src_sfreq,
            ))
        };

        // Helper: resample an f32 signal (with f64 DC-demean/restore on Polyphase to match
        // `ExportData::resample`, while keeping Linear bit-identical for SleepFM parity).
        let resample_f32 = |samples: Vec<f32>| -> Vec<f32> {
            match self.resample_from {
                Some(from) => {
                    if self.resample_method == ResampleMethod::Polyphase && !samples.is_empty() {
                        let mut sum = 0.0_f64;
                        let mut count = 0usize;
                        for &v in &samples {
                            if v.is_finite() {
                                sum += v as f64;
                                count += 1;
                            }
                        }
                        let mean = if count > 0 { sum / count as f64 } else { 0.0 };
                        let x: Vec<f64> = samples.iter()
                            .map(|&v| if v.is_finite() { v as f64 - mean } else { 0.0 })
                            .collect();
                        dsp::resample_with(&x, from as f64, self.sfreq as f64, self.resample_method)
                            .into_iter().map(|v| (v + mean) as f32).collect()
                    } else {
                        let x: Vec<f64> = samples.iter()
                            .map(|&v| if v.is_finite() { v as f64 } else { 0.0 })
                            .collect();
                        dsp::resample_with(&x, from as f64, self.sfreq as f64, self.resample_method)
                            .into_iter().map(|v| v as f32).collect()
                    }
                }
                None => samples,
            }
        };

        // Prepare each row's samples in parallel: unit-scale → materialize Direct/Derived →
        // ephemeral prep filter (at `src_sfreq`, matching `ExportData::apply_filter`) →
        // resample → whole-channel normalize.
        let prepared: Vec<Option<Vec<f32>>> = self.rows.par_iter().enumerate().map(|(row_idx, src)| {
            let mut s: Vec<f32> = match src {
                RowSource::Pad => return None,
                RowSource::Direct(idx) => {
                    let ch = rec.channels.get(*idx)?;
                    let u_scale = self.source_unit_scales.get(*idx).copied().unwrap_or(1.0);
                    let scaled = (u_scale - 1.0).abs() > 1e-9;
                    let u_f32 = u_scale as f32;
                    ch.samples.iter().map(|&v| {
                        if v.is_finite() {
                            if scaled { v * u_f32 } else { v }
                        } else {
                            0.0
                        }
                    }).collect()
                }
                RowSource::Derived { terms, .. } => {
                    let len = terms.iter()
                        .filter_map(|&(i, _)| rec.channels.get(i).map(|c| c.samples.len()))
                        .max()
                        .unwrap_or(rec.n_samples);
                    let mut x = vec![0.0_f64; len];
                    for &(idx, w) in terms {
                        if let Some(ch) = rec.channels.get(idx) {
                            let u_scale = self.source_unit_scales.get(idx).copied().unwrap_or(1.0);
                            let scaled = (u_scale - 1.0).abs() > 1e-9;
                            let u_f32 = u_scale as f32;
                            for (dst, &v) in x.iter_mut().zip(ch.samples.iter()) {
                                if v.is_finite() {
                                    let sv = if scaled { (v * u_f32) as f64 } else { v as f64 };
                                    *dst += w * sv;
                                }
                            }
                        }
                    }
                    x.into_iter().map(|v| v as f32).collect()
                }
            };

            if let Some(chain) = &prep_chain {
                if chain.should_filter(row_idx) && !s.is_empty() {
                    let mut buf: Vec<f64> = s.iter().map(|&v| v as f64).collect();
                    chain.apply_zero_phase_ch(row_idx, &mut buf);
                    for (dst, v) in s.iter_mut().zip(buf) {
                        *dst = v as f32;
                    }
                }
            }

            let mut s = resample_f32(s);
            let norm = self.row_normalize.get(row_idx).copied().unwrap_or(self.normalize);
            dsp::normalize::apply(&mut s, norm, self.clamp.unwrap_or(f32::INFINITY));
            Some(s)
        }).collect();

        // Resampled length from the widest real row, falling back to `rec.n_samples`.
        let total_samples = prepared.iter().flatten().map(Vec::len).max().unwrap_or_else(|| {
            match self.resample_from {
                Some(from) => dsp::resampled_len_with(
                    rec.n_samples, from as f64, self.sfreq as f64, self.resample_method),
                None => rec.n_samples,
            }
        });
        let starts = window_starts(total_samples, self.window);
        let n = starts.len();
        let l = self.window.len;
        let valid_len: Vec<usize> = starts.iter().map(|&s| (total_samples - s).min(l)).collect();

        let mut row_pos = Vec::with_capacity(self.rows.len());
        let mut row_anode_pos = Vec::with_capacity(self.rows.len());
        let mut row_kind = Vec::with_capacity(self.rows.len());
        for r in &self.rows {
            match r {
                RowSource::Pad => {
                    row_pos.push(None);
                    row_anode_pos.push(None);
                    row_kind.push(ChannelKind::Misc);
                }
                RowSource::Direct(i) => {
                    if let Some(ch) = rec.channels.get(*i) {
                        let (mid, anode) = resolve_channel_coords(ch.name, ch.pos);
                        row_pos.push(mid);
                        row_anode_pos.push(anode);
                        row_kind.push(ch.kind);
                    } else {
                        row_pos.push(None);
                        row_anode_pos.push(None);
                        row_kind.push(ChannelKind::Misc);
                    }
                }
                RowSource::Derived { terms, label, .. } => {
                    let dom_idx = terms
                        .iter()
                        .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
                        .map(|&(idx, _)| idx);
                    let kind = dom_idx
                        .and_then(|i| rec.channels.get(i))
                        .map_or(ChannelKind::Eeg, |c| c.kind);
                    let pos_for = |idx: usize| -> Option<[f32; 3]> {
                        let ch = rec.channels.get(idx)?;
                        ch.pos.or_else(|| crate::topo::lookup(ch.name).map(|e| e.pos3))
                    };
                    let (mid, anode) = if terms.len() == 2
                        && (terms[0].1 * terms[1].1) < 0.0
                    {
                        let (a_idx, b_idx) = if terms[0].1 > 0.0 {
                            (terms[0].0, terms[1].0)
                        } else {
                            (terms[1].0, terms[0].0)
                        };
                        match (pos_for(a_idx), pos_for(b_idx)) {
                            (Some(va), Some(vb)) => (
                                Some([
                                    0.5 * (va[0] + vb[0]),
                                    0.5 * (va[1] + vb[1]),
                                    0.5 * (va[2] + vb[2]),
                                ]),
                                Some(va),
                            ),
                            (Some(va), None) => (Some(va), Some(va)),
                            _ => resolve_channel_coords(label, None),
                        }
                    } else if let Some(di) = dom_idx {
                        let p = pos_for(di);
                        (p, p)
                    } else {
                        resolve_channel_coords(label, None)
                    };
                    row_pos.push(mid);
                    row_anode_pos.push(anode);
                    row_kind.push(kind);
                }
            }
        }

        PreparedSignal {
            channels:     prepared,
            total_samples,
            n,
            valid_len,
            channel_mask: self.rows.iter().map(|r| !r.is_pad()).collect(),
            row_source:   self.rows.iter().map(|r| match r {
                              RowSource::Pad => None,
                              RowSource::Direct(i) => rec.channels.get(*i).map(|c| c.name.to_string()),
                              RowSource::Derived { label, .. } => Some(label.clone()),
                          }).collect(),
            row_pos,
            row_anode_pos,
            row_kind,
            event_labels: Vec::new(),
            groups:       self.groups.clone(),
            starts,
            window_len:   l,
            sfreq:        self.sfreq,
            adaptations:  self.adaptations.clone(),
            window:       self.window,
            patch:        self.patch,
            dtype:        self.dtype,
            window_norm:  self.window_norm,
            baseline_samples: None,
        }
    }

    /// Build the full tensor.  Total by construction: [`ModelManifest::compile`] already
    /// resolved every row and rejected every contract this recording cannot satisfy.
    pub fn run(&self, rec: &Recording<'_>) -> ModelInput {
        self.prepare(rec).into_model_input()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::infer::manifest::{ChannelSelect, InputSpec, OutputKind, OutputSpec, PatchSecs};
    use crate::infer::TensorData;

    // ── Fixtures ──

    struct Chans { names: Vec<String>, kinds: Vec<ChannelKind>, data: Vec<Vec<f32>> }

    /// Build an owned channel set; `refs()` borrows it into `ChannelRef`s.
    fn chans(spec: &[(&str, ChannelKind, &[f32])]) -> Chans {
        Chans {
            names: spec.iter().map(|(n, _, _)| n.to_string()).collect(),
            kinds: spec.iter().map(|(_, k, _)| *k).collect(),
            data:  spec.iter().map(|(_, _, d)| d.to_vec()).collect(),
        }
    }

    impl Chans {
        fn refs(&self) -> Vec<ChannelRef<'_>> {
            (0..self.names.len()).map(|i| ChannelRef::new(
                &self.names[i], self.kinds[i], &self.data[i],
            )).collect()
        }
    }

    fn rec<'a>(c: &'a [ChannelRef<'a>], sfreq: f32) -> Recording<'a> {
        Recording::new(c, sfreq, Applied::default())
    }

    /// `n` samples of a ramp scaled by `mul`, so channels stay distinguishable.
    fn ramp(n: usize, mul: f32) -> Vec<f32> {
        (0..n).map(|i| i as f32 * mul).collect()
    }

    /// A manifest with one group; window/hop in seconds against `sfreq_hz`.
    fn manifest(sfreq: f32, window_s: f64, hop_s: f64, groups: Vec<GroupSpec>) -> ModelManifest {
        ModelManifest {
            version: MANIFEST_VERSION,
            name:    "test".into(),
            backend: Default::default(),
            input:   InputSpec { sfreq_hz: sfreq, window_s, hop_s, pad_last: false,
                                 patch: None, normalize: Normalize::Off, clamp: Some(16.0),
                                 dtype: Dtype::F32, input_name: String::new(),
                                 ..InputSpec::default() },
            groups,
            min_groups: None,
            stages:  Vec::new(),
            output:  OutputSpec { kind: OutputKind::Logits, dim: 0, labels: Vec::new(),
                                  output_name: String::new(), span_s: None, presentation: None },
            license: None, source: None, verified: None,
        }
    }

    fn group(name: &str, count: usize, select: ChannelSelect, on_missing: OnMissing) -> GroupSpec {
        GroupSpec { name: name.into(), count: Some(count), select, on_missing,
                    input_name: String::new(), optional: false }
    }

    /// A group with no declared width — as wide as whatever it matches.
    fn dyn_group(name: &str, select: ChannelSelect, on_missing: OnMissing) -> GroupSpec {
        GroupSpec { name: name.into(), count: None, select, on_missing,
                    input_name: String::new(), optional: false }
    }

    fn kinds(k: &[ChannelKind]) -> ChannelSelect { ChannelSelect::Kinds { kinds: k.to_vec() } }
    fn names(n: &[&str]) -> ChannelSelect {
        ChannelSelect::Names { names: n.iter().map(|s| s.to_string()).collect() }
    }
    /// A name *set* (alias table) plus optional kind fallback — the `AnyOf` selector.
    fn any_of(n: &[&str], k: &[ChannelKind]) -> ChannelSelect {
        ChannelSelect::AnyOf { names: n.iter().map(|s| s.to_string()).collect(),
                               kinds: k.to_vec() }
    }

    // ── Dynamic groups + name-set selection ──

    /// A dynamic group is exactly as wide as what it matched, and pads **nothing** — so
    /// its rows are all real signal and the channel mask is all-true.  That is what lets a
    /// masked encoder be fed honestly instead of being handed zeros to ignore.
    #[test]
    fn dynamic_group_takes_every_match_and_pads_nothing() {
        let c = chans(&[("C3", ChannelKind::Eeg, &ramp(40, 1.0)),
                        ("C4", ChannelKind::Eeg, &ramp(40, 2.0)),
                        ("O1", ChannelKind::Eeg, &ramp(40, 3.0)),
                        ("ECG", ChannelKind::Ecg, &ramp(40, 4.0))]);
        let r = c.refs();
        let m = manifest(4.0, 1.0, 1.0,
            vec![dyn_group("bas", kinds(&[ChannelKind::Eeg]), OnMissing::Error)]);
        let plan = m.compile(&rec(&r, 4.0)).expect("three EEG channels is a valid width");
        assert_eq!(plan.n_rows(), 3, "sized from the recording, not the manifest");
        assert!(plan.is_exact(), "nothing was adapted: {:?}", plan.adaptations);

        let out = plan.run(&rec(&r, 4.0));
        assert_eq!(out.tensor.shape, vec![10, 3, 4]);
        assert!(out.channel_mask.iter().all(|&m| m), "a dynamic group never pads");
        assert_eq!(out.row_source, vec![Some("C3".into()), Some("C4".into()), Some("O1".into())]);
    }

    /// A dynamic group that matches nothing is fatal even under `Pad`, because there is no
    /// width to pad to — zero rows would collapse the channel axis and the model would
    /// score whatever was left.
    #[test]
    fn dynamic_group_with_no_matches_is_refused_by_name() {
        for policy in [OnMissing::Error, OnMissing::Pad] {
            let c = chans(&[("ECG", ChannelKind::Ecg, &ramp(40, 1.0))]);
            let r = c.refs();
            let m = manifest(4.0, 1.0, 1.0,
                vec![dyn_group("BAS", any_of(&["C3", "O1"], &[ChannelKind::Eeg]), policy)]);
            let err = m.compile(&rec(&r, 4.0)).unwrap_err();
            assert_eq!(err, ContractError::EmptyGroup {
                group: "BAS".into(), kinds: vec![ChannelKind::Eeg], named: 2 }, "{policy:?}");
            assert!(err.to_string().contains("BAS"), "the message must name the group");
        }
    }

    /// `AnyOf` is a membership test over an alias table: channels come out in **recording**
    /// order regardless of where they sit in the list, and a table far longer than the
    /// group is normal rather than an error.
    #[test]
    fn any_of_matches_by_set_membership_in_recording_order() {
        let c = chans(&[("Airflow", ChannelKind::Resp, &ramp(40, 1.0)),
                        ("SpO2",    ChannelKind::Spo2, &ramp(40, 2.0)),
                        ("C3",      ChannelKind::Eeg,  &ramp(40, 3.0))]);
        let r = c.refs();
        // The table lists SpO2 before Airflow, and names channels that are not present —
        // both of which a positional selector would trip over.
        let m = manifest(4.0, 1.0, 1.0, vec![dyn_group(
            "RESP", any_of(&["SpO2", "Airflow", "Thorax", "Abdomen", "Snore"], &[]),
            OnMissing::Error)]);
        let out = m.compile(&rec(&r, 4.0)).expect("set selection").run(&rec(&r, 4.0));
        assert_eq!(out.row_source, vec![Some("Airflow".into()), Some("SpO2".into())],
                   "recording order, not manifest order");
    }

    /// Set membership reuses the name matcher's two tiers, so a compound label still finds
    /// its alias — `"EEG C3-M2"` is in a table that only lists `"C3"`.
    #[test]
    fn any_of_matches_compound_channel_labels() {
        let c = chans(&[("EEG C3-M2", ChannelKind::Eeg, &ramp(40, 1.0)),
                        ("C4-A1",     ChannelKind::Eeg, &ramp(40, 2.0)),
                        ("Chin EMG",  ChannelKind::Emg, &ramp(40, 3.0))]);
        let r = c.refs();
        let m = manifest(4.0, 1.0, 1.0,
            vec![dyn_group("BAS", any_of(&["C3", "C4-A1"], &[]), OnMissing::Error)]);
        let out = m.compile(&rec(&r, 4.0)).expect("compound labels match").run(&rec(&r, 4.0));
        assert_eq!(out.row_source,
                   vec![Some("EEG C3-M2".into()), Some("C4-A1".into())]);
    }

    /// An alias table is allowed to dwarf a fixed row count — it is not a row layout.  The
    /// positional selector keeps the opposite rule, and that asymmetry is the point.
    #[test]
    fn a_name_set_may_exceed_the_row_count_but_a_layout_may_not() {
        let c = chans(&[("C3", ChannelKind::Eeg, &ramp(40, 1.0)),
                        ("C4", ChannelKind::Eeg, &ramp(40, 2.0))]);
        let r = c.refs();
        let table = ["C3", "C4", "O1", "O2", "F3", "F4"];

        let m = manifest(4.0, 1.0, 1.0,
            vec![group("bas", 2, any_of(&table, &[]), OnMissing::Error)]);
        let plan = m.compile(&rec(&r, 4.0)).expect("6 aliases for 2 rows is fine");
        assert_eq!(plan.n_rows(), 2);

        let m = manifest(4.0, 1.0, 1.0,
            vec![group("bas", 2, names(&table), OnMissing::Error)]);
        let err = m.compile(&rec(&r, 4.0)).unwrap_err();
        assert!(matches!(err, ContractError::BadSpec { what: "count", .. }), "{err:?}");
    }

    /// **A name beats an inferred kind, whichever group asked first.**
    ///
    /// The layout is a real one (PhysioNet Challenge 2018), and it broke the old rule:
    /// every ExG trace in that file is declared in µV, and an unrecognised µV channel is
    /// inferred as EEG (`ChannelMeta::resolve_file`).  So the chin EMG arrives typed
    /// `Eeg`, and a BAS group listed first would swallow it by kind before the EMG group —
    /// which names it outright — was ever consulted.
    #[test]
    fn a_named_channel_is_not_stolen_by_an_earlier_groups_kind_fallback() {
        let sig = ramp(40, 1.0);
        // `Chin1-Chin2` mistyped as Eeg, exactly as the real file loads it.
        let c = chans(&[("C3-M2",       ChannelKind::Eeg, &sig),
                        ("Chin1-Chin2", ChannelKind::Eeg, &sig),
                        ("ECG",         ChannelKind::Ecg, &sig)]);
        let r = c.refs();
        let m = manifest(4.0, 1.0, 1.0, vec![
            dyn_group("BAS", any_of(&["C3", "C3-M2"], &[ChannelKind::Eeg, ChannelKind::Eog]),
                      OnMissing::Error),
            dyn_group("EKG", any_of(&["ECG"], &[ChannelKind::Ecg]), OnMissing::Error),
            dyn_group("EMG", any_of(&["Chin1-Chin2", "Chin"], &[ChannelKind::Emg]),
                      OnMissing::Error),
        ]);
        let out = m.compile(&rec(&r, 4.0)).expect("every group is satisfiable")
                   .run(&rec(&r, 4.0));

        assert_eq!(out.group_rows("BAS"), Some(0..1), "BAS takes only what it named");
        assert_eq!(out.group_rows("EKG"), Some(1..2));
        assert_eq!(out.group_rows("EMG"), Some(2..3), "the chin trace reached EMG");
        assert_eq!(out.row_source, vec![Some("C3-M2".into()), Some("ECG".into()),
                                        Some("Chin1-Chin2".into())]);
    }

    /// A channel no group names still falls to whichever group's *kind* accepts it first —
    /// the reservation pass must not disable the kind fallback, only outrank it.
    #[test]
    fn an_unnamed_channel_still_falls_back_to_kinds() {
        let sig = ramp(40, 1.0);
        let c = chans(&[("Mystery7", ChannelKind::Eeg, &sig),
                        ("ECG",      ChannelKind::Ecg, &sig)]);
        let r = c.refs();
        let m = manifest(4.0, 1.0, 1.0, vec![
            dyn_group("BAS", any_of(&["C3"], &[ChannelKind::Eeg]), OnMissing::Error),
            dyn_group("EKG", any_of(&["ECG"], &[ChannelKind::Ecg]), OnMissing::Error),
        ]);
        let out = m.compile(&rec(&r, 4.0)).expect("kind fallback still fills BAS")
                   .run(&rec(&r, 4.0));
        assert_eq!(out.row_source,
                   vec![Some("Mystery7".into()), Some("ECG".into())]);
    }

    /// When two groups name the same channel the earlier one wins — the pre-existing
    /// tie-break, preserved so reservation does not quietly reorder anything.
    #[test]
    fn two_groups_naming_one_channel_resolve_to_the_earlier() {
        let sig = ramp(40, 1.0);
        let c = chans(&[("C3", ChannelKind::Eeg, &sig), ("O1", ChannelKind::Eeg, &sig)]);
        let r = c.refs();
        let m = manifest(4.0, 1.0, 1.0, vec![
            dyn_group("first",  any_of(&["C3"], &[]), OnMissing::Error),
            dyn_group("second", any_of(&["C3", "O1"], &[]), OnMissing::Error),
        ]);
        let out = m.compile(&rec(&r, 4.0)).expect("both groups fill").run(&rec(&r, 4.0));
        assert_eq!(out.row_source, vec![Some("C3".into()), Some("O1".into())]);
    }

    /// The manifest's resampler choice is honoured rather than silently upgraded — a model
    /// trained on linear interpolation must be fed linear interpolation.
    #[test]
    fn manifest_selects_the_resampler() {
        let c = chans(&[("C3", ChannelKind::Eeg, &ramp(512, 0.01))]);
        let r = c.refs();
        let run = |method| {
            let mut m = manifest(128.0, 1.0, 1.0,
                vec![group("bas", 1, kinds(&[ChannelKind::Eeg]), OnMissing::Error)]);
            m.input.resample = method;
            let out = m.compile(&rec(&r, 256.0)).expect("resamples").run(&rec(&r, 256.0));
            out.tensor.data.as_f32().unwrap().to_vec()
        };
        let poly = run(crate::dsp::ResampleMethod::Polyphase);
        let lin  = run(crate::dsp::ResampleMethod::Linear);
        assert_eq!(poly.len(), lin.len(), "same geometry either way");
        let diff = poly.iter().zip(&lin).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(diff > 1e-6, "the manifest's resampler was ignored");
    }

    // ── Validation (1-10) ──

    /// A group that cannot be filled and refuses to pad reports exactly what it wanted.
    #[test]
    fn missing_required_group_errors() {
        let c = chans(&[("ECG", ChannelKind::Ecg, &ramp(100, 1.0))]);
        let r = c.refs();
        let m = manifest(4.0, 1.0, 1.0,
            vec![group("eog", 2, kinds(&[ChannelKind::Eog]), OnMissing::Error)]);
        let err = m.compile(&rec(&r, 4.0)).unwrap_err();
        assert_eq!(err, ContractError::MissingChannels {
            group: "eog".into(), wants: 2, found: 0, kinds: vec![ChannelKind::Eog] });
        let msg = err.to_string();
        assert!(msg.contains("eog") && msg.contains('2') && msg.contains("has 0"), "{msg}");
    }

    /// An unimplemented policy fails loudly — it must never quietly fall back to padding.
    #[test]
    fn interpolate_policy_is_rejected_not_silent() {
        let c = chans(&[("Fp1", ChannelKind::Eeg, &ramp(100, 1.0))]);
        let r = c.refs();
        let m = manifest(4.0, 1.0, 1.0,
            vec![group("eeg", 4, kinds(&[ChannelKind::Eeg]), OnMissing::Interpolate)]);
        assert_eq!(m.compile(&rec(&r, 4.0)).unwrap_err(),
                   ContractError::UnsupportedPolicy {
                       group: "eeg".into(), policy: OnMissing::Interpolate });
    }

    /// …but a manifest that merely *declares* interpolation is fine when nothing is
    /// missing.  Rejecting it unconditionally would block a valid real-world manifest.
    #[test]
    fn interpolate_policy_ok_when_group_is_full() {
        let c = chans(&[("Fp1", ChannelKind::Eeg, &ramp(100, 1.0)),
                        ("Fp2", ChannelKind::Eeg, &ramp(100, 2.0))]);
        let r = c.refs();
        let m = manifest(4.0, 1.0, 1.0,
            vec![group("eeg", 2, kinds(&[ChannelKind::Eeg]), OnMissing::Interpolate)]);
        let plan = m.compile(&rec(&r, 4.0)).expect("full group compiles");
        assert!(plan.is_exact());
    }

    /// A manifest from the future is refused rather than half-read.
    #[test]
    fn future_version_rejected() {
        let c = chans(&[("Fp1", ChannelKind::Eeg, &ramp(100, 1.0))]);
        let r = c.refs();
        let mut m = manifest(4.0, 1.0, 1.0,
            vec![group("eeg", 1, kinds(&[ChannelKind::Eeg]), OnMissing::Pad)]);
        m.version = MANIFEST_VERSION + 1;
        assert_eq!(m.compile(&rec(&r, 4.0)).unwrap_err(),
                   ContractError::UnsupportedVersion {
                       found: MANIFEST_VERSION + 1, supported: MANIFEST_VERSION });
    }

    /// Nonsensical shapes are caught up front, not turned into an empty tensor.
    #[test]
    fn bad_specs_rejected() {
        let c = chans(&[("Fp1", ChannelKind::Eeg, &ramp(100, 1.0))]);
        let r = c.refs();
        let g = || vec![group("eeg", 1, kinds(&[ChannelKind::Eeg]), OnMissing::Pad)];
        for (m, what) in [
            (manifest(4.0, 0.0, 1.0, g()), "window_s"),
            (manifest(4.0, 1.0, 0.0, g()), "hop_s"),
            (manifest(0.0, 1.0, 1.0, g()), "sfreq_hz"),
            (manifest(4.0, 1.0, 1.0, Vec::new()), "groups"),
        ] {
            match m.compile(&rec(&r, 4.0)) {
                Err(ContractError::BadSpec { what: w, .. }) => assert_eq!(w, what),
                other => panic!("expected BadSpec({what}), got {:?}", other.err()),
            }
        }
    }

    /// A group cannot name more channels than it has rows — two disagreeing sources of
    /// truth would silently drop one of them.
    #[test]
    fn names_longer_than_count_rejected() {
        let c = chans(&[("C3", ChannelKind::Eeg, &ramp(100, 1.0))]);
        let r = c.refs();
        let m = manifest(4.0, 1.0, 1.0,
            vec![group("m", 2, names(&["C3", "C4", "Cz"]), OnMissing::Pad)]);
        match m.compile(&rec(&r, 4.0)) {
            Err(ContractError::BadSpec { what, .. }) => assert_eq!(what, "count"),
            other => panic!("expected BadSpec(count), got {:?}", other.err()),
        }
    }

    /// Resampling twice would cascade two anti-alias filters — refuse instead.
    #[test]
    fn already_resampled_conflict_errors() {
        let c = chans(&[("Fp1", ChannelKind::Eeg, &ramp(400, 1.0))]);
        let r = c.refs();
        let m = manifest(200.0, 1.0, 1.0,
            vec![group("eeg", 1, kinds(&[ChannelKind::Eeg]), OnMissing::Pad)]);
        let rec = Recording::new(&r, 128.0, Applied { resampled: true, ..Default::default() });
        assert_eq!(m.compile(&rec).unwrap_err(),
                   ContractError::AlreadyResampled { baked_hz: 128.0, wants_hz: 200.0 });
    }

    /// Already at the target rate is never an error, and costs no adaptation.
    #[test]
    fn matching_rate_never_errors() {
        let c = chans(&[("Fp1", ChannelKind::Eeg, &ramp(400, 1.0))]);
        let r = c.refs();
        let m = manifest(128.0, 1.0, 1.0,
            vec![group("eeg", 1, kinds(&[ChannelKind::Eeg]), OnMissing::Pad)]);
        let rec = Recording::new(&r, 128.0, Applied { resampled: true, ..Default::default() });
        let plan = m.compile(&rec).expect("same rate is fine");
        assert!(plan.is_exact(), "{:?}", plan.adaptations);
    }

    /// A **dry** compile — channel metadata with empty sample slices — produces exactly the
    /// plan the decoded recording produces.
    ///
    /// This is the guarantee the inference pane's pre-run verdict rests on: it compiles
    /// against nothing but names, kinds, the rate and a length, and then claims the run will
    /// do the same thing.  One code path makes that true by construction; this test is what
    /// stops a future change from quietly making `compile` sample-dependent again.
    #[test]
    fn dry_compile_matches_the_decoded_one() {
        let c = chans(&[("C3",    ChannelKind::Eeg, &ramp(1000, 1.0)),
                        ("C4",    ChannelKind::Eeg, &ramp(1000, 1.5)),
                        ("EOG-L", ChannelKind::Eog, &ramp(1000, 2.0)),
                        ("ECG",   ChannelKind::Ecg, &ramp(1000, 3.0))]);
        let wet = c.refs();
        // Three groups, one of them short of its declared width, so the comparison covers
        // padding and a leftover unclaimed channel as well as a plain match.
        let m = manifest(64.0, 2.0, 2.0,
            vec![group("eeg", 2, kinds(&[ChannelKind::Eeg]), OnMissing::Pad),
                 group("eog", 2, kinds(&[ChannelKind::Eog]), OnMissing::Pad)]);

        let wet_plan = m.compile(&Recording::new(&wet, 128.0, Applied::default()))
                        .expect("decoded recording meets the contract");

        // The same channels, described but never decoded.
        let dry: Vec<ChannelRef> = wet.iter()
            .map(|c| ChannelRef {
                name: c.name, kind: c.kind, unit: c.unit, unit_declared: c.unit_declared,
                pos: c.pos, samples: &[],
            })
            .collect();
        let dry_plan = m.compile(&Recording::dry(&dry, 128.0, 1000, Applied::default()))
                        .expect("dry recording meets the same contract");

        assert_eq!(wet_plan.rows,        dry_plan.rows);
        assert_eq!(wet_plan.groups,      dry_plan.groups);
        assert_eq!(wet_plan.adaptations, dry_plan.adaptations);
        assert_eq!(wet_plan.n_rows(),    dry_plan.n_rows());
        assert!(wet_plan.adaptations.iter().any(|a| matches!(a, Adaptation::Padded { .. })),
                "fixture should exercise padding: {:?}", wet_plan.adaptations);
    }

    /// The length carried on `Recording` is the one `TooShort` judges — a dry compile that
    /// understates it fails exactly as the decoded run would.
    #[test]
    fn dry_compile_honours_the_stated_length() {
        let c = chans(&[("Fp1", ChannelKind::Eeg, &[])]);
        let r = c.refs();
        let m = manifest(4.0, 10.0, 10.0,
            vec![group("eeg", 1, kinds(&[ChannelKind::Eeg]), OnMissing::Pad)]);
        // 10 s at 4 Hz needs 40 samples; claiming 8 is short.
        assert_eq!(m.compile(&Recording::dry(&r, 4.0, 8, Applied::default())).unwrap_err(),
                   ContractError::TooShort { samples: 8, needs: 40 });
        // Claiming enough compiles, with no samples anywhere in sight.
        assert!(m.compile(&Recording::dry(&r, 4.0, 40, Applied::default())).is_ok());
    }

    /// Normalizing twice is unrecoverable, so a conflict errors — but the *same* mode is
    /// simply skipped, and reported as skipped.
    #[test]
    fn normalize_conflict_errors_but_same_mode_is_skipped() {
        let c = chans(&[("Fp1", ChannelKind::Eeg, &ramp(100, 1.0))]);
        let r = c.refs();
        let mut m = manifest(4.0, 1.0, 1.0,
            vec![group("eeg", 1, kinds(&[ChannelKind::Eeg]), OnMissing::Pad)]);
        m.input.normalize = Normalize::ZScore;

        let baked = |n| Recording::new(&r, 4.0, Applied { resampled: false, normalize: n, ..Default::default() });
        assert_eq!(m.compile(&baked(Normalize::Robust)).unwrap_err(),
                   ContractError::NormalizeConflict {
                       baked: Normalize::Robust, wants: Normalize::ZScore });

        let plan = m.compile(&baked(Normalize::ZScore)).expect("same mode compiles");
        assert_eq!(plan.adaptations,
                   vec![Adaptation::NormalizeSkipped { mode: Normalize::ZScore }]);
        assert_eq!(plan.normalize, Normalize::Off, "must not normalize a second time");

        let plan = m.compile(&baked(Normalize::Off)).expect("fresh signal compiles");
        assert_eq!(plan.normalize, Normalize::ZScore);
    }

    /// Too little signal for one window is an error — unless `pad_last` invites a
    /// partial one, which then reports its real length.
    #[test]
    fn too_short_without_pad_last() {
        let c = chans(&[("Fp1", ChannelKind::Eeg, &ramp(10, 1.0))]);
        let r = c.refs();
        let mut m = manifest(4.0, 25.0, 25.0,   // 100-sample window over 10 samples
            vec![group("eeg", 1, kinds(&[ChannelKind::Eeg]), OnMissing::Pad)]);
        assert_eq!(m.compile(&rec(&r, 4.0)).unwrap_err(),
                   ContractError::TooShort { samples: 10, needs: 100 });

        m.input.pad_last = true;
        let out = tensorize(&rec(&r, 4.0), &m).expect("pad_last keeps the partial window");
        assert_eq!(out.n, 1);
        assert_eq!(out.valid_len, vec![10]);
    }

    // ── Selection, padding, masking (11-18) ──

    /// A kind selector takes matching channels in recording order.
    #[test]
    fn kinds_select_in_recording_order() {
        let c = chans(&[("A", ChannelKind::Eeg, &ramp(8, 1.0)),
                        ("X", ChannelKind::Ecg, &ramp(8, 9.0)),
                        ("B", ChannelKind::Eeg, &ramp(8, 2.0))]);
        let r = c.refs();
        let m = manifest(4.0, 2.0, 2.0,
            vec![group("eeg", 2, kinds(&[ChannelKind::Eeg]), OnMissing::Pad)]);
        let out = tensorize(&rec(&r, 4.0), &m).unwrap();
        assert_eq!(out.row_source, vec![Some("A".into()), Some("B".into())]);
    }

    /// A name selector puts channels in *manifest* order, not file order — the whole
    /// point for a model trained on a fixed layout.  Asserted on sample values, because
    /// a name-only check would pass even if the data were mis-wired.
    #[test]
    fn named_select_reorders_to_manifest_order() {
        let c = chans(&[("C4", ChannelKind::Eeg, &ramp(4, 40.0)),
                        ("O1", ChannelKind::Eeg, &ramp(4, 100.0)),
                        ("C3", ChannelKind::Eeg, &ramp(4, 30.0))]);
        let r = c.refs();
        let m = manifest(4.0, 1.0, 1.0,
            vec![group("motor", 3, names(&["C3", "C4", "O1"]), OnMissing::Error)]);
        let out = tensorize(&rec(&r, 4.0), &m).unwrap();
        assert_eq!(out.row_source,
                   vec![Some("C3".into()), Some("C4".into()), Some("O1".into())]);
        // One 4-sample window, 3 rows.  Each row must carry its own channel's ramp — the
        // check that would fail if the rows were merely *named* right but mis-wired.
        assert_eq!(out.tensor.shape, vec![1, 3, 4]);
        let d = out.tensor.data.as_f32().unwrap();
        assert_eq!(&d[0..4],  &[0.0, 30.0,  60.0,  90.0]);    // C3  (×30)
        assert_eq!(&d[4..8],  &[0.0, 40.0,  80.0, 120.0]);    // C4  (×40)
        assert_eq!(&d[8..12], &[0.0, 100.0, 200.0, 300.0]);   // O1  (×100)
    }

    /// Real files decorate names ("EEG C3-M2"); a manifest asking for "C3" still finds
    /// it, and a channel literally named "M2" is not stolen by the compound name.
    #[test]
    fn named_select_is_name_normalized() {
        let c = chans(&[("EEG C3-M2", ChannelKind::Eeg, &ramp(4, 1.0)),
                        ("M2",        ChannelKind::Eeg, &ramp(4, 2.0))]);
        let r = c.refs();
        let m = manifest(4.0, 1.0, 1.0,
            vec![group("g", 2, names(&["C3", "M2"]), OnMissing::Error)]);
        let out = tensorize(&rec(&r, 4.0), &m).unwrap();
        assert_eq!(out.row_source, vec![Some("EEG C3-M2".into()), Some("M2".into())]);
    }

    /// A missing *named* channel leaves its row empty — a kind fallback fills only the
    /// rows beyond the named ones.  Sliding another EEG into C3's row would be the exact
    /// silent substitution a name selector exists to prevent.
    #[test]
    fn missing_named_row_is_not_backfilled_by_kinds() {
        let c = chans(&[("Cz", ChannelKind::Eeg, &ramp(4, 1.0)),
                        ("C4", ChannelKind::Eeg, &ramp(4, 2.0))]);
        let r = c.refs();
        let m = manifest(4.0, 1.0, 1.0, vec![group("g", 2,
            ChannelSelect::NamesThenKinds { names: vec!["C3".into()],
                                            kinds: vec![ChannelKind::Eeg] },
            OnMissing::Pad)]);
        let out = tensorize(&rec(&r, 4.0), &m).unwrap();
        assert_eq!(out.row_source, vec![None, Some("Cz".into())]);
        assert_eq!(out.channel_mask, vec![false, true]);

        // …and with Error the absent name is reported by name, not as a count.
        let m = manifest(4.0, 1.0, 1.0, vec![group("g", 2,
            ChannelSelect::NamesThenKinds { names: vec!["C3".into()],
                                            kinds: vec![ChannelKind::Eeg] },
            OnMissing::Error)]);
        assert_eq!(m.compile(&rec(&r, 4.0)).unwrap_err(),
                   ContractError::MissingNamed { group: "g".into(), missing: vec!["C3".into()] });
    }

    /// A short group pads the remaining rows, masks them, and says so.
    #[test]
    fn short_group_pads_and_masks() {
        let c = chans(&[("EOG1", ChannelKind::Eog, &ramp(8, 1.0))]);
        let r = c.refs();
        let m = manifest(4.0, 2.0, 2.0,
            vec![group("eog", 2, kinds(&[ChannelKind::Eog]), OnMissing::Pad)]);
        let out = tensorize(&rec(&r, 4.0), &m).unwrap();
        assert_eq!(out.channel_mask, vec![true, false]);
        assert_eq!(out.row_source, vec![Some("EOG1".into()), None]);
        assert_eq!(out.adaptations,
                   vec![Adaptation::Padded { group: "eog".into(), found: 1, target: 2 }]);
    }

    /// A group matching *nothing* still occupies full-width zero rows — it must not
    /// collapse the tensor's time axis (the hazard `pad_channels` has on its own).
    #[test]
    fn empty_group_pads_to_full_width() {
        let c = chans(&[("Fp1", ChannelKind::Eeg, &ramp(8, 1.0))]);
        let r = c.refs();
        let m = manifest(4.0, 2.0, 2.0, vec![
            group("eeg", 1, kinds(&[ChannelKind::Eeg]), OnMissing::Pad),
            group("eog", 2, kinds(&[ChannelKind::Eog]), OnMissing::Pad),
        ]);
        let out = tensorize(&rec(&r, 4.0), &m).unwrap();
        assert_eq!(out.tensor.shape, vec![1, 3, 8]);       // 1 window, 3 rows, 8 samples
        assert_eq!(out.channel_mask, vec![true, false, false]);
        let d = out.tensor.data.as_f32().unwrap();
        assert!(d[8..24].iter().all(|&v| v == 0.0), "empty group rows must be zeros");
    }

    /// More matches than rows: the group takes what it can and names what it left.
    #[test]
    fn overlong_group_truncates_and_reports() {
        let c = chans(&[("E1", ChannelKind::Eeg, &ramp(4, 1.0)),
                        ("E2", ChannelKind::Eeg, &ramp(4, 2.0)),
                        ("E3", ChannelKind::Eeg, &ramp(4, 3.0))]);
        let r = c.refs();
        let m = manifest(4.0, 1.0, 1.0,
            vec![group("eeg", 2, kinds(&[ChannelKind::Eeg]), OnMissing::Pad)]);
        let out = tensorize(&rec(&r, 4.0), &m).unwrap();
        assert_eq!(out.row_source, vec![Some("E1".into()), Some("E2".into())]);
        assert_eq!(out.adaptations, vec![Adaptation::Truncated {
            group: "eeg".into(), found: 3, target: 2, dropped: vec!["E3".into()] }]);
    }

    /// Groups occupy contiguous ranges in manifest order.
    #[test]
    fn groups_are_contiguous_and_ordered() {
        let c = chans(&[("E1", ChannelKind::Eeg, &ramp(4, 1.0)),
                        ("E2", ChannelKind::Eeg, &ramp(4, 2.0)),
                        ("O1", ChannelKind::Eog, &ramp(4, 3.0))]);
        let r = c.refs();
        let m = manifest(4.0, 1.0, 1.0, vec![
            group("eeg", 2, kinds(&[ChannelKind::Eeg]), OnMissing::Pad),
            group("eog", 1, kinds(&[ChannelKind::Eog]), OnMissing::Pad),
        ]);
        let out = tensorize(&rec(&r, 4.0), &m).unwrap();
        assert_eq!(out.groups, vec![("eeg".to_string(), 0..2), ("eog".to_string(), 2..3)]);
        assert_eq!(out.group_rows("eog"), Some(2..3));
        assert_eq!(out.tensor.shape[1], 3);
    }

    /// A multimodal graph takes one tensor per modality; `group_tensor` carves them out of
    /// the concatenated block so windowing can never disagree between modalities.
    #[test]
    fn group_tensor_slices_one_modality_out() {
        let c = chans(&[("E1", ChannelKind::Eeg, &ramp(4, 1.0)),
                        ("E2", ChannelKind::Eeg, &ramp(4, 2.0)),
                        ("K1", ChannelKind::Ecg, &ramp(4, 5.0))]);
        let r = c.refs();
        let m = manifest(4.0, 0.5, 0.5, vec![          // 2-sample windows → 2 windows
            group("eeg", 2, kinds(&[ChannelKind::Eeg]), OnMissing::Pad),
            group("ekg", 1, kinds(&[ChannelKind::Ecg]), OnMissing::Pad),
        ]);
        let out = tensorize(&rec(&r, 4.0), &m).unwrap();
        assert_eq!(out.tensor.shape, vec![2, 3, 2]);

        let ekg = out.group_tensor("ekg").expect("ekg group exists");
        assert_eq!(ekg.shape, vec![2, 1, 2]);
        // K1 = [0, 5, 10, 15] → window 0 = [0, 5], window 1 = [10, 15].
        assert_eq!(ekg.data.as_f32().unwrap(), &[0.0, 5.0, 10.0, 15.0]);

        let eeg = out.group_tensor("eeg").expect("eeg group exists");
        assert_eq!(eeg.shape, vec![2, 2, 2]);
        assert_eq!(eeg.data.as_f32().unwrap(), &[0.0, 1.0,  0.0, 2.0,     // window 0: E1, E2
                                                  2.0, 3.0,  4.0, 6.0]);   // window 1: E1, E2
        assert!(out.group_tensor("nope").is_none());
    }

    /// Slicing an F16 tensor round-trips the bit patterns exactly (they came from f16).
    #[test]
    fn group_tensor_preserves_f16() {
        let c = chans(&[("E1", ChannelKind::Eeg, &[1.0, 0.5]),
                        ("K1", ChannelKind::Ecg, &[2.0, -2.0])]);
        let r = c.refs();
        let mut m = manifest(4.0, 0.5, 0.5, vec![
            group("eeg", 1, kinds(&[ChannelKind::Eeg]), OnMissing::Pad),
            group("ekg", 1, kinds(&[ChannelKind::Ecg]), OnMissing::Pad),
        ]);
        m.input.dtype = Dtype::F16;
        let out = tensorize(&rec(&r, 4.0), &m).unwrap();
        let ekg = out.group_tensor("ekg").unwrap();
        assert_eq!(ekg.data.as_f16_bits().unwrap(), &[0x4000, 0xc000]);   // 2.0, -2.0
    }

    /// Overlapping groups stay deterministic: the first one to match claims the channel.
    #[test]
    fn a_channel_is_claimed_by_the_first_group_only() {
        let c = chans(&[("E1", ChannelKind::Eeg, &ramp(4, 1.0)),
                        ("E2", ChannelKind::Eeg, &ramp(4, 2.0))]);
        let r = c.refs();
        let m = manifest(4.0, 1.0, 1.0, vec![
            group("first",  1, kinds(&[ChannelKind::Eeg]), OnMissing::Pad),
            group("second", 2, kinds(&[ChannelKind::Eeg]), OnMissing::Pad),
        ]);
        let out = tensorize(&rec(&r, 4.0), &m).unwrap();
        assert_eq!(out.row_source,
                   vec![Some("E1".into()), Some("E2".into()), None]);
    }

    // ── Ordering / math (19-21) ──

    /// Resampling happens before normalization, exactly as `io::bake` does it — and the
    /// two orders genuinely differ, so the assertion has teeth.
    #[test]
    fn resample_precedes_normalize() {
        let raw = ramp(16, 3.0);
        let c = chans(&[("Fp1", ChannelKind::Eeg, &raw)]);
        let r = c.refs();
        let mut m = manifest(2.0, 4.0, 4.0,
            vec![group("eeg", 1, kinds(&[ChannelKind::Eeg]), OnMissing::Pad)]);
        m.input.normalize = Normalize::ZScore;
        let out = tensorize(&rec(&r, 4.0), &m).unwrap();

        // Match `ExportData::resample` (f64 demean/restore around polyphase FIR).
        let mean: f64 = raw.iter().map(|&v| v as f64).sum::<f64>() / raw.len() as f64;
        let x: Vec<f64> = raw.iter().map(|&v| v as f64 - mean).collect();
        let mut want: Vec<f32> = dsp::resample(&x, 4.0, 2.0)
            .into_iter().map(|v| (v + mean) as f32).collect();
        dsp::normalize::zscore(&mut want, 16.0);

        let got = out.tensor.data.as_f32().unwrap();
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!((g - w).abs() < 1e-5, "sample {i}: {g} vs {w}");
        }

        // The reverse order is a different signal — otherwise this test proves nothing.
        let mut other = raw.clone();
        dsp::normalize::zscore(&mut other, 16.0);
        let o: Vec<f64> = other.iter().map(|&v| v as f64).collect();
        let other: Vec<f32> = dsp::resample(&o, 4.0, 2.0).into_iter().map(|v| v as f32).collect();
        assert!(other.iter().zip(&want).any(|(a, b)| (a - b).abs() > 1e-4),
                "normalize-then-resample must differ from resample-then-normalize");
    }

    /// Normalization is per channel: two wildly different scales both standardise.
    #[test]
    fn normalize_is_per_channel() {
        let a = ramp(64, 1.0);
        let b = ramp(64, 1000.0);
        let c = chans(&[("A", ChannelKind::Eeg, &a), ("B", ChannelKind::Eeg, &b)]);
        let r = c.refs();
        let mut m = manifest(4.0, 16.0, 16.0,
            vec![group("eeg", 2, kinds(&[ChannelKind::Eeg]), OnMissing::Pad)]);
        m.input.normalize = Normalize::ZScore;
        let out = tensorize(&rec(&r, 4.0), &m).unwrap();
        let d = out.tensor.data.as_f32().unwrap();
        for row in 0..2 {
            let s = &d[row * 64..(row + 1) * 64];
            let mean = s.iter().sum::<f32>() / 64.0;
            let var = s.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / 64.0;
            assert!(mean.abs() < 1e-4 && (var - 1.0).abs() < 1e-3, "row {row}: {mean} {var}");
        }
    }

    /// Matching rates skip the resampler entirely — no FIR ringing on data that needed
    /// no conversion.
    #[test]
    fn no_resample_when_rates_match() {
        let raw = ramp(8, 1.0);
        let c = chans(&[("Fp1", ChannelKind::Eeg, &raw)]);
        let r = c.refs();
        let m = manifest(4.0, 2.0, 2.0,
            vec![group("eeg", 1, kinds(&[ChannelKind::Eeg]), OnMissing::Pad)]);
        let out = tensorize(&rec(&r, 4.0), &m).unwrap();
        assert_eq!(out.tensor.data.as_f32().unwrap(), &raw[..]);
        assert!(out.adaptations.is_empty());
    }

    // ── Windowing / patching / dtype (22-25) ──

    /// Window and hop are stated in seconds and converted against the *target* rate.
    #[test]
    fn seconds_convert_to_samples() {
        let c = chans(&[("Fp1", ChannelKind::Eeg, &ramp(10, 1.0))]);
        let r = c.refs();
        let mut m = manifest(4.0, 1.0, 0.5,   // 4-sample window, 2-sample hop
            vec![group("eeg", 1, kinds(&[ChannelKind::Eeg]), OnMissing::Pad)]);
        let out = tensorize(&rec(&r, 4.0), &m).unwrap();
        assert_eq!(out.tensor.shape, vec![4, 1, 4]);
        assert_eq!(out.starts, vec![0, 2, 4, 6]);
        assert_eq!(out.valid_len, vec![4, 4, 4, 4]);

        m.input.pad_last = true;
        let out = tensorize(&rec(&r, 4.0), &m).unwrap();
        assert_eq!(out.starts, vec![0, 2, 4, 6, 8]);
        assert_eq!(out.valid_len, vec![4, 4, 4, 4, 2]);   // 8..10 is a 2-sample remainder
    }

    /// Patching splits the time axis into a 4-D tensor whose contents match the window.
    #[test]
    fn patched_shape_is_four_dimensional() {
        let c = chans(&[("Fp1", ChannelKind::Eeg, &ramp(8, 1.0))]);
        let r = c.refs();
        let mut m = manifest(4.0, 2.0, 2.0,
            vec![group("eeg", 1, kinds(&[ChannelKind::Eeg]), OnMissing::Pad)]);
        m.input.patch = Some(PatchSecs { len_s: 1.0, hop_s: 1.0 });
        let out = tensorize(&rec(&r, 4.0), &m).unwrap();
        assert_eq!(out.tensor.shape, vec![1, 1, 2, 4]);   // 1 window of 8 → 2 patches × 4
        let d = out.tensor.data.as_f32().unwrap();
        assert_eq!(&d[0..4], &[0.0, 1.0, 2.0, 3.0]);
        assert_eq!(&d[4..8], &[4.0, 5.0, 6.0, 7.0]);
    }

    /// A patch longer than its window is a contract error, not a silent empty axis.
    #[test]
    fn patch_larger_than_window_rejected() {
        let c = chans(&[("Fp1", ChannelKind::Eeg, &ramp(8, 1.0))]);
        let r = c.refs();
        let mut m = manifest(4.0, 1.0, 1.0,
            vec![group("eeg", 1, kinds(&[ChannelKind::Eeg]), OnMissing::Pad)]);
        m.input.patch = Some(PatchSecs { len_s: 4.0, hop_s: 4.0 });
        match m.compile(&rec(&r, 4.0)) {
            Err(ContractError::BadSpec { what, .. }) => assert_eq!(what, "patch"),
            other => panic!("expected BadSpec(patch), got {:?}", other.err()),
        }
    }

    /// An F16 manifest emits one bit pattern per element.
    #[test]
    fn f16_dtype_emits_f16_bits() {
        let c = chans(&[("Fp1", ChannelKind::Eeg, &[1.0, 0.5, 2.0, -2.0])]);
        let r = c.refs();
        let mut m = manifest(4.0, 1.0, 1.0,
            vec![group("eeg", 1, kinds(&[ChannelKind::Eeg]), OnMissing::Pad)]);
        m.input.dtype = Dtype::F16;
        let out = tensorize(&rec(&r, 4.0), &m).unwrap();
        assert!(matches!(out.tensor.data, TensorData::F16(_)));
        let bits = out.tensor.data.as_f16_bits().unwrap();
        assert_eq!(bits.len(), out.tensor.shape.iter().product::<usize>());
        assert_eq!(bits, &[0x3c00, 0x3800, 0x4000, 0xc000]);
    }

    /// Every window maps back to wall clock — what a prediction track needs, and easy to
    /// get wrong once `hop != len`.
    #[test]
    fn window_span_s_maps_back_to_wall_clock() {
        let c = chans(&[("Fp1", ChannelKind::Eeg, &ramp(64, 1.0))]);
        let r = c.refs();
        let m = manifest(4.0, 4.0, 2.0,   // 4 s windows every 2 s
            vec![group("eeg", 1, kinds(&[ChannelKind::Eeg]), OnMissing::Pad)]);
        let out = tensorize(&rec(&r, 4.0), &m).unwrap();
        assert_eq!(out.window_span_s(0), (0.0, 4.0));
        assert_eq!(out.window_span_s(2), (4.0, 8.0));
    }

    /// Patched tensors still report the full window span (the length lives across two
    /// axes there, which is exactly where an off-by-one would hide).
    #[test]
    fn window_span_s_is_correct_when_patched() {
        let c = chans(&[("Fp1", ChannelKind::Eeg, &ramp(64, 1.0))]);
        let r = c.refs();
        let mut m = manifest(4.0, 4.0, 4.0,
            vec![group("eeg", 1, kinds(&[ChannelKind::Eeg]), OnMissing::Pad)]);
        m.input.patch = Some(PatchSecs { len_s: 2.0, hop_s: 2.0 });
        let out = tensorize(&rec(&r, 4.0), &m).unwrap();
        assert_eq!(out.tensor.shape, vec![4, 1, 2, 8]);
        assert_eq!(out.window_span_s(1), (4.0, 8.0));
    }

    #[test]
    fn edf_prefix_and_legacy_1020_aliases_match() {
        let c = chans(&[
            ("EEG FP1-F7", ChannelKind::Eeg, &ramp(16, 1.0)),
            ("T3-T5",      ChannelKind::Eeg, &ramp(16, 2.0)),
        ]);
        let r = c.refs();
        let m = manifest(4.0, 2.0, 2.0, vec![
            group("eeg", 2, names(&["FP1-F7", "T7-P7"]), OnMissing::Error),
        ]);
        let out = tensorize(&rec(&r, 4.0), &m).expect("prefix + T3/T5 alias should match");
        assert_eq!(out.row_source, vec![Some("EEG FP1-F7".into()), Some("T3-T5".into())]);
    }

    #[test]
    fn exact_match_in_later_group_beats_token_match_in_earlier_group() {
        let c = chans(&[
            ("C3-M2", ChannelKind::Eeg, &ramp(16, 1.0)),
            ("M2",    ChannelKind::Eeg, &ramp(16, 2.0)),
        ]);
        let r = c.refs();
        let m = manifest(4.0, 2.0, 2.0, vec![
            group("g1", 1, names(&["C3"]), OnMissing::Error),
            group("g2", 1, names(&["M2"]), OnMissing::Error),
        ]);
        let out = tensorize(&rec(&r, 4.0), &m).unwrap();
        assert_eq!(out.row_source, vec![Some("C3-M2".into()), Some("M2".into())]);
    }

    #[test]
    fn per_row_normalize_respects_scope_and_clamp_conflict() {
        let c = chans(&[
            ("C3",   ChannelKind::Eeg,  &[1.0, 2.0, 3.0, 4.0]),
            ("Resp", ChannelKind::Resp, &[10.0, 20.0, 30.0, 40.0]),
        ]);
        let r = c.refs();
        let mut m = manifest(4.0, 1.0, 1.0, vec![
            group("eeg",  1, kinds(&[ChannelKind::Eeg]),  OnMissing::Error),
            group("resp", 1, kinds(&[ChannelKind::Resp]), OnMissing::Error),
        ]);
        m.input.normalize = Normalize::ZScore;
        m.input.clamp = None;

        // Baked ZScore on EEG only with clamp=None → EEG skipped, Resp normalized!
        let rec_ok = Recording::new(&r, 4.0, Applied {
            resampled: false,
            resample_method: None,
            normalize: Normalize::ZScore,
            normalize_scope: FilterScope::Eeg,
            normalize_clamp: None,
            ..Default::default()
        });
        let plan = m.compile(&rec_ok).expect("scoped unclamped ZScore should compile");
        assert_eq!(plan.row_normalize, vec![Normalize::Off, Normalize::ZScore]);
        assert!(plan.adaptations.contains(&Adaptation::NormalizeSkipped { mode: Normalize::ZScore }));
        assert!(plan.adaptations.contains(&Adaptation::Normalized { mode: Normalize::ZScore, clamp: None }));

        // Baked ZScore with clamp=Some(16.0) vs manifest clamp=None → irreversible conflict!
        let rec_clipped = Recording::new(&r, 4.0, Applied {
            resampled: false,
            resample_method: None,
            normalize: Normalize::ZScore,
            normalize_scope: FilterScope::Eeg,
            normalize_clamp: Some(16.0),
            ..Default::default()
        });
        assert!(matches!(m.compile(&rec_clipped), Err(ContractError::NormalizeConflict { .. })));
    }

    #[test]
    fn compile_rejects_zero_samples_bad_version_and_duplicate_groups() {
        let c = chans(&[("Fp1", ChannelKind::Eeg, &[])]);
        let r = c.refs();
        let mut m = manifest(4.0, 1.0, 1.0, vec![
            group("eeg", 1, kinds(&[ChannelKind::Eeg]), OnMissing::Pad),
        ]);
        m.input.pad_last = true;
        assert!(matches!(m.compile(&Recording::dry(&r, 4.0, 0, Applied::default())),
                         Err(ContractError::TooShort { samples: 0, .. })));

        m.version = 0;
        assert!(matches!(m.compile(&Recording::dry(&r, 4.0, 16, Applied::default())),
                         Err(ContractError::UnsupportedVersion { found: 0, .. })));

        m.version = MANIFEST_VERSION;
        m.groups.push(group("eeg", 1, kinds(&[ChannelKind::Eeg]), OnMissing::Pad));
        assert!(matches!(m.compile(&Recording::dry(&r, 4.0, 16, Applied::default())),
                         Err(ContractError::BadSpec { what: "groups", .. })));
    }

    #[test]
    fn window_span_s_uses_nominal_window_len_with_overlapping_patches() {
        let c = chans(&[("Fp1", ChannelKind::Eeg, &ramp(32, 1.0))]);
        let r = c.refs();
        let mut m = manifest(4.0, 4.0, 4.0, vec![
            group("eeg", 1, kinds(&[ChannelKind::Eeg]), OnMissing::Pad),
        ]);
        // 50% overlapping patches: 16-sample window → 3 patches of 8 (product 24 != 16)
        m.input.patch = Some(PatchSecs { len_s: 2.0, hop_s: 1.0 });
        let out = tensorize(&rec(&r, 4.0), &m).unwrap();
        assert_eq!(out.tensor.shape, vec![2, 1, 3, 8]);
        assert_eq!(out.window_span_s(0), (0.0, 4.0));
        assert_eq!(out.window_span_s(1), (4.0, 8.0));
    }

    /// A non-matching recording (`Ch1`, `AUX1`) fails `compile`, then compiles and scales
    /// identically in both dry and wet paths after applying a [`DatasetProfile`].
    #[test]
    fn dataset_profile_bridges_nonstandard_recording_into_manifest_contract() {
        use crate::io::{ChannelRefs, ExportChannel, ExportData};
        use crate::profile::{
            apply_dry, apply_export_data, set_rename, set_retype_exact, set_scale_exact,
            DatasetProfile, DryChannelMeta, ScaleMode,
        };

        let mut m = manifest(4.0, 1.0, 1.0, vec![
            group("eeg", 1, names(&["Fp1"]), OnMissing::Error),
            group("ecg", 1, kinds(&[ChannelKind::Ecg]), OnMissing::Error),
        ]);
        m.input.normalize = Normalize::Off;

        let mut raw = ExportData {
            channels: vec![
                ExportChannel { name: "Ch1".into(),  unit: "mV".into(), kind: ChannelKind::Misc, samples: vec![0.01, 0.02, 0.03, 0.04], bdf: None },
                ExportChannel { name: "AUX1".into(), unit: "uV".into(), kind: ChannelKind::Misc, samples: vec![1.0, 2.0, 3.0, 4.0], bdf: None },
            ],
            sfreq: 4.0, samples_per_record: 0, record_duration_s: 0.0, start: None, n_samples: 4,
        };
        let raw_refs = raw.channel_refs();
        assert!(matches!(
            m.compile(&Recording::new(&raw_refs, 4.0, Applied::default())),
            Err(ContractError::MissingNamed { ref missing, .. }) if missing == &["Fp1"]
        ));

        let mut prof = DatasetProfile::empty("Custom");
        set_retype_exact(&mut prof.channels, "Ch1", Some(ChannelKind::Eeg));
        set_scale_exact(&mut prof.channels, "Ch1", Some(1000.0));
        set_rename(&mut prof.channels, "Ch1", Some("Fp1"));
        set_retype_exact(&mut prof.channels, "AUX1", Some(ChannelKind::Ecg));

        let dry_in: Vec<DryChannelMeta> = raw.channels.iter().enumerate().map(|(i, c)| DryChannelMeta {
            name: c.name.clone(), kind: c.kind, unit: c.unit.clone(),
            unit_declared: true, pos: None, scale: 1.0, source_idx: Some(i),
        }).collect();
        let dry_out = apply_dry(&dry_in, &prof.channels, None);
        let dry_refs: Vec<ChannelRef<'_>> = dry_out.iter().map(|c| ChannelRef {
            name: &c.name, kind: c.kind, unit: &c.unit, unit_declared: c.unit_declared,
            pos: c.pos, samples: &[],
        }).collect();
        let dry_plan = m.compile(&Recording::dry(&dry_refs, 4.0, 4, Applied::default()))
            .expect("dry compile succeeds with profile");

        apply_export_data(&mut raw, &prof.channels, ScaleMode::Full);
        let wet_refs = raw.channel_refs();
        let wet_rec  = Recording::new(&wet_refs, 4.0, Applied::default());
        let wet_plan = m.compile(&wet_rec).expect("wet compile succeeds with profile");
        assert_eq!(dry_plan.rows, wet_plan.rows);

        let inp = wet_plan.run(&wet_rec);
        assert_eq!(inp.tensor.shape, vec![1, 2, 4]);
        let vals = inp.tensor.data.as_f32().unwrap();
        assert!((vals[0] - 10.0).abs() < 1e-4 && (vals[3] - 40.0).abs() < 1e-4, "scaled Fp1: {:?}", &vals[0..4]);
        assert_eq!(&vals[4..8], &[1.0, 2.0, 3.0, 4.0]);
    }

    // ── Step 2: Smart Fit tests ───────────────────────────────────────────────

    const TCP_AR_16: &[&str] = &[
        "FP1-F7", "F7-T7", "T7-P7", "P7-O1",
        "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
        "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
        "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
    ];

    const MONO_16: &[&str] = &[
        "Fp1", "F7", "T3", "T5", "O1", "Fp2", "F8", "T4",
        "T6", "O2", "F3", "C3", "P3", "F4", "C4", "P4",
    ];

    fn biot_like_manifest(on_missing: OnMissing) -> ModelManifest {
        let mut m = manifest(4.0, 1.0, 1.0, vec![
            group("eeg16", 16, names(TCP_AR_16), on_missing),
        ]);
        m.input.reference = ModelReference::Bipolar;
        m
    }

    #[test]
    fn auto_bipolar_derives_tcp_ar_from_monopolar_with_exact_parity() {
        let m = biot_like_manifest(OnMissing::Error);
        // Distinct ramps per electrode (using legacy T3/T4/T5/T6 names and `-REF` suffix).
        let mono_names: Vec<String> = MONO_16.iter().map(|n| format!("EEG {n}-REF")).collect();
        let mono_data: Vec<Vec<f32>> = (0..16).map(|i| ramp(4, (i + 1) as f32)).collect();
        let mono_refs: Vec<ChannelRef<'_>> = mono_names.iter().zip(&mono_data)
            .map(|(n, d)| ChannelRef::new(n, ChannelKind::Eeg, d))
            .collect();

        let mono_rec = Recording::new(&mono_refs, 4.0, Applied::default());
        let mono_plan = m.compile(&mono_rec).expect("monopolar 10-20 compiles for bipolar model");
        assert!(mono_plan.adaptations.contains(&Adaptation::BipolarDerived {
            group: "eeg16".into(), derived: 16, total: 16,
        }));
        let mono_out = mono_plan.run(&mono_rec);

        // Manually subtract pairs and feed as native bipolar.
        let idx = |want: &str| -> usize {
            let k = name_key(want);
            MONO_16.iter().position(|n| name_key(n) == k).unwrap()
        };
        let bip_data: Vec<Vec<f32>> = TCP_AR_16.iter().map(|pair| {
            let (a, b) = pair.split_once('-').unwrap();
            let (ia, ib) = (idx(a), idx(b));
            mono_data[ia].iter().zip(&mono_data[ib]).map(|(va, vb)| va - vb).collect()
        }).collect();
        let bip_refs: Vec<ChannelRef<'_>> = TCP_AR_16.iter().zip(&bip_data)
            .map(|(n, d)| ChannelRef::new(n, ChannelKind::Eeg, d))
            .collect();
        let bip_rec = Recording::new(&bip_refs, 4.0, Applied::default());
        let bip_plan = m.compile(&bip_rec).expect("native bipolar compiles");
        assert!(bip_plan.is_exact(), "native bipolar should skip derivation: {:?}", bip_plan.adaptations);
        let bip_out = bip_plan.run(&bip_rec);

        assert_eq!(mono_out.tensor.shape, bip_out.tensor.shape);
        let mv = mono_out.tensor.data.as_f32().unwrap();
        let bv = bip_out.tensor.data.as_f32().unwrap();
        let max_err = mv.iter().zip(bv).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
        assert!(max_err < 1e-6, "auto-bipolar vs native parity max_err={max_err}");
    }

    #[test]
    fn auto_bipolar_accepts_car_and_refuses_csd_and_mixed_refs() {
        let m = biot_like_manifest(OnMissing::Error);
        let data: Vec<Vec<f32>> = (0..16).map(|i| ramp(4, (i + 1) as f32)).collect();
        let refs: Vec<ChannelRef<'_>> = MONO_16.iter().zip(&data)
            .map(|(n, d)| ChannelRef::new(n, ChannelKind::Eeg, d))
            .collect();

        // CAR → bipolar is exact (`(A - CAR) - (B - CAR) = A - B`).
        let car_rec = Recording::new(&refs, 4.0, Applied {
            reference: ReferenceKind::CommonAverage, ..Default::default()
        });
        assert!(m.compile(&car_rec).is_ok());

        // CSD → bipolar must be refused.
        let csd_rec = Recording::new(&refs, 4.0, Applied {
            reference: ReferenceKind::Csd, ..Default::default()
        });
        assert_eq!(m.compile(&csd_rec).unwrap_err(), ContractError::ReferenceConflict {
            recording: ReferenceKind::Csd, wants: ModelReference::Bipolar,
        });

        // Mixed reference suffixes (`Fp1-A1`, `F7-A2`) must NOT be subtracted.
        let mut mixed_m = manifest(4.0, 1.0, 1.0, vec![
            group("eeg", 1, names(&["FP1-F7"]), OnMissing::Error),
        ]);
        mixed_m.input.reference = ModelReference::Bipolar;
        let c = chans(&[
            ("Fp1-A1", ChannelKind::Eeg, &[1.0, 2.0, 3.0, 4.0]),
            ("F7-A2",  ChannelKind::Eeg, &[0.5, 1.0, 1.5, 2.0]),
        ]);
        let r = c.refs();
        assert!(matches!(
            mixed_m.compile(&rec(&r, 4.0)),
            Err(ContractError::MissingNamed { ref missing, .. }) if missing == &["FP1-F7"]
        ));
    }

    #[test]
    fn reference_monopolar_and_average_reject_bipolar_and_derive_car() {
        let sig = [10.0, 20.0, 30.0, 40.0];
        let sig2 = [2.0, 4.0, 6.0, 8.0];
        let c = chans(&[
            ("Fp1", ChannelKind::Eeg, &sig),
            ("Fp2", ChannelKind::Eeg, &sig2),
            ("ECG", ChannelKind::Ecg, &[1.0, 1.0, 1.0, 1.0]),
        ]);
        let r = c.refs();

        let mut car_m = manifest(4.0, 1.0, 1.0, vec![
            group("eeg", 2, names(&["Fp1", "Fp2"]), OnMissing::Error),
            group("ecg", 1, kinds(&[ChannelKind::Ecg]), OnMissing::Error),
        ]);
        car_m.input.reference = ModelReference::Average;

        // Monopolar → auto CAR on EEG only, ECG untouched.
        let plan = car_m.compile(&rec(&r, 4.0)).expect("auto CAR compiles");
        assert!(plan.adaptations.contains(&Adaptation::ReReferenced {
            to: ModelReference::Average, n_channels: 2,
        }));
        let out = plan.run(&rec(&r, 4.0));
        let vals = out.tensor.data.as_f32().unwrap();
        // Fp1 - mean(Fp1, Fp2) = (10 - 6) = 4, etc.; Fp2 - mean = -4; ECG = 1.
        assert!((vals[0] - 4.0).abs() < 1e-5 && (vals[4] + 4.0).abs() < 1e-5);
        assert!((vals[8] - 1.0).abs() < 1e-5);

        // Already CAR → skips re-referencing.
        let already_car = Recording::new(&r, 4.0, Applied {
            reference: ReferenceKind::CommonAverage, ..Default::default()
        });
        let plan2 = car_m.compile(&already_car).expect("already CAR compiles");
        assert!(plan2.is_exact());

        // Bipolar recording → refused for both Monopolar and Average.
        let cb = chans(&[
            ("FP1-F7", ChannelKind::Eeg, &sig),
            ("F7-T7",  ChannelKind::Eeg, &sig2),
        ]);
        let rb = cb.refs();
        assert_eq!(car_m.compile(&rec(&rb, 4.0)).unwrap_err(), ContractError::ReferenceConflict {
            recording: ReferenceKind::Bipolar, wants: ModelReference::Average,
        });
        car_m.input.reference = ModelReference::Monopolar;
        assert_eq!(car_m.compile(&rec(&rb, 4.0)).unwrap_err(), ContractError::ReferenceConflict {
            recording: ReferenceKind::Bipolar, wants: ModelReference::Monopolar,
        });
    }

    #[test]
    fn spline_interpolates_missing_monopolar_electrode_accurately() {
        // Constant field across scalp: Perrin spline partition-of-unity must recover it exactly.
        let want_names = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4"];
        let mut m = manifest(4.0, 1.0, 1.0, vec![
            group("eeg", 8, names(&want_names), OnMissing::Interpolate),
        ]);
        m.input.reference = ModelReference::Monopolar;

        // Drop C3 (1 of 8 = 12.5% <= 25% cap).
        let present: Vec<(&str, ChannelKind, &[f32])> = want_names.iter()
            .filter(|&&n| n != "C3")
            .map(|&n| (n, ChannelKind::Eeg, &[5.0, 10.0, 15.0, 20.0][..]))
            .collect();
        let c = chans(&present);
        let r = c.refs();

        let plan = m.compile(&rec(&r, 4.0)).expect("1/8 missing interpolates within cap");
        assert!(plan.adaptations.contains(&Adaptation::Interpolated {
            group: "eeg".into(), channels: vec!["C3".into()], total: 8, over_cap: false,
        }));
        let out = plan.run(&rec(&r, 4.0));
        assert_eq!(out.row_source[4].as_deref(), Some("interp(C3)"));
        let vals = out.tensor.data.as_f32().unwrap();
        let c3_row = &vals[4 * 4..5 * 4];
        for (got, want) in c3_row.iter().zip([5.0_f32, 10.0, 15.0, 20.0]) {
            assert!((got - want).abs() < 1e-3, "interpolated C3 {got} != {want}");
        }
    }

    #[test]
    fn bipolar_auto_derive_with_spline_synthesizes_missing_pole_before_subtraction() {
        let m = biot_like_manifest(OnMissing::Error);
        // Drop T5 (= P7) → 1 of 16 unique poles (6.25% <= 25%).
        let present_names: Vec<&str> = MONO_16.iter().copied().filter(|&n| n != "T5").collect();
        let data: Vec<Vec<f32>> = present_names.iter()
            .map(|_| vec![7.0, 14.0, 21.0, 28.0])
            .collect();
        let refs: Vec<ChannelRef<'_>> = present_names.iter().zip(&data)
            .map(|(n, d)| ChannelRef::new(n, ChannelKind::Eeg, d))
            .collect();

        // Default `OnMissing::Error` stays blocked.
        let err = m.compile(&rec(&refs, 4.0)).unwrap_err();
        assert!(matches!(err, ContractError::MissingNamed { ref missing, .. }
            if missing == &["T7-P7", "P7-O1"]), "got {err:?}");

        // Opt-in interpolation succeeds and counts 1/16 unique poles (not 2/16 pairs).
        let opts = CompileOptions { allow_interpolate_on_error: true, ..Default::default() };
        let plan = m.compile_with(&rec(&refs, 4.0), opts).expect("opt-in spline succeeds");
        assert!(plan.adaptations.contains(&Adaptation::Interpolated {
            group: "eeg16".into(), channels: vec!["P7".into()], total: 16, over_cap: false,
        }));
        assert!(plan.adaptations.contains(&Adaptation::BipolarDerived {
            group: "eeg16".into(), derived: 16, total: 16,
        }));
        // On a constant scalp field, `T7 - interp(P7)` and `interp(P7) - O1` must be ~0.
        let out = plan.run(&rec(&refs, 4.0));
        let vals = out.tensor.data.as_f32().unwrap();
        for row_idx in [2usize, 3usize] {
            for &v in &vals[row_idx * 4..(row_idx + 1) * 4] {
                assert!(v.abs() < 1e-3, "row {row_idx} bipolar of constant field should be ~0, got {v}");
            }
        }
    }

    #[test]
    fn spline_cap_blocks_over_25pct_and_allows_explicit_override() {
        let want_names = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4"];
        let m = manifest(4.0, 1.0, 1.0, vec![
            group("eeg", 8, names(&want_names), OnMissing::Interpolate),
        ]);
        // Drop 3 of 8 = 37.5% > 25% cap, leaving 5 good donors (>= 4).
        let present: Vec<(&str, ChannelKind, &[f32])> = ["Fp1", "Fp2", "F3", "C4", "P4"].iter()
            .map(|&n| (n, ChannelKind::Eeg, &[1.0, 2.0, 3.0, 4.0][..]))
            .collect();
        let c = chans(&present);
        let r = c.refs();

        let err = m.compile(&rec(&r, 4.0)).unwrap_err();
        assert_eq!(err, ContractError::InterpolationCapExceeded {
            group: "eeg".into(),
            missing: vec!["F4".into(), "C3".into(), "P3".into()],
            missing_count: 3,
            total_count: 8,
            max_frac: DEFAULT_MAX_INTERP_FRAC,
        });

        let opts = CompileOptions { override_interp_cap: true, ..Default::default() };
        let plan = m.compile_with(&rec(&r, 4.0), opts).expect("override bypasses cap");
        assert!(plan.adaptations.contains(&Adaptation::Interpolated {
            group: "eeg".into(),
            channels: vec!["F4".into(), "C3".into(), "P3".into()],
            total: 8,
            over_cap: true,
        }));
    }

    #[test]
    fn spline_refuses_too_few_donors_and_unpositioned_targets() {
        // Only 3 donors (< MIN_SPLINE_GOOD_ELECTRODES = 4).
        let m = manifest(4.0, 1.0, 1.0, vec![
            group("eeg", 4, names(&["Fp1", "Fp2", "C3", "C4"]), OnMissing::Interpolate),
        ]);
        let c = chans(&[
            ("Fp1", ChannelKind::Eeg, &[1.0, 2.0, 3.0, 4.0]),
            ("Fp2", ChannelKind::Eeg, &[1.0, 2.0, 3.0, 4.0]),
            ("C3",  ChannelKind::Eeg, &[1.0, 2.0, 3.0, 4.0]),
        ]);
        let r = c.refs();
        assert!(matches!(m.compile(&rec(&r, 4.0)), Err(ContractError::CannotInterpolate { .. })));

        // Unpositioned non-standard target name.
        let m2 = manifest(4.0, 1.0, 1.0, vec![
            group("eeg", 5, names(&["Fp1", "Fp2", "C3", "C4", "AUX99"]), OnMissing::Interpolate),
        ]);
        let c2 = chans(&[
            ("Fp1", ChannelKind::Eeg, &[1.0, 2.0, 3.0, 4.0]),
            ("Fp2", ChannelKind::Eeg, &[1.0, 2.0, 3.0, 4.0]),
            ("C3",  ChannelKind::Eeg, &[1.0, 2.0, 3.0, 4.0]),
            ("C4",  ChannelKind::Eeg, &[1.0, 2.0, 3.0, 4.0]),
        ]);
        let r2 = c2.refs();
        assert!(matches!(m2.compile(&rec(&r2, 4.0)), Err(ContractError::CannotInterpolate { .. })));
    }

    #[test]
    fn optional_dynamic_groups_omit_empty_and_enforce_min_groups_and_validation() {
        let mut g_bas = dyn_group("BAS", kinds(&[ChannelKind::Eeg]), OnMissing::Error);
        g_bas.optional = false;
        let mut g_resp = dyn_group("RESP", kinds(&[ChannelKind::Resp]), OnMissing::Error);
        g_resp.optional = true;
        let mut g_ekg = dyn_group("EKG", kinds(&[ChannelKind::Ecg]), OnMissing::Error);
        g_ekg.optional = true;

        let mut m = manifest(4.0, 1.0, 1.0, vec![g_bas, g_resp, g_ekg]);
        m.min_groups = Some(1);

        // Only EEG present: RESP and EKG omitted, BAS populated.
        let c = chans(&[("C3", ChannelKind::Eeg, &[1.0, 2.0, 3.0, 4.0])]);
        let r = c.refs();
        let plan = m.compile(&rec(&r, 4.0)).expect("optional groups omit cleanly");
        assert_eq!(plan.groups(), &[
            ("BAS".into(),  0..1),
            ("RESP".into(), 1..1),
            ("EKG".into(),  1..1),
        ]);
        assert!(plan.adaptations.contains(&Adaptation::GroupOmitted { group: "RESP".into() }));
        assert!(plan.adaptations.contains(&Adaptation::GroupOmitted { group: "EKG".into() }));

        // Raising min_groups to 2 rejects when only 1 group matched.
        m.min_groups = Some(2);
        assert_eq!(m.compile(&rec(&r, 4.0)).unwrap_err(), ContractError::TooFewGroups {
            found: 1, required: 2,
        });

        // Fixed-width group with `optional: true` is BadSpec.
        let mut bad_m = manifest(4.0, 1.0, 1.0, vec![
            GroupSpec { optional: true, ..group("eeg", 2, kinds(&[ChannelKind::Eeg]), OnMissing::Pad) },
        ]);
        assert!(matches!(bad_m.compile(&rec(&r, 4.0)), Err(ContractError::BadSpec { what: "optional", .. })));

        // Sequence stage without a Mask binding + optional group is BadSpec.
        use crate::infer::manifest::{BindDtype, GraphRef, InputBinding, StageSpec};
        bad_m.groups = vec![GroupSpec { optional: true, ..dyn_group("eeg", kinds(&[ChannelKind::Eeg]), OnMissing::Error) }];
        bad_m.stages = vec![
            StageSpec {
                id: "enc".into(),
                kind: StageKind::PerGroup {
                    graph: GraphRef { file: "enc.onnx".into(), inputs: vec![
                        InputBinding { name: "x".into(), role: InputRole::Data, dtype: BindDtype::F32, group: None },
                    ], output: String::new() },
                    single_channel: None,
                },
            },
            StageSpec {
                id: "seq".into(),
                kind: StageKind::Sequence {
                    graph: GraphRef { file: "seq.onnx".into(), inputs: vec![
                        InputBinding { name: "x".into(), role: InputRole::Data, dtype: BindDtype::F32, group: None },
                    ], output: String::new() },
                },
            },
        ];
        assert!(matches!(bad_m.compile(&rec(&r, 4.0)), Err(ContractError::BadSpec { what: "optional", .. })));
    }

    #[test]
    fn derived_rows_reject_pre_normalized_source_channels() {
        let m = biot_like_manifest(OnMissing::Error);
        let data: Vec<Vec<f32>> = (0..16).map(|i| ramp(4, (i + 1) as f32)).collect();
        let refs: Vec<ChannelRef<'_>> = MONO_16.iter().zip(&data)
            .map(|(n, d)| ChannelRef::new(n, ChannelKind::Eeg, d))
            .collect();
        let baked_rec = Recording::new(&refs, 4.0, Applied {
            normalize: Normalize::ZScore, ..Default::default()
        });
        assert_eq!(m.compile(&baked_rec).unwrap_err(), ContractError::NormalizeConflict {
            baked: Normalize::ZScore, wants: Normalize::Off,
        });
    }

    // ── Step 3: SignalProvenance & ephemeral prep tests ──────────────────────

    #[test]
    fn voltage_unit_scale_converts_declared_units_and_warns_undeclared() {
        assert_eq!(voltage_unit_scale("V", "uV"), Some(1e6));
        assert_eq!(voltage_unit_scale("mV", "µV"), Some(1e3));
        assert_eq!(voltage_unit_scale("uV", "uV"), Some(1.0));
        assert_eq!(voltage_unit_scale("bpm", "uV"), None);

        use crate::infer::manifest::PrepSpec;
        let mut m = manifest(4.0, 1.0, 1.0, vec![
            group("eeg", 2, names(&["Fp1", "Fp2"]), OnMissing::Error),
        ]);
        m.input.prep = Some(PrepSpec { unit: Some("uV".into()), ..PrepSpec::default() });

        let s1 = [0.01_f32, 0.02, 0.03, 0.04]; // 0.01 mV = 10 uV
        let s2 = [5.0_f32, 6.0, 7.0, 8.0];     // undeclared → left unscaled + warning
        let refs = [
            ChannelRef { name: "Fp1", kind: ChannelKind::Eeg, unit: "mV", unit_declared: true, pos: None, samples: &s1 },
            ChannelRef { name: "Fp2", kind: ChannelKind::Eeg, unit: "",   unit_declared: false, pos: None, samples: &s2 },
        ];
        let rec_in = Recording::new(&refs, 4.0, SignalProvenance::default());
        let plan = m.compile(&rec_in).expect("unit scaling compiles");
        assert!(plan.adaptations.contains(&Adaptation::UnitScaled { to: "uV".into(), n_channels: 1 }));
        assert!(plan.adaptations.iter().any(|a| matches!(a, Adaptation::ProvenanceWarning { detail } if detail.contains("undeclared"))));
        let out = plan.run(&rec_in);
        let vals = out.tensor.data.as_f32().unwrap();
        assert!((vals[0] - 10.0).abs() < 1e-4 && (vals[3] - 40.0).abs() < 1e-4);
        assert_eq!(&vals[4..8], &[5.0, 6.0, 7.0, 8.0]);
    }

    #[test]
    fn prep_bandpass_and_notch_respect_provenance_and_skip_double_filtering() {
        use crate::infer::manifest::{NotchSpec, PrepSpec};
        let mut m = manifest(200.0, 1.0, 1.0, vec![
            group("eeg", 1, kinds(&[ChannelKind::Eeg]), OnMissing::Error),
        ]);
        m.input.prep = Some(PrepSpec {
            bandpass_hz: Some((Some(0.5), Some(45.0))),
            notch:       Some(NotchSpec::AutoMains { harmonics: false }),
            ..PrepSpec::default()
        });
        let sig = vec![1.0_f32; 200];
        let refs = [ChannelRef::new("C3", ChannelKind::Eeg, &sig)];

        // Raw recording with 50 Hz mains → schedules bandpass + 50 Hz notch.
        let raw_prov = SignalProvenance { mains_hz: Some(50.0), ..Default::default() };
        let plan_raw = m.compile(&Recording::new(&refs, 200.0, raw_prov)).unwrap();
        assert_eq!(plan_raw.scheduled_filters().len(), 2);
        assert!(plan_raw.adaptations.iter().any(|a| matches!(a, Adaptation::Filtered { .. })));

        // Already filtered at 0.5–45 Hz + notched 50 Hz (e.g. BIDS derivative) → skips all!
        let curated_prov = SignalProvenance {
            bandpass_hz: (Some(0.5), Some(45.0)),
            notches_hz:  vec![50.0],
            mains_hz:    Some(50.0),
            ..Default::default()
        };
        let plan_cur = m.compile(&Recording::new(&refs, 200.0, curated_prov)).unwrap();
        assert!(plan_cur.scheduled_filters().is_empty(), "must not double-filter");
        assert!(plan_cur.adaptations.iter().any(|a| matches!(a, Adaptation::FilterSkipped { .. })));

        // Narrower prior filter (1.0–30 Hz vs model 0.5–45 Hz) → skips + amber ProvenanceWarning.
        let narrow_prov = SignalProvenance {
            bandpass_hz: (Some(1.0), Some(30.0)),
            notches_hz:  vec![50.0],
            mains_hz:    Some(50.0),
            ..Default::default()
        };
        let plan_narrow = m.compile(&Recording::new(&refs, 200.0, narrow_prov)).unwrap();
        assert!(plan_narrow.scheduled_filters().is_empty());
        let n_warns = plan_narrow.adaptations.iter()
            .filter(|a| matches!(a, Adaptation::ProvenanceWarning { detail } if detail.contains("narrower")))
            .count();
        assert_eq!(n_warns, 2);
    }

    #[test]
    fn qc_guidance_warns_on_asr_ica_bad_channels_and_enforces_interp_cap() {
        use crate::infer::manifest::QcGuidance;
        let mut m = manifest(200.0, 1.0, 1.0, vec![
            group("eeg", 5, names(&["Fp1", "Fp2", "C3", "C4", "O1"]), OnMissing::Interpolate),
        ]);
        m.input.qc_guidance = Some(QcGuidance {
            warn_if_asr_applied:   true,
            warn_if_ica_applied:   true,
            repair_bad_channels:   true,
            max_interpolated_frac: Some(0.10), // tighter than default 0.25
        });
        let sig = vec![1.0_f32; 200];
        let all5 = [
            ChannelRef::new("Fp1", ChannelKind::Eeg, &sig),
            ChannelRef::new("Fp2", ChannelKind::Eeg, &sig),
            ChannelRef::new("C3",  ChannelKind::Eeg, &sig),
            ChannelRef::new("C4",  ChannelKind::Eeg, &sig),
            ChannelRef::new("O1",  ChannelKind::Eeg, &sig),
        ];
        let prov = SignalProvenance {
            asr_applied: true,
            ica_applied: true,
            bad_channels: vec!["O1".into()],
            ..Default::default()
        };
        // Upsampling 100 → 200 Hz also adds Nyquist warning.
        let plan = m.compile(&Recording::new(&all5, 100.0, prov)).expect("warnings are non-fatal");
        let warns: Vec<&str> = plan.adaptations.iter().filter_map(|a| match a {
            Adaptation::ProvenanceWarning { detail } => Some(detail.as_str()),
            _ => None,
        }).collect();
        assert!(warns.iter().any(|w| w.contains("Nyquist")));
        assert!(warns.iter().any(|w| w.contains("ASR")));
        assert!(warns.iter().any(|w| w.contains("ICA")));
        assert!(warns.iter().any(|w| w.contains("bad channel")));

        // Missing 1 of 5 (20%) exceeds model's 10% cap.
        let err = m.compile(&Recording::new(&all5[..4], 200.0, SignalProvenance::default())).unwrap_err();
        assert!(matches!(err, ContractError::InterpolationCapExceeded { missing_count: 1, total_count: 5, .. }));
    }

    #[test]
    fn per_window_quantile_abs_and_minmax_normalize_each_window_independently() {
        use crate::infer::manifest::PrepSpec;
        let mut m = manifest(4.0, 1.0, 1.0, vec![
            group("eeg", 1, kinds(&[ChannelKind::Eeg]), OnMissing::Error),
        ]);
        m.input.prep = Some(PrepSpec {
            window_norm: Some(WindowNorm::QuantileAbs { q: 1.0, eps: 1e-8 }),
            ..PrepSpec::default()
        });
        // Window 0 peak = 10, Window 1 peak = 100 → both scale independently to peak 1.0.
        let sig = [2.0_f32, 5.0, 8.0, 10.0,  20.0, 50.0, 80.0, 100.0];
        let refs = [ChannelRef::new("C3", ChannelKind::Eeg, &sig)];
        let out = m.compile(&rec(&refs, 4.0)).unwrap().run(&rec(&refs, 4.0));
        let vals = out.tensor.data.as_f32().unwrap();
        assert!((vals[3] - 1.0).abs() < 1e-5 && (vals[0] - 0.2).abs() < 1e-5);
        assert!((vals[7] - 1.0).abs() < 1e-5 && (vals[4] - 0.2).abs() < 1e-5);

        m.input.prep.as_mut().unwrap().window_norm = Some(WindowNorm::MinMax { low: 0.0, high: 1.0 });
        let out2 = m.compile(&rec(&refs, 4.0)).unwrap().run(&rec(&refs, 4.0));
        let v2 = out2.tensor.data.as_f32().unwrap();
        assert!((v2[0] - 0.0).abs() < 1e-5 && (v2[3] - 1.0).abs() < 1e-5);
        assert!((v2[4] - 0.0).abs() < 1e-5 && (v2[7] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn prepared_signal_slice_batch_matches_full_run_and_bounds_allocation() {
        use crate::infer::manifest::PrepSpec;
        let mut m = manifest(10.0, 1.0, 0.5, vec![
            group("eeg", 3, kinds(&[ChannelKind::Eeg]), OnMissing::Pad),
        ]);
        m.input.pad_last = true;
        m.input.patch = Some(PatchSecs { len_s: 0.5, hop_s: 0.5 });
        m.input.prep = Some(PrepSpec {
            window_norm: Some(WindowNorm::ZScore { clamp: Some(5.0) }),
            ..PrepSpec::default()
        });
        let s0: Vec<f32> = (0..37).map(|i| (i as f32 * 0.31).sin() * 20.0 + i as f32).collect();
        let s1: Vec<f32> = (0..37).map(|i| (i as f32 * 0.17).cos() * 15.0 - i as f32 * 0.5).collect();
        let refs = [
            ChannelRef::new("C3", ChannelKind::Eeg, &s0),
            ChannelRef::new("C4", ChannelKind::Eeg, &s1),
        ];
        let r = rec(&refs, 10.0);
        let plan = m.compile(&r).unwrap();
        let full = plan.run(&r);
        let prep = plan.prepare(&r);

        // Padded row 2 holds `None` (zero heap allocation).
        assert!(prep.channels[2].is_none());
        assert_eq!(prep.n, full.n);
        assert!(prep.n >= 6);

        let full_f32 = full.tensor.data.as_f32().unwrap();
        let c = full.tensor.shape[1];
        let inner: usize = full.tensor.shape[2..].iter().product();

        // Slice sub-batches and sub-row ranges; must match full tensor bit-for-bit.
        for &(start, take) in &[(0, 2), (2, 3), (prep.n - 1, 4)] {
            let actual = take.min(prep.n - start);
            let batch = prep.slice_batch(&(0..c), start, take);
            assert_eq!(batch.shape, vec![actual, c, 2, 5]);
            let b_f32 = batch.data.as_f32().unwrap();
            assert_eq!(b_f32.len(), actual * c * inner, "batch allocation must scale with batch size");
            assert_eq!(b_f32, &full_f32[start * c * inner..(start + actual) * c * inner]);
        }

        // Sub-row slice (single channel row 1).
        let sub = prep.slice_batch(&(1..2), 1, 2);
        assert_eq!(sub.shape, vec![2, 1, 2, 5]);
        let sub_f32 = sub.data.as_f32().unwrap();
        for wi in 0..2 {
            let full_off = ((1 + wi) * c + 1) * inner;
            assert_eq!(&sub_f32[wi * inner..(wi + 1) * inner], &full_f32[full_off..full_off + inner]);
        }
    }
}
