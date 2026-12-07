//! Pure recipe layer: a serializable, document-independent, portable ordered
//! pipeline of processing steps (`steps: Vec<RecipeStep>`) that can be extracted
//! from a document's edits, saved/shared as JSON, validated with order-aware
//! preflight checks against target recordings or BIDS datasets, rendered into a
//! publication-ready Methods paragraph, baked into a new in-memory tab, and
//! replayed onto any recording or BIDS cohort.
//!
//! Backward compatibility: [`Recipe::from_json_str`] seamlessly migrates legacy
//! v1, v2, and v3 fixed-stage recipe `.json` files into v4 ordered step lists
//! while rejecting unsupported future versions or invalid numerical parameters.

use serde::{Deserialize, Serialize};
use crate::dsp::{DetrendMode, FilterKind, FilterScope, FilterSpec};
use crate::ica::{IcaMethod, classify::{IcClass, IcThresholds}};
use crate::interp::detect::{BadCriteria, BadThresholds};
use crate::montage::MontageSpec;
use crate::signal::ChannelKind;
use crate::app::edits::{AsrSpec, Edits, Preprocess, ZapLineSpec};

/// Current recipe format version.  v1, v2, and v3 recipes migrate automatically
/// via [`Recipe::from_json_str`]; versions above `RECIPE_VERSION` are rejected.
pub(crate) const RECIPE_VERSION: u32 = 4;

/// Selectable item in the Recipe Workbench spine (pinned Input, step `i`, or pinned Output).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum SelectedItem {
    Input,
    Step(usize),
    Output,
}

/// Case-insensitive glob matching supporting `*` wildcards (e.g. `EXG*`, `GSR*`, `Status`).
pub fn glob_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.trim().to_ascii_lowercase().chars().collect();
    let t: Vec<char> = text.trim().to_ascii_lowercase().chars().collect();
    if p.is_empty() {
        return false;
    }
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star_pi, mut star_ti) = (None, 0usize);
    while ti < t.len() {
        if pi < p.len() && p[pi] == t[ti] {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_pi = Some(pi);
            star_ti = ti;
            pi += 1;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

/// Retype channels matching `pattern` (exact name or `*` glob) to `kind`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetypeRule {
    pub pattern: String,
    pub kind:    ChannelKind,
}

/// Rename a channel from `from` (case-insensitive exact match) to `to`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RenameRule {
    pub from: String,
    pub to:   String,
}

/// Derive a virtual bipolar auxiliary channel (`name = pos - neg`, e.g. `HEOG = EXG1 - EXG2`)
/// appended alongside unipolar scalp EEG without replacing the scalp montage.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VirtualBipolar {
    pub name: String,
    pub pos:  String,
    pub neg:  String,
    pub kind: ChannelKind,
}

/// Multiply matching channels by `factor` (e.g. `-1.0` polarity flip, `1000.0` mV→µV).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScaleRule {
    pub pattern: String,
    pub factor:  f64,
}

/// Portable channel preparation rules (retype, rename, drop, virtual bipolar, scale).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ChannelSetupStep {
    #[serde(default)]
    pub retype:         Vec<RetypeRule>,
    #[serde(default)]
    pub rename:         Vec<RenameRule>,
    #[serde(default)]
    pub drop:           Vec<String>,
    #[serde(default)]
    pub derive_bipolar: Vec<VirtualBipolar>,
    #[serde(default)]
    pub scale:          Vec<ScaleRule>,
}

impl ChannelSetupStep {
    pub fn is_active(&self) -> bool {
        !self.retype.is_empty()
            || !self.rename.is_empty()
            || !self.drop.is_empty()
            || !self.derive_bipolar.is_empty()
            || !self.scale.is_empty()
    }

    pub fn rule_count(&self) -> usize {
        self.retype.len() + self.rename.len() + self.drop.len()
            + self.derive_bipolar.len() + self.scale.len()
    }
}

/// Where bad-channel flags come from when [`DetectBadStep`] runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum BadChannelSource {
    /// Union of PREP auto-detection and BIDS `_channels.tsv` `status = bad`.
    #[default]
    AutoAndBids,
    /// PREP auto-detection only (ignores `_channels.tsv` `status = bad`).
    AutoOnly,
    /// BIDS `_channels.tsv` `status = bad` only (skips signal-based auto-detection).
    BidsOnly,
}

impl BadChannelSource {
    pub fn label(self) -> &'static str {
        match self {
            Self::AutoAndBids => "Auto + BIDS",
            Self::AutoOnly    => "Auto (PREP)",
            Self::BidsOnly    => "BIDS only",
        }
    }
}

fn default_max_bad_frac() -> f64 { 0.25 }

/// Bad scalp-EEG channel detection step (flags bad channels for exclusion from
/// ZapLine/ASR/CAR and for later [`StepKind::InterpolateBadChannels`] or
/// [`StepKind::DropBadChannels`]).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct DetectBadStep {
    #[serde(default)]
    pub source: BadChannelSource,
    #[serde(default)]
    pub criteria: BadCriteria,
    #[serde(default)]
    pub thresholds: BadThresholds,
    /// Safety cap on the fraction of EEG channels auto-detected as bad (`0.05..=1.0`).
    /// If auto-detection exceeds this fraction on a recording, auto-flagging is
    /// skipped with a warning so a noisy session doesn't over-interpolate/drop the cap.
    #[serde(default = "default_max_bad_frac")]
    pub max_bad_frac: f64,
}

impl Default for DetectBadStep {
    fn default() -> Self {
        Self {
            source:       BadChannelSource::AutoAndBids,
            criteria:     BadCriteria::default(),
            thresholds:   BadThresholds::default(),
            max_bad_frac: default_max_bad_frac(),
        }
    }
}

/// How ZapLine-plus picks the mains fundamental frequency per recording.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) enum LineFreqMode {
    /// Read `PowerLineFrequency` from BIDS `_eeg.json` when available, else `fallback_hz`.
    AutoFromBids { fallback_hz: f64 },
    /// Always use this fixed fundamental frequency (Hz).
    Fixed(f64),
}

impl Default for LineFreqMode {
    fn default() -> Self { Self::AutoFromBids { fallback_hz: 50.0 } }
}

impl LineFreqMode {
    /// Resolve the effective mains fundamental frequency for a recording.
    pub fn resolve(self, file_line_hz: Option<f64>, app_mains_hz: f64) -> f64 {
        match self {
            Self::Fixed(hz) => hz,
            Self::AutoFromBids { fallback_hz } => {
                file_line_hz
                    .filter(|&f| f.is_finite() && f > 10.0)
                    .unwrap_or_else(|| if fallback_hz > 10.0 { fallback_hz } else { app_mains_hz })
            }
        }
    }
}

fn default_true() -> bool { true }

/// First-class ZapLine / ZapLine-plus spatial-spectral mains removal step.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct ZapLineStep {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub line_mode: LineFreqMode,
    #[serde(default = "default_true")]
    pub adaptive: bool,
    #[serde(default)]
    pub n_remove: Option<usize>,
}

impl Default for ZapLineStep {
    fn default() -> Self {
        Self {
            enabled:   true,
            line_mode: LineFreqMode::default(),
            adaptive:  true,
            n_remove:  None,
        }
    }
}

impl ZapLineStep {
    pub fn to_spec(self, enabled: bool, file_line_hz: Option<f64>, app_mains_hz: f64) -> ZapLineSpec {
        ZapLineSpec {
            enabled,
            line_hz:  self.line_mode.resolve(file_line_hz, app_mains_hz),
            adaptive: self.adaptive,
            n_remove: self.n_remove,
        }
    }
}

/// Standard clinical 10-20 bipolar chain presets, resolved by electrode name per file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum BipolarPreset {
    DoubleBanana,
    Transverse,
}

impl BipolarPreset {
    pub fn label(self) -> &'static str {
        match self {
            Self::DoubleBanana => "10-20 Double-banana",
            Self::Transverse   => "10-20 Transverse",
        }
    }
}

/// Portable montage specification stored in a [`Recipe`].  Uses electrode **names**
/// (resolved per recording via 10-20 alias matching) instead of file-specific integer
/// indices; [`RecipeMontage::LegacyIndices`] exists only as a migration fallback for
/// v1 JSON files and is flagged as non-portable in preflight validation.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub(crate) enum RecipeMontage {
    Average,
    Reference {
        channels: Vec<String>,
        #[serde(default)]
        drop_refs: bool,
        #[serde(default)]
        fallback_car: bool,
    },
    BipolarPreset { preset: BipolarPreset },
    Bipolar { pairs: Vec<(String, String)> },
    Csd {
        lambda:      f64,
        stiffness:   u32,
        n_legendre:  usize,
        head_radius: f64,
    },
    LegacyIndices { spec: MontageSpec },
}

impl RecipeMontage {
    pub fn csd_default() -> Self {
        match MontageSpec::csd_default() {
            MontageSpec::Csd { lambda, stiffness, n_legendre, head_radius } =>
                Self::Csd { lambda, stiffness, n_legendre, head_radius },
            _ => unreachable!(),
        }
    }

    pub fn is_legacy(&self) -> bool {
        matches!(self, Self::LegacyIndices { .. })
    }

    pub fn is_csd(&self) -> bool {
        matches!(self, Self::Csd { .. })
    }

    pub fn is_bipolar(&self) -> bool {
        matches!(self, Self::BipolarPreset { .. } | Self::Bipolar { .. })
            || matches!(self, Self::LegacyIndices { spec: MontageSpec::Bipolar { .. } })
    }

    pub fn short_label(&self) -> String {
        match self {
            Self::Average => "CAR (EEG)".to_string(),
            Self::Reference { channels, .. } => {
                if channels.is_empty() {
                    "Ref (none)".to_string()
                } else if channels.len() <= 3 {
                    format!("Ref · {}", channels.join(" + "))
                } else {
                    format!("Ref · {} ch", channels.len())
                }
            }
            Self::BipolarPreset { preset } => preset.label().to_string(),
            Self::Bipolar { pairs } => format!("Bipolar · {} pairs", pairs.len()),
            Self::Csd { .. } => "Surface Laplacian (CSD)".to_string(),
            Self::LegacyIndices { spec } => match spec {
                MontageSpec::Reference { refs } => format!("Legacy Ref · {} idx", refs.len()),
                MontageSpec::Bipolar { pairs }  => format!("Legacy Bipolar · {} pairs", pairs.len()),
                MontageSpec::Average            => "CAR (EEG)".to_string(),
                MontageSpec::Csd { .. }         => "Surface Laplacian (CSD)".to_string(),
            },
        }
    }

    /// Convert a document's [`MontageSpec`] into a portable [`RecipeMontage`] using
    /// `names` to resolve integer indices into electrode names (and recognizing exact
    /// standard 10-20 bipolar presets).
    pub fn from_spec(spec: &MontageSpec, names: &[String]) -> Self {
        match spec {
            MontageSpec::Average => Self::Average,
            MontageSpec::Csd { lambda, stiffness, n_legendre, head_radius } =>
                Self::Csd { lambda: *lambda, stiffness: *stiffness, n_legendre: *n_legendre, head_radius: *head_radius },
            MontageSpec::Reference { refs } => {
                if !names.is_empty() && refs.iter().all(|&i| i < names.len()) {
                    let channels = refs.iter().map(|&i| names[i].trim().to_string()).collect();
                    Self::Reference { channels, drop_refs: false, fallback_car: false }
                } else {
                    Self::LegacyIndices { spec: spec.clone() }
                }
            }
            MontageSpec::Bipolar { pairs } => {
                if !names.is_empty() && !pairs.is_empty() {
                    if *pairs == crate::ui::montage::double_banana(names) {
                        return Self::BipolarPreset { preset: BipolarPreset::DoubleBanana };
                    }
                    if *pairs == crate::ui::montage::transverse_bipolar(names) {
                        return Self::BipolarPreset { preset: BipolarPreset::Transverse };
                    }
                    if pairs.iter().all(|&(a, b)| a < names.len() && b < names.len()) {
                        let named = pairs.iter()
                            .map(|&(a, b)| (names[a].trim().to_string(), names[b].trim().to_string()))
                            .collect();
                        return Self::Bipolar { pairs: named };
                    }
                }
                Self::LegacyIndices { spec: spec.clone() }
            }
        }
    }

    /// Resolve this portable montage against a target recording's channel `names`.
    /// Returns `(resolved_spec, warnings)`.
    pub fn resolve(&self, names: &[String]) -> (Option<MontageSpec>, Vec<String>) {
        let mut warns = Vec::new();
        let spec = match self {
            Self::Average => Some(MontageSpec::Average),
            Self::Csd { lambda, stiffness, n_legendre, head_radius } => Some(MontageSpec::Csd {
                lambda: *lambda, stiffness: *stiffness, n_legendre: *n_legendre, head_radius: *head_radius,
            }),
            Self::Reference { channels, fallback_car, .. } => {
                if channels.is_empty() {
                    return (None, warns);
                }
                let mut refs = Vec::new();
                let mut missing = Vec::new();
                for ch in channels {
                    if let Some(idx) = crate::ui::montage::find_electrode(names, ch) {
                        if !refs.contains(&idx) { refs.push(idx); }
                    } else {
                        missing.push(ch.clone());
                    }
                }
                if !missing.is_empty() {
                    if refs.is_empty() && *fallback_car {
                        warns.push(format!(
                            "Reference electrode(s) not found ({}) — fell back to CAR",
                            missing.join(", "),
                        ));
                        return (Some(MontageSpec::Average), warns);
                    }
                    warns.push(format!("Reference electrode(s) not found: {}", missing.join(", ")));
                }
                if refs.is_empty() {
                    None
                } else {
                    Some(MontageSpec::Reference { refs })
                }
            }
            Self::BipolarPreset { preset } => {
                let pairs = match preset {
                    BipolarPreset::DoubleBanana => crate::ui::montage::double_banana(names),
                    BipolarPreset::Transverse   => crate::ui::montage::transverse_bipolar(names),
                };
                if pairs.is_empty() {
                    warns.push(format!("{} matched 0 pairs on this recording", preset.label()));
                    None
                } else {
                    Some(MontageSpec::Bipolar { pairs })
                }
            }
            Self::Bipolar { pairs } => {
                let mut resolved = Vec::new();
                let mut missing = 0usize;
                for (a, b) in pairs {
                    match (
                        crate::ui::montage::find_electrode(names, a),
                        crate::ui::montage::find_electrode(names, b),
                    ) {
                        (Some(ia), Some(ib)) if ia != ib => resolved.push((ia, ib)),
                        _ => missing += 1,
                    }
                }
                if missing > 0 {
                    warns.push(format!("{missing} bipolar pair(s) skipped (electrodes missing)"));
                }
                if resolved.is_empty() {
                    None
                } else {
                    Some(MontageSpec::Bipolar { pairs: resolved })
                }
            }
            Self::LegacyIndices { spec } => {
                warns.push("Legacy index-based montage is not portable across differing channel layouts".into());
                Some(spec.clone())
            }
        };
        (spec, warns)
    }
}

/// Which biophysical IC artifact classes are automatically rejected when Auto-ICA runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct IcaRejectClasses {
    pub eye:           bool,
    pub heart:         bool,
    pub muscle:        bool,
    pub line:          bool,
    pub channel_noise: bool,
}

impl Default for IcaRejectClasses {
    /// Conservative canonical default: reject ocular and cardiac artifacts only.
    fn default() -> Self {
        Self { eye: true, heart: true, muscle: false, line: false, channel_noise: false }
    }
}

impl IcaRejectClasses {
    pub fn matches(self, class: IcClass) -> bool {
        match class {
            IcClass::Brain        => false,
            IcClass::Eye          => self.eye,
            IcClass::Heart        => self.heart,
            IcClass::Muscle       => self.muscle,
            IcClass::Line         => self.line,
            IcClass::ChannelNoise => self.channel_noise,
        }
    }

    pub fn any(self) -> bool {
        self.eye || self.heart || self.muscle || self.line || self.channel_noise
    }

    pub fn summary(self) -> String {
        let mut out = Vec::new();
        if self.eye           { out.push("Eye"); }
        if self.heart         { out.push("Heart"); }
        if self.muscle        { out.push("Muscle"); }
        if self.line          { out.push("Line"); }
        if self.channel_noise { out.push("Noise"); }
        if out.is_empty() { "None".to_string() } else { out.join(", ") }
    }
}

fn default_max_ica_reject_frac() -> f64 { 0.40 }

/// Automated ICA decomposition + biophysical artifact rejection intent.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct IcaRecipeStep {
    #[serde(default = "default_true")]
    pub enabled:         bool,
    #[serde(default)]
    pub method:          IcaMethod,
    #[serde(default)]
    pub n_components:    Option<usize>,
    #[serde(default)]
    pub reject:          IcaRejectClasses,
    /// Safety cap on the fraction of ICs auto-rejected (`0.05..=1.0`, default `0.40`).
    /// When exceeded, auto-rejection is skipped with a warning for manual review.
    #[serde(default = "default_max_ica_reject_frac")]
    pub max_reject_frac: f64,
    #[serde(default)]
    pub thresholds:      IcThresholds,
}

impl Default for IcaRecipeStep {
    fn default() -> Self {
        Self {
            enabled:         true,
            method:          IcaMethod::default(),
            n_components:    None,
            reject:          IcaRejectClasses::default(),
            max_reject_frac: default_max_ica_reject_frac(),
            thresholds:      IcThresholds::default(),
        }
    }
}

fn default_detrend_mean() -> DetrendMode { DetrendMode::Mean }

/// Per-channel DC / linear detrending step.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct DetrendStep {
    #[serde(default = "default_detrend_mean")]
    pub mode:  DetrendMode,
    #[serde(default)]
    pub scope: FilterScope,
}

impl Default for DetrendStep {
    fn default() -> Self {
        Self { mode: DetrendMode::Mean, scope: FilterScope::Eeg }
    }
}

/// Zero-phase IIR filter cascade step (with optional per-filter modality scopes
/// and per-file adaptive mains notch frequencies).
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct FilterStep {
    #[serde(default)]
    pub filters:          Vec<FilterSpec>,
    #[serde(default)]
    pub default_scope:    FilterScope,
    #[serde(default)]
    pub notch_auto_mains: bool,
}

impl FilterStep {
    /// Resolve `self.filters` for a recording with optional BIDS `PowerLineFrequency`.
    pub fn resolve_filters(&self, file_line_hz: Option<f64>) -> Vec<FilterSpec> {
        let target = file_line_hz.filter(|&f| (45.0..=65.0).contains(&f));
        if !self.notch_auto_mains || target.is_none() {
            return self.filters.clone();
        }
        let tgt = target.unwrap();
        self.filters.iter().map(|spec| {
            let mut s = *spec;
            if let FilterKind::Notch { freq_hz, q } = s.kind {
                for base in [50.0_f64, 60.0_f64] {
                    let k = (freq_hz / base).round();
                    if k >= 1.0 && k <= 6.0 && (freq_hz - k * base).abs() <= 1.5 {
                        s.kind = FilterKind::Notch { freq_hz: k * tgt, q };
                        break;
                    }
                }
            }
            s
        }).collect()
    }

    pub fn add_filter(&mut self, kind: FilterKind) {
        self.filters.push(FilterSpec::new(kind));
    }
    pub fn set_filter_scope_at(&mut self, i: usize, scope: Option<FilterScope>) {
        if let Some(f) = self.filters.get_mut(i) { f.scope = scope; }
    }
    pub fn delete_filter(&mut self, i: usize) {
        if i < self.filters.len() { self.filters.remove(i); }
    }
    pub fn toggle_filter(&mut self, i: usize) {
        if let Some(f) = self.filters.get_mut(i) { f.enabled = !f.enabled; }
    }
    pub fn set_filter_kind(&mut self, i: usize, kind: FilterKind) {
        if let Some(f) = self.filters.get_mut(i) { f.kind = kind; }
    }
    pub fn reorder_filter(&mut self, from: usize, to: usize) {
        if from >= self.filters.len() { return; }
        let insert = (if to > from { to - 1 } else { to }).min(self.filters.len() - 1);
        if insert == from { return; }
        let f = self.filters.remove(from);
        self.filters.insert(insert, f);
    }
}

/// Polyphase FIR resampling step.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct ResampleStep {
    pub target_hz: f32,
}

impl Default for ResampleStep {
    fn default() -> Self { Self { target_hz: 256.0 } }
}

fn default_norm_robust() -> crate::io::Normalize { crate::io::Normalize::Robust }
fn default_norm_clamp() -> Option<f32> { Some(20.0) }

/// Per-channel standardization step (`Robust` median/IQR or `ZScore`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct NormalizeStep {
    #[serde(default = "default_norm_robust")]
    pub mode:  crate::io::Normalize,
    #[serde(default)]
    pub scope: FilterScope,
    #[serde(default = "default_norm_clamp")]
    pub clamp: Option<f32>,
}

impl Default for NormalizeStep {
    fn default() -> Self {
        Self {
            mode:  crate::io::Normalize::Robust,
            scope: FilterScope::Eeg,
            clamp: Some(20.0),
        }
    }
}

/// Portable time-trimming mode.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) enum TrimMode {
    #[default]
    Off,
    /// Drop the first `start_s` seconds and last `end_s` seconds of each recording.
    Edge { start_s: f64, end_s: f64 },
    /// Keep the span between `start_marker` (or first event if empty) and `end_marker`
    /// (or last event if empty), padded by `pad_before_s` / `pad_after_s`.
    EventWindow {
        start_marker: String,
        end_marker:   String,
        pad_before_s: f64,
        pad_after_s:  f64,
    },
}

impl TrimMode {
    pub fn is_on(&self) -> bool {
        match self {
            Self::Off => false,
            Self::Edge { start_s, end_s } => *start_s > 0.0 || *end_s > 0.0,
            Self::EventWindow { .. } => true,
        }
    }
}

/// Action to take on automatically detected bad time segments (`BAD_amp` / `BAD_flat`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum BadSegmentAction {
    /// Append `BAD_amp` / `BAD_flat` spans to BIDS `_events.tsv` without altering signal length.
    #[default]
    AnnotateOnly,
    /// Append annotations and excise flagged spans from exported recordings.
    Excise,
}

impl BadSegmentAction {
    pub fn label(self) -> &'static str {
        match self {
            Self::AnnotateOnly => "Annotate only",
            Self::Excise       => "Excise spans",
        }
    }
}

fn default_seg_win_s() -> f64 { 1.0 }
fn default_seg_pad_s() -> f64 { 0.2 }
fn default_seg_min_ch() -> usize { 1 }

/// Automatic DC-invariant peak-to-peak / flat-segment detection step.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct BadSegmentStep {
    #[serde(default = "default_true")]
    pub enabled:     bool,
    #[serde(default)]
    pub ptp_max_uv:  Option<f64>,
    #[serde(default)]
    pub flat_min_uv: Option<f64>,
    #[serde(default = "default_seg_win_s")]
    pub window_s:    f64,
    #[serde(default = "default_seg_pad_s")]
    pub pad_s:       f64,
    #[serde(default = "default_seg_min_ch")]
    pub min_bad_ch:  usize,
    #[serde(default)]
    pub action:      BadSegmentAction,
}

impl Default for BadSegmentStep {
    fn default() -> Self {
        Self {
            enabled:     true,
            ptp_max_uv:  Some(200.0),
            flat_min_uv: Some(0.5),
            window_s:    default_seg_win_s(),
            pad_s:       default_seg_pad_s(),
            min_bad_ch:  default_seg_min_ch(),
            action:      BadSegmentAction::AnnotateOnly,
        }
    }
}

impl BadSegmentStep {
    pub fn to_config(self) -> crate::interp::segments::BadSegmentConfig {
        crate::interp::segments::BadSegmentConfig {
            ptp_max_uv:  self.ptp_max_uv,
            flat_min_uv: self.flat_min_uv,
            window_s:    self.window_s,
            pad_s:       self.pad_s,
            min_bad_ch:  self.min_bad_ch,
        }
    }
}

/// One typed processing step in a v4 [`Recipe`] pipeline.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub(crate) enum StepKind {
    ChannelSetup(ChannelSetupStep),
    DetectBadChannels(DetectBadStep),
    InterpolateBadChannels,
    DropBadChannels,
    ZapLine(ZapLineStep),
    Asr(AsrSpec),
    Montage(RecipeMontage),
    AutoIca(IcaRecipeStep),
    Detrend(DetrendStep),
    Filters(FilterStep),
    Resample(ResampleStep),
    Normalize(NormalizeStep),
    Trim(TrimMode),
    BadSegments(BadSegmentStep),
}

impl StepKind {
    pub fn label(&self) -> &'static str {
        match self {
            Self::ChannelSetup(_)        => "Channel setup",
            Self::DetectBadChannels(_)   => "Detect bad channels",
            Self::InterpolateBadChannels => "Interpolate bad channels",
            Self::DropBadChannels        => "Drop bad channels",
            Self::ZapLine(_)             => "ZapLine-plus",
            Self::Asr(_)                 => "ASR cleaning",
            Self::Montage(_)             => "Montage",
            Self::AutoIca(_)             => "Auto-ICA",
            Self::Detrend(_)             => "Detrend",
            Self::Filters(_)             => "Filters",
            Self::Resample(_)            => "Resample",
            Self::Normalize(_)           => "Normalize",
            Self::Trim(_)                => "Trim",
            Self::BadSegments(_)         => "Bad segments",
        }
    }

    /// Canonical neuroscience execution rank (used by `is_canonical_order` and `sort_canonical`).
    pub fn canonical_rank(&self) -> u8 {
        match self {
            Self::ChannelSetup(_)        => 1,
            Self::DetectBadChannels(_)   => 2,
            Self::ZapLine(_)             => 3,
            Self::Asr(_)                 => 4,
            Self::InterpolateBadChannels | Self::DropBadChannels => 5,
            Self::Montage(_)             => 6,
            Self::AutoIca(_)             => 7,
            Self::Detrend(_)             => 8,
            Self::Filters(_)             => 9,
            Self::Resample(_)            => 10,
            Self::BadSegments(_)         => 11,
            Self::Normalize(_)           => 12,
            Self::Trim(_)                => 13,
        }
    }

    /// Discriminant key for duplicate-step detection in `is_live_compatible`.
    fn live_slot_id(&self) -> u8 {
        match self {
            Self::ChannelSetup(_)        => 1,
            Self::DetectBadChannels(_)   => 2,
            Self::InterpolateBadChannels | Self::DropBadChannels => 3,
            Self::ZapLine(_)             => 4,
            Self::Asr(_)                 => 5,
            Self::Montage(_)             => 6,
            Self::AutoIca(_)             => 7,
            Self::Detrend(_)             => 8,
            Self::Filters(_)             => 9,
            Self::Resample(_)            => 10,
            Self::BadSegments(_)         => 11,
            Self::Normalize(_)           => 12,
            Self::Trim(_)                => 13,
        }
    }

    pub fn is_heavy_spatial(&self) -> bool {
        matches!(self, Self::ZapLine(_) | Self::Asr(_) | Self::AutoIca(_))
    }

    /// Concise 1-line summary for spine cards and batch modal chips.
    pub fn summary(&self) -> String {
        match self {
            Self::ChannelSetup(cs) => {
                let n = cs.rule_count();
                if n == 0 { "No rules".into() }
                else { format!("{n} rule{}", if n == 1 { "" } else { "s" }) }
            }
            Self::DetectBadChannels(d) => {
                format!("{} · ≤{:.0}%", d.source.label(), d.max_bad_frac * 100.0)
            }
            Self::InterpolateBadChannels => "Spherical spline (Perrin)".into(),
            Self::DropBadChannels        => "Remove flagged bad EEG".into(),
            Self::ZapLine(z) => {
                let hz = match z.line_mode {
                    LineFreqMode::AutoFromBids { fallback_hz } => format!("Auto ({fallback_hz:.0} Hz)"),
                    LineFreqMode::Fixed(f) => format!("{f:.0} Hz"),
                };
                if z.adaptive { format!("Adaptive · {hz}") } else { format!("Fixed · {hz}") }
            }
            Self::Asr(a) => {
                let m = match a.metric {
                    crate::asr::AsrMetric::Euclidean  => "ASR",
                    crate::asr::AsrMetric::Riemannian => "rASR",
                };
                format!("{m} {:.0}σ · {}", a.cutoff,
                    if a.calib_start_s.is_none() { "Auto" } else { "Manual" })
            }
            Self::Montage(m) => m.short_label(),
            Self::AutoIca(ica) => {
                let m = match ica.method {
                    IcaMethod::FastIca    => "FastICA",
                    IcaMethod::ExtInfomax => "Infomax",
                };
                format!("{m} · {}", ica.reject.summary())
            }
            Self::Detrend(d) => format!("{} · {}", d.mode.label(), d.scope.label()),
            Self::Filters(fs) => {
                let n = fs.filters.iter().filter(|f| f.enabled).count();
                if n == 0 {
                    "No active filters".into()
                } else {
                    let per = fs.filters.iter().any(|f| f.enabled && f.scope.is_some());
                    let sc = if per { "Per-ch" } else { fs.default_scope.label() };
                    format!("{n} filter{} · {sc}", if n == 1 { "" } else { "s" })
                }
            }
            Self::Resample(r) => format!("{} Hz · Polyphase FIR", fmt_num(r.target_hz as f64)),
            Self::Normalize(n) => {
                let nm = match n.mode {
                    crate::io::Normalize::Robust => "Robust",
                    crate::io::Normalize::ZScore => "Z-score",
                    crate::io::Normalize::Off    => "Off",
                };
                let cl = match n.clamp {
                    Some(c) => format!("±{}", fmt_num(c as f64)),
                    None    => "unclamped".into(),
                };
                format!("{nm} · {} · {cl}", n.scope.label())
            }
            Self::Trim(t) => match t {
                TrimMode::Off => "Off".into(),
                TrimMode::Edge { start_s, end_s } =>
                    format!("Edge −{} / −{} s", fmt_num(*start_s), fmt_num(*end_s)),
                TrimMode::EventWindow { start_marker, end_marker, .. } => {
                    let s = if start_marker.trim().is_empty() { "first" } else { start_marker.trim() };
                    let e = if end_marker.trim().is_empty() { "last" } else { end_marker.trim() };
                    format!("Events {s} → {e}")
                }
            },
            Self::BadSegments(bs) => {
                let mut parts = Vec::new();
                if let Some(p) = bs.ptp_max_uv { parts.push(format!(">{}µV", fmt_num(p))); }
                if let Some(f) = bs.flat_min_uv { parts.push(format!("<{}µV", fmt_num(f))); }
                let cond = if parts.is_empty() { "No bounds".into() } else { parts.join(" / ") };
                format!("{cond} · {}", bs.action.label())
            }
        }
    }
}

/// One step entry in a [`Recipe`]'s ordered pipeline.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct RecipeStep {
    #[serde(default = "default_true")]
    pub enabled: bool,
    pub kind:    StepKind,
}

impl RecipeStep {
    pub fn new(kind: StepKind) -> Self {
        Self { enabled: true, kind }
    }
}

/// Which channels are retained in batch/derivative exports (when montage preserves channels).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum ChannelPolicy {
    /// Honor BIDS `_channels.tsv` visibility (EEG visible by default; auxiliary hidden).
    #[default]
    BidsVisible,
    /// Export scalp-EEG channels only.
    EegOnly,
    /// Export all electrophysiology channels (EEG + EOG + ECG + EMG).
    ElectrophysOnly,
    /// Keep every recorded channel (including auxiliary / trigger channels).
    All,
}

impl ChannelPolicy {
    pub fn label(self) -> &'static str {
        match self {
            Self::BidsVisible     => "BIDS visible",
            Self::EegOnly         => "EEG only",
            Self::ElectrophysOnly => "Electrophys",
            Self::All             => "All channels",
        }
    }
}

/// Output file format for BIDS batch derivatives / flat exports.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum BatchFormat {
    #[default]
    Bdf,
    BrainVision,
    Xdf,
}

impl BatchFormat {
    pub fn ext(self) -> &'static str {
        match self {
            Self::Bdf         => "bdf",
            Self::BrainVision => "vhdr",
            Self::Xdf         => "xdf",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Bdf         => "BDF (24-bit)",
            Self::BrainVision => "BrainVision (f32)",
            Self::Xdf         => "XDF (f32)",
        }
    }
}

/// Export & BIDS Derivatives output preferences stored with the recipe.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct OutputStep {
    #[serde(default)]
    pub channel_policy: ChannelPolicy,
    #[serde(default)]
    pub format: BatchFormat,
    #[serde(default = "default_true")]
    pub write_bids_sidecars: bool,
}

impl Default for OutputStep {
    fn default() -> Self {
        Self {
            channel_policy:      ChannelPolicy::BidsVisible,
            format:              BatchFormat::Bdf,
            write_bids_sidecars: true,
        }
    }
}

fn default_phasic_version() -> String { env!("CARGO_PKG_VERSION").to_string() }

/// A reusable, portable ordered processing pipeline (`Recipe v4`).
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct Recipe {
    pub version:        u32,
    pub name:           String,
    #[serde(default)]
    pub description:    String,
    #[serde(default)]
    pub author:         String,
    #[serde(default)]
    pub notes:          String,
    #[serde(default = "default_phasic_version")]
    pub phasic_version: String,
    #[serde(default)]
    pub steps:          Vec<RecipeStep>,
    #[serde(default)]
    pub output:         OutputStep,
}

impl Default for Recipe {
    fn default() -> Self {
        Recipe {
            version:        RECIPE_VERSION,
            name:           "Untitled recipe".to_string(),
            description:    String::new(),
            author:         String::new(),
            notes:          String::new(),
            phasic_version: default_phasic_version(),
            steps:          Vec::new(),
            output:         OutputStep::default(),
        }
    }
}

/// Severity of a preflight validation finding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ValidationSeverity {
    Error,
    Warn,
    Info,
}

/// One preflight validation message linked to a selectable pipeline item.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ValidationIssue {
    pub target:   SelectedItem,
    pub severity: ValidationSeverity,
    pub message:  String,
}

/// Optional target-recording / BIDS-dataset context for [`Recipe::validate`].
#[derive(Clone, Debug, Default)]
pub(crate) struct ValidationContext<'a> {
    pub sfreq:              Option<f64>,
    pub duration_s:         Option<f64>,
    pub channel_names:      &'a [String],
    pub eeg_count:          Option<usize>,
    pub csd_positioned:     Option<usize>,
    pub file_line_hz:       Option<f64>,
    pub app_mains_hz:       f64,
    /// `(power_line_hz_rounded, recording_count)` distribution for an active BIDS dataset.
    pub dataset_powerlines: &'a [(u32, usize)],
    /// `(sfreq_rounded, recording_count)` distribution for an active BIDS dataset.
    pub dataset_sfreqs:     &'a [(u32, usize)],
}

// ── Legacy v1/v2/v3 deserialization structs for lossless migration ───────────

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
enum LegacyBadChannelAction {
    #[default]
    Interpolate,
    FlagOnly,
    Drop,
}

#[derive(Clone, Copy, Debug, Default, Deserialize)]
struct LegacyBadChannelStep {
    #[serde(default)]
    enabled: bool,
    #[serde(default)]
    source: BadChannelSource,
    #[serde(default)]
    action: LegacyBadChannelAction,
    #[serde(default)]
    criteria: BadCriteria,
    #[serde(default)]
    thresholds: BadThresholds,
    #[serde(default = "default_max_bad_frac")]
    max_bad_frac: f64,
}

#[derive(Deserialize)]
struct LegacyRecipeV3 {
    #[serde(default)]
    name: String,
    #[serde(default)]
    description: String,
    #[serde(default)]
    author: String,
    #[serde(default)]
    notes: String,
    #[serde(default = "default_phasic_version")]
    phasic_version: String,
    #[serde(default)]
    channel_setup: ChannelSetupStep,
    #[serde(default)]
    bad_channels: LegacyBadChannelStep,
    #[serde(default)]
    zapline: LegacyZapLineV3,
    #[serde(default)]
    asr: AsrSpec,
    #[serde(default)]
    montage: Option<RecipeMontage>,
    #[serde(default)]
    ica: LegacyIcaV3,
    #[serde(default)]
    filters: Vec<FilterSpec>,
    #[serde(default)]
    filter_scope: FilterScope,
    #[serde(default)]
    notch_auto_mains: bool,
    #[serde(default)]
    preprocess: Preprocess,
    #[serde(default)]
    trim: TrimMode,
    #[serde(default)]
    bad_segments: LegacyBadSegV3,
    #[serde(default)]
    output: OutputStep,
}

#[derive(Clone, Copy, Default, Deserialize)]
struct LegacyZapLineV3 {
    #[serde(default)]
    enabled: bool,
    #[serde(default)]
    line_mode: LineFreqMode,
    #[serde(default = "default_true")]
    adaptive: bool,
    #[serde(default)]
    n_remove: Option<usize>,
}

#[derive(Clone, Copy, Default, Deserialize)]
struct LegacyIcaV3 {
    #[serde(default)]
    enabled: bool,
    #[serde(default)]
    method: IcaMethod,
    #[serde(default)]
    n_components: Option<usize>,
    #[serde(default)]
    reject: IcaRejectClasses,
    #[serde(default = "default_max_ica_reject_frac")]
    max_reject_frac: f64,
    #[serde(default)]
    thresholds: IcThresholds,
}

#[derive(Clone, Copy, Default, Deserialize)]
struct LegacyBadSegV3 {
    #[serde(default)]
    enabled: bool,
    #[serde(default)]
    ptp_max_uv: Option<f64>,
    #[serde(default)]
    flat_min_uv: Option<f64>,
    #[serde(default = "default_seg_win_s")]
    window_s: f64,
    #[serde(default = "default_seg_pad_s")]
    pad_s: f64,
    #[serde(default = "default_seg_min_ch")]
    min_bad_ch: usize,
    #[serde(default)]
    action: BadSegmentAction,
}

impl Recipe {
    // ── Ordered step mutators ────────────────────────────────────────────────

    pub fn add_step(&mut self, kind: StepKind) -> usize {
        self.steps.push(RecipeStep::new(kind));
        self.steps.len() - 1
    }

    pub fn remove_step(&mut self, idx: usize) {
        if idx < self.steps.len() {
            self.steps.remove(idx);
        }
    }

    pub fn duplicate_step(&mut self, idx: usize) -> Option<usize> {
        let step = self.steps.get(idx)?.clone();
        self.steps.insert(idx + 1, step);
        Some(idx + 1)
    }

    /// Move step `from` to insertion index `to` (in the pre-move list).
    pub fn move_step(&mut self, from: usize, to: usize) {
        if from >= self.steps.len() { return; }
        let insert = (if to > from { to - 1 } else { to }).min(self.steps.len() - 1);
        if insert == from { return; }
        let s = self.steps.remove(from);
        self.steps.insert(insert, s);
    }

    pub fn toggle_step(&mut self, idx: usize) {
        if let Some(s) = self.steps.get_mut(idx) {
            s.enabled = !s.enabled;
        }
    }

    /// Whether enabled steps follow canonical neuroscience ordering.
    pub fn is_canonical_order(&self) -> bool {
        let ranks: Vec<u8> = self.steps.iter()
            .filter(|s| s.enabled)
            .map(|s| s.kind.canonical_rank())
            .collect();
        ranks.windows(2).all(|w| w[0] <= w[1])
    }

    /// Re-sort all steps into canonical neuroscience order (stable sort).
    pub fn sort_canonical(&mut self) {
        self.steps.sort_by_key(|s| s.kind.canonical_rank());
    }

    /// Number of enabled steps in this pipeline.
    pub fn active_step_count(&self) -> usize {
        self.steps.iter().filter(|s| s.enabled).count()
    }

    /// Whether any enabled step uses heavy spatial decomposition (ZapLine / ASR / ICA).
    pub fn has_heavy_spatial_step(&self) -> bool {
        self.steps.iter().any(|s| s.enabled && s.kind.is_heavy_spatial())
    }

    /// Whether this pipeline can be faithfully represented in the interactive
    /// non-destructive `Edits` overlay (canonical order, at most one enabled
    /// instance of each live-supported kind, and no bake-only virtual bipolar/scale).
    pub fn is_live_compatible(&self) -> bool {
        if !self.is_canonical_order() {
            return false;
        }
        let mut seen = [false; 16];
        for step in self.steps.iter().filter(|s| s.enabled) {
            let slot = step.kind.live_slot_id() as usize;
            if seen[slot] {
                return false;
            }
            seen[slot] = true;
            if let StepKind::ChannelSetup(cs) = &step.kind {
                if !cs.derive_bipolar.is_empty() || !cs.scale.is_empty() {
                    return false;
                }
            }
            if matches!(step.kind, StepKind::BadSegments(_)) {
                return false;
            }
        }
        true
    }

    /// Whether any enabled `DetectBadChannels` step needs signal-based PREP detection.
    pub fn wants_auto_badchan(&self) -> bool {
        self.steps.iter().any(|s| {
            s.enabled && matches!(
                s.kind,
                StepKind::DetectBadChannels(d) if d.source != BadChannelSource::BidsOnly
            )
        })
    }

    /// First enabled `DetectBadChannels` step, if any.
    pub fn first_detect_bad(&self) -> Option<&DetectBadStep> {
        self.steps.iter().find_map(|s| match &s.kind {
            StepKind::DetectBadChannels(d) if s.enabled => Some(d),
            _ => None,
        })
    }

    /// First enabled `AutoIca` step, if any.
    pub fn first_auto_ica(&self) -> Option<&IcaRecipeStep> {
        self.steps.iter().find_map(|s| match &s.kind {
            StepKind::AutoIca(ica) if s.enabled => Some(ica),
            _ => None,
        })
    }

    /// Disable any enabled IIR Notch filter within `±2 Hz` of `line_hz` across all `Filters` steps.
    pub fn disable_overlapping_notches(&mut self, line_hz: f64) {
        for step in &mut self.steps {
            if let StepKind::Filters(fs) = &mut step.kind {
                for f in &mut fs.filters {
                    if f.enabled && matches!(f.kind, FilterKind::Notch { freq_hz, .. } if (freq_hz - line_hz).abs() <= 2.0) {
                        f.enabled = false;
                    }
                }
            }
        }
    }

    /// Lift a portable v4 recipe out of a document's live `Edits`, resolving
    /// index-based montages into electrode names via `names`.
    pub fn from_edits_named(edits: &Edits, names: &[String]) -> Recipe {
        let mut steps = Vec::new();

        // 1. Channel setup (retype / rename / drop)
        let mut cs = ChannelSetupStep::default();
        for ck in &edits.ch_kinds {
            if let Some(nm) = names.get(ck.src) {
                cs.retype.push(RetypeRule { pattern: nm.trim().to_string(), kind: ck.kind });
            }
        }
        if let Some(chs) = &edits.channels {
            for ce in chs {
                if let Some(orig) = names.get(ce.src) {
                    if !ce.visible {
                        cs.drop.push(orig.trim().to_string());
                    } else if ce.name.trim() != orig.trim() {
                        cs.rename.push(RenameRule {
                            from: orig.trim().to_string(),
                            to:   ce.name.trim().to_string(),
                        });
                    }
                }
            }
        }
        if cs.is_active() {
            steps.push(RecipeStep::new(StepKind::ChannelSetup(cs)));
        }

        // 2. Early resample if set
        if edits.preprocess.early_resample {
            if let Some(hz) = edits.preprocess.resample_hz {
                steps.push(RecipeStep::new(StepKind::Resample(ResampleStep { target_hz: hz })));
            }
        }

        // 3. Bad channel detection
        let has_interp = edits.interp.as_ref().is_some_and(|s| !s.is_empty());
        if has_interp {
            steps.push(RecipeStep::new(StepKind::DetectBadChannels(DetectBadStep::default())));
        }

        // 4. ZapLine
        if let Some(z) = edits.zapline {
            if z.enabled {
                steps.push(RecipeStep::new(StepKind::ZapLine(ZapLineStep {
                    enabled:   true,
                    line_mode: LineFreqMode::Fixed(z.line_hz),
                    adaptive:  z.adaptive,
                    n_remove:  z.n_remove,
                })));
            }
        }

        // 5. ASR
        if let Some(a) = edits.asr {
            if a.enabled {
                steps.push(RecipeStep::new(StepKind::Asr(a)));
            }
        }

        // 6. Interpolate bad channels
        if has_interp {
            steps.push(RecipeStep::new(StepKind::InterpolateBadChannels));
        }

        // 7. Montage
        if let Some(m) = &edits.montage {
            steps.push(RecipeStep::new(StepKind::Montage(RecipeMontage::from_spec(m, names))));
        }

        // 8. Auto-ICA
        if let Some(spec) = &edits.ica {
            let n_comp = spec.model.unmixing.len();
            let n_ch = spec.model.cols.len();
            steps.push(RecipeStep::new(StepKind::AutoIca(IcaRecipeStep {
                enabled: true,
                n_components: (n_comp > 0 && n_comp < n_ch).then_some(n_comp),
                ..IcaRecipeStep::default()
            })));
        }

        // 9. Detrend
        if edits.preprocess.detrend.is_on() {
            steps.push(RecipeStep::new(StepKind::Detrend(DetrendStep {
                mode:  edits.preprocess.detrend,
                scope: edits.preprocess.detrend_scope,
            })));
        }

        // 10. Filters
        if !edits.filters.is_empty() {
            steps.push(RecipeStep::new(StepKind::Filters(FilterStep {
                filters:          edits.filters.clone(),
                default_scope:    edits.filter_scope,
                notch_auto_mains: false,
            })));
        }

        // 11. Resample (standard post-filter)
        if !edits.preprocess.early_resample {
            if let Some(hz) = edits.preprocess.resample_hz {
                steps.push(RecipeStep::new(StepKind::Resample(ResampleStep { target_hz: hz })));
            }
        }

        // 12. Normalize
        if edits.preprocess.normalize.is_on() {
            steps.push(RecipeStep::new(StepKind::Normalize(NormalizeStep {
                mode:  edits.preprocess.normalize,
                scope: edits.preprocess.normalize_scope,
                clamp: edits.preprocess.normalize_clamp,
            })));
        }

        Recipe { steps, ..Recipe::default() }
    }

    /// Write portable specs into `edits` (test helper using empty names).
    #[cfg(test)]
    pub fn apply_to(&self, edits: &mut Edits) {
        let _ = self.apply_to_named(edits, &[], None, 50.0);
    }

    /// Project this recipe onto an interactive document's `Edits` overlay, resolving
    /// named montages and per-file mains frequencies against `names` and `file_line_hz`.
    /// Returns any resolution warnings (and an advisory if `!is_live_compatible()`).
    pub fn apply_to_named(
        &self,
        edits:        &mut Edits,
        names:        &[String],
        file_line_hz: Option<f64>,
        app_mains_hz: f64,
    ) -> Vec<String> {
        let mut warns = Vec::new();
        edits.filters.clear();
        edits.filter_scope = FilterScope::default();
        edits.montage = None;
        edits.asr = None;
        edits.zapline = None;
        edits.preprocess = Preprocess::default();

        if !self.is_live_compatible() && self.active_step_count() > 0 {
            warns.push("Recipe uses custom order or multi-pass steps — use 'Bake to tab' for exact sequential execution.".into());
        }

        let mut seen_filter = false;
        let mut seen_montage = false;
        let mut seen_zapline = false;
        let mut seen_asr = false;
        let mut seen_detrend = false;
        let mut seen_resample = false;
        let mut seen_norm = false;

        for step in self.steps.iter().filter(|s| s.enabled) {
            match &step.kind {
                StepKind::Filters(fs) => {
                    let resolved = fs.resolve_filters(file_line_hz);
                    if !seen_filter {
                        edits.filter_scope = fs.default_scope;
                        edits.filters = resolved;
                        seen_filter = true;
                    } else {
                        // Concatenate with explicit scope fallback if multiple filter steps exist
                        for mut f in resolved {
                            if f.scope.is_none() { f.scope = Some(fs.default_scope); }
                            edits.filters.push(f);
                        }
                    }
                }
                StepKind::Montage(rm) if !seen_montage => {
                    let (spec, w) = rm.resolve(names);
                    warns.extend(w);
                    edits.montage = spec;
                    seen_montage = true;
                }
                StepKind::ZapLine(z) if !seen_zapline => {
                    let spec = z.to_spec(true, file_line_hz, app_mains_hz);
                    edits.zapline = if spec.is_empty() { None } else { Some(spec) };
                    seen_zapline = true;
                }
                StepKind::Asr(a) if !seen_asr => {
                    let mut spec = *a;
                    spec.enabled = true;
                    edits.asr = Some(spec);
                    seen_asr = true;
                }
                StepKind::Detrend(d) if !seen_detrend => {
                    edits.preprocess.detrend = d.mode;
                    edits.preprocess.detrend_scope = d.scope;
                    seen_detrend = true;
                }
                StepKind::Resample(r) if !seen_resample => {
                    edits.preprocess.resample_hz = Some(r.target_hz);
                    seen_resample = true;
                }
                StepKind::Normalize(n) if !seen_norm => {
                    edits.preprocess.normalize = n.mode;
                    edits.preprocess.normalize_scope = n.scope;
                    edits.preprocess.normalize_clamp = n.clamp;
                    seen_norm = true;
                }
                _ => {}
            }
        }
        warns
    }

    /// Concise ordered step chips for the batch modal summary strip.
    pub fn pipeline_chips(&self) -> Vec<String> {
        self.steps.iter()
            .filter(|s| s.enabled)
            .map(|s| format!("{}: {}", s.kind.label(), s.kind.summary()))
            .collect()
    }

    /// Parse and validate a recipe JSON string, transparently migrating legacy
    /// v1, v2, and v3 recipes into v4.  Returns `(recipe, migrated)`.
    pub fn from_json_str(s: &str) -> Result<(Recipe, bool), String> {
        let mut val: serde_json::Value =
            serde_json::from_str(s).map_err(|e| format!("Invalid JSON: {e}"))?;
        let obj = val.as_object_mut()
            .ok_or_else(|| "Recipe JSON must be an object".to_string())?;
        let ver = obj.get("version").and_then(|v| v.as_u64()).unwrap_or(1) as u32;
        if ver == 0 || ver > RECIPE_VERSION {
            return Err(format!(
                "Unsupported recipe version {ver} (this build supports versions 1–{RECIPE_VERSION})"
            ));
        }

        if ver < RECIPE_VERSION {
            if ver == 1 {
                // Migrate v1 `montage: Option<MontageSpec>` → `Option<RecipeMontage>`.
                if let Some(m_val) = obj.get("montage").cloned() {
                    if !m_val.is_null() {
                        if let Ok(legacy) = serde_json::from_value::<MontageSpec>(m_val) {
                            let converted = match legacy {
                                MontageSpec::Average => RecipeMontage::Average,
                                MontageSpec::Csd { lambda, stiffness, n_legendre, head_radius } =>
                                    RecipeMontage::Csd { lambda, stiffness, n_legendre, head_radius },
                                other => RecipeMontage::LegacyIndices { spec: other },
                            };
                            obj.insert("montage".into(), serde_json::to_value(converted).unwrap());
                        }
                    }
                }
                // Migrate v1 `zapline: ZapLineSpec` → `ZapLineStep`.
                if let Some(z_val) = obj.get("zapline").cloned() {
                    if let Ok(legacy) = serde_json::from_value::<ZapLineSpec>(z_val) {
                        let converted = ZapLineStep {
                            enabled:   legacy.enabled,
                            line_mode: LineFreqMode::Fixed(legacy.line_hz),
                            adaptive:  legacy.adaptive,
                            n_remove:  legacy.n_remove,
                        };
                        obj.insert("zapline".into(), serde_json::to_value(converted).unwrap());
                    }
                }
            }
            let leg: LegacyRecipeV3 = serde_json::from_value(val)
                .map_err(|e| format!("Malformed legacy v{ver} recipe fields: {e}"))?;
            let recipe = Self::migrate_legacy_v3(leg);
            recipe.validate_schema()?;
            return Ok((recipe, true));
        }

        let recipe: Recipe =
            serde_json::from_value(val).map_err(|e| format!("Malformed recipe fields: {e}"))?;
        recipe.validate_schema()?;
        Ok((recipe, false))
    }

    fn migrate_legacy_v3(leg: LegacyRecipeV3) -> Recipe {
        let mut steps = Vec::new();
        if leg.channel_setup.is_active() {
            steps.push(RecipeStep::new(StepKind::ChannelSetup(leg.channel_setup)));
        }
        if leg.preprocess.early_resample {
            if let Some(hz) = leg.preprocess.resample_hz {
                steps.push(RecipeStep::new(StepKind::Resample(ResampleStep { target_hz: hz })));
            }
        }
        if leg.bad_channels.enabled {
            steps.push(RecipeStep::new(StepKind::DetectBadChannels(DetectBadStep {
                source:       leg.bad_channels.source,
                criteria:     leg.bad_channels.criteria,
                thresholds:   leg.bad_channels.thresholds,
                max_bad_frac: leg.bad_channels.max_bad_frac,
            })));
        }
        if leg.zapline.enabled {
            steps.push(RecipeStep::new(StepKind::ZapLine(ZapLineStep {
                enabled:   true,
                line_mode: leg.zapline.line_mode,
                adaptive:  leg.zapline.adaptive,
                n_remove:  leg.zapline.n_remove,
            })));
        }
        if leg.asr.enabled {
            steps.push(RecipeStep::new(StepKind::Asr(leg.asr)));
        }
        if leg.bad_channels.enabled {
            match leg.bad_channels.action {
                LegacyBadChannelAction::Interpolate =>
                    steps.push(RecipeStep::new(StepKind::InterpolateBadChannels)),
                LegacyBadChannelAction::Drop =>
                    steps.push(RecipeStep::new(StepKind::DropBadChannels)),
                LegacyBadChannelAction::FlagOnly => {}
            }
        }
        if let Some(m) = leg.montage {
            steps.push(RecipeStep::new(StepKind::Montage(m)));
        }
        if leg.ica.enabled {
            steps.push(RecipeStep::new(StepKind::AutoIca(IcaRecipeStep {
                enabled:         true,
                method:          leg.ica.method,
                n_components:    leg.ica.n_components,
                reject:          leg.ica.reject,
                max_reject_frac: leg.ica.max_reject_frac,
                thresholds:      leg.ica.thresholds,
            })));
        }
        if leg.preprocess.detrend.is_on() {
            steps.push(RecipeStep::new(StepKind::Detrend(DetrendStep {
                mode:  leg.preprocess.detrend,
                scope: leg.preprocess.detrend_scope,
            })));
        }
        if !leg.filters.is_empty() {
            steps.push(RecipeStep::new(StepKind::Filters(FilterStep {
                filters:          leg.filters,
                default_scope:    leg.filter_scope,
                notch_auto_mains: leg.notch_auto_mains,
            })));
        }
        if !leg.preprocess.early_resample {
            if let Some(hz) = leg.preprocess.resample_hz {
                steps.push(RecipeStep::new(StepKind::Resample(ResampleStep { target_hz: hz })));
            }
        }
        if leg.bad_segments.enabled {
            steps.push(RecipeStep::new(StepKind::BadSegments(BadSegmentStep {
                enabled:     true,
                ptp_max_uv:  leg.bad_segments.ptp_max_uv,
                flat_min_uv: leg.bad_segments.flat_min_uv,
                window_s:    leg.bad_segments.window_s,
                pad_s:       leg.bad_segments.pad_s,
                min_bad_ch:  leg.bad_segments.min_bad_ch,
                action:      leg.bad_segments.action,
            })));
        }
        if leg.preprocess.normalize.is_on() {
            steps.push(RecipeStep::new(StepKind::Normalize(NormalizeStep {
                mode:  leg.preprocess.normalize,
                scope: leg.preprocess.normalize_scope,
                clamp: leg.preprocess.normalize_clamp,
            })));
        }
        if leg.trim.is_on() {
            steps.push(RecipeStep::new(StepKind::Trim(leg.trim)));
        }
        Recipe {
            version:        RECIPE_VERSION,
            name:           if leg.name.is_empty() { "Migrated recipe".into() } else { leg.name },
            description:    leg.description,
            author:         leg.author,
            notes:          leg.notes,
            phasic_version: leg.phasic_version,
            steps,
            output:         leg.output,
        }
    }

    /// Strict numerical/structural schema validation across all steps.
    pub fn validate_schema(&self) -> Result<(), String> {
        for (si, step) in self.steps.iter().enumerate() {
            let tag = format!("Step {} ({})", si + 1, step.kind.label());
            match &step.kind {
                StepKind::ChannelSetup(cs) => {
                    for sr in &cs.scale {
                        if !sr.factor.is_finite() || sr.factor == 0.0 {
                            return Err(format!("{tag}: invalid scale factor {} for '{}'", sr.factor, sr.pattern));
                        }
                    }
                }
                StepKind::DetectBadChannels(d) => {
                    if !d.max_bad_frac.is_finite() || d.max_bad_frac <= 0.0 || d.max_bad_frac > 1.0 {
                        return Err(format!("{tag}: invalid safety cap {}", d.max_bad_frac));
                    }
                }
                StepKind::Asr(a) => {
                    if !a.cutoff.is_finite() || a.cutoff <= 0.0 {
                        return Err(format!("{tag}: invalid ASR cutoff {}", a.cutoff));
                    }
                }
                StepKind::Montage(RecipeMontage::Csd { lambda, stiffness, n_legendre, head_radius }) => {
                    if !lambda.is_finite() || *lambda <= 0.0 || *stiffness < 2 || *n_legendre < 5
                        || !head_radius.is_finite() || *head_radius <= 0.0
                    {
                        return Err(format!("{tag}: invalid CSD spline parameters"));
                    }
                }
                StepKind::AutoIca(ica) => {
                    if !ica.max_reject_frac.is_finite()
                        || ica.max_reject_frac < 0.05
                        || ica.max_reject_frac > 1.0
                    {
                        return Err(format!("{tag}: invalid Auto-ICA safety cap {}", ica.max_reject_frac));
                    }
                }
                StepKind::Filters(fs) => {
                    for (i, f) in fs.filters.iter().enumerate() {
                        match f.kind {
                            FilterKind::HighPass { cutoff_hz, order } | FilterKind::LowPass { cutoff_hz, order } => {
                                if !cutoff_hz.is_finite() || cutoff_hz <= 0.0 {
                                    return Err(format!("{tag} filter #{}: invalid cutoff {cutoff_hz}", i + 1));
                                }
                                if order == 0 || order > 12 {
                                    return Err(format!("{tag} filter #{}: invalid order {order}", i + 1));
                                }
                            }
                            FilterKind::BandPass { low_hz, high_hz, order } => {
                                if !low_hz.is_finite() || !high_hz.is_finite() || low_hz <= 0.0 || low_hz >= high_hz {
                                    return Err(format!("{tag} filter #{}: invalid band {low_hz}–{high_hz} Hz", i + 1));
                                }
                                if order == 0 || order > 12 {
                                    return Err(format!("{tag} filter #{}: invalid order {order}", i + 1));
                                }
                            }
                            FilterKind::Notch { freq_hz, q } => {
                                if !freq_hz.is_finite() || freq_hz <= 0.0 || !q.is_finite() || q <= 0.0 {
                                    return Err(format!("{tag} filter #{}: invalid notch ({freq_hz} Hz, Q {q})", i + 1));
                                }
                            }
                        }
                    }
                }
                StepKind::Resample(r) => {
                    if !r.target_hz.is_finite() || r.target_hz <= 0.0 {
                        return Err(format!("{tag}: invalid resample rate {}", r.target_hz));
                    }
                }
                StepKind::Normalize(n) => {
                    if let Some(c) = n.clamp {
                        if !c.is_finite() || c <= 0.0 {
                            return Err(format!("{tag}: invalid normalization clamp {c}"));
                        }
                    }
                }
                StepKind::Trim(t) => match t {
                    TrimMode::Off => {}
                    TrimMode::Edge { start_s, end_s } => {
                        if !start_s.is_finite() || !end_s.is_finite() || *start_s < 0.0 || *end_s < 0.0 {
                            return Err(format!("{tag}: edge trim durations must be non-negative"));
                        }
                    }
                    TrimMode::EventWindow { pad_before_s, pad_after_s, .. } => {
                        if !pad_before_s.is_finite() || !pad_after_s.is_finite() {
                            return Err(format!("{tag}: event window padding must be finite"));
                        }
                    }
                },
                StepKind::BadSegments(bs) => {
                    if !bs.window_s.is_finite() || bs.window_s <= 0.0
                        || !bs.pad_s.is_finite() || bs.pad_s < 0.0
                    {
                        return Err(format!("{tag}: invalid bad-segment window or padding"));
                    }
                }
                StepKind::InterpolateBadChannels
                | StepKind::DropBadChannels
                | StepKind::ZapLine(_)
                | StepKind::Montage(_)
                | StepKind::Detrend(_) => {}
            }
        }
        Ok(())
    }

    /// Order-aware preflight scientific & portability checks against an optional
    /// target recording and/or active BIDS dataset summary.
    pub fn validate(&self, ctx: &ValidationContext<'_>) -> Vec<ValidationIssue> {
        use ValidationSeverity::*;
        let mut out = Vec::new();
        let mains = if ctx.app_mains_hz > 10.0 { ctx.app_mains_hz } else { 50.0 };

        if self.active_step_count() == 0 {
            out.push(ValidationIssue {
                target: SelectedItem::Input,
                severity: Info,
                message: "No processing steps enabled — output will be a raw copy.".into(),
            });
            return out;
        }

        if !self.is_live_compatible() {
            out.push(ValidationIssue {
                target: SelectedItem::Input,
                severity: Info,
                message: "Multi-pass or custom-order pipeline — use 'Bake to tab' or 'Run BIDS…' for exact sequential execution.".into(),
            });
        }

        // Dataset power-line heterogeneity check (e.g. mixed 50/60 Hz in one BIDS dataset).
        if ctx.dataset_powerlines.len() > 1 {
            let parts: Vec<String> = ctx.dataset_powerlines.iter()
                .map(|(hz, n)| format!("{n}× {hz} Hz"))
                .collect();
            let first_zap = self.steps.iter().enumerate().find_map(|(i, s)| {
                (s.enabled && matches!(s.kind, StepKind::ZapLine(_))).then_some(i)
            });
            let first_flt = self.steps.iter().enumerate().find_map(|(i, s)| {
                (s.enabled && matches!(s.kind, StepKind::Filters(_))).then_some(i)
            });
            let fixed_zap = self.steps.iter().any(|s| {
                s.enabled && matches!(s.kind, StepKind::ZapLine(z) if matches!(z.line_mode, LineFreqMode::Fixed(_)))
            });
            let note = if fixed_zap {
                " — consider Auto (_eeg.json) or verify sidecar metadata"
            } else {
                ""
            };
            let target = first_zap.or(first_flt).map(SelectedItem::Step).unwrap_or(SelectedItem::Input);
            out.push(ValidationIssue {
                target,
                severity: Warn,
                message: format!("Mixed PowerLineFrequency in dataset: {}{note}", parts.join(", ")),
            });
        }

        let min_sfreq = ctx.dataset_sfreqs.iter().map(|&(f, _)| f as f64).fold(f64::INFINITY, f64::min);
        let mut cur_sfreq = ctx.sfreq.or_else(|| min_sfreq.is_finite().then_some(min_sfreq));
        let mut normalized = false;
        let mut transformed_spatial: Option<&'static str> = None;
        let mut trimmed_or_excised = false;
        let mut seen_detect_bad = false;
        let mut pre_detect_spatial: Vec<&'static str> = Vec::new();
        let mut enabled_zapline_hzs: Vec<(usize, f64)> = Vec::new();
        let mut prior_filter_highs: Vec<(usize, usize, f64)> = Vec::new();

        for (idx, step) in self.steps.iter().enumerate() {
            if !step.enabled { continue; }
            let target = SelectedItem::Step(idx);

            // Soft order warnings (never blocking):
            if normalized && matches!(
                step.kind,
                StepKind::DetectBadChannels(_) | StepKind::ZapLine(_) | StepKind::Asr(_)
                | StepKind::AutoIca(_) | StepKind::BadSegments(_)
            ) {
                out.push(ValidationIssue {
                    target,
                    severity: Warn,
                    message: format!(
                        "{} runs after Normalize — µV thresholds and physical covariance assumptions expect un-normalized µV.",
                        step.kind.label(),
                    ),
                });
            }
            if let Some(sp) = transformed_spatial {
                if matches!(step.kind, StepKind::AutoIca(_) | StepKind::ZapLine(_) | StepKind::Asr(_)) {
                    out.push(ValidationIssue {
                        target,
                        severity: Warn,
                        message: format!(
                            "{} runs after {sp} — spatial decomposition is normally run on unipolar scalp EEG before {sp}.",
                            step.kind.label(),
                        ),
                    });
                }
            }
            if trimmed_or_excised && matches!(
                step.kind,
                StepKind::Filters(_) | StepKind::Detrend(_) | StepKind::ZapLine(_)
                | StepKind::Asr(_) | StepKind::Resample(_)
            ) {
                out.push(ValidationIssue {
                    target,
                    severity: Warn,
                    message: format!(
                        "{} runs after Trim / Excise — filtering or resampling across excised boundaries can introduce edge transients.",
                        step.kind.label(),
                    ),
                });
            }

            match &step.kind {
                StepKind::ChannelSetup(cs) => {
                    if !ctx.channel_names.is_empty() {
                        for vb in &cs.derive_bipolar {
                            let p_ok = crate::ui::montage::find_electrode(ctx.channel_names, &vb.pos).is_some();
                            let n_ok = crate::ui::montage::find_electrode(ctx.channel_names, &vb.neg).is_some();
                            if !p_ok || !n_ok {
                                out.push(ValidationIssue {
                                    target,
                                    severity: Warn,
                                    message: format!(
                                        "Virtual bipolar '{}' ({} − {}) has missing electrode(s) on target.",
                                        vb.name, vb.pos, vb.neg,
                                    ),
                                });
                            }
                        }
                    }
                }
                StepKind::DetectBadChannels(_) => {
                    seen_detect_bad = true;
                    if !pre_detect_spatial.is_empty() {
                        out.push(ValidationIssue {
                            target,
                            severity: Warn,
                            message: format!(
                                "Detect bad channels runs after {} — corrupted channels can contaminate earlier spatial steps.",
                                pre_detect_spatial.join(", "),
                            ),
                        });
                    }
                }
                StepKind::InterpolateBadChannels => {
                    if !seen_detect_bad {
                        out.push(ValidationIssue {
                            target,
                            severity: Warn,
                            message: "Interpolate bad channels has no preceding Detect bad channels step (will only use BIDS status=bad if present).".into(),
                        });
                    }
                    if let Some(n_eeg) = ctx.eeg_count {
                        if n_eeg > 0 && n_eeg < 19 {
                            out.push(ValidationIssue {
                                target,
                                severity: Info,
                                message: format!(
                                    "Target has {n_eeg} EEG channels (<19) — consider Flag-only or Drop on low-density / PSG montages."
                                ),
                            });
                        }
                    }
                }
                StepKind::DropBadChannels => {
                    if !seen_detect_bad {
                        out.push(ValidationIssue {
                            target,
                            severity: Warn,
                            message: "Drop bad channels has no preceding Detect bad channels step.".into(),
                        });
                    }
                }
                StepKind::ZapLine(z) => {
                    if !seen_detect_bad && !pre_detect_spatial.contains(&"ZapLine") {
                        pre_detect_spatial.push("ZapLine");
                    }
                    if let Some(n_eeg) = ctx.eeg_count {
                        if n_eeg < 3 {
                            out.push(ValidationIssue {
                                target,
                                severity: Warn,
                                message: format!("ZapLine-plus requires ≥ 3 scalp-EEG channels (target has {n_eeg})."),
                            });
                        }
                    }
                    let z_hz = z.line_mode.resolve(ctx.file_line_hz, mains);
                    enabled_zapline_hzs.push((idx, z_hz));
                    if let Some(fs) = cur_sfreq {
                        if z_hz >= fs * 0.49 {
                            out.push(ValidationIssue {
                                target,
                                severity: Warn,
                                message: format!("ZapLine {z_hz:.0} Hz exceeds current Nyquist ({:.1} Hz at {fs:.0} Hz).", fs * 0.5),
                            });
                        }
                    }
                }
                StepKind::Asr(a) => {
                    if !seen_detect_bad && !pre_detect_spatial.contains(&"ASR") {
                        pre_detect_spatial.push("ASR");
                    }
                    if let Some(n_eeg) = ctx.eeg_count {
                        if n_eeg < 2 {
                            out.push(ValidationIssue {
                                target,
                                severity: Warn,
                                message: format!("ASR requires ≥ 2 scalp-EEG channels (target has {n_eeg})."),
                            });
                        }
                    }
                    if let Some(start) = a.calib_start_s {
                        out.push(ValidationIssue {
                            target,
                            severity: Warn,
                            message: format!(
                                "Manual ASR calibration start ({start:.0} s) is less portable across varying recording lengths — Auto (clean_windows) is recommended."
                            ),
                        });
                        if let Some(dur) = ctx.duration_s {
                            if start + 5.0 > dur {
                                out.push(ValidationIssue {
                                    target,
                                    severity: Error,
                                    message: format!(
                                        "Manual ASR start ({start:.0} s) is past target duration ({dur:.0} s)."
                                    ),
                                });
                            }
                        }
                    }
                }
                StepKind::Montage(m) => {
                    if matches!(m, RecipeMontage::Average) && !seen_detect_bad && !pre_detect_spatial.contains(&"CAR") {
                        pre_detect_spatial.push("CAR");
                    }
                    if m.is_legacy() {
                        out.push(ValidationIssue {
                            target,
                            severity: Warn,
                            message: "Legacy index-based montage (migrated from v1) is not portable across differing channel orders — convert to electrode names.".into(),
                        });
                    }
                    if !ctx.channel_names.is_empty() {
                        let (_, warns) = m.resolve(ctx.channel_names);
                        for w in warns {
                            if !w.contains("Legacy index-based") {
                                out.push(ValidationIssue { target, severity: Warn, message: w });
                            }
                        }
                    }
                    if m.is_csd() {
                        transformed_spatial = Some("CSD");
                        if let Some(pos_n) = ctx.csd_positioned {
                            if pos_n < 4 {
                                out.push(ValidationIssue {
                                    target,
                                    severity: Warn,
                                    message: format!("CSD requires ≥ 4 positioned scalp-EEG electrodes (target has {pos_n})."),
                                });
                            }
                        }
                    } else if m.is_bipolar() {
                        transformed_spatial = Some("Bipolar");
                    }
                    if let RecipeMontage::Reference { channels, drop_refs: false, .. } = m {
                        if channels.len() == 1 {
                            out.push(ValidationIssue {
                                target,
                                severity: Info,
                                message: format!(
                                    "Single-electrode reference ({}) leaves {} identically zero — enable 'Drop reference channels' if exporting for ICA/ML.",
                                    channels[0], channels[0],
                                ),
                            });
                        }
                    }
                }
                StepKind::AutoIca(ica) => {
                    if !ica.reject.any() {
                        out.push(ValidationIssue {
                            target,
                            severity: Warn,
                            message: "Auto-ICA is enabled with zero artifact classes selected to reject.".into(),
                        });
                    }
                    if let Some(n_eeg) = ctx.eeg_count {
                        if n_eeg < 2 {
                            out.push(ValidationIssue {
                                target,
                                severity: Warn,
                                message: format!("Auto-ICA requires ≥ 2 scalp-EEG channels (target has {n_eeg})."),
                            });
                        }
                    }
                }
                StepKind::Detrend(_) => {}
                StepKind::Filters(fs) => {
                    for (fi, f) in fs.filters.iter().enumerate() {
                        if !f.enabled { continue; }
                        let hi = match f.kind {
                            FilterKind::HighPass { cutoff_hz, .. } | FilterKind::LowPass { cutoff_hz, .. } => cutoff_hz,
                            FilterKind::BandPass { low_hz, high_hz, .. } => {
                                if low_hz >= high_hz {
                                    out.push(ValidationIssue {
                                        target,
                                        severity: Error,
                                        message: format!("Filter #{} has invalid band-pass {low_hz:.2}–{high_hz:.2} Hz.", fi + 1),
                                    });
                                }
                                high_hz
                            }
                            FilterKind::Notch { freq_hz, .. } => freq_hz,
                        };
                        if let Some(s) = cur_sfreq {
                            if hi >= s * 0.5 {
                                out.push(ValidationIssue {
                                    target,
                                    severity: Warn,
                                    message: format!(
                                        "Filter #{} ({hi:.1} Hz) meets or exceeds current Nyquist ({:.1} Hz at {s:.0} Hz).",
                                        fi + 1, s * 0.5
                                    ),
                                });
                            }
                        }
                        prior_filter_highs.push((idx, fi + 1, hi));
                    }
                }
                StepKind::Resample(r) => {
                    let target_hz = r.target_hz as f64;
                    if let Some(prev_fs) = cur_sfreq {
                        if target_hz > prev_fs + 0.5 {
                            out.push(ValidationIssue {
                                target,
                                severity: Info,
                                message: format!(
                                    "Resampling {prev_fs:.0} → {target_hz:.0} Hz upsamples (adds no high-frequency detail)."
                                ),
                            });
                        }
                    }
                    let pnyq = target_hz * 0.5;
                    for &(_fstep, fnum, hi) in &prior_filter_highs {
                        if hi > pnyq {
                            out.push(ValidationIssue {
                                target,
                                severity: Warn,
                                message: format!(
                                    "Filter #{fnum} upper edge ({hi:.1} Hz) exceeds post-resample Nyquist ({pnyq:.1} Hz)."
                                ),
                            });
                        }
                    }
                    cur_sfreq = Some(target_hz);
                }
                StepKind::Normalize(n) => {
                    if n.mode.is_on() {
                        normalized = true;
                        let clamp_txt = match n.clamp {
                            Some(c) => format!("clamped to ±{}", fmt_num(c as f64)),
                            None    => "unclamped".to_string(),
                        };
                        out.push(ValidationIssue {
                            target,
                            severity: Info,
                            message: format!(
                                "Normalization converts {} channels to dimensionless units ({clamp_txt}).",
                                n.scope.label(),
                            ),
                        });
                    }
                }
                StepKind::Trim(t) => {
                    if t.is_on() {
                        trimmed_or_excised = true;
                        if let TrimMode::Edge { start_s, end_s } = t {
                            if let Some(dur) = ctx.duration_s {
                                if start_s + end_s >= dur {
                                    out.push(ValidationIssue {
                                        target,
                                        severity: Error,
                                        message: format!(
                                            "Edge trim ({start_s:.1} s + {end_s:.1} s) removes the entire {dur:.1} s recording."
                                        ),
                                    });
                                }
                            }
                        }
                    }
                }
                StepKind::BadSegments(bs) => {
                    if bs.action == BadSegmentAction::Excise {
                        trimmed_or_excised = true;
                    }
                }
            }
        }

        // Cross-step ZapLine + IIR Notch overlap check.
        for (z_idx, z_hz) in enabled_zapline_hzs {
            let overlap = self.steps.iter().any(|s| {
                s.enabled && match &s.kind {
                    StepKind::Filters(fs) => fs.filters.iter().any(|f| {
                        f.enabled && matches!(f.kind, FilterKind::Notch { freq_hz, .. } if (freq_hz - z_hz).abs() <= 2.0)
                    }),
                    _ => false,
                }
            });
            if overlap {
                out.push(ValidationIssue {
                    target: SelectedItem::Step(z_idx),
                    severity: Warn,
                    message: format!(
                        "Both ZapLine-plus ({z_hz:.0} Hz) and an IIR Notch filter are enabled — disable the overlapping notch to avoid carving a spectral hole."
                    ),
                });
            }
        }

        out
    }

    /// Generate a clean, publication-ready Methods paragraph describing this exact
    /// ordered pipeline with canonical literature citations.
    pub fn methods_text(&self) -> String {
        let ver = if self.phasic_version.is_empty() { env!("CARGO_PKG_VERSION") } else { &self.phasic_version };
        if self.active_step_count() == 0 {
            return format!(
                "EEG recordings were exported without additional signal processing using Phasic v{ver}."
            );
        }
        let mut sents: Vec<String> = Vec::new();
        sents.push(format!(
            "Signal preprocessing was performed in Phasic v{ver} using the “{}” reproducible pipeline in the following order.",
            self.name.trim(),
        ));
        for step in self.steps.iter().filter(|s| s.enabled) {
            match &step.kind {
                StepKind::ChannelSetup(cs) if cs.is_active() => {
                    let mut ops = Vec::new();
                    if !cs.retype.is_empty() {
                        ops.push(format!("{} modality retype rule(s)", cs.retype.len()));
                    }
                    if !cs.derive_bipolar.is_empty() {
                        let names: Vec<&str> = cs.derive_bipolar.iter().map(|v| v.name.as_str()).collect();
                        ops.push(format!("virtual bipolar derivation(s) ({})", names.join(", ")));
                    }
                    if !cs.rename.is_empty() {
                        ops.push(format!("{} rename rule(s)", cs.rename.len()));
                    }
                    if !cs.drop.is_empty() {
                        ops.push(format!("dropping {}", cs.drop.join(", ")));
                    }
                    if !cs.scale.is_empty() {
                        ops.push(format!("{} polarity/gain scale rule(s)", cs.scale.len()));
                    }
                    sents.push(format!("Channel preparation applied {}.", ops.join("; ")));
                }
                StepKind::DetectBadChannels(d) => {
                    let src = match d.source {
                        BadChannelSource::AutoAndBids =>
                            "combining automated PREP-style criteria (Bigdely-Shamlo et al., 2015) with BIDS _channels.tsv status flags",
                        BadChannelSource::AutoOnly =>
                            "using automated PREP-style criteria (Bigdely-Shamlo et al., 2015)",
                        BadChannelSource::BidsOnly =>
                            "from BIDS _channels.tsv status = bad annotations",
                    };
                    sents.push(format!(
                        "Bad scalp-EEG channels were identified {src} (safety cap {:.0}% of EEG channels) and excluded from subsequent spatial noise-model estimation.",
                        d.max_bad_frac * 100.0,
                    ));
                }
                StepKind::InterpolateBadChannels => {
                    sents.push(
                        "Flagged bad scalp-EEG channels were reconstructed via Perrin spherical-spline interpolation (Perrin et al., 1989; 50 Legendre terms).".into()
                    );
                }
                StepKind::DropBadChannels => {
                    sents.push("Flagged bad scalp-EEG channels were dropped from the recording.".into());
                }
                StepKind::ZapLine(z) => {
                    let hz = match z.line_mode {
                        LineFreqMode::AutoFromBids { fallback_hz } =>
                            format!("the recording's BIDS PowerLineFrequency (fallback {fallback_hz:.0} Hz)"),
                        LineFreqMode::Fixed(f) => format!("{f:.0} Hz"),
                    };
                    let mode = if z.adaptive {
                        "adaptive 30 s chunked ZapLine-plus (Klug & Kloosterman, 2022)"
                    } else {
                        "single-chunk ZapLine (de Cheveigné, 2020)"
                    };
                    let comp = match z.n_remove {
                        Some(k) => format!("{k} fixed DSS component(s)"),
                        None    => "automatic outlier + spectral-verified DSS component selection".to_string(),
                    };
                    sents.push(format!(
                        "Power-line interference at {hz} and harmonics was attenuated on good scalp-EEG channels using {mode} with {comp}."
                    ));
                }
                StepKind::Asr(a) => {
                    let (alg, cite) = match a.metric {
                        crate::asr::AsrMetric::Euclidean  =>
                            ("Artifact Subspace Reconstruction (ASR)", "Mullen et al., 2015; Chang et al., 2020"),
                        crate::asr::AsrMetric::Riemannian =>
                            ("Riemannian Artifact Subspace Reconstruction (rASR)", "Blum et al., 2019"),
                    };
                    let cal = match a.calib_start_s {
                        None => "automatic clean-window calibration (EEGLAB clean_windows)".to_string(),
                        Some(t0) => format!("a manual {:.0} s reference window starting at {t0:.0} s", a.calib_len_s),
                    };
                    sents.push(format!(
                        "Non-stationary burst artifacts were cleaned with {alg} ({cite}) at a burst-rejection cutoff of {:.1} SD using {cal}.",
                        a.cutoff,
                    ));
                }
                StepKind::Montage(m) => {
                    let desc = match m {
                        RecipeMontage::Average =>
                            "re-referenced to the scalp-EEG common average reference (CAR)".to_string(),
                        RecipeMontage::Reference { channels, drop_refs, fallback_car } => {
                            let mut s = format!("re-referenced to the mean of {}", channels.join(" and "));
                            if *fallback_car { s.push_str(" (with CAR fallback if absent)"); }
                            if *drop_refs { s.push_str(" and reference channels dropped"); }
                            s
                        }
                        RecipeMontage::BipolarPreset { preset } =>
                            format!("transformed to the {} bipolar montage", preset.label()),
                        RecipeMontage::Bipolar { pairs } =>
                            format!("transformed to a custom {}-pair bipolar montage", pairs.len()),
                        RecipeMontage::Csd { lambda, stiffness, n_legendre, head_radius } =>
                            format!(
                                "transformed to Current Source Density (Surface Laplacian; Perrin et al., 1989; λ² = {lambda:.1e}, m = {stiffness}, {n_legendre} Legendre terms, head radius {:.1} cm)",
                                head_radius * 100.0,
                            ),
                        RecipeMontage::LegacyIndices { .. } =>
                            "re-referenced using an index-based montage".to_string(),
                    };
                    sents.push(format!("Scalp-EEG channels were {desc}."));
                }
                StepKind::AutoIca(ica) => {
                    let (alg, cite) = match ica.method {
                        IcaMethod::FastIca    => ("symmetric logcosh FastICA", "Hyvärinen & Oja, 2000"),
                        IcaMethod::ExtInfomax => ("Extended Infomax ICA", "Lee et al., 1999"),
                    };
                    let cap = match ica.n_components {
                        Some(k) => format!("{k} PCA-reduced components"),
                        None    => "full numerical-rank PCA whitening".to_string(),
                    };
                    sents.push(format!(
                        "Independent components were decomposed with {alg} ({cite}; {cap}; internal 1.0 Hz zero-phase high-pass fit copy per Winkler et al., 2015) and components classified as {} (Mognon et al., 2011; MNE biophysical criteria; safety cap {:.0}%) were automatically projected out.",
                        ica.reject.summary(),
                        ica.max_reject_frac * 100.0,
                    ));
                }
                StepKind::Detrend(d) if d.mode.is_on() => {
                    sents.push(format!(
                        "Per-channel {} detrending was applied to {} channels.",
                        d.mode.label().to_ascii_lowercase(),
                        d.scope.label(),
                    ));
                }
                StepKind::Filters(fs) => {
                    let active_flts: Vec<String> = fs.filters.iter().filter(|f| f.enabled).map(|f| {
                        let desc = match f.kind {
                            FilterKind::HighPass { cutoff_hz, order } =>
                                format!("{} Hz order-{order} Butterworth high-pass", fmt_num(cutoff_hz)),
                            FilterKind::LowPass { cutoff_hz, order } =>
                                format!("{} Hz order-{order} Butterworth low-pass", fmt_num(cutoff_hz)),
                            FilterKind::BandPass { low_hz, high_hz, order } =>
                                format!("{}–{} Hz order-{order} Butterworth band-pass", fmt_num(low_hz), fmt_num(high_hz)),
                            FilterKind::Notch { freq_hz, q } =>
                                format!("{} Hz (Q = {}) notch", fmt_num(freq_hz), fmt_num(q)),
                        };
                        match f.scope {
                            Some(sc) => format!("[{}] {desc}", sc.label()),
                            None     => desc,
                        }
                    }).collect();
                    if !active_flts.is_empty() {
                        let has_per = fs.filters.iter().any(|f| f.enabled && f.scope.is_some());
                        if has_per {
                            sents.push(format!(
                                "Zero-phase forward-backward IIR filtering was applied per modality ({}; default scope: {}).",
                                active_flts.join("; "),
                                fs.default_scope.label(),
                            ));
                        } else {
                            sents.push(format!(
                                "Zero-phase forward-backward IIR filtering ({}) was applied to {} channels.",
                                active_flts.join("; "),
                                fs.default_scope.label(),
                            ));
                        }
                    }
                }
                StepKind::Resample(r) => {
                    sents.push(format!(
                        "Signals were resampled to {} Hz using polyphase FIR anti-aliasing.",
                        fmt_num(r.target_hz as f64),
                    ));
                }
                StepKind::BadSegments(bs) => {
                    let mut crit = Vec::new();
                    if let Some(mx) = bs.ptp_max_uv { crit.push(format!("peak-to-peak > {} µV", fmt_num(mx))); }
                    if let Some(mn) = bs.flat_min_uv { crit.push(format!("flat < {} µV", fmt_num(mn))); }
                    let act = match bs.action {
                        BadSegmentAction::AnnotateOnly => "annotated in _events.tsv",
                        BadSegmentAction::Excise       => "annotated and excised from exported recordings",
                    };
                    sents.push(format!(
                        "Artifact segments ({} over {} s windows, ±{} s pad) were automatically {act}.",
                        crit.join(" or "),
                        fmt_num(bs.window_s),
                        fmt_num(bs.pad_s),
                    ));
                }
                StepKind::Normalize(n) if n.mode.is_on() => {
                    let norm = match n.mode {
                        crate::io::Normalize::Robust => "per-channel robust median/IQR scaling",
                        crate::io::Normalize::ZScore => "per-channel z-score standardization",
                        crate::io::Normalize::Off    => "",
                    };
                    let clamp_s = match n.clamp {
                        Some(c) => format!(" (clamped to ±{})", fmt_num(c as f64)),
                        None    => " (unclamped)".to_string(),
                    };
                    sents.push(format!(
                        "{} channels were standardized via {norm}{clamp_s}.",
                        n.scope.label(),
                    ));
                }
                StepKind::Trim(t) => match t {
                    TrimMode::Off => {}
                    TrimMode::Edge { start_s, end_s } if *start_s > 0.0 || *end_s > 0.0 => {
                        sents.push(format!(
                            "Recording edges ({} s start, {} s end) were trimmed.",
                            fmt_num(*start_s), fmt_num(*end_s),
                        ));
                    }
                    TrimMode::EventWindow { start_marker, end_marker, pad_before_s, pad_after_s } => {
                        let s_lbl = if start_marker.trim().is_empty() { "first event" } else { start_marker.trim() };
                        let e_lbl = if end_marker.trim().is_empty() { "last event" } else { end_marker.trim() };
                        sents.push(format!(
                            "Recordings were cropped to the event window [{s_lbl} − {} s, {e_lbl} + {} s].",
                            fmt_num(*pad_before_s), fmt_num(*pad_after_s),
                        ));
                    }
                    _ => {}
                },
                _ => {}
            }
        }
        sents.join(" ")
    }

    /// 8 literature-grounded built-in starter recipes `(title, subtitle, recipe)`.
    pub fn presets(mains_hz: f64) -> Vec<(&'static str, &'static str, Recipe)> {
        let mains = if mains_hz > 10.0 { mains_hz } else { 50.0 };
        let bp = |low_hz, high_hz| FilterSpec::new(FilterKind::BandPass { low_hz, high_hz, order: 4 });
        let bp_sc = |low_hz, high_hz, sc| FilterSpec::with_scope(FilterKind::BandPass { low_hz, high_hz, order: 4 }, sc);
        let notch = FilterSpec::new(FilterKind::Notch { freq_hz: mains, q: 30.0 });
        let st = RecipeStep::new;

        let std_eeg = Recipe {
            name: "Standard EEG".into(),
            description: "General-purpose scalp EEG viewing & spectral analysis".into(),
            steps: vec![
                st(StepKind::Montage(RecipeMontage::Average)),
                st(StepKind::Filters(FilterStep {
                    filters: vec![bp(0.5, 40.0), notch],
                    default_scope: FilterScope::Eeg,
                    notch_auto_mains: true,
                })),
            ],
            ..Recipe::default()
        };

        let resting_clean = Recipe {
            name: "Resting-State Clean".into(),
            description: "Detect bad ch → ZapLine-plus → ASR 20σ → Interp → CAR → 1–40 Hz".into(),
            steps: vec![
                st(StepKind::DetectBadChannels(DetectBadStep::default())),
                st(StepKind::ZapLine(ZapLineStep {
                    enabled: true,
                    line_mode: LineFreqMode::AutoFromBids { fallback_hz: mains },
                    adaptive: true,
                    n_remove: None,
                })),
                st(StepKind::Asr(AsrSpec { enabled: true, cutoff: 20.0, ..AsrSpec::default() })),
                st(StepKind::InterpolateBadChannels),
                st(StepKind::Montage(RecipeMontage::Average)),
                st(StepKind::Filters(FilterStep {
                    filters: vec![bp(1.0, 40.0)],
                    default_scope: FilterScope::Eeg,
                    notch_auto_mains: false,
                })),
            ],
            ..Recipe::default()
        };

        let resting_ica_csd = Recipe {
            name: "Resting-State ICA → CSD".into(),
            description: "Multi-pass: Detect bad → ZapLine → ASR → CAR → Auto-ICA → Interp (post-ICA) → CSD → 1–40 Hz".into(),
            steps: vec![
                st(StepKind::DetectBadChannels(DetectBadStep::default())),
                st(StepKind::ZapLine(ZapLineStep {
                    enabled: true,
                    line_mode: LineFreqMode::AutoFromBids { fallback_hz: mains },
                    adaptive: true,
                    n_remove: None,
                })),
                st(StepKind::Asr(AsrSpec { enabled: true, cutoff: 20.0, ..AsrSpec::default() })),
                st(StepKind::Montage(RecipeMontage::Average)),
                st(StepKind::AutoIca(IcaRecipeStep::default())),
                st(StepKind::InterpolateBadChannels),
                st(StepKind::Montage(RecipeMontage::csd_default())),
                st(StepKind::Filters(FilterStep {
                    filters: vec![bp(1.0, 40.0)],
                    default_scope: FilterScope::Eeg,
                    notch_auto_mains: false,
                })),
            ],
            ..Recipe::default()
        };

        let cog_erp = Recipe {
            name: "Cognitive ERP (Luck 2014)".into(),
            description: "0.1–30 Hz zero-phase BP preserving slow P300/LPC/CNV + linked mastoids (CAR fallback)".into(),
            steps: vec![
                st(StepKind::DetectBadChannels(DetectBadStep::default())),
                st(StepKind::InterpolateBadChannels),
                st(StepKind::Montage(RecipeMontage::Reference {
                    channels: vec!["M1".into(), "M2".into()],
                    drop_refs: false,
                    fallback_car: true,
                })),
                st(StepKind::Filters(FilterStep {
                    filters: vec![bp(0.1, 30.0)],
                    default_scope: FilterScope::Eeg,
                    notch_auto_mains: false,
                })),
            ],
            ..Recipe::default()
        };

        let motor_imagery = Recipe {
            name: "Motor Imagery (BCI)".into(),
            description: "CAR + 8–30 Hz sensorimotor μ/β band-pass (no redundant notch)".into(),
            steps: vec![
                st(StepKind::Montage(RecipeMontage::Average)),
                st(StepKind::Filters(FilterStep {
                    filters: vec![bp(8.0, 30.0)],
                    default_scope: FilterScope::Eeg,
                    notch_auto_mains: false,
                })),
            ],
            ..Recipe::default()
        };

        let clinical_review = Recipe {
            name: "Clinical 10-20 Review".into(),
            description: "ACNS 10-20 longitudinal double-banana bipolar + 0.5–70 Hz + mains notch".into(),
            steps: vec![
                st(StepKind::Montage(RecipeMontage::BipolarPreset { preset: BipolarPreset::DoubleBanana })),
                st(StepKind::Filters(FilterStep {
                    filters: vec![bp(0.5, 70.0), notch],
                    default_scope: FilterScope::Eeg,
                    notch_auto_mains: true,
                })),
            ],
            ..Recipe::default()
        };

        let clinical_psg = Recipe {
            name: "Clinical PSG — AASM".into(),
            description: "Multimodal sleep staging: EEG/EOG 0.3–35 Hz, EMG 10–70 Hz, ECG 0.5–40 Hz, Resp 0.1–15 Hz".into(),
            steps: vec![
                st(StepKind::DetectBadChannels(DetectBadStep::default())),
                st(StepKind::Filters(FilterStep {
                    filters: vec![
                        bp_sc(0.3, 35.0, FilterScope::Eeg),
                        bp_sc(0.3, 35.0, FilterScope::Eog),
                        bp_sc(10.0, 70.0, FilterScope::Emg),
                        bp_sc(0.5, 40.0, FilterScope::Ecg),
                        bp_sc(0.1, 15.0, FilterScope::Resp),
                        FilterSpec::with_scope(FilterKind::Notch { freq_hz: mains, q: 30.0 }, FilterScope::Exg),
                    ],
                    default_scope: FilterScope::All,
                    notch_auto_mains: true,
                })),
            ],
            output: OutputStep {
                channel_policy: ChannelPolicy::All,
                ..OutputStep::default()
            },
            ..Recipe::default()
        };

        let ml_prep = Recipe {
            name: "ML / Foundation Model Prep".into(),
            description: "ZapLine + ASR + Interp + CAR + 0.5–45 Hz + 256 Hz + Robust norm".into(),
            steps: vec![
                st(StepKind::DetectBadChannels(DetectBadStep::default())),
                st(StepKind::ZapLine(ZapLineStep {
                    enabled: true,
                    line_mode: LineFreqMode::AutoFromBids { fallback_hz: mains },
                    adaptive: true,
                    n_remove: None,
                })),
                st(StepKind::Asr(AsrSpec { enabled: true, cutoff: 20.0, ..AsrSpec::default() })),
                st(StepKind::InterpolateBadChannels),
                st(StepKind::Montage(RecipeMontage::Average)),
                st(StepKind::Filters(FilterStep {
                    filters: vec![bp(0.5, 45.0)],
                    default_scope: FilterScope::Eeg,
                    notch_auto_mains: false,
                })),
                st(StepKind::Resample(ResampleStep { target_hz: 256.0 })),
                st(StepKind::Normalize(NormalizeStep::default())),
            ],
            ..Recipe::default()
        };

        vec![
            (
                "Standard EEG (0.5–40 Hz + CAR)",
                "CAR, 0.5–40 Hz band-pass (ord 4), adaptive mains notch",
                std_eeg,
            ),
            (
                "Resting-State Clean (ZapLine + ASR + CAR)",
                "Detect bad-ch, ZapLine-plus, ASR 20 σ, Interp, CAR, 1–40 Hz",
                resting_clean,
            ),
            (
                "Resting-State ICA → CSD (Multi-pass)",
                "ZapLine, ASR, CAR, Auto-ICA, post-ICA Interp, Surface Laplacian (CSD), 1–40 Hz",
                resting_ica_csd,
            ),
            (
                "Cognitive ERP — Luck 2014 (0.1–30 Hz + M1/M2)",
                "Detect bad-ch, Interp, linked mastoids (CAR fallback), 0.1–30 Hz",
                cog_erp,
            ),
            (
                "Motor Imagery BCI (CAR + 8–30 Hz)",
                "CAR, 8–30 Hz sensorimotor band-pass (ord 4)",
                motor_imagery,
            ),
            (
                "Clinical 10-20 (Double-Banana + 0.5–70 Hz)",
                "ACNS longitudinal bipolar, 0.5–70 Hz band-pass, adaptive mains notch",
                clinical_review,
            ),
            (
                "Clinical PSG — AASM (Multimodal)",
                "Per-modality filters: EEG/EOG 0.3–35, EMG 10–70, ECG 0.5–40, Resp 0.1–15 Hz",
                clinical_psg,
            ),
            (
                "ML / Foundation Model Prep (256 Hz + Robust)",
                "ZapLine, ASR, Interp, CAR, 0.5–45 Hz, 256 Hz polyphase, EEG Robust norm",
                ml_prep,
            ),
        ]
    }
}

/// Format a floating-point parameter cleanly (rounds to 4 decimals, strips trailing zeros).
pub(crate) fn fmt_num(x: f64) -> String {
    if !x.is_finite() {
        return format!("{x}");
    }
    let rounded = (x * 10_000.0).round() / 10_000.0;
    let s = format!("{rounded:.4}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s == "-0" { "0".to_string() } else { s.to_string() }
}

/// Turn a free-form recipe name into a safe `.json` filename slug.
pub(crate) fn slugify_filename(name: &str) -> String {
    let mut out = String::new();
    let mut prev_sep = true;
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_sep = false;
        } else if !prev_sep {
            out.push('_');
            prev_sep = true;
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        "recipe.json".to_string()
    } else {
        format!("{trimmed}.json")
    }
}

/// Synthesize a portable `Recipe v4` reproducing the ephemeral inference preparation
/// `(doc edits + DatasetProfile + TensorPlan)` so users can inspect before/after waveforms
/// in the Recipe Workbench or bake to a tab without double-processing on re-run.
#[cfg(feature = "onnx")]
pub(crate) fn synthesize_infer_recipe(
    edits:     &Edits,
    src_names: &[String],
    eff_names: &[String],
    profile:   Option<&crate::profile::DatasetProfile>,
    manifest:  &crate::infer::ModelManifest,
    plan:      &crate::infer::tensorize::TensorPlan,
) -> Recipe {
    let mut recipe = Recipe::from_edits_named(edits, src_names);
    recipe.name = format!("Infer prep — {}", manifest.name);

    // 1. Merge active `DatasetProfile` channel setup + any declared-unit auto-scaling.
    let mut extra_cs = profile.map(|p| p.channels.clone()).unwrap_or_default();
    for &(idx, factor) in plan.unit_scales() {
        if let Some(nm) = eff_names.get(idx) {
            extra_cs.scale.push(ScaleRule { pattern: nm.clone(), factor });
        }
    }
    if extra_cs.is_active() {
        if let Some(StepKind::ChannelSetup(existing)) = recipe.steps.first_mut().map(|s| &mut s.kind) {
            existing.retype.extend(extra_cs.retype);
            existing.scale.extend(extra_cs.scale);
            existing.derive_bipolar.extend(extra_cs.derive_bipolar);
            existing.rename.extend(extra_cs.rename);
            existing.drop.extend(extra_cs.drop);
        } else {
            recipe.steps.insert(0, RecipeStep::new(StepKind::ChannelSetup(extra_cs)));
        }
    }

    // 2. Auto-derived montage (CAR or bipolar pairs) if the document had no montage yet.
    if edits.montage.is_none() {
        let has_car = plan.adaptations.iter().any(|a| matches!(
            a, crate::infer::Adaptation::ReReferenced { to: crate::infer::ModelReference::Average, .. }
        ));
        if has_car {
            recipe.steps.push(RecipeStep::new(StepKind::Montage(RecipeMontage::Average)));
        } else if !plan.derived_bipolar_pairs().is_empty() {
            let pairs: Vec<(String, String)> = plan.derived_bipolar_pairs().iter()
                .filter_map(|&(a, b)| Some((eff_names.get(a)?.clone(), eff_names.get(b)?.clone())))
                .collect();
            if !pairs.is_empty() {
                recipe.steps.push(RecipeStep::new(StepKind::Montage(RecipeMontage::Bipolar { pairs })));
            }
        }
    }

    // 3. Scheduled ephemeral `prep` filters (bandpass / notch).
    if !plan.scheduled_filters().is_empty() {
        recipe.steps.push(RecipeStep::new(StepKind::Filters(FilterStep {
            filters:          plan.scheduled_filters().to_vec(),
            default_scope:    plan.filter_scope(),
            notch_auto_mains: false,
        })));
    }

    // 4. Resample (when recording rate differs from model rate).
    if let Some(hz) = plan.resample_target_hz() {
        recipe.steps.push(RecipeStep::new(StepKind::Resample(ResampleStep { target_hz: hz })));
    }

    // 5. Whole-channel normalization.
    if plan.applies_normalize() {
        recipe.steps.push(RecipeStep::new(StepKind::Normalize(NormalizeStep {
            mode:  manifest.input.normalize,
            scope: FilterScope::All,
            clamp: manifest.input.clamp,
        })));
    }

    if let Some(wn) = plan.window_norm() {
        recipe.description = format!(
            "Synthesized from {} contract. Note: per-window normalization ({wn:?}) runs inside the tensorizer after windowing.",
            manifest.name,
        );
    } else {
        recipe.description = format!("Synthesized from {} contract.", manifest.name);
    }
    recipe
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hp(cutoff_hz: f64) -> FilterKind { FilterKind::HighPass { cutoff_hz, order: 4 } }
    fn lp(cutoff_hz: f64) -> FilterKind { FilterKind::LowPass  { cutoff_hz, order: 4 } }

    #[test]
    fn default_recipe_is_a_no_op() {
        let r = Recipe::default();
        assert!(!r.wants_auto_badchan());
        assert_eq!(r.active_step_count(), 0);
        assert!(r.is_live_compatible());
        let mut e = Edits::default();
        e.add_annotation(1.0, "keep me".into());
        r.apply_to(&mut e);
        assert!(e.filters.is_empty());
        assert!(e.montage.is_none());
        assert!(e.asr.is_none());
        assert!(e.preprocess == Preprocess::default());
        assert!(e.interp.is_none());
        assert_eq!(e.annotations.len(), 1);
    }

    #[test]
    fn from_edits_named_captures_portable_electrode_names() {
        let names: Vec<String> = ["Fp1", "Cz", "M1", "M2"].iter().map(|s| s.to_string()).collect();
        let mut e = Edits::default();
        e.add_filter(hp(1.0));
        e.montage = Some(MontageSpec::Reference { refs: vec![2, 3] });
        e.set_bad_channels(vec![0]);

        let r = Recipe::from_edits_named(&e, &names);
        assert!(r.steps.iter().any(|s| matches!(
            &s.kind,
            StepKind::Montage(RecipeMontage::Reference { channels, drop_refs: false, fallback_car: false })
            if channels == &vec!["M1".to_string(), "M2".to_string()]
        )));
        assert!(r.wants_auto_badchan());
        assert!(r.is_live_compatible());

        // Replay onto a DIFFERENT channel order where M1/M2 moved to indices [0, 3].
        let other: Vec<String> = ["EEG M1-REF", "Fp1", "Cz", "M2"].iter().map(|s| s.to_string()).collect();
        let mut target = Edits::default();
        let warns = r.apply_to_named(&mut target, &other, Some(60.0), 50.0);
        assert!(warns.is_empty(), "expected no warnings, got {warns:?}");
        assert!(target.montage == Some(MontageSpec::Reference { refs: vec![0, 3] }));
    }

    #[test]
    fn legacy_v1_v2_v3_json_migrates_cleanly_and_future_version_rejected() {
        let v1 = r#"{
            "version": 1,
            "name": "legacy pipe",
            "bad_channels": { "enabled": true },
            "montage": { "Reference": { "refs": [0, 1] } },
            "filters": [{ "kind": { "HighPass": { "cutoff_hz": 1.0, "order": 4 } }, "enabled": true }],
            "asr": { "enabled": true, "cutoff": 15.0, "calib_len_s": 30.0, "calib_start_s": null, "metric": "Euclidean" },
            "zapline": { "enabled": true, "line_hz": 60.0, "adaptive": true, "n_remove": 2 },
            "preprocess": { "resample_hz": 256.0, "normalize": "Off" }
        }"#;
        let (r, migrated) = Recipe::from_json_str(v1).expect("v1 must migrate");
        assert!(migrated);
        assert_eq!(r.version, RECIPE_VERSION);
        assert!(r.steps.iter().any(|s| matches!(s.kind, StepKind::DetectBadChannels(_))));
        assert!(r.steps.iter().any(|s| matches!(s.kind, StepKind::InterpolateBadChannels)));
        assert!(r.steps.iter().any(|s| matches!(
            s.kind,
            StepKind::ZapLine(z) if z.line_mode == LineFreqMode::Fixed(60.0) && z.n_remove == Some(2)
        )));
        assert!(r.steps.iter().any(|s| matches!(&s.kind, StepKind::Montage(m) if m.is_legacy())));

        // v3 with early_resample: true must place Resample BEFORE DetectBadChannels.
        let v3 = r#"{
            "version": 3,
            "name": "v3 early",
            "bad_channels": { "enabled": true, "action": "Drop" },
            "preprocess": { "resample_hz": 256.0, "early_resample": true, "normalize": "Off" }
        }"#;
        let (r3, mig3) = Recipe::from_json_str(v3).expect("v3 must migrate");
        assert!(mig3);
        assert!(matches!(r3.steps[0].kind, StepKind::Resample(ResampleStep { target_hz }) if (target_hz - 256.0).abs() < 1e-3));
        assert!(matches!(r3.steps[1].kind, StepKind::DetectBadChannels(_)));
        assert!(matches!(r3.steps[2].kind, StepKind::DropBadChannels));

        let future = r#"{ "version": 99, "name": "future" }"#;
        assert!(Recipe::from_json_str(future).is_err(), "future version must be rejected");

        let bad_bp = r#"{
            "version": 2, "name": "bad",
            "filters": [{ "kind": { "BandPass": { "low_hz": 30.0, "high_hz": 10.0, "order": 4 } }, "enabled": true }]
        }"#;
        assert!(Recipe::from_json_str(bad_bp).is_err(), "inverted band-pass must be rejected");
    }

    #[test]
    fn notch_auto_mains_adapts_fundamental_and_harmonics() {
        let mut fs = FilterStep { notch_auto_mains: true, ..FilterStep::default() };
        fs.add_filter(FilterKind::Notch { freq_hz: 50.0, q: 30.0 });
        fs.add_filter(FilterKind::Notch { freq_hz: 100.0, q: 30.0 });
        fs.add_filter(FilterKind::HighPass { cutoff_hz: 1.0, order: 4 });

        let resolved = fs.resolve_filters(Some(60.0));
        assert!(matches!(resolved[0].kind, FilterKind::Notch { freq_hz, .. } if (freq_hz - 60.0).abs() < 1e-6));
        assert!(matches!(resolved[1].kind, FilterKind::Notch { freq_hz, .. } if (freq_hz - 120.0).abs() < 1e-6));
        assert!(matches!(resolved[2].kind, FilterKind::HighPass { cutoff_hz, .. } if (cutoff_hz - 1.0).abs() < 1e-6));
    }

    #[test]
    fn validate_flags_order_warnings_overlap_nyquist_and_mixed_powerline() {
        let mut r = Recipe::default();
        r.add_step(StepKind::Normalize(NormalizeStep::default()));
        r.add_step(StepKind::ZapLine(ZapLineStep {
            enabled: true,
            line_mode: LineFreqMode::Fixed(60.0),
            adaptive: true,
            n_remove: None,
        }));
        let mut fs = FilterStep::default();
        fs.add_filter(FilterKind::Notch { freq_hz: 60.0, q: 30.0 });
        fs.add_filter(FilterKind::LowPass { cutoff_hz: 80.0, order: 4 });
        r.add_step(StepKind::Filters(fs));
        r.add_step(StepKind::Resample(ResampleStep { target_hz: 128.0 }));

        let ctx = ValidationContext {
            sfreq: Some(128.0),
            eeg_count: Some(32),
            app_mains_hz: 60.0,
            dataset_powerlines: &[(60, 37), (50, 9)],
            ..Default::default()
        };
        let issues = r.validate(&ctx);
        assert!(issues.iter().any(|i| i.message.contains("runs after Normalize")));
        assert!(issues.iter().any(|i| i.message.contains("Mixed PowerLineFrequency")));
        assert!(issues.iter().any(|i| i.message.contains("Both ZapLine-plus")));
        assert!(issues.iter().any(|i| i.message.contains("exceeds current Nyquist")));
        assert!(issues.iter().any(|i| i.message.contains("post-resample Nyquist")));
    }

    #[test]
    fn sort_canonical_and_live_compatibility_check() {
        let mut r = Recipe::default();
        r.add_step(StepKind::Normalize(NormalizeStep::default()));
        r.add_step(StepKind::Montage(RecipeMontage::Average));
        r.add_step(StepKind::DetectBadChannels(DetectBadStep::default()));
        assert!(!r.is_canonical_order());
        assert!(!r.is_live_compatible());

        r.sort_canonical();
        assert!(r.is_canonical_order());
        assert!(r.is_live_compatible());
        assert!(matches!(r.steps[0].kind, StepKind::DetectBadChannels(_)));
        assert!(matches!(r.steps[1].kind, StepKind::Montage(_)));
        assert!(matches!(r.steps[2].kind, StepKind::Normalize(_)));
    }

    #[test]
    fn methods_text_and_slugify_and_8_presets_round_trip() {
        assert_eq!(slugify_filename("Cognitive ERP (Luck 2014)"), "cognitive_erp_luck_2014.json");
        assert_eq!(slugify_filename("   "), "recipe.json");

        let presets = Recipe::presets(60.0);
        assert_eq!(presets.len(), 8);
        let mut saw_multipass = false;
        for (title, _sub, r) in presets {
            assert!(r.active_step_count() > 0, "preset {title} must enable at least one step");
            if title.contains("Multi-pass") {
                assert!(!r.is_live_compatible(), "Multi-pass ICA->CSD preset must require baking");
                saw_multipass = true;
            }
            let json = serde_json::to_string_pretty(&r).unwrap();
            let (back, migrated) = Recipe::from_json_str(&json).unwrap();
            assert!(!migrated);
            assert!(r == back, "preset {title} must survive v4 JSON round-trip");
            let m = r.methods_text();
            assert!(m.contains("Phasic v"), "methods text must cite Phasic version");
        }
        assert!(saw_multipass);
    }

    #[test]
    fn glob_match_v2_migration_and_fallback_car() {
        assert!(glob_match("EXG*", "exg1"));
        assert!(glob_match("GSR*", "GSR2"));
        assert!(!glob_match("EXG*", "Fp1"));

        let v2 = r#"{ "version": 2, "name": "old v2", "montage": "Average" }"#;
        let (r, migrated) = Recipe::from_json_str(v2).unwrap();
        assert!(migrated);
        assert_eq!(r.version, RECIPE_VERSION);
        assert_eq!(r.steps.len(), 1);
        assert!(matches!(r.steps[0].kind, StepKind::Montage(RecipeMontage::Average)));

        let m = RecipeMontage::Reference {
            channels: vec!["M1".into(), "M2".into()],
            drop_refs: false,
            fallback_car: true,
        };
        let (spec, warns) = m.resolve(&["Fp1".into(), "Cz".into()]);
        assert!(matches!(spec, Some(MontageSpec::Average)));
        assert!(warns.iter().any(|w| w.contains("fell back to CAR")));
    }

    #[test]
    fn reorder_filter_and_move_step() {
        let mut fs = FilterStep::default();
        fs.add_filter(hp(1.0));
        fs.add_filter(lp(40.0));
        fs.add_filter(FilterKind::Notch { freq_hz: 50.0, q: 30.0 });

        fs.reorder_filter(0, 3);
        assert!(matches!(fs.filters[2].kind, FilterKind::HighPass { .. }));
        assert!(matches!(fs.filters[0].kind, FilterKind::LowPass  { .. }));

        let mut r = Recipe::default();
        r.add_step(StepKind::Montage(RecipeMontage::Average));
        r.add_step(StepKind::Resample(ResampleStep { target_hz: 256.0 }));
        r.add_step(StepKind::Normalize(NormalizeStep::default()));
        r.move_step(0, 3);
        assert!(matches!(r.steps[2].kind, StepKind::Montage(_)));
        assert!(matches!(r.steps[0].kind, StepKind::Resample(_)));
    }

    #[cfg(feature = "onnx")]
    #[test]
    fn synthesized_infer_recipe_matches_ephemeral_prep_and_skips_double_processing() {
        use crate::infer::{
            manifest::*, tensorize::SignalProvenance, ChannelRef, ModelManifest, Recording,
        };
        use crate::io::{bake::bake_with_options, bake::BakeOptions, ChannelRefs, ExportChannel, ExportData};
        use crate::signal::ChannelKind;

        // Synthetic 256 Hz EEG recording in mV with 10 Hz alpha + 50 Hz mains.
        struct MemSrc { names: Vec<String>, ch: Vec<Vec<f32>>, sf: f32 }
        impl crate::io::SignalSource for MemSrc {
            fn duration_s(&self) -> f64 { self.ch[0].len() as f64 / self.sf as f64 }
            fn sfreq(&self) -> f32 { self.sf }
            fn channel_names(&self) -> &[String] { &self.names }
            fn format(&self) -> &'static str { "TEST" }
            fn start_time(&self) -> Option<String> { None }
            fn n_samples(&self) -> usize { self.ch[0].len() }
            fn read_raw(&self, i0: usize, i1: usize) -> Vec<Vec<f32>> {
                self.ch.iter().map(|c| c[i0.min(c.len())..i1.min(c.len())].to_vec()).collect()
            }
            fn window_bytes(&self, _: f64, _: f64) -> usize { 0 }
            fn decode_view_fast(&self, _: f64, _: f64, _: usize, _: Option<f64>) -> crate::data::PlotCache {
                unimplemented!()
            }
        }
        impl crate::io::FiniteSource for MemSrc {
            fn file_size(&self) -> u64 { 0 }
            fn export(&self) -> ExportData {
                ExportData {
                    channels: self.names.iter().zip(&self.ch).map(|(n, s)| ExportChannel {
                        name: n.clone(), unit: "mV".into(), kind: ChannelKind::Eeg,
                        samples: s.clone(), bdf: None,
                    }).collect(),
                    sfreq: self.sf, samples_per_record: 0, record_duration_s: 0.0,
                    start: None, n_samples: self.ch[0].len(),
                }
            }
        }

        let sf = 256.0_f32;
        let n = 512usize; // 2 s
        let s0: Vec<f32> = (0..n).map(|i| {
            let t = i as f32 / sf;
            0.03 * (2.0 * std::f32::consts::PI * 10.0 * t).sin()
                + 0.02 * (2.0 * std::f32::consts::PI * 50.0 * t).sin()
        }).collect();
        let src = MemSrc { names: vec!["Fp1".into()], ch: vec![s0.clone()], sf };

        let manifest = ModelManifest {
            version: MANIFEST_VERSION,
            name:    "prep-parity".into(),
            input:   InputSpec {
                sfreq_hz: 128.0, window_s: 1.0, hop_s: 1.0, pad_last: false,
                normalize: crate::dsp::Normalize::ZScore, clamp: Some(16.0),
                prep: Some(PrepSpec {
                    bandpass_hz:  Some((Some(1.0), Some(40.0))),
                    filter_order: Some(4),
                    notch:        Some(NotchSpec::Fixed(vec![50.0])),
                    notch_q:      Some(30.0),
                    unit:         Some("uV".into()),
                    filter_scope: FilterScope::Eeg,
                    window_norm:  None,
                }),
                ..InputSpec::default()
            },
            groups: vec![GroupSpec {
                name: "eeg".into(), count: Some(1),
                select: ChannelSelect::Names { names: vec!["Fp1".into()] },
                on_missing: OnMissing::Error, input_name: String::new(), optional: false,
            }],
            ..ModelManifest::default()
        };

        // Path A: ephemeral prep directly via `TensorPlan::run`.
        let raw_refs = [ChannelRef {
            name: "Fp1", kind: ChannelKind::Eeg, unit: "mV",
            unit_declared: true, pos: None, samples: &s0,
        }];
        let raw_rec = Recording::new(&raw_refs, sf, SignalProvenance::default());
        let plan_a = manifest.compile(&raw_rec).expect("ephemeral compiles");
        let out_a = plan_a.run(&raw_rec);

        // Path B: synthesize Recipe v4, bake through `io::bake`, then compile with provenance.
        let names = vec!["Fp1".to_string()];
        let recipe = synthesize_infer_recipe(&Edits::default(), &names, &names, None, &manifest, &plan_a);
        let scales: Vec<f64> = vec![1000.0];
        let baked = bake_with_options(&src, &BakeOptions {
            filters:         plan_a.scheduled_filters(),
            filter_scope:    plan_a.filter_scope(),
            resample_hz:     plan_a.resample_target_hz(),
            normalize:       manifest.input.normalize,
            normalize_scope: FilterScope::All,
            normalize_clamp: manifest.input.clamp,
            channel_scales:  Some(&scales),
            ..BakeOptions::default()
        }).expect("bake succeeds");
        assert!(recipe.steps.iter().any(|s| matches!(s.kind, StepKind::ChannelSetup(_))));
        assert!(recipe.steps.iter().any(|s| matches!(s.kind, StepKind::Filters(_))));
        assert!(recipe.steps.iter().any(|s| matches!(s.kind, StepKind::Resample(_))));
        assert!(recipe.steps.iter().any(|s| matches!(s.kind, StepKind::Normalize(_))));

        let mut baked_prov = SignalProvenance::default();
        baked_prov.merge_filter_specs(plan_a.scheduled_filters());
        baked_prov.resampled = true;
        baked_prov.resample_method = Some(crate::dsp::ResampleMethod::default());
        baked_prov.normalize = manifest.input.normalize;
        baked_prov.normalize_scope = FilterScope::All;
        baked_prov.normalize_clamp = manifest.input.clamp;

        let mut baked_u = baked;
        baked_u.channels[0].unit = "uV".into();
        let baked_refs = baked_u.channel_refs();
        let baked_rec = Recording::new(&baked_refs, baked_u.sfreq, baked_prov);
        let plan_b = manifest.compile(&baked_rec).expect("baked compiles without conflict");
        assert!(plan_b.scheduled_filters().is_empty(), "baked provenance skips double-filtering");
        assert!(plan_b.resample_target_hz().is_none(), "baked provenance skips double-resampling");
        assert!(!plan_b.applies_normalize(), "baked provenance skips double-normalizing");

        let out_b = plan_b.run(&baked_rec);
        let va = out_a.tensor.data.as_f32().unwrap();
        let vb = out_b.tensor.data.as_f32().unwrap();
        assert_eq!(va.len(), vb.len());
        let max_err = va.iter().zip(vb).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
        assert!(max_err < 1e-5, "ephemeral vs baked Recipe v4 parity max_err={max_err}");
    }
}
