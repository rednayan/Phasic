//! Pure recipe layer: a serializable, document-independent, portable set of
//! processing-step *intents* that can be extracted from one document's edits,
//! saved/shared as JSON, validated against target recordings or BIDS datasets,
//! rendered into a publication-ready Methods paragraph, and replayed onto any
//! recording or BIDS cohort.
//!
//! Canonical execution order (matching both interactive decode/export and headless
//! BIDS batch):
//! 1. Bad-channel detection (PREP criteria and/or BIDS `_channels.tsv` `status = bad`)
//! 2. ZapLine-plus spatial-spectral mains removal (good scalp EEG, excluding bad)
//! 3. ASR / rASR burst cleaning (good scalp EEG, excluding bad)
//! 4. Spherical-spline bad-channel interpolation (reconstructing excluded bad channels)
//! 5. Montage (portable by electrode name: CAR, named Ref, named/preset Bipolar, CSD)
//! 6. Auto-ICA (FastICA / Extended Infomax + biophysical artifact classification)
//! 7. Zero-phase IIR filter cascade (modality-scoped `EEG` / `ExG` / `All`)
//! 8. Resampling (polyphase FIR anti-aliasing)
//! 9. Per-channel normalization (`Robust` / `Z-score`)
//! 10. Output policy (channel retention, format, BIDS Derivatives sidecars)
//!
//! Backward compatibility: [`Recipe::from_json_str`] seamlessly migrates legacy v1
//! recipe `.json` files (including index-based montages and v1 ZapLine specs) into
//! v2 while rejecting unsupported future versions or invalid numerical parameters.

use serde::{Deserialize, Serialize};
use crate::dsp::{FilterKind, FilterScope, FilterSpec};
use crate::ica::{IcaMethod, classify::IcClass};
use crate::interp::detect::BadCriteria;
use crate::montage::MontageSpec;
use crate::app::edits::{AsrSpec, Edits, Preprocess, ZapLineSpec};

/// Current recipe format version.  v1 recipes migrate automatically via
/// [`Recipe::from_json_str`]; versions above `RECIPE_VERSION` are rejected.
pub(crate) const RECIPE_VERSION: u32 = 2;

/// Number of independent editable processing stages counted by `active_stage_count`.
pub(crate) const STAGE_COUNT: usize = 8;

/// Identifier for every selectable stage in the Recipe Workbench.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum StageId {
    Input,
    BadChannels,
    ZapLine,
    Asr,
    Montage,
    Ica,
    Filters,
    Resample,
    Normalize,
    Output,
}

impl StageId {
    /// All stages in canonical execution order.
    pub const ALL: [StageId; 10] = [
        StageId::Input,
        StageId::BadChannels,
        StageId::ZapLine,
        StageId::Asr,
        StageId::Montage,
        StageId::Ica,
        StageId::Filters,
        StageId::Resample,
        StageId::Normalize,
        StageId::Output,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Input       => "Raw input",
            Self::BadChannels => "Bad channels",
            Self::ZapLine     => "ZapLine-plus",
            Self::Asr         => "ASR cleaning",
            Self::Montage     => "Montage",
            Self::Ica         => "Auto-ICA",
            Self::Filters     => "IIR Filters",
            Self::Resample    => "Resample",
            Self::Normalize   => "Normalize",
            Self::Output      => "Output",
        }
    }

    pub fn step_num(self) -> Option<u8> {
        match self {
            Self::BadChannels => Some(1),
            Self::ZapLine     => Some(2),
            Self::Asr         => Some(3),
            Self::Montage     => Some(4),
            Self::Ica         => Some(5),
            Self::Filters     => Some(6),
            Self::Resample    => Some(7),
            Self::Normalize   => Some(8),
            Self::Input | Self::Output => None,
        }
    }
}

/// Where bad-channel flags come from when [`BadChannelStep`] is enabled.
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

/// Bad-channel detection & spherical-spline interpolation intent.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct BadChannelStep {
    pub enabled: bool,
    #[serde(default)]
    pub source: BadChannelSource,
    #[serde(default)]
    pub criteria: BadCriteria,
    /// Safety cap on the fraction of EEG channels auto-detected as bad (`0.05..=1.0`).
    /// If auto-detection exceeds this fraction on a recording, auto-interpolation is
    /// skipped with a warning so a noisy session doesn't over-interpolate the cap.
    #[serde(default = "default_max_bad_frac")]
    pub max_bad_frac: f64,
    /// When `enabled == false`, clear any pre-existing `edits.interp` on interactive apply.
    #[serde(default)]
    pub clear_when_disabled: bool,
}

impl Default for BadChannelStep {
    fn default() -> Self {
        Self {
            enabled:             false,
            source:              BadChannelSource::AutoAndBids,
            criteria:            BadCriteria::default(),
            max_bad_frac:        default_max_bad_frac(),
            clear_when_disabled: false,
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
/// Runs **before** ASR on good scalp-EEG channels (Klug & Kloosterman 2022).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct ZapLineStep {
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
            enabled:   false,
            line_mode: LineFreqMode::default(),
            adaptive:  true,
            n_remove:  None,
        }
    }
}

impl ZapLineStep {
    pub fn to_spec(self, file_line_hz: Option<f64>, app_mains_hz: f64) -> ZapLineSpec {
        ZapLineSpec {
            enabled:  self.enabled,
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
    Reference { channels: Vec<String> },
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

    pub fn short_label(&self) -> String {
        match self {
            Self::Average => "CAR (EEG)".to_string(),
            Self::Reference { channels } => {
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
                    Self::Reference { channels }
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
            Self::Reference { channels } => {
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

/// Automated ICA decomposition + biophysical artifact rejection intent.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct IcaRecipeStep {
    pub enabled:      bool,
    #[serde(default)]
    pub method:       IcaMethod,
    #[serde(default)]
    pub n_components: Option<usize>,
    #[serde(default)]
    pub reject:       IcaRejectClasses,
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
            channel_policy:    ChannelPolicy::BidsVisible,
            format:            BatchFormat::Bdf,
            write_bids_sidecars: true,
        }
    }
}

fn default_phasic_version() -> String { env!("CARGO_PKG_VERSION").to_string() }

/// A reusable, portable processing pipeline in canonical execution order.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct Recipe {
    pub version:      u32,
    pub name:         String,
    #[serde(default)]
    pub description:  String,
    #[serde(default)]
    pub author:       String,
    #[serde(default)]
    pub notes:        String,
    #[serde(default = "default_phasic_version")]
    pub phasic_version: String,
    #[serde(default)]
    pub bad_channels: BadChannelStep,
    #[serde(default)]
    pub zapline:      ZapLineStep,
    #[serde(default)]
    pub asr:          AsrSpec,
    #[serde(default)]
    pub montage:      Option<RecipeMontage>,
    #[serde(default)]
    pub ica:          IcaRecipeStep,
    #[serde(default)]
    pub filters:      Vec<FilterSpec>,
    #[serde(default)]
    pub filter_scope: FilterScope,
    /// When `true`, notch filters sitting at 50/60 Hz (and integer harmonics) adapt
    /// automatically per file to BIDS `_eeg.json` `PowerLineFrequency`.
    #[serde(default)]
    pub notch_auto_mains: bool,
    #[serde(default)]
    pub preprocess:   Preprocess,
    #[serde(default)]
    pub output:       OutputStep,
}

impl Default for Recipe {
    fn default() -> Self {
        Recipe {
            version:          RECIPE_VERSION,
            name:             "Untitled recipe".to_string(),
            description:      String::new(),
            author:           String::new(),
            notes:            String::new(),
            phasic_version:   default_phasic_version(),
            bad_channels:     BadChannelStep::default(),
            zapline:          ZapLineStep::default(),
            asr:              AsrSpec::default(),
            montage:          None,
            ica:              IcaRecipeStep::default(),
            filters:          Vec::new(),
            filter_scope:     FilterScope::default(),
            notch_auto_mains: false,
            preprocess:       Preprocess::default(),
            output:           OutputStep::default(),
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

/// One preflight validation message linked to a pipeline stage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ValidationIssue {
    pub stage:    StageId,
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

impl Recipe {
    /// Lift a portable recipe out of a document's edits, resolving index-based montages
    /// into electrode names via `names`.
    pub fn from_edits_named(edits: &Edits, names: &[String]) -> Recipe {
        let zapline = match edits.zapline {
            Some(z) => ZapLineStep {
                enabled:   z.enabled,
                line_mode: LineFreqMode::Fixed(z.line_hz),
                adaptive:  z.adaptive,
                n_remove:  z.n_remove,
            },
            None => ZapLineStep::default(),
        };
        let montage = edits.montage.as_ref().map(|m| RecipeMontage::from_spec(m, names));
        Recipe {
            version:      RECIPE_VERSION,
            name:         Recipe::default().name,
            bad_channels: BadChannelStep {
                enabled: edits.interp.as_ref().is_some_and(|s| !s.is_empty()),
                ..BadChannelStep::default()
            },
            zapline,
            asr:          edits.asr.unwrap_or_default(),
            montage,
            filters:      edits.filters.clone(),
            filter_scope: edits.filter_scope,
            preprocess:   edits.preprocess,
            ..Recipe::default()
        }
    }

    /// Resolve `self.filters` for a recording with optional BIDS `PowerLineFrequency`.
    /// When `notch_auto_mains` is enabled and `file_line_hz` is near 50 or 60 Hz,
    /// fundamental notches near 50/60 Hz and their integer harmonics adapt automatically.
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

    /// Write portable specs into `edits` (test helper using empty names).
    #[cfg(test)]
    pub fn apply_to(&self, edits: &mut Edits) {
        let _ = self.apply_to_named(edits, &[], None, 50.0);
    }

    /// Write portable specs into `edits`, resolving named montages and per-file mains
    /// frequencies against `names` and `file_line_hz`.  Returns any resolution warnings.
    /// Deliberately does not run bad-channel detection here (the caller handles async or
    /// headless detection — see [`wants_auto_badchan`](Self::wants_auto_badchan)).
    pub fn apply_to_named(
        &self,
        edits:        &mut Edits,
        names:        &[String],
        file_line_hz: Option<f64>,
        app_mains_hz: f64,
    ) -> Vec<String> {
        let mut warns = Vec::new();
        edits.filters      = self.resolve_filters(file_line_hz);
        edits.filter_scope = self.filter_scope;
        edits.montage      = match &self.montage {
            Some(rm) => {
                let (spec, w) = rm.resolve(names);
                warns.extend(w);
                spec
            }
            None => None,
        };
        edits.asr = if self.asr.is_empty() { None } else { Some(self.asr) };
        let z = self.zapline.to_spec(file_line_hz, app_mains_hz);
        edits.zapline = if z.is_empty() { None } else { Some(z) };
        edits.preprocess = self.preprocess;
        if !self.bad_channels.enabled && self.bad_channels.clear_when_disabled {
            edits.interp = None;
        }
        warns
    }

    /// Whether applying this recipe needs signal-based PREP auto bad-channel detection.
    pub fn wants_auto_badchan(&self) -> bool {
        self.bad_channels.enabled && self.bad_channels.source != BadChannelSource::BidsOnly
    }

    /// Number of enabled processing stages across the 8 independent pipeline stages.
    pub fn active_stage_count(&self) -> usize {
        [
            self.bad_channels.enabled,
            self.zapline.enabled,
            self.asr.enabled,
            self.montage.is_some(),
            self.ica.enabled,
            self.filters.iter().any(|f| f.enabled),
            self.preprocess.resample_hz.is_some(),
            self.preprocess.normalize.is_on(),
        ]
        .into_iter()
        .filter(|&on| on)
        .count()
    }

    /// Whether `stage` is currently active in the pipeline.
    pub fn stage_enabled(&self, stage: StageId) -> bool {
        match stage {
            StageId::Input | StageId::Output => true,
            StageId::BadChannels => self.bad_channels.enabled,
            StageId::ZapLine     => self.zapline.enabled,
            StageId::Asr         => self.asr.enabled,
            StageId::Montage     => self.montage.is_some(),
            StageId::Ica         => self.ica.enabled,
            StageId::Filters     => self.filters.iter().any(|f| f.enabled),
            StageId::Resample    => self.preprocess.resample_hz.is_some(),
            StageId::Normalize   => self.preprocess.normalize.is_on(),
        }
    }

    /// Concise ordered stage chips for the batch modal summary strip.
    pub fn pipeline_chips(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.bad_channels.enabled {
            out.push(format!("Bad-ch ({})", self.bad_channels.source.label()));
        }
        if self.zapline.enabled {
            let hz = match self.zapline.line_mode {
                LineFreqMode::AutoFromBids { fallback_hz } => format!("Auto/{fallback_hz:.0} Hz"),
                LineFreqMode::Fixed(f) => format!("{f:.0} Hz"),
            };
            out.push(format!("ZapLine {hz}"));
        }
        if self.asr.enabled {
            let m = match self.asr.metric {
                crate::asr::AsrMetric::Euclidean  => "ASR",
                crate::asr::AsrMetric::Riemannian => "rASR",
            };
            out.push(format!("{m} {:.0}σ", self.asr.cutoff));
        }
        if let Some(m) = &self.montage {
            out.push(m.short_label());
        }
        if self.ica.enabled {
            out.push(format!("ICA ({})", self.ica.reject.summary()));
        }
        let n_flt = self.filters.iter().filter(|f| f.enabled).count();
        if n_flt > 0 {
            out.push(format!("{n_flt} filter{}", if n_flt == 1 { "" } else { "s" }));
        }
        if let Some(hz) = self.preprocess.resample_hz {
            out.push(format!("{hz:.0} Hz"));
        }
        if self.preprocess.normalize.is_on() {
            out.push(match self.preprocess.normalize {
                crate::io::Normalize::Robust => "Robust norm".into(),
                crate::io::Normalize::ZScore => "Z-score".into(),
                crate::io::Normalize::Off    => String::new(),
            });
        }
        out
    }

    /// Parse and validate a recipe JSON string, transparently migrating legacy v1
    /// recipes into v2.  Returns `(recipe, migrated_from_v1)`.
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
        let mut migrated = false;
        if ver == 1 {
            migrated = true;
            obj.insert("version".into(), serde_json::json!(RECIPE_VERSION));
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
        let recipe: Recipe =
            serde_json::from_value(val).map_err(|e| format!("Malformed recipe fields: {e}"))?;
        recipe.validate_schema()?;
        Ok((recipe, migrated))
    }

    /// Strict numerical/structural schema validation (rejects NaN, inf, <= 0 rates,
    /// inverted band-pass edges).
    pub fn validate_schema(&self) -> Result<(), String> {
        for (i, f) in self.filters.iter().enumerate() {
            match f.kind {
                FilterKind::HighPass { cutoff_hz, order } | FilterKind::LowPass { cutoff_hz, order } => {
                    if !cutoff_hz.is_finite() || cutoff_hz <= 0.0 {
                        return Err(format!("Filter #{} has invalid cutoff {cutoff_hz}", i + 1));
                    }
                    if order == 0 || order > 12 {
                        return Err(format!("Filter #{} has invalid order {order}", i + 1));
                    }
                }
                FilterKind::BandPass { low_hz, high_hz, order } => {
                    if !low_hz.is_finite() || !high_hz.is_finite() || low_hz <= 0.0 || low_hz >= high_hz {
                        return Err(format!("Filter #{} has invalid band {low_hz}–{high_hz} Hz", i + 1));
                    }
                    if order == 0 || order > 12 {
                        return Err(format!("Filter #{} has invalid order {order}", i + 1));
                    }
                }
                FilterKind::Notch { freq_hz, q } => {
                    if !freq_hz.is_finite() || freq_hz <= 0.0 || !q.is_finite() || q <= 0.0 {
                        return Err(format!("Filter #{} has invalid notch ({freq_hz} Hz, Q {q})", i + 1));
                    }
                }
            }
        }
        if !self.asr.cutoff.is_finite() || self.asr.cutoff <= 0.0 {
            return Err(format!("Invalid ASR cutoff: {}", self.asr.cutoff));
        }
        if !self.bad_channels.max_bad_frac.is_finite()
            || self.bad_channels.max_bad_frac <= 0.0
            || self.bad_channels.max_bad_frac > 1.0
        {
            return Err(format!("Invalid bad-channel safety cap: {}", self.bad_channels.max_bad_frac));
        }
        if let Some(hz) = self.preprocess.resample_hz {
            if !hz.is_finite() || hz <= 0.0 {
                return Err(format!("Invalid resample rate: {hz}"));
            }
        }
        if let Some(RecipeMontage::Csd { lambda, stiffness, n_legendre, head_radius }) = &self.montage {
            if !lambda.is_finite() || *lambda <= 0.0 || *stiffness < 2 || *n_legendre < 5
                || !head_radius.is_finite() || *head_radius <= 0.0
            {
                return Err("Invalid CSD spline parameters".to_string());
            }
        }
        Ok(())
    }

    /// Preflight scientific & portability checks against an optional target recording
    /// and/or active BIDS dataset summary.
    pub fn validate(&self, ctx: &ValidationContext<'_>) -> Vec<ValidationIssue> {
        use ValidationSeverity::*;
        let mut out = Vec::new();
        let mains = if ctx.app_mains_hz > 10.0 { ctx.app_mains_hz } else { 50.0 };

        if self.active_stage_count() == 0 {
            out.push(ValidationIssue {
                stage: StageId::Input,
                severity: Info,
                message: "No processing stages enabled — output will be a raw copy.".into(),
            });
        }

        // Dataset power-line heterogeneity check (e.g. mixed 50/60 Hz in one BIDS dataset).
        if ctx.dataset_powerlines.len() > 1 {
            let parts: Vec<String> = ctx.dataset_powerlines.iter()
                .map(|(hz, n)| format!("{n}× {hz} Hz"))
                .collect();
            let note = if self.zapline.enabled && matches!(self.zapline.line_mode, LineFreqMode::Fixed(_)) {
                " — consider Auto (_eeg.json) or verify sidecar metadata"
            } else {
                ""
            };
            out.push(ValidationIssue {
                stage: if self.zapline.enabled { StageId::ZapLine } else { StageId::Filters },
                severity: Warn,
                message: format!("Mixed PowerLineFrequency in dataset: {}{note}", parts.join(", ")),
            });
        }

        // ZapLine checks.
        if self.zapline.enabled {
            if let Some(n_eeg) = ctx.eeg_count {
                if n_eeg < 3 {
                    out.push(ValidationIssue {
                        stage: StageId::ZapLine,
                        severity: Warn,
                        message: format!("ZapLine-plus requires ≥ 3 scalp-EEG channels (target has {n_eeg})."),
                    });
                }
            }
            let z_hz = self.zapline.line_mode.resolve(ctx.file_line_hz, mains);
            if let Some(fs) = ctx.sfreq {
                if z_hz >= fs * 0.49 {
                    out.push(ValidationIssue {
                        stage: StageId::ZapLine,
                        severity: Warn,
                        message: format!("ZapLine {z_hz:.0} Hz exceeds Nyquist ({:.1} Hz) on target.", fs * 0.5),
                    });
                }
            }
            // Overlap check with enabled IIR Notch filters.
            let overlap = self.filters.iter().any(|f| {
                f.enabled && matches!(f.kind, FilterKind::Notch { freq_hz, .. } if (freq_hz - z_hz).abs() <= 2.0)
            });
            if overlap {
                out.push(ValidationIssue {
                    stage: StageId::ZapLine,
                    severity: Warn,
                    message: format!(
                        "Both ZapLine-plus ({z_hz:.0} Hz) and an IIR Notch filter are enabled — disable the overlapping notch to avoid carving a spectral hole."
                    ),
                });
            }
        }

        // ASR checks.
        if self.asr.enabled {
            if let Some(n_eeg) = ctx.eeg_count {
                if n_eeg < 2 {
                    out.push(ValidationIssue {
                        stage: StageId::Asr,
                        severity: Warn,
                        message: format!("ASR requires ≥ 2 scalp-EEG channels (target has {n_eeg})."),
                    });
                }
            }
            if let Some(start) = self.asr.calib_start_s {
                out.push(ValidationIssue {
                    stage: StageId::Asr,
                    severity: Warn,
                    message: format!(
                        "Manual ASR calibration start ({start:.0} s) is less portable across varying recording lengths — Auto (clean_windows) is recommended for batch runs."
                    ),
                });
                if let Some(dur) = ctx.duration_s {
                    if start + 5.0 > dur {
                        out.push(ValidationIssue {
                            stage: StageId::Asr,
                            severity: Error,
                            message: format!(
                                "Manual ASR start ({start:.0} s) is past target duration ({dur:.0} s)."
                            ),
                        });
                    }
                }
            }
        }

        // Montage checks.
        if let Some(m) = &self.montage {
            if m.is_legacy() {
                out.push(ValidationIssue {
                    stage: StageId::Montage,
                    severity: Warn,
                    message: "Legacy index-based montage (migrated from v1) is not portable across differing channel orders — convert to electrode names.".into(),
                });
            }
            if !ctx.channel_names.is_empty() {
                let (_, warns) = m.resolve(ctx.channel_names);
                for w in warns {
                    if !w.contains("Legacy index-based") {
                        out.push(ValidationIssue { stage: StageId::Montage, severity: Warn, message: w });
                    }
                }
            }
            if m.is_csd() {
                if let Some(pos_n) = ctx.csd_positioned {
                    if pos_n < 4 {
                        out.push(ValidationIssue {
                            stage: StageId::Montage,
                            severity: Warn,
                            message: format!("CSD requires ≥ 4 positioned scalp-EEG electrodes (target has {pos_n})."),
                        });
                    }
                }
            }
        }

        // Auto-ICA checks.
        if self.ica.enabled {
            if !self.ica.reject.any() {
                out.push(ValidationIssue {
                    stage: StageId::Ica,
                    severity: Warn,
                    message: "Auto-ICA is enabled with zero artifact classes selected to reject.".into(),
                });
            }
            if let Some(n_eeg) = ctx.eeg_count {
                if n_eeg < 2 {
                    out.push(ValidationIssue {
                        stage: StageId::Ica,
                        severity: Warn,
                        message: format!("Auto-ICA requires ≥ 2 scalp-EEG channels (target has {n_eeg})."),
                    });
                }
            }
        }

        // Filter checks (Nyquist & post-resample truncation).
        let min_sfreq = ctx.dataset_sfreqs.iter().map(|&(f, _)| f as f64).fold(f64::INFINITY, f64::min);
        let eff_sfreq = ctx.sfreq.or_else(|| min_sfreq.is_finite().then_some(min_sfreq));
        let post_nyq = self.preprocess.resample_hz.map(|r| r as f64 * 0.5);
        for (i, f) in self.filters.iter().enumerate() {
            if !f.enabled { continue; }
            let hi = match f.kind {
                FilterKind::HighPass { cutoff_hz, .. } | FilterKind::LowPass { cutoff_hz, .. } => cutoff_hz,
                FilterKind::BandPass { low_hz, high_hz, .. } => {
                    if low_hz >= high_hz {
                        out.push(ValidationIssue {
                            stage: StageId::Filters,
                            severity: Error,
                            message: format!("Filter #{} has invalid band-pass {low_hz:.2}–{high_hz:.2} Hz.", i + 1),
                        });
                    }
                    high_hz
                }
                FilterKind::Notch { freq_hz, .. } => freq_hz,
            };
            if let Some(fs) = eff_sfreq {
                if hi >= fs * 0.5 {
                    out.push(ValidationIssue {
                        stage: StageId::Filters,
                        severity: Warn,
                        message: format!(
                            "Filter #{} ({hi:.1} Hz) meets or exceeds Nyquist ({:.1} Hz at {fs:.0} Hz).",
                            i + 1, fs * 0.5
                        ),
                    });
                }
            }
            if let Some(pnyq) = post_nyq {
                if hi > pnyq {
                    out.push(ValidationIssue {
                        stage: StageId::Resample,
                        severity: Warn,
                        message: format!(
                            "Filter #{} upper edge ({hi:.1} Hz) exceeds post-resample Nyquist ({pnyq:.1} Hz).",
                            i + 1
                        ),
                    });
                }
            }
        }

        // Resample upsampling check.
        if let (Some(target_hz), Some(src_hz)) = (self.preprocess.resample_hz, ctx.sfreq) {
            if (target_hz as f64) > src_hz + 0.5 {
                out.push(ValidationIssue {
                    stage: StageId::Resample,
                    severity: Info,
                    message: format!(
                        "Resampling {src_hz:.0} → {target_hz:.0} Hz upsamples (adds no high-frequency detail)."
                    ),
                });
            }
        }

        // Normalize unit-erasure advisory.
        if self.preprocess.normalize.is_on() {
            out.push(ValidationIssue {
                stage: StageId::Normalize,
                severity: Info,
                message: "Normalization converts channels to dimensionless units (clamped to ±16 for 24-bit BDF).".into(),
            });
        }

        out
    }

    /// Generate a clean, publication-ready Methods paragraph describing this exact
    /// preprocessing pipeline with canonical literature citations.
    pub fn methods_text(&self) -> String {
        let ver = if self.phasic_version.is_empty() { env!("CARGO_PKG_VERSION") } else { &self.phasic_version };
        if self.active_stage_count() == 0 {
            return format!(
                "EEG recordings were exported without additional signal processing using Phasic v{ver}."
            );
        }
        let mut sents: Vec<String> = Vec::new();
        sents.push(format!(
            "EEG preprocessing was performed in Phasic v{ver} using the “{}” reproducible pipeline.",
            self.name.trim(),
        ));
        if self.bad_channels.enabled {
            let src = match self.bad_channels.source {
                BadChannelSource::AutoAndBids =>
                    "combining automated PREP-style criteria (Bigdely-Shamlo et al., 2015) with BIDS _channels.tsv status flags",
                BadChannelSource::AutoOnly =>
                    "using automated PREP-style criteria (Bigdely-Shamlo et al., 2015)",
                BadChannelSource::BidsOnly =>
                    "from BIDS _channels.tsv status = bad annotations",
            };
            sents.push(format!(
                "Bad scalp-EEG channels were identified {src} (safety cap {:.0}% of EEG channels), excluded from spatial noise-model estimation, and reconstructed via Perrin spherical-spline interpolation (Perrin et al., 1989; 50 Legendre terms).",
                self.bad_channels.max_bad_frac * 100.0,
            ));
        }
        if self.zapline.enabled {
            let hz = match self.zapline.line_mode {
                LineFreqMode::AutoFromBids { fallback_hz } =>
                    format!("the recording's BIDS PowerLineFrequency (fallback {fallback_hz:.0} Hz)"),
                LineFreqMode::Fixed(f) => format!("{f:.0} Hz"),
            };
            let mode = if self.zapline.adaptive {
                "adaptive 30 s chunked ZapLine-plus (Klug & Kloosterman, 2022)"
            } else {
                "single-chunk ZapLine (de Cheveigné, 2020)"
            };
            let comp = match self.zapline.n_remove {
                Some(k) => format!("{k} fixed DSS component(s)"),
                None    => "automatic outlier + spectral-verified DSS component selection".to_string(),
            };
            sents.push(format!(
                "Power-line interference at {hz} and harmonics was attenuated on good scalp-EEG channels using {mode} with {comp}."
            ));
        }
        if self.asr.enabled {
            let (alg, cite) = match self.asr.metric {
                crate::asr::AsrMetric::Euclidean  =>
                    ("Artifact Subspace Reconstruction (ASR)", "Mullen et al., 2015; Chang et al., 2020"),
                crate::asr::AsrMetric::Riemannian =>
                    ("Riemannian Artifact Subspace Reconstruction (rASR)", "Blum et al., 2019"),
            };
            let cal = match self.asr.calib_start_s {
                None => "automatic clean-window calibration (EEGLAB clean_windows)".to_string(),
                Some(t0) => format!("a manual {:.0} s reference window starting at {t0:.0} s", self.asr.calib_len_s),
            };
            sents.push(format!(
                "Non-stationary burst artifacts were cleaned with {alg} ({cite}) at a burst-rejection cutoff of {:.1} SD using {cal}.",
                self.asr.cutoff,
            ));
        }
        if let Some(m) = &self.montage {
            let desc = match m {
                RecipeMontage::Average =>
                    "re-referenced to the scalp-EEG common average reference (CAR)".to_string(),
                RecipeMontage::Reference { channels } =>
                    format!("re-referenced to the mean of {}", channels.join(" and ")),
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
        if self.ica.enabled {
            let (alg, cite) = match self.ica.method {
                IcaMethod::FastIca    => ("symmetric logcosh FastICA", "Hyvärinen & Oja, 2000"),
                IcaMethod::ExtInfomax => ("Extended Infomax ICA", "Lee et al., 1999"),
            };
            let cap = match self.ica.n_components {
                Some(k) => format!("{k} PCA-reduced components"),
                None    => "full numerical-rank PCA whitening".to_string(),
            };
            sents.push(format!(
                "Independent components were decomposed with {alg} ({cite}; {cap}; internal 1.0 Hz zero-phase high-pass fit copy per Winkler et al., 2015) and components classified as {} (Mognon et al., 2011; MNE biophysical criteria) were automatically projected out.",
                self.ica.reject.summary(),
            ));
        }
        let active_flts: Vec<String> = self.filters.iter().filter(|f| f.enabled).map(|f| match f.kind {
            FilterKind::HighPass { cutoff_hz, order } =>
                format!("{cutoff_hz} Hz order-{order} Butterworth high-pass"),
            FilterKind::LowPass { cutoff_hz, order } =>
                format!("{cutoff_hz} Hz order-{order} Butterworth low-pass"),
            FilterKind::BandPass { low_hz, high_hz, order } =>
                format!("{low_hz}–{high_hz} Hz order-{order} Butterworth band-pass"),
            FilterKind::Notch { freq_hz, q } =>
                format!("{freq_hz} Hz (Q = {q}) notch"),
        }).collect();
        if !active_flts.is_empty() {
            let scope = match self.filter_scope {
                FilterScope::Eeg => "scalp-EEG channels",
                FilterScope::Exg => "electrophysiology channels",
                FilterScope::All => "all channels",
            };
            sents.push(format!(
                "Zero-phase forward-backward IIR filtering ({}) was applied to {scope}.",
                active_flts.join("; "),
            ));
        }
        if let Some(hz) = self.preprocess.resample_hz {
            sents.push(format!(
                "Signals were resampled to {hz} Hz using polyphase FIR anti-aliasing."
            ));
        }
        if self.preprocess.normalize.is_on() {
            let norm = match self.preprocess.normalize {
                crate::io::Normalize::Robust => "per-channel robust median/IQR scaling",
                crate::io::Normalize::ZScore => "per-channel z-score standardization",
                crate::io::Normalize::Off    => "",
            };
            sents.push(format!("Channels were standardized via {norm}."));
        }
        sents.join(" ")
    }

    /// 6 literature-grounded built-in starter recipes `(title, subtitle, recipe)`.
    pub fn presets(mains_hz: f64) -> Vec<(&'static str, &'static str, Recipe)> {
        let mains = if mains_hz > 10.0 { mains_hz } else { 50.0 };
        let bp = |low_hz, high_hz| FilterSpec {
            kind: FilterKind::BandPass { low_hz, high_hz, order: 4 },
            enabled: true,
        };
        let notch = FilterSpec {
            kind: FilterKind::Notch { freq_hz: mains, q: 30.0 },
            enabled: true,
        };

        let std_eeg = Recipe {
            name: "Standard EEG".into(),
            description: "General-purpose scalp EEG viewing & spectral analysis".into(),
            montage: Some(RecipeMontage::Average),
            filters: vec![bp(0.5, 40.0), notch.clone()],
            notch_auto_mains: true,
            ..Recipe::default()
        };
        let resting_clean = Recipe {
            name: "Resting-State Clean".into(),
            description: "ZapLine-plus, ASR 20σ, auto bad-channel interp, CAR, 1–40 Hz".into(),
            bad_channels: BadChannelStep { enabled: true, ..BadChannelStep::default() },
            zapline: ZapLineStep {
                enabled: true,
                line_mode: LineFreqMode::AutoFromBids { fallback_hz: mains },
                adaptive: true,
                n_remove: None,
            },
            asr: AsrSpec { enabled: true, cutoff: 20.0, ..AsrSpec::default() },
            montage: Some(RecipeMontage::Average),
            filters: vec![bp(1.0, 40.0)],
            ..Recipe::default()
        };
        let cog_erp = Recipe {
            name: "Cognitive ERP (Luck 2014)".into(),
            description: "0.1–30 Hz zero-phase BP preserving slow P300/LPC/CNV + linked mastoids".into(),
            bad_channels: BadChannelStep { enabled: true, ..BadChannelStep::default() },
            montage: Some(RecipeMontage::Reference { channels: vec!["M1".into(), "M2".into()] }),
            filters: vec![bp(0.1, 30.0)],
            ..Recipe::default()
        };
        let motor_imagery = Recipe {
            name: "Motor Imagery (BCI)".into(),
            description: "CAR + 8–30 Hz sensorimotor μ/β band-pass (no redundant notch)".into(),
            montage: Some(RecipeMontage::Average),
            filters: vec![bp(8.0, 30.0)],
            ..Recipe::default()
        };
        let clinical_review = Recipe {
            name: "Clinical 10-20 Review".into(),
            description: "ACNS 10-20 longitudinal double-banana bipolar + 0.5–70 Hz + mains notch".into(),
            montage: Some(RecipeMontage::BipolarPreset { preset: BipolarPreset::DoubleBanana }),
            filters: vec![bp(0.5, 70.0), notch],
            notch_auto_mains: true,
            ..Recipe::default()
        };
        let ml_prep = Recipe {
            name: "ML / Foundation Model Prep".into(),
            description: "ZapLine + ASR + bad-ch + CAR + 0.5–45 Hz + 256 Hz + Robust norm".into(),
            bad_channels: BadChannelStep { enabled: true, ..BadChannelStep::default() },
            zapline: ZapLineStep {
                enabled: true,
                line_mode: LineFreqMode::AutoFromBids { fallback_hz: mains },
                adaptive: true,
                n_remove: None,
            },
            asr: AsrSpec { enabled: true, cutoff: 20.0, ..AsrSpec::default() },
            montage: Some(RecipeMontage::Average),
            filters: vec![bp(0.5, 45.0)],
            preprocess: Preprocess { resample_hz: Some(256.0), normalize: crate::io::Normalize::Robust },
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
                "Auto bad-ch, ZapLine-plus, ASR 20 σ, CAR, 1–40 Hz",
                resting_clean,
            ),
            (
                "Cognitive ERP — Luck 2014 (0.1–30 Hz + M1/M2)",
                "Auto bad-ch, linked mastoids (M1+M2), 0.1–30 Hz (preserves slow ERPs)",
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
                "ML / Foundation Model Prep (256 Hz + Robust)",
                "ZapLine, ASR, bad-ch, CAR, 0.5–45 Hz, 256 Hz polyphase, Robust norm",
                ml_prep,
            ),
        ]
    }

    // ── Filter-chain mutators ────────────────────────────────────────────────

    pub fn add_filter(&mut self, kind: FilterKind) {
        self.filters.push(FilterSpec { kind, enabled: true });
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
    /// Move filter `from` to insertion index `to` (in the pre-move list).
    pub fn reorder_filter(&mut self, from: usize, to: usize) {
        if from >= self.filters.len() { return; }
        let insert = (if to > from { to - 1 } else { to }).min(self.filters.len() - 1);
        if insert == from { return; }
        let f = self.filters.remove(from);
        self.filters.insert(insert, f);
    }
    /// Disable any enabled IIR Notch filter within `±2 Hz` of `line_hz`.
    pub fn disable_overlapping_notches(&mut self, line_hz: f64) {
        for f in &mut self.filters {
            if f.enabled && matches!(f.kind, FilterKind::Notch { freq_hz, .. } if (freq_hz - line_hz).abs() <= 2.0) {
                f.enabled = false;
            }
        }
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    fn hp(cutoff_hz: f64) -> FilterKind { FilterKind::HighPass { cutoff_hz, order: 4 } }
    fn lp(cutoff_hz: f64) -> FilterKind { FilterKind::LowPass  { cutoff_hz, order: 4 } }

    #[test]
    fn default_recipe_is_a_no_op() {
        let r = Recipe::default();
        assert!(!r.wants_auto_badchan());
        assert_eq!(r.active_stage_count(), 0);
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
        assert!(r.montage == Some(RecipeMontage::Reference { channels: vec!["M1".into(), "M2".into()] }));
        assert!(r.wants_auto_badchan());

        // Replay onto a DIFFERENT channel order where M1/M2 moved to indices [0, 3].
        let other: Vec<String> = ["EEG M1-REF", "Fp1", "Cz", "M2"].iter().map(|s| s.to_string()).collect();
        let mut target = Edits::default();
        let warns = r.apply_to_named(&mut target, &other, Some(60.0), 50.0);
        assert!(warns.is_empty(), "expected no warnings, got {warns:?}");
        assert!(target.montage == Some(MontageSpec::Reference { refs: vec![0, 3] }));
    }

    #[test]
    fn legacy_v1_json_migrates_cleanly_and_future_version_rejected() {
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
        assert!(r.bad_channels.enabled);
        assert!(r.zapline.enabled && r.zapline.line_mode == LineFreqMode::Fixed(60.0) && r.zapline.n_remove == Some(2));
        assert!(r.montage.as_ref().is_some_and(RecipeMontage::is_legacy));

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
        let mut r = Recipe::default();
        r.notch_auto_mains = true;
        r.add_filter(FilterKind::Notch { freq_hz: 50.0, q: 30.0 });
        r.add_filter(FilterKind::Notch { freq_hz: 100.0, q: 30.0 });
        r.add_filter(FilterKind::HighPass { cutoff_hz: 1.0, order: 4 });

        let resolved = r.resolve_filters(Some(60.0));
        assert!(matches!(resolved[0].kind, FilterKind::Notch { freq_hz, .. } if (freq_hz - 60.0).abs() < 1e-6));
        assert!(matches!(resolved[1].kind, FilterKind::Notch { freq_hz, .. } if (freq_hz - 120.0).abs() < 1e-6));
        assert!(matches!(resolved[2].kind, FilterKind::HighPass { cutoff_hz, .. } if (cutoff_hz - 1.0).abs() < 1e-6));
    }

    #[test]
    fn validate_flags_overlap_nyquist_and_mixed_powerline() {
        let mut r = Recipe::default();
        r.zapline.enabled = true;
        r.zapline.line_mode = LineFreqMode::Fixed(60.0);
        r.add_filter(FilterKind::Notch { freq_hz: 60.0, q: 30.0 });
        r.add_filter(FilterKind::LowPass { cutoff_hz: 80.0, order: 4 });
        r.preprocess.resample_hz = Some(128.0); // post-resample Nyq = 64 Hz < 80 Hz

        let ctx = ValidationContext {
            sfreq: Some(128.0),
            eeg_count: Some(32),
            app_mains_hz: 60.0,
            dataset_powerlines: &[(60, 37), (50, 9)],
            ..Default::default()
        };
        let issues = r.validate(&ctx);
        assert!(issues.iter().any(|i| i.message.contains("Mixed PowerLineFrequency")));
        assert!(issues.iter().any(|i| i.message.contains("Both ZapLine-plus")));
        assert!(issues.iter().any(|i| i.message.contains("exceeds Nyquist")));
        assert!(issues.iter().any(|i| i.message.contains("post-resample Nyquist")));
    }

    #[test]
    fn methods_text_and_slugify_and_presets_round_trip() {
        assert_eq!(slugify_filename("Cognitive ERP (Luck 2014)"), "cognitive_erp_luck_2014.json");
        assert_eq!(slugify_filename("   "), "recipe.json");

        let presets = Recipe::presets(60.0);
        assert_eq!(presets.len(), 6);
        for (title, _sub, r) in presets {
            assert!(r.active_stage_count() > 0, "preset {title} must enable at least one stage");
            let json = serde_json::to_string_pretty(&r).unwrap();
            let (back, migrated) = Recipe::from_json_str(&json).unwrap();
            assert!(!migrated);
            assert!(r == back, "preset {title} must survive v2 JSON round-trip");
            let m = r.methods_text();
            assert!(m.contains("Phasic v"), "methods text must cite Phasic version");
        }
    }

    #[test]
    fn reorder_filter_moves_and_clamps() {
        let mut r = Recipe::default();
        r.add_filter(hp(1.0));
        r.add_filter(lp(40.0));
        r.add_filter(FilterKind::Notch { freq_hz: 50.0, q: 30.0 });

        r.reorder_filter(0, 3);
        assert!(matches!(r.filters[2].kind, FilterKind::HighPass { .. }));
        assert!(matches!(r.filters[0].kind, FilterKind::LowPass  { .. }));

        r.reorder_filter(9, 0);
        assert!(matches!(r.filters[0].kind, FilterKind::LowPass  { .. }));
    }
}
