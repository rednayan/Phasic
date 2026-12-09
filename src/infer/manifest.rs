//! The **model contract**: a declarative description of what a pretrained model wants,
//! serialisable so it ships beside the `.onnx` file as an ordinary JSON sidecar.
//!
//! This is the one load-bearing abstraction of the inference layer.  Everything else is
//! already built — `dsp` resamples and normalizes, `infer`'s primitives window and pad —
//! and a manifest is simply the *policy* that says which of those to apply, in what
//! order, to which channels.  [`ModelManifest::compile`] (in [`super::tensorize`]) turns
//! it plus a recording into either a concrete plan or a specific, actionable error.
//!
//! **Grouping is declared, never derived.**  [`crate::signal::ChannelKind::group`] looks
//! like the obvious key and is the wrong one: it is a *display* group, and it collapses
//! Eeg/Eog/Ecg/Emg into a single `"signal"` lane so they share a vertical scale.  A model
//! that wants "2 EOG rows then 6 EEG rows" cannot be expressed that way.  A manifest
//! therefore states its groups explicitly, by kind set and/or by channel name.
//!
//! **Current limitation:** one rate and one window for *all* groups (both v1 and v2).  A
//! model wanting EEG at 128 Hz alongside respiration at 32 Hz would need per-group rates
//! and windows in a future schema revision.  v2 adds multi-stage [`ModelManifest::stages`]
//! pipelines (e.g. per-group encoder + sequence head).

use crate::signal::ChannelKind;
use super::Dtype;
use crate::dsp::{FilterScope, Normalize, ResampleMethod};

/// Manifest format version.  A manifest declaring a newer version is refused rather than
/// silently misread — see [`super::ContractError::UnsupportedVersion`].
///
/// **v2 adds [`ModelManifest::stages`]** — a model may be a *pipeline* of graphs rather
/// than one.  Every v2 addition is `#[serde(default)]`, so a v1 manifest still loads and
/// still means exactly what it meant: one graph, one call, one prediction per window.
pub const MANIFEST_VERSION: u32 = 2;

/// Execution backend for a [`ModelManifest`]. Defaults to native [`ModelBackend::Onnx`].
#[derive(Clone, PartialEq, Eq, Debug, Default, serde::Serialize, serde::Deserialize)]
pub enum ModelBackend {
    #[default]
    Onnx,
    /// Out-of-process local Python model (`manifest.json` + `predict.py` + local weights).
    Python {
        /// Relative path inside the model directory (e.g. `"predict.py"`).
        script: String,
        /// Optional preferred Python executable; when omitted uses Phasic's configured
        /// Python environment (`uv run` or user venv).
        #[serde(default)]
        python: Option<String>,
        /// When `true`, batch cohort runs spawn a single warm `--serve` worker (`phasic.serve`)
        /// so PyTorch/weights load once per cohort instead of once per file.
        #[serde(default)]
        persistent: bool,
    },
}

/// Everything needed to turn a recording into this model's input tensor.
#[derive(Clone, PartialEq, Debug, serde::Serialize, serde::Deserialize)]
pub struct ModelManifest {
    pub version: u32,
    /// Human name, for the UI and error messages.
    pub name:    String,
    /// Execution backend (`Onnx` by default; `Python` for local out-of-process models).
    #[serde(default)]
    pub backend: ModelBackend,
    pub input:   InputSpec,
    /// Channel groups, in tensor row order.  A channel is claimed by the **first** group
    /// that matches it, so ordering also resolves overlap (e.g. a specific EEG group
    /// first, a `Misc` catch-all last).
    pub groups:  Vec<GroupSpec>,
    /// Minimum number of non-empty groups required when any group is marked `optional: true`.
    /// `None` defaults to `1` (at least one group must carry real signal).
    #[serde(default)]
    pub min_groups: Option<usize>,
    /// The graphs to run, in order — each consuming what the last produced.
    ///
    /// **Empty means v1**: one graph over the whole tensor, described by the legacy
    /// `input.input_name` / `groups[].input_name` / `output.output_name` fields.
    /// [`Self::stages`] synthesises that stage so every consumer sees one shape.
    #[serde(default)]
    pub stages:  Vec<StageSpec>,
    pub output:  OutputSpec,

    // ── Provenance ────────────────────────────────────────────────────────────
    // Underscore-prefixed in the JSON because they describe the *model*, not the
    // contract — nothing in `compile` reads them.  They are parsed rather than ignored
    // because two of them are load-bearing for the user: a non-commercial licence is a
    // constraint they are obliged to know about, and a parity measurement is the only
    // evidence the pane can offer that this graph still computes what its author trained.
    /// Licence text as written by the exporter, e.g. `"CC BY-NC 4.0 — non-commercial only"`.
    #[serde(default, rename = "_license")]
    pub license:  Option<String>,
    /// Where the model came from — a URL or citation, shown as a link.
    #[serde(default, rename = "_source")]
    pub source:   Option<String>,
    /// Free-form verification record.  Deliberately untyped: exporters record different
    /// checks, and a shape mismatch must not make a whole manifest unloadable.  Read it
    /// through [`Self::max_abs_error`].
    #[serde(default, rename = "_verified")]
    pub verified: Option<serde_json::Value>,
}

/// Coordinate frame for [`InputRole::Coords`] electrode positions.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, serde::Serialize, serde::Deserialize)]
pub enum CoordFrame {
    /// Unit sphere (`r = 1.0`, Phasic's native `topo::Electrode::pos3`).
    #[default]
    UnitSphere,
    /// Head coordinates in meters (standard `0.085 m` head radius).
    Meters,
    /// Head coordinates in millimeters (standard `85.0 mm` MNI/10-20 head radius).
    Millimeters,
}

impl CoordFrame {
    pub const fn scale(self) -> f32 {
        match self {
            Self::UnitSphere  => 1.0,
            Self::Meters      => 0.085,
            Self::Millimeters => 85.0,
        }
    }
}

/// How to assign a single 3D coordinate to a bipolar channel (e.g. `FP1-F7`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, serde::Serialize, serde::Deserialize)]
pub enum BipolarCoordRule {
    /// Midpoint `0.5 * (anode + cathode)` (REVE convention).
    #[default]
    Midpoint,
    /// Positive-pole (anode) electrode coordinate.
    Anode,
}

/// How a recording is segmented into model windows.
#[derive(Clone, PartialEq, Debug, Default, serde::Serialize, serde::Deserialize)]
pub enum Segmentation {
    /// Regular sliding windows controlled by `window_s`, `hop_s`, and `pad_last`.
    #[default]
    Sliding,
    /// Event-locked epochs `[onset + tmin_s, onset + tmax_s)` anchored to recording annotations
    /// (for ERP, P300, and motor-imagery foundation models).
    Triggered {
        /// Annotation text labels to match (case-insensitive; empty = all non-`bad_` markers).
        #[serde(default)]
        labels:     Vec<String>,
        /// Epoch start relative to event onset in seconds (may be negative, e.g. `-0.2`).
        tmin_s:     f64,
        /// Epoch end relative to event onset in seconds (must be `> tmin_s`).
        tmax_s:     f64,
        /// Optional pre-event baseline `(b0, b1)` in seconds relative to onset to subtract.
        #[serde(default)]
        baseline_s: Option<(f64, f64)>,
    },
}

/// The tensor's shape, rate and per-sample preparation.
#[derive(Clone, PartialEq, Debug, serde::Serialize, serde::Deserialize)]
pub struct InputSpec {
    /// Rate the model was trained at; the recording is resampled to it.
    pub sfreq_hz:  f32,
    /// Window length in **seconds**.  Seconds, not samples, because that is what a model
    /// card states ("30 s epochs") and because a sample count silently means something
    /// different the moment `sfreq_hz` changes.
    pub window_s:  f64,
    /// Stride between window starts, in seconds.  Equal to `window_s` for
    /// non-overlapping epochs.
    pub hop_s:     f64,
    /// Emit a final zero-padded partial window (its real length lands in
    /// [`super::ModelInput::valid_len`]) instead of dropping the remainder.
    pub pad_last:  bool,
    /// Optional ViT-style sub-window patching of the time axis.
    pub patch:     Option<PatchSecs>,
    /// Which resampler to use when the recording's rate differs from `sfreq_hz`.
    ///
    /// Defaulted, so a manifest that does not care gets the better (polyphase) one.  It
    /// is worth stating only when reproducing a specific training pipeline — see
    /// [`ResampleMethod`], where the trade-off is spelled out.
    #[serde(default)]
    pub resample:  ResampleMethod,
    /// Per-channel normalization, applied **after** resampling (matching `io::bake`).
    pub normalize: Normalize,
    /// Clamp bound for the normalization, in standard deviations / IQRs — `Some(16.0)`
    /// matches `bake` and the DANCE protocol.  **`None` means no clamping at all**, which
    /// some contracts (SleepFM) genuinely require; an infinite bound would say the same
    /// thing but is not representable in JSON, so it is spelled as an absent value.
    /// A bare number still deserializes into `Some`, so v1 manifests load unchanged.
    pub clamp:     Option<f32>,
    pub dtype:     Dtype,
    /// Name of the ONNX graph input that takes the whole tensor.  Empty = use the model's
    /// first input, which is right for the overwhelmingly common single-input graph.
    /// Ignored when the groups declare their own inputs (see [`GroupSpec::input_name`]).
    ///
    /// `#[serde(default)]` — added after v1 manifests existed, so an older one without the
    /// field still loads.  This is the crate's first serde attribute, chosen over a version
    /// bump precisely so hand-authored manifests keep working.
    #[serde(default)]
    pub input_name: String,
    /// Spatial reference / montage expected by this model's EEG input.
    /// Defaults to [`ModelReference::Any`] so legacy manifests behave unchanged.
    #[serde(default)]
    pub reference:  ModelReference,
    /// Optional declarative signal preparation (bandpass, notch, voltage unit, per-window norm).
    /// Runs ephemerally at inference time, skipping steps already recorded in `SignalProvenance`.
    #[serde(default)]
    pub prep:       Option<PrepSpec>,
    /// Optional quality-control advisory flags (e.g. warn if ASR/ICA was applied).
    #[serde(default)]
    pub qc_guidance: Option<QcGuidance>,
    /// Sliding windows (default) or annotation-locked triggered epochs.
    #[serde(default)]
    pub segmentation: Segmentation,
}

fn default_norm_eps() -> f32 { 1e-8 }

/// Optional declarative signal-preparation contract for a model (`version: 2`, additive).
#[derive(Clone, PartialEq, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct PrepSpec {
    /// Required bandpass `(low_hz, high_hz)` in Hz (`None` = unconstrained side).
    #[serde(default)]
    pub bandpass_hz: Option<(Option<f64>, Option<f64>)>,
    /// Butterworth filter order (defaults to `4` when `None`).
    #[serde(default)]
    pub filter_order: Option<u32>,
    /// Optional line-noise notch filter.
    #[serde(default)]
    pub notch: Option<NotchSpec>,
    /// Notch quality factor Q (defaults to `30.0` when `None`).
    #[serde(default)]
    pub notch_q: Option<f64>,
    /// Expected physical voltage unit for EEG channels (e.g. `"uV"`, `"mV"`, `"V"`).
    /// Auto-scaled when the recording declares a compatible voltage unit.
    #[serde(default)]
    pub unit: Option<String>,
    /// Modality scope for ephemeral `bandpass_hz` / `notch` filtering (default `FilterScope::Eeg`).
    #[serde(default)]
    pub filter_scope: FilterScope,
    /// Optional per-window, per-channel normalization applied *after* windowing over `0..valid_len`.
    #[serde(default)]
    pub window_norm: Option<WindowNorm>,
}

/// Line-noise notch specification inside [`PrepSpec`].
#[derive(Clone, PartialEq, Debug, serde::Serialize, serde::Deserialize)]
pub enum NotchSpec {
    /// Notch at the recording's known mains frequency (BIDS `PowerLineFrequency` → profile → app).
    AutoMains {
        #[serde(default)]
        harmonics: bool,
    },
    /// Explicit notch frequencies in Hz (e.g. `[50.0]` or `[60.0, 120.0]`).
    Fixed(Vec<f64>),
}

/// Per-window, per-channel normalization applied after slicing the recording into windows.
#[derive(Clone, Copy, PartialEq, Debug, serde::Serialize, serde::Deserialize)]
pub enum WindowNorm {
    ZScore { #[serde(default)] clamp: Option<f32> },
    Robust { #[serde(default)] clamp: Option<f32> },
    /// Divide by `max(quantile(|x|, q), eps)` (e.g. `q = 0.95` for BIOT).
    QuantileAbs {
        q: f64,
        #[serde(default = "default_norm_eps")]
        eps: f32,
    },
    /// Linearly rescale `[min, max]` to `[low, high]`.
    MinMax { low: f32, high: f32 },
}

/// Optional trust/QC advisory hints carried by a model manifest.
#[derive(Clone, PartialEq, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct QcGuidance {
    /// Warn if Artifact Subspace Reconstruction (ASR) has already been applied.
    #[serde(default)]
    pub warn_if_asr_applied: bool,
    /// Warn if ICA component removal has already been applied.
    #[serde(default)]
    pub warn_if_ica_applied: bool,
    /// Warn if flagged bad channels remain un-interpolated.
    #[serde(default)]
    pub repair_bad_channels: bool,
    /// Optional model-specific cap on spline-interpolated channel fraction (`0.0..=1.0`).
    #[serde(default)]
    pub max_interpolated_frac: Option<f32>,
}

/// Spatial reference / montage expected by a model's EEG input.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, serde::Serialize, serde::Deserialize)]
pub enum ModelReference {
    /// Do not enforce or re-reference (default for existing manifests).
    #[default]
    Any,
    /// Single-electrode scalp reference (monopolar or CAR acceptable; refuses bipolar & CSD).
    Monopolar,
    /// Common Average Reference across scalp EEG channels (auto-derived from monopolar;
    /// skips if already CAR; refuses bipolar & CSD).
    Average,
    /// Bipolar derivations `A-B` (matches native bipolar directly; auto-derives `A − B`
    /// from monopolar/CAR; refuses CSD and incompatible/mixed-ref bipolar).
    Bipolar,
}

/// Sub-window patching expressed in seconds, converted against `sfreq_hz` like the
/// window itself.
#[derive(Clone, Copy, PartialEq, Debug, serde::Serialize, serde::Deserialize)]
pub struct PatchSecs {
    pub len_s: f64,
    pub hop_s: f64,
}

/// One modality slot: a fixed number of tensor rows, and how to fill them.
#[derive(Clone, PartialEq, Debug, serde::Serialize, serde::Deserialize)]
pub struct GroupSpec {
    /// Stable identifier, used in errors, adaptations and the row-range map.
    pub name:       String,
    /// How many rows this group occupies — **authoritative**, even when `select` names
    /// fewer channels (the rest are then filled per `on_missing`).
    ///
    /// **`None` means dynamic**: take every matching channel and size the group to them,
    /// padding nothing.  That is the honest description of a set-based encoder, whose
    /// channel axis is genuinely variable; declaring a fixed width there would pad rows
    /// the model then has to be told to ignore, and any slip in the mask turns that
    /// padding into signal.  A dynamic group that matches nothing is resolved by
    /// `on_missing` like any other shortfall.
    pub count:      Option<usize>,
    pub select:     ChannelSelect,
    pub on_missing: OnMissing,
    /// Name of the ONNX graph input this group feeds **on its own** — the multimodal case,
    /// where a model takes one tensor per modality rather than one concatenated block.
    /// Empty = this group is just rows of the single shared input tensor.
    ///
    /// It is all-or-nothing across a manifest: either every group names an input, or none
    /// does.  A half-named manifest is rejected as [`super::ContractError::BadSpec`]
    /// rather than guessing which half the graph wanted.
    #[serde(default)]
    pub input_name: String,
    /// When `true` on a dynamic group (`count: None`), matching zero channels emits an
    /// empty group (zero-masked by a downstream `Sequence` stage) instead of failing with
    /// [`super::ContractError::EmptyGroup`].
    #[serde(default)]
    pub optional:   bool,
}

/// How a group picks its channels out of the recording.
#[derive(Clone, PartialEq, Debug, serde::Serialize, serde::Deserialize)]
pub enum ChannelSelect {
    /// Any channel whose kind is in `kinds`, taken in recording order.  The right choice
    /// when the model wants "2 EOG" and does not care which two — montages vary per site.
    Kinds { kinds: Vec<ChannelKind> },
    /// Exactly these channels, in exactly this order.  Required for models trained on a
    /// fixed electrode layout (EEGNet, most P300/MI models): feeding O1 into C3's row is
    /// silent garbage that no amount of kind-matching would catch.  Matching is
    /// name-normalized, so `"EEG C3-M2"` satisfies `"C3"`.
    Names { names: Vec<String> },
    /// The named channels first, in order; any remaining rows filled from `kinds`.
    NamesThenKinds { names: Vec<String>, kinds: Vec<ChannelKind> },
    /// Any channel whose name appears in `names`, taken in **recording** order, then
    /// `kinds` for anything still unfilled.
    ///
    /// Unlike [`Self::NamesThenKinds`] this is a *set membership* test, not a positional
    /// one: `names` is an alias table ("every label anyone has ever called an EEG
    /// channel"), not a row layout.  Feeding a 345-entry alias list to the positional
    /// selector would reserve row 0 for the first alias, row 1 for the second, and leave
    /// almost every row empty.
    AnyOf { names: Vec<String>, kinds: Vec<ChannelKind> },
}

/// What to do when a group cannot be filled from the recording.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, serde::Serialize, serde::Deserialize)]
pub enum OnMissing {
    /// Zero-fill the empty rows; [`super::ModelInput::channel_mask`] flags them so the
    /// model (or the reader) knows they are not signal.
    #[default]
    Pad,
    /// Spherical-spline synthesis of the absent electrode from the ones present.  The
    /// recording genuinely supports this (`interp::spline`), but it is **not implemented
    /// yet** — a manifest asking for it fails loudly rather than quietly padding.
    Interpolate,
    /// Refuse: the contract cannot be met by this recording.
    Error,
}

/// What the model emits, and how to read it.
#[derive(Clone, PartialEq, Debug, serde::Serialize, serde::Deserialize)]
pub struct OutputSpec {
    pub kind:   OutputKind,
    /// Class count (classification) or embedding width; 0 when unknown.
    pub dim:    usize,
    /// Class names, index-aligned with the model's output axis (e.g. W/N1/N2/N3/REM).
    /// Empty for regression and embedding outputs.
    pub labels: Vec<String>,
    /// Name of the ONNX graph output to read.  Empty = the model's first output.
    /// `#[serde(default)]` for the same back-compat reason as [`InputSpec::input_name`].
    #[serde(default)]
    pub output_name: String,
    /// Seconds covered by **one output row**.
    ///
    /// `None` — the v1 assumption — means one row per window, so a row's span is its
    /// window's.  `Some(s)` is for a model that predicts at a finer grain than it
    /// consumes: SleepFM reads 300 s windows and emits a class every 5 s.  Decoding that
    /// as one-per-window would not merely mislabel the track, it would stretch it 60×.
    #[serde(default)]
    pub span_s:      Option<f64>,
    /// How a result should be *presented*, when the model knows better than the heuristic.
    ///
    /// `None` — the usual case — lets [`ModelManifest::presentation`] decide from the class
    /// count and the track's own shape.  A manifest states this only when that guess would
    /// be wrong: a two-class wake/sleep stager is a state sequence, not a detector.
    #[serde(default)]
    pub presentation: Option<Presentation>,
}

/// Which instrument a result gets drawn on.
///
/// The two are not styles of the same picture, they answer different questions.  A state
/// sequence asks *what was happening, and when* — argmax over time is the whole content.  A
/// detector asks *did this rare thing occur, and where* — argmax is nearly always "no", so
/// the informative quantity is the positive class's probability against a threshold the
/// **user** chooses.  Drawing a detector as a state sequence collapses it to one flat bar.
#[derive(Clone, Copy, PartialEq, Eq, Debug, serde::Serialize, serde::Deserialize)]
pub enum Presentation {
    /// Dense multi-class track: hypnogram-style lanes, class mix, per-class dwell.
    StateSequence,
    /// Rare-event detector: probability curve, threshold, event list.
    Detection,
}

/// One graph in the pipeline, and how it is driven.
#[derive(Clone, PartialEq, Debug, serde::Serialize, serde::Deserialize)]
pub struct StageSpec {
    /// Stable identifier, for progress reporting and error messages.
    pub id:   String,
    pub kind: StageKind,
}

/// How a stage's graph is called — the part that cannot be inferred from the graph itself.
///
/// The distinction is about **batching**, and it is load-bearing rather than cosmetic. A
/// per-window encoder can be split into batches freely because windows are independent;
/// a sequence model cannot, because splitting it truncates the temporal context it exists
/// to use.  Getting that wrong produces a plausible-looking, quietly wrong result.
#[derive(Clone, PartialEq, Debug, serde::Serialize, serde::Deserialize)]
pub enum StageKind {
    /// One call per batch of windows.  Bindings may take the whole concatenated tensor
    /// (the ordinary single-input graph) or one tensor per group via
    /// [`InputBinding::group`] (the v1 multimodal shape).
    Windows { graph: GraphRef },
    /// The *same* graph run once per group, batched over windows — a shared encoder
    /// applied to each modality in turn.  Outputs are accumulated per group and handed on.
    ///
    /// `single_channel` is a second export of the same weights for groups holding exactly
    /// one channel.  That is not an optimisation: a model whose channel pooling
    /// short-circuits at one channel traces to a genuinely different graph, and reusing
    /// the multi-channel one would silently compute something else.
    PerGroup { graph: GraphRef, single_channel: Option<GraphRef> },
    /// One call over everything the previous stage produced, in recording order — a
    /// sequence model that must see the whole recording at once.
    Sequence { graph: GraphRef },
}

/// A graph file plus how to bind it.
#[derive(Clone, PartialEq, Debug, serde::Serialize, serde::Deserialize)]
pub struct GraphRef {
    /// Path to the `.onnx`, **relative to the manifest**, so a pipeline's files travel
    /// together and a manifest never encodes an absolute path from someone else's disk.
    pub file:   String,
    pub inputs: Vec<InputBinding>,
    /// Graph output to read; empty = the first.
    #[serde(default)]
    pub output: String,
}

/// One of a graph's declared inputs, and what to feed it.
#[derive(Clone, PartialEq, Debug, serde::Serialize, serde::Deserialize)]
pub struct InputBinding {
    /// The name the graph declares.  Must match exactly — a graph rejects an unknown
    /// input rather than ignoring it.
    pub name:  String,
    pub role:  InputRole,
    pub dtype: BindDtype,
    /// Which group's rows feed this input; `None` = the whole concatenated tensor.
    /// Ignored by [`StageKind::PerGroup`], which supplies the group it is iterating.
    #[serde(default)]
    pub group: Option<String>,
}

/// What a bound input carries.
#[derive(Clone, PartialEq, Eq, Debug, serde::Serialize, serde::Deserialize)]
pub enum InputRole {
    /// The signal (or, downstream, the previous stage's output).
    Data,
    /// Per-row validity.
    ///
    /// `padding_is_true` records the graph's convention, because there is no standard
    /// one and the two are indistinguishable at runtime: ours
    /// ([`super::ModelInput::channel_mask`]) is `true = real signal`, while a graph
    /// exported from a PyTorch `key_padding_mask` wants `true = padding`.  Feeding an
    /// inverted mask masks out exactly the real channels.
    Mask { padding_is_true: bool },
    /// Per-channel 3D electrode coordinates (`[N, C, 3]` or `[C, 3]` when `unbatched`).
    Coords {
        #[serde(default)]
        frame:     CoordFrame,
        #[serde(default)]
        bipolar:   BipolarCoordRule,
        #[serde(default)]
        unbatched: bool,
    },
    /// Per-channel integer vocabulary IDs (e.g. LaBraM 10-20/10-10 positional tokens).
    VocabIds {
        vocab:      Vec<String>,
        #[serde(default)]
        unknown_id: i64,
        #[serde(default)]
        unbatched:  bool,
    },
    /// Per-channel modality / `ChannelKind` integer IDs (keyed by kind name, e.g. `"Eeg"`).
    ChannelKind {
        map:        std::collections::BTreeMap<String, i64>,
        #[serde(default)]
        default_id: i64,
        #[serde(default)]
        unbatched:  bool,
    },
}

/// The element type a graph input declares.  Not derivable from our tensor: the same
/// mask is `bool` on one graph and `float32` on another, and ONNX Runtime rejects a
/// mismatch rather than converting.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, serde::Serialize, serde::Deserialize)]
pub enum BindDtype {
    #[default]
    F32,
    Bool,
    I64,
}

/// The semantics of the output axis.
#[derive(Clone, Copy, PartialEq, Eq, Debug, serde::Serialize, serde::Deserialize)]
pub enum OutputKind {
    /// Unnormalised scores; a reader applies softmax.
    Logits,
    /// Already normalised to sum 1.
    Probs,
    Regression,
    Embedding,
}

impl Default for ModelManifest {
    fn default() -> Self {
        Self {
            version: MANIFEST_VERSION,
            name:    String::new(),
            backend: ModelBackend::Onnx,
            input:   InputSpec::default(),
            groups:  Vec::new(),
            min_groups: None,
            stages:  Vec::new(),
            output:  OutputSpec::default(),
            license: None, source: None, verified: None,
        }
    }
}

impl ModelManifest {
    /// True when this manifest runs an out-of-process local Python model script.
    pub fn is_python(&self) -> bool {
        matches!(self.backend, ModelBackend::Python { .. })
    }

    /// True when this manifest emits continuous window embeddings rather than class scores.
    pub fn is_embedding(&self) -> bool {
        self.output.kind == OutputKind::Embedding
    }

    /// True when this manifest declares a warm persistent `--serve` Python worker.
    pub fn is_persistent_python(&self) -> bool {
        matches!(self.backend, ModelBackend::Python { persistent: true, .. })
    }

    /// Short UI badge label for the model's execution backend.
    pub fn backend_label(&self) -> &'static str {
        if self.is_python() { "Python" } else { "ONNX" }
    }
}

impl Default for InputSpec {
    fn default() -> Self {
        Self {
            sfreq_hz: 128.0, window_s: 30.0, hop_s: 30.0, pad_last: false,
            patch: None, resample: ResampleMethod::default(), normalize: Normalize::ZScore,
            clamp: Some(16.0), dtype: Dtype::F32, input_name: String::new(),
            reference: ModelReference::Any,
            prep: None, qc_guidance: None,
            segmentation: Segmentation::Sliding,
        }
    }
}

impl Default for OutputSpec {
    fn default() -> Self {
        Self { kind: OutputKind::Logits, dim: 0, labels: Vec::new(),
               output_name: String::new(), span_s: None, presentation: None }
    }
}

impl ModelManifest {
    /// The largest number anywhere in the [`Self::verified`] record — the worst deviation
    /// this export measured against its reference implementation.
    ///
    /// Walks the whole tree rather than reading a known key: exporters name their checks
    /// differently (`max_abs_error_vs_pytorch` here, something else next time) and the
    /// honest summary of "how far off is it" is the worst case, whatever it was called.
    pub fn max_abs_error(&self) -> Option<f64> {
        fn is_meta_key(k: &str) -> bool {
            let l = k.to_ascii_lowercase();
            matches!(
                l.as_str(),
                "opset" | "opset_version" | "seed" | "n_samples" | "samples" | "version"
                | "batch" | "batch_size" | "epochs" | "channels" | "n_channels" | "sfreq"
                | "sfreq_hz" | "window_s" | "hop_s" | "dim" | "classes" | "params"
                | "size" | "bytes" | "ms" | "seconds"
            )
        }
        fn worst(v: &serde_json::Value) -> Option<f64> {
            match v {
                serde_json::Value::Number(n) => n.as_f64().filter(|x| x.is_finite()).map(f64::abs),
                serde_json::Value::Object(m) => m.iter()
                    .filter(|(k, _)| !is_meta_key(k))
                    .filter_map(|(_, val)| worst(val))
                    .reduce(f64::max),
                serde_json::Value::Array(a) => a.iter().filter_map(worst).reduce(f64::max),
                _ => None,
            }
        }
        worst(self.verified.as_ref()?)
    }

    /// Whether this licence restricts what the user may do with a result.  Drives the tone
    /// of the MODEL module's licence row: a permissive licence is a footnote, a
    /// non-commercial or research-only one is a constraint.
    pub fn licence_is_restrictive(&self) -> bool {
        self.license.as_deref().is_some_and(|l| {
            let l = l.to_ascii_lowercase();
            l.contains("-nc") || l.contains("non-commercial") || l.contains("noncommercial")
                || l.contains("research only") || l.contains("research-only")
        })
    }

    /// Which instrument this model's results get drawn on.
    ///
    /// The manifest's own [`OutputSpec::presentation`] wins when set.  Otherwise the guess
    /// needs the *track*, not just the contract: a binary head is a detector only when
    /// argmax actually declines to choose the positive class across the whole recording.
    /// Two classes that both occur are a state sequence (wake/sleep), and drawing them as a
    /// threshold curve would be just as wrong as the reverse.  With no track in hand — the
    /// pre-run case — a binary head is assumed to be a detector, which is what the
    /// overwhelming majority of two-class biosignal models are.
    pub fn presentation(&self, preds: Option<&super::Predictions>) -> Presentation {
        if let Some(p) = self.output.presentation { return p; }
        let binary = self.output.labels.len() == 2
            || (self.output.labels.is_empty() && self.output.dim == 2);
        if !binary { return Presentation::StateSequence; }
        match preds {
            Some(p) if !p.is_empty() && p.only_class().is_none() => Presentation::StateSequence,
            _ => Presentation::Detection,
        }
    }

    /// Rows contributed by groups that declare a fixed width.  A dynamic group counts 0,
    /// because how many rows it takes is not knowable until a recording is in hand — this
    /// is a capacity hint, not a contract.
    pub fn fixed_rows(&self) -> usize { self.groups.iter().filter_map(|g| g.count).sum() }

    /// Whether this manifest feeds the graph **one tensor per group** rather than a single
    /// concatenated block — true when the groups name their own ONNX inputs.
    pub fn is_multi_input(&self) -> bool {
        self.groups.iter().any(|g| !g.input_name.is_empty())
    }

    /// The pipeline to run, with a v1 manifest's implicit single stage made explicit.
    ///
    /// Synthesising here rather than at load keeps one shape for every consumer: the
    /// runner never asks "is this v1?", it just walks stages.  The legacy fields map
    /// directly — per-group `input_name`s become one binding each, an empty
    /// `input.input_name` means "the graph's first input", and `output_name` carries over.
    pub fn stages(&self) -> Vec<StageSpec> {
        if !self.stages.is_empty() {
            return self.stages.clone();
        }
        let inputs = if self.is_multi_input() {
            self.groups.iter().map(|g| InputBinding {
                name:  g.input_name.clone(),
                role:  InputRole::Data,
                dtype: BindDtype::F32,
                group: Some(g.name.clone()),
            }).collect()
        } else {
            vec![InputBinding { name:  self.input.input_name.clone(),
                                role:  InputRole::Data,
                                dtype: BindDtype::F32,
                                group: None }]
        };
        vec![StageSpec {
            id:   "model".into(),
            kind: StageKind::Windows {
                graph: GraphRef { file: String::new(), inputs,
                                  output: self.output.output_name.clone() },
            },
        }]
    }
}

impl GroupSpec {
    /// The channel names this group asks for by name, if any.
    pub fn names(&self) -> &[String] {
        match &self.select {
            ChannelSelect::Names { names }
            | ChannelSelect::NamesThenKinds { names, .. }
            | ChannelSelect::AnyOf { names, .. } => names,
            ChannelSelect::Kinds { .. } => &[],
        }
    }

    /// The channel kinds this group accepts, if any.
    pub fn kinds(&self) -> &[ChannelKind] {
        match &self.select {
            ChannelSelect::Kinds { kinds }
            | ChannelSelect::NamesThenKinds { kinds, .. }
            | ChannelSelect::AnyOf { kinds, .. } => kinds,
            ChannelSelect::Names { .. } => &[],
        }
    }

    /// Whether `names` is a set to test membership against rather than a row layout.
    /// The two selectors differ only here, and confusing them silently empties a group.
    pub fn names_are_a_set(&self) -> bool {
        matches!(self.select, ChannelSelect::AnyOf { .. })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A manifest exercising every enum variant, so the round-trip below is total.
    fn every_variant() -> ModelManifest {
        ModelManifest {
            version: MANIFEST_VERSION,
            name:    "kitchen-sink".into(),
            backend: ModelBackend::Onnx,
            input:   InputSpec {
                sfreq_hz: 200.0, window_s: 30.0, hop_s: 15.0, pad_last: true,
                patch: Some(PatchSecs { len_s: 5.0, hop_s: 5.0 }),
                resample: ResampleMethod::Linear,
                normalize: Normalize::Robust, clamp: Some(16.0), dtype: Dtype::F16,
                input_name: "x".into(),
                reference: ModelReference::Bipolar,
                prep: Some(PrepSpec {
                    bandpass_hz:  Some((Some(0.5), Some(45.0))),
                    filter_order: Some(4),
                    notch:        Some(NotchSpec::AutoMains { harmonics: true }),
                    notch_q:      Some(30.0),
                    unit:         Some("uV".into()),
                    filter_scope: FilterScope::Eeg,
                    window_norm:  Some(WindowNorm::QuantileAbs { q: 0.95, eps: 1e-8 }),
                }),
                qc_guidance: Some(QcGuidance {
                    warn_if_asr_applied:   true,
                    warn_if_ica_applied:   false,
                    repair_bad_channels:   true,
                    max_interpolated_frac: Some(0.2),
                }),
                segmentation: Segmentation::Sliding,
            },
            groups: vec![
                GroupSpec { name: "eeg".into(), count: Some(2), on_missing: OnMissing::Pad,
                            input_name: String::new(), optional: false,
                            select: ChannelSelect::Kinds { kinds: vec![ChannelKind::Eeg] } },
                GroupSpec { name: "motor".into(), count: Some(3), on_missing: OnMissing::Interpolate,
                            input_name: String::new(), optional: false,
                            select: ChannelSelect::Names { names: vec!["C3".into(), "Cz".into(), "C4".into()] } },
                GroupSpec { name: "eog".into(), count: Some(2), on_missing: OnMissing::Error,
                            input_name: String::new(), optional: false,
                            select: ChannelSelect::NamesThenKinds {
                                names: vec!["EOG-L".into()], kinds: vec![ChannelKind::Eog] } },
                GroupSpec { name: "resp".into(), count: None, on_missing: OnMissing::Error,
                            input_name: String::new(), optional: true,
                            select: ChannelSelect::AnyOf {
                                names: vec!["Airflow".into()], kinds: vec![ChannelKind::Resp] } },
            ],
            min_groups: Some(2),
            stages: vec![
                StageSpec { id: "encode".into(), kind: StageKind::PerGroup {
                    graph: GraphRef { file: "enc.onnx".into(), output: "embedding".into(),
                                      inputs: vec![
                        InputBinding { name: "x".into(), role: InputRole::Data,
                                       dtype: BindDtype::F32, group: None },
                        InputBinding { name: "mask".into(),
                                       role: InputRole::Mask { padding_is_true: true },
                                       dtype: BindDtype::Bool, group: None }] },
                    single_channel: Some(GraphRef {
                        file: "enc1.onnx".into(), output: String::new(),
                        inputs: vec![InputBinding { name: "x".into(), role: InputRole::Data,
                                                    dtype: BindDtype::F32, group: None }] }) } },
                StageSpec { id: "stage".into(), kind: StageKind::Sequence {
                    graph: GraphRef { file: "head.onnx".into(), output: "logits".into(),
                                      inputs: vec![
                        InputBinding { name: "x".into(), role: InputRole::Data,
                                       dtype: BindDtype::F32, group: None },
                        InputBinding { name: "mask".into(),
                                       role: InputRole::Mask { padding_is_true: true },
                                       dtype: BindDtype::F32, group: None }] } } },
            ],
            output: OutputSpec { kind: OutputKind::Probs, dim: 5, output_name: "y".into(),
                                 span_s: Some(5.0),
                                 presentation: Some(Presentation::StateSequence),
                                 labels: ["W", "N1", "N2", "N3", "REM"].iter().map(|s| s.to_string()).collect() },
            license:  Some("CC BY-NC 4.0".into()),
            source:   Some("https://example.invalid/model".into()),
            verified: Some(serde_json::json!({ "max_abs_error_vs_pytorch": { "enc": 1.0e-5 } })),
        }
    }

    /// Every variant survives a JSON round-trip unchanged.
    #[test]
    fn manifest_json_round_trips() {
        let m = every_variant();
        let json = serde_json::to_string_pretty(&m).expect("serialize");
        let back: ModelManifest = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(m, back);
        // The other two `Normalize`/`Dtype`/`OutputKind` spellings too.
        for (n, d, k) in [(Normalize::Off, Dtype::F32, OutputKind::Logits),
                          (Normalize::ZScore, Dtype::F32, OutputKind::Regression),
                          (Normalize::Off, Dtype::F16, OutputKind::Embedding)] {
            let mut m = every_variant();
            m.input.normalize = n; m.input.dtype = d; m.output.kind = k;
            let back: ModelManifest = serde_json::from_str(&serde_json::to_string(&m).unwrap()).unwrap();
            assert_eq!(m, back, "{n:?}/{d:?}/{k:?}");
        }
        // Python backend round-trips cleanly.
        let mut py = every_variant();
        py.backend = ModelBackend::Python { script: "predict.py".into(), python: None, persistent: true };
        let py_json = serde_json::to_string(&py).unwrap();
        assert!(py_json.contains("\"Python\""));
        let py_back: ModelManifest = serde_json::from_str(&py_json).unwrap();
        assert_eq!(py, py_back);
        assert!(py_back.is_python());
        assert_eq!(py_back.backend_label(), "Python");
    }

    /// A hand-written manifest — the wire format a user actually authors — parses to the
    /// expected value.  Round-tripping alone would not catch a field rename; this does.
    #[test]
    fn manifest_deserializes_from_literal_json() {
        let json = r#"{
            "version": 1,
            "name": "tiny",
            "input": {
                "sfreq_hz": 100.0, "window_s": 2.0, "hop_s": 1.0, "pad_last": false,
                "patch": null, "normalize": "ZScore", "clamp": 16.0, "dtype": "F32"
            },
            "groups": [
                { "name": "eeg", "count": 2,
                  "select": { "Kinds": { "kinds": ["Eeg"] } }, "on_missing": "Pad" }
            ],
            "output": { "kind": "Logits", "dim": 2, "labels": ["rest", "move"] }
        }"#;
        let m: ModelManifest = serde_json::from_str(json).expect("parse authored manifest");
        assert_eq!(m.name, "tiny");
        assert_eq!(m.input.sfreq_hz, 100.0);
        assert_eq!(m.input.normalize, Normalize::ZScore);
        assert_eq!(m.input.dtype, Dtype::F32);
        assert_eq!(m.fixed_rows(), 2);
        assert_eq!(m.groups[0].kinds(), &[ChannelKind::Eeg]);
        assert!(m.groups[0].names().is_empty());
        assert_eq!(m.output.labels, vec!["rest".to_string(), "move".to_string()]);

        // A v1 literal — written before stages, resamplers or sub-window spans existed —
        // still loads, and every v2 field takes the meaning v1 implied.  This is the whole
        // reason they are `#[serde(default)]` rather than a breaking bump.
        assert_eq!(m.version, 1, "the file says 1 and must stay 1");
        assert_eq!(m.input.input_name,   "");
        assert_eq!(m.output.output_name, "");
        assert_eq!(m.input.resample, ResampleMethod::Polyphase);
        assert_eq!(m.output.span_s, None, "one prediction per window");
        assert!(!m.is_multi_input());
        assert_eq!(m.groups[0].count, Some(2), "a bare integer count still means fixed");
    }

    /// A v1 manifest names no stages, and must still present as a one-stage pipeline so
    /// the runner has a single shape to walk.  The legacy graph-name fields carry over.
    #[test]
    fn v1_manifest_synthesises_a_single_stage() {
        let mut m = every_variant();
        m.stages = Vec::new();
        m.input.input_name  = "signal".into();
        m.output.output_name = "scores".into();

        let stages = m.stages();
        assert_eq!(stages.len(), 1);
        let StageKind::Windows { graph } = &stages[0].kind else {
            panic!("a v1 manifest is a per-window graph, got {:?}", stages[0].kind)
        };
        assert_eq!(graph.output, "scores");
        assert_eq!(graph.inputs.len(), 1, "one concatenated tensor");
        assert_eq!(graph.inputs[0].name, "signal");
        assert_eq!(graph.inputs[0].group, None, "not a per-group binding");
        assert!(matches!(graph.inputs[0].role, InputRole::Data));
    }

    /// The v1 *multimodal* shape — every group naming its own graph input — becomes one
    /// stage with one binding per group, not one stage per group.  They are different
    /// call patterns and conflating them would feed the graph a quarter of its inputs.
    #[test]
    fn v1_multi_input_becomes_one_stage_with_a_binding_per_group() {
        let mut m = every_variant();
        m.stages = Vec::new();
        for (i, g) in m.groups.iter_mut().enumerate() { g.input_name = format!("in{i}"); }

        let stages = m.stages();
        assert_eq!(stages.len(), 1, "one call, several inputs");
        let StageKind::Windows { graph } = &stages[0].kind else { panic!("expected Windows") };
        assert_eq!(graph.inputs.len(), m.groups.len());
        assert_eq!(graph.inputs.iter().map(|b| b.name.as_str()).collect::<Vec<_>>(),
                   vec!["in0", "in1", "in2", "in3"]);
        assert_eq!(graph.inputs[0].group.as_deref(), Some("eeg"));
    }

    /// An explicit pipeline is returned as authored — `stages()` only ever *adds* the
    /// implicit v1 stage, it never rewrites a real one.
    #[test]
    fn explicit_stages_are_returned_unchanged() {
        let m = every_variant();
        assert_eq!(m.stages(), m.stages);
        assert_eq!(m.stages().len(), 2);
        assert!(matches!(m.stages[0].kind, StageKind::PerGroup { .. }));
        assert!(matches!(m.stages[1].kind, StageKind::Sequence { .. }));
    }

    /// A dynamic group contributes no rows to the static width, and `AnyOf` reads as a
    /// name set rather than a row layout.  Both are the difference between "10 padded
    /// rows" and "however many channels this recording has".
    #[test]
    fn dynamic_groups_and_name_sets() {
        let m = every_variant();
        assert_eq!(m.fixed_rows(), 2 + 3 + 2, "the dynamic group adds nothing");
        let resp = m.groups.iter().find(|g| g.name == "resp").unwrap();
        assert_eq!(resp.count, None);
        assert!(resp.names_are_a_set());
        assert_eq!(resp.names(), &["Airflow".to_string()]);
        assert_eq!(resp.kinds(), &[ChannelKind::Resp]);
        // The positional selector must NOT claim to be a set — they read identically at
        // the call site and mean opposite things.
        assert!(!m.groups[2].names_are_a_set(), "NamesThenKinds is positional");
    }

    /// Naming an input on *every* group is the multimodal shape; the flag reports it.
    #[test]
    fn per_group_inputs_mark_a_multi_input_manifest() {
        let mut m = every_variant();
        assert!(!m.is_multi_input(), "no group names an input yet");
        for (i, g) in m.groups.iter_mut().enumerate() { g.input_name = format!("in{i}"); }
        assert!(m.is_multi_input());
        let back: ModelManifest = serde_json::from_str(&serde_json::to_string(&m).unwrap()).unwrap();
        assert_eq!(back, m);
    }

    /// The real two-stage wire format, as `scripts/export_sleepfm.py` emits it — trimmed
    /// to two aliases per group but otherwise byte-for-byte what that script writes.
    ///
    /// Embedded rather than read from `models/`, which is generated and gitignored: this
    /// has to fail in CI if the Rust format and the exporter ever drift apart, and a test
    /// that silently skips when a file is absent would not.
    #[test]
    fn the_exported_pipeline_manifest_parses() {
        let json = r#"{
          "version": 2,
          "name": "SleepFM-clinical sleep staging",
          "input": {
            "sfreq_hz": 128, "window_s": 300, "hop_s": 300, "pad_last": false,
            "patch": null, "resample": "Linear", "normalize": "ZScore",
            "clamp": null, "dtype": "F32", "input_name": ""
          },
          "groups": [
            { "name": "BAS", "count": null,
              "select": { "AnyOf": { "names": ["C3", "C3-A2"], "kinds": ["Eeg", "Eog"] } },
              "on_missing": "Error", "input_name": "" },
            { "name": "EKG", "count": null,
              "select": { "AnyOf": { "names": ["ECG", "EKG"], "kinds": ["Ecg"] } },
              "on_missing": "Error", "input_name": "" }
          ],
          "stages": [
            { "id": "encode", "kind": { "PerGroup": {
                "graph": { "file": "encoder.onnx", "output": "embedding", "inputs": [
                  { "name": "x", "role": "Data", "dtype": "F32", "group": null },
                  { "name": "mask", "role": { "Mask": { "padding_is_true": true } },
                    "dtype": "Bool", "group": null } ] },
                "single_channel": { "file": "encoder_1ch.onnx", "output": "embedding",
                  "inputs": [
                  { "name": "x", "role": "Data", "dtype": "F32", "group": null } ] } } } },
            { "id": "stage", "kind": { "Sequence": {
                "graph": { "file": "staging.onnx", "output": "logits", "inputs": [
                  { "name": "x", "role": "Data", "dtype": "F32", "group": null },
                  { "name": "mask", "role": { "Mask": { "padding_is_true": true } },
                    "dtype": "F32", "group": null } ] } } } }
          ],
          "output": { "kind": "Logits", "dim": 5,
                      "labels": ["Wake", "N1", "N2", "N3", "REM"],
                      "output_name": "logits", "span_s": 5.0 },
          "_license": "CC BY-NC 4.0 — non-commercial use only"
        }"#;
        let m: ModelManifest = serde_json::from_str(json).expect("parse the exported manifest");

        assert_eq!(m.version, MANIFEST_VERSION);
        assert_eq!(m.input.resample, ResampleMethod::Linear);
        assert_eq!(m.input.clamp, None, "upstream does not clamp");
        // The 5 s tokenisation happens *inside* the encoder, so the tensor must stay 3-D;
        // a patch here would hand the graph a shape it does not accept.
        assert_eq!(m.input.patch, None);
        assert_eq!(m.output.span_s, Some(5.0), "one prediction per 5 s token");
        assert_eq!(m.output.labels.len(), 5);

        // Dynamic, set-selected groups that refuse rather than pad.
        assert!(m.groups.iter().all(|g| g.count.is_none() && g.names_are_a_set()
                                        && g.on_missing == OnMissing::Error));

        let stages = m.stages();
        assert_eq!(stages.len(), 2);
        let StageKind::PerGroup { graph, single_channel } = &stages[0].kind
            else { panic!("stage 0 runs per group") };
        assert_eq!(graph.file, "encoder.onnx");
        assert_eq!(graph.inputs[1].dtype, BindDtype::Bool, "the encoder mask is bool");
        assert_eq!(graph.inputs[1].role, InputRole::Mask { padding_is_true: true });
        // The single-channel export drops the mask entirely — its branch never reads it.
        let single = single_channel.as_ref().expect("a one-channel graph is provided");
        assert_eq!(single.inputs.len(), 1);
        assert_eq!(single.inputs[0].name, "x");

        let StageKind::Sequence { graph } = &stages[1].kind
            else { panic!("stage 1 runs once over the whole recording") };
        assert_eq!(graph.file, "staging.onnx");
        assert_eq!(graph.output, "logits");
        // Same mask, different element type — the reason bindings carry a dtype at all.
        assert_eq!(graph.inputs[1].dtype, BindDtype::F32, "the staging mask is float32");

        // Unknown keys (the `_`-prefixed provenance the exporter writes) are ignored, not
        // fatal — a manifest may carry notes for humans.
        assert!(serde_json::from_str::<ModelManifest>(
            &json.replace("\"_license\"", "\"_whatever\"")).is_ok());
    }

    /// Channel kinds and dtypes serialise as their bare variant names — the tags a
    /// manifest author writes by hand.
    #[test]
    fn channel_kind_serde_tags_are_variant_names() {
        let s = |k: ChannelKind| serde_json::to_string(&k).unwrap();
        assert_eq!(s(ChannelKind::Eeg),  "\"Eeg\"");
        assert_eq!(s(ChannelKind::Eog),  "\"Eog\"");
        assert_eq!(s(ChannelKind::Spo2), "\"Spo2\"");
        assert_eq!(s(ChannelKind::Misc), "\"Misc\"");
        assert_eq!(serde_json::from_str::<ChannelKind>("\"Ecg\"").unwrap(), ChannelKind::Ecg);
        assert_eq!(serde_json::to_string(&Dtype::F16).unwrap(), "\"F16\"");
    }

    /// `names()`/`kinds()` read the right half of each selector.
    #[test]
    fn selector_accessors_split_names_and_kinds() {
        let g = &every_variant().groups[2]; // NamesThenKinds
        assert_eq!(g.names(), &["EOG-L".to_string()]);
        assert_eq!(g.kinds(), &[ChannelKind::Eog]);
    }

    /// Legacy v2 JSON omitting Step 2 fields (`reference`, `min_groups`, `optional`) still
    /// deserializes cleanly with safe defaults.
    #[test]
    fn legacy_v2_json_defaults_smart_fit_fields() {
        let json = r#"{
            "version": 2,
            "name": "legacy-v2",
            "input": {
                "sfreq_hz": 128.0, "window_s": 30.0, "hop_s": 30.0, "pad_last": false,
                "patch": null, "normalize": "Off", "clamp": null, "dtype": "F32"
            },
            "groups": [{
                "name": "eeg", "count": null,
                "select": { "Kinds": { "kinds": ["Eeg"] } },
                "on_missing": "Error"
            }],
            "output": { "kind": "Logits", "dim": 2, "labels": ["A", "B"] }
        }"#;
        let m: ModelManifest = serde_json::from_str(json).expect("legacy v2 parses");
        assert_eq!(m.input.reference, ModelReference::Any);
        assert_eq!(m.input.prep, None);
        assert_eq!(m.input.qc_guidance, None);
        assert_eq!(m.min_groups, None);
        assert!(!m.groups[0].optional);
        assert_eq!(m.input.segmentation, Segmentation::Sliding);
    }

    #[test]
    fn wave1_input_roles_and_triggered_segmentation_round_trip() {
        let mut kind_map = std::collections::BTreeMap::new();
        kind_map.insert("Eeg".to_string(), 0);
        kind_map.insert("Eog".to_string(), 1);
        let mut m = ModelManifest {
            name: "FoundationTest".into(),
            ..Default::default()
        };
        m.input.segmentation = Segmentation::Triggered {
            labels:     vec!["Target".into(), "Standard".into()],
            tmin_s:     -0.2,
            tmax_s:     0.8,
            baseline_s: Some((-0.2, 0.0)),
        };
        m.stages = vec![StageSpec {
            id: "enc".into(),
            kind: StageKind::Windows {
                graph: GraphRef {
                    file: "encoder.onnx".into(),
                    inputs: vec![
                        InputBinding { name: "x".into(), role: InputRole::Data, dtype: BindDtype::F32, group: None },
                        InputBinding {
                            name: "coords".into(),
                            role: InputRole::Coords {
                                frame: CoordFrame::Millimeters,
                                bipolar: BipolarCoordRule::Midpoint,
                                unbatched: false,
                            },
                            dtype: BindDtype::F32,
                            group: None,
                        },
                        InputBinding {
                            name: "ch_ids".into(),
                            role: InputRole::VocabIds {
                                vocab: vec!["UNK".into(), "C3".into(), "C4".into()],
                                unknown_id: 0,
                                unbatched: true,
                            },
                            dtype: BindDtype::I64,
                            group: None,
                        },
                        InputBinding {
                            name: "kinds".into(),
                            role: InputRole::ChannelKind { map: kind_map, default_id: 9, unbatched: true },
                            dtype: BindDtype::I64,
                            group: None,
                        },
                    ],
                    output: "embedding".into(),
                },
            },
        }];
        m.output.kind = OutputKind::Embedding;
        m.output.dim = 200;

        let json = serde_json::to_string_pretty(&m).expect("serialize");
        let back: ModelManifest = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back, m);
        assert!(back.is_embedding());
    }

    #[test]
    fn wave1_exporter_print_manifest_outputs_parse_as_valid_manifests() {
        let py = if cfg!(windows) { "python" } else { "python3" };
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        for script in [
            "scripts/export_robustsleepnet.py",
            "scripts/export_cbramod.py",
            "scripts/export_labram.py",
        ] {
            let out = std::process::Command::new(py)
                .args(["-B"])
                .arg(root.join(script))
                .arg("--print-manifest")
                .output()
                .unwrap_or_else(|e| panic!("failed to run {script}: {e}"));
            assert!(
                out.status.success(),
                "{script} --print-manifest failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            let stdout = String::from_utf8(out.stdout).expect("utf-8 manifest");
            let parsed: ModelManifest = serde_json::from_str(&stdout)
                .unwrap_or_else(|e| panic!("{script} emitted invalid ModelManifest: {e}\n{stdout}"));
            assert_eq!(parsed.version, MANIFEST_VERSION);
            assert!(!parsed.stages.is_empty());
        }
    }
}
