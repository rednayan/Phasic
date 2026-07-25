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

use std::ops::Range;

use crate::dsp::{self, Normalize};
use crate::signal::ChannelKind;
use super::manifest::{GroupSpec, ModelManifest, OnMissing, MANIFEST_VERSION};
use super::{f16_to_f32, window, window_starts, Dtype, PatchSpec, Tensor, TensorData, WindowSpec};

/// One borrowed channel of a recording — the pure input to the tensorizer.  Borrowed so
/// a caller can hand over an `io::ExportData` (via `ExportData::channel_refs`) without
/// copying a night of PSG.
pub struct ChannelRef<'a> {
    pub name:    &'a str,
    pub kind:    ChannelKind,
    pub samples: &'a [f32],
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

/// Model-front-end preparation the edit chain has already applied to these samples.
///
/// This exists because `io::bake` can *also* resample and normalize (from `Preprocess`),
/// so without a declaration a caller could silently apply both: 250→128 Hz in `bake` then
/// 128→200 Hz here is two independent anti-alias FIRs, and normalizing already-normalized
/// samples is completely invisible in the data.  The rate is at least observable via
/// [`Recording::sfreq`]; the normalization is not, which is what makes this token
/// load-bearing.  Default is "nothing applied".
#[derive(Clone, Copy, PartialEq, Default, Debug)]
pub struct Applied {
    pub resampled: bool,
    pub normalize: Normalize,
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
    /// `Some(source_rate)` when [`TensorPlan::run`] must resample; `None` when the
    /// recording is already at the target rate.
    resample_from:   Option<f32>,
    /// Which resampler to use — the manifest's, so a model trained on a specific
    /// preprocessing chain is fed by that chain and not merely a better one.
    resample_method: dsp::ResampleMethod,
    /// Normalization still to apply — [`Normalize::Off`] when the edit chain already did it.
    normalize:       Normalize,
    /// Clamp bound; `None` = no clamping, realised as an infinite bound so the clamp is a
    /// true identity rather than a silent truncation.
    clamp:           Option<f32>,
    window:          WindowSpec,
    patch:           Option<PatchSpec>,
    dtype:           Dtype,
    /// One entry per tensor row: the source channel feeding it, or `None` for padding.
    /// A source channel appears at most once, so `run` prepares each exactly once.
    rows:            Vec<Option<usize>>,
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

    /// Which source channel feeds each tensor row; `None` is a zero-padded row.
    ///
    /// The resolved channel map, in other words — what makes "never a silent substitution"
    /// something a user can check rather than something we assert.  [`ModelInput::row_source`]
    /// carries the same thing by name once a tensor exists; this is the version available
    /// straight from a compile, including a *dry* one, so the pane can show the map before
    /// anything has been decoded.
    pub fn rows(&self) -> &[Option<usize>] { &self.rows }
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
    /// Group name → contiguous row range, in manifest order.  A multi-input ONNX graph
    /// slices axis 1 with these.
    pub groups:       Vec<(String, Range<usize>)>,
    /// Each window's start index **on the resampled grid**; `len == n`.
    pub starts:       Vec<usize>,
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
        let take = |get: &dyn Fn(usize) -> f32| -> Vec<f32> {
            let mut v = Vec::with_capacity(self.n * rows.len() * inner);
            for w in 0..self.n {
                for r in rows.clone() {
                    let base = (w * c + r) * inner;
                    v.extend((0..inner).map(|k| get(base + k)));
                }
            }
            v
        };
        let data = match &self.tensor.data {
            TensorData::F32(src) => TensorData::F32(take(&|i| src[i])),
            // Re-cast rather than reinterpret: `take` works in f32, and the bits round-trip
            // exactly because they came from an f16 in the first place.
            TensorData::F16(src) => TensorData::F16(
                take(&|i| f16_to_f32(src[i])).into_iter().map(super::f16_bits).collect()),
        };
        Some(Tensor { shape: out_shape, data })
    }

    /// Window `i`'s nominal span in the recording, in seconds — the epoch a prediction
    /// belongs to.  Nominal, so a zero-padded trailing window still reports a full-length
    /// span; [`Self::valid_len`] says how much of it was real.
    pub fn window_span_s(&self, i: usize) -> (f64, f64) {
        let sf = self.sfreq as f64;
        let start = self.starts.get(i).copied().unwrap_or(0) as f64 / sf;
        let len = self.tensor.shape.get(2).copied().unwrap_or(0);
        // Patched tensors carry the window length across the last two axes.
        let len = match self.tensor.shape.len() {
            4 => len * self.tensor.shape[3],
            _ => len,
        };
        (start, start + len as f64 / sf)
    }
}

/// Compile `manifest` against `rec` and run it — the common path.  See
/// [`ModelManifest::compile`] when you want to inspect the plan first.
pub fn tensorize(rec: &Recording<'_>, manifest: &ModelManifest)
    -> Result<ModelInput, ContractError>
{
    Ok(manifest.compile(rec)?.run(rec))
}

/// Normalise a channel name for matching: lowercase, and split on anything that is not
/// alphanumeric.  `"EEG C3-M2"` → `["eeg", "c3", "m2"]`, so a manifest asking for `"C3"`
/// finds it.  Deliberately *not* `topo`'s electrode matcher, which knows the 10-20 name
/// set and would reject anything outside it.
fn name_tokens(name: &str) -> Vec<String> {
    name.split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_ascii_lowercase())
        .collect()
}

/// The whole name, normalised — used for an exact match before falling back to tokens, so
/// a channel literally called `"M2"` wins over the `"M2"` inside `"EEG C3-M2"`.
fn name_key(name: &str) -> String {
    name.chars().filter(|c| c.is_alphanumeric()).collect::<String>().to_ascii_lowercase()
}

impl ModelManifest {
    /// Validate this contract against a recording and resolve every tensor row.
    ///
    /// Returns a [`TensorPlan`] — whose [`run`](TensorPlan::run) cannot fail — or the one
    /// specific reason the recording cannot feed this model.
    pub fn compile(&self, rec: &Recording<'_>) -> Result<TensorPlan, ContractError> {
        if self.version > MANIFEST_VERSION {
            return Err(ContractError::UnsupportedVersion {
                found: self.version, supported: MANIFEST_VERSION });
        }
        let inp = &self.input;
        let bad = |what, detail: String| ContractError::BadSpec { what, detail };
        // `<= 0 || NaN` rather than `!(x > 0)`: a NaN in a hand-edited manifest must be
        // rejected here, not turned into a zero-length window downstream.
        let unset = |x: f64| x <= 0.0 || x.is_nan();
        if unset(inp.sfreq_hz as f64) {
            return Err(bad("sfreq_hz", format!("must be > 0, got {}", inp.sfreq_hz)));
        }
        if unset(inp.window_s) {
            return Err(bad("window_s", format!("must be > 0, got {}", inp.window_s)));
        }
        if unset(inp.hop_s) {
            return Err(bad("hop_s", format!("must be > 0, got {}", inp.hop_s)));
        }
        if self.groups.is_empty() {
            return Err(bad("groups", "a manifest needs at least one channel group".into()));
        }
        for g in &self.groups {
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
        // Per-group ONNX inputs are all-or-nothing: a half-named manifest would leave us
        // guessing whether the unnamed groups belong to a shared tensor or were forgotten.
        if self.is_multi_input() {
            let unnamed: Vec<&str> = self.groups.iter()
                .filter(|g| g.input_name.is_empty()).map(|g| g.name.as_str()).collect();
            if !unnamed.is_empty() {
                return Err(bad("input_name", format!(
                    "some groups name an ONNX input and these do not: {}",
                    unnamed.join(", "))));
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
            Some(rec.sfreq)
        };

        // ── Normalization.  Unlike the rate this is not observable in the samples, so we
        //    trust `applied` and refuse a conflicting second pass. ──
        let normalize = match (rec.applied.normalize, inp.normalize) {
            (b, w) if b == w => {
                if w.is_on() { adaptations.push(Adaptation::NormalizeSkipped { mode: w }); }
                Normalize::Off
            }
            (Normalize::Off, w) => {
                if w.is_on() { adaptations.push(Adaptation::Normalized { mode: w, clamp: inp.clamp }); }
                w
            }
            (b, w) => return Err(ContractError::NormalizeConflict { baked: b, wants: w }),
        };

        // ── Rows.  Groups are resolved in order and a channel is claimed by the first
        //    group that takes it, so overlapping kind sets stay deterministic. ──
        //
        // But **a name beats a kind, whichever group asked first**.  Reserving the
        // named channels up front is what makes that true: a group's kind fallback is
        // a guess ("this is µV, so probably EEG"), while another group naming the same
        // channel is a statement of fact.  Without this, group order decides — a chin
        // EMG trace declared in µV is inferred as EEG, and a brain-signal group listed
        // first swallows it before the EMG group is even consulted.
        let reserved = reserve_by_name(&self.groups, rec);
        let mut claimed = vec![false; rec.channels.len()];
        let mut rows: Vec<Option<usize>> = Vec::with_capacity(self.fixed_rows());
        let mut groups = Vec::with_capacity(self.groups.len());
        for (gi, g) in self.groups.iter().enumerate() {
            let start = rows.len();
            let picks = select_group(g, gi, &reserved, rec, &mut claimed, &mut adaptations)?;
            rows.extend(picks);
            groups.push((g.name.clone(), start..rows.len()));
        }

        // ── Length.  `resampled_len` is exact, so this can never disagree with `run`. ──
        let len = (inp.window_s * sf as f64).round().max(1.0) as usize;
        let hop = (inp.hop_s * sf as f64).round().max(1.0) as usize;
        let src_total = rec.n_samples;
        let total = match resample_from {
            Some(from) => dsp::resampled_len_with(src_total, from as f64, sf as f64, inp.resample),
            None       => src_total,
        };
        if total < len && !inp.pad_last {
            return Err(ContractError::TooShort { samples: total, needs: len });
        }

        let patch = match inp.patch {
            Some(p) => {
                let plen = (p.len_s * sf as f64).round().max(1.0) as usize;
                let phop = (p.hop_s * sf as f64).round().max(1.0) as usize;
                if plen > len {
                    return Err(bad("patch", format!(
                        "patch of {plen} sample(s) does not fit a {len}-sample window")));
                }
                Some(PatchSpec { len: plen, hop: phop })
            }
            None => None,
        };

        Ok(TensorPlan {
            sfreq: sf, resample_from, resample_method: inp.resample, normalize, clamp: inp.clamp,
            window: WindowSpec { len, hop, pad_last: inp.pad_last },
            patch, dtype: inp.dtype, rows, groups, adaptations,
        })
    }
}

/// Resolve one group's rows against the unclaimed channels, recording any adaptation and
/// enforcing its [`OnMissing`] policy.
fn select_group(
    g:           &GroupSpec,
    gi:          usize,
    reserved:    &[Option<usize>],
    rec:         &Recording<'_>,
    claimed:     &mut [bool],
    adaptations: &mut Vec<Adaptation>,
) -> Result<Vec<Option<usize>>, ContractError> {
    match g.count {
        Some(n) => select_fixed(g, n, gi, reserved, rec, claimed, adaptations),
        None    => select_dynamic(g, gi, reserved, rec, claimed),
    }
}

/// Which group, if any, names each channel outright — index into `groups`.
///
/// Computed before any group is resolved so that naming a channel reserves it *globally*,
/// not merely against groups that happen to come later.  First namer wins, which keeps
/// the existing "earlier group takes it" rule for the genuinely ambiguous case where two
/// groups both name the same channel.
fn reserve_by_name(groups: &[GroupSpec], rec: &Recording<'_>) -> Vec<Option<usize>> {
    let mut reserved = vec![None; rec.channels.len()];
    for (gi, g) in groups.iter().enumerate() {
        if g.names().is_empty() {
            continue;
        }
        let keys: std::collections::HashSet<String> =
            g.names().iter().map(|n| name_key(n)).collect();
        for (i, ch) in rec.channels.iter().enumerate() {
            if reserved[i].is_none() && in_name_set(ch.name, &keys) {
                reserved[i] = Some(gi);
            }
        }
    }
    reserved
}

/// A dynamically sized group: take **every** channel it matches and let that be its width.
///
/// This is the faithful shape for a set-based encoder, whose channel axis is genuinely
/// variable — the reference pads only to a *batch* maximum, and within one recording every
/// window has the same channels, so nothing is padded at all.  The consequence worth
/// stating: [`ModelInput::channel_mask`] is all-true here, and a model's mask input is
/// therefore all "real".
fn select_dynamic(
    g:        &GroupSpec,
    gi:       usize,
    reserved: &[Option<usize>],
    rec:      &Recording<'_>,
    claimed:  &mut [bool],
) -> Result<Vec<Option<usize>>, ContractError> {
    let mut picks: Vec<usize> = Vec::new();

    // Positional selectors keep manifest order for their named channels (a row layout);
    // `AnyOf` is a membership test, so it follows recording order like kinds do.
    if !g.names_are_a_set() {
        for want in g.names() {
            if let Some(i) = find_named(want, rec, claimed) {
                claimed[i] = true;
                picks.push(i);
            }
        }
    }
    for i in matched_in_recording_order(g, gi, reserved, rec, claimed) {
        claimed[i] = true;
        picks.push(i);
    }

    if picks.is_empty() {
        return Err(ContractError::EmptyGroup {
            group: g.name.clone(), kinds: g.kinds().to_vec(), named: g.names().len() });
    }
    Ok(picks.into_iter().map(Some).collect())
}

/// Unclaimed channels this group accepts, in **recording** order.
///
/// Name membership was settled up front by [`reserve_by_name`], so all that is left here
/// is to honour those reservations and fall back to kinds for whatever no group named.
/// Positional name selectors handle their own ordering in the caller, since it comes from
/// the manifest rather than the recording.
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
            // Named by this group — take it regardless of what its kind was inferred as.
            Some(owner) if owner == gi => true,
            // Named by a *different* group: leave it alone.  This is the case a kind
            // fallback would otherwise steal.
            Some(_) => false,
            // Unnamed anywhere: the kind fallback is all we have to go on.
            None => kinds.contains(&rec.channels[i].kind),
        })
        .collect()
}

/// Whether a channel's name is in an alias set.  Mirrors [`find_named`]'s two tiers —
/// whole normalised name first, then any token — so `"C3-A2"` and `"EEG C3-M2"` both match
/// a set containing `"C3"`, exactly as they would match it by name.
fn in_name_set(name: &str, keys: &std::collections::HashSet<String>) -> bool {
    if keys.is_empty() {
        return false;
    }
    // A set, not a list: an alias table runs to hundreds of entries and is tested against
    // every channel in the recording.
    keys.contains(&name_key(name)) || name_tokens(name).iter().any(|t| keys.contains(t))
}

/// A fixed-width group: `count` rows, filled per the selector and then per `on_missing`.
#[allow(clippy::too_many_arguments)]
fn select_fixed(
    g:           &GroupSpec,
    count:       usize,
    gi:          usize,
    reserved:    &[Option<usize>],
    rec:         &Recording<'_>,
    claimed:     &mut [bool],
    adaptations: &mut Vec<Adaptation>,
) -> Result<Vec<Option<usize>>, ContractError> {
    // A name *set* is not a row layout: fill from whatever matched, in recording order,
    // up to the declared width.
    if g.names_are_a_set() {
        let all = matched_in_recording_order(g, gi, reserved, rec, claimed);
        let take = all.len().min(count);
        for &i in &all[..take] {
            claimed[i] = true;
        }
        let mut picks: Vec<Option<usize>> = vec![None; count];
        for (slot, &i) in picks.iter_mut().zip(&all[..take]) {
            *slot = Some(i);
        }
        if all.len() > count {
            adaptations.push(Adaptation::Truncated {
                group: g.name.clone(), found: all.len(), target: count,
                dropped: all[take..].iter().map(|&i| rec.channels[i].name.to_string()).collect() });
        }
        return finish_fixed(g, count, picks, Vec::new(), adaptations);
    }

    let mut picks: Vec<Option<usize>> = vec![None; count];
    let mut missing_named: Vec<String> = Vec::new();

    // Named channels first, in manifest order — the row a model was trained on.  These
    // rows are *reserved*: a name that isn't in the recording leaves its row empty rather
    // than letting some other channel of the right kind slide into it.  Substituting O1
    // for a missing C3 is exactly the silent error a name selector exists to prevent.
    let named = g.names().len().min(count);
    for (slot, want) in g.names().iter().take(count).enumerate() {
        match find_named(want, rec, claimed) {
            Some(i) => { claimed[i] = true; picks[slot] = Some(i); }
            None    => missing_named.push(want.clone()),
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
        if slot.is_some() { continue; }
        match fill.next() {
            Some(i) => { claimed[i] = true; *slot = Some(i); }
            None    => break,
        }
    }

    // More matched than there were rows: report what this group did not take.  They stay
    // unclaimed, so a later group may still use them.
    let left_over: Vec<String> = fill.map(|i| rec.channels[i].name.to_string()).collect();
    if !left_over.is_empty() {
        adaptations.push(Adaptation::Truncated {
            group:  g.name.clone(),
            found:  matched_by_kind.len(),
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
    picks:         Vec<Option<usize>>,
    missing_named: Vec<String>,
    adaptations:   &mut Vec<Adaptation>,
) -> Result<Vec<Option<usize>>, ContractError> {
    let found = picks.iter().filter(|p| p.is_some()).count();
    if found < count {
        match g.on_missing {
            OnMissing::Error if !missing_named.is_empty() =>
                return Err(ContractError::MissingNamed {
                    group: g.name.clone(), missing: missing_named }),
            OnMissing::Error =>
                return Err(ContractError::MissingChannels {
                    group: g.name.clone(), wants: count, found, kinds: g.kinds().to_vec() }),
            // Only a policy that would actually *fire* is rejected — a manifest asking for
            // interpolation is perfectly valid on a recording that has every channel.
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
/// match (`"M2"` → the channel called `M2`) before a token match (`"M2"` → `"EEG C3-M2"`),
/// so a specific channel is never stolen by a compound name.
fn find_named(want: &str, rec: &Recording<'_>, claimed: &[bool]) -> Option<usize> {
    let key = name_key(want);
    let free = |i: &usize| !claimed[*i];
    (0..rec.channels.len()).filter(free)
        .find(|&i| name_key(rec.channels[i].name) == key)
        .or_else(|| (0..rec.channels.len()).filter(free)
            .find(|&i| name_tokens(rec.channels[i].name).contains(&key)))
}

impl TensorPlan {
    /// Build the tensor.  Total by construction: [`ModelManifest::compile`] already
    /// resolved every row and rejected every contract this recording cannot satisfy.
    pub fn run(&self, rec: &Recording<'_>) -> ModelInput {
        // Prepare each row's samples: resample, then normalize (bake's order).  A padding
        // row is filled after we know the real length, below.
        let prepared: Vec<Option<Vec<f32>>> = self.rows.iter().map(|src| {
            let ch = rec.channels.get((*src)?)?;
            let mut s: Vec<f32> = match self.resample_from {
                Some(from) => {
                    let x: Vec<f64> = ch.samples.iter().map(|&v| v as f64).collect();
                    dsp::resample_with(&x, from as f64, self.sfreq as f64, self.resample_method)
                        .into_iter().map(|v| v as f32).collect()
                }
                None => ch.samples.to_vec(),
            };
            // No clamp bound → an infinite one, which `clamp` applies as an identity.
            dsp::normalize::apply(&mut s, self.normalize, self.clamp.unwrap_or(f32::INFINITY));
            Some(s)
        }).collect();

        // Padding rows are sized from the *widest real row*, not from the first row of
        // their own group.  That is what lets a group with zero matching channels still
        // occupy full-width zero rows instead of collapsing the tensor's time axis.
        let t = prepared.iter().flatten().map(Vec::len).max().unwrap_or(0);
        let signal: Vec<Vec<f32>> = prepared.into_iter()
            .map(|p| p.unwrap_or_else(|| vec![0.0; t]))
            .collect();

        let w = window(&signal, self.window, self.patch, self.dtype);
        let starts = window_starts(t, self.window);

        ModelInput {
            tensor:       w.tensor,
            n:            w.n,
            valid_len:    w.valid_len,
            channel_mask: self.rows.iter().map(Option::is_some).collect(),
            row_source:   self.rows.iter()
                              .map(|r| r.map(|i| rec.channels[i].name.to_string()))
                              .collect(),
            groups:       self.groups.clone(),
            starts,
            sfreq:        self.sfreq,
            adaptations:  self.adaptations.clone(),
        }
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
            (0..self.names.len()).map(|i| ChannelRef {
                name: &self.names[i], kind: self.kinds[i], samples: &self.data[i],
            }).collect()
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
            input:   InputSpec { sfreq_hz: sfreq, window_s, hop_s, pad_last: false,
                                 patch: None, normalize: Normalize::Off, clamp: Some(16.0),
                                 dtype: Dtype::F32, input_name: String::new(),
                                 ..InputSpec::default() },
            groups,
            stages:  Vec::new(),
            output:  OutputSpec { kind: OutputKind::Logits, dim: 0, labels: Vec::new(),
                                  output_name: String::new(), span_s: None, presentation: None },
            license: None, source: None, verified: None,
        }
    }

    fn group(name: &str, count: usize, select: ChannelSelect, on_missing: OnMissing) -> GroupSpec {
        GroupSpec { name: name.into(), count: Some(count), select, on_missing,
                    input_name: String::new() }
    }

    /// A group with no declared width — as wide as whatever it matches.
    fn dyn_group(name: &str, select: ChannelSelect, on_missing: OnMissing) -> GroupSpec {
        GroupSpec { name: name.into(), count: None, select, on_missing,
                    input_name: String::new() }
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
            .map(|c| ChannelRef { name: c.name, kind: c.kind, samples: &[] })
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

        let baked = |n| Recording::new(&r, 4.0, Applied { resampled: false, normalize: n });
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

        let x: Vec<f64> = raw.iter().map(|&v| v as f64).collect();
        let mut want: Vec<f32> = dsp::resample(&x, 4.0, 2.0).into_iter().map(|v| v as f32).collect();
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
}
