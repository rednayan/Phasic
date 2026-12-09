//! Pure tensorization layer: a continuous cleaned signal → fixed-size tensors ready
//! to feed a model.  No UI/IO — plain math, unit-tested in isolation like `dsp` /
//! `montage`.  This is the **preprocessing endpoint**: the whole edit/bake chain
//! (Phases 1–4) produces clean, correctly-typed, normalized per-channel samples, and
//! this layer slices them into the fixed `N × C × T` windows a model consumes.
//!
//! Deliberately contract-agnostic — it knows nothing about any specific model.  A
//! model-inference layer maps its contract onto these primitives: pick a window
//! length/hop, group channels by [`crate::signal::ChannelKind`] and pad each group to
//! the count the model expects (validity mask says which are real), optionally patch
//! the time axis (ViT-style), and cast to the dtype the runtime wants.  Keeping those
//! *policy* decisions out here leaves this a small, exhaustively-testable core.
//!
//! Those policy decisions now live next door: [`manifest`] declares what a model wants
//! and [`tensorize`] compiles that contract against a real recording.  Both are equally
//! pure — this layer depends only on [`crate::dsp`] (resample / normalize) and
//! [`crate::signal`] (channel kinds), never on `io` or `ui`.

/// The declarative model contract: what shape, rate, channels and normalization a model
/// expects.  Pure serde data — the single seam between "a recording" and "a tensor".
pub mod manifest;

/// Compiles a [`manifest::ModelManifest`] against a recording and builds the tensor.
pub mod tensorize;

/// Decodes a model's raw output into predictions over the recording's timeline.
pub mod predict;

/// Turns a staging track into the numbers a hypnogram is read for — epoch aggregation,
/// clinical stage ordering, sleep architecture, and agreement against a reference scoring.
pub mod sleep;

/// Install recipes: how a model reaches disk without Phasic distributing it — pinned
/// upstream, file hashes, licence, and the converter run on the user's machine.
pub mod catalog;

/// Fast sampled signal quality-control probe (no full-file decode): amplitude plausibility,
/// flatlines, rail clipping, NaN/Inf bursts, 50/60 Hz mains peaks, and Nyquist loss.
pub mod qc;

/// Out-of-process local Python model backend (`ModelBackend::Python`).
pub mod python_runner;

/// Hand-built ONNX graphs for the runtime tests — pure bytes, no fixture files, no
/// network.  Test-gated: nothing here is a model to score a recording with.
#[cfg(test)]
pub(crate) mod graphs;

/// The ONNX Runtime boundary — loads a model and runs a [`Tensor`] through it. All `ort`
/// linkage lives here, so the modules above stay free of it even though the whole of `infer`
/// is now behind the `onnx` feature.
pub mod onnx;

/// Drives a compiled [`ModelInput`] through a loaded model and decodes the result. The only
/// other module that touches the runtime.
pub mod runner;

/// Embedding storage, disk caching, and pure-Rust few-shot probes for `OutputKind::Embedding`.
pub mod embedding;

pub use manifest::{
    BipolarCoordRule, CoordFrame, ModelManifest, ModelReference, NotchSpec, PrepSpec, QcGuidance,
    Segmentation, WindowNorm, MANIFEST_VERSION,
};
pub use onnx::{ActiveEp, DevicePref, SessionConfig};
pub use predict::{
    argmax, compare_detection_annotations, compare_sequence_annotations, compute_trust_summary,
    decode, decode_with_geometry, distinct_annotation_labels, is_bad_annotation, softmax,
    DecodeError, DetectionAgreement, EventsProvenance, Prediction, Predictions, SequenceAgreement,
    TrustSummary,
};
pub use tensorize::{
    tensorize, voltage_unit_scale, Adaptation, ChannelRef, CompileOptions, ContractError,
    ModelInput, PreparedSignal, Recording, RowSource, SignalProvenance,
};

/// Numeric dtype of an emitted [`Tensor`].
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, serde::Serialize, serde::Deserialize)]
pub enum Dtype {
    #[default]
    F32,
    /// IEEE-754 binary16, stored as raw `u16` bits (see [`f16_bits`]).
    F16,
}

/// How to slice a continuous recording into fixed-length windows (epochs).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct WindowSpec {
    /// Window length `L`, in samples.
    pub len: usize,
    /// Stride between consecutive window starts, in samples.  `hop == len` gives
    /// non-overlapping windows; `hop < len` overlaps; clamped to ≥ 1.
    pub hop: usize,
    /// Emit a final partial window (zero-padded on the right, its real length recorded
    /// in [`Windows::valid_len`]) when the signal doesn't divide evenly.  `false`
    /// drops the trailing remainder so every window is fully real.
    pub pad_last: bool,
}

/// Optional sub-window patching: each window's time axis is split into non-overlapping
/// (or strided) patches, ViT-style, turning `[N, C, L]` into `[N, C, n_patches, plen]`.
/// A trailing partial patch is always dropped (so `L` should be a multiple of `len`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PatchSpec {
    pub len: usize,
    pub hop: usize,
}

/// A dense, row-major tensor with an explicit shape and dtype.  `data`'s length always
/// equals the product of `shape`.
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data:  TensorData,
}

/// Tensor payload in the chosen [`Dtype`].  `F16` holds raw binary16 bit patterns so
/// this layer needs no float16 dependency; a consumer reinterprets them (or hands the
/// bytes straight to a runtime that wants f16).
pub enum TensorData {
    F32(Vec<f32>),
    F16(Vec<u16>),
}

impl TensorData {
    /// Number of elements, regardless of dtype.
    pub fn len(&self) -> usize {
        match self { TensorData::F32(v) => v.len(), TensorData::F16(v) => v.len() }
    }
    pub fn is_empty(&self) -> bool { self.len() == 0 }
    /// The f32 payload, if this is an `F32` tensor (for tests / f32 consumers).
    pub fn as_f32(&self) -> Option<&[f32]> {
        match self { TensorData::F32(v) => Some(v), TensorData::F16(_) => None }
    }
    /// The raw f16 bit payload, if this is an `F16` tensor.
    pub fn as_f16_bits(&self) -> Option<&[u16]> {
        match self { TensorData::F16(v) => Some(v), TensorData::F32(_) => None }
    }
}

/// The result of [`window`]: the tensor plus, per window, how many of its `L` time
/// samples are real (the rest are right-side zero padding from a short trailing
/// window).  `valid_len[i] == L` for every full window.
pub struct Windows {
    pub tensor:    Tensor,
    /// Number of windows `N` (the tensor's leading axis).
    pub n:         usize,
    /// Real (non-time-padded) sample count for each window, `len == n`.
    pub valid_len: Vec<usize>,
}

/// The start sample index of every window over `total` samples for `spec` — the pure
/// index math [`window`] is built on.  Empty for a zero-length window or empty signal.
/// With `pad_last`, one final start is added for the leftover partial window (as long
/// as it contains at least one real sample).
pub fn window_starts(total: usize, spec: WindowSpec) -> Vec<usize> {
    let mut starts = Vec::new();
    if spec.len == 0 || total == 0 { return starts; }
    let hop = spec.hop.max(1);
    let mut s = 0usize;
    while s.checked_add(spec.len).is_some_and(|end| end <= total) {
        starts.push(s);
        let Some(next) = s.checked_add(hop) else { return starts; };
        s = next;
    }
    // A partial window remains when the next start `s` still sits inside the signal but
    // can't fit a full `len`.  Emit it (zero-padded) only when asked, and only if it
    // holds real samples.
    if spec.pad_last && s < total {
        starts.push(s);
    }
    starts
}

/// The number of windows [`window`] would emit — `window_starts(total, spec).len()`,
/// without allocating.
pub fn n_windows(total: usize, spec: WindowSpec) -> usize {
    if spec.len == 0 || total == 0 { return 0; }
    let hop = spec.hop.max(1);
    let full = if total >= spec.len { (total - spec.len) / hop + 1 } else { 0 };
    // Start of the first window that didn't fit fully.
    let has_tail = spec.pad_last && full.checked_mul(hop).is_some_and(|next| next < total);
    full + usize::from(has_tail)
}

/// Slice a continuous multichannel `signal` (`C` channels, each a time series) into
/// fixed windows per [`WindowSpec`], optionally patched, cast to `dtype`.
///
/// Output shape is `[N, C, L]`, or `[N, C, n_patches, patch.len]` when `patch` is
/// given.  Channels shorter than the longest are treated as zero-padded on the right
/// (so a ragged set still tensorizes); after Phase 1 every channel shares the master
/// grid, so this is only defensive.  Time padding for a short trailing window is
/// right-side zeros, its real length reported in [`Windows::valid_len`].
pub fn window(signal: &[Vec<f32>], spec: WindowSpec, patch: Option<PatchSpec>, dtype: Dtype) -> Windows {
    let total = signal.iter().map(Vec::len).max().unwrap_or(0);
    let starts = window_starts(total, spec);
    let n = starts.len();
    let l = spec.len;
    let valid_len: Vec<usize> = starts.iter().map(|&s| (total - s).min(l)).collect();
    let tensor = window_range_slices(
        signal.len(),
        |ch| Some(signal[ch].as_slice()),
        &starts,
        0..signal.len(),
        0,
        n,
        spec,
        patch,
        dtype,
    );
    Windows { tensor, n, valid_len }
}

/// Slice a sub-range of windows (`start_win..start_win+take`) and channel rows (`rows`)
/// directly from optional per-channel buffers (`None` = zero-padded row, never allocated).
///
/// Output shape is `[actual_take, rows.len(), L]` (or `[actual_take, rows.len(), n_patches, plen]`
/// when `patch` is given), so peak memory is proportional to `take` rather than `starts.len()`.
#[allow(clippy::too_many_arguments)]
pub fn window_range_opt(
    signal:    &[Option<Vec<f32>>],
    starts:    &[usize],
    rows:      std::ops::Range<usize>,
    start_win: usize,
    take:      usize,
    spec:      WindowSpec,
    patch:     Option<PatchSpec>,
    dtype:     Dtype,
) -> Tensor {
    let clamped_start = rows.start.min(signal.len());
    let clamped_end   = rows.end.min(signal.len()).max(clamped_start);
    window_range_slices(
        signal.len(),
        |ch| signal.get(ch).and_then(|o| o.as_deref()),
        starts,
        clamped_start..clamped_end,
        start_win,
        take,
        spec,
        patch,
        dtype,
    )
}

#[allow(clippy::too_many_arguments)]
fn window_range_slices<'a>(
    n_channels: usize,
    ch_slice:   impl Fn(usize) -> Option<&'a [f32]>,
    starts:     &[usize],
    rows:       std::ops::Range<usize>,
    start_win:  usize,
    take:       usize,
    spec:       WindowSpec,
    patch:      Option<PatchSpec>,
    dtype:      Dtype,
) -> Tensor {
    let r_start = rows.start.min(n_channels);
    let r_end   = rows.end.min(n_channels).max(r_start);
    let c = r_end - r_start;
    let actual_take = take.min(starts.len().saturating_sub(start_win));
    let l = spec.len;

    let (inner, patch_shape) = match patch {
        Some(p) => {
            let starts_p = window_starts(l, WindowSpec { len: p.len, hop: p.hop, pad_last: false });
            (starts_p.len() * p.len, Some((starts_p, p.len)))
        }
        None => (l, None),
    };

    let total_elems = actual_take.checked_mul(c).and_then(|v| v.checked_mul(inner))
        .expect("tensor window allocation overflow");
    let mut buf = vec![0.0f32; total_elems];

    for (wi, &s) in starts[start_win..start_win + actual_take].iter().enumerate() {
        for (ri, ch) in (r_start..r_end).enumerate() {
            let Some(samples) = ch_slice(ch) else { continue };
            let base = (wi * c + ri) * inner;
            match &patch_shape {
                None => {
                    let avail = samples.len().saturating_sub(s).min(l);
                    if avail > 0 {
                        buf[base..base + avail].copy_from_slice(&samples[s..s + avail]);
                    }
                }
                Some((starts_p, plen)) => {
                    for (pi, &ps) in starts_p.iter().enumerate() {
                        let pbase = base + pi * plen;
                        let off = s + ps;
                        let avail = samples.len().saturating_sub(off).min(*plen);
                        if avail > 0 {
                            buf[pbase..pbase + avail].copy_from_slice(&samples[off..off + avail]);
                        }
                    }
                }
            }
        }
    }

    let shape = match &patch_shape {
        None => vec![actual_take, c, l],
        Some((starts_p, plen)) => vec![actual_take, c, starts_p.len(), *plen],
    };
    Tensor { shape, data: cast(buf, dtype) }
}

/// Assemble a channel group to a fixed `target` count for a model that expects exactly
/// that many channels in a modality slot.  Fewer channels are zero-padded (with a
/// zero-filled row matched to the others), more are truncated; the returned mask flags
/// which output rows are real signal vs padding.
///
/// This is the mechanical padding primitive; *which* channels belong to a group (by
/// [`crate::signal::ChannelKind`]) and what each group's `target` is come from a
/// model's contract, owned by the inference layer.
pub fn pad_channels(channels: &[Vec<f32>], target: usize) -> (Vec<Vec<f32>>, Vec<bool>) {
    let t = channels.iter().map(Vec::len).max().unwrap_or(0);
    let mut out  = Vec::with_capacity(target);
    let mut mask = Vec::with_capacity(target);
    for i in 0..target {
        match channels.get(i) {
            Some(ch) => { out.push(ch.clone()); mask.push(true); }
            None     => { out.push(vec![0.0; t]); mask.push(false); }
        }
    }
    (out, mask)
}

/// Cast an f32 buffer to the chosen [`Dtype`]'s [`TensorData`].
fn cast(buf: Vec<f32>, dtype: Dtype) -> TensorData {
    match dtype {
        Dtype::F32 => TensorData::F32(buf),
        Dtype::F16 => TensorData::F16(buf.iter().map(|&x| f16_bits(x)).collect()),
    }
}

/// Convert an `f32` to IEEE-754 binary16, returning its raw 16-bit pattern.  Rounds to
/// nearest, ties to even; overflow saturates to ±∞, tiny values flush through the
/// subnormal range to ±0, and NaN stays NaN.  (Self-contained so this layer needs no
/// float16 crate; a consumer that wants ergonomic f16 can reinterpret the bits.)
pub fn f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp  = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 0xff {
        // Inf (mant 0) or NaN (mant != 0 → force a non-zero half mantissa, quiet).
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    // Rebias the exponent from f32 (bias 127) to f16 (bias 15).
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;                 // overflow → ±inf
    }
    if e <= 0 {
        if e < -10 {
            return sign;                      // underflow → ±0
        }
        // Subnormal: restore the implicit leading 1, then shift into place with
        // round-to-nearest-even.
        let m = mant | 0x0080_0000;           // 24-bit significand
        let shift = (14 - e) as u32;          // e ∈ [-10, 0] ⇒ shift ∈ [14, 24]
        let half = m >> shift;
        let rem  = m & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        let round = rem > halfway || (rem == halfway && (half & 1) == 1);
        return sign | (half + u32::from(round)) as u16;
    }
    // Normal: 10-bit mantissa, round-to-nearest-even (a mantissa carry bumps the
    // exponent, which the addition handles correctly).
    let half = mant >> 13;
    let rem  = mant & 0x1fff;
    let round = rem > 0x1000 || (rem == 0x1000 && (half & 1) == 1);
    sign | ((e << 10) as u16 + half as u16 + u16::from(round))
}

/// Convert a raw IEEE-754 binary16 bit pattern back to `f32` — the inverse of
/// [`f16_bits`], exact for every representable value (f32 covers f16's whole range).
/// Needed wherever an already-cast tensor has to be reshaped or sliced.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp  = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x3ff) as u32;
    let f = if exp == 0 {
        // Zero or subnormal: no implicit leading 1, fixed 2^-24 quantum.
        if mant == 0 { 0.0 } else { (mant as f32) * 2f32.powi(-24) }
    } else if exp == 0x1f {
        if mant == 0 { f32::INFINITY } else { f32::NAN }
    } else {
        (1.0 + mant as f32 / 1024.0) * 2f32.powi(exp as i32 - 15)
    };
    if sign == 1 { -f } else { f }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(len: usize, hop: usize, pad_last: bool) -> WindowSpec {
        WindowSpec { len, hop, pad_last }
    }

    /// Non-overlapping windows that divide the signal evenly: starts at 0, L, 2L…
    #[test]
    fn starts_non_overlapping_exact() {
        assert_eq!(window_starts(12, spec(4, 4, false)), vec![0, 4, 8]);
        assert_eq!(n_windows(12, spec(4, 4, false)), 3);
    }

    /// A remainder is dropped without `pad_last` and kept (one extra start) with it.
    #[test]
    fn starts_remainder_respects_pad_last() {
        // 10 samples, len 4, hop 4 → full windows at 0,4; 8..10 is a 2-sample remainder.
        assert_eq!(window_starts(10, spec(4, 4, false)), vec![0, 4]);
        assert_eq!(window_starts(10, spec(4, 4, true)),  vec![0, 4, 8]);
        assert_eq!(n_windows(10, spec(4, 4, false)), 2);
        assert_eq!(n_windows(10, spec(4, 4, true)),  3);
    }

    /// Overlapping windows (hop < len).
    #[test]
    fn starts_overlapping() {
        assert_eq!(window_starts(10, spec(4, 2, false)), vec![0, 2, 4, 6]);
        assert_eq!(n_windows(10, spec(4, 2, false)), 4);
    }

    /// Degenerate inputs: zero length / empty signal / signal shorter than a window.
    #[test]
    fn starts_degenerate() {
        assert_eq!(window_starts(0, spec(4, 4, true)), Vec::<usize>::new());
        assert_eq!(window_starts(10, spec(0, 4, true)), Vec::<usize>::new());
        assert_eq!(window_starts(3, spec(4, 4, false)), Vec::<usize>::new());
        assert_eq!(window_starts(3, spec(4, 4, true)),  vec![0]); // whole signal, padded
        assert_eq!(n_windows(3, spec(4, 4, true)), 1);
    }

    /// `n_windows` agrees with `window_starts().len()` across a sweep of parameters.
    #[test]
    fn n_windows_matches_starts() {
        for total in 0..40 {
            for len in 1..8 {
                for hop in 1..8 {
                    for pad in [false, true] {
                        let s = spec(len, hop, pad);
                        assert_eq!(n_windows(total, s), window_starts(total, s).len(),
                            "total={total} len={len} hop={hop} pad={pad}");
                    }
                }
            }
        }
    }

    /// A 2-channel signal windows into an `[N, C, L]` f32 tensor with the right values.
    #[test]
    fn window_shapes_and_values() {
        let sig = vec![
            (0..8).map(|i| i as f32).collect::<Vec<_>>(),          // ch0: 0,1,2,3,4,5,6,7
            (0..8).map(|i| (i as f32) * 10.0).collect::<Vec<_>>(), // ch1: 0,10,…,70
        ];
        let w = window(&sig, spec(4, 4, false), None, Dtype::F32);
        assert_eq!(w.n, 2);
        assert_eq!(w.tensor.shape, vec![2, 2, 4]);
        assert_eq!(w.valid_len, vec![4, 4]);
        let d = w.tensor.data.as_f32().unwrap();
        // window 0, ch0 = [0,1,2,3]; window 1, ch1 = [40,50,60,70].
        assert_eq!(&d[0..4], &[0.0, 1.0, 2.0, 3.0]);
        assert_eq!(&d[(1 * 2 + 1) * 4..(1 * 2 + 1) * 4 + 4], &[40.0, 50.0, 60.0, 70.0]);
    }

    /// A short trailing window is right-zero-padded and its real length recorded.
    #[test]
    fn window_pads_trailing_and_masks_length() {
        let sig = vec![(0..6).map(|i| i as f32).collect::<Vec<_>>()]; // 6 samples
        let w = window(&sig, spec(4, 4, true), None, Dtype::F32);
        assert_eq!(w.n, 2);
        assert_eq!(w.valid_len, vec![4, 2]);                 // last window has 2 real samples
        let d = w.tensor.data.as_f32().unwrap();
        assert_eq!(&d[4..8], &[4.0, 5.0, 0.0, 0.0]);          // 4,5 then zero padding
    }

    /// Patching splits the `L` axis into `[n_patches, patch_len]`.
    #[test]
    fn window_patchify() {
        let sig = vec![(0..8).map(|i| i as f32).collect::<Vec<_>>()];
        let w = window(&sig, spec(8, 8, false), Some(PatchSpec { len: 4, hop: 4 }), Dtype::F32);
        assert_eq!(w.tensor.shape, vec![1, 1, 2, 4]);          // 1 window, 1 ch, 2 patches × 4
        let d = w.tensor.data.as_f32().unwrap();
        assert_eq!(&d[0..4], &[0.0, 1.0, 2.0, 3.0]);
        assert_eq!(&d[4..8], &[4.0, 5.0, 6.0, 7.0]);
    }

    /// Group assembly pads a short channel set to the target and flags the padding.
    #[test]
    fn pad_channels_pads_and_masks() {
        let chans = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
        let (out, mask) = pad_channels(&chans, 4);
        assert_eq!(out.len(), 4);
        assert_eq!(mask, vec![true, true, false, false]);
        assert_eq!(out[2], vec![0.0, 0.0]);                    // padded row matches length
        // Truncation when there are more channels than the target.
        let (out2, mask2) = pad_channels(&chans, 1);
        assert_eq!(out2.len(), 1);
        assert_eq!(mask2, vec![true]);
    }

    /// The f16 cast produces the right bit patterns for the canonical values.
    #[test]
    fn f16_bits_reference_values() {
        assert_eq!(f16_bits(0.0),      0x0000);
        assert_eq!(f16_bits(-0.0),     0x8000);
        assert_eq!(f16_bits(1.0),      0x3c00);
        assert_eq!(f16_bits(0.5),      0x3800);
        assert_eq!(f16_bits(2.0),      0x4000);
        assert_eq!(f16_bits(-2.0),     0xc000);
        assert_eq!(f16_bits(65504.0),  0x7bff);   // largest finite binary16
        assert_eq!(f16_bits(f32::INFINITY),      0x7c00);
        assert_eq!(f16_bits(f32::NEG_INFINITY),  0xfc00);
        assert_eq!(f16_bits(1e5),      0x7c00);   // overflow saturates to +inf
        assert_eq!(f16_bits(1e-9),     0x0000);   // underflow flushes to +0
        assert!(f16_bits(f32::NAN) & 0x7c00 == 0x7c00 && f16_bits(f32::NAN) & 0x03ff != 0);
    }

    /// Round-tripping the f16 bits back to f32 recovers representable values exactly.
    #[test]
    fn f16_round_trip_is_exact_for_representable() {
        for &v in &[0.0f32, 1.0, -1.0, 0.5, 2.0, 0.25, 100.0, -3.5] {
            assert_eq!(f16_to_f32(f16_bits(v)), v, "round-trip {v}");
        }
    }

    /// An `F16` tensor holds one bit pattern per element, matching the f32 shape.
    #[test]
    fn window_f16_dtype() {
        let sig = vec![vec![1.0, 0.5, 2.0, -2.0]];
        let w = window(&sig, spec(4, 4, false), None, Dtype::F16);
        let bits = w.tensor.data.as_f16_bits().unwrap();
        assert_eq!(bits, &[0x3c00, 0x3800, 0x4000, 0xc000]);
    }
}
