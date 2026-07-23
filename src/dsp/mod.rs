//! Pure DSP layer: filter specs, biquad sections, and a compiled filter chain.
//!
//! No UI/IO dependencies — everything here is plain data + math so it can be
//! unit-tested in isolation.  A `FilterSpec` is the serialisable, undoable edit
//! that lives in `Edits`; a `FilterChain` is the compiled cascade derived from a
//! spec list + sample rate, cached on a `Document`.
//!
//! Adding a new filter type is a two-line change: one `FilterKind` variant and
//! one arm in `FilterChain::design`.  Everything downstream (apply / warmup /
//! decode / UI) is type-agnostic.

mod resample;
pub use resample::{resample, resample_poly, resample_with, resampled_len, resampled_len_with,
                   ResampleMethod};

pub mod spectrum;
pub use spectrum::{default_nperseg, magnitude_spectrum, welch, Psd, SpectrumMethod};

pub mod normalize;
pub use normalize::Normalize;

pub mod epoch;

pub mod dejitter;

pub mod quality;

use std::f64::consts::PI;

/// One filter's type and its parameters.  `order` is the Butterworth order
/// (rounded up to the next even number, min 2) realised as a cascade of
/// second-order sections.
#[derive(Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum FilterKind {
    /// Removes frequencies below `cutoff_hz` (DC / baseline drift).
    HighPass { cutoff_hz: f64, order: u32 },
    /// Removes frequencies above `cutoff_hz` (high-frequency noise).
    LowPass  { cutoff_hz: f64, order: u32 },
    /// Keeps the band between `low_hz` and `high_hz` (high-pass then low-pass).
    BandPass { low_hz: f64, high_hz: f64, order: u32 },
    /// Removes a narrow band around `freq_hz` (e.g. 50/60 Hz line noise); `q`
    /// sets the notch width (higher = narrower).
    Notch    { freq_hz: f64, q: f64 },
}

/// A single filter in the chain: its kind plus an enable flag (so it can be
/// toggled in the UI without losing its parameters).
#[derive(Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct FilterSpec {
    pub kind:    FilterKind,
    pub enabled: bool,
}

/// Normalised second-order-section coefficients (`a0` divided out).  Immutable —
/// the per-pass runtime state lives separately in `BiquadState` so a chain can be
/// shared (`Arc`) and applied from several threads without interior mutability.
#[derive(Clone, Copy)]
struct BiquadCoeffs {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
}

/// Direct-Form-II-transposed state for one section.  `f64` throughout for
/// numerical stability even when I/O is `f32`.
#[derive(Clone, Copy, Default)]
struct BiquadState {
    s1: f64,
    s2: f64,
}

impl BiquadState {
    /// Process one sample through `c` (DF2T), advancing the state.
    #[inline]
    fn step(&mut self, c: &BiquadCoeffs, x: f64) -> f64 {
        let y = c.b0 * x + self.s1;
        self.s1 = c.b1 * x - c.a1 * y + self.s2;
        self.s2 = c.b2 * x - c.a2 * y;
        y
    }
}

/// A compiled cascade of biquad sections plus the sample rate it was designed
/// for and an estimated settling margin.  Built once from `&[FilterSpec]`, then
/// applied to per-channel sample buffers during decode and export.
pub struct FilterChain {
    sections: Vec<BiquadCoeffs>,
    /// Estimated samples needed for the filter to settle (the read-margin to
    /// discard each side of a display window).
    warmup:   usize,
}

impl FilterChain {
    /// Compile the enabled specs into a biquad cascade for `sfreq`.  Disabled
    /// specs are skipped; an all-disabled/empty list yields an empty (identity)
    /// chain.
    pub fn design(specs: &[FilterSpec], sfreq: f32) -> FilterChain {
        let fs = sfreq as f64;
        let mut sections = Vec::new();
        for spec in specs {
            if !spec.enabled {
                continue;
            }
            match spec.kind {
                FilterKind::HighPass { cutoff_hz, order } => {
                    butterworth(Pass::High, cutoff_hz, order, fs, &mut sections);
                }
                FilterKind::LowPass { cutoff_hz, order } => {
                    butterworth(Pass::Low, cutoff_hz, order, fs, &mut sections);
                }
                FilterKind::BandPass { low_hz, high_hz, order } => {
                    // High-pass at the low edge, then low-pass at the high edge.
                    butterworth(Pass::High, low_hz,  order, fs, &mut sections);
                    butterworth(Pass::Low,  high_hz, order, fs, &mut sections);
                }
                FilterKind::Notch { freq_hz, q } => {
                    sections.push(notch_section(freq_hz, q, fs));
                }
            }
        }
        FilterChain { sections, warmup: compute_warmup(specs, fs) }
    }

    /// True when the chain has no sections (no enabled filters) — callers use the
    /// untouched fast path in that case.
    pub fn is_empty(&self) -> bool {
        self.sections.is_empty()
    }

    /// Samples to read (and then discard) on each side of a display window so the
    /// filter has settled by the time the visible region begins.
    pub fn warmup_samples(&self) -> usize {
        self.warmup
    }

    /// Apply the cascade forward through `buf` (mutating in place).  One fresh
    /// state per section; sections are applied in series.
    fn run(&self, buf: &mut [f64]) {
        for c in &self.sections {
            let mut st = BiquadState::default();
            for x in buf.iter_mut() {
                *x = st.step(c, *x);
            }
        }
    }

    /// Zero-phase filtering (filtfilt): forward then reverse pass, cancelling
    /// phase distortion at the cost of squaring the magnitude response (so the
    /// effective order is doubled — expected for a viewer).  No-op when empty.
    pub fn apply_zero_phase(&self, buf: &mut [f64]) {
        if self.sections.is_empty() {
            return;
        }
        self.run(buf);
        buf.reverse();
        self.run(buf);
        buf.reverse();
    }

    /// A fresh streaming state for this chain (every section zeroed) — see [`FilterState`].
    /// Keep one per channel and feed it successive blocks as they arrive.
    pub fn stream_state(&self) -> FilterState {
        FilterState { sections: vec![BiquadState::default(); self.sections.len()] }
    }
}

/// Persistent per-section state for **streaming (causal, forward-only)** filtering — the
/// stateful companion to the stateless [`FilterChain`].
///
/// [`apply_zero_phase`](FilterChain::apply_zero_phase) is a whole-buffer filtfilt: it looks both
/// forward and backward to cancel phase, which is only possible with the entire signal in hand —
/// right for a file, impossible for a stream that has no future yet.  `FilterState` instead
/// carries `s1/s2` across calls, so a **live** stream can be filtered block by block as samples
/// arrive.  It is a single forward pass: causal (introduces the usual phase lag, never touches a
/// future sample) rather than zero-phase.  The coefficients stay in the shared, immutable chain;
/// only this state advances.
pub struct FilterState {
    sections: Vec<BiquadState>,
}

impl FilterState {
    /// Filter `buf` in place through `chain`, forward-only, carrying state across calls so that
    /// splitting a signal into blocks yields exactly the same result as filtering it whole.
    ///
    /// Applied section-by-section over the whole block (each section's persistent state advances
    /// across it) — identical to a per-sample cascade because the sections are linear and in
    /// series, but cache-friendlier.  A `chain` whose section count no longer matches (its specs
    /// changed) resets the state to fit, restarting the transient — which a filter change should.
    /// Empty chain = no-op.
    pub fn process(&mut self, chain: &FilterChain, buf: &mut [f64]) {
        if chain.sections.len() != self.sections.len() {
            self.sections = vec![BiquadState::default(); chain.sections.len()];
        }
        for (c, st) in chain.sections.iter().zip(self.sections.iter_mut()) {
            for x in buf.iter_mut() {
                *x = st.step(c, *x);
            }
        }
    }
}

/// Low- vs high-pass selector for the shared Butterworth designer.
#[derive(Clone, Copy)]
enum Pass { Low, High }

/// Append the second-order sections of a Butterworth low/high-pass at `cutoff`
/// (Hz) to `out`.  `order` is rounded up to the next even number (min 2); each
/// section is an RBJ-cookbook biquad whose Q places the Butterworth poles.  Low-
/// and high-pass share the denominator (poles); only the numerator (zeros) differ.
fn butterworth(pass: Pass, cutoff: f64, order: u32, fs: f64, out: &mut Vec<BiquadCoeffs>) {
    let nyq = fs * 0.5;
    let f0 = cutoff.clamp(1e-4, nyq * 0.999);
    // Even order, at least 2.
    let order = (order.max(2) + 1) & !1;
    let n_sections = order / 2;

    let w0 = 2.0 * PI * f0 / fs;
    let (sin_w0, cos_w0) = w0.sin_cos();

    for k in 0..n_sections {
        // Butterworth section Q: poles equally spaced on the unit circle.
        let theta = PI * (2 * k + 1) as f64 / (2.0 * order as f64);
        let q = 1.0 / (2.0 * theta.cos());
        let alpha = sin_w0 / (2.0 * q);

        let (b0, b1, b2) = match pass {
            Pass::High => ((1.0 + cos_w0) / 2.0, -(1.0 + cos_w0), (1.0 + cos_w0) / 2.0),
            Pass::Low  => ((1.0 - cos_w0) / 2.0,   1.0 - cos_w0,  (1.0 - cos_w0) / 2.0),
        };
        let a0 = 1.0 + alpha;
        let a1 = -2.0 * cos_w0;
        let a2 = 1.0 - alpha;

        out.push(BiquadCoeffs {
            b0: b0 / a0,
            b1: b1 / a0,
            b2: b2 / a0,
            a1: a1 / a0,
            a2: a2 / a0,
        });
    }
}

/// A single RBJ-cookbook notch (band-stop) biquad at `freq` (Hz) with quality
/// factor `q` (higher = narrower notch).
fn notch_section(freq: f64, q: f64, fs: f64) -> BiquadCoeffs {
    let nyq = fs * 0.5;
    let f0  = freq.clamp(1e-4, nyq * 0.999);
    let q   = q.max(0.1);

    let w0 = 2.0 * PI * f0 / fs;
    let (sin_w0, cos_w0) = w0.sin_cos();
    let alpha = sin_w0 / (2.0 * q);

    let b0 = 1.0;
    let b1 = -2.0 * cos_w0;
    let b2 = 1.0;
    let a0 = 1.0 + alpha;
    let a1 = -2.0 * cos_w0;
    let a2 = 1.0 - alpha;

    BiquadCoeffs {
        b0: b0 / a0,
        b1: b1 / a0,
        b2: b2 / a0,
        a1: a1 / a0,
        a2: a2 / a0,
    }
}

/// Estimate the settling margin (samples) for the chain — the longest of any
/// filter's settling time.  High-pass / band-pass settling is set by the low
/// cut-off (τ = 1/(2π f), ~10 τ for a bidirectional filtfilt); a notch rings for
/// ~Q/(π f) so we allow ~10·Q/(2π f).  Low-pass settling is negligible.  Capped
/// at 10 s.
fn compute_warmup(specs: &[FilterSpec], fs: f64) -> usize {
    let mut secs = 0.0_f64;
    for s in specs {
        if !s.enabled {
            continue;
        }
        let t = match s.kind {
            FilterKind::HighPass { cutoff_hz, .. } => 10.0 / (2.0 * PI * cutoff_hz.max(1e-4)),
            FilterKind::BandPass { low_hz, .. }    => 10.0 / (2.0 * PI * low_hz.max(1e-4)),
            FilterKind::LowPass  { cutoff_hz, .. } => 10.0 / (2.0 * PI * cutoff_hz.max(1e-4)),
            FilterKind::Notch    { freq_hz, q }    => 10.0 * q.max(0.1) / (2.0 * PI * freq_hz.max(1e-4)),
        };
        secs = secs.max(t);
    }
    let n = (secs * fs).ceil() as usize;
    n.min((fs * 10.0) as usize)
}

/// Evenly-spaced analysis windows across a recording of `dur` seconds: the whole
/// file as one window when it fits `budget_s`, otherwise `round(budget_s/window_s)`
/// windows of `window_s` seconds centred uniformly across the file — so a bounded
/// amount of data is analysed regardless of length, and the estimate is
/// representative (not just the often-atypical start).  Each window is clamped to
/// `[0, dur]`.  Shared by the background spectrum / bad-channel / ICA samplers.
pub fn spread_windows(dur: f64, budget_s: f64, window_s: f64) -> Vec<(f64, f64)> {
    if dur <= budget_s {
        return vec![(0.0, dur)];
    }
    let n = (budget_s / window_s).round().max(1.0) as usize;
    (0..n).map(|i| {
        let c  = dur * (i as f64 + 0.5) / n as f64;
        let t0 = (c - window_s * 0.5).max(0.0).min(dur - window_s).max(0.0);
        (t0, (t0 + window_s).min(dur))
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hp(cutoff_hz: f64, order: u32) -> FilterSpec {
        FilterSpec { kind: FilterKind::HighPass { cutoff_hz, order }, enabled: true }
    }

    #[test]
    fn empty_chain_is_identity() {
        let chain = FilterChain::design(&[], 256.0);
        assert!(chain.is_empty());
        assert_eq!(chain.warmup_samples(), 0);

        let mut buf: Vec<f64> = (0..100).map(|i| i as f64).collect();
        let orig = buf.clone();
        chain.apply_zero_phase(&mut buf);
        assert_eq!(buf, orig, "empty chain must leave the buffer untouched");
    }

    /// The load-bearing streaming invariant: filtering a signal in irregular blocks through one
    /// persistent `FilterState` must be *bit-identical* to filtering it whole — that equivalence
    /// is what lets a live stream be filtered as chunks arrive without seams.
    #[test]
    fn streaming_filter_carries_state_across_blocks() {
        use std::f64::consts::PI;
        let fs = 250.0;
        let chain = FilterChain::design(
            &[FilterSpec { kind: FilterKind::HighPass { cutoff_hz: 1.0, order: 4 }, enabled: true }], fs as f32);
        // DC offset + a 10 Hz tone, so both a slow section and a fast one are exercised.
        let sig: Vec<f64> = (0..1000).map(|i| 5.0 + (2.0 * PI * 10.0 * i as f64 / fs).sin()).collect();

        let mut whole = sig.clone();
        chain.stream_state().process(&chain, &mut whole);

        let mut blk = sig.clone();
        let mut st = chain.stream_state();
        let mut i = 0;
        for &n in &[1usize, 7, 100, 33, 259, 500, 100] {
            let e = (i + n).min(blk.len());
            st.process(&chain, &mut blk[i..e]);
            i = e;
        }
        if i < blk.len() { st.process(&chain, &mut blk[i..]); }

        for (a, b) in whole.iter().zip(&blk) {
            assert!((a - b).abs() < 1e-12, "block-wise streaming must equal one-shot: {a} vs {b}");
        }
    }

    /// Streaming is a *causal* forward pass, distinct from zero-phase filtfilt: it passes DC,
    /// settles to the step, and — unlike filtfilt — output before the step stays exactly zero
    /// (it can't smear a future sample backward).
    #[test]
    fn streaming_is_causal_and_distinct_from_zero_phase() {
        let fs = 250.0;
        let chain = FilterChain::design(
            &[FilterSpec { kind: FilterKind::LowPass { cutoff_hz: 20.0, order: 4 }, enabled: true }], fs as f32);
        let step: Vec<f64> = (0..500).map(|i| if i < 5 { 0.0 } else { 1.0 }).collect();

        let mut causal = step.clone();
        chain.stream_state().process(&chain, &mut causal);
        assert!(causal[3].abs() < 1e-12, "causal: output before the step is zero, got {}", causal[3]);
        assert!((causal[499] - 1.0).abs() < 1e-3, "low-pass passes DC, settles to 1.0, got {}", causal[499]);

        let mut zero = step.clone();
        chain.apply_zero_phase(&mut zero);
        assert!(zero[3].abs() > 1e-6,
                "zero-phase smears the step backward (acausal) — the two paths are genuinely distinct, got {}", zero[3]);
    }

    #[test]
    fn disabled_spec_is_identity() {
        let spec = FilterSpec { kind: FilterKind::HighPass { cutoff_hz: 1.0, order: 2 }, enabled: false };
        let chain = FilterChain::design(&[spec], 256.0);
        assert!(chain.is_empty());
    }

    #[test]
    fn high_pass_removes_dc() {
        let fs = 256.0;
        let chain = FilterChain::design(&[hp(1.0, 4)], fs as f32);
        assert!(!chain.is_empty());

        let mut buf = vec![5.0f64; 4096];
        chain.apply_zero_phase(&mut buf);

        // Interior (away from edge transients) must settle to ~0.
        let mid = buf[2048];
        assert!(mid.abs() < 1e-3, "DC not removed: mid = {mid}");
    }

    #[test]
    fn high_pass_preserves_passband() {
        let fs = 256.0;
        let f_sig = 40.0; // well above the 1 Hz cutoff
        let chain = FilterChain::design(&[hp(1.0, 4)], fs as f32);

        let n = 4096;
        let mut buf: Vec<f64> =
            (0..n).map(|i| (2.0 * PI * f_sig * i as f64 / fs).sin()).collect();
        chain.apply_zero_phase(&mut buf);

        // Peak amplitude in the interior should stay ≈ 1 (passband gain ~1).
        let peak = buf[1024..3072].iter().fold(0.0f64, |m, &v| m.max(v.abs()));
        assert!((peak - 1.0).abs() < 0.05, "passband amplitude off: peak = {peak}");
    }

    #[test]
    fn zero_phase_is_symmetric() {
        // A symmetric input must yield a symmetric output (no time lag) — the
        // defining property of zero-phase filtering.
        let fs = 256.0;
        let chain = FilterChain::design(&[hp(2.0, 2)], fs as f32);

        let n = 2048;
        let c = (n - 1) as f64 / 2.0;
        let mut buf: Vec<f64> =
            (0..n).map(|i| (-((i as f64 - c) / 50.0).powi(2)).exp()).collect();
        chain.apply_zero_phase(&mut buf);

        for i in 0..n / 2 {
            let a = buf[i];
            let b = buf[n - 1 - i];
            assert!((a - b).abs() < 1e-9, "asymmetry at {i}: {a} vs {b}");
        }
    }

    #[test]
    fn warmup_grows_as_cutoff_drops() {
        let fs = 256.0;
        let low = FilterChain::design(&[hp(0.5, 2)], fs as f32).warmup_samples();
        let high = FilterChain::design(&[hp(5.0, 2)], fs as f32).warmup_samples();
        assert!(low > high, "lower cutoff should need a longer warmup: {low} vs {high}");
        assert!(high > 0);
    }

    fn spec(kind: FilterKind) -> FilterSpec { FilterSpec { kind, enabled: true } }

    /// Amplitude of `freq` (Hz) at the interior of a filtered sine — a crude
    /// magnitude-response probe.
    fn response(chain: &FilterChain, freq: f64, fs: f64) -> f64 {
        let n = 8192;
        let mut buf: Vec<f64> =
            (0..n).map(|i| (2.0 * PI * freq * i as f64 / fs).sin()).collect();
        chain.apply_zero_phase(&mut buf);
        buf[n / 4..3 * n / 4].iter().fold(0.0f64, |m, &v| m.max(v.abs()))
    }

    #[test]
    fn low_pass_passes_low_blocks_high() {
        let fs = 256.0;
        let chain = FilterChain::design(
            &[spec(FilterKind::LowPass { cutoff_hz: 20.0, order: 4 })], fs as f32);
        assert!(response(&chain, 2.0, fs) > 0.95, "low freq should pass");
        assert!(response(&chain, 80.0, fs) < 0.05, "high freq should be blocked");
    }

    #[test]
    fn band_pass_passes_mid_blocks_edges() {
        let fs = 256.0;
        let chain = FilterChain::design(
            &[spec(FilterKind::BandPass { low_hz: 5.0, high_hz: 40.0, order: 4 })], fs as f32);
        assert!(response(&chain, 20.0, fs) > 0.9,  "in-band should pass");
        assert!(response(&chain, 0.5, fs)  < 0.2,  "below band should be attenuated");
        assert!(response(&chain, 100.0, fs) < 0.1, "above band should be attenuated");
    }

    #[test]
    fn notch_rejects_target_passes_others() {
        let fs = 512.0;
        let chain = FilterChain::design(
            &[spec(FilterKind::Notch { freq_hz: 50.0, q: 30.0 })], fs as f32);
        assert!(response(&chain, 50.0, fs) < 0.2,  "target freq should be notched");
        assert!(response(&chain, 10.0, fs) > 0.9,  "far-below freq should pass");
        assert!(response(&chain, 120.0, fs) > 0.9, "far-above freq should pass");
    }

    #[test]
    fn notch_warmup_grows_with_q() {
        let fs = 256.0;
        let lo_q = FilterChain::design(
            &[spec(FilterKind::Notch { freq_hz: 50.0, q: 5.0 })], fs as f32).warmup_samples();
        let hi_q = FilterChain::design(
            &[spec(FilterKind::Notch { freq_hz: 50.0, q: 50.0 })], fs as f32).warmup_samples();
        assert!(hi_q > lo_q, "higher Q rings longer: {hi_q} vs {lo_q}");
    }

    #[test]
    fn spread_windows_whole_file_when_short() {
        // Recording within budget ⇒ a single window covering it all.
        assert_eq!(spread_windows(120.0, 200.0, 25.0), vec![(0.0, 120.0)]);
        assert_eq!(spread_windows(200.0, 200.0, 25.0), vec![(0.0, 200.0)]);
    }

    #[test]
    fn spread_windows_spreads_and_clamps_for_long_files() {
        let dur = 1000.0;
        let w = spread_windows(dur, 200.0, 25.0);
        assert_eq!(w.len(), 8, "round(200/25) windows");
        // Every window is 25 s, in order, and within [0, dur].
        for (a, b) in &w {
            assert!(*a >= 0.0 && *b <= dur, "clamped to file: ({a}, {b})");
            assert!((b - a - 25.0).abs() < 1e-9, "window is window_s long");
        }
        assert!(w.windows(2).all(|p| p[0].0 <= p[1].0), "left-to-right");
        assert!(w[0].0 >= 0.0 && w.last().unwrap().1 <= dur);
    }
}
