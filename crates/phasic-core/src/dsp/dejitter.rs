//! Pure timestamp math: turn a stream of irregular per-sample timestamps into the
//! regular grid the rest of the app assumes.
//!
//! Every [`SignalSource`](crate::io::SignalSource) exposes a single scalar `sfreq()`
//! and derives sample times as `index / sfreq` — the timeline *is* the index.  A live
//! LSL stream satisfies that for free because the inlet dejitters
//! (`ClockSync | Dejitter | Monotonize`, see `io/lsl.rs`).  An **XDF file** does not:
//! it stores the raw, jittery arrival timestamp of every sample, and each stream ran
//! on its own unsynchronised clock.  Reconstructing the regular grid is therefore a
//! precondition for opening one at all.
//!
//! The approach mirrors pyxdf (the reference reader), so files open here the way
//! researchers expect them to open there:
//!
//! - **Segment** the samples wherever the gap between timestamps is too large to be
//!   jitter — that is a genuine break in recording, not noise ([`segments`]).
//! - **Fit a line** of timestamp against sample index within each segment and replace
//!   the timestamps with the fit ([`dejitter`]).  Jitter is zero-mean about the true
//!   clock, so least squares recovers it.
//! - **Map clocks** between streams from the offset measurements XDF records
//!   alongside the data ([`apply_clock_offsets`]), fitting each **clock range**
//!   separately so a machine that restarted mid-recording doesn't poison the fit
//!   ([`clock_ranges`]).
//!
//! No IO, no XDF types, no UI — just slices in, values out.
//!
//! ## Known limitation
//!
//! pyxdf fits clock offsets with a Huber/ADMM *robust* regression; this uses plain least
//! squares. Clock **resets** are handled ([`clock_ranges`]) and obvious placeholder rows
//! are dropped, so what remains unguarded is a range containing wild but non-placeholder
//! outliers, which would tilt its line. Revisit if such a file shows up.

use std::ops::Range;

/// Default break threshold (s): a gap this large is a recording break, never jitter.
/// pyxdf's `jitter_break_threshold_seconds`.
pub const BREAK_S: f64 = 1.0;

/// Default break threshold in samples — a gap worth this many nominal periods is a
/// break.  pyxdf's `jitter_break_threshold_samples`.  Both thresholds apply; the
/// *larger* wins, so a fast stream isn't cut at every hiccup.
pub const BREAK_SAMPLES: f64 = 500.0;

/// Jump in the *offset value* (s) that means the clock was reset rather than drifted.
/// pyxdf's `clock_reset_threshold_offset_seconds`.
///
/// Two machines' clocks drift apart by microseconds to milliseconds; a whole second of
/// step change is not drift, it is one of the clocks restarting.
pub const RESET_OFFSET_S: f64 = 1.0;

/// A stream's reconstructed timeline.
#[derive(Debug, Clone, PartialEq)]
pub struct Dejittered {
    /// Timestamps replaced by the per-segment linear fit, same length as the input.
    pub timestamps: Vec<f64>,
    /// The rate actually observed, pooled across segments — `sum(n-1) / sum(duration)`.
    /// Differs from the nominal rate when the device's true clock drifts; this is the
    /// one to build the source's `sfreq()` from.
    pub effective_srate: f64,
    /// Segment index ranges, in order — non-contiguous only where a break was found.
    pub segments: Vec<Range<usize>>,
}

/// Least-squares fit of `ys` against `xs`, returning `(slope, intercept)`.
///
/// Returns `None` when the fit is not determined: fewer than two points, or every `x`
/// identical (a vertical line has no slope).  Callers decide what to do with a stream
/// too short to fit rather than getting a silent `NaN`.
pub fn linear_fit(xs: &[f64], ys: &[f64]) -> Option<(f64, f64)> {
    let n = xs.len().min(ys.len());
    if n < 2 { return None; }
    let inv    = 1.0 / n as f64;
    let mean_x = xs[..n].iter().sum::<f64>() * inv;
    let mean_y = ys[..n].iter().sum::<f64>() * inv;
    // Centred form: numerically steadier than the raw sum-of-products, which matters
    // here because LSL timestamps are seconds-since-boot — large values, tiny spread.
    let mut sxx = 0.0;
    let mut sxy = 0.0;
    for i in 0..n {
        let dx = xs[i] - mean_x;
        sxx += dx * dx;
        sxy += dx * (ys[i] - mean_y);
    }
    if sxx <= 0.0 { return None; }
    let slope = sxy / sxx;
    Some((slope, mean_y - slope * mean_x))
}

/// Split `timestamps` where the step between neighbours is too big to be jitter.
///
/// The threshold is `max(break_s, break_samples / nominal_srate)` — pyxdf's rule.  Both
/// bounds matter: the absolute one catches a break in a slow stream, the sample-count
/// one keeps a fast stream from being cut at every scheduling hiccup.  A non-positive
/// `nominal_srate` (an irregular stream) leaves only the absolute bound.
///
/// Always returns at least one segment for a non-empty input.
pub fn segments(timestamps: &[f64], nominal_srate: f64, break_s: f64, break_samples: f64) -> Vec<Range<usize>> {
    if timestamps.is_empty() { return Vec::new(); }
    let by_count  = if nominal_srate > 0.0 { break_samples / nominal_srate } else { 0.0 };
    let threshold = break_s.max(by_count);
    let mut out   = Vec::new();
    let mut start = 0;
    for i in 1..timestamps.len() {
        // A backwards step is always a break: no amount of jitter reorders a monotonic
        // clock, so this is a reset or a stitched-together file.
        let step = timestamps[i] - timestamps[i - 1];
        if step > threshold || step < 0.0 {
            out.push(start..i);
            start = i;
        }
    }
    out.push(start..timestamps.len());
    out
}

/// Replace jittery timestamps with a per-segment linear fit against sample index, and
/// report the rate actually observed.
///
/// Segments shorter than two samples keep their original timestamps — there is nothing
/// to fit — and contribute nothing to the rate estimate.
///
/// `effective_srate` falls back to `nominal_srate` when no segment was long enough to
/// measure (a stream of one sample, say), so callers always get a usable rate.
pub fn dejitter(timestamps: &[f64], nominal_srate: f64) -> Dejittered {
    dejitter_with(timestamps, nominal_srate, BREAK_S, BREAK_SAMPLES)
}

/// [`dejitter`] with explicit break thresholds — the seam the tests drive.
pub fn dejitter_with(timestamps: &[f64], nominal_srate: f64, break_s: f64, break_samples: f64) -> Dejittered {
    let segs = segments(timestamps, nominal_srate, break_s, break_samples);
    let mut out = timestamps.to_vec();
    // Pooled rate: total intervals over total time, so a long segment counts for more
    // than a short one (pyxdf's weighting).  Counting each segment's rate equally would
    // let a 3-sample fragment drag the estimate as hard as a 10-minute run.
    let mut intervals = 0.0;
    let mut duration  = 0.0;
    for seg in &segs {
        let n = seg.len();
        if n < 2 { continue; }
        let idx: Vec<f64> = (0..n).map(|i| i as f64).collect();
        if let Some((slope, intercept)) = linear_fit(&idx, &timestamps[seg.clone()]) {
            for (k, i) in seg.clone().enumerate() {
                out[i] = intercept + slope * k as f64;
            }
            // Use the *fitted* span, not the raw endpoints: the endpoints carry the
            // jitter we just removed.
            if slope > 0.0 {
                intervals += (n - 1) as f64;
                duration  += slope * (n - 1) as f64;
            }
        }
    }
    let effective_srate = if duration > 0.0 { intervals / duration } else { nominal_srate };
    Dejittered { timestamps: out, effective_srate, segments: segs }
}

/// Map `timestamps` onto the synchronised clock using XDF's recorded clock-offset
/// measurements — `(collection_time, offset)` pairs from the file's ClockOffset chunks.
///
/// Each stream timestamps its samples with its *own* machine's clock; the offsets are
/// periodic measurements of how far that clock sits from the recorder's.  Fitting a line
/// through them and adding it back is what puts two streams on one timebase — without
/// this, an EEG and an IMU stream recorded on different machines never line up.
///
/// A single offset is applied as a constant (one point determines no slope); no offsets
/// leaves the timestamps untouched, which is correct for a single-machine recording
/// where the clocks are already the same.
///
/// Entries with a non-positive or non-finite collection time are **discarded** as
/// placeholders rather than fitted. LSL's clock is seconds-since-boot, so a real
/// measurement is never stamped at zero — but writers do emit `(0, 0)` rows (a Mentalab
/// recording in hand has one), and against measurements clustered around t ≈ 540 000 such
/// a point is a huge leverage outlier that would drag the whole fit.  This is the cheap
/// half of what pyxdf's robust fit buys; see the module note on that limitation.
pub fn apply_clock_offsets(timestamps: &mut [f64], offsets: &[(f64, f64)]) {
    let offsets: Vec<(f64, f64)> = offsets.iter().copied()
        .filter(|(t, v)| t.is_finite() && *t > 0.0 && v.is_finite())
        .collect();
    if offsets.is_empty() { return; }

    // One fit per clock range.  Fitting a single line across a reset is meaningless: the
    // ranges either side describe different clocks.
    let fits: Vec<Fit> = clock_ranges(&offsets, RESET_OFFSET_S).into_iter()
        .map(|r| Fit::of(&offsets[r]))
        .collect();

    for t in timestamps.iter_mut() {
        // Pick the range this sample was recorded under.  After a reset the sample
        // timestamps jump too, so a stamp near one range's collection times and 650 000 s
        // from the other's is not ambiguous — nearest span wins.  A stamp *outside* every
        // span (samples recorded before the first offset measurement, which is normal —
        // the writer measures the offset a moment after the stream starts) attaches to the
        // nearest range, which is what pyxdf does too.
        let Some(f) = fits.iter().min_by(|a, b| a.distance(*t).total_cmp(&b.distance(*t))) else { continue };
        *t += f.intercept + f.slope * *t;
    }
}

/// A clock range's fitted offset line, plus the span of collection times it was fitted
/// over (which is what decides the samples it applies to).
struct Fit {
    slope:     f64,
    intercept: f64,
    lo:        f64,
    hi:        f64,
}

/// Robust (Huber IRLS) linear fit `y ≈ intercept + slope * x`, centered on `x` for
/// numerical stability on large timestamps (e.g. `t ≈ 540_000 s`).  Down-weights isolated
/// clock-offset outliers instead of letting a single bad probe tilt the whole stream's clock.
pub fn robust_linear_fit(xs: &[f64], ys: &[f64]) -> Option<(f64, f64)> {
    let (mut slope, mut intercept) = linear_fit(xs, ys)?;
    let n = xs.len();
    if n < 3 {
        return Some((slope, intercept));
    }
    let x_ref = xs.iter().sum::<f64>() / n as f64;
    let mut weights = vec![1.0f64; n];
    let mut res = vec![0.0f64; n];

    for _ in 0..15 {
        for i in 0..n {
            res[i] = (ys[i] - (intercept + slope * xs[i])).abs();
        }
        let mut sorted = res.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let med = if n % 2 == 1 { sorted[n / 2] } else { 0.5 * (sorted[n / 2 - 1] + sorted[n / 2]) };
        let scale = med * 1.4826;
        if scale <= 1e-12 {
            break;
        }
        let delta = 1.345 * scale;
        for i in 0..n {
            weights[i] = if res[i] <= delta { 1.0 } else { delta / res[i] };
        }
        let w_sum: f64 = weights.iter().sum();
        if w_sum <= 0.0 { break; }
        let mx = xs.iter().zip(&weights).map(|(&x, &w)| (x - x_ref) * w).sum::<f64>() / w_sum;
        let my = ys.iter().zip(&weights).map(|(&y, &w)| y * w).sum::<f64>() / w_sum;
        let (mut sxx, mut sxy) = (0.0f64, 0.0f64);
        for i in 0..n {
            let dx = (xs[i] - x_ref) - mx;
            sxx += weights[i] * dx * dx;
            sxy += weights[i] * dx * (ys[i] - my);
        }
        if sxx <= 1e-24 { break; }
        let new_slope = sxy / sxx;
        let new_intercept = my - new_slope * (x_ref + mx);
        let diff = (new_slope - slope).abs() + (new_intercept - intercept).abs();
        slope = new_slope;
        intercept = new_intercept;
        if diff < 1e-12 {
            break;
        }
    }
    Some((slope, intercept))
}

impl Fit {
    fn of(offsets: &[(f64, f64)]) -> Fit {
        let lo = offsets.first().map_or(0.0, |o| o.0);
        let hi = offsets.last().map_or(lo, |o| o.0);
        let xs: Vec<f64> = offsets.iter().map(|o| o.0).collect();
        let ys: Vec<f64> = offsets.iter().map(|o| o.1).collect();
        match robust_linear_fit(&xs, &ys) {
            Some((slope, intercept)) => Fit { slope, intercept, lo, hi },
            // One measurement, or several at the same instant: no slope is determined, but
            // their level is still the best estimate of the offset.
            None => {
                let mean = if ys.is_empty() { 0.0 } else { ys.iter().sum::<f64>() / ys.len() as f64 };
                Fit { slope: 0.0, intercept: mean, lo, hi }
            }
        }
    }

    /// How far `t` sits outside this range's collection-time span; `0.0` when inside.
    fn distance(&self, t: f64) -> f64 {
        if t < self.lo { self.lo - t } else if t > self.hi { t - self.hi } else { 0.0 }
    }
}

/// Split clock-offset measurements into ranges at **clock resets** — points where the
/// recorder's or the sender's clock restarted, so the offsets either side describe
/// different clocks and must not share a fit.
///
/// A reset is where the collection time steps *backwards* (a monotonic clock cannot do
/// that), or where the offset *value* jumps by more than `reset_offset_s` (drift is
/// microseconds; a second is a restart).
///
/// Always returns at least one range for a non-empty input.
pub fn clock_ranges(offsets: &[(f64, f64)], reset_offset_s: f64) -> Vec<Range<usize>> {
    if offsets.is_empty() { return Vec::new(); }
    let mut out   = Vec::new();
    let mut start = 0;
    for i in 1..offsets.len() {
        let back = offsets[i].0 < offsets[i - 1].0;
        let jump = (offsets[i].1 - offsets[i - 1].1).abs() > reset_offset_s;
        if back || jump {
            out.push(start..i);
            start = i;
        }
    }
    out.push(start..offsets.len());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-jitter in ±`amp`, so the tests never depend on an RNG.
    fn jitter(i: usize, amp: f64) -> f64 {
        // An irrational multiplier makes the sequence non-repeating over our lengths.
        let phase = (i as f64 * 12.9898).sin() * 43758.5453;
        (phase - phase.floor() - 0.5) * 2.0 * amp
    }

    // ── linear_fit ────────────────────────────────────────────────────────────

    #[test]
    fn fit_recovers_an_exact_line() {
        let xs: Vec<f64> = (0..10).map(|i| i as f64).collect();
        let ys: Vec<f64> = xs.iter().map(|x| 3.0 * x + 7.0).collect();
        let (slope, intercept) = linear_fit(&xs, &ys).unwrap();
        assert!((slope - 3.0).abs() < 1e-12);
        assert!((intercept - 7.0).abs() < 1e-12);
    }

    #[test]
    fn fit_is_stable_on_large_offsets() {
        // LSL stamps are seconds-since-boot: ~1e5 with a spread of ~1.  The centred
        // form must not lose the slope in the offset.
        let xs: Vec<f64> = (0..100).map(|i| i as f64).collect();
        let ys: Vec<f64> = xs.iter().map(|x| 0.004 * x + 123_456.789).collect();
        let (slope, intercept) = linear_fit(&xs, &ys).unwrap();
        assert!((slope - 0.004).abs() < 1e-12, "slope = {slope}");
        assert!((intercept - 123_456.789).abs() < 1e-6, "intercept = {intercept}");
    }

    #[test]
    fn fit_is_undetermined_below_two_points() {
        assert_eq!(linear_fit(&[], &[]), None);
        assert_eq!(linear_fit(&[1.0], &[2.0]), None);
    }

    #[test]
    fn fit_is_undetermined_for_a_vertical_line() {
        // Every x identical → no slope exists.  Must be None, not NaN.
        assert_eq!(linear_fit(&[5.0, 5.0, 5.0], &[1.0, 2.0, 3.0]), None);
    }

    // ── segments ──────────────────────────────────────────────────────────────

    #[test]
    fn a_clean_stream_is_one_segment() {
        let ts: Vec<f64> = (0..100).map(|i| i as f64 * 0.004).collect();
        assert_eq!(segments(&ts, 250.0, BREAK_S, BREAK_SAMPLES), vec![0..100]);
    }

    #[test]
    fn empty_input_has_no_segments() {
        assert!(segments(&[], 250.0, BREAK_S, BREAK_SAMPLES).is_empty());
    }

    #[test]
    fn a_long_gap_splits_the_stream() {
        // 50 samples at 250 Hz, a 5 s stop, then 50 more.  5 s clears both thresholds
        // (max(1.0, 500/250 = 2.0) = 2.0).
        let mut ts: Vec<f64> = (0..50).map(|i| i as f64 * 0.004).collect();
        let resume = ts[49] + 5.0;
        ts.extend((0..50).map(|i| resume + i as f64 * 0.004));
        assert_eq!(segments(&ts, 250.0, BREAK_S, BREAK_SAMPLES), vec![0..50, 50..100]);
    }

    #[test]
    fn jitter_alone_never_splits() {
        // Jitter of half a sample period must not be mistaken for a break.
        let ts: Vec<f64> = (0..500).map(|i| i as f64 * 0.004 + jitter(i, 0.002)).collect();
        assert_eq!(segments(&ts, 250.0, BREAK_S, BREAK_SAMPLES), vec![0..500]);
    }

    #[test]
    fn the_sample_threshold_dominates_for_a_fast_stream() {
        // At 5 kHz, 500 samples = 0.1 s — below the 1 s absolute floor, so the
        // absolute bound wins and a 0.5 s gap is NOT a break.
        let ts = vec![0.0, 0.5];
        assert_eq!(segments(&ts, 5000.0, BREAK_S, BREAK_SAMPLES), vec![0..2]);
        // At 100 Hz, 500 samples = 5 s, so the sample bound wins and 3 s is not a break
        // even though it clears the 1 s floor.
        let ts = vec![0.0, 3.0];
        assert_eq!(segments(&ts, 100.0, BREAK_S, BREAK_SAMPLES), vec![0..2]);
        // …but 6 s clears it.
        let ts = vec![0.0, 6.0];
        assert_eq!(segments(&ts, 100.0, BREAK_S, BREAK_SAMPLES), vec![0..1, 1..2]);
    }

    #[test]
    fn an_irregular_stream_uses_only_the_absolute_bound() {
        // nominal_srate = 0 (a marker stream): the sample-count bound is meaningless.
        let ts = vec![0.0, 0.5, 2.0];
        assert_eq!(segments(&ts, 0.0, BREAK_S, BREAK_SAMPLES), vec![0..2, 2..3]);
    }

    #[test]
    fn a_backwards_step_is_always_a_break() {
        // A clock reset, however small — never jitter.
        let ts = vec![0.0, 0.004, 0.008, 0.001, 0.005];
        assert_eq!(segments(&ts, 250.0, BREAK_S, BREAK_SAMPLES), vec![0..3, 3..5]);
    }

    // ── dejitter ──────────────────────────────────────────────────────────────

    #[test]
    fn dejitter_recovers_the_true_clock_from_jittered_stamps() {
        // True clock: 250 Hz from t0 = 10.0, buried in ±2 ms of jitter.
        let truth: Vec<f64> = (0..1000).map(|i| 10.0 + i as f64 * 0.004).collect();
        let noisy: Vec<f64> = truth.iter().enumerate().map(|(i, t)| t + jitter(i, 0.002)).collect();
        let d = dejitter(&noisy, 250.0);
        assert_eq!(d.segments, vec![0..1000]);
        assert!((d.effective_srate - 250.0).abs() < 0.1, "rate = {}", d.effective_srate);
        // Every recovered stamp is far closer to truth than the jitter it carried.
        for (i, (got, want)) in d.timestamps.iter().zip(&truth).enumerate() {
            assert!((got - want).abs() < 2e-4, "sample {i}: {got} vs {want}");
        }
    }

    #[test]
    fn dejitter_reports_the_real_rate_not_the_nominal_one() {
        // A device claiming 250 Hz but actually running at 249 Hz — exactly the drift
        // this exists to catch.
        let ts: Vec<f64> = (0..1000).map(|i| i as f64 / 249.0).collect();
        let d = dejitter(&ts, 250.0);
        assert!((d.effective_srate - 249.0).abs() < 1e-6, "rate = {}", d.effective_srate);
    }

    #[test]
    fn dejitter_fits_each_segment_independently() {
        // Two runs at the same rate either side of a 10 s stop.  The break must not be
        // absorbed into one fit (which would smear the gap across every sample).
        let mut ts: Vec<f64> = (0..50).map(|i| i as f64 * 0.004).collect();
        let resume = 100.0;
        ts.extend((0..50).map(|i| resume + i as f64 * 0.004));
        let d = dejitter(&ts, 250.0);
        assert_eq!(d.segments, vec![0..50, 50..100]);
        assert!((d.timestamps[0] - 0.0).abs() < 1e-9);
        assert!((d.timestamps[50] - resume).abs() < 1e-9, "segment 2 starts at {}", d.timestamps[50]);
        assert!((d.effective_srate - 250.0).abs() < 1e-6);
    }

    #[test]
    fn the_pooled_rate_favours_the_longer_segment() {
        // A 500-sample run at 250 Hz plus a 3-sample fragment at ~100 Hz.  Weighting
        // segments equally would drag the estimate far below 250; pooling barely moves.
        let mut ts: Vec<f64> = (0..500).map(|i| i as f64 * 0.004).collect();
        let resume = ts[499] + 50.0;
        ts.extend((0..3).map(|i| resume + i as f64 * 0.01));
        let d = dejitter(&ts, 250.0);
        assert_eq!(d.segments, vec![0..500, 500..503]);
        assert!(d.effective_srate > 240.0, "rate = {} — fragment dominated", d.effective_srate);
    }

    #[test]
    fn degenerate_streams_keep_their_stamps_and_the_nominal_rate() {
        // Nothing to fit → fall back rather than emit NaN.
        let d = dejitter(&[], 250.0);
        assert!(d.timestamps.is_empty());
        assert_eq!(d.effective_srate, 250.0);

        let d = dejitter(&[42.0], 250.0);
        assert_eq!(d.timestamps, vec![42.0]);
        assert_eq!(d.effective_srate, 250.0);
        assert_eq!(d.segments, vec![0..1]);
    }

    #[test]
    fn a_short_segment_keeps_its_original_stamps() {
        // Lone sample after a break: no fit possible, so it must pass through untouched
        // rather than be dropped or zeroed.
        let ts = vec![0.0, 0.004, 0.008, 100.0];
        let d = dejitter(&ts, 250.0);
        assert_eq!(d.segments, vec![0..3, 3..4]);
        assert_eq!(d.timestamps[3], 100.0);
    }

    // ── apply_clock_offsets ───────────────────────────────────────────────────

    #[test]
    fn no_offsets_leaves_timestamps_alone() {
        // Single-machine recording: the clocks are already the same.
        let mut ts = vec![1.0, 2.0, 3.0];
        apply_clock_offsets(&mut ts, &[]);
        assert_eq!(ts, vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn one_offset_applies_as_a_constant() {
        let mut ts = vec![1.0, 2.0, 3.0];
        apply_clock_offsets(&mut ts, &[(100.0, 0.5)]);
        assert_eq!(ts, vec![1.5, 2.5, 3.5]);
    }

    #[test]
    fn offsets_are_fitted_and_extrapolated() {
        // Offset drifting 0.001 s per second, measured at t = 10 and t = 20.  At t = 30
        // the fit must extrapolate to +0.03, not clamp to the last measurement.
        let mut ts = vec![10.0, 20.0, 30.0];
        apply_clock_offsets(&mut ts, &[(10.0, 0.01), (20.0, 0.02)]);
        assert!((ts[0] - 10.01).abs() < 1e-12, "got {}", ts[0]);
        assert!((ts[1] - 20.02).abs() < 1e-12, "got {}", ts[1]);
        assert!((ts[2] - 30.03).abs() < 1e-12, "got {}", ts[2]);
    }

    #[test]
    fn a_placeholder_offset_at_time_zero_is_discarded() {
        // Straight from a real Mentalab recording: a `(0, 0)` row among measurements
        // clustered at t ≈ 540 000.  Fitted, it drags the line badly; dropped, the
        // remaining points give the true ~-1e-5 offset.
        let real: Vec<(f64, f64)> = (0..20)
            .map(|i| (540_493.0 + i as f64 * 5.0, -1.0e-5))
            .collect();
        let mut with_junk = vec![(0.0, 0.0)];
        with_junk.extend_from_slice(&real);

        let mut a = vec![540_500.0];
        let mut b = vec![540_500.0];
        apply_clock_offsets(&mut a, &real);
        apply_clock_offsets(&mut b, &with_junk);
        assert!((a[0] - b[0]).abs() < 1e-12,
                "the placeholder must not change the result: {} vs {}", a[0], b[0]);
        assert!((b[0] - (540_500.0 - 1.0e-5)).abs() < 1e-9, "got {}", b[0]);
    }

    #[test]
    fn non_finite_offsets_are_discarded() {
        let mut ts = vec![100.0];
        apply_clock_offsets(&mut ts, &[(f64::NAN, 0.5), (100.0, 0.25), (200.0, f64::INFINITY)]);
        assert_eq!(ts, vec![100.25], "only the one real measurement should apply");
    }

    // ── clock resets ──────────────────────────────────────────────────────────

    #[test]
    fn a_clean_offset_list_is_one_range() {
        let offs: Vec<(f64, f64)> = (0..10).map(|i| (100.0 + i as f64, -1e-5)).collect();
        assert_eq!(clock_ranges(&offs, RESET_OFFSET_S), vec![0..10]);
    }

    #[test]
    fn no_offsets_have_no_ranges() {
        assert!(clock_ranges(&[], RESET_OFFSET_S).is_empty());
    }

    #[test]
    fn a_backwards_collection_time_splits_the_ranges() {
        // The shape of clock_resets.xdf: time restarts, and the offset that compensates
        // for it flips sign by the same enormous amount.
        let mut offs: Vec<(f64, f64)> = (0..5).map(|i| (653_156.0 + i as f64 * 5.0, -652_340.28)).collect();
        offs.extend((0..5).map(|i| (104.6 + i as f64 * 5.0, 1121.17)));
        assert_eq!(clock_ranges(&offs, RESET_OFFSET_S), vec![0..5, 5..10]);
    }

    #[test]
    fn a_large_offset_jump_splits_even_when_time_moves_forward() {
        // The sender restarts but the recorder's clock keeps going: times stay monotonic
        // while the measured offset steps by a whole second.  Still a reset.
        let offs = vec![(100.0, 0.001), (105.0, 0.001), (110.0, 5.0), (115.0, 5.0)];
        assert_eq!(clock_ranges(&offs, RESET_OFFSET_S), vec![0..2, 2..4]);
    }

    #[test]
    fn ordinary_drift_never_splits() {
        // Offsets drifting by milliseconds are drift, not resets — this is the common case
        // and must stay one range.
        let offs: Vec<(f64, f64)> = (0..50).map(|i| (100.0 + i as f64 * 5.0, -1e-5 - i as f64 * 1e-6)).collect();
        assert_eq!(clock_ranges(&offs, RESET_OFFSET_S), vec![0..50]);
    }

    #[test]
    fn each_clock_range_is_fitted_independently() {
        // The clock_resets.xdf case end to end: stamps either side of a reset must each be
        // corrected by *their own* range's offset.  A single fit across the reset would
        // collapse them together — which is exactly the bug this exists to prevent.
        let mut offs: Vec<(f64, f64)> = (0..5).map(|i| (653_156.0 + i as f64 * 5.0, -652_340.0)).collect();
        offs.extend((0..5).map(|i| (104.0 + i as f64 * 5.0, 1121.0)));

        // One stamp from each side of the reset.
        let mut ts = vec![653_160.0, 110.0];
        apply_clock_offsets(&mut ts, &offs);
        assert!((ts[0] - (653_160.0 - 652_340.0)).abs() < 1e-6, "pre-reset stamp: {}", ts[0]);
        assert!((ts[1] - (110.0 + 1121.0)).abs() < 1e-6, "post-reset stamp: {}", ts[1]);
        // And they no longer sit on top of each other.
        assert!((ts[0] - ts[1]).abs() > 100.0, "the reset collapsed the timeline: {ts:?}");
    }

    #[test]
    fn stamps_before_the_first_measurement_use_the_nearest_range() {
        // Normal: a writer measures the offset a moment *after* the stream starts, so the
        // first samples precede every measurement.  The example files' README calls this
        // out explicitly — they attach to the first detected segment.
        let mut ts = vec![5.1, 5.9];
        apply_clock_offsets(&mut ts, &[(6.1, -0.1), (7.1, -0.1)]);
        assert!((ts[0] - 5.0).abs() < 1e-9, "got {}", ts[0]);
        assert!((ts[1] - 5.8).abs() < 1e-9, "got {}", ts[1]);
    }

    #[test]
    fn offsets_that_are_all_placeholders_leave_timestamps_alone() {
        // Nothing usable to fit — better untouched than shifted by a fabricated line.
        let mut ts = vec![1.0, 2.0];
        apply_clock_offsets(&mut ts, &[(0.0, 0.0), (-5.0, 0.3)]);
        assert_eq!(ts, vec![1.0, 2.0]);
    }

    #[test]
    fn simultaneous_offsets_fall_back_to_their_mean() {
        // Every measurement at the same instant → no slope, but the level still holds.
        let mut ts = vec![5.0];
        apply_clock_offsets(&mut ts, &[(1.0, 0.2), (1.0, 0.4)]);
        assert!((ts[0] - 5.3).abs() < 1e-12, "got {}", ts[0]);
    }

    #[test]
    fn a_constant_offset_shifts_two_streams_onto_one_clock() {
        // The whole point: stream B's clock runs 3 s ahead, so its stamps must come
        // back to A's frame.
        let a: Vec<f64> = (0..10).map(|i| i as f64 * 0.1).collect();
        let mut b: Vec<f64> = a.iter().map(|t| t + 3.0).collect();
        apply_clock_offsets(&mut b, &[(0.0, -3.0), (1.0, -3.0)]);
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() < 1e-9, "{x} vs {y}");
        }
    }

    #[test]
    fn robust_fit_ignores_clock_offset_outlier() {
        // 9 clean measurements on offset = -2.0 + 1e-5 * t, plus one 400 ms spike.
        let mut offsets: Vec<(f64, f64)> = (1..=10)
            .map(|k| {
                let t = 500_000.0 + k as f64 * 5.0;
                (t, -2.0 + 1e-5 * (t - 500_000.0))
            })
            .collect();
        offsets[4].1 += 0.4; // 400 ms outlier probe (below RESET_OFFSET_S)
        let mut ts = vec![500_025.0];
        apply_clock_offsets(&mut ts, &offsets);
        let want = 500_025.0 + (-2.0 + 1e-5 * 25.0);
        assert!((ts[0] - want).abs() < 5e-4, "outlier tilted fit: got {}, want {}", ts[0], want);
    }
}
