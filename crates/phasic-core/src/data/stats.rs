//! Reductions over `f32` sample slices — the one place the f64-accumulator rule lives.
//!
//! Samples are stored `f32` ([`super::PlotCache`]) because every source produces `f32`:
//! `io::SignalSource::read_raw` returns `Vec<Vec<f32>>`, and even a `double64` XDF stream
//! is narrowed at the read boundary.  Storing them wider invented precision that was never
//! measured, and made every per-frame pass move twice the bytes.
//!
//! Storage width and *accumulator* width are different decisions, though, and this module
//! exists so the second one is made once.  Summing a million `f32`s into an `f32` loses the
//! tail: once the running total is large, each new sample is small enough that the add
//! rounds away entirely, and the mean drifts.  Every reduction here therefore accumulates
//! in `f64` and returns `f64` — call these rather than hand-rolling `iter().sum::<f32>()`.
//!
//! (Timestamps are the other half of the rule and stay `f64` outright: absolute LSL time is
//! ~1e9, where an `f32` ulp is ~64 s.  That's why `ui::plot` rebases to an epoch before
//! narrowing for the GPU.)

/// Mean of the **finite** values, accumulated in `f64`.  `0.0` for an empty (or all
/// non-finite) slice.  Skipping NaN/±∞ matters: the cache mean-subtracts every point by
/// this, so a single NaN sample used to turn a whole channel's trace into NaN (blank).
pub fn mean(xs: &[f32]) -> f64 {
    // The f64 accumulator is the whole point — see the module docs.
    let (mut sum, mut n) = (0.0f64, 0usize);
    for &v in xs {
        if v.is_finite() { sum += v as f64; n += 1; }
    }
    if n == 0 { 0.0 } else { sum / n as f64 }
}

/// `(min, max)`.  `(0.0, 0.0)` for an empty slice, matching what the cache wants for a
/// channel with no points (rather than the ±∞ a bare fold would yield).
pub fn min_max(xs: &[f32]) -> (f64, f64) {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &v in xs {
        let v = v as f64;
        if v < lo { lo = v; }
        if v > hi { hi = v; }
    }
    if !lo.is_finite() || !hi.is_finite() { (0.0, 0.0) } else { (lo, hi) }
}

/// Robust spread: the p98 − p2 distance, in the samples' own unit.
///
/// Only two order statistics are wanted, so this quickselects each (O(n)) rather than
/// sorting (O(n log n)).  `scratch` is reordered in place and is the caller's to reuse —
/// the trace itself must not be touched, since its order *is* the plotted time axis.
///
/// `0.0` for an empty slice.
pub fn spread_p2_p98(xs: &[f32], scratch: &mut Vec<f32>) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    scratch.clear();
    scratch.extend(xs.iter().copied().filter(|v| v.is_finite()));
    if scratch.is_empty() {
        return 0.0;
    }
    let cmp  = |a: &f32, b: &f32| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal);
    let m    = scratch.len();
    let lo_i = (m as f64 * 0.02) as usize;
    let hi_i = ((m as f64 * 0.98) as usize).min(m - 1);
    // Select p2; everything ≥ it lands in the upper partition `hi_side`, where p98
    // (hi_i > lo_i) then lives at offset hi_i - lo_i - 1.
    let (_, &mut lo, hi_side) = scratch.select_nth_unstable_by(lo_i, cmp);
    let hi = if hi_i > lo_i {
        *hi_side.select_nth_unstable_by(hi_i - lo_i - 1, cmp).1
    } else {
        lo
    };
    (hi as f64 - lo as f64).abs()
}

/// Widen to `f64` for the DSP layer, which computes in `f64` throughout (`dsp::welch`,
/// `FilterChain`, ICA).  Storage is `f32`; analysis input is not, so the conversion happens
/// here at the boundary — off the per-frame path, where it costs nothing worth counting.
pub fn to_f64(xs: &[f32]) -> Vec<f64> {
    xs.iter().map(|&v| v as f64).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mean_of_empty_is_zero() {
        assert_eq!(mean(&[]), 0.0);
    }

    #[test]
    fn mean_is_exact_for_representable_values() {
        assert_eq!(mean(&[1.0, 2.0, 3.0, 4.0]), 2.5);
        assert_eq!(mean(&[-2.0, 2.0]), 0.0);
    }

    #[test]
    fn mean_accumulates_in_f64_not_f32() {
        // The reason this module exists — absorption.  Lead with 2^27, then add 1.0 a
        // million times.  2^27 is exactly representable in f32 but its ulp there is 16, so
        // every `+1.0` rounds straight back to the same float: an f32 accumulator swallows
        // the entire tail and the sum never moves.  (The magnitudes matter: below 2^24 an
        // f32's ulp is ≤ 1 and the same adds are exact, which is why a smaller example
        // would show no drift at all and prove nothing.)
        const BIG: f32 = (1u32 << 27) as f32; // 134_217_728 — exact in f32, ulp = 16
        const N:   usize = 1_000_000;
        let mut xs = vec![BIG];
        xs.extend(std::iter::repeat_n(1.0f32, N));

        // Exact: every value is an integer and the total is well under 2^53, so an f64
        // accumulator is not merely close, it is exact.
        let want = (BIG as f64 + N as f64) / (N + 1) as f64;
        let got  = mean(&xs);
        assert!((got - want).abs() < 1e-9, "f64 accumulator must be exact here: {got} vs {want}");

        // And the bug it prevents: the same sum in f32 loses all million addends.
        let f32_sum = xs.iter().sum::<f32>() as f64 / xs.len() as f64;
        assert!((f32_sum - want).abs() > 0.5,
                "an f32 accumulator should visibly drift here — if it doesn't, this test \
                 no longer guards anything: {f32_sum} vs {want}");
    }

    #[test]
    fn min_max_of_empty_is_zeroes_not_infinities() {
        assert_eq!(min_max(&[]), (0.0, 0.0));
    }

    #[test]
    fn min_max_spans_the_slice() {
        assert_eq!(min_max(&[3.0, -1.0, 7.0, 0.0]), (-1.0, 7.0));
    }

    #[test]
    fn spread_ignores_the_extreme_tails() {
        // 0..=99 with two wild outliers.  p2/p98 must reject them, so the spread stays
        // ~the bulk's range rather than blowing out to the outliers'.  That robustness is
        // the whole reason the row scale uses percentiles and not min/max.
        let mut xs: Vec<f32> = (0..100).map(|i| i as f32).collect();
        xs.push(-100_000.0);
        xs.push(100_000.0);
        let mut scratch = Vec::new();
        let spread = spread_p2_p98(&xs, &mut scratch);
        assert!(spread < 150.0, "outliers must not dominate the spread, got {spread}");
        assert!(spread > 50.0,  "but the bulk's real range must survive, got {spread}");
    }

    #[test]
    fn spread_of_empty_is_zero() {
        let mut scratch = Vec::new();
        assert_eq!(spread_p2_p98(&[], &mut scratch), 0.0);
    }

    #[test]
    fn spread_leaves_the_input_untouched() {
        // The trace's order is the plotted time axis: reordering it in place would
        // scramble the waveform.  Quickselect must only ever touch the scratch copy.
        let xs: Vec<f32> = vec![5.0, 1.0, 4.0, 2.0, 3.0];
        let before = xs.clone();
        let mut scratch = Vec::new();
        spread_p2_p98(&xs, &mut scratch);
        assert_eq!(xs, before, "the trace must not be reordered");
    }

    #[test]
    fn spread_scratch_is_reusable_across_calls() {
        // Scratch is passed in so a per-channel loop allocates once, not per channel.
        // A stale, longer scratch must not leak into the next channel's answer.
        let mut scratch = Vec::new();
        let long: Vec<f32> = (0..1000).map(|i| i as f32).collect();
        let big = spread_p2_p98(&long, &mut scratch);
        let small = spread_p2_p98(&[1.0, 1.0, 1.0], &mut scratch);
        assert!(big > 900.0, "sanity: {big}");
        assert_eq!(small, 0.0, "a flat trace has zero spread regardless of scratch history");
    }
}
