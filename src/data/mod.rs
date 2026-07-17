mod cache;
pub mod live;
pub mod scope;
pub mod session_clock;
pub mod stats;

pub use cache::{assemble_cache, empty_cache, PlotCache};
pub use scope::SweepScope;

use crate::dsp::FilterChain;

/// Build a render-ready cache from full-resolution per-channel samples: zero-phase
/// filter the extended window (if a chain is given), discard the warm-up margins,
/// and envelope-downsample the visible portion.  Shared by both formats' processed
/// decode path (the unfiltered/unmontaged fast paths bypass this entirely).
///
/// Any montage is applied by the caller *before* this (so `raw`/`channel_names`
/// are already the derived channels); montage is memoryless, so only the filter
/// needs the warm-up margin.
///
/// `raw[ch]` holds the window's samples in µV plus `head`/`tail` warm-up samples
/// on each side.  `t_base` is the time of the first *visible* sample (i.e. after
/// `head`); `inv_sf = 1 / sfreq`.
#[allow(clippy::too_many_arguments)]
pub fn processed_cache(
    channel_names:    &[String],
    mut raw:          Vec<Vec<f64>>,
    head:             usize,
    tail:             usize,
    filter:           Option<&FilterChain>,
    target_points:    usize,
    t_base:           f64,
    inv_sf:           f64,
    sfreq:            f32,
    duration_s:       f64,
    fixed_row_height: Option<f64>,
    // Per-sample validity of the *visible* window (`n_raw` entries, i.e. excluding the
    // filter margins), or `None` when every sample is real — the case for any file.
    valid_raw:        Option<&[bool]>,
) -> PlotCache {
    use rayon::prelude::*;

    // Zero-phase filter each channel over the full extended buffer (margins
    // included so the visible region is already settled), in parallel.  Skipped
    // for a montage-only decode (no filter).
    if let Some(f) = filter {
        raw.par_iter_mut().for_each(|ch| f.apply_zero_phase(ch));
    }

    let n_ext     = raw.first().map_or(0, |c| c.len());
    let win_end   = n_ext.saturating_sub(tail);
    let win_start = head.min(win_end);
    let n_raw     = win_end - win_start;

    if n_raw == 0 {
        let rh = fixed_row_height.unwrap_or(100.0);
        return empty_cache(channel_names, sfreq, duration_s, rh);
    }

    let bins        = (target_points / 2).max(1);
    let raw_per_bin = (n_raw + bins - 1) / bins; // ≥ 1
    let envelope    = raw_per_bin >= 2;

    // One flat buffer, filled in parallel over its own per-channel chunks — the filter
    // above works in f64 (it must), and this is where that narrows to the f32 the cache
    // and the GPU both want, exactly once.
    //
    // The flat layout needs one chunk per name, so the two must agree: a montage decode
    // passes the *montage's* names alongside the derived buffers, an untouched one passes
    // the source's alongside its own.  Both hold today; assert it rather than silently
    // zip-truncating (which would drop a channel, or plot an empty row, with no complaint).
    debug_assert_eq!(channel_names.len(), raw.len(),
                     "one name per channel buffer — the flat cache indexes by name count");
    let n_points = view_n_points(n_raw, raw_per_bin, envelope);
    let mut samples = vec![0.0f32; channel_names.len() * n_points];
    samples.par_chunks_mut(n_points.max(1)).zip(raw.par_iter()).for_each(|(dst, ch)| {
        let w = &ch[win_start..win_end];
        if envelope {
            envelope_minmax_into(w, raw_per_bin, dst);
        } else {
            for (d, &s) in dst.iter_mut().zip(w) { *d = s as f32; }
        }
    });

    let timestamps =
        crate::io::view_timestamps(t_base, inv_sf, n_raw, raw_per_bin, envelope);
    let mut cache = assemble_cache(
        channel_names, timestamps, samples, n_points, sfreq, duration_s, fixed_row_height);
    // Carry dropped-sample gaps through the decimation, so the plot can break its trace
    // over them (empty = all valid; see `PlotCache::valid`).
    if let Some(v) = valid_raw {
        if v.iter().any(|&ok| !ok) {
            cache.valid = crate::io::view_valid(v, raw_per_bin, envelope);
        }
    }
    cache
}

/// Min/max envelope of `w`: for each consecutive run of `raw_per_bin` samples,
/// emit that bin's minimum then its maximum.  Output length is
/// `2 * ceil(w.len() / raw_per_bin)`.  Preserves the trace's true vertical
/// extent when decimating, unlike point-thinning.  Extracted from
/// `processed_cache` so the decimation kernel can be tested and benchmarked
/// in isolation.
pub fn envelope_minmax(w: &[f64], raw_per_bin: usize) -> Vec<f64> {
    let step = raw_per_bin.max(1);
    let n = w.len();
    let mut out = Vec::with_capacity((n / step + 1) * 2);
    let mut i = 0;
    while i < n {
        let end = (i + step).min(n);
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for &v in &w[i..end] {
            if v < lo { lo = v; }
            if v > hi { hi = v; }
        }
        out.push(lo);
        out.push(hi);
        i = end;
    }
    out
}

/// Min/max envelope of `w`, written **into** `dst` as `f32` — the flat-buffer counterpart
/// of [`envelope_minmax`], for callers filling one channel's chunk of a [`PlotCache`]'s
/// sample buffer.  Emits `min, max` per bin, exactly as `envelope_minmax` does.
///
/// `dst` is the channel's whole chunk, so it may be *longer* than this channel has bins
/// (channels are the same length by construction, but nothing in the type says so, and the
/// flat layout needs every chunk the same size).  Any tail is zero-filled: a channel that
/// ran short contributes silence rather than whatever the buffer held before.
///
/// Reduces in `f64` — `w` is already `f64` here (the processed path filters in it) and the
/// narrowing happens once, at the write.
pub fn envelope_minmax_into(w: &[f64], raw_per_bin: usize, dst: &mut [f32]) {
    let step = raw_per_bin.max(1);
    let n    = w.len();
    let mut i = 0;
    let mut o = 0;
    while i < n && o + 1 < dst.len() {
        let end = (i + step).min(n);
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for &v in &w[i..end] {
            if v < lo { lo = v; }
            if v > hi { hi = v; }
        }
        if !lo.is_finite() { lo = 0.0; hi = 0.0; }
        dst[o]     = lo as f32;
        dst[o + 1] = hi as f32;
        o += 2;
        i  = end;
    }
    dst[o..].fill(0.0);
}

/// Pack per-channel `f64` traces into the cache's flat `f32` buffer, padding or truncating
/// each to `n_points` so every chunk has the same stride.
///
/// For producers whose own parallelism builds per-channel `Vec`s and isn't worth unpicking —
/// the BDF decode concatenates record-parallel partials, for instance.  Those are all *file*
/// decodes, which run on a pan or zoom rather than every frame, so the copy here is not on
/// the hot path; the live path ([`scope::SweepScope::materialize`]) fills the flat buffer
/// directly instead.
pub fn flatten_traces_f32(traces: &[Vec<f64>], n_points: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; traces.len() * n_points];
    for (ch, trace) in traces.iter().enumerate() {
        let dst = &mut out[ch * n_points..(ch + 1) * n_points];
        for (d, &s) in dst.iter_mut().zip(trace.iter()) {
            *d = s as f32;
        }
    }
    out
}

/// Points a channel occupies for a window of `n_raw` raw samples at `raw_per_bin`: two per
/// bin when enveloping (min + max), else one per sample.  The single definition of the flat
/// buffer's stride, so producers and [`envelope_minmax_into`] cannot disagree about it.
pub fn view_n_points(n_raw: usize, raw_per_bin: usize, envelope: bool) -> usize {
    if envelope { n_raw.div_ceil(raw_per_bin.max(1)) * 2 } else { n_raw }
}

/// Round `value` up to the nearest 1/2/5 × 10^n.
pub(crate) fn pick_round_scale(value: f64) -> f64 {
    if value <= 0.0 { return 1.0; }
    let exp  = value.log10().floor();
    let base = 10f64.powf(exp);
    for &m in &[1.0_f64, 2.0, 5.0, 10.0] {
        if m * base >= value { return m * base; }
    }
    10.0 * base
}

/// The 1/2/5×10ⁿ ladder value one step from `value` in direction `dir` (`+1` = coarser /
/// bigger µV per division, `-1` = finer).  The manual −/+ gain steps along this so the
/// scale lands on clean numbers (…50 → 100 → 200…) rather than an arbitrary ×1.25.
pub(crate) fn round_ladder(value: f64, dir: i32) -> f64 {
    let v = value.max(1e-12);
    // Snap to the ladder, then move one rung.  `pick_round_scale` rounds *up*, so it is
    // already this rung or the next one up.
    let up = pick_round_scale(v);
    let on_rung = (up - v).abs() <= v * 1e-9;
    if dir > 0 {
        // Coarser: if we were already exactly on a rung, take the next up; else `up`
        // (which rounds up) already is the next rung.
        if on_rung { ladder_next(up, 1) } else { up }
    } else {
        // Finer: the rung strictly below.  `up` is ≥ v, so one step down from it.
        ladder_next(up, -1)
    }
}

/// Move `rung` (assumed a 1/2/5×10ⁿ value) by `steps` positions along the ladder.
fn ladder_next(rung: f64, steps: i32) -> f64 {
    const M: [f64; 3] = [1.0, 2.0, 5.0];
    let exp = rung.log10().floor();
    let base = 10f64.powf(exp);
    // Which mantissa are we on (1, 2, or 5)?
    let mi = M.iter().position(|&m| (m * base - rung).abs() <= rung * 1e-6).unwrap_or(0) as i32;
    let idx = mi + steps;
    let decade = idx.div_euclid(3);
    let m = M[idx.rem_euclid(3) as usize];
    m * 10f64.powf(exp + decade as f64)
}

/// One step of the **smooth auto-range**, shared by the live EEG scale and each IMU
/// group so they behave identically — adaptive, but without the frame-to-frame jitter a
/// raw per-window peak would give.  EMA the fresh per-window estimate toward the target
/// (time constant `tau`), then step the *committed* round scale only when the smoothed
/// value leaves its hysteresis band (`hyst`×).  Returns `(committed, ema)` to store back.
pub(crate) fn step_auto_scale(
    committed: Option<f64>,
    ema:       Option<f64>,
    fresh:     f64,
    dt:        f64,
    tau:       f64,
    hyst:      f64,
) -> (f64, f64) {
    let ema = match ema {
        Some(e) => e + (fresh - e) * (1.0 - (-dt / tau.max(1e-6)).exp()),
        None    => fresh,
    };
    let committed = match committed {
        Some(cur) if ema <= cur * hyst && ema >= cur / hyst => cur,
        _ => pick_round_scale(ema),
    };
    (committed, ema)
}

#[cfg(test)]
mod scale_tests {
    use super::*;

    #[test]
    fn round_ladder_steps_on_clean_numbers() {
        assert_eq!(round_ladder(100.0,  1), 200.0);
        assert_eq!(round_ladder(200.0,  1), 500.0);
        assert_eq!(round_ladder(500.0,  1), 1000.0);   // crosses a decade
        assert_eq!(round_ladder(100.0, -1), 50.0);
        assert_eq!(round_ladder(50.0,  -1), 20.0);
        assert_eq!(round_ladder(100.0, -1), 50.0);
        assert_eq!(round_ladder(1.0,   -1), 0.5);      // crosses down a decade
        // An off-ladder value snaps to the ladder first.
        assert_eq!(round_ladder(73.0,  1), 100.0);     // up → next rung ≥ it
        assert_eq!(round_ladder(73.0, -1), 50.0);      // down → rung below it
    }

    #[test]
    fn auto_scale_holds_then_steps_on_a_clear_move() {
        // Steady input → holds the round level, no drift.
        let (mut c, mut e) = (None, None);
        for _ in 0..50 {
            let (nc, ne) = step_auto_scale(c, e, 90.0, 0.016, 4.0, 1.4);
            c = Some(nc); e = Some(ne);
        }
        assert_eq!(c, Some(100.0));                    // 90 → rounds to 100 and holds

        // A modest rise stays inside the hysteresis band → still 100 (no twitch).
        for _ in 0..300 {
            let (nc, ne) = step_auto_scale(c, e, 130.0, 0.016, 4.0, 1.4);
            c = Some(nc); e = Some(ne);
        }
        assert_eq!(c, Some(100.0), "130 is within 100's band — must hold");

        // A big, sustained rise eventually steps it up, settling on the round level whose
        // band contains it (600 ∈ [357, 700] → 500), not every frame.
        for _ in 0..800 {
            let (nc, ne) = step_auto_scale(c, e, 600.0, 0.016, 4.0, 1.4);
            c = Some(nc); e = Some(ne);
        }
        assert_eq!(c, Some(500.0));
    }
}

#[cfg(test)]
mod filter_tests {
    use super::*;
    use crate::dsp::{FilterKind, FilterSpec};

    fn names(n: usize) -> Vec<String> {
        (0..n).map(|i| format!("ch{i}")).collect()
    }
    fn hp(cutoff_hz: f64, order: u32) -> FilterChain {
        FilterChain::design(
            &[FilterSpec { kind: FilterKind::HighPass { cutoff_hz, order }, enabled: true }],
            256.0,
        )
    }

    /// The warm-up margins must be discarded: only the visible window feeds the
    /// envelope and the reported data range.
    #[test]
    fn warmup_margins_are_trimmed() {
        let sf = 100.0_f32;
        let empty = FilterChain::design(&[], sf);
        // Margins hold huge spikes; the visible region is 10,11,12.
        let raw = vec![vec![999.0, 999.0, 10.0, 11.0, 12.0, 999.0, 999.0]];
        let cache = processed_cache(
            &names(1), raw, 2, 2, Some(&empty), 10_000, 0.0, 1.0 / sf as f64, sf, 1.0, None, None);

        // Small visible window ⇒ raw (non-envelope) path: one point per sample.
        assert_eq!(cache.timestamps.len(), 3);
        // Range reflects ONLY the visible window, not the spiked margins.
        assert!((cache.data_min_uv[0] - 10.0).abs() < 1e-9, "min {}", cache.data_min_uv[0]);
        assert!((cache.data_max_uv[0] - 12.0).abs() < 1e-9, "max {}", cache.data_max_uv[0]);
    }

    /// A high-pass chain is actually applied: a constant (DC) signal collapses to
    /// ~0 in the interior, whereas the empty chain passes it through unchanged.
    #[test]
    fn high_pass_is_applied_through_filtered_cache() {
        let sf = 256.0_f32;
        let (head, n, tail) = (256usize, 2048usize, 256usize);
        let total = head + n + tail;
        let inv_sf = 1.0 / sf as f64;

        // Empty chain: DC passes through → range stays at the DC level.
        let pass = processed_cache(
            &names(1), vec![vec![5.0; total]], head, tail,
            Some(&FilterChain::design(&[], sf)), 100_000, 0.0, inv_sf, sf, 10.0, None, None);
        assert!((pass.data_max_uv[0] - 5.0).abs() < 1e-9, "passthrough {}", pass.data_max_uv[0]);

        // High-pass: the DC level (5.0) is strongly attenuated.  The small
        // residual is the transient still decaying at the visible-window edges
        // (the 256-sample / 1 s margin is only ~6 τ for a 1 Hz high-pass); the
        // window centre is ~0.  >95 % removal proves the filter is applied.
        let filt = processed_cache(
            &names(1), vec![vec![5.0; total]], head, tail,
            Some(&hp(1.0, 4)), 100_000, 0.0, inv_sf, sf, 10.0, None, None);
        assert!(filt.data_max_uv[0].abs() < 0.25, "DC not removed: {}", filt.data_max_uv[0]);
        assert!(filt.data_min_uv[0].abs() < 0.25, "DC not removed: {}", filt.data_min_uv[0]);
    }

    /// Large windows envelope-downsample to ~target_points (min/max pairs per bin).
    #[test]
    fn large_window_envelopes_to_target() {
        let sf = 256.0_f32;
        let n = 20_000usize;
        let raw: Vec<f64> = (0..n)
            .map(|i| (2.0 * std::f64::consts::PI * 40.0 * i as f64 / sf as f64).sin())
            .collect();
        let target = 1_000usize;
        let cache = processed_cache(
            &names(1), vec![raw], 0, 0, Some(&hp(1.0, 2)), target, 0.0, 1.0 / sf as f64, sf, n as f64 / sf as f64, None, None);

        // bins = target/2 = 500, raw_per_bin = ceil(20000/500) = 40,
        // bins_total = 20000/40 = 500 ⇒ 2 points (min,max) per bin = 1000.
        assert_eq!(cache.timestamps.len(), 1_000);
        assert_eq!(cache.n_points(), 1_000);
    }
}
