//! The round-number scale ladder: choosing a human-readable µV-per-division from a
//! measured spread, and stepping it up/down a rung at a time.
//!
//! Split out of `data/mod.rs` at web-plan Phase 1.1 — `phasic-core` content.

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

/// Mantissas of the **auto-scale ladder** — finer than 1/2/5 so the fitted scale lands
/// within ×1.22 of the ideal instead of up to ×2.5 above it (the 1/2/5 round-*up* made the
/// same signal fill anywhere from 36 % to 83 % of its row depending only on where its
/// amplitude fell between rungs).  Every step is ≤ ×1.5 and every value still reads as a
/// clean number on the scale bar.
const NICE: [f64; 7] = [1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0];

/// Nearest (in log space) value on the [`NICE`] ladder × 10ⁿ.  Any positive magnitude —
/// a stream in volts gets `5e-5`, not a floor.  `1.0` for a non-positive / non-finite input.
pub fn nice_scale(value: f64) -> f64 {
    if !value.is_finite() || value <= 0.0 { return 1.0; }   // NaN is not finite
    let exp  = value.log10().floor();
    let base = 10f64.powf(exp);
    let m    = value / base;                       // 1 ≤ m < 10
    let mut best = (f64::INFINITY, 1.0);
    for &c in NICE.iter().chain(std::iter::once(&10.0)) {
        let d = (m.ln() - c.ln()).abs();
        if d < best.0 { best = (d, c); }
    }
    best.1 * base
}

/// Row height = this × a *typical* channel's p2→p98 spread.  For Gaussian-ish EEG that puts
/// the visible p1→p99 excursion at ~0.45–0.65 of a row after [`nice_scale`] rounding: big
/// enough to read cleanly, with comfortable breathing room so bursts rarely touch neighbours.
pub const ROW_HEADROOM: f64 = 2.2;

/// The vertical scale (signal units per row) for a set of per-channel robust spreads
/// (p2→p98, see `stats::spread_p2_p98`).
///
/// Uses the **median** channel, not the loudest.  The previous p90 rule picked the
/// *maximum* channel whenever there were ≤ 10 of them — so one disconnected electrode,
/// a trigger/AUX line or a 20× noisy channel set the scale for everything and flattened
/// every other trace.  Near-flat channels (< 5 % of the first-pass median: dead leads,
/// constant status lines) are then dropped and the median retaken, so a few of them can't
/// pull it down.  (If *most* channels are near-flat the first-pass median is itself small and
/// nothing is dropped — the scale then fits those, which is what the recording mostly is.)
/// Outliers that are now *louder* than their row are clipped at draw time instead.
///
/// No absolute floor: the scale follows the data's own magnitude (µV, V, mV, a.u.).
/// `None` when no channel has any spread (all flat / empty) — the caller picks a default.
pub fn row_height_from_spreads(spreads: &[f64]) -> Option<f64> {
    let median = |v: &mut Vec<f64>| -> Option<f64> {
        if v.is_empty() { return None; }
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let n = v.len();
        Some(if n % 2 == 1 { v[n / 2] } else { 0.5 * (v[n / 2 - 1] + v[n / 2]) })
    };
    let mut live: Vec<f64> = spreads.iter().copied().filter(|r| r.is_finite() && *r > 0.0).collect();
    let m0 = median(&mut live)?;
    let mut typical: Vec<f64> = live.into_iter().filter(|&r| r >= m0 * 0.05).collect();
    let m = median(&mut typical)?;
    Some(nice_scale(m * ROW_HEADROOM))
}

/// The 1/2/5×10ⁿ ladder value one step from `value` in direction `dir` (`+1` = coarser /
/// bigger µV per division, `-1` = finer).  The manual −/+ gain steps along this so the
/// scale lands on clean numbers (…50 → 100 → 200…) rather than an arbitrary ×1.25.
pub fn round_ladder(value: f64, dir: i32) -> f64 {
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
/// group so they behave identically — adaptive, but without the frame-to-frame jitter or
/// post-artifact flattening a linear EMA gives.
///
/// Runs the EMA in **log space** with per-step spike clamping (±ln(3)): `×10` and `÷10`
/// are symmetric, and a brief 1–2 s electrode touch or blink cannot hijack the scale and
/// flatten the view for 15 seconds.  The *committed* round scale only steps once the
/// smoothed value leaves its hysteresis band (`hyst`×).  Returns `(committed, ema)`.
pub fn step_auto_scale(
    committed: Option<f64>,
    ema:       Option<f64>,
    fresh:     f64,
    dt:        f64,
    tau:       f64,
    hyst:      f64,
) -> (f64, f64) {
    let fresh = if fresh.is_finite() && fresh > 0.0 {
        fresh
    } else {
        let fallback = ema.or(committed).unwrap_or(1.0);
        return (committed.unwrap_or_else(|| nice_scale(fallback)), fallback);
    };
    let ema = match ema.filter(|e| e.is_finite() && *e > 0.0) {
        Some(e) => {
            // Clamp instantaneous log-pull to ±ln(3) so a huge transient artifact spike
            // pulls gently instead of launching the EMA by 50×.
            const MAX_LOG_PULL: f64 = 1.098_612_288_668_109_8; // ln(3.0)
            let delta = (fresh.ln() - e.ln()).clamp(-MAX_LOG_PULL, MAX_LOG_PULL);
            let alpha = 1.0 - (-dt / tau.max(1e-6)).exp();
            (e.ln() + delta * alpha).exp()
        }
        None => fresh,
    };
    let committed = match committed {
        Some(cur) if ema <= cur * hyst && ema >= cur / hyst => cur,
        _ => nice_scale(ema),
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
    fn nice_scale_rounds_to_nearest_rung_at_any_magnitude() {
        assert_eq!(nice_scale(100.0), 100.0);
        assert_eq!(nice_scale(130.0), 150.0);
        assert_eq!(nice_scale(80.0),  70.0);
        assert_eq!(nice_scale(90.0),  100.0);
        assert!((nice_scale(4.4e-5) - 4e-5).abs() < 1e-12);   // a stream in volts — no floor
        assert_eq!(nice_scale(0.0), 1.0);
    }

    #[test]
    fn row_height_ignores_one_loud_and_one_flat_channel() {
        // 6 ordinary channels (spread 40), one 20× noisy, one dead.
        let s = [40.0, 41.0, 39.0, 40.0, 42.0, 38.0, 800.0, 0.0];
        let rh = row_height_from_spreads(&s).unwrap();
        assert_eq!(rh, nice_scale(40.5 * ROW_HEADROOM));      // the median, not the outlier
        // A trigger line that is flat except for rare steps doesn't drag it down either.
        let s = [40.0, 41.0, 39.0, 40.0, 0.1, 0.1, 0.1];
        assert_eq!(row_height_from_spreads(&s).unwrap(), nice_scale(40.0 * ROW_HEADROOM));
        assert_eq!(row_height_from_spreads(&[0.0, 0.0]), None);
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
        for _ in 0..1000 {
            let (nc, ne) = step_auto_scale(c, e, 600.0, 0.016, 4.0, 1.4);
            c = Some(nc); e = Some(ne);
        }
        assert_eq!(c, Some(500.0));
    }

    /// A brief 1 s 50× electrode-touch spike must not hijack the scale and flatten the plot.
    #[test]
    fn spike_does_not_flatten_auto_scale() {
        let (mut c, mut e) = (Some(100.0), Some(100.0));
        // 1 second of 5000 µV artifact at ~60 fps.
        for _ in 0..60 {
            let (nc, ne) = step_auto_scale(c, e, 5000.0, 0.016, 4.0, 1.55);
            c = Some(nc); e = Some(ne);
        }
        assert_eq!(c, Some(100.0), "1 s artifact spike must not hijack the committed scale (ema={e:?})");
    }
}
