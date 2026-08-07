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
/// group so they behave identically — adaptive, but without the frame-to-frame jitter a
/// raw per-window peak would give.  EMA the fresh per-window estimate toward the target
/// (time constant `tau`), then step the *committed* round scale only when the smoothed
/// value leaves its hysteresis band (`hyst`×).  Returns `(committed, ema)` to store back.
pub fn step_auto_scale(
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
