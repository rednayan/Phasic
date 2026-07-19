/// Format a time value (in seconds) as a clean tick label.
/// Always in seconds; precision adapts to magnitude.
pub fn format_time(t: f64) -> String {
    let abs = t.abs();
    if abs >= 100.0 {
        format!("{:.0}", t)
    } else if abs >= 10.0 {
        format!("{:.1}", t)
    } else if abs >= 1.0 {
        format!("{:.2}", t)
    } else if abs >= 0.1 {
        format!("{:.3}", t)
    } else {
        format!("{:.4}", t)
    }
}

/// Number of decimal places a time-axis tick label needs so adjacent ticks — spaced
/// `interval` seconds apart — never render identically.  Precision follows the tick
/// *spacing*, not the value's magnitude: a 0.5 s grid at t≈3600 s still resolves to
/// "…:00.5" instead of three colliding "3600"s.  Intervals are always 1/2/5 × 10ⁿ.
pub fn tick_decimals(interval: f64) -> usize {
    if interval.is_nan() || interval <= 0.0 { return 0; }   // guard 0 / NaN / negative
    // Nudge exact powers of ten (which land at 0.999… in f64) up before flooring.
    let exp = (interval * (1.0 + 1e-9)).log10().floor() as i32;
    if exp >= 0 { 0 } else { (-exp) as usize }
}

/// Format `t` seconds as a fixed-precision decimal — the plain-seconds axis style,
/// with the decimal count chosen by [`tick_decimals`] so a whole axis reads uniformly.
pub fn format_seconds_fixed(t: f64, decimals: usize) -> String {
    format!("{t:.decimals$}")
}

/// Compact duration read-out for a selected span (annotation / crop drag), always in
/// seconds with adaptive precision so it reads on the same units as the time axis.
pub fn format_duration(dt: f64) -> String {
    let a = dt.abs();
    if a >= 100.0 {
        format!("{a:.0} s")
    } else if a >= 10.0 {
        format!("{a:.1} s")
    } else if a >= 1.0 {
        format!("{a:.2} s")
    } else {
        format!("{a:.3} s")
    }
}

/// Format an amplitude in µV for tables — adaptive unit, compact precision.
pub fn format_amp(uv: f64) -> String {
    let a = uv.abs();
    if a >= 1_000_000.0 {
        format!("{:.2} V", uv / 1_000_000.0)
    } else if a >= 1_000.0 {
        format!("{:.2} mV", uv / 1_000.0)
    } else if a >= 1.0 {
        format!("{:.1} µV", uv)
    } else {
        format!("{:.3} µV", uv)
    }
}

/// Format a byte count with binary units (B / KB / MB / GB / TB).
pub fn format_bytes(n: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KB", "MB", "GB", "TB"];
    let mut v = n as f64;
    let mut i = 0;
    while v >= 1024.0 && i < UNITS.len() - 1 {
        v /= 1024.0;
        i += 1;
    }
    if i == 0 {
        format!("{n} B")
    } else {
        format!("{v:.1} {}", UNITS[i])
    }
}

pub fn format_uv(uv: f64) -> String {
    if uv >= 1_000_000.0 {
        format!("{:.0} V/div", uv / 1_000_000.0)
    } else if uv < 1.0 {
        format!("{:.2} µV/div", uv)
    } else {
        format!("{:.0} µV/div", uv)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn time_precision_adapts_to_magnitude() {
        assert_eq!(format_time(123.4),  "123");     // ≥100 → 0 dp
        assert_eq!(format_time(12.34),  "12.3");    // ≥10  → 1 dp
        assert_eq!(format_time(1.234),  "1.23");    // ≥1   → 2 dp
        assert_eq!(format_time(0.1234), "0.123");   // ≥0.1 → 3 dp
        assert_eq!(format_time(0.0123), "0.0123");  // else → 4 dp
        assert_eq!(format_time(0.0),    "0.0000");
    }

    #[test]
    fn time_uses_magnitude_of_negatives() {
        // Branch chosen by |t|, but the sign is preserved in the output.
        assert_eq!(format_time(-123.4), "-123");
        assert_eq!(format_time(-0.0123), "-0.0123");
    }

    #[test]
    fn tick_decimals_from_interval_not_magnitude() {
        // Whole-second (and coarser) grids need no decimals…
        assert_eq!(tick_decimals(1.0),  0);
        assert_eq!(tick_decimals(2.0),  0);
        assert_eq!(tick_decimals(5.0),  0);
        assert_eq!(tick_decimals(10.0), 0);
        // …sub-second grids need exactly enough to separate adjacent ticks.
        assert_eq!(tick_decimals(0.5),  1);
        assert_eq!(tick_decimals(0.2),  1);
        assert_eq!(tick_decimals(0.1),  1);
        assert_eq!(tick_decimals(0.05), 2);
        assert_eq!(tick_decimals(0.02), 2);
        assert_eq!(tick_decimals(0.01), 2);
        // Degenerate spacing never panics.
        assert_eq!(tick_decimals(0.0),  0);
        assert_eq!(tick_decimals(f64::NAN), 0);
    }

    #[test]
    fn duration_is_seconds_with_adaptive_precision() {
        assert_eq!(format_duration(0.5),   "0.500 s");
        assert_eq!(format_duration(1.25),  "1.25 s");
        assert_eq!(format_duration(12.3),  "12.3 s");
        assert_eq!(format_duration(65.0),  "65.0 s");
        assert_eq!(format_duration(700.0), "700 s");
    }

    #[test]
    fn duration_and_seconds_never_panic_on_nonfinite() {
        let _ = format_duration(f64::NAN);
        let _ = format_seconds_fixed(f64::NAN, 2);
    }

    #[test]
    fn amp_picks_adaptive_unit() {
        assert_eq!(format_amp(2_500_000.0), "2.50 V");
        assert_eq!(format_amp(1_500.0),     "1.50 mV");
        assert_eq!(format_amp(12.0),        "12.0 µV");
        assert_eq!(format_amp(0.25),        "0.250 µV");
        assert_eq!(format_amp(-1_500.0),    "-1.50 mV");
    }

    #[test]
    fn bytes_binary_units_and_thresholds() {
        assert_eq!(format_bytes(0),                 "0 B");
        assert_eq!(format_bytes(512),               "512 B");
        assert_eq!(format_bytes(1023),              "1023 B"); // just under 1 KB stays bytes
        assert_eq!(format_bytes(1024),              "1.0 KB");
        assert_eq!(format_bytes(1024 * 1024),       "1.0 MB");
        assert_eq!(format_bytes(3 * 1024 * 1024 * 1024), "3.0 GB");
        // Never overflows past the largest unit.
        assert!(format_bytes(u64::MAX).ends_with(" TB"));
    }

    #[test]
    fn uv_per_div_units() {
        assert_eq!(format_uv(2_000_000.0), "2 V/div");
        assert_eq!(format_uv(50.0),        "50 µV/div");
        assert_eq!(format_uv(0.5),         "0.50 µV/div"); // sub-µV keeps 2 dp
    }

    #[test]
    fn nan_does_not_panic() {
        // Formatting must never panic even on non-finite input from degenerate data.
        let _ = format_time(f64::NAN);
        let _ = format_amp(f64::NAN);
        let _ = format_uv(f64::NAN);
        let _ = format_amp(f64::INFINITY);
    }
}
