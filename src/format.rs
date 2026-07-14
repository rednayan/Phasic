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
