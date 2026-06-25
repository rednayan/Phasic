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
