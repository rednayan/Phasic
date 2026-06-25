mod cache;

pub use cache::{assemble_cache, empty_cache, PlotCache};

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
