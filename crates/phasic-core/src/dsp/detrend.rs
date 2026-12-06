//! Per-channel DC offset removal and linear detrending.
//!
//! Pure, whole-signal transforms computed in `f64` to prevent catastrophic
//! cancellation on large static amplifier offsets (e.g., BioSemi 10–100 mV DC
//! baselines) without introducing IIR high-pass phase or edge distortions.

/// DC offset / linear trend removal mode applied before filtering or export.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug, serde::Serialize, serde::Deserialize)]
pub enum DetrendMode {
    #[default]
    Off,
    /// Subtract the per-channel arithmetic mean (`f64` accumulator).
    Mean,
    /// Subtract the per-channel median (`O(n)` selection; robust to large spikes).
    Median,
    /// Subtract the ordinary least-squares linear trend (`mean + slope · (i − t_mid)`).
    Linear,
}

impl DetrendMode {
    /// True when any detrending is enabled.
    pub fn is_on(self) -> bool {
        self != Self::Off
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Off    => "Off",
            Self::Mean   => "Mean (DC)",
            Self::Median => "Median",
            Self::Linear => "Linear",
        }
    }
}

/// Apply `mode` in place to a single channel's samples.
pub fn apply(x: &mut [f32], mode: DetrendMode) {
    if !mode.is_on() || x.is_empty() {
        return;
    }
    match mode {
        DetrendMode::Off => {}
        DetrendMode::Mean => remove_mean(x),
        DetrendMode::Median => remove_median(x),
        DetrendMode::Linear => {
            if x.len() < 2 {
                remove_mean(x);
            } else {
                remove_linear(x);
            }
        }
    }
}

fn remove_mean(x: &mut [f32]) {
    let mut sum = 0.0_f64;
    let mut count = 0usize;
    for &v in x.iter() {
        if v.is_finite() {
            sum += v as f64;
            count += 1;
        }
    }
    if count == 0 {
        return;
    }
    let mean = sum / count as f64;
    for v in x.iter_mut() {
        if v.is_finite() {
            *v = (*v as f64 - mean) as f32;
        }
    }
}

fn remove_median(x: &mut [f32]) {
    let mut finite: Vec<f32> = x.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.is_empty() {
        return;
    }
    let n = finite.len();
    let mid = n / 2;
    let cmp = |a: &f32, b: &f32| a.total_cmp(b);
    let med = if n % 2 == 1 {
        *finite.select_nth_unstable_by(mid, cmp).1 as f64
    } else {
        let hi = *finite.select_nth_unstable_by(mid, cmp).1 as f64;
        let lo = finite[..mid]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max) as f64;
        0.5 * (lo + hi)
    };
    for v in x.iter_mut() {
        if v.is_finite() {
            *v = (*v as f64 - med) as f32;
        }
    }
}

fn remove_linear(x: &mut [f32]) {
    let n = x.len();
    let t_mid = (n - 1) as f64 * 0.5;
    let mut sum_y = 0.0_f64;
    let mut count = 0usize;
    for &v in x.iter() {
        if v.is_finite() {
            sum_y += v as f64;
            count += 1;
        }
    }
    if count < 2 {
        remove_mean(x);
        return;
    }
    let mean_y = sum_y / count as f64;
    // Compute exact centered OLS slope (handles missing non-finite samples too).
    let mut mean_u = 0.0_f64;
    if count != n {
        let mut su = 0.0_f64;
        for (i, &v) in x.iter().enumerate() {
            if v.is_finite() {
                su += i as f64 - t_mid;
            }
        }
        mean_u = su / count as f64;
    }
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (i, &v) in x.iter().enumerate() {
        if v.is_finite() {
            let u = (i as f64 - t_mid) - mean_u;
            let dy = v as f64 - mean_y;
            num += u * dy;
            den += u * u;
        }
    }
    let slope = if den > 1e-18 { num / den } else { 0.0 };
    for (i, v) in x.iter_mut().enumerate() {
        if v.is_finite() {
            let u = (i as f64 - t_mid) - mean_u;
            *v = (*v as f64 - (mean_y + slope * u)) as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detrend_mean_removes_large_dc_offset() {
        let mut x: Vec<f32> = (0..1000)
            .map(|i| 50_000.0 + (i as f32 * 0.1).sin())
            .collect();
        apply(&mut x, DetrendMode::Mean);
        let mean: f64 = x.iter().map(|&v| v as f64).sum::<f64>() / x.len() as f64;
        assert!(mean.abs() < 1e-3, "expected ~0 mean, got {mean}");
    }

    #[test]
    fn detrend_median_resists_outlier_spike() {
        let mut x = vec![10.0_f32; 101];
        x[50] = 1_000_000.0;
        apply(&mut x, DetrendMode::Median);
        assert!(x[0].abs() < 1e-6);
        assert!(x[100].abs() < 1e-6);
        assert!((x[50] - 999_990.0).abs() < 1.0);
    }

    #[test]
    fn detrend_linear_removes_ramp_exactly() {
        let mut x: Vec<f32> = (0..500)
            .map(|i| 1234.5 + 0.75 * i as f32)
            .collect();
        apply(&mut x, DetrendMode::Linear);
        let max_err = x.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
        assert!(max_err < 1e-3, "expected ~0 residual after linear detrend, got {max_err}");
    }

    #[test]
    fn detrend_off_and_short_are_noop() {
        let mut x = vec![42.0_f32, 43.0];
        apply(&mut x, DetrendMode::Off);
        assert_eq!(x, vec![42.0, 43.0]);
        let mut empty: Vec<f32> = Vec::new();
        apply(&mut empty, DetrendMode::Linear);
        assert!(empty.is_empty());
        let mut one = vec![7.0_f32];
        apply(&mut one, DetrendMode::Linear);
        assert_eq!(one, vec![0.0]);
    }
}
