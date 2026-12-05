//! Adaptive Fractional Superlets for time-frequency super-resolution
//! (Moca, Bârzan, Nagy-Dăbâcan & Mureșan, *Nature Communications* 2021; MIT).
//!
//! Pure DSP, zero external crates beyond `rustfft`, compiles on native + `wasm32`.
//!
//! ## Algorithm
//! A multiplicative superlet of order `o` at center frequency `f` combines a
//! bank of DC-corrected complex Morlet wavelets with increasing cycle counts
//! `cₖ = c₁ · k` (`k = 1..=o`, Gaussian temporal spread `σ = c / (5 f)`).
//! Taking the geometric mean of their power responses preserves the sharp
//! temporal localization of short wavelets (`c₁`) while enforcing the tight
//! spectral selectivity of long wavelets (`cₒ`).
//!
//! **Fractional Adaptive Superlets (FASLT)** vary the continuous order `o(f)`
//! linearly from `order_min` at `f_min` to `order_max` at `f_max` and blend the
//! fractional tail via a weighted geometric mean in log-power space, avoiding
//! banding discontinuities across frequency.

use std::f64::consts::PI;
use rustfft::{num_complex::Complex, FftPlanner};

/// Gaussian spread constant `k_sd = 5` (Moca et al. 2021 Eq. 3: `σ = c / (5 f)`).
const K_SD: f64 = 5.0;

/// Configuration for Adaptive Fractional Superlet time-frequency analysis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SuperletConfig {
    /// Base cycle count `c₁` of the shortest Morlet wavelet (default `3.0`).
    pub base_cycles: f64,
    /// Minimum superlet order at the lowest frequency (default `1.0`).
    pub order_min:   f64,
    /// Maximum superlet order at the highest frequency (default `5.0`).
    pub order_max:   f64,
    /// Multiplicative (`cₖ = c₁·k`, Moca default) vs additive (`cₖ = c₁ + k − 1`).
    pub multiplicative: bool,
}

impl Default for SuperletConfig {
    fn default() -> Self {
        Self {
            base_cycles:    3.0,
            order_min:      1.0,
            order_max:      5.0,
            multiplicative: true,
        }
    }
}

/// Build a centered, DC-corrected complex Morlet wavelet kernel of `cycles` at
/// frequency `freq_hz` and sample rate `fs`.
///
/// Normalized so that convolving a real sinusoid `A·cos(2π f t)` yields squared
/// response `|W(t)|² = A²/2` (exact mean-square power).
pub fn morlet_kernel(freq_hz: f64, cycles: f64, fs: f64) -> Vec<Complex<f64>> {
    let f = freq_hz.max(1e-6);
    let c = cycles.max(0.5);
    let sigma = c / (K_SD * f);
    // Support out to ±3σ (envelope drops to exp(-4.5) ≈ 0.011 at edges).
    let half = ((3.0 * sigma * fs).ceil() as usize).max(2);
    let len = 2 * half + 1;

    // DC correction term: exp(-0.5 * (2π f σ)²).
    let omega_sigma = 2.0 * PI * f * sigma;
    let dc_corr = (-0.5 * omega_sigma * omega_sigma).exp();

    let mut env_sum = 0.0;
    let mut raw: Vec<Complex<f64>> = Vec::with_capacity(len);
    for idx in 0..len {
        let t = (idx as isize - half as isize) as f64 / fs;
        let g = (-0.5 * (t / sigma).powi(2)).exp();
        env_sum += g;
        let phase = 2.0 * PI * f * t;
        raw.push(Complex {
            re: g * (phase.cos() - dc_corr),
            im: g * phase.sin(),
        });
    }
    // Scale by √2 / Σg so |x * ψ|² = A²/2 for x(t) = A·cos(2π f t).
    let scale = std::f64::consts::SQRT_2 / env_sum.max(1e-30);
    for z in &mut raw {
        z.re *= scale;
        z.im *= scale;
    }
    raw
}

/// Cycle schedule for superlet order `o` at one frequency: returns `(cycles, weight)`
/// pairs whose weights sum to `1.0` (handles fractional orders smoothly).
pub fn superlet_schedule(order: f64, cfg: &SuperletConfig) -> Vec<(f64, f64)> {
    let o = order.max(1.0);
    let o_int = o.floor() as usize;
    let frac = (o - o_int as f64).clamp(0.0, 1.0);
    let c1 = cfg.base_cycles.max(0.5);

    let cycles_for = |k: usize| -> f64 {
        if cfg.multiplicative {
            c1 * k as f64
        } else {
            c1 + (k as f64 - 1.0)
        }
    };

    let mut sched = Vec::with_capacity(o_int + usize::from(frac > 1e-6));
    let inv_o = 1.0 / o;
    for k in 1..=o_int {
        sched.push((cycles_for(k), inv_o));
    }
    if frac > 1e-6 {
        sched.push((cycles_for(o_int + 1), frac * inv_o));
    }
    sched
}

/// Precomputed bank of DC-corrected Morlet wavelet kernels for every frequency
/// in a Fractional Adaptive Superlet grid.  Build once and reuse across all
/// spectrogram columns (in parallel via `rayon`) to avoid redundant kernel
/// allocations and trigonometry in the inner loop.
pub struct SuperletBank {
    pub freqs: Vec<f64>,
    /// Per-frequency list of `(kernel, weight)` (empty when `f <= 0 || f >= fs/2`).
    kernels: Vec<Vec<(Vec<Complex<f64>>, f64)>>,
}

impl SuperletBank {
    pub fn new(fs: f64, freqs: &[f64], cfg: &SuperletConfig) -> Self {
        let f_min = freqs.iter().copied().fold(f64::INFINITY, f64::min);
        let f_max = freqs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let f_span = (f_max - f_min).max(1e-9);
        let kernels = freqs.iter().map(|&f| {
            if fs <= 0.0 || f <= 0.0 || f >= fs * 0.5 {
                return Vec::new();
            }
            let frac_f = ((f - f_min) / f_span).clamp(0.0, 1.0);
            let order = cfg.order_min + (cfg.order_max - cfg.order_min) * frac_f;
            superlet_schedule(order, cfg)
                .into_iter()
                .map(|(cycles, weight)| (morlet_kernel(f, cycles, fs), weight))
                .collect()
        }).collect();
        Self { freqs: freqs.to_vec(), kernels }
    }

    /// Evaluate the superlet power column at `center` of `signal` (mean-detrended).
    pub fn column(&self, signal: &[f64], center: usize) -> Vec<f64> {
        if signal.is_empty() || self.freqs.is_empty() {
            return vec![0.0; self.freqs.len()];
        }
        let mean = signal.iter().sum::<f64>() / signal.len() as f64;
        let n = signal.len() as isize;
        let ctr = center.min(signal.len() - 1) as isize;
        self.kernels.iter().map(|bank| {
            if bank.is_empty() {
                return 0.0;
            }
            let mut log_acc = 0.0;
            for (kernel, weight) in bank {
                let half = (kernel.len() / 2) as isize;
                let mut re = 0.0;
                let mut im = 0.0;
                for (k_idx, w) in kernel.iter().enumerate() {
                    let offset = k_idx as isize - half;
                    let s_idx = reflect_index(ctr + offset, n) as usize;
                    let x = signal[s_idx] - mean;
                    re += x * w.re;
                    im -= x * w.im;
                }
                let pow = (re * re + im * im).max(1e-30);
                log_acc += weight * pow.ln();
            }
            log_acc.exp()
        }).collect()
    }
}

/// Evaluate the Fractional Adaptive Superlet power at a **single** center sample
/// index `center` of `signal` across all requested `freqs` (Hz).
///
/// Ideal for sparse spectrogram columns (e.g., 500 uniform time slices over a
/// long recording) — computes only the needed center dot products without
/// transforming unused samples.  Returns `Vec<f64>` of length `freqs.len()`.
pub fn superlet_column(
    signal: &[f64],
    center: usize,
    fs:     f64,
    freqs:  &[f64],
    cfg:    &SuperletConfig,
) -> Vec<f64> {
    if signal.is_empty() || fs <= 0.0 || freqs.is_empty() {
        return vec![0.0; freqs.len()];
    }
    let f_min = freqs.iter().copied().fold(f64::INFINITY, f64::min);
    let f_max = freqs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let f_span = (f_max - f_min).max(1e-9);
    let mean = signal.iter().sum::<f64>() / signal.len() as f64;
    let n = signal.len() as isize;
    let ctr = (center.min(signal.len() - 1)) as isize;

    freqs.iter().map(|&f| {
        if f <= 0.0 || f >= fs * 0.5 {
            return 0.0;
        }
        let frac_f = ((f - f_min) / f_span).clamp(0.0, 1.0);
        let order = cfg.order_min + (cfg.order_max - cfg.order_min) * frac_f;
        let sched = superlet_schedule(order, cfg);

        let mut log_acc = 0.0;
        for (cycles, weight) in sched {
            let kernel = morlet_kernel(f, cycles, fs);
            let half = (kernel.len() / 2) as isize;
            let mut re = 0.0;
            let mut im = 0.0;
            // Correlation with conjugate ψ* centered at `ctr` (reflecting edge pad).
            for (k_idx, w) in kernel.iter().enumerate() {
                let offset = k_idx as isize - half;
                let s_idx = reflect_index(ctr + offset, n) as usize;
                let x = signal[s_idx] - mean;
                re += x * w.re;
                im -= x * w.im;
            }
            let pow = (re * re + im * im).max(1e-30);
            log_acc += weight * pow.ln();
        }
        log_acc.exp()
    }).collect()
}

/// Full dense Fractional Adaptive Superlet Transform (FASLT) over every sample
/// of `signal` (`T` samples) across `freqs` (`F` frequencies), using FFT-based
/// linear convolution (`rustfft`).
///
/// Returns a row-major `T × F` power grid (`out[t * F + f_idx]`).
pub fn superlet_transform(
    signal: &[f64],
    fs:     f64,
    freqs:  &[f64],
    cfg:    &SuperletConfig,
) -> Vec<f64> {
    let t_len = signal.len();
    let f_len = freqs.len();
    if t_len == 0 || f_len == 0 || fs <= 0.0 {
        return Vec::new();
    }

    let f_min = freqs.iter().copied().fold(f64::INFINITY, f64::min);
    let f_max = freqs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let f_span = (f_max - f_min).max(1e-9);

    let mean = signal.iter().sum::<f64>() / t_len as f64;
    let centered: Vec<f64> = signal.iter().map(|&x| x - mean).collect();

    // Find max kernel length to pick one shared radix-2 FFT size for the signal.
    let mut max_k = 5usize;
    for &f in freqs {
        if f <= 0.0 || f >= fs * 0.5 { continue; }
        let frac_f = ((f - f_min) / f_span).clamp(0.0, 1.0);
        let order = cfg.order_min + (cfg.order_max - cfg.order_min) * frac_f;
        let max_c = if cfg.multiplicative {
            cfg.base_cycles * order.ceil()
        } else {
            cfg.base_cycles + order.ceil()
        };
        let sigma = max_c / (K_SD * f);
        let k_len = 2 * ((3.0 * sigma * fs).ceil() as usize).max(2) + 1;
        if k_len > max_k { max_k = k_len; }
    }

    let fft_len = (t_len + max_k - 1).next_power_of_two();
    let mut planner = FftPlanner::<f64>::new();
    let fft_fwd = planner.plan_fft_forward(fft_len);
    let fft_inv = planner.plan_fft_inverse(fft_len);
    let inv_n = 1.0 / fft_len as f64;

    // Forward FFT of the mean-detrended signal once.
    let mut sig_fft = vec![Complex { re: 0.0, im: 0.0 }; fft_len];
    for (dst, &x) in sig_fft.iter_mut().zip(&centered) { dst.re = x; }
    fft_fwd.process(&mut sig_fft);

    let mut out = vec![0.0f64; t_len * f_len];
    let mut k_fft = vec![Complex { re: 0.0, im: 0.0 }; fft_len];
    let mut log_acc = vec![0.0f64; t_len];

    for (f_idx, &f) in freqs.iter().enumerate() {
        if f <= 0.0 || f >= fs * 0.5 { continue; }
        let frac_f = ((f - f_min) / f_span).clamp(0.0, 1.0);
        let order = cfg.order_min + (cfg.order_max - cfg.order_min) * frac_f;
        let sched = superlet_schedule(order, cfg);

        log_acc.fill(0.0);
        for (cycles, weight) in sched {
            let kernel = morlet_kernel(f, cycles, fs);
            let half = kernel.len() / 2;
            k_fft.fill(Complex { re: 0.0, im: 0.0 });
            // Place conjugate reversed kernel so circular convolution aligns center at 0.
            for (k_i, w) in kernel.iter().enumerate() {
                k_fft[k_i] = Complex { re: w.re, im: -w.im };
            }
            fft_fwd.process(&mut k_fft);
            for (kf, &sf) in k_fft.iter_mut().zip(&sig_fft) {
                *kf = sf * (*kf);
            }
            fft_inv.process(&mut k_fft);

            for t in 0..t_len {
                let z = k_fft[t + half];
                let pow = ((z.re * inv_n).powi(2) + (z.im * inv_n).powi(2)).max(1e-30);
                log_acc[t] += weight * pow.ln();
            }
        }
        for t in 0..t_len {
            out[t * f_len + f_idx] = log_acc[t].exp();
        }
    }
    out
}

#[inline]
fn reflect_index(mut idx: isize, len: isize) -> isize {
    if len <= 1 { return 0; }
    while idx < 0 || idx >= len {
        if idx < 0 { idx = -idx; }
        if idx >= len { idx = 2 * (len - 1) - idx; }
    }
    idx
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Steady sinusoid `A·cos(2π f₀ t)` recovers exact mean-square power `A²/2`
    /// at its center frequency and sharp suppression away from `f₀`.
    #[test]
    fn superlet_recovers_sinusoid_power_and_frequency() {
        let fs = 256.0;
        let n = 1024; // 4 s
        let f0 = 20.0;
        let amp = 4.0;
        let sig: Vec<f64> = (0..n)
            .map(|i| amp * (2.0 * PI * f0 * i as f64 / fs).cos())
            .collect();
        let freqs: Vec<f64> = (5..=40).map(|f| f as f64).collect();
        let cfg = SuperletConfig::default();

        // Check both dense FFT transform and single-column evaluator at center.
        let grid = superlet_transform(&sig, fs, &freqs, &cfg);
        let mid = n / 2;
        let f_idx_20 = freqs.iter().position(|&f| (f - f0).abs() < 1e-6).unwrap();
        let p_dense = grid[mid * freqs.len() + f_idx_20];
        let expected = amp * amp * 0.5; // 8.0
        assert!(
            (p_dense - expected).abs() / expected < 0.03,
            "dense power = {p_dense}, want ≈ {expected}"
        );

        let col = superlet_column(&sig, mid, fs, &freqs, &cfg);
        assert!(
            (col[f_idx_20] - p_dense).abs() / expected < 1e-3,
            "column {0} vs dense {p_dense}", col[f_idx_20]
        );
        // Away from 20 Hz (at 10 Hz and 35 Hz), superlet response is tiny.
        assert!(col[5] < 0.01 * expected, "10 Hz leak = {}", col[5]);
        assert!(col[30] < 0.01 * expected, "35 Hz leak = {}", col[30]);
    }

    /// Super-resolution test (Moca 2021): two brief bursts separated in BOTH time
    /// and frequency (20 Hz at t = 1.0 s and 32 Hz at t = 1.35 s) resolve into two
    /// sharp, well-separated peaks with a deep trough between them.
    #[test]
    fn superlet_resolves_two_brief_bursts() {
        let fs = 256.0;
        let n = 768; // 3 s
        let sig: Vec<f64> = (0..n).map(|i| {
            let t = i as f64 / fs;
            let b1 = (-0.5 * ((t - 1.0) / 0.08).powi(2)).exp() * (2.0 * PI * 20.0 * t).sin();
            let b2 = (-0.5 * ((t - 1.45) / 0.08).powi(2)).exp() * (2.0 * PI * 32.0 * t).sin();
            5.0 * (b1 + b2)
        }).collect();
        let freqs: Vec<f64> = (10..=42).map(|f| f as f64).collect();
        let cfg = SuperletConfig { base_cycles: 3.0, order_min: 2.0, order_max: 5.0, multiplicative: true };
        let grid = superlet_transform(&sig, fs, &freqs, &cfg);

        let t1 = (1.0 * fs) as usize;
        let t_mid = (1.225 * fs) as usize;
        let t2 = (1.45 * fs) as usize;
        let idx20 = 10; // 20 Hz
        let idx32 = 22; // 32 Hz

        let p1 = grid[t1 * freqs.len() + idx20];
        let p2 = grid[t2 * freqs.len() + idx32];
        let p_trough_t = grid[t_mid * freqs.len() + idx20];
        let p_trough_f = grid[t1 * freqs.len() + idx32];

        assert!(p1 > 5.0 * p_trough_t, "temporal resolution failed: {p1} vs {p_trough_t}");
        assert!(p1 > 10.0 * p_trough_f, "spectral resolution failed: {p1} vs {p_trough_f}");
        assert!(p2 > 5.0 * p_trough_t, "second burst failed: {p2} vs {p_trough_t}");
    }

    #[test]
    fn superlet_bank_matches_superlet_column() {
        let fs = 256.0;
        let n = 1024;
        let sig: Vec<f64> = (0..n)
            .map(|i| 3.0 * (2.0 * PI * 14.0 * i as f64 / fs).cos() + 1.5 * (2.0 * PI * 28.0 * i as f64 / fs).sin())
            .collect();
        let freqs: Vec<f64> = (4..=40).map(|f| f as f64).collect();
        let cfg = SuperletConfig::default();
        let bank = SuperletBank::new(fs, &freqs, &cfg);
        let a = bank.column(&sig, 512);
        let b = superlet_column(&sig, 512, fs, &freqs, &cfg);
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() < 1e-12, "bank {x} vs column {y}");
        }
    }
}
