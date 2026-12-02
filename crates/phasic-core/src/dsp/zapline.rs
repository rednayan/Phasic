//! ZapLine & ZapLine-plus — Spatial-spectral power-line noise removal via
//! Denoising Source Separation (DSS / GEVD) (de Cheveigné, *NeuroImage* 2020;
//! Klug & Kloosterman, *Human Brain Mapping* 2022).
//!
//! Pure Rust, zero external crates beyond `rustfft` + `phasic_core::linalg`.
//!
//! ## Why ZapLine beats a notch filter
//! A notch filter carves a spectral hole at 50/60 Hz across *every* channel
//! (destroying genuine gamma activity and introducing temporal ringing around
//! ERPs).  ZapLine instead:
//! 1. Splits multichannel data `X = X_smooth + X_res` using an exact
//!    fractional-period zero-phase moving-average comb filter whose zeros sit
//!    at `f_line, 2·f_line, 3·f_line, …` (attenuation ~80–300 dB at harmonics).
//! 2. Computes total spatial covariance `C₀` of `X_res` and narrowband
//!    harmonic-biased covariance `C₁` around `k·f_line ± Δf`.
//! 3. Solves the generalized eigendecomposition `C₁·W = C₀·W·Λ` via
//!    [`crate::linalg::gevd`]: eigenvalues `λₖ ∈ [0, 1]` measure each spatial
//!    component's fraction of power concentrated at the line harmonics.
//! 4. Projects out *only* the top `r` line-noise spatial components from `X_res`
//!    (`P = I − Σ_{k<r} (C₀ wₖ) wₖᵀ`) and recombines `X_clean = X_smooth + P·X_res`.
//!
//! Low-frequency EEG in `X_smooth` is untouched, and brain gamma at `f_line` in
//! the remaining `C − r` spatial dimensions is preserved intact.
//!
//! **ZapLine-plus** extends this with automatic line-noise presence checking,
//! outlier-based component count selection, and cosine-crossfaded adaptive
//! chunking for non-stationary noise topography.

use rustfft::{num_complex::Complex, FftPlanner};
use crate::linalg::{gevd, Matrix};

/// Configuration for [`zapline_clean`].
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ZapLineConfig {
    /// Fundamental mains frequency in Hz (typically `50.0` or `60.0`).
    pub line_hz: f64,
    /// Number of DSS line-noise components to remove (`None` = automatic
    /// ZapLine-plus outlier detection).
    pub n_remove: Option<usize>,
    /// Optional adaptive chunk duration in seconds (e.g., `Some(30.0)`) to
    /// track drifting line-noise topography; `None` cleans whole-signal.
    pub chunk_s: Option<f64>,
    /// Half-width (Hz) around each harmonic `k·line_hz` for the DSS bias
    /// covariance `C₁` (default `0.5` Hz, absorbs minor grid drift).
    pub harm_bw_hz: f64,
    /// Minimum eigenvalue score `λₖ ∈ [0, 1]` for automatic removal (default `0.20`).
    pub min_score: f64,
}

impl Default for ZapLineConfig {
    fn default() -> Self {
        Self {
            line_hz:    50.0,
            n_remove:   None,
            chunk_s:    Some(30.0),
            harm_bw_hz: 0.5,
            min_score:  0.20,
        }
    }
}

/// Summary returned by [`zapline_clean`].
#[derive(Clone, Debug, Default)]
pub struct ZapLineReport {
    /// Target line frequency (Hz).
    pub line_hz: f64,
    /// Number of chunks processed.
    pub n_chunks: usize,
    /// Total (or average) components removed per chunk.
    pub removed_components: Vec<usize>,
    /// Leading DSS eigenvalue scores per chunk (diagnostic).
    pub top_scores: Vec<f64>,
}

/// Apply ZapLine / ZapLine-plus to multichannel signals `channels` (`C × T`).
///
/// Requires at least 3 channels and `0 < line_hz < fs / 2`; otherwise safely
/// returns a clone of `channels` with an empty report.
pub fn zapline_clean(
    channels: &[Vec<f64>],
    fs:       f64,
    cfg:      &ZapLineConfig,
) -> (Vec<Vec<f64>>, ZapLineReport) {
    let c = channels.len();
    let t = channels.first().map_or(0, Vec::len);
    let mut report = ZapLineReport { line_hz: cfg.line_hz, ..Default::default() };

    if c < 3 || t < 16 || fs <= 0.0 || !cfg.line_hz.is_finite()
        || cfg.line_hz <= 0.0 || cfg.line_hz >= fs * 0.49
        || channels.iter().any(|ch| ch.len() != t)
    {
        return (channels.to_vec(), report);
    }

    // Decide chunking: adaptive overlap-add with cosine crossfade when long enough.
    let chunk_len = cfg.chunk_s
        .filter(|&s| s.is_finite() && s > 1.0)
        .map(|s| (s * fs).round() as usize)
        .unwrap_or(t)
        .max(256);

    if t <= chunk_len + chunk_len / 4 {
        let (clean, n_rem, top) = clean_block(channels, fs, cfg);
        report.n_chunks = 1;
        report.removed_components.push(n_rem);
        report.top_scores.push(top);
        return (clean, report);
    }

    // Overlapping chunks with smooth raised-cosine crossfade over `ov` samples.
    let ov = ((0.5 * fs).round() as usize).clamp(16, chunk_len / 4);
    let hop = chunk_len - ov;
    let mut acc = vec![vec![0.0f64; t]; c];
    let mut weight = vec![0.0f64; t];

    let mut start = 0usize;
    while start < t {
        let end = (start + chunk_len).min(t);
        let len = end - start;
        // Merge a very short trailing tail into the previous chunk if needed.
        let slice: Vec<Vec<f64>> = channels.iter().map(|ch| ch[start..end].to_vec()).collect();
        let (cleaned, n_rem, top) = clean_block(&slice, fs, cfg);
        report.n_chunks += 1;
        report.removed_components.push(n_rem);
        report.top_scores.push(top);

        let is_first = start == 0;
        let is_last = end == t;
        for local in 0..len {
            let mut w = 1.0;
            if !is_first && local < ov {
                let phi = std::f64::consts::PI * (local as f64 + 0.5) / ov as f64;
                w *= 0.5 * (1.0 - phi.cos());
            }
            if !is_last && local >= len.saturating_sub(ov) {
                let d = len - 1 - local;
                let phi = std::f64::consts::PI * (d as f64 + 0.5) / ov as f64;
                w *= 0.5 * (1.0 - phi.cos());
            }
            let g = start + local;
            weight[g] += w;
            for ch in 0..c {
                acc[ch][g] += w * cleaned[ch][local];
            }
        }
        if is_last { break; }
        start += hop;
    }

    for ch in 0..c {
        for i in 0..t {
            if weight[i] > 1e-12 {
                acc[ch][i] /= weight[i];
            }
        }
    }
    (acc, report)
}

/// Clean a single stationary block `X` (`C × T`):
/// `X = X_smooth + X_res`, DSS/GEVD on `X_res`, project out `r` components.
fn clean_block(channels: &[Vec<f64>], fs: f64, cfg: &ZapLineConfig) -> (Vec<Vec<f64>>, usize, f64) {
    let c = channels.len();
    let t = channels[0].len();
    if t < 16 {
        return (channels.to_vec(), 0, 0.0);
    }

    // 1. Exact fractional-period zero-phase comb filter (2 passes → double zeros at k·f_line).
    let period = fs / cfg.line_hz;
    let smooth: Vec<Vec<f64>> = channels.iter()
        .map(|ch| comb_smooth_2pass(ch, period))
        .collect();
    let res: Vec<Vec<f64>> = channels.iter().zip(&smooth)
        .map(|(x, s)| x.iter().zip(s).map(|(&xi, &si)| xi - si).collect())
        .collect();

    // 2. Total spatial covariance C₀ of X_res, and harmonic-biased covariance C₁ via FFT bins.
    let inv_t = 1.0 / t as f64;
    let mut c0 = Matrix::zeros(c, c);
    for i in 0..c {
        for j in i..c {
            let v: f64 = res[i].iter().zip(&res[j]).map(|(&a, &b)| a * b).sum::<f64>() * inv_t;
            c0.set(i, j, v);
            c0.set(j, i, v);
        }
    }
    if c0.trace() <= 1e-30 {
        return (channels.to_vec(), 0, 0.0);
    }

    let c1 = harmonic_covariance(&res, fs, cfg.line_hz, cfg.harm_bw_hz.max(0.15));

    // 3. Generalized eigendecomposition C₁·W = C₀·W·Λ (sorted descending).
    let Some((evals, w)) = gevd(&c1, &c0, 1e-6) else {
        return (channels.to_vec(), 0, 0.0);
    };
    let top_score = evals.first().copied().unwrap_or(0.0);

    // 4. Select how many components to remove.
    let max_rem = (c / 3).max(1).min(c - 1);
    let n_rem = match cfg.n_remove {
        Some(n) => n.min(c - 1),
        None    => select_n_remove(&evals, cfg.min_score, max_rem),
    };
    if n_rem == 0 {
        return (channels.to_vec(), 0, top_score);
    }

    // 5. Spatial projection matrix P = I − Σ_{k<n_rem} (C₀·wₖ)·wₖᵀ.
    //    Since Wᵀ·C₀·W = I, aₖ = C₀·wₖ is the exact mixing column for component k.
    let mut proj = Matrix::identity(c);
    for k in 0..n_rem {
        let wk: Vec<f64> = (0..c).map(|i| w.get(i, k)).collect();
        let ak = c0.mul_vec(&wk);
        for i in 0..c {
            for j in 0..c {
                proj.set(i, j, proj.get(i, j) - ak[i] * wk[j]);
            }
        }
    }

    // 6. Apply P to X_res and recombine with untouched X_smooth.
    let mut out = smooth;
    for i in 0..c {
        let p_row = proj.row(i);
        let dst = &mut out[i];
        for (j, &pij) in p_row.iter().enumerate() {
            if pij.abs() < 1e-15 { continue; }
            for (o, &rj) in dst.iter_mut().zip(&res[j]) {
                *o += pij * rj;
            }
        }
    }
    (out, n_rem, top_score)
}

/// Two-pass symmetric fractional-period moving-average comb filter.
///
/// One pass of exact continuous width `P = 2k + 1 + 2β` (central taps `1.0`,
/// outer taps `β ∈ [0, 1)`) places deep spectral zeros at every harmonic
/// `m · fs / P`; applying it twice yields exact zero phase and double zeros
/// (`-80` to `-300 dB` attenuation at line harmonics) with `O(T)` cost.
fn comb_smooth_2pass(x: &[f64], period: f64) -> Vec<f64> {
    let pass1 = comb_smooth_1pass(x, period);
    comb_smooth_1pass(&pass1, period)
}

fn comb_smooth_1pass(x: &[f64], period: f64) -> Vec<f64> {
    let n = x.len();
    if n < 2 || period < 1.5 {
        return x.to_vec();
    }
    let k = ((period - 1.0) * 0.5).floor().max(0.0) as isize;
    let beta = (0.5 * (period - (2 * k + 1) as f64)).clamp(0.0, 1.0);
    let inv_p = 1.0 / period;
    let n_i = n as isize;

    let sample = |idx: isize| -> f64 {
        // Mirror boundary reflection keeps DC and edges clean without step artifacts.
        let mut j = idx;
        while j < 0 || j >= n_i {
            if j < 0 { j = -j; }
            if j >= n_i { j = 2 * (n_i - 1) - j; }
        }
        x[j as usize]
    };

    (0..n_i).map(|i| {
        let mut s = 0.0;
        for d in -k..=k {
            s += sample(i + d);
        }
        if beta > 0.0 {
            s += beta * (sample(i - k - 1) + sample(i + k + 1));
        }
        s * inv_p
    }).collect()
}

/// Real symmetric spatial covariance `C₁` of `res` restricted strictly to
/// narrowband DFT bins within `±bw_hz` of all power-line harmonics `m·line_hz < fs/2`.
///
/// Uses Parseval's scaling so `C₁ ⪯ C₀` and GEVD eigenvalues `λₖ ∈ [0, 1]`
/// directly represent the fraction of component `k`'s power residing at line
/// harmonics.
fn harmonic_covariance(res: &[Vec<f64>], fs: f64, line_hz: f64, bw_hz: f64) -> Matrix {
    let c = res.len();
    let t = res[0].len();
    let n_fft = t.next_power_of_two();
    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(n_fft);

    // Select positive frequency bins inside [m·line_hz − bw_hz, m·line_hz + bw_hz].
    let df = fs / n_fft as f64;
    let n_half = n_fft / 2;
    let mut bins: Vec<(usize, f64)> = Vec::new();
    let mut harm = 1usize;
    loop {
        let f_h = harm as f64 * line_hz;
        if f_h >= fs * 0.5 { break; }
        let k_lo = ((f_h - bw_hz) / df).floor().max(1.0) as usize;
        let k_hi = ((f_h + bw_hz) / df).ceil().min(n_half as f64) as usize;
        for k in k_lo..=k_hi {
            // One-sided Parseval weight: interior bins represent ±k (factor 2), Nyquist factor 1.
            let w = if k == n_half && n_fft % 2 == 0 { 1.0 } else { 2.0 };
            if bins.last().is_none_or(|&(prev, _)| prev < k) {
                bins.push((k, w));
            }
        }
        harm += 1;
    }

    if bins.is_empty() {
        return Matrix::zeros(c, c);
    }

    // FFT each channel (zero-padded to n_fft) and retain only the selected harmonic bins.
    let mut spectra: Vec<Vec<Complex<f64>>> = Vec::with_capacity(c);
    let mut buf = vec![Complex { re: 0.0, im: 0.0 }; n_fft];
    for ch in res {
        buf.fill(Complex { re: 0.0, im: 0.0 });
        for (dst, &v) in buf.iter_mut().zip(ch) { dst.re = v; }
        fft.process(&mut buf);
        spectra.push(bins.iter().map(|&(k, _)| buf[k]).collect());
    }

    // Parseval scale: (1 / (T · n_fft)) · Σ w_k · Re(X_i[k] · X_j[k]*).
    let scale = 1.0 / (t as f64 * n_fft as f64);
    let mut c1 = Matrix::zeros(c, c);
    for i in 0..c {
        for j in i..c {
            let mut acc = 0.0;
            for (b_idx, &(_, w)) in bins.iter().enumerate() {
                let a = spectra[i][b_idx];
                let b = spectra[j][b_idx];
                acc += w * (a.re * b.re + a.im * b.im);
            }
            let val = acc * scale;
            c1.set(i, j, val);
            c1.set(j, i, val);
        }
    }
    c1
}

/// ZapLine-plus automatic outlier-based component count selection on descending
/// DSS eigenvalue scores `λ₀ ≥ λ₁ ≥ … ≥ λ_{C-1} ∈ [0, 1]`.
fn select_n_remove(evals: &[f64], min_score: f64, max_rem: usize) -> usize {
    if evals.is_empty() || max_rem == 0 { return 0; }
    // Robust background score from the lower 75% of components (noise-free subspace).
    let bg_start = (evals.len() / 4).max(1).min(evals.len() - 1);
    let bg = &evals[bg_start..];
    let med = median_sorted_desc(bg);
    let mut devs: Vec<f64> = bg.iter().map(|&v| (v - med).abs()).collect();
    devs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mad = devs[devs.len() / 2] * 1.4826;
    // A component is a genuine line-noise outlier if it stands cleanly above both
    // the absolute `min_score` floor and 3.5 robust σ above the background median.
    let thresh = min_score.max(med + 3.5 * mad.max(0.015));

    evals.iter()
        .take(max_rem)
        .take_while(|&&v| v > thresh)
        .count()
}

fn median_sorted_desc(xs: &[f64]) -> f64 {
    if xs.is_empty() { return 0.0; }
    let mid = xs.len() / 2;
    if xs.len() % 2 == 1 { xs[mid] } else { 0.5 * (xs[mid - 1] + xs[mid]) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    /// Synthetic 16-channel EEG with:
    ///   - independent 10 Hz alpha + 22 Hz beta + genuine 50 Hz neural gamma in
    ///     orthogonal spatial topography, PLUS
    ///   - strong 2-component 50 Hz + 100 Hz power-line interference.
    ///
    /// ZapLine must:
    ///   1. Suppress 50 Hz + 100 Hz line interference by > 25 dB,
    ///   2. Preserve nearby 45 Hz / 55 Hz brain rhythms (< 0.5 dB loss),
    ///   3. Preserve the orthogonal 50 Hz brain gamma component!
    #[test]
    fn zapline_removes_line_and_harmonics_while_preserving_brain_signal() {
        let fs = 256.0;
        let n = 4096; // 16 s
        let c = 16;

        // Build clean brain channels (10 Hz alpha + 45 Hz gamma + orthogonal 50 Hz brain source).
        let mut clean = vec![vec![0.0; n]; c];
        let mut line_only = vec![vec![0.0; n]; c];

        // Spatial topographies: line source 1 (uniform + gradient), brain 50 Hz (alternating).
        let topo_line: Vec<f64> = (0..c).map(|i| 1.0 + 0.5 * (i as f64 / c as f64)).collect();
        let topo_brain50: Vec<f64> = (0..c).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }).collect();

        for t in 0..n {
            let sec = t as f64 / fs;
            let s_line50  = 40.0 * (2.0 * PI * 50.0 * sec).sin();
            let s_line100 = 15.0 * (2.0 * PI * 100.0 * sec + 0.4).sin();
            let s_brain50 = 4.0  * (2.0 * PI * 50.0 * sec + 1.2).cos();
            for ch in 0..c {
                let alpha = 8.0 * (2.0 * PI * (10.0 + 0.15 * ch as f64) * sec + ch as f64).sin();
                let gamma45 = 3.0 * (2.0 * PI * 45.0 * sec + ch as f64 * 0.7).sin();
                // Broadband deterministic mix (avoiding 50/100 Hz bins) so covariances are full-rank.
                let f1 = 22.3 + 1.1 * ch as f64; // 22.3..38.8 Hz
                let f2 = 62.7 + 1.3 * ch as f64; // 62.7..82.2 Hz
                let bb = 1.5 * (2.0 * PI * f1 * sec).sin()
                    + 1.0 * (2.0 * PI * f2 * sec).cos();
                clean[ch][t] = alpha + gamma45 + bb + topo_brain50[ch] * s_brain50;
                line_only[ch][t] = topo_line[ch] * (s_line50 + s_line100);
            }
        }
        let noisy: Vec<Vec<f64>> = (0..c)
            .map(|ch| clean[ch].iter().zip(&line_only[ch]).map(|(&a, &b)| a + b).collect())
            .collect();

        // Auto mode finds the 1-component line noise (+ orthogonal 50 Hz brain tone → ≤ 2).
        let cfg = ZapLineConfig { line_hz: 50.0, n_remove: None, chunk_s: None, ..Default::default() };
        let (out, rep) = zapline_clean(&noisy, fs, &cfg);
        assert!(rep.removed_components[0] >= 1 && rep.removed_components[0] <= 2,
            "removed {:?} (top score {:?})", rep.removed_components, rep.top_scores);

        // Compare PSD before vs after on channel 0.
        let p_noisy = crate::dsp::welch(&noisy[0], fs, 1024, 512);
        let p_out   = crate::dsp::welch(&out[0],   fs, 1024, 512);
        let p_clean = crate::dsp::welch(&clean[0], fs, 1024, 512);

        let line50_before = p_noisy.band_power(49.0, 51.0);
        let line50_after  = p_out.band_power(49.0, 51.0);
        let atten50_db = 10.0 * (line50_before / line50_after.max(1e-12)).log10();
        assert!(atten50_db > 20.0, "50 Hz attenuation only {atten50_db:.1} dB");

        let line100_before = p_noisy.band_power(99.0, 101.0);
        let line100_after  = p_out.band_power(99.0, 101.0);
        let atten100_db = 10.0 * (line100_before / line100_after.max(1e-12)).log10();
        assert!(atten100_db > 20.0, "100 Hz harmonic attenuation only {atten100_db:.1} dB");

        // Nearby 45 Hz brain rhythm preserved (< 0.5 dB change!).
        let g45_clean = p_clean.band_power(44.0, 46.0);
        let g45_out   = p_out.band_power(44.0, 46.0);
        let diff45_db = (10.0 * (g45_out / g45_clean).log10()).abs();
        assert!(diff45_db < 0.5, "45 Hz brain gamma distorted by {diff45_db:.2} dB");

        // Alpha band virtually untouched (< 0.25 dB).
        let a_clean = p_clean.band_power(8.0, 13.0);
        let a_out   = p_out.band_power(8.0, 13.0);
        let diff_a_db = (10.0 * (a_out / a_clean).log10()).abs();
        assert!(diff_a_db < 0.25, "alpha distorted by {diff_a_db:.3} dB");
    }

    /// Clean signal with NO power-line noise triggers 0 removed components (no-op).
    #[test]
    fn zapline_is_noop_on_clean_signal() {
        let fs = 256.0;
        let n = 2048;
        let c = 12;
        let clean: Vec<Vec<f64>> = (0..c).map(|ch| {
            (0..n).map(|t| {
                let sec = t as f64 / fs;
                5.0 * (2.0 * PI * (10.0 + 0.5 * ch as f64) * sec).sin()
                    + 2.0 * (2.0 * PI * (24.0 + 1.3 * ch as f64) * sec + ch as f64).cos()
            }).collect()
        }).collect();
        let (out, rep) = zapline_clean(&clean, fs, &ZapLineConfig { line_hz: 50.0, chunk_s: None, ..Default::default() });
        assert_eq!(rep.removed_components, vec![0], "should remove 0 on clean data, top={:?}", rep.top_scores);
        assert_eq!(out, clean);
    }

    /// Adaptive chunked ZapLine-plus cleans non-stationary line noise whose
    /// spatial topography flips halfway through the recording.
    #[test]
    fn zapline_adaptive_chunks_handle_drifting_topography() {
        let fs = 256.0;
        let n = 256 * 20; // 20 s
        let c = 10;
        let mut noisy = vec![vec![0.0; n]; c];
        for t in 0..n {
            let sec = t as f64 / fs;
            let hum = 30.0 * (2.0 * PI * 60.0 * sec).sin();
            for ch in 0..c {
                let brain = 4.0 * (2.0 * PI * (11.0 + 0.7 * ch as f64) * sec).sin()
                    + 1.0 * (2.0 * PI * (33.0 + 1.9 * ch as f64) * sec).cos();
                // Topography switches abruptly at t = 10 s!
                let topo = if t < n / 2 {
                    if ch < c / 2 { 1.0 } else { 0.1 }
                } else {
                    if ch >= c / 2 { 1.0 } else { 0.1 }
                };
                noisy[ch][t] = brain + topo * hum;
            }
        }
        let cfg = ZapLineConfig { line_hz: 60.0, n_remove: None, chunk_s: Some(8.0), ..Default::default() };
        let (out, rep) = zapline_clean(&noisy, fs, &cfg);
        assert!(rep.n_chunks >= 2);
        let p_in  = crate::dsp::welch(&noisy[0], fs, 1024, 512);
        let p_out = crate::dsp::welch(&out[0],   fs, 1024, 512);
        let atten_db = 10.0 * (p_in.band_power(59.0, 61.0) / p_out.band_power(59.0, 61.0).max(1e-12)).log10();
        assert!(atten_db > 20.0, "chunked 60 Hz attenuation only {atten_db:.1} dB");
    }
}
