//! Pure ASR (Artifact Subspace Reconstruction) layer.
//!
//! No UI/IO dependencies — plain data + math, unit-tested in isolation, mirroring
//! `src/ica` and `src/interp`.  Implements canonical continuous artifact cleaning
//! (Mullen et al. 2015; Kothe & Jung 2016; EEGLAB `clean_rawdata`; Chang et al.
//! 2020) and Riemannian rASR (Blum et al., *Frontiers in Human Neuroscience* 2019):
//!
//! 1. **Perceptual spectral shaping** (`0.5 Hz` zero-phase Butterworth high-pass +
//!    Kothe's EEG perceptual weighting boosting `<2 Hz` EOG and `>40 Hz` EMG while
//!    protecting `3–13 Hz` theta/alpha) on the detection signal.
//! 2. **Robust calibration** via either automatic clean-window selection
//!    (`clean_windows` + truncated generalized-Gaussian `fit_eeg_distribution`) or a
//!    manual baseline slice, using the Euclidean Weiszfeld geometric median or the
//!    SPD Affine-Invariant Riemannian geometric median (`rASR`).
//! 3. **Sliding-window subspace reconstruction** with `win ≥ max(0.5 s, 1.5·C/fs)`,
//!    safe pseudo-inverse (`tol = 1e-5` with Gram floor), and raised-cosine crossfade.
//!
//! ## DC & spectrum preservation
//! Detection runs on the spectrally shaped `det = shape(highpass(X))`, while the
//! linear spatial correction `(R − I)` is applied to the unshaped `highpass(X)`:
//! `clean = X + (R − I)·highpass(X)`.  In any clean window `R = I`, so the correction
//! is identically zero — DC offsets and clean brain rhythms pass through untouched.

pub mod linalg;

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use linalg::Mat;
use phasic_core::linalg::{
    jacobi_eigen as core_jacobi_eigen, karcher_mean, mat_exp_sym, mat_log_sym, mat_sqrt_sym,
    pinv as core_pinv, Matrix,
};
use rayon::prelude::*;
use crate::dsp::{FilterChain, FilterKind, FilterSpec};

/// Detection high-pass corner (Hz) — removes drift/DC before perceptual shaping.
const HP_HZ: f64 = 0.5;
/// Fraction of principal components ASR may reconstruct in any window (EEGLAB
/// `maxdims` = 0.66): the lowest-variance components are always kept.
const MAXDIMS_FRAC: f64 = 0.66;
/// Safe singular-value tolerance for `pinv(H)` (1000× above `jacobi_eigen`'s
/// `1e-13` Gram floor; matches SVD `pinv(H, 1e-6)` to `< 1e-10`).
const PINV_TOL: f64 = 1e-5;
/// Maximum total clean duration (seconds) fed into `calibrate_auto_clean`.
const MAX_AUTO_CALIB_S: f64 = 120.0;

/// Precomputed generalized-Gaussian quantile bounds & standard-deviation scale
/// factors for Kothe's `fit_eeg_distribution` (`quants = [0.022, 0.60]`,
/// `beta ∈ [1.70, 3.50]` in 13 uniform steps).
/// Each tuple is `(beta, z_lo, z_hi, std_factor)` where
/// `std_factor = sqrt(Gamma(3/beta) / Gamma(1/beta))`.
#[allow(clippy::excessive_precision)]
const BETA_TABLE: [(f64, f64, f64, f64); 13] = [
    (1.70, -1.608624584559653, 0.182115306908469, 0.779855733822342),
    (1.85, -1.504509597045159, 0.180266821894673, 0.738485065011255),
    (2.00, -1.424177271103546, 0.179143454621292, 0.707106781186548),
    (2.15, -1.360635580149061, 0.178505967053939, 0.682732699811623),
    (2.30, -1.309337125634676, 0.178199325699606, 0.663426559020883),
    (2.45, -1.267209136588222, 0.178120305557329, 0.647884972284139),
    (2.60, -1.232107552880287, 0.178198673402093, 0.635202164197160),
    (2.75, -1.202494925454939, 0.178385807546645, 0.624731448300014),
    (2.90, -1.177242586672162, 0.178647578848539, 0.616000305622003),
    (3.05, -1.155504875235000, 0.178959768933641, 0.608656487017706),
    (3.20, -1.136636734154579, 0.179305049360544, 0.602432761417990),
    (3.35, -1.120138284246098, 0.179670948476032, 0.597123244665460),
    (3.50, -1.105616664391420, 0.180048458596905, 0.592567131329862),
];

/// Covariance geometry used for ASR calibration & window estimation:
/// - [`Euclidean`](Self::Euclidean): standard ASR (Mullen et al. 2015) using the
///   Euclidean Weiszfeld geometric median of block covariances.
/// - [`Riemannian`](Self::Riemannian): **rASR** (Blum et al., *Frontiers in Human
///   Neuroscience* 2019) using the Affine-Invariant Riemannian geometric median on
///   `SPD(C)` over Ledoit–Wolf regularized block covariances (and Ledoit–Wolf window
///   covariances during cleaning).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum AsrMetric {
    #[default]
    Euclidean,
    Riemannian,
}

/// Sliding-window parameters for [`process`] and [`clean_streaming`].
#[derive(Clone, Copy)]
pub struct AsrParams {
    /// Nominal analysis/reconstruction window length in seconds (floored to
    /// `max(window_s, 1.5 * C / fs)` per EEGLAB `asr_process`).
    pub window_s: f64,
}

impl Default for AsrParams {
    fn default() -> Self { AsrParams { window_s: 0.5 } }
}

/// Summary of how ASR's clean reference was selected.
#[derive(Clone, Debug, PartialEq)]
pub enum AsrCalibSummary {
    /// Automatic EEGLAB `clean_windows` selection across the surveyed recording.
    AutoClean { clean_s: f64, surveyed_s: f64 },
    /// User-specified manual `[start_s, end_s)` baseline slice.
    Manual { start_s: f64, end_s: f64 },
}

/// Diagnostic QC report emitted by an offline ASR cleaning pass.
#[derive(Clone, Debug)]
pub struct AsrReport {
    pub metric:           AsrMetric,
    pub n_eeg_cleaned:    usize,
    pub n_excluded_bad:   usize,
    pub n_excluded_other: usize,
    pub calib:            AsrCalibSummary,
    pub windows_total:    usize,
    pub windows_modified: usize,
    pub var_retained_pct: f64,
    pub calibrated:       bool,
    pub note:             Option<String>,
}

/// Low-level cleaning statistics accumulated during [`clean_streaming_with_stats`].
#[derive(Clone, Copy, Debug, Default)]
pub struct AsrCleanStats {
    pub windows_total:    usize,
    pub windows_modified: usize,
    pub var_in_sum:       f64,
    pub var_out_sum:      f64,
}

impl AsrCleanStats {
    /// Percentage of high-passed EEG variance retained after ASR cleaning.
    pub fn var_retained_pct(&self) -> f64 {
        if self.var_in_sum <= 1e-18 {
            100.0
        } else {
            (100.0 * self.var_out_sum / self.var_in_sum).clamp(0.0, 200.0)
        }
    }
}

/// A completed calibration: the mixing matrix `M = sqrtm(robust cov)` and the
/// eigenbasis threshold operator `T = diag(thresholds)·Vᵀ` (with `V` the
/// eigenvectors of `M`).  Both `n×n` (`n` = channel count).
pub struct AsrState {
    pub mixing:    Mat,
    pub threshold: Mat,
    mixing_m:      Matrix,
    threshold_m:   Matrix,
}

/// The materialized clean signal: cleaned samples (kept-channel order, µV, full
/// rate), plus the channel `names`/`sfreq`/`duration_s` it was computed for.
pub struct AsrClean {
    pub channels:   Vec<Vec<f32>>,
    pub names:      Vec<String>,
    pub sfreq:      f32,
    pub duration_s: f64,
}

/// Effective ASR window length in samples, enforcing EEGLAB's `max(window_s, 1.5*C/fs)`
/// floor so sample covariances remain well-conditioned even at high channel counts
/// and low sample rates (e.g. 64 ch @ 160 Hz → `0.60 s` = 96 samples).
fn asr_window_samples(window_s: f64, n_ch: usize, fs: f64, max_len: usize) -> usize {
    let min_s = window_s.max(1.5 * n_ch as f64 / fs.max(1.0));
    let mut win = (min_s * fs).round() as usize;
    win = win.clamp(2, max_len.max(2));
    if win % 2 == 1 {
        win = (win + 1).min(max_len.max(2));
    }
    win
}

/// High-pass every channel row (`HP_HZ`) with a zero-phase 4th-order Butterworth,
/// parallelized across channels.
fn highpass_rows(rows: &[Vec<f64>], fs: f64) -> Vec<Vec<f64>> {
    let chain = FilterChain::design(
        &[FilterSpec { kind: FilterKind::HighPass { cutoff_hz: HP_HZ, order: 4 }, enabled: true }],
        fs as f32,
    );
    rows.par_iter().map(|r| { let mut b = r.clone(); chain.apply_zero_phase_even(&mut b); b }).collect()
}

/// Apply Kothe's perceptual EEG spectral shaping (`FilterChain::asr_shaping`)
/// zero-phase to already high-passed rows, returning the detection signal `det`.
fn shape_rows(hp: &[Vec<f64>], fs: f64) -> Vec<Vec<f64>> {
    let chain = FilterChain::asr_shaping(fs as f32);
    if chain.is_empty() {
        return hp.to_vec();
    }
    hp.par_iter().map(|r| { let mut b = r.clone(); chain.apply_zero_phase_even(&mut b); b }).collect()
}

/// Mean-removed channel covariance over columns `[a, b)`, `C = Xc·Xcᵀ / (N−1)`.
/// Flat symmetric `n×n` [`Matrix`].
fn cov_unbiased_slice(x: &[Vec<f64>], a: usize, b: usize) -> Matrix {
    let n = x.len();
    let len = b.saturating_sub(a);
    if n == 0 || len < 2 {
        return Matrix::zeros(n, n);
    }
    let denom = (len - 1) as f64;
    let inv_len = 1.0 / len as f64;
    let mean: Vec<f64> = (0..n).map(|i| x[i][a..b].iter().sum::<f64>() * inv_len).collect();
    let mut c = Matrix::zeros(n, n);
    for i in 0..n {
        let mi = mean[i];
        let xi = &x[i][a..b];
        for j in i..n {
            let mj = mean[j];
            let xj = &x[j][a..b];
            let mut s = 0.0;
            for (&vi, &vj) in xi.iter().zip(xj) {
                s += (vi - mi) * (vj - mj);
            }
            let v = s / denom;
            c.set(i, j, v);
            c.set(j, i, v);
        }
    }
    c
}

/// Slice-based Ledoit–Wolf (2004) analytical shrinkage covariance over `[a, b)`,
/// avoiding per-block `Vec<Vec<f64>>` clones.  Strictly SPD even when `T ≈ C` or
/// channels are duplicated.
fn cov_lwf_slice(x: &[Vec<f64>], a: usize, b: usize) -> Option<Matrix> {
    let c = x.len();
    let t = b.saturating_sub(a);
    if c == 0 || t < 2 {
        return None;
    }
    let cf = c as f64;
    let tf = t as f64;
    let means: Vec<f64> = (0..c).map(|i| x[i][a..b].iter().sum::<f64>() / tf).collect();

    // MLE sample covariance S = (1/T) X_c X_cᵀ.
    let mut s = Matrix::zeros(c, c);
    for i in 0..c {
        let mi = means[i];
        let xi = &x[i][a..b];
        for j in i..c {
            let mj = means[j];
            let xj = &x[j][a..b];
            let mut acc = 0.0;
            for (&vi, &vj) in xi.iter().zip(xj) {
                acc += (vi - mi) * (vj - mj);
            }
            let val = acc / tf;
            s.set(i, j, val);
            s.set(j, i, val);
        }
    }

    let mu = s.trace() / cf;
    let mut delta2 = 0.0;
    let mut s_frob2 = 0.0;
    for i in 0..c {
        for j in 0..c {
            let sij = s.get(i, j);
            s_frob2 += sij * sij;
            let diff = if i == j { sij - mu } else { sij };
            delta2 += diff * diff;
        }
    }
    delta2 /= cf;
    if delta2 <= 1e-30 {
        return Some(Matrix::diag(&vec![mu.max(1e-12); c]));
    }

    let mut sum_norm4 = 0.0;
    for k in 0..t {
        let mut n2 = 0.0;
        for i in 0..c {
            let v = x[i][a + k] - means[i];
            n2 += v * v;
        }
        sum_norm4 += n2 * n2;
    }
    let beta2 = ((sum_norm4 - tf * s_frob2) / (cf * tf * tf)).max(0.0);
    let alpha = (beta2 / delta2).clamp(0.0, 1.0);

    let mut out = s.scale(1.0 - alpha);
    let diag_add = alpha * mu;
    for i in 0..c {
        out.set(i, i, out.get(i, i) + diag_add);
    }
    Some(out)
}

/// Robust median + MAD fallback for short distributions (`m < 16`).
fn median_mad_fallback(sorted: &[f64]) -> (f64, f64) {
    let m = sorted.len();
    if m == 0 { return (0.0, 1e-12); }
    let med = if m % 2 == 1 { sorted[m / 2] } else { 0.5 * (sorted[m / 2 - 1] + sorted[m / 2]) };
    let mut devs: Vec<f64> = sorted.iter().map(|&x| (x - med).abs()).collect();
    devs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mad = if m % 2 == 1 { devs[m / 2] } else { 0.5 * (devs[m / 2 - 1] + devs[m / 2]) };
    let sig = 1.4826 * mad;
    if sig > 1e-12 {
        (med, sig)
    } else {
        let mean = sorted.iter().sum::<f64>() / m as f64;
        let var = sorted.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / m as f64;
        (med, var.sqrt().max(1e-12))
    }
}

/// Estimate the mean and standard deviation `(mu, sigma)` of the **clean** core of
/// an EEG amplitude/RMS distribution via Kothe & Jung's (2016) truncated generalized
/// Gaussian estimator (`fit_eeg_distribution` in EEGLAB `clean_rawdata`).
///
/// Survives up to ~50% upper-tail artifact contamination without inflating `sigma`.
pub(crate) fn fit_eeg_distribution(mut v: Vec<f64>) -> (f64, f64) {
    v.retain(|x| x.is_finite());
    let m = v.len();
    if m == 0 {
        return (0.0, 1e-12);
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    if m < 16 {
        return median_mad_fallback(&v);
    }

    let max_nb = (3.0 * (1.0 + m as f64 * 0.5).log2()).round().max(10.0) as usize;
    // Cap bin count so small slices (short recordings) never produce sparse empty-bin histograms.
    let nb = max_nb.min((m / 6).max(6));
    // Precompute normalized truncated generalized-Gaussian bin probabilities for
    // each beta in BETA_TABLE (16 trapezoidal substeps per bin).
    const SUB: usize = 16;
    let mut ref_pdfs: Vec<Vec<f64>> = Vec::with_capacity(BETA_TABLE.len());
    for &(beta, z0, z1, _) in &BETA_TABLE {
        let du = (z1 - z0) / (nb * SUB) as f64;
        let mut bins = vec![0.0; nb];
        let mut total = 0.0;
        for (bi, slot) in bins.iter_mut().enumerate() {
            let mut area = 0.0;
            for k in 0..SUB {
                let u0 = z0 + (bi * SUB + k) as f64 * du;
                let u1 = u0 + du;
                let f0 = (-u0.abs().powf(beta)).exp();
                let f1 = (-u1.abs().powf(beta)).exp();
                area += 0.5 * (f0 + f1) * du;
            }
            *slot = area;
            total += area;
        }
        if total > 0.0 {
            for slot in &mut bins { *slot /= total; }
        }
        ref_pdfs.push(bins);
    }

    let q_lo = 0.022_f64;
    let q_hi = 0.60_f64;
    let q_span = q_hi - q_lo;
    let max_dropout = 0.10_f64;
    let lo_step = ((m as f64 * 0.02).round() as usize).max(1);

    let mut opt_err = f64::INFINITY;
    let mut opt_mu = 0.0;
    let mut opt_sig = 0.0;
    let mut hist = vec![0.0; nb];

    let mut w_step = 0usize;
    loop {
        let width_frac = 0.25 + w_step as f64 * 0.02;
        if width_frac > 1.0001 { break; }
        w_step += 1;
        let sub_len = (m as f64 * width_frac * q_span).round() as usize;
        if sub_len < 10 || sub_len > m { continue; }
        let max_lo = ((m as f64 * (max_dropout + width_frac * q_lo)).round() as usize)
            .min(m - sub_len);
        let inv_sub = 1.0 / sub_len as f64;

        let mut lo = 0usize;
        while lo <= max_lo {
            let sub = &v[lo..lo + sub_len];
            let s0 = sub[0];
            let span = sub[sub_len - 1] - s0;
            if span > 1e-12 {
                hist.fill(0.0);
                let inv_span = nb as f64 / span;
                for &x in sub {
                    let b = (((x - s0) * inv_span) as usize).min(nb - 1);
                    hist[b] += inv_sub;
                }
                for (bi, rpdf) in ref_pdfs.iter().enumerate() {
                    let err: f64 = rpdf.iter().zip(&hist).map(|(&p, &q)| (p - q).abs()).sum();
                    if err < opt_err {
                        opt_err = err;
                        let (_, z0, z1, std_fac) = BETA_TABLE[bi];
                        let scale_b = span / (z1 - z0);
                        opt_mu = s0 - z0 * scale_b;
                        opt_sig = scale_b * std_fac;
                    }
                }
            }
            lo += lo_step;
        }
    }

    if opt_err.is_finite() && opt_mu.is_finite() && opt_sig.is_finite() && opt_sig > 1e-12 {
        (opt_mu, opt_sig)
    } else {
        median_mad_fallback(&v)
    }
}

/// Collect block index tuples `(seg_idx, a, b)` across a set of clean segments.
fn collect_block_ranges(segments: &[(&[Vec<f64>], usize, usize)], win: usize) -> Vec<(usize, usize, usize)> {
    let mut ranges = Vec::new();
    for (si, &(_, a, b)) in segments.iter().enumerate() {
        let len = b.saturating_sub(a);
        if len < 2 { continue; }
        let block = win.clamp(2, len);
        let step = (block / 2).max(1);
        let mut s = a;
        while s + block <= b {
            ranges.push((si, s, s + block));
            s += step;
        }
        if ranges.last().is_none_or(|&(psi, _, _)| psi != si) {
            ranges.push((si, a, b));
        }
    }
    ranges
}

/// Robust covariance by the Euclidean geometric median (Weiszfeld iteration) of
/// per-block covariances across clean segments.
fn geometric_median_cov_segments(
    segments: &[(&[Vec<f64>], usize, usize)],
    n: usize,
    win: usize,
    cancel: Option<&AtomicBool>,
) -> Option<Matrix> {
    let ranges = collect_block_ranges(segments, win);
    if ranges.is_empty() { return None; }
    let blocks: Vec<Vec<f64>> = ranges.par_iter()
        .map(|&(si, a, b)| cov_unbiased_slice(segments[si].0, a, b).data)
        .collect();
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) { return None; }

    let dim = n * n;
    let inv_b = 1.0 / blocks.len() as f64;
    let mut med = vec![0.0; dim];
    for blk in &blocks {
        for (dst, &src) in med.iter_mut().zip(blk) { *dst += src * inv_b; }
    }
    if blocks.len() == 1 {
        let mut out = Matrix { rows: n, cols: n, data: med };
        out.symmetrize();
        return Some(out);
    }

    for _ in 0..50 {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) { return None; }
        let mut wsum = 0.0;
        let mut next = vec![0.0; dim];
        for blk in &blocks {
            let dist = blk.iter().zip(&med).map(|(&x, &m)| (x - m) * (x - m)).sum::<f64>().sqrt().max(1e-12);
            let w = 1.0 / dist;
            wsum += w;
            for (nk, &bk) in next.iter_mut().zip(blk) { *nk += w * bk; }
        }
        if wsum <= 0.0 { break; }
        for nk in &mut next { *nk /= wsum; }
        let delta = next.iter().zip(&med).map(|(&a, &b)| (a - b) * (a - b)).sum::<f64>().sqrt();
        med = next;
        if delta < 1e-9 { break; }
    }
    let mut out = Matrix { rows: n, cols: n, data: med };
    out.symmetrize();
    Some(out)
}

/// Robust covariance on the SPD manifold via the **Riemannian geometric median**
/// (Fletcher et al. 2009; Blum et al. 2019 rASR): parallel Ledoit–Wolf block
/// covariances aggregated by parallelized Weiszfeld inverse-geodesic-distance
/// weighting on `SPD(C)`.
fn riemannian_median_cov_segments(
    segments: &[(&[Vec<f64>], usize, usize)],
    n: usize,
    win: usize,
    cancel: Option<&AtomicBool>,
) -> Option<Matrix> {
    let ranges = collect_block_ranges(segments, win);
    if ranges.is_empty() { return None; }
    let blocks: Vec<Matrix> = ranges.par_iter()
        .filter_map(|&(si, a, b)| cov_lwf_slice(segments[si].0, a, b))
        .collect();
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) { return None; }
    if blocks.is_empty() {
        return geometric_median_cov_segments(segments, n, win, cancel);
    }
    if blocks.len() == 1 {
        return Some(blocks[0].clone());
    }

    // Fast 3-iter Karcher warm start (falls back to Euclidean mean of LWF blocks).
    let mut mean = karcher_mean(&blocks, None, 1e-4, 3).unwrap_or_else(|| {
        let mut avg = Matrix::zeros(n, n);
        let inv = 1.0 / blocks.len() as f64;
        for blk in &blocks {
            for (d, &s) in avg.data.iter_mut().zip(&blk.data) { *d += s * inv; }
        }
        avg.symmetrize();
        avg
    });

    for _ in 0..12 {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) { return None; }
        // Fuse M^(1/2) and M^(-1/2) into a single eigendecomposition of `mean`.
        let (evals, v) = core_jacobi_eigen(&mean);
        let dmax = evals.first().copied().unwrap_or(0.0);
        if !dmax.is_finite() || dmax <= 0.0 { break; }
        let cutoff = dmax * 1e-15;
        if evals.iter().any(|&e| !e.is_finite() || e <= cutoff) { break; }

        let mut m_sq = Matrix::zeros(n, n);
        let mut m_isq = Matrix::zeros(n, n);
        let sq_w: Vec<f64> = evals.iter().map(|&e| e.sqrt()).collect();
        let isq_w: Vec<f64> = sq_w.iter().map(|&s| 1.0 / s).collect();
        for i in 0..n {
            for j in i..n {
                let (mut s_sq, mut s_isq) = (0.0, 0.0);
                for k in 0..n {
                    let prod = v.get(i, k) * v.get(j, k);
                    s_sq += prod * sq_w[k];
                    s_isq += prod * isq_w[k];
                }
                m_sq.set(i, j, s_sq);   m_sq.set(j, i, s_sq);
                m_isq.set(i, j, s_isq); m_isq.set(j, i, s_isq);
            }
        }

        // Parallelized per-block whitened matrix log & inverse geodesic distance weights.
        let weighted_logs: Vec<(f64, Matrix)> = blocks.par_iter()
            .filter_map(|b| {
                let mut whitened = m_isq.matmul(b).matmul(&m_isq);
                whitened.symmetrize();
                let l = mat_log_sym(&whitened)?;
                let dist = l.frobenius_norm().max(1e-6);
                Some((1.0 / dist, l))
            })
            .collect();
        if weighted_logs.is_empty() { break; }

        let wsum: f64 = weighted_logs.iter().map(|(w, _)| *w).sum();
        if wsum <= 0.0 { break; }

        let mut j = Matrix::zeros(n, n);
        for (w, l) in &weighted_logs {
            let wn = w / wsum;
            for (dst, &src) in j.data.iter_mut().zip(&l.data) {
                *dst += wn * src;
            }
        }
        j.symmetrize();
        let crit = j.frobenius_norm();
        let exp_j = mat_exp_sym(&j);
        mean = m_sq.matmul(&exp_j).matmul(&m_sq);
        mean.symmetrize();
        if crit < 1e-6 { break; }
    }
    Some(mean)
}

/// Core calibration over one or more already high-passed + spectrally shaped
/// contiguous segments `(det_rows, start, end)`.  Block covariances and component
/// RMS windows stay strictly inside each segment (never crossing a seam).
fn calibrate_from_shaped_segments(
    segments: &[(&[Vec<f64>], usize, usize)],
    fs:       f64,
    cutoff:   f64,
    metric:   AsrMetric,
    cancel:   Option<&AtomicBool>,
) -> Option<AsrState> {
    let n = segments.first()?.0.len();
    if n < 2 { return None; }
    let total_t: usize = segments.iter().map(|&(_, a, b)| b.saturating_sub(a)).sum();
    if total_t < n { return None; }
    let max_seg_t = segments.iter().map(|&(_, a, b)| b.saturating_sub(a)).max().unwrap_or(0);
    if max_seg_t < 2 { return None; }

    let win = asr_window_samples(0.5, n, fs, max_seg_t);
    let cov = match metric {
        AsrMetric::Euclidean  => geometric_median_cov_segments(segments, n, win, cancel)?,
        AsrMetric::Riemannian => riemannian_median_cov_segments(segments, n, win, cancel)?,
    };
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) { return None; }
    if !cov.is_finite() || cov.trace() <= 1e-18 { return None; }

    let mixing_m = mat_sqrt_sym(&cov);
    let (_dm, vm) = core_jacobi_eigen(&mixing_m);
    let vmt = vm.transpose(); // row j = eigenvector j

    // Per-component threshold from the distribution of each component's windowed RMS
    // strictly inside each clean segment, fit via Kothe's `fit_eeg_distribution`.
    let step = ((win as f64 * 0.34) as usize).max(1);
    let thresh: Vec<f64> = (0..n).into_par_iter().map(|j| {
        let vj = vmt.row(j);
        let mut rms: Vec<f64> = Vec::new();
        for &(det, a, b) in segments {
            let len = b.saturating_sub(a);
            if len < 2 { continue; }
            // Project segment onto eigenvector j: y[k] = ⟨v_j, det[:, a + k]⟩.
            let mut y = vec![0.0; len];
            for (c, &w) in vj.iter().enumerate() {
                if w == 0.0 { continue; }
                let row = &det[c][a..b];
                for (dst, &v) in y.iter_mut().zip(row) {
                    *dst += w * v;
                }
            }
            if len >= win {
                let mut s = 0;
                while s + win <= len {
                    let acc: f64 = y[s..s + win].iter().map(|&v| v * v).sum();
                    rms.push((acc / win as f64).sqrt());
                    s += step;
                }
            } else {
                let acc: f64 = y.iter().map(|&v| v * v).sum();
                rms.push((acc / len as f64).sqrt());
            }
        }
        let (mu, sig) = fit_eeg_distribution(rms);
        mu + cutoff * sig
    }).collect();

    let mut threshold_m = Matrix::zeros(n, n);
    for j in 0..n {
        let tj = thresh[j];
        for k in 0..n {
            threshold_m.set(j, k, tj * vmt.get(j, k));
        }
    }
    let mixing = mixing_m.to_rows();
    let threshold = threshold_m.to_rows();
    Some(AsrState { mixing, threshold, mixing_m, threshold_m })
}

/// Calibrate on clean reference `cal` (row per channel, column per sample) using
/// the Euclidean geometric median (standard ASR).  Returns `None` for degenerate
/// input (fewer than two channels, ragged rows, or fewer samples than channels).
/// `cutoff` is the burst-rejection threshold in standard deviations.
pub fn calibrate(cal: &[Vec<f64>], fs: f64, cutoff: f64) -> Option<AsrState> {
    calibrate_with_metric(cal, fs, cutoff, AsrMetric::Euclidean)
}

/// Calibrate ASR on clean reference `cal` using the chosen covariance geometry
/// (`AsrMetric::Euclidean` for standard ASR, or `AsrMetric::Riemannian` for rASR).
pub fn calibrate_with_metric(
    cal:    &[Vec<f64>],
    fs:     f64,
    cutoff: f64,
    metric: AsrMetric,
) -> Option<AsrState> {
    calibrate_with_metric_cancel(cal, fs, cutoff, metric, None)
}

/// Cancellable variant of [`calibrate_with_metric`].
pub fn calibrate_with_metric_cancel(
    cal:    &[Vec<f64>],
    fs:     f64,
    cutoff: f64,
    metric: AsrMetric,
    cancel: Option<&AtomicBool>,
) -> Option<AsrState> {
    let n = cal.len();
    if n < 2 { return None; }
    let t = cal[0].len();
    if t < n || cal.iter().any(|r| r.len() != t) { return None; }
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) { return None; }

    let hp = highpass_rows(cal, fs);
    let det = shape_rows(&hp, fs);
    calibrate_from_shaped_segments(&[(&det, 0, t)], fs, cutoff, metric, cancel)
}

/// Automatic clean-window calibration (EEGLAB `clean_windows` + `asr_calibrate`).
///
/// Each element of `blocks` is a raw contiguous segment (`n × t_b`).  Each block
/// is high-passed and spectrally shaped independently, scored in 1-s 50%-overlap
/// windows via per-channel `fit_eeg_distribution` z-scores (`[-3.5, +5.5] σ`,
/// `max_bad_channels = 7.5%`), merged into disjoint clean intervals (capped at
/// `120 s`), and calibrated without ever crossing a segment seam.
///
/// Returns `Some((state, clean_s, surveyed_s))` or `None` if degenerate/cancelled.
pub fn calibrate_auto_clean(
    blocks: &[Vec<Vec<f64>>],
    fs:     f64,
    cutoff: f64,
    metric: AsrMetric,
    cancel: Option<&AtomicBool>,
) -> Option<(AsrState, f64, f64)> {
    if blocks.is_empty() || fs <= 0.0 { return None; }
    let n = blocks[0].len();
    if n < 2 { return None; }
    let mut surveyed_samples = 0usize;
    for blk in blocks {
        if blk.len() != n { return None; }
        let t = blk[0].len();
        if t < 2 || blk.iter().any(|r| r.len() != t) { return None; }
        surveyed_samples += t;
    }
    if surveyed_samples < n { return None; }
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) { return None; }

    // Filter each contiguous block independently so no seam transient is created.
    let mut det_blocks: Vec<Vec<Vec<f64>>> = Vec::with_capacity(blocks.len());
    for blk in blocks {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) { return None; }
        let hp = highpass_rows(blk, fs);
        det_blocks.push(shape_rows(&hp, fs));
    }

    let max_blk_t = det_blocks.iter().map(|b| b[0].len()).max().unwrap_or(0);
    let w1 = (fs.round() as usize).clamp(16.min(max_blk_t), max_blk_t);
    let hop1 = (w1 / 2).max(1);

    // Enumerate 1-s windows across all blocks: (block_idx, start, end).
    let mut win_meta: Vec<(usize, usize, usize)> = Vec::new();
    for (bi, blk) in det_blocks.iter().enumerate() {
        let tb = blk[0].len();
        if tb < w1 {
            win_meta.push((bi, 0, tb));
            continue;
        }
        let mut s = 0;
        while s + w1 <= tb {
            win_meta.push((bi, s, s + w1));
            s += hop1;
        }
    }
    let nw = win_meta.len();
    let surveyed_s = surveyed_samples as f64 / fs;
    if nw < 4 {
        // Very short recording: calibrate on all surveyed blocks directly.
        let segs: Vec<(&[Vec<f64>], usize, usize)> = det_blocks.iter()
            .map(|b| (b.as_slice(), 0, b[0].len())).collect();
        let st = calibrate_from_shaped_segments(&segs, fs, cutoff, metric, cancel)?;
        return Some((st, surveyed_s, surveyed_s));
    }

    // Per-channel windowed RMS -> robust z-scores via Kothe's `fit_eeg_distribution`.
    let z_rows: Vec<Vec<f64>> = (0..n).into_par_iter().map(|c| {
        let rms: Vec<f64> = win_meta.iter().map(|&(bi, s, e)| {
            let slice = &det_blocks[bi][c][s..e];
            let acc: f64 = slice.iter().map(|&v| v * v).sum();
            (acc / slice.len() as f64).sqrt()
        }).collect();
        let (mu, sig) = fit_eeg_distribution(rms.clone());
        let inv_sig = 1.0 / sig.max(1e-12);
        rms.into_iter().map(|r| (r - mu) * inv_sig).collect()
    }).collect();

    // Score each window: fraction of channels outside [-3.5, +5.5] sigma, plus
    // 90th-percentile |z| for fallback ranking & 120-s budget cap.
    let mut bad_frac = vec![0.0; nw];
    let mut p90_absz = vec![0.0; nw];
    let p90_idx = ((0.90 * n as f64) as usize).min(n - 1);
    let mut col_z = vec![0.0; n];
    for w in 0..nw {
        let mut bad = 0usize;
        for c in 0..n {
            let z = z_rows[c][w];
            if !(-3.5..=5.5).contains(&z) { bad += 1; }
            col_z[c] = z.abs();
        }
        col_z.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        bad_frac[w] = bad as f64 / n as f64;
        p90_absz[w] = col_z[p90_idx];
    }

    let mut chosen: Vec<usize> = (0..nw).filter(|&w| bad_frac[w] <= 0.075).collect();
    if chosen.len() < 4 {
        // Fallback: cleanest 50% of windows by 90th-percentile |z|.
        let mut order: Vec<usize> = (0..nw).collect();
        order.sort_by(|&a, &b| p90_absz[a].partial_cmp(&p90_absz[b]).unwrap_or(std::cmp::Ordering::Equal));
        let keep_n = (nw / 2).max(4).min(nw);
        chosen = order[..keep_n].to_vec();
    }

    // Cap total clean reference duration at MAX_AUTO_CALIB_S by keeping the
    // cleanest windows if more than 120 s passed.
    let max_clean_windows = ((MAX_AUTO_CALIB_S * fs) / hop1 as f64).ceil() as usize;
    if chosen.len() > max_clean_windows {
        chosen.sort_by(|&a, &b| p90_absz[a].partial_cmp(&p90_absz[b]).unwrap_or(std::cmp::Ordering::Equal));
        chosen.truncate(max_clean_windows);
    }

    // Merge overlapping selected windows within each block into disjoint intervals.
    let mut per_block: Vec<Vec<(usize, usize)>> = vec![Vec::new(); det_blocks.len()];
    for wi in chosen {
        let (bi, s, e) = win_meta[wi];
        per_block[bi].push((s, e));
    }
    let mut segs: Vec<(&[Vec<f64>], usize, usize)> = Vec::new();
    let mut clean_samples = 0usize;
    for (bi, mut ivs) in per_block.into_iter().enumerate() {
        if ivs.is_empty() { continue; }
        ivs.sort_unstable();
        let (mut cur_s, mut cur_e) = ivs[0];
        for (s, e) in ivs.into_iter().skip(1) {
            if s <= cur_e {
                cur_e = cur_e.max(e);
            } else {
                clean_samples += cur_e - cur_s;
                segs.push((det_blocks[bi].as_slice(), cur_s, cur_e));
                cur_s = s;
                cur_e = e;
            }
        }
        clean_samples += cur_e - cur_s;
        segs.push((det_blocks[bi].as_slice(), cur_s, cur_e));
    }

    let state = calibrate_from_shaped_segments(&segs, fs, cutoff, metric, cancel)?;
    Some((state, clean_samples as f64 / fs, surveyed_s))
}

/// Compute the ASR correction matrix `R − I` for one window `[a, b)` of the
/// spectrally shaped detection signal `det`.
///
/// Returns `None` when every component is within threshold (clean window ⇒
/// `R = I`, so `(R − I) ≡ 0` and the caller skips the `O(n²)` matrix-vector
/// product completely).  Returns `Some(R − I)` when ≥ 1 component is reconstructed.
fn window_recon_mat(det: &[Vec<f64>], a: usize, b: usize, state: &AsrState) -> Option<Matrix> {
    let n = det.len();
    // Always use unshrunk sample covariance here so eigenvalues `d[i]` are on the exact
    // same variance scale as the unshrunk per-component RMS thresholds `T` (shrinking
    // toward μ·I inflates small eigenvalues and causes false rejections on clean windows).
    let cov = cov_unbiased_slice(det, a, b);
    let (d, av) = core_jacobi_eigen(&cov); // columns of av are eigenvectors (d descending)
    let tv = state.threshold_m.matmul(&av); // T·A, column i ↔ component i

    // Protect the lowest-variance `n_protect` components (`maxdims = 0.66`).
    let n_protect = n - ((MAXDIMS_FRAC * n as f64).round() as usize).min(n);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| d[i].partial_cmp(&d[j]).unwrap_or(std::cmp::Ordering::Equal));
    let mut keep = vec![false; n];
    for (rank, &i) in order.iter().enumerate() {
        let mut thr2 = 0.0;
        for r in 0..n {
            let v = tv.get(r, i);
            thr2 += v * v;
        }
        keep[i] = rank < n_protect || d[i].max(0.0) <= thr2;
    }
    if keep.iter().all(|&k| k) {
        return None;
    }

    // H = diag(keep)·(Aᵀ·M): zero the rows of the dropped components.
    let avt = av.transpose();
    let mut h = avt.matmul(&state.mixing_m);
    for (i, &k) in keep.iter().enumerate() {
        if !k {
            h.row_mut(i).fill(0.0);
        }
    }
    // R = M · pinv(H) · Aᵀ, then return ΔR = R − I.
    let p = core_pinv(&h, PINV_TOL);
    let mut r = state.mixing_m.matmul(&p).matmul(&avt);
    for i in 0..n {
        r.set(i, i, r.get(i, i) - 1.0);
    }
    Some(r)
}

/// Clean `data` (row per channel, column per sample) with a calibrated `state`.
/// Slides a half-overlapped window; each window's reconstruction `R` is derived
/// from the spectrally shaped detection signal and applied as a **correction** to
/// the unshaped high-passed samples — `clean = X + (R − I)·highpass(X)` — so clean
/// regions pass through untouched (preserving DC & clean brain spectrum).
pub fn process(state: &AsrState, data: &[Vec<f64>], fs: f64, p: AsrParams) -> Vec<Vec<f64>> {
    let n = data.len();
    if n == 0 { return Vec::new(); }
    let t = data[0].len();
    if t == 0 || data.iter().any(|r| r.len() != t) { return data.to_vec(); }

    let win = asr_window_samples(p.window_s, n, fs, t);
    let hop = (win / 2).max(1);
    let blend = (win / 4).max(1);
    let hp = highpass_rows(data, fs);
    let det = shape_rows(&hp, fs);
    let (corr, _, _) = chunk_correction(
        &hp,
        |s, e| window_recon_mat(&det, s, e, state),
        0, t, t, 0, win, hop, blend,
    );

    let mut out = data.to_vec();
    for (i, ci) in corr.iter().enumerate() {
        for (off, &c) in ci.iter().enumerate() { out[i][off] += c; }
    }
    out
}

/// Target processing-chunk length (seconds) for [`clean_streaming_with_stats`].
/// Smaller (10 s) chunks keep peak memory low, scale across cores even on 30–180 s
/// recordings, and drive smooth incremental progress updates.
const CHUNK_S: f64 = 10.0;
/// Warmup margin (seconds) around each chunk so the chunk-local zero-phase 0.5 Hz
/// high-pass and spectral shaping filters settle cleanly before the kept region.
const CHUNK_MARGIN_S: f64 = 2.0;

/// Memory-lean whole-recording clean with diagnostics, incremental progress, and
/// cooperative cancellation.
///
/// Chunks are aligned to exact multiples of `hop` and each chunk includes a full
/// look-back window (`proc_start = start - win`) so chunk boundaries are seamless
/// with monolithic [`process`].
///
/// Returns `None` if cancelled via `cancel`.
#[allow(clippy::too_many_arguments)]
pub fn clean_streaming_with_stats(
    state:       &AsrState,
    n:           usize,
    total:       usize,
    fs:          f64,
    p:           AsrParams,
    read:        impl Fn(usize, usize) -> Vec<Vec<f32>> + Sync,
    progress:    Option<&AtomicU32>,
    prog_range:  (u32, u32),
    cancel:      Option<&AtomicBool>,
    on_progress: Option<&(dyn Fn() + Sync)>,
) -> Option<(Vec<Vec<f32>>, AsrCleanStats)> {
    if n == 0 || total == 0 {
        return Some((vec![Vec::new(); n], AsrCleanStats::default()));
    }
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return None;
    }
    let t = total;
    let win = asr_window_samples(p.window_s, n, fs, t);
    let hop = (win / 2).max(1);
    let blend = (win / 4).max(1);
    let margin = ((CHUNK_MARGIN_S * fs) as usize).max(win);
    let chunk_len = (((CHUNK_S * fs) as usize).max(win * 2) / hop).max(1) * hop;

    let mut out: Vec<Vec<f32>> = vec![vec![0.0; t]; n];
    let ranges: Vec<(usize, usize)> = (0..t).step_by(chunk_len)
        .map(|s| (s, (s + chunk_len).min(t)))
        .collect();

    let cores = rayon::current_num_threads().max(1);
    let done_samples = AtomicUsize::new(0);
    let mut stats = AsrCleanStats::default();
    let (p_lo, p_hi) = (prog_range.0.min(100), prog_range.1.min(100));
    let p_span = p_hi.saturating_sub(p_lo);

    for batch in ranges.chunks(cores) {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return None;
        }
        let segs: Vec<Option<(usize, Vec<Vec<f32>>, AsrCleanStats)>> = batch.par_iter().map(|&(start, end)| {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return None;
            }
            // Start one full window earlier on the global hop grid for seamless crossfade.
            let proc_start = start.saturating_sub(win);
            let rs = proc_start.saturating_sub(margin);
            let re = (end + win + margin).min(t);
            let seg: Vec<Vec<f64>> = read(rs, re).into_iter()
                .map(|row| row.into_iter().map(|v| v as f64).collect())
                .collect();
            let hp = highpass_rows(&seg, fs);
            let det = shape_rows(&hp, fs);

            let ls = proc_start - rs;
            let le = end - rs;
            let proc_e = (le + win).min(re - rs);
            let count_start = start - rs;
            let (corr, w_tot, w_mod) = chunk_correction(
                &hp,
                |s, e| window_recon_mat(&det, s, e, state),
                ls, le, proc_e, count_start, win, hop, blend,
            );

            let emit_off = start - proc_start;
            let keep = end - start;
            let base = start - rs;
            let mut var_in = 0.0;
            let mut var_out = 0.0;
            let cleaned: Vec<Vec<f32>> = (0..n).map(|i| {
                (0..keep).map(|o| {
                    let h = hp[i][base + o];
                    let c = corr[i][emit_off + o];
                    var_in += h * h;
                    let hc = h + c;
                    var_out += hc * hc;
                    (seg[i][base + o] + c) as f32
                }).collect()
            }).collect();

            let done = done_samples.fetch_add(keep, Ordering::Relaxed) + keep;
            if let Some(pr) = progress {
                let pct = p_lo + ((done as u64 * p_span as u64) / t as u64) as u32;
                pr.store(pct.min(p_hi), Ordering::Relaxed);
            }
            if let Some(cb) = on_progress { cb(); }
            Some((start, cleaned, AsrCleanStats {
                windows_total: w_tot,
                windows_modified: w_mod,
                var_in_sum: var_in,
                var_out_sum: var_out,
            }))
        }).collect();

        for item in segs {
            let Some((start, cleaned, st)) = item else { return None; };
            for (i, ci) in cleaned.iter().enumerate() {
                out[i][start..start + ci.len()].copy_from_slice(ci);
            }
            stats.windows_total += st.windows_total;
            stats.windows_modified += st.windows_modified;
            stats.var_in_sum += st.var_in_sum;
            stats.var_out_sum += st.var_out_sum;
        }
    }
    Some((out, stats))
}

/// Memory-lean whole-recording clean (compatibility wrapper over
/// [`clean_streaming_with_stats`]).
pub fn clean_streaming(
    state: &AsrState, n: usize, total: usize, fs: f64, p: AsrParams,
    read: impl Fn(usize, usize) -> Vec<Vec<f32>> + Sync,
    progress: Option<&AtomicU32>,
) -> Vec<Vec<f32>> {
    clean_streaming_with_stats(state, n, total, fs, p, read, progress, (0, 100), None, None)
        .map(|(out, _)| out)
        .unwrap_or_else(|| vec![Vec::new(); n])
}

/// In-memory convenience wrapper over [`clean_streaming`] — reads slices of an
/// already-materialized recording.  Used by tests; production streams from the source.
pub fn clean(state: &AsrState, data: &[Vec<f32>], fs: f64, p: AsrParams) -> Vec<Vec<f32>> {
    let n = data.len();
    let total = data.first().map_or(0, |r| r.len());
    if n == 0 || total == 0 || data.iter().any(|r| r.len() != total) {
        return data.to_vec();
    }
    clean_streaming(state, n, total, fs, p,
        |i0, i1| data.iter().map(|r| r[i0..i1].to_vec()).collect(), None)
}

/// Online (streaming, causal-with-delay) ASR finalizer for a **live** stream.
pub struct AsrLive {
    state:     AsrState,
    fs:        f64,
    n:         usize,
    win:       usize,
    hop:       usize,
    blend:     usize,
    margin:    usize,
    finalized: usize,
    /// Memoized window reconstructions (`None` = clean identity window,
    /// `Some(R − I)` = active correction) keyed by absolute hop-aligned start.
    recon:     std::collections::HashMap<usize, Option<Matrix>>,
}

/// The live windowing geometry `(win, hop, blend, margin)` for a rate/params/channel-count.
fn live_geometry(fs: f64, p: AsrParams, n_ch: usize) -> (usize, usize, usize, usize) {
    let win    = asr_window_samples(p.window_s, n_ch, fs, usize::MAX / 2);
    let hop    = (win / 2).max(1);
    let blend  = (win / 4).max(1);
    let margin = ((CHUNK_MARGIN_S * fs) as usize).max(win);
    (win, hop, blend, margin)
}

/// The live look-ahead delay (samples), `win + margin`, for `n_ch` EEG channels.
pub fn live_delay_for(fs: f64, p: AsrParams, n_ch: usize) -> usize {
    let (win, _, _, margin) = live_geometry(fs, p, n_ch);
    win + margin
}

/// The live look-ahead delay (samples) for nominal channel counts.
pub fn live_delay(fs: f64, p: AsrParams) -> usize {
    live_delay_for(fs, p, 0)
}

/// Scatter a scoped cleaning's `cleaned` rows back over `full` at the source positions `rows`.
pub fn scatter_cleaned(full: &mut [Vec<f32>], rows: &[usize], cleaned: &[Vec<f32>]) {
    for (k, &c) in rows.iter().enumerate() {
        if let (Some(dst), Some(src)) = (full.get_mut(c), cleaned.get(k)) {
            if dst.len() == src.len() { dst.clone_from(src); }
        }
    }
}

impl AsrLive {
    /// Build a finalizer from a completed calibration, beginning to clean at `start`.
    pub fn new(state: AsrState, fs: f64, p: AsrParams, start: usize) -> Self {
        let n = state.mixing_m.rows;
        let (win, hop, blend, margin) = live_geometry(fs, p, n);
        AsrLive { state, fs, n, win, hop, blend, margin, finalized: start,
                  recon: std::collections::HashMap::new() }
    }

    pub fn finalized(&self) -> usize { self.finalized }
    pub fn delay(&self) -> usize { self.win + self.margin }
    pub fn hop(&self) -> usize { self.hop }

    /// Swap in a re-fitted model (a cutoff or metric tweak) without disturbing the cursor.
    pub fn refit(&mut self, state: AsrState) {
        debug_assert_eq!(state.mixing_m.rows, self.n, "re-fit changed the channel count");
        self.state = state;
        self.recon.clear();
    }

    /// Finalize cleaned samples up to `head − (win + margin)`.
    pub fn advance(&mut self, head: usize,
                   read: impl Fn(usize, usize) -> Vec<Vec<f32>>) -> Vec<Vec<f32>> {
        let target = head.saturating_sub(self.win + self.margin);
        if target <= self.finalized { return vec![Vec::new(); self.n]; }

        let ps         = self.finalized.saturating_sub(self.win + self.margin);
        let proc_start = (ps / self.hop) * self.hop;
        let rs         = proc_start.saturating_sub(self.margin);
        let re         = (target + self.win + self.margin).min(head);

        let seg: Vec<Vec<f64>> = read(rs, re).into_iter()
            .map(|row| row.into_iter().map(|v| v as f64).collect())
            .collect();
        if seg.len() != self.n || seg.first().map_or(0, Vec::len) < (re - rs) {
            return vec![Vec::new(); self.n];
        }
        let hp = highpass_rows(&seg, self.fs);
        let det = shape_rows(&hp, self.fs);

        let ls     = proc_start - rs;
        let le     = target - rs;
        let proc_e = (le + self.win).min(re - rs);
        let win = self.win;
        let state = &self.state;
        let cache = &mut self.recon;
        let (corr, _, _) = chunk_correction(&hp, |s, e| {
            if e - s != win { return window_recon_mat(&det, s, e, state); }
            let key = rs + s;
            if let Some(r) = cache.get(&key) { return r.clone(); }
            let r = window_recon_mat(&det, s, e, state);
            cache.insert(key, r.clone());
            r
        }, ls, le, proc_e, ls, self.win, self.hop, self.blend);
        cache.retain(|&k, _| k >= proc_start);

        let emit_off = self.finalized - proc_start;
        let keep     = target - self.finalized;
        let base     = self.finalized - rs;
        let cleaned: Vec<Vec<f32>> = (0..self.n).map(|i| {
            (0..keep).map(|k| (seg[i][base + k] + corr[i][emit_off + k]) as f32).collect()
        }).collect();
        self.finalized = target;
        cleaned
    }
}

/// Compute the ASR correction `(R − I)·hp` for samples `[start, keep_end)` of one
/// chunk.  Short-circuits clean windows (`recon == None` ⇒ `R = I`) with zero
/// `O(n²)` multiply-adds!
///
/// Returns `(corr, windows_total, windows_modified)` where window counts include
/// only windows starting in `[count_start, keep_end)` so look-back crossfade
/// windows are never double-counted across chunks.
#[allow(clippy::too_many_arguments)]
fn chunk_correction(
    hp:          &[Vec<f64>],
    mut recon:   impl FnMut(usize, usize) -> Option<Matrix>,
    start:       usize,
    keep_end:    usize,
    proc_end:    usize,
    count_start: usize,
    win:         usize,
    hop:         usize,
    blend:       usize,
) -> (Vec<Vec<f64>>, usize, usize) {
    let n = hp.len();
    let keep_len = keep_end - start;
    let mut corr = vec![vec![0.0; keep_len]; n];
    let mut written = vec![false; keep_len];
    let mut w_total = 0usize;
    let mut w_mod = 0usize;
    let mut s = start;
    while s < keep_end {
        let e = (s + win).min(proc_end);
        let delta_r = recon(s, e);
        if s >= count_start {
            w_total += 1;
            if delta_r.is_some() { w_mod += 1; }
        }
        match delta_r {
            None => {
                // Clean window (R = I ⇒ cnew = 0): only crossfade out previously
                // written non-zero corrections in the blend prefix, zeroing the rest.
                for off in 0..(e - s) {
                    let tt = s + off;
                    if tt >= keep_end { break; }
                    let local = tt - start;
                    if written[local] {
                        if off < blend {
                            let keep_prev = 0.5 * (1.0 + (std::f64::consts::PI * off as f64 / blend as f64).cos());
                            for row in &mut corr {
                                row[local] *= keep_prev;
                            }
                        } else {
                            for row in &mut corr {
                                row[local] = 0.0;
                            }
                        }
                    }
                    written[local] = true;
                }
            }
            Some(dr) => {
                for off in 0..(e - s) {
                    let tt = s + off;
                    if tt >= keep_end { break; }
                    let local = tt - start;
                    let a = if written[local] && off < blend {
                        0.5 * (1.0 - (std::f64::consts::PI * off as f64 / blend as f64).cos())
                    } else {
                        1.0
                    };
                    for i in 0..n {
                        let dr_row = dr.row(i);
                        let mut cnew = 0.0;
                        for j in 0..n {
                            cnew += dr_row[j] * hp[j][tt];
                        }
                        corr[i][local] = (1.0 - a) * corr[i][local] + a * cnew;
                    }
                    written[local] = true;
                }
            }
        }
        s += hop;
    }
    (corr, w_total, w_mod)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    /// Deterministic multi-channel "clean" data: sinusoids with a slow amplitude
    /// modulation (so windowed statistics genuinely vary) plus a small
    /// incommensurate wobble — like real EEG, fixed and RNG-free.
    fn clean_data(n: usize, t: usize, fs: f64) -> Vec<Vec<f64>> {
        (0..n).map(|c| {
            (0..t).map(|i| {
                let s = i as f64 / fs;
                let amp = 1.0 + 0.4 * (2.0 * PI * 0.3 * s + c as f64).sin();
                let base = (2.0 * PI * (6.0 + c as f64) * s).sin()
                    + 0.5 * (2.0 * PI * (11.0 + 2.0 * c as f64) * s).sin();
                amp * base + 0.2 * (i as f64 * 0.13 + c as f64 * 1.7).sin()
            }).collect()
        }).collect()
    }

    #[allow(clippy::excessive_precision)]
    fn inv_normal_cdf_test(p: f64) -> f64 {
        const A: [f64; 6] = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
                              1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00];
        const B: [f64; 5] = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
                              6.680131188771972e+01, -1.328068155288572e+01];
        const C: [f64; 6] = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
                             -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00];
        const D: [f64; 4] = [7.784695709041462e-03, 3.224671290700398e-01,
                             2.445134137142996e+00, 3.754408661907416e+00];
        let p = p.clamp(1e-9, 1.0 - 1e-9);
        let plow = 0.02425;
        if p < plow {
            let q = (-2.0 * p.ln()).sqrt();
            (((((C[0]*q+C[1])*q+C[2])*q+C[3])*q+C[4])*q+C[5]) / ((((D[0]*q+D[1])*q+D[2])*q+D[3])*q+1.0)
        } else if p <= 1.0 - plow {
            let q = p - 0.5;
            let r = q * q;
            (((((A[0]*r+A[1])*r+A[2])*r+A[3])*r+A[4])*r+A[5])*q / (((((B[0]*r+B[1])*r+B[2])*r+B[3])*r+B[4])*r+1.0)
        } else {
            let q = (-2.0 * (1.0 - p).ln()).sqrt();
            -(((((C[0]*q+C[1])*q+C[2])*q+C[3])*q+C[4])*q+C[5]) / ((((D[0]*q+D[1])*q+D[2])*q+D[3])*q+1.0)
        }
    }

    #[test]
    fn clean_data_passes_through() {
        let (n, t, fs) = (4, 2000, 200.0);
        let x = clean_data(n, t, fs);
        let st = calibrate(&x, fs, 1000.0).unwrap();
        let y = process(&st, &x, fs, AsrParams::default());
        for c in 0..n {
            for i in 0..t {
                assert!((y[c][i] - x[c][i]).abs() < 1e-6, "ch{c}[{i}] {} vs {}", y[c][i], x[c][i]);
            }
        }
    }

    #[test]
    fn preserves_dc_offset() {
        let (n, t, fs) = (4, 2000, 200.0);
        let mut x = clean_data(n, t, fs);
        for (c, row) in x.iter_mut().enumerate() {
            let dc = 50.0 + 10.0 * c as f64;
            for v in row.iter_mut() { *v += dc; }
        }
        let st = calibrate(&x, fs, 1000.0).unwrap();
        let y = process(&st, &x, fs, AsrParams::default());
        for c in 0..n {
            let mean_in: f64 = x[c].iter().sum::<f64>() / t as f64;
            let mean_out: f64 = y[c].iter().sum::<f64>() / t as f64;
            assert!((mean_out - mean_in).abs() < 1e-3, "ch{c} DC drift: {mean_out} vs {mean_in}");
        }
    }

    #[test]
    fn attenuates_injected_burst() {
        let (n, t, fs) = (4, 4000, 200.0);
        let clean = clean_data(n, t, fs);
        let st = calibrate(&clean, fs, 10.0).unwrap();

        let mut x = clean.clone();
        let (bs, be) = (2000, 2100);
        for i in bs..be {
            x[0][i] += 15.0 * ((i - bs) as f64 * 0.7).sin();
        }
        let y = process(&st, &x, fs, AsrParams::default());

        let peak = |v: &[f64], a: usize, b: usize| v[a..b].iter().fold(0.0f64, |m, &x| m.max(x.abs()));
        let burst_in  = peak(&x[0], bs, be);
        let burst_out = peak(&y[0], bs, be);
        assert!(burst_out < 0.6 * burst_in, "burst not attenuated: {burst_out} vs {burst_in}");

        let (cs, ce) = (400, 900);
        let rms = |v: &[f64]| (v[cs..ce].iter().map(|x| x * x).sum::<f64>() / (ce - cs) as f64).sqrt();
        for c in 0..n {
            let (ri, ro) = (rms(&x[c]), rms(&y[c]));
            assert!((ro - ri).abs() < 0.15 * ri + 1e-6, "ch{c} control drift: {ro} vs {ri}");
        }
    }

    #[test]
    fn clean_fit_ignores_artifact_tail() {
        let mut v: Vec<f64> = (0..900).map(|i| {
            10.0 + 2.0 * inv_normal_cdf_test((i as f64 + 0.5) / 900.0)
        }).collect();
        v.extend((0..100).map(|i| 500.0 + i as f64));
        let (mu, sig) = fit_eeg_distribution(v);
        assert!((mu - 10.0).abs() < 0.8, "mu = {mu}");
        assert!((sig - 2.0).abs() < 0.7, "sig = {sig}");
    }

    #[test]
    fn fit_eeg_distribution_survives_50pct_artifact_contamination() {
        // 50% clean N(10, 2) + 50% huge artifact tail: fixed 10-65% quantile OLS
        // collapses to sig > 25, whereas Kothe's truncated generalized Gaussian
        // keeps mu ~ 10 and sig ~ 2.
        let mut v: Vec<f64> = (0..250).map(|i| {
            10.0 + 2.0 * inv_normal_cdf_test((i as f64 + 0.5) / 250.0)
        }).collect();
        v.extend((0..250).map(|i| 40.0 + 0.5 * i as f64));
        let (mu, sig) = fit_eeg_distribution(v);
        assert!((mu - 10.0).abs() < 1.5, "50% art mu drifted: {mu}");
        assert!(sig > 1.0 && sig < 3.5, "50% art sig collapsed/blew up: {sig}");
    }

    #[test]
    fn auto_clean_windows_avoids_artifact_bursts() {
        let (n, fs) = (4, 200.0);
        let t = 6000; // 30 s
        let mut x = clean_data(n, t, fs);
        // Inject massive bursts in the 20%..40% region (6s..12s) where blind20 would land.
        for i in 1200..2400 {
            x[0][i] += 80.0 * ((i - 1200) as f64 * 0.4).sin();
            x[1][i] -= 60.0 * ((i - 1200) as f64 * 0.35).sin();
        }
        let (st, clean_s, surveyed_s) = calibrate_auto_clean(&[x.clone()], fs, 10.0, AsrMetric::Euclidean, None)
            .expect("auto clean calibration");
        assert!((surveyed_s - 30.0).abs() < 0.1);
        assert!(clean_s >= 5.0 && clean_s < 28.0, "clean_s={clean_s} should exclude burst span");
        // Using the auto-calibrated state must strongly attenuate the 6..12s burst.
        let y = process(&st, &x, fs, AsrParams::default());
        let rms_in: f64 = (1400..2200).map(|i| x[0][i] * x[0][i]).sum::<f64>().sqrt();
        let rms_out: f64 = (1400..2200).map(|i| y[0][i] * y[0][i]).sum::<f64>().sqrt();
        assert!(rms_out < 0.5 * rms_in, "auto-calibrated ASR failed to attenuate burst: {rms_out} vs {rms_in}");
    }

    #[test]
    fn clean_f32_matches_process() {
        let (n, fs) = (4, 200.0);
        let t = 4000; // 20 s > CHUNK_S (10 s) ⇒ spans multiple chunks.
        let clean_sig = clean_data(n, t, fs);
        let f32sig: Vec<Vec<f32>> = clean_sig.iter().map(|r| r.iter().map(|&v| v as f32).collect()).collect();
        let st = calibrate(&clean_sig, fs, 1000.0).unwrap();
        let y = clean(&st, &f32sig, fs, AsrParams::default());
        for c in 0..n {
            for i in 0..t {
                assert!((y[c][i] - f32sig[c][i]).abs() < 1e-2, "ch{c}[{i}] {} vs {}", y[c][i], f32sig[c][i]);
            }
        }

        let mut x = f32sig.clone();
        let (bs, be) = (1960, 2040); // straddling 10 s chunk seam at 2000
        for i in bs..be { x[0][i] += 15.0 * ((i - bs) as f32 * 0.7).sin(); }
        let st2 = calibrate(&clean_sig, fs, 10.0).unwrap();
        let cleaned = clean(&st2, &x, fs, AsrParams::default());
        let peak = |v: &[f32], a: usize, b: usize| v[a..b].iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        assert!(peak(&cleaned[0], bs, be) < 0.6 * peak(&x[0], bs, be), "burst not attenuated");
    }

    #[test]
    fn rejects_degenerate_input() {
        let fs = 100.0;
        assert!(calibrate(&[vec![1.0; 50]], fs, 20.0).is_none());
        assert!(calibrate(&[vec![1.0], vec![2.0]], fs, 20.0).is_none());
        assert!(calibrate(&[vec![1.0, 2.0], vec![3.0]], fs, 20.0).is_none());
    }

    /// Hop-aligned chunk boundaries make streamed `clean` match monolithic `process`
    /// tightly even for a burst straddling the 10 s chunk seam.
    #[test]
    fn streaming_matches_monolithic_across_chunk_seam() {
        let (n, fs) = (4, 200.0);
        let t = 4000; // 20 s @ 200 Hz ⇒ internal chunk seam at sample 2000 (10 s).
        let clean_sig = clean_data(n, t, fs);
        let st = calibrate(&clean_sig, fs, 10.0).unwrap();

        let mut x = clean_sig.clone();
        for i in 1960..2040 { x[0][i] += 12.0 * ((i - 1960) as f64 * 0.6).sin(); }

        let mono = process(&st, &x, fs, AsrParams::default());
        let f32sig: Vec<Vec<f32>> = x.iter().map(|r| r.iter().map(|&v| v as f32).collect()).collect();
        let streamed = clean(&st, &f32sig, fs, AsrParams::default());

        let mut clean_diff = 0.0f64;
        let mut seam_diff  = 0.0f64;
        for c in 0..n {
            for i in 0..t {
                let d = (streamed[c][i] as f64 - mono[c][i]).abs();
                if (1700..2300).contains(&i) { seam_diff = seam_diff.max(d); }
                else                         { clean_diff = clean_diff.max(d); }
            }
        }
        assert!(clean_diff < 5e-2, "clean-region seam glitch: {clean_diff}");
        assert!(seam_diff  < 0.25, "hop-aligned seam/burst divergence too high: {seam_diff}");
    }

    #[test]
    fn rank_deficient_duplicate_channel_asr_stays_bounded() {
        let (n_base, t, fs) = (4, 4000, 200.0);
        let mut x = clean_data(n_base, t, fs);
        // Append an exact duplicate of channel 0 -> strictly rank-deficient!
        x.push(x[0].clone());
        let clean = x.clone();
        for i in 2000..2100 {
            x[0][i] += 20.0 * ((i - 2000) as f64 * 0.5).sin();
            x[4][i] = x[0][i];
        }
        for metric in [AsrMetric::Euclidean, AsrMetric::Riemannian] {
            let st = calibrate_with_metric(&clean, fs, 8.0, metric).expect("calibrate dup");
            let y = process(&st, &x, fs, AsrParams::default());
            let max_abs = y.iter().flat_map(|r| r.iter()).fold(0.0f64, |m, &v| {
                assert!(v.is_finite(), "{metric:?} produced non-finite sample");
                m.max(v.abs())
            });
            assert!(max_abs < 50.0, "{metric:?} blew up on duplicate channel: max={max_abs}");
        }
    }

    #[test]
    fn streaming_cancellation_stops_cleanly() {
        let (n, t, fs) = (4, 4000, 200.0);
        let clean_sig = clean_data(n, t, fs);
        let st = calibrate(&clean_sig, fs, 10.0).unwrap();
        let f32sig: Vec<Vec<f32>> = clean_sig.iter().map(|r| r.iter().map(|&v| v as f32).collect()).collect();
        let cancel = AtomicBool::new(true);
        let res = clean_streaming_with_stats(
            &st, n, t, fs, AsrParams::default(),
            |i0, i1| f32sig.iter().map(|r| r[i0..i1].to_vec()).collect(),
            None, (0, 100), Some(&cancel), None,
        );
        assert!(res.is_none(), "pre-cancelled streaming pass must return None");
    }

    #[test]
    fn live_finalizer_matches_batch() {
        let (n, fs) = (4, 200.0);
        let t = 6000;
        let clean_sig = clean_data(n, t, fs);
        let st = calibrate(&clean_sig, fs, 10.0).unwrap();

        let mut x = clean_sig.clone();
        for i in 3000..3080 { x[0][i] += 12.0 * ((i - 3000) as f64 * 0.6).sin(); }

        let batch = process(&st, &x, fs, AsrParams::default());

        let live_st = calibrate(&clean_sig, fs, 10.0).unwrap();
        let mut live = AsrLive::new(live_st, fs, AsrParams::default(), 0);
        let read = |i0: usize, i1: usize| -> Vec<Vec<f32>> {
            x.iter().map(|r| r[i0..i1].iter().map(|&v| v as f32).collect()).collect()
        };
        let mut out: Vec<Vec<f32>> = vec![Vec::new(); n];
        let mut head = 0usize;
        while head < t {
            head = (head + 137).min(t);
            let rows = live.advance(head, &read);
            for i in 0..n { out[i].extend_from_slice(&rows[i]); }
        }
        let m = live.finalized();
        assert!(m >= t - (live.delay() + 200), "finalized too little: {m}/{t}");

        let mut clean_diff = 0.0f64;
        let mut burst_diff = 0.0f64;
        for c in 0..n {
            for i in 0..m {
                let d = (out[c][i] as f64 - batch[c][i]).abs();
                if (2800..3300).contains(&i) { burst_diff = burst_diff.max(d); }
                else                         { clean_diff = clean_diff.max(d); }
            }
        }
        assert!(clean_diff < 5e-2, "live vs batch clean-region drift: {clean_diff}");
        assert!(burst_diff < 1.2,  "live vs batch burst divergence: {burst_diff}");
    }

    #[test]
    fn live_scoped_cleaning_ignores_non_eeg_rows() {
        let (n_eeg, fs) = (4, 200.0);
        let t = 6000;
        let mut eeg = clean_data(n_eeg, t, fs);
        for i in 3000..3080 { eeg[0][i] += 12.0 * ((i - 3000) as f64 * 0.6).sin(); }

        let st    = calibrate(&clean_data(n_eeg, t, fs), fs, 10.0).unwrap();
        let batch = process(&st, &eeg, fs, AsrParams::default());

        let sel = [0usize, 1, 3, 4];
        let ecg: Vec<f32> = (0..t).map(|i| {
            let phase = i % 200;
            let qrs   = if phase < 3 { 800.0 * (1.0 - phase as f64 / 3.0) } else { 0.0 };
            (qrs + 20.0 * (i as f64 * 0.02).sin()) as f32
        }).collect();
        let mut src: Vec<Vec<f32>> = vec![vec![0.0; t]; 5];
        for (k, &c) in sel.iter().enumerate() {
            src[c] = eeg[k].iter().map(|&v| v as f32).collect();
        }
        src[2] = ecg.clone();

        let live_st  = calibrate(&clean_data(n_eeg, t, fs), fs, 10.0).unwrap();
        let mut live = AsrLive::new(live_st, fs, AsrParams::default(), 0);
        let read = |i0: usize, i1: usize| -> Vec<Vec<f32>> {
            sel.iter().map(|&c| src[c][i0..i1].to_vec()).collect()
        };
        let mut out: Vec<Vec<f32>> = vec![Vec::new(); 5];
        let mut head = 0usize;
        while head < t {
            let prev = live.finalized();
            head = (head + 137).min(t);
            let cleaned = live.advance(head, read);
            let m = cleaned[0].len();
            if m == 0 { continue; }
            let mut full: Vec<Vec<f32>> =
                (0..5).map(|c| src[c][prev..prev + m].to_vec()).collect();
            scatter_cleaned(&mut full, &sel, &cleaned);
            for c in 0..5 { out[c].extend_from_slice(&full[c]); }
        }
        let m = live.finalized();
        assert!(m >= t - (live.delay() + 200), "finalized too little: {m}/{t}");
        assert_eq!(out[2].as_slice(), &ecg[..m], "non-EEG row was modified by ASR");

        let (mut clean_diff, mut burst_diff) = (0.0f64, 0.0f64);
        for (k, &c) in sel.iter().enumerate() {
            for i in 0..m {
                let d = (out[c][i] as f64 - batch[k][i]).abs();
                if (2800..3300).contains(&i) { burst_diff = burst_diff.max(d); }
                else                         { clean_diff = clean_diff.max(d); }
            }
        }
        assert!(clean_diff < 5e-2, "scoped live vs offline EEG-only drift: {clean_diff}");
        assert!(burst_diff < 1.2,  "scoped live vs offline EEG-only burst divergence: {burst_diff}");

        let mixed: Vec<Vec<f64>> = src.iter()
            .map(|r| r.iter().map(|&v| v as f64).collect()).collect();
        let unscoped_st = calibrate(&mixed, fs, 10.0).unwrap();
        let unscoped    = process(&unscoped_st, &mixed, fs, AsrParams::default());
        let worst = sel.iter().enumerate()
            .flat_map(|(k, &c)| (0..m).map(move |i| (k, c, i)))
            .fold(0.0f64, |acc, (k, c, i)| acc.max((unscoped[c][i] - batch[k][i]).abs()));
        assert!(worst > 1.0, "unscoped cleaning barely differs ({worst})");
    }

    #[test]
    fn live_finalizer_hop_batched_matches_batch() {
        let (n, fs) = (4, 200.0);
        let t = 6000;
        let clean_sig = clean_data(n, t, fs);
        let st = calibrate(&clean_sig, fs, 10.0).unwrap();

        let mut x = clean_sig.clone();
        for i in 3000..3080 { x[0][i] += 12.0 * ((i - 3000) as f64 * 0.6).sin(); }
        let batch = process(&st, &x, fs, AsrParams::default());

        let live_st = calibrate(&clean_sig, fs, 10.0).unwrap();
        let mut live = AsrLive::new(live_st, fs, AsrParams::default(), 0);
        let read = |i0: usize, i1: usize| -> Vec<Vec<f32>> {
            x.iter().map(|r| r[i0..i1].iter().map(|&v| v as f32).collect()).collect()
        };
        let (delay, hop) = (live.delay(), live.hop());
        let mut out: Vec<Vec<f32>> = vec![Vec::new(); n];
        let mut head = 0usize;
        while head < t {
            head = (head + 11).min(t);
            if head - live.finalized() < delay + hop { continue; }
            let rows = live.advance(head, &read);
            for i in 0..n { out[i].extend_from_slice(&rows[i]); }
        }
        let rows = live.advance(t, &read);
        for i in 0..n { out[i].extend_from_slice(&rows[i]); }

        let m = live.finalized();
        assert!(m >= t - (delay + hop + 200), "finalized too little: {m}/{t}");

        let mut clean_diff = 0.0f64;
        let mut burst_diff = 0.0f64;
        for c in 0..n {
            for i in 0..m {
                let d = (out[c][i] as f64 - batch[c][i]).abs();
                if (2800..3300).contains(&i) { burst_diff = burst_diff.max(d); }
                else                         { clean_diff = clean_diff.max(d); }
            }
        }
        assert!(clean_diff < 5e-2, "hop-batched clean-region drift: {clean_diff}");
        assert!(burst_diff < 1.2,  "hop-batched burst divergence: {burst_diff}");
    }

    #[test]
    fn riemannian_rasr_attenuates_burst_and_passes_clean_data() {
        let (n, fs) = (4, 200.0);
        let t = 4000;
        let clean = clean_data(n, t, fs);
        let state = calibrate_with_metric(&clean, fs, 8.0, AsrMetric::Riemannian).unwrap();

        let out_clean = process(&state, &clean, fs, AsrParams::default());
        let mut max_clean_err = 0.0f64;
        for c in 0..n {
            for i in 200..t - 200 {
                max_clean_err = max_clean_err.max((out_clean[c][i] - clean[c][i]).abs());
            }
        }
        assert!(max_clean_err < 1e-6, "rASR altered clean data by {max_clean_err}");

        let mut x = clean.clone();
        for i in 2000..2100 { x[0][i] += 25.0 * ((i - 2000) as f64 * 0.5).sin(); }
        let out_burst = process(&state, &x, fs, AsrParams::default());
        let raw_peak: f64 = (2000..2100).map(|i| (x[0][i] - clean[0][i]).abs()).fold(0.0, f64::max);
        let res_peak: f64 = (2000..2100).map(|i| (out_burst[0][i] - clean[0][i]).abs()).fold(0.0, f64::max);
        assert!(
            res_peak < raw_peak * 0.35,
            "rASR did not attenuate burst enough: raw={raw_peak:.2}, residual={res_peak:.2}"
        );
    }
}
