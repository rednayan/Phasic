//! Zero-calibration cross-subject / cross-session EEG domain alignment:
//!
//! - **Euclidean Alignment (EA)** (He & Wu, *IEEE TBME* 2020): whitens each
//!   trial `X` by the inverse square root of the arithmetic mean covariance
//!   `R̄ = (1/N) Σ Cᵢ`, mapping `X̃ = R̄^(−1/2) X` so the mean trial covariance
//!   equals the identity `I_C`.  Works both offline and causally online
//!   (expanding mean or exponential moving average) with **zero class labels**.
//! - **Riemannian Procrustes Analysis (RPA)** (Rodrigues et al., *IEEE TBME*
//!   2019): unsupervised SPD-manifold **recentering** (`C ↦ M^(−1/2) C M^(−1/2)`)
//!   and **dispersion scaling** (`C ↦ C^(1/d)`), plus optional supervised
//!   orthogonal Procrustes rotation aligning source and target class means.

use crate::linalg::{
    cov_lwf, jacobi_eigen, karcher_mean, mat_inv_sqrt_sym, mat_log_sym, mat_pow_sym,
    riemann_distance, Matrix,
};

/// Euclidean Alignment (EA) — offline batch or causal online trial aligner
/// (He & Wu, *IEEE TBME* 2020).
///
/// Tracks the running arithmetic mean covariance `R̄` across trials and applies
/// `X̃ = R̄^(−1/2) X`.  In causal online mode (`ema_alpha = None` for expanding
/// mean, or `Some(alpha)` for exponential forgetting), zero labels are needed.
#[derive(Clone, Debug)]
pub struct EuclideanAligner {
    n_ch:      usize,
    ema_alpha: Option<f64>,
    count:     usize,
    mean_cov:  Matrix,
    whitener:  Matrix,
}

impl EuclideanAligner {
    /// Create a fresh causal online aligner for `n_ch` channels.
    ///
    /// - `ema_alpha = None`: exact expanding arithmetic mean
    ///   `R̄_t = ((t−1)/t) R̄_{t−1} + (1/t) C_t`.
    /// - `ema_alpha = Some(α)` with `α ∈ (0, 1]`: exponential moving average
    ///   `R̄_t = (1−α) R̄_{t−1} + α C_t` (tracks non-stationary session drift).
    pub fn new(n_ch: usize, ema_alpha: Option<f64>) -> Self {
        let ema = ema_alpha.map(|a| a.clamp(1e-4, 1.0));
        Self {
            n_ch,
            ema_alpha: ema,
            count:     0,
            mean_cov:  Matrix::identity(n_ch),
            whitener:  Matrix::identity(n_ch),
        }
    }

    /// Fit an offline batch aligner from a slice of multichannel trials (`trials[i][c][t]`).
    ///
    /// Uses Ledoit–Wolf covariance per trial (`cov_lwf`) when `shrinkage = true`
    /// (recommended for short BCI windows), or unbiased sample covariance when
    /// `shrinkage = false`.
    pub fn fit(trials: &[Vec<Vec<f64>>], shrinkage: bool) -> Option<Self> {
        let first = trials.first()?;
        let c = first.len();
        if c == 0 {
            return None;
        }
        let mut sum = Matrix::zeros(c, c);
        let mut n_ok = 0usize;
        for tr in trials {
            let cov = if shrinkage {
                cov_lwf(tr)
            } else {
                crate::linalg::sample_cov(tr)
            };
            if let Some(m) = cov {
                if m.rows == c {
                    for (dst, &src) in sum.data.iter_mut().zip(&m.data) {
                        *dst += src;
                    }
                    n_ok += 1;
                }
            }
        }
        if n_ok == 0 {
            return None;
        }
        let mut mean_cov = sum.scale(1.0 / n_ok as f64);
        mean_cov.symmetrize();
        let whitener = mat_inv_sqrt_sym(&mean_cov, 1e-12)?;
        Some(Self {
            n_ch: c,
            ema_alpha: None,
            count: n_ok,
            mean_cov,
            whitener,
        })
    }

    /// Number of trials observed so far.
    pub fn count(&self) -> usize { self.count }

    /// Current running mean covariance `R̄`.
    pub fn mean_cov(&self) -> &Matrix { &self.mean_cov }

    /// Current whitening operator `R̄^(−1/2)`.
    pub fn whitener(&self) -> &Matrix { &self.whitener }

    /// Update the running covariance with `trial` (`C × T`, strictly causal:
    /// uses `trial` and past trials only) and return the aligned trial
    /// `X̃ = R̄_t^(−1/2) X`.
    pub fn update_and_align(&mut self, trial: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
        if trial.len() != self.n_ch {
            return None;
        }
        let cov = cov_lwf(trial)?;
        self.update_cov(&cov)?;
        self.align_trial(trial)
    }

    /// Update the running mean covariance with a precomputed trial covariance `cov`.
    pub fn update_cov(&mut self, cov: &Matrix) -> Option<()> {
        if cov.rows != self.n_ch || cov.cols != self.n_ch {
            return None;
        }
        self.count += 1;
        if self.count == 1 {
            self.mean_cov = cov.clone();
        } else {
            let alpha = self.ema_alpha.unwrap_or(1.0 / self.count as f64);
            let keep = 1.0 - alpha;
            for (dst, &src) in self.mean_cov.data.iter_mut().zip(&cov.data) {
                *dst = keep * *dst + alpha * src;
            }
        }
        self.mean_cov.symmetrize();
        self.whitener = mat_inv_sqrt_sym(&self.mean_cov, 1e-12)?;
        Some(())
    }

    /// Apply the current alignment transform `X̃ = R̄^(−1/2) X` without updating state.
    pub fn align_trial(&self, trial: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
        let c = self.n_ch;
        if trial.len() != c {
            return None;
        }
        let t = trial.first().map_or(0, Vec::len);
        if trial.iter().any(|ch| ch.len() != t) {
            return None;
        }
        let mut out = vec![vec![0.0f64; t]; c];
        for i in 0..c {
            let row_off = i * c;
            for k in 0..c {
                let w = self.whitener.data[row_off + k];
                if w == 0.0 { continue; }
                let src = &trial[k];
                let dst = &mut out[i];
                for s in 0..t {
                    dst[s] += w * src[s];
                }
            }
        }
        Some(out)
    }

    /// Apply the exact congruence transform `C̃ = R̄^(−1/2) C R̄^(−1/2)` to a
    /// precomputed trial covariance matrix `cov`.
    pub fn align_cov(&self, cov: &Matrix) -> Option<Matrix> {
        if cov.rows != self.n_ch || cov.cols != self.n_ch {
            return None;
        }
        let mut out = self.whitener.matmul(cov).matmul(&self.whitener);
        out.symmetrize();
        Some(out)
    }
}

/// Riemannian Procrustes Analysis (RPA) on `SPD(C)` (Rodrigues et al., *IEEE TBME* 2019).
///
/// Applies three geometric steps to SPD covariance matrices:
/// 1. **Recentering** (unsupervised): `C ↦ M^(−1/2) C M^(−1/2)` so the Karcher mean is `I_C`.
/// 2. **Dispersion scaling** (unsupervised, optional): `C̃ ↦ C̃^(1/d)` where
///    `d = √((1/N) Σ δ_R(I_C, C̃ᵢ)²)` so the Riemannian dispersion equals `1.0`.
/// 3. **Orthogonal rotation** (optional, supervised): `Ĉ ↦ U Ĉ Uᵀ` with `U ∈ O(C)`.
#[derive(Clone, Debug)]
pub struct RiemannProcrustes {
    /// Dataset Karcher mean `M`.
    pub mean:       Matrix,
    /// Recentering operator `M^(−1/2)`.
    pub recenter:   Matrix,
    /// Riemannian dispersion `d` (equals `1.0` if scaling is disabled).
    pub dispersion: f64,
    /// Optional orthogonal rotation `U ∈ O(C)`.
    pub rotation:   Option<Matrix>,
}

impl RiemannProcrustes {
    /// Fit unsupervised recentering (and optional dispersion scaling) on a set
    /// of SPD covariance matrices.
    pub fn fit(covs: &[Matrix], scale_dispersion: bool) -> Option<Self> {
        let mean = karcher_mean(covs, None, 1e-10, 60)?;
        let recenter = mat_inv_sqrt_sym(&mean, 1e-15)?;
        let dispersion = if scale_dispersion && covs.len() >= 2 {
            let id = Matrix::identity(mean.rows);
            let mut sum_d2 = 0.0;
            let mut cnt = 0usize;
            for c in covs {
                let mut rc = recenter.matmul(c).matmul(&recenter);
                rc.symmetrize();
                if let Some(d) = riemann_distance(&id, &rc) {
                    sum_d2 += d * d;
                    cnt += 1;
                }
            }
            if cnt > 0 && sum_d2 > 1e-24 {
                (sum_d2 / cnt as f64).sqrt()
            } else {
                1.0
            }
        } else {
            1.0
        };
        Some(Self { mean, recenter, dispersion, rotation: None })
    }

    /// Transform a single SPD covariance matrix through recentering → scaling → rotation.
    pub fn transform(&self, cov: &Matrix) -> Option<Matrix> {
        if cov.rows != self.mean.rows || cov.cols != self.mean.cols {
            return None;
        }
        let mut out = self.recenter.matmul(cov).matmul(&self.recenter);
        out.symmetrize();
        if (self.dispersion - 1.0).abs() > 1e-12 {
            out = mat_pow_sym(&out, 1.0 / self.dispersion)?;
        }
        if let Some(u) = &self.rotation {
            out = u.matmul(&out).matmul(&u.transpose());
            out.symmetrize();
        }
        Some(out)
    }

    /// Fit an optional supervised orthogonal rotation `U ∈ O(C)` aligning
    /// already-recentered/scaled target class means `target_means` onto
    /// `source_means` in the tangent space at `I_C` (Rodrigues et al. 2019).
    ///
    /// Solves the orthogonal Procrustes problem `min_{U ∈ O(C)} Σ_k ‖U log(T_k) Uᵀ − log(S_k)‖_F²`
    /// via the closed-form SVD of `Σ_k log(S_k) log(T_k)ᵀ`.
    pub fn fit_rotation(
        &mut self,
        source_means: &[Matrix],
        target_means: &[Matrix],
    ) -> Option<()> {
        let k = source_means.len();
        if k == 0 || k != target_means.len() {
            return None;
        }
        let c = self.mean.rows;
        // Cross-correlation M = Σ_k log(S_k) · log(T_k)ᵀ.
        let mut m = Matrix::zeros(c, c);
        for (s, t) in source_means.iter().zip(target_means) {
            let ls = mat_log_sym(s)?;
            let lt = mat_log_sym(t)?;
            let prod = ls.matmul(&lt.transpose());
            for (dst, &src) in m.data.iter_mut().zip(&prod.data) {
                *dst += src;
            }
        }
        // Polar factor U = M (Mᵀ M)^(−1/2) ∈ O(C) via symmetric eigen of Mᵀ M.
        let mut mtm = m.transpose().matmul(&m);
        mtm.symmetrize();
        let (evals, v) = jacobi_eigen(&mtm);
        let mut inv_s = Matrix::zeros(c, c);
        for (i, &lam) in evals.iter().enumerate() {
            if lam > 1e-15 {
                inv_s.set(i, i, 1.0 / lam.sqrt());
            }
        }
        let mtm_isq = v.matmul(&inv_s).matmul(&v.transpose());
        let u = m.matmul(&mtm_isq);
        self.rotation = Some(u);
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    fn make_mixed_trials(n_trials: usize, c: usize, t: usize, mix: &Matrix) -> Vec<Vec<Vec<f64>>> {
        (0..n_trials).map(|tr| {
            // Raw independent oscillators with slight trial-to-trial variance modulation.
            let mut raw = vec![vec![0.0; t]; c];
            for ch in 0..c {
                let amp = (1.0 + 0.3 * ((tr + ch) % 3) as f64) * (1.0 + 0.5 * ch as f64);
                let freq = 7.0 + 2.3 * ch as f64 + 0.17 * tr as f64;
                let phase = 0.6 * tr as f64 + 1.1 * ch as f64;
                for s in 0..t {
                    raw[ch][s] = amp * (2.0 * PI * freq * (s as f64 / 128.0) + phase).sin();
                }
            }
            // Spatially mix by `mix` (C × C).
            let mut out = vec![vec![0.0; t]; c];
            for i in 0..c {
                for k in 0..c {
                    let w = mix.get(i, k);
                    for s in 0..t {
                        out[i][s] += w * raw[k][s];
                    }
                }
            }
            out
        }).collect()
    }

    #[test]
    fn euclidean_alignment_maps_mean_covariance_to_identity() {
        let c = 4;
        let mix = Matrix::from_rows(&[
            vec![2.0, 0.7, -0.3, 0.2],
            vec![0.5, 1.4,  0.6, -0.1],
            vec![-0.2, 0.3, 3.1, 0.8],
            vec![0.4, -0.5, 0.2, 0.9],
        ]);
        let trials = make_mixed_trials(20, c, 256, &mix);
        let ea = EuclideanAligner::fit(&trials, false).unwrap();

        let aligned: Vec<Vec<Vec<f64>>> = trials.iter()
            .map(|tr| ea.align_trial(tr).unwrap())
            .collect();
        let mut mean_after = Matrix::zeros(c, c);
        for tr in &aligned {
            let cov = crate::linalg::sample_cov(tr).unwrap();
            for (d, &s) in mean_after.data.iter_mut().zip(&cov.data) { *d += s / aligned.len() as f64; }
        }
        let id = Matrix::identity(c);
        for i in 0..c {
            for j in 0..c {
                assert!(
                    (mean_after.get(i, j) - id.get(i, j)).abs() < 1e-10,
                    "EA mean cov[{i},{j}] = {}, expected {}",
                    mean_after.get(i, j), id.get(i, j)
                );
            }
        }
    }

    #[test]
    fn causal_online_ea_converges_to_batch_mean() {
        let c = 4;
        let mix = Matrix::from_rows(&[
            vec![1.5, 0.4, 0.1, 0.0],
            vec![0.3, 2.2, -0.2, 0.5],
            vec![-0.1, 0.2, 0.8, 0.3],
            vec![0.2, -0.3, 0.4, 1.7],
        ]);
        let trials = make_mixed_trials(15, c, 128, &mix);
        let batch = EuclideanAligner::fit(&trials, true).unwrap();

        let mut online = EuclideanAligner::new(c, None);
        for tr in &trials {
            let out = online.update_and_align(tr).unwrap();
            assert_eq!(out.len(), c);
        }
        assert_eq!(online.count(), trials.len());
        let diff = online.mean_cov().data.iter().zip(&batch.mean_cov().data)
            .map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(diff < 1e-12, "expanding online EA must match batch mean exactly (diff={diff})");
    }

    #[test]
    fn rpa_recenters_karcher_mean_to_identity_and_normalizes_dispersion() {
        let c = 4;
        let mix = Matrix::from_rows(&[
            vec![3.0, 0.8, -0.4, 0.2],
            vec![0.4, 0.7,  0.5, 0.1],
            vec![0.1, -0.3, 2.5, 0.6],
            vec![-0.2, 0.4, 0.3, 1.3],
        ]);
        let trials = make_mixed_trials(16, c, 256, &mix);
        let covs: Vec<Matrix> = trials.iter().map(|tr| cov_lwf(tr).unwrap()).collect();

        let rpa = RiemannProcrustes::fit(&covs, true).unwrap();
        let transformed: Vec<Matrix> = covs.iter().map(|m| rpa.transform(m).unwrap()).collect();

        // Karcher mean after RPA must equal I_C.
        let m_after = karcher_mean(&transformed, None, 1e-11, 80).unwrap();
        let id = Matrix::identity(c);
        let err_mean = m_after.data.iter().zip(&id.data)
            .map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(err_mean < 1e-8, "RPA recentered Karcher mean must be I_C (err={err_mean})");

        // Dispersion after RPA must equal 1.0.
        let disp_after = (transformed.iter()
            .map(|m| riemann_distance(&id, m).unwrap().powi(2))
            .sum::<f64>() / transformed.len() as f64).sqrt();
        assert!((disp_after - 1.0).abs() < 1e-8, "RPA dispersion must be 1.0, got {disp_after}");
    }
}
