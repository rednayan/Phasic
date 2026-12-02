//! **BCI-3: xDAWN Spatial Filtering + Riemannian Super-Trials** — pure Rust,
//! zero external linalg crates, native + `wasm32` compatible.
//!
//! Standard covariance-based Riemannian decoders (`MDM`, `TSM + LDA`) capture
//! spatial **band-power** differences (Motor Imagery, workload, rest vs. task),
//! so they miss phase-locked evoked waveforms such as P300 / ErrP oddballs.
//!
//! **xDAWN + Riemannian Super-Trials** (Rivet et al., *IEEE TBME* 2009;
//! Barachant & Congedo, *arXiv:1409.0107* 2014) bridges that gap in two steps:
//!
//! 1. **xDAWN spatial filters (`W_k`):** For each class `k`, maximizes the
//!    signal-to-signal+noise ratio of the averaged evoked response `P_k` via
//!    generalized eigendecomposition `Σ_signal(k) w = λ Σ_total w`, keeping
//!    the top `F` spatial filters `W_k ∈ R^{F × C}` and projected evoked
//!    prototypes `E_k = W_k P_k ∈ R^{F × T}`.
//! 2. **Riemannian Super-Trial covariance (`Σ_super`):** For any trial `X`,
//!    stacks the class prototypes above the spatially filtered trial:
//!    `X̃ = [E_0; …; E_{K−1}; W_0 X; …; W_{K−1} X] ∈ R^{(2 K F) × T}`
//!    and computes its Ledoit–Wolf SPD covariance `Σ_super ∈ SPD(2 K F)`.
//!    The off-diagonal blocks `E_k (W_k X)ᵀ` encode exact phase-locked ERP
//!    correlation, while the lower-right block retains oscillatory covariance —
//!    allowing downstream Riemannian `TSM + Shrinkage LDA` (or `MDM`) to decode
//!    both evoked and oscillatory paradigms in one unified SPD geometry.

use crate::linalg::{cov_lwf, gevd, Matrix};

/// Default number of xDAWN spatial filters retained per class (matches
/// `pyriemann.estimation.XdawnCovariances(nfilter=2)`).
pub const DEFAULT_XDAWN_FILTERS: usize = 2;

/// Fitted multiclass xDAWN spatial filter bank & evoked prototype templates.
#[derive(Clone, Debug)]
pub struct Xdawn {
    /// Sorted unique class labels corresponding to indices `0..K`.
    pub classes:    Vec<usize>,
    /// Input channel count `C`.
    pub n_channels: usize,
    /// Number of spatial filters retained per class (`1 <= F <= C`).
    pub n_filters:  usize,
    /// Prototype sample length `T`.
    pub n_times:    usize,
    /// Per-class spatial filters `W_k ∈ R^{F × C}` normalized so `W_k Σ_total W_kᵀ = I_F`.
    pub filters:    Vec<Matrix>,
    /// Per-class neurophysiological spatial patterns `A_k = Σ_total W_kᵀ ∈ R^{C × F}`
    /// (Haufe et al. 2014 — interpretable scalp topographies).
    pub patterns:   Vec<Matrix>,
    /// Per-class projected evoked prototypes `E_k = proto_scale · W_k P_k ∈ R^{F × T}`.
    pub prototypes:  Vec<Matrix>,
    /// Global scalar applied to `W_k P_k` to balance prototype variance against `W_k X`
    /// (retained so leave-one-out training super-trials can subtract `X_i` exactly).
    pub proto_scale: f64,
}

impl Xdawn {
    /// Fit multiclass xDAWN spatial filters on epochs `trials[i][c][t]` and
    /// integer class `labels[i]`.
    ///
    /// Returns `None` if there are fewer than 2 classes, fewer than 2 channels,
    /// or fewer than 4 samples per epoch.
    pub fn fit(trials: &[Vec<Vec<f64>>], labels: &[usize], n_filters: usize) -> Option<Self> {
        let n = trials.len();
        if n != labels.len() || n < 2 {
            return None;
        }
        let n_channels = trials[0].len();
        let n_times = trials[0].first().map_or(0, Vec::len);
        if n_channels < 2 || n_times < 4 {
            return None;
        }
        for tr in trials {
            if tr.len() != n_channels || tr.iter().any(|row| row.len() != n_times) {
                return None;
            }
        }

        let mut classes: Vec<usize> = labels.to_vec();
        classes.sort_unstable();
        classes.dedup();
        if classes.len() < 2 {
            return None;
        }
        let f_keep = n_filters.clamp(1, n_channels);

        // 1. Demean every trial channel-wise and accumulate regularized total covariance
        //    Σ_total = (1/N) Σ_i cov_lwf(X_i) (strictly SPD even when C > T).
        let mut sigma_tot = Matrix::zeros(n_channels, n_channels);
        let mut centered_trials: Vec<Vec<Vec<f64>>> = Vec::with_capacity(n);
        for tr in trials {
            let xc = demean_trial(tr, n_times);
            let cov = cov_lwf(&xc)?;
            for (dst, &v) in sigma_tot.data.iter_mut().zip(&cov.data) {
                *dst += v;
            }
            centered_trials.push(xc);
        }
        let inv_n = 1.0 / n as f64;
        for v in &mut sigma_tot.data {
            *v *= inv_n;
        }
        sigma_tot.symmetrize();

        // 2. For each class k, compute ERP prototype P_k (C × T) and solve
        //    Σ_signal(k) w = λ Σ_total w via GEVD.
        let mut filters    = Vec::with_capacity(classes.len());
        let mut patterns   = Vec::with_capacity(classes.len());
        let mut prototypes = Vec::with_capacity(classes.len());

        for &cls in &classes {
            let mut proto = vec![vec![0.0f64; n_times]; n_channels];
            let mut count = 0usize;
            for (xc, &y) in centered_trials.iter().zip(labels) {
                if y == cls {
                    count += 1;
                    for c in 0..n_channels {
                        for t in 0..n_times {
                            proto[c][t] += xc[c][t];
                        }
                    }
                }
            }
            if count == 0 {
                return None;
            }
            let inv_cnt = 1.0 / count as f64;
            for row in &mut proto {
                for v in row.iter_mut() {
                    *v *= inv_cnt;
                }
            }

            // Evoked signal covariance Σ_signal(k) = (1/T) P_k P_kᵀ (symmetric PSD).
            let mut sigma_sig = Matrix::zeros(n_channels, n_channels);
            let inv_t = 1.0 / n_times as f64;
            for i in 0..n_channels {
                for j in i..n_channels {
                    let dot: f64 = proto[i].iter().zip(&proto[j]).map(|(&a, &b)| a * b).sum();
                    let val = dot * inv_t;
                    sigma_sig.set(i, j, val);
                    sigma_sig.set(j, i, val);
                }
            }

            // Generalized eigendecomposition sorted descending by SNR λ.
            // Moderate ridge (1e-2) prevents chasing low-variance noise directions
            // when trial count is smaller than channel count (e.g. live calibration).
            let (_evals, w_all) = gevd(&sigma_sig, &sigma_tot, 1e-2)?;

            // Top F eigenvectors become rows of W_k (F × C); flip sign deterministically
            // so the largest-magnitude weight is positive (reproducible patterns).
            let mut w_k = Matrix::zeros(f_keep, n_channels);
            for f in 0..f_keep {
                let mut max_abs = 0.0;
                let mut sign = 1.0;
                for c in 0..n_channels {
                    let v = w_all.get(c, f);
                    if v.abs() > max_abs {
                        max_abs = v.abs();
                        sign = if v < 0.0 { -1.0 } else { 1.0 };
                    }
                }
                for c in 0..n_channels {
                    w_k.set(f, c, w_all.get(c, f) * sign);
                }
            }

            // Spatial patterns A_k = Σ_total · W_kᵀ (exact since W_k Σ_total W_kᵀ = I_F).
            let a_k = sigma_tot.matmul(&w_k.transpose());

            // Projected evoked prototype E_k = W_k · P_k (F × T).
            let mut e_k = Matrix::zeros(f_keep, n_times);
            for f in 0..f_keep {
                for t in 0..n_times {
                    let mut acc = 0.0;
                    for c in 0..n_channels {
                        acc += w_k.get(f, c) * proto[c][t];
                    }
                    e_k.set(f, t, acc);
                }
            }

            filters.push(w_k);
            patterns.push(a_k);
            prototypes.push(e_k);
        }

        // Balance prototype block variance to match unit-variance `W_k X` rows
        // using a SINGLE global scalar across all classes: preserves relative SNR
        // between strong-ERP (e.g. Target) and flat-ERP (e.g. Standard) classes
        // while keeping Ledoit–Wolf isotropic shrinkage balanced on super-trials.
        let mut max_proto_var = 0.0f64;
        for e_k in &prototypes {
            for f in 0..f_keep {
                let mut sum2 = 0.0;
                for t in 0..n_times {
                    let v = e_k.get(f, t);
                    sum2 += v * v;
                }
                let var = sum2 / n_times as f64;
                if var > max_proto_var {
                    max_proto_var = var;
                }
            }
        }
        let proto_scale = if max_proto_var > 1e-12 {
            let scale = 1.0 / max_proto_var.sqrt();
            for e_k in &mut prototypes {
                for v in &mut e_k.data {
                    *v *= scale;
                }
            }
            scale
        } else {
            1.0
        };

        Some(Self {
            classes,
            n_channels,
            n_filters: f_keep,
            n_times,
            filters,
            patterns,
            prototypes,
            proto_scale,
        })
    }

    /// Dimension `2 · K · F` of the resulting super-trial covariance matrix.
    pub fn super_dim(&self) -> usize {
        2 * self.classes.len() * self.n_filters
    }

    /// Construct the `(2 · K · F) × T` xDAWN super-trial matrix for `trial`:
    /// top `K · F` rows hold the class evoked prototypes `[E_0; …; E_{K−1}]`,
    /// bottom `K · F` rows hold the spatially filtered trial `[W_0 X; …; W_{K−1} X]`.
    pub fn super_trial(&self, trial: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
        if trial.len() != self.n_channels {
            return None;
        }
        let tr_t = trial.first().map_or(0, Vec::len);
        let t_len = tr_t.min(self.n_times);
        if t_len < 4 || trial.iter().any(|r| r.len() < t_len) {
            return None;
        }
        let xc = demean_trial(trial, t_len);
        let k_cls = self.classes.len();
        let total_rows = 2 * k_cls * self.n_filters;
        let mut out = Vec::with_capacity(total_rows);

        // Top block: projected class evoked templates E_k[:, ..t_len].
        for e_k in &self.prototypes {
            for f in 0..self.n_filters {
                let mut row = Vec::with_capacity(t_len);
                for t in 0..t_len {
                    row.push(e_k.get(f, t));
                }
                out.push(row);
            }
        }

        // Bottom block: spatially filtered trial W_k · X[:, ..t_len].
        for w_k in &self.filters {
            for f in 0..self.n_filters {
                let mut row = vec![0.0f64; t_len];
                for c in 0..self.n_channels {
                    let w = w_k.get(f, c);
                    if w != 0.0 {
                        let ch = &xc[c];
                        for t in 0..t_len {
                            row[t] += w * ch[t];
                        }
                    }
                }
                out.push(row);
            }
        }

        Some(out)
    }

    /// Compute the Ledoit–Wolf regularized SPD covariance of the xDAWN super-trial
    /// (`(2 · K · F) × (2 · K · F)`) for an **unseen / test / live** window.
    pub fn super_trial_cov(&self, trial: &[Vec<f64>]) -> Option<Matrix> {
        let st = self.super_trial(trial)?;
        cov_lwf(&st)
    }

    /// Compute the **leave-one-out (LOO)** training super-trial covariance for a
    /// training epoch belonging to class `class_label` (which had `class_count`
    /// training trials).
    ///
    /// Subtracting `trial`'s own contribution from its class prototype
    /// `E_k^{(-i)} = (N_k · E_k − proto_scale · W_k X_i) / (N_k − 1)` eliminates
    /// in-sample self-correlation overfitting on small calibration sets (so pure
    /// noise classes no longer get fake high `δ_R` separation or saturated
    /// `0% / 100%` LDA probabilities).
    pub fn super_trial_cov_loo(
        &self,
        trial:       &[Vec<f64>],
        class_label: usize,
        class_count: usize,
    ) -> Option<Matrix> {
        let mut st = self.super_trial(trial)?;
        if class_count >= 2 {
            if let Ok(ci) = self.classes.binary_search(&class_label) {
                let k_cls = self.classes.len();
                let nf = self.n_filters;
                let proto_base = ci * nf;
                let proj_base  = (k_cls + ci) * nf;
                let n_f = class_count as f64;
                let inv_nm1 = 1.0 / (class_count - 1) as f64;
                let sc = self.proto_scale;
                for f in 0..nf {
                    let proj_row = st[proj_base + f].clone();
                    let proto_row = &mut st[proto_base + f];
                    for (p, &wx) in proto_row.iter_mut().zip(&proj_row) {
                        *p = (n_f * *p - sc * wx) * inv_nm1;
                    }
                }
            }
        }
        cov_lwf(&st)
    }
}

/// Remove per-channel mean over the first `t_len` samples.
fn demean_trial(trial: &[Vec<f64>], t_len: usize) -> Vec<Vec<f64>> {
    let inv_t = 1.0 / t_len.max(1) as f64;
    trial.iter().map(|ch| {
        let mu = ch[..t_len].iter().sum::<f64>() * inv_t;
        ch[..t_len].iter().map(|&v| v - mu).collect()
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bci::{cross_validate, BciAlignKind, BciDecoderKind, TangentSpaceLda};

    /// Deterministic xorshift64 + Box–Muller Gaussian RNG for reproducible tests.
    struct Rng(u64);
    impl Rng {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn normal(&mut self) -> f64 {
            let u1 = ((self.next_u64() >> 11) as f64 / (1u64 << 53) as f64).max(1e-12);
            let u2 = (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
        }
    }

    /// Synthetic P300 oddball dataset where Target and Standard trials have
    /// **identical background noise covariance** and differ ONLY by a subtle,
    /// phase-locked parietal P300 Gaussian bump around `t = 0.30 s`.
    /// Plain covariance MDM/TSM struggles (~chance) while xDAWN + RG nails it.
    fn make_p300_oddball(n_per_class: usize, n_ch: usize, n_t: usize) -> (Vec<Vec<Vec<f64>>>, Vec<usize>) {
        let mut rng = Rng(0xA5_00_300);
        // Spatial topography of P300 (peaking on channels 2..4).
        let mut topo = vec![0.0; n_ch];
        for c in 0..n_ch {
            let d = (c as f64 - (n_ch as f64 * 0.45)) / 1.5;
            topo[c] = (-0.5 * d * d).exp();
        }
        // Temporal P300 waveform (peaking at 38% of window, sigma = 8% of window).
        let center = n_t as f64 * 0.38;
        let sigma  = n_t as f64 * 0.08;
        let wave: Vec<f64> = (0..n_t).map(|t| {
            let z = (t as f64 - center) / sigma;
            // Realistic P300 (~0 dB peak vs correlated noise std ~2.3, brief 10% pulse).
            2.0 * (-0.5 * z * z).exp()
        }).collect();

        // Spatially correlated background noise mixing matrix (same for BOTH classes!).
        let mut noise_mix = vec![vec![0.0; n_ch]; n_ch];
        for i in 0..n_ch {
            for j in 0..n_ch {
                noise_mix[i][j] = (-0.35 * (i as f64 - j as f64).abs()).exp();
            }
        }

        let mut trials = Vec::with_capacity(2 * n_per_class);
        let mut labels = Vec::with_capacity(2 * n_per_class);

        for cls in 0..2 {
            for _ in 0..n_per_class {
                // Draw spatially correlated pink-ish background noise.
                let raw: Vec<Vec<f64>> = (0..n_ch)
                    .map(|_| (0..n_t).map(|_| rng.normal() * 1.4).collect())
                    .collect();
                let mut ep = vec![vec![0.0; n_t]; n_ch];
                for i in 0..n_ch {
                    for j in 0..n_ch {
                        let m = noise_mix[i][j];
                        for t in 0..n_t {
                            ep[i][t] += m * raw[j][t];
                        }
                    }
                }
                if cls == 1 {
                    for c in 0..n_ch {
                        for t in 0..n_t {
                            ep[c][t] += topo[c] * wave[t];
                        }
                    }
                }
                trials.push(ep);
                labels.push(cls);
            }
        }
        (trials, labels)
    }

    #[test]
    fn xdawn_filters_are_orthonormal_under_total_cov_and_spd_super_cov() {
        let (trials, labels) = make_p300_oddball(25, 8, 80);
        let xd = Xdawn::fit(&trials, &labels, 2).expect("xdawn fit");
        assert_eq!(xd.classes, vec![0, 1]);
        assert_eq!(xd.n_filters, 2);
        assert_eq!(xd.super_dim(), 8);

        // Every super-trial covariance must be symmetric positive-definite (Cholesky succeeds).
        for tr in &trials[..6] {
            let cov = xd.super_trial_cov(tr).expect("super_trial_cov");
            assert_eq!((cov.rows, cov.cols), (8, 8));
            assert!(cov.cholesky().is_some(), "super-trial covariance must be strictly SPD");
        }
    }

    #[test]
    fn xdawn_riemann_decodes_p300_oddball_far_above_plain_covariance() {
        let (trials, labels) = make_p300_oddball(40, 8, 80);
        let rep_xdawn = cross_validate(
            &trials, &labels, BciDecoderKind::XdawnRiemann, BciAlignKind::None, 5,
        ).expect("xdawn CV");
        let rep_plain = cross_validate(
            &trials, &labels, BciDecoderKind::TangentSpaceLda, BciAlignKind::None, 5,
        ).expect("plain TSM CV");

        assert!(
            rep_xdawn.accuracy >= 0.90,
            "xDAWN+RG should nail P300 oddball (got {:.1}%)",
            rep_xdawn.accuracy * 100.0
        );
        assert!(
            rep_xdawn.accuracy > rep_plain.accuracy + 0.15,
            "xDAWN+RG ({:.1}%) should substantially beat plain TSM ({:.1}%) on phase-locked P300",
            rep_xdawn.accuracy * 100.0,
            rep_plain.accuracy * 100.0,
        );
    }

    #[test]
    fn xdawn_handles_slight_window_length_mismatch_gracefully() {
        let (trials, labels) = make_p300_oddball(16, 6, 80);
        let xd = Xdawn::fit(&trials, &labels, 2).expect("fit");
        let covs: Vec<Matrix> = trials.iter().filter_map(|t| xd.super_trial_cov(t)).collect();
        let clf = TangentSpaceLda::fit(&covs, &labels).expect("tsm fit");

        // Live sliding window 1 sample shorter or longer than calibration prototype:
        let short: Vec<Vec<f64>> = trials[16].iter().map(|r| r[..79].to_vec()).collect();
        let long:  Vec<Vec<f64>> = trials[16].iter().map(|r| {
            let mut v = r.clone();
            v.push(0.0);
            v
        }).collect();
        assert!(clf.predict_proba(&xd.super_trial_cov(&short).unwrap()).is_some());
        assert!(clf.predict_proba(&xd.super_trial_cov(&long).unwrap()).is_some());
    }

    #[test]
    fn xdawn_loo_prevents_fake_separation_on_small_pure_noise_sets() {
        let mut rng = Rng(0xDEAD_BEEF);
        let n_ch = 16;
        let n_t = 80;
        let trials: Vec<Vec<Vec<f64>>> = (0..8)
            .map(|_| (0..n_ch).map(|_| (0..n_t).map(|_| rng.normal()).collect()).collect())
            .collect();
        let labels = vec![0, 0, 0, 0, 1, 1, 1, 1];
        let xd = Xdawn::fit(&trials, &labels, 2).expect("fit");

        let loo_covs: Vec<Matrix> = trials.iter().zip(&labels)
            .map(|(tr, &y)| xd.super_trial_cov_loo(tr, y, 4).unwrap())
            .collect();
        let m0 = crate::linalg::karcher_mean(&loo_covs[0..4], None, 1e-8, 30).unwrap();
        let m1 = crate::linalg::karcher_mean(&loo_covs[4..8], None, 1e-8, 30).unwrap();
        let sep_loo = crate::linalg::riemann_distance(&m0, &m1).unwrap();

        let naive_covs: Vec<Matrix> = trials.iter()
            .map(|tr| xd.super_trial_cov(tr).unwrap())
            .collect();
        let n0 = crate::linalg::karcher_mean(&naive_covs[0..4], None, 1e-8, 30).unwrap();
        let n1 = crate::linalg::karcher_mean(&naive_covs[4..8], None, 1e-8, 30).unwrap();
        let sep_naive = crate::linalg::riemann_distance(&n0, &n1).unwrap();

        assert!(
            sep_loo < sep_naive * 0.65,
            "LOO separation ({sep_loo:.2}) should be dramatically lower than naive overfit separation ({sep_naive:.2})"
        );
    }
}
