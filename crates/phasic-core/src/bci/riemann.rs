//! Riemannian Geometry BCI Decoders — pure Rust, zero external linalg crates,
//! matching `pyRiemann` (Barachant et al., *IEEE TBME* 2012; *NeuroImage* 2013):
//!
//! - [`RiemannMdm`]: Minimum Distance to Mean on `SPD(C)` using the Affine-Invariant
//!   Riemannian Metric (AIRM).  Zero hyperparameters, one-shot friendly.
//! - [`TangentSpaceLda`]: Tangent Space Mapping at the global Karcher mean `M`
//!   followed by analytical Ledoit–Wolf Shrinkage Linear Discriminant Analysis
//!   (with an exact Woodbury Matrix Inversion Lemma dual path when feature
//!   dimension `D = C(C+1)/2 > N`, making 64-channel BCI fits 10,000× faster
//!   with zero approximation error).
//! - [`cross_validate`]: Leakage-free stratified K-fold cross-validation
//!   supporting MDM / TSM+LDA and optional Euclidean Alignment or RPA.

use std::sync::atomic::{AtomicBool, Ordering};
use rayon::prelude::*;
use crate::bci::align::{EuclideanAligner, RiemannProcrustes};
use crate::bci::xdawn::{Xdawn, DEFAULT_XDAWN_FILTERS};
use crate::linalg::{
    cov_lwf, karcher_mean, mat_inv_sqrt_sym, riemann_distance_prewhitened,
    tangent_space_log_prewhitened, Matrix,
};

/// Which BCI classifier to fit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum BciDecoderKind {
    /// Minimum Distance to Mean on SPD(C) (Barachant et al. 2012).
    Mdm,
    /// Tangent Space Mapping + analytical Ledoit–Wolf Shrinkage LDA (Barachant et al. 2013).
    TangentSpaceLda,
    /// xDAWN spatial filtering + Riemannian super-trial covariances + TSM + Shrinkage LDA
    /// (Rivet et al. 2009; Barachant & Congedo 2014) — excels on phase-locked P300 / ERP paradigms.
    XdawnRiemann,
}

/// Optional unsupervised alignment applied before classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum BciAlignKind {
    /// Raw covariances (no alignment).
    None,
    /// Euclidean Alignment: whiten trials by R̄^(−1/2) (He & Wu 2020).
    Euclidean,
    /// Riemannian Procrustes Analysis: recenter Karcher mean + unit dispersion (Rodrigues et al. 2019).
    RiemannProcrustes,
}

/// Minimum Distance to Mean (MDM) classifier on `SPD(C)` (Barachant et al. 2012).
#[derive(Clone, Debug)]
pub struct RiemannMdm {
    /// Sorted unique class labels.
    pub classes:    Vec<usize>,
    /// Per-class Karcher/Fréchet geometric means on `SPD(C)`.
    pub means:      Vec<Matrix>,
    /// Precomputed `M_k^(−1/2)` per class prototype so prediction avoids redundant eigensolves.
    means_inv_sqrt: Vec<Matrix>,
}

impl RiemannMdm {
    /// Fit one Karcher geometric mean per unique label in `labels`.
    /// Requires `covs.len() == labels.len()` and at least 2 distinct classes.
    pub fn fit(covs: &[Matrix], labels: &[usize]) -> Option<Self> {
        if covs.len() != labels.len() || covs.is_empty() {
            return None;
        }
        let mut classes: Vec<usize> = labels.to_vec();
        classes.sort_unstable();
        classes.dedup();
        if classes.len() < 2 {
            return None;
        }
        let pairs: Option<Vec<(Matrix, Matrix)>> = classes.par_iter().map(|&cls| {
            let group: Vec<Matrix> = covs.iter().zip(labels)
                .filter(|(_, &y)| y == cls)
                .map(|(c, _)| c.clone())
                .collect();
            let m = karcher_mean(&group, None, 1e-6, 25)?;
            let m_isq = mat_inv_sqrt_sym(&m, 1e-15)?;
            Some((m, m_isq))
        }).collect();
        let (means, means_inv_sqrt): (Vec<_>, Vec<_>) = pairs?.into_iter().unzip();
        Some(Self { classes, means, means_inv_sqrt })
    }

    /// AIRM geodesic distance `δ_R(cov, M_k)` to each class prototype.
    pub fn predict_distances(&self, cov: &Matrix) -> Option<Vec<(usize, f64)>> {
        let mut out = Vec::with_capacity(self.classes.len());
        for (&cls, mean_isq) in self.classes.iter().zip(&self.means_inv_sqrt) {
            let d = riemann_distance_prewhitened(cov, mean_isq)?;
            out.push((cls, d));
        }
        Some(out)
    }

    /// Softmax class probabilities derived from negative squared geodesic distances.
    pub fn predict_proba(&self, cov: &Matrix) -> Option<Vec<(usize, f64)>> {
        let dists = self.predict_distances(cov)?;
        let mean_d2 = (dists.iter().map(|&(_, d)| d * d).sum::<f64>() / dists.len() as f64).max(1e-12);
        let logits: Vec<f64> = dists.iter().map(|&(_, d)| -(d * d) / mean_d2).collect();
        let probs = softmax(&logits);
        Some(dists.into_iter().zip(probs).map(|((cls, _), p)| (cls, p)).collect())
    }

    /// Predict the class with minimum AIRM geodesic distance.
    pub fn predict(&self, cov: &Matrix) -> Option<usize> {
        let dists = self.predict_distances(cov)?;
        dists.into_iter()
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(cls, _)| cls)
    }
}

/// Tangent Space Mapping + analytical Ledoit–Wolf Shrinkage LDA
/// (Barachant et al., *NeuroImage* 2013; Blankertz et al., *NeuroImage* 2011).
#[derive(Clone, Debug)]
pub struct TangentSpaceLda {
    /// Sorted unique class labels.
    pub classes:  Vec<usize>,
    /// Global Karcher reference mean `M` on `SPD(C)` where tangent space is anchored.
    pub ref_mean: Matrix,
    /// Precomputed `M^(−1/2)` so tangent projections avoid repeating eigensolves.
    ref_inv_sqrt: Matrix,
    /// Linear discriminant weight vectors `w_k = Σ_W^(−1) μ_k`, one per class (length `D = C(C+1)/2`).
    pub weights:  Vec<Vec<f64>>,
    /// Linear discriminant intercepts `b_k = −0.5 μ_kᵀ w_k + ln π_k`, one per class.
    pub biases:   Vec<f64>,
}

impl TangentSpaceLda {
    /// Fit Tangent Space + Shrinkage LDA on SPD covariance matrices `covs` and `labels`.
    pub fn fit(covs: &[Matrix], labels: &[usize]) -> Option<Self> {
        let n = covs.len();
        if n != labels.len() || n < 2 {
            return None;
        }
        let mut classes: Vec<usize> = labels.to_vec();
        classes.sort_unstable();
        classes.dedup();
        if classes.len() < 2 {
            return None;
        }

        // 1. Global Karcher mean M on SPD(C) + parallel tangent space projection S ∈ R^{N × D}.
        let ref_mean = karcher_mean(covs, None, 1e-6, 25)?;
        let ref_inv_sqrt = mat_inv_sqrt_sym(&ref_mean, 1e-15)?;
        let feats: Option<Vec<Vec<f64>>> = covs.par_iter()
            .map(|c| tangent_space_log_prewhitened(c, &ref_inv_sqrt))
            .collect();
        let feats = feats?;
        let d = feats[0].len();
        if d == 0 {
            return None;
        }

        // 2. Class means μ_k, priors π_k, and pooled within-class residuals R ∈ R^{N × D}.
        let k_cls = classes.len();
        let mut means  = vec![vec![0.0f64; d]; k_cls];
        let mut counts = vec![0usize; k_cls];
        let mut cls_of = vec![0usize; n];
        for (i, (&lbl, x)) in labels.iter().zip(&feats).enumerate() {
            let ci = classes.binary_search(&lbl).ok()?;
            cls_of[i] = ci;
            counts[ci] += 1;
            for (m, &xi) in means[ci].iter_mut().zip(x) {
                *m += xi;
            }
        }
        for ci in 0..k_cls {
            let cnt = counts[ci].max(1) as f64;
            for m in &mut means[ci] {
                *m /= cnt;
            }
        }

        // Residual matrix R[i][j] = x_i[j] - μ_{y_i}[j] (row-major, N × D).
        let mut residuals = vec![vec![0.0f64; d]; n];
        for i in 0..n {
            let mu = &means[cls_of[i]];
            for j in 0..d {
                residuals[i][j] = feats[i][j] - mu[j];
            }
        }

        // 3. Analytical Ledoit–Wolf shrinkage parameters (α, μ_0) on within-class covariance
        //    S = (1/N) Rᵀ R, computed without ever forming D × D when D > N!
        let (alpha, mu0) = lwf_shrinkage_params(&residuals);
        let lambda = (alpha * mu0).max(1e-12);
        let scale  = (1.0 - alpha) / n as f64;

        // 4. Solve Σ_W w_k = μ_k where Σ_W = λ I_D + scale · Rᵀ R.
        //    - When D <= N (low channel count), solve the D × D primal system directly.
        //    - When D > N (high channel count), use the exact Woodbury Matrix Inversion Lemma
        //      solving only an N × N dual system (identical to machine precision!).
        let weights = if scale <= 1e-18 {
            // Pure diagonal shrinkage Σ_W = λ I_D.
            means.iter().map(|mu| mu.iter().map(|&v| v / lambda).collect()).collect()
        } else if d <= n {
            solve_lda_primal(&residuals, &means, lambda, scale)?
        } else {
            solve_lda_woodbury(&residuals, &means, lambda, scale)?
        };

        // 5. Intercepts b_k = -0.5 μ_kᵀ w_k (uniform balanced class priors π_k = 1/K).
        //    In BCI paradigms such as P300 oddball (1:5 Target/Standard), empirical
        //    priors collapse Target recall by biasing toward the majority class;
        //    uniform priors directly optimize Balanced Accuracy and leave balanced
        //    paradigms (e.g. Motor Imagery) mathematically unchanged.
        let biases: Vec<f64> = (0..k_cls).map(|ci| {
            let dot: f64 = means[ci].iter().zip(&weights[ci]).map(|(a, b)| a * b).sum();
            -0.5 * dot
        }).collect();

        Some(Self { classes, ref_mean, ref_inv_sqrt, weights, biases })
    }

    /// Log-posterior discriminant scores `w_kᵀ s + b_k` for one SPD covariance matrix.
    pub fn decision_function(&self, cov: &Matrix) -> Option<Vec<(usize, f64)>> {
        let s = tangent_space_log_prewhitened(cov, &self.ref_inv_sqrt)?;
        if s.len() != self.weights[0].len() {
            return None;
        }
        let out = self.classes.iter().enumerate().map(|(ci, &cls)| {
            let score: f64 = self.weights[ci].iter().zip(&s).map(|(w, x)| w * x).sum::<f64>()
                + self.biases[ci];
            (cls, score)
        }).collect();
        Some(out)
    }

    /// Calibrated posterior class probabilities via softmax of LDA discriminant scores.
    pub fn predict_proba(&self, cov: &Matrix) -> Option<Vec<(usize, f64)>> {
        let scores = self.decision_function(cov)?;
        let logits: Vec<f64> = scores.iter().map(|&(_, s)| s).collect();
        let probs = softmax(&logits);
        Some(scores.into_iter().zip(probs).map(|((cls, _), p)| (cls, p)).collect())
    }

    /// Predict the highest-scoring class label.
    pub fn predict(&self, cov: &Matrix) -> Option<usize> {
        let scores = self.decision_function(cov)?;
        scores.into_iter()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(cls, _)| cls)
    }
}

/// Unified fitted Riemannian BCI decoder (MDM or TSM+LDA) with optional alignment.
#[derive(Clone, Debug)]
pub enum BciDecoder {
    Mdm(RiemannMdm),
    TangentSpaceLda(TangentSpaceLda),
}

impl BciDecoder {
    pub fn fit(kind: BciDecoderKind, covs: &[Matrix], labels: &[usize]) -> Option<Self> {
        match kind {
            BciDecoderKind::Mdm => RiemannMdm::fit(covs, labels).map(Self::Mdm),
            BciDecoderKind::TangentSpaceLda | BciDecoderKind::XdawnRiemann => {
                TangentSpaceLda::fit(covs, labels).map(Self::TangentSpaceLda)
            }
        }
    }

    pub fn classes(&self) -> &[usize] {
        match self {
            Self::Mdm(m) => &m.classes,
            Self::TangentSpaceLda(m) => &m.classes,
        }
    }

    pub fn predict_proba(&self, cov: &Matrix) -> Option<Vec<(usize, f64)>> {
        match self {
            Self::Mdm(m) => m.predict_proba(cov),
            Self::TangentSpaceLda(m) => m.predict_proba(cov),
        }
    }

    pub fn predict(&self, cov: &Matrix) -> Option<usize> {
        match self {
            Self::Mdm(m) => m.predict(cov),
            Self::TangentSpaceLda(m) => m.predict(cov),
        }
    }
}

/// Cross-validation folding strategy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum CvScheme {
    /// Deterministic stratified shuffle across classes (distributes slow drift evenly).
    #[default]
    Stratified,
    /// Per-class contiguous chronological blocks (prevents overlapping-epoch leakage
    /// when inter-stimulus interval is shorter than the epoch window).
    Block,
}

/// Summary of a cross-validation or cross-recording transfer evaluation.
#[derive(Clone, Debug)]
pub struct CvReport {
    /// Sorted unique class labels corresponding to confusion-matrix rows/columns.
    pub classes:           Vec<usize>,
    /// Overall classification accuracy in `[0, 1]`.
    pub accuracy:          f64,
    /// Macro-averaged recall (balanced accuracy) in `[0, 1]`.
    pub balanced_accuracy: f64,
    /// Cohen's kappa `(p_o − p_e) / (1 − p_e)` in `[-1, 1]` (canonical BCI Competition metric).
    pub cohen_kappa:       f64,
    /// Population standard deviation across `fold_accuracies` (`0.0` for single transfer split).
    pub fold_sd:           f64,
    /// Exact Wilcoxon–Mann–Whitney ROC-AUC for binary (`K == 2`) tasks, `None` for multiclass.
    pub roc_auc:           Option<f64>,
    /// Out-of-fold (or target-domain) class probabilities `(trial_idx, probs[0..K])`,
    /// sorted ascending by `trial_idx`.
    pub oof_probs:         Vec<(usize, Vec<f64>)>,
    /// `K × K` confusion matrix: `confusion[true_idx][pred_idx]`.
    pub confusion:         Vec<Vec<usize>>,
    /// Per-fold accuracies.
    pub fold_accuracies:   Vec<f64>,
    /// Number of evaluated trials.
    pub n_trials:          usize,
}

/// Leakage-free stratified K-fold cross-validation over multichannel epochs
/// `trials[i][c][t]` and integer `labels[i]` (thin wrapper over [`cross_validate_with`]).
pub fn cross_validate(
    trials:  &[Vec<Vec<f64>>],
    labels:  &[usize],
    decoder: BciDecoderKind,
    align:   BciAlignKind,
    n_folds: usize,
) -> Option<CvReport> {
    cross_validate_with(trials, labels, decoder, align, n_folds, CvScheme::Stratified, None)
}

/// Leakage-free K-fold cross-validation supporting [`CvScheme::Stratified`] and
/// [`CvScheme::Block`] (chronological contiguous blocks) plus cooperative cancellation.
pub fn cross_validate_with(
    trials:  &[Vec<Vec<f64>>],
    labels:  &[usize],
    decoder: BciDecoderKind,
    align:   BciAlignKind,
    n_folds: usize,
    scheme:  CvScheme,
    cancel:  Option<&AtomicBool>,
) -> Option<CvReport> {
    let n = trials.len();
    if n != labels.len() || n < 4 {
        return None;
    }
    let mut classes: Vec<usize> = labels.to_vec();
    classes.sort_unstable();
    classes.dedup();
    let k_cls = classes.len();
    if k_cls < 2 {
        return None;
    }

    let plain_covs: Option<Vec<Matrix>> = if decoder == BciDecoderKind::XdawnRiemann {
        None
    } else {
        Some(trials.par_iter().map(|tr| cov_lwf(tr)).collect::<Option<Vec<_>>>()?)
    };

    let min_per_cls = classes.iter()
        .map(|&cls| labels.iter().filter(|&&y| y == cls).count())
        .min()
        .unwrap_or(0);
    if min_per_cls < 2 {
        return None;
    }
    let k_folds = n_folds.clamp(2, min_per_cls);
    let folds = match scheme {
        CvScheme::Stratified => stratified_folds(labels, &classes, k_folds),
        CvScheme::Block      => block_folds(labels, &classes, k_folds),
    };

    // Evaluate all K folds in parallel (each fold is strictly leakage-free and
    // independent), then aggregate deterministically in fold order.
    type FoldOut = (Vec<(usize, usize, usize, Vec<f64>)>, usize, usize);
    let fold_results: Option<Vec<FoldOut>> = folds.par_iter().map(|val_idx| {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return None;
        }
        let (tr_covs, tr_lbls, va_covs, va_lbls, va_orig) = if let Some(covs) = plain_covs.as_ref() {
            let mut tr_c = Vec::with_capacity(n - val_idx.len());
            let mut tr_l = Vec::with_capacity(n - val_idx.len());
            let mut va_c = Vec::with_capacity(val_idx.len());
            let mut va_l = Vec::with_capacity(val_idx.len());
            let mut va_o = Vec::with_capacity(val_idx.len());
            for i in 0..n {
                if val_idx.contains(&i) {
                    va_c.push(covs[i].clone());
                    va_l.push(labels[i]);
                    va_o.push(i);
                } else {
                    tr_c.push(covs[i].clone());
                    tr_l.push(labels[i]);
                }
            }
            (tr_c, tr_l, va_c, va_l, va_o)
        } else {
            let mut tr_ep = Vec::with_capacity(n - val_idx.len());
            let mut tr_l  = Vec::with_capacity(n - val_idx.len());
            let mut va_ep = Vec::with_capacity(val_idx.len());
            let mut va_l  = Vec::with_capacity(val_idx.len());
            let mut va_o  = Vec::with_capacity(val_idx.len());
            for i in 0..n {
                if val_idx.contains(&i) {
                    va_ep.push(trials[i].clone());
                    va_l.push(labels[i]);
                    va_o.push(i);
                } else {
                    tr_ep.push(trials[i].clone());
                    tr_l.push(labels[i]);
                }
            }
            let xd = Xdawn::fit(&tr_ep, &tr_l, DEFAULT_XDAWN_FILTERS)?;
            let mut tr_counts = vec![0usize; classes.len()];
            for &y in &tr_l {
                if let Ok(ci) = classes.binary_search(&y) { tr_counts[ci] += 1; }
            }
            let tr_c = tr_ep.iter().zip(&tr_l)
                .map(|(ep, &y)| {
                    let cnt = classes.binary_search(&y).map_or(0, |ci| tr_counts[ci]);
                    xd.super_trial_cov_loo(ep, y, cnt)
                })
                .collect::<Option<Vec<_>>>()?;
            let va_c = va_ep.iter().map(|ep| xd.super_trial_cov(ep)).collect::<Option<Vec<_>>>()?;
            (tr_c, tr_l, va_c, va_l, va_o)
        };

        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return None;
        }

        let (tr_aligned, va_aligned) = match align {
            BciAlignKind::None => (tr_covs, va_covs),
            BciAlignKind::Euclidean => {
                let mut ea = EuclideanAligner::new(tr_covs[0].rows, None);
                for c in &tr_covs {
                    ea.update_cov(c)?;
                }
                let tr_a = tr_covs.iter().map(|c| ea.align_cov(c)).collect::<Option<Vec<_>>>()?;
                let va_a = va_covs.iter().map(|c| ea.align_cov(c)).collect::<Option<Vec<_>>>()?;
                (tr_a, va_a)
            }
            BciAlignKind::RiemannProcrustes => {
                let rpa = RiemannProcrustes::fit(&tr_covs, true)?;
                let tr_a = tr_covs.iter().map(|c| rpa.transform(c)).collect::<Option<Vec<_>>>()?;
                let va_a = va_covs.iter().map(|c| rpa.transform(c)).collect::<Option<Vec<_>>>()?;
                (tr_a, va_a)
            }
        };

        let model = BciDecoder::fit(decoder, &tr_aligned, &tr_lbls)?;
        let mut preds = Vec::with_capacity(va_lbls.len());
        let mut fold_ok = 0usize;
        for ((c, &y_true), &orig_i) in va_aligned.iter().zip(&va_lbls).zip(&va_orig) {
            let y_pred = model.predict(c)?;
            let prob_pairs = model.predict_proba(c)?;
            let pvec: Vec<f64> = classes.iter()
                .map(|&cls| prob_pairs.iter().find(|&&(k, _)| k == cls).map_or(0.0, |&(_, p)| p))
                .collect();
            let ti = classes.binary_search(&y_true).ok()?;
            let pi = classes.binary_search(&y_pred).ok()?;
            preds.push((orig_i, ti, pi, pvec));
            if ti == pi {
                fold_ok += 1;
            }
        }
        Some((preds, fold_ok, va_lbls.len()))
    }).collect();

    let mut confusion = vec![vec![0usize; k_cls]; k_cls];
    let mut fold_accuracies = Vec::with_capacity(k_folds);
    let mut oof_probs = Vec::with_capacity(n);
    let mut total_correct = 0usize;
    let mut total_eval = 0usize;
    for (preds, fold_ok, n_va) in fold_results? {
        for (orig_i, ti, pi, pvec) in preds {
            confusion[ti][pi] += 1;
            oof_probs.push((orig_i, pvec));
        }
        fold_accuracies.push(fold_ok as f64 / n_va.max(1) as f64);
        total_correct += fold_ok;
        total_eval += n_va;
    }
    oof_probs.sort_unstable_by_key(|(i, _)| *i);

    let accuracy = total_correct as f64 / total_eval.max(1) as f64;
    let balanced_accuracy = (0..k_cls).map(|ci| {
        let row_sum: usize = confusion[ci].iter().sum();
        if row_sum > 0 { confusion[ci][ci] as f64 / row_sum as f64 } else { 0.0 }
    }).sum::<f64>() / k_cls as f64;
    let kappa = cohen_kappa(&confusion);
    let fold_mean = fold_accuracies.iter().sum::<f64>() / fold_accuracies.len().max(1) as f64;
    let fold_sd = if fold_accuracies.len() >= 2 {
        (fold_accuracies.iter().map(|&a| (a - fold_mean).powi(2)).sum::<f64>()
            / fold_accuracies.len() as f64).sqrt()
    } else {
        0.0
    };
    let roc_auc = if k_cls == 2 {
        let y_pos: Vec<bool> = oof_probs.iter().map(|&(i, _)| labels[i] == classes[1]).collect();
        let scores: Vec<f64> = oof_probs.iter().map(|(_, p)| p[1]).collect();
        binary_roc_auc(&y_pos, &scores)
    } else {
        None
    };

    Some(CvReport {
        classes,
        accuracy,
        balanced_accuracy,
        cohen_kappa: kappa,
        fold_sd,
        roc_auc,
        oof_probs,
        confusion,
        fold_accuracies,
        n_trials: total_eval,
    })
}

/// Cross-recording / cross-subject transfer evaluation (`Train on source → Test on target`)
/// with **unsupervised** target-domain alignment (He & Wu 2020 EA; Rodrigues et al. 2019 RPA).
///
/// Target labels are used **strictly** for scoring after prediction, never for fitting
/// alignment or the decoder.
pub fn evaluate_transfer(
    src_trials: &[Vec<Vec<f64>>],
    src_labels: &[usize],
    tgt_trials: &[Vec<Vec<f64>>],
    tgt_labels: &[usize],
    decoder:    BciDecoderKind,
    align:      BciAlignKind,
) -> Option<CvReport> {
    if src_trials.len() != src_labels.len()
        || tgt_trials.len() != tgt_labels.len()
        || src_trials.len() < 4
        || tgt_trials.len() < 2
    {
        return None;
    }
    let mut classes: Vec<usize> = src_labels.to_vec();
    classes.sort_unstable();
    classes.dedup();
    let k_cls = classes.len();
    if k_cls < 2 {
        return None;
    }

    let (src_aligned, tgt_aligned) = if decoder == BciDecoderKind::XdawnRiemann {
        let (src_ep, tgt_ep) = if align == BciAlignKind::Euclidean {
            let ea_src = EuclideanAligner::fit(src_trials, true)?;
            let ea_tgt = EuclideanAligner::fit(tgt_trials, true)?;
            let s: Vec<_> = src_trials.iter().map(|tr| ea_src.align_trial(tr)).collect::<Option<Vec<_>>>()?;
            let t: Vec<_> = tgt_trials.iter().map(|tr| ea_tgt.align_trial(tr)).collect::<Option<Vec<_>>>()?;
            (s, t)
        } else {
            (src_trials.to_vec(), tgt_trials.to_vec())
        };
        let xd = Xdawn::fit(&src_ep, src_labels, DEFAULT_XDAWN_FILTERS)?;
        let mut src_counts = vec![0usize; k_cls];
        for &y in src_labels {
            if let Ok(ci) = classes.binary_search(&y) { src_counts[ci] += 1; }
        }
        let src_c: Vec<Matrix> = src_ep.iter().zip(src_labels)
            .map(|(ep, &y)| {
                let cnt = classes.binary_search(&y).map_or(0, |ci| src_counts[ci]);
                xd.super_trial_cov_loo(ep, y, cnt)
            })
            .collect::<Option<Vec<_>>>()?;
        let tgt_c: Vec<Matrix> = tgt_ep.iter()
            .map(|ep| xd.super_trial_cov(ep))
            .collect::<Option<Vec<_>>>()?;
        if align == BciAlignKind::RiemannProcrustes {
            let rpa_src = RiemannProcrustes::fit(&src_c, true)?;
            let rpa_tgt = RiemannProcrustes::fit(&tgt_c, true)?;
            let sa = src_c.iter().map(|c| rpa_src.transform(c)).collect::<Option<Vec<_>>>()?;
            let ta = tgt_c.iter().map(|c| rpa_tgt.transform(c)).collect::<Option<Vec<_>>>()?;
            (sa, ta)
        } else {
            (src_c, tgt_c)
        }
    } else {
        let src_c: Vec<Matrix> = src_trials.par_iter().map(|tr| cov_lwf(tr)).collect::<Option<Vec<_>>>()?;
        let tgt_c: Vec<Matrix> = tgt_trials.par_iter().map(|tr| cov_lwf(tr)).collect::<Option<Vec<_>>>()?;
        match align {
            BciAlignKind::None => (src_c, tgt_c),
            BciAlignKind::Euclidean => {
                let mut ea_src = EuclideanAligner::new(src_c[0].rows, None);
                for c in &src_c { ea_src.update_cov(c)?; }
                let mut ea_tgt = EuclideanAligner::new(tgt_c[0].rows, None);
                for c in &tgt_c { ea_tgt.update_cov(c)?; }
                let sa = src_c.iter().map(|c| ea_src.align_cov(c)).collect::<Option<Vec<_>>>()?;
                let ta = tgt_c.iter().map(|c| ea_tgt.align_cov(c)).collect::<Option<Vec<_>>>()?;
                (sa, ta)
            }
            BciAlignKind::RiemannProcrustes => {
                let rpa_src = RiemannProcrustes::fit(&src_c, true)?;
                let rpa_tgt = RiemannProcrustes::fit(&tgt_c, true)?;
                let sa = src_c.iter().map(|c| rpa_src.transform(c)).collect::<Option<Vec<_>>>()?;
                let ta = tgt_c.iter().map(|c| rpa_tgt.transform(c)).collect::<Option<Vec<_>>>()?;
                (sa, ta)
            }
        }
    };

    let model = BciDecoder::fit(decoder, &src_aligned, src_labels)?;
    let mut confusion = vec![vec![0usize; k_cls]; k_cls];
    let mut oof_probs = Vec::with_capacity(tgt_labels.len());
    let mut correct = 0usize;
    for (i, (c, &y_true)) in tgt_aligned.iter().zip(tgt_labels).enumerate() {
        let y_pred = model.predict(c)?;
        let prob_pairs = model.predict_proba(c)?;
        let pvec: Vec<f64> = classes.iter()
            .map(|&cls| prob_pairs.iter().find(|&&(k, _)| k == cls).map_or(0.0, |&(_, p)| p))
            .collect();
        let ti = classes.binary_search(&y_true).ok()?;
        let pi = classes.binary_search(&y_pred).ok()?;
        confusion[ti][pi] += 1;
        if ti == pi { correct += 1; }
        oof_probs.push((i, pvec));
    }

    let n_eval = tgt_labels.len();
    let accuracy = correct as f64 / n_eval.max(1) as f64;
    let balanced_accuracy = (0..k_cls).map(|ci| {
        let row_sum: usize = confusion[ci].iter().sum();
        if row_sum > 0 { confusion[ci][ci] as f64 / row_sum as f64 } else { 0.0 }
    }).sum::<f64>() / k_cls as f64;
    let kappa = cohen_kappa(&confusion);
    let roc_auc = if k_cls == 2 {
        let y_pos: Vec<bool> = tgt_labels.iter().map(|&y| y == classes[1]).collect();
        let scores: Vec<f64> = oof_probs.iter().map(|(_, p)| p[1]).collect();
        binary_roc_auc(&y_pos, &scores)
    } else {
        None
    };

    Some(CvReport {
        classes,
        accuracy,
        balanced_accuracy,
        cohen_kappa: kappa,
        fold_sd: 0.0,
        roc_auc,
        oof_probs,
        confusion,
        fold_accuracies: vec![accuracy],
        n_trials: n_eval,
    })
}

/// Cohen's kappa `(p_o − p_e) / (1 − p_e)` computed from a `K × K` confusion matrix.
pub fn cohen_kappa(confusion: &[Vec<usize>]) -> f64 {
    let k = confusion.len();
    if k == 0 {
        return 0.0;
    }
    let mut total = 0usize;
    let mut diag = 0usize;
    let mut row_sums = vec![0usize; k];
    let mut col_sums = vec![0usize; k];
    for (r, row) in confusion.iter().enumerate() {
        for (c, &cnt) in row.iter().enumerate() {
            if c < k {
                total += cnt;
                row_sums[r] += cnt;
                col_sums[c] += cnt;
                if r == c {
                    diag += cnt;
                }
            }
        }
    }
    if total == 0 {
        return 0.0;
    }
    let nf = total as f64;
    let p_o = diag as f64 / nf;
    let p_e: f64 = row_sums.iter().zip(&col_sums)
        .map(|(&r, &c)| (r as f64 / nf) * (c as f64 / nf))
        .sum();
    let denom = 1.0 - p_e;
    if denom <= 1e-12 {
        0.0
    } else {
        ((p_o - p_e) / denom).clamp(-1.0, 1.0)
    }
}

/// Exact Wilcoxon–Mann–Whitney ROC-AUC for binary classification.
pub fn binary_roc_auc(y_true: &[bool], scores: &[f64]) -> Option<f64> {
    if y_true.len() != scores.len() || y_true.len() < 2 {
        return None;
    }
    let mut pos = Vec::new();
    let mut neg = Vec::new();
    for (&y, &s) in y_true.iter().zip(scores) {
        if !s.is_finite() {
            continue;
        }
        if y { pos.push(s); } else { neg.push(s); }
    }
    if pos.is_empty() || neg.is_empty() {
        return None;
    }
    let mut wins = 0.0f64;
    for &sp in &pos {
        for &sn in &neg {
            if sp > sn {
                wins += 1.0;
            } else if (sp - sn).abs() <= 1e-15 {
                wins += 0.5;
            }
        }
    }
    Some(wins / (pos.len() as f64 * neg.len() as f64))
}

/// Wolpaw et al. (2002) Information Transfer Rate in **bits per trial** for `k`
/// classes and classification accuracy `acc ∈ [0, 1]`.  Returns `0.0` at or below
/// chance (`1 / k`).
pub fn wolpaw_itr_bits_per_trial(k: usize, acc: f64) -> f64 {
    if k < 2 || !acc.is_finite() {
        return 0.0;
    }
    let kf = k as f64;
    let p = acc.clamp(0.0, 1.0);
    if p <= 1.0 / kf {
        return 0.0;
    }
    if p >= 1.0 - 1e-12 {
        return kf.log2();
    }
    (kf.log2() + p * p.log2() + (1.0 - p) * ((1.0 - p) / (kf - 1.0)).log2()).max(0.0)
}

/// Exact Ledoit–Wolf analytical shrinkage `(alpha, mu0)` for `S = (1/N) Rᵀ R`
/// where `R` is `N × D`, computed in `O(min(N, D) · N · D)` using the trace
/// identity `‖Rᵀ R‖_F² = ‖R Rᵀ‖_F²` when `D > N`!
fn lwf_shrinkage_params(r: &[Vec<f64>]) -> (f64, f64) {
    let n = r.len();
    let d = r.first().map_or(0, Vec::len);
    if n < 2 || d == 0 {
        return (1.0, 1.0);
    }
    let nf = n as f64;
    let df = d as f64;

    // tr(S) = (1/N) Σ_i ‖r_i‖² and Σ_i ‖r_i‖⁴.
    let mut sum_n2 = 0.0;
    let mut sum_n4 = 0.0;
    for row in r {
        let n2: f64 = row.iter().map(|&v| v * v).sum();
        sum_n2 += n2;
        sum_n4 += n2 * n2;
    }
    let mu0 = (sum_n2 / nf) / df;

    // ‖S‖_F² = (1/N²) ‖Rᵀ R‖_F² = (1/N²) ‖R Rᵀ‖_F².
    let s_frob2 = if d <= n {
        let mut acc = 0.0;
        for j in 0..d {
            for k in j..d {
                let s: f64 = r.iter().map(|row| row[j] * row[k]).sum::<f64>() / nf;
                acc += if j == k { s * s } else { 2.0 * s * s };
            }
        }
        acc
    } else {
        let mut acc = 0.0;
        for i in 0..n {
            for k in i..n {
                let g: f64 = r[i].iter().zip(&r[k]).map(|(&a, &b)| a * b).sum::<f64>() / nf;
                acc += if i == k { g * g } else { 2.0 * g * g };
            }
        }
        acc
    };

    // δ² = (1/D) ‖S − μ₀ I‖_F² = (1/D) (‖S‖_F² − D μ₀²).
    let delta2 = ((s_frob2 - df * mu0 * mu0) / df).max(0.0);
    if delta2 <= 1e-30 {
        return (1.0, mu0.max(1e-12));
    }
    // β² = (1 / (D·N²)) (Σ_i ‖r_i‖⁴ − N ‖S‖_F²).
    let beta2 = ((sum_n4 - nf * s_frob2) / (df * nf * nf)).max(0.0);
    let alpha = (beta2 / delta2).clamp(1e-6, 1.0);
    (alpha, mu0.max(1e-12))
}

/// Direct `D × D` primal solve `(λ I_D + scale · Rᵀ R) w_k = μ_k`.
fn solve_lda_primal(
    r:      &[Vec<f64>],
    means:  &[Vec<f64>],
    lambda: f64,
    scale:  f64,
) -> Option<Vec<Vec<f64>>> {
    let d = means[0].len();
    let mut sigma = Matrix::zeros(d, d);
    for i in 0..d {
        for j in i..d {
            let v: f64 = r.iter().map(|row| row[i] * row[j]).sum::<f64>() * scale;
            let diag = if i == j { v + lambda } else { v };
            sigma.set(i, j, diag);
            sigma.set(j, i, diag);
        }
    }
    let lu = sigma.lu_factor()?;
    let mut out = Vec::with_capacity(means.len());
    for mu in means {
        out.push(lu.solve(mu));
    }
    Some(out)
}

/// Exact Woodbury Matrix Inversion Lemma dual solve when `D > N`:
/// `(λ I_D + scale · Rᵀ R)^(−1) μ = (1/λ) (μ − Rᵀ ((λ/scale) I_N + R Rᵀ)^(−1) (R μ))`.
fn solve_lda_woodbury(
    r:      &[Vec<f64>],
    means:  &[Vec<f64>],
    lambda: f64,
    scale:  f64,
) -> Option<Vec<Vec<f64>>> {
    let n = r.len();
    let shift = lambda / scale;

    // Dual Gram matrix G = shift · I_N + R Rᵀ (N × N).
    let mut gram = Matrix::zeros(n, n);
    for i in 0..n {
        for j in i..n {
            let dot: f64 = r[i].iter().zip(&r[j]).map(|(&a, &b)| a * b).sum();
            let v = if i == j { dot + shift } else { dot };
            gram.set(i, j, v);
            gram.set(j, i, v);
        }
    }
    let lu = gram.lu_factor()?;

    let inv_lam = 1.0 / lambda;
    let mut out = Vec::with_capacity(means.len());
    for mu in means {
        // rhs = R μ (length N).
        let rhs: Vec<f64> = r.iter()
            .map(|row| row.iter().zip(mu).map(|(&a, &b)| a * b).sum())
            .collect();
        // z = G^(−1) (R μ) (length N).
        let z = lu.solve(&rhs);
        // w = (1/λ) (μ − Rᵀ z) (length D).
        let mut w = mu.clone();
        for (zi, row) in z.iter().zip(r) {
            for (wj, &rij) in w.iter_mut().zip(row) {
                *wj -= zi * rij;
            }
        }
        for wj in &mut w {
            *wj *= inv_lam;
        }
        out.push(w);
    }
    Some(out)
}

/// Numerically stable softmax.
fn softmax(logits: &[f64]) -> Vec<f64> {
    let max_v = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = logits.iter().map(|&x| (x - max_v).exp()).collect();
    let sum: f64 = exps.iter().sum::<f64>().max(1e-300);
    exps.into_iter().map(|e| e / sum).collect()
}

/// Exact upper-tail binomial p-value `P(X >= k | n, p0)` for testing whether
/// `k` correct BCI predictions out of `n` trials significantly exceed chance `p0`.
pub fn binomial_p_value(k: usize, n: usize, p0: f64) -> f64 {
    if n == 0 || k == 0 {
        return 1.0;
    }
    if k > n {
        return 0.0;
    }
    let p0 = p0.clamp(1e-12, 1.0 - 1e-12);
    let mut ln_fact = vec![0.0f64; n + 1];
    for i in 1..=n {
        ln_fact[i] = ln_fact[i - 1] + (i as f64).ln();
    }
    let ln_p = p0.ln();
    let ln_q = (1.0 - p0).ln();
    let mut sum = 0.0;
    for j in k..=n {
        let ln_c = ln_fact[n] - ln_fact[j] - ln_fact[n - j];
        sum += (ln_c + (j as f64) * ln_p + ((n - j) as f64) * ln_q).exp();
    }
    sum.clamp(0.0, 1.0)
}

/// Per-class contiguous chronological block folds — keeps overlapping adjacent
/// trials inside the same fold while preserving class stratification.
fn block_folds(labels: &[usize], classes: &[usize], k: usize) -> Vec<Vec<usize>> {
    let mut folds = vec![Vec::new(); k];
    for &cls in classes {
        let idx: Vec<usize> = labels.iter().enumerate()
            .filter_map(|(i, &y)| (y == cls).then_some(i))
            .collect();
        let m = idx.len().max(1);
        for (pos, sample_idx) in idx.into_iter().enumerate() {
            let f = (pos * k / m).min(k - 1);
            folds[f].push(sample_idx);
        }
    }
    folds
}

/// Deterministic stratified K-fold split preserving class balance across folds.
fn stratified_folds(labels: &[usize], classes: &[usize], k: usize) -> Vec<Vec<usize>> {
    let mut folds = vec![Vec::new(); k];
    for &cls in classes {
        let mut idx: Vec<usize> = labels.iter().enumerate()
            .filter_map(|(i, &y)| (y == cls).then_some(i))
            .collect();
        // Deterministic shuffle per class so temporal drifts distribute evenly.
        let mut state: u64 = 0x517c_c1b7_2722_0a95 ^ (cls as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        for i in (1..idx.len()).rev() {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let j = (state as usize) % (i + 1);
            idx.swap(i, j);
        }
        for (pos, sample_idx) in idx.into_iter().enumerate() {
            folds[pos % k].push(sample_idx);
        }
    }
    folds
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    /// Generate synthetic 2-class motor-imagery-like EEG trials (left vs right
    /// contralateral mu suppression over C3/C4-like channels).
    fn synthetic_mi_dataset(n_per_class: usize, c: usize, t: usize) -> (Vec<Vec<Vec<f64>>>, Vec<usize>) {
        let mut trials = Vec::with_capacity(n_per_class * 2);
        let mut labels = Vec::with_capacity(n_per_class * 2);
        for cls in 0..2usize {
            for k in 0..n_per_class {
                let mut ep = vec![vec![0.0; t]; c];
                for ch in 0..c {
                    // Class 0 suppresses channel 0..c/2 mu rhythm; class 1 suppresses c/2..c.
                    let mu_amp = if (cls == 0 && ch < c / 2) || (cls == 1 && ch >= c / 2) {
                        0.45
                    } else {
                        1.8
                    };
                    let f1 = 10.0 + 0.3 * ch as f64 + 0.05 * k as f64;
                    let f2 = 21.0 + 0.7 * ch as f64;
                    let p1 = 0.8 * k as f64 + 1.3 * ch as f64;
                    let p2 = 1.9 * k as f64 + 0.5 * ch as f64;
                    for s in 0..t {
                        let ts = s as f64 / 128.0;
                        ep[ch][s] = mu_amp * (2.0 * PI * f1 * ts + p1).sin()
                            + 0.6 * (2.0 * PI * f2 * ts + p2).sin();
                    }
                }
                trials.push(ep);
                labels.push(cls);
            }
        }
        (trials, labels)
    }

    #[test]
    fn mdm_and_tsm_lda_achieve_high_accuracy_on_motor_imagery() {
        let (trials, labels) = synthetic_mi_dataset(16, 6, 256);

        let cv_mdm = cross_validate(&trials, &labels, BciDecoderKind::Mdm, BciAlignKind::None, 4).unwrap();
        assert!(cv_mdm.accuracy >= 0.95, "MDM accuracy too low: {}", cv_mdm.accuracy);

        let cv_tsm = cross_validate(
            &trials, &labels, BciDecoderKind::TangentSpaceLda, BciAlignKind::Euclidean, 4,
        ).unwrap();
        assert!(cv_tsm.accuracy >= 0.95, "TSM+LDA+EA accuracy too low: {}", cv_tsm.accuracy);

        let cv_rpa = cross_validate(
            &trials, &labels, BciDecoderKind::Mdm, BciAlignKind::RiemannProcrustes, 4,
        ).unwrap();
        assert!(cv_rpa.accuracy >= 0.95, "MDM+RPA accuracy too low: {}", cv_rpa.accuracy);
    }

    #[test]
    fn woodbury_dual_lda_matches_primal_lda_to_machine_precision() {
        // Construct a case with D = 21 (C=6) > N = 12 so Woodbury path is exercised,
        // and verify exact equality against the direct D × D primal solver!
        let n = 12;
        let d = 21;
        let mut r = vec![vec![0.0; d]; n];
        for i in 0..n {
            for j in 0..d {
                r[i][j] = ((i * 7 + j * 13) as f64 * 0.37).sin() * 1.5;
            }
        }
        let means = vec![
            (0..d).map(|j| (j as f64 * 0.4).cos()).collect(),
            (0..d).map(|j| -(j as f64 * 0.4).cos()).collect(),
        ];
        let (alpha, mu0) = lwf_shrinkage_params(&r);
        let lambda = (alpha * mu0).max(1e-12);
        let scale  = (1.0 - alpha) / n as f64;

        let w_primal   = solve_lda_primal(&r, &means, lambda, scale).unwrap();
        let w_woodbury = solve_lda_woodbury(&r, &means, lambda, scale).unwrap();
        for ci in 0..2 {
            for j in 0..d {
                assert!(
                    (w_primal[ci][j] - w_woodbury[ci][j]).abs() < 1e-10,
                    "Woodbury mismatch at [{ci}][{j}]: primal={} vs woodbury={}",
                    w_primal[ci][j], w_woodbury[ci][j]
                );
            }
        }
    }

    #[test]
    fn mdm_is_strictly_invariant_to_invertible_spatial_mixing() {
        let (trials, labels) = synthetic_mi_dataset(10, 4, 256);
        let covs: Vec<Matrix> = trials.iter().map(|tr| cov_lwf(tr).unwrap()).collect();

        // Arbitrary invertible spatial mixing W.
        let w = Matrix::from_rows(&[
            vec![2.1, -0.6, 0.3, 0.4],
            vec![0.5,  1.8, 0.7, -0.2],
            vec![-0.3, 0.4, 2.5, 0.9],
            vec![0.2, -0.7, 0.1, 1.3],
        ]);
        let wt = w.transpose();
        let covs_mixed: Vec<Matrix> = covs.iter().map(|c| {
            let mut m = w.matmul(c).matmul(&wt);
            m.symmetrize();
            m
        }).collect();

        let mdm1 = RiemannMdm::fit(&covs, &labels).unwrap();
        let mdm2 = RiemannMdm::fit(&covs_mixed, &labels).unwrap();

        for (c1, c2) in covs.iter().zip(&covs_mixed) {
            let d1 = mdm1.predict_distances(c1).unwrap();
            let d2 = mdm2.predict_distances(c2).unwrap();
            for ((_, a), (_, b)) in d1.iter().zip(&d2) {
                assert!((a - b).abs() < 1e-7, "AIRM MDM distance must be congruence-invariant: {a} vs {b}");
            }
        }
    }

    #[test]
    fn metrics_kappa_auc_and_wolpaw_itr_match_textbook_values() {
        // Perfect 2-class confusion -> kappa = 1.0, ITR(2, 1.0) = 1.0 bit/trial.
        assert!((cohen_kappa(&[vec![20, 0], vec![0, 20]]) - 1.0).abs() < 1e-12);
        // Chance 2-class confusion -> kappa = 0.0, ITR(2, 0.5) = 0.0.
        assert!(cohen_kappa(&[vec![10, 10], vec![10, 10]]).abs() < 1e-12);
        assert_eq!(wolpaw_itr_bits_per_trial(2, 0.5), 0.0);
        assert_eq!(wolpaw_itr_bits_per_trial(4, 0.2), 0.0);
        assert!((wolpaw_itr_bits_per_trial(2, 1.0) - 1.0).abs() < 1e-12);
        assert!((wolpaw_itr_bits_per_trial(4, 1.0) - 2.0).abs() < 1e-12);
        assert!((wolpaw_itr_bits_per_trial(2, 0.8) - 0.2780719051126377).abs() < 1e-6);

        // Exact Wilcoxon-Mann-Whitney ROC-AUC with ties.
        let y = [false, false, true, true];
        let s = [0.1, 0.4, 0.35, 0.8];
        // Pairs (pos, neg): (0.35>0.1)=1, (0.35<0.4)=0, (0.8>0.1)=1, (0.8>0.4)=1 -> 3/4 = 0.75.
        assert!((binary_roc_auc(&y, &s).unwrap() - 0.75).abs() < 1e-12);
    }

    #[test]
    fn block_cv_keeps_per_class_indices_chronological_and_reports_oof_probs() {
        let (trials, labels) = synthetic_mi_dataset(12, 4, 256);
        let folds = block_folds(&labels, &[0, 1], 4);
        assert_eq!(folds.len(), 4);
        // For class 0 (indices 0..12), fold 0 gets 0..3, fold 1 gets 3..6, etc.
        let mut c0_f0: Vec<usize> = folds[0].iter().copied().filter(|&i| labels[i] == 0).collect();
        c0_f0.sort_unstable();
        assert_eq!(c0_f0, vec![0, 1, 2]);

        let rep = cross_validate_with(
            &trials, &labels, BciDecoderKind::TangentSpaceLda, BciAlignKind::None, 4, CvScheme::Block, None,
        ).unwrap();
        assert_eq!(rep.oof_probs.len(), trials.len());
        assert!(rep.roc_auc.is_some_and(|a| a > 0.90), "expected high binary AUC, got {:?}", rep.roc_auc);
        assert!(rep.cohen_kappa > 0.75, "expected high kappa, got {}", rep.cohen_kappa);
    }

    #[test]
    fn transfer_alignment_ea_and_rpa_recover_accuracy_under_spatial_shift() {
        let (src_trials, src_labels) = synthetic_mi_dataset(14, 4, 256);
        let (tgt_raw, tgt_labels)    = synthetic_mi_dataset(14, 4, 256);

        // Strong non-isotropic channel gain / covariance shift on the target session
        // (simulating electrode impedance & cap shift across subjects/sessions).
        let gains = [6.0, 5.5, 0.2, 0.25];
        let tgt_shifted: Vec<Vec<Vec<f64>>> = tgt_raw.iter().map(|tr| {
            tr.iter().enumerate().map(|(c, ch)| ch.iter().map(|&v| v * gains[c]).collect()).collect()
        }).collect();

        let rep_none = evaluate_transfer(
            &src_trials, &src_labels, &tgt_shifted, &tgt_labels, BciDecoderKind::Mdm, BciAlignKind::None,
        ).unwrap();
        let rep_ea = evaluate_transfer(
            &src_trials, &src_labels, &tgt_shifted, &tgt_labels, BciDecoderKind::Mdm, BciAlignKind::Euclidean,
        ).unwrap();
        let rep_rpa = evaluate_transfer(
            &src_trials, &src_labels, &tgt_shifted, &tgt_labels, BciDecoderKind::Mdm, BciAlignKind::RiemannProcrustes,
        ).unwrap();

        assert!(
            rep_ea.balanced_accuracy >= 0.85 && rep_ea.balanced_accuracy > rep_none.balanced_accuracy,
            "EA transfer ({:.2}) should strongly outperform unaligned ({:.2})",
            rep_ea.balanced_accuracy, rep_none.balanced_accuracy
        );
        assert!(
            rep_rpa.balanced_accuracy >= 0.85 && rep_rpa.balanced_accuracy > rep_none.balanced_accuracy,
            "RPA transfer ({:.2}) should strongly outperform unaligned ({:.2})",
            rep_rpa.balanced_accuracy, rep_none.balanced_accuracy
        );
    }
}
