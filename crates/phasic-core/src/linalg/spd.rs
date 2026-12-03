//! Symmetric Positive-Definite (SPD) covariance estimation and Riemannian
//! manifold geometry (Ledoit & Wolf 2004; Barachant et al. 2012; Congedo et al.
//! 2017; `pyRiemann` parity).
//!
//! All manifold operations use the **Affine-Invariant Riemannian Metric (AIRM)**
//! on `SPD(C)`:
//! - Geodesic distance: `δ_R(A, B) = ‖log(A^(−1/2) B A^(−1/2))‖_F`
//! - Fréchet / Karcher geometric mean: `M = argmin_M Σ wₖ δ_R(M, Aₖ)²`
//! - Tangent space map at `M`: `s = upper_√2(log(M^(−1/2) Σ M^(−1/2)))`
//!   satisfying `‖s‖₂ = δ_R(Σ, M)` identically.

use rayon::prelude::*;
use super::eigen::{jacobi_eigen, mat_exp_sym, mat_inv_sqrt_sym, mat_log_sym, mat_sqrt_sym, reconstruct_sym};
use super::Matrix;

/// Unbiased sample covariance `(1 / (T − 1)) · X_c X_cᵀ` for `C` channels of
/// equal length `T >= 2` (each channel is mean-centered).
pub fn sample_cov(channels: &[Vec<f64>]) -> Option<Matrix> {
    let c = channels.len();
    let t = channels.first().map_or(0, Vec::len);
    if c == 0 || t < 2 || channels.iter().any(|ch| ch.len() != t) {
        return None;
    }
    let means: Vec<f64> = channels.iter().map(|ch| ch.iter().sum::<f64>() / t as f64).collect();
    let inv = 1.0 / (t - 1) as f64;
    let mut cov = Matrix::zeros(c, c);
    for i in 0..c {
        let mi = means[i];
        for j in i..c {
            let mj = means[j];
            let s: f64 = channels[i].iter().zip(&channels[j])
                .map(|(&a, &b)| (a - mi) * (b - mj))
                .sum::<f64>() * inv;
            cov.set(i, j, s);
            cov.set(j, i, s);
        }
    }
    Some(cov)
}

/// Ledoit–Wolf (2004) analytical shrinkage covariance estimator — matches
/// `sklearn.covariance.LedoitWolf` and `pyRiemann.estimation.Covariances(estimator='lwf')`.
///
/// Shrinks the MLE sample covariance `S = (1/T) X_c X_cᵀ` toward the scaled
/// identity target `μ·I` (`μ = tr(S) / C`) with analytically optimal shrinkage
/// intensity `α ∈ [0, 1]`, guaranteeing a well-conditioned SPD covariance even
/// on short BCI windows (`T ~ C`).
///
/// Computed in `O(C²·T)` with zero per-sample outer-product allocations via the
/// exact identity `Σ_t ‖x_t x_tᵀ − S‖_F² = Σ_t ‖x_t‖₂⁴ − T·‖S‖_F²`.
pub fn cov_lwf(channels: &[Vec<f64>]) -> Option<Matrix> {
    let c = channels.len();
    let t = channels.first().map_or(0, Vec::len);
    if c == 0 || t < 2 || channels.iter().any(|ch| ch.len() != t) {
        return None;
    }
    let cf = c as f64;
    let tf = t as f64;

    // Mean-center into contiguous per-channel buffers.
    let centered: Vec<Vec<f64>> = channels.iter().map(|ch| {
        let m = ch.iter().sum::<f64>() / tf;
        ch.iter().map(|&v| v - m).collect()
    }).collect();

    // MLE sample covariance S = (1/T) X_c X_cᵀ.
    let mut s = Matrix::zeros(c, c);
    for i in 0..c {
        for j in i..c {
            let val: f64 = centered[i].iter().zip(&centered[j])
                .map(|(&a, &b)| a * b)
                .sum::<f64>() / tf;
            s.set(i, j, val);
            s.set(j, i, val);
        }
    }

    let mu = s.trace() / cf;
    // δ² = (1/C) ‖S − μI‖_F²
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

    // If S is already proportional to I (δ² ≈ 0), return μI directly.
    if delta2 <= 1e-30 {
        return Some(Matrix::diag(&vec![mu.max(1e-12); c]));
    }

    // Exact O(C·T) identity for β² = (1 / (C·T²)) Σ_t ‖x_t x_tᵀ − S‖_F².
    let mut sum_norm4 = 0.0;
    for sample in 0..t {
        let mut n2 = 0.0;
        for ch in &centered {
            let v = ch[sample];
            n2 += v * v;
        }
        sum_norm4 += n2 * n2;
    }
    let beta2 = ((sum_norm4 - tf * s_frob2) / (cf * tf * tf)).max(0.0);
    let alpha = (beta2 / delta2).clamp(0.0, 1.0);

    // Σ̂ = (1 − α) S + α μ I
    let mut out = s.scale(1.0 - alpha);
    let diag_add = alpha * mu;
    for i in 0..c {
        out.set(i, i, out.get(i, i) + diag_add);
    }
    Some(out)
}

/// Affine-Invariant Riemannian Metric (AIRM) geodesic distance on `SPD(C)`:
/// `δ_R(A, B) = ‖log(A^(−1/2) B A^(−1/2))‖_F = √(Σᵢ (ln λᵢ)²)`.
///
/// Invariant to congruence (`W A Wᵀ, W B Wᵀ`) and matrix inversion (`A⁻¹, B⁻¹`).
pub fn riemann_distance(a: &Matrix, b: &Matrix) -> Option<f64> {
    if !a.is_square() || a.rows != b.rows || a.cols != b.cols || a.is_empty() {
        return None;
    }
    let a_isq = mat_inv_sqrt_sym(a, 1e-15)?;
    riemann_distance_prewhitened(b, &a_isq)
}

/// AIRM geodesic distance using a precomputed `a_inv_sqrt = A^(−1/2)`:
/// `δ_R(A, B) = ‖log(A^(−1/2) B A^(−1/2))‖_F`.  Saves an eigendecomposition when
/// scoring many trials against fixed class prototypes.
pub fn riemann_distance_prewhitened(b: &Matrix, a_inv_sqrt: &Matrix) -> Option<f64> {
    if !a_inv_sqrt.is_square() || a_inv_sqrt.rows != b.rows || a_inv_sqrt.cols != b.cols || a_inv_sqrt.is_empty() {
        return None;
    }
    let mut m = a_inv_sqrt.matmul(b).matmul(a_inv_sqrt);
    m.symmetrize();
    let (evals, _) = jacobi_eigen(&m);
    if evals.iter().any(|&x| !x.is_finite() || x <= 0.0) {
        return None;
    }
    let sum_sq: f64 = evals.iter().map(|&x| { let lx = x.ln(); lx * lx }).sum();
    Some(sum_sq.sqrt())
}

/// Riemannian Fréchet / Karcher geometric mean of a set of SPD matrices
/// (matching `pyRiemann.utils.mean.mean_riemann`).
///
/// Uses Riemannian gradient descent on `SPD(C)` starting from the weighted
/// Euclidean mean, converging typically within 8–12 iterations to `tol = 1e-10`.
pub fn karcher_mean(
    mats:     &[Matrix],
    weights:  Option<&[f64]>,
    tol:      f64,
    max_iter: usize,
) -> Option<Matrix> {
    if mats.is_empty() { return None; }
    let n = mats[0].rows;
    if n == 0 || mats.iter().any(|m| m.rows != n || m.cols != n) {
        return None;
    }

    let w: Vec<f64> = match weights {
        Some(ws) => {
            if ws.len() != mats.len() || ws.iter().any(|&v| !v.is_finite() || v < 0.0) {
                return None;
            }
            let sum: f64 = ws.iter().sum();
            if sum <= 0.0 { return None; }
            ws.iter().map(|&v| v / sum).collect()
        }
        None => vec![1.0 / mats.len() as f64; mats.len()],
    };

    if mats.len() == 1 {
        let mut m = mats[0].clone();
        m.symmetrize();
        return Some(m);
    }

    // Initialize at weighted Euclidean mean.
    let mut mean = Matrix::zeros(n, n);
    for (mat, &wk) in mats.iter().zip(&w) {
        for (dst, &src) in mean.data.iter_mut().zip(&mat.data) {
            *dst += wk * src;
        }
    }
    mean.symmetrize();

    let mut prev_crit = f64::INFINITY;
    for _ in 0..max_iter.max(1) {
        // Compute M^(1/2) and M^(−1/2) from a single eigendecomposition of `mean`.
        let (evals, v) = jacobi_eigen(&mean);
        let dmax = evals.iter().copied().fold(0.0f64, f64::max);
        if !dmax.is_finite() || dmax <= 0.0 {
            return None;
        }
        let cutoff = dmax * 1e-15;
        let mut sq_w  = Vec::with_capacity(n);
        let mut isq_w = Vec::with_capacity(n);
        for &e in &evals {
            if !e.is_finite() || e <= cutoff {
                return None;
            }
            let s = e.sqrt();
            sq_w.push(s);
            isq_w.push(1.0 / s);
        }
        let m_sq  = reconstruct_sym(&v, &sq_w, n);
        let m_isq = reconstruct_sym(&v, &isq_w, n);

        // Evaluate per-trial whitened matrix logs in parallel.
        let logs: Option<Vec<(f64, Matrix)>> = mats.par_iter().zip(&w)
            .filter(|&(_, &wk)| wk != 0.0)
            .map(|(mat, &wk)| {
                let mut whitened = m_isq.matmul(mat).matmul(&m_isq);
                whitened.symmetrize();
                mat_log_sym(&whitened).map(|lw| (wk, lw))
            })
            .collect();
        let logs = logs?;

        let mut j = Matrix::zeros(n, n);
        for (wk, log_w) in &logs {
            for (dst, &src) in j.data.iter_mut().zip(&log_w.data) {
                *dst += wk * src;
            }
        }
        j.symmetrize();

        let crit = j.frobenius_norm();
        let exp_j = mat_exp_sym(&j);
        mean = m_sq.matmul(&exp_j).matmul(&m_sq);
        mean.symmetrize();

        if crit < tol || (prev_crit - crit).abs() < 1e-15 {
            break;
        }
        prev_crit = crit;
    }
    Some(mean)
}

/// Project an SPD matrix `cov` into the Euclidean tangent space at reference
/// point `ref_mean` (Barachant et al. 2012; `pyRiemann.utils.tangentspace.tangent_space`).
///
/// Off-diagonal entries are multiplied by `√2` so that the Euclidean `L₂` norm
/// of the returned vector of length `C(C+1)/2` equals the exact Riemannian
/// geodesic distance `δ_R(cov, ref_mean)`.
pub fn tangent_space_log(cov: &Matrix, ref_mean: &Matrix) -> Option<Vec<f64>> {
    let n = ref_mean.rows;
    if !ref_mean.is_square() || cov.rows != n || cov.cols != n || n == 0 {
        return None;
    }
    let m_isq = mat_inv_sqrt_sym(ref_mean, 1e-15)?;
    tangent_space_log_prewhitened(cov, &m_isq)
}

/// Tangent space projection using a precomputed `ref_inv_sqrt = ref_mean^(−1/2)`.
/// Identical to [`tangent_space_log`] without repeating the reference eigendecomposition.
pub fn tangent_space_log_prewhitened(cov: &Matrix, ref_inv_sqrt: &Matrix) -> Option<Vec<f64>> {
    let n = ref_inv_sqrt.rows;
    if !ref_inv_sqrt.is_square() || cov.rows != n || cov.cols != n || n == 0 {
        return None;
    }
    let mut whitened = ref_inv_sqrt.matmul(cov).matmul(ref_inv_sqrt);
    whitened.symmetrize();
    let s = mat_log_sym(&whitened)?;

    let sqrt2 = std::f64::consts::SQRT_2;
    let mut vec = Vec::with_capacity(n * (n + 1) / 2);
    for i in 0..n {
        vec.push(s.get(i, i));
        for j in (i + 1)..n {
            vec.push(s.get(i, j) * sqrt2);
        }
    }
    Some(vec)
}

/// Inverse tangent space map (`Exp_M`): maps a tangent vector of length
/// `C(C+1)/2` back onto the SPD manifold `SPD(C)` around `ref_mean`.
pub fn tangent_space_exp(vec: &[f64], ref_mean: &Matrix) -> Option<Matrix> {
    let n = ref_mean.rows;
    if !ref_mean.is_square() || n == 0 || vec.len() != n * (n + 1) / 2 {
        return None;
    }
    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
    let mut s = Matrix::zeros(n, n);
    let mut idx = 0;
    for i in 0..n {
        s.set(i, i, vec[idx]);
        idx += 1;
        for j in (i + 1)..n {
            let v = vec[idx] * inv_sqrt2;
            s.set(i, j, v);
            s.set(j, i, v);
            idx += 1;
        }
    }
    let m_sq = mat_sqrt_sym(ref_mean);
    let exp_s = mat_exp_sym(&s);
    let mut out = m_sq.matmul(&exp_s).matmul(&m_sq);
    out.symmetrize();
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_mats() -> Vec<Matrix> {
        vec![
            Matrix::from_rows(&[
                vec![4.0, 1.2, 0.3],
                vec![1.2, 3.0, -0.5],
                vec![0.3, -0.5, 2.0],
            ]),
            Matrix::from_rows(&[
                vec![2.5, -0.6, 0.4],
                vec![-0.6, 5.0, 0.8],
                vec![0.4, 0.8, 3.5],
            ]),
            Matrix::from_rows(&[
                vec![3.0, 0.5, -0.7],
                vec![0.5, 2.2, 0.2],
                vec![-0.7, 0.2, 4.5],
            ]),
        ]
    }

    /// Frozen external oracle computed in Python NumPy (`pyRiemann` formulas)
    /// verifying AIRM distance, Karcher mean, and tangent space projection!
    #[test]
    fn riemannian_primitives_match_python_oracle() {
        let mats = test_mats();

        // 1. AIRM geodesic distance A1 <-> A2
        let d12 = riemann_distance(&mats[0], &mats[1]).unwrap();
        assert!((d12 - 1.380718670807).abs() < 1e-10, "d12 = {d12}");
        // Symmetry & zero self-distance.
        let d21 = riemann_distance(&mats[1], &mats[0]).unwrap();
        assert!((d12 - d21).abs() < 1e-12);
        assert!(riemann_distance(&mats[0], &mats[0]).unwrap() < 1e-12);

        // Affine invariance: δ_R(W A Wᵀ, W B Wᵀ) == δ_R(A, B) for any invertible W!
        let w = Matrix::from_rows(&[
            vec![1.5, -0.4, 0.8],
            vec![0.3, 2.1, -0.5],
            vec![-0.7, 0.6, 1.2],
        ]);
        let wt = w.transpose();
        let wa1 = w.matmul(&mats[0]).matmul(&wt);
        let wa2 = w.matmul(&mats[1]).matmul(&wt);
        let dw = riemann_distance(&wa1, &wa2).unwrap();
        assert!((dw - d12).abs() < 1e-10, "affine invariance violated: {dw} vs {d12}");

        // 2. Karcher mean of [A1, A2, A3]
        let mean = karcher_mean(&mats, None, 1e-12, 50).unwrap();
        let want_mean = Matrix::from_rows(&[
            vec![2.9992974352, 0.3917352600, 0.1057014955],
            vec![0.3917352600, 3.0631651383, 0.0548893377],
            vec![0.1057014955, 0.0548893377, 3.0620293914],
        ]);
        for (i, (&g, &e)) in mean.data.iter().zip(&want_mean.data).enumerate() {
            assert!((g - e).abs() < 1e-8, "karcher[{i}]: {g} vs {e}");
        }

        // 3. Tangent space projection of A1 at M + exact round-trip via Exp_M
        let ts = tangent_space_log(&mats[0], &mean).unwrap();
        let want_ts = [
            0.2327116451, 0.3462868312, 0.1584685070,
            -0.1132776015, -0.3677855401, -0.4681925856,
        ];
        for (i, (&g, &e)) in ts.iter().zip(&want_ts).enumerate() {
            assert!((g - e).abs() < 1e-8, "ts[{i}]: {g} vs {e}");
        }
        // Euclidean norm in tangent space equals exact geodesic distance δ_R(A1, M)!
        let ts_norm = ts.iter().map(|v| v * v).sum::<f64>().sqrt();
        let d_m = riemann_distance(&mats[0], &mean).unwrap();
        assert!((ts_norm - d_m).abs() < 1e-11, "‖ts‖ = {ts_norm} vs δ_R = {d_m}");

        // Exp_M(Log_M(A1)) == A1
        let back = tangent_space_exp(&ts, &mean).unwrap();
        for (i, (&g, &e)) in back.data.iter().zip(&mats[0].data).enumerate() {
            assert!((g - e).abs() < 1e-10, "exp(log)[{i}]: {g} vs {e}");
        }
    }

    /// Ledoit–Wolf shrinkage yields strictly positive-definite covariance even
    /// when `T < C` (rank-deficient sample covariance!).
    #[test]
    fn ledoit_wolf_regularizes_rank_deficient_windows() {
        // 8 channels, only 5 samples ⇒ sample_cov has rank ≤ 4 (singular!),
        // but Ledoit–Wolf shrinks cleanly toward μ·I and is strictly SPD!
        let channels: Vec<Vec<f64>> = (0..8)
            .map(|c| (0..5).map(|t| ((c * 3 + t * 7) as f64 * 0.6).sin()).collect())
            .collect();
        let cov = cov_lwf(&channels).unwrap();
        assert!(cov.cholesky().is_some(), "LWF covariance must be strictly SPD");
        let (evals, _) = jacobi_eigen(&cov);
        assert!(evals.iter().all(|&e| e > 0.0), "all eigenvalues must be > 0: {evals:?}");
    }
}
