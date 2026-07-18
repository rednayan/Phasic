//! Tiny dense linear algebra for ASR: a symmetric eigendecomposition and the
//! handful of operations derived from it — general matrix product / transpose, a
//! symmetric matrix square-root, and a Moore-Penrose pseudo-inverse.
//!
//! Hand-rolled on `Vec<Vec<f64>>` per the repo convention (mirroring the tiny
//! solvers in [`crate::interp::spline`] and [`crate::ica::fastica`]); no external
//! linear-algebra crate.  Everything is built on one primitive — the cyclic
//! Jacobi eigensolver — so even the pseudo-inverse needs **no SVD**: `pinv(B)` is
//! assembled from the eigendecomposition of `BᵀB`.

/// A dense matrix as rows.
pub type Mat = Vec<Vec<f64>>;

/// The `n×n` identity.
pub fn identity(n: usize) -> Mat {
    (0..n).map(|i| (0..n).map(|j| if i == j { 1.0 } else { 0.0 }).collect()).collect()
}

/// Transpose of an `r×c` matrix (→ `c×r`).  Empty in ⇒ empty out.
pub fn transpose(a: &[Vec<f64>]) -> Mat {
    if a.is_empty() { return Vec::new(); }
    let (r, c) = (a.len(), a[0].len());
    (0..c).map(|j| (0..r).map(|i| a[i][j]).collect()).collect()
}

/// General matrix product `C = A·B` for an `m×k` `a` and a `k×n` `b` (→ `m×n`).
pub fn matmul(a: &[Vec<f64>], b: &[Vec<f64>]) -> Mat {
    let m = a.len();
    if m == 0 { return Vec::new(); }
    let k = a[0].len();
    let n = if b.is_empty() { 0 } else { b[0].len() };
    (0..m).map(|i| {
        (0..n).map(|j| (0..k).map(|p| a[i][p] * b[p][j]).sum()).collect()
    }).collect()
}

/// Eigendecomposition of a small symmetric matrix by the cyclic Jacobi method.
/// Returns `(eigenvalues, V)` where column `j` of `V` (i.e. `V[·][j]`) is the
/// eigenvector for `eigenvalues[j]`, so `A = V·diag(eigenvalues)·Vᵀ`.  Ported from
/// [`crate::ica::fastica`] — robust and dependency-free on the small (channel-count)
/// matrices ASR works with.
pub fn jacobi_eigen(a_in: &[Vec<f64>]) -> (Vec<f64>, Mat) {
    let n = a_in.len();
    let mut a: Mat = a_in.to_vec();
    let mut v = identity(n);
    if n == 1 { return (vec![a[0][0]], v); }

    // Convergence is measured *relative to the matrix scale*, not against an absolute
    // floor.  Jacobi preserves the Frobenius norm, so the off-diagonal norm can only fall
    // to ~`ε·‖A‖` before it's pure round-off — for a matrix whose entries are µV² (1e2–1e4,
    // as EEG covariance is) that plateau sits around 1e-11, far above any fixed `1e-14`.
    // An absolute test never trips there, so every call ran all 100 sweeps (~10× the ~8–10
    // it actually needs); at two eigensolves per `window_recon` that dominated live ASR.
    // The converged eigenvectors are identical either way — the extra sweeps only churned
    // floating-point noise.
    let scale: f64 = a.iter().flatten().map(|x| x * x).sum::<f64>().sqrt();
    let eps = 1e-13 * scale.max(f64::MIN_POSITIVE);

    for _ in 0..100 {
        // Largest remaining off-diagonal magnitude — stop once negligible vs the scale.
        let off: f64 = (0..n).flat_map(|p| (p + 1..n).map(move |q| (p, q)))
            .map(|(p, q)| a[p][q] * a[p][q]).sum::<f64>().sqrt();
        if off < eps { break; }

        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p][q];
                if apq.abs() < 1e-300 { continue; }
                let theta = (a[q][q] - a[p][p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;

                let (app, aqq) = (a[p][p], a[q][q]);
                a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
                a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
                a[p][q] = 0.0;
                a[q][p] = 0.0;
                for i in 0..n {
                    if i != p && i != q {
                        let aip = a[i][p];
                        let aiq = a[i][q];
                        a[i][p] = c * aip - s * aiq;
                        a[p][i] = a[i][p];
                        a[i][q] = s * aip + c * aiq;
                        a[q][i] = a[i][q];
                    }
                    let vip = v[i][p];
                    let viq = v[i][q];
                    v[i][p] = c * vip - s * viq;
                    v[i][q] = s * vip + c * viq;
                }
            }
        }
    }
    let d: Vec<f64> = (0..n).map(|i| a[i][i]).collect();
    (d, v)
}

/// Symmetric positive-semidefinite matrix square-root: for `A = V·diag(d)·Vᵀ`,
/// returns `V·diag(√d)·Vᵀ` (negative eigenvalues, from round-off, clamped to 0).
/// Used to form the ASR mixing matrix `M = sqrtm(cov)`.
pub fn sqrtm_sym(a: &[Vec<f64>]) -> Mat {
    let n = a.len();
    let (d, v) = jacobi_eigen(a);
    (0..n).map(|i| {
        (0..n).map(|j| (0..n).map(|k| v[i][k] * d[k].max(0.0).sqrt() * v[j][k]).sum()).collect()
    }).collect()
}

/// Moore-Penrose pseudo-inverse of an `m×n` matrix `b` (→ `n×m`), assembled from
/// the eigendecomposition of the symmetric `BᵀB` — no SVD required.  With right
/// singular vectors `wᵢ` and singular values `σᵢ` (so `BᵀB·wᵢ = σᵢ²·wᵢ`),
/// `B⁺ = Σ_{σᵢ > tol·σ_max} wᵢ·(B·wᵢ)ᵀ / σᵢ²`.  Directions below the relative
/// tolerance are dropped, so a rank-deficient `b` is handled gracefully.
pub fn pinv(b: &[Vec<f64>], tol: f64) -> Mat {
    let m = b.len();
    if m == 0 { return Vec::new(); }
    let n = b[0].len();
    let bt = transpose(b);
    let g = matmul(&bt, b);              // BᵀB, n×n symmetric PSD
    let (evals, w) = jacobi_eigen(&g);   // g = W·diag(σ²)·Wᵀ
    let sigma_max = evals.iter().cloned().fold(0.0f64, f64::max).max(0.0).sqrt();
    let cut2 = (tol * sigma_max).powi(2);

    let mut out = vec![vec![0.0; m]; n];
    for i in 0..n {
        let ev = evals[i];               // σᵢ²
        if ev <= cut2 || ev <= 0.0 { continue; }
        // B·wᵢ  (wᵢ = column i of W).
        let bw: Vec<f64> = (0..m).map(|r| (0..n).map(|p| b[r][p] * w[p][i]).sum()).collect();
        let inv = 1.0 / ev;
        for a in 0..n {
            let wa = w[a][i];
            for (c, &bwc) in bw.iter().enumerate() {
                out[a][c] += wa * bwc * inv;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: &[Vec<f64>], b: &[Vec<f64>], eps: f64) {
        assert_eq!(a.len(), b.len());
        for (ra, rb) in a.iter().zip(b) {
            assert_eq!(ra.len(), rb.len());
            for (&x, &y) in ra.iter().zip(rb) {
                assert!((x - y).abs() < eps, "{x} vs {y}");
            }
        }
    }

    /// `sqrtm_sym(A)² = A` for a symmetric positive-definite matrix.
    #[test]
    fn sqrtm_squares_back() {
        let a = vec![
            vec![4.0, 1.0, 0.5],
            vec![1.0, 3.0, 0.2],
            vec![0.5, 0.2, 2.0],
        ];
        let r = sqrtm_sym(&a);
        approx(&matmul(&r, &r), &a, 1e-9);
    }

    /// Full-rank inverse: `B·pinv(B) = I`.
    #[test]
    fn pinv_full_rank() {
        let b = vec![
            vec![2.0, 0.0, 1.0],
            vec![1.0, 1.0, 0.0],
            vec![0.0, 1.0, 2.0],
        ];
        approx(&matmul(&b, &pinv(&b, 1e-10)), &identity(3), 1e-8);
    }

    /// Rank-deficient pseudo-inverse satisfies the defining identity `B·B⁺·B = B`.
    #[test]
    fn pinv_rank_deficient_round_trips() {
        // Row 2 = row 0 + row 1 ⇒ rank 2.
        let b = vec![
            vec![1.0, 2.0, 0.0],
            vec![0.0, 1.0, 1.0],
            vec![1.0, 3.0, 1.0],
        ];
        let p = pinv(&b, 1e-8);
        let bpb = matmul(&matmul(&b, &p), &b);
        approx(&bpb, &b, 1e-6);
    }
}
