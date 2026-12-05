//! Symmetric eigendecomposition (cyclic Jacobi), generalized symmetric
//! eigendecomposition (GEVD), symmetric matrix functions (`sqrt`, `inv_sqrt`,
//! `log`, `exp`, `pow`), and Moore–Penrose pseudo-inverse.

use super::Matrix;

/// Eigendecomposition of a symmetric `n × n` matrix by the cyclic Jacobi method.
///
/// Returns `(eigenvalues, V)` sorted in **descending** order of eigenvalue
/// (`eigenvalues[0] >= eigenvalues[1] >= ...`), where column `j` of `V`
/// (`V.get(i, j)`) is the unit eigenvector for `eigenvalues[j]`, so
/// `A = V · diag(eigenvalues) · Vᵀ`.
///
/// Uses relative-scale Frobenius stopping (`1e-13 * ‖A‖_F`) so high-magnitude
/// EEG covariances (`µV²`) converge in ~8–10 sweeps instead of churning
/// round-off noise.
pub fn jacobi_eigen(a_in: &Matrix) -> (Vec<f64>, Matrix) {
    let n = a_in.rows;
    debug_assert_eq!(n, a_in.cols, "jacobi_eigen requires a square matrix");
    if n == 0 {
        return (Vec::new(), Matrix::zeros(0, 0));
    }
    if n == 1 {
        return (vec![a_in.get(0, 0)], Matrix::identity(1));
    }

    let mut a = a_in.clone();
    a.symmetrize();
    let mut v = Matrix::identity(n);

    let scale = a.frobenius_norm();
    let eps = 1e-13 * scale.max(f64::MIN_POSITIVE);
    // Skip already-converged off-diagonal entries well below the stopping threshold
    // so late sweeps don't burn O(n) column rotations on round-off noise.
    let pair_tol = (eps * 1e-3).max(1e-300);

    for _ in 0..100 {
        let mut off2 = 0.0;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a.get(p, q);
                off2 += apq * apq;
            }
        }
        if off2.sqrt() < eps { break; }

        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a.get(p, q);
                if apq.abs() <= pair_tol { continue; }
                let app = a.get(p, p);
                let aqq = a.get(q, q);
                let theta = (aqq - app) / (2.0 * apq);
                let t = if theta == 0.0 {
                    1.0
                } else {
                    theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt())
                };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;

                a.set(p, p, c * c * app - 2.0 * s * c * apq + s * s * aqq);
                a.set(q, q, s * s * app + 2.0 * s * c * apq + c * c * aqq);
                a.set(p, q, 0.0);
                a.set(q, p, 0.0);

                for i in 0..n {
                    if i != p && i != q {
                        let aip = a.get(i, p);
                        let aiq = a.get(i, q);
                        let nip = c * aip - s * aiq;
                        let niq = s * aip + c * aiq;
                        a.set(i, p, nip);
                        a.set(p, i, nip);
                        a.set(i, q, niq);
                        a.set(q, i, niq);
                    }
                    let vip = v.get(i, p);
                    let viq = v.get(i, q);
                    v.set(i, p, c * vip - s * viq);
                    v.set(i, q, s * vip + c * viq);
                }
            }
        }
    }

    // Sort eigenvalues descending and permute eigenvector columns accordingly.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| {
        a.get(j, j).partial_cmp(&a.get(i, i)).unwrap_or(std::cmp::Ordering::Equal)
    });
    let d: Vec<f64> = order.iter().map(|&j| a.get(j, j)).collect();
    let v_sorted = Matrix::from_fn(n, n, |r, c| v.get(r, order[c]));
    (d, v_sorted)
}

/// Apply scalar function `f` to the eigenvalues of symmetric matrix `a`:
/// `V · diag(f(d)) · Vᵀ`.
pub fn sym_func(a: &Matrix, f: impl Fn(f64) -> f64) -> Matrix {
    let n = a.rows;
    let (d, v) = jacobi_eigen(a);
    let fd: Vec<f64> = d.into_iter().map(f).collect();
    reconstruct_sym(&v, &fd, n)
}

/// Reconstruct `V · diag(w) · Vᵀ` (symmetric `n × n`).
pub(crate) fn reconstruct_sym(v: &Matrix, w: &[f64], n: usize) -> Matrix {
    let mut out = Matrix::zeros(n, n);
    for i in 0..n {
        for j in i..n {
            let mut s = 0.0;
            for (k, &wk) in w.iter().enumerate() {
                s += v.get(i, k) * wk * v.get(j, k);
            }
            out.set(i, j, s);
            out.set(j, i, s);
        }
    }
    out
}

/// Symmetric positive-semidefinite square root `A^(1/2)` (negative round-off
/// eigenvalues clamped to 0).
pub fn mat_sqrt_sym(a: &Matrix) -> Matrix {
    sym_func(a, |x| x.max(0.0).sqrt())
}

/// Symmetric positive-definite inverse square root `A^(−1/2)`.
/// Returns `None` if any eigenvalue is `<= tol` (not strictly PD).
pub fn mat_inv_sqrt_sym(a: &Matrix, tol: f64) -> Option<Matrix> {
    let n = a.rows;
    if !a.is_square() || n == 0 { return None; }
    let (d, v) = jacobi_eigen(a);
    if d.iter().any(|&x| !x.is_finite() || x <= tol) { return None; }
    let w: Vec<f64> = d.into_iter().map(|x| x.sqrt().recip()).collect();
    Some(reconstruct_sym(&v, &w, n))
}

/// Symmetric positive-definite matrix logarithm `log(A) = V · diag(ln d) · Vᵀ`.
/// Returns `None` if any eigenvalue is `<= 0`.
pub fn mat_log_sym(a: &Matrix) -> Option<Matrix> {
    let n = a.rows;
    if !a.is_square() || n == 0 { return None; }
    let (d, v) = jacobi_eigen(a);
    if d.iter().any(|&x| !x.is_finite() || x <= 0.0) { return None; }
    let w: Vec<f64> = d.into_iter().map(f64::ln).collect();
    Some(reconstruct_sym(&v, &w, n))
}

/// Symmetric matrix exponential `exp(A) = V · diag(exp d) · Vᵀ` (always SPD).
pub fn mat_exp_sym(a: &Matrix) -> Matrix {
    sym_func(a, f64::exp)
}

/// Symmetric positive-definite fractional power `A^p = V · diag(d^p) · Vᵀ`.
pub fn mat_pow_sym(a: &Matrix, p: f64) -> Option<Matrix> {
    let n = a.rows;
    if !a.is_square() || n == 0 { return None; }
    let (d, v) = jacobi_eigen(a);
    if d.iter().any(|&x| !x.is_finite() || x <= 0.0) { return None; }
    let w: Vec<f64> = d.into_iter().map(|x| x.powf(p)).collect();
    Some(reconstruct_sym(&v, &w, n))
}

/// Symmetric Generalized Eigendecomposition (GEVD): solves `A · W = B · W · Λ`
/// where `A` is symmetric and `B` is symmetric positive-definite.
///
/// Returns `(eigenvalues, W)` sorted **descending**, normalized so
/// `Wᵀ · B · W = I` and `Wᵀ · A · W = diag(eigenvalues)`.
///
/// If `reg > 0.0`, adds a relative ridge `reg · tr(B) / n · I` to `B` before
/// whitening for numerical stability on near-rank-deficient EEG covariances.
/// Core primitive for **ZapLine/DSS**, **FBCSP**, **xDAWN**, and **TRCA/TDCA**.
pub fn gevd(a: &Matrix, b: &Matrix, reg: f64) -> Option<(Vec<f64>, Matrix)> {
    let n = a.rows;
    if !a.is_square() || !b.is_square() || n != b.rows || n == 0 {
        return None;
    }
    let mut b_reg = b.clone();
    b_reg.symmetrize();
    if reg > 0.0 {
        let ridge = reg * (b_reg.trace().abs() / n as f64).max(1e-12);
        for i in 0..n {
            b_reg.set(i, i, b_reg.get(i, i) + ridge);
        }
    }
    let b_isq = mat_inv_sqrt_sym(&b_reg, 1e-15)?;
    let mut c = b_isq.matmul(a).matmul(&b_isq);
    c.symmetrize();
    let (evals, u) = jacobi_eigen(&c);
    let w = b_isq.matmul(&u);
    Some((evals, w))
}

/// Moore–Penrose pseudo-inverse `B⁺` (`n × m` for an `m × n` matrix `B`),
/// assembled from the eigendecomposition of `BᵀB` (no SVD needed).
pub fn pinv(b: &Matrix, tol: f64) -> Matrix {
    let (m, n) = (b.rows, b.cols);
    if m == 0 || n == 0 { return Matrix::zeros(n, m); }
    let bt = b.transpose();
    let g = bt.matmul(b);
    let (evals, w) = jacobi_eigen(&g);
    let ev_max = evals.first().copied().unwrap_or(0.0).max(0.0);
    let sigma_max = ev_max.sqrt();
    // Guard against normal-equation (BᵀB) round-off eigenvalues leaking above
    // tol²: `jacobi_eigen` stops at `1e-13 · ‖G‖_F`, so keep a 100× safety floor.
    let cut2 = (tol * sigma_max).powi(2).max(1e-11 * ev_max);

    let mut out = Matrix::zeros(n, m);
    for (i, &ev) in evals.iter().enumerate() {
        if ev <= cut2 || ev <= 0.0 { continue; }
        let inv = 1.0 / ev;
        // bw = B · wᵢ (column i of W).
        let bw: Vec<f64> = (0..m)
            .map(|r| (0..n).map(|p| b.get(r, p) * w.get(p, i)).sum())
            .collect();
        for a in 0..n {
            let wa = w.get(a, i) * inv;
            for (c, &bwc) in bw.iter().enumerate() {
                out.data[a * m + c] += wa * bwc;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: &Matrix, b: &Matrix, eps: f64) {
        assert_eq!((a.rows, a.cols), (b.rows, b.cols));
        for (i, (&x, &y)) in a.data.iter().zip(&b.data).enumerate() {
            assert!((x - y).abs() < eps, "idx {i}: {x} vs {y}");
        }
    }

    #[test]
    fn jacobi_sorts_descending_and_reconstructs() {
        let a = Matrix::from_rows(&[
            vec![4.0, 1.2, 0.3],
            vec![1.2, 3.0, -0.5],
            vec![0.3, -0.5, 2.0],
        ]);
        let (d, v) = jacobi_eigen(&a);
        assert!(d[0] >= d[1] && d[1] >= d[2]);
        approx(&v.transpose().matmul(&v), &Matrix::identity(3), 1e-12);
        approx(&v.matmul(&Matrix::diag(&d)).matmul(&v.transpose()), &a, 1e-12);
    }

    #[test]
    fn sym_log_exp_and_inv_sqrt_round_trip() {
        let a = Matrix::from_rows(&[
            vec![4.0, 1.2, 0.3],
            vec![1.2, 3.0, -0.5],
            vec![0.3, -0.5, 2.0],
        ]);
        let l = mat_log_sym(&a).unwrap();
        approx(&mat_exp_sym(&l), &a, 1e-11);

        let isq = mat_inv_sqrt_sym(&a, 1e-12).unwrap();
        approx(&isq.matmul(&a).matmul(&isq), &Matrix::identity(3), 1e-11);
    }

    #[test]
    fn gevd_satisfies_defining_equations() {
        let a = Matrix::from_rows(&[
            vec![5.0, 1.0, 0.4],
            vec![1.0, 2.0, -0.3],
            vec![0.4, -0.3, 3.5],
        ]);
        let b = Matrix::from_rows(&[
            vec![3.0, 0.5, 0.2],
            vec![0.5, 4.0, -0.6],
            vec![0.2, -0.6, 2.5],
        ]);
        let (evals, w) = gevd(&a, &b, 0.0).unwrap();
        assert!(evals[0] >= evals[1] && evals[1] >= evals[2]);
        // Wᵀ B W = I
        approx(&w.transpose().matmul(&b).matmul(&w), &Matrix::identity(3), 1e-11);
        // Wᵀ A W = diag(evals)
        approx(&w.transpose().matmul(&a).matmul(&w), &Matrix::diag(&evals), 1e-11);
        // A W = B W Λ
        approx(&a.matmul(&w), &b.matmul(&w).matmul(&Matrix::diag(&evals)), 1e-11);
    }

    #[test]
    fn pinv_rank_deficient_duplicate_rows_stays_bounded() {
        // Duplicate rows + high dynamic range -> strictly rank-deficient Gram matrix.
        // Calling with an aggressive tol=1e-10 must still respect the 1e-11 Gram floor
        // and never invert spurious nullspace round-off eigenvalues.
        let m = Matrix::from_rows(&[
            vec![100.0,  20.0,  -5.0,  1.0],
            vec![  2.0,  50.0,  10.0, -3.0],
            vec![100.0,  20.0,  -5.0,  1.0], // exact duplicate of row 0
            vec![102.0,  70.0,   5.0, -2.0], // row 0 + row 1
        ]);
        let p = pinv(&m, 1e-10);
        assert!(p.is_finite(), "pinv produced non-finite entries");
        assert!(p.frobenius_norm() < 10.0, "pinv blew up: ‖P‖_F = {}", p.frobenius_norm());
        let mpm = m.matmul(&p).matmul(&m);
        approx(&mpm, &m, 1e-6);
    }
}
