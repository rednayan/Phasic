//! Thin `Vec<Vec<f64>>` compatibility adapter over [`crate::linalg`] so ASR's
//! existing call sites share the single flat-contiguous linear algebra kernel
//! in `phasic-core` with zero duplicated eigensolvers.

use crate::linalg::{self, Matrix};

/// A dense matrix as rows.
pub type Mat = Vec<Vec<f64>>;

/// The `n×n` identity.
pub fn identity(n: usize) -> Mat {
    Matrix::identity(n).to_rows()
}

/// Transpose of an `r×c` matrix (→ `c×r`).  Empty in ⇒ empty out.
pub fn transpose(a: &[Vec<f64>]) -> Mat {
    Matrix::from_rows(a).transpose().to_rows()
}

/// General matrix product `C = A·B` for an `m×k` `a` and a `k×n` `b` (→ `m×n`).
pub fn matmul(a: &[Vec<f64>], b: &[Vec<f64>]) -> Mat {
    if a.is_empty() { return Vec::new(); }
    Matrix::from_rows(a).matmul(&Matrix::from_rows(b)).to_rows()
}

/// Eigendecomposition of a small symmetric matrix by the cyclic Jacobi method,
/// delegated to [`crate::linalg::jacobi_eigen`].
pub fn jacobi_eigen(a_in: &[Vec<f64>]) -> (Vec<f64>, Mat) {
    let (d, v) = linalg::jacobi_eigen(&Matrix::from_rows(a_in));
    (d, v.to_rows())
}

/// Symmetric positive-semidefinite matrix square-root `A^(1/2)`.
pub fn sqrtm_sym(a: &[Vec<f64>]) -> Mat {
    linalg::mat_sqrt_sym(&Matrix::from_rows(a)).to_rows()
}

/// Moore-Penrose pseudo-inverse of an `m×n` matrix `b` (→ `n×m`).
pub fn pinv(b: &[Vec<f64>], tol: f64) -> Mat {
    if b.is_empty() { return Vec::new(); }
    linalg::pinv(&Matrix::from_rows(b), tol).to_rows()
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

    #[test]
    fn pinv_full_rank() {
        let b = vec![
            vec![2.0, 0.0, 1.0],
            vec![1.0, 1.0, 0.0],
            vec![0.0, 1.0, 2.0],
        ];
        approx(&matmul(&b, &pinv(&b, 1e-10)), &identity(3), 1e-8);
    }

    #[test]
    fn pinv_rank_deficient_round_trips() {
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
