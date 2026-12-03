//! Shared small dense linear algebra, symmetric eigensolvers, GEVD, and
//! Symmetric Positive-Definite (SPD) Riemannian geometry.
//!
//! Zero external linear-algebra crates — compiles identically on native desktop
//! and `wasm32`.  Matrices are stored flat in row-major order ([`Matrix`]) for
//! cache locality in real-time BCI and streaming DSP loops, with zero-friction
//! `from_rows` / `to_rows` adapters for legacy `Vec<Vec<f64>>` callers.
//!
//! Powers ASR, FastICA, ZapLine/DSS, sLORETA/eLORETA, Riemannian MDM & Tangent
//! Space Mapping, FBCSP, xDAWN, FBCCA/TRCA/TDCA, rASR, and Euclidean Alignment.

pub mod eigen;
pub mod spd;

pub use eigen::{
    gevd, jacobi_eigen, mat_exp_sym, mat_inv_sqrt_sym, mat_log_sym, mat_pow_sym, mat_sqrt_sym,
    pinv, sym_func,
};
pub use spd::{
    cov_lwf, karcher_mean, riemann_distance, riemann_distance_prewhitened, sample_cov,
    tangent_space_exp, tangent_space_log, tangent_space_log_prewhitened,
};

/// A dense `rows × cols` matrix stored flat in row-major order.
#[derive(Clone, Debug, PartialEq)]
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
}

impl Matrix {
    /// All-zero `rows × cols` matrix.
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self { rows, cols, data: vec![0.0; rows * cols] }
    }

    /// `n × n` identity matrix.
    pub fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n { m.data[i * n + i] = 1.0; }
        m
    }

    /// Diagonal matrix from `diag`.
    pub fn diag(diag: &[f64]) -> Self {
        let n = diag.len();
        let mut m = Self::zeros(n, n);
        for (i, &v) in diag.iter().enumerate() { m.data[i * n + i] = v; }
        m
    }

    /// Construct from a closure `f(row, col)`.
    pub fn from_fn(rows: usize, cols: usize, mut f: impl FnMut(usize, usize) -> f64) -> Self {
        let mut data = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            for c in 0..cols {
                data.push(f(r, c));
            }
        }
        Self { rows, cols, data }
    }

    /// Build from row-major `Vec<Vec<f64>>` slices (empty input → `0 × 0`).
    pub fn from_rows(rows: &[Vec<f64>]) -> Self {
        let r = rows.len();
        let c = rows.first().map_or(0, Vec::len);
        let mut data = Vec::with_capacity(r * c);
        for row in rows {
            data.extend_from_slice(&row[..c.min(row.len())]);
            if row.len() < c {
                data.resize(data.len() + (c - row.len()), 0.0);
            }
        }
        Self { rows: r, cols: c, data }
    }

    /// Convert to row-major `Vec<Vec<f64>>`.
    pub fn to_rows(&self) -> Vec<Vec<f64>> {
        (0..self.rows)
            .map(|r| self.data[r * self.cols..(r + 1) * self.cols].to_vec())
            .collect()
    }

    #[inline]
    pub fn is_empty(&self) -> bool { self.rows == 0 || self.cols == 0 }

    #[inline]
    pub fn is_square(&self) -> bool { self.rows == self.cols }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> f64 { self.data[r * self.cols + c] }

    #[inline]
    pub fn set(&mut self, r: usize, c: usize, v: f64) { self.data[r * self.cols + c] = v; }

    #[inline]
    pub fn row(&self, r: usize) -> &[f64] { &self.data[r * self.cols..(r + 1) * self.cols] }

    #[inline]
    pub fn row_mut(&mut self, r: usize) -> &mut [f64] { &mut self.data[r * self.cols..(r + 1) * self.cols] }

    pub fn is_finite(&self) -> bool { self.data.iter().all(|v| v.is_finite()) }

    pub fn trace(&self) -> f64 {
        let n = self.rows.min(self.cols);
        (0..n).map(|i| self.get(i, i)).sum()
    }

    pub fn frobenius_norm(&self) -> f64 {
        self.data.iter().map(|&v| v * v).sum::<f64>().sqrt()
    }

    /// Enforce exact symmetry `0.5 * (A + Aᵀ)` in place (square matrices).
    pub fn symmetrize(&mut self) {
        let n = self.rows.min(self.cols);
        for i in 0..n {
            for j in (i + 1)..n {
                let m = 0.5 * (self.get(i, j) + self.get(j, i));
                self.set(i, j, m);
                self.set(j, i, m);
            }
        }
    }

    /// Matrix transpose `Aᵀ` (`cols × rows`).
    pub fn transpose(&self) -> Self {
        let mut out = Self::zeros(self.cols, self.rows);
        for r in 0..self.rows {
            for c in 0..self.cols {
                out.data[c * self.rows + r] = self.data[r * self.cols + c];
            }
        }
        out
    }

    /// General matrix product `C = self · rhs` (`self.rows × rhs.cols`).
    pub fn matmul(&self, rhs: &Self) -> Self {
        let (m, k, n) = (self.rows, self.cols, rhs.cols);
        debug_assert_eq!(k, rhs.rows, "matmul inner dimension mismatch: {k} vs {}", rhs.rows);
        let mut out = Self::zeros(m, n);
        // i-p-j loop order keeps both `out` and `rhs` access strictly sequential!
        for i in 0..m {
            let a_row = self.row(i);
            let c_row = out.row_mut(i);
            for (p, &aip) in a_row.iter().enumerate().take(k.min(rhs.rows)) {
                if aip == 0.0 { continue; }
                let b_row = rhs.row(p);
                for (c_ij, &b_pj) in c_row.iter_mut().zip(b_row) {
                    *c_ij += aip * b_pj;
                }
            }
        }
        out
    }

    /// Matrix-vector product `y = self · x`.
    pub fn mul_vec(&self, x: &[f64]) -> Vec<f64> {
        let k = self.cols.min(x.len());
        (0..self.rows)
            .map(|r| self.row(r)[..k].iter().zip(&x[..k]).map(|(&a, &b)| a * b).sum())
            .collect()
    }

    /// Element-wise `self + rhs`.
    pub fn add(&self, rhs: &Self) -> Self {
        debug_assert_eq!((self.rows, self.cols), (rhs.rows, rhs.cols));
        Self {
            rows: self.rows,
            cols: self.cols,
            data: self.data.iter().zip(&rhs.data).map(|(&a, &b)| a + b).collect(),
        }
    }

    /// Element-wise `self - rhs`.
    pub fn sub(&self, rhs: &Self) -> Self {
        debug_assert_eq!((self.rows, self.cols), (rhs.rows, rhs.cols));
        Self {
            rows: self.rows,
            cols: self.cols,
            data: self.data.iter().zip(&rhs.data).map(|(&a, &b)| a - b).collect(),
        }
    }

    /// Scalar multiply `s · self`.
    pub fn scale(&self, s: f64) -> Self {
        Self {
            rows: self.rows,
            cols: self.cols,
            data: self.data.iter().map(|&a| a * s).collect(),
        }
    }

    /// Dense LU factorization with partial pivoting.  Returns `None` if square
    /// precondition fails or the matrix is singular.
    pub fn lu_factor(&self) -> Option<LuFactor> {
        if !self.is_square() || self.is_empty() { return None; }
        let n = self.rows;
        let mut lu = self.data.clone();
        let mut piv: Vec<usize> = (0..n).collect();
        for col in 0..n {
            let mut piv_row = col;
            let mut best = lu[col * n + col].abs();
            for r in (col + 1)..n {
                let v = lu[r * n + col].abs();
                if v > best { best = v; piv_row = r; }
            }
            if !best.is_finite() || best < 1e-18 { return None; }
            if piv_row != col {
                for c in 0..n { lu.swap(col * n + c, piv_row * n + c); }
                piv.swap(col, piv_row);
            }
            let diag = lu[col * n + col];
            for r in (col + 1)..n {
                let factor = lu[r * n + col] / diag;
                lu[r * n + col] = factor;
                for c in (col + 1)..n {
                    lu[r * n + c] -= factor * lu[col * n + c];
                }
            }
        }
        Some(LuFactor { lu, piv, n })
    }

    /// Solve `self · x = b` via partial-pivoting LU.  Returns `None` if singular.
    pub fn lu_solve(&self, b: &[f64]) -> Option<Vec<f64>> {
        if b.len() != self.rows { return None; }
        Some(self.lu_factor()?.solve(b))
    }

    /// Exact inverse `A⁻¹` for a small square matrix via a single LU factorization.
    pub fn inverse(&self) -> Option<Self> {
        let lu = self.lu_factor()?;
        let n = self.rows;
        let mut inv = Self::zeros(n, n);
        let mut e = vec![0.0; n];
        for col in 0..n {
            e[col] = 1.0;
            let x = lu.solve(&e);
            e[col] = 0.0;
            for (r, &xr) in x.iter().enumerate() {
                inv.data[r * n + col] = xr;
            }
        }
        inv.is_finite().then_some(inv)
    }

    /// Lower-triangular Cholesky factor `L` (`A = L·Lᵀ`) for a symmetric
    /// positive-definite matrix.  Returns `None` if not strictly SPD.
    pub fn cholesky(&self) -> Option<Self> {
        if !self.is_square() || self.is_empty() { return None; }
        let n = self.rows;
        let mut l = Self::zeros(n, n);
        for i in 0..n {
            for j in 0..=i {
                let mut sum = self.get(i, j);
                for k in 0..j {
                    sum -= l.get(i, k) * l.get(j, k);
                }
                if i == j {
                    if !sum.is_finite() || sum <= 1e-18 { return None; }
                    l.set(i, j, sum.sqrt());
                } else {
                    l.set(i, j, sum / l.get(j, j));
                }
            }
        }
        Some(l)
    }

    /// Thin Householder QR decomposition `A = Q · R` for `m × n` (`m >= n`),
    /// returning `(Q: m × n, R: n × n)` with orthonormal columns `QᵀQ = I` and
    /// upper-triangular `R`.  Used for CCA (FBCCA/TRCA) and xDAWN least-squares.
    pub fn qr_thin(&self) -> Option<(Self, Self)> {
        let (m, n) = (self.rows, self.cols);
        if m == 0 || n == 0 || m < n { return None; }
        let mut r_mat = self.clone();
        // Store Householder vectors + betas to build thin Q cleanly backward.
        let mut vs: Vec<Vec<f64>> = Vec::with_capacity(n);
        let mut betas: Vec<f64> = Vec::with_capacity(n);

        for k in 0..n {
            let len = m - k;
            let mut x: Vec<f64> = (0..len).map(|i| r_mat.get(k + i, k)).collect();
            let norm_x = x.iter().map(|v| v * v).sum::<f64>().sqrt();
            if norm_x < 1e-30 {
                vs.push(vec![0.0; len]);
                betas.push(0.0);
                continue;
            }
            let sign = if x[0] >= 0.0 { 1.0 } else { -1.0 };
            x[0] += sign * norm_x;
            let v_norm2: f64 = x.iter().map(|v| v * v).sum();
            let beta = if v_norm2 > 1e-300 { 2.0 / v_norm2 } else { 0.0 };

            // Apply H = I - beta v vᵀ from the left to R[k..m, k..n].
            for col in k..n {
                let mut dot = 0.0;
                for (i, &vi) in x.iter().enumerate() {
                    dot += vi * r_mat.get(k + i, col);
                }
                let s = beta * dot;
                for (i, &vi) in x.iter().enumerate() {
                    let cur = r_mat.get(k + i, col);
                    r_mat.set(k + i, col, cur - s * vi);
                }
            }
            // Enforce exact sub-diagonal zeros in col k.
            for i in (k + 1)..m { r_mat.set(i, k, 0.0); }
            vs.push(x);
            betas.push(beta);
        }

        // Accumulate thin Q (m × n) by applying H_k in reverse order to [I_n; 0].
        let mut q = Self::zeros(m, n);
        for i in 0..n { q.set(i, i, 1.0); }
        for k in (0..n).rev() {
            let beta = betas[k];
            if beta == 0.0 { continue; }
            let v = &vs[k];
            for col in k..n {
                let mut dot = 0.0;
                for (i, &vi) in v.iter().enumerate() {
                    dot += vi * q.get(k + i, col);
                }
                let s = beta * dot;
                for (i, &vi) in v.iter().enumerate() {
                    let cur = q.get(k + i, col);
                    q.set(k + i, col, cur - s * vi);
                }
            }
        }

        // Extract upper n × n block of R.
        let r = Self::from_fn(n, n, |i, j| if j >= i { r_mat.get(i, j) } else { 0.0 });
        Some((q, r))
    }
}

/// Reusable partial-pivoting LU factorization of an `n × n` matrix.
pub struct LuFactor {
    lu:  Vec<f64>,
    piv: Vec<usize>,
    n:   usize,
}

impl LuFactor {
    /// Solve `A · x = rhs` in `O(n²)` using the precomputed LU factors.
    pub fn solve(&self, rhs: &[f64]) -> Vec<f64> {
        let n = self.n;
        let mut y: Vec<f64> = (0..n).map(|i| rhs[self.piv[i]]).collect();
        for r in 0..n {
            let row = &self.lu[r * n..r * n + r];
            let s: f64 = row.iter().zip(&y[..r]).map(|(&l, &yc)| l * yc).sum();
            y[r] -= s;
        }
        for r in (0..n).rev() {
            let row = &self.lu[r * n + r + 1..(r + 1) * n];
            let s: f64 = row.iter().zip(&y[r + 1..n]).map(|(&u, &yc)| u * yc).sum();
            y[r] = (y[r] - s) / self.lu[r * n + r];
        }
        y
    }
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
    fn lu_solve_and_inverse_round_trip() {
        let a = Matrix::from_rows(&[
            vec![2.0, 1.0, -1.0],
            vec![-3.0, -1.0, 2.0],
            vec![-2.0, 1.0, 2.0],
        ]);
        let b = [8.0, -11.0, -3.0];
        let x = a.lu_solve(&b).unwrap();
        assert!((x[0] - 2.0).abs() < 1e-12);
        assert!((x[1] - 3.0).abs() < 1e-12);
        assert!((x[2] - (-1.0)).abs() < 1e-12);

        let inv = a.inverse().unwrap();
        approx(&a.matmul(&inv), &Matrix::identity(3), 1e-12);
    }

    #[test]
    fn cholesky_squares_back_to_spd() {
        let a = Matrix::from_rows(&[
            vec![4.0, 1.2, 0.3],
            vec![1.2, 3.0, -0.5],
            vec![0.3, -0.5, 2.0],
        ]);
        let l = a.cholesky().unwrap();
        approx(&l.matmul(&l.transpose()), &a, 1e-12);
    }

    #[test]
    fn qr_thin_reconstructs_and_is_orthonormal() {
        let a = Matrix::from_rows(&[
            vec![1.0, 2.0, -1.0],
            vec![3.0, 0.5, 4.0],
            vec![-2.0, 1.0, 2.0],
            vec![0.5, -3.0, 1.5],
            vec![2.0, 2.0, -0.5],
        ]);
        let (q, r) = a.qr_thin().unwrap();
        assert_eq!((q.rows, q.cols), (5, 3));
        assert_eq!((r.rows, r.cols), (3, 3));
        // QᵀQ = I
        approx(&q.transpose().matmul(&q), &Matrix::identity(3), 1e-12);
        // Q·R = A
        approx(&q.matmul(&r), &a, 1e-12);
    }
}
