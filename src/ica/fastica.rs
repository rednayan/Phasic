//! FastICA solver — the numerical core of the ICA layer.
//!
//! Given a channels×time data matrix, FastICA finds a linear unmixing `U` such
//! that the rows of `S = U·(X − mean)` are maximally non-Gaussian, i.e. as
//! statistically independent as a linear transform allows.  We use the standard
//! recipe (Hyvärinen & Oja 2000): mean-center, **whiten** the data by PCA
//! sphering, run the **symmetric** fixed-point iteration with the `logcosh`
//! (`tanh`) contrast, then fold the whitening back in to get the full unmixing
//! `U` (channels×channels) and its inverse, the mixing matrix `A = U⁻¹`.
//!
//! No external linear-algebra crate — the two primitives we need on small
//! `n×n` symmetric matrices (eigendecomposition for whitening / decorrelation,
//! and a matrix inverse for the mixing matrix) are hand-rolled here, mirroring
//! the tiny dense solver in [`crate::interp::spline`].  The initial unmixing is
//! seeded from a fixed-seed PRNG so a given input yields a **deterministic**
//! result (the background cache keys on the fit parameters, so it must be
//! reproducible).

use rayon::prelude::*;

/// A dense `n×n` matrix as rows (n is the channel count — small).
type Mat = Vec<Vec<f64>>;

/// FastICA fit parameters (also the reproducibility key: same options + data ⇒
/// same decomposition).
#[derive(Clone, Copy, PartialEq)]
pub struct IcaOpts {
    /// Maximum fixed-point iterations before giving up on convergence.
    pub max_iter: usize,
    /// Convergence tolerance on the per-component direction change.
    pub tol:      f64,
    /// Seed for the deterministic initial unmixing.
    pub seed:     u64,
}

impl Default for IcaOpts {
    fn default() -> Self {
        IcaOpts { max_iter: 200, tol: 1e-6, seed: 0x1234_5678_9abc_def0 }
    }
}

/// A completed decomposition: the unmixing `U` (`S = U·(X−mean)`), its inverse
/// the mixing matrix `A` (each column is a component's scalp projection), and
/// the per-channel `mean` removed before fitting.  All `n×n` (`n` = channels).
pub struct Fit {
    pub unmixing: Mat,
    pub mixing:   Mat,
    pub mean:     Vec<f64>,
}

/// Fit FastICA to `data` (row per channel, column per sample).  Returns `None`
/// for degenerate input: fewer than two channels, ragged rows, fewer samples
/// than channels, or a rank-deficient / singular covariance the whitening or
/// inverse can't handle.  Square decomposition (one component per channel).
pub fn fit(data: &[Vec<f64>], opts: IcaOpts) -> Option<Fit> {
    let n = data.len();
    if n < 2 { return None; }
    let t = data[0].len();
    if t < n || data.iter().any(|r| r.len() != t) { return None; }

    // ── Center: subtract each channel's mean. ────────────────────────────────
    let mean: Vec<f64> = data.iter()
        .map(|row| row.iter().sum::<f64>() / t as f64)
        .collect();
    let xc: Mat = data.iter().zip(&mean)
        .map(|(row, &m)| row.iter().map(|&v| v - m).collect())
        .collect();

    // ── Covariance C = Xc·Xcᵀ / T (symmetric, n×n). ──────────────────────────
    let inv_t = 1.0 / t as f64;
    let cov: Mat = (0..n).into_par_iter().map(|i| {
        (0..n).map(|j| {
            if j < i { return 0.0; } // fill the upper triangle, mirror below
            let s: f64 = xc[i].iter().zip(&xc[j]).map(|(&a, &b)| a * b).sum();
            s * inv_t
        }).collect::<Vec<f64>>()
    }).collect();
    let mut cov = cov;
    for i in 0..n { for j in 0..i { cov[i][j] = cov[j][i]; } }

    // ── Whiten: C = V·diag(d)·Vᵀ ⇒ sphering K, row i = vᵢ / √dᵢ. ──────────────
    let (d, v) = jacobi_eigen(&cov);
    // Guard non-positive eigenvalues (rank deficiency): clamp to a small floor
    // relative to the largest so √d⁻¹ can't blow up.
    let dmax = d.iter().cloned().fold(0.0f64, f64::max);
    if dmax <= 0.0 { return None; }
    let floor = dmax * 1e-12;
    let k: Mat = (0..n).map(|i| {
        let inv_sqrt = 1.0 / d[i].max(floor).sqrt();
        (0..n).map(|j| v[j][i] * inv_sqrt).collect() // vᵢ[j] = V[j][i]
    }).collect();

    // Z = K·Xc  (whitened: rows unit-variance, uncorrelated), n×T.
    let z: Mat = (0..n).into_par_iter().map(|i| {
        (0..t).map(|col| (0..n).map(|j| k[i][j] * xc[j][col]).sum()).collect()
    }).collect();

    // ── Symmetric FastICA on the whitened data. ──────────────────────────────
    let mut w = random_orthogonal(n, opts.seed);
    let mut converged = false;
    for _ in 0..opts.max_iter {
        // One fixed-point update of every component, in parallel:
        //   wᵢ⁺ = E[z·g(wᵢᵀz)] − E[g′(wᵢᵀz)]·wᵢ,  g = tanh.
        let w_new: Mat = (0..n).into_par_iter().map(|i| {
            let wi = &w[i];
            let mut acc = vec![0.0; n];
            let mut gp_sum = 0.0;
            for col in 0..t {
                let y: f64 = (0..n).map(|j| wi[j] * z[j][col]).sum();
                let g = y.tanh();
                gp_sum += 1.0 - g * g;        // g′(y) = 1 − tanh²(y)
                for j in 0..n { acc[j] += z[j][col] * g; }
            }
            let gp_mean = gp_sum * inv_t;
            (0..n).map(|j| acc[j] * inv_t - gp_mean * wi[j]).collect()
        }).collect();

        // Symmetric decorrelation: W ← (W·Wᵀ)^(−1/2)·W (keeps rows orthonormal
        // without privileging any component, unlike deflation).
        let w_dec = symmetric_decorrelate(&w_new)?;

        // Convergence: every component direction is (nearly) unchanged, up to
        // sign — max |1 − |⟨wᵢ_new, wᵢ_old⟩|| below tolerance.
        let delta = (0..n).map(|i| {
            let dot: f64 = w_dec[i].iter().zip(&w[i]).map(|(&a, &b)| a * b).sum();
            (1.0 - dot.abs()).abs()
        }).fold(0.0f64, f64::max);
        w = w_dec;
        if delta < opts.tol { converged = true; break; }
    }
    let _ = converged; // non-convergence still yields a usable (if rougher) fit.

    // ── Fold whitening back in: U = W·K, A = U⁻¹. ─────────────────────────────
    let unmixing = matmul(&w, &k);
    let mixing = mat_inverse(&unmixing)?;
    // Reject a non-finite decomposition (a near-singular whitening/inverse on
    // rank-deficient input — e.g. a CAR-referenced or ASR-cleaned signal — can
    // yield NaN/Inf).  Bailing here lets the caller report "couldn't decompose"
    // instead of feeding NaN into the plots.
    let finite = |m: &[Vec<f64>]| m.iter().flatten().all(|v| v.is_finite());
    if !finite(&unmixing) || !finite(&mixing) { return None; }
    Some(Fit { unmixing, mixing, mean })
}

/// `C = A·B` for `n×n` matrices given as rows.
fn matmul(a: &[Vec<f64>], b: &[Vec<f64>]) -> Mat {
    let n = a.len();
    (0..n).map(|i| {
        (0..n).map(|j| (0..n).map(|k| a[i][k] * b[k][j]).sum()).collect()
    }).collect()
}

/// Symmetric decorrelation `(W·Wᵀ)^(−1/2)·W`: eigendecompose the small symmetric
/// PD Gram matrix `M = W·Wᵀ`, form `M^(−1/2) = V·diag(d^(−1/2))·Vᵀ`, and left-
/// multiply.  `None` if `M` is singular (a collapsed direction).
fn symmetric_decorrelate(w: &[Vec<f64>]) -> Option<Mat> {
    let n = w.len();
    let m: Mat = (0..n).map(|i| {
        (0..n).map(|k| w[i].iter().zip(&w[k]).map(|(&a, &b)| a * b).sum()).collect()
    }).collect();
    let (d, v) = jacobi_eigen(&m);
    if d.iter().any(|&x| x <= 0.0) { return None; }
    // M^(−1/2)[i][k] = Σⱼ V[i][j]·d_j^(−1/2)·V[k][j].
    let inv_sqrt: Mat = (0..n).map(|i| {
        (0..n).map(|k| (0..n).map(|j| v[i][j] * d[j].sqrt().recip() * v[k][j]).sum()).collect()
    }).collect();
    Some(matmul(&inv_sqrt, w))
}

/// A deterministic random `n×n` matrix, symmetric-decorrelated to orthonormal
/// rows — the FastICA starting point.  Falls back to the identity if the random
/// draw is degenerate (astronomically unlikely, but keeps `fit` total).
fn random_orthogonal(n: usize, seed: u64) -> Mat {
    let mut state = seed | 1; // xorshift needs a non-zero state
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0 // ∈ (−1, 1)
    };
    let r: Mat = (0..n).map(|_| (0..n).map(|_| next()).collect()).collect();
    symmetric_decorrelate(&r).unwrap_or_else(|| identity(n))
}

fn identity(n: usize) -> Mat {
    (0..n).map(|i| (0..n).map(|j| if i == j { 1.0 } else { 0.0 }).collect()).collect()
}

/// Eigendecomposition of a small symmetric matrix by the cyclic Jacobi method.
/// Returns `(eigenvalues, V)` where column `j` of `V` (i.e. `V[·][j]`) is the
/// eigenvector for `eigenvalues[j]`, so `A = V·diag(eigenvalues)·Vᵀ`.  Robust and
/// dependency-free; `n` is the channel count, so the O(n³·sweeps) cost is fine
/// off-thread.
fn jacobi_eigen(a_in: &[Vec<f64>]) -> (Vec<f64>, Mat) {
    let n = a_in.len();
    let mut a: Mat = a_in.to_vec();
    let mut v = identity(n);
    if n == 1 { return (vec![a[0][0]], v); }

    for _ in 0..100 {
        // Largest remaining off-diagonal magnitude — stop once negligible.
        let off: f64 = (0..n).flat_map(|p| (p + 1..n).map(move |q| (p, q)))
            .map(|(p, q)| a[p][q] * a[p][q]).sum::<f64>().sqrt();
        if off < 1e-14 { break; }

        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p][q];
                if apq.abs() < 1e-300 { continue; }
                // Rotation angle that zeroes a[p][q].
                let theta = (a[q][q] - a[p][p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;

                // Update the affected rows/columns (matrix stays symmetric).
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
                    // Accumulate the rotation into the eigenvector matrix.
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

/// Inverse of a small `n×n` matrix by Gauss-Jordan elimination with partial
/// pivoting.  `None` if singular.  Used once per fit for the mixing matrix.
fn mat_inverse(m: &[Vec<f64>]) -> Option<Mat> {
    let n = m.len();
    // Augmented [M | I].
    let mut a: Mat = m.iter().enumerate().map(|(i, row)| {
        let mut r = row.clone();
        r.extend((0..n).map(|j| if i == j { 1.0 } else { 0.0 }));
        r
    }).collect();

    for col in 0..n {
        // Partial pivot.
        let mut pivot = col;
        let mut best = a[col][col].abs();
        for r in (col + 1)..n {
            if a[r][col].abs() > best { best = a[r][col].abs(); pivot = r; }
        }
        if best < 1e-18 { return None; }
        a.swap(col, pivot);
        let diag = a[col][col];
        for c in 0..2 * n { a[col][c] /= diag; }
        for r in 0..n {
            if r == col { continue; }
            let factor = a[r][col];
            if factor == 0.0 { continue; }
            for c in 0..2 * n { a[r][c] -= factor * a[col][c]; }
        }
    }
    Some(a.into_iter().map(|row| row[n..].to_vec()).collect())
}

/// Matrix inverse exposed for the parent module's `IcaSpec` tests (so a test
/// model can carry an exact `A = W⁻¹`).  Test-only.
#[cfg(test)]
pub fn tests_inverse(m: &[Vec<f64>]) -> Vec<Vec<f64>> {
    mat_inverse(m).expect("test matrix must be invertible")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Jacobi recovers the known spectrum of a symmetric matrix and orthonormal
    /// eigenvectors that reconstruct it: A ≈ V·diag(d)·Vᵀ.
    #[test]
    fn jacobi_matches_known_matrix() {
        let a = vec![
            vec![2.0, 1.0, 0.0],
            vec![1.0, 2.0, 1.0],
            vec![0.0, 1.0, 2.0],
        ];
        let (d, v) = jacobi_eigen(&a);
        // Known eigenvalues of this tridiagonal: 2, 2±√2.
        let mut got = d.clone();
        got.sort_by(|x, y| x.partial_cmp(y).unwrap());
        let want = [2.0 - 2f64.sqrt(), 2.0, 2.0 + 2f64.sqrt()];
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() < 1e-9, "eig {g} vs {w}");
        }
        // Reconstruct A from V·diag(d)·Vᵀ.
        let n = 3;
        for i in 0..n { for j in 0..n {
            let recon: f64 = (0..n).map(|k| v[i][k] * d[k] * v[j][k]).sum();
            assert!((recon - a[i][j]).abs() < 1e-9, "recon[{i}][{j}] = {recon}");
        }}
    }

    /// Gauss-Jordan inverse: M·M⁻¹ = I.
    #[test]
    fn inverse_round_trips() {
        let m = vec![
            vec![4.0, 3.0, 0.0],
            vec![3.0, 4.0, -1.0],
            vec![0.0, -1.0, 2.0],
        ];
        let inv = mat_inverse(&m).unwrap();
        let prod = matmul(&m, &inv);
        for i in 0..3 { for j in 0..3 {
            let want = if i == j { 1.0 } else { 0.0 };
            assert!((prod[i][j] - want).abs() < 1e-9, "prod[{i}][{j}] = {}", prod[i][j]);
        }}
    }

    /// The whitened data `Z = U·(X−mean)` produced by a fit has (near-)identity
    /// covariance: unit-variance, mutually uncorrelated component activations.
    #[test]
    fn sources_are_whitened() {
        let t = 4000;
        // Two independent non-Gaussian sources.
        let s0: Vec<f64> = (0..t).map(|i| (i as f64 * 0.05).sin()).collect();
        let s1: Vec<f64> = (0..t).map(|i| ((i as f64 * 0.021).sin()).signum() * 0.7).collect();
        // Mix.
        let x = vec![
            s0.iter().zip(&s1).map(|(&a, &b)| 0.8 * a + 0.6 * b).collect::<Vec<_>>(),
            s0.iter().zip(&s1).map(|(&a, &b)| 0.3 * a - 1.1 * b).collect::<Vec<_>>(),
        ];
        let fit = fit(&x, IcaOpts::default()).unwrap();
        // Activations S = U·(X − mean).
        let s: Vec<Vec<f64>> = fit.unmixing.iter().map(|u| {
            (0..t).map(|c| (0..2).map(|j| u[j] * (x[j][c] - fit.mean[j])).sum()).collect()
        }).collect();
        // Variances ≈ 1, cross-covariance ≈ 0.
        let var0: f64 = s[0].iter().map(|v| v * v).sum::<f64>() / t as f64;
        let var1: f64 = s[1].iter().map(|v| v * v).sum::<f64>() / t as f64;
        let cross: f64 = s[0].iter().zip(&s[1]).map(|(&a, &b)| a * b).sum::<f64>() / t as f64;
        assert!((var0 - 1.0).abs() < 0.05, "var0 = {var0}");
        assert!((var1 - 1.0).abs() < 0.05, "var1 = {var1}");
        assert!(cross.abs() < 0.05, "cross = {cross}");
    }

    /// End-to-end: FastICA recovers two independent sources from a linear mix,
    /// each recovered activation correlating ≈±1 with one true source (order and
    /// sign are inherently arbitrary in ICA).
    #[test]
    fn recovers_mixed_sources() {
        let t = 5000;
        let s0: Vec<f64> = (0..t).map(|i| (i as f64 * 0.03).sin()).collect();       // sine
        let s1: Vec<f64> = (0..t).map(|i| {                                          // sawtooth
            let ph = (i as f64 * 0.017).rem_euclid(1.0);
            2.0 * ph - 1.0
        }).collect();
        let x = vec![
            s0.iter().zip(&s1).map(|(&a, &b)| 1.0 * a + 0.7 * b).collect::<Vec<_>>(),
            s0.iter().zip(&s1).map(|(&a, &b)| 0.4 * a - 1.2 * b).collect::<Vec<_>>(),
        ];
        let fit = fit(&x, IcaOpts::default()).unwrap();
        let rec: Vec<Vec<f64>> = fit.unmixing.iter().map(|u| {
            (0..t).map(|c| (0..2).map(|j| u[j] * (x[j][c] - fit.mean[j])).sum()).collect()
        }).collect();

        let corr = |a: &[f64], b: &[f64]| {
            let (ma, mb) = (a.iter().sum::<f64>() / t as f64, b.iter().sum::<f64>() / t as f64);
            let mut num = 0.0; let mut da = 0.0; let mut db = 0.0;
            for (&x, &y) in a.iter().zip(b) {
                num += (x - ma) * (y - mb); da += (x - ma).powi(2); db += (y - mb).powi(2);
            }
            num / (da.sqrt() * db.sqrt())
        };
        // Each true source is matched (|corr| ≈ 1) by some recovered component.
        for src in [&s0, &s1] {
            let best = rec.iter().map(|r| corr(src, r).abs()).fold(0.0f64, f64::max);
            assert!(best > 0.95, "best |corr| = {best}");
        }
    }

    /// Degenerate inputs are rejected rather than panicking.
    #[test]
    fn rejects_degenerate_input() {
        assert!(fit(&[vec![1.0, 2.0, 3.0]], IcaOpts::default()).is_none());     // 1 channel
        assert!(fit(&[vec![1.0], vec![2.0]], IcaOpts::default()).is_none());    // T < n
        assert!(fit(&[vec![1.0, 2.0], vec![3.0]], IcaOpts::default()).is_none()); // ragged
    }
}
