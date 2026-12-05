//! FastICA solver & shared PCA whitening core for the ICA layer.
//!
//! Uses Hyvärinen & Oja (2000) symmetric `logcosh` FastICA over an automatic
//! rank-truncated PCA-whitened subspace (`d > 1e-7 · d_max`, matching MNE/EEGLAB
//! so average-referenced, interpolated, or duplicate-channel EEG never blows up
//! nullspace noise).  Also dispatches to [`super::infomax`] when
//! [`IcaMethod::ExtInfomax`](super::IcaMethod::ExtInfomax) is selected.

use std::sync::atomic::{AtomicBool, Ordering};
use phasic_core::linalg::{jacobi_eigen as core_jacobi_eigen, Matrix};
use rayon::prelude::*;
use super::IcaMethod;

/// A dense matrix as rows.
pub(crate) type Mat = Vec<Vec<f64>>;

/// ICA fit parameters (reproducibility key: same options + data ⇒ same decomposition).
#[derive(Clone, Copy, PartialEq)]
pub struct IcaOpts {
    /// Maximum iterations before stopping.
    pub max_iter:     usize,
    /// Convergence tolerance on per-component direction change.
    pub tol:          f64,
    /// Seed for deterministic initialization / mini-batch shuffling.
    pub seed:         u64,
    /// Optional PCA dimensionality cap (`m <= pca_rank`).  `None` keeps all
    /// non-degenerate PCA dimensions (`pca_rank`).
    pub n_components: Option<usize>,
    /// Solver algorithm (`FastIca` or `ExtInfomax`).
    pub method:       IcaMethod,
}

impl Default for IcaOpts {
    fn default() -> Self {
        IcaOpts {
            max_iter:     200,
            tol:          1e-4,
            seed:         0x1234_5678_9abc_def0,
            n_components: None,
            method:       IcaMethod::FastIca,
        }
    }
}

/// A completed decomposition: unmixing `U` (`m × n`, `S = U·(X − mean)`),
/// mixing `A` (`n × m`, column `i` is component `i`'s scalp projection),
/// per-channel `mean`, plus convergence & PCA rank diagnostics.
pub struct Fit {
    pub unmixing:     Mat,
    pub mixing:       Mat,
    pub mean:         Vec<f64>,
    pub converged:    bool,
    pub n_iter:       usize,
    pub final_delta:  f64,
    pub pca_rank:     usize,
    pub pca_var_frac: f64,
    pub total_var:    f64,
}

/// Shared PCA-whitened data bundle consumed by both FastICA and Extended Infomax.
pub(crate) struct Whitened {
    pub m:            usize,
    pub t:            usize,
    /// Time-major whitened samples `z_t[col * m + i]`, length `t * m`.
    pub z_t:          Vec<f64>,
    /// Whitening matrix `K` (`m × n`), `Z = K · Xc`.
    pub k:            Matrix,
    /// Top-`m` eigenvector columns scaled by `√d_r`: `V_scaled[ch, r] = V[ch, r] * √d[r]` (`n × m`).
    pub v_scaled:     Matrix,
    pub mean:         Vec<f64>,
    pub pca_rank:     usize,
    pub pca_var_frac: f64,
    pub total_var:    f64,
}

/// Mean-center `data` (`n × t`), compute its sample covariance, detect numerical
/// rank (`d > 1e-7 · d_max`), and whiten into the top `m = min(cap, pca_rank)`
/// principal subspace.
pub(crate) fn whiten_pca(data: &[Vec<f64>], n_components: Option<usize>) -> Option<Whitened> {
    let n = data.len();
    if n < 2 { return None; }
    let t = data[0].len();
    if t < n || data.iter().any(|r| r.len() != t) { return None; }

    let inv_t = 1.0 / t as f64;
    let mean: Vec<f64> = data.iter()
        .map(|row| row.iter().sum::<f64>() * inv_t)
        .collect();
    let xc: Vec<Vec<f64>> = data.iter().zip(&mean)
        .map(|(row, &m)| row.iter().map(|&v| v - m).collect())
        .collect();

    // Symmetric covariance C = Xc·Xcᵀ / T, upper triangle in parallel.
    let upper: Vec<Vec<f64>> = (0..n).into_par_iter().map(|i| {
        (i..n).map(|j| {
            let s: f64 = xc[i].iter().zip(&xc[j]).map(|(&a, &b)| a * b).sum();
            s * inv_t
        }).collect()
    }).collect();
    let mut cov = Matrix::zeros(n, n);
    for (i, row) in upper.iter().enumerate() {
        for (off, &v) in row.iter().enumerate() {
            let j = i + off;
            cov.set(i, j, v);
            cov.set(j, i, v);
        }
    }

    // `core_jacobi_eigen` returns eigenvalues sorted descending.
    let (d, v) = core_jacobi_eigen(&cov);
    let dmax = d.first().copied().unwrap_or(0.0);
    if !dmax.is_finite() || dmax <= 0.0 { return None; }

    // Canonical PCA rank truncation: drop nullspace eigenvalues (CAR, interpolated
    // channels, duplicate channels) so whitening never amplifies round-off noise.
    let rank_cut = dmax * 1e-7;
    let pca_rank = d.iter().filter(|&&ev| ev > rank_cut).count();
    if pca_rank < 2 { return None; }
    let m = n_components.map_or(pca_rank, |cap| cap.clamp(2, pca_rank));

    let total_var = d.iter().copied().filter(|&x| x > 0.0).sum::<f64>().max(1e-12);
    let pca_var_frac = (d[..m].iter().sum::<f64>() / total_var).clamp(0.0, 1.0);

    let mut k = Matrix::zeros(m, n);
    let mut v_scaled = Matrix::zeros(n, m);
    for r in 0..m {
        let s = d[r].sqrt();
        let inv_s = 1.0 / s;
        for ch in 0..n {
            let v_chr = v.get(ch, r);
            k.set(r, ch, v_chr * inv_s);
            v_scaled.set(ch, r, v_chr * s);
        }
    }

    // Contiguous time-major Zᵀ (`z_t[col * m + r]`).
    let mut z_t = vec![0.0f64; t * m];
    z_t.par_chunks_mut(m).enumerate().for_each(|(col, out)| {
        for (r, slot) in out.iter_mut().enumerate() {
            let kr = k.row(r);
            let mut s = 0.0;
            for j in 0..n { s += kr[j] * xc[j][col]; }
            *slot = s;
        }
    });

    Some(Whitened { m, t, z_t, k, v_scaled, mean, pca_rank, pca_var_frac, total_var })
}

/// Canonical sign convention: orient every component so the channel with the
/// largest `|mixing[ch][i]|` is positive (flipping both `mixing[:, i]` and
/// `unmixing[i, :]` leaves `A·U` and every back-projection invariant).
pub(crate) fn orient_positive_peak(unmixing: &mut Mat, mixing: &mut Mat) {
    let m = unmixing.len();
    let n = mixing.len();
    for i in 0..m {
        let mut best_ch = 0;
        let mut best_abs = -1.0;
        for ch in 0..n {
            let a = mixing[ch][i].abs();
            if a > best_abs {
                best_abs = a;
                best_ch = ch;
            }
        }
        if best_abs > 0.0 && mixing[best_ch][i] < 0.0 {
            for row in mixing.iter_mut() { row[i] = -row[i]; }
            for v in &mut unmixing[i] { *v = -*v; }
        }
    }
}

/// Fit ICA (`FastIca` or `ExtInfomax`, chosen by `opts.method`) to `data`
/// (row per channel, column per sample).
pub fn fit(data: &[Vec<f64>], opts: IcaOpts) -> Option<Fit> {
    fit_with_cancel(data, opts, None)
}

/// Cancellable ICA fit (`FastIca` or `ExtInfomax`).
pub fn fit_with_cancel(
    data:   &[Vec<f64>],
    opts:   IcaOpts,
    cancel: Option<&AtomicBool>,
) -> Option<Fit> {
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) { return None; }
    let wh = whiten_pca(data, opts.n_components)?;
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) { return None; }

    if opts.method == IcaMethod::ExtInfomax {
        return super::infomax::fit_whitened(&wh, opts, cancel);
    }

    let m = wh.m;
    let inv_t = 1.0 / wh.t as f64;
    let mut w = random_orthogonal(m, opts.seed);
    let mut converged = false;
    let mut n_iter = 0usize;
    let mut final_delta = 1.0;

    for it in 0..opts.max_iter {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) { return None; }
        n_iter = it + 1;

        // One symmetric `logcosh` fixed-point update per component in parallel.
        let rows: Vec<Vec<f64>> = (0..m).into_par_iter().map(|i| {
            let wi = w.row(i);
            let mut acc = vec![0.0; m];
            let mut gp_sum = 0.0;
            for sample in wh.z_t.chunks_exact(m) {
                let mut y = 0.0;
                for j in 0..m { y += wi[j] * sample[j]; }
                let g = y.tanh();
                gp_sum += 1.0 - g * g;
                for j in 0..m { acc[j] += sample[j] * g; }
            }
            let gp_mean = gp_sum * inv_t;
            (0..m).map(|j| acc[j] * inv_t - gp_mean * wi[j]).collect()
        }).collect();

        let w_new = Matrix::from_rows(&rows);
        let w_dec = symmetric_decorrelate(&w_new)?;

        let mut delta = 0.0f64;
        for i in 0..m {
            let dot: f64 = w_dec.row(i).iter().zip(w.row(i)).map(|(&a, &b)| a * b).sum();
            delta = delta.max((1.0 - dot.abs()).abs());
        }
        w = w_dec;
        final_delta = delta;
        if delta < opts.tol {
            converged = true;
            break;
        }
    }

    // Fold whitening back in: U = W·K (m × n), A = V_scaled·Wᵀ (n × m).
    let u_mat = w.matmul(&wh.k);
    let a_mat = wh.v_scaled.matmul(&w.transpose());
    if !u_mat.is_finite() || !a_mat.is_finite() { return None; }

    let mut unmixing = u_mat.to_rows();
    let mut mixing = a_mat.to_rows();
    orient_positive_peak(&mut unmixing, &mut mixing);

    Some(Fit {
        unmixing,
        mixing,
        mean: wh.mean,
        converged,
        n_iter,
        final_delta,
        pca_rank: wh.pca_rank,
        pca_var_frac: wh.pca_var_frac,
        total_var: wh.total_var,
    })
}

/// Symmetric decorrelation `(W·Wᵀ)^(−1/2)·W` on flat [`Matrix`].
fn symmetric_decorrelate(w: &Matrix) -> Option<Matrix> {
    let n = w.rows;
    let mut gram = w.matmul(&w.transpose());
    gram.symmetrize();
    let (d, v) = core_jacobi_eigen(&gram);
    let dmax = d.first().copied().unwrap_or(0.0);
    if !dmax.is_finite() || dmax <= 0.0 { return None; }
    let cut = dmax * 1e-14;
    if d.iter().any(|&x| !x.is_finite() || x <= cut) { return None; }

    let inv_sq: Vec<f64> = d.iter().map(|&x| x.sqrt().recip()).collect();
    let mut m_isq = Matrix::zeros(n, n);
    for i in 0..n {
        for k in i..n {
            let mut s = 0.0;
            for j in 0..n { s += v.get(i, j) * inv_sq[j] * v.get(k, j); }
            m_isq.set(i, k, s);
            m_isq.set(k, i, s);
        }
    }
    Some(m_isq.matmul(w))
}

/// Deterministic random `n × n` orthonormal matrix.
fn random_orthogonal(n: usize, seed: u64) -> Matrix {
    let mut state = seed | 1;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    };
    let r = Matrix::from_fn(n, n, |_, _| next());
    symmetric_decorrelate(&r).unwrap_or_else(|| Matrix::identity(n))
}

/// Matrix inverse exposed for the parent module's `IcaSpec` tests.
#[cfg(test)]
pub fn tests_inverse(m: &[Vec<f64>]) -> Vec<Vec<f64>> {
    Matrix::from_rows(m).inverse().expect("test matrix must be invertible").to_rows()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sources_are_whitened() {
        let t = 4000;
        let s0: Vec<f64> = (0..t).map(|i| (i as f64 * 0.05).sin()).collect();
        let s1: Vec<f64> = (0..t).map(|i| ((i as f64 * 0.021).sin()).signum() * 0.7).collect();
        let x = vec![
            s0.iter().zip(&s1).map(|(&a, &b)| 0.8 * a + 0.6 * b).collect::<Vec<_>>(),
            s0.iter().zip(&s1).map(|(&a, &b)| 0.3 * a - 1.1 * b).collect::<Vec<_>>(),
        ];
        let f = fit(&x, IcaOpts::default()).unwrap();
        assert!(f.converged);
        let s: Vec<Vec<f64>> = f.unmixing.iter().map(|u| {
            (0..t).map(|c| (0..2).map(|j| u[j] * (x[j][c] - f.mean[j])).sum()).collect()
        }).collect();
        let var0: f64 = s[0].iter().map(|v| v * v).sum::<f64>() / t as f64;
        let var1: f64 = s[1].iter().map(|v| v * v).sum::<f64>() / t as f64;
        let cross: f64 = s[0].iter().zip(&s[1]).map(|(&a, &b)| a * b).sum::<f64>() / t as f64;
        assert!((var0 - 1.0).abs() < 0.05, "var0 = {var0}");
        assert!((var1 - 1.0).abs() < 0.05, "var1 = {var1}");
        assert!(cross.abs() < 0.05, "cross = {cross}");
    }

    #[test]
    fn recovers_mixed_sources() {
        let t = 5000;
        let s0: Vec<f64> = (0..t).map(|i| (i as f64 * 0.03).sin()).collect();
        let s1: Vec<f64> = (0..t).map(|i| {
            let ph = (i as f64 * 0.017).rem_euclid(1.0);
            2.0 * ph - 1.0
        }).collect();
        let x = vec![
            s0.iter().zip(&s1).map(|(&a, &b)| 1.0 * a + 0.7 * b).collect::<Vec<_>>(),
            s0.iter().zip(&s1).map(|(&a, &b)| 0.4 * a - 1.2 * b).collect::<Vec<_>>(),
        ];
        let f = fit(&x, IcaOpts::default()).unwrap();
        let rec: Vec<Vec<f64>> = f.unmixing.iter().map(|u| {
            (0..t).map(|c| (0..2).map(|j| u[j] * (x[j][c] - f.mean[j])).sum()).collect()
        }).collect();

        let corr = |a: &[f64], b: &[f64]| {
            let (ma, mb) = (a.iter().sum::<f64>() / t as f64, b.iter().sum::<f64>() / t as f64);
            let (mut num, mut da, mut db) = (0.0, 0.0, 0.0);
            for (&x, &y) in a.iter().zip(b) {
                num += (x - ma) * (y - mb); da += (x - ma).powi(2); db += (y - mb).powi(2);
            }
            num / (da.sqrt() * db.sqrt())
        };
        for src in [&s0, &s1] {
            let best = rec.iter().map(|r| corr(src, r).abs()).fold(0.0f64, f64::max);
            assert!(best > 0.95, "best |corr| = {best}");
        }
    }

    #[test]
    fn fastica_handles_rank_deficient_car_and_duplicate_channels() {
        let t = 4000;
        let s0: Vec<f64> = (0..t).map(|i| (i as f64 * 0.031).sin()).collect();
        let s1: Vec<f64> = (0..t).map(|i| ((i as f64 * 0.019).sin()).signum()).collect();
        let s2: Vec<f64> = (0..t).map(|i| {
            let ph = (i as f64 * 0.013).rem_euclid(1.0);
            2.0 * ph - 1.0
        }).collect();
        // 4 channels from 3 sources + CAR (rank 3) + duplicate channel 0 (still rank 3 out of 5).
        let mut x = vec![
            (0..t).map(|i| 1.0 * s0[i] + 0.5 * s1[i] - 0.3 * s2[i]).collect::<Vec<_>>(),
            (0..t).map(|i| -0.4 * s0[i] + 1.1 * s1[i] + 0.6 * s2[i]).collect::<Vec<_>>(),
            (0..t).map(|i| 0.7 * s0[i] - 0.8 * s1[i] + 0.9 * s2[i]).collect::<Vec<_>>(),
            (0..t).map(|i| -1.3 * s0[i] - 0.8 * s1[i] - 1.2 * s2[i]).collect::<Vec<_>>(),
        ];
        // Apply CAR across first 4 channels
        for i in 0..t {
            let avg = (x[0][i] + x[1][i] + x[2][i] + x[3][i]) * 0.25;
            for ch in &mut x { ch[i] -= avg; }
        }
        x.push(x[0].clone()); // duplicate channel 0 -> 5 channels, rank 3

        let f = fit(&x, IcaOpts::default()).expect("rank-deficient fit");
        assert_eq!(f.pca_rank, 3, "expected rank 3, got {}", f.pca_rank);
        assert_eq!(f.unmixing.len(), 3);
        let max_u = f.unmixing.iter().flatten().fold(0.0f64, |m, &v| m.max(v.abs()));
        assert!(max_u < 10.0, "unmixing blew up on rank-deficient input: max|U|={max_u}");
        // U · A = I_3
        let u = Matrix::from_rows(&f.unmixing);
        let a = Matrix::from_rows(&f.mixing);
        let ua = u.matmul(&a);
        for i in 0..3 {
            for j in 0..3 {
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((ua.get(i, j) - want).abs() < 1e-8, "UA[{i},{j}]={}", ua.get(i, j));
            }
        }
    }

    #[test]
    fn fastica_orients_positive_peak_and_respects_cancel() {
        let t = 2000;
        let s0: Vec<f64> = (0..t).map(|i| (i as f64 * 0.04).sin()).collect();
        let s1: Vec<f64> = (0..t).map(|i| ((i as f64 * 0.023).sin()).signum()).collect();
        let x = vec![
            s0.iter().zip(&s1).map(|(&a, &b)| -0.9 * a + 0.5 * b).collect::<Vec<_>>(),
            s0.iter().zip(&s1).map(|(&a, &b)| 0.4 * a - 1.2 * b).collect::<Vec<_>>(),
        ];
        let f = fit(&x, IcaOpts::default()).unwrap();
        for c in 0..f.unmixing.len() {
            let peak = (0..2).map(|ch| f.mixing[ch][c])
                .max_by(|a, b| a.abs().total_cmp(&b.abs())).unwrap();
            assert!(peak >= 0.0, "IC{c} peak should be positive, got {peak}");
        }
        let cancel = AtomicBool::new(true);
        assert!(fit_with_cancel(&x, IcaOpts::default(), Some(&cancel)).is_none());
    }

    #[test]
    fn rejects_degenerate_input() {
        assert!(fit(&[vec![1.0, 2.0, 3.0]], IcaOpts::default()).is_none());
        assert!(fit(&[vec![1.0], vec![2.0]], IcaOpts::default()).is_none());
        assert!(fit(&[vec![1.0, 2.0], vec![3.0]], IcaOpts::default()).is_none());
    }
}
