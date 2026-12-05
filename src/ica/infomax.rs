//! Extended Infomax ICA solver (Bell & Sejnowski 1995; Lee, Girolami &
//! Sejnowski 1999; EEGLAB `runica` / MNE `infomax(extended=True)`).
//!
//! Uses Amari's natural gradient over mini-batches of whitened data with
//! adaptive kurtosis sign switching (`+1` super-Gaussian for blinks/ECG/spikes,
//! `−1` sub-Gaussian for sinusoids/line noise), angle-based learning-rate
//! annealing, and a divergence guard.

use std::sync::atomic::{AtomicBool, Ordering};
use phasic_core::linalg::Matrix;
use super::fastica::{orient_positive_peak, Fit, IcaOpts, Whitened};

/// Run canonical Extended Infomax on a PCA-whitened [`Whitened`] bundle.
pub(crate) fn fit_whitened(
    wh:     &Whitened,
    opts:   IcaOpts,
    cancel: Option<&AtomicBool>,
) -> Option<Fit> {
    let m = wh.m;
    let t = wh.t;
    if m < 2 || t < m { return None; }

    let mut w = Matrix::identity(m);
    let mut bias = vec![0.0f64; m];
    let mut signs = vec![1.0f64; m];
    let block = ((t as f64 / 3.0).sqrt().floor() as usize).clamp(16, 512).min(t);
    let mut lrate = 0.01 / ((m * m) as f64).ln().max(1.0);
    let anneal_deg = 60.0_f64;
    let anneal_step = 0.90_f64;
    let kurt_size = t.min(6000);

    // Deterministic xorshift64 PRNG for mini-batch permutation.
    let mut rng_state = opts.seed | 1;
    let mut next_u64 = || {
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 7;
        rng_state ^= rng_state << 17;
        rng_state
    };
    let mut perm: Vec<usize> = (0..t).collect();

    // Reusable scratch buffers (zero per-sample heap allocations!).
    let mut u_buf = vec![0.0f64; m];
    let mut phi_buf = vec![0.0f64; m];
    let mut phi_sum = vec![0.0f64; m];
    let mut grad = Matrix::zeros(m, m);
    let mut old_delta = Matrix::zeros(m, m);

    let mut converged = false;
    let mut n_iter = 0usize;
    let mut final_delta = 1.0;
    let mut restarts = 0usize;

    for step in 0..opts.max_iter {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) { return None; }
        n_iter = step + 1;
        let w_old = w.clone();

        // Fisher-Yates shuffle.
        for i in (1..t).rev() {
            let j = (next_u64() as usize) % (i + 1);
            perm.swap(i, j);
        }

        // Lee et al. (1999) Eq. 14 kurtosis sign switching:
        // k_i = E[sech²(u_i)] * E[u_i²] - E[tanh(u_i) * u_i] >= 0 => super-Gaussian (+1).
        if step == 0 || step < 30 || step % 5 == 0 {
            let mut sum_sech2 = vec![0.0f64; m];
            let mut sum_u2 = vec![0.0f64; m];
            let mut sum_thu = vec![0.0f64; m];
            for &idx in &perm[..kurt_size] {
                let x = &wh.z_t[idx * m..(idx + 1) * m];
                for i in 0..m {
                    let wi = w.row(i);
                    let mut u = bias[i];
                    for j in 0..m { u += wi[j] * x[j]; }
                    let th = u.tanh();
                    sum_sech2[i] += 1.0 - th * th;
                    sum_u2[i] += u * u;
                    sum_thu[i] += th * u;
                }
            }
            let inv_k = 1.0 / kurt_size as f64;
            for i in 0..m {
                let k_val = (sum_sech2[i] * inv_k) * (sum_u2[i] * inv_k) - (sum_thu[i] * inv_k);
                signs[i] = if k_val >= 0.0 { 1.0 } else { -1.0 };
            }
        }

        let mut blew_up = false;
        for chunk in perm.chunks_exact(block) {
            grad.data.fill(0.0);
            phi_sum.fill(0.0);
            for &idx in chunk {
                let x = &wh.z_t[idx * m..(idx + 1) * m];
                for i in 0..m {
                    let wi = w.row(i);
                    let mut u = bias[i];
                    for j in 0..m { u += wi[j] * x[j]; }
                    u_buf[i] = u;
                    let phi = signs[i] * u.tanh() + u;
                    phi_buf[i] = phi;
                    phi_sum[i] += phi;
                }
                for i in 0..m {
                    let pi = phi_buf[i];
                    let g_row = grad.row_mut(i);
                    for j in 0..m {
                        g_row[j] -= pi * u_buf[j];
                    }
                }
            }
            let bf = block as f64;
            for i in 0..m {
                grad.set(i, i, grad.get(i, i) + bf);
            }

            // Natural gradient update: W += lrate * (grad · W), bias -= lrate * phi_sum.
            let step_w = grad.matmul(&w);
            let mut max_abs = 0.0f64;
            for (dst, &dw) in w.data.iter_mut().zip(&step_w.data) {
                *dst += lrate * dw;
                if !dst.is_finite() { max_abs = f64::INFINITY; break; }
                max_abs = max_abs.max(dst.abs());
            }
            for i in 0..m {
                bias[i] -= lrate * phi_sum[i];
            }
            if !max_abs.is_finite() || max_abs > 1e4 {
                restarts += 1;
                if restarts > 6 { return None; }
                lrate *= 0.5;
                w = Matrix::identity(m);
                bias.fill(0.0);
                old_delta.data.fill(0.0);
                blew_up = true;
                break;
            }
        }
        if blew_up { continue; }

        let dw = w.sub(&w_old);
        let change: f64 = dw.data.iter().map(|&v| v * v).sum();
        final_delta = change.sqrt();
        if step > 1 {
            let old_norm2: f64 = old_delta.data.iter().map(|&v| v * v).sum();
            let denom = (change * old_norm2).sqrt();
            if denom > 1e-30 {
                let dot: f64 = dw.data.iter().zip(&old_delta.data).map(|(&a, &b)| a * b).sum();
                let angle = (dot / denom).clamp(-1.0, 1.0).acos().to_degrees();
                if angle > anneal_deg {
                    lrate *= anneal_step;
                }
            }
        }
        old_delta = dw;
        if change < 1e-7 || (step > 20 && lrate < 1e-6) {
            converged = true;
            break;
        }
    }

    // Normalize each row of W so component activations S = W·Z have unit variance.
    let mut sum_s = vec![0.0f64; m];
    let mut sum_s2 = vec![0.0f64; m];
    for sample in wh.z_t.chunks_exact(m) {
        for i in 0..m {
            let wi = w.row(i);
            let mut s = 0.0;
            for j in 0..m { s += wi[j] * sample[j]; }
            sum_s[i] += s;
            sum_s2[i] += s * s;
        }
    }
    let inv_t = 1.0 / t as f64;
    let mut w_norm = w.clone();
    for i in 0..m {
        let mu = sum_s[i] * inv_t;
        let var = (sum_s2[i] * inv_t - mu * mu).max(1e-24);
        let inv_std = 1.0 / var.sqrt();
        for v in w_norm.row_mut(i) { *v *= inv_std; }
    }

    let w_inv = w_norm.inverse()?;
    let u_mat = w_norm.matmul(&wh.k);
    let a_mat = wh.v_scaled.matmul(&w_inv);
    if !u_mat.is_finite() || !a_mat.is_finite() { return None; }

    let mut unmixing = u_mat.to_rows();
    let mut mixing = a_mat.to_rows();
    orient_positive_peak(&mut unmixing, &mut mixing);

    Some(Fit {
        unmixing,
        mixing,
        mean: wh.mean.clone(),
        converged,
        n_iter,
        final_delta,
        pca_rank: wh.pca_rank,
        pca_var_frac: wh.pca_var_frac,
        total_var: wh.total_var,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ica::fastica::fit;
    use crate::ica::IcaMethod;

    #[test]
    fn infomax_recovers_super_and_sub_gaussian_sources() {
        let t = 6000;
        // s0: sub-Gaussian sinusoid (kurtosis = -1.5)
        let s0: Vec<f64> = (0..t).map(|i| (i as f64 * 0.037).sin()).collect();
        // s1: super-Gaussian episodic spikes (blink-like, high positive kurtosis)
        let s1: Vec<f64> = (0..t).map(|i| {
            let phase = (i % 180) as f64 - 90.0;
            (-0.5 * (phase / 6.0).powi(2)).exp() * 4.0 - 0.3
        }).collect();
        let x = vec![
            s0.iter().zip(&s1).map(|(&a, &b)| 1.0 * a + 0.7 * b).collect::<Vec<_>>(),
            s0.iter().zip(&s1).map(|(&a, &b)| 0.4 * a - 1.1 * b).collect::<Vec<_>>(),
        ];
        let opts = IcaOpts { method: IcaMethod::ExtInfomax, ..IcaOpts::default() };
        let f = fit(&x, opts).expect("infomax fit");

        // Verify U · A = I_2
        let u = Matrix::from_rows(&f.unmixing);
        let a = Matrix::from_rows(&f.mixing);
        let ua = u.matmul(&a);
        for i in 0..2 {
            for j in 0..2 {
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((ua.get(i, j) - want).abs() < 1e-9, "UA[{i},{j}]={}", ua.get(i, j));
            }
        }

        let rec: Vec<Vec<f64>> = f.unmixing.iter().map(|row| {
            (0..t).map(|c| (0..2).map(|j| row[j] * (x[j][c] - f.mean[j])).sum()).collect()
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
            assert!(best > 0.92, "Ext. Infomax best |corr| = {best}");
        }
    }

    #[test]
    fn infomax_handles_rank_deficient_input() {
        let t = 4000;
        let s0: Vec<f64> = (0..t).map(|i| (i as f64 * 0.031).sin()).collect();
        let s1: Vec<f64> = (0..t).map(|i| {
            let phase = (i % 150) as f64 - 75.0;
            (-0.5 * (phase / 5.0).powi(2)).exp() * 3.5
        }).collect();
        let mut x = vec![
            (0..t).map(|i| 1.0 * s0[i] + 0.6 * s1[i]).collect::<Vec<_>>(),
            (0..t).map(|i| -0.5 * s0[i] + 1.2 * s1[i]).collect::<Vec<_>>(),
        ];
        x.push(x[0].clone()); // duplicate channel -> rank 2 out of 3
        let opts = IcaOpts { method: IcaMethod::ExtInfomax, ..IcaOpts::default() };
        let f = fit(&x, opts).expect("rank-deficient infomax");
        assert_eq!(f.pca_rank, 2);
        assert_eq!(f.unmixing.len(), 2);
    }
}
