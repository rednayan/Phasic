//! Autoreject — Cross-validated automated epoch rejection & local per-trial
//! spherical-spline sensor repair (Jas et al., *NeuroImage* 2017, 159:417–429).
//!
//! Pure Rust, zero external linalg crates — reuses Phasic's Perrin (1989, 1990)
//! spherical-spline solver (`crate::interp::spline::weights`) and parallelizes
//! cross-validation across channels and `(ρ, κ)` grid points with `rayon`.
//!
//! ## Algorithm summary
//! Given `N` epochs (`epochs[e][c][t]`, shape `N × C × T`) and optional 3D
//! unit-sphere electrode coordinates `positions`:
//! 1. **Per-channel peak-to-peak thresholds `τ_c`**: K-fold cross-validation
//!    per channel finds the peak-to-peak threshold `τ_c` minimizing L2 error
//!    between the mean of kept training epochs and the robust **median** of
//!    held-out validation epochs.
//! 2. **Global `(ρ, κ)` consensus & repair grid search**: K-fold CV selects the
//!    maximum number of locally interpolated channels per trial `ρ` and maximum
//!    bad-channel fraction `κ` before rejecting the entire epoch, minimizing
//!    Frobenius error `‖mean(repaired_train) − median(val)‖_F`.
//! 3. **Transform**: For each epoch:
//!    - `n_bad == 0` → kept untouched;
//!    - `n_bad == C` or `n_bad / C >= κ*` → dropped;
//!    - otherwise → up to `ρ*` worst bad positioned channels are locally
//!      repaired via Perrin spherical-spline interpolation from the epoch's
//!      good positioned channels.

use std::collections::HashMap;
use rayon::prelude::*;
use crate::interp::spline;

/// Cache of Perrin spherical-spline interpolation plans keyed by
/// `(sorted_channels_to_repair, sorted_all_bad_positioned_channels)`.
type SplineCache = HashMap<(Vec<usize>, Vec<usize>), (Vec<usize>, Vec<Vec<f64>>)>;

/// Configuration for [`autoreject`].
#[derive(Clone, Debug)]
pub struct AutorejectConfig {
    /// Maximum number of CV folds (clamped to `[2, N]`; default `10`).
    pub n_folds: usize,
    /// Number of candidate peak-to-peak thresholds per channel (default `40`).
    pub n_thresh: usize,
    /// Candidate `ρ` values (max interpolated channels per epoch).
    pub rho_candidates: Vec<usize>,
    /// Candidate `κ` values (bad-channel fraction threshold for epoch rejection).
    pub kappa_candidates: Vec<f64>,
}

impl Default for AutorejectConfig {
    fn default() -> Self {
        Self {
            n_folds:          10,
            n_thresh:         40,
            rho_candidates:   vec![0, 1, 4, 8, 16, 32],
            kappa_candidates: vec![0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0],
        }
    }
}

/// Output of [`autoreject`]: cleaned epochs plus diagnostic counts and learned
/// hyperparameters.
#[derive(Clone, Debug)]
pub struct AutorejectResult {
    /// Kept (and locally repaired) epochs in original chronological order.
    pub epochs:            Vec<Vec<Vec<f64>>>,
    /// Original indices of epochs that were kept.
    pub kept_indices:      Vec<usize>,
    /// Original indices of epochs that were rejected.
    pub dropped_indices:   Vec<usize>,
    /// Number of kept epochs that had at least one channel locally repaired.
    pub repaired_epochs:   usize,
    /// Total number of `(epoch, channel)` entries repaired via spherical spline.
    pub repaired_channels: usize,
    /// Learned per-channel peak-to-peak thresholds `τ_c`.
    pub thresholds:        Vec<f64>,
    /// Selected maximum interpolated channels per epoch `ρ*`.
    pub rho:               usize,
    /// Selected consensus bad-channel fraction `κ*`.
    pub kappa:             f64,
}

/// Run local Autoreject on `epochs` (`epochs[e][c][t]`).
///
/// `positions[c]` is channel `c`'s 3D unit-sphere electrode coordinate (or `None`
/// for unpositioned/non-EEG channels).  When fewer than 4 channels have 3D
/// coordinates, interpolation gracefully disables (`ρ = 0`) and Autoreject
/// performs pure cross-validated rejection.
pub fn autoreject(
    epochs:    &[Vec<Vec<f64>>],
    positions: &[Option<[f32; 3]>],
    cfg:       &AutorejectConfig,
) -> AutorejectResult {
    let n_ep = epochs.len();
    let n_ch = epochs.first().map_or(0, Vec::len);
    let n_t  = epochs.first().and_then(|e| e.first()).map_or(0, Vec::len);

    // Guard: need at least 4 epochs and non-empty shape for meaningful K-fold CV.
    if n_ep < 4 || n_ch == 0 || n_t == 0
        || epochs.iter().any(|e| e.len() != n_ch || e.iter().any(|ch| ch.len() != n_t))
    {
        return AutorejectResult {
            epochs:            epochs.to_vec(),
            kept_indices:      (0..n_ep).collect(),
            dropped_indices:   Vec::new(),
            repaired_epochs:   0,
            repaired_channels: 0,
            thresholds:        vec![f64::INFINITY; n_ch],
            rho:               0,
            kappa:             1.0,
        };
    }

    // 1. Per-epoch, per-channel peak-to-peak amplitudes D[e][c].
    let ptp: Vec<Vec<f64>> = epochs.par_iter().map(|ep| {
        ep.iter().map(|ch| peak_to_peak(ch)).collect()
    }).collect();

    // Deterministic K-fold partition (shuffled so contiguous artifact bursts are
    // distributed across folds rather than concentrated in one validation block).
    let n_folds = cfg.n_folds.clamp(2, n_ep);
    let folds = make_folds(n_ep, n_folds);

    // 2. Stage 1 — Cross-validated per-channel thresholds τ_c.
    let n_thresh = cfg.n_thresh.max(8);
    let thresholds: Vec<f64> = (0..n_ch).into_par_iter().map(|c| {
        fit_channel_threshold(epochs, &ptp, &folds, c, n_t, n_thresh)
    }).collect();

    // Identify bad channels per epoch, ranked worst-first by relative exceedance ptp / τ_c.
    let bad_per_epoch: Vec<Vec<usize>> = (0..n_ep).map(|e| {
        let mut bad: Vec<(usize, f64)> = (0..n_ch)
            .filter_map(|c| {
                let th = thresholds[c];
                if th.is_finite() && ptp[e][c] > th {
                    Some((c, ptp[e][c] / th.max(1e-12)))
                } else {
                    None
                }
            })
            .collect();
        bad.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        bad.into_iter().map(|(c, _)| c).collect()
    }).collect();

    // Fast path: if no epoch has any channel exceeding its threshold, keep everything.
    let max_bad = bad_per_epoch.iter().map(Vec::len).max().unwrap_or(0);
    if max_bad == 0 {
        return AutorejectResult {
            epochs:            epochs.to_vec(),
            kept_indices:      (0..n_ep).collect(),
            dropped_indices:   Vec::new(),
            repaired_epochs:   0,
            repaired_channels: 0,
            thresholds,
            rho:               0,
            kappa:             1.0,
        };
    }

    // 3. Stage 2 — Cross-validated (ρ, κ) grid search.
    let pos_f64: Vec<Option<[f64; 3]>> = (0..n_ch)
        .map(|c| positions.get(c).and_then(|&p| p).map(|p| [p[0] as f64, p[1] as f64, p[2] as f64]))
        .collect();
    let n_positioned = pos_f64.iter().filter(|p| p.is_some()).count();

    // Filter candidate ρ values: need at least 3 good positioned channels left to interpolate.
    let mut rhos: Vec<usize> = vec![0];
    if n_positioned >= 4 {
        let max_rho = (n_positioned - 3).min(max_bad);
        for &r in &cfg.rho_candidates {
            if r > 0 && r <= max_rho && !rhos.contains(&r) {
                rhos.push(r);
            }
        }
        // Always include max_rho if none of the standard grid points landed near it.
        if max_rho >= 1 && !rhos.contains(&1) {
            rhos.push(1);
        }
    }
    rhos.sort_unstable();

    let mut kappas: Vec<f64> = cfg.kappa_candidates.iter().copied()
        .filter(|&k| k.is_finite() && k > 0.0 && k <= 1.0)
        .collect();
    if kappas.is_empty() {
        kappas = vec![0.1, 0.2, 0.4, 0.6, 0.8, 1.0];
    }
    kappas.sort_by(|a, b| a.total_cmp(b));

    // Precompute locally repaired epochs for each candidate ρ > 0.
    // Because interpolation depends only on (epoch, ρ) and NOT on κ, we build
    // each repaired epoch once and reuse Perrin spline weights across identical
    // (bad_subset, to_repair) masks.
    let repaired_by_rho: Vec<Vec<Vec<Vec<f64>>>> = {
        let mut spline_cache = SplineCache::new();
        rhos.iter().map(|&rho| {
            if rho == 0 {
                return epochs.to_vec();
            }
            (0..n_ep).map(|e| {
                repair_epoch(&epochs[e], &bad_per_epoch[e], &pos_f64, rho, &mut spline_cache).0
            }).collect()
        }).collect()
    };

    // Precompute robust validation median waveform M_va[fold][c][t] once.
    let val_medians: Vec<Vec<Vec<f64>>> = folds.par_iter().map(|val_idx| {
        let mut med = vec![vec![0.0f64; n_t]; n_ch];
        let mut buf = Vec::with_capacity(val_idx.len());
        for c in 0..n_ch {
            for t in 0..n_t {
                buf.clear();
                for &e in val_idx {
                    buf.push(epochs[e][c][t]);
                }
                med[c][t] = median_in_place(&mut buf);
            }
        }
        med
    }).collect();

    // Evaluate all (ρ_idx, κ) pairs in parallel across CV folds.
    let candidates: Vec<(usize, f64)> = (0..rhos.len())
        .flat_map(|ri| kappas.iter().map(move |&k| (ri, k)))
        .collect();

    let scored: Vec<(usize, f64, f64)> = candidates.par_iter().map(|&(ri, kappa)| {
        let rep = &repaired_by_rho[ri];
        let mut fold_loss_sum = 0.0;
        let mut valid_folds = 0usize;

        for (fi, val_idx) in folds.iter().enumerate() {
            // Training set = all epochs not in val_idx that pass consensus κ.
            let mut sum = vec![vec![0.0f64; n_t]; n_ch];
            let mut n_kept = 0usize;
            for e in 0..n_ep {
                if val_idx.contains(&e) {
                    continue;
                }
                if is_dropped(bad_per_epoch[e].len(), n_ch, kappa) {
                    continue;
                }
                n_kept += 1;
                for c in 0..n_ch {
                    for t in 0..n_t {
                        sum[c][t] += rep[e][c][t];
                    }
                }
            }
            if n_kept == 0 {
                fold_loss_sum = f64::INFINITY;
                break;
            }
            let inv = 1.0 / n_kept as f64;
            let med = &val_medians[fi];
            let mut sq = 0.0;
            for c in 0..n_ch {
                for t in 0..n_t {
                    let d = sum[c][t] * inv - med[c][t];
                    sq += d * d;
                }
            }
            fold_loss_sum += sq.sqrt();
            valid_folds += 1;
        }
        let loss = if valid_folds == folds.len() && fold_loss_sum.is_finite() {
            fold_loss_sum / folds.len() as f64
        } else {
            f64::INFINITY
        };
        (ri, kappa, loss)
    }).collect();

    // Choose (ρ*, κ*) minimizing CV Frobenius error; break near-ties by keeping
    // more epochs (higher κ) and doing less interpolation (smaller ρ).
    let mut best_ri = 0usize;
    let mut best_kappa = 1.0f64;
    let mut best_loss = f64::INFINITY;
    for &(ri, kappa, loss) in &scored {
        if !loss.is_finite() {
            continue;
        }
        let clearly_better = loss < best_loss * (1.0 - 1e-6);
        let tied_and_gentler = (loss - best_loss).abs() <= best_loss.max(1e-12) * 1e-6
            && (kappa > best_kappa || ((kappa - best_kappa).abs() < 1e-12 && rhos[ri] < rhos[best_ri]));
        if !best_loss.is_finite() || clearly_better || tied_and_gentler {
            best_loss  = loss;
            best_ri    = ri;
            best_kappa = kappa;
        }
    }
    let best_rho = rhos[best_ri];

    // 4. Stage 3 — Transform all epochs with (τ*, ρ*, κ*).
    let mut kept_epochs     = Vec::with_capacity(n_ep);
    let mut kept_indices    = Vec::with_capacity(n_ep);
    let mut dropped_indices = Vec::new();
    let mut repaired_epochs = 0usize;
    let mut repaired_channels = 0usize;
    let mut spline_cache = SplineCache::new();

    for e in 0..n_ep {
        let n_bad = bad_per_epoch[e].len();
        if n_bad > 0 && is_dropped(n_bad, n_ch, best_kappa) {
            dropped_indices.push(e);
            continue;
        }
        let (ep_out, n_rep) = if n_bad > 0 && best_rho > 0 {
            repair_epoch(&epochs[e], &bad_per_epoch[e], &pos_f64, best_rho, &mut spline_cache)
        } else {
            (epochs[e].clone(), 0)
        };
        if n_rep > 0 {
            repaired_epochs += 1;
            repaired_channels += n_rep;
        }
        kept_epochs.push(ep_out);
        kept_indices.push(e);
    }

    // Safety guard: never return zero epochs if every epoch would have been dropped.
    if kept_epochs.is_empty() {
        return AutorejectResult {
            epochs:            epochs.to_vec(),
            kept_indices:      (0..n_ep).collect(),
            dropped_indices:   Vec::new(),
            repaired_epochs:   0,
            repaired_channels: 0,
            thresholds,
            rho:               0,
            kappa:             1.0,
        };
    }

    AutorejectResult {
        epochs: kept_epochs,
        kept_indices,
        dropped_indices,
        repaired_epochs,
        repaired_channels,
        thresholds,
        rho: best_rho,
        kappa: best_kappa,
    }
}

/// Consensus drop rule (Jas et al. 2017): an epoch with at least one bad channel
/// is dropped when all channels are bad or its bad-channel fraction reaches `κ`.
#[inline]
fn is_dropped(n_bad: usize, n_ch: usize, kappa: f64) -> bool {
    n_bad > 0 && (n_bad >= n_ch || (n_bad as f64 / n_ch as f64) >= kappa)
}

/// Peak-to-peak amplitude `max(x) − min(x)` over finite samples.
fn peak_to_peak(x: &[f64]) -> f64 {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in x {
        if v.is_finite() {
            if v < lo { lo = v; }
            if v > hi { hi = v; }
        }
    }
    if lo.is_finite() && hi.is_finite() { hi - lo } else { 0.0 }
}

/// Deterministic K-fold split (fixed xorshift64 seed for exact reproducibility).
fn make_folds(n: usize, k: usize) -> Vec<Vec<usize>> {
    let mut order: Vec<usize> = (0..n).collect();
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15 ^ (n as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    for i in (1..n).rev() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let j = (state as usize) % (i + 1);
        order.swap(i, j);
    }
    let mut folds = vec![Vec::new(); k];
    for (idx, ep) in order.into_iter().enumerate() {
        folds[idx % k].push(ep);
    }
    folds
}

/// Exact median of a non-empty slice (mutates order in place).
fn median_in_place(buf: &mut [f64]) -> f64 {
    buf.sort_by(|a, b| a.total_cmp(b));
    let m = buf.len();
    if m % 2 == 1 {
        buf[m / 2]
    } else {
        0.5 * (buf[m / 2 - 1] + buf[m / 2])
    }
}

/// Stage 1: fit optimal peak-to-peak threshold `τ_c` for a single channel `c`
/// using K-fold cross-validation in `O(K · (N + M) · T)` via sorted running sums.
fn fit_channel_threshold(
    epochs:   &[Vec<Vec<f64>>],
    ptp:      &[Vec<f64>],
    folds:    &[Vec<usize>],
    ch:       usize,
    n_t:      usize,
    n_thresh: usize,
) -> f64 {
    let n_ep = epochs.len();
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for row in ptp.iter().take(n_ep) {
        let v = row[ch];
        if v < lo { lo = v; }
        if v > hi { hi = v; }
    }
    // Flat / constant channel: never flag as high-amplitude artifact.
    if !lo.is_finite() || !hi.is_finite() || hi <= 1e-12 || (hi - lo) <= 1e-12 * hi.max(1.0) {
        return f64::INFINITY;
    }

    // Candidate threshold grid spanning [lo, hi * (1 + 1e-6)] so the top point
    // always includes every epoch.
    let hi_pad = hi * (1.0 + 1e-6);
    let grid: Vec<f64> = (0..n_thresh)
        .map(|i| lo + (hi_pad - lo) * (i as f64) / ((n_thresh - 1) as f64))
        .collect();

    let mut total_loss = vec![0.0f64; n_thresh];
    let mut valid_cnt  = vec![0usize; n_thresh];
    let mut med_buf    = Vec::new();
    let mut val_med    = vec![0.0f64; n_t];
    let mut run_sum    = vec![0.0f64; n_t];

    for val_idx in folds {
        // Compute robust validation median waveform for channel `ch`.
        for t in 0..n_t {
            med_buf.clear();
            for &e in val_idx {
                med_buf.push(epochs[e][ch][t]);
            }
            val_med[t] = median_in_place(&mut med_buf);
        }

        // Gather and sort training epochs by their channel PTP ascending.
        let mut train: Vec<(f64, usize)> = (0..n_ep)
            .filter(|e| !val_idx.contains(e))
            .map(|e| (ptp[e][ch], e))
            .collect();
        train.sort_by(|a, b| a.0.total_cmp(&b.0));

        // Sweep threshold grid once, incrementally adding newly admitted training epochs.
        run_sum.fill(0.0);
        let mut ptr = 0usize;
        for (gi, &tau) in grid.iter().enumerate() {
            while ptr < train.len() && train[ptr].0 <= tau {
                let e = train[ptr].1;
                let sig = &epochs[e][ch];
                for t in 0..n_t {
                    run_sum[t] += sig[t];
                }
                ptr += 1;
            }
            if ptr == 0 {
                continue;
            }
            let inv = 1.0 / ptr as f64;
            let mut sq = 0.0;
            for t in 0..n_t {
                let d = run_sum[t] * inv - val_med[t];
                sq += d * d;
            }
            total_loss[gi] += sq.sqrt();
            valid_cnt[gi]  += 1;
        }
    }

    // Select threshold minimizing mean fold loss (break ties toward the larger
    // threshold so clean epochs are not over-rejected).
    let n_folds = folds.len();
    let mut best_tau  = hi_pad;
    let mut best_loss = f64::INFINITY;
    for (gi, &tau) in grid.iter().enumerate() {
        if valid_cnt[gi] != n_folds {
            continue;
        }
        let loss = total_loss[gi] / n_folds as f64;
        if loss <= best_loss * (1.0 + 1e-9)
            && (loss < best_loss * (1.0 - 1e-9) || tau > best_tau)
        {
            best_loss = loss;
            best_tau  = tau;
        }
    }
    // If the optimal threshold sits at the very top of the grid, keep all epochs
    // on this channel (return +∞ so floating-point rounding never triggers a false bad).
    if (best_tau - hi_pad).abs() <= 1e-12 * hi_pad.max(1.0) {
        f64::INFINITY
    } else {
        best_tau
    }
}

/// Locally repair up to `rho` worst bad positioned channels in one epoch using
/// Perrin spherical-spline interpolation from the epoch's good positioned channels.
/// Returns `(repaired_epoch, n_channels_repaired)`.
fn repair_epoch(
    epoch:        &[Vec<f64>],
    bad_ranked:   &[usize],
    positions:    &[Option<[f64; 3]>],
    rho:          usize,
    spline_cache: &mut SplineCache,
) -> (Vec<Vec<f64>>, usize) {
    if rho == 0 || bad_ranked.is_empty() {
        return (epoch.to_vec(), 0);
    }

    // Only positioned bad channels can be interpolated; take up to `rho` worst.
    let mut to_repair: Vec<usize> = bad_ranked.iter().copied()
        .filter(|&c| positions.get(c).and_then(|&p| p).is_some())
        .take(rho)
        .collect();
    if to_repair.is_empty() {
        return (epoch.to_vec(), 0);
    }
    to_repair.sort_unstable();

    // Exclude ALL bad positioned channels from the interpolation basis so a
    // second un-repaired bad channel never contaminates the spline fit.
    let mut bad_pos: Vec<usize> = bad_ranked.iter().copied()
        .filter(|&c| positions.get(c).and_then(|&p| p).is_some())
        .collect();
    bad_pos.sort_unstable();

    let key = (to_repair.clone(), bad_pos.clone());
    let (basis_idx, weights) = spline_cache.entry(key).or_insert_with(|| {
        let basis_idx: Vec<usize> = (0..positions.len())
            .filter(|c| positions[*c].is_some() && !bad_pos.contains(c))
            .collect();
        if basis_idx.len() < 3 {
            return (Vec::new(), Vec::new());
        }
        let basis_pts: Vec<[f64; 3]> = basis_idx.iter()
            .map(|&c| positions[c].unwrap())
            .collect();
        let target_pts: Vec<[f64; 3]> = to_repair.iter()
            .map(|&c| positions[c].unwrap())
            .collect();
        let w = spline::weights(&basis_pts, &target_pts);
        (basis_idx, w)
    });

    if basis_idx.is_empty() || weights.len() != to_repair.len() {
        return (epoch.to_vec(), 0);
    }

    let n_t = epoch[0].len();
    let mut out = epoch.to_vec();
    let mut n_repaired = 0usize;
    for (&target_ch, w) in to_repair.iter().zip(weights.iter()) {
        if w.len() != basis_idx.len() {
            continue;
        }
        let mut recon = vec![0.0f64; n_t];
        for (&src_ch, &wi) in basis_idx.iter().zip(w.iter()) {
            if wi.abs() < 1e-12 {
                continue;
            }
            let src = &epoch[src_ch];
            for t in 0..n_t {
                recon[t] += wi * src[t];
            }
        }
        out[target_ch] = recon;
        n_repaired += 1;
    }
    (out, n_repaired)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsp::epoch;
    use std::f64::consts::PI;

    /// Standard 19-channel 10-20 montage positions for realistic spherical-spline tests.
    fn cap_19() -> (Vec<String>, Vec<Option<[f32; 3]>>) {
        let names: Vec<String> = [
            "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8",
            "T7", "C3", "Cz", "C4", "T8",
            "P7", "P3", "Pz", "P4", "P8", "O1", "O2",
        ].iter().map(|s| s.to_string()).collect();
        let pos = crate::interp::positions_for(&names, None);
        assert!(pos.iter().all(|p| p.is_some()), "all 19 10-20 channels must resolve");
        (names, pos)
    }

    /// Generate a spatially smooth dipolar evoked potential (Gaussian P300 peak
    /// centered at t = 0.3 s, scaled by cosine of angle from Pz) + small deterministic
    /// trial-to-trial background noise.
    fn synthetic_clean_epochs(
        n_epochs: usize,
        pos:      &[Option<[f32; 3]>],
        n_t:      usize,
    ) -> (Vec<Vec<Vec<f64>>>, Vec<Vec<f64>>) {
        let n_ch = pos.len();
        // Smooth dipole centered near Pz (index 14 in cap_19).
        let center = pos[14].unwrap();
        let topo: Vec<f64> = pos.iter().map(|p| {
            let v = p.unwrap();
            let dot = (v[0] * center[0] + v[1] * center[1] + v[2] * center[2]) as f64;
            0.5 + 0.5 * dot
        }).collect();

        let true_erp: Vec<Vec<f64>> = (0..n_ch).map(|c| {
            (0..n_t).map(|t| {
                let ts = -0.2 + t as f64 / 100.0;
                let p300 = 12.0 * (-0.5 * ((ts - 0.30) / 0.06).powi(2)).exp();
                topo[c] * p300
            }).collect()
        }).collect();

        let mut epochs = Vec::with_capacity(n_epochs);
        for e in 0..n_epochs {
            let mut ep = vec![vec![0.0; n_t]; n_ch];
            for c in 0..n_ch {
                for t in 0..n_t {
                    // Mild smooth deterministic background oscillation (~2 µV).
                    let phase = 0.7 * e as f64 + 1.3 * c as f64;
                    let bg = 2.0 * (2.0 * PI * 6.0 * (t as f64 / 100.0) + phase).sin();
                    ep[c][t] = true_erp[c][t] + bg;
                }
            }
            epochs.push(ep);
        }
        (epochs, true_erp)
    }

    #[test]
    fn repairs_localized_single_channel_artifacts_and_drops_global_bursts() {
        let (names, pos) = cap_19();
        let n_t = 100; // -0.2..0.8 s at 100 Hz
        let times = epoch::grid(-0.2, 0.8, 100.0);
        let (mut epochs, true_erp) = synthetic_clean_epochs(24, &pos, n_t);

        // Inject localized single-channel electrode pops (+250 µV) on epochs 2, 7, 13 (at Cz = idx 9).
        for &e in &[2usize, 7, 13] {
            for t in 40..55 {
                epochs[e][9][t] += 250.0;
            }
        }
        // Inject massive global muscle bursts (+300 µV on 12 channels) on epochs 5, 18.
        for &e in &[5usize, 18] {
            for c in 0..12 {
                for t in 20..70 {
                    epochs[e][c][t] += 300.0 * if (t + c) % 2 == 0 { 1.0 } else { -1.0 };
                }
            }
        }

        let raw_erp = epoch::average(times.clone(), &names, &epochs, None);
        let res = autoreject(&epochs, &pos, &AutorejectConfig::default());
        let clean_erp = epoch::average(times, &names, &res.epochs, None);

        // Global burst epochs must be dropped.
        assert!(res.dropped_indices.contains(&5), "burst epoch 5 should be dropped: {:?}", res.dropped_indices);
        assert!(res.dropped_indices.contains(&18), "burst epoch 18 should be dropped: {:?}", res.dropped_indices);
        // Localized single-channel pop epochs should be repaired rather than all dropped.
        assert!(res.repaired_epochs >= 2, "expected localized repair, got repaired={} dropped={:?} rho={} kappa={}",
            res.repaired_epochs, res.dropped_indices, res.rho, res.kappa);
        assert!(res.epochs.len() >= 20, "expected >=20 epochs kept, got {}", res.epochs.len());

        // Cleaned ERP must be dramatically closer to ground-truth ERP than raw average.
        let rms = |erp: &epoch::Erp| -> f64 {
            let mut sq = 0.0;
            for c in 0..names.len() {
                for t in 0..n_t {
                    let d = erp.channels[c].mean[t] - true_erp[c][t];
                    sq += d * d;
                }
            }
            (sq / (names.len() * n_t) as f64).sqrt()
        };
        let err_raw   = rms(&raw_erp);
        let err_clean = rms(&clean_erp);
        assert!(
            err_clean < err_raw * 0.25,
            "Autoreject should slash ERP error: raw={err_raw:.3} µV, clean={err_clean:.3} µV"
        );
    }

    #[test]
    fn clean_epochs_stay_intact() {
        let (_names, pos) = cap_19();
        let (epochs, _) = synthetic_clean_epochs(20, &pos, 80);
        let res = autoreject(&epochs, &pos, &AutorejectConfig::default());
        assert!(
            res.dropped_indices.len() <= 2,
            "clean synthetic epochs should not suffer heavy rejection (dropped {})",
            res.dropped_indices.len()
        );
    }

    #[test]
    fn gracefully_handles_unpositioned_channels_and_tiny_epoch_counts() {
        // Fewer than 4 epochs → passthrough with zero drops.
        let tiny = vec![vec![vec![1.0; 20]; 4]; 3];
        let res_tiny = autoreject(&tiny, &[None; 4], &AutorejectConfig::default());
        assert_eq!(res_tiny.epochs.len(), 3);
        assert!(res_tiny.dropped_indices.is_empty());

        // Unpositioned channels (e.g., bipolar montage) → ρ = 0, still drops huge burst epoch.
        let mut unpos = vec![vec![vec![0.0; 40]; 6]; 16];
        for (e, ep) in unpos.iter_mut().enumerate() {
            for (c, ch) in ep.iter_mut().enumerate() {
                for (t, v) in ch.iter_mut().enumerate() {
                    *v = 5.0 * (2.0 * PI * (t as f64 / 40.0) + 0.3 * e as f64 + 0.5 * c as f64).sin();
                }
            }
        }
        // Massive burst on epoch 4 across all 6 channels.
        for c in 0..6 {
            for t in 10..30 {
                unpos[4][c][t] += 400.0;
            }
        }
        let res = autoreject(&unpos, &[None; 6], &AutorejectConfig::default());
        assert_eq!(res.rho, 0, "no 3D positions ⇒ no spline interpolation");
        assert!(res.dropped_indices.contains(&4), "burst epoch 4 should still be dropped");
    }
}
