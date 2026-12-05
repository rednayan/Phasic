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

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use rayon::prelude::*;
use crate::interp::spline;

/// Cache of Perrin spherical-spline interpolation plans keyed by
/// `(sorted_channels_to_repair, sorted_all_bad_positioned_channels)`.
type SplineCache = HashMap<(Vec<usize>, Vec<usize>), (Vec<usize>, Vec<Vec<f64>>)>;

/// Sparse per-epoch repaired channel overrides: `(channel_index, repaired_trace)`.
type RepairedDeltas = Vec<(usize, Vec<f64>)>;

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
            kappa_candidates: vec![0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0],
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
    autoreject_cancellable(epochs, positions, cfg, None)
        .expect("uncancellable autoreject never returns None")
}

/// Cancellable variant of [`autoreject`]: checks `cancel` cooperatively across
/// Stage 1, spline precomputation, and Stage 2 CV, returning `None` if cancelled.
pub fn autoreject_cancellable(
    epochs:    &[Vec<Vec<f64>>],
    positions: &[Option<[f32; 3]>],
    cfg:       &AutorejectConfig,
    cancel:    Option<&AtomicBool>,
) -> Option<AutorejectResult> {
    let is_cancelled = || cancel.is_some_and(|c| c.load(Ordering::Relaxed));

    let n_ep = epochs.len();
    let n_ch = epochs.first().map_or(0, Vec::len);
    let n_t  = epochs.first().and_then(|e| e.first()).map_or(0, Vec::len);

    // Guard: need at least 4 epochs and non-empty shape for meaningful K-fold CV.
    if n_ep < 4 || n_ch == 0 || n_t == 0
        || epochs.iter().any(|e| e.len() != n_ch || e.iter().any(|ch| ch.len() != n_t))
    {
        return Some(AutorejectResult {
            epochs:            epochs.to_vec(),
            kept_indices:      (0..n_ep).collect(),
            dropped_indices:   Vec::new(),
            repaired_epochs:   0,
            repaired_channels: 0,
            thresholds:        vec![f64::INFINITY; n_ch],
            rho:               0,
            kappa:             1.0,
        });
    }

    // 0. Per-channel static DC centering: compute each channel's across-epoch
    //    median temporal mean so Stage 1/2 CV losses and Perrin spherical-spline
    //    interpolation remain strictly invariant to electrode polarization DC
    //    offsets even when baseline correction is disabled.  Restored in Stage 3.
    let dc: Vec<f64> = (0..n_ch).map(|c| {
        let mut ep_means: Vec<f64> = (0..n_ep).map(|e| {
            let mut s = 0.0;
            let mut cnt = 0usize;
            for &v in &epochs[e][c] {
                if v.is_finite() {
                    s += v;
                    cnt += 1;
                }
            }
            if cnt > 0 { s / cnt as f64 } else { 0.0 }
        }).collect();
        median_in_place(&mut ep_means)
    }).collect();
    let has_dc = dc.iter().any(|&v| v.abs() > 1e-9);
    let work: Vec<Vec<Vec<f64>>> = if has_dc {
        epochs.par_iter().map(|ep| {
            ep.iter().enumerate().map(|(c, ch)| {
                let off = dc[c];
                ch.iter().map(|&v| v - off).collect()
            }).collect()
        }).collect()
    } else {
        epochs.to_vec()
    };

    if is_cancelled() { return None; }

    // 1. Per-epoch, per-channel peak-to-peak amplitudes D[e][c].
    let ptp: Vec<Vec<f64>> = work.par_iter().map(|ep| {
        ep.iter().map(|ch| peak_to_peak(ch)).collect()
    }).collect();

    // Deterministic K-fold partition (shuffled so contiguous artifact bursts are
    // distributed across folds rather than concentrated in one validation block).
    let n_folds = cfg.n_folds.clamp(2, n_ep);
    let folds = make_folds(n_ep, n_folds);

    // 2. Stage 1 — Cross-validated per-channel thresholds τ_c (quantile grid).
    let n_thresh = cfg.n_thresh.max(8);
    let thresholds: Vec<f64> = (0..n_ch).into_par_iter().map(|c| {
        fit_channel_threshold(&work, &ptp, &folds, c, n_t, n_thresh, cancel)
    }).collect();
    if is_cancelled() { return None; }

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
        return Some(AutorejectResult {
            epochs:            epochs.to_vec(),
            kept_indices:      (0..n_ep).collect(),
            dropped_indices:   Vec::new(),
            repaired_epochs:   0,
            repaired_channels: 0,
            thresholds,
            rho:               0,
            kappa:             1.0,
        });
    }

    // 3. Stage 2 — Cross-validated (ρ, κ) grid search.
    let pos_f64: Vec<Option<[f64; 3]>> = (0..n_ch)
        .map(|c| positions.get(c).and_then(|&p| p).map(|p| [p[0] as f64, p[1] as f64, p[2] as f64]))
        .collect();
    let mut pos_chs: Vec<usize> = Vec::new();
    let mut pos_pts: Vec<[f64; 3]> = Vec::new();
    let mut ch_to_pos: Vec<Option<usize>> = vec![None; n_ch];
    for (c, &p) in pos_f64.iter().enumerate() {
        if let Some(pt) = p {
            ch_to_pos[c] = Some(pos_chs.len());
            pos_chs.push(c);
            pos_pts.push(pt);
        }
    }
    let n_positioned = pos_chs.len();

    // Filter candidate ρ values: need at least 3 good positioned channels left to interpolate.
    let mut rhos: Vec<usize> = vec![0];
    if n_positioned >= 4 {
        let max_rho = (n_positioned - 3).min(max_bad);
        for &r in &cfg.rho_candidates {
            if r > 0 && r <= max_rho && !rhos.contains(&r) {
                rhos.push(r);
            }
        }
        // Always include 1 if none of the standard grid points landed there.
        if max_rho >= 1 && !rhos.contains(&1) {
            rhos.push(1);
        }
    }
    rhos.sort_unstable();

    let mut kappas: Vec<f64> = cfg.kappa_candidates.iter().copied()
        .filter(|&k| k.is_finite() && (0.0..=1.0).contains(&k))
        .collect();
    if kappas.is_empty() {
        kappas = vec![0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0];
    }
    kappas.sort_by(|a, b| a.total_cmp(b));

    // Precompute the Perrin spherical-spline Gram matrix ONCE across all positioned
    // channels, then solve every unique `(to_repair, bad_pos)` subset in parallel.
    let spline_plans: SplineCache = if rhos.len() > 1 && n_positioned >= 4 {
        let gram = spline::gram_matrix(&pos_pts);
        let mut unique_keys: HashSet<(Vec<usize>, Vec<usize>)> = HashSet::new();
        for &rho in rhos.iter().filter(|&&r| r > 0) {
            for bad_ranked in &bad_per_epoch {
                if let Some(key) = repair_mask_key(bad_ranked, &ch_to_pos, rho) {
                    unique_keys.insert(key);
                }
            }
        }
        let keys_vec: Vec<(Vec<usize>, Vec<usize>)> = unique_keys.into_iter().collect();
        let solved: Vec<((Vec<usize>, Vec<usize>), (Vec<usize>, Vec<Vec<f64>>))> = keys_vec
            .into_par_iter()
            .map(|(to_repair, bad_pos)| {
                let basis_ch: Vec<usize> = pos_chs.iter().copied()
                    .filter(|c| !bad_pos.contains(c))
                    .collect();
                if basis_ch.len() < 3 {
                    return ((to_repair, bad_pos), (Vec::new(), Vec::new()));
                }
                let good_pos_idx: Vec<usize> = basis_ch.iter()
                    .filter_map(|&c| ch_to_pos[c])
                    .collect();
                let target_pos_idx: Vec<usize> = to_repair.iter()
                    .filter_map(|&c| ch_to_pos[c])
                    .collect();
                let w = spline::weights_from_gram(&gram, n_positioned, &good_pos_idx, &target_pos_idx);
                ((to_repair, bad_pos), (basis_ch, w))
            })
            .collect();
        solved.into_iter().collect()
    } else {
        SplineCache::new()
    };
    if is_cancelled() { return None; }

    // Precompute sparse repaired channel overrides per `(rho, epoch)` in parallel
    // (only the `≤ rho` repaired channels are stored, avoiding cloning untouched channels).
    let repaired_deltas: Vec<Vec<RepairedDeltas>> = rhos.iter().map(|&rho| {
        if rho == 0 {
            return vec![Vec::new(); n_ep];
        }
        (0..n_ep).into_par_iter().map(|e| {
            if is_cancelled() {
                return Vec::new();
            }
            repair_epoch_deltas(&work[e], &bad_per_epoch[e], &ch_to_pos, rho, &spline_plans)
        }).collect()
    }).collect();
    if is_cancelled() { return None; }

    // Map each epoch to its owning validation fold and precompute robust validation
    // median waveforms `M_va[fold][c][t]` once in parallel.
    let mut fold_of = vec![0usize; n_ep];
    for (fi, val_idx) in folds.iter().enumerate() {
        for &e in val_idx {
            fold_of[e] = fi;
        }
    }
    let val_medians: Vec<Vec<Vec<f64>>> = folds.par_iter().map(|val_idx| {
        let mut med = vec![vec![0.0f64; n_t]; n_ch];
        let mut buf = Vec::with_capacity(val_idx.len());
        for c in 0..n_ch {
            for t in 0..n_t {
                buf.clear();
                for &e in val_idx {
                    buf.push(work[e][c][t]);
                }
                med[c][t] = median_in_place(&mut buf);
            }
        }
        med
    }).collect();
    if is_cancelled() { return None; }

    // Pre-sort epochs ascending by `n_bad` so sweeping `κ` ascending admits epochs
    // monotonically: `sum_train(fold) = sum_all − sum_val[fold]` evaluates all
    // `(κ, fold)` pairs in a single pass per `ρ` (exact, bit-for-bit equivalent).
    let mut ep_order: Vec<usize> = (0..n_ep).collect();
    ep_order.sort_by_key(|&e| bad_per_epoch[e].len());

    let scored_by_rho: Vec<Vec<(usize, f64, f64)>> = (0..rhos.len()).into_par_iter().map(|ri| {
        let deltas = &repaired_deltas[ri];
        let mut sum_all = vec![vec![0.0f64; n_t]; n_ch];
        let mut sum_val = vec![vec![vec![0.0f64; n_t]; n_ch]; n_folds];
        let mut cnt_all = 0usize;
        let mut cnt_val = vec![0usize; n_folds];
        let mut ptr = 0usize;
        let mut out = Vec::with_capacity(kappas.len());

        for &kappa in &kappas {
            if is_cancelled() {
                break;
            }
            while ptr < ep_order.len() && !is_dropped(bad_per_epoch[ep_order[ptr]].len(), n_ch, kappa) {
                let e = ep_order[ptr];
                let fi = fold_of[e];
                cnt_all += 1;
                cnt_val[fi] += 1;
                let ep_deltas = &deltas[e];
                for c in 0..n_ch {
                    let trace = ep_deltas.iter()
                        .find(|&&(ch, _)| ch == c)
                        .map_or(work[e][c].as_slice(), |(_, v)| v.as_slice());
                    let sa = &mut sum_all[c];
                    let sv = &mut sum_val[fi][c];
                    for t in 0..n_t {
                        let v = trace[t];
                        sa[t] += v;
                        sv[t] += v;
                    }
                }
                ptr += 1;
            }

            let mut fold_loss_sum = 0.0;
            let mut valid_folds = 0usize;
            for fi in 0..n_folds {
                let n_kept = cnt_all - cnt_val[fi];
                if n_kept == 0 {
                    fold_loss_sum = f64::INFINITY;
                    break;
                }
                let inv = 1.0 / n_kept as f64;
                let med = &val_medians[fi];
                let sv = &sum_val[fi];
                let mut sq = 0.0;
                for c in 0..n_ch {
                    let sa_c = &sum_all[c];
                    let sv_c = &sv[c];
                    let med_c = &med[c];
                    for t in 0..n_t {
                        let d = (sa_c[t] - sv_c[t]) * inv - med_c[t];
                        sq += d * d;
                    }
                }
                fold_loss_sum += sq.sqrt();
                valid_folds += 1;
            }
            let loss = if valid_folds == n_folds && fold_loss_sum.is_finite() {
                fold_loss_sum / n_folds as f64
            } else {
                f64::INFINITY
            };
            out.push((ri, kappa, loss));
        }
        out
    }).collect();
    if is_cancelled() { return None; }

    // Choose (ρ*, κ*) minimizing CV Frobenius error; break near-ties by keeping
    // more epochs (higher κ) and doing less interpolation (smaller ρ).
    let mut best_ri = 0usize;
    let mut best_kappa = 1.0f64;
    let mut best_loss = f64::INFINITY;
    for &(ri, kappa, loss) in scored_by_rho.iter().flatten() {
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

    // 4. Stage 3 — Transform all epochs with (τ*, ρ*, κ*), reusing precomputed deltas
    //    and restoring each channel's static DC offset.
    let mut kept_epochs       = Vec::with_capacity(n_ep);
    let mut kept_indices      = Vec::with_capacity(n_ep);
    let mut dropped_indices   = Vec::new();
    let mut repaired_epochs   = 0usize;
    let mut repaired_channels = 0usize;
    let best_deltas = &repaired_deltas[best_ri];

    for e in 0..n_ep {
        let n_bad = bad_per_epoch[e].len();
        if n_bad > 0 && is_dropped(n_bad, n_ch, best_kappa) {
            dropped_indices.push(e);
            continue;
        }
        let mut ep_out = epochs[e].clone();
        let deltas_e = &best_deltas[e];
        if !deltas_e.is_empty() {
            for (ch, recon) in deltas_e {
                let off = dc[*ch];
                ep_out[*ch] = if has_dc {
                    recon.iter().map(|&v| v + off).collect()
                } else {
                    recon.clone()
                };
            }
            repaired_epochs += 1;
            repaired_channels += deltas_e.len();
        }
        kept_epochs.push(ep_out);
        kept_indices.push(e);
    }

    // Safety guard: never return zero epochs if every epoch would have been dropped.
    if kept_epochs.is_empty() {
        return Some(AutorejectResult {
            epochs:            epochs.to_vec(),
            kept_indices:      (0..n_ep).collect(),
            dropped_indices:   Vec::new(),
            repaired_epochs:   0,
            repaired_channels: 0,
            thresholds,
            rho:               0,
            kappa:             1.0,
        });
    }

    Some(AutorejectResult {
        epochs: kept_epochs,
        kept_indices,
        dropped_indices,
        repaired_epochs,
        repaired_channels,
        thresholds,
        rho: best_rho,
        kappa: best_kappa,
    })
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

/// Exact median of a non-empty slice in O(M) average time (mutates order in place).
fn median_in_place(buf: &mut [f64]) -> f64 {
    let m = buf.len();
    let mid = m / 2;
    let (_, &mut hi, _) = buf.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    if m % 2 == 1 {
        hi
    } else {
        let lo = buf[..mid].iter().copied().fold(f64::NEG_INFINITY, f64::max);
        0.5 * (lo + hi)
    }
}

/// Stage 1: fit optimal peak-to-peak threshold `τ_c` for a single channel `c`
/// using K-fold cross-validation in `O(K · (N + M) · T)` over a deduplicated
/// empirical quantile grid (invariant to extreme outlier spikes).
fn fit_channel_threshold(
    epochs:   &[Vec<Vec<f64>>],
    ptp:      &[Vec<f64>],
    folds:    &[Vec<usize>],
    ch:       usize,
    n_t:      usize,
    n_thresh: usize,
    cancel:   Option<&AtomicBool>,
) -> f64 {
    let n_ep = epochs.len();
    let mut sorted_ptp: Vec<f64> = ptp.iter().take(n_ep).map(|row| row[ch]).collect();
    sorted_ptp.sort_by(|a, b| a.total_cmp(b));
    let lo = sorted_ptp.first().copied().unwrap_or(f64::INFINITY);
    let hi = sorted_ptp.last().copied().unwrap_or(f64::NEG_INFINITY);
    // Flat / constant channel: never flag as high-amplitude artifact.
    if !lo.is_finite() || !hi.is_finite() || hi <= 1e-12 || (hi - lo) <= 1e-12 * hi.max(1.0) {
        return f64::INFINITY;
    }

    // Deduplicated empirical quantile grid over `sorted_ptp`, plus `hi_pad` at the
    // top so every epoch is always admitted at the upper boundary.
    let hi_pad = hi * (1.0 + 1e-6);
    let eps = 1e-12 * hi.max(1.0);
    let mut grid: Vec<f64> = Vec::with_capacity(n_thresh + 1);
    let last_idx = (n_ep - 1) as f64;
    let denom = (n_thresh - 1).max(1) as f64;
    for i in 0..n_thresh {
        let pos = last_idx * (i as f64) / denom;
        let idx0 = (pos.floor() as usize).min(n_ep - 1);
        let idx1 = (idx0 + 1).min(n_ep - 1);
        let frac = pos - idx0 as f64;
        let q = sorted_ptp[idx0] + (sorted_ptp[idx1] - sorted_ptp[idx0]) * frac;
        if grid.last().is_none_or(|&prev| q - prev > eps) {
            grid.push(q);
        }
    }
    if grid.last().is_none_or(|&prev| hi_pad - prev > eps) {
        grid.push(hi_pad);
    }

    let m = grid.len();
    let mut total_loss = vec![0.0f64; m];
    let mut valid_cnt  = vec![0usize; m];
    let mut med_buf    = Vec::new();
    let mut val_med    = vec![0.0f64; n_t];
    let mut run_sum    = vec![0.0f64; n_t];

    for val_idx in folds {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return f64::INFINITY;
        }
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

/// Build the canonical `(sorted_to_repair, sorted_bad_positioned)` cache key for
/// an epoch's ranked bad channels at interpolation cap `rho`.
fn repair_mask_key(
    bad_ranked: &[usize],
    ch_to_pos:  &[Option<usize>],
    rho:        usize,
) -> Option<(Vec<usize>, Vec<usize>)> {
    if rho == 0 || bad_ranked.is_empty() {
        return None;
    }
    let mut to_repair: Vec<usize> = bad_ranked.iter().copied()
        .filter(|&c| ch_to_pos.get(c).and_then(|&p| p).is_some())
        .take(rho)
        .collect();
    if to_repair.is_empty() {
        return None;
    }
    to_repair.sort_unstable();
    let mut bad_pos: Vec<usize> = bad_ranked.iter().copied()
        .filter(|&c| ch_to_pos.get(c).and_then(|&p| p).is_some())
        .collect();
    bad_pos.sort_unstable();
    Some((to_repair, bad_pos))
}

/// Locally repair up to `rho` worst bad positioned channels in one epoch using
/// precomputed Perrin spherical-spline plans, returning only the repaired
/// `(channel_idx, trace)` overrides.
fn repair_epoch_deltas(
    epoch:        &[Vec<f64>],
    bad_ranked:   &[usize],
    ch_to_pos:    &[Option<usize>],
    rho:          usize,
    spline_plans: &SplineCache,
) -> RepairedDeltas {
    let Some(key) = repair_mask_key(bad_ranked, ch_to_pos, rho) else {
        return Vec::new();
    };
    let Some((basis_idx, weights)) = spline_plans.get(&key) else {
        return Vec::new();
    };
    let to_repair = &key.0;
    if basis_idx.is_empty() || weights.len() != to_repair.len() {
        return Vec::new();
    }

    let n_t = epoch[0].len();
    let mut out = Vec::with_capacity(to_repair.len());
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
        out.push((target_ch, recon));
    }
    out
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

    #[test]
    fn survives_large_per_channel_dc_offsets() {
        let (names, pos) = cap_19();
        let n_t = 100;
        let times = epoch::grid(-0.2, 0.8, 100.0);
        let (mut epochs, true_erp) = synthetic_clean_epochs(24, &pos, n_t);

        // Add BioSemi-scale static per-channel DC offsets (±15,000 µV).
        let dc_offsets: Vec<f64> = (0..names.len())
            .map(|c| -15_000.0 + 1_650.0 * c as f64)
            .collect();
        for ep in &mut epochs {
            for (c, ch) in ep.iter_mut().enumerate() {
                for v in ch.iter_mut() {
                    *v += dc_offsets[c];
                }
            }
        }
        // Inject localized single-channel pops (+250 µV on Cz) & global bursts (+300 µV).
        for &e in &[2usize, 7, 13] {
            for t in 40..55 {
                epochs[e][9][t] += 250.0;
            }
        }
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

        assert!(res.dropped_indices.contains(&5), "burst epoch 5 should be dropped");
        assert!(res.dropped_indices.contains(&18), "burst epoch 18 should be dropped");
        assert!(res.repaired_epochs >= 2, "expected localized repair under ±15mV DC, got repaired={} rho={} kappa={}",
            res.repaired_epochs, res.rho, res.kappa);

        let rms = |erp: &epoch::Erp| -> f64 {
            let mut sq = 0.0;
            for c in 0..names.len() {
                for t in 0..n_t {
                    let d = (erp.channels[c].mean[t] - dc_offsets[c]) - true_erp[c][t];
                    sq += d * d;
                }
            }
            (sq / (names.len() * n_t) as f64).sqrt()
        };
        assert!(rms(&clean_erp) < rms(&raw_erp) * 0.25,
            "Autoreject under DC offsets should slash error: raw={:.3}, clean={:.3}",
            rms(&raw_erp), rms(&clean_erp));
    }

    #[test]
    fn quantile_grid_handles_extreme_outlier_without_losing_resolution() {
        let n_ep = 44;
        let n_t = 120;
        let mut epochs = vec![vec![vec![0.0; n_t]; 1]; n_ep];
        for (e, ep) in epochs.iter_mut().enumerate() {
            for t in 0..n_t {
                let ts = -0.2 + t as f64 / 120.0;
                let erp = 8.0 * (-0.5 * ((ts - 0.3) / 0.05).powi(2)).exp();
                let bg = 6.0 * (2.0 * PI * 7.0 * (t as f64 / 120.0) + 0.9 * e as f64).sin();
                ep[0][t] = erp + bg;
            }
        }
        // 3 moderate artifacts (+140 µV) + 1 extreme electrode pop (+5000 µV)
        for &e in &[5usize, 15, 25] {
            for t in 40..65 {
                epochs[e][0][t] += 140.0;
            }
        }
        for t in 50..60 {
            epochs[35][0][t] += 5000.0;
        }
        let res = autoreject(&epochs, &[None], &AutorejectConfig::default());
        for &e in &[5usize, 15, 25, 35] {
            assert!(res.dropped_indices.contains(&e),
                "expected artifact epoch {e} to be flagged despite 5000 µV outlier; dropped={:?} tau={:.1}",
                res.dropped_indices, res.thresholds[0]);
        }
    }

    #[test]
    fn kappa_zero_rejects_single_bad_channel_on_high_density_unpositioned_cap() {
        let n_ep = 20;
        let n_ch = 32; // 1/32 = 0.03125 < 0.05 ⇒ requires κ = 0.0 to drop 1-channel spikes when ρ = 0
        let n_t = 60;
        let mut epochs = vec![vec![vec![0.0; n_t]; n_ch]; n_ep];
        for (e, ep) in epochs.iter_mut().enumerate() {
            for (c, ch) in ep.iter_mut().enumerate() {
                for (t, v) in ch.iter_mut().enumerate() {
                    *v = 4.0 * (2.0 * PI * (t as f64 / 60.0) + 0.4 * e as f64 + 0.2 * c as f64).sin();
                }
            }
        }
        // Massive single-channel spike on epoch 7, channel 3 only.
        for t in 15..35 {
            epochs[7][3][t] += 500.0;
        }
        let res = autoreject(&epochs, &vec![None; n_ch], &AutorejectConfig::default());
        assert_eq!(res.rho, 0);
        assert!(res.dropped_indices.contains(&7),
            "κ=0.0 should drop single-channel spike on unpositioned 32-ch cap; dropped={:?} kappa={}",
            res.dropped_indices, res.kappa);
    }
}
