//! ZapLine & ZapLine-plus — Spatial-spectral power-line noise removal via
//! Denoising Source Separation (DSS / GEVD) (de Cheveigné, *NeuroImage* 2020;
//! Klug & Kloosterman, *Human Brain Mapping* 2022).
//!
//! Pure Rust, zero external crates beyond `rustfft`, `rayon`, and `phasic_core::linalg`.
//!
//! ## Why ZapLine beats a notch filter
//! A notch filter carves a spectral hole at 50/60 Hz across *every* channel
//! (destroying genuine gamma activity and introducing temporal ringing around
//! ERPs).  ZapLine instead:
//! 1. Splits multichannel data `X = X_smooth + X_res` using an exact `O(T)`
//!    fractional-period zero-phase moving-average comb filter whose zeros sit
//!    at `f_line, 2·f_line, 3·f_line, …` (attenuation ~50–220 dB at harmonics).
//! 2. Computes total spatial covariance `C₀` of `X_res` and narrowband
//!    harmonic-biased covariance `C₁` around `k·f_line ± Δf`.
//! 3. Solves exact rank-truncating PCA-whitened DSS (`dss0`: `Wᵀ·C₀·W = I`,
//!    `Wᵀ·C₁·W = Λ`), safely handling rank-deficient / CAR-referenced or
//!    duplicate channels without ridge bias.
//! 4. Projects out *only* the top `r` line-noise spatial components from `X_res`
//!    via low-rank `O(r·C·T)` update (`X_res − A_r·(W_rᵀ·X_res)`) and recombines
//!    `X_clean = X_smooth + X_res_clean`.
//!
//! **ZapLine-plus** extends this with pre-clean log-PSD presence gating,
//! fine-peak frequency tracking (`±0.4 Hz`), outlier + post-clean spectral
//! verification (stepping up while residual peaks remain and stepping back if
//! cleaning would carve a notch-like dip `< −1.5 dB`), alternate-mains (`50` vs
//! `60 Hz`) mismatch detection, and parallel cosine-crossfaded adaptive chunks.

use std::f64::consts::PI;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use rayon::prelude::*;
use rustfft::{num_complex::Complex, FftPlanner};
use crate::linalg::{jacobi_eigen, Matrix};

/// Configuration for [`zapline_clean`].
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ZapLineConfig {
    /// Fundamental mains frequency in Hz (typically `50.0` or `60.0`).
    pub line_hz: f64,
    /// Number of DSS line-noise components to remove (`None` = automatic
    /// Klug & Kloosterman 2022 outlier + spectral-verified selection).
    pub n_remove: Option<usize>,
    /// Optional adaptive chunk duration in seconds (e.g., `Some(30.0)`) to
    /// track drifting line-noise topography; `None` cleans whole-signal.
    pub chunk_s: Option<f64>,
    /// Half-width (Hz) around each harmonic `k·line_hz` for the DSS bias
    /// covariance `C₁` (default `0.35` Hz, absorbs minor grid drift).
    pub harm_bw_hz: f64,
    /// Minimum eigenvalue score floor `λₖ ∈ [0, 1]` used as a lower bound in
    /// automatic outlier detection (default `0.04`).
    pub min_score: f64,
}

impl Default for ZapLineConfig {
    fn default() -> Self {
        Self {
            line_hz:    50.0,
            n_remove:   None,
            chunk_s:    Some(30.0),
            harm_bw_hz: 0.35,
            min_score:  0.04,
        }
    }
}

/// Summary returned by [`zapline_clean`] / [`zapline_clean_with_progress`].
#[derive(Clone, Debug, Default)]
pub struct ZapLineReport {
    /// Target line frequency (Hz).
    pub line_hz:            f64,
    /// Fine peak frequency (Hz) tracked near `line_hz` (median across chunks).
    pub detected_hz:        f64,
    /// Number of chunks processed.
    pub n_chunks:           usize,
    /// Components removed per chunk.
    pub removed_components: Vec<usize>,
    /// Leading DSS eigenvalue scores per chunk (diagnostic).
    pub top_scores:         Vec<f64>,
    /// Median-channel line-noise SNR (dB above flanking floor) before cleaning.
    pub snr_before_db:      f64,
    /// Median-channel line-noise SNR (dB above flanking floor) after cleaning.
    pub snr_after_db:       f64,
    /// Optional alternate mains frequency `(alt_hz, snr_db)` when probing 50 vs 60 Hz.
    pub alt_mains:          Option<(f64, f64)>,
}

/// Apply ZapLine / ZapLine-plus to multichannel signals `channels` (`C × T`).
///
/// Requires at least 3 channels and `0 < line_hz < fs / 2`; otherwise safely
/// returns a clone of `channels` with an empty report.
pub fn zapline_clean(
    channels: &[Vec<f64>],
    fs:       f64,
    cfg:      &ZapLineConfig,
) -> (Vec<Vec<f64>>, ZapLineReport) {
    zapline_clean_with_progress(channels, fs, cfg, None)
}

/// Same as [`zapline_clean`], updating `progress` (`0..=100`) as parallel chunks complete.
pub fn zapline_clean_with_progress(
    channels: &[Vec<f64>],
    fs:       f64,
    cfg:      &ZapLineConfig,
    progress: Option<&AtomicU32>,
) -> (Vec<Vec<f64>>, ZapLineReport) {
    zapline_clean_with_cancel(channels, fs, cfg, progress, None)
        .expect("uncancelled zapline always returns a result")
}

/// Same as [`zapline_clean_with_progress`], aborting early and returning `None` when
/// `cancel` is set.
pub fn zapline_clean_with_cancel(
    channels: &[Vec<f64>],
    fs:       f64,
    cfg:      &ZapLineConfig,
    progress: Option<&AtomicU32>,
    cancel:   Option<&std::sync::atomic::AtomicBool>,
) -> Option<(Vec<Vec<f64>>, ZapLineReport)> {
    let is_cancelled = || cancel.is_some_and(|c| c.load(Ordering::Relaxed));
    if is_cancelled() { return None; }
    let c = channels.len();
    let t = channels.first().map_or(0, Vec::len);
    let mut report = ZapLineReport {
        line_hz:     cfg.line_hz,
        detected_hz: cfg.line_hz,
        ..Default::default()
    };

    if c < 3 || t < 16 || fs <= 0.0 || !cfg.line_hz.is_finite()
        || cfg.line_hz <= 0.0 || cfg.line_hz >= fs * 0.49
        || channels.iter().any(|ch| ch.len() != t)
    {
        return Some((channels.to_vec(), report));
    }

    // Probe alternate mains frequency (50 vs 60 Hz) on up to the first 30 s so the UI
    // can warn when BIDS metadata or user settings picked the wrong grid frequency.
    let alt_hz = if (45.0..=55.0).contains(&cfg.line_hz) {
        Some(60.0)
    } else if (55.0..=65.0).contains(&cfg.line_hz) {
        Some(50.0)
    } else {
        None
    };
    if let Some(ahz) = alt_hz.filter(|&f| f < fs * 0.49) {
        if is_cancelled() { return None; }
        let probe_len = t.min((30.0 * fs).round() as usize);
        let probe: Vec<Vec<f64>> = channels.iter().map(|ch| ch[..probe_len].to_vec()).collect();
        let (alt_med_snr, _, _) = measure_line_snr(&probe, fs, ahz);
        report.alt_mains = Some((ahz, alt_med_snr));
    }

    // Decide chunking: adaptive overlap-add with cosine crossfade when long enough.
    let chunk_len = cfg.chunk_s
        .filter(|&s| s.is_finite() && s > 1.0)
        .map(|s| (s * fs).round() as usize)
        .unwrap_or(t)
        .max(256);

    if t <= chunk_len + chunk_len / 4 {
        if is_cancelled() { return None; }
        if let Some(p) = progress { p.store(25, Ordering::Relaxed); }
        let b = clean_block(channels, fs, cfg);
        if is_cancelled() { return None; }
        if let Some(p) = progress { p.store(98, Ordering::Relaxed); }
        report.n_chunks = 1;
        report.detected_hz = b.f_use;
        report.removed_components.push(b.n_rem);
        report.top_scores.push(b.top_score);
        report.snr_before_db = b.snr_before;
        report.snr_after_db = b.snr_after;
        return Some((b.cleaned, report));
    }

    // Build overlapping chunk ranges, merging a tiny trailing tail into the last chunk.
    let ov = ((0.5 * fs).round() as usize).clamp(16, chunk_len / 4);
    let hop = chunk_len - ov;
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    let mut start = 0usize;
    while start < t {
        let end = (start + chunk_len).min(t);
        if end < t && t - end < chunk_len / 4 {
            ranges.push((start, t));
            break;
        }
        ranges.push((start, end));
        if end == t { break; }
        start += hop;
    }

    let n_chunks = ranges.len();
    let done = AtomicUsize::new(0);
    if let Some(p) = progress { p.store(10, Ordering::Relaxed); }

    let results: Vec<Option<BlockResult>> = ranges
        .par_iter()
        .map(|&(s, e)| {
            if is_cancelled() { return None; }
            let slice: Vec<Vec<f64>> = channels.iter().map(|ch| ch[s..e].to_vec()).collect();
            let res = clean_block(&slice, fs, cfg);
            let k = done.fetch_add(1, Ordering::Relaxed) + 1;
            if let Some(p) = progress {
                let pct = 10 + ((k * 88) / n_chunks.max(1)) as u32;
                p.store(pct.min(98), Ordering::Relaxed);
            }
            Some(res)
        })
        .collect();
    if is_cancelled() || results.iter().any(Option::is_none) {
        return None;
    }
    let results: Vec<BlockResult> = results.into_iter().flatten().collect();

    // Deterministic raised-cosine overlap-add recombination.
    let mut acc = vec![vec![0.0f64; t]; c];
    let mut weight = vec![0.0f64; t];
    let mut det_freqs = Vec::with_capacity(n_chunks);
    let mut snrs_before = Vec::with_capacity(n_chunks);
    let mut snrs_after = Vec::with_capacity(n_chunks);

    for (&(s, e), b) in ranges.iter().zip(results.iter()) {
        let len = e - s;
        let is_first = s == 0;
        let is_last = e == t;
        report.removed_components.push(b.n_rem);
        report.top_scores.push(b.top_score);
        det_freqs.push(b.f_use);
        snrs_before.push(b.snr_before);
        snrs_after.push(b.snr_after);

        for local in 0..len {
            let mut w = 1.0;
            if !is_first && local < ov {
                let phi = PI * (local as f64 + 0.5) / ov as f64;
                w *= 0.5 * (1.0 - phi.cos());
            }
            if !is_last && local >= len.saturating_sub(ov) {
                let d = len - 1 - local;
                let phi = PI * (d as f64 + 0.5) / ov as f64;
                w *= 0.5 * (1.0 - phi.cos());
            }
            let g = s + local;
            weight[g] += w;
            for ch in 0..c {
                acc[ch][g] += w * b.cleaned[ch][local];
            }
        }
    }

    for ch in 0..c {
        for i in 0..t {
            if weight[i] > 1e-12 {
                acc[ch][i] /= weight[i];
            }
        }
    }

    report.n_chunks      = n_chunks;
    report.detected_hz   = median_unsorted(&mut det_freqs);
    report.snr_before_db = median_unsorted(&mut snrs_before);
    report.snr_after_db  = median_unsorted(&mut snrs_after);
    Some((acc, report))
}

struct BlockResult {
    cleaned:    Vec<Vec<f64>>,
    n_rem:      usize,
    top_score:  f64,
    f_use:      f64,
    snr_before: f64,
    snr_after:  f64,
}

/// Clean a single stationary block `X` (`C × T`):
/// presence check → comb split → PCA-whitened DSS → spectral-verified `r` → low-rank projection.
fn clean_block(channels: &[Vec<f64>], fs: f64, cfg: &ZapLineConfig) -> BlockResult {
    let c = channels.len();
    let t = channels[0].len();
    if t < 16 {
        return BlockResult {
            cleaned: channels.to_vec(), n_rem: 0, top_score: 0.0,
            f_use: cfg.line_hz, snr_before: 0.0, snr_after: 0.0,
        };
    }

    // 1. Pre-clean narrowband log-PSD presence check + fine peak tracking (Klug & Kloosterman 2022).
    let (med_snr_in, p90_snr_in, f_peak) = measure_line_snr(channels, fs, cfg.line_hz);
    let f_use = if (f_peak - cfg.line_hz).abs() <= 0.4 && f_peak > 0.0 && f_peak < fs * 0.49 {
        f_peak
    } else {
        cfg.line_hz
    };

    if cfg.n_remove.is_none() && med_snr_in < 1.5 && p90_snr_in < 3.0 {
        return BlockResult {
            cleaned: channels.to_vec(), n_rem: 0, top_score: 0.0,
            f_use, snr_before: med_snr_in, snr_after: med_snr_in,
        };
    }

    // 2. Exact O(T) fractional-period zero-phase comb filter (2 passes → double zeros at k·f_use).
    let period = fs / f_use;
    let smooth: Vec<Vec<f64>> = channels.iter()
        .map(|ch| comb_smooth_2pass(ch, period))
        .collect();
    let res: Vec<Vec<f64>> = channels.iter().zip(&smooth)
        .map(|(x, s)| x.iter().zip(s).map(|(&xi, &si)| xi - si).collect())
        .collect();

    // 3. Total spatial covariance C₀ of X_res and harmonic-biased covariance C₁ via FFT bins.
    let inv_t = 1.0 / t as f64;
    let mut c0 = Matrix::zeros(c, c);
    for i in 0..c {
        for j in i..c {
            let v: f64 = res[i].iter().zip(&res[j]).map(|(&a, &b)| a * b).sum::<f64>() * inv_t;
            c0.set(i, j, v);
            c0.set(j, i, v);
        }
    }
    if c0.trace() <= 1e-30 {
        return BlockResult {
            cleaned: channels.to_vec(), n_rem: 0, top_score: 0.0,
            f_use, snr_before: med_snr_in, snr_after: med_snr_in,
        };
    }

    let c1 = harmonic_covariance(&res, fs, f_use, cfg.harm_bw_hz.max(0.15));

    // 4. Exact rank-truncating PCA-whitened DSS (`dss0`): handles rank-deficient / CAR /
    //    duplicate channels cleanly and ensures Wᵀ·C₀·W = I_rank with zero ridge bias.
    let (c0_evals, c0_u) = jacobi_eigen(&c0);
    let ev_max = c0_evals.first().copied().unwrap_or(0.0);
    if ev_max <= 1e-30 {
        return BlockResult {
            cleaned: channels.to_vec(), n_rem: 0, top_score: 0.0,
            f_use, snr_before: med_snr_in, snr_after: med_snr_in,
        };
    }
    let keep: Vec<usize> = c0_evals.iter().enumerate()
        .filter(|&(_, &ev)| ev > ev_max * 1e-10)
        .map(|(i, _)| i)
        .collect();
    let rank = keep.len();
    if rank < 2 {
        return BlockResult {
            cleaned: channels.to_vec(), n_rem: 0, top_score: 0.0,
            f_use, snr_before: med_snr_in, snr_after: med_snr_in,
        };
    }
    let mut w_whiten = Matrix::zeros(c, rank);
    for (col, &orig) in keep.iter().enumerate() {
        let inv_s = c0_evals[orig].sqrt().recip();
        for row in 0..c {
            w_whiten.set(row, col, c0_u.get(row, orig) * inv_s);
        }
    }
    let mut c1_w = w_whiten.transpose().matmul(&c1).matmul(&w_whiten);
    c1_w.symmetrize();
    let (evals, v) = jacobi_eigen(&c1_w);
    let w = w_whiten.matmul(&v); // c × rank, Wᵀ·C₀·W = I_rank
    let top_score = evals.first().copied().unwrap_or(0.0);

    // 5. Select component count r: manual override OR Klug & Kloosterman (2022)
    //    outlier detection + fast narrowband Welch spectral verification.
    //    Compute mixing columns a_k, component time courses S_k, and their Welch
    //    FFTs lazily so we only touch the ~2–5 components actually tested rather
    //    than all `max_rem` (up to 21 on 64-ch EEG).
    let max_rem = (c / 3).max(1).min(rank - 1);
    let limit = match cfg.n_remove {
        Some(n) => n.min(rank - 1),
        None    => max_rem,
    };
    if limit == 0 {
        return BlockResult {
            cleaned: channels.to_vec(), n_rem: 0, top_score,
            f_use, snr_before: med_snr_in, snr_after: med_snr_in,
        };
    }

    let mut a_cols: Vec<Vec<f64>> = Vec::new();
    let mut s_rows: Vec<Vec<f64>> = Vec::new();
    let ensure_comp = |needed: usize, a_cols: &mut Vec<Vec<f64>>, s_rows: &mut Vec<Vec<f64>>| {
        while a_cols.len() < needed {
            let k = a_cols.len();
            let wk: Vec<f64> = (0..c).map(|i| w.get(i, k)).collect();
            a_cols.push(c0.mul_vec(&wk));
            let mut sk = vec![0.0f64; t];
            for (j, &wjk) in wk.iter().enumerate() {
                if wjk.abs() < 1e-15 { continue; }
                for (dst, &rj) in sk.iter_mut().zip(&res[j]) {
                    *dst += wjk * rj;
                }
            }
            s_rows.push(sk);
        }
    };

    let (n_rem, snr_after) = match cfg.n_remove {
        Some(n) => {
            let r = n.min(limit);
            if r == 0 {
                (0, med_snr_in)
            } else {
                ensure_comp(r, &mut a_cols, &mut s_rows);
                let mut eval = WelchLineEvaluator::new(channels, fs, f_use);
                for k in 0..r { eval.push_component(&s_rows[k]); }
                let snr_out = eval.snr_for(r, &a_cols).unwrap_or(med_snr_in);
                (r, snr_out)
            }
        }
        None => {
            // Outlier baseline on lower 75% of DSS scores.
            let bg_start = (rank / 4).max(1).min(rank - 1);
            let bg = &evals[bg_start..];
            let med = median_sorted_desc(bg);
            let mut devs: Vec<f64> = bg.iter().map(|&val| (val - med).abs()).collect();
            let mad = median_unsorted(&mut devs) * 1.4826;
            let outlier_thr = (med + 3.0 * mad.max(0.008))
                .max(med * 2.5)
                .max(cfg.min_score.min(0.04));
            let step_thr = (med * 2.0).max(med + 2.0 * mad.max(0.005));

            let mut r = evals.iter()
                .take(limit)
                .take_while(|&&val| val > outlier_thr)
                .count();

            let mut evaluator = WelchLineEvaluator::new(channels, fs, f_use);
            ensure_comp(r, &mut a_cols, &mut s_rows);
            for k in 0..r { evaluator.push_component(&s_rows[k]); }
            let mut cur_snr = if r == 0 { med_snr_in } else { evaluator.snr_for(r, &a_cols).unwrap_or(med_snr_in) };

            // Step up while a clear line peak remains (> 2.5 dB) and next DSS score is elevated.
            while r < limit && cur_snr > 2.5 && evals[r] > step_thr {
                ensure_comp(r + 1, &mut a_cols, &mut s_rows);
                evaluator.push_component(&s_rows[r]);
                let cand_snr = evaluator.snr_for(r + 1, &a_cols).unwrap_or(cur_snr);
                if cand_snr < -1.5 {
                    break;
                }
                r += 1;
                cur_snr = cand_snr;
            }
            // Hole guard: back off if cleaning carved a notch-like dip (< -1.5 dB).
            while r > 0 && cur_snr < -1.5 {
                r -= 1;
                cur_snr = if r == 0 { med_snr_in } else { evaluator.snr_for(r, &a_cols).unwrap_or(med_snr_in) };
            }
            (r, cur_snr)
        }
    };

    if n_rem == 0 {
        return BlockResult {
            cleaned: channels.to_vec(), n_rem: 0, top_score,
            f_use, snr_before: med_snr_in, snr_after: med_snr_in,
        };
    }

    // 6. Low-rank O(r·C·T) projection: X_clean = X_smooth + X_res − Σ_{k<r} a_k · S_k.
    let mut out = smooth;
    for i in 0..c {
        let dst = &mut out[i];
        let ri = &res[i];
        for (o, &r_val) in dst.iter_mut().zip(ri) {
            *o += r_val;
        }
        for k in 0..n_rem {
            let aik = a_cols[k][i];
            if aik.abs() < 1e-15 { continue; }
            for (o, &sk) in dst.iter_mut().zip(&s_rows[k]) {
                *o -= aik * sk;
            }
        }
    }
    BlockResult {
        cleaned: out, n_rem, top_score,
        f_use, snr_before: med_snr_in, snr_after,
    }
}

/// Narrowband Welch log-PSD evaluator around `f_line ± 4 Hz`.
/// Precomputes segment FFTs of `X` once and appends component FFTs `S_k` lazily
/// on demand so evaluating exact median-channel line SNR for any candidate `r`
/// costs microseconds.
struct WelchLineEvaluator {
    c:       usize,
    nperseg: usize,
    step:    usize,
    n_seg:   usize,
    n_bins:  usize,
    bins:    Vec<usize>,
    sig_idx: Vec<usize>,
    flk_idx: Vec<usize>,
    win:     Vec<f64>,
    fft:     std::sync::Arc<dyn rustfft::Fft<f64>>,
    /// `[seg][ch][bin]`
    x_fft:   Vec<Vec<Vec<Complex<f64>>>>,
    /// `[seg][k][bin]` (appended lazily by `push_component`)
    s_fft:   Vec<Vec<Vec<Complex<f64>>>>,
}

impl WelchLineEvaluator {
    fn new(channels: &[Vec<f64>], fs: f64, f_line: f64) -> Self {
        let c = channels.len();
        let t = channels[0].len();
        let nperseg = welch_nperseg(t, fs);
        let step = (nperseg / 2).max(1);
        let n_seg = if t >= nperseg { (t - nperseg) / step + 1 } else { 0 };
        let df = fs / nperseg as f64;
        let k_max = nperseg / 2;

        let mut bins = Vec::new();
        let mut sig_idx = Vec::new();
        let mut flk_idx = Vec::new();
        for k in 1..=k_max {
            let f = k as f64 * df;
            let d = (f - f_line).abs();
            if d <= 4.0 {
                let bi = bins.len();
                bins.push(k);
                if d <= 0.5 {
                    sig_idx.push(bi);
                } else if d >= 1.25 {
                    flk_idx.push(bi);
                }
            }
        }
        let n_bins = bins.len();
        let win = hann_window(nperseg);
        let mut planner = FftPlanner::<f64>::new();
        let fft = planner.plan_fft_forward(nperseg);

        if n_seg == 0 || sig_idx.is_empty() || flk_idx.is_empty() {
            return Self {
                c, nperseg, step, n_seg: 0, n_bins: 0, bins, sig_idx, flk_idx, win, fft,
                x_fft: Vec::new(), s_fft: Vec::new(),
            };
        }

        let mut buf = vec![Complex { re: 0.0, im: 0.0 }; nperseg];
        let mut x_fft = Vec::with_capacity(n_seg);
        for seg in 0..n_seg {
            let s0 = seg * step;
            let mut seg_rows = Vec::with_capacity(c);
            for row in channels {
                for (j, (&v, &w)) in row[s0..s0 + nperseg].iter().zip(&win).enumerate() {
                    buf[j] = Complex { re: v * w, im: 0.0 };
                }
                fft.process(&mut buf);
                seg_rows.push(bins.iter().map(|&k| buf[k]).collect());
            }
            x_fft.push(seg_rows);
        }
        let s_fft = (0..n_seg).map(|_| Vec::new()).collect();
        Self { c, nperseg, step, n_seg, n_bins, bins, sig_idx, flk_idx, win, fft, x_fft, s_fft }
    }

    fn push_component(&mut self, sk: &[f64]) {
        if self.n_seg == 0 || self.n_bins == 0 {
            return;
        }
        let mut buf = vec![Complex { re: 0.0, im: 0.0 }; self.nperseg];
        for seg in 0..self.n_seg {
            let s0 = seg * self.step;
            for (j, (&v, &w)) in sk[s0..s0 + self.nperseg].iter().zip(&self.win).enumerate() {
                buf[j] = Complex { re: v * w, im: 0.0 };
            }
            self.fft.process(&mut buf);
            self.s_fft[seg].push(self.bins.iter().map(|&k| buf[k]).collect());
        }
    }

    fn snr_for(&self, r: usize, a_cols: &[Vec<f64>]) -> Option<f64> {
        if self.n_seg == 0 || self.n_bins == 0 {
            return None;
        }
        let inv_seg = 1.0 / self.n_seg as f64;
        let mut ch_db = vec![vec![0.0f64; self.n_bins]; self.c];
        for ch in 0..self.c {
            for b in 0..self.n_bins {
                let mut p_sum = 0.0;
                for seg in 0..self.n_seg {
                    let mut z = self.x_fft[seg][ch][b];
                    for k in 0..r {
                        let aik = a_cols[k][ch];
                        let sk = self.s_fft[seg][k][b];
                        z.re -= aik * sk.re;
                        z.im -= aik * sk.im;
                    }
                    p_sum += z.re * z.re + z.im * z.im;
                }
                ch_db[ch][b] = 10.0 * (p_sum * inv_seg).max(1e-30).log10();
            }
        }
        let mut med_db = vec![0.0f64; self.n_bins];
        let mut col = vec![0.0f64; self.c];
        for b in 0..self.n_bins {
            for ch in 0..self.c { col[ch] = ch_db[ch][b]; }
            med_db[b] = median_unsorted(&mut col);
        }
        let sig_max = self.sig_idx.iter().map(|&b| med_db[b]).fold(f64::NEG_INFINITY, f64::max);
        let mut flk_vals: Vec<f64> = self.flk_idx.iter().map(|&b| med_db[b]).collect();
        let flk_med = median_unsorted(&mut flk_vals);
        Some(sig_max - flk_med)
    }
}

/// Fast narrowband Welch SNR check around `f_line`: returns `(med_snr_db, p90_snr_db, f_peak)`.
fn measure_line_snr(channels: &[Vec<f64>], fs: f64, f_line: f64) -> (f64, f64, f64) {
    let c = channels.len();
    let t = channels.first().map_or(0, Vec::len);
    let nperseg = welch_nperseg(t, fs);
    let step = (nperseg / 2).max(1);
    if t < nperseg || c == 0 {
        return (0.0, 0.0, f_line);
    }
    let n_seg = (t - nperseg) / step + 1;
    let df = fs / nperseg as f64;
    let k_max = nperseg / 2;

    let mut bins = Vec::new();
    let mut freqs = Vec::new();
    let mut sig_idx = Vec::new();
    let mut flk_idx = Vec::new();
    for k in 1..=k_max {
        let f = k as f64 * df;
        let d = (f - f_line).abs();
        if d <= 4.0 {
            let bi = bins.len();
            bins.push(k);
            freqs.push(f);
            if d <= 0.5 {
                sig_idx.push(bi);
            } else if d >= 1.25 {
                flk_idx.push(bi);
            }
        }
    }
    if sig_idx.is_empty() || flk_idx.is_empty() {
        return (0.0, 0.0, f_line);
    }

    let win = hann_window(nperseg);
    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(nperseg);
    let mut buf = vec![Complex { re: 0.0, im: 0.0 }; nperseg];
    let inv_seg = 1.0 / n_seg as f64;
    let n_bins = bins.len();

    let mut ch_db = vec![vec![0.0f64; n_bins]; c];
    for (ch, row) in channels.iter().enumerate() {
        let mut acc = vec![0.0f64; n_bins];
        for seg in 0..n_seg {
            let s0 = seg * step;
            for (j, (&v, &w)) in row[s0..s0 + nperseg].iter().zip(&win).enumerate() {
                buf[j] = Complex { re: v * w, im: 0.0 };
            }
            fft.process(&mut buf);
            for (bi, &k) in bins.iter().enumerate() {
                let z = buf[k];
                acc[bi] += z.re * z.re + z.im * z.im;
            }
        }
        for bi in 0..n_bins {
            ch_db[ch][bi] = 10.0 * (acc[bi] * inv_seg).max(1e-30).log10();
        }
    }

    let mut med_db = vec![0.0f64; n_bins];
    let mut p90_db = vec![0.0f64; n_bins];
    let mut col = vec![0.0f64; c];
    let p90_i = ((c as f64 * 0.90).floor() as usize).min(c - 1);
    for b in 0..n_bins {
        for ch in 0..c { col[ch] = ch_db[ch][b]; }
        col.sort_by(|a, b| a.total_cmp(b));
        med_db[b] = if c % 2 == 1 { col[c / 2] } else { 0.5 * (col[c / 2 - 1] + col[c / 2]) };
        p90_db[b] = col[p90_i];
    }

    let mut best_sig = f64::NEG_INFINITY;
    let mut best_f = f_line;
    let mut best_p90 = f64::NEG_INFINITY;
    for &b in &sig_idx {
        if med_db[b] > best_sig {
            best_sig = med_db[b];
            best_f = freqs[b];
        }
        if p90_db[b] > best_p90 {
            best_p90 = p90_db[b];
        }
    }
    let mut flk_med_vals: Vec<f64> = flk_idx.iter().map(|&b| med_db[b]).collect();
    let mut flk_p90_vals: Vec<f64> = flk_idx.iter().map(|&b| p90_db[b]).collect();
    let flk_med = median_unsorted(&mut flk_med_vals);
    let flk_p90 = median_unsorted(&mut flk_p90_vals);
    (best_sig - flk_med, best_p90 - flk_p90, best_f)
}

fn welch_nperseg(t: usize, fs: f64) -> usize {
    let target = (4.0 * fs).round() as usize;
    let mut n = target.next_power_of_two().max(64);
    while n > t && n > 64 {
        n >>= 1;
    }
    n.min(t)
}

fn hann_window(n: usize) -> Vec<f64> {
    if n <= 1 { return vec![1.0; n]; }
    let denom = (n - 1) as f64;
    (0..n).map(|i| 0.5 * (1.0 - (2.0 * PI * i as f64 / denom).cos())).collect()
}

/// Two-pass symmetric fractional-period moving-average comb filter.
///
/// One pass of exact continuous width `P = 2k + 1 + 2β` (central taps `1.0`,
/// outer taps `β ∈ [0, 1)`) places deep spectral zeros at every harmonic
/// `m · fs / P`; applying it twice yields exact zero phase and double zeros
/// (`−50` to `−220 dB` attenuation at line harmonics) with `O(T)` cost via
/// prefix sums.
fn comb_smooth_2pass(x: &[f64], period: f64) -> Vec<f64> {
    let pass1 = comb_smooth_1pass(x, period);
    comb_smooth_1pass(&pass1, period)
}

fn comb_smooth_1pass(x: &[f64], period: f64) -> Vec<f64> {
    let n = x.len();
    if n < 2 || period < 1.5 {
        return x.to_vec();
    }
    let k = ((period - 1.0) * 0.5).floor().max(0.0) as usize;
    let beta = (0.5 * (period - (2 * k + 1) as f64)).clamp(0.0, 1.0);
    let inv_p = 1.0 / period;
    let pad = k + usize::from(beta > 0.0);
    let n_i = n as isize;

    let sample = |idx: isize| -> f64 {
        let mut j = idx;
        while j < 0 || j >= n_i {
            if j < 0 { j = -j; }
            if j >= n_i { j = 2 * (n_i - 1) - j; }
        }
        x[j as usize]
    };

    // Reflected padded buffer + prefix sum → exact O(T) regardless of `period`.
    let ext_len = n + 2 * pad;
    let mut ext = Vec::with_capacity(ext_len);
    for idx in -(pad as isize)..(n_i + pad as isize) {
        ext.push(sample(idx));
    }
    let mut prefix = Vec::with_capacity(ext_len + 1);
    prefix.push(0.0);
    let mut acc = 0.0;
    for &v in &ext {
        acc += v;
        prefix.push(acc);
    }

    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let c = i + pad;
        let mut s = prefix[c + k + 1] - prefix[c - k];
        if beta > 0.0 {
            s += beta * (ext[c - k - 1] + ext[c + k + 1]);
        }
        out.push(s * inv_p);
    }
    out
}

/// Real symmetric spatial covariance `C₁` of `res` restricted strictly to
/// narrowband DFT bins within `±bw_hz` of all power-line harmonics `m·line_hz < fs/2`.
///
/// Uses Parseval's scaling so `C₁ ⪯ C₀` and DSS eigenvalues `λₖ ∈ [0, 1]`
/// directly represent the fraction of component `k`'s power residing at line
/// harmonics.
fn harmonic_covariance(res: &[Vec<f64>], fs: f64, line_hz: f64, bw_hz: f64) -> Matrix {
    let c = res.len();
    let t = res[0].len();
    let n_fft = t.next_power_of_two();
    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(n_fft);

    let df = fs / n_fft as f64;
    let n_half = n_fft / 2;
    let mut bins: Vec<(usize, f64)> = Vec::new();
    let mut harm = 1usize;
    loop {
        let f_h = harm as f64 * line_hz;
        if f_h >= fs * 0.5 { break; }
        let k_lo = ((f_h - bw_hz) / df).floor().max(1.0) as usize;
        let k_hi = ((f_h + bw_hz) / df).ceil().min(n_half as f64) as usize;
        for k in k_lo..=k_hi {
            let w = if k == n_half && n_fft % 2 == 0 { 1.0 } else { 2.0 };
            if bins.last().is_none_or(|&(prev, _)| prev < k) {
                bins.push((k, w));
            }
        }
        harm += 1;
    }

    if bins.is_empty() {
        return Matrix::zeros(c, c);
    }

    let mut spectra: Vec<Vec<Complex<f64>>> = Vec::with_capacity(c);
    let mut buf = vec![Complex { re: 0.0, im: 0.0 }; n_fft];
    for ch in res {
        buf.fill(Complex { re: 0.0, im: 0.0 });
        for (dst, &v) in buf.iter_mut().zip(ch) { dst.re = v; }
        fft.process(&mut buf);
        spectra.push(bins.iter().map(|&(k, _)| buf[k]).collect());
    }

    let scale = 1.0 / (t as f64 * n_fft as f64);
    let mut c1 = Matrix::zeros(c, c);
    for i in 0..c {
        for j in i..c {
            let mut acc = 0.0;
            for (b_idx, &(_, w)) in bins.iter().enumerate() {
                let a = spectra[i][b_idx];
                let b = spectra[j][b_idx];
                acc += w * (a.re * b.re + a.im * b.im);
            }
            let val = acc * scale;
            c1.set(i, j, val);
            c1.set(j, i, val);
        }
    }
    c1
}

fn median_sorted_desc(xs: &[f64]) -> f64 {
    if xs.is_empty() { return 0.0; }
    let mid = xs.len() / 2;
    if xs.len() % 2 == 1 { xs[mid] } else { 0.5 * (xs[mid - 1] + xs[mid]) }
}

fn median_unsorted(xs: &mut [f64]) -> f64 {
    if xs.is_empty() { return 0.0; }
    xs.sort_by(|a, b| a.total_cmp(b));
    let mid = xs.len() / 2;
    if xs.len() % 2 == 1 { xs[mid] } else { 0.5 * (xs[mid - 1] + xs[mid]) }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Synthetic 16-channel EEG with:
    ///   - independent 10 Hz alpha + 22 Hz beta + genuine 50 Hz neural gamma in
    ///     orthogonal spatial topography, PLUS
    ///   - strong 50 Hz + 100 Hz power-line interference.
    #[test]
    fn zapline_removes_line_and_harmonics_while_preserving_brain_signal() {
        let fs = 256.0;
        let n = 4096; // 16 s
        let c = 16;

        let mut clean = vec![vec![0.0; n]; c];
        let mut line_only = vec![vec![0.0; n]; c];

        let topo_line: Vec<f64> = (0..c).map(|i| 1.0 + 0.5 * (i as f64 / c as f64)).collect();
        let topo_brain50: Vec<f64> = (0..c).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }).collect();

        for t in 0..n {
            let sec = t as f64 / fs;
            let s_line50  = 40.0 * (2.0 * PI * 50.0 * sec).sin();
            let s_line100 = 15.0 * (2.0 * PI * 100.0 * sec + 0.4).sin();
            let s_brain50 = 4.0  * (2.0 * PI * 50.0 * sec + 1.2).cos();
            for ch in 0..c {
                let alpha = 8.0 * (2.0 * PI * (10.0 + 0.15 * ch as f64) * sec + ch as f64).sin();
                let gamma45 = 3.0 * (2.0 * PI * 45.0 * sec + ch as f64 * 0.7).sin();
                let f1 = 22.3 + 1.1 * ch as f64;
                let f2 = 62.7 + 1.3 * ch as f64;
                let bb = 1.5 * (2.0 * PI * f1 * sec).sin()
                    + 1.0 * (2.0 * PI * f2 * sec).cos();
                clean[ch][t] = alpha + gamma45 + bb + topo_brain50[ch] * s_brain50;
                line_only[ch][t] = topo_line[ch] * (s_line50 + s_line100);
            }
        }
        let noisy: Vec<Vec<f64>> = (0..c)
            .map(|ch| clean[ch].iter().zip(&line_only[ch]).map(|(&a, &b)| a + b).collect())
            .collect();

        let cfg = ZapLineConfig { line_hz: 50.0, n_remove: None, chunk_s: None, ..Default::default() };
        let (out, rep) = zapline_clean(&noisy, fs, &cfg);
        assert!(rep.removed_components[0] >= 1 && rep.removed_components[0] <= 2,
            "removed {:?} (top score {:?})", rep.removed_components, rep.top_scores);

        let p_noisy = crate::dsp::welch(&noisy[0], fs, 1024, 512);
        let p_out   = crate::dsp::welch(&out[0],   fs, 1024, 512);
        let p_clean = crate::dsp::welch(&clean[0], fs, 1024, 512);

        let atten50_db = 10.0 * (p_noisy.band_power(49.0, 51.0) / p_out.band_power(49.0, 51.0).max(1e-12)).log10();
        assert!(atten50_db > 20.0, "50 Hz attenuation only {atten50_db:.1} dB");

        let atten100_db = 10.0 * (p_noisy.band_power(99.0, 101.0) / p_out.band_power(99.0, 101.0).max(1e-12)).log10();
        assert!(atten100_db > 20.0, "100 Hz harmonic attenuation only {atten100_db:.1} dB");

        let diff45_db = (10.0 * (p_out.band_power(44.0, 46.0) / p_clean.band_power(44.0, 46.0)).log10()).abs();
        assert!(diff45_db < 0.5, "45 Hz brain gamma distorted by {diff45_db:.2} dB");

        let diff_a_db = (10.0 * (p_out.band_power(8.0, 13.0) / p_clean.band_power(8.0, 13.0)).log10()).abs();
        assert!(diff_a_db < 0.25, "alpha distorted by {diff_a_db:.3} dB");
    }

    /// Clean signal with NO power-line noise triggers 0 removed components (no-op).
    #[test]
    fn zapline_is_noop_on_clean_signal() {
        let fs = 256.0;
        let n = 2048;
        let c = 12;
        let clean: Vec<Vec<f64>> = (0..c).map(|ch| {
            (0..n).map(|t| {
                let sec = t as f64 / fs;
                5.0 * (2.0 * PI * (10.0 + 0.5 * ch as f64) * sec).sin()
                    + 2.0 * (2.0 * PI * (24.0 + 1.3 * ch as f64) * sec + ch as f64).cos()
            }).collect()
        }).collect();
        let (out, rep) = zapline_clean(&clean, fs, &ZapLineConfig { line_hz: 50.0, chunk_s: None, ..Default::default() });
        assert_eq!(rep.removed_components, vec![0], "should remove 0 on clean data, top={:?}", rep.top_scores);
        assert_eq!(out, clean);
    }

    /// Adaptive chunked ZapLine-plus cleans non-stationary line noise whose
    /// spatial topography flips halfway through the recording.
    #[test]
    fn zapline_adaptive_chunks_handle_drifting_topography() {
        let fs = 256.0;
        let n = 256 * 20; // 20 s
        let c = 10;
        let mut noisy = vec![vec![0.0; n]; c];
        for t in 0..n {
            let sec = t as f64 / fs;
            let hum = 30.0 * (2.0 * PI * 60.0 * sec).sin();
            for ch in 0..c {
                let brain = 4.0 * (2.0 * PI * (11.0 + 0.7 * ch as f64) * sec).sin()
                    + 1.0 * (2.0 * PI * (33.0 + 1.9 * ch as f64) * sec).cos();
                let topo = if t < n / 2 {
                    if ch < c / 2 { 1.0 } else { 0.1 }
                } else {
                    if ch >= c / 2 { 1.0 } else { 0.1 }
                };
                noisy[ch][t] = brain + topo * hum;
            }
        }
        let cfg = ZapLineConfig { line_hz: 60.0, n_remove: None, chunk_s: Some(8.0), ..Default::default() };
        let (out, rep) = zapline_clean(&noisy, fs, &cfg);
        assert!(rep.n_chunks >= 2);
        let p_in  = crate::dsp::welch(&noisy[0], fs, 1024, 512);
        let p_out = crate::dsp::welch(&out[0],   fs, 1024, 512);
        let atten_db = 10.0 * (p_in.band_power(59.0, 61.0) / p_out.band_power(59.0, 61.0).max(1e-12)).log10();
        assert!(atten_db > 20.0, "chunked 60 Hz attenuation only {atten_db:.1} dB");
    }

    /// Two-component quadrature (cos + sin) mains field where the secondary component
    /// sits below the old 0.20 score floor: Klug & Kloosterman spectral verification
    /// removes both components cleanly without leaving a spectral hole.
    #[test]
    fn zapline_removes_two_component_quadrature_mains_with_weak_secondary_lambda() {
        let fs = 256.0;
        let n = 256 * 16;
        let c = 16;
        let mut x = vec![vec![0.0; n]; c];
        let mut rng = 0x1234_5678_9abc_def0u64;
        let mut next_norm = || {
            // Simple Box-Muller-like sum of 6 uniforms (zero-mean unit-ish noise).
            let mut s = 0.0;
            for _ in 0..6 {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                s += ((rng >> 11) as f64) / ((1u64 << 53) as f64) - 0.5;
            }
            s * 10.0
        };
        for ch in 0..c {
            let a_cos = 1.0 + 0.3 * (ch as f64 / c as f64);
            let a_sin = if ch < c / 2 { 0.45 } else { -0.45 };
            for t in 0..n {
                let sec = t as f64 / fs;
                let line = a_cos * 25.0 * (2.0 * PI * 60.0 * sec).cos()
                    + a_sin * 6.0 * (2.0 * PI * 60.0 * sec).sin();
                x[ch][t] = next_norm() + line;
            }
        }
        let cfg = ZapLineConfig { line_hz: 60.0, n_remove: None, chunk_s: None, ..Default::default() };
        let (_out, rep) = zapline_clean(&x, fs, &cfg);
        assert_eq!(rep.removed_components, vec![2], "must remove both quadrature modes, got {:?}", rep);
        assert!(rep.snr_before_db - rep.snr_after_db > 20.0,
            "expected >20 dB reduction, got {:.1} -> {:.1} dB", rep.snr_before_db, rep.snr_after_db);
        assert!(rep.snr_after_db > -2.0, "must not carve a notch hole: {:.1} dB", rep.snr_after_db);
    }

    /// Rank-deficient data with duplicate channels (e.g. CHB-MIT duplicate T8-P8)
    /// must clean cleanly via PCA whitening with zero NaNs.
    #[test]
    fn zapline_handles_rank_deficient_duplicate_channels() {
        let fs = 256.0;
        let n = 256 * 12;
        let c = 10;
        let mut x = vec![vec![0.0; n]; c];
        for t in 0..n {
            let sec = t as f64 / fs;
            let hum = 35.0 * (2.0 * PI * 60.0 * sec).sin();
            for ch in 0..c {
                let brain = 4.0 * (2.0 * PI * (9.0 + 1.1 * ch as f64) * sec).sin()
                    + 2.0 * (2.0 * PI * (55.0 + 0.7 * ch as f64) * sec).cos();
                x[ch][t] = brain + (1.0 + 0.2 * ch as f64) * hum;
            }
        }
        // Make channel 9 an exact duplicate of channel 0 (rank deficient!).
        x[9] = x[0].clone();
        let cfg = ZapLineConfig { line_hz: 60.0, n_remove: None, chunk_s: None, ..Default::default() };
        let (out, rep) = zapline_clean(&x, fs, &cfg);
        assert!(out.iter().all(|ch| ch.iter().all(|v| v.is_finite())), "no NaNs on rank-deficient input");
        assert!(rep.snr_before_db - rep.snr_after_db > 20.0,
            "expected >20 dB reduction on rank-deficient data, got {:.1} -> {:.1}", rep.snr_before_db, rep.snr_after_db);
    }

    /// When targeting 50 Hz on a recording with 60 Hz mains noise, ZapLine-plus
    /// leaves 50 Hz untouched (0 components) and flags the 60 Hz peak in `alt_mains`.
    #[test]
    fn zapline_detects_alternate_mains_peak() {
        let fs = 256.0;
        let n = 256 * 12;
        let c = 8;
        let mut x = vec![vec![0.0; n]; c];
        let mut rng = 0xdead_beef_cafe_babeu64;
        for ch in 0..c {
            for t in 0..n {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                let noise = (((rng >> 11) as f64) / ((1u64 << 53) as f64) - 0.5) * 6.0;
                let sec = t as f64 / fs;
                x[ch][t] = noise + 25.0 * (2.0 * PI * 60.0 * sec).sin();
            }
        }
        let cfg = ZapLineConfig { line_hz: 50.0, n_remove: None, chunk_s: None, ..Default::default() };
        let (_out, rep) = zapline_clean(&x, fs, &cfg);
        assert_eq!(rep.removed_components, vec![0], "should not remove at 50 Hz");
        let (alt_hz, alt_snr) = rep.alt_mains.expect("should probe 60 Hz alternate");
        assert!((alt_hz - 60.0).abs() < 1e-6);
        assert!(alt_snr > 10.0, "expected strong 60 Hz alt peak, got {alt_snr:.1} dB");
    }
}
