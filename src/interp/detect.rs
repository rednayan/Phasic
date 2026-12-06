//! Bad-channel detection metrics.
//!
//! Pure, testable per-channel quality metrics that flag electrodes worth
//! interpolating.  Four independent, explainable criteria — any one trips the
//! "suggested bad" flag; the UI then lets the user override (add or clear) before
//! committing an [`super::InterpSpec`].  Detection runs on the *source* channels
//! (raw + the active filters, no montage/interpolation), because badness is a
//! property of the physical electrode, and interpolation targets source indices.
//!
//! Criteria (each with a conservative default threshold, all named below):
//! - **flat** — robust spread (MAD·1.4826) far below the array median, or ~zero
//!   in absolute terms: a dead / railed / disconnected channel.
//! - **noisy** — robust spread far *above* the array median: a high-amplitude
//!   artifact or loose electrode.
//! - **line-noise** — an outsized fraction of power in the ±1 Hz mains band
//!   relative to the channel's total power.
//! - **uncorrelated** — poorly correlated with its nearest spatial neighbors: a
//!   channel not tracking the shared field is likely bad (needs electrode
//!   positions; skipped for channels without a location).

use rayon::prelude::*;
use crate::dsp::{self, FilterChain, FilterKind, FilterSpec, Psd};
use crate::io::SignalSource;

/// Robust spread below this absolute value (µV) is a dead/flat channel.
const FLAT_STD_UV: f64 = 1e-2;
/// …or below this fraction of the array's median spread.
const FLAT_REL: f64 = 0.05;
/// Robust spread above this multiple of the median spread is a noisy outlier.
const NOISY_FACTOR: f64 = 5.0;
/// PREP robust deviation z-score threshold (combined with a 2.5× median floor so
/// tightly-clustered clean arrays don't false-trigger).
const NOISY_Z_MIN: f64 = 5.0;
/// Line-band power fraction above this flags mains contamination.
const LINE_RATIO_MAX: f64 = 0.4;
/// PREP high-frequency noise (`≥ 45 Hz` excluding mains / `1–45 Hz`) floor & z-score.
const HF_RATIO_MIN: f64 = 0.5;
const HF_RATIO_HARD: f64 = 2.5;
const HF_Z_MIN: f64 = 5.0;
/// PREP 1-second windowed max neighbor |r| threshold & fraction of bad windows.
const CORR_MIN: f64 = 0.4;
const CORR_BAD_FRAC_MAX: f64 = 0.4;
/// Number of nearest spatial neighbors used for the correlation metric.
const NEIGHBORS_K: usize = 4;
/// Default mains frequency (Hz) when none is given by the recording metadata.
pub const DEFAULT_LINE_HZ: f64 = 50.0;

/// Tunable PREP bad-channel detection thresholds (default = canonical PREP values).
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct BadThresholds {
    pub flat_uv:       f64,
    pub noisy_z:       f64,
    pub noisy_factor:  f64,
    pub hf_z:          f64,
    pub line_ratio:    f64,
    pub corr_bad_frac: f64,
}

impl Default for BadThresholds {
    fn default() -> Self {
        Self {
            flat_uv:       FLAT_STD_UV,
            noisy_z:       NOISY_Z_MIN,
            noisy_factor:  NOISY_FACTOR,
            hf_z:          HF_Z_MIN,
            line_ratio:    LINE_RATIO_MAX,
            corr_bad_frac: CORR_BAD_FRAC_MAX,
        }
    }
}

/// Selectable PREP bad-channel criteria (all enabled by default).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct BadCriteria {
    pub flat:         bool,
    pub noisy:        bool,
    pub hf_noise:     bool,
    pub line_noise:   bool,
    pub uncorrelated: bool,
}

impl Default for BadCriteria {
    fn default() -> Self {
        Self { flat: true, noisy: true, hf_noise: true, line_noise: true, uncorrelated: true }
    }
}

/// Which criteria tripped for a channel.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BadFlags {
    pub flat:         bool,
    pub noisy:        bool,
    pub hf_noise:     bool,
    pub line_noise:   bool,
    pub uncorrelated: bool,
}

impl BadFlags {
    /// Any criterion tripped ⇒ suggested bad.
    pub fn any(&self) -> bool {
        self.flat || self.noisy || self.hf_noise || self.line_noise || self.uncorrelated
    }

    /// Any enabled criterion in `c` tripped ⇒ suggested bad under `c`.
    pub fn matches(&self, c: BadCriteria) -> bool {
        (c.flat && self.flat)
            || (c.noisy && self.noisy)
            || (c.hf_noise && self.hf_noise)
            || (c.line_noise && self.line_noise)
            || (c.uncorrelated && self.uncorrelated)
    }

    /// A short human-readable reason (for tooltips / the review list).
    pub fn reason(&self) -> String {
        let mut r = Vec::new();
        if self.flat { r.push("flat"); }
        if self.noisy { r.push("noisy"); }
        if self.hf_noise { r.push("HF noise"); }
        if self.line_noise { r.push("line noise"); }
        if self.uncorrelated { r.push("uncorrelated"); }
        r.join(", ")
    }
}

/// Per-channel quality metrics and the resulting suggestion.
#[derive(Clone, Debug)]
pub struct ChannelMetrics {
    /// Source channel index.
    pub index:         usize,
    pub name:          String,
    /// Robust standard deviation (1.4826·MAD) on the 1 Hz-detrended signal (µV).
    pub robust_std:    f64,
    /// PREP robust deviation z-score `(robust_std - median_std) / iqr_std`.
    pub z_dev:         f64,
    /// Fraction of `≥ 1 Hz` PSD power in the ±1 Hz mains band `[0, 1]`.
    pub line_ratio:    f64,
    /// PREP high-frequency / brain-band amplitude ratio (`≥ 45 Hz` excl. mains / `1–45 Hz`).
    pub hf_ratio:      f64,
    /// PREP high-frequency robust z-score `(hf_ratio - median_hf) / iqr_hf`.
    pub z_hf:          f64,
    /// Nyquist frequency (Hz) of the evaluated recording.
    pub nyq_hz:        f64,
    /// Median 1-second max |Pearson correlation| with the nearest positioned EEG
    /// neighbors; `NaN` when unpositioned or not evaluated.
    pub neighbor_corr: f64,
    /// Fraction of 1-second windows with max neighbor |r| < 0.4; `NaN` when unpositioned.
    pub low_corr_frac: f64,
    /// Mains frequency (Hz) used for the line-noise ratio (for hover display).
    pub line_hz:       f64,
    /// Whether this channel was evaluated as eligible scalp EEG (`false` for non-EEG).
    pub evaluated:     bool,
    /// Whether this channel has a resolved 3D position for spline interpolation.
    pub has_position:  bool,
    pub flags:         BadFlags,
}

/// Inputs for a detection pass over the source channels.
pub struct DetectInput<'a> {
    pub names:       &'a [String],
    /// Per-channel raw (or user-filtered) samples in source order (no montage/interp).
    pub data:        &'a [Vec<f64>],
    pub fs:          f64,
    /// Per-channel unit-sphere positions (`None` = no known location).
    pub positions:   &'a [Option<[f32; 3]>],
    pub line_hz:     f64,
    /// Scalp-EEG eligibility mask (`None` or all-`false` evaluates all channels).
    pub eligible:    Option<&'a [bool]>,
    /// Contiguous window lengths inside each `data[ch]`; empty `&[]` treats all of
    /// `data[ch]` as a single contiguous window.
    pub window_lens: &'a [usize],
}

/// Read true raw (non-enveloped) spread windows from `source`, optionally applying
/// `chain` with proper zero-phase warmup per window, returning `(per_ch_data, window_lens)`.
/// Shared by `Document::ensure_badchan` and `app::batch::resolve_bad_channels` so both
/// evaluate identical, envelope-free samples without cross-window stitching artifacts.
pub fn sample_filtered_windows(
    source:   &dyn SignalSource,
    chain:    &FilterChain,
    budget_s: f64,
    window_s: f64,
) -> (Vec<Vec<f64>>, Vec<usize>) {
    let sfreq = source.sfreq() as f64;
    let dur   = source.duration_s();
    let total = source.n_samples();
    let n_ch  = source.channel_names().len();
    if sfreq <= 0.0 || total == 0 || n_ch == 0 {
        return (vec![Vec::new(); n_ch], Vec::new());
    }
    let windows = dsp::spread_windows(dur, budget_s, window_s);
    let warmup = if chain.is_empty() { 0 } else { chain.warmup_samples() };
    let mut data: Vec<Vec<f64>> = vec![Vec::new(); n_ch];
    let mut window_lens: Vec<usize> = Vec::with_capacity(windows.len());

    for (t0, t1) in windows {
        let i0 = ((t0 * sfreq).floor().max(0.0) as usize).min(total);
        let i1 = ((t1 * sfreq).ceil().max(0.0) as usize).min(total);
        if i1 <= i0 { continue; }
        let r0 = i0.saturating_sub(warmup);
        let r1 = (i1 + warmup).min(total);
        let raw = source.read_raw(r0, r1);
        let skip = i0 - r0;
        let keep = i1 - i0;
        if chain.is_empty() {
            for (ci, ch) in raw.iter().enumerate() {
                if ci < n_ch && ch.len() >= skip + keep {
                    data[ci].extend(ch[skip..skip + keep].iter().map(|&v| v as f64));
                }
            }
        } else {
            let filtered: Vec<Vec<f64>> = raw.par_iter().enumerate().map(|(ci, ch)| {
                let mut buf: Vec<f64> = ch.iter().map(|&v| v as f64).collect();
                chain.apply_zero_phase_ch(ci, &mut buf);
                if buf.len() >= skip + keep {
                    buf[skip..skip + keep].to_vec()
                } else {
                    Vec::new()
                }
            }).collect();
            for (ci, seg) in filtered.into_iter().enumerate() {
                if ci < n_ch { data[ci].extend(seg); }
            }
        }
        window_lens.push(keep);
    }
    (data, window_lens)
}

/// Compute PREP-aligned quality metrics for every channel (parallelized with `rayon`)
/// and flag suggested-bad scalp EEG channels using canonical PREP thresholds.
pub fn detect(input: &DetectInput) -> Vec<ChannelMetrics> {
    detect_with(input, BadThresholds::default())
}

/// Like [`detect`], using custom [`BadThresholds`].
pub fn detect_with(input: &DetectInput, thresh: BadThresholds) -> Vec<ChannelMetrics> {
    let n = input.data.len();
    if n == 0 {
        return Vec::new();
    }
    let any_elig = input.eligible.is_none_or(|m| m.iter().any(|&b| b));
    let eval_mask: Vec<bool> = (0..n)
        .map(|i| !any_elig || input.eligible.is_none_or(|m| m.get(i).copied().unwrap_or(false)))
        .collect();

    // Contiguous window ranges inside each channel's buffer.
    let min_len = input.data.iter().enumerate()
        .filter(|(i, _)| eval_mask[*i])
        .map(|(_, c)| c.len())
        .min()
        .unwrap_or(0);
    let ranges: Vec<(usize, usize)> = if input.window_lens.is_empty() {
        if min_len > 0 { vec![(0, min_len)] } else { Vec::new() }
    } else {
        let mut out = Vec::with_capacity(input.window_lens.len());
        let mut off = 0usize;
        for &len in input.window_lens {
            if len > 0 && off + len <= min_len {
                out.push((off, off + len));
            }
            off += len;
        }
        out
    };

    // 1 Hz zero-phase high-pass detrending (PREP NoisyChannels) on a working copy of
    // each eligible channel, filtered per contiguous window so no step artifact occurs.
    let hp_chain = (input.fs > 4.0).then(|| {
        FilterChain::design(
            &[FilterSpec::new(FilterKind::HighPass { cutoff_hz: 1.0, order: 4 })],
            input.fs as f32,
        )
    });
    let detrended: Vec<Vec<f64>> = (0..n).into_par_iter().map(|i| {
        if !eval_mask[i] || ranges.is_empty() {
            return Vec::new();
        }
        let src = &input.data[i];
        let mut out = Vec::with_capacity(min_len);
        for &(a, b) in &ranges {
            let mut seg = src[a..b].to_vec();
            if let Some(ref hp) = hp_chain {
                if seg.len() >= 32 {
                    hp.apply_zero_phase(&mut seg);
                }
            }
            out.extend_from_slice(&seg);
        }
        out
    }).collect();

    // Re-index window ranges inside the compacted `detrended` vectors.
    let det_ranges: Vec<(usize, usize)> = {
        let mut out = Vec::with_capacity(ranges.len());
        let mut off = 0usize;
        for &(a, b) in &ranges {
            let len = b - a;
            out.push((off, off + len));
            off += len;
        }
        out
    };

    // Per-channel robust spread, line-noise ratio, and PREP high-frequency ratio.
    let nyq = input.fs * 0.5;
    let per_ch: Vec<(f64, f64, f64)> = (0..n).into_par_iter().map(|i| {
        if !eval_mask[i] || detrended[i].is_empty() {
            return (0.0, 0.0, 0.0);
        }
        let rs = robust_std(&detrended[i]);
        let (lr, hf) = spectral_ratios(&detrended[i], &det_ranges, input.fs, input.line_hz);
        (rs, lr, hf)
    }).collect();

    let pos_stds: Vec<f64> = per_ch.iter().enumerate()
        .filter(|(i, (rs, _, _))| eval_mask[*i] && *rs > 0.0)
        .map(|(_, (rs, _, _))| *rs)
        .collect();
    let median_std = median(&pos_stds);
    let iqr_std = robust_iqr(&pos_stds);

    let elig_hfs: Vec<f64> = per_ch.iter().enumerate()
        .filter(|(i, _)| eval_mask[*i])
        .map(|(_, (_, _, hf))| *hf)
        .collect();
    let median_hf = median(&elig_hfs);
    let iqr_hf = robust_iqr(&elig_hfs);

    // PREP 1-second windowed spatial neighbor correlation (parallel across channels).
    let corr_stats: Vec<(f64, f64)> = (0..n).into_par_iter().map(|i| {
        if !eval_mask[i] {
            return (f64::NAN, f64::NAN);
        }
        windowed_neighbor_corr(i, &detrended, &det_ranges, input.fs, input.positions, &eval_mask)
    }).collect();

    (0..n).map(|i| {
        let has_position = input.positions.get(i).and_then(|p| *p).is_some();
        let evaluated = eval_mask[i];
        let (rs, lr, hf) = per_ch[i];
        let (corr, low_frac) = corr_stats[i];

        if !evaluated {
            return ChannelMetrics {
                index: i,
                name: input.names.get(i).cloned().unwrap_or_default(),
                robust_std: 0.0,
                z_dev: 0.0,
                line_ratio: 0.0,
                hf_ratio: 0.0,
                z_hf: 0.0,
                nyq_hz: nyq,
                neighbor_corr: f64::NAN,
                low_corr_frac: f64::NAN,
                line_hz: input.line_hz,
                evaluated: false,
                has_position,
                flags: BadFlags::default(),
            };
        }

        let flat = rs < thresh.flat_uv || (median_std > 0.0 && rs < FLAT_REL * median_std);
        let z_dev = if iqr_std > 1e-6 * median_std.max(1.0) {
            (rs - median_std) / iqr_std
        } else {
            0.0
        };
        let noisy = median_std > 0.0
            && (rs > thresh.noisy_factor * median_std
                || (z_dev > thresh.noisy_z && rs > 2.5 * median_std));
        let z_hf = if iqr_hf > 1e-6 { (hf - median_hf) / iqr_hf } else { 0.0 };
        let hf_noise = nyq > 55.0 && hf > HF_RATIO_MIN && (z_hf > thresh.hf_z || hf > HF_RATIO_HARD);
        let line_noise = lr > thresh.line_ratio;
        let uncorrelated = !flat && low_frac.is_finite() && low_frac > thresh.corr_bad_frac;

        ChannelMetrics {
            index: i,
            name: input.names.get(i).cloned().unwrap_or_default(),
            robust_std: rs,
            z_dev,
            line_ratio: lr,
            hf_ratio: hf,
            z_hf,
            nyq_hz: nyq,
            neighbor_corr: corr,
            low_corr_frac: low_frac,
            line_hz: input.line_hz,
            evaluated: true,
            has_position,
            flags: BadFlags { flat, noisy, hf_noise, line_noise, uncorrelated },
        }
    }).collect()
}

/// The suggested-bad source indices from a metrics set (evaluated EEG channels only).
pub fn suggested_bad(metrics: &[ChannelMetrics]) -> Vec<usize> {
    suggested_bad_with(metrics, BadCriteria::default())
}

/// Like [`suggested_bad`], considering only the criteria enabled in `criteria`.
pub fn suggested_bad_with(metrics: &[ChannelMetrics], criteria: BadCriteria) -> Vec<usize> {
    metrics.iter().filter(|m| m.evaluated && m.flags.matches(criteria)).map(|m| m.index).collect()
}

/// Re-evaluate cached [`ChannelMetrics`] against custom `criteria` and `thresh`
/// without re-decoding the recording.
pub fn suggested_bad_with_thresholds(
    metrics:  &[ChannelMetrics],
    criteria: BadCriteria,
    thresh:   BadThresholds,
) -> Vec<usize> {
    if thresh == BadThresholds::default() {
        return suggested_bad_with(metrics, criteria);
    }
    let mut stds: Vec<f64> = metrics.iter()
        .filter(|m| m.evaluated && m.robust_std.is_finite() && m.robust_std > 0.0)
        .map(|m| m.robust_std)
        .collect();
    let median_std = if stds.is_empty() { 0.0 } else {
        let mid = stds.len() / 2;
        *stds.select_nth_unstable_by(mid, |a, b| a.total_cmp(b)).1
    };
    metrics.iter().filter(|m| {
        if !m.evaluated { return false; }
        let rs = m.robust_std;
        let flat = rs < thresh.flat_uv || (median_std > 0.0 && rs < FLAT_REL * median_std);
        let noisy = median_std > 0.0
            && (rs > thresh.noisy_factor * median_std
                || (m.z_dev > thresh.noisy_z && rs > 2.5 * median_std));
        let hf_noise = m.nyq_hz > 55.0
            && m.hf_ratio > HF_RATIO_MIN
            && (m.z_hf > thresh.hf_z || m.hf_ratio > HF_RATIO_HARD);
        let line_noise = m.line_ratio > thresh.line_ratio;
        let uncorrelated = !flat && m.low_corr_frac.is_finite() && m.low_corr_frac > thresh.corr_bad_frac;
        BadFlags { flat, noisy, hf_noise, line_noise, uncorrelated }.matches(criteria)
    }).map(|m| m.index).collect()
}

/// PREP-style 1-second windowed max |Pearson correlation| with the `NEIGHBORS_K`
/// nearest eligible positioned EEG neighbors.  Returns `(median_max_r, frac_below_0_4)`;
/// `(NaN, NaN)` when the channel has no 3D position or no positioned EEG neighbors.
fn windowed_neighbor_corr(
    i:          usize,
    detrended:  &[Vec<f64>],
    det_ranges: &[(usize, usize)],
    fs:         f64,
    positions:  &[Option<[f32; 3]>],
    eval_mask:  &[bool],
) -> (f64, f64) {
    let Some(pi) = positions.get(i).and_then(|p| *p) else { return (f64::NAN, f64::NAN) };
    let pi = [pi[0] as f64, pi[1] as f64, pi[2] as f64];

    let mut neighbors: Vec<(f64, usize)> = (0..detrended.len())
        .filter(|&j| j != i && eval_mask[j] && !detrended[j].is_empty())
        .filter_map(|j| positions.get(j).and_then(|p| *p).map(|p| {
            let d = (p[0] as f64 - pi[0]).powi(2)
                  + (p[1] as f64 - pi[1]).powi(2)
                  + (p[2] as f64 - pi[2]).powi(2);
            (d, j)
        }))
        .collect();
    if neighbors.is_empty() || det_ranges.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    neighbors.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let nbrs: Vec<usize> = neighbors.into_iter().take(NEIGHBORS_K).map(|(_, j)| j).collect();

    let win_n = (fs.round() as usize).max(16);
    let xi = &detrended[i];
    let mut w_maxs: Vec<f64> = Vec::new();
    for &(a, b) in det_ranges {
        let len = b - a;
        if len < 4 { continue; }
        if len < win_n {
            let m = nbrs.iter()
                .map(|&j| pearson(&xi[a..b], &detrended[j][a..b]).abs())
                .fold(0.0f64, f64::max);
            w_maxs.push(m);
        } else {
            let mut s0 = a;
            while s0 + win_n <= b {
                let s1 = s0 + win_n;
                let m = nbrs.iter()
                    .map(|&j| pearson(&xi[s0..s1], &detrended[j][s0..s1]).abs())
                    .fold(0.0f64, f64::max);
                w_maxs.push(m);
                s0 = s1;
            }
        }
    }
    if w_maxs.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    let bad_n = w_maxs.iter().filter(|&&r| r < CORR_MIN).count();
    (median(&w_maxs), bad_n as f64 / w_maxs.len() as f64)
}

/// Average Welch PSD across contiguous windows and compute `(line_ratio, hf_ratio)`.
fn spectral_ratios(sig: &[f64], det_ranges: &[(usize, usize)], fs: f64, line_hz: f64) -> (f64, f64) {
    let min_win = det_ranges.iter().map(|&(a, b)| b - a).min().unwrap_or(0);
    let nperseg = dsp::default_nperseg(min_win);
    if nperseg < 2 || det_ranges.is_empty() {
        return (0.0, 0.0);
    }
    let mut freqs = Vec::new();
    let mut power_acc = Vec::new();
    let mut count = 0usize;
    for &(a, b) in det_ranges {
        if b - a < nperseg { continue; }
        let psd = dsp::welch(&sig[a..b], fs, nperseg, nperseg / 2);
        if power_acc.is_empty() {
            freqs = psd.freqs;
            power_acc = psd.psd;
        } else if psd.psd.len() == power_acc.len() {
            for (acc, &p) in power_acc.iter_mut().zip(&psd.psd) { *acc += p; }
        }
        count += 1;
    }
    if count == 0 || freqs.len() < 2 {
        return (0.0, 0.0);
    }
    let inv = 1.0 / count as f64;
    for p in &mut power_acc { *p *= inv; }
    let psd = Psd { freqs, psd: power_acc };

    let nyq = *psd.freqs.last().unwrap();
    let total_lo = if nyq > 2.0 { 1.0 } else { 0.0 };
    let total = psd.band_power(total_lo, nyq);
    if total <= 0.0 {
        return (0.0, 0.0);
    }
    let line_pow = if line_hz > 1.0 && line_hz < nyq {
        psd.band_power(line_hz - 1.0, line_hz + 1.0)
    } else {
        0.0
    };
    let lr = (line_pow / total).clamp(0.0, 1.0);
    let hf = if nyq > 55.0 {
        let lf = psd.band_power(1.0, 45.0);
        let hf_raw = psd.band_power(45.0, nyq);
        let hf_clean = (hf_raw - if line_hz >= 44.0 { line_pow } else { 0.0 }).max(0.0);
        (hf_clean / lf.max(1e-18)).sqrt()
    } else {
        0.0
    };
    (lr, hf)
}

/// Robust standard deviation: `1.4826 · median(|x − median(x)|)`.
fn robust_std(x: &[f64]) -> f64 {
    if x.is_empty() {
        return 0.0;
    }
    let med = median(x);
    let dev: Vec<f64> = x.iter().map(|&v| (v - med).abs()).collect();
    1.4826 * median(&dev)
}

/// Normal-consistent IQR (`0.7413 · (Q75 − Q25)`) for PREP robust z-scores.
fn robust_iqr(x: &[f64]) -> f64 {
    if x.len() < 4 {
        return 0.0;
    }
    let mut v = x.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = v.len();
    let q25 = v[n / 4];
    let q75 = v[(3 * n) / 4];
    0.7413 * (q75 - q25)
}

/// Pearson correlation of two equal-length signals; 0 for degenerate input.
fn pearson(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    let ma = a[..n].iter().sum::<f64>() / n as f64;
    let mb = b[..n].iter().sum::<f64>() / n as f64;
    let (mut num, mut da, mut db) = (0.0, 0.0, 0.0);
    for k in 0..n {
        let (x, y) = (a[k] - ma, b[k] - mb);
        num += x * y;
        da += x * x;
        db += y * y;
    }
    if da <= 0.0 || db <= 0.0 {
        return 0.0;
    }
    num / (da.sqrt() * db.sqrt())
}

/// O(n) median of a slice via `select_nth_unstable_by`; 0 for empty input.
fn median(x: &[f64]) -> f64 {
    if x.is_empty() {
        return 0.0;
    }
    let mut v = x.to_vec();
    let n = v.len();
    let m = n / 2;
    let cmp = |a: &f64, b: &f64| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal);
    let (_, hi, _) = v.select_nth_unstable_by(m, cmp);
    let hi_val = *hi;
    if n % 2 == 0 {
        let lo_val = v[..m].iter().copied().fold(f64::NEG_INFINITY, f64::max);
        (lo_val + hi_val) * 0.5
    } else {
        hi_val
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    /// Build channels sharing a common oscillation plus per-channel noise, then
    /// inject specific defects and check the right flags trip.
    fn shared_signal(n: usize, fs: f64, offset: f64) -> Vec<f64> {
        (0..n).map(|i| {
            let t = i as f64 / fs;
            (2.0 * std::f64::consts::PI * 10.0 * t + offset).sin() * 20.0
        }).collect()
    }

    #[test]
    fn flags_a_flat_channel() {
        let fs = 128.0;
        let n = 1024;
        let nm = names(&["Fp1", "Fp2", "C3", "C4", "Cz"]);
        let pos = super::super::positions_for(&nm, None);
        let mut data: Vec<Vec<f64>> = (0..nm.len()).map(|k| shared_signal(n, fs, k as f64 * 0.1)).collect();
        data[2] = vec![0.0; n]; // C3 dead-flat

        let m = detect(&DetectInput { names: &nm, data: &data, fs, positions: &pos, line_hz: 50.0, eligible: None, window_lens: &[] });
        assert!(m[2].flags.flat, "C3 should be flat: {:?}", m[2]);
        assert!(!m[0].flags.flat, "Fp1 should not be flat");
        assert!(suggested_bad(&m).contains(&2));
    }

    #[test]
    fn flags_a_noisy_channel() {
        let fs = 128.0;
        let n = 1024;
        let nm = names(&["Fp1", "Fp2", "C3", "C4", "Cz"]);
        let pos = super::super::positions_for(&nm, None);
        let mut data: Vec<Vec<f64>> = (0..nm.len()).map(|k| shared_signal(n, fs, k as f64 * 0.1)).collect();
        // C4: same signal scaled up 20× → robust std far above the median.
        for v in data[3].iter_mut() { *v *= 20.0; }

        let m = detect(&DetectInput { names: &nm, data: &data, fs, positions: &pos, line_hz: 50.0, eligible: None, window_lens: &[] });
        assert!(m[3].flags.noisy, "C4 should be noisy: {:?}", m[3]);
    }

    #[test]
    fn flags_line_noise() {
        let fs = 256.0;
        let n = 4096;
        let nm = names(&["Fp1", "Fp2", "C3", "C4", "Cz"]);
        let pos = super::super::positions_for(&nm, None);
        let mut data: Vec<Vec<f64>> = (0..nm.len()).map(|k| shared_signal(n, fs, k as f64 * 0.1)).collect();
        // C3: dominated by a 50 Hz tone.
        for (i, v) in data[2].iter_mut().enumerate() {
            let t = i as f64 / fs;
            *v = (2.0 * std::f64::consts::PI * 50.0 * t).sin() * 200.0;
        }
        let m = detect(&DetectInput { names: &nm, data: &data, fs, positions: &pos, line_hz: 50.0, eligible: None, window_lens: &[] });
        assert!(m[2].flags.line_noise, "C3 should trip line noise: ratio={}", m[2].line_ratio);
        assert!(!m[0].flags.line_noise, "Fp1 ratio={}", m[0].line_ratio);
    }

    #[test]
    fn flags_uncorrelated_channel() {
        let fs = 128.0;
        let n = 2048;
        let nm = names(&["Fp1", "Fp2", "C3", "C4", "Cz", "P3", "P4"]);
        let pos = super::super::positions_for(&nm, None);
        // All share the same field...
        let mut data: Vec<Vec<f64>> = (0..nm.len()).map(|k| shared_signal(n, fs, k as f64 * 0.02)).collect();
        // ...except C3 (idx 2), which is independent noise of comparable amplitude
        // (so it isn't flat or noisy — only the correlation criterion should trip).
        let mut seed = 12345u64;
        for v in data[2].iter_mut() {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            *v = ((seed >> 33) as f64 / (1u64 << 31) as f64 - 1.0) * 20.0;
        }
        let m = detect(&DetectInput { names: &nm, data: &data, fs, positions: &pos, line_hz: 50.0, eligible: None, window_lens: &[] });
        assert!(m[2].flags.uncorrelated, "C3 should be uncorrelated: corr={} frac={}", m[2].neighbor_corr, m[2].low_corr_frac);
        assert!(!m[0].flags.uncorrelated, "Fp1 corr={}", m[0].neighbor_corr);
    }

    #[test]
    fn clean_array_flags_nothing() {
        let fs = 128.0;
        let n = 2048;
        let nm = names(&["Fp1", "Fp2", "C3", "C4", "Cz", "P3", "P4", "O1"]);
        let pos = super::super::positions_for(&nm, None);
        // Shared field + small independent jitter per channel → all correlated,
        // similar spread, no line tone.
        let mut seed = 999u64;
        let data: Vec<Vec<f64>> = (0..nm.len()).map(|k| {
            let base = shared_signal(n, fs, k as f64 * 0.02);
            base.into_iter().map(|v| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                v + ((seed >> 40) as f64 / (1u64 << 23) as f64 - 1.0) * 2.0
            }).collect()
        }).collect();
        let m = detect(&DetectInput { names: &nm, data: &data, fs, positions: &pos, line_hz: 50.0, eligible: None, window_lens: &[] });
        assert!(suggested_bad(&m).is_empty(), "clean array flagged: {:?}",
            m.iter().filter(|c| c.flags.any()).map(|c| (&c.name, c.flags)).collect::<Vec<_>>());
    }

    #[test]
    fn ignores_non_eeg_channels_when_scoped() {
        let fs = 200.0;
        let n = 2000;
        let nm = names(&["F3", "F4", "C3", "C4", "O1", "O2", "SaO2", "ABD"]);
        let pos = super::super::positions_for(&nm, None);
        let mut data: Vec<Vec<f64>> = (0..6).map(|k| shared_signal(n, fs, k as f64 * 0.03)).collect();
        data.push(vec![98.0; n]);  // SaO2 constant (flat if unscoped)
        data.push(shared_signal(n, fs, 0.0).into_iter().map(|v| v * 40.0).collect()); // ABD huge
        let elig = [true, true, true, true, true, true, false, false];
        let m = detect(&DetectInput { names: &nm, data: &data, fs, positions: &pos, line_hz: 60.0, eligible: Some(&elig), window_lens: &[] });
        assert!(suggested_bad(&m).is_empty(), "non-EEG should not be flagged: {:?}", suggested_bad(&m));
        assert!(!m[6].evaluated && !m[7].evaluated);
        assert!(m[0].evaluated && m[0].robust_std > 10.0);
    }

    #[test]
    fn drift_does_not_cause_false_uncorrelated() {
        let fs = 256.0;
        let n = 4096;
        let nm = names(&["Fp1", "Fp2", "F3", "F4", "C3", "C4", "Cz"]);
        let pos = super::super::positions_for(&nm, None);
        // Shared 10 Hz EEG + independent large 0.15 Hz slow drifts (like BioSemi DC drift).
        let data: Vec<Vec<f64>> = (0..nm.len()).map(|k| {
            (0..n).map(|i| {
                let t = i as f64 / fs;
                let eeg = (2.0 * std::f64::consts::PI * 10.0 * t + k as f64 * 0.03).sin() * 15.0;
                let drift = (2.0 * std::f64::consts::PI * 0.15 * t + k as f64 * 1.1).sin() * 300.0;
                eeg + drift
            }).collect()
        }).collect();
        let m = detect(&DetectInput { names: &nm, data: &data, fs, positions: &pos, line_hz: 60.0, eligible: None, window_lens: &[] });
        assert!(suggested_bad(&m).is_empty(), "slow drift falsely flagged: {:?}",
            m.iter().filter(|c| c.flags.any()).map(|c| (&c.name, c.flags, c.neighbor_corr)).collect::<Vec<_>>());
    }

    #[test]
    fn flags_high_frequency_noise_channel() {
        let fs = 256.0;
        let n = 4096;
        let nm = names(&["Fp1", "Fp2", "F3", "F4", "C3", "C4", "Cz"]);
        let pos = super::super::positions_for(&nm, None);
        let mut data: Vec<Vec<f64>> = (0..nm.len()).map(|k| shared_signal(n, fs, k as f64 * 0.02)).collect();
        // Inject strong 80 Hz + 95 Hz HF noise (away from 50 Hz mains) into C3 (idx 4).
        for (i, v) in data[4].iter_mut().enumerate() {
            let t = i as f64 / fs;
            *v += (2.0 * std::f64::consts::PI * 80.0 * t).sin() * 45.0
                + (2.0 * std::f64::consts::PI * 95.0 * t).sin() * 45.0;
        }
        let m = detect(&DetectInput { names: &nm, data: &data, fs, positions: &pos, line_hz: 50.0, eligible: None, window_lens: &[] });
        assert!(m[4].flags.hf_noise, "C3 should trip HF noise: hf_ratio={}", m[4].hf_ratio);
        assert!(!m[0].flags.hf_noise, "Fp1 should not trip HF noise: hf_ratio={}", m[0].hf_ratio);
    }
}
