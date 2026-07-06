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

use crate::dsp::{self, Psd};

/// Robust spread below this absolute value (µV) is a dead/flat channel.
const FLAT_STD_UV: f64 = 1e-2;
/// …or below this fraction of the array's median spread.
const FLAT_REL: f64 = 0.05;
/// Robust spread above this multiple of the median spread is a noisy outlier.
const NOISY_FACTOR: f64 = 5.0;
/// Line-band power fraction above this flags mains contamination.
const LINE_RATIO_MAX: f64 = 0.4;
/// Max neighbor correlation below this flags an uncorrelated channel.
const CORR_MIN: f64 = 0.4;
/// Number of nearest spatial neighbors used for the correlation metric.
const NEIGHBORS_K: usize = 4;
/// Default mains frequency (Hz) when none is given by the recording metadata.
pub const DEFAULT_LINE_HZ: f64 = 50.0;

/// Which criteria tripped for a channel.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BadFlags {
    pub flat:         bool,
    pub noisy:        bool,
    pub line_noise:   bool,
    pub uncorrelated: bool,
}

impl BadFlags {
    /// Any criterion tripped ⇒ suggested bad.
    pub fn any(&self) -> bool {
        self.flat || self.noisy || self.line_noise || self.uncorrelated
    }

    /// A short human-readable reason (for tooltips / the review list).
    pub fn reason(&self) -> String {
        let mut r = Vec::new();
        if self.flat { r.push("flat"); }
        if self.noisy { r.push("noisy"); }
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
    /// Robust standard deviation (1.4826·MAD), in the signal's units (µV).
    pub robust_std:    f64,
    /// Fraction of total power in the ±1 Hz mains band `[0, 1]`.
    pub line_ratio:    f64,
    /// Max |Pearson correlation| with the nearest spatial neighbors; `NaN` when
    /// the channel has no known position (criterion not evaluated).
    pub neighbor_corr: f64,
    pub flags:         BadFlags,
}

/// Inputs for a detection pass over the source channels.
pub struct DetectInput<'a> {
    pub names:     &'a [String],
    /// Per-channel samples (source order, already filtered, no montage/interp).
    pub data:      &'a [Vec<f64>],
    pub fs:        f64,
    /// Per-channel unit-sphere positions (`None` = no known location).
    pub positions: &'a [Option<[f32; 3]>],
    pub line_hz:   f64,
}

/// Compute quality metrics for every channel and flag suggested-bad ones.
pub fn detect(input: &DetectInput) -> Vec<ChannelMetrics> {
    let n = input.data.len();
    if n == 0 {
        return Vec::new();
    }
    let nperseg = dsp::default_nperseg(input.data.iter().map(|c| c.len()).min().unwrap_or(0));

    // Per-channel robust spread and line-noise ratio.
    let robust_std: Vec<f64> = input.data.iter().map(|c| robust_std(c)).collect();
    let line_ratio: Vec<f64> = input.data.iter().map(|c| {
        if nperseg < 2 { return 0.0; }
        let psd = dsp::welch(c, input.fs, nperseg, nperseg / 2);
        line_ratio(&psd, input.line_hz)
    }).collect();

    // Median spread across channels, ignoring exact-zero (absent) channels.
    let median_std = median(&robust_std.iter().copied().filter(|&s| s > 0.0).collect::<Vec<_>>());

    (0..n).map(|i| {
        let rs = robust_std[i];
        let flat = rs < FLAT_STD_UV || (median_std > 0.0 && rs < FLAT_REL * median_std);
        let noisy = median_std > 0.0 && rs > NOISY_FACTOR * median_std;
        let line_noise = line_ratio[i] > LINE_RATIO_MAX;

        let corr = neighbor_corr(i, input);
        let uncorrelated = corr.is_finite() && corr < CORR_MIN;

        ChannelMetrics {
            index: i,
            name: input.names.get(i).cloned().unwrap_or_default(),
            robust_std: rs,
            line_ratio: line_ratio[i],
            neighbor_corr: corr,
            // A flat channel is trivially uncorrelated; don't double-report it.
            flags: BadFlags { flat, noisy, line_noise, uncorrelated: uncorrelated && !flat },
        }
    }).collect()
}

/// The suggested-bad source indices from a metrics set.
pub fn suggested_bad(metrics: &[ChannelMetrics]) -> Vec<usize> {
    metrics.iter().filter(|m| m.flags.any()).map(|m| m.index).collect()
}

/// Max |Pearson correlation| of channel `i` with its `NEIGHBORS_K` nearest
/// positioned neighbors; `NaN` when `i` has no position or no positioned
/// neighbors exist.
fn neighbor_corr(i: usize, input: &DetectInput) -> f64 {
    let Some(pi) = input.positions.get(i).and_then(|p| *p) else { return f64::NAN };
    let pi = [pi[0] as f64, pi[1] as f64, pi[2] as f64];

    // Rank other positioned channels by chordal distance.
    let mut neighbors: Vec<(f64, usize)> = (0..input.data.len())
        .filter(|&j| j != i)
        .filter_map(|j| input.positions.get(j).and_then(|p| *p).map(|p| {
            let d = (p[0] as f64 - pi[0]).powi(2)
                  + (p[1] as f64 - pi[1]).powi(2)
                  + (p[2] as f64 - pi[2]).powi(2);
            (d, j)
        }))
        .collect();
    if neighbors.is_empty() {
        return f64::NAN;
    }
    neighbors.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

    neighbors.iter().take(NEIGHBORS_K)
        .map(|&(_, j)| pearson(&input.data[i], &input.data[j]).abs())
        .fold(0.0f64, f64::max)
}

/// Fraction of total PSD power within ±1 Hz of the mains frequency.
fn line_ratio(psd: &Psd, line_hz: f64) -> f64 {
    if psd.freqs.len() < 2 {
        return 0.0;
    }
    let nyq = *psd.freqs.last().unwrap();
    let total = psd.band_power(0.0, nyq);
    if total <= 0.0 {
        return 0.0;
    }
    psd.band_power(line_hz - 1.0, line_hz + 1.0) / total
}

/// Robust standard deviation: `1.4826 · median(|x − median(x)|)`, the
/// normal-consistent MAD estimator (insensitive to the very outliers we hunt).
fn robust_std(x: &[f64]) -> f64 {
    if x.is_empty() {
        return 0.0;
    }
    let med = median(x);
    let dev: Vec<f64> = x.iter().map(|&v| (v - med).abs()).collect();
    1.4826 * median(&dev)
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

/// Median of a slice (copies + sorts); 0 for empty input.
fn median(x: &[f64]) -> f64 {
    if x.is_empty() {
        return 0.0;
    }
    let mut v = x.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let m = v.len() / 2;
    if v.len() % 2 == 0 { (v[m - 1] + v[m]) / 2.0 } else { v[m] }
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

        let m = detect(&DetectInput { names: &nm, data: &data, fs, positions: &pos, line_hz: 50.0 });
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

        let m = detect(&DetectInput { names: &nm, data: &data, fs, positions: &pos, line_hz: 50.0 });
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
        let m = detect(&DetectInput { names: &nm, data: &data, fs, positions: &pos, line_hz: 50.0 });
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
        let m = detect(&DetectInput { names: &nm, data: &data, fs, positions: &pos, line_hz: 50.0 });
        assert!(m[2].flags.uncorrelated, "C3 should be uncorrelated: corr={}", m[2].neighbor_corr);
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
        let m = detect(&DetectInput { names: &nm, data: &data, fs, positions: &pos, line_hz: 50.0 });
        assert!(suggested_bad(&m).is_empty(), "clean array flagged: {:?}",
            m.iter().filter(|c| c.flags.any()).map(|c| (&c.name, c.flags)).collect::<Vec<_>>());
    }
}
