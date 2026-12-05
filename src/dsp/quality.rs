//! Per-channel live signal-quality metrics — pure math, no UI/IO.
//!
//! A live electrode fails in a few characteristic ways, and each has a cheap, window-local
//! signature: a **dead / disconnected** channel is nearly constant (tiny variance); a
//! **railed / saturated** one pins many of its samples at an extreme; a channel with poor
//! contact picks up **mains interference** (a strong 50/60 Hz line component).  This module
//! reduces a short window of one channel to those three numbers so the live view can flag
//! struggling channels as they happen.
//!
//! The metrics are deliberately raw (an amplitude, two ratios); the [`QualityStatus`] verdict
//! applies thresholds tuned for EEG in µV — the common case — but a caller for another modality
//! can read the numbers and judge them itself.

use std::f64::consts::PI;

/// The mains frequencies checked for interference.  Both are tested and the stronger taken, so
/// the metric is region-agnostic (50 Hz Europe/Asia, 60 Hz Americas) without configuration.
const LINE_HZ: [f64; 2] = [50.0, 60.0];

/// Below this standard deviation a channel reads as **flat** (dead / disconnected), in the
/// signal's own unit — µV for EEG, where a live electrode's brain signal is many µV.
const FLAT_STD: f64 = 0.5;
/// Above this fraction of samples pinned at an extreme a channel reads as **railed**.
const RAIL_FRAC: f64 = 0.10;
/// Above this fraction of total power at a mains line (combined with [`LINE_RMS_MIN`]) a
/// channel reads as **line-noisy**.
const LINE_RATIO: f64 = 0.45;
/// Minimum 50/60 Hz RMS amplitude (µV for EEG) before `line_ratio` can flag a channel as
/// noisy.  Prevents quiet setups (e.g. electrodes in saline water with ~1–5 µV thermal
/// noise and ~2 µV ambient pickup) from tripping the ratio check.
const LINE_RMS_MIN: f64 = 15.0;
/// Heavy 50/60 Hz RMS amplitude (µV for EEG) that flags a channel as noisy even when slow
/// DC drift inflates total variance and keeps `line_ratio` below [`LINE_RATIO`].
const LINE_RMS_HIGH: f64 = 50.0;

/// Window-local quality of one channel.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Quality {
    /// Standard deviation (amplitude) over the window, in the signal's unit.
    pub std:        f64,
    /// Fraction of samples pinned at the window's min or max — saturation / railing (0..1).
    pub clip_frac:  f64,
    /// Power at the strongest mains line (50 or 60 Hz) as a fraction of total power (0..1).
    pub line_ratio: f64,
    /// RMS amplitude at the strongest mains line (50 or 60 Hz), in the signal's unit.
    pub line_rms:   f64,
}

/// A channel's overall verdict, worst-of the individual signatures — what a status dot shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QualityStatus {
    /// Nothing wrong.
    Good,
    /// Elevated mains interference — usable but degraded.
    Fair,
    /// Dead (flat) or saturated (railed) — the channel is not carrying signal.
    Bad,
}

impl Quality {
    /// Near-constant: dead electrode or a disconnected input.
    pub fn flat(&self)  -> bool { self.std < FLAT_STD }
    /// Saturating: many samples pinned at an extreme.
    pub fn railed(&self) -> bool { self.clip_frac > RAIL_FRAC }
    /// Strong mains component: requires a meaningful absolute 50/60 Hz amplitude so quiet
    /// saline/resting channels with a few µV of ambient hum don't false-alarm.
    pub fn noisy(&self) -> bool {
        (self.line_rms >= LINE_RMS_MIN && self.line_ratio > LINE_RATIO)
            || self.line_rms >= LINE_RMS_HIGH
    }

    /// Exponentially smooth `cur` onto `prev` (`alpha` in `0..=1`) to prevent single-window
    /// flickering near a threshold while keeping genuine faults responsive.
    pub fn smooth(prev: Self, cur: Self, alpha: f64) -> Self {
        let a = alpha.clamp(0.0, 1.0);
        let b = 1.0 - a;
        Self {
            std:        b * prev.std        + a * cur.std,
            clip_frac:  b * prev.clip_frac  + a * cur.clip_frac,
            line_ratio: b * prev.line_ratio + a * cur.line_ratio,
            line_rms:   b * prev.line_rms   + a * cur.line_rms,
        }
    }

    /// Compact summary of the measured numbers for hover tooltips.
    pub fn detail(&self) -> String {
        let mut s = format!(
            "std {:.1} µV · 50/60 Hz {:.1} µV ({:.0}%)",
            self.std, self.line_rms, self.line_ratio * 100.0,
        );
        if self.clip_frac > 0.01 {
            s.push_str(&format!(" · clip {:.0}%", self.clip_frac * 100.0));
        }
        s
    }

    /// The worst-of verdict for a status dot: a flat or railed channel is `Bad` (no signal),
    /// heavy line noise is `Fair` (degraded), otherwise `Good`.
    pub fn status(&self) -> QualityStatus {
        if self.flat() || self.railed() { QualityStatus::Bad }
        else if self.noisy()            { QualityStatus::Fair }
        else                            { QualityStatus::Good }
    }
}

/// Parse an impedance value string from `meta/1` (e.g. `"4.2 kOhm"`, `"12.5 kΩ"`,
/// `"4200 Ohm"`, `"18"`) into **kΩ**.  Returns `None` if unparseable or negative.
pub fn parse_impedance_kohm(raw: &str) -> Option<f64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() { return None; }
    let end = trimmed
        .find(|c: char| !(c.is_ascii_digit() || matches!(c, '.' | '+' | '-' | 'e' | 'E')))
        .unwrap_or(trimmed.len());
    let num: f64 = trimmed[..end].parse().ok()?;
    if !num.is_finite() || num < 0.0 { return None; }
    let unit = trimmed[end..].trim().to_ascii_lowercase();
    let kohm = if unit.starts_with('m') {
        num * 1000.0                                     // MOhm / MΩ
    } else if unit.starts_with('k') || unit.is_empty() {
        num                                              // kOhm / kΩ / bare kΩ
    } else if unit.contains("ohm") || unit.contains('ω') || unit.contains('\u{2126}') {
        num / 1000.0                                     // Ohm / Ω
    } else {
        num
    };
    Some(kohm)
}

/// Standard EEG electrode impedance verdict from a hardware kΩ measurement:
/// `< 10 kΩ` = Good, `10–50 kΩ` = Fair (elevated), `≥ 50 kΩ` = Bad (poor contact).
pub fn impedance_status(kohm: f64) -> QualityStatus {
    if kohm >= 50.0      { QualityStatus::Bad }
    else if kohm >= 10.0 { QualityStatus::Fair }
    else                 { QualityStatus::Good }
}

impl Quality {
    /// A plain-language reading of a struggling channel: `(short tag, likely cause + what to
    /// do)`, or `None` when it's fine.  Worded about the **electrode / signal**, never the
    /// connection — these metrics only see the samples' content, and a perfect LSL link can
    /// still carry a hum-ridden or dead channel (the live bar reports delivery separately).
    pub fn explain(&self) -> Option<(&'static str, &'static str)> {
        if self.flat() {
            Some(("flat", "Almost no signal — electrode disconnected, cable unplugged, or the \
                           channel is off.  Check the lead and connector."))
        } else if self.railed() {
            Some(("saturated", "Pinned at the amplifier's limit — usually a large electrode \
                                offset (dry or lifting electrode, poor reference/ground).  \
                                Re-seat or re-gel it."))
        } else if self.noisy() {
            Some(("mains hum", "Strong 50/60 Hz pickup — usually poor skin contact (high \
                                impedance) or moving cables.  Improve contact, keep cables \
                                still, move away from mains-powered equipment."))
        } else {
            None
        }
    }
}

/// Reduce a window of one channel's samples to its [`Quality`].  A window shorter than a couple
/// of mains cycles can't measure line noise, so `line_ratio` is 0 then (never a false alarm).
pub fn channel_quality(samples: &[f64], fs: f64) -> Quality {
    let n = samples.len();
    if n == 0 { return Quality::default(); }

    let mean = samples.iter().sum::<f64>() / n as f64;
    let var  = samples.iter().map(|&x| { let d = x - mean; d * d }).sum::<f64>() / n as f64;
    let std  = var.sqrt();

    // Railing: samples sitting within a whisker of the window extreme.  A clean signal grazes
    // its min/max only briefly; a saturated one flattens against the rail.  The tolerance is a
    // tiny fraction of the range, so a dead-flat channel (range ~0) doesn't count as railed —
    // that is `flat`'s job, and the two shouldn't both fire.
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &x in samples {
        if x < lo { lo = x; }
        if x > hi { hi = x; }
    }
    let range = hi - lo;
    let clip_frac = if range > FLAT_STD {
        let tol = range * 1e-3;
        samples.iter().filter(|&&x| x <= lo + tol || x >= hi - tol).count() as f64 / n as f64
    } else {
        0.0
    };

    // Mains interference: single-bin power (Hann-windowed Goertzel) at each line frequency
    // strictly below Nyquist, as both an absolute RMS amplitude and a fraction of total power
    // (variance).  Needs at least ~2 cycles of the line frequency to be meaningful.
    let (line_ratio, line_rms) = if var > 1e-12 && fs > 0.0 {
        let strongest = LINE_HZ.iter()
            .copied()
            .filter(|&f| f < 0.5 * fs - 1.0 && (n as f64) >= 2.0 * fs / f)
            .map(|f| goertzel_power(samples, mean, f, fs))
            .fold(0.0f64, f64::max);
        ((strongest / var).clamp(0.0, 1.0), strongest.max(0.0).sqrt())
    } else {
        (0.0, 0.0)
    };

    Quality { std, clip_frac, line_ratio, line_rms }
}

/// Like [`channel_quality`], but excludes invalid / zero-filled packet-drop samples when
/// `valid` is provided.  Returns `None` when fewer than half the window (or fewer than 2
/// samples) is valid — too much packet loss to make an electrode-contact verdict.
pub fn channel_quality_valid(samples: &[f64], valid: Option<&[bool]>, fs: f64) -> Option<Quality> {
    let Some(v) = valid else {
        return (!samples.is_empty()).then(|| channel_quality(samples, fs));
    };
    let clean: Vec<f64> = samples.iter().enumerate()
        .filter(|&(i, &x)| v.get(i).copied().unwrap_or(true) && x.is_finite())
        .map(|(_, &x)| x)
        .collect();
    if clean.len() < (samples.len() / 2).max(2) {
        return None;
    }
    Some(channel_quality(&clean, fs))
}

/// Per-sample power at frequency `f` via a Hann-windowed Goertzel single-bin DFT, mean removed.
/// Normalised by the coherent gain `sum(w)` so a pure tone at `f` returns its own variance
/// (`A²/2`), while slow DC drift ramps suffer orders of magnitude less sidelobe leakage than a
/// rectangular window.
fn goertzel_power(x: &[f64], mean: f64, f: f64, fs: f64) -> f64 {
    let n = x.len();
    if n < 2 { return 0.0; }
    let w       = 2.0 * PI * f / fs;
    let coeff   = 2.0 * w.cos();
    let inv_nm1 = 1.0 / (n - 1) as f64;
    let (mut s1, mut s2) = (0.0f64, 0.0f64);
    let mut sum_w = 0.0f64;
    for (k, &v) in x.iter().enumerate() {
        let wk = 0.5 * (1.0 - (2.0 * PI * k as f64 * inv_nm1).cos());
        sum_w += wk;
        let s0 = (v - mean) * wk + coeff * s1 - s2;
        s2 = s1;
        s1 = s0;
    }
    if sum_w <= 0.0 { return 0.0; }
    // |X(f)|² from the two trailing states, normalised by coherent gain to tone variance.
    let mag2 = s1 * s1 + s2 * s2 - coeff * s1 * s2;
    2.0 * mag2 / (sum_w * sum_w)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A clean multi-tone signal (no DC, no line, no rail) reads as Good.
    #[test]
    fn clean_signal_is_good() {
        let fs = 250.0;
        let x: Vec<f64> = (0..500).map(|i| {
            let t = i as f64 / fs;
            30.0 * (2.0 * PI * 10.0 * t).sin() + 15.0 * (2.0 * PI * 22.0 * t).sin()
        }).collect();
        let q = channel_quality(&x, fs);
        assert!(!q.flat(),   "std {} should not read flat", q.std);
        assert!(!q.railed(), "clip_frac {} should not read railed", q.clip_frac);
        assert!(!q.noisy(),  "line_ratio {} should not read noisy", q.line_ratio);
        assert_eq!(q.status(), QualityStatus::Good);
    }

    /// A near-constant (dead) channel reads as flat → Bad.
    #[test]
    fn dead_channel_is_flat() {
        let fs = 250.0;
        let x: Vec<f64> = (0..500).map(|i| 100.0 + 0.01 * (i % 3) as f64).collect(); // ~constant
        let q = channel_quality(&x, fs);
        assert!(q.flat(), "std {} should read flat", q.std);
        assert_eq!(q.status(), QualityStatus::Bad);
    }

    /// A saturated channel — a sine hard-clipped at ±50 — pins many samples at the rail → Bad.
    #[test]
    fn clipped_channel_is_railed() {
        let fs = 250.0;
        let x: Vec<f64> = (0..500).map(|i| {
            (200.0 * (2.0 * PI * 8.0 * i as f64 / fs).sin()).clamp(-50.0, 50.0)
        }).collect();
        let q = channel_quality(&x, fs);
        assert!(q.railed(), "clip_frac {} should read railed", q.clip_frac);
        assert!(!q.flat(), "a clipped channel still varies, so it is not flat");
        assert_eq!(q.status(), QualityStatus::Bad);
    }

    /// A channel dominated by a 60 Hz line reads as noisy → Fair (usable but degraded).
    #[test]
    fn mains_dominated_channel_is_noisy() {
        let fs = 250.0;
        // Mostly 60 Hz line with a little brain signal underneath.
        let x: Vec<f64> = (0..500).map(|i| {
            let t = i as f64 / fs;
            40.0 * (2.0 * PI * 60.0 * t).sin() + 5.0 * (2.0 * PI * 10.0 * t).sin()
        }).collect();
        let q = channel_quality(&x, fs);
        assert!(q.noisy(), "line_ratio {} should read noisy", q.line_ratio);
        assert!(!q.flat() && !q.railed(), "line noise alone is Fair, not Bad");
        assert_eq!(q.status(), QualityStatus::Fair);
    }

    /// Goertzel is normalised so a pure tone returns ~its own variance (ratio ~1).
    #[test]
    fn goertzel_normalisation_matches_variance() {
        let fs = 250.0;
        let amp = 20.0;
        let x: Vec<f64> = (0..1000).map(|i| amp * (2.0 * PI * 50.0 * i as f64 / fs).sin()).collect();
        let mean = x.iter().sum::<f64>() / x.len() as f64;
        let var  = x.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / x.len() as f64;
        let p = goertzel_power(&x, mean, 50.0, fs);
        assert!((p / var - 1.0).abs() < 0.02, "pure tone: goertzel/var = {} (want ~1)", p / var);
    }

    #[test]
    fn empty_window_is_default() {
        assert_eq!(channel_quality(&[], 250.0), Quality::default());
    }

    /// Quiet saline-water electrode with a few µV of ambient 50 Hz pickup must stay Good
    /// even though 50 Hz is a large fraction of the tiny total variance.
    #[test]
    fn saline_low_amplitude_hum_is_good() {
        let fs = 250.0;
        // 3 µV peak (~2.1 µV RMS) 50 Hz + 2 µV peak (~1.4 µV RMS) 10 Hz → ratio ~0.69,
        // but absolute line RMS is only ~2.1 µV (well below LINE_RMS_MIN = 15 µV).
        let x: Vec<f64> = (0..500).map(|i| {
            let t = i as f64 / fs;
            3.0 * (2.0 * PI * 50.0 * t).sin() + 2.0 * (2.0 * PI * 10.0 * t).sin()
        }).collect();
        let q = channel_quality(&x, fs);
        assert!(q.line_ratio > 0.5, "test setup should have high ratio, got {}", q.line_ratio);
        assert!(q.line_rms < 5.0, "line_rms should be small, got {}", q.line_rms);
        assert!(!q.noisy(), "tiny ambient hum in saline must not flag noisy");
        assert_eq!(q.status(), QualityStatus::Good);
    }

    /// Heavy mains hum on top of large slow DC drift still flags noisy via LINE_RMS_HIGH.
    #[test]
    fn heavy_mains_hum_with_drift_is_noisy() {
        let fs = 250.0;
        let x: Vec<f64> = (0..500).map(|i| {
            let t = i as f64 / fs;
            80.0 * (2.0 * PI * 50.0 * t).sin() + 200.0 * (2.0 * PI * 0.5 * t).sin()
        }).collect();
        let q = channel_quality(&x, fs);
        assert!(q.line_rms >= 50.0, "expected >= 50 uV RMS, got {}", q.line_rms);
        assert!(q.noisy());
        assert_eq!(q.status(), QualityStatus::Fair);
    }

    #[test]
    fn impedance_parsing_handles_common_units() {
        assert!((parse_impedance_kohm("4.2 kOhm").unwrap() - 4.2).abs() < 1e-6);
        assert!((parse_impedance_kohm("12.5 kΩ").unwrap() - 12.5).abs() < 1e-6);
        assert!((parse_impedance_kohm("4200 Ohm").unwrap() - 4.2).abs() < 1e-6);
        assert!((parse_impedance_kohm("18").unwrap() - 18.0).abs() < 1e-6);
        assert!((parse_impedance_kohm("1.5 MOhm").unwrap() - 1500.0).abs() < 1e-6);
        assert_eq!(parse_impedance_kohm("bad"), None);
        assert_eq!(impedance_status(4.2), QualityStatus::Good);
        assert_eq!(impedance_status(18.0), QualityStatus::Fair);
        assert_eq!(impedance_status(65.0), QualityStatus::Bad);
    }

    /// Low sample rates must not alias in-band brain rhythms onto 50/60 Hz mains bins.
    #[test]
    fn nyquist_guard_prevents_low_sfreq_aliasing() {
        // At 100 Hz, 40 Hz aliases to 60 Hz if Goertzel is evaluated past Nyquist.
        // Mix a small incommensurate rhythm so discrete sampling doesn't repeat exact peaks.
        let fs1 = 100.0;
        let x1: Vec<f64> = (0..200).map(|i| {
            let t = i as f64 / fs1;
            40.0 * (2.0 * PI * 40.0 * t).sin() + 12.0 * (2.0 * PI * 7.3 * t).sin()
        }).collect();
        let q1 = channel_quality(&x1, fs1);
        assert_eq!(q1.line_rms, 0.0);
        assert_eq!(q1.status(), QualityStatus::Good);

        // At 64 Hz, 14 Hz aliases to 50 Hz if Goertzel is evaluated past Nyquist.
        let fs2 = 64.0;
        let x2: Vec<f64> = (0..128).map(|i| {
            let t = i as f64 / fs2;
            40.0 * (2.0 * PI * 14.0 * t).sin() + 12.0 * (2.0 * PI * 5.3 * t).sin()
        }).collect();
        let q2 = channel_quality(&x2, fs2);
        assert_eq!(q2.line_rms, 0.0);
        assert_eq!(q2.status(), QualityStatus::Good);
    }

    /// Hann-windowed Goertzel rejects sidelobe leakage from a steep DC drift ramp.
    #[test]
    fn hann_goertzel_rejects_large_dc_drift_ramp() {
        let fs = 512.0;
        let n = 1024;
        let x: Vec<f64> = (0..n).map(|i| 5000.0 * (i as f64) / (n - 1) as f64).collect();
        let q = channel_quality(&x, fs);
        assert!(q.line_rms < 0.1, "expected < 0.1 uV leakage on DC ramp, got {}", q.line_rms);
        assert!(!q.noisy(), "DC drift ramp must not trigger mains hum");
    }

    /// Zero-filled packet gaps must not make a high-DC-offset EEG channel read as railed,
    /// and a heavily dropped window returns `None` rather than a bogus electrode verdict.
    #[test]
    fn channel_quality_valid_ignores_zero_filled_packet_gaps() {
        let fs = 250.0;
        let n = 500;
        let mut x: Vec<f64> = (0..n)
            .map(|i| 15_000.0 + 25.0 * (2.0 * PI * 10.0 * i as f64 / fs).sin())
            .collect();
        let mut valid = vec![true; n];
        for i in 100..175 {
            x[i] = 0.0;
            valid[i] = false;
        }
        let q = channel_quality_valid(&x, Some(&valid), fs)
            .expect("15% packet drop still has enough valid samples");
        assert!(!q.railed(), "zero-filled gap must not trigger railed, clip_frac = {}", q.clip_frac);
        assert_eq!(q.status(), QualityStatus::Good);

        for i in 0..350 {
            x[i] = 0.0;
            valid[i] = false;
        }
        assert_eq!(
            channel_quality_valid(&x, Some(&valid), fs),
            None,
            "70% packet loss must suppress electrode verdict",
        );
    }
}
