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
/// Above this fraction of total power at a mains line a channel reads as **line-noisy**.
const LINE_RATIO: f64 = 0.30;

/// Window-local quality of one channel.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Quality {
    /// Standard deviation (amplitude) over the window, in the signal's unit.
    pub std:        f64,
    /// Fraction of samples pinned at the window's min or max — saturation / railing (0..1).
    pub clip_frac:  f64,
    /// Power at the strongest mains line (50 or 60 Hz) as a fraction of total power (0..1).
    pub line_ratio: f64,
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
    /// Strong mains component.
    pub fn noisy(&self) -> bool { self.line_ratio > LINE_RATIO }

    /// The worst-of verdict for a status dot: a flat or railed channel is `Bad` (no signal),
    /// heavy line noise is `Fair` (degraded), otherwise `Good`.
    pub fn status(&self) -> QualityStatus {
        if self.flat() || self.railed() { QualityStatus::Bad }
        else if self.noisy()            { QualityStatus::Fair }
        else                            { QualityStatus::Good }
    }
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

    // Mains interference: single-bin power (Goertzel) at each line frequency, as a fraction of
    // total power (variance).  Needs at least ~2 cycles of the lowest line to be meaningful.
    let line_ratio = if var > 1e-12 && n as f64 >= 2.0 * fs / LINE_HZ[0] {
        let strongest = LINE_HZ.iter()
            .map(|&f| goertzel_power(samples, mean, f, fs))
            .fold(0.0f64, f64::max);
        (strongest / var).clamp(0.0, 1.0)
    } else {
        0.0
    };

    Quality { std, clip_frac, line_ratio }
}

/// Per-sample power at frequency `f` via the Goertzel single-bin DFT, mean removed.  Scaled so a
/// pure tone at `f` returns its own variance (`A²/2`), making the ratio to total variance ~1 for
/// a signal that is all line — the normalisation `channel_quality`'s `line_ratio` relies on.
fn goertzel_power(x: &[f64], mean: f64, f: f64, fs: f64) -> f64 {
    let n = x.len();
    if n == 0 { return 0.0; }
    let w     = 2.0 * PI * f / fs;
    let coeff = 2.0 * w.cos();
    let (mut s1, mut s2) = (0.0f64, 0.0f64);
    for &v in x {
        let s0 = (v - mean) + coeff * s1 - s2;
        s2 = s1;
        s1 = s0;
    }
    // |X(f)|² from the two trailing states, then normalise to per-sample tone variance.
    let mag2 = s1 * s1 + s2 * s2 - coeff * s1 * s2;
    2.0 * mag2 / (n as f64 * n as f64)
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
}
