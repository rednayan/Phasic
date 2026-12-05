//! Welch power-spectral-density (PSD) estimation.
//!
//! Pure DSP, no UI/IO — like the rest of `dsp`, so it can be unit-tested in
//! isolation.  Given a per-channel sample buffer it returns a one-sided PSD in
//! µV²/Hz (assuming the input is µV), following the standard Welch method:
//! split into overlapping Hann-windowed segments, periodogram each, average.
//! The normalisation matches `scipy.signal.welch(..., scaling='density')`, so
//! integrating the PSD over `[0, fs/2]` recovers the signal's mean square
//! (Parseval) — the property the tests pin down.
//!
//! The FFT itself is delegated to `rustfft`; everything around it (windowing,
//! detrending, scaling, one-sided folding, band integration) lives here.

use rustfft::{num_complex::Complex, FftPlanner};

/// How a spectrum is estimated from a channel's samples.  The shared seam for the
/// spectrum pane (and, later, the live rolling spectrum + band-power path), so both
/// the offline caches and the online updater agree on what "the spectrum" means.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum SpectrumMethod {
    /// Welch: overlapping Hann segments, power-averaged → a smooth, low-variance
    /// power-spectral-density (µV²/Hz).  The default.
    #[default]
    Welch,
    /// Multitaper (DPSS / Slepian): Thomson adaptive multitaper power-spectral-density
    /// (µV²/Hz) with optimal bias-variance trade-off and strong leakage suppression.
    Multitaper,
    /// Raw: a single Hann-windowed FFT over the whole analysed window → a sharp,
    /// higher-variance magnitude spectrum (µV).  Good for spotting line noise and
    /// exact tones that averaging would smear.
    Raw,
}

impl SpectrumMethod {
    pub fn label(self) -> &'static str {
        match self {
            SpectrumMethod::Welch      => "Welch PSD",
            SpectrumMethod::Multitaper => "Multitaper",
            SpectrumMethod::Raw        => "Raw FFT",
        }
    }
}

/// A one-sided spectrum: `psd[k]` at frequency `freqs[k]` (Hz).  `freqs` runs from
/// 0 (DC) to the Nyquist frequency `fs / 2`.  The `psd` values are **power density**
/// (µV²/Hz) when produced by [`welch`], or **magnitude** (µV) when produced by
/// [`magnitude_spectrum`] — the caller tracks which via [`SpectrumMethod`].
pub struct Psd {
    pub freqs: Vec<f64>,
    pub psd:   Vec<f64>,
}

impl Psd {
    /// Integrate the PSD over `[lo, hi]` Hz (trapezoidally, with the band edges
    /// linearly interpolated between bins) to get absolute band power in µV².
    /// Clamps to the available frequency range; returns 0 for an empty PSD or an
    /// empty/degenerate band.
    pub fn band_power(&self, lo: f64, hi: f64) -> f64 {
        let (lo, hi) = (lo.min(hi), lo.max(hi));
        if self.freqs.len() < 2 {
            return 0.0;
        }
        let mut power = 0.0;
        for i in 0..self.freqs.len() - 1 {
            let (fa, fb) = (self.freqs[i], self.freqs[i + 1]);
            // Clip this bin interval to the requested band.
            let (a, b) = (fa.max(lo), fb.min(hi));
            if b <= a || fb <= fa {
                continue;
            }
            // Linearly interpolate the PSD at the clipped edges.
            let (pa0, pb0) = (self.psd[i], self.psd[i + 1]);
            let interp = |f: f64| pa0 + (pb0 - pa0) * (f - fa) / (fb - fa);
            power += 0.5 * (interp(a) + interp(b)) * (b - a);
        }
        power
    }
}

/// A sensible default segment length for a signal of `len` samples: the largest
/// power of two that fits, capped at 1024 (enough frequency resolution without
/// over-splitting) and floored at 8.  Returns 0 when `len < 8` (too short to
/// estimate a spectrum) so callers can bail.  Shared by the spectrum pane and the
/// band-power topomap so they segment identically.
pub fn default_nperseg(len: usize) -> usize {
    if len < 8 {
        return 0;
    }
    let target = len.min(1024);
    let mut n = 1;
    while n * 2 <= target {
        n *= 2;
    }
    n
}

/// Sample-rate-aware power-of-two segment length targeting `target_s` seconds
/// (e.g. `4.0 s` for PSD -> `Δf ≈ 0.20–0.31 Hz` across 160–2048 Hz, or `2.0 s`
/// for spectrograms).  Rounds to the nearest power of two within `[8, 16384]`
/// that fits `len`; returns `0` when `len < 8` or `fs <= 0`.
pub fn default_nperseg_for_fs(len: usize, fs: f64, target_s: f64) -> usize {
    if len < 8 || !fs.is_finite() || fs <= 0.0 {
        return 0;
    }
    let desired = (fs * target_s.max(0.25)).round().clamp(8.0, 16_384.0) as usize;
    let cap = desired.min(len);
    let mut n = 1usize;
    while n * 2 <= cap {
        n *= 2;
    }
    // Prefer the next power of two when it is strictly closer to `desired` and still fits.
    if n * 2 <= len && n * 2 <= 16_384 && desired > n && (desired - n) > (n * 2 - desired) {
        n *= 2;
    }
    if n < 8 { 0 } else { n }
}

/// The length-`n` Hann window `0.5 - 0.5·cos(2πi/(n-1))`.  Shared by [`welch`]
/// (per segment) and [`magnitude_spectrum`] (one window) so they taper identically.
fn hann(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (n - 1) as f64).cos())
        .collect()
}

/// Welch PSD of `signal` (µV) sampled at `fs` Hz, using Hann-windowed segments of
/// `nperseg` samples overlapping by `noverlap`.  Each segment is mean-detrended
/// before windowing.  Returns an empty PSD when the inputs are degenerate
/// (`fs <= 0`, `nperseg < 2`, or the signal is shorter than one segment).
pub fn welch(signal: &[f64], fs: f64, nperseg: usize, noverlap: usize) -> Psd {
    let n = nperseg;
    if fs <= 0.0 || n < 2 || signal.len() < n {
        return Psd { freqs: Vec::new(), psd: Vec::new() };
    }

    // Hann window and its power (∑w²) — the density normalisation divisor.
    let window = hann(n);
    let win_power: f64 = window.iter().map(|w| w * w).sum();
    let scale = 1.0 / (fs * win_power);

    // Segment hop.  A zero/over-long overlap degenerates to non-overlapping.
    let step = n.saturating_sub(noverlap).max(1);

    let n_bins = n / 2 + 1;
    let mut acc = vec![0.0f64; n_bins];
    let mut n_seg = 0usize;

    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(n);
    let mut buf = vec![Complex { re: 0.0, im: 0.0 }; n];

    let mut start = 0usize;
    while start + n <= signal.len() {
        let seg = &signal[start..start + n];
        let mean = seg.iter().sum::<f64>() / n as f64;
        for (b, (&x, &w)) in buf.iter_mut().zip(seg.iter().zip(window.iter())) {
            *b = Complex { re: (x - mean) * w, im: 0.0 };
        }
        fft.process(&mut buf);

        for (k, slot) in acc.iter_mut().enumerate() {
            // One-sided: double every bin except DC and (for even n) Nyquist.
            let one_sided = if k == 0 || (n % 2 == 0 && k == n / 2) { 1.0 } else { 2.0 };
            *slot += buf[k].norm_sqr() * scale * one_sided;
        }
        n_seg += 1;
        start += step;
    }

    let inv = 1.0 / n_seg.max(1) as f64;
    let psd: Vec<f64> = acc.into_iter().map(|p| p * inv).collect();
    let freqs: Vec<f64> = (0..n_bins).map(|k| k as f64 * fs / n as f64).collect();
    Psd { freqs, psd }
}

/// Raw magnitude spectrum of `signal` (µV) sampled at `fs` Hz: a **single**
/// Hann-windowed FFT over the *entire* buffer (no segmenting, no averaging), so the
/// caller controls the frequency resolution purely by how much it passes.  Sharper
/// but noisier than [`welch`] — the tool for spotting line noise and exact tones.
///
/// The signal is mean-detrended, then normalised by the window's coherent gain
/// (∑w) and doubled for the one-sided fold (except DC and, for even length, the
/// Nyquist bin), so a pure tone of amplitude `A` reads ≈ `A` µV at its bin.  Returns
/// an empty spectrum for degenerate inputs (`fs <= 0` or fewer than 2 samples).
pub fn magnitude_spectrum(signal: &[f64], fs: f64) -> Psd {
    let n = signal.len();
    if fs <= 0.0 || n < 2 {
        return Psd { freqs: Vec::new(), psd: Vec::new() };
    }

    // Hann window; coherent gain (∑w) is the amplitude normalisation divisor.
    let window  = hann(n);
    let win_sum: f64 = window.iter().sum();
    let scale   = if win_sum > 0.0 { 1.0 / win_sum } else { 0.0 };

    let mean = signal.iter().sum::<f64>() / n as f64;
    let mut buf: Vec<Complex<f64>> = signal.iter().zip(window.iter())
        .map(|(&x, &w)| Complex { re: (x - mean) * w, im: 0.0 })
        .collect();

    let mut planner = FftPlanner::<f64>::new();
    planner.plan_fft_forward(n).process(&mut buf);

    let n_bins = n / 2 + 1;
    let psd: Vec<f64> = (0..n_bins).map(|k| {
        // One-sided: double every bin except DC and (for even n) Nyquist.
        let one_sided = if k == 0 || (n % 2 == 0 && k == n / 2) { 1.0 } else { 2.0 };
        buf[k].norm() * scale * one_sided
    }).collect();
    let freqs: Vec<f64> = (0..n_bins).map(|k| k as f64 * fs / n as f64).collect();
    Psd { freqs, psd }
}

/// Welch PSD of every channel (each a sample buffer at `fs` Hz), segmented identically via
/// [`default_nperseg`] and computed in parallel — the shared "spectrum for a channel set" the
/// live band-power map wants (and that the whole-recording aggregates open-code today).  A
/// channel too short to segment yields an empty [`Psd`], whose [`band_power`](Psd::band_power)
/// is then 0.
pub fn psd_set(channels: &[Vec<f64>], fs: f64) -> Vec<Psd> {
    use rayon::prelude::*;
    channels.par_iter().map(|ch| {
        let nperseg = default_nperseg_for_fs(ch.len(), fs, 4.0);
        welch(ch, fs, nperseg, nperseg / 2)
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    /// A pure sinusoid's PSD must peak at its own frequency.
    #[test]
    fn sinusoid_peaks_at_its_frequency() {
        let fs = 256.0;
        let n = 4096;
        let f0 = 40.0; // 40 = 640 * 256/4096 → lands on a bin for nperseg=512
        let sig: Vec<f64> = (0..n).map(|i| (2.0 * PI * f0 * i as f64 / fs).sin()).collect();

        let p = welch(&sig, fs, 512, 256);
        let (kmax, _) = p.psd.iter().enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap();
        assert!((p.freqs[kmax] - f0).abs() < 1.0, "peak at {} Hz, want {f0}", p.freqs[kmax]);
    }

    /// Parseval: integrating the one-sided PSD over the whole band recovers the
    /// signal's mean square (A²/2 for a unit sinusoid).  This is the load-bearing
    /// check on the scaling / one-sided folding.
    #[test]
    fn integrated_psd_matches_mean_square() {
        let fs = 256.0;
        let n = 8192;
        let f0 = 32.0; // on a 512-bin grid → minimal leakage
        let amp = 3.0;
        let sig: Vec<f64> = (0..n).map(|i| amp * (2.0 * PI * f0 * i as f64 / fs).sin()).collect();

        let p = welch(&sig, fs, 512, 256);
        let total = p.band_power(0.0, fs / 2.0);
        let expected = amp * amp / 2.0; // mean square of A·sin
        assert!((total - expected).abs() / expected < 0.05,
            "integrated power {total}, want ≈ {expected}");
    }

    /// Band power localises: a 10 Hz tone puts nearly all its power in the alpha
    /// band (8–13), almost none in beta (13–30).
    #[test]
    fn band_power_localises_to_the_tone() {
        let fs = 256.0;
        let n = 8192;
        let sig: Vec<f64> = (0..n).map(|i| (2.0 * PI * 10.0 * i as f64 / fs).sin()).collect();

        let p = welch(&sig, fs, 512, 256);
        let alpha = p.band_power(8.0, 13.0);
        let beta  = p.band_power(13.0, 30.0);
        assert!(alpha > 20.0 * beta, "alpha {alpha} should dominate beta {beta}");
    }

    /// `psd_set` gives one PSD per channel, each localising to that channel's own tone — the
    /// per-channel spectra the live band-power map reads.
    #[test]
    fn psd_set_is_per_channel() {
        let fs = 256.0;
        let n = 4096;
        let alpha_ch: Vec<f64> = (0..n).map(|i| (2.0 * PI * 10.0 * i as f64 / fs).sin()).collect();
        let beta_ch:  Vec<f64> = (0..n).map(|i| (2.0 * PI * 22.0 * i as f64 / fs).sin()).collect();
        let set = psd_set(&[alpha_ch, beta_ch], fs);
        assert_eq!(set.len(), 2);
        assert!(set[0].band_power(8.0, 13.0) > 20.0 * set[0].band_power(18.0, 26.0),
                "channel 0 is an alpha tone");
        assert!(set[1].band_power(18.0, 26.0) > 20.0 * set[1].band_power(8.0, 13.0),
                "channel 1 is a beta tone");
        // A channel too short to segment yields an empty PSD (band power 0), not a panic.
        let short = psd_set(&[vec![1.0, 2.0, 3.0]], fs);
        assert_eq!(short[0].band_power(0.0, fs / 2.0), 0.0);
    }

    /// White-ish noise spreads power roughly flat, so no single narrow band holds
    /// the lion's share — a sanity check that the estimator isn't concentrating.
    #[test]
    fn broadband_is_not_concentrated() {
        let fs = 256.0;
        let n = 16384;
        // Deterministic pseudo-noise: sum of many incommensurate tones.
        let sig: Vec<f64> = (0..n).map(|i| {
            let t = i as f64 / fs;
            (1..40).map(|k| (2.0 * PI * (k as f64 * 3.1 + 0.7) * t).sin()).sum::<f64>()
        }).collect();

        let p = welch(&sig, fs, 1024, 512);
        let total = p.band_power(0.0, fs / 2.0);
        let alpha = p.band_power(8.0, 13.0);
        assert!(alpha < 0.5 * total, "no single band should hold most power");
    }

    #[test]
    fn degenerate_inputs_are_empty() {
        assert!(welch(&[], 256.0, 512, 256).psd.is_empty());
        assert!(welch(&[1.0; 10], 0.0, 8, 4).psd.is_empty());   // fs <= 0
        assert!(welch(&[1.0; 4], 256.0, 512, 256).psd.is_empty()); // shorter than a segment
    }

    /// The raw magnitude spectrum peaks at a tone's frequency and — thanks to the
    /// coherent-gain normalisation — reads back that tone's amplitude in µV.  This
    /// is the property that makes the raw view an interpretable amplitude readout.
    #[test]
    fn magnitude_reads_tone_amplitude() {
        let fs = 256.0;
        let n = 4096;          // f0 lands on a bin: 40 = 640·256/4096
        let f0 = 40.0;
        let amp = 7.0;
        let sig: Vec<f64> = (0..n).map(|i| amp * (2.0 * PI * f0 * i as f64 / fs).sin()).collect();

        let m = magnitude_spectrum(&sig, fs);
        let (kmax, &peak) = m.psd.iter().enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap();
        assert!((m.freqs[kmax] - f0).abs() < 1.0, "peak at {} Hz, want {f0}", m.freqs[kmax]);
        assert!((peak - amp).abs() / amp < 0.02, "peak magnitude {peak} µV, want ≈ {amp}");
    }

    /// Raw is *sharper* than Welch on the same buffer: one FFT over the whole window
    /// gives a finer frequency grid than Welch's capped segments.
    #[test]
    fn raw_grid_is_finer_than_welch() {
        let fs = 256.0;
        let n = 8192;
        let sig: Vec<f64> = (0..n).map(|i| (2.0 * PI * 10.0 * i as f64 / fs).sin()).collect();
        let raw = magnitude_spectrum(&sig, fs);
        let w   = welch(&sig, fs, default_nperseg(n), default_nperseg(n) / 2);
        assert!(raw.freqs.len() > w.freqs.len(), "raw {} bins should exceed welch {}",
                raw.freqs.len(), w.freqs.len());
    }

    #[test]
    fn magnitude_degenerate_inputs_are_empty() {
        assert!(magnitude_spectrum(&[], 256.0).psd.is_empty());
        assert!(magnitude_spectrum(&[1.0; 8], 0.0).psd.is_empty()); // fs <= 0
        assert!(magnitude_spectrum(&[1.0], 256.0).psd.is_empty());  // < 2 samples
    }

    #[test]
    fn default_nperseg_is_power_of_two_within_bounds() {
        assert_eq!(default_nperseg(3), 0);
        assert_eq!(default_nperseg(8), 8);
        assert_eq!(default_nperseg(1000), 512);
        assert_eq!(default_nperseg(5000), 1024); // capped
    }

    #[test]
    fn default_nperseg_for_fs_scales_with_sampling_rate() {
        assert_eq!(default_nperseg_for_fs(40_000, 160.0, 4.0), 512);   // 3.2 s, df = 0.3125 Hz
        assert_eq!(default_nperseg_for_fs(40_000, 200.0, 4.0), 1024);  // 5.12 s, df = 0.195 Hz
        assert_eq!(default_nperseg_for_fs(40_000, 256.0, 4.0), 1024);  // 4.0 s, df = 0.25 Hz
        assert_eq!(default_nperseg_for_fs(40_000, 512.0, 4.0), 2048);  // 4.0 s, df = 0.25 Hz
        assert_eq!(default_nperseg_for_fs(40_000, 2048.0, 4.0), 8192); // 4.0 s, df = 0.25 Hz
        assert_eq!(default_nperseg_for_fs(3, 256.0, 4.0), 0);
    }

    #[test]
    fn band_power_zero_outside_range() {
        let fs = 256.0;
        let n = 4096;
        let sig: Vec<f64> = (0..n).map(|i| (2.0 * PI * 10.0 * i as f64 / fs).sin()).collect();
        let p = welch(&sig, fs, 512, 256);
        // A band entirely above the tone holds ~no power.
        assert!(p.band_power(60.0, 100.0) < 1e-3);
    }
}
