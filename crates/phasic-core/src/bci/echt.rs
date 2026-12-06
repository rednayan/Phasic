//! Endpoint-Corrected Hilbert Transform (**ecHT**) — real-time causal
//! instantaneous phase & amplitude tracking (Schreglmann et al., *Nature
//! Communications* 2021, 12:363).
//!
//! ## Why ecHT beats a standard Hilbert transform for live BCI
//! A standard FFT Hilbert transform assumes the finite window `x[0..N]` is
//! periodic, introducing a sharp step discontinuity between `x[N−1]` and `x[0]`
//! that produces severe Gibbs ringing and >30° phase error right at the live
//! edge `x[N−1]`.  **ecHT** multiplies the analytic FFT spectrum by the complex
//! transfer function `H(e^{jω})` of a **causal** Butterworth bandpass filter
//! before the IFFT: causality concentrates the circular-wrap transient at the
//! *left* edge (`n = 0`), leaving the live *right* edge (`n = N−1`) clean and
//! phase-accurate (`< 5°` error) with sub-millisecond compute time.

use std::f64::consts::PI;
use std::sync::Arc;
use rustfft::{num_complex::Complex, Fft, FftPlanner};

/// Instantaneous analytic estimate at the causal right edge of a window.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EchtSample {
    /// Band-limited real part `Re(z[N−1])` (in input signal units, e.g. µV).
    pub real:      f64,
    /// Quadrature (90°-shifted) imaginary part `Im(z[N−1])`.
    pub imag:      f64,
    /// Instantaneous amplitude envelope `|z[N−1]|`.
    pub amplitude: f64,
    /// Instantaneous phase `atan2(Im, Re) ∈ (−π, π]` (radians; `0` = cosine peak,
    /// `±π` = trough).
    pub phase_rad: f64,
}

impl EchtSample {
    /// Instantaneous phase in degrees `∈ (−180, 180]`.
    pub fn phase_deg(&self) -> f64 {
        self.phase_rad.to_degrees()
    }
}

/// Configuration for [`Echt`].
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EchtConfig {
    /// Lower passband edge (Hz), e.g., `8.0` for alpha.
    pub low_hz:  f64,
    /// Upper passband edge (Hz), e.g., `12.0` for alpha.
    pub high_hz: f64,
    /// Causal Butterworth filter order per edge (default `2`, matching
    /// Schreglmann et al. 2021).
    pub order:   u32,
    /// Analysis window length in samples (default ~1 s, power of two recommended
    /// for fastest FFT).
    pub win_len: usize,
}

impl EchtConfig {
    /// Standard alpha-band (8–12 Hz) ecHT configuration for sample rate `fs`.
    pub fn alpha(fs: f64) -> Self {
        Self::band(8.0, 12.0, fs)
    }

    /// Build a sensible ecHT configuration for `[low_hz, high_hz]` at sample rate `fs`,
    /// sizing `win_len` to ~1.0–1.5 s (next power of two, clamped to `[64, 2048]`).
    pub fn band(low_hz: f64, high_hz: f64, fs: f64) -> Self {
        let target = (fs.max(32.0) * 1.0).round() as usize;
        let win_len = target.next_power_of_two().clamp(64, 2048);
        Self { low_hz, high_hz, order: 2, win_len }
    }
}

/// Pre-planned Endpoint-Corrected Hilbert Transform engine (zero allocations per
/// window call once constructed).
pub struct Echt {
    cfg:     EchtConfig,
    fs:      f64,
    /// Precomputed combined kernel `K[k] = h_k · H(e^{j 2π f_k / fs}) / N`.
    kernel:  Vec<Complex<f64>>,
    fwd_fft: Arc<dyn Fft<f64>>,
    inv_fft: Arc<dyn Fft<f64>>,
    buf:     Vec<Complex<f64>>,
    scratch: Vec<Complex<f64>>,
}

impl Echt {
    /// Construct a pre-planned ecHT engine for sample rate `fs` and `cfg`.
    /// Returns `None` if `win_len < 16`, `fs <= 0`, or the passband is invalid.
    pub fn new(fs: f64, cfg: EchtConfig) -> Option<Self> {
        let n = cfg.win_len;
        if n < 16 || !fs.is_finite() || fs <= 0.0
            || !cfg.low_hz.is_finite() || !cfg.high_hz.is_finite()
            || cfg.low_hz <= 0.0 || cfg.high_hz <= cfg.low_hz || cfg.high_hz >= fs * 0.495
        {
            return None;
        }
        let order = cfg.order.clamp(1, 6);
        // Exact Schreglmann et al. (2021) causal analog Butterworth bandpass transfer
        // function: `butter(order, [low_hz, high_hz] * 2π, 'bandpass', 's')` evaluated
        // at the FFT bin frequencies via the exact low-pass → band-pass transformation
        // `s_lp = j (ω² − ω₀²) / (B ω)` where `ω₀ = √(ω_lo · ω_hi)` and `B = ω_hi − ω_lo`.
        // Gives unity gain (`1.000`) and exact `0°` phase at geometric center `ω₀`.
        let w_lo = 2.0 * PI * cfg.low_hz;
        let w_hi = 2.0 * PI * cfg.high_hz;
        let w0_sq = w_lo * w_hi;
        let bw = w_hi - w_lo;
        let poles: Vec<Complex<f64>> = (0..order)
            .map(|m| {
                let theta = PI * (2 * m + order + 1) as f64 / (2 * order) as f64;
                Complex::new(theta.cos(), theta.sin())
            })
            .collect();

        let inv_n = 1.0 / n as f64;
        let half  = n / 2;
        let mut kernel = Vec::with_capacity(n);
        for k in 0..n {
            // Discrete Hilbert analytic multiplier h_k.
            let h_mult = if k == 0 || (n % 2 == 0 && k == half) {
                1.0
            } else if k < half || (n % 2 == 1 && k <= half) {
                2.0
            } else {
                0.0
            };
            if h_mult == 0.0 || k == 0 {
                // Bandpass response is strictly zero at DC (k == 0) and on negative freqs.
                kernel.push(Complex::new(0.0, 0.0));
                continue;
            }
            let w = 2.0 * PI * (k as f64 * fs / n as f64);
            let s_lp = Complex::new(0.0, (w * w - w0_sq) / (bw * w));
            let mut h = Complex::new(1.0, 0.0);
            for &p in &poles {
                h /= s_lp - p;
            }
            kernel.push(h * (h_mult * inv_n));
        }

        let mut planner = FftPlanner::<f64>::new();
        let fwd_fft = planner.plan_fft_forward(n);
        let inv_fft = planner.plan_fft_inverse(n);
        let scratch_len = fwd_fft.get_inplace_scratch_len().max(inv_fft.get_inplace_scratch_len());

        Some(Self {
            cfg: EchtConfig { order, ..cfg },
            fs,
            kernel,
            fwd_fft,
            inv_fft,
            buf:     vec![Complex::new(0.0, 0.0); n],
            scratch: vec![Complex::new(0.0, 0.0); scratch_len],
        })
    }

    pub fn config(&self) -> EchtConfig { self.cfg }
    pub fn sfreq(&self) -> f64 { self.fs }
    pub fn win_len(&self) -> usize { self.cfg.win_len }

    /// Compute the endpoint-corrected analytic sample at the causal right edge
    /// (`window[win_len − 1]`).  Returns `None` if `window.len() != win_len`.
    pub fn process_window(&mut self, window: &[f64]) -> Option<EchtSample> {
        let n = self.cfg.win_len;
        if window.len() != n {
            return None;
        }
        // Remove window DC mean to prevent zero-frequency leakage.
        let mean = window.iter().sum::<f64>() / n as f64;
        for (dst, &x) in self.buf.iter_mut().zip(window) {
            *dst = Complex::new(x - mean, 0.0);
        }
        self.fwd_fft.process_with_scratch(&mut self.buf, &mut self.scratch);
        for (b, &k) in self.buf.iter_mut().zip(&self.kernel) {
            *b *= k;
        }
        self.inv_fft.process_with_scratch(&mut self.buf, &mut self.scratch);

        let z = self.buf[n - 1];
        Some(EchtSample {
            real:      z.re,
            imag:      z.im,
            amplitude: z.norm(),
            phase_rad: z.im.atan2(z.re),
        })
    }

    /// Run causal ecHT across a full signal `samples`, stepping every `hop`
    /// samples (`hop >= 1`), returning `(sample_index, EchtSample)` for each
    /// causal endpoint `i >= win_len − 1`.
    pub fn track_signal(&mut self, samples: &[f64], hop: usize) -> Vec<(usize, EchtSample)> {
        let n = self.cfg.win_len;
        let step = hop.max(1);
        if samples.len() < n {
            return Vec::new();
        }
        let mut out = Vec::with_capacity((samples.len() - n) / step + 1);
        let mut end = n;
        while end <= samples.len() {
            if let Some(s) = self.process_window(&samples[end - n..end]) {
                out.push((end - 1, s));
            }
            end += step;
        }
        out
    }
}

/// Streaming ring-buffer wrapper around [`Echt`] for sample-by-sample live LSL
/// phase tracking.
pub struct EchtStream {
    engine: Echt,
    ring:   Vec<f64>,
    head:   usize,
    filled: usize,
    linear: Vec<f64>,
}

impl EchtStream {
    pub fn new(fs: f64, cfg: EchtConfig) -> Option<Self> {
        let engine = Echt::new(fs, cfg)?;
        let n = engine.win_len();
        Some(Self {
            engine,
            ring:   vec![0.0; n],
            head:   0,
            filled: 0,
            linear: vec![0.0; n],
        })
    }

    /// Push one new sample; returns `Some(EchtSample)` once the ring buffer is
    /// primed (`filled == win_len`), or `None` during initial warm-up.
    pub fn push(&mut self, sample: f64) -> Option<EchtSample> {
        let n = self.ring.len();
        self.ring[self.head] = sample;
        self.head = (self.head + 1) % n;
        if self.filled < n {
            self.filled += 1;
            if self.filled < n {
                return None;
            }
        }
        // Linearize chronological order oldest..newest into pre-allocated scratch.
        let tail = n - self.head;
        self.linear[..tail].copy_from_slice(&self.ring[self.head..]);
        self.linear[tail..].copy_from_slice(&self.ring[..self.head]);
        self.engine.process_window(&self.linear)
    }

    pub fn reset(&mut self) {
        self.ring.fill(0.0);
        self.head = 0;
        self.filled = 0;
    }
}

/// Causal target-phase crossing detector for closed-loop phase-locked stimulation
/// or live trigger visualization (e.g., fire at alpha peak `0°` or trough `180°`).
#[derive(Clone, Debug)]
pub struct PhaseTrigger {
    /// Target phase in radians `∈ (−π, π]`.
    pub target_rad:      f64,
    /// Minimum instantaneous amplitude required to fire (suppresses noise triggers).
    pub min_amplitude:   f64,
    /// Minimum refractory interval between consecutive triggers (in seconds).
    pub refractory_s:    f64,
    prev_err:            Option<f64>,
    last_trigger_s:      f64,
}

impl PhaseTrigger {
    pub fn new(target_deg: f64, min_amplitude: f64, refractory_s: f64) -> Self {
        Self {
            target_rad:    wrap_pi(target_deg.to_radians()),
            min_amplitude: min_amplitude.max(0.0),
            refractory_s:  refractory_s.max(0.0),
            prev_err:      None,
            last_trigger_s: f64::NEG_INFINITY,
        }
    }

    /// Update with `(time_s, sample)` and return `true` on an upward zero-crossing
    /// of the wrapped phase error `wrap(phase − target)` while `amplitude >= min_amplitude`
    /// and outside the refractory window.
    pub fn update(&mut self, time_s: f64, sample: EchtSample) -> bool {
        let err = wrap_pi(sample.phase_rad - self.target_rad);
        let fired = if let Some(prev) = self.prev_err {
            // Upward crossing through 0 (not the ±π branch cut!).
            prev < 0.0 && err >= 0.0 && (err - prev) < PI * 0.75
                && sample.amplitude >= self.min_amplitude
                && (time_s - self.last_trigger_s) >= self.refractory_s
        } else {
            false
        };
        self.prev_err = Some(err);
        if fired {
            self.last_trigger_s = time_s;
        }
        fired
    }
}

/// Wrap angle in radians to `(−π, π]`.
#[inline]
pub fn wrap_pi(mut rad: f64) -> f64 {
    while rad <= -PI { rad += 2.0 * PI; }
    while rad > PI   { rad -= 2.0 * PI; }
    rad
}

/// Choose a step size (`hop >= 1` samples) for causal ecHT tracing that keeps
/// `≥ 20` evaluations per cycle of `high_hz` (preventing high-frequency `β`/`γ`
/// phase crossings from skipping past `PhaseTrigger`'s `0.75π` branch-cut guard)
/// while targeting `~600` plotted points.
pub fn safe_hop_for_band(fs: f64, high_hz: f64, sig_len: usize) -> usize {
    if !fs.is_finite() || fs <= 0.0 || !high_hz.is_finite() || high_hz <= 0.0 {
        return 1;
    }
    let max_freq_hop = (fs / (20.0 * high_hz)).floor().max(1.0) as usize;
    let density_hop = (sig_len / 600).max(1);
    density_hop.min(max_freq_hop).clamp(1, 16)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Compute circular mean absolute phase error in degrees.
    fn circular_err_deg(a: f64, b: f64) -> f64 {
        wrap_pi(a - b).abs().to_degrees()
    }

    #[test]
    fn echt_tracks_instantaneous_phase_and_amplitude_at_causal_edge() {
        let fs = 256.0;
        let f0 = 10.0; // center of 8–12 Hz alpha band
        let amp = 15.0;
        let n_total = 1024; // 4 seconds

        // Signal: 10 Hz cosine + slow 1.5 Hz drift + 45 Hz muscle-like interference.
        let sig: Vec<f64> = (0..n_total).map(|i| {
            let t = i as f64 / fs;
            amp * (2.0 * PI * f0 * t + 0.7).cos()
                + 25.0 * (2.0 * PI * 1.5 * t).sin()
                + 8.0 * (2.0 * PI * 45.0 * t).cos()
        }).collect();

        // Band [8.0, 12.5] Hz has exact geometric center √(8 · 12.5) = 10.0 Hz.
        let cfg = EchtConfig { low_hz: 8.0, high_hz: 12.5, order: 2, win_len: 256 };
        let mut echt = Echt::new(fs, cfg).unwrap();
        let tracked = echt.track_signal(&sig, 4);
        assert!(!tracked.is_empty());

        let mut errs = Vec::new();
        let mut amp_rel_errs = Vec::new();
        for &(idx, est) in &tracked {
            let t = idx as f64 / fs;
            let true_phase = wrap_pi(2.0 * PI * f0 * t + 0.7);
            errs.push(circular_err_deg(est.phase_rad, true_phase));
            amp_rel_errs.push((est.amplitude - amp).abs() / amp);
        }
        let mean_phase_err = errs.iter().sum::<f64>() / errs.len() as f64;
        let mean_amp_err = amp_rel_errs.iter().sum::<f64>() / amp_rel_errs.len() as f64;

        assert!(
            mean_phase_err < 3.0,
            "ecHT causal right-edge phase error too high: {mean_phase_err:.2}°"
        );
        assert!(
            mean_amp_err < 0.05,
            "ecHT amplitude tracking error too high: {:.1}%", mean_amp_err * 100.0
        );
    }

    #[test]
    fn echt_stream_matches_batch_track_exactly() {
        let fs = 200.0;
        let sig: Vec<f64> = (0..400).map(|i| {
            let t = i as f64 / fs;
            10.0 * (2.0 * PI * 10.0 * t).cos()
        }).collect();
        let cfg = EchtConfig { low_hz: 8.0, high_hz: 12.0, order: 2, win_len: 128 };
        let mut batch = Echt::new(fs, cfg).unwrap();
        let batch_out = batch.track_signal(&sig, 1);

        let mut stream = EchtStream::new(fs, cfg).unwrap();
        let mut stream_out = Vec::new();
        for (i, &x) in sig.iter().enumerate() {
            if let Some(s) = stream.push(x) {
                stream_out.push((i, s));
            }
        }
        assert_eq!(batch_out.len(), stream_out.len());
        for ((i1, s1), (i2, s2)) in batch_out.iter().zip(&stream_out) {
            assert_eq!(i1, i2);
            assert!((s1.phase_rad - s2.phase_rad).abs() < 1e-12);
            assert!((s1.amplitude - s2.amplitude).abs() < 1e-12);
        }
    }

    #[test]
    fn phase_trigger_fires_once_per_cycle_at_target_phase() {
        let fs = 256.0;
        let f0 = 10.0;
        let sig: Vec<f64> = (0..768).map(|i| {
            let t = i as f64 / fs;
            12.0 * (2.0 * PI * f0 * t).cos()
        }).collect();
        let cfg = EchtConfig { low_hz: 8.0, high_hz: 12.5, order: 2, win_len: 256 };
        let mut echt = Echt::new(fs, cfg).unwrap();
        let tracked = echt.track_signal(&sig, 1);

        // Target 0° (cosine peak), refractory 50 ms.
        let mut trig = PhaseTrigger::new(0.0, 5.0, 0.05);
        let mut fired_phases = Vec::new();
        for &(idx, s) in &tracked {
            let t = idx as f64 / fs;
            if trig.update(t, s) {
                let true_phase = wrap_pi(2.0 * PI * f0 * t);
                fired_phases.push(circular_err_deg(true_phase, 0.0));
            }
        }
        // Over 2.0 seconds of 10 Hz, should fire ~19–21 times, each near 0°.
        assert!(
            (18..=22).contains(&fired_phases.len()),
            "expected ~20 triggers over 2 s at 10 Hz, got {}", fired_phases.len()
        );
        let mean_err = fired_phases.iter().sum::<f64>() / fired_phases.len() as f64;
        assert!(mean_err < 12.0, "trigger firing error too large: {mean_err:.2}°");
    }

    #[test]
    fn safe_hop_prevents_high_freq_phase_aliasing() {
        assert_eq!(safe_hop_for_band(160.0, 40.0, 640), 1);
        assert_eq!(safe_hop_for_band(2048.0, 12.5, 8192), 8);
        assert_eq!(safe_hop_for_band(256.0, 10.0, 1024), 1);
        assert_eq!(safe_hop_for_band(512.0, 45.0, 2048), 1);
    }
}
