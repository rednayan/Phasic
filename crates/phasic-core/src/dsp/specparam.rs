//! Spectral parameterization (`specparam` / FOOOF — Donoghue, Haller, Peterson,
//! Varma, Sebastian, Gao, Noto, Lara, Wallis, Knight, Shestyuk & Voytek,
//! *Nature Neuroscience* 2020; Apache-2.0).
//!
//! Decomposes a neural power spectral density `P(f)` (in `log₁₀` power space)
//! into an **aperiodic (`1/f`-like) background** `L(f)` and a sum of **periodic
//! Gaussian oscillatory peaks** `G(f)`:
//!
//! ```text
//!   log₁₀ P(f) = L(f) + Σₚ aₚ · exp(−(f − μₚ)² / (2 σₚ²))
//!
//!   Fixed mode:  L(f) = b − χ · log₁₀(f)
//!   Knee mode:   L(f) = b − log₁₀(k + f^χ)
//! ```
//!
//! ## Fitting stages (matching `fooof-tools/fooof`)
//! 1. **Initial & robust aperiodic fit:** preliminary fit on `[f_min, f_max]`,
//!    flatten, select the low-percentile peak-free floor, refit `L_init(f)`.
//! 2. **Iterative candidate peak extraction:** greedily locate maxima above
//!    `peak_threshold · σ` and `min_peak_height`, estimate half-max Gaussian
//!    width, subtract candidate, repeat up to `max_n_peaks`.
//! 3. **Joint bounded multi-Gaussian fit:** damped Levenberg–Marquardt with
//!    exact analytical Jacobian over all candidate `(μₚ, aₚ, σₚ)` jointly,
//!    followed by edge-peak and overlap pruning.
//! 4. **Peak-removed final aperiodic refit:** subtract fitted Gaussians from
//!    `log₁₀ P(f)` and refit `L_final(f)` on the peak-free spectrum.
//! 5. **Goodness of fit:** Pearson `R²` and MAE in `log₁₀` power units, plus
//!    peak bandwidth `BW = 2 σ` and peak power above `L_final(μₚ)`.

use super::spectrum::Psd;

/// Shape of the aperiodic (`1/f`) background model.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum AperiodicMode {
    /// Pure power law: `L(f) = offset − exponent · log₁₀(f)`.
    #[default]
    Fixed,
    /// Power law with low-frequency bend: `L(f) = offset − log₁₀(knee + f^exponent)`.
    Knee,
}

impl AperiodicMode {
    pub fn label(self) -> &'static str {
        match self {
            AperiodicMode::Fixed => "Fixed (1/f)",
            AperiodicMode::Knee  => "Knee",
        }
    }
}

/// Configuration for [`fit`], mirroring `specparam` / FOOOF defaults.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpecParamConfig {
    /// Frequency range `(f_min, f_max)` in Hz (`f_min > 0`).
    pub freq_range:        (f64, f64),
    /// Allowed peak bandwidth `BW = 2σ` bounds `(min_hz, max_hz)`.
    pub peak_width_limits: (f64, f64),
    /// Maximum number of periodic peaks to extract.
    pub max_n_peaks:       usize,
    /// Minimum peak height above the aperiodic background (`log₁₀` power units;
    /// `0.1` = 1 dB, `0.05` = 0.5 dB).
    pub min_peak_height:   f64,
    /// Relative candidate threshold in standard deviations of the flattened
    /// residual spectrum (standard `specparam` default = `2.0`).
    pub peak_threshold:    f64,
    /// Fixed power-law vs knee aperiodic background.
    pub aperiodic_mode:    AperiodicMode,
}

impl Default for SpecParamConfig {
    fn default() -> Self {
        Self {
            freq_range:        (1.0, 45.0),
            peak_width_limits: (0.5, 12.0),
            max_n_peaks:       6,
            min_peak_height:   0.05,
            peak_threshold:    2.0,
            aperiodic_mode:    AperiodicMode::Fixed,
        }
    }
}

/// Fitted aperiodic (`1/f`) parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AperiodicParams {
    /// Broadband vertical offset `b` (`log₁₀` power at 1 Hz in Fixed mode).
    pub offset:   f64,
    /// Optional knee parameter `k ≥ 0` (present in [`AperiodicMode::Knee`]).
    pub knee:     Option<f64>,
    /// Aperiodic exponent `χ` (the `1/f^χ` slope; typically `0.5..3.0` in EEG).
    pub exponent: f64,
}

impl AperiodicParams {
    /// Evaluate `L(f)` in `log₁₀` power units at frequency `f > 0`.
    pub fn eval_log10(&self, f: f64) -> f64 {
        let f = f.max(1e-12);
        match self.knee {
            Some(k) => self.offset - (k.max(0.0) + f.powf(self.exponent)).max(1e-30).log10(),
            None    => self.offset - self.exponent * f.log10(),
        }
    }

    /// Knee frequency `f_knee = k^(1/χ)` in Hz (only defined in Knee mode when `k > 0, χ > 0`).
    pub fn knee_freq_hz(&self) -> Option<f64> {
        let k = self.knee?;
        if k > 0.0 && self.exponent > 1e-6 {
            Some(k.powf(1.0 / self.exponent))
        } else {
            None
        }
    }
}

/// One fitted periodic (oscillatory) peak.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PeakParams {
    /// Center frequency `CF` (Hz).
    pub cf_hz:    f64,
    /// Peak power `PW` above the aperiodic fit in `log₁₀` power units
    /// (multiply by 10 for dB above `1/f`).
    pub pw_log10: f64,
    /// Peak bandwidth `BW = 2σ` (Hz), matching `specparam` convention.
    pub bw_hz:    f64,
}

impl PeakParams {
    /// Peak height above the aperiodic background in dB (`10 · pw_log10`).
    pub fn pw_db(&self) -> f64 {
        10.0 * self.pw_log10
    }
}

/// Complete parameterization result for one PSD.
#[derive(Clone, Debug)]
pub struct SpecParamResult {
    pub aperiodic:           AperiodicParams,
    /// Detected oscillatory peaks sorted by ascending center frequency.
    pub peaks:               Vec<PeakParams>,
    /// Frequency bins (Hz) over which the model was fit (`f_min..=f_max`).
    pub freqs:               Vec<f64>,
    /// Fitted aperiodic background `L(f)` in `log₁₀` power units.
    pub aperiodic_fit_log10: Vec<f64>,
    /// Full model `L(f) + G(f)` in `log₁₀` power units.
    pub modeled_log10:       Vec<f64>,
    /// Squared Pearson correlation `R² ∈ [0, 1]` between `log₁₀ P(f)` and model.
    pub r_squared:           f64,
    /// Mean absolute error (`log₁₀` power units) between `log₁₀ P(f)` and model.
    pub mae:                 f64,
}

impl SpecParamResult {
    /// Evaluate the aperiodic curve in linear power units (`10^L(f)`).
    pub fn aperiodic_linear(&self) -> Vec<f64> {
        self.aperiodic_fit_log10.iter().map(|&y| 10f64.powf(y)).collect()
    }

    /// Evaluate the full model curve in linear power units (`10^(L(f)+G(f))`).
    pub fn modeled_linear(&self) -> Vec<f64> {
        self.modeled_log10.iter().map(|&y| 10f64.powf(y)).collect()
    }
}

/// Fit the `specparam` / FOOOF model to a one-sided power spectral density `psd`.
///
/// Returns `None` when fewer than 6 valid positive frequency bins fall inside
/// `cfg.freq_range`, or when inputs are non-finite.
pub fn fit(psd: &Psd, cfg: &SpecParamConfig) -> Option<SpecParamResult> {
    let (f_lo, f_hi) = (cfg.freq_range.0.max(1e-6), cfg.freq_range.1);
    if !f_lo.is_finite() || !f_hi.is_finite() || f_hi <= f_lo {
        return None;
    }

    let mut freqs = Vec::new();
    let mut y = Vec::new();
    for (&f, &p) in psd.freqs.iter().zip(&psd.psd) {
        if f >= f_lo && f <= f_hi && f.is_finite() && p.is_finite() && p > 0.0 {
            freqs.push(f);
            y.push(p.max(1e-30).log10());
        }
    }
    if freqs.len() < 6 {
        return None;
    }

    let bw_min = cfg.peak_width_limits.0.max(0.1);
    let bw_max = cfg.peak_width_limits.1.max(bw_min + 0.1);
    let sig_min = bw_min * 0.5;
    let sig_max = bw_max * 0.5;

    // ── Stage 1: Initial & robust aperiodic fit ───────────────────────────────
    let ap_init = robust_ap_fit(&freqs, &y, cfg.aperiodic_mode);
    let flat_spec: Vec<f64> = freqs.iter().zip(&y)
        .map(|(&f, &yi)| yi - ap_init.eval_log10(f))
        .collect();

    // ── Stage 2: Iterative greedy candidate peak extraction ───────────────────
    let mut flat_iter = flat_spec.clone();
    let mut guesses: Vec<[f64; 3]> = Vec::new(); // [cf, amp, sigma]
    let f_span = freqs[freqs.len() - 1] - freqs[0];
    let df = (f_span / (freqs.len() - 1) as f64).max(1e-6);

    for _ in 0..cfg.max_n_peaks {
        let (max_idx, max_val) = match flat_iter.iter().enumerate()
            .filter(|(_, v)| v.is_finite())
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        {
            Some((i, &v)) => (i, v),
            None => break,
        };

        let std_flat = std_dev(&flat_iter);
        if max_val <= cfg.peak_threshold * std_flat || max_val < cfg.min_peak_height {
            break;
        }

        let cf = freqs[max_idx];
        let half_h = 0.5 * max_val;

        // Walk left & right to find half-maximum crossings; use the shorter side
        // (matching `specparam` so an adjacent peak doesn't inflate width).
        let left_hw = (0..max_idx).rev()
            .find(|&i| flat_iter[i] <= half_h)
            .map(|i| cf - freqs[i]);
        let right_hw = (max_idx + 1..freqs.len())
            .find(|&i| flat_iter[i] <= half_h)
            .map(|i| freqs[i] - cf);
        let half_bw = match (left_hw, right_hw) {
            (Some(l), Some(r)) => l.min(r),
            (Some(l), None)    => l,
            (None, Some(r))    => r,
            (None, None)       => (2.0 * df).max(sig_min),
        };
        // FWHM / 2 = sqrt(2 ln 2) * sigma ≈ 1.1774 * sigma.
        let sigma = (half_bw / (2.0 * 2.0f64.ln()).sqrt()).clamp(sig_min, sig_max);

        // Subtract candidate Gaussian from residual before searching for next peak.
        for (slot, &f) in flat_iter.iter_mut().zip(&freqs) {
            *slot -= gaussian(f, cf, max_val, sigma);
        }
        guesses.push([cf, max_val, sigma]);
    }

    // ── Stage 3: Joint bounded multi-Gaussian fit via Levenberg–Marquardt ─────
    let mut gaussians: Vec<[f64; 3]> = if !guesses.is_empty() {
        fit_multi_gaussian(&freqs, &flat_spec, &guesses, sig_min, sig_max)
    } else {
        Vec::new()
    };

    // Prune boundary-hugging peaks (within 1.0 · σ of fit edges), tiny peaks,
    // and heavily overlapping duplicate peaks.
    let f_edge_lo = freqs[0];
    let f_edge_hi = freqs[freqs.len() - 1];
    const BW_STD_EDGE: f64 = 1.0;
    gaussians.retain(|&[cf, amp, sig]| {
        amp >= cfg.min_peak_height
            && (cf - f_edge_lo) >= BW_STD_EDGE * sig
            && (f_edge_hi - cf) >= BW_STD_EDGE * sig
    });
    gaussians = drop_overlapping_peaks(gaussians);

    // ── Stage 4: Final aperiodic refit on peak-removed spectrum + joint polish ─
    let peak_fit: Vec<f64> = freqs.iter()
        .map(|&f| eval_gaussians(f, &gaussians))
        .collect();
    let spec_peak_rm: Vec<f64> = y.iter().zip(&peak_fit)
        .map(|(&yi, &gi)| yi - gi)
        .collect();
    let mut aperiodic = simple_ap_fit(&freqs, &spec_peak_rm, cfg.aperiodic_mode, Some(ap_init));

    // Jointly polish (aperiodic + all Gaussians) from Stage 4's clean starting
    // point so any residual coupling between aperiodic knee/slope and peak widths
    // converges to the exact minimum.
    if !gaussians.is_empty() {
        (aperiodic, gaussians) = polish_joint(
            &freqs, &y, aperiodic, &gaussians, cfg.aperiodic_mode, sig_min, sig_max,
        );
        gaussians.retain(|&[cf, amp, sig]| {
            amp >= cfg.min_peak_height
                && (cf - f_edge_lo) >= BW_STD_EDGE * sig
                && (f_edge_hi - cf) >= BW_STD_EDGE * sig
        });
        gaussians = drop_overlapping_peaks(gaussians);
    }

    // ── Stage 5: Assemble final curves, peak table & goodness of fit ──────────
    let aperiodic_fit_log10: Vec<f64> = freqs.iter()
        .map(|&f| aperiodic.eval_log10(f))
        .collect();
    let modeled_log10: Vec<f64> = freqs.iter().zip(&aperiodic_fit_log10)
        .map(|(&f, &ap)| ap + eval_gaussians(f, &gaussians))
        .collect();

    let mut peaks: Vec<PeakParams> = gaussians.iter().map(|&[cf, _amp, sig]| {
        // True peak height above aperiodic fit at cf (accounts for overlapping tails).
        let pw_log10 = eval_gaussians(cf, &gaussians);
        PeakParams { cf_hz: cf, pw_log10, bw_hz: 2.0 * sig }
    }).collect();
    peaks.sort_by(|a, b| a.cf_hz.partial_cmp(&b.cf_hz).unwrap_or(std::cmp::Ordering::Equal));

    let r_squared = pearson_r_squared(&y, &modeled_log10);
    let mae = y.iter().zip(&modeled_log10)
        .map(|(&a, &b)| (a - b).abs())
        .sum::<f64>() / y.len() as f64;

    Some(SpecParamResult {
        aperiodic,
        peaks,
        freqs,
        aperiodic_fit_log10,
        modeled_log10,
        r_squared,
        mae,
    })
}

/// Average multiple channels' PSDs bin-for-bin (for fitting a whole-cap mean
/// spectrum in the UI).  Requires matching frequency grids; skips empty PSDs.
pub fn mean_psd(psds: &[&Psd]) -> Option<Psd> {
    let first = psds.iter().find(|p| !p.freqs.is_empty())?;
    let n = first.freqs.len();
    let mut sum = vec![0.0f64; n];
    let mut count = 0usize;
    for p in psds {
        if p.freqs.len() == n && p.psd.len() == n {
            for (acc, &v) in sum.iter_mut().zip(&p.psd) {
                if v.is_finite() { *acc += v; }
            }
            count += 1;
        }
    }
    if count == 0 { return None; }
    let inv = 1.0 / count as f64;
    for v in &mut sum { *v *= inv; }
    Some(Psd { freqs: first.freqs.clone(), psd: sum })
}

// ── Aperiodic fitting (Fixed OLS + Knee bounded LM + Robust floor pass) ──────

fn robust_ap_fit(freqs: &[f64], y: &[f64], mode: AperiodicMode) -> AperiodicParams {
    let init = simple_ap_fit(freqs, y, mode, None);
    let mut flat: Vec<f64> = freqs.iter().zip(y)
        .map(|(&f, &yi)| yi - init.eval_log10(f))
        .collect();
    let min_flat = flat.iter().copied().fold(f64::INFINITY, f64::min);
    for v in &mut flat { *v -= min_flat; }

    // Keep the low-residual floor (excluding positive oscillatory peaks).
    // Standard specparam uses the 2.5th percentile; ensure enough points survive
    // to fit the 2 or 3 aperiodic parameters stably.
    let mut sorted = flat.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let min_pts = match mode { AperiodicMode::Fixed => 4, AperiodicMode::Knee => 6 }.min(freqs.len());
    let pct_idx = ((freqs.len() as f64 * 0.025).ceil() as usize)
        .max(min_pts)
        .min(freqs.len() - 1);
    let thresh = sorted[pct_idx];

    let mut f_sub = Vec::new();
    let mut y_sub = Vec::new();
    for i in 0..freqs.len() {
        if flat[i] <= thresh {
            f_sub.push(freqs[i]);
            y_sub.push(y[i]);
        }
    }
    if f_sub.len() < min_pts {
        return init;
    }
    simple_ap_fit(&f_sub, &y_sub, mode, Some(init))
}

fn simple_ap_fit(
    freqs: &[f64],
    y:     &[f64],
    mode:  AperiodicMode,
    guess: Option<AperiodicParams>,
) -> AperiodicParams {
    // Exact closed-form OLS for Fixed mode: y = offset - exponent * log10(f).
    let fixed = fit_fixed_ols(freqs, y);
    if mode == AperiodicMode::Fixed {
        return fixed;
    }

    // Knee mode: y = offset - log10(knee + f^exponent), bounds:
    // offset ∈ (-∞, ∞), knee ∈ [0, ∞), exponent ∈ [0, 10].
    let init = guess.unwrap_or(AperiodicParams {
        offset:   fixed.offset,
        knee:     Some(0.0),
        exponent: fixed.exponent.clamp(0.1, 6.0),
    });
    let mut theta = vec![init.offset, init.knee.unwrap_or(0.0).max(0.0), init.exponent.clamp(0.05, 8.0)];
    let lo = vec![-1e6, 0.0, 0.0];
    let hi = vec![1e6, 1e9, 10.0];

    let ln10 = 10.0f64.ln();
    lm_optimize(
        &mut theta, &lo, &hi, freqs.len(), 60,
        |p, resid, jac| {
            let (b, k, chi) = (p[0], p[1], p[2]);
            for (i, (&f, &yi)) in freqs.iter().zip(y).enumerate() {
                let f_chi = f.powf(chi);
                let denom = (k + f_chi).max(1e-30);
                let pred = b - denom.log10();
                resid[i] = yi - pred;
                // Jacobian of pred w.r.t. [b, k, chi]
                jac[i * 3]     = 1.0;
                jac[i * 3 + 1] = -1.0 / (denom * ln10);
                jac[i * 3 + 2] = -(f_chi * f.ln()) / (denom * ln10);
            }
        },
    );

    AperiodicParams {
        offset:   theta[0],
        knee:     Some(theta[1].max(0.0)),
        exponent: theta[2],
    }
}

/// Closed-form linear least squares for `y = offset − exponent · log₁₀(f)`.
fn fit_fixed_ols(freqs: &[f64], y: &[f64]) -> AperiodicParams {
    let n = freqs.len() as f64;
    let mut sx = 0.0;
    let mut sy = 0.0;
    let mut sxx = 0.0;
    let mut sxy = 0.0;
    for (&f, &yi) in freqs.iter().zip(y) {
        let lx = f.log10();
        sx += lx;
        sy += yi;
        sxx += lx * lx;
        sxy += lx * yi;
    }
    let denom = n * sxx - sx * sx;
    if denom.abs() < 1e-18 {
        return AperiodicParams { offset: sy / n.max(1.0), knee: None, exponent: 0.0 };
    }
    let slope = (n * sxy - sx * sy) / denom;
    let intercept = (sy - slope * sx) / n;
    AperiodicParams {
        offset:   intercept,
        knee:     None,
        exponent: -slope,
    }
}

// ── Multi-Gaussian model & bounded Levenberg–Marquardt ───────────────────────

#[inline]
fn gaussian(f: f64, cf: f64, amp: f64, sigma: f64) -> f64 {
    let d = (f - cf) / sigma.max(1e-6);
    amp * (-0.5 * d * d).exp()
}

#[inline]
fn eval_gaussians(f: f64, gaussians: &[[f64; 3]]) -> f64 {
    gaussians.iter().map(|&[cf, amp, sig]| gaussian(f, cf, amp, sig)).sum()
}

fn fit_multi_gaussian(
    freqs:   &[f64],
    target:  &[f64],
    guesses: &[[f64; 3]],
    sig_min: f64,
    sig_max: f64,
) -> Vec<[f64; 3]> {
    let p_count = guesses.len();
    let n_params = 3 * p_count;
    let f_min = freqs[0];
    let f_max = freqs[freqs.len() - 1];
    // Anchor each peak center within ±max(1.5 Hz, 2·σ₀) of its initial guess
    // (mirrors specparam's `_cf_bound = 1.5`).
    const CF_BOUND_HZ: f64 = 1.5;

    let mut theta = Vec::with_capacity(n_params);
    let mut lo = Vec::with_capacity(n_params);
    let mut hi = Vec::with_capacity(n_params);
    for &[cf, amp, sig] in guesses {
        let cf_c = cf.clamp(f_min, f_max);
        let sig_c = sig.clamp(sig_min, sig_max);
        let amp_c = amp.max(0.0);
        theta.extend_from_slice(&[cf_c, amp_c, sig_c]);
        lo.extend_from_slice(&[(cf_c - CF_BOUND_HZ).max(f_min), 0.0, sig_min]);
        hi.extend_from_slice(&[(cf_c + CF_BOUND_HZ).min(f_max), 1e3, sig_max]);
    }

    lm_optimize(
        &mut theta, &lo, &hi, freqs.len(), 80,
        |params, resid, jac| {
            for (i, (&f, &yi)) in freqs.iter().zip(target).enumerate() {
                let mut pred = 0.0;
                for p in 0..p_count {
                    let cf  = params[3 * p];
                    let amp = params[3 * p + 1];
                    let sig = params[3 * p + 2].max(1e-6);
                    let diff = f - cf;
                    let inv_s2 = 1.0 / (sig * sig);
                    let e = (-0.5 * diff * diff * inv_s2).exp();
                    let g = amp * e;
                    pred += g;
                    let base = i * n_params + 3 * p;
                    jac[base]     = g * diff * inv_s2;                 // ∂g/∂cf
                    jac[base + 1] = e;                                 // ∂g/∂amp
                    jac[base + 2] = g * diff * diff * inv_s2 / sig;    // ∂g/∂sigma
                }
                resid[i] = yi - pred;
            }
        },
    );

    (0..p_count)
        .map(|p| [theta[3 * p], theta[3 * p + 1], theta[3 * p + 2]])
        .collect()
}

/// Joint Levenberg–Marquardt polish over both the aperiodic parameters (`Fixed`
/// or `Knee`) and all periodic Gaussians simultaneously.
fn polish_joint(
    freqs:     &[f64],
    y:         &[f64],
    ap_init:   AperiodicParams,
    gaussians: &[[f64; 3]],
    mode:      AperiodicMode,
    sig_min:   f64,
    sig_max:   f64,
) -> (AperiodicParams, Vec<[f64; 3]>) {
    let p_count = gaussians.len();
    let n_ap = match mode { AperiodicMode::Fixed => 2, AperiodicMode::Knee => 3 };
    let n_params = n_ap + 3 * p_count;
    let f_min = freqs[0];
    let f_max = freqs[freqs.len() - 1];
    const CF_BOUND_HZ: f64 = 1.5;
    let ln10 = 10.0f64.ln();

    let mut theta = Vec::with_capacity(n_params);
    let mut lo = Vec::with_capacity(n_params);
    let mut hi = Vec::with_capacity(n_params);

    match mode {
        AperiodicMode::Fixed => {
            theta.extend_from_slice(&[ap_init.offset, ap_init.exponent.clamp(-2.0, 10.0)]);
            lo.extend_from_slice(&[-1e6, -2.0]);
            hi.extend_from_slice(&[1e6, 10.0]);
        }
        AperiodicMode::Knee => {
            theta.extend_from_slice(&[
                ap_init.offset,
                ap_init.knee.unwrap_or(0.0).max(0.0),
                ap_init.exponent.clamp(0.05, 10.0),
            ]);
            lo.extend_from_slice(&[-1e6, 0.0, 0.0]);
            hi.extend_from_slice(&[1e6, 1e9, 10.0]);
        }
    }

    for &[cf, amp, sig] in gaussians {
        let cf_c = cf.clamp(f_min, f_max);
        let sig_c = sig.clamp(sig_min, sig_max);
        let amp_c = amp.max(0.0);
        theta.extend_from_slice(&[cf_c, amp_c, sig_c]);
        lo.extend_from_slice(&[(cf_c - CF_BOUND_HZ).max(f_min), 0.0, sig_min]);
        hi.extend_from_slice(&[(cf_c + CF_BOUND_HZ).min(f_max), 1e3, sig_max]);
    }

    lm_optimize(
        &mut theta, &lo, &hi, freqs.len(), 60,
        |params, resid, jac| {
            for (i, (&f, &yi)) in freqs.iter().zip(y).enumerate() {
                let row_base = i * n_params;
                let ap_val = match mode {
                    AperiodicMode::Fixed => {
                        let (b, chi) = (params[0], params[1]);
                        let lf = f.log10();
                        jac[row_base]     = 1.0;
                        jac[row_base + 1] = -lf;
                        b - chi * lf
                    }
                    AperiodicMode::Knee => {
                        let (b, k, chi) = (params[0], params[1], params[2]);
                        let f_chi = f.powf(chi);
                        let denom = (k + f_chi).max(1e-30);
                        jac[row_base]     = 1.0;
                        jac[row_base + 1] = -1.0 / (denom * ln10);
                        jac[row_base + 2] = -(f_chi * f.ln()) / (denom * ln10);
                        b - denom.log10()
                    }
                };
                let mut pred = ap_val;
                for p in 0..p_count {
                    let base = n_ap + 3 * p;
                    let cf  = params[base];
                    let amp = params[base + 1];
                    let sig = params[base + 2].max(1e-6);
                    let diff = f - cf;
                    let inv_s2 = 1.0 / (sig * sig);
                    let e = (-0.5 * diff * diff * inv_s2).exp();
                    let g = amp * e;
                    pred += g;
                    jac[row_base + base]     = g * diff * inv_s2;
                    jac[row_base + base + 1] = e;
                    jac[row_base + base + 2] = g * diff * diff * inv_s2 / sig;
                }
                resid[i] = yi - pred;
            }
        },
    );

    let ap_out = match mode {
        AperiodicMode::Fixed => AperiodicParams { offset: theta[0], knee: None, exponent: theta[1] },
        AperiodicMode::Knee  => AperiodicParams {
            offset: theta[0], knee: Some(theta[1].max(0.0)), exponent: theta[2],
        },
    };
    let g_out: Vec<[f64; 3]> = (0..p_count)
        .map(|p| {
            let base = n_ap + 3 * p;
            [theta[base], theta[base + 1], theta[base + 2]]
        })
        .collect();
    (ap_out, g_out)
}

/// Remove overlapping duplicate peaks (within `0.75 · (σ_a + σ_b)`), keeping the
/// taller peak (matching `specparam._drop_peak_overlap`).
fn drop_overlapping_peaks(mut peaks: Vec<[f64; 3]>) -> Vec<[f64; 3]> {
    // Sort tallest first so greedy retention always keeps the dominant peak.
    peaks.sort_by(|a, b| b[1].partial_cmp(&a[1]).unwrap_or(std::cmp::Ordering::Equal));
    let mut kept: Vec<[f64; 3]> = Vec::with_capacity(peaks.len());
    for cand in peaks {
        let overlaps = kept.iter().any(|k| {
            (cand[0] - k[0]).abs() < 0.75 * (cand[2] + k[2])
        });
        if !overlaps {
            kept.push(cand);
        }
    }
    kept
}

/// Damped box-constrained Levenberg–Marquardt optimizer for small nonlinear
/// least-squares problems (`n_params <= ~24`).  Minimizes `Σ resid[i]²` where
/// `resid[i] = target[i] − model(theta)[i]` and `jac` is the row-major Jacobian
/// of `model(theta)` (`n_data × n_params`).
fn lm_optimize<F>(
    theta:    &mut [f64],
    lo:       &[f64],
    hi:       &[f64],
    n_data:   usize,
    max_iter: usize,
    eval:     F,
) where
    F: Fn(&[f64], &mut [f64], &mut [f64]),
{
    let m = theta.len();
    if m == 0 || n_data == 0 { return; }

    let mut resid = vec![0.0; n_data];
    let mut jac   = vec![0.0; n_data * m];
    eval(theta, &mut resid, &mut jac);
    let mut sse: f64 = resid.iter().map(|r| r * r).sum();

    let mut lambda = 1e-2;
    let mut jtj = vec![0.0; m * m];
    let mut jtr = vec![0.0; m];
    let mut cand = vec![0.0; m];
    let mut cand_resid = vec![0.0; n_data];
    let mut cand_jac   = vec![0.0; n_data * m];

    for _ in 0..max_iter {
        // Normal equations: (JᵀJ + λ·diag(JᵀJ + 1e-8)) Δθ = Jᵀr
        jtj.fill(0.0);
        jtr.fill(0.0);
        for i in 0..n_data {
            let row = &jac[i * m..(i + 1) * m];
            let ri = resid[i];
            for a in 0..m {
                let ja = row[a];
                jtr[a] += ja * ri;
                for b in a..m {
                    jtj[a * m + b] += ja * row[b];
                }
            }
        }
        for a in 0..m {
            for b in 0..a {
                jtj[a * m + b] = jtj[b * m + a];
            }
        }

        let mut accepted = false;
        for _ in 0..10 {
            let mut mat = jtj.clone();
            for a in 0..m {
                let d = mat[a * m + a].max(1e-8);
                mat[a * m + a] += lambda * d;
            }
            let Some(step) = solve_dense(mat, &jtr, m) else {
                lambda *= 10.0;
                continue;
            };
            let mut step_norm2 = 0.0;
            for a in 0..m {
                let next = (theta[a] + step[a]).clamp(lo[a], hi[a]);
                let actual = next - theta[a];
                step_norm2 += actual * actual;
                cand[a] = next;
            }
            if step_norm2 < 1e-18 {
                return;
            }
            eval(&cand, &mut cand_resid, &mut cand_jac);
            let cand_sse: f64 = cand_resid.iter().map(|r| r * r).sum();
            if cand_sse.is_finite() && cand_sse < sse {
                let rel = (sse - cand_sse) / sse.max(1e-30);
                theta.copy_from_slice(&cand);
                resid.copy_from_slice(&cand_resid);
                jac.copy_from_slice(&cand_jac);
                sse = cand_sse;
                lambda = (lambda / 3.0).max(1e-9);
                accepted = true;
                if rel < 1e-9 { return; }
                break;
            } else {
                lambda = (lambda * 5.0).min(1e9);
            }
        }
        if !accepted {
            break;
        }
    }
}

/// Dense Gaussian elimination with partial pivoting for small `m×m` normal
/// equations (`m <= 24`).
fn solve_dense(mut a: Vec<f64>, b: &[f64], m: usize) -> Option<Vec<f64>> {
    let mut rhs = b.to_vec();
    for col in 0..m {
        let mut piv_row = col;
        let mut best = a[col * m + col].abs();
        for r in (col + 1)..m {
            let v = a[r * m + col].abs();
            if v > best { best = v; piv_row = r; }
        }
        if best < 1e-18 { return None; }
        if piv_row != col {
            for c in col..m { a.swap(col * m + c, piv_row * m + c); }
            rhs.swap(col, piv_row);
        }
        let diag = a[col * m + col];
        for r in (col + 1)..m {
            let f = a[r * m + col] / diag;
            rhs[r] -= f * rhs[col];
            for c in (col + 1)..m {
                a[r * m + c] -= f * a[col * m + c];
            }
        }
    }
    let mut x = vec![0.0; m];
    for r in (0..m).rev() {
        let mut s = rhs[r];
        for c in (r + 1)..m { s -= a[r * m + c] * x[c]; }
        x[r] = s / a[r * m + r];
    }
    Some(x)
}

fn std_dev(xs: &[f64]) -> f64 {
    if xs.len() < 2 { return 0.0; }
    let mean = xs.iter().sum::<f64>() / xs.len() as f64;
    let var = xs.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / xs.len() as f64;
    var.sqrt()
}

fn pearson_r_squared(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    if n < 2 { return 0.0; }
    let ma = a[..n].iter().sum::<f64>() / n as f64;
    let mb = b[..n].iter().sum::<f64>() / n as f64;
    let mut num = 0.0;
    let mut da = 0.0;
    let mut db = 0.0;
    for i in 0..n {
        let xa = a[i] - ma;
        let xb = b[i] - mb;
        num += xa * xb;
        da += xa * xa;
        db += xb * xb;
    }
    let den = da * db;
    if den <= 1e-30 { return 0.0; }
    (num * num / den).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a synthetic neural PSD from known ground-truth aperiodic + Gaussian
    /// periodic parameters: `P(f) = 10^(L(f) + Σ Gₚ(f))`.
    fn synth_psd(
        ap: AperiodicParams,
        peaks: &[(f64, f64, f64)], // (cf, pw_log10, bw_hz)
        f_max: f64,
        df: f64,
    ) -> Psd {
        let n = (f_max / df).round() as usize + 1;
        let freqs: Vec<f64> = (0..n).map(|k| k as f64 * df).collect();
        let psd: Vec<f64> = freqs.iter().map(|&f| {
            if f <= 0.0 { return 1e-6; }
            let mut log_p = ap.eval_log10(f);
            for &(cf, pw, bw) in peaks {
                log_p += gaussian(f, cf, pw, bw * 0.5);
            }
            10f64.powf(log_p)
        }).collect();
        Psd { freqs, psd }
    }

    /// Pure 1/f spectrum (no oscillations) recovers exact offset and exponent with
    /// zero spurious peaks and R² ≈ 1.
    #[test]
    fn recovers_pure_aperiodic_fixed_model() {
        let truth = AperiodicParams { offset: 1.8, knee: None, exponent: 1.45 };
        let psd = synth_psd(truth, &[], 50.0, 0.25);
        let res = fit(&psd, &SpecParamConfig::default()).expect("fit succeeds");

        assert!((res.aperiodic.offset - truth.offset).abs() < 1e-6, "offset {}", res.aperiodic.offset);
        assert!((res.aperiodic.exponent - truth.exponent).abs() < 1e-6, "exp {}", res.aperiodic.exponent);
        assert!(res.peaks.is_empty(), "expected 0 peaks, got {:?}", res.peaks);
        assert!(res.r_squared > 0.999999);
        assert!(res.mae < 1e-6);
    }

    /// Canonical EEG spectrum: 1/f background (offset 2.0, χ = 1.5) + strong alpha
    /// peak (10.2 Hz, +0.8 log10 = +8 dB, BW 2.4 Hz) + beta peak (21.5 Hz, +0.35
    /// log10 = +3.5 dB, BW 4.0 Hz).  Recovers all parameters tightly!
    #[test]
    fn recovers_alpha_and_beta_peaks_on_one_over_f() {
        let truth = AperiodicParams { offset: 2.0, knee: None, exponent: 1.5 };
        let true_peaks = [(10.2, 0.80, 2.4), (21.5, 0.35, 4.0)];
        let psd = synth_psd(truth, &true_peaks, 50.0, 0.25);
        let res = fit(&psd, &SpecParamConfig::default()).expect("fit succeeds");

        assert!((res.aperiodic.offset - truth.offset).abs() < 0.02, "offset {}", res.aperiodic.offset);
        assert!((res.aperiodic.exponent - truth.exponent).abs() < 0.02, "exp {}", res.aperiodic.exponent);
        assert_eq!(res.peaks.len(), 2, "peaks: {:?}", res.peaks);

        // Alpha peak
        assert!((res.peaks[0].cf_hz - 10.2).abs() < 0.1, "alpha cf {}", res.peaks[0].cf_hz);
        assert!((res.peaks[0].pw_log10 - 0.80).abs() < 0.03, "alpha pw {}", res.peaks[0].pw_log10);
        assert!((res.peaks[0].bw_hz - 2.4).abs() < 0.2, "alpha bw {}", res.peaks[0].bw_hz);

        // Beta peak
        assert!((res.peaks[1].cf_hz - 21.5).abs() < 0.15, "beta cf {}", res.peaks[1].cf_hz);
        assert!((res.peaks[1].pw_log10 - 0.35).abs() < 0.03, "beta pw {}", res.peaks[1].pw_log10);
        assert!((res.peaks[1].bw_hz - 4.0).abs() < 0.3, "beta bw {}", res.peaks[1].bw_hz);

        assert!(res.r_squared > 0.999, "R² = {}", res.r_squared);
    }

    /// Knee mode recovers low-frequency bend (`knee = 15.0`, `χ = 2.0`) plus an
    /// alpha oscillation with high R².
    #[test]
    fn recovers_knee_aperiodic_model_with_peak() {
        let truth = AperiodicParams { offset: 2.5, knee: Some(15.0), exponent: 2.0 };
        let psd = synth_psd(truth, &[(10.0, 0.6, 2.0)], 60.0, 0.25);
        let cfg = SpecParamConfig {
            freq_range: (1.0, 55.0),
            aperiodic_mode: AperiodicMode::Knee,
            ..SpecParamConfig::default()
        };
        let res = fit(&psd, &cfg).expect("knee fit succeeds");

        assert!((res.aperiodic.offset - 2.5).abs() < 0.05, "offset {}", res.aperiodic.offset);
        assert!((res.aperiodic.exponent - 2.0).abs() < 0.05, "exp {}", res.aperiodic.exponent);
        let k = res.aperiodic.knee.expect("knee present");
        assert!((k - 15.0).abs() / 15.0 < 0.10, "knee {k}");
        assert_eq!(res.peaks.len(), 1);
        assert!((res.peaks[0].cf_hz - 10.0).abs() < 0.15);
        assert!(res.r_squared > 0.999);
    }

    /// End-to-end on a real simulated EEG time series (pink-ish 1/f noise + 10 Hz
    /// alpha tone passed through Multitaper PSD): detects the 10 Hz peak cleanly
    /// and yields a positive 1/f exponent.
    #[test]
    fn end_to_end_on_multitaper_psd_of_alpha_plus_pink_signal() {
        use std::f64::consts::PI;
        let fs = 256.0;
        let n = 8192;
        // Deterministic 1/f^1.6 broadband background spanning the full Nyquist band
        // (0.3..120 Hz) + realistic narrowband alpha rhythm centered at 10.0 Hz
        // (Gaussian-weighted cluster of frequencies, like real occipital alpha).
        let sig: Vec<f64> = (0..n).map(|i| {
            let t = i as f64 / fs;
            let mut s = 0.0;
            for k in 1..170 {
                let f = k as f64 * 0.71 + 0.3;
                let phase = (k * k) as f64 * 1.13;
                let alpha_boost = 12.0 * (-0.5 * ((f - 10.0) / 0.9).powi(2)).exp();
                let amp = (2.5 / f.powf(0.8)) + alpha_boost;
                s += amp * (2.0 * PI * f * t + phase).cos();
            }
            s
        }).collect();

        let psd = crate::dsp::multitaper_segmented(
            &sig, fs, 1024, 512, crate::dsp::DEFAULT_NW, crate::dsp::MultitaperWeighting::Adaptive,
        );
        let res = fit(&psd, &SpecParamConfig::default()).expect("fit succeeds");
        assert!(res.aperiodic.exponent > 0.5 && res.aperiodic.exponent < 3.0,
            "exponent = {}", res.aperiodic.exponent);
        assert!(res.peaks.iter().any(|p| (p.cf_hz - 10.0).abs() < 0.5 && p.pw_db() > 3.0),
            "expected 10 Hz alpha peak in {:?}", res.peaks);
    }

    /// Degenerate / short / empty PSDs return `None` safely without panics.
    #[test]
    fn degenerate_inputs_return_none() {
        let empty = Psd { freqs: Vec::new(), psd: Vec::new() };
        assert!(fit(&empty, &SpecParamConfig::default()).is_none());

        let tiny = Psd { freqs: vec![0.0, 1.0, 2.0], psd: vec![1.0, 1.0, 1.0] };
        assert!(fit(&tiny, &SpecParamConfig::default()).is_none());
    }
}
