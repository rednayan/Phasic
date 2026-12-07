//! Rational resampling (polyphase FIR) — decouple a recording's sample rate from
//! whatever a downstream consumer requires (e.g. an end-to-end model that expects
//! a fixed `fs`, or an export target).  Pure math, no UI/IO, unit-tested in
//! isolation like the rest of `dsp`.
//!
//! The algorithm mirrors `scipy.signal.resample_poly`, the de-facto reference in
//! the Python EEG stack: reduce `fs_out / fs_in` to an integer ratio `up / down`,
//! upsample by `up` (insert zeros), low-pass with a Kaiser-windowed-sinc FIR whose
//! cut-off sits at the *lower* of the two Nyquist rates (so it both interpolates
//! and anti-aliases), then keep every `down`-th sample.  The FIR is linear-phase
//! and its group delay is removed, so the output aligns sample-for-sample with the
//! input timeline (zero net phase shift).
//!
//! Matching scipy's constants (Kaiser β = 5.0, half-length = 10·max(up,down))
//! keeps results close to a reference preprocessing pipeline; the exact taps can
//! be pinned once a target model's own resampler is known.

use std::f64::consts::PI;

use super::{FilterChain, FilterKind, FilterSpec};

/// How the time axis is rebuilt when the rate changes.
///
/// Two methods because *fidelity to a reference pipeline* and *signal quality* are
/// different goals, and a model contract cares about the first.  A model trained on data
/// prepared one way should be fed data prepared the same way, even where that way is
/// worse: a systematically different interpolator shifts every sample, and there is then
/// no way to tell a genuine disagreement with the reference from a resampling artefact.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, serde::Serialize, serde::Deserialize)]
pub enum ResampleMethod {
    /// Polyphase FIR (`scipy.signal.resample_poly`).  The better resampler, and the
    /// default everywhere the choice is ours.
    #[default]
    Polyphase,
    /// Anti-alias low-pass, then plain linear interpolation (`np.interp`).  Reproduces
    /// the preprocessing of models that were trained that way — SleepFM-clinical's
    /// `preprocessing.py::resample_signals` is the case this exists for.
    Linear,
}

/// Resample `x` from `fs_in` Hz to `fs_out` Hz.  Returns a copy unchanged when the
/// rates are equal (or either is non-positive).  The rate pair is reduced to an
/// integer ratio via a best rational approximation, so arbitrary real rates
/// (e.g. 250 → 128) are handled, not just clean multiples.
pub fn resample(x: &[f64], fs_in: f64, fs_out: f64) -> Vec<f64> {
    resample_with(x, fs_in, fs_out, ResampleMethod::Polyphase)
}

/// Resample by a named [`ResampleMethod`].  The degenerate cases (equal or non-positive
/// rates) short-circuit identically for both, so a caller need not special-case them.
pub fn resample_with(x: &[f64], fs_in: f64, fs_out: f64, method: ResampleMethod) -> Vec<f64> {
    if !fs_in.is_finite() || !fs_out.is_finite()
        || fs_in <= 0.0 || fs_out <= 0.0 || (fs_in - fs_out).abs() < 1e-9
    {
        return x.to_vec();
    }
    match method {
        ResampleMethod::Polyphase => {
            let (up, down) = rate_ratio(fs_in, fs_out);
            resample_poly(x, up, down)
        }
        ResampleMethod::Linear => resample_linear(x, fs_in, fs_out),
    }
}

/// How many samples [`resample`] will return for an `n`-sample input, without doing the
/// work.  Uses the same rational approximation, so it is exact rather than an estimate —
/// a validator (`infer::tensorize`) can decide "too short for one window" up front and
/// never disagree with the resampling that follows.
pub fn resampled_len(n: usize, fs_in: f64, fs_out: f64) -> usize {
    resampled_len_with(n, fs_in, fs_out, ResampleMethod::Polyphase)
}

/// [`resampled_len`] for a named method.  The two methods genuinely differ in output
/// length — polyphase rounds the rational ratio up, linear truncates a duration — so a
/// validator must ask about the method it will actually use.
pub fn resampled_len_with(n: usize, fs_in: f64, fs_out: f64, method: ResampleMethod) -> usize {
    if !fs_in.is_finite() || !fs_out.is_finite()
        || fs_in <= 0.0 || fs_out <= 0.0 || (fs_in - fs_out).abs() < 1e-9
    {
        return n;
    }
    match method {
        ResampleMethod::Polyphase => {
            let (up, down) = rate_ratio(fs_in, fs_out);
            let g = gcd(up.max(1), down.max(1));
            let (up, down) = ((up / g).max(1), (down / g).max(1));
            if up == 1 && down == 1 || n == 0 {
                return n;
            }
            ((n as u128 * up as u128).div_ceil(down as u128)).min(usize::MAX as u128) as usize
        }
        // `int(duration * fs_out)` — truncation, not rounding.
        ResampleMethod::Linear => (n as f64 / fs_in * fs_out) as usize,
    }
}

/// Anti-alias low-pass (only when decimating), then linear interpolation onto a uniform
/// grid — a transcription of SleepFM-clinical's `preprocessing.py::resample_signals`.
///
/// Two details are easy to get subtly wrong and both change every output sample:
///
/// - **The output grid is not `i / fs_out`.**  The reference builds it with
///   `np.linspace(0, duration, num=int(duration·fs_out), endpoint=False)`, whose step is
///   `duration / n_out`.  That equals `1 / fs_out` only when `duration · fs_out` is a
///   whole number; otherwise the grid is very slightly stretched, and the drift
///   accumulates across a night.
/// - **The low-pass is conditional.**  Upsampling gets no filter at all, matching the
///   reference (which would otherwise band-limit signal it is about to interpolate).
fn resample_linear(x: &[f64], fs_in: f64, fs_out: f64) -> Vec<f64> {
    if x.is_empty() {
        return Vec::new();
    }
    let duration = x.len() as f64 / fs_in;
    let n_out = (duration * fs_out) as usize;          // int(): truncate
    if n_out == 0 {
        return Vec::new();
    }

    let filtered;
    let src = if fs_in > fs_out {
        filtered = antialias(x, fs_in, fs_out);
        &filtered[..]
    } else {
        x
    };

    let dt = duration / n_out as f64;
    (0..n_out).map(|i| interp_at(src, fs_in, i as f64 * dt)).collect()
}

/// Linearly interpolate `x` (sampled at `fs_in`, i.e. sample `j` sits at `j / fs_in`) at
/// time `t`, clamping past the last sample the way `np.interp` does rather than
/// extrapolating.  The final output points routinely land past the last input sample —
/// the grid spans `[0, duration)` while the samples stop at `duration − 1/fs_in`.
fn interp_at(x: &[f64], fs_in: f64, t: f64) -> f64 {
    let pos = t * fs_in;
    let lo = pos.floor();
    let i = if lo < 0.0 { 0 } else { lo as usize };
    if i + 1 >= x.len() {
        return x[x.len() - 1];
    }
    let frac = pos - lo;
    x[i] + (x[i + 1] - x[i]) * frac
}

/// 4th-order Butterworth low-pass at the output Nyquist, applied zero-phase — the
/// reference's `filter_signal` (`butter(4, …)` + `filtfilt`).
///
/// The signal is odd-extended by `padlen` samples each side before filtering and trimmed
/// after, matching `scipy.signal.filtfilt`'s default `padtype="odd"` (`FilterChain` also
/// primes steady-state `BiquadState::steady` initial conditions).
fn antialias(x: &[f64], fs_in: f64, fs_out: f64) -> Vec<f64> {
    let cutoff = (fs_out / 2.0).min(fs_in / 2.0);
    let chain = FilterChain::design(
        &[FilterSpec::new(FilterKind::LowPass { cutoff_hz: cutoff, order: 4 })],
        fs_in as f32);

    // scipy: `padlen = 3 · (max(len(a), len(b)) − 1)`, and a 4th-order filter has 5
    // coefficients each side.  A signal shorter than the padding cannot be extended, so
    // it is filtered as-is (scipy raises here; refusing to resample would be worse).
    let padlen = 12usize;
    if x.len() <= padlen + 1 {
        let mut buf = x.to_vec();
        chain.apply_zero_phase(&mut buf);
        return buf;
    }

    let n = x.len();
    let mut buf = Vec::with_capacity(n + 2 * padlen);
    buf.extend((0..padlen).map(|j| 2.0 * x[0] - x[padlen - j]));
    buf.extend_from_slice(x);
    buf.extend((0..padlen).map(|j| 2.0 * x[n - 1] - x[n - 2 - j]));

    chain.apply_zero_phase(&mut buf);
    buf[padlen..padlen + n].to_vec()
}

/// Resample `x` by the rational factor `up / down` (upsample by `up`, low-pass,
/// downsample by `down`).  The factor is reduced by its gcd first; `1/1` (and the
/// empty input) short-circuit.  Output length is `ceil(len(x) · up / down)`.
pub fn resample_poly(x: &[f64], up: usize, down: usize) -> Vec<f64> {
    let g = gcd(up.max(1), down.max(1));
    let up = (up / g).max(1);
    let down = (down / g).max(1);
    if up == 1 && down == 1 {
        return x.to_vec();
    }
    if x.is_empty() {
        return Vec::new();
    }

    // Anti-alias / interpolation FIR: cut-off at the lower Nyquist, half-length
    // 10·max(up,down) taps each side, DC gain scaled to `up` to compensate for the
    // energy lost to zero-insertion.
    let max_rate = up.max(down);
    let half_len = 10 * max_rate;
    let h = design_fir(half_len, max_rate, up);

    // Padding + trim (from scipy.signal.resample_poly) so the FIR's `half_len`
    // group delay is removed and the kept region aligns with the input.  Padding
    // `h` on the left by `n_pre_pad` makes the removal offset an integer number of
    // *output* samples, so the slice below is exact.
    let n_out = ((x.len() as u128 * up as u128).div_ceil(down as u128)) as usize;
    let n_pre_pad = down - half_len % down;
    let n_pre_remove = (half_len + n_pre_pad) / down;

    let mut n_post_pad = 0usize;
    let need = n_out + n_pre_remove;
    while output_len(n_pre_pad + h.len() + n_post_pad, x.len(), up, down) < need {
        n_post_pad += 1;
    }

    let mut hp = vec![0.0; n_pre_pad + h.len() + n_post_pad];
    hp[n_pre_pad..n_pre_pad + h.len()].copy_from_slice(&h);

    let y = upfirdn(&hp, x, up, down);
    y[n_pre_remove..n_pre_remove + n_out].to_vec()
}

/// Upsample-by-`up` → FIR-filter-with-`h` → downsample-by-`down`, computed
/// directly (no materialised zero-stuffed buffer): output sample `m` sums only
/// the `≈len(h)/up` filter taps that land on a non-zero (real) input sample.
fn upfirdn(h: &[f64], x: &[f64], up: usize, down: usize) -> Vec<f64> {
    let (len_h, len_x) = (h.len() as i64, x.len() as i64);
    let (up, down) = (up as i64, down as i64);
    let out_len = output_len(h.len(), x.len(), up as usize, down as usize);
    let mut out = vec![0.0; out_len];

    for (m, o) in out.iter_mut().enumerate() {
        let t = m as i64 * down; // position in the upsampled domain
        // Non-zero taps satisfy 0 ≤ t − k·up ≤ len_h−1, i.e.
        //   ceil((t−(len_h−1))/up) ≤ k ≤ floor(t/up), clamped to [0, len_x−1].
        let k_hi = (t / up).min(len_x - 1);
        let k_lo = {
            let num = t - (len_h - 1);
            if num > 0 { (num + up - 1) / up } else { 0 }
        };
        let mut acc = 0.0;
        let mut k = k_lo;
        while k <= k_hi {
            acc += h[(t - k * up) as usize] * x[k as usize];
            k += 1;
        }
        *o = acc;
    }
    out
}

/// Length of `upfirdn(h, x, up, down)` — the number of downsampled outputs the
/// filtered, upsampled stream yields (scipy's `_output_len`).
fn output_len(len_h: usize, len_x: usize, up: usize, down: usize) -> usize {
    let np = (len_x - 1) * up + len_h; // upsampled+filtered length
    (np - 1) / down + 1
}

/// A Kaiser-windowed-sinc low-pass FIR of length `2·half_len + 1`.  Cut-off is
/// `1/(2·max_rate)` cycles/sample (the lower Nyquist after up/down scaling); the
/// window is Kaiser β = 5.0 (≈ −37 dB side-lobes).  Normalised to unity DC gain,
/// then scaled by `up`.
fn design_fir(half_len: usize, max_rate: usize, up: usize) -> Vec<f64> {
    let n = 2 * half_len + 1;
    let center = half_len as f64;
    let fc = 0.5 / max_rate as f64; // cut-off, cycles/sample
    let beta = 5.0;
    let i0_beta = i0(beta);

    let mut h = vec![0.0; n];
    let mut sum = 0.0;
    for (i, hi) in h.iter_mut().enumerate() {
        let m = i as f64 - center;
        let ideal = 2.0 * fc * sinc(2.0 * fc * m);
        // Kaiser window over the normalised position r ∈ [-1, 1].
        let r = i as f64 / (n as f64 - 1.0) * 2.0 - 1.0;
        let w = i0(beta * (1.0 - r * r).max(0.0).sqrt()) / i0_beta;
        *hi = ideal * w;
        sum += *hi;
    }
    let scale = up as f64 / sum;
    for hi in h.iter_mut() {
        *hi *= scale;
    }
    h
}

/// Normalised sinc, `sin(πx)/(πx)`, with the removable singularity at 0 filled.
fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-12 {
        1.0
    } else {
        let px = PI * x;
        px.sin() / px
    }
}

/// Modified Bessel function of the first kind, order 0 — the Kaiser-window kernel.
/// Series expansion; terminates when the next term is negligible.
fn i0(x: f64) -> f64 {
    let y = x * x / 4.0;
    let mut term = 1.0;
    let mut sum = 1.0;
    let mut k = 1.0;
    loop {
        term *= y / (k * k);
        sum += term;
        if term < 1e-12 * sum {
            break;
        }
        k += 1.0;
    }
    sum
}

/// Reduce `fs_out / fs_in` to an integer `(up, down)` via a best rational
/// approximation (denominator capped), so real-valued rates resolve to a compact
/// ratio (250 → 128 becomes 64/125, 256 → 128 becomes 1/2).
fn rate_ratio(fs_in: f64, fs_out: f64) -> (usize, usize) {
    let (num, den) = rational_approx(fs_out / fs_in, 5000);
    (num.max(1) as usize, den.max(1) as usize)
}

/// Best rational approximation of `x > 0` with denominator ≤ `max_den`, via the
/// continued-fraction convergents (each is already in lowest terms).
fn rational_approx(x: f64, max_den: u64) -> (u64, u64) {
    let a0 = x.floor();
    let (mut h0, mut h1) = (1u64, a0 as u64); // numerator convergents p_{-1}, p_0
    let (mut k0, mut k1) = (0u64, 1u64); // denominator convergents q_{-1}, q_0
    let mut frac = x - a0;
    while frac > 1e-9 {
        let inv = 1.0 / frac;
        let ai = inv.floor();
        let a = ai as u64;
        match (
            a.checked_mul(h1).and_then(|v| v.checked_add(h0)),
            a.checked_mul(k1).and_then(|v| v.checked_add(k0)),
        ) {
            (Some(h2), Some(k2)) if k2 <= max_den => {
                h0 = h1;
                h1 = h2;
                k0 = k1;
                k1 = k2;
                frac = inv - ai;
            }
            _ => break,
        }
    }
    (h1.max(1), k1.max(1))
}

/// Greatest common divisor (Euclid).
fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a.max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Max |value| over the interior of `y` (avoiding the FIR edge transients).
    fn interior_peak(y: &[f64]) -> f64 {
        let (a, b) = (y.len() / 4, 3 * y.len() / 4);
        y[a..b].iter().fold(0.0f64, |m, &v| m.max(v.abs()))
    }

    fn sine(freq: f64, fs: f64, n: usize) -> Vec<f64> {
        (0..n).map(|i| (2.0 * PI * freq * i as f64 / fs).sin()).collect()
    }

    #[test]
    fn equal_rates_is_identity() {
        let x = sine(10.0, 256.0, 512);
        assert_eq!(resample(&x, 256.0, 256.0), x);
    }

    #[test]
    fn downsample_halves_length() {
        let x = sine(10.0, 256.0, 4096);
        let y = resample(&x, 256.0, 128.0);
        assert_eq!(y.len(), 2048, "ceil(4096·1/2)");
    }

    #[test]
    fn upsample_doubles_length() {
        let x = sine(10.0, 128.0, 2048);
        let y = resample(&x, 128.0, 256.0);
        assert_eq!(y.len(), 4096, "ceil(2048·2/1)");
    }

    #[test]
    fn preserves_in_band_sinusoid() {
        // 10 Hz is far below the 64 Hz post-resample Nyquist ⇒ passes at gain ~1.
        let x = sine(10.0, 256.0, 8192);
        let y = resample(&x, 256.0, 128.0);
        let peak = interior_peak(&y);
        assert!((peak - 1.0).abs() < 0.05, "in-band amplitude off: {peak}");
    }

    #[test]
    fn anti_aliases_above_new_nyquist() {
        // 100 Hz is above the 64 Hz Nyquist of the 128 Hz output — the anti-alias
        // low-pass must suppress it rather than fold it back as an alias.
        let x = sine(100.0, 256.0, 8192);
        let y = resample(&x, 256.0, 128.0);
        assert!(interior_peak(&y) < 0.1, "aliasing not suppressed: {}", interior_peak(&y));
    }

    #[test]
    fn preserves_dc_level() {
        let x = vec![7.0; 4096];
        let y = resample(&x, 256.0, 128.0);
        let mid = y[y.len() / 2];
        assert!((mid - 7.0).abs() < 1e-3, "DC not preserved: {mid}");
    }

    #[test]
    fn non_integer_ratio_length_and_no_panic() {
        // 250 → 128 reduces to 64/125; length must be ceil(n·64/125).
        let x = sine(8.0, 250.0, 5000);
        let y = resample(&x, 250.0, 128.0);
        let expected = (5000 * 64 + 124) / 125; // ceil(5000·64/125)
        assert_eq!(y.len(), expected);
        // The 8 Hz tone survives the rate change.
        assert!((interior_peak(&y) - 1.0).abs() < 0.06, "tone lost: {}", interior_peak(&y));
    }

    #[test]
    fn rational_approx_is_exact_for_clean_ratios() {
        assert_eq!(rate_ratio(256.0, 128.0), (1, 2));
        assert_eq!(rate_ratio(128.0, 256.0), (2, 1));
        assert_eq!(rate_ratio(250.0, 128.0), (64, 125));
        assert_eq!(rate_ratio(512.0, 128.0), (1, 4));
    }

    #[test]
    fn empty_input_returns_empty() {
        assert!(resample(&[], 256.0, 128.0).is_empty());
    }

    /// `resampled_len` must predict exactly what `resample` returns — a validator
    /// (`infer::tensorize`) decides "long enough for one window" from it, and an estimate
    /// that drifted by even one sample would let compile and run disagree.
    #[test]
    fn resampled_len_predicts_the_real_length() {
        for &(fs_in, fs_out) in &[(256.0, 128.0), (128.0, 256.0), (250.0, 128.0),
                                  (200.0, 200.0), (100.0, 30.0), (30.0, 100.0)] {
            for n in [0usize, 1, 7, 64, 101] {
                let x: Vec<f64> = (0..n).map(|i| i as f64).collect();
                assert_eq!(resampled_len(n, fs_in, fs_out), resample(&x, fs_in, fs_out).len(),
                           "n={n} {fs_in}→{fs_out}");
            }
        }
        // Degenerate rates fall through unchanged, like `resample` itself.
        assert_eq!(resampled_len(10, 0.0, 128.0), 10);
    }

    /// The linear path must reproduce `np.interp` on the reference's own grid, because
    /// that is the whole reason it exists.  Values below come from running
    /// SleepFM's `resample_signals` arithmetic in numpy.
    ///
    /// Upsampling on purpose: it takes no anti-alias filter, so this pins the
    /// interpolation and the grid in isolation.  Note the two telling details — 7 samples
    /// at 10 Hz to 25 Hz gives **17** points (`int(0.7 · 25)` = 17, not 17.5), and the
    /// last two clamp to the final sample rather than extrapolating.
    #[test]
    fn linear_matches_numpy_interp() {
        let x = [0.0f64, 1.0, 4.0, 9.0, 16.0, 25.0, 36.0];
        let want = [0.0, 0.411764705882, 0.823529411765, 1.705882352941, 2.941176470588,
                    4.294117647059, 6.352941176471, 8.411764705882, 11.058823529412,
                    13.941176470588, 17.058823529412, 20.764705882353, 24.470588235294,
                    28.882352941176, 33.411764705882, 36.0, 36.0];
        let got = resample_with(&x, 10.0, 25.0, ResampleMethod::Linear);
        assert_eq!(got.len(), want.len(), "grid is int(duration · fs_out), not a rounding");
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!((g - w).abs() < 1e-9, "sample {i}: {g} != {w}");
        }
    }

    /// `resampled_len_with` must predict the linear path exactly — `infer::tensorize`
    /// decides "long enough for one window" from it before doing any work.
    #[test]
    fn linear_len_is_predicted_exactly() {
        for &(fs_in, fs_out) in &[(256.0, 128.0), (250.0, 128.0), (128.0, 256.0),
                                  (10.0, 25.0), (512.0, 128.0)] {
            for n in [0usize, 1, 13, 101, 1000] {
                let x: Vec<f64> = (0..n).map(|i| (i as f64 * 0.1).sin()).collect();
                let got = resample_with(&x, fs_in, fs_out, ResampleMethod::Linear).len();
                assert_eq!(resampled_len_with(n, fs_in, fs_out, ResampleMethod::Linear), got,
                           "n={n} {fs_in}→{fs_out}");
            }
        }
    }

    /// The anti-alias low-pass runs **only when decimating**, matching the reference's
    /// `if rate > self.resample_rate` guard.  A tone above the output Nyquist must be
    /// crushed on the way down; the same tone must survive a rate change that does not
    /// need filtering at all.
    #[test]
    fn linear_lowpasses_only_when_decimating() {
        // 100 Hz at 256 Hz — above the 64 Hz Nyquist of a 128 Hz output.
        let n = 2048;
        let tone: Vec<f64> = (0..n)
            .map(|i| (2.0 * PI * 100.0 * i as f64 / 256.0).sin())
            .collect();
        let down = resample_with(&tone, 256.0, 128.0, ResampleMethod::Linear);
        let peak = |v: &[f64]| v[v.len() / 4..v.len() * 3 / 4].iter()
                                  .fold(0.0f64, |m, x| m.max(x.abs()));
        assert!(peak(&down) < 0.2, "aliasing tone survived decimation: {}", peak(&down));

        // Upsampling: no filter, so a tone well inside both Nyquists is untouched.
        let slow: Vec<f64> = (0..n)
            .map(|i| (2.0 * PI * 10.0 * i as f64 / 128.0).sin())
            .collect();
        let up = resample_with(&slow, 128.0, 256.0, ResampleMethod::Linear);
        assert!(peak(&up) > 0.95, "interpolation lost amplitude: {}", peak(&up));
    }

    /// The two methods are genuinely different transforms, not aliases — worth pinning,
    /// because a manifest picking the wrong one would otherwise fail silently and
    /// invisibly.
    #[test]
    fn methods_differ_and_default_is_polyphase() {
        let x: Vec<f64> = (0..512).map(|i| (i as f64 * 0.05).sin() * 10.0).collect();
        let poly = resample_with(&x, 256.0, 128.0, ResampleMethod::Polyphase);
        let lin  = resample_with(&x, 256.0, 128.0, ResampleMethod::Linear);
        assert_eq!(poly, resample(&x, 256.0, 128.0), "`resample` is the polyphase path");
        assert_eq!(ResampleMethod::default(), ResampleMethod::Polyphase);
        let diff = poly.iter().zip(&lin).fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
        assert!(diff > 1e-6, "methods produced identical output; one is not wired up");
    }

    /// A signal shorter than filtfilt's padding still resamples instead of panicking —
    /// scipy raises here, but refusing to resample a short recording is worse than
    /// filtering it unpadded.
    #[test]
    fn linear_handles_signals_shorter_than_the_filter_padding() {
        for n in [0usize, 1, 2, 5, 13] {
            let x: Vec<f64> = (0..n).map(|i| i as f64).collect();
            let got = resample_with(&x, 256.0, 128.0, ResampleMethod::Linear);
            assert_eq!(got.len(), resampled_len_with(n, 256.0, 128.0, ResampleMethod::Linear));
            assert!(got.iter().all(|v| v.is_finite()), "n={n} produced non-finite output");
        }
    }

    #[test]
    fn non_finite_or_non_positive_sfreq_is_identity() {
        let x = vec![1.0, 2.0, 3.0, 4.0];
        for (a, b) in [
            (f64::NAN, 128.0),
            (128.0, f64::NAN),
            (f64::INFINITY, 128.0),
            (128.0, f64::NEG_INFINITY),
            (0.0, 128.0),
            (128.0, -1.0),
        ] {
            for method in [ResampleMethod::Polyphase, ResampleMethod::Linear] {
                assert_eq!(resampled_len_with(x.len(), a, b, method), x.len());
                assert_eq!(resample_with(&x, a, b, method), x);
            }
        }
    }
}
