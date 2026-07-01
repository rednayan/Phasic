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

/// Resample `x` from `fs_in` Hz to `fs_out` Hz.  Returns a copy unchanged when the
/// rates are equal (or either is non-positive).  The rate pair is reduced to an
/// integer ratio via a best rational approximation, so arbitrary real rates
/// (e.g. 250 → 128) are handled, not just clean multiples.
pub fn resample(x: &[f64], fs_in: f64, fs_out: f64) -> Vec<f64> {
    if fs_in <= 0.0 || fs_out <= 0.0 || (fs_in - fs_out).abs() < 1e-9 {
        return x.to_vec();
    }
    let (up, down) = rate_ratio(fs_in, fs_out);
    resample_poly(x, up, down)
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
    let n_out = {
        let t = x.len() * up;
        t / down + (t % down != 0) as usize
    };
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
}
