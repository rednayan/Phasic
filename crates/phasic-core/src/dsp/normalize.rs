//! Per-channel model-input normalisation.
//!
//! These are *model-input* transforms: they discard physical units, so they are
//! deliberately not part of the file-export pipeline.  Two consumers need the same
//! arithmetic under the same name — `io::bake` (baking a recipe into an export) and
//! `infer::tensorize` (building a model's input tensor) — so the enum and the math live
//! here, in the pure layer both can reach.  Duplicating either would let the two apply
//! *different* transforms under one user-visible name.
//!
//! The functions operate on a bare `&mut [f32]`; a caller that also owns channel metadata
//! (`io::ExportData` clears the unit and re-encodes the BDF range) keeps that bookkeeping
//! on its own side.

/// Which model-input normalization to apply — a per-channel, unit-discarding transform
/// chosen to match a target model's contract.  Off by default; carried by
/// `app::edits::Preprocess` for the export path and by `infer::manifest::InputSpec` for the
/// inference path.  Named, not linked: this is a pure layer, and once it moves to
/// `phasic-core` (web-plan Phase 1.4) neither of those exists to link to.
///
/// Serializes as a string (`"Off"` / `"Robust"` / `"ZScore"`) but **also deserializes
/// from the legacy boolean** a v1 recipe stored (`false` → `Off`, `true` → `Robust`),
/// so old saved recipes keep loading.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug, serde::Serialize)]
pub enum Normalize {
    #[default]
    Off,
    /// scikit-learn `RobustScaler`: (x − median) / IQR, clamped.  DANCE protocol.
    Robust,
    /// Per-channel z-score: (x − mean) / std, clamped.  Zero-variance-safe.  SleepFM.
    ZScore,
}

impl Normalize {
    /// Whether any normalization is applied (a step is active).
    pub fn is_on(self) -> bool { self != Normalize::Off }
}

impl<'de> serde::Deserialize<'de> for Normalize {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        // Accept either the modern string tag or a legacy bool (`normalize: true`).
        #[derive(serde::Deserialize)]
        #[serde(untagged)]
        enum Repr { Legacy(bool), Tag(Tag) }
        #[derive(serde::Deserialize)]
        enum Tag { Off, Robust, ZScore }
        Ok(match Repr::deserialize(d)? {
            Repr::Legacy(false) | Repr::Tag(Tag::Off)    => Normalize::Off,
            Repr::Legacy(true)  | Repr::Tag(Tag::Robust) => Normalize::Robust,
            Repr::Tag(Tag::ZScore)                       => Normalize::ZScore,
        })
    }
}

/// Linear-interpolated percentile of an unsorted slice of finite values in `O(n)`
/// expected time via `select_nth_unstable_by` (matching numpy / scikit-learn's
/// default linear interpolation).
fn percentile_select(buf: &mut [f32], q: f64) -> f64 {
    match buf.len() {
        0 => 0.0,
        1 => buf[0] as f64,
        n => {
            let pos = q * (n - 1) as f64;
            let lo = pos.floor() as usize;
            let hi = pos.ceil() as usize;
            buf.select_nth_unstable_by(lo, |a, b| a.total_cmp(b));
            let v_lo = buf[lo] as f64;
            if hi <= lo {
                v_lo
            } else {
                let v_hi = buf[lo + 1..]
                    .iter()
                    .copied()
                    .min_by(|a, b| a.total_cmp(b))
                    .unwrap_or(buf[lo]) as f64;
                v_lo + (v_hi - v_lo) * (pos - lo as f64)
            }
        }
    }
}

/// Robust normalisation (scikit-learn's `RobustScaler`): subtract the median and divide
/// by the inter-quartile range (Q3−Q1), then clamp to `[-clamp, clamp]`.  Matches the
/// DANCE preprocessing (`clamp = 16`).  A flat channel (IQR ≈ 0) is only centred, not
/// scaled, to avoid dividing by zero.  Non-finite samples (`NaN` / `±Inf`) are ignored
/// when computing quartiles and left untouched.
pub fn robust(x: &mut [f32], clamp: f32) {
    let mut finite: Vec<f32> = x.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.is_empty() { return; }
    let median = percentile_select(&mut finite, 0.5);
    let q75 = percentile_select(&mut finite, 0.75);
    let q25 = percentile_select(&mut finite, 0.25);
    let iqr = q75 - q25;
    let scale = if iqr.abs() > 1e-12 { iqr } else { 1.0 };
    let do_clamp = clamp.is_finite() && clamp > 0.0;
    for v in x.iter_mut() {
        if !v.is_finite() { continue; }
        let s = ((*v as f64 - median) / scale) as f32;
        *v = if do_clamp { s.clamp(-clamp, clamp) } else { s };
    }
}

/// Z-score normalisation: subtract the mean and divide by the standard deviation
/// (population, `N`), then clamp to `[-clamp, clamp]`.  Like [`robust`] this discards
/// physical units, but standardises on mean/std rather than median/IQR (the contract
/// SleepFM and similar foundation models expect).  A flat channel (std ≈ 0) is only
/// centred, not scaled, so it can never divide by zero.  Non-finite samples (`NaN` /
/// `±Inf`) are ignored when computing statistics and left untouched.
pub fn zscore(x: &mut [f32], clamp: f32) {
    let mut count = 0usize;
    let mut sum = 0.0_f64;
    for &v in x.iter() {
        if v.is_finite() {
            sum += v as f64;
            count += 1;
        }
    }
    if count == 0 { return; }
    let mean = sum / count as f64;
    let mut var_sum = 0.0_f64;
    for &v in x.iter() {
        if v.is_finite() {
            let d = v as f64 - mean;
            var_sum += d * d;
        }
    }
    let std = (var_sum / count as f64).sqrt();
    let scale = if std > 1e-12 { std } else { 1.0 };
    let do_clamp = clamp.is_finite() && clamp > 0.0;
    for v in x.iter_mut() {
        if !v.is_finite() { continue; }
        let s = ((*v as f64 - mean) / scale) as f32;
        *v = if do_clamp { s.clamp(-clamp, clamp) } else { s };
    }
}

/// Apply the selected [`Normalize`] mode (a no-op for [`Normalize::Off`]).
pub fn apply(x: &mut [f32], mode: Normalize, clamp: f32) {
    match mode {
        Normalize::Off    => {}
        Normalize::Robust => robust(x, clamp),
        Normalize::ZScore => zscore(x, clamp),
    }
}

/// Scale by the `q`-th quantile of `|x|` (`x / max(quantile(|x|, q), eps)`), matching
/// per-window p95 normalization used by BIOT and similar EEG models.  Non-finite samples
/// are ignored when computing the quantile and left untouched.
pub fn quantile_abs(x: &mut [f32], q: f64, eps: f32) {
    let mut abs_finite: Vec<f32> = x.iter().copied()
        .filter(|v| v.is_finite())
        .map(f32::abs)
        .collect();
    if abs_finite.is_empty() { return; }
    let q = if q.is_finite() { q.clamp(0.0, 1.0) } else { 0.95 };
    let s = percentile_select(&mut abs_finite, q);
    let eps = if eps.is_finite() && eps > 0.0 { eps as f64 } else { 0.0 };
    let denom = s.max(eps);
    if denom <= 1e-12 { return; }
    for v in x.iter_mut() {
        if !v.is_finite() { continue; }
        *v = (*v as f64 / denom) as f32;
    }
}

/// Linearly rescale finite samples from `[min, max]` into `[low, high]`.  Constant slices
/// map to the midpoint `0.5 * (low + high)` (zero-variance-safe); non-finite samples are
/// left untouched.
pub fn minmax(x: &mut [f32], low: f32, high: f32) {
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for &v in x.iter() {
        if v.is_finite() {
            let vf = v as f64;
            if vf < min_v { min_v = vf; }
            if vf > max_v { max_v = vf; }
        }
    }
    if !min_v.is_finite() { return; }
    let span = max_v - min_v;
    let mid = 0.5 * (low as f64 + high as f64);
    let out_span = high as f64 - low as f64;
    for v in x.iter_mut() {
        if !v.is_finite() { continue; }
        *v = if span <= 1e-12 {
            mid as f32
        } else {
            (low as f64 + ((*v as f64 - min_v) / span) * out_span) as f32
        };
    }
}

/// Linear-interpolated percentile of an ascending-sorted slice (numpy's default
/// method, which scikit-learn's `RobustScaler` uses), `q ∈ [0, 1]`.
pub fn percentile(sorted: &[f32], q: f64) -> f32 {
    match sorted.len() {
        0 => 0.0,
        1 => sorted[0],
        n => {
            let q = if q.is_finite() { q.clamp(0.0, 1.0) } else { 0.0 };
            let pos = q * (n - 1) as f64;
            let lo = pos.floor() as usize;
            let hi = (pos.ceil() as usize).min(n - 1);
            sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo as f64) as f32
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A v1 recipe stored `normalize` as a bool; both spellings still load.
    #[test]
    fn legacy_bool_still_deserializes() {
        let de = |s: &str| serde_json::from_str::<Normalize>(s).unwrap();
        assert_eq!(de("true"),      Normalize::Robust);
        assert_eq!(de("false"),     Normalize::Off);
        assert_eq!(de("\"Off\""),   Normalize::Off);
        assert_eq!(de("\"Robust\""), Normalize::Robust);
        assert_eq!(de("\"ZScore\""), Normalize::ZScore);
        // …and the modern tag is what we write.
        assert_eq!(serde_json::to_string(&Normalize::ZScore).unwrap(), "\"ZScore\"");
    }

    /// Robust centres on the median and scales by the IQR; a flat channel is only
    /// centred (never a divide-by-zero), and everything lands inside the clamp.
    #[test]
    fn robust_centres_and_scales() {
        let mut x = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        robust(&mut x, 16.0);
        assert_eq!(x[2], 0.0);                       // median → 0
        assert!((x[4] - 1.0).abs() < 1e-6);          // (5−3)/IQR(=2) = 1
        let mut flat = vec![7.0; 4];
        robust(&mut flat, 16.0);
        assert_eq!(flat, vec![0.0; 4]);              // centred, not scaled
    }

    /// Z-score leaves zero mean / unit variance, and a flat channel is only centred.
    #[test]
    fn zscore_standardises() {
        let mut x = vec![2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]; // mean 5, std 2
        zscore(&mut x, 16.0);
        let mean = x.iter().sum::<f32>() / x.len() as f32;
        let var  = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / x.len() as f32;
        assert!(mean.abs() < 1e-6, "mean {mean}");
        assert!((var - 1.0).abs() < 1e-5, "var {var}");
        let mut flat = vec![7.0; 4];
        zscore(&mut flat, 16.0);
        assert_eq!(flat, vec![0.0; 4]);
    }

    /// The clamp bounds the output, and `Off` is a true no-op.
    #[test]
    fn clamp_bounds_and_off_is_identity() {
        let mut x = vec![0.0, 0.0, 0.0, 1000.0];
        zscore(&mut x, 2.0);
        assert!(x.iter().all(|v| v.abs() <= 2.0), "{x:?}");
        let mut y = vec![1.0, 2.0, 3.0];
        apply(&mut y, Normalize::Off, 16.0);
        assert_eq!(y, vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn robust_and_zscore_ignore_non_finite_samples() {
        let mut r = vec![1.0, 2.0, f32::NAN, 3.0, 4.0, f32::INFINITY, 5.0];
        robust(&mut r, 16.0);
        assert!(r[2].is_nan());
        assert!(r[5].is_infinite());
        assert!((r[3] - 0.0).abs() < 1e-6, "median of [1..5] is 3 → 0, got {}", r[3]);
        assert!((r[6] - 1.0).abs() < 1e-6, "(5 - 3) / 2 = 1, got {}", r[6]);

        let mut z = vec![2.0, 4.0, f32::NAN, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0];
        zscore(&mut z, 16.0);
        assert!(z[2].is_nan());
        let finite: Vec<f32> = z.iter().copied().filter(|v| v.is_finite()).collect();
        let mean = finite.iter().sum::<f32>() / finite.len() as f32;
        let var = finite.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / finite.len() as f32;
        assert!(mean.abs() < 1e-6, "mean {mean}");
        assert!((var - 1.0).abs() < 1e-5, "var {var}");
    }

    #[test]
    fn robust_selection_matches_sorted_percentile_on_odd_and_even_lengths() {
        for n in [6usize, 7, 16, 17, 100, 101] {
            let src: Vec<f32> = (0..n).map(|i| ((i * 37 + 13) % 97) as f32 * 1.3 - 40.0).collect();
            let mut sorted = src.clone();
            sorted.sort_by(|a, b| a.total_cmp(b));
            let want_med = percentile(&sorted, 0.5) as f64;
            let want_iqr = (percentile(&sorted, 0.75) - percentile(&sorted, 0.25)) as f64;
            let mut got = src.clone();
            robust(&mut got, 16.0);
            for (v_orig, v_got) in src.iter().zip(&got) {
                let want = ((*v_orig as f64 - want_med) / want_iqr).clamp(-16.0, 16.0) as f32;
                assert!((v_got - want).abs() < 1e-5, "n={n}: got {v_got}, want {want}");
            }
        }
    }

    #[test]
    fn quantile_abs_scales_by_p95_respects_eps_and_preserves_nan() {
        let mut x: Vec<f32> = (0..=20).map(|i| i as f32 - 10.0).collect(); // |x| max = 10, p95 = 10
        x.push(f32::NAN);
        quantile_abs(&mut x, 0.95, 1e-8);
        assert!(x.last().unwrap().is_nan());
        assert!((x[0] + 1.0).abs() < 1e-5, "x[0]={}", x[0]);
        assert!((x[20] - 1.0).abs() < 1e-5, "x[20]={}", x[20]);

        // Flat zero stays zero; tiny signal clamped by `eps` doesn't blow up.
        let mut flat = vec![0.0_f32; 8];
        quantile_abs(&mut flat, 0.95, 1e-8);
        assert_eq!(flat, vec![0.0_f32; 8]);

        let mut tiny = vec![1e-10_f32; 8];
        quantile_abs(&mut tiny, 0.95, 1e-4);
        assert!((tiny[0] - 1e-6).abs() < 1e-9, "tiny[0]={}", tiny[0]);
    }

    #[test]
    fn minmax_maps_range_and_handles_constant_and_nan() {
        let mut x = vec![2.0, 4.0, f32::NAN, 6.0, 10.0];
        minmax(&mut x, -1.0, 1.0);
        assert!(x[2].is_nan());
        assert!((x[0] + 1.0).abs() < 1e-6);
        assert!((x[3] - 0.0).abs() < 1e-6);
        assert!((x[4] - 1.0).abs() < 1e-6);

        let mut flat = vec![5.0_f32; 4];
        minmax(&mut flat, 0.0, 1.0);
        assert_eq!(flat, vec![0.5_f32; 4]);
    }
}
