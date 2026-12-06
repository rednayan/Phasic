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

/// Robust normalisation (scikit-learn's `RobustScaler`): subtract the median and divide
/// by the inter-quartile range (Q3−Q1), then clamp to `[-clamp, clamp]`.  Matches the
/// DANCE preprocessing (`clamp = 16`).  A flat channel (IQR ≈ 0) is only centred, not
/// scaled, to avoid dividing by zero.
pub fn robust(x: &mut [f32], clamp: f32) {
    if x.is_empty() { return; }
    let mut sorted = x.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median = percentile(&sorted, 0.5);
    let iqr = percentile(&sorted, 0.75) - percentile(&sorted, 0.25);
    let scale = if iqr.abs() > 1e-12 { iqr } else { 1.0 };
    let do_clamp = clamp.is_finite() && clamp > 0.0;
    for v in x.iter_mut() {
        let s = (*v - median) / scale;
        *v = if do_clamp { s.clamp(-clamp, clamp) } else { s };
    }
}

/// Z-score normalisation: subtract the mean and divide by the standard deviation
/// (population, `N`), then clamp to `[-clamp, clamp]`.  Like [`robust`] this discards
/// physical units, but standardises on mean/std rather than median/IQR (the contract
/// SleepFM and similar foundation models expect).  A flat channel (std ≈ 0) is only
/// centred, not scaled, so it can never divide by zero.
pub fn zscore(x: &mut [f32], clamp: f32) {
    if x.is_empty() { return; }
    let n = x.len() as f64;
    let mean = x.iter().map(|&v| v as f64).sum::<f64>() / n;
    let var  = x.iter().map(|&v| { let d = v as f64 - mean; d * d }).sum::<f64>() / n;
    let std  = var.sqrt();
    let (mean, scale) = (mean as f32, if std > 1e-12 { std as f32 } else { 1.0 });
    let do_clamp = clamp.is_finite() && clamp > 0.0;
    for v in x.iter_mut() {
        let s = (*v - mean) / scale;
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

/// Linear-interpolated percentile of an ascending-sorted slice (numpy's default
/// method, which scikit-learn's `RobustScaler` uses), `q ∈ [0, 1]`.
pub fn percentile(sorted: &[f32], q: f64) -> f32 {
    match sorted.len() {
        0 => 0.0,
        1 => sorted[0],
        n => {
            let pos = q * (n - 1) as f64;
            let lo = pos.floor() as usize;
            let hi = pos.ceil() as usize;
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
}
