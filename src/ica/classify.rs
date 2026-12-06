//! Canonical biophysical IC artifact classification.
//!
//! Scores each independent component using published, dataset-independent EEG
//! physiological criteria (MNE `find_bads_eog` / `find_bads_ecg` /
//! `find_bads_muscle`, ADJUST — Mognon et al. 2011, Goncharova et al. 2003):
//! - **Eye:** external EOG `|r| ≥ 0.45`, OR anterior-pole topography + delta
//!   dominance + high kurtosis / strong frontal ratio.
//! - **Heart:** external ECG `|r| ≥ 0.45`.
//! - **ChannelNoise:** extreme single-electrode focal dominance (`≥ 60%` of
//!   positioned scalp map energy on one electrode).
//! - **Line:** narrowband mains fundamental (`mains_hz ± 1.5 Hz`) peak `≥ 10 dB`
//!   above flanking bins and `≥ 35%` of `1–45 Hz` power.
//! - **Muscle:** flat/rising `7–45 Hz` log-PSD slope (`> −0.30`) with strong
//!   `20–45 Hz` power (`≥ 40%`), or `≥ 55%` high-frequency power.

use crate::dsp::Psd;
use super::IcaModel;

/// Biophysical component category.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IcClass {
    Brain,
    Eye,
    Heart,
    Muscle,
    Line,
    ChannelNoise,
}

impl IcClass {
    pub fn label(self) -> &'static str {
        match self {
            Self::Brain        => "Brain",
            Self::Eye          => "Eye",
            Self::Heart        => "Heart",
            Self::Muscle       => "Muscle",
            Self::Line         => "Line",
            Self::ChannelNoise => "Noise",
        }
    }

    pub fn is_artifact(self) -> bool {
        !matches!(self, Self::Brain)
    }
}

/// Quantitative biophysical score & human-readable rationale for one IC.
#[derive(Clone, Debug)]
pub struct IcScore {
    pub class:      IcClass,
    pub reason:     String,
    pub kurtosis:   f64,
    pub hf_slope:   f64,
    pub focal_frac: f64,
    pub eog_r:      Option<f64>,
    pub ecg_r:      Option<f64>,
}

/// Pearson `|r|` between two equal-length (or prefix-aligned) slices.
fn abs_pearson(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    if n < 8 { return 0.0; }
    let inv = 1.0 / n as f64;
    let ma: f64 = a[..n].iter().sum::<f64>() * inv;
    let mb: f64 = b[..n].iter().sum::<f64>() * inv;
    let (mut num, mut da, mut db) = (0.0, 0.0, 0.0);
    for (&x, &y) in a[..n].iter().zip(&b[..n]) {
        let dx = x - ma;
        let dy = y - mb;
        num += dx * dy;
        da += dx * dx;
        db += dy * dy;
    }
    let den = (da * db).sqrt();
    if den > 1e-18 { (num / den).abs().min(1.0) } else { 0.0 }
}

/// Excess kurtosis `E[(x − μ)⁴] / σ⁴ − 3`.
fn excess_kurtosis(x: &[f64]) -> f64 {
    let n = x.len();
    if n < 8 { return 0.0; }
    let inv = 1.0 / n as f64;
    let mu: f64 = x.iter().sum::<f64>() * inv;
    let (mut m2, mut m4) = (0.0, 0.0);
    for &v in x {
        let d = v - mu;
        let d2 = d * d;
        m2 += d2;
        m4 += d2 * d2;
    }
    m2 *= inv;
    m4 *= inv;
    if m2 > 1e-18 { m4 / (m2 * m2) - 3.0 } else { 0.0 }
}

/// Band power integrated over `[f_lo, f_hi]` from a Welch PSD.
fn band_power(psd: &Psd, f_lo: f64, f_hi: f64) -> f64 {
    psd.freqs.iter().zip(&psd.psd)
        .filter(|&(&f, _)| f >= f_lo && f <= f_hi)
        .map(|(_, &p)| p.max(0.0))
        .sum()
}

/// OLS slope of `log10(PSD)` vs `log10(freq)` over `7..=45 Hz`, excluding
/// `mains_hz ± 2 Hz` so line noise does not distort the myogenic slope estimate.
fn log_psd_slope(psd: &Psd, mains_hz: f64) -> f64 {
    let (mut sx, mut sy, mut sxx, mut sxy, mut cnt) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for (&f, &p) in psd.freqs.iter().zip(&psd.psd) {
        if !(7.0..=45.0).contains(&f) || (f - mains_hz).abs() <= 2.0 { continue; }
        let lx = f.log10();
        let ly = p.max(1e-20).log10();
        sx += lx;
        sy += ly;
        sxx += lx * lx;
        sxy += lx * ly;
        cnt += 1.0;
    }
    let den = cnt * sxx - sx * sx;
    if cnt >= 4.0 && den.abs() > 1e-12 {
        (cnt * sxy - sx * sy) / den
    } else {
        -1.0
    }
}

/// Tunable biophysical IC artifact classification thresholds (default = canonical values).
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct IcThresholds {
    pub eog_r:        f64,
    pub ecg_r:        f64,
    pub focal_frac:   f64,
    pub line_peak_db: f64,
    pub muscle_slope: f64,
}

impl Default for IcThresholds {
    fn default() -> Self {
        Self {
            eog_r:        0.45,
            ecg_r:        0.45,
            focal_frac:   0.60,
            line_peak_db: 10.0,
            muscle_slope: -0.30,
        }
    }
}

/// Classify every component of `model` using canonical biophysical features.
pub fn classify_components(
    model:       &IcaModel,
    activations: &[Vec<f64>],
    spectra:     &[Psd],
    positions:   &[Option<[f32; 2]>],
    eog_refs:    &[Vec<f64>],
    ecg_refs:    &[Vec<f64>],
    mains_hz:    f64,
) -> Vec<IcScore> {
    classify_components_with(
        model, activations, spectra, positions, eog_refs, ecg_refs, mains_hz,
        IcThresholds::default(),
    )
}

/// Like [`classify_components`], using custom [`IcThresholds`].
#[allow(clippy::too_many_arguments)]
pub fn classify_components_with(
    model:       &IcaModel,
    activations: &[Vec<f64>],
    spectra:     &[Psd],
    positions:   &[Option<[f32; 2]>],
    eog_refs:    &[Vec<f64>],
    ecg_refs:    &[Vec<f64>],
    mains_hz:    f64,
    thresh:      IcThresholds,
) -> Vec<IcScore> {
    let m = model.n_components();
    let mut out = Vec::with_capacity(m);

    for c in 0..m {
        let map = model.map(c);
        let act = activations.get(c).map(Vec::as_slice).unwrap_or(&[]);
        let psd = spectra.get(c);

        let kurtosis = excess_kurtosis(act);
        let eog_r = (!eog_refs.is_empty())
            .then(|| eog_refs.iter().map(|r| abs_pearson(act, r)).fold(0.0f64, f64::max));
        let ecg_r = (!ecg_refs.is_empty())
            .then(|| ecg_refs.iter().map(|r| abs_pearson(act, r)).fold(0.0f64, f64::max));

        // Spatial topography features over positioned scalp electrodes.
        let mut pos_vals: Vec<(usize, [f32; 2], f64)> = Vec::new();
        for (ch, (&pos_opt, &val)) in positions.iter().zip(&map).enumerate() {
            if let Some(p) = pos_opt {
                pos_vals.push((ch, p, val));
            }
        }
        let n_pos = pos_vals.len();
        let mut focal_frac = 0.0;
        let mut focal_ch = "";
        if n_pos >= 2 {
            let sum_sq: f64 = pos_vals.iter().map(|(_, _, v)| v * v).sum();
            if sum_sq > 1e-18 {
                if let Some(&(ch, _, v)) = pos_vals.iter()
                    .max_by(|a, b| a.2.abs().total_cmp(&b.2.abs()))
                {
                    focal_frac = (v * v) / sum_sq;
                    focal_ch = model.names.get(ch).map(String::as_str).unwrap_or("");
                }
            }
        }

        // Frontal-pole weight (`pos2[1] >= 0.48`, where +y is anterior/nasion).
        let frontal_ratio = {
            let front: Vec<f64> = pos_vals.iter().filter(|(_, p, _)| p[1] >= 0.48).map(|(_, _, v)| v.abs()).collect();
            let non_front = n_pos.saturating_sub(front.len());
            if front.len() >= 2 && non_front >= 4 {
                let mf = front.iter().sum::<f64>() / front.len() as f64;
                let ma = pos_vals.iter().map(|(_, _, v)| v.abs()).sum::<f64>() / n_pos as f64;
                if ma > 1e-18 { mf / ma } else { 0.0 }
            } else {
                0.0
            }
        };

        // Spectral features from Welch PSD.
        let (delta_frac, alpha_frac, hf_frac, hf_slope, line_frac, line_peak_db) = if let Some(p) = psd {
            let broad = band_power(p, 1.0, 45.0).max(1e-20);
            let delta = band_power(p, 1.0, 4.0) / broad;
            let alpha = band_power(p, 8.0, 13.0) / broad;
            let hf    = band_power(p, 20.0, 45.0) / broad;
            let slope = log_psd_slope(p, mains_hz);

            let line_p = band_power(p, mains_hz - 1.5, mains_hz + 1.5);
            let l_frac = line_p / (broad + line_p).max(1e-20);
            let line_peak = p.freqs.iter().zip(&p.psd)
                .filter(|&(&f, _)| (f - mains_hz).abs() <= 1.5)
                .map(|(_, &v)| v.max(1e-20))
                .fold(0.0f64, f64::max);
            let flank: Vec<f64> = p.freqs.iter().zip(&p.psd)
                .filter(|&(&f, _)| {
                    let df = (f - mains_hz).abs();
                    (2.0..=5.0).contains(&df)
                })
                .map(|(_, &v)| v.max(1e-20))
                .collect();
            let flank_mean = if flank.is_empty() { 0.0 } else { flank.iter().sum::<f64>() / flank.len() as f64 };
            let peak_db = if line_peak > 0.0 && flank_mean > 0.0 {
                10.0 * (line_peak / flank_mean).log10()
            } else {
                0.0
            };
            (delta, alpha, hf, slope, l_frac, peak_db)
        } else {
            (0.0, 0.0, 0.0, -1.0, 0.0, 0.0)
        };

        // Decision cascade (canonical physiological criteria with tunable thresholds).
        let (class, reason) = if eog_r.is_some_and(|r| r >= thresh.eog_r) {
            (IcClass::Eye, format!("EOG |r| = {:.2}", eog_r.unwrap()))
        } else if ecg_r.is_some_and(|r| r >= thresh.ecg_r) {
            (IcClass::Heart, format!("ECG |r| = {:.2}", ecg_r.unwrap()))
        } else if n_pos >= 8 && focal_frac >= thresh.focal_frac {
            (IcClass::ChannelNoise, format!("Focal {:.0}% on {focal_ch}", focal_frac * 100.0))
        } else if line_frac >= 0.35 && line_peak_db >= thresh.line_peak_db {
            (IcClass::Line, format!("{mains_hz:.0} Hz peak +{line_peak_db:.0} dB"))
        } else if frontal_ratio >= 1.75 && delta_frac >= 0.45 && (kurtosis >= 3.0 || frontal_ratio >= 2.15) {
            (IcClass::Eye, format!("Frontal {frontal_ratio:.1}× · δ {:.0}% · kurt {kurtosis:.1}", delta_frac * 100.0))
        } else if (hf_slope > thresh.muscle_slope && hf_frac >= 0.40) || hf_frac >= 0.55 {
            (IcClass::Muscle, format!("HF {:.0}% · slope {hf_slope:+.2}", hf_frac * 100.0))
        } else {
            (IcClass::Brain, format!("α {:.0}% · slope {hf_slope:+.2}", alpha_frac * 100.0))
        };

        out.push(IcScore { class, reason, kurtosis, hf_slope, focal_frac, eog_r, ecg_r });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat_psd(freqs: Vec<f64>, psd: Vec<f64>) -> Psd {
        Psd { freqs, psd }
    }

    #[test]
    fn classify_identifies_eye_heart_muscle_line_focal_and_brain() {
        // 10 synthetic 10-20 channels: 2 frontal (Fp1, Fp2) + 8 central/posterior.
        let names: Vec<String> = ["Fp1", "Fp2", "C3", "Cz", "C4", "P3", "Pz", "P4", "O1", "O2"]
            .iter().map(|s| s.to_string()).collect();
        let pos: Vec<Option<[f32; 2]>> = vec![
            Some([-0.3,  0.85]), Some([ 0.3,  0.85]),
            Some([-0.4,  0.00]), Some([ 0.0,  0.00]), Some([ 0.4,  0.00]),
            Some([-0.4, -0.45]), Some([ 0.0, -0.45]), Some([ 0.4, -0.45]),
            Some([-0.3, -0.85]), Some([ 0.3, -0.85]),
        ];
        // 6 components: 0=Eye(spatial), 1=Heart(ECG ref), 2=FocalNoise, 3=Line(50Hz), 4=Muscle, 5=Brain(alpha)
        let mut mixing = vec![vec![0.0; 6]; 10];
        // IC0: frontal dipole
        mixing[0][0] = 10.0; mixing[1][0] = 9.5;
        for row in &mut mixing[2..] { row[0] = 1.0; }
        // IC1: diffuse cardiac
        for row in &mut mixing { row[1] = 2.0; }
        // IC2: single-electrode focal pop on C3
        mixing[2][2] = 12.0;
        for (ch, row) in mixing.iter_mut().enumerate() { if ch != 2 { row[2] = 0.5; } }
        // IC3: line noise
        for row in &mut mixing { row[3] = 2.0; }
        // IC4: muscle
        for row in &mut mixing { row[4] = 2.0; }
        // IC5: occipital alpha brain
        mixing[8][5] = 6.0; mixing[9][5] = 6.0;
        for row in &mut mixing[..8] { row[5] = 2.0; }

        let model = IcaModel {
            unmixing: vec![vec![0.0; 10]; 6],
            mixing,
            mean: vec![0.0; 10],
            names: names.clone(),
            display: names,
            cols: (0..10).collect(),
        };

        let t = 2000;
        let ecg_ref: Vec<f64> = (0..t).map(|i| if i % 100 < 3 { 10.0 } else { 0.0 }).collect();
        let blink_act: Vec<f64> = (0..t).map(|i| if i % 400 < 15 { 8.0 } else { 0.1 * (i as f64 * 0.1).sin() }).collect();
        let plain: Vec<f64> = (0..t).map(|i| (i as f64 * 0.2).sin()).collect();
        let acts = vec![blink_act, ecg_ref.clone(), plain.clone(), plain.clone(), plain.clone(), plain];

        let freqs: Vec<f64> = (1..=60).map(|f| f as f64).collect();
        let psd_eye = flat_psd(freqs.clone(), freqs.iter().map(|&f| if f <= 4.0 { 20.0 } else { 0.2 }).collect());
        let psd_plain_1 = flat_psd(freqs.clone(), freqs.iter().map(|&f| 10.0 / (f * f)).collect());
        let psd_plain_2 = flat_psd(freqs.clone(), freqs.iter().map(|&f| 10.0 / (f * f)).collect());
        let psd_line = flat_psd(freqs.clone(), freqs.iter().map(|&f| if (f - 50.0).abs() <= 1.0 { 500.0 } else { 1.0 }).collect());
        let psd_muscle = flat_psd(freqs.clone(), freqs.iter().map(|&f| if f >= 20.0 { 8.0 } else { 1.0 }).collect());
        let psd_alpha = flat_psd(freqs.clone(), freqs.iter().map(|&f| if (8.0..=12.0).contains(&f) { 25.0 } else { 5.0 / f }).collect());
        let spectra = vec![psd_eye, psd_plain_1, psd_plain_2, psd_line, psd_muscle, psd_alpha];

        let scores = classify_components(&model, &acts, &spectra, &pos, &[], &[ecg_ref], 50.0);
        assert_eq!(scores[0].class, IcClass::Eye, "IC0: {:?}", scores[0]);
        assert_eq!(scores[1].class, IcClass::Heart, "IC1: {:?}", scores[1]);
        assert_eq!(scores[2].class, IcClass::ChannelNoise, "IC2: {:?}", scores[2]);
        assert_eq!(scores[3].class, IcClass::Line, "IC3: {:?}", scores[3]);
        assert_eq!(scores[4].class, IcClass::Muscle, "IC4: {:?}", scores[4]);
        assert_eq!(scores[5].class, IcClass::Brain, "IC5: {:?}", scores[5]);
    }
}
