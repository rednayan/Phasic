//! Fast sampled signal quality-control probe (no full-file decode).
//!
//! Samples a small set of evenly spaced windows via [`SignalSource::read_raw`] (default
//! `8 × 4 s`) and checks per-kind amplitude plausibility (`V` / `mV` / `µV` with 1-click
//! scale suggestions), flatlines, rail clipping, non-finite bursts, 50/60 Hz mains peaks,
//! and Nyquist upsampling loss.

use crate::infer::tensorize::voltage_unit_scale;
use crate::signal::ChannelKind;

/// Default number of evenly spaced windows sampled across a recording.
pub const QC_WINDOWS: usize = 8;
/// Default duration (seconds) of each sampled window.
pub const QC_WIN_S: f64 = 4.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QcSeverity {
    Info,
    Warn,
}

/// Optional 1-click remediation offered alongside a [`QcFinding`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum QcAction {
    /// Multiply channels of `kind` by `factor` inside the ephemeral `DatasetProfile`.
    ScaleKind { kind: ChannelKind, factor: f64 },
}

#[derive(Clone, Debug, PartialEq)]
pub struct QcFinding {
    pub severity: QcSeverity,
    pub code:     &'static str,
    pub title:    String,
    pub detail:   String,
    pub action:   Option<QcAction>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct QcReport {
    pub windows_sampled: usize,
    pub seconds_sampled: f64,
    pub findings:        Vec<QcFinding>,
}

/// Per-channel metadata handed to [`analyze_samples`].
#[derive(Clone, Debug)]
pub struct QcChannelMeta {
    pub name:          String,
    pub kind:          ChannelKind,
    pub unit:          String,
    pub unit_declared: bool,
    /// Additional scale factor (e.g. from an active `DatasetProfile`), applied during QC.
    pub scale:         f64,
}

/// Recording & model context for [`analyze_samples`].
#[derive(Clone, Debug)]
pub struct QcContext {
    pub sfreq:              f32,
    pub target_sfreq:       Option<f32>,
    /// Expected voltage unit (e.g. `"uV"` from `prep.unit`; defaults to `"uV"` when `None`).
    pub expected_unit:      Option<String>,
    pub mains_hz:           Option<f64>,
    pub notches_hz:         Vec<f64>,
    pub already_normalized: bool,
}

/// Read up to `max_windows` evenly spaced windows of `win_s` seconds directly via
/// [`SignalSource::read_raw`] — never calls `export()` or decodes the whole file.
///
/// Returns `(chunks, total_seconds_sampled)` where `chunks[w][ch]` is window `w`'s samples
/// for source channel `ch`.
pub fn sample_source(
    source:      &dyn crate::io::SignalSource,
    max_windows: usize,
    win_s:       f64,
) -> (Vec<Vec<Vec<f32>>>, f64) {
    let n_samples = source.n_samples();
    let sfreq = source.sfreq() as f64;
    if n_samples == 0 || !sfreq.is_finite() || sfreq <= 0.0 || max_windows == 0 {
        return (Vec::new(), 0.0);
    }
    let win_samples = (win_s * sfreq).round().clamp(1.0, n_samples as f64) as usize;
    if n_samples <= win_samples {
        let chs = source.read_raw(0, n_samples);
        return (vec![chs], n_samples as f64 / sfreq);
    }
    let n_win = max_windows.min((n_samples / win_samples).max(1));
    let span = (n_samples - win_samples) as f64;
    let mut chunks = Vec::with_capacity(n_win);
    let mut total_n = 0usize;
    for k in 0..n_win {
        let frac = if n_win == 1 { 0.5 } else { (k as f64 + 0.5) / n_win as f64 };
        let i0 = (span * frac).round() as usize;
        let i1 = (i0 + win_samples).min(n_samples);
        if i1 > i0 {
            chunks.push(source.read_raw(i0, i1));
            total_n += i1 - i0;
        }
    }
    (chunks, total_n as f64 / sfreq)
}

fn median_f64(vals: &mut [f64]) -> Option<f64> {
    if vals.is_empty() { return None; }
    vals.sort_by(|a, b| a.total_cmp(b));
    let m = vals.len() / 2;
    Some(if vals.len() % 2 == 1 { vals[m] } else { 0.5 * (vals[m - 1] + vals[m]) })
}

/// Hann-windowed Goertzel power at `freq_hz` for a chunk sampled at `sfreq`.
fn goertzel_power(samples: &[f64], sfreq: f64, freq_hz: f64) -> f64 {
    let n = samples.len();
    if n < 16 || sfreq <= 0.0 || freq_hz <= 0.0 || freq_hz >= sfreq * 0.5 {
        return 0.0;
    }
    let omega = 2.0 * std::f64::consts::PI * freq_hz / sfreq;
    let coeff = 2.0 * omega.cos();
    let (mut s1, mut s2) = (0.0_f64, 0.0_f64);
    let denom = (n - 1).max(1) as f64;
    for (i, &x) in samples.iter().enumerate() {
        let w = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / denom).cos();
        let s0 = x * w + coeff * s1 - s2;
        s2 = s1;
        s1 = s0;
    }
    let power = s1 * s1 + s2 * s2 - coeff * s1 * s2;
    (power / (n as f64 * n as f64)).max(0.0)
}

fn preview_names(names: &[String]) -> String {
    if names.len() <= 4 {
        names.join(", ")
    } else {
        format!("{}, +{} more", names[..3].join(", "), names.len() - 3)
    }
}

/// Analyze sampled chunks (from [`sample_source`] or synthetic tests) and return a [`QcReport`].
pub fn analyze_samples(
    channels: &[QcChannelMeta],
    chunks:   &[Vec<Vec<f32>>],
    ctx:      &QcContext,
) -> QcReport {
    let mut findings = Vec::new();
    let sfreq = ctx.sfreq as f64;
    let total_samples: usize = chunks.iter()
        .map(|w| w.first().map_or(0, Vec::len))
        .sum();
    let seconds_sampled = if sfreq > 0.0 { total_samples as f64 / sfreq } else { 0.0 };

    // 1. Nyquist upsampling check (metadata-only, works even if chunks is empty).
    if let Some(target) = ctx.target_sfreq {
        if ctx.sfreq.is_finite() && ctx.sfreq > 0.0 && ctx.sfreq + 1e-3 < target {
            findings.push(QcFinding {
                severity: QcSeverity::Info,
                code:     "nyquist_upsample",
                title:    format!("Auto-upsample on run ({} → {} Hz)", ctx.sfreq, target),
                detail:   format!(
                    "Handled automatically without altering your file. Recording Nyquist is {:.1} Hz, so frequencies above {:.1} Hz are not present in the source signal (no action needed).",
                    ctx.sfreq * 0.5,
                    ctx.sfreq * 0.5,
                ),
                action:   None,
            });
        }
    }

    if chunks.is_empty() || channels.is_empty() {
        return QcReport { windows_sampled: chunks.len(), seconds_sampled, findings };
    }

    let n_ch = channels.len();
    let mut non_finite_ch: Vec<String> = Vec::new();
    let mut non_finite_total = 0usize;
    let mut finite_total_all = 0usize;
    let mut flat_ch: Vec<String> = Vec::new();
    let mut clipped_ch: Vec<String> = Vec::new();

    // Per-kind median chunk RMS across non-flat channels (in recording units after `ch.scale`).
    let mut kind_rms: [(ChannelKind, Vec<f64>); 4] = [
        (ChannelKind::Eeg, Vec::new()),
        (ChannelKind::Eog, Vec::new()),
        (ChannelKind::Ecg, Vec::new()),
        (ChannelKind::Emg, Vec::new()),
    ];
    let mut mains50_ratios: Vec<f64> = Vec::new();
    let mut mains60_ratios: Vec<f64> = Vec::new();

    for (ci, ch) in channels.iter().enumerate() {
        let scale = if ch.scale.is_finite() && ch.scale != 0.0 { ch.scale } else { 1.0 };
        let mut nf_count = 0usize;
        let mut fin_count = 0usize;
        let mut gmin = f64::INFINITY;
        let mut gmax = f64::NEG_INFINITY;
        let mut zero_diffs = 0usize;
        let mut total_diffs = 0usize;
        let mut chunk_stds: Vec<f64> = Vec::new();
        let mut chunk_rms: Vec<f64> = Vec::new();
        let mut scaled_chunks: Vec<Vec<f64>> = Vec::with_capacity(chunks.len());

        for w in chunks {
            let Some(raw) = w.get(ci) else { continue };
            let mut fin: Vec<f64> = Vec::with_capacity(raw.len());
            let mut prev: Option<f64> = None;
            for &v in raw {
                if v.is_finite() {
                    let sv = v as f64 * scale;
                    if sv < gmin { gmin = sv; }
                    if sv > gmax { gmax = sv; }
                    if let Some(p) = prev {
                        total_diffs += 1;
                        if (sv - p).abs() <= 1e-12 { zero_diffs += 1; }
                    }
                    prev = Some(sv);
                    fin.push(sv);
                } else {
                    nf_count += 1;
                    prev = None;
                }
            }
            fin_count += fin.len();
            if fin.len() >= 2 {
                let mean = fin.iter().sum::<f64>() / fin.len() as f64;
                let var = fin.iter().map(|&x| { let d = x - mean; d * d }).sum::<f64>() / fin.len() as f64;
                let std = var.sqrt();
                chunk_stds.push(std);
                chunk_rms.push(std); // AC RMS (DC-removed) is robust against electrode DC offset
            }
            scaled_chunks.push(fin);
        }

        non_finite_total += nf_count;
        finite_total_all += fin_count;
        if nf_count > 0 {
            non_finite_ch.push(ch.name.clone());
        }
        if fin_count == 0 {
            continue;
        }

        let span = gmax - gmin;
        let med_std = median_f64(&mut chunk_stds).unwrap_or(0.0);
        let is_flat = span < 1e-9
            || med_std < 1e-9
            || (total_diffs >= 64 && (zero_diffs as f64 / total_diffs as f64) >= 0.90);
        if is_flat {
            flat_ch.push(ch.name.clone());
            continue;
        }

        // Rail clipping: >= 5% of finite samples pinned to global min or max.
        if fin_count >= 64 {
            let tol = (span * 1e-5).max(1e-12);
            let mut at_rail = 0usize;
            for fin in &scaled_chunks {
                for &v in fin {
                    if (v - gmin).abs() <= tol || (gmax - v).abs() <= tol {
                        at_rail += 1;
                    }
                }
            }
            if (at_rail as f64 / fin_count as f64) >= 0.05 {
                clipped_ch.push(ch.name.clone());
            }
        }

        if let Some(med_rms) = median_f64(&mut chunk_rms) {
            if let Some((_, bucket)) = kind_rms.iter_mut().find(|(k, _)| *k == ch.kind) {
                bucket.push(med_rms);
            }
        }

        // 50 / 60 Hz mains peak ratio on non-flat EEG chunks.
        if ch.kind == ChannelKind::Eeg && sfreq >= 130.0 {
            for fin in &scaled_chunks {
                if fin.len() < 128 { continue; }
                let mean = fin.iter().sum::<f64>() / fin.len() as f64;
                let centered: Vec<f64> = fin.iter().map(|&x| x - mean).collect();
                let p50 = goertzel_power(&centered, sfreq, 50.0);
                let mut ref50 = [
                    goertzel_power(&centered, sfreq, 44.0),
                    goertzel_power(&centered, sfreq, 46.0),
                    goertzel_power(&centered, sfreq, 54.0),
                    goertzel_power(&centered, sfreq, 56.0),
                ];
                if let Some(bg50) = median_f64(&mut ref50) {
                    if bg50 > 1e-24 { mains50_ratios.push(p50 / bg50); }
                }
                let p60 = goertzel_power(&centered, sfreq, 60.0);
                let mut ref60 = [
                    goertzel_power(&centered, sfreq, 54.0),
                    goertzel_power(&centered, sfreq, 56.0),
                    goertzel_power(&centered, sfreq, 64.0),
                    goertzel_power(&centered, sfreq, 66.0),
                ];
                if let Some(bg60) = median_f64(&mut ref60) {
                    if bg60 > 1e-24 { mains60_ratios.push(p60 / bg60); }
                }
            }
        }
    }

    // 2. Non-finite samples.
    if non_finite_total > 0 {
        let pct = non_finite_total as f64 * 100.0 / (non_finite_total + finite_total_all).max(1) as f64;
        findings.push(QcFinding {
            severity: QcSeverity::Warn,
            code:     "non_finite",
            title:    format!("Non-finite samples in {} channel(s)", non_finite_ch.len()),
            detail:   format!(
                "{non_finite_total} NaN/Inf sample(s) ({pct:.2}% of sampled data) in {}.",
                preview_names(&non_finite_ch),
            ),
            action:   None,
        });
    }

    // 3. Flatlines.
    if !flat_ch.is_empty() {
        findings.push(QcFinding {
            severity: QcSeverity::Warn,
            code:     "flatline",
            title:    format!("{} flat / dead channel(s)", flat_ch.len()),
            detail:   format!("Near-zero variance in {}.", preview_names(&flat_ch)),
            action:   None,
        });
    }

    // 4. Rail clipping.
    if !clipped_ch.is_empty() {
        findings.push(QcFinding {
            severity: QcSeverity::Warn,
            code:     "clipping",
            title:    format!("Rail clipping in {} channel(s)", clipped_ch.len()),
            detail:   format!("≥ 5% of sampled points pinned at min/max in {}.", preview_names(&clipped_ch)),
            action:   None,
        });
    }

    // 5. Amplitude plausibility (skipped if signal is already normalized, e.g. Z-scored baked tab).
    if !ctx.already_normalized {
        let target_unit = ctx.expected_unit.as_deref().unwrap_or("uV");
        let uv_to_target = voltage_unit_scale("uV", target_unit).unwrap_or(1.0);
        // Convert measured RMS into µV-equivalent relative to `target_unit` for uniform bands.
        let to_uv_equiv = 1.0 / uv_to_target;

        for (kind, mut bucket) in kind_rms {
            let Some(med_rms) = median_f64(&mut bucket) else { continue };
            let rms_uv = med_rms * to_uv_equiv;
            match kind {
                ChannelKind::Eeg => {
                    if (1e-7..5e-4).contains(&rms_uv) {
                        findings.push(QcFinding {
                            severity: QcSeverity::Warn,
                            code:     "amplitude_scale",
                            title:    format!("EEG RMS is {med_rms:.2e} (looks like V, expected {target_unit})"),
                            detail:   "Typical scalp EEG AC RMS is ~5–150 µV. Scaling by ×1e6 converts V → µV.".into(),
                            action:   Some(QcAction::ScaleKind { kind: ChannelKind::Eeg, factor: 1_000_000.0 }),
                        });
                    } else if (5e-4..0.5).contains(&rms_uv) {
                        findings.push(QcFinding {
                            severity: QcSeverity::Warn,
                            code:     "amplitude_scale",
                            title:    format!("EEG RMS is {med_rms:.4} (looks like mV, expected {target_unit})"),
                            detail:   "Typical scalp EEG AC RMS is ~5–150 µV. Scaling by ×1000 converts mV → µV.".into(),
                            action:   Some(QcAction::ScaleKind { kind: ChannelKind::Eeg, factor: 1_000.0 }),
                        });
                    } else if rms_uv > 50_000.0 {
                        findings.push(QcFinding {
                            severity: QcSeverity::Warn,
                            code:     "amplitude_scale",
                            title:    format!("EEG RMS is {med_rms:.0} (unusually large for {target_unit})"),
                            detail:   "Typical scalp EEG AC RMS is ~5–150 µV; data may be over-scaled by ×1000.".into(),
                            action:   Some(QcAction::ScaleKind { kind: ChannelKind::Eeg, factor: 0.001 }),
                        });
                    } else if rms_uv > 5_000.0 {
                        findings.push(QcFinding {
                            severity: QcSeverity::Warn,
                            code:     "amplitude_scale",
                            title:    format!("EEG RMS is {med_rms:.0} (high for {target_unit})"),
                            detail:   "Check channel units or high-amplitude artifacts before scoring.".into(),
                            action:   None,
                        });
                    }
                }
                ChannelKind::Ecg => {
                    if (1e-6..5e-3).contains(&rms_uv) {
                        findings.push(QcFinding {
                            severity: QcSeverity::Warn,
                            code:     "amplitude_scale",
                            title:    format!("ECG RMS is {med_rms:.2e} (looks like V, expected {target_unit})"),
                            detail:   "Typical surface ECG AC RMS is ~50–1500 µV.".into(),
                            action:   Some(QcAction::ScaleKind { kind: ChannelKind::Ecg, factor: 1_000_000.0 }),
                        });
                    } else if (5e-3..5.0).contains(&rms_uv) {
                        findings.push(QcFinding {
                            severity: QcSeverity::Warn,
                            code:     "amplitude_scale",
                            title:    format!("ECG RMS is {med_rms:.4} (looks like mV, expected {target_unit})"),
                            detail:   "Typical surface ECG AC RMS is ~50–1500 µV.".into(),
                            action:   Some(QcAction::ScaleKind { kind: ChannelKind::Ecg, factor: 1_000.0 }),
                        });
                    } else if rms_uv > 100_000.0 {
                        findings.push(QcFinding {
                            severity: QcSeverity::Warn,
                            code:     "amplitude_scale",
                            title:    format!("ECG RMS is {med_rms:.0} (unusually large for {target_unit})"),
                            detail:   "Verify ECG channel scaling before scoring.".into(),
                            action:   None,
                        });
                    }
                }
                ChannelKind::Eog => {
                    if !(0.5..=20_000.0).contains(&rms_uv) {
                        findings.push(QcFinding {
                            severity: QcSeverity::Warn,
                            code:     "amplitude_scale",
                            title:    format!("EOG RMS is {med_rms:.3} (unusual for {target_unit})"),
                            detail:   "Verify EOG channel units.".into(),
                            action:   None,
                        });
                    }
                }
                ChannelKind::Emg => {
                    if !(0.1..=20_000.0).contains(&rms_uv) {
                        findings.push(QcFinding {
                            severity: QcSeverity::Warn,
                            code:     "amplitude_scale",
                            title:    format!("EMG RMS is {med_rms:.3} (unusual for {target_unit})"),
                            detail:   "Verify EMG channel units.".into(),
                            action:   None,
                        });
                    }
                }
                _ => {}
            }
        }
    }

    // 6. 50 / 60 Hz mains peak detection (skipped if already notched at that frequency).
    let r50 = median_f64(&mut mains50_ratios).unwrap_or(0.0);
    let r60 = median_f64(&mut mains60_ratios).unwrap_or(0.0);
    let already_notched = |f: f64| ctx.notches_hz.iter().any(|&n| (n - f).abs() <= 1.0);
    let detected_mains = if r50 > 12.0 && r50 >= r60 * 1.25 && !already_notched(50.0) {
        Some((50.0, r50))
    } else if r60 > 12.0 && r60 > r50 * 1.25 && !already_notched(60.0) {
        Some((60.0, r60))
    } else {
        None
    };
    if let Some((freq, ratio)) = detected_mains {
        let db = 10.0 * ratio.log10();
        let mismatch = ctx.mains_hz.filter(|&m| (m - freq).abs() > 2.0)
            .map(|m| format!(" (declared mains is {m:.0} Hz)")).unwrap_or_default();
        findings.push(QcFinding {
            severity: QcSeverity::Warn,
            code:     "mains_peak",
            title:    format!("Strong {freq:.0} Hz mains interference (+{db:.0} dB){mismatch}"),
            detail:   format!("Consider applying a {freq:.0} Hz notch filter or ZapLine if this model expects line-free EEG."),
            action:   None,
        });
    }

    let _ = n_ch;
    QcReport { windows_sampled: chunks.len(), seconds_sampled, findings }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meta(name: &str, kind: ChannelKind) -> QcChannelMeta {
        QcChannelMeta { name: name.into(), kind, unit: "uV".into(), unit_declared: true, scale: 1.0 }
    }

    fn base_ctx(sfreq: f32) -> QcContext {
        QcContext {
            sfreq,
            target_sfreq:       None,
            expected_unit:      Some("uV".into()),
            mains_hz:           Some(50.0),
            notches_hz:         Vec::new(),
            already_normalized: false,
        }
    }

    fn eeg_sine(n: usize, sfreq: f32, amp: f32, freq: f32) -> Vec<f32> {
        (0..n).map(|i| amp * (2.0 * std::f32::consts::PI * freq * i as f32 / sfreq).sin()).collect()
    }

    #[test]
    fn flags_mv_and_v_amplitude_with_scale_action_and_clears_when_normalized() {
        let ch = [meta("Fp1", ChannelKind::Eeg)];
        // 0.03 mV amplitude (RMS ~0.021) → looks like mV → suggests ×1000.
        let mv_chunk = vec![vec![eeg_sine(512, 256.0, 0.03, 10.0)]];
        let rep = analyze_samples(&ch, &mv_chunk, &base_ctx(256.0));
        let f = rep.findings.iter().find(|f| f.code == "amplitude_scale").expect("mV warning");
        assert_eq!(f.action, Some(QcAction::ScaleKind { kind: ChannelKind::Eeg, factor: 1_000.0 }));

        // 3e-5 V amplitude → looks like V → suggests ×1e6.
        let v_chunk = vec![vec![eeg_sine(512, 256.0, 3e-5, 10.0)]];
        let rep_v = analyze_samples(&ch, &v_chunk, &base_ctx(256.0));
        let fv = rep_v.findings.iter().find(|f| f.code == "amplitude_scale").expect("V warning");
        assert_eq!(fv.action, Some(QcAction::ScaleKind { kind: ChannelKind::Eeg, factor: 1_000_000.0 }));

        // Already normalized → no false-positive amplitude_scale warning!
        let mut norm_ctx = base_ctx(256.0);
        norm_ctx.already_normalized = true;
        let rep_n = analyze_samples(&ch, &mv_chunk, &norm_ctx);
        assert!(rep_n.findings.iter().all(|f| f.code != "amplitude_scale"));
    }

    #[test]
    fn flags_flatline_clipping_nan_mains_and_nyquist() {
        let chs = [
            meta("Fp1", ChannelKind::Eeg),
            meta("Fp2", ChannelKind::Eeg),
            meta("C3",  ChannelKind::Eeg),
            meta("C4",  ChannelKind::Eeg),
        ];
        // Fp1: flatline; Fp2: clipped sine; C3: NaN burst; C4: clean 10 Hz + strong 50 Hz mains.
        let n = 512usize;
        let sf = 256.0_f32;
        let flat = vec![5.0_f32; n];
        let clipped: Vec<f32> = eeg_sine(n, sf, 100.0, 6.0).into_iter().map(|v| v.clamp(-50.0, 50.0)).collect();
        let mut with_nan: Vec<f32> = (0..n).map(|i| {
            let t = i as f32 / sf;
            30.0 * (2.0 * std::f32::consts::PI * 10.0 * t).sin()
                + 40.0 * (2.0 * std::f32::consts::PI * 50.0 * t).sin()
        }).collect();
        with_nan[10] = f32::NAN;
        let with_mains: Vec<f32> = (0..n).map(|i| {
            let t = i as f32 / sf;
            15.0 * (2.0 * std::f32::consts::PI * 10.0 * t).sin()
                + 40.0 * (2.0 * std::f32::consts::PI * 50.0 * t).sin()
        }).collect();

        let chunks = vec![vec![flat, clipped, with_nan, with_mains]];
        let mut ctx = base_ctx(sf);
        ctx.target_sfreq = Some(512.0); // triggers nyquist_upsample
        let rep = analyze_samples(&chs, &chunks, &ctx);
        let codes: Vec<&str> = rep.findings.iter().map(|f| f.code).collect();
        assert!(codes.contains(&"flatline"), "{codes:?}");
        assert!(codes.contains(&"clipping"), "{codes:?}");
        assert!(codes.contains(&"non_finite"), "{codes:?}");
        assert!(codes.contains(&"mains_peak"), "{codes:?}");
        assert!(codes.contains(&"nyquist_upsample"), "{codes:?}");

        // Already notched at 50 Hz → mains_peak is suppressed.
        ctx.notches_hz = vec![50.0];
        let rep2 = analyze_samples(&chs, &chunks, &ctx);
        assert!(rep2.findings.iter().all(|f| f.code != "mains_peak"));
    }

    #[test]
    fn sample_source_reads_bounded_windows_without_full_export() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        struct CountingSrc {
            names: Vec<String>,
            sf:    f32,
            n:     usize,
            reads: AtomicUsize,
        }
        impl crate::io::SignalSource for CountingSrc {
            fn duration_s(&self) -> f64 { self.n as f64 / self.sf as f64 }
            fn sfreq(&self) -> f32 { self.sf }
            fn channel_names(&self) -> &[String] { &self.names }
            fn format(&self) -> &'static str { "TEST" }
            fn start_time(&self) -> Option<String> { None }
            fn n_samples(&self) -> usize { self.n }
            fn read_raw(&self, i0: usize, i1: usize) -> Vec<Vec<f32>> {
                self.reads.fetch_add(i1 - i0, Ordering::Relaxed);
                vec![vec![10.0_f32; i1 - i0]]
            }
            fn window_bytes(&self, _: f64, _: f64) -> usize { 0 }
            fn decode_view_fast(&self, _: f64, _: f64, _: usize, _: Option<f64>) -> crate::data::PlotCache {
                unimplemented!()
            }
        }
        let src = CountingSrc { names: vec!["Fp1".into()], sf: 200.0, n: 200 * 600, reads: AtomicUsize::new(0) };
        let (chunks, secs) = sample_source(&src, QC_WINDOWS, QC_WIN_S);
        assert_eq!(chunks.len(), QC_WINDOWS);
        assert!((secs - 32.0).abs() < 1e-3);
        assert_eq!(src.reads.load(Ordering::Relaxed), 8 * 800);
        assert!(src.reads.load(Ordering::Relaxed) < src.n / 10);
    }
}
