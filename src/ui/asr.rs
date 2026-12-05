//! ASR (Artifact Subspace Reconstruction) section — enable continuous artifact
//! cleaning, choose Euclidean ASR vs Riemannian rASR, set burst-rejection cutoff
//! (with Chang et al. 2020 presets), configure automatic clean-window vs manual
//! calibration reference, and inspect post-cleaning QC diagnostics.

use eframe::egui;
use super::theme::{self, UiExt};

/// The full ASR settings the user chose this frame (emitted on any change).
#[derive(Clone, Copy)]
pub struct AsrSettings {
    pub enabled:       bool,
    pub cutoff:        f64,
    pub calib_len_s:   f64,
    /// `None` = automatic EEGLAB `clean_windows`; `Some` = manual start (seconds).
    pub calib_start_s: Option<f64>,
    /// Covariance geometry (`Euclidean` ASR vs `Riemannian` rASR).
    pub metric:        crate::asr::AsrMetric,
}

/// Current ASR state handed to the section for display.
pub struct AsrView {
    pub enabled:       bool,
    pub cutoff:        f64,
    pub calib_len_s:   f64,
    pub calib_start_s: Option<f64>,
    pub metric:        crate::asr::AsrMetric,
    /// Recording length (seconds), to bound manual calibration controls.
    pub duration_s:    f64,
    /// Number of eligible good scalp-EEG channels.
    pub eeg_count:     usize,
    /// Number of flagged bad scalp-EEG channels excluded from ASR.
    pub bad_excluded:  usize,
    /// True when the focused document is a live stream (calibrated via live toolbar).
    pub is_live:       bool,
    /// A background ASR pass is in flight (decoupled from standalone ZapLine).
    pub computing:     bool,
    /// Current background progress (0–100).
    pub progress_pct:  u32,
    /// An ASR-cleaned buffer is ready and being served (overlay active).
    pub active:        bool,
    /// Diagnostic QC report from the completed ASR pass, if available.
    pub report:        Option<crate::asr::AsrReport>,
}

/// Working edit buffers, owned by the caller (kept across frames so a live drag
/// doesn't fight the committed value).
pub struct AsrBuffers<'a> {
    pub cutoff:      &'a mut f64,
    pub calib_len:   &'a mut f64,
    pub calib_start: &'a mut f64,
    pub calib_auto:  &'a mut bool,
}

/// User actions emitted this frame.
#[derive(Default)]
pub struct AsrResult {
    /// New settings when the user changed anything; `None` = no change.
    pub set: Option<AsrSettings>,
}

/// Render the ASR section into `ui`.
pub fn body(ui: &mut egui::Ui, view: AsrView, bufs: AsrBuffers<'_>) -> AsrResult {
    let mut res = AsrResult::default();
    let dur = view.duration_s.max(1.0);
    let calib_min = 5.0_f64.min(dur);
    let calib_max = dur.min(300.0).max(calib_min);

    if ui.memory(|m| m.focused().is_none()) && !ui.ctx().is_using_pointer() {
        *bufs.cutoff = view.cutoff;
        *bufs.calib_len = view.calib_len_s.clamp(calib_min, calib_max);
        *bufs.calib_auto = view.calib_start_s.is_none();
        if let Some(s) = view.calib_start_s { *bufs.calib_start = s; }
    }

    let settings = |bufs: &AsrBuffers, enabled: bool, metric: crate::asr::AsrMetric| AsrSettings {
        enabled,
        cutoff:        bufs.cutoff.clamp(3.0, 50.0),
        calib_len_s:   bufs.calib_len.clamp(calib_min, calib_max),
        calib_start_s: if *bufs.calib_auto { None } else { Some(bufs.calib_start.clamp(0.0, (dur - 1.0).max(0.0))) },
        metric,
    };

    egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
        let mut enabled = view.enabled;
        let metric = view.metric;
        if ui.checkbox(&mut enabled, "Enable ASR cleaning").changed() {
            res.set = Some(settings(&bufs, enabled, metric));
        }
        ui.add_space(theme::space::SM);

        // ── Metric (Euclidean ASR vs Riemannian rASR) ───────────────────────────
        ui.add_enabled_ui(enabled, |ui| {
            ui.horizontal(|ui| {
                ui.add_sized(
                    [theme::CAP_W, theme::CONTROL_H],
                    egui::Label::new(egui::RichText::new("Metric").color(theme::text_muted()).size(theme::text::BODY)).truncate(),
                );
                let cur = match metric {
                    crate::asr::AsrMetric::Euclidean  => 0,
                    crate::asr::AsrMetric::Riemannian => 1,
                };
                if let Some(i) = theme::segmented(ui, &["Euclidean", "rASR"], cur) {
                    let next = if i == 0 {
                        crate::asr::AsrMetric::Euclidean
                    } else {
                        crate::asr::AsrMetric::Riemannian
                    };
                    if next != metric {
                        res.set = Some(settings(&bufs, enabled, next));
                    }
                }
            });
        });
        let metric_hint = match metric {
            crate::asr::AsrMetric::Euclidean  => "Euclidean geometric median (Mullen et al. 2015)",
            crate::asr::AsrMetric::Riemannian => "SPD Riemannian geometric median (Blum et al. 2019)",
        };
        ui.faint_label(metric_hint);
        ui.add_space(theme::space::SM);

        // ── Cutoff presets + slider ─────────────────────────────────────────────
        ui.add_enabled_ui(enabled, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = theme::space::XS;
                for (val, label, tip) in [
                    (5.0,  "5 σ",  "Aggressive (5 σ) — strong burst removal; may attenuate cortical rhythms"),
                    (10.0, "10 σ", "Moderate (10 σ) — balanced burst rejection"),
                    (20.0, "20 σ", "Standard (20 σ) — EEGLAB / Chang et al. (2020) recommended default"),
                    (30.0, "30 σ", "Conservative (30 σ) — removes only large non-stationary artifacts"),
                ] {
                    let active = (*bufs.cutoff - val).abs() < 0.25;
                    if theme::chip_toggle(ui, label, active, None)
                        .on_hover_text(tip)
                        .clicked()
                    {
                        *bufs.cutoff = val;
                        res.set = Some(settings(&bufs, enabled, metric));
                    }
                }
            });
        });
        ui.add_space(theme::space::XS);
        let commit = ui.add_enabled_ui(enabled, |ui| {
            theme::tick_slider(ui, "Cutoff σ", &mut *bufs.cutoff, 3.0..=50.0, 0.2, " σ")
        }).inner;
        if enabled && commit {
            res.set = Some(settings(&bufs, enabled, metric));
        }
        ui.faint_label("Lower cutoff = more aggressive cleaning (20 σ standard)");
        ui.add_space(theme::space::MD);

        // ── Calibration reference ───────────────────────────────────────────────
        if view.is_live {
            theme::card(ui, |ui| {
                ui.muted_label("Live calibration");
                ui.add_space(theme::space::XS);
                ui.faint_label("Use Calibrate / Stop calibration in the live stream toolbar to bracket a clean baseline.");
            });
        } else {
            let auto = *bufs.calib_auto;
            theme::card(ui, |ui| {
                ui.add_enabled_ui(enabled, |ui| {
                    ui.muted_label("Calibration reference");
                    ui.add_space(theme::space::SM);

                    ui.horizontal(|ui| {
                        ui.add_sized(
                            [theme::CAP_W, theme::CONTROL_H],
                            egui::Label::new(egui::RichText::new("Source").color(theme::text_muted()).size(theme::text::BODY)).truncate(),
                        );
                        if let Some(i) = theme::segmented(ui, &["Auto", "Manual"], if auto { 0 } else { 1 }) {
                            *bufs.calib_auto = i == 0;
                            res.set = Some(settings(&bufs, enabled, metric));
                        }
                    });
                    ui.add_space(theme::space::XS);

                    if *bufs.calib_auto {
                        ui.faint_label("Automatically selects clean 1 s windows across the recording (EEGLAB clean_windows).");
                        if let Some(rep) = &view.report {
                            if let crate::asr::AsrCalibSummary::AutoClean { clean_s, surveyed_s } = rep.calib {
                                if surveyed_s > 0.0 {
                                    let pct = (100.0 * clean_s / surveyed_s).clamp(0.0, 100.0);
                                    ui.add_space(theme::space::XS);
                                    ui.mono_faint(format!("▸ {clean_s:.0}s / {surveyed_s:.0}s clean ref ({pct:.0}%)"));
                                }
                            }
                        }
                    } else {
                        let commit = theme::tick_slider(ui, "Start", &mut *bufs.calib_start, 0.0..=(dur - 1.0).max(0.0), 1.0, " s");
                        if enabled && commit {
                            res.set = Some(settings(&bufs, enabled, metric));
                        }
                        let commit = theme::tick_slider(ui, "Length", &mut *bufs.calib_len, calib_min..=calib_max, 1.0, " s");
                        if enabled && commit {
                            res.set = Some(settings(&bufs, enabled, metric));
                        }
                        ui.add_space(theme::space::XS);
                        let start = bufs.calib_start.clamp(0.0, (dur - 1.0).max(0.0));
                        let end = (start + *bufs.calib_len).min(dur).max((start + 1.0).min(dur));
                        ui.mono_faint(format!("▸ {start:.0}s–{end:.0}s  ·  {:.0}s window", end - start));
                    }
                });
            });
        }

        // ── QC status & post-cleaning summary ───────────────────────────────────
        if view.enabled && !view.is_live {
            ui.add_space(theme::space::MD);
            let paint_dot = |ui: &mut egui::Ui, col: egui::Color32| {
                let (rect, _) = ui.allocate_exact_size(egui::vec2(10.0, 12.0), egui::Sense::hover());
                ui.painter().circle_filled(rect.center(), 3.5, col);
            };
            if view.computing {
                theme::card(ui, |ui| {
                    ui.horizontal(|ui| {
                        paint_dot(ui, theme::warn());
                        ui.muted_label(format!("Computing ASR… {}%", view.progress_pct.min(100)));
                    });
                    if view.eeg_count > 0 {
                        let scope = if view.bad_excluded > 0 {
                            format!("{} scalp EEG · {} bad excluded", view.eeg_count, view.bad_excluded)
                        } else {
                            format!("{} scalp EEG", view.eeg_count)
                        };
                        ui.mono_faint(scope);
                    }
                });
            } else if let Some(rep) = &view.report {
                theme::card(ui, |ui| {
                    if !rep.calibrated {
                        ui.horizontal(|ui| {
                            paint_dot(ui, theme::warn());
                            let msg = rep.note.as_deref().unwrap_or("ASR calibration failed");
                            ui.label(egui::RichText::new(msg).color(theme::warn()).size(theme::text::BODY));
                        });
                    } else {
                        ui.horizontal_wrapped(|ui| {
                            paint_dot(ui, theme::accent());
                            let mut hdr = format!("Cleaned · {} scalp EEG", rep.n_eeg_cleaned);
                            if rep.n_excluded_bad > 0 {
                                hdr.push_str(&format!(" · {} bad excl.", rep.n_excluded_bad));
                            }
                            if rep.n_excluded_other > 0 {
                                hdr.push_str(&format!(" · {} non-EEG excl.", rep.n_excluded_other));
                            }
                            ui.muted_label(hdr);
                        });
                        ui.add_space(theme::space::XS);
                        let mod_pct = if rep.windows_total > 0 {
                            100.0 * rep.windows_modified as f64 / rep.windows_total as f64
                        } else {
                            0.0
                        };
                        ui.mono_faint(format!(
                            "Modified {mod_pct:.1}% ({}/{}) · Var retained {:.1}%",
                            rep.windows_modified, rep.windows_total, rep.var_retained_pct,
                        ));
                        if rep.var_retained_pct < 80.0 {
                            ui.add_space(theme::space::XS);
                            ui.label(
                                egui::RichText::new("Aggressive (<80% variance retained) — consider raising cutoff")
                                    .color(theme::warn())
                                    .size(theme::text::TICK),
                            );
                        } else if rep.windows_modified == 0 {
                            ui.add_space(theme::space::XS);
                            ui.faint_label(format!("No artifact bursts exceeded {:.0} σ", view.cutoff));
                        }
                    }
                });
            } else if view.active {
                ui.horizontal(|ui| {
                    paint_dot(ui, theme::accent());
                    ui.muted_label("Cleaned — overlay active");
                });
            }
        }
    });

    res
}
