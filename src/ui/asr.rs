//! ASR (Artifact Subspace Reconstruction) section — enable continuous artifact
//! cleaning, set its burst-rejection cutoff, and choose the clean *calibration
//! window* ASR learns its baseline from.  Purely a view: it reports the chosen
//! settings via `AsrResult`; the document applies them as an undoable commit that
//! (re)builds the cleaned signal in the background and overlays it on the dimmed
//! original.  Mirrors the preprocess/badchannels sections.

use eframe::egui;
use super::theme::{self, UiExt};

/// The full ASR settings the user chose this frame (emitted on any change).
#[derive(Clone, Copy)]
pub struct AsrSettings {
    pub enabled:       bool,
    pub cutoff:        f64,
    pub calib_len_s:   f64,
    /// `None` = auto (20% into the recording); `Some` = a manual start (seconds).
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
    /// Recording length (seconds), to bound the calibration controls + show the
    /// resolved window.
    pub duration_s:    f64,
    /// A background cleaning pass is in flight.
    pub computing:     bool,
    /// A cleaned buffer is ready and being served (overlay active).
    pub active:        bool,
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
    // Calibration-length floor, kept ≤ dur so a very short (or not-yet-measured)
    // recording can't invert the range/clamp and panic in `f64::clamp`.
    let calib_min = 5.0_f64.min(dur);

    // Reflect the committed values into the buffers when the user isn't editing, so
    // undo/redo and file switches are picked up without clobbering a live drag.
    // The tick sliders are custom click-and-drag widgets that never take keyboard
    // focus, so `is_using_pointer` (true mid-drag) is what actually protects a live
    // drag — without it the buffer resets every frame and the meter only updates on
    // release.
    if ui.memory(|m| m.focused().is_none()) && !ui.ctx().is_using_pointer() {
        *bufs.cutoff = view.cutoff;
        *bufs.calib_len = view.calib_len_s;
        *bufs.calib_auto = view.calib_start_s.is_none();
        if let Some(s) = view.calib_start_s { *bufs.calib_start = s; }
    }

    let settings = |bufs: &AsrBuffers, enabled: bool, metric: crate::asr::AsrMetric| AsrSettings {
        enabled,
        cutoff:        bufs.cutoff.clamp(3.0, 50.0),
        calib_len_s:   bufs.calib_len.clamp(calib_min, dur),
        calib_start_s: if *bufs.calib_auto { None } else { Some(bufs.calib_start.clamp(0.0, dur)) },
        metric,
    };

    // Scrolls when the section is dragged shorter than its content, so the
    // resizable panel honours the dragged height instead of growing to fit.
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
        ui.faint_label("rASR uses the SPD Riemannian geometric median (Blum et al. 2019)");
        ui.add_space(theme::space::SM);

        // ── Cutoff ──────────────────────────────────────────────────────────────
        let commit = ui.add_enabled_ui(enabled, |ui| {
            theme::tick_slider(ui, "Cutoff σ", &mut *bufs.cutoff, 3.0..=50.0, 0.2, " σ")
        }).inner;
        if enabled && commit {
            res.set = Some(settings(&bufs, enabled, metric));
        }
        ui.faint_label("Burst-rejection threshold — lower = more aggressive cleaning");
        ui.add_space(theme::space::MD);

        // ── Calibration reference (grouped sub-module) ─────────────────────────────
        // A bordered "instrument sub-module" holding everything about the clean
        // baseline window: how its start is chosen (Auto/Manual), its extent, and a
        // monospace readout of the resolved segment ASR actually learns from.
        let auto = *bufs.calib_auto;
        egui::Frame::none()
            .fill(theme::bg())
            .stroke(egui::Stroke::new(theme::BORDER_W, theme::border()))
            .rounding(theme::RADIUS)
            .inner_margin(egui::Margin::same(theme::space::MD))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.add_enabled_ui(enabled, |ui| {
                    ui.muted_label("Calibration reference");
                    ui.add_space(theme::space::SM);

                    // Source: where the clean window starts — Auto (20% in, usually
                    // past the settling transient) or a Manual start.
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

                    // Manual start (disabled under Auto), then the window length.
                    let commit = ui.add_enabled_ui(enabled && !*bufs.calib_auto, |ui| {
                        theme::tick_slider(ui, "Start", &mut *bufs.calib_start, 0.0..=(dur - 1.0).max(0.0), 1.0, " s")
                    }).inner;
                    if enabled && !*bufs.calib_auto && commit {
                        res.set = Some(settings(&bufs, enabled, metric));
                    }
                    let commit = theme::tick_slider(ui, "Length", &mut *bufs.calib_len, calib_min..=dur, 1.0, " s");
                    if enabled && commit {
                        res.set = Some(settings(&bufs, enabled, metric));
                    }

                    // Resolved window (mirrors AsrSpec::calib_range) so the user sees
                    // the exact segment used, as a monospace readout.
                    ui.add_space(theme::space::XS);
                    let start = if *bufs.calib_auto { dur * 0.2 } else { *bufs.calib_start }.clamp(0.0, (dur - 1.0).max(0.0));
                    let end = (start + *bufs.calib_len).min(dur).max((start + 1.0).min(dur));
                    ui.mono_faint(format!("▸ {start:.0}s–{end:.0}s  ·  {:.0}s window", end - start));
                });
            });
        ui.add_space(theme::space::MD);

        // ── Overlay state + legend ─────────────────────────────────────────────────
        // The header LED already carries Off/On/Busy; only surface the states it
        // can't distinguish — a cleaned buffer being served vs. still computing.
        let paint_dot = |ui: &mut egui::Ui, col: egui::Color32| {
            let (rect, _) = ui.allocate_exact_size(egui::vec2(10.0, 12.0), egui::Sense::hover());
            ui.painter().circle_filled(rect.center(), 3.5, col);
        };
        let paint_swatch = |ui: &mut egui::Ui, col: egui::Color32| {
            let (rect, _) = ui.allocate_exact_size(egui::vec2(14.0, 12.0), egui::Sense::hover());
            let cy = rect.center().y;
            ui.painter().line_segment(
                [egui::pos2(rect.left() + 1.0, cy), egui::pos2(rect.right() - 1.0, cy)],
                egui::Stroke::new(2.5, col),
            );
        };
        if view.enabled && view.computing {
            ui.horizontal(|ui| {
                paint_dot(ui, theme::warn());
                ui.muted_label("Computing ASR…");
            });
        } else if view.enabled && view.active {
            ui.horizontal(|ui| {
                paint_dot(ui, theme::accent());
                ui.muted_label("Cleaned — overlay active");
            });
        }
        ui.add_space(theme::space::XS);
        ui.horizontal(|ui| {
            paint_swatch(ui, theme::ghost());
            ui.muted_label("original");
            ui.add_space(theme::space::SM);
            paint_swatch(ui, theme::asr_clean());
            ui.muted_label("ASR-cleaned");
        });
    });

    res
}
