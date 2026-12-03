//! Preprocess section — whole-recording signal preparation applied on export:
//! resample to a target rate and/or robust per-channel normalization.  Purely a
//! view: it reports actions via `PreprocessResult`; the document applies them as
//! undoable commits.  Unlike filters/montage these do not change the on-screen
//! decode — they are baked in only when the file is exported (or fed to a model).
//! Mirrors the filters section's shape.

use eframe::egui;
use egui_phosphor::regular as icon;
use super::theme::{self, UiExt};

/// Common resample targets offered as one-click presets (Hz).
const PRESETS: [f32; 4] = [128.0, 200.0, 250.0, 256.0];

/// Current preprocessing state handed to the section for display.
pub struct PreprocessView {
    /// The recording's source sample rate (Hz), shown as context.
    pub source_hz:   f64,
    /// Active resample target (Hz), or `None` when resampling is off.
    pub resample_hz: Option<f32>,
    /// Active per-channel normalization mode (`Off` / `Robust` / `ZScore`).
    pub normalize:   crate::io::Normalize,
}

/// Working edit buffer for the section, owned by the caller: the pending resample
/// rate (kept across frames so toggling the checkbox reuses the last value).
pub struct PreprocessBuffers<'a> {
    pub rate: &'a mut f64,
}

/// User actions emitted by the preprocess section this frame.
#[derive(Default)]
pub struct PreprocessResult {
    /// Set the resample target: `Some(None)` turns it off, `Some(Some(hz))` sets
    /// the rate.  `None` = no change this frame.
    pub set_resample:  Option<Option<f32>>,
    /// Change the normalization mode.
    pub set_normalize: Option<crate::io::Normalize>,
    /// Open the Export confirmation modal.
    pub export:        bool,
}

/// Render the preprocess section into `ui`.
pub fn body(ui: &mut egui::Ui, view: PreprocessView, bufs: PreprocessBuffers<'_>) -> PreprocessResult {
    let mut res = PreprocessResult::default();

    // Scrolls when the section is dragged shorter than its content, so the
    // resizable panel honours the dragged height instead of growing to fit.
    egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
        ui.add_space(theme::space::XS);
        ui.muted_label(format!("Source rate · {:.0} Hz", view.source_hz));
        ui.add_space(theme::space::SM);

        // ── Resample ────────────────────────────────────────────────────────────
        let mut on = view.resample_hz.is_some();
        if let Some(hz) = view.resample_hz {
            *bufs.rate = hz as f64; // reflect the committed value into the buffer
        }
        ui.horizontal(|ui| {
            if ui.checkbox(&mut on, "Resample to").changed() {
                res.set_resample = Some(on.then_some(*bufs.rate as f32));
            }
            let field = ui.add_enabled(
                on,
                egui::DragValue::new(bufs.rate).range(1.0..=100_000.0).suffix(" Hz").speed(1.0),
            );
            if on && field.changed() {
                res.set_resample = Some(Some((*bufs.rate).max(1.0) as f32));
            }
        });

        // One-click presets (also flip resampling on), as a segmented switch.
        let sel = PRESETS.iter().position(|&hz| view.resample_hz == Some(hz));
        let labels: Vec<String> = PRESETS.iter().map(|h| format!("{h:.0} Hz")).collect();
        let lref:   Vec<&str>   = labels.iter().map(String::as_str).collect();
        if let Some(i) = theme::segmented(ui, &lref, sel.unwrap_or(usize::MAX)) {
            *bufs.rate = PRESETS[i] as f64;
            res.set_resample = Some(Some(PRESETS[i]));
        }
        if view.resample_hz.is_some_and(|hz| (hz as f64) > view.source_hz + 0.5) {
            ui.label(egui::RichText::new(format!(
                "Upsamples from {:.0} Hz — does not add high-frequency detail",
                view.source_hz
            )).small().color(theme::warn()));
        }

        ui.add_space(theme::space::SM);
        ui.separator();
        ui.add_space(theme::space::SM);

        // ── Normalize ─────────────────────────────────────────────────────────────
        use crate::io::Normalize;
        ui.muted_label("Normalize")
            .on_hover_text("Standardizes each channel to dimensionless units (clamped to ±16 for integer BDF export)");
        let modes = [
            (Normalize::Off,    "Off",     "Keep original physical units (µV)"),
            (Normalize::Robust, "Robust",  "Per-channel (x − median) / IQR — robust to outliers"),
            (Normalize::ZScore, "Z-score", "Per-channel (x − mean) / SD — zero mean, unit variance"),
        ];
        let labels: Vec<&str> = modes.iter().map(|(_, l, _)| *l).collect();
        let sel = modes.iter().position(|(m, _, _)| *m == view.normalize).unwrap_or(0);
        if let Some(i) = theme::segmented(ui, &labels, sel) {
            res.set_normalize = Some(modes[i].0);
        }
        ui.muted_label(modes[sel].2);

        ui.add_space(theme::space::MD);
        ui.muted_label("Applied on export.");
        ui.add_space(theme::space::XS);
        if ui.primary_button(format!("{}  Export…", icon::EXPORT))
            .on_hover_text("Review pipeline summary and export recording")
            .clicked()
        {
            res.export = true;
        }
    });

    res
}
