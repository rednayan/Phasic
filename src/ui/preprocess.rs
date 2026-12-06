//! Preprocess section — whole-recording signal preparation applied on export:
//! detrend, resample to a target rate, and/or scoped per-channel normalization.
//! Purely a view: it reports actions via `PreprocessResult`; the document applies
//! them as undoable commits.  Unlike filters/montage these do not change the
//! on-screen decode — they are baked in only when the file is exported (or fed to
//! a model).  Mirrors the filters section's shape.

use eframe::egui;
use egui_phosphor::regular as icon;
use super::theme::{self, UiExt};
use crate::dsp::{DetrendMode, FilterScope};

/// Common resample targets offered as one-click presets (Hz).
const PRESETS: [f32; 5] = [128.0, 200.0, 250.0, 256.0, 500.0];

/// Clamping presets offered after normalization (`None` = unclamped).
const CLAMPS: [(Option<f32>, &str); 5] = [
    (None,        "Off"),
    (Some(5.0),   "±5"),
    (Some(10.0),  "±10"),
    (Some(16.0),  "±16"),
    (Some(20.0),  "±20"),
];

/// Format a sample rate compactly (`200 Hz`, `128.5 Hz`).
fn fmt_hz(hz: f64) -> String {
    if (hz - hz.round()).abs() < 1e-3 {
        format!("{:.0} Hz", hz.round())
    } else if (hz * 10.0 - (hz * 10.0).round()).abs() < 1e-3 {
        format!("{hz:.1} Hz")
    } else {
        format!("{hz:.2} Hz")
    }
}

/// Current preprocessing state handed to the section for display.
pub struct PreprocessView {
    /// The recording's source sample rate (Hz), shown as context.
    pub source_hz:       f64,
    /// Active export detrend mode (`Off` / `Mean` / `Median` / `Linear`).
    pub detrend:         DetrendMode,
    /// Modality scope for export detrending.
    pub detrend_scope:   FilterScope,
    /// Active resample target (Hz), or `None` when resampling is off.
    pub resample_hz:     Option<f32>,
    /// Active per-channel normalization mode (`Off` / `Robust` / `ZScore`).
    pub normalize:       crate::io::Normalize,
    /// Modality scope for export normalization.
    pub normalize_scope: FilterScope,
    /// Symmetric post-normalization clamp (`None` = unclamped).
    pub normalize_clamp: Option<f32>,
}

/// Working edit buffer for the section, owned by the caller: the pending resample
/// rate (kept across frames so toggling the checkbox reuses the last value).
pub struct PreprocessBuffers<'a> {
    pub rate: &'a mut f64,
}

/// User actions emitted by the preprocess section this frame.
#[derive(Default)]
pub struct PreprocessResult {
    /// Change the detrend mode.
    pub set_detrend:         Option<DetrendMode>,
    /// Change the detrend modality scope.
    pub set_detrend_scope:   Option<FilterScope>,
    /// Set the resample target: `Some(None)` turns it off, `Some(Some(hz))` sets
    /// the rate.  `None` = no change this frame.
    pub set_resample:        Option<Option<f32>>,
    /// Change the normalization mode.
    pub set_normalize:       Option<crate::io::Normalize>,
    /// Change the normalization modality scope.
    pub set_normalize_scope: Option<FilterScope>,
    /// Change the post-normalization clamp bound (`Some(None)` = unclamped).
    pub set_normalize_clamp: Option<Option<f32>>,
    /// Open the Export confirmation modal.
    pub export:              bool,
}

/// Render the preprocess section into `ui`.
pub fn body(ui: &mut egui::Ui, view: PreprocessView, bufs: PreprocessBuffers<'_>) -> PreprocessResult {
    let mut res = PreprocessResult::default();
    let scopes = [
        (FilterScope::Eeg, "EEG"),
        (FilterScope::Exg, "ExG"),
        (FilterScope::All, "All"),
    ];
    let scope_labels: [&str; 3] = ["EEG", "ExG", "All"];

    // Scrolls when the section is dragged shorter than its content, so the
    // resizable panel honours the dragged height instead of growing to fit.
    egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
        ui.add_space(theme::space::XS);
        ui.muted_label(format!("Source rate · {}", fmt_hz(view.source_hz)));
        ui.add_space(theme::space::SM);

        // ── Detrend ─────────────────────────────────────────────────────────────
        ui.muted_label("Detrend")
            .on_hover_text("Remove per-channel DC offset or linear drift before filtering on export");
        let dmodes = [
            (DetrendMode::Off,    "Off"),
            (DetrendMode::Mean,   "Mean"),
            (DetrendMode::Median, "Median"),
            (DetrendMode::Linear, "Linear"),
        ];
        let dlabels: Vec<&str> = dmodes.iter().map(|(_, l)| *l).collect();
        let dsel = dmodes.iter().position(|(m, _)| *m == view.detrend).unwrap_or(0);
        if let Some(i) = theme::segmented(ui, &dlabels, dsel) {
            res.set_detrend = Some(dmodes[i].0);
        }
        if view.detrend.is_on() {
            ui.horizontal(|ui| {
                ui.muted_label("Scope");
                let ssel = scopes.iter().position(|(s, _)| *s == view.detrend_scope).unwrap_or(0);
                if let Some(i) = theme::segmented(ui, &scope_labels, ssel) {
                    res.set_detrend_scope = Some(scopes[i].0);
                }
            });
        }

        ui.add_space(theme::space::SM);
        ui.separator();
        ui.add_space(theme::space::SM);

        // ── Resample ────────────────────────────────────────────────────────────
        let mut on = view.resample_hz.is_some();
        ui.horizontal(|ui| {
            if ui.checkbox(&mut on, "Resample to").changed() {
                res.set_resample = Some(on.then_some((*bufs.rate).max(1.0) as f32));
            }
            let field = ui.add_enabled(
                on,
                egui::DragValue::new(bufs.rate).range(1.0..=100_000.0).suffix(" Hz").speed(1.0),
            );
            if on && (field.drag_stopped() || field.lost_focus()) {
                res.set_resample = Some(Some((*bufs.rate).max(1.0) as f32));
            }
        });

        // One-click presets (also flip resampling on), as a compact segmented switch.
        let sel = PRESETS.iter().position(|&hz| view.resample_hz == Some(hz));
        let labels: Vec<String> = PRESETS.iter().map(|h| format!("{h:.0}")).collect();
        let lref:   Vec<&str>   = labels.iter().map(String::as_str).collect();
        ui.horizontal(|ui| {
            if let Some(i) = theme::segmented(ui, &lref, sel.unwrap_or(usize::MAX)) {
                *bufs.rate = PRESETS[i] as f64;
                res.set_resample = Some(Some(PRESETS[i]));
            }
            ui.muted_label("Hz");
        });
        if view.resample_hz.is_some_and(|hz| (hz as f64) > view.source_hz + 0.5) {
            ui.label(egui::RichText::new(format!(
                "Upsamples from {} — does not add high-frequency detail",
                fmt_hz(view.source_hz)
            )).small().color(theme::warn()));
        }

        ui.add_space(theme::space::SM);
        ui.separator();
        ui.add_space(theme::space::SM);

        // ── Normalize ─────────────────────────────────────────────────────────────
        use crate::io::Normalize;
        ui.muted_label("Normalize")
            .on_hover_text("Standardizes selected channels to dimensionless units for model input (optional symmetric clamp)");
        let modes = [
            (Normalize::Off,    "Off",     "Keep original physical units"),
            (Normalize::Robust, "Robust",  "Per-channel (x − median) / IQR — robust to outliers"),
            (Normalize::ZScore, "Z-score", "Per-channel (x − mean) / SD — zero mean, unit variance"),
        ];
        let labels: Vec<&str> = modes.iter().map(|(_, l, _)| *l).collect();
        let sel = modes.iter().position(|(m, _, _)| *m == view.normalize).unwrap_or(0);
        if let Some(i) = theme::segmented(ui, &labels, sel) {
            res.set_normalize = Some(modes[i].0);
        }
        ui.muted_label(modes[sel].2);
        if view.normalize.is_on() {
            ui.horizontal(|ui| {
                ui.muted_label("Scope");
                let ssel = scopes.iter().position(|(s, _)| *s == view.normalize_scope).unwrap_or(1);
                if let Some(i) = theme::segmented(ui, &scope_labels, ssel) {
                    res.set_normalize_scope = Some(scopes[i].0);
                }
            });
            ui.horizontal(|ui| {
                ui.muted_label("Clamp");
                let clabels: Vec<&str> = CLAMPS.iter().map(|(_, l)| *l).collect();
                let csel = CLAMPS.iter().position(|(c, _)| match (c, view.normalize_clamp) {
                    (None, None) => true,
                    (Some(a), Some(b)) => (a - b).abs() < 1e-3,
                    _ => false,
                }).unwrap_or(usize::MAX);
                if let Some(i) = theme::segmented(ui, &clabels, csel) {
                    res.set_normalize_clamp = Some(CLAMPS[i].0);
                }
            });
        }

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
