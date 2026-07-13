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
}

/// Current ASR state handed to the section for display.
pub struct AsrView {
    pub enabled:       bool,
    pub cutoff:        f64,
    pub calib_len_s:   f64,
    pub calib_start_s: Option<f64>,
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
    if ui.memory(|m| m.focused().is_none()) {
        *bufs.cutoff = view.cutoff;
        *bufs.calib_len = view.calib_len_s;
        *bufs.calib_auto = view.calib_start_s.is_none();
        if let Some(s) = view.calib_start_s { *bufs.calib_start = s; }
    }

    let settings = |bufs: &AsrBuffers, enabled: bool| AsrSettings {
        enabled,
        cutoff:        bufs.cutoff.clamp(3.0, 50.0),
        calib_len_s:   bufs.calib_len.clamp(calib_min, dur),
        calib_start_s: if *bufs.calib_auto { None } else { Some(bufs.calib_start.clamp(0.0, dur)) },
    };

    let mut enabled = view.enabled;
    if ui.checkbox(&mut enabled, "Enable ASR cleaning").changed() {
        res.set = Some(settings(&bufs, enabled));
    }
    ui.add_space(theme::space::SM);

    // ── Cutoff ────────────────────────────────────────────────────────────────
    ui.horizontal(|ui| {
        ui.muted_label("Cutoff (σ)");
        let f = ui
            .add_enabled(enabled, egui::DragValue::new(bufs.cutoff).range(3.0..=50.0).speed(0.2))
            .on_hover_text("Burst-rejection threshold in standard deviations — lower removes more (3–5 aggressive, 20 conservative)");
        if enabled && (f.drag_stopped() || (f.changed() && !f.dragged())) {
            res.set = Some(settings(&bufs, enabled));
        }
    });
    ui.muted_label("Lower = more aggressive cleaning");
    ui.add_space(theme::space::SM);

    // ── Calibration window ──────────────────────────────────────────────────────
    ui.muted_label("Calibration window (clean reference)");
    ui.horizontal(|ui| {
        ui.muted_label("Length");
        let f = ui.add_enabled(
            enabled,
            egui::DragValue::new(bufs.calib_len).range(calib_min..=dur).speed(1.0).suffix(" s"),
        ).on_hover_text("Length of the clean segment ASR learns its baseline from");
        if enabled && (f.drag_stopped() || (f.changed() && !f.dragged())) {
            res.set = Some(settings(&bufs, enabled));
        }
    });
    ui.horizontal(|ui| {
        let mut auto = *bufs.calib_auto;
        if ui.add_enabled(enabled, egui::Checkbox::new(&mut auto, "Auto start (20% in)"))
            .on_hover_text("Start the calibration window 20% into the recording — usually past the settling transient")
            .changed()
        {
            *bufs.calib_auto = auto;
            res.set = Some(settings(&bufs, enabled));
        }
    });
    ui.horizontal(|ui| {
        ui.add_enabled_ui(enabled && !*bufs.calib_auto, |ui| {
            ui.muted_label("Start");
            let f = ui.add(
                egui::DragValue::new(bufs.calib_start).range(0.0..=(dur - 1.0).max(0.0)).speed(1.0).suffix(" s"),
            );
            if f.drag_stopped() || (f.changed() && !f.dragged()) {
                res.set = Some(settings(&bufs, enabled));
            }
        });
    });

    // Resolved window (mirrors AsrSpec::calib_range) so the user sees what's used.
    let start = if *bufs.calib_auto { dur * 0.2 } else { *bufs.calib_start }.clamp(0.0, (dur - 1.0).max(0.0));
    let end = (start + *bufs.calib_len).min(dur).max((start + 1.0).min(dur));
    ui.muted_label(format!("→ calibrates on {start:.0}s – {end:.0}s ({:.0}s)", end - start));
    ui.add_space(theme::space::SM);

    // ── Status + legend ─────────────────────────────────────────────────────────
    let status = if !view.enabled {
        "Off"
    } else if view.computing {
        "Computing ASR…"
    } else if view.active {
        "Cleaned — overlay active"
    } else {
        "Enabled"
    };
    ui.muted_label(status);
    ui.add_space(theme::space::XS);
    ui.horizontal(|ui| {
        ui.colored_label(theme::GHOST, "▬");
        ui.muted_label("original");
        ui.add_space(theme::space::SM);
        ui.colored_label(theme::ASR_CLEAN, "▬");
        ui.muted_label("ASR-cleaned");
    });

    res
}
