//! One busy indicator for every background job.
//!
//! All long-running work in the app (file load, overview, window decode, ASR,
//! ICA, spectrum / spectrogram / ERP / topomap, export, dataset scan) runs on the
//! same `Option<Receiver>` = busy contract.  This is the single widget that
//! renders that state — a spinner plus status text, and an optional percentage —
//! so no call site hand-rolls its own `egui::Spinner` + label + `request_repaint`.

use eframe::egui;
use crate::ui::theme;

/// A loading indicator.  Build with [`Busy::new`], optionally attach a percentage
/// with [`Busy::with_progress`], then render [`inline`](Busy::inline) (toolbars /
/// list rows) or [`centered`](Busy::centered) (panes / placeholders).
pub(crate) struct Busy<'a> {
    label:    &'a str,
    progress: Option<u32>,
}

impl<'a> Busy<'a> {
    pub(crate) fn new(label: &'a str) -> Self {
        Self { label, progress: None }
    }

    /// Attach a 0–100 completion percentage (only ASR reports one today); `None`
    /// leaves the indicator progress-less.
    pub(crate) fn with_progress(mut self, pct: Option<u32>) -> Self {
        self.progress = pct;
        self
    }

    /// Status text: `"{label}… {p}%"` when a percentage is set, else `"{label}…"`.
    fn text(&self) -> String {
        match self.progress {
            Some(p) => format!("{}… {}%", self.label, p.min(100)),
            None    => format!("{}…", self.label),
        }
    }

    /// Small inline spinner laid out in the current row, optionally followed by the
    /// status text — for toolbars, list rows, and the ASR popup.  Keeps the frame
    /// loop alive so the spinner animates.
    pub(crate) fn inline(&self, ui: &mut egui::Ui, size: f32, show_label: bool) {
        ui.add(egui::Spinner::new().size(size));
        if show_label {
            ui.label(self.text());
        }
        ui.ctx().request_repaint();
    }

    /// Spinner stacked over muted status text, centred in `rect` — the pane /
    /// placeholder form.  Keeps animating.
    pub(crate) fn centered(&self, ui: &mut egui::Ui, rect: egui::Rect) {
        const SZ:  f32 = 20.0;
        const GAP: f32 = 8.0;
        let c = rect.center();
        ui.put(
            egui::Rect::from_center_size(egui::pos2(c.x, c.y - (SZ + GAP) * 0.5), egui::vec2(SZ, SZ)),
            egui::Spinner::new().size(SZ),
        );
        ui.painter().text(
            egui::pos2(c.x, c.y + (SZ + GAP) * 0.5),
            egui::Align2::CENTER_CENTER,
            self.text(),
            egui::FontId::proportional(theme::text::BODY),
            theme::text_muted(),
        );
        ui.ctx().request_repaint();
    }

    /// [`centered`](Busy::centered) that also lets the (otherwise empty) pane take
    /// focus on click — returns whether the area was clicked.  Mirrors the analysis
    /// panes' `note_focus`.
    pub(crate) fn centered_focus(&self, ui: &mut egui::Ui, rect: egui::Rect) -> bool {
        let resp = ui.interact(rect, ui.id().with("busy_note"), egui::Sense::click());
        self.centered(ui, rect);
        resp.clicked()
    }
}
