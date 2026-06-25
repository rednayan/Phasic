//! Annotations window — lists the file's markers and (in this slice) edits them:
//! add, select, set onset / label / duration, delete.  Clicking a row also jumps
//! the plot to that onset.  The window is purely a view: it reports what the user
//! did via `AnnotationsResult`; the document applies it as an undoable commit.

use eframe::egui;
use egui_phosphor::regular as icon;
use crate::format::format_time;
use super::theme::{self, UiExt};

/// One editable marker, as handed to the window for display.
pub struct AnnRow<'a> {
    pub id:         u64,
    pub onset_s:    f64,
    pub duration_s: f64,
    pub text:       &'a str,
}

/// Working edit buffers for the selected marker, owned by the caller and kept in
/// sync with the selection.
pub struct EditBuffers<'a> {
    pub onset:    &'a mut f64,
    pub label:    &'a mut String,
    pub duration: &'a mut f64,
}

/// User actions emitted by the annotations window this frame.
#[derive(Default)]
pub struct AnnotationsResult {
    /// Jump the plot to this onset (row clicked).
    pub jump_to:      Option<f64>,
    /// Select this marker (by id).
    pub select:       Option<u64>,
    /// Add a new marker (at the view start).
    pub add:          bool,
    /// Delete this marker.
    pub delete:       Option<u64>,
    /// Commit a new onset (seconds) for the selected marker.
    pub set_onset:    Option<(u64, f64)>,
    /// Commit a new label for the selected marker.
    pub set_text:     Option<(u64, String)>,
    /// Commit a new duration (seconds) for the selected marker.
    pub set_duration: Option<(u64, f64)>,
}

// Column widths for the marker table (label takes the remainder).
const TIME_W: f32 = 76.0;
const DUR_W:  f32 = 60.0;

/// Render the annotations window.
pub fn show(
    ctx:      &egui::Context,
    open:     &mut bool,
    rows:     &[AnnRow<'_>],
    selected: Option<u64>,
    bufs:     EditBuffers<'_>,
) -> AnnotationsResult {
    let mut res = AnnotationsResult::default();

    egui::Window::new("Annotations")
        .open(open)
        .collapsible(false)
        .resizable(true)
        .default_width(420.0)
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                if ui.button(format!("{}  Add marker", icon::PLUS)).clicked() {
                    res.add = true;
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.muted_label(format!("{} markers", rows.len()));
                });
            });
            ui.add_space(theme::space::SM);

            if rows.is_empty() {
                ui.muted_label("No annotations — add one, or none in this file.");
            } else {
                table(ui, rows, selected, &mut res);
            }

            // ── Editor for the selected marker ───────────────────────────────
            if let Some(id) = selected {
                if let Some(row) = rows.iter().find(|r| r.id == id) {
                    ui.add_space(theme::space::SM);
                    ui.separator();
                    ui.add_space(theme::space::SM);
                    editor(ui, row, bufs, &mut res);
                }
            }
        });

    res
}

/// Full-width marker table; clicking a row selects + jumps.  Rows are painted
/// manually (rather than via `Grid`) so they span the dialog width.
fn table(ui: &mut egui::Ui, rows: &[AnnRow<'_>], selected: Option<u64>, res: &mut AnnotationsResult) {
    let mono = egui::FontId::monospace(theme::text::SMALL);
    let body = egui::FontId::proportional(theme::text::BODY);
    let head = egui::FontId::proportional(theme::text::SMALL);
    let row_h = ui.spacing().interact_size.y.max(20.0);

    // Header row (full width).
    let (hrect, _) = ui.allocate_exact_size(
        egui::vec2(ui.available_width(), row_h * 0.9),
        egui::Sense::hover(),
    );
    let cy = hrect.center().y;
    for (label, x) in [("Time", hrect.left() + 4.0),
                       ("Dur",  hrect.left() + TIME_W),
                       ("Label", hrect.left() + TIME_W + DUR_W)] {
        ui.painter().text(
            egui::pos2(x, cy), egui::Align2::LEFT_CENTER, label, head.clone(), theme::TEXT_MUTED,
        );
    }

    egui::ScrollArea::vertical()
        .auto_shrink([false, false])
        .max_height(320.0)
        .show(ui, |ui| {
            for (idx, row) in rows.iter().enumerate() {
                let (rect, resp) = ui.allocate_exact_size(
                    egui::vec2(ui.available_width(), row_h),
                    egui::Sense::click(),
                );
                let sel = selected == Some(row.id);
                if sel {
                    ui.painter().rect_filled(rect, 2.0, theme::ACCENT_WEAK);
                } else if resp.hovered() {
                    ui.painter().rect_filled(rect, 2.0, theme::BG);
                } else if idx % 2 == 1 {
                    ui.painter().rect_filled(rect, 0.0, theme::PANEL);
                }

                let p  = ui.painter();
                let cy = rect.center().y;
                let left = rect.left();
                p.text(egui::pos2(left + 4.0, cy), egui::Align2::LEFT_CENTER,
                    format_time(row.onset_s), mono.clone(), theme::TEXT);
                if row.duration_s > 0.0 {
                    p.text(egui::pos2(left + TIME_W, cy), egui::Align2::LEFT_CENTER,
                        format!("{:.2}s", row.duration_s), mono.clone(), theme::TEXT_MUTED);
                }
                // Clip the label to its column so long text doesn't overflow.
                let label_rect = egui::Rect::from_min_max(
                    egui::pos2(left + TIME_W + DUR_W, rect.top()),
                    rect.right_bottom(),
                );
                p.with_clip_rect(label_rect).text(
                    egui::pos2(label_rect.left(), cy), egui::Align2::LEFT_CENTER,
                    row.text, body.clone(), theme::TEXT,
                );

                if resp.clicked() {
                    res.select  = Some(row.id);
                    res.jump_to = Some(row.onset_s);
                }
            }
        });
}

/// Onset / label / duration / delete controls for the selected marker.
fn editor(ui: &mut egui::Ui, row: &AnnRow<'_>, bufs: EditBuffers<'_>, res: &mut AnnotationsResult) {
    ui.horizontal(|ui| {
        ui.muted_label("Onset");
        let resp = ui.add(
            egui::DragValue::new(bufs.onset).speed(0.05).range(0.0..=f64::INFINITY).suffix(" s"),
        );
        if resp.drag_stopped() || resp.lost_focus() {
            res.set_onset = Some((row.id, *bufs.onset));
        }

        ui.add_space(theme::space::MD);
        ui.muted_label("Duration");
        let resp = ui.add(
            egui::DragValue::new(bufs.duration).speed(0.01).range(0.0..=f64::INFINITY).suffix(" s"),
        );
        if resp.drag_stopped() || resp.lost_focus() {
            res.set_duration = Some((row.id, *bufs.duration));
        }
    });

    ui.horizontal(|ui| {
        ui.muted_label("Label");
        let resp = ui.add(egui::TextEdit::singleline(bufs.label).desired_width(200.0));
        // Commit on focus loss (Enter also drops focus) — one undo step per edit.
        if resp.lost_focus() {
            res.set_text = Some((row.id, bufs.label.clone()));
        }

        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui
                .button(egui::RichText::new(format!("{}  Delete", icon::TRASH)).color(theme::ERROR))
                .clicked()
            {
                res.delete = Some(row.id);
            }
        });
    });
}
