//! Annotations window — lists the file's markers and (in this slice) edits them:
//! add, select, set onset / label / duration, delete.  Clicking a row also jumps
//! the plot to that onset.  The window is purely a view: it reports what the user
//! did via `AnnotationsResult`; the document applies it as an undoable commit.

use eframe::egui;
use egui_phosphor::regular as icon;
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

/// Render the annotations section into `ui`.
pub fn body(
    ui:       &mut egui::Ui,
    rows:     &[AnnRow<'_>],
    selected: Option<u64>,
    bufs:     EditBuffers<'_>,
) -> AnnotationsResult {
    let mut res = AnnotationsResult::default();
    let selected_row = selected.and_then(|id| rows.iter().position(|r| r.id == id));

    // ── Editor for the selected marker, pinned at the bottom (always visible) ─
    if let Some(idx) = selected_row {
        egui::TopBottomPanel::bottom("ann_editor")
            .frame(egui::Frame::none())
            .show_inside(ui, |ui| {
                ui.add_space(theme::space::SM);
                ui.separator();
                ui.add_space(theme::space::SM);
                editor(ui, &rows[idx], bufs, &mut res);
            });
    }

    // Build sorted unique event classes (matching `plot.rs`'s categorical color
    // order so each label's dot matches its top-ribbon color on the plot).
    let mut class_counts: Vec<(&str, usize)> = Vec::new();
    for r in rows {
        if r.text.is_empty() {
            continue;
        }
        if let Some((_, c)) = class_counts.iter_mut().find(|(l, _)| *l == r.text) {
            *c += 1;
        } else {
            class_counts.push((r.text, 1));
        }
    }
    class_counts.sort_by(|a, b| a.0.cmp(b.0));

    let filter_id = ui.id().with("ann_class_filter");
    let mut class_filter: Option<String> = ui.ctx().data(|d| d.get_temp::<Option<String>>(filter_id)).flatten();
    if let Some(ref flt) = class_filter {
        if !class_counts.iter().any(|(l, _)| *l == flt.as_str()) {
            class_filter = None;
            ui.ctx().data_mut(|d| d.insert_temp::<Option<String>>(filter_id, None));
        }
    }

    let shown_count = match &class_filter {
        Some(flt) => rows.iter().filter(|r| r.text == flt.as_str()).count(),
        None => rows.len(),
    };

    // ── Add row + class filter chips + scrollable marker list ────────────────
    egui::CentralPanel::default()
        .frame(egui::Frame::none())
        .show_inside(ui, |ui| {
            ui.horizontal(|ui| {
                if ui.button(format!("{}  Add marker", icon::PLUS)).clicked() {
                    res.add = true;
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let count_str = if class_filter.is_some() {
                        format!("{shown_count} / {} markers", rows.len())
                    } else {
                        format!("{} markers", rows.len())
                    };
                    ui.muted_label(count_str);
                });
            });

            if class_counts.len() >= 2 {
                ui.add_space(theme::space::XS);
                let mut changed = false;
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(4.0, 4.0);
                    let all_active = class_filter.is_none();
                    if ui
                        .selectable_label(all_active, egui::RichText::new(format!("All ({})", rows.len())).small())
                        .clicked()
                    {
                        class_filter = None;
                        changed = true;
                    }
                    for (cls_idx, &(lbl, count)) in class_counts.iter().enumerate() {
                        let col = theme::categorical(cls_idx);
                        let active = class_filter.as_deref() == Some(lbl);
                        let txt = format!("{lbl} ({count})");
                        let font = egui::FontId::proportional(theme::text::SMALL);
                        let galley = ui.painter().layout_no_wrap(
                            txt,
                            font,
                            if active { theme::text_primary() } else { theme::text_muted() },
                        );
                        let pad = egui::vec2(6.0, 3.0);
                        let dot_space = 11.0;
                        let size = egui::vec2(
                            galley.size().x + dot_space + pad.x * 2.0,
                            (galley.size().y + pad.y * 2.0).max(20.0),
                        );
                        let (rect, resp) = ui.allocate_exact_size(size, egui::Sense::click());
                        let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
                        if active {
                            ui.painter().rect_filled(rect, theme::RADIUS_SM, theme::accent_weak());
                        } else if resp.hovered() {
                            ui.painter().rect_filled(rect, theme::RADIUS_SM, theme::control_hover());
                        }
                        let cy = rect.center().y;
                        ui.painter().circle_filled(
                            egui::pos2(rect.left() + pad.x + 3.2, cy),
                            3.2,
                            col,
                        );
                        ui.painter().galley(
                            egui::pos2(rect.left() + pad.x + dot_space, cy - galley.size().y * 0.5),
                            galley,
                            if active { theme::text_primary() } else { theme::text_muted() },
                        );
                        if resp.clicked() {
                            class_filter = if active { None } else { Some(lbl.to_string()) };
                            changed = true;
                        }
                    }
                });
                if changed {
                    ui.ctx().data_mut(|d| d.insert_temp(filter_id, class_filter.clone()));
                }
            }
            ui.add_space(theme::space::SM);

            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                if rows.is_empty() {
                    ui.muted_label("No annotations — add one, or none in this file.");
                } else {
                    table(ui, rows, &class_counts, class_filter.as_deref(), selected, &mut res);
                }
            });
        });

    res
}

/// Full-width marker table; clicking a row selects + jumps.  Rows are painted
/// manually (rather than via `Grid`) so they span the dialog width.
fn table(
    ui:           &mut egui::Ui,
    rows:         &[AnnRow<'_>],
    class_counts: &[(&str, usize)],
    class_filter: Option<&str>,
    selected:     Option<u64>,
    res:          &mut AnnotationsResult,
) {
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
            egui::pos2(x, cy), egui::Align2::LEFT_CENTER, label, head.clone(), theme::text_muted(),
        );
    }

    let mut vis_idx = 0usize;
    for row in rows {
        if let Some(flt) = class_filter {
            if row.text != flt {
                continue;
            }
        }
        let (rect, resp) = ui.allocate_exact_size(
            egui::vec2(ui.available_width(), row_h),
            egui::Sense::click(),
        );
        let sel = selected == Some(row.id);
        if sel {
            ui.painter().rect_filled(rect, 2.0, theme::accent_weak());
        } else if resp.hovered() {
            ui.painter().rect_filled(rect, 2.0, theme::bg());
        } else if vis_idx % 2 == 1 {
            ui.painter().rect_filled(rect, 0.0, theme::panel());
        }
        vis_idx += 1;

        let p  = ui.painter();
        let cy = rect.center().y;
        let left = rect.left();
        p.text(egui::pos2(left + 4.0, cy), egui::Align2::LEFT_CENTER,
            format!("{:.2}s", row.onset_s), mono.clone(), theme::text_primary());
        if row.duration_s > 0.0 {
            p.text(egui::pos2(left + TIME_W, cy), egui::Align2::LEFT_CENTER,
                format!("{:.2}s", row.duration_s), mono.clone(), theme::text_muted());
        }
        // Class color dot + clipped label so long text doesn't overflow.
        let label_left = left + TIME_W + DUR_W;
        let text_left = if !row.text.is_empty() {
            let cls_idx = class_counts
                .binary_search_by(|(l, _)| (*l).cmp(row.text))
                .unwrap_or(0);
            p.circle_filled(egui::pos2(label_left + 4.0, cy), 3.2, theme::categorical(cls_idx));
            label_left + 12.0
        } else {
            label_left
        };
        let label_rect = egui::Rect::from_min_max(
            egui::pos2(text_left, rect.top()),
            rect.right_bottom(),
        );
        p.with_clip_rect(label_rect).text(
            egui::pos2(label_rect.left(), cy), egui::Align2::LEFT_CENTER,
            row.text, body.clone(), theme::text_primary(),
        );

        if resp.clicked() {
            res.select  = Some(row.id);
            res.jump_to = Some(row.onset_s);
        }
    }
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
                .button(egui::RichText::new(format!("{}  Delete", icon::TRASH)).color(theme::error()))
                .clicked()
            {
                res.delete = Some(row.id);
            }
        });
    });
}
