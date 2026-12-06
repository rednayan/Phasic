//! Crop window — lists the file's named keep-regions and edits them: add, select,
//! set start / end / name, delete.  Clicking a row jumps the plot to that region.
//! On export the kept regions are concatenated in time order.  Purely a view:
//! it reports actions via `CropResult`; the document applies them as undoable
//! commits.  Mirrors the annotations window.

use eframe::egui;
use egui_phosphor::regular as icon;
use super::theme::{self, UiExt};

/// One editable crop region, as handed to the window for display.
pub struct CropRow<'a> {
    pub id:      u64,
    pub start_s: f64,
    pub end_s:   f64,
    pub name:    &'a str,
}

/// Working edit buffers for the selected region, owned by the caller.
pub struct CropBuffers<'a> {
    pub name:  &'a mut String,
    pub start: &'a mut f64,
    pub end:   &'a mut f64,
}

/// User actions emitted by the crop window this frame.
#[derive(Default)]
pub struct CropResult {
    /// Jump the plot to this region's start (row clicked).
    pub jump_to:   Option<f64>,
    /// Select this region (by id).
    pub select:    Option<u64>,
    /// Add a new region (at the current view).
    pub add:       bool,
    /// Delete this region.
    pub delete:    Option<u64>,
    /// Commit a new start (seconds) for the selected region.
    pub set_start: Option<(u64, f64)>,
    /// Commit a new end (seconds) for the selected region.
    pub set_end:   Option<(u64, f64)>,
    /// Commit a new name for the selected region.
    pub set_name:  Option<(u64, String)>,
    /// Change the export mode: `true` = one file per region, `false` = concatenate.
    pub set_per_region: Option<bool>,
    /// Open the Export confirmation modal.
    pub export:    bool,
}

const TIME_W: f32 = 66.0;
const DUR_W:  f32 = 54.0;
const DEL_W:  f32 = 22.0;

fn fmt_crop_time(s: f64, duration: f64) -> String {
    let s = s.max(0.0);
    if duration >= 3600.0 {
        let total = s.floor() as u64;
        let h = total / 3600;
        let m = (total % 3600) / 60;
        let sec = total % 60;
        format!("{h}:{m:02}:{sec:02}")
    } else if duration >= 600.0 {
        let total = s.floor() as u64;
        let m = total / 60;
        let sec = s - (m * 60) as f64;
        format!("{m}:{sec:04.1}")
    } else {
        format!("{s:.2}s")
    }
}

fn fmt_dur(s: f64) -> String {
    let s = s.max(0.0);
    if s >= 3600.0 {
        let total = s.floor() as u64;
        let h = total / 3600;
        let m = (total % 3600) / 60;
        let sec = total % 60;
        format!("{h}:{m:02}:{sec:02}")
    } else if s >= 60.0 {
        let m = (s / 60.0).floor() as u64;
        let sec = s - (m * 60) as f64;
        format!("{m}:{sec:04.1}")
    } else {
        format!("{s:.2}s")
    }
}

fn merged_keep_duration(rows: &[CropRow<'_>]) -> f64 {
    let mut ranges: Vec<(f64, f64)> = rows
        .iter()
        .filter(|r| r.end_s > r.start_s)
        .map(|r| (r.start_s, r.end_s))
        .collect();
    ranges.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut merged: Vec<(f64, f64)> = Vec::with_capacity(ranges.len());
    for (s, e) in ranges {
        match merged.last_mut() {
            Some(last) if s <= last.1 => {
                if e > last.1 { last.1 = e; }
            }
            _ => merged.push((s, e)),
        }
    }
    merged.into_iter().map(|(s, e)| (e - s).max(0.0)).sum()
}

/// Render the crop section into `ui`.  `duration` bounds the number fields;
/// `per_region` is the current export mode (one file per region vs. concatenate).
pub fn body(
    ui:         &mut egui::Ui,
    rows:       &[CropRow<'_>],
    selected:   Option<u64>,
    duration:   f64,
    per_region: bool,
    bufs:       CropBuffers<'_>,
) -> CropResult {
    let mut res = CropResult::default();
    let selected_row = selected.and_then(|id| rows.iter().position(|r| r.id == id));

    // ── Editor + export options, pinned at the bottom (always visible) ───────
    if selected_row.is_some() || !rows.is_empty() {
        egui::TopBottomPanel::bottom("crop_editor")
            .frame(egui::Frame::none())
            .show_inside(ui, |ui| {
                ui.add_space(theme::space::SM);
                ui.separator();
                ui.add_space(theme::space::SM);

                if let Some(idx) = selected_row {
                    editor(ui, &rows[idx], duration, bufs, &mut res);
                    ui.add_space(theme::space::SM);
                }

                ui.label(egui::RichText::new("On export").strong());
                ui.add_space(theme::space::XS);
                let cur = if per_region { 1 } else { 0 };
                if let Some(i) = theme::segmented(ui, &["Concatenate", "1 file each"], cur) {
                    res.set_per_region = Some(i == 1);
                }
                ui.muted_label(if per_region {
                    "Write one separate file per kept region."
                } else {
                    "Join kept regions into one file."
                });
                ui.add_space(theme::space::XS);
                if ui.primary_button(format!("{}  Export…", icon::EXPORT))
                    .on_hover_text("Review pipeline summary and export recording")
                    .clicked()
                {
                    res.export = true;
                }
            });
    }

    // ── Add row + scrollable region list, filling the space above ────────────
    egui::CentralPanel::default()
        .frame(egui::Frame::none())
        .show_inside(ui, |ui| {
            ui.horizontal(|ui| {
                if ui.button(format!("{}  Add region", icon::PLUS)).clicked() {
                    res.add = true;
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if rows.is_empty() {
                        ui.muted_label("0 regions");
                    } else {
                        let raw_sum: f64 = rows
                            .iter()
                            .fold(0.0_f64, |acc, r| acc + (r.end_s - r.start_s).max(0.0));
                        let merged = merged_keep_duration(rows);
                        let overlap = !per_region && merged + 1e-3 < raw_sum;
                        let kept = if per_region { raw_sum } else { merged };
                        let noun = if rows.len() == 1 { "region" } else { "regions" };
                        let label = if overlap {
                            format!("{} {noun} · keep {} (merged)", rows.len(), fmt_dur(kept))
                        } else {
                            format!("{} {noun} · keep {}", rows.len(), fmt_dur(kept))
                        };
                        let resp = ui.muted_label(label);
                        if overlap {
                            resp.on_hover_text(format!(
                                "Overlapping regions are merged on Concatenate export (raw sum: {}, merged: {})",
                                fmt_dur(raw_sum), fmt_dur(merged)
                            ));
                        }
                    }
                });
            });
            ui.add_space(theme::space::SM);

            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                if rows.is_empty() {
                    ui.muted_label("No crop — whole recording exported.  Add a region, or \
                                    toggle Crop in the toolbar and drag on the plot.");
                } else {
                    table(ui, rows, selected, duration, &mut res);
                }
            });
        });

    res
}

/// Full-width region table; clicking a row selects + jumps to its start.
fn table(
    ui:       &mut egui::Ui,
    rows:     &[CropRow<'_>],
    selected: Option<u64>,
    duration: f64,
    res:      &mut CropResult,
) {
    let mono = egui::FontId::monospace(theme::text::SMALL);
    let body = egui::FontId::proportional(theme::text::BODY);
    let head = egui::FontId::proportional(theme::text::SMALL);
    let row_h = ui.spacing().interact_size.y.max(20.0);

    let (hrect, _) = ui.allocate_exact_size(
        egui::vec2(ui.available_width(), row_h * 0.9), egui::Sense::hover());
    let cy = hrect.center().y;
    for (label, x) in [("Start", hrect.left() + 4.0),
                       ("End",   hrect.left() + TIME_W),
                       ("Dur",   hrect.left() + TIME_W * 2.0),
                       ("Name",  hrect.left() + TIME_W * 2.0 + DUR_W)] {
        ui.painter().text(egui::pos2(x, cy), egui::Align2::LEFT_CENTER, label,
            head.clone(), theme::text_muted());
    }

    for (idx, row) in rows.iter().enumerate() {
        let (rect, _) = ui.allocate_exact_size(
            egui::vec2(ui.available_width(), row_h), egui::Sense::hover());
        let del_rect = egui::Rect::from_min_max(
            egui::pos2((rect.right() - DEL_W).max(rect.left()), rect.top()),
            rect.right_bottom(),
        );
        let row_rect = egui::Rect::from_min_max(
            rect.left_top(),
            egui::pos2(del_rect.left(), rect.bottom()),
        );
        let del_resp = ui.interact(del_rect, ui.id().with(("crop_del", row.id)), egui::Sense::click());
        let row_resp = ui.interact(row_rect, ui.id().with(("crop_row", row.id)), egui::Sense::click());

        let sel = selected == Some(row.id);
        let hovered = row_resp.hovered() || del_resp.hovered();
        if sel {
            ui.painter().rect_filled(rect, 2.0, theme::accent_weak());
        } else if hovered {
            ui.painter().rect_filled(rect, 2.0, theme::bg());
        } else if idx % 2 == 1 {
            ui.painter().rect_filled(rect, 0.0, theme::panel());
        }

        let p = ui.painter();
        let cy = rect.center().y;
        let left = rect.left();
        p.text(egui::pos2(left + 4.0, cy), egui::Align2::LEFT_CENTER,
            fmt_crop_time(row.start_s, duration), mono.clone(), theme::text_primary());
        p.text(egui::pos2(left + TIME_W, cy), egui::Align2::LEFT_CENTER,
            fmt_crop_time(row.end_s, duration), mono.clone(), theme::text_primary());
        p.text(egui::pos2(left + TIME_W * 2.0, cy), egui::Align2::LEFT_CENTER,
            fmt_dur(row.end_s - row.start_s), mono.clone(), theme::text_muted());
        let name_left = left + TIME_W * 2.0 + DUR_W;
        let name_rect = egui::Rect::from_min_max(
            egui::pos2(name_left, rect.top()),
            egui::pos2(del_rect.left().max(name_left), rect.bottom()),
        );
        p.with_clip_rect(name_rect).text(
            egui::pos2(name_rect.left(), cy), egui::Align2::LEFT_CENTER,
            row.name, body.clone(), theme::text_primary());

        let del_col = if del_resp.hovered() {
            theme::error()
        } else if hovered || sel {
            theme::text_muted()
        } else {
            theme::text_muted().gamma_multiply(0.55)
        };
        p.text(
            del_rect.center(),
            egui::Align2::CENTER_CENTER,
            icon::X,
            egui::FontId::proportional(theme::text::SMALL),
            del_col,
        );

        if del_resp.clicked() {
            res.delete = Some(row.id);
        } else if row_resp.clicked() {
            res.select  = Some(row.id);
            res.jump_to = Some(row.start_s);
        }
    }
}

/// Start / end / name / delete controls for the selected region.
fn editor(ui: &mut egui::Ui, row: &CropRow<'_>, duration: f64, bufs: CropBuffers<'_>, res: &mut CropResult) {
    ui.horizontal(|ui| {
        ui.muted_label("Start");
        let r = ui.add(egui::DragValue::new(bufs.start).speed(0.05).range(0.0..=duration).suffix(" s"));
        if r.drag_stopped() || r.lost_focus() { res.set_start = Some((row.id, *bufs.start)); }

        ui.add_space(theme::space::MD);
        ui.muted_label("End");
        let r = ui.add(egui::DragValue::new(bufs.end).speed(0.05).range(0.0..=duration).suffix(" s"));
        if r.drag_stopped() || r.lost_focus() { res.set_end = Some((row.id, *bufs.end)); }
    });

    ui.allocate_ui_with_layout(
        egui::vec2(ui.available_width(), theme::CONTROL_H),
        egui::Layout::right_to_left(egui::Align::Center),
        |ui| {
            if ui.button(egui::RichText::new(format!("{}  Delete", icon::TRASH)).color(theme::error()))
                .clicked()
            {
                res.delete = Some(row.id);
            }
            ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                ui.muted_label("Name");
                let r = ui.add(
                    egui::TextEdit::singleline(bufs.name).desired_width(ui.available_width().max(60.0)),
                );
                if r.lost_focus() { res.set_name = Some((row.id, bufs.name.clone())); }
            });
        },
    );
}
