//! Annotations window — lists the file's markers, provides rapid clinical /
//! expert quick-label marking presets, BIDS `_events.tsv` import/export, search,
//! class filtering, and inline editing.  Purely a view: it reports actions via
//! `AnnotationsResult`; the document applies them as undoable commits.

use eframe::egui;
use egui_phosphor::regular as icon;
use super::theme::{self, UiExt};

/// Whether `text` follows the MNE / BIDS `BAD_*` artifact-segment convention
/// (case-insensitive exact `"bad"` or prefix `"bad_"` — never false-matching
/// words like `"badge"`).
pub fn is_bad_label(text: &str) -> bool {
    let t = text.trim();
    t.eq_ignore_ascii_case("bad")
        || t.get(..4).is_some_and(|p| p.eq_ignore_ascii_case("bad_"))
}

/// Canonical color for an annotation label across both the plot and the
/// Annotations panel: semantic red for `BAD_*`, amber for empty labels, else
/// stable categorical color by sorted label index.
pub fn label_color(text: &str, sorted_classes: &[&str]) -> egui::Color32 {
    if is_bad_label(text) {
        theme::error()
    } else if text.is_empty() {
        theme::annotation()
    } else {
        let idx = sorted_classes.binary_search(&text).unwrap_or(0);
        theme::categorical(idx)
    }
}

/// Domain quick-label presets for rapid clinical & research marking (`1`–`9` in Annotate mode).
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub enum LabelPreset {
    #[default]
    EegQc,
    Clinical,
    SleepAasm,
}

impl LabelPreset {
    pub const ALL: [LabelPreset; 3] = [
        LabelPreset::EegQc,
        LabelPreset::Clinical,
        LabelPreset::SleepAasm,
    ];

    pub fn name(self) -> &'static str {
        match self {
            LabelPreset::EegQc     => "EEG QC",
            LabelPreset::Clinical  => "Epilepsy",
            LabelPreset::SleepAasm => "Sleep AASM",
        }
    }

    pub fn labels(self) -> &'static [&'static str] {
        match self {
            LabelPreset::EegQc => &[
                "BAD_artifact", "BAD_muscle", "BAD_blink", "BAD_motion", "BAD_flat",
            ],
            LabelPreset::Clinical => &[
                "Spike", "Sharp wave", "Seizure", "Slow wave", "Artifact", "BAD_segment",
            ],
            LabelPreset::SleepAasm => &[
                "W", "N1", "N2", "N3", "R", "Arousal", "Apnea", "Hypopnea", "LM",
            ],
        }
    }
}

/// Default duration stamped by plot click, `M`, `+ Add`, or `1`–`9` rapid scoring.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub enum StampDur {
    #[default]
    Point,
    Sec10,
    Sec30,
}

impl StampDur {
    pub fn seconds(self) -> f64 {
        match self {
            StampDur::Point => 0.0,
            StampDur::Sec10 => 10.0,
            StampDur::Sec30 => 30.0,
        }
    }
}

/// One editable marker, as handed to the window for display.
pub struct AnnRow<'a> {
    pub id:         u64,
    pub onset_s:    f64,
    pub duration_s: f64,
    pub text:       &'a str,
}

/// Read-only context handed to the annotations panel.
pub struct AnnView<'a> {
    pub duration:      f64,
    pub annotate_mode: bool,
    pub preset:        LabelPreset,
    pub stamp_dur:     StampDur,
    pub auto_advance:  bool,
    pub class_filter:  Option<&'a str>,
}

/// Working edit buffers owned by the caller.
pub struct EditBuffers<'a> {
    pub onset:        &'a mut f64,
    pub label:        &'a mut String,
    pub duration:     &'a mut f64,
    pub active_label: &'a mut String,
    pub search:       &'a mut String,
    pub rename_buf:   &'a mut String,
}

/// User actions emitted by the annotations window this frame.
#[derive(Default)]
pub struct AnnotationsResult {
    /// Jump the plot to this onset (row clicked).
    pub jump_to:          Option<f64>,
    /// Jump to previous / next marker respecting active filter.
    pub jump_prev:        bool,
    pub jump_next:        bool,
    /// Select this marker (by id).
    pub select:           Option<u64>,
    /// Add a new marker (at the view center using active label & stamp duration).
    pub add:              bool,
    /// Delete this marker.
    pub delete:           Option<u64>,
    /// Commit a new onset (seconds) for the selected marker.
    pub set_onset:        Option<(u64, f64)>,
    /// Commit a new label for the selected marker.
    pub set_text:         Option<(u64, String)>,
    /// Commit a new duration (seconds) for the selected marker.
    pub set_duration:     Option<(u64, f64)>,
    /// Update active class filter (`Some(None)` = All).
    pub set_class_filter: Option<Option<String>>,
    /// Update quick-label preset / stamp duration / auto-advance preference.
    pub set_preset:       Option<LabelPreset>,
    pub set_stamp_dur:    Option<StampDur>,
    pub set_auto_advance: Option<bool>,
    /// Standalone BIDS `_events.tsv` / `.csv` import & export.
    pub import_tsv_merge:   bool,
    pub import_tsv_replace: bool,
    pub export_tsv:         bool,
    /// Bulk class rename / delete (when a class filter is active).
    pub rename_class:     Option<(String, String)>,
    pub delete_class:     Option<String>,
}

// Column widths for the marker table (label takes the remainder).
const TIME_W: f32 = 66.0;
const DUR_W:  f32 = 50.0;
const DEL_W:  f32 = 22.0;
const MAX_COLLAPSED_CHIPS: usize = 8;

fn fmt_ann_time(s: f64, duration: f64) -> String {
    let s = s.max(0.0);
    if duration >= 3600.0 {
        let total = s.floor() as u64;
        format!("{}:{:02}:{:02}", total / 3600, (total % 3600) / 60, total % 60)
    } else if duration >= 600.0 {
        let m = (s / 60.0).floor() as u64;
        format!("{m}:{:04.1}", s - (m * 60) as f64)
    } else {
        format!("{s:.2}s")
    }
}

fn fmt_ann_dur(s: f64) -> String {
    if s >= 60.0 {
        let m = (s / 60.0).floor() as u64;
        format!("{m}:{:04.1}", s - (m * 60) as f64)
    } else {
        format!("{s:.2}s")
    }
}

/// Render the annotations section into `ui`.
pub fn body(
    ui:       &mut egui::Ui,
    rows:     &[AnnRow<'_>],
    selected: Option<u64>,
    view:     AnnView<'_>,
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
                editor(ui, &rows[idx], view.duration, bufs.onset, bufs.duration, bufs.label, &mut res);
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
    let sorted_names: Vec<&str> = class_counts.iter().map(|(l, _)| *l).collect();

    // Clear stale class filter if that class no longer exists.
    let active_filter = view.class_filter.filter(|flt| {
        class_counts.iter().any(|(l, _)| l == flt)
    });
    if view.class_filter.is_some() && active_filter.is_none() {
        res.set_class_filter = Some(None);
    }

    // Pre-filter rows once so virtualized `show_rows` renders in O(visible).
    let q = bufs.search.trim().to_ascii_lowercase();
    let filtered: Vec<&AnnRow<'_>> = rows
        .iter()
        .filter(|r| {
            if let Some(flt) = active_filter {
                if r.text != flt {
                    return false;
                }
            }
            if !q.is_empty() && !r.text.to_ascii_lowercase().contains(&q) {
                return false;
            }
            true
        })
        .collect();

    // ── Header + quick-label strip + search + filter chips + virtualized table ─
    egui::CentralPanel::default()
        .frame(egui::Frame::none())
        .show_inside(ui, |ui| {
            // Row 1: + Add · Prev/Next · ⋯ menu (TSV import/export & bulk class ops) · count
            ui.horizontal(|ui| {
                if ui.button(format!("{}  Add", icon::PLUS))
                    .on_hover_text("Add marker at view center using Active label (or press M)")
                    .clicked()
                {
                    res.add = true;
                }
                if ui.add_enabled(!filtered.is_empty(), egui::Button::new(icon::CARET_LEFT))
                    .on_hover_text("Jump to previous marker  ·  [")
                    .clicked()
                {
                    res.jump_prev = true;
                }
                if ui.add_enabled(!filtered.is_empty(), egui::Button::new(icon::CARET_RIGHT))
                    .on_hover_text("Jump to next marker  ·  ]")
                    .clicked()
                {
                    res.jump_next = true;
                }
                ui.menu_button(icon::DOTS_THREE, |ui| {
                    if ui.button(format!("{}  Import TSV / CSV (merge)…", icon::UPLOAD_SIMPLE)).clicked() {
                        res.import_tsv_merge = true;
                        ui.close_menu();
                    }
                    if ui.button(format!("{}  Import TSV / CSV (replace)…", icon::ARROWS_CLOCKWISE)).clicked() {
                        res.import_tsv_replace = true;
                        ui.close_menu();
                    }
                    if ui.add_enabled(
                        !rows.is_empty(),
                        egui::Button::new(format!("{}  Export BIDS _events.tsv…", icon::DOWNLOAD_SIMPLE)),
                    ).clicked() {
                        res.export_tsv = true;
                        ui.close_menu();
                    }
                    if let Some(cls) = active_filter {
                        let cls_n = class_counts.iter().find(|(l, _)| *l == cls).map_or(0, |(_, c)| *c);
                        ui.separator();
                        ui.muted_label(format!("Class \"{cls}\" ({cls_n})"));
                        ui.horizontal(|ui| {
                            let r = ui.add(
                                egui::TextEdit::singleline(bufs.rename_buf)
                                    .hint_text("New label…")
                                    .desired_width(120.0),
                            );
                            let go = ui.button("Rename").clicked()
                                || (r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)));
                            if go && !bufs.rename_buf.trim().is_empty() {
                                res.rename_class = Some((cls.to_string(), bufs.rename_buf.trim().to_string()));
                                bufs.rename_buf.clear();
                                ui.close_menu();
                            }
                        });
                        if ui.button(
                            egui::RichText::new(format!("{}  Delete all \"{cls}\" ({cls_n})", icon::TRASH))
                                .color(theme::error()),
                        ).clicked() {
                            res.delete_class = Some(cls.to_string());
                            ui.close_menu();
                        }
                    }
                })
                .response
                .on_hover_text("Import / Export BIDS _events.tsv & bulk class actions");

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let count_str = if filtered.len() != rows.len() {
                        format!("{} / {}", filtered.len(), rows.len())
                    } else {
                        format!("{} markers", rows.len())
                    };
                    ui.muted_label(count_str);
                });
            });

            ui.add_space(theme::space::XS);

            // Row 2: Rapid marking quick-label card (Preset · Stamp · Auto · 1–9 chips · Active label)
            theme::card(ui, |ui| {
                ui.spacing_mut().item_spacing.y = theme::space::XS;
                ui.horizontal(|ui| {
                    egui::ComboBox::from_id_salt("ann_preset_combo")
                        .width(92.0)
                        .selected_text(view.preset.name())
                        .show_ui(ui, |ui| {
                            for p in LabelPreset::ALL {
                                if ui.selectable_label(view.preset == p, p.name()).clicked() {
                                    res.set_preset = Some(p);
                                }
                            }
                        });
                    let d_cur = match view.stamp_dur {
                        StampDur::Point => 0,
                        StampDur::Sec10 => 1,
                        StampDur::Sec30 => 2,
                    };
                    if let Some(i) = theme::segmented(ui, &["Pt", "10s", "30s"], d_cur) {
                        res.set_stamp_dur = Some(match i {
                            0 => StampDur::Point,
                            1 => StampDur::Sec10,
                            _ => StampDur::Sec30,
                        });
                    }
                    if view.stamp_dur != StampDur::Point {
                        let mut auto = view.auto_advance;
                        if ui.checkbox(&mut auto, "Auto")
                            .on_hover_text("Auto-advance viewport by epoch length after stamping")
                            .changed()
                        {
                            res.set_auto_advance = Some(auto);
                        }
                    }
                });

                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(theme::space::GAP, theme::space::GAP);
                    for (idx, &lbl) in view.preset.labels().iter().enumerate() {
                        let active = bufs.active_label.trim() == lbl;
                        let dot = if is_bad_label(lbl) {
                            Some(theme::error())
                        } else {
                            Some(theme::categorical(idx))
                        };
                        let chip_txt = format!("{} {lbl}", idx + 1);
                        let resp = theme::chip_toggle(ui, &chip_txt, active, dot);
                        let resp = if view.annotate_mode {
                            resp.on_hover_text(format!("Set active label (or press {} in Annotate mode to stamp)", idx + 1))
                        } else {
                            resp.on_hover_text(format!("Set active label (press A for Annotate mode, then {} to stamp)", idx + 1))
                        };
                        if resp.clicked() {
                            *bufs.active_label = lbl.to_string();
                        }
                    }
                });

                ui.horizontal(|ui| {
                    ui.muted_label("Active");
                    ui.add(
                        egui::TextEdit::singleline(bufs.active_label)
                            .hint_text("marker")
                            .desired_width(ui.available_width().max(60.0)),
                    )
                    .on_hover_text("Label stamped by plot clicks/drags, M, or + Add");
                });
            });

            ui.add_space(theme::space::XS);

            // Row 3: Search filter
            ui.horizontal(|ui| {
                let avail = ui.available_width();
                let clear_w = if bufs.search.is_empty() { 0.0 } else { 22.0 };
                ui.add(
                    egui::TextEdit::singleline(bufs.search)
                        .hint_text("Search markers…")
                        .desired_width((avail - clear_w).max(60.0)),
                );
                if !bufs.search.is_empty()
                    && ui.add(egui::Button::new(icon::X).frame(false))
                        .on_hover_text("Clear search")
                        .clicked()
                {
                    bufs.search.clear();
                }
            });

            // Class filter chips (collapsed cleanly when > 8 unique labels)
            if class_counts.len() >= 2 {
                ui.add_space(theme::space::XS);
                let expand_id = ui.id().with("ann_chips_expanded");
                let mut expanded = ui.ctx().data(|d| d.get_temp::<bool>(expand_id)).unwrap_or(false);
                let limit = if expanded { class_counts.len() } else { MAX_COLLAPSED_CHIPS };
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(theme::space::GAP, theme::space::GAP);
                    let all_active = active_filter.is_none();
                    if theme::chip_toggle(ui, &format!("All ({})", rows.len()), all_active, None).clicked() {
                        res.set_class_filter = Some(None);
                    }
                    for &(lbl, count) in class_counts.iter().take(limit) {
                        let col = label_color(lbl, &sorted_names);
                        let active = active_filter == Some(lbl);
                        if theme::chip_toggle(ui, &format!("{lbl} ({count})"), active, Some(col)).clicked() {
                            res.set_class_filter = Some(if active { None } else { Some(lbl.to_string()) });
                        }
                    }
                    if class_counts.len() > MAX_COLLAPSED_CHIPS {
                        let toggle_lbl = if expanded {
                            "Less".to_string()
                        } else {
                            format!("+{} more", class_counts.len() - MAX_COLLAPSED_CHIPS)
                        };
                        if theme::chip_toggle(ui, &toggle_lbl, false, None).clicked() {
                            expanded = !expanded;
                            ui.ctx().data_mut(|d| d.insert_temp(expand_id, expanded));
                        }
                    }
                });
            }
            ui.add_space(theme::space::SM);

            if rows.is_empty() {
                ui.muted_label("No annotations — press M, click + Add, or press A to mark on the plot.");
            } else if filtered.is_empty() {
                ui.muted_label("No markers match the current filter.");
            } else {
                table(ui, &filtered, &sorted_names, view.duration, selected, &mut res);
            }
        });

    res
}

/// Virtualized full-width marker table (`show_rows`); clicking a row selects +
/// jumps, and clicking the right-edge `×` deletes without triggering a jump.
fn table(
    ui:           &mut egui::Ui,
    rows:         &[&AnnRow<'_>],
    sorted_names: &[&str],
    duration:     f64,
    selected:     Option<u64>,
    res:          &mut AnnotationsResult,
) {
    let mono = egui::FontId::monospace(theme::text::SMALL);
    let body = egui::FontId::proportional(theme::text::BODY);
    let head = egui::FontId::proportional(theme::text::SMALL);
    let row_h = ui.spacing().interact_size.y.max(20.0);

    // Header row (full width, pinned above the virtualized scroll area).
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

    egui::ScrollArea::vertical()
        .auto_shrink([false, false])
        .show_rows(ui, row_h, rows.len(), |ui, range| {
            for vis_idx in range {
                let row = rows[vis_idx];
                let (rect, _) = ui.allocate_exact_size(
                    egui::vec2(ui.available_width(), row_h),
                    egui::Sense::hover(),
                );
                let del_rect = egui::Rect::from_min_max(
                    egui::pos2((rect.right() - DEL_W).max(rect.left()), rect.top()),
                    rect.right_bottom(),
                );
                let row_rect = egui::Rect::from_min_max(
                    rect.left_top(),
                    egui::pos2(del_rect.left(), rect.bottom()),
                );
                let del_resp = ui.interact(del_rect, ui.id().with(("ann_del", row.id)), egui::Sense::click());
                let row_resp = ui.interact(row_rect, ui.id().with(("ann_row", row.id)), egui::Sense::click());

                let sel = selected == Some(row.id);
                let hovered = row_resp.hovered() || del_resp.hovered();
                if sel {
                    ui.painter().rect_filled(rect, 2.0, theme::accent_weak());
                } else if hovered {
                    ui.painter().rect_filled(rect, 2.0, theme::bg());
                } else if vis_idx % 2 == 1 {
                    ui.painter().rect_filled(rect, 0.0, theme::panel());
                }

                let p  = ui.painter();
                let cy = rect.center().y;
                let left = rect.left();
                p.text(egui::pos2(left + 4.0, cy), egui::Align2::LEFT_CENTER,
                    fmt_ann_time(row.onset_s, duration), mono.clone(), theme::text_primary());
                if row.duration_s > 0.0 {
                    p.text(egui::pos2(left + TIME_W, cy), egui::Align2::LEFT_CENTER,
                        fmt_ann_dur(row.duration_s), mono.clone(), theme::text_muted());
                }
                let label_left = left + TIME_W + DUR_W;
                let text_left = if !row.text.is_empty() {
                    let col = label_color(row.text, sorted_names);
                    p.circle_filled(egui::pos2(label_left + 4.0, cy), 3.2, col);
                    label_left + 12.0
                } else {
                    label_left
                };
                let label_rect = egui::Rect::from_min_max(
                    egui::pos2(text_left, rect.top()),
                    egui::pos2(del_rect.left().max(text_left), rect.bottom()),
                );
                p.with_clip_rect(label_rect).text(
                    egui::pos2(label_rect.left(), cy), egui::Align2::LEFT_CENTER,
                    row.text, body.clone(), theme::text_primary(),
                );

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
                    res.jump_to = Some(row.onset_s);
                }
            }
        });
}

/// Onset / label / duration / delete controls for the selected marker.
fn editor(
    ui:       &mut egui::Ui,
    row:      &AnnRow<'_>,
    duration: f64,
    onset:    &mut f64,
    dur:      &mut f64,
    label:    &mut String,
    res:      &mut AnnotationsResult,
) {
    let max_t = duration.max(0.0);
    ui.horizontal(|ui| {
        ui.muted_label("Onset");
        let resp = ui.add(
            egui::DragValue::new(onset).speed(0.05).range(0.0..=max_t).suffix(" s"),
        );
        if resp.drag_stopped() || resp.lost_focus() {
            res.set_onset = Some((row.id, onset.clamp(0.0, max_t)));
        }

        ui.add_space(theme::space::MD);
        ui.muted_label("Duration");
        let resp = ui.add(
            egui::DragValue::new(dur).speed(0.01).range(0.0..=max_t).suffix(" s"),
        );
        if resp.drag_stopped() || resp.lost_focus() {
            res.set_duration = Some((row.id, dur.clamp(0.0, max_t)));
        }
    });

    ui.allocate_ui_with_layout(
        egui::vec2(ui.available_width(), theme::CONTROL_H),
        egui::Layout::right_to_left(egui::Align::Center),
        |ui| {
            if ui
                .button(egui::RichText::new(format!("{}  Delete", icon::TRASH)).color(theme::error()))
                .clicked()
            {
                res.delete = Some(row.id);
            }
            ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                ui.muted_label("Label");
                let resp = ui.add(
                    egui::TextEdit::singleline(label).desired_width(ui.available_width().max(60.0)),
                );
                // Commit on focus loss (Enter also drops focus) — one undo step per edit.
                if resp.lost_focus() {
                    res.set_text = Some((row.id, label.clone()));
                }
            });
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bad_label_detection_matches_mne_bids_convention_only() {
        assert!(is_bad_label("BAD_artifact"));
        assert!(is_bad_label("bad_muscle"));
        assert!(is_bad_label("BAD"));
        assert!(is_bad_label("  bad_flat  "));
        assert!(!is_bad_label("badge"));
        assert!(!is_bad_label("Spike"));
        assert!(!is_bad_label(""));
    }
}
