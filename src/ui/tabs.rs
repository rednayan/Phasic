//! File sidebar — a vertical, collapsible list of open files on the left.
//! Each entry activates a document; ✕ closes it; the bottom + opens more.
//! Expanded shows full names + drag-to-reorder; collapsed shows a narrow rail
//! of filename initials (full name on hover).

use eframe::egui;
use egui_phosphor::regular as icon;
use super::theme;

/// Lightweight per-tab descriptor — keeps this module decoupled from `app`.
pub struct TabInfo<'a> {
    pub name:    &'a str,
    pub loading: bool,
    pub failed:  bool,
    /// Has unsaved edits — shown with a dot.
    pub dirty:   bool,
}

/// What the user did in the sidebar this frame (at most one action).
#[derive(Default)]
pub struct TabsResult {
    pub activate: Option<usize>,
    pub close:    Option<usize>,
    /// Drag-reorder: move tab `.0` to insertion index `.1` (in the pre-move list).
    pub reorder:  Option<(usize, usize)>,
    /// Toggle the expanded/collapsed state.
    pub toggle_collapse: bool,
}

const EXPANDED_W:  f32 = 196.0;
const COLLAPSED_W: f32 = 46.0;
/// Longest expanded name before ellipsis (full name shown on hover).
const MAX_NAME: usize = 24;
const ROW_H: f32 = 26.0;
/// Collapse/expand toggle icon size.
const TOGGLE_SIZE: f32 = 22.0;
/// Collapsed-rail filename-initials size.
const INITIALS_SIZE: f32 = 16.0;

pub fn show(
    ctx:       &egui::Context,
    tabs:      &[TabInfo<'_>],
    active:    usize,
    collapsed: bool,
) -> TabsResult {
    let mut res = TabsResult::default();
    let width = if collapsed { COLLAPSED_W } else { EXPANDED_W };

    egui::SidePanel::left("file_sidebar")
        .resizable(false)
        .exact_width(width)
        .show(ctx, |ui| {
            // Header: collapse / expand toggle.
            egui::TopBottomPanel::top("sidebar_header")
                .frame(egui::Frame::none().inner_margin(egui::Margin::symmetric(
                    theme::space::SM, theme::space::SM,
                )))
                .show_inside(ui, |ui| {
                    header(ui, collapsed, &mut res);
                });

            // The scrolling list of files.
            egui::CentralPanel::default()
                .frame(egui::Frame::none())
                .show_inside(ui, |ui| {
                    egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                        for (i, tab) in tabs.iter().enumerate() {
                            if collapsed {
                                collapsed_item(ui, i, tab, active, &mut res);
                            } else {
                                expanded_row(ui, i, tab, active, &mut res);
                            }
                        }
                    });
                });
        });

    res
}

/// Sidebar header with the collapse/expand toggle.
fn header(ui: &mut egui::Ui, collapsed: bool, res: &mut TabsResult) {
    let toggle = egui::RichText::new(icon::SIDEBAR_SIMPLE).size(TOGGLE_SIZE);
    if collapsed {
        if ui
            .add_sized([ui.available_width(), ROW_H + 6.0], egui::Button::new(toggle).frame(false))
            .on_hover_text("Expand sidebar")
            .clicked()
        {
            res.toggle_collapse = true;
        }
    } else {
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("FILES").size(theme::text::SMALL).color(theme::TEXT_FAINT));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .add(egui::Button::new(toggle).frame(false))
                    .on_hover_text("Collapse sidebar")
                    .clicked()
                {
                    res.toggle_collapse = true;
                }
            });
        });
    }
}

/// A full-width expanded row: dirty dot · name · close, with drag-to-reorder.
fn expanded_row(ui: &mut egui::Ui, i: usize, tab: &TabInfo<'_>, active: usize, res: &mut TabsResult) {
    ui.horizontal(|ui| {
        let close_w = 22.0;
        // A leading spinner while the file is still loading.
        if tab.loading {
            ui.add(egui::Spinner::new().size(12.0));
        }
        let name_w = (ui.available_width() - close_w).max(10.0);

        // The name area is a manual interactive cell (full control over the
        // left-aligned text, the dirty dot, and the active highlight) that also
        // acts as the drag-reorder source.
        let (rect, resp) = ui.allocate_exact_size(
            egui::vec2(name_w, ROW_H),
            egui::Sense::click_and_drag(),
        );
        let sel = i == active;
        if sel {
            ui.painter().rect_filled(rect, theme::RADIUS, theme::ACCENT_WEAK);
        } else if resp.hovered() {
            ui.painter().rect_filled(rect, theme::RADIUS, theme::BG);
        }

        let mut x = rect.left() + 6.0;
        let cy = rect.center().y;
        if tab.dirty {
            ui.painter().circle_filled(egui::pos2(x + 3.0, cy), 3.5, theme::ACCENT);
            x += 12.0;
        }

        let color = if tab.failed { theme::ERROR } else { theme::TEXT };
        let text_rect = egui::Rect::from_min_max(egui::pos2(x, rect.top()), rect.right_bottom());
        ui.painter().with_clip_rect(text_rect).text(
            egui::pos2(x, cy),
            egui::Align2::LEFT_CENTER,
            truncate(tab.name),
            egui::FontId::proportional(theme::text::BODY),
            color,
        );

        let resp = resp.on_hover_text(if tab.failed {
            format!("{}  (failed to load)", tab.name)
        } else {
            tab.name.to_string()
        });
        if resp.clicked() {
            res.activate = Some(i);
        }
        resp.dnd_set_drag_payload(i);

        // Insertion marker + drop handling while another row is dragged over.
        if let (Some(p), Some(_)) = (
            ui.input(|i| i.pointer.interact_pos()),
            resp.dnd_hover_payload::<usize>(),
        ) {
            let before = p.y < rect.center().y;
            let y = if before { rect.top() } else { rect.bottom() };
            ui.painter().hline(rect.x_range(), y, egui::Stroke::new(2.0, theme::ACCENT));
            if let Some(from) = resp.dnd_release_payload::<usize>() {
                let to = if before { i } else { i + 1 };
                res.reorder = Some((*from, to));
            }
        }

        if ui.add(egui::Button::new(icon::X).frame(false)).on_hover_text("Close").clicked() {
            res.close = Some(i);
        }
    });
}

/// A narrow collapsed item: filename initials, active highlight, dirty dot.
fn collapsed_item(ui: &mut egui::Ui, i: usize, tab: &TabInfo<'_>, active: usize, res: &mut TabsResult) {
    let (rect, resp) = ui.allocate_exact_size(
        egui::vec2(ui.available_width(), ROW_H + 4.0),
        egui::Sense::click(),
    );
    let sel = i == active;
    if sel {
        ui.painter().rect_filled(rect, theme::RADIUS, theme::ACCENT_WEAK);
        // Accent bar on the active item's left edge.
        ui.painter().rect_filled(
            egui::Rect::from_min_size(rect.left_top(), egui::vec2(2.5, rect.height())),
            0.0, theme::ACCENT,
        );
    } else if resp.hovered() {
        ui.painter().rect_filled(rect, theme::RADIUS, theme::BG);
    }

    let color = if tab.failed { theme::ERROR } else if sel { theme::ACCENT_ACTIVE } else { theme::TEXT_MUTED };
    ui.painter().text(
        rect.center(),
        egui::Align2::CENTER_CENTER,
        initials(tab.name),
        egui::FontId::proportional(INITIALS_SIZE),
        color,
    );
    if tab.dirty {
        ui.painter().circle_filled(
            egui::pos2(rect.right() - 6.0, rect.top() + 7.0), 3.0, theme::ACCENT,
        );
    }

    let resp = resp.on_hover_text(tab.name);
    if resp.clicked() {
        res.activate = Some(i);
    }
}

/// Up to two uppercase initials from a file name's stem (e.g. "rec_01.bdf" → "RE").
fn initials(name: &str) -> String {
    let stem = name.split('.').next().unwrap_or(name);
    stem.chars().filter(|c| c.is_alphanumeric()).take(2).collect::<String>().to_uppercase()
}

/// Ellipsise an over-long file name to `MAX_NAME` characters.
fn truncate(s: &str) -> String {
    if s.chars().count() <= MAX_NAME {
        return s.to_string();
    }
    let mut out: String = s.chars().take(MAX_NAME - 1).collect();
    out.push('…');
    out
}
