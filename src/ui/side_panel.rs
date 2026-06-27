//! Left inspector panel — a width-resizable side panel of collapsible,
//! height-resizable sections (Files, Channels, …) for the focused pane's file.
//! Each section folds to its header on click; expanded sections get a draggable
//! divider.  Markers / Info sections will move in here next.

use eframe::egui;
use egui_phosphor::regular as icon;
use super::theme;

/// One open file, as shown in the Files section.
pub struct FileEntry<'a> {
    pub name:    &'a str,
    pub loading: bool,
    pub failed:  bool,
    pub dirty:   bool,
}

/// Inputs for the panel, derived from app state each frame.
pub struct SidePanelData<'a> {
    pub files:       &'a [FileEntry<'a>],
    /// Index of the focused file, or `usize::MAX` if none.
    pub active_file: usize,
    /// Channel names of the focused file (empty if none / not loaded).
    pub channels:    &'a [String],
    /// Which channel rows are currently on screen in the focused plot.
    pub ch_visible:  std::ops::Range<usize>,
}

/// Per-section expanded/collapsed state, owned by the app.
#[derive(Clone, Copy)]
pub struct Sections {
    pub files:    bool,
    pub channels: bool,
}

impl Default for Sections {
    fn default() -> Self { Self { files: true, channels: true } }
}

/// What the user did in the panel this frame.
#[derive(Default)]
pub struct SidePanelResult {
    pub file_activate: Option<usize>,
    pub file_close:    Option<usize>,
    /// Scroll the focused plot so this channel index is at the top.
    pub channel_jump:  Option<usize>,
}

const HEADER_H: f32 = 24.0;
const ROW_H:    f32 = 24.0;

pub fn show(
    ctx:      &egui::Context,
    data:     &SidePanelData<'_>,
    sections: &mut Sections,
) -> SidePanelResult {
    let mut res = SidePanelResult::default();

    egui::SidePanel::left("inspector")
        .resizable(true)
        .default_width(220.0)
        .min_width(160.0)
        .max_width(440.0)
        .show(ctx, |ui| {
            // Files — a resizable section above the channels section.
            let files_open = sections.files;
            let panel = egui::TopBottomPanel::top("sec_files");
            let panel = if files_open {
                panel.resizable(true).default_height(190.0).min_height(HEADER_H + ROW_H)
            } else {
                panel.exact_height(HEADER_H).resizable(false)
            };
            let mut toggle_files = false;
            panel
                .frame(egui::Frame::none())
                .show_inside(ui, |ui| {
                    toggle_files = section_header(ui, "FILES", files_open);
                    if files_open {
                        files_body(ui, data, &mut res);
                    }
                });
            if toggle_files { sections.files = !sections.files; }

            // Channels — fills the remaining height.
            let ch_open = sections.channels;
            let mut toggle_ch = false;
            egui::CentralPanel::default()
                .frame(egui::Frame::none())
                .show_inside(ui, |ui| {
                    toggle_ch = section_header(ui, "CHANNELS", ch_open);
                    if ch_open {
                        channels_body(ui, data, &mut res);
                    }
                });
            if toggle_ch { sections.channels = !sections.channels; }
        });

    res
}

/// A full-width clickable section header; returns whether it was clicked.
fn section_header(ui: &mut egui::Ui, title: &str, open: bool) -> bool {
    let caret = if open { icon::CARET_DOWN } else { icon::CARET_RIGHT };
    let resp = ui.add_sized(
        [ui.available_width(), HEADER_H],
        egui::Button::new(
            egui::RichText::new(format!("{caret}  {title}"))
                .size(theme::text::SMALL)
                .color(theme::TEXT_MUTED),
        )
        .frame(false),
    );
    resp.clicked()
}

fn files_body(ui: &mut egui::Ui, data: &SidePanelData<'_>, res: &mut SidePanelResult) {
    egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
        for (i, f) in data.files.iter().enumerate() {
            ui.horizontal(|ui| {
                let close_w = 22.0;
                if f.loading {
                    ui.add(egui::Spinner::new().size(12.0));
                }
                let name_w = (ui.available_width() - close_w).max(10.0);
                let (rect, resp) = ui.allocate_exact_size(
                    egui::vec2(name_w, ROW_H), egui::Sense::click(),
                );
                let sel = i == data.active_file;
                if sel {
                    ui.painter().rect_filled(rect, theme::RADIUS, theme::ACCENT_WEAK);
                } else if resp.hovered() {
                    ui.painter().rect_filled(rect, theme::RADIUS, theme::BG);
                }
                let mut x = rect.left() + 6.0;
                let cy = rect.center().y;
                if f.dirty {
                    ui.painter().circle_filled(egui::pos2(x + 3.0, cy), 3.5, theme::ACCENT);
                    x += 12.0;
                }
                let color = if f.failed { theme::ERROR } else { theme::TEXT };
                let clip = egui::Rect::from_min_max(egui::pos2(x, rect.top()), rect.right_bottom());
                ui.painter().with_clip_rect(clip).text(
                    egui::pos2(x, cy), egui::Align2::LEFT_CENTER,
                    f.name, egui::FontId::proportional(theme::text::BODY), color,
                );
                let resp = resp.on_hover_text(f.name);
                if resp.clicked() { res.file_activate = Some(i); }

                if ui.add(egui::Button::new(icon::X).frame(false)).on_hover_text("Close file").clicked() {
                    res.file_close = Some(i);
                }
            });
        }
    });
}

fn channels_body(ui: &mut egui::Ui, data: &SidePanelData<'_>, res: &mut SidePanelResult) {
    if data.channels.is_empty() {
        ui.add_space(theme::space::SM);
        ui.label(egui::RichText::new("No file focused.").color(theme::TEXT_FAINT).small());
        return;
    }
    egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
        for (i, name) in data.channels.iter().enumerate() {
            let (rect, resp) = ui.allocate_exact_size(
                egui::vec2(ui.available_width(), ROW_H), egui::Sense::click(),
            );
            let visible = data.ch_visible.contains(&i);
            if resp.hovered() {
                ui.painter().rect_filled(rect, theme::RADIUS, theme::BG);
            } else if visible {
                ui.painter().rect_filled(rect, theme::RADIUS, theme::ACCENT_WEAK);
            }
            let color = if visible { theme::TEXT } else { theme::TEXT_MUTED };
            ui.painter().text(
                egui::pos2(rect.left() + 8.0, rect.center().y),
                egui::Align2::LEFT_CENTER,
                name,
                egui::FontId::proportional(theme::text::BODY),
                color,
            );
            if resp.on_hover_text("Scroll this channel into view").clicked() {
                res.channel_jump = Some(i);
            }
        }
    });
}
