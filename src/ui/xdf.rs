//! The XDF stream picker: choose which of a file's streams to open.
//!
//! An XDF is a container — one file, several independent streams — so opening one is a
//! *choice*, not an action.  This is deliberately the same surface as the live LSL browser
//! (`App::show_lsl_window`): the same card per stream, the same checkbox, the same
//! "N streams → one session, shared clock" footer.  That is not incidental symmetry —
//! picking streams out of a recorded session and picking them off the network are the same
//! act, and the result is the same linked session either way.

use eframe::egui;
use egui_phosphor::regular as icon;
use crate::io::xdf::header::{StreamId, StreamInfo};
use crate::ui::theme;

/// What the picker decided this frame.
pub(crate) struct XdfPickResult {
    /// Streams to open, when the user pressed the button.
    pub open:   Vec<StreamId>,
    /// The (possibly changed) checked set, to write back.
    pub picked: std::collections::HashSet<StreamId>,
    /// False once the user dismissed the window.
    pub keep:   bool,
}

/// Draw the picker for a scanned file.  Pure UI: it decides nothing, it only reports.
pub(crate) fn show(
    ctx:      &egui::Context,
    file:     &str,
    streams:  &[StreamInfo],
    selected: &std::collections::HashSet<StreamId>,
) -> XdfPickResult {
    let mut picked = selected.clone();
    let mut open   = Vec::new();
    let mut keep   = true;

    egui::Window::new(format!("{}  Open XDF streams", icon::FILES))
        .collapsible(false)
        .resizable(false)
        .default_width(440.0)
        .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
        .open(&mut keep)
        .show(ctx, |ui| {
            ui.spacing_mut().item_spacing.y = theme::space::SM;

            ui.horizontal(|ui| {
                ui.label(egui::RichText::new(file)
                    .size(theme::text::BODY).strong().color(theme::text_primary()));
                ui.label(egui::RichText::new(format!("· {} streams", streams.len()))
                    .small().color(theme::text_muted()));
            });

            let openable = streams.iter().filter(|s| s.is_signal()).count();
            if openable == 0 {
                state_note(ui, icon::WARNING_CIRCLE, theme::error(),
                           "No continuous signal streams in this file.");
                return;
            }

            egui::ScrollArea::vertical().auto_shrink([false, true]).max_height(340.0)
                .show(ui, |ui| {
                    for s in streams {
                        let mut sel = picked.contains(&s.id);
                        stream_card(ui, s, &mut sel);
                        // Only signal streams are selectable; markers and irregular
                        // streams are shown for completeness but can't be checked.
                        if s.is_signal() {
                            if sel { picked.insert(s.id); } else { picked.remove(&s.id); }
                        }
                    }
                });

            let n = streams.iter().filter(|s| s.is_signal() && picked.contains(&s.id)).count();
            ui.add_space(theme::space::XS);
            ui.separator();
            ui.add_space(theme::space::XS);
            ui.horizontal(|ui| {
                let label = match n {
                    0 => "Open".to_string(),
                    1 => "Open 1 stream".to_string(),
                    n => format!("Open {n} streams"),
                };
                if ui.add_enabled(n > 0, egui::Button::new(egui::RichText::new(label).strong()))
                    .clicked()
                {
                    open = streams.iter().filter(|s| s.is_signal() && picked.contains(&s.id))
                        .map(|s| s.id).collect();
                }
                if n > 1 {
                    ui.label(egui::RichText::new("→ one session, shared clock")
                        .small().color(theme::text_muted()));
                }
            });
        });

    XdfPickResult { open, picked, keep }
}

/// One stream's row: name, what it is, and whether it can be opened.
///
/// Mirrors `lsl_stream_card`, with the reason a stream *can't* be opened spelled out —
/// a file's streams are fixed, so a stream that won't appear must say why rather than
/// leave the user wondering where it went.
fn stream_card(ui: &mut egui::Ui, s: &StreamInfo, selected: &mut bool) {
    egui::Frame::none()
        .fill(theme::surface())
        .stroke(egui::Stroke::new(theme::BORDER_W, theme::border()))
        .rounding(theme::RADIUS)
        .inner_margin(egui::Margin::symmetric(theme::space::MD, theme::space::MD - 1.0))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 1.0;
                    let title = if s.is_signal() { theme::text_primary() } else { theme::text_muted() };
                    ui.label(egui::RichText::new(&s.name)
                        .size(theme::text::BODY).strong().color(title));
                    let ty   = if s.stream_type.is_empty() { "—" } else { &s.stream_type };
                    let rate = s.declared_srate();
                    let meta = if !s.is_signal() {
                        format!("{ty}  ·  {} ch", s.channel_count)
                    } else if rate > 0.0 {
                        format!("{ty}  ·  {rate:.0} Hz  ·  {} ch", s.channel_count)
                    } else {
                        // The stream declared no rate; it will be measured from the
                        // timestamps on open.  Say so rather than claim "irregular" —
                        // it opens fine, and several shipping devices publish this way.
                        format!("{ty}  ·  rate from timestamps  ·  {} ch", s.channel_count)
                    };
                    ui.label(egui::RichText::new(meta).small().color(theme::text_muted()));
                });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if s.is_signal() {
                        ui.checkbox(selected, "")
                            .on_hover_text("Open this stream — check several to open them as one session");
                    } else if s.is_marker() {
                        ui.label(egui::RichText::new("markers").small().color(theme::text_faint()))
                            .on_hover_text("Events from this stream are added to every opened stream");
                    } else {
                        ui.label(egui::RichText::new("unsupported").small().color(theme::text_faint()))
                            .on_hover_text("Only continuous streams with a nominal rate can be opened");
                    }
                });
            });
        });
    ui.add_space(theme::space::SM);
}

/// A centered icon + message for the picker's empty state.
fn state_note(ui: &mut egui::Ui, glyph: &str, color: egui::Color32, msg: &str) {
    ui.add_space(theme::space::LG);
    ui.vertical_centered(|ui| {
        ui.label(egui::RichText::new(glyph).size(28.0).color(color.gamma_multiply(0.8)));
        ui.add_space(theme::space::SM);
        ui.label(egui::RichText::new(msg).color(theme::text_muted()));
    });
    ui.add_space(theme::space::LG);
}
