//! File-information panel — a floating window summarising the loaded file and
//! a per-channel amplitude-range table.  Opened from the toolbar's "i" button.

use eframe::egui;
use crate::data::PlotCache;
use crate::format::{format_amp, format_bytes};
use super::{theme, FileInfo};
use super::theme::UiExt;

/// Render the info window.  `open` is bound to the window's close button.
/// `cache` should be the whole-file overview (falls back to the current
/// window) — it supplies channel count, sample rate, duration, and ranges.
pub fn show(
    ctx:   &egui::Context,
    open:  &mut bool,
    info:  &FileInfo,
    cache: Option<&PlotCache>,
) {
    egui::Window::new("File information")
        .open(open)
        .collapsible(false)
        .resizable(true)
        .default_width(440.0)
        .show(ctx, |ui| {
            egui::Grid::new("file_info_summary")
                .num_columns(2)
                .spacing([18.0, 6.0])
                .show(ui, |ui| {
                    kv(ui, "Name", &info.name);
                    kv(ui, "Format", info.format);
                    kv(ui, "Start time", info.start_time.as_deref().unwrap_or("—"));
                    kv(ui, "Channels", &cache.map_or("—".to_string(), |c| c.n_channels.to_string()));
                    if let Some(c) = cache {
                        kv(ui, "Sample rate", &format!("{:.0} Hz", c.sfreq));
                        kv(ui, "Duration", &format_duration(c.duration_s));
                    }
                    kv(ui, "File size", &format_bytes(info.size_bytes));
                });

            ui.add_space(theme::space::MD);
            ui.separator();
            ui.add_space(theme::space::SM);
            ui.label(egui::RichText::new("Channel ranges").strong());
            ui.add_space(theme::space::SM);

            match cache {
                Some(c) if !c.data_min_uv.is_empty() => channel_table(ui, c),
                _ => { ui.muted_label("Computing channel ranges…"); }
            }
        });
}

/// One "key    value" row in the summary grid.
fn kv(ui: &mut egui::Ui, key: &str, val: &str) {
    ui.label(egui::RichText::new(key).color(theme::TEXT_MUTED));
    ui.label(val);
    ui.end_row();
}

/// Scrollable per-channel min / max / range table.
fn channel_table(ui: &mut egui::Ui, c: &PlotCache) {
    egui::ScrollArea::vertical().max_height(300.0).show(ui, |ui| {
        egui::Grid::new("channel_ranges")
            .num_columns(4)
            .striped(true)
            .spacing([16.0, 4.0])
            .show(ui, |ui| {
                for h in ["Channel", "Min", "Max", "Range"] {
                    ui.label(
                        egui::RichText::new(h)
                            .strong()
                            .size(theme::text::SMALL)
                            .color(theme::TEXT_MUTED),
                    );
                }
                ui.end_row();

                for i in 0..c.n_channels {
                    let (mn, mx) = (c.data_min_uv[i], c.data_max_uv[i]);
                    ui.label(egui::RichText::new(&c.channel_names[i]).monospace());
                    ui.label(format_amp(mn));
                    ui.label(format_amp(mx));
                    ui.label(egui::RichText::new(format_amp(mx - mn)).color(theme::TEXT_MUTED));
                    ui.end_row();
                }
            });
    });
}

/// "mm:ss (NN.N s)" for long recordings, plain seconds for short ones.
fn format_duration(s: f64) -> String {
    if s >= 60.0 {
        let m = (s / 60.0).floor();
        let rem = s - m * 60.0;
        format!("{:.0}:{:05.2} ({:.1} s)", m, rem, s)
    } else {
        format!("{s:.2} s")
    }
}
