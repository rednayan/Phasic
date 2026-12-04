//! File-information section — summarises the loaded file and a per-channel
//! amplitude-range table.  Rendered as a section of the right tools panel,
//! toggled from the toolbar's "i" button.

use eframe::egui;
use egui_phosphor::regular as icon;
use crate::data::PlotCache;
use crate::format::{format_amp, format_bytes};
use crate::signal::{ChannelKind, ChannelMeta};
use super::{theme, FileInfo};
use super::theme::UiExt;

/// Render the file-info section into `ui`.  `cache` should be the whole-file
/// overview (falls back to the current window) — it supplies channel count,
/// sample rate, duration, and ranges; `ch_meta` provides each channel's resolved
/// modality and physical unit so non-EEG channels (SpO₂ %, BioSemi Status, IMU g)
/// render in their real units rather than microvolts.
pub fn body(
    ui:      &mut egui::Ui,
    info:    Option<&FileInfo>,
    cache:   Option<&PlotCache>,
    ch_meta: &[ChannelMeta],
) {
    let Some(info) = info else {
        ui.muted_label("No file loaded.");
        return;
    };

    egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
        egui::Grid::new("file_info_summary")
            .num_columns(2)
            .spacing([18.0, 6.0])
            .show(ui, |ui| {
                kv(ui, "Name", &info.name);
                kv(ui, "Format", info.format);
                kv(ui, "Start time", info.start_time.as_deref().unwrap_or("—"));
                let ch_val = match cache {
                    Some(c) => {
                        let summary = modality_summary(ch_meta);
                        if summary.is_empty() {
                            c.n_channels.to_string()
                        } else {
                            format!("{} ({summary})", c.n_channels)
                        }
                    }
                    None => "—".to_string(),
                };
                kv(ui, "Channels", &ch_val);
                if let Some(c) = cache {
                    kv(ui, "Sample rate", &format!("{:.0} Hz", c.sfreq));
                    kv(ui, "Duration", &format_duration(c.duration_s));
                }
                kv(ui, "File size", &format_bytes(info.size_bytes));
                // BIDS `_eeg.json` & sidecar provenance, shown only when present.
                if let Some(t) = info.task_name.as_deref() {
                    kv(ui, "Task", t);
                }
                if let Some(m) = info.manufacturer.as_deref() {
                    kv(ui, "System", m);
                }
                if let Some(hz) = info.power_line_hz {
                    kv(ui, "Power line", &format!("{hz:.0} Hz"));
                }
                if let Some(r) = info.reference.as_deref() {
                    kv(ui, "Reference", r);
                }
                if !info.bids_sidecars.is_empty() {
                    kv(ui, "BIDS sidecars", &info.bids_sidecars.join(", "));
                }
            });

        // Anything the reader had to accept about this file. Placed above the channel table
        // because it usually *concerns* a channel: a header with a degenerate digital range
        // leaves that channel decoding flat, which the table below shows as a legitimate-looking
        // zero range. Without this the two are indistinguishable.
        if !info.warnings.is_empty() {
            ui.add_space(theme::space::MD);
            ui.separator();
            ui.add_space(theme::space::SM);
            for w in &info.warnings {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = theme::space::XS;
                    ui.label(egui::RichText::new(icon::WARNING).color(theme::warn()));
                    ui.label(egui::RichText::new(w).color(theme::warn()));
                });
            }
        }

        ui.add_space(theme::space::MD);
        ui.separator();
        ui.add_space(theme::space::SM);
        ui.label(egui::RichText::new("Channel ranges").strong());
        ui.add_space(theme::space::SM);

        match cache {
            Some(c) if !c.data_min_uv.is_empty() => channel_table(ui, c, ch_meta),
            _ => { ui.muted_label("Computing channel ranges…"); }
        }
    });
}

/// One "key    value" row in the summary grid.
fn kv(ui: &mut egui::Ui, key: &str, val: &str) {
    ui.label(egui::RichText::new(key).color(theme::text_muted()));
    ui.add(egui::Label::new(val).wrap());
    ui.end_row();
}

/// Compact breakdown of channel modalities (e.g. `"6 EEG · 1 EOG · 1 EMG · 3 Resp · 1 SpO₂ · 1 ECG"`).
fn modality_summary(meta: &[ChannelMeta]) -> String {
    if meta.is_empty() {
        return String::new();
    }
    const ORDER: &[(ChannelKind, &str)] = &[
        (ChannelKind::Eeg,      "EEG"),
        (ChannelKind::Eog,      "EOG"),
        (ChannelKind::Ecg,      "ECG"),
        (ChannelKind::Emg,      "EMG"),
        (ChannelKind::Resp,     "Resp"),
        (ChannelKind::Spo2,     "SpO₂"),
        (ChannelKind::Snore,    "Snore"),
        (ChannelKind::Temp,     "Temp"),
        (ChannelKind::Position, "Pos"),
        (ChannelKind::Ppg,      "PPG"),
        (ChannelKind::Eda,      "EDA"),
        (ChannelKind::Accel,    "Accel"),
        (ChannelKind::Gyro,     "Gyro"),
        (ChannelKind::Mag,      "Mag"),
        (ChannelKind::Quat,     "Quat"),
        (ChannelKind::Euler,    "Euler"),
        (ChannelKind::Audio,    "Audio"),
        (ChannelKind::Misc,     "Other"),
    ];
    let mut parts = Vec::new();
    for &(k, lbl) in ORDER {
        let n = meta.iter().filter(|m| m.kind == k).count();
        if n > 0 {
            parts.push(format!("{n} {lbl}"));
        }
    }
    parts.join(" · ")
}

/// Format a channel's min/max/range in its actual physical unit rather than
/// assuming microvolts for non-EEG modalities (`SpO₂ %`, unitless `Status`, `g`, `°C`).
fn format_channel_val(v: f64, meta: Option<&ChannelMeta>) -> String {
    let Some(m) = meta else { return format_amp(v); };
    let u = m.unit.trim();
    let is_voltage = m.kind.is_electrophys()
        || matches!(u.to_ascii_lowercase().as_str(), "µv" | "uv" | "mv" | "v" | "nv");
    if is_voltage {
        return format_amp(v);
    }
    if u.is_empty() {
        if (v - v.round()).abs() < 1e-3 && v.abs() < 1e9 {
            format!("{v:.0}")
        } else {
            format!("{v:.3}")
        }
    } else if v.abs() >= 100.0 {
        format!("{v:.0} {u}")
    } else if v.abs() >= 10.0 {
        format!("{v:.1} {u}")
    } else {
        format!("{v:.2} {u}")
    }
}

/// Per-channel min / max / range table.  Scrolling is handled by the enclosing
/// panel section.
fn channel_table(ui: &mut egui::Ui, c: &PlotCache, ch_meta: &[ChannelMeta]) {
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
                        .color(theme::text_muted()),
                );
            }
            ui.end_row();

            for i in 0..c.n_channels {
                let (mn, mx) = (c.data_min_uv[i], c.data_max_uv[i]);
                let meta = ch_meta.get(i);
                ui.label(egui::RichText::new(&c.channel_names[i]).monospace());
                ui.label(format_channel_val(mn, meta));
                ui.label(format_channel_val(mx, meta));
                ui.label(egui::RichText::new(format_channel_val(mx - mn, meta)).color(theme::text_muted()));
                ui.end_row();
            }
        });
}

/// "H:MM:SS (N.N s)" for ≥1 hr, "M:SS.SS (N.N s)" for ≥1 min, plain seconds otherwise.
fn format_duration(s: f64) -> String {
    if s >= 3600.0 {
        let total = s.round() as u64;
        let h = total / 3600;
        let m = (total % 3600) / 60;
        let sec = total % 60;
        format!("{h}:{m:02}:{sec:02} ({s:.1} s)")
    } else if s >= 60.0 {
        let m = (s / 60.0).floor();
        let rem = s - m * 60.0;
        format!("{:.0}:{:05.2} ({:.1} s)", m, rem, s)
    } else {
        format!("{s:.2} s")
    }
}
