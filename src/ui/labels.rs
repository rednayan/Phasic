use eframe::egui;
use super::{theme, ViewLayout};

/// Channel label side-panel.  Always registered every frame — passes `None`
/// when no data is loaded so the left-panel slot is held without rendering.
pub fn show(ctx: &egui::Context, layout: Option<&ViewLayout>) {
    egui::SidePanel::left("ch_labels")
        .exact_width(76.0)
        .resizable(false)
        .show_separator_line(true)
        .show(ctx, |ui| {
            let Some(l) = layout else { return; };
            let h = ui.available_height();
            let y_range = l.y_hi - l.y_lo;
            if y_range <= 0.0 { return; }
            for (i, name) in l.label_names.iter().enumerate() {
                let frac = ((l.y_hi - l.label_offsets[i]) / y_range) as f32;
                let y_px = ui.min_rect().top() + frac * h;
                ui.painter().text(
                    egui::pos2(ui.min_rect().right() - 6.0, y_px),
                    egui::Align2::RIGHT_CENTER,
                    name,
                    egui::FontId::proportional(theme::text::CHANNEL),
                    theme::TEXT,
                );
            }
        });
}
