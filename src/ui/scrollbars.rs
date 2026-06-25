use eframe::egui;
use super::{theme, AppCmd, N_VISIBLE};

/// Vertical channel scrollbar.  Always registered every frame (even when
/// n_total == 0) so the right-panel slot is never missing.
pub fn show_ch(
    ctx:          &egui::Context,
    n_total:      usize,
    ch_scroll:    usize,
    ch_scroll_f:  f64,
) -> AppCmd {
    let mut cmd = AppCmd::default();
    let max_scroll = n_total.saturating_sub(N_VISIBLE);

    egui::SidePanel::right("ch_scrollbar")
        .exact_width(14.0)
        .resizable(false)
        .show_separator_line(false)
        .frame(egui::Frame::none())
        .show(ctx, |ui| {
            if n_total == 0 { return; }

            let rect = ui.available_rect_before_wrap();
            let resp = ui.allocate_rect(rect, egui::Sense::drag());
            let active = resp.hovered() || resp.dragged();
            let pad = if active { 1.0_f32 } else { 2.0 };
            let thumb_color = if max_scroll == 0 {
                theme::SCROLL_THUMB_DISABLED
            } else if active {
                theme::SCROLL_THUMB_HOVER
            } else {
                theme::SCROLL_THUMB
            };

            let painter = ui.painter();
            painter.rect_filled(rect, 0.0, theme::SCROLL_TRACK);

            let thumb_frac_top = ch_scroll as f32 / n_total as f32;
            let thumb_frac_h   = N_VISIBLE.min(n_total) as f32 / n_total as f32;
            let thumb_y = rect.top() + thumb_frac_top * rect.height();
            let thumb_h = (thumb_frac_h * rect.height()).max(20.0);
            painter.rect_filled(
                egui::Rect::from_min_size(
                    egui::pos2(rect.left() + pad, thumb_y),
                    egui::vec2(rect.width() - pad * 2.0, thumb_h),
                ),
                3.0, thumb_color,
            );

            if resp.drag_started() || resp.dragged() {
                // On drag start, reset the accumulator to the current integer scroll.
                let base = if resp.drag_started() { ch_scroll as f64 } else { ch_scroll_f };
                let delta = if resp.dragged() {
                    resp.drag_delta().y as f64 / rect.height() as f64 * n_total as f64
                } else {
                    0.0
                };
                let new_f = (base + delta).clamp(0.0, max_scroll as f64);
                cmd.ch_scroll = Some((new_f.round() as usize, new_f));
            }
        });

    cmd
}

/// Horizontal time scrollbar.  Only registered when the view is zoomed in.
pub fn show_h(
    ctx:         &egui::Context,
    view_x0:     f64,
    view_width:  f64,
    duration_s:  f64,
) -> AppCmd {
    let mut cmd = AppCmd::default();

    egui::TopBottomPanel::bottom("h_scroll")
        .exact_height(14.0)
        .show_separator_line(false)
        .frame(egui::Frame::none())
        .show(ctx, |ui| {
            let rect = ui.available_rect_before_wrap();
            let resp = ui.allocate_rect(rect, egui::Sense::drag());
            let active = resp.hovered() || resp.dragged();
            let pad = if active { 1.0_f32 } else { 2.0 };
            let thumb_color = if active {
                theme::SCROLL_THUMB_HOVER
            } else {
                theme::SCROLL_THUMB
            };

            let painter = ui.painter();
            painter.rect_filled(rect, 0.0, theme::SCROLL_TRACK);

            let thumb_frac_left = (view_x0 / duration_s) as f32;
            let thumb_frac_w    = (view_width / duration_s) as f32;
            let thumb_x = rect.left() + thumb_frac_left * rect.width();
            let thumb_w = (thumb_frac_w * rect.width()).max(20.0);
            painter.rect_filled(
                egui::Rect::from_min_size(
                    egui::pos2(thumb_x, rect.top() + pad),
                    egui::vec2(thumb_w, rect.height() - pad * 2.0),
                ),
                3.0, thumb_color,
            );

            if resp.dragged() {
                let dx = resp.drag_delta().x as f64;
                let new_x0 = (view_x0 + dx / rect.width() as f64 * duration_s)
                    .clamp(0.0, (duration_s - view_width).max(0.0));
                cmd.new_view_x0 = Some(new_x0);
            }
        });

    cmd
}
