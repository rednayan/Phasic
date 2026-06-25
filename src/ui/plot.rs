use eframe::egui;
use crate::data::PlotCache;
use crate::format::{format_time, format_uv};
use super::{theme, AppCmd};

/// A marker as handed to the plot for drawing + hit-testing (id-carrying so the
/// plot can report which marker was clicked/dragged).
pub struct PlotMarker<'a> {
    pub id:         u64,
    pub onset_s:    f64,
    pub duration_s: f64,
    pub text:       &'a str,
    pub selected:   bool,
}

/// All data the central-panel needs for one frame.  Assembled in
/// App::update() before any panel is shown, so the &PlotCache borrow
/// is scoped to the block that builds this struct.
pub struct PlotState<'a> {
    pub cache:       &'a PlotCache,
    pub ch_start:    usize,
    pub ch_end:      usize,
    pub y_hi:        f64,
    pub y_lo:        f64,
    pub view_x0:     f64,
    pub view_width:  f64,
    pub amplitude:   f64,
    pub uv_per_div:  f64,
    pub annotations: &'a [PlotMarker<'a>],
    /// Annotation edit mode is active (click adds a marker, drag sweeps a span).
    pub edit_mode:   bool,
    /// Onset of the span currently being drag-created, if any (for live preview).
    pub pending_onset: Option<f64>,
}

pub enum PlotContent<'a> {
    Error(&'a str),
    /// No cache yet: `loading` distinguishes "first load in progress" from
    /// "no file chosen".
    Idle { loading: bool },
    Ready(&'a PlotState<'a>),
}

pub fn show(ctx: &egui::Context, content: PlotContent<'_>) -> AppCmd {
    let mut cmd = AppCmd::default();

    egui::CentralPanel::default().show(ctx, |ui| {
        match content {
            PlotContent::Error(msg) => {
                ui.centered_and_justified(|ui| {
                    ui.label(
                        egui::RichText::new(format!("Error: {msg}"))
                            .color(theme::ERROR)
                            .size(theme::text::CHANNEL),
                    );
                });
            }
            PlotContent::Idle { loading } => {
                ui.centered_and_justified(|ui| {
                    if loading {
                        let n_dots = (ctx.input(|i| i.time) * 2.0) as usize % 4;
                        ui.label(
                            egui::RichText::new(format!("Loading{}", ".".repeat(n_dots)))
                                .size(theme::text::PLACEHOLDER)
                                .color(theme::TEXT_FAINT),
                        );
                    } else {
                        ui.label(
                            egui::RichText::new("Open a .bdf or .csv file to get started.")
                                .size(theme::text::PLACEHOLDER)
                                .color(theme::TEXT_FAINT),
                        );
                    }
                });
            }
            PlotContent::Ready(s) => {
                cmd = draw_plot(ui, ctx, s);
            }
        }
    });

    cmd
}

fn draw_plot(ui: &mut egui::Ui, ctx: &egui::Context, s: &PlotState<'_>) -> AppCmd {
    let mut cmd = AppCmd::default();

    let cache    = s.cache;
    let ch_start = s.ch_start;
    let ch_end   = s.ch_end;
    let y_hi     = s.y_hi;
    let y_lo     = s.y_lo;
    let x0       = s.view_x0;
    let x1       = x0 + s.view_width;
    let amp      = s.amplitude;

    const AXIS_H: f32 = 26.0;
    let full_rect = ui.available_rect_before_wrap();
    let plot_rect = egui::Rect::from_min_max(
        full_rect.min,
        egui::pos2(full_rect.max.x, full_rect.max.y - AXIS_H),
    );
    let axis_rect = egui::Rect::from_min_max(
        egui::pos2(full_rect.min.x, full_rect.max.y - AXIS_H),
        full_rect.max,
    );

    let resp    = ui.allocate_rect(full_rect, egui::Sense::click_and_drag());
    let painter = ui.painter_at(full_rect);

    painter.rect_filled(plot_rect, 0.0, theme::SURFACE);
    painter.rect_filled(axis_rect, 0.0, theme::AXIS_BG);

    // Coordinate transforms
    let pw = plot_rect.width() as f64;
    let ph = plot_rect.height() as f64;
    let to_px_x = |t: f64| -> f32 {
        (plot_rect.left() as f64 + (t - x0) / (x1 - x0) * pw) as f32
    };
    let to_px_y = |y: f64| -> f32 {
        (plot_rect.top() as f64 + (y_hi - y) / (y_hi - y_lo) * ph) as f32
    };

    // Time grid + X-axis tick labels (target ~8 ticks; always in seconds)
    let raw_interval = (x1 - x0) / 8.0;
    let exp      = raw_interval.log10().floor();
    let base     = 10f64.powf(exp);
    let interval = [1.0f64, 2.0, 5.0, 10.0]
        .iter()
        .map(|&m| m * base)
        .find(|&v| v >= raw_interval)
        .unwrap_or(10.0 * base);
    let mut tick = (x0 / interval).ceil() * interval;
    while tick <= x1 {
        let px = to_px_x(tick);
        // Vertical grid line (plot area only)
        painter.line_segment(
            [egui::pos2(px, plot_rect.top()), egui::pos2(px, plot_rect.bottom())],
            egui::Stroke::new(0.75, theme::GRID),
        );
        // Tick mark into the axis strip
        painter.line_segment(
            [egui::pos2(px, axis_rect.top()), egui::pos2(px, axis_rect.top() + 5.0)],
            egui::Stroke::new(1.0, theme::TICK),
        );
        painter.text(
            egui::pos2(px, axis_rect.center().y + 1.0),
            egui::Align2::CENTER_CENTER,
            format_time(tick),
            egui::FontId::proportional(theme::text::TICK),
            theme::TICK_LABEL,
        );
        tick += interval;
    }
    // Unit label at right end of axis
    painter.text(
        egui::pos2(axis_rect.right() - 4.0, axis_rect.center().y + 1.0),
        egui::Align2::RIGHT_CENTER,
        "s",
        egui::FontId::proportional(theme::text::UNIT),
        theme::UNIT_LABEL,
    );

    // Channel baselines + inter-channel separator lines
    for ch in ch_start..ch_end {
        let off = cache.offsets_uv[ch];
        let rh  = cache.row_height_uv;
        let cy  = to_px_y(off);
        painter.line_segment(
            [egui::pos2(plot_rect.left(), cy), egui::pos2(plot_rect.right(), cy)],
            egui::Stroke::new(1.0, theme::BASELINE),
        );
        if ch + 1 < ch_end {
            let sy = to_px_y(off - rh * 0.5);
            painter.line_segment(
                [egui::pos2(plot_rect.left(), sy), egui::pos2(plot_rect.right(), sy)],
                egui::Stroke::new(1.5, theme::SEPARATOR),
            );
        }
    }

    // Vertical cursor line
    if let Some(hover_pos) = ctx.pointer_hover_pos() {
        if plot_rect.contains(hover_pos) {
            painter.line_segment(
                [egui::pos2(hover_pos.x, plot_rect.top()), egui::pos2(hover_pos.x, plot_rect.bottom())],
                egui::Stroke::new(1.0, theme::CURSOR),
            );
            ctx.request_repaint();
        }
    }

    // Signal polylines — only points within the visible time window.
    for ch in ch_start..ch_end {
        let offset = cache.offsets_uv[ch];
        let ts     = &cache.timestamps;
        let trace  = &cache.traces[ch];
        let i_start = ts.partition_point(|&t| t < x0).saturating_sub(1);
        let i_end   = (ts.partition_point(|&t| t <= x1) + 1).min(ts.len());
        let points: Vec<egui::Pos2> = ts[i_start..i_end].iter()
            .zip(trace[i_start..i_end].iter())
            .map(|(&t, &v)| egui::pos2(to_px_x(t), to_px_y(v * amp + offset)))
            .collect();
        if points.len() >= 2 {
            painter.add(egui::Shape::line(points, egui::Stroke::new(1.5, theme::TRACE)));
        }
    }

    // Annotation markers — a vertical line (or shaded span for duration > 0) at
    // every onset in view, the selected one drawn bolder.  Labels are drawn
    // left-to-right (markers are onset-sorted) and skipped when they'd overlap
    // the previous label, so dense clusters stay readable; the selected label
    // always shows.  Zooming in reveals the skipped ones.
    let ann_font = egui::FontId::proportional(theme::text::ANNOTATION);
    let (top, bot) = (plot_rect.top(), plot_rect.bottom());
    let mut last_label_right = f32::NEG_INFINITY;
    for m in s.annotations {
        let end_s = m.onset_s + m.duration_s;
        if end_s < x0 || m.onset_s > x1 { continue; } // span outside the view
        let px = to_px_x(m.onset_s);
        let width = if m.selected { 2.0 } else { 1.0 };

        if m.duration_s > 0.0 {
            let end_px = to_px_x(end_s);
            painter.rect_filled(
                egui::Rect::from_min_max(egui::pos2(px, top), egui::pos2(end_px, bot)),
                0.0,
                theme::ANNOTATION_FILL,
            );
            painter.line_segment([egui::pos2(end_px, top), egui::pos2(end_px, bot)],
                egui::Stroke::new(width, theme::ANNOTATION));
        }
        painter.line_segment([egui::pos2(px, top), egui::pos2(px, bot)],
            egui::Stroke::new(width, theme::ANNOTATION));

        if m.text.is_empty() { continue; }
        let label_x = px + 3.0;
        if !m.selected && label_x <= last_label_right { continue; } // would overlap
        let galley = painter.layout_no_wrap(m.text.to_string(), ann_font.clone(), theme::ANNOTATION);
        let lw = galley.size().x;
        painter.galley(egui::pos2(label_x, top + 2.0), galley, theme::ANNOTATION);
        last_label_right = label_x + lw + 4.0; // 4px gap before the next label
    }

    // Scale bar label — bold-simulated by double-drawing with slight offset
    let sb_x    = to_px_x(x1 - (x1 - x0) * 0.005);
    let sb_y    = to_px_y(cache.offsets_uv[ch_end - 1] - cache.row_height_uv * 0.35);
    let sb_text = format_uv(s.uv_per_div);
    let sb_pos  = egui::pos2(sb_x, sb_y);
    let sb_font = egui::FontId::proportional(theme::text::SCALE_BAR);
    let sb_color = theme::TEXT;
    painter.text(sb_pos + egui::vec2(0.7, 0.0), egui::Align2::RIGHT_BOTTOM, &sb_text, sb_font.clone(), sb_color);
    painter.text(sb_pos, egui::Align2::RIGHT_BOTTOM, &sb_text, sb_font, sb_color);

    // ── Interactions ─────────────────────────────────────────────────────────
    let plot_width = resp.rect.width() as f64;
    let time_at = |sx: f32| -> f64 {
        x0 + (sx as f64 - plot_rect.left() as f64) / pw * (x1 - x0)
    };

    if s.edit_mode {
        // Hit-test the pointer against marker onset lines (and spans).
        let hit = |pos: egui::Pos2| -> Option<u64> {
            if !plot_rect.contains(pos) { return None; }
            const HIT: f32 = 6.0;
            let mut best: Option<(u64, f32)> = None;
            for m in s.annotations {
                let px = to_px_x(m.onset_s);
                let mut d = (pos.x - px).abs();
                if m.duration_s > 0.0 {
                    let epx = to_px_x(m.onset_s + m.duration_s);
                    if pos.x >= px && pos.x <= epx { d = 0.0; } else { d = d.min((pos.x - epx).abs()); }
                }
                if d <= HIT && best.map_or(true, |(_, bd)| d < bd) { best = Some((m.id, d)); }
            }
            best.map(|(id, _)| id)
        };

        let pointer = resp.interact_pointer_pos();

        // Live preview of the span being drag-created.
        if let (Some(onset), Some(p)) = (s.pending_onset, pointer) {
            let a = to_px_x(onset);
            let b = p.x.clamp(plot_rect.left(), plot_rect.right());
            let (lo, hi) = (a.min(b), a.max(b));
            painter.rect_filled(
                egui::Rect::from_min_max(egui::pos2(lo, plot_rect.top()), egui::pos2(hi, plot_rect.bottom())),
                0.0,
                theme::ANNOTATION_FILL,
            );
            for x in [lo, hi] {
                painter.line_segment(
                    [egui::pos2(x, plot_rect.top()), egui::pos2(x, plot_rect.bottom())],
                    egui::Stroke::new(1.0, theme::ANNOTATION),
                );
            }
        }

        // Drag sweeps a new span (markers are never moved by dragging);
        // a plain click adds an instant marker or selects an existing one.
        if resp.drag_started() {
            if let Some(p) = pointer {
                cmd.ann_span_begin = Some(time_at(p.x).max(0.0));
            }
        }
        if resp.drag_stopped() {
            if let Some(p) = pointer {
                cmd.ann_span_commit = Some(time_at(p.x).max(0.0));
            }
        }
        if resp.clicked() {
            if let Some(p) = pointer {
                match hit(p) {
                    Some(id) => cmd.ann_select = Some(id),
                    None     => cmd.ann_add_at = Some(time_at(p.x).max(0.0)),
                }
            }
        }
    } else if resp.dragged_by(egui::PointerButton::Primary) {
        let dx = resp.drag_delta().x as f64;
        if plot_width > 0.0 {
            cmd.new_view_x0 = Some(s.view_x0 - dx * (s.view_width / plot_width));
        }
    }

    if resp.hovered() {
        let scroll = ctx.input(|i| i.smooth_scroll_delta.y);
        let shift  = ctx.input(|i| i.modifiers.shift);
        if scroll != 0.0 {
            if shift {
                cmd.amp_multiply = Some(if scroll > 0.0 { 1.25 } else { 1.0 / 1.25 });
            } else {
                let factor     = if scroll > 0.0 { 0.85_f64 } else { 1.0 / 0.85 };
                let anchor_frac = ctx.input(|i| i.pointer.hover_pos())
                    .map(|p| ((p.x - resp.rect.left()) / resp.rect.width())
                        .clamp(0.0, 1.0) as f64)
                    .unwrap_or(0.5);
                cmd.zoom = Some((factor, anchor_frac));
            }
        }
    }

    cmd
}
