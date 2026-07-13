//! Self-contained plot widget: channel-label gutter, trace area, time axis, and
//! both scrollbars, all drawn within one rect.  This lets a plot live anywhere
//! (a `CentralPanel` today, a tiling pane later) without relying on surrounding
//! egui panels.

use super::{theme, AppCmd, N_VISIBLE};
use crate::data::PlotCache;
use crate::format::{format_time, format_uv};
use eframe::egui;

/// A marker as handed to the plot for drawing + hit-testing (id-carrying so the
/// plot can report which marker was clicked/dragged).
pub struct PlotMarker<'a> {
    pub id: u64,
    pub onset_s: f64,
    pub duration_s: f64,
    pub text: &'a str,
    pub selected: bool,
}

/// Everything one plot needs for a frame.  Assembled in `App::update` before the
/// widget is shown, so the `&PlotCache` borrow is scoped to that block.
pub struct PlotState<'a> {
    pub cache: &'a PlotCache,
    /// Dimmed original (ASR-off) cache drawn under `cache` for comparison; `None`
    /// when ASR is inactive.  Same window / scale / channel order as `cache`, so
    /// its traces index by the same `vis_src` and use the same amp/offset mapping.
    pub ghost: Option<&'a PlotCache>,
    /// ASR calibration window `(start_s, end_s)` to shade behind the traces; `None`
    /// when ASR is inactive.
    pub calib_window: Option<(f64, f64)>,
    pub y_hi: f64,
    pub y_lo: f64,
    pub view_x0: f64,
    pub view_width: f64,
    pub amplitude: f64,
    pub uv_per_div: f64,
    pub annotations: &'a [PlotMarker<'a>],
    /// What a plot-body drag does (annotate span / crop select / pan).
    pub mode: super::PlotMode,
    /// Onset of the span currently being drag-created, if any (for live preview).
    pub pending_onset: Option<f64>,
    /// Committed crop keep-regions `(start_s, end_s)`; empty = uncropped.
    pub crops: &'a [(f64, f64)],
    /// Id of the selected crop region's range (drawn emphasised), if any.
    pub crop_sel: Option<(f64, f64)>,
    /// Anchor of an in-progress crop drag (for the live preview band).
    pub crop_pending: Option<f64>,
    // ── Projected channels (on-screen rows) + scrollbar state ─────────────────
    /// On-screen rows → source channel index (into `cache.traces`).
    pub vis_src: &'a [usize],
    /// On-screen rows → stacking offset (µV).
    pub vis_offset: &'a [f64],
    /// On-screen rows → display name.
    pub vis_names: &'a [String],
    pub n_total: usize,
    pub max_scroll: usize,
    pub ch_scroll: usize,
    pub ch_scroll_f: f64,
    pub duration_s: f64,
    pub zoomed_in: bool,
}

pub enum PlotContent<'a> {
    Error(&'a str),
    /// No cache yet: `loading` distinguishes "first load in progress" from
    /// "no file chosen".
    Idle {
        loading: bool,
    },
    Ready(&'a PlotState<'a>),
}

// Widget chrome sizes.
const LABEL_W: f32 = 76.0;
const SCROLL_W: f32 = 14.0;
const AXIS_H: f32 = 26.0;
const HSCROLL_H: f32 = 14.0;

/// Show the plot within an existing `Ui` (fills its available rect).
pub fn show_in(ui: &mut egui::Ui, content: PlotContent<'_>) -> AppCmd {
    match content {
        PlotContent::Error(msg) => {
            ui.centered_and_justified(|ui| {
                ui.label(
                    egui::RichText::new(format!("Error: {msg}"))
                        .color(theme::ERROR)
                        .size(theme::text::CHANNEL),
                );
            });
            AppCmd::default()
        }
        PlotContent::Idle { loading } => {
            if loading {
                super::loading::Busy::new("Loading").centered(ui, ui.max_rect());
            } else {
                ui.centered_and_justified(|ui| {
                    ui.label(
                        egui::RichText::new("Open a .bdf or .csv file to get started.")
                            .size(theme::text::PLACEHOLDER)
                            .color(theme::TEXT_FAINT),
                    );
                });
            }
            AppCmd::default()
        }
        PlotContent::Ready(s) => draw_widget(ui, s),
    }
}

/// Lay out the sub-rects and draw the gutter, plot, axis, and scrollbars.
fn draw_widget(ui: &mut egui::Ui, s: &PlotState<'_>) -> AppCmd {
    let ctx = ui.ctx().clone();
    let mut cmd = AppCmd::default();

    let full = ui.available_rect_before_wrap();
    let hscroll_on = s.zoomed_in;
    let mid_left = full.left() + LABEL_W;
    let mid_right = full.right() - SCROLL_W;
    let plot_bottom = full.bottom() - if hscroll_on { HSCROLL_H } else { 0.0 };

    let labels_rect = egui::Rect::from_min_max(full.min, egui::pos2(mid_left, full.bottom()));
    let chscroll_rect = egui::Rect::from_min_max(egui::pos2(mid_right, full.top()), full.max);
    let plot_rect = egui::Rect::from_min_max(
        egui::pos2(mid_left, full.top()),
        egui::pos2(mid_right, plot_bottom - AXIS_H),
    );
    let axis_rect = egui::Rect::from_min_max(
        egui::pos2(mid_left, plot_bottom - AXIS_H),
        egui::pos2(mid_right, plot_bottom),
    );
    let content_rect = egui::Rect::from_min_max(
        egui::pos2(mid_left, full.top()),
        egui::pos2(mid_right, plot_bottom),
    );

    // ── Backgrounds + gutter separator ────────────────────────────────────────
    let bg = ui.painter_at(full);
    bg.rect_filled(labels_rect, 0.0, theme::PANEL);
    bg.rect_filled(plot_rect, 0.0, theme::SURFACE);
    bg.rect_filled(axis_rect, 0.0, theme::AXIS_BG);
    bg.line_segment(
        [
            egui::pos2(mid_left, full.top()),
            egui::pos2(mid_left, full.bottom()),
        ],
        egui::Stroke::new(theme::BORDER_W, theme::BORDER),
    );

    // ── Plot + axis + annotations ─────────────────────────────────────────────
    let resp = ui.allocate_rect(content_rect, egui::Sense::click_and_drag());
    let painter = ui.painter_at(content_rect);
    draw_plot(&ctx, &resp, &painter, plot_rect, axis_rect, s, &mut cmd);

    // ── Channel-label gutter (mapped over the plot rect so names align with
    //    the traces' baselines exactly) ──────────────────────────────────────
    let y_range = s.y_hi - s.y_lo;
    if y_range > 0.0 {
        let lp = ui.painter_at(labels_rect);
        for (name, &off) in s.vis_names.iter().zip(s.vis_offset.iter()) {
            let frac = ((s.y_hi - off) / y_range) as f32;
            let y = plot_rect.top() + frac * plot_rect.height();
            lp.text(
                egui::pos2(labels_rect.right() - 6.0, y),
                egui::Align2::RIGHT_CENTER,
                name,
                egui::FontId::proportional(theme::text::CHANNEL),
                theme::TEXT,
            );
        }
    }

    // ── Scrollbars ────────────────────────────────────────────────────────────
    draw_ch_scrollbar(ui, chscroll_rect, s, &mut cmd);
    if hscroll_on {
        let hscroll_rect = egui::Rect::from_min_max(
            egui::pos2(mid_left, plot_bottom),
            egui::pos2(mid_right, full.bottom()),
        );
        draw_h_scrollbar(ui, hscroll_rect, s, &mut cmd);
    }

    cmd
}

/// Draw the traces, grid, axis, cursor, and annotations into `plot_rect` /
/// `axis_rect`, and translate pointer interaction on `resp` into commands.
fn draw_plot(
    ctx: &egui::Context,
    resp: &egui::Response,
    painter: &egui::Painter,
    plot_rect: egui::Rect,
    axis_rect: egui::Rect,
    s: &PlotState<'_>,
    cmd: &mut AppCmd,
) {
    let cache = s.cache;
    let y_hi = s.y_hi;
    let y_lo = s.y_lo;
    let x0 = s.view_x0;
    let x1 = x0 + s.view_width;
    let amp = s.amplitude;

    let pw = plot_rect.width() as f64;
    let ph = plot_rect.height() as f64;
    let to_px_x = |t: f64| -> f32 { (plot_rect.left() as f64 + (t - x0) / (x1 - x0) * pw) as f32 };
    let to_px_y =
        |y: f64| -> f32 { (plot_rect.top() as f64 + (y_hi - y) / (y_hi - y_lo) * ph) as f32 };

    // ASR calibration window — a translucent band behind everything, marking the
    // clean reference segment the model was learned from.
    if let Some((cs, ce)) = s.calib_window {
        let (l, r) = (plot_rect.left(), plot_rect.right());
        let x_a = to_px_x(cs).clamp(l, r);
        let x_b = to_px_x(ce).clamp(l, r);
        if x_b > x_a {
            painter.rect_filled(
                egui::Rect::from_min_max(egui::pos2(x_a, plot_rect.top()), egui::pos2(x_b, plot_rect.bottom())),
                0.0,
                theme::CALIB_BAND,
            );
        }
    }

    // Time grid + X-axis tick labels (target ~8 ticks; always in seconds).
    let raw_interval = (x1 - x0) / 8.0;
    let exp = raw_interval.log10().floor();
    let base = 10f64.powf(exp);
    let interval = [1.0f64, 2.0, 5.0, 10.0]
        .iter()
        .map(|&m| m * base)
        .find(|&v| v >= raw_interval)
        .unwrap_or(10.0 * base);
    let mut tick = (x0 / interval).ceil() * interval;
    while tick <= x1 {
        let px = to_px_x(tick);
        painter.line_segment(
            [
                egui::pos2(px, plot_rect.top()),
                egui::pos2(px, plot_rect.bottom()),
            ],
            egui::Stroke::new(0.75, theme::GRID),
        );
        painter.line_segment(
            [
                egui::pos2(px, axis_rect.top()),
                egui::pos2(px, axis_rect.top() + 5.0),
            ],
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
    painter.text(
        egui::pos2(axis_rect.right() - 4.0, axis_rect.center().y + 1.0),
        egui::Align2::RIGHT_CENTER,
        "s",
        egui::FontId::proportional(theme::text::UNIT),
        theme::UNIT_LABEL,
    );

    // Channel baselines + inter-channel separators (over the projected rows).
    let n_vis = s.vis_offset.len();
    for k in 0..n_vis {
        let off = s.vis_offset[k];
        let cy = to_px_y(off);
        painter.line_segment(
            [
                egui::pos2(plot_rect.left(), cy),
                egui::pos2(plot_rect.right(), cy),
            ],
            egui::Stroke::new(1.0, theme::BASELINE),
        );
        if k + 1 < n_vis {
            let sy = to_px_y((off + s.vis_offset[k + 1]) * 0.5);
            painter.line_segment(
                [
                    egui::pos2(plot_rect.left(), sy),
                    egui::pos2(plot_rect.right(), sy),
                ],
                egui::Stroke::new(1.5, theme::SEPARATOR),
            );
        }
    }

    // Vertical cursor line.
    if let Some(hover_pos) = ctx.pointer_hover_pos() {
        if plot_rect.contains(hover_pos) {
            painter.line_segment(
                [
                    egui::pos2(hover_pos.x, plot_rect.top()),
                    egui::pos2(hover_pos.x, plot_rect.bottom()),
                ],
                egui::Stroke::new(1.0, theme::CURSOR),
            );
            ctx.request_repaint();
        }
    }

    // Signal polylines — projected rows; only points within the visible window.
    for k in 0..n_vis {
        let src = s.vis_src[k];
        let offset = s.vis_offset[k];

        // Dimmed original ghost underneath (ASR cleaned-vs-original comparison).
        if let Some(g) = s.ghost {
            if let Some(gtrace) = g.traces.get(src) {
                let gts = &g.timestamps;
                let i0 = gts.partition_point(|&t| t < x0).saturating_sub(1);
                let i1 = (gts.partition_point(|&t| t <= x1) + 1).min(gts.len());
                let gpts: Vec<egui::Pos2> = gts[i0..i1]
                    .iter()
                    .zip(gtrace[i0..i1].iter())
                    .map(|(&t, &v)| egui::pos2(to_px_x(t), to_px_y(v * amp + offset)))
                    .collect();
                if gpts.len() >= 2 {
                    painter.add(egui::Shape::line(gpts, egui::Stroke::new(1.0, theme::GHOST)));
                }
            }
        }

        let ts = &cache.timestamps;
        let trace = &cache.traces[src];
        let i_start = ts.partition_point(|&t| t < x0).saturating_sub(1);
        let i_end = (ts.partition_point(|&t| t <= x1) + 1).min(ts.len());
        let points: Vec<egui::Pos2> = ts[i_start..i_end]
            .iter()
            .zip(trace[i_start..i_end].iter())
            .map(|(&t, &v)| egui::pos2(to_px_x(t), to_px_y(v * amp + offset)))
            .collect();
        if points.len() >= 2 {
            // Cleaned trace pops in the ASR accent when a ghost is shown.
            let color = if s.ghost.is_some() { theme::ASR_CLEAN } else { theme::TRACE };
            painter.add(egui::Shape::line(points, egui::Stroke::new(1.5, color)));
        }
    }

    // Annotation markers — vertical line (or shaded span), collision-skipped
    // labels (the selected one always shows).
    let ann_font = egui::FontId::proportional(theme::text::ANNOTATION);
    let (top, bot) = (plot_rect.top(), plot_rect.bottom());
    let mut last_label_right = f32::NEG_INFINITY;
    for m in s.annotations {
        let end_s = m.onset_s + m.duration_s;
        if end_s < x0 || m.onset_s > x1 {
            continue;
        }
        let px = to_px_x(m.onset_s);
        let width = if m.selected { 2.0 } else { 1.0 };

        if m.duration_s > 0.0 {
            let end_px = to_px_x(end_s);
            painter.rect_filled(
                egui::Rect::from_min_max(egui::pos2(px, top), egui::pos2(end_px, bot)),
                0.0,
                theme::ANNOTATION_FILL,
            );
            painter.line_segment(
                [egui::pos2(end_px, top), egui::pos2(end_px, bot)],
                egui::Stroke::new(width, theme::ANNOTATION),
            );
        }
        painter.line_segment(
            [egui::pos2(px, top), egui::pos2(px, bot)],
            egui::Stroke::new(width, theme::ANNOTATION),
        );

        if m.text.is_empty() {
            continue;
        }
        let label_x = px + 3.0;
        if !m.selected && label_x <= last_label_right {
            continue;
        }
        let galley =
            painter.layout_no_wrap(m.text.to_string(), ann_font.clone(), theme::ANNOTATION);
        let lw = galley.size().x;
        painter.galley(egui::pos2(label_x, top + 2.0), galley, theme::ANNOTATION);
        last_label_right = label_x + lw + 4.0;
    }

    // Crop: dim everything outside the kept regions and mark each region's edges.
    // A drag in progress previews the anchor→pointer band as an extra region.
    let (l, r) = (plot_rect.left(), plot_rect.right());
    let preview = match (s.crop_pending, ctx.pointer_hover_pos()) {
        (Some(anchor), Some(p)) => {
            let t = x0 + (p.x.clamp(l, r) as f64 - l as f64) / pw * (x1 - x0);
            Some((anchor.min(t), anchor.max(t)))
        }
        _ => None,
    };
    let mut bands: Vec<(f64, f64)> = s.crops.to_vec();
    if let Some(b) = preview {
        bands.push(b);
    }
    if !bands.is_empty() {
        // Pixel keep-spans, clamped to the plot, used to compute the dimmed gaps.
        let mut spans: Vec<(f32, f32)> = bands
            .iter()
            .map(|&(cs, ce)| (to_px_x(cs).clamp(l, r), to_px_x(ce).clamp(l, r)))
            .filter(|(a, b)| b > a)
            .collect();
        spans.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        // Dim the gaps between kept spans (merging overlaps via a running edge).
        let mut x = l;
        for &(a, b) in &spans {
            if a > x {
                painter.rect_filled(
                    egui::Rect::from_min_max(egui::pos2(x, top), egui::pos2(a, bot)),
                    0.0,
                    theme::CROP_DIM,
                );
            }
            x = x.max(b);
        }
        if x < r {
            painter.rect_filled(
                egui::Rect::from_min_max(egui::pos2(x, top), egui::pos2(r, bot)),
                0.0,
                theme::CROP_DIM,
            );
        }
        // Edge lines per region (selected region drawn thicker).
        for &(cs, ce) in &bands {
            let sel = s.crop_sel == Some((cs, ce));
            let w = if sel { 2.5 } else { 1.5 };
            for t in [cs, ce] {
                let px = to_px_x(t).clamp(l, r);
                painter.line_segment(
                    [egui::pos2(px, top), egui::pos2(px, bot)],
                    egui::Stroke::new(w, theme::CROP_EDGE),
                );
            }
        }
    }

    // Scale bar — a vertical I-beam exactly one division (one channel row) tall,
    // labelled with that division's amplitude in µV.  One division is a fixed
    // screen height, so the bar stays put while the label tracks the amplitude.
    // Drawn in the plot painter so it bakes into a future PNG export, and kept at
    // the bottom-left so the floating nav overlay (bottom-right) never covers it.
    // Skipped when nothing is visible.
    if n_vis > 0 && (y_hi - y_lo) > 0.0 {
        let cap = 4.0;
        let bar_x = plot_rect.left() + 12.0 + cap;
        // Pinned to the bottom of the plot, one division tall.
        let div_px = (cache.row_height_uv / (y_hi - y_lo) * ph) as f32;
        let bar_bot = plot_rect.bottom();
        let bar_top = bar_bot - div_px;
        let stroke = egui::Stroke::new(1.5, theme::TEXT);
        // Vertical bar + end caps (I-beam).
        painter.line_segment(
            [egui::pos2(bar_x, bar_top), egui::pos2(bar_x, bar_bot)],
            stroke,
        );
        painter.line_segment(
            [
                egui::pos2(bar_x - cap, bar_top),
                egui::pos2(bar_x + cap, bar_top),
            ],
            stroke,
        );
        painter.line_segment(
            [
                egui::pos2(bar_x - cap, bar_bot),
                egui::pos2(bar_x + cap, bar_bot),
            ],
            stroke,
        );
        // Label to the right of the bar's midpoint — faux-bold by double drawing.
        let sb_text = format_uv(s.uv_per_div);
        let sb_font = egui::FontId::proportional(theme::text::SCALE_BAR);
        let lbl = egui::pos2(bar_x + cap + 4.0, (bar_top + bar_bot) * 0.5);
        painter.text(
            lbl + egui::vec2(0.7, 0.0),
            egui::Align2::LEFT_CENTER,
            &sb_text,
            sb_font.clone(),
            theme::TEXT,
        );
        painter.text(
            lbl,
            egui::Align2::LEFT_CENTER,
            &sb_text,
            sb_font,
            theme::TEXT,
        );
    }

    // ── Interactions ─────────────────────────────────────────────────────────
    let plot_width = plot_rect.width() as f64;
    let time_at = |sx: f32| -> f64 { x0 + (sx as f64 - plot_rect.left() as f64) / pw * (x1 - x0) };
    // Report the hovered time (for a topomap of this file to sample at).
    if let Some(hp) = ctx.pointer_hover_pos() {
        if plot_rect.contains(hp) {
            cmd.hover_time = Some(time_at(hp.x).clamp(0.0, s.duration_s));
        }
    }
    // Any pointer interaction in the plot body focuses this pane.
    if resp.clicked()
        || resp.dragged()
        || (resp.hovered() && ctx.input(|i| i.smooth_scroll_delta.y != 0.0))
    {
        cmd.focus_requested = true;
    }

    if s.mode == super::PlotMode::Annotate {
        let hit = |pos: egui::Pos2| -> Option<u64> {
            if !plot_rect.contains(pos) {
                return None;
            }
            const HIT: f32 = 6.0;
            let mut best: Option<(u64, f32)> = None;
            for m in s.annotations {
                let px = to_px_x(m.onset_s);
                let mut d = (pos.x - px).abs();
                if m.duration_s > 0.0 {
                    let epx = to_px_x(m.onset_s + m.duration_s);
                    if pos.x >= px && pos.x <= epx {
                        d = 0.0;
                    } else {
                        d = d.min((pos.x - epx).abs());
                    }
                }
                if d <= HIT && best.map_or(true, |(_, bd)| d < bd) {
                    best = Some((m.id, d));
                }
            }
            best.map(|(id, _)| id)
        };

        let pointer = resp.interact_pointer_pos();

        if let (Some(onset), Some(p)) = (s.pending_onset, pointer) {
            let a = to_px_x(onset);
            let b = p.x.clamp(plot_rect.left(), plot_rect.right());
            let (lo, hi) = (a.min(b), a.max(b));
            painter.rect_filled(
                egui::Rect::from_min_max(
                    egui::pos2(lo, plot_rect.top()),
                    egui::pos2(hi, plot_rect.bottom()),
                ),
                0.0,
                theme::ANNOTATION_FILL,
            );
            for x in [lo, hi] {
                painter.line_segment(
                    [
                        egui::pos2(x, plot_rect.top()),
                        egui::pos2(x, plot_rect.bottom()),
                    ],
                    egui::Stroke::new(1.0, theme::ANNOTATION),
                );
            }
        }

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
                    None => cmd.ann_add_at = Some(time_at(p.x).max(0.0)),
                }
            }
        }
    } else if s.mode == super::PlotMode::Crop {
        // Drag selects the keep-range (anchor → release).
        if resp.drag_started() {
            if let Some(p) = resp.interact_pointer_pos() {
                cmd.crop_begin = Some(time_at(p.x).max(0.0));
            }
        }
        if resp.drag_stopped() {
            if let Some(p) = resp.interact_pointer_pos() {
                cmd.crop_commit = Some(time_at(p.x).max(0.0));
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
        let shift = ctx.input(|i| i.modifiers.shift);
        if scroll != 0.0 {
            if shift {
                cmd.amp_multiply = Some(if scroll > 0.0 { 1.25 } else { 1.0 / 1.25 });
            } else {
                let factor = if scroll > 0.0 { 0.85_f64 } else { 1.0 / 0.85 };
                let anchor_frac = ctx
                    .input(|i| i.pointer.hover_pos())
                    .map(|p| ((p.x - plot_rect.left()) / plot_rect.width()).clamp(0.0, 1.0) as f64)
                    .unwrap_or(0.5);
                cmd.zoom = Some((factor, anchor_frac));
            }
        }
    }
}

/// Vertical channel scrollbar within `rect`.
fn draw_ch_scrollbar(ui: &mut egui::Ui, rect: egui::Rect, s: &PlotState<'_>, cmd: &mut AppCmd) {
    if s.n_total == 0 {
        return;
    }
    let resp = ui.allocate_rect(rect, egui::Sense::drag());
    let active = resp.hovered() || resp.dragged();
    let pad = if active { 1.0_f32 } else { 2.0 };
    let thumb_color = if s.max_scroll == 0 {
        theme::SCROLL_THUMB_DISABLED
    } else if active {
        theme::SCROLL_THUMB_HOVER
    } else {
        theme::SCROLL_THUMB
    };

    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 0.0, theme::SCROLL_TRACK);

    let thumb_frac_top = s.ch_scroll as f32 / s.n_total as f32;
    let thumb_frac_h = N_VISIBLE.min(s.n_total) as f32 / s.n_total as f32;
    let thumb_y = rect.top() + thumb_frac_top * rect.height();
    let thumb_h = (thumb_frac_h * rect.height()).max(20.0);
    painter.rect_filled(
        egui::Rect::from_min_size(
            egui::pos2(rect.left() + pad, thumb_y),
            egui::vec2(rect.width() - pad * 2.0, thumb_h),
        ),
        3.0,
        thumb_color,
    );

    if resp.drag_started() || resp.dragged() {
        let base = if resp.drag_started() {
            s.ch_scroll as f64
        } else {
            s.ch_scroll_f
        };
        let delta = if resp.dragged() {
            resp.drag_delta().y as f64 / rect.height() as f64 * s.n_total as f64
        } else {
            0.0
        };
        let new_f = (base + delta).clamp(0.0, s.max_scroll as f64);
        cmd.ch_scroll = Some((new_f.round() as usize, new_f));
    }
}

/// Horizontal time scrollbar within `rect`.
fn draw_h_scrollbar(ui: &mut egui::Ui, rect: egui::Rect, s: &PlotState<'_>, cmd: &mut AppCmd) {
    let resp = ui.allocate_rect(rect, egui::Sense::drag());
    let active = resp.hovered() || resp.dragged();
    let pad = if active { 1.0_f32 } else { 2.0 };
    let thumb_color = if active {
        theme::SCROLL_THUMB_HOVER
    } else {
        theme::SCROLL_THUMB
    };

    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 0.0, theme::SCROLL_TRACK);

    let thumb_frac_left = (s.view_x0 / s.duration_s) as f32;
    let thumb_frac_w = (s.view_width / s.duration_s) as f32;
    let thumb_x = rect.left() + thumb_frac_left * rect.width();
    let thumb_w = (thumb_frac_w * rect.width()).max(20.0);
    painter.rect_filled(
        egui::Rect::from_min_size(
            egui::pos2(thumb_x, rect.top() + pad),
            egui::vec2(thumb_w, rect.height() - pad * 2.0),
        ),
        3.0,
        thumb_color,
    );

    if resp.dragged() {
        let dx = resp.drag_delta().x as f64;
        let new_x0 = (s.view_x0 + dx / rect.width() as f64 * s.duration_s)
            .clamp(0.0, (s.duration_s - s.view_width).max(0.0));
        cmd.new_view_x0 = Some(new_x0);
    }
}
