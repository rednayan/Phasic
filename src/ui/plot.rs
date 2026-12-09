//! Self-contained plot widget: channel-label gutter, trace area, time axis, and
//! both scrollbars, all drawn within one rect.  This lets a plot live anywhere
//! (a `CentralPanel` today, a tiling pane later) without relying on surrounding
//! egui panels.

use super::{theme, AppCmd};
use crate::data::PlotCache;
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

/// One classified span of a model's prediction track (a hypnogram bar).  Unlike
/// [`PlotMarker`] these tile the timeline edge-to-edge and each carries its own colour
/// index, so they get their own lane rather than sharing the annotation overlay.
pub struct PredSpan<'a> {
    pub start_s: f64,
    pub end_s: f64,
    /// Class index — drives the colour via [`theme::categorical`].
    pub class: usize,
    pub label: &'a str,
}

/// A **detector's** track: one class's probability per window, drawn as a step curve in
/// place of the argmax bars.
///
/// Exists because argmax is the wrong lens for a rare-event model.  A binary head trained
/// on ~1% positives is typically well-ranked but badly calibrated — it can order a
/// recording perfectly while never crossing 0.5 — so [`PredSpan`] collapses the whole
/// timeline into one flat bar and throws away the only thing the model computed well.
/// The curve keeps it.
pub struct PredCurve<'a> {
    /// `(start_s, end_s, p)` per window, unmerged, in recording time.
    pub points: &'a [(f64, f64, f32)],
    /// Class index — drives the colour via [`theme::categorical`].
    pub class: usize,
    /// User-chosen detection threshold in `[0, 1]`, drawn as a highlighted horizontal line.
    pub threshold: Option<f32>,
}

/// One BCI calibration window or live-decoding sliding bracket shaded onto the
/// EEG plot so the user can see *exactly* which signal slices feed the BCI model.
#[derive(Clone)]
pub struct BciOverlaySpan {
    pub start_s:     f64,
    pub end_s:       f64,
    /// `Some(idx)` = class-colored calibration window; `None` = live sliding decode bracket.
    pub class_color: Option<usize>,
    /// Short pill label painted at the top of the window (e.g. `"CAL · target"`, `"DECODE"`).
    pub label:       String,
    /// `true` for an actively filling capture window or the live sliding bracket.
    pub active:      bool,
}

/// Everything one plot needs for a frame.  Assembled in `App::update` before the
/// widget is shown, so the `&PlotCache` borrow is scoped to that block.
pub struct PlotState<'a> {
    pub cache: &'a PlotCache,
    /// Dimmed original (pre-cleaning) cache drawn under `cache` for comparison; `None`
    /// when neither ASR nor ZapLine-plus is active.  Same window / scale / channel order
    /// as `cache`, so its traces index by the same `vis_src` and use the same amp/offset
    /// mapping.
    pub ghost: Option<&'a PlotCache>,
    /// Legend label for the cleaned trace when `ghost` is `Some` (e.g. `"ASR cleaned"`,
    /// `"ZapLine cleaned"`, or `"ASR + ZapLine"`).
    pub ghost_label: &'a str,
    /// ASR calibration window `(start_s, end_s)` to shade behind the traces; `None`
    /// when ASR is inactive.
    pub calib_window: Option<(f64, f64)>,
    /// Whether `calib_window` is a **live** calibration being recorded right now (draw it
    /// prominently, with a "CALIBRATING" label) vs. a settled reference window (subtle).
    pub calib_active: bool,
    /// BCI calibration windows & live decoding sliding bracket (empty when BCI decoder inactive).
    pub bci_overlays: &'a [BciOverlaySpan],
    pub y_hi: f64,
    pub y_lo: f64,
    pub view_x0: f64,
    pub view_width: f64,
    /// Offset (s) added to axis-tick / cursor time *labels* so they read on the shared
    /// session clock instead of this stream's local `index / sfreq`.  `0.0` for every
    /// file and solo stream; geometry (`view_x0`, decode) stays in local time — only the
    /// displayed number shifts.  See [`crate::data::session_clock`].
    pub time_origin: f64,
    pub amplitude: f64,
    pub uv_per_div: f64,
    /// The scale-bar caption: what one row means, in each group's own unit.  One line for
    /// a single-modality document ("50 µV/div"); one line *per group* when several share
    /// the plot ("accel  0.5 g/div" / "gyro  500 °/s/div") — the bar is one row tall and
    /// every group is normalised to a row, so a single bar still describes them all.
    pub scale_label: &'a str,
    pub annotations: &'a [PlotMarker<'a>],
    /// Model predictions to draw in their own lane below the traces.  **Empty is the
    /// normal case** and costs the lane no height at all, so every recording that has
    /// never been scored lays out exactly as it did before the lane existed.
    pub predictions: &'a [PredSpan<'a>],
    /// Draw the lane as a probability curve instead of class bars.  `Some` overrides
    /// `predictions` for *rendering* only; both come from the same run, so the lane still
    /// appears (and takes height) exactly when there is a result to show.
    pub prediction_curve: Option<PredCurve<'a>>,
    /// Gutter caption for the prediction lane — the model that produced it.
    pub prediction_label: &'a str,
    /// What a plot-body drag does (annotate span / crop select / pan).
    pub mode: super::PlotMode,
    /// Active on-plot annotation drag (new span, move, or edge resize), for live preview.
    pub ann_drag: Option<super::AnnDrag>,
    /// Committed crop keep-regions `(start_s, end_s)`; empty = uncropped.
    pub crops: &'a [(f64, f64)],
    /// Id of the selected crop region's range (drawn emphasised), if any.
    pub crop_sel: Option<(f64, f64)>,
    /// Anchor of an in-progress crop drag (for the live preview band).
    pub crop_pending: Option<f64>,
    // ── Projected channels (on-screen rows) + scrollbar state ─────────────────
    /// On-screen rows → source channel index (into `cache.traces`).
    pub vis_src: &'a [usize],
    /// On-screen rows → stacking offset (in the reference group's unit).
    pub vis_offset: &'a [f64],
    /// On-screen rows → display gain, so each channel *group* sits on its own vertical
    /// scale (an accelerometer and a gyroscope in one stream are otherwise unreadable
    /// together — the smaller becomes a flat line).  All 1.0 for a single-modality
    /// document, i.e. every file.
    pub vis_gain:   &'a [f64],
    /// On-screen rows → channel group ("accel", "gyro", …).  Empty for a single-modality
    /// document, which then draws exactly as it always has: no group rules, one colour.
    pub vis_group:  &'a [String],
    /// On-screen rows → trace colour.  Per-axis (x/y/z → red/green/blue) once several
    /// groups share a document, because three identical lines stacked together cannot be
    /// told apart — the whole difficulty of reading motion data.
    pub vis_color:  &'a [egui::Color32],
    /// On-screen rows → display name.
    pub vis_names: &'a [String],
    /// On-screen rows → this group's scale caption, set only on the group's first visible
    /// row (multi-group documents); drawn in the gutter beside the group instead of the
    /// corner `scale_label`.  Empty otherwise.
    pub vis_scale: &'a [String],
    /// On-screen rows → a signal-quality dot colour in the gutter, or `None` for a healthy /
    /// unmeasured channel.  Empty on a file view; on a live view a flat / railed / mains-noisy
    /// electrode gets a coloured dot so a failing channel is spotted at a glance.
    pub vis_quality: &'a [Option<(egui::Color32, String)>],
    pub n_total: usize,
    pub max_scroll: usize,
    pub ch_scroll: usize,
    pub ch_scroll_f: f64,
    pub n_visible: usize,
    pub duration_s: f64,
    pub zoomed_in: bool,
    /// Sweep (oscilloscope) mode: the window is a fixed page and the live write head
    /// wraps across it.  Samples *older* than `view_x0` (the page start) are the
    /// previous page's ink and are drawn shifted one page right — i.e. the stale
    /// region ahead of the head — so only the newest ink moves.  `false` = the window
    /// scrolls and every sample draws at its true time.
    pub sweep: bool,
    /// Whether the traces go through the GPU paint-callback (`super::plot_wgpu`).  `false`
    /// — no wgpu render state — falls back to the CPU polyline painter, so a machine that
    /// cannot bring up wgpu still gets a viewer rather than a blank pane.
    pub gpu: bool,
    /// Phosphor trail intensity for the live-following paint (GPU only; the CPU fallback
    /// ignores it).  `Off` for files and paused views — every trace stays fully lit.
    pub phosphor: super::trace::Phosphor,
}

pub enum PlotContent<'a> {
    Error(&'a str),
    /// No cache yet.  `busy: Some(msg)` shows a spinner with that caption — a file
    /// loading, or a live stream connected but not yet delivering data.  `None` is the
    /// empty-app placeholder ("open a file").
    Idle {
        busy: Option<&'a str>,
    },
    Ready(&'a PlotState<'a>),
}

// Widget chrome sizes.
const LABEL_W: f32 = 86.0;
const SCROLL_W: f32 = 14.0;
const AXIS_H: f32 = 28.0;
const HSCROLL_H: f32 = 14.0;
/// Height of a **curve** lane.  Taller than the bar lane because it carries a magnitude
/// rather than a category: on a fixed 0..1 axis, 22 px would render a detector's peak as a
/// two-pixel nub indistinguishable from its noise floor.
const CURVE_H: f32 = 44.0;
/// Height of the prediction lane when one is present (zero when it is not).
const TRACK_H: f32 = 22.0;

/// Pixel height occupied by the plot's prediction lane above the X-axis strip
/// (`0.0` when no predictions are drawn). Shared with `app::panes` so the floating
/// navigation overlay lifts cleanly above the prediction bar/curve.
pub fn prediction_lane_height(has_curve: bool, has_spans: bool) -> f32 {
    if has_curve {
        CURVE_H
    } else if has_spans {
        TRACK_H
    } else {
        0.0
    }
}

/// Show the plot within an existing `Ui` (fills its available rect).
pub fn show_in(ui: &mut egui::Ui, content: PlotContent<'_>) -> AppCmd {
    match content {
        PlotContent::Error(msg) => {
            ui.centered_and_justified(|ui| {
                ui.label(
                    egui::RichText::new(format!("Error: {msg}"))
                        .color(theme::error())
                        .size(theme::text::CHANNEL),
                );
            });
            AppCmd::default()
        }
        PlotContent::Idle { busy } => {
            if let Some(msg) = busy {
                super::loading::Busy::new(msg).centered(ui, ui.max_rect());
            } else {
                ui.centered_and_justified(|ui| {
                    ui.label(
                        egui::RichText::new("Open a .bdf, .edf, .xdf, or .vhdr file to get started.")
                            .size(theme::text::PLACEHOLDER)
                            .color(theme::text_faint()),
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
    // Dynamically widen the channel-label gutter to fit longer clinical bipolar names
    // (e.g. `Chin1-Chin2`, `Fp1-F7`) without clipping on the left edge.
    let n_vis_est = s.vis_offset.len().max(1);
    let row_px_est = (full.height() - AXIS_H).max(1.0) / n_vis_est as f32;
    let est_font_px = if row_px_est >= 34.0 {
        theme::text::CHANNEL
    } else if row_px_est >= 22.0 {
        11.0
    } else {
        (row_px_est * 0.68).clamp(8.5, 10.0)
    };
    let max_name_w: f32 = if s.vis_names.is_empty() {
        0.0
    } else {
        let font = egui::FontId::proportional(est_font_px);
        ui.fonts(|f| {
            s.vis_names.iter().fold(0.0_f32, |m, n| {
                m.max(f.layout_no_wrap(n.clone(), font.clone(), theme::text_primary()).size().x)
            })
        })
    };
    let scale_w: f32 = if s.scale_label.is_empty() {
        0.0
    } else {
        ui.fonts(|f| {
            f.layout_no_wrap(
                s.scale_label.to_string(),
                theme::num_font(theme::text::SMALL),
                theme::text_muted(),
            ).size().x
        })
    };
    let label_w = (max_name_w.max(scale_w) + 22.0).clamp(LABEL_W, 136.0);
    let mid_left = full.left() + label_w;
    let mid_right = full.right() - SCROLL_W;
    let plot_bottom = full.bottom() - if hscroll_on { HSCROLL_H } else { 0.0 };

    // The prediction lane takes height only when there is something to draw, so an
    // unscored recording lays out byte-for-byte as it did before the lane existed.
    let has_curve = s.prediction_curve.as_ref().is_some_and(|c| !c.points.is_empty());
    let track_h = prediction_lane_height(has_curve, !s.predictions.is_empty());
    let track_top = plot_bottom - AXIS_H - track_h;

    let labels_rect = egui::Rect::from_min_max(full.min, egui::pos2(mid_left, full.bottom()));
    let chscroll_rect = egui::Rect::from_min_max(egui::pos2(mid_right, full.top()), full.max);
    let plot_rect = egui::Rect::from_min_max(
        egui::pos2(mid_left, full.top()),
        egui::pos2(mid_right, track_top),
    );
    let track_rect = egui::Rect::from_min_max(
        egui::pos2(mid_left, track_top),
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
    bg.rect_filled(labels_rect, 0.0, theme::panel());
    bg.rect_filled(plot_rect, 0.0, theme::surface());
    bg.rect_filled(axis_rect, 0.0, theme::axis_bg());
    bg.line_segment(
        [
            egui::pos2(mid_left, full.top()),
            egui::pos2(mid_left, full.bottom()),
        ],
        egui::Stroke::new(theme::BORDER_W, theme::border()),
    );

    // ── Plot + axis + annotations ─────────────────────────────────────────────
    let resp = ui.allocate_rect(content_rect, egui::Sense::click_and_drag());
    let painter = ui.painter_at(content_rect);
    draw_plot(&ctx, &resp, &painter, plot_rect, axis_rect, s, &mut cmd);
    if track_h > 0.0 {
        draw_prediction_track(&ctx, &painter, track_rect, plot_rect, s);
        // Gutter caption in its own horizontal band aligned with the prediction lane,
        // separated from the channel traces above and the axis/scale strip below.
        let lp = ui.painter_at(labels_rect);
        let lane_gutter = egui::Rect::from_min_max(
            egui::pos2(labels_rect.left(), track_rect.top()),
            egui::pos2(labels_rect.right(), track_rect.bottom()),
        );
        lp.rect_filled(lane_gutter, 0.0, theme::axis_bg());
        lp.line_segment(
            [egui::pos2(labels_rect.left(), track_rect.top()), egui::pos2(labels_rect.right(), track_rect.top())],
            egui::Stroke::new(theme::BORDER_W, theme::border()),
        );
        lp.line_segment(
            [egui::pos2(labels_rect.left(), axis_rect.top()), egui::pos2(labels_rect.right(), axis_rect.top())],
            egui::Stroke::new(theme::BORDER_W, theme::border()),
        );
        let font = egui::FontId::proportional(theme::text::TICK);
        let curve_col = s.prediction_curve.as_ref().map(|c| theme::categorical(c.class));
        let swatch_reserve = if curve_col.is_some() { 9.0 } else { 0.0 };
        let avail = (labels_rect.width() - 10.0 - swatch_reserve).max(16.0);
        let label = elide_to_width(s.prediction_label, avail, |t| {
            lp.layout_no_wrap(t.to_string(), font.clone(), theme::text_muted()).size().x
        });
        let galley = lp.layout_no_wrap(label, font, theme::text_primary());
        let text_w = galley.size().x;
        let text_h = galley.size().y;
        let text_x = labels_rect.right() - 6.0 - text_w;
        let cy = track_rect.center().y;
        if let Some(col) = curve_col {
            lp.circle_filled(egui::pos2(text_x - 5.0, cy), 2.8, col);
        }
        lp.galley(egui::pos2(text_x, cy - text_h * 0.5), galley, theme::text_primary());
    }

    // ── Channel-label gutter (mapped over the plot rect so names align with
    //    the traces' baselines exactly) ──────────────────────────────────────
    let n_vis = s.vis_offset.len();
    let row_px = if n_vis > 0 { plot_rect.height() / n_vis as f32 } else { 80.0 };
    let ch_font_px = if row_px >= 34.0 {
        theme::text::CHANNEL
    } else if row_px >= 22.0 {
        11.0
    } else {
        (row_px * 0.68).clamp(8.5, 10.0)
    };
    let quality_dot_r = if row_px < 20.0 { 2.2 } else { 3.0 };

    let y_range = s.y_hi - s.y_lo;
    if y_range > 0.0 {
        let lp = ui.painter_at(labels_rect);
        let row_y = |off: f64| -> f32 {
            plot_rect.top() + ((s.y_hi - off) / y_range) as f32 * plot_rect.height()
        };
        for (k, (name, &off)) in s.vis_names.iter().zip(s.vis_offset.iter()).enumerate() {
            let y = row_y(off);
            // Tint the channel name with its trace colour, so the label and the line it
            // names are unmistakably the same thing — the cheapest possible legend.
            lp.text(
                egui::pos2(labels_rect.right() - 6.0, y),
                egui::Align2::RIGHT_CENTER,
                name,
                egui::FontId::proportional(ch_font_px),
                s.vis_color.get(k).copied().unwrap_or(theme::text_primary()),
            );
            // Live signal-quality dot at the gutter's left edge — only for a struggling channel
            // (healthy rows carry no dot, so the gutter stays quiet).
            // Hovering the dot explains it — and that it's the electrode, not the connection.
            if let Some(Some((col, tip))) = s.vis_quality.get(k) {
                let c = egui::pos2(labels_rect.left() + 5.0, y);
                lp.circle_filled(c, quality_dot_r, *col);
                let hot = ui.ctx().pointer_hover_pos()
                    .is_some_and(|p| p.distance(c) < 8.0 && labels_rect.contains(p));
                if hot {
                    egui::show_tooltip_at_pointer(ui.ctx(), ui.layer_id(),
                        ui.id().with(("quality_dot", k)), |ui| { ui.label(tip.as_str()); });
                }
            }
            // This group's scale caption, in its own unit, tucked under the channel name at
            // the group's first row — skipped on ultra-dense 48–64 ch rows where there's no
            // vertical room underneath the label.
            if row_px >= 24.0 {
                if let Some(cap) = s.vis_scale.get(k).filter(|c| !c.is_empty()) {
                    lp.text(
                        egui::pos2(labels_rect.right() - 6.0, y + ch_font_px * 0.85),
                        egui::Align2::RIGHT_TOP,
                        cap,
                        theme::num_font(theme::text::MICRO),
                        theme::text_muted(),
                    );
                }
            }
        }

        // ── Group headers ────────────────────────────────────────────────────────
        // Once several *multi-channel* sensors share a pane (accel / gyro / mag, three
        // axes each), the rows need to read as blocks — name each such group at its first
        // row.  A single-channel group (a lone SpO2 / ECG / temperature in a PSG file) is
        // skipped: its own channel name already labels it, and a header above it just reads
        // as a redundant second label.
        for k in 0..s.vis_group.len() {
            let g = &s.vis_group[k];
            if g.is_empty() || (k > 0 && s.vis_group[k - 1] == *g) {
                continue;                          // not the first row of its group
            }
            let rows = s.vis_group[k..].iter().take_while(|x| **x == *g).count();
            if rows < 2 { continue; }              // lone channel → its name is enough
            let y = row_y(s.vis_offset[k]) - ch_font_px * 0.85;
            lp.text(
                egui::pos2(labels_rect.left() + 6.0, y),
                egui::Align2::LEFT_CENTER,
                g.to_uppercase(),
                egui::FontId::proportional(theme::text::MICRO),
                theme::group_label(),
            );
        }

        // Amplitude scale — anchored in the bottom-left gutter aligned with the X-axis
        // tick strip (`axis_rect`), so a prediction lane above `axis_rect` never collides
        // with the µV/div readout.
        if !s.scale_label.is_empty() {
            lp.text(
                egui::pos2(labels_rect.right() - 6.0, axis_rect.center().y + 1.0),
                egui::Align2::RIGHT_CENTER,
                s.scale_label,
                theme::num_font(theme::text::SMALL),
                theme::text_muted(),
            );
        }
    }

    // ── Scrollbars + gutter wheel scrolling ───────────────────────────────────
    draw_ch_scrollbar(ui, chscroll_rect, s, &mut cmd);
    if s.max_scroll > 0 {
        let over_ch_strip = ui.ctx().pointer_hover_pos()
            .is_some_and(|p| labels_rect.contains(p) || chscroll_rect.contains(p));
        if over_ch_strip {
            let scroll = ui.ctx().input(|i| i.smooth_scroll_delta.y);
            if scroll != 0.0 {
                let new_f = (s.ch_scroll_f - scroll as f64 / 30.0).clamp(0.0, s.max_scroll as f64);
                cmd.ch_scroll = Some((new_f.round() as usize, new_f));
            }
        }
    }
    if hscroll_on {
        let hscroll_rect = egui::Rect::from_min_max(
            egui::pos2(mid_left, plot_bottom),
            egui::pos2(mid_right, full.bottom()),
        );
        draw_h_scrollbar(ui, hscroll_rect, s, &mut cmd);
    }

    cmd
}

/// Shorten `text` with a trailing ellipsis until it measures no wider than `avail`.
///
/// The candidate is measured **with** its ellipsis, so what is measured is what is drawn —
/// otherwise the glyph pushes the result back over the limit it was just trimmed to fit.
///
/// `measure` is injected rather than taken from a painter so this is testable: an earlier
/// version looped forever on any label wider than the gutter, because it removed the
/// previous round's ellipsis *after* the `pop` that had already removed it — so the string
/// oscillated between two lengths instead of shrinking, and froze the render thread the
/// moment a prediction track appeared.  Here the character vector shrinks every iteration,
/// so termination is structural rather than something to get right.
fn elide_to_width(text: &str, avail: f32, measure: impl Fn(&str) -> f32) -> String {
    if measure(text) <= avail {
        return text.to_string();
    }
    let mut chars: Vec<char> = text.chars().collect();
    while !chars.is_empty() {
        chars.pop();
        let candidate: String = chars.iter().copied().chain(['…']).collect();
        if measure(&candidate) <= avail {
            return candidate;
        }
    }
    String::new()
}

/// Draw the traces, grid, axis, cursor, and annotations into `plot_rect` /
/// `axis_rect`, and translate pointer interaction on `resp` into commands.
/// Draw the prediction lane: one filled bar per classified span, edge to edge, coloured by
/// class, with the class name written in where the bar is wide enough to hold it.
///
/// Deliberately *not* the annotation overlay's style — these tile the whole timeline rather
/// than marking instants, so they read as a track (a hypnogram) rather than as clutter over
/// the traces.  Spans outside the view are skipped; a span straddling an edge is clipped to
/// it, so a bar wider than the screen still fills the lane.
fn draw_prediction_track(
    ctx:       &egui::Context,
    painter:   &egui::Painter,
    rect:      egui::Rect,
    plot_rect: egui::Rect,
    s:         &PlotState<'_>,
) {
    let (x0, x1) = (s.view_x0, s.view_x0 + s.view_width);
    if x1 <= x0 { return; }
    let pw = rect.width() as f64;
    let to_px = |t: f64| -> f32 { (rect.left() as f64 + (t - x0) / (x1 - x0) * pw) as f32 };

    painter.rect_filled(rect, 0.0, theme::axis_bg());
    let font = egui::FontId::proportional(theme::text::TICK);
    // Inset so consecutive bars read as separate blocks rather than one continuous band.
    let (top, bot) = (rect.top() + 2.0, rect.bottom() - 2.0);

    match &s.prediction_curve {
        Some(curve) => draw_prediction_curve(painter, curve, top, bot, x0, x1, &to_px),
        None => for p in s.predictions {
            if p.end_s < x0 || p.start_s > x1 { continue; }
            let (l, r) = (to_px(p.start_s.max(x0)), to_px(p.end_s.min(x1)));
            if r <= l { continue; }
            let bar = egui::Rect::from_min_max(egui::pos2(l, top), egui::pos2(r, bot));
            let color = theme::categorical(p.class);
            painter.rect_filled(bar, 1.0, color);

            // Only label a bar that can actually hold the text — a dense track otherwise
            // turns into overlapping glyph soup.
            let galley = painter.layout_no_wrap(p.label.to_string(), font.clone(),
                                                theme::on_accent());
            if galley.size().x + 6.0 <= bar.width() {
                painter.galley(
                    egui::pos2(bar.center().x - galley.size().x / 2.0,
                               bar.center().y - galley.size().y / 2.0),
                    galley, theme::on_accent());
            }
        }
    }
    // Hairline separating the lane from the traces above it.
    painter.line_segment(
        [egui::pos2(rect.left(), rect.top()), egui::pos2(rect.right(), rect.top())],
        egui::Stroke::new(theme::BORDER_W, theme::border()),
    );

    // Live hover cursor & exact numeric readout on the prediction lane.
    if !s.sweep {
        if let Some(hp) = ctx.pointer_hover_pos() {
            let in_track = rect.contains(hp);
            let in_plot = plot_rect.contains(hp);
            if in_track || in_plot {
                let x = hp.x.clamp(rect.left(), rect.right());
                let t = x0 + (x as f64 - rect.left() as f64) / pw * (x1 - x0);
                painter.line_segment(
                    [egui::pos2(x, rect.top()), egui::pos2(x, rect.bottom())],
                    egui::Stroke::new(1.0, theme::cursor()),
                );
                match &s.prediction_curve {
                    Some(curve) => {
                        let mut p_at_t: Option<f32> = None;
                        for &(a, b, p) in curve.points {
                            if a <= t && t <= b && p.is_finite() {
                                let clamped = p.clamp(0.0, 1.0);
                                p_at_t = Some(p_at_t.map_or(clamped, |prev| prev.max(clamped)));
                            }
                        }
                        if let Some(p) = p_at_t {
                            let h = (bot - top).max(1.0);
                            let y = bot - p * h;
                            let dot_col = if curve.threshold.is_some_and(|th| p >= th) {
                                theme::warn()
                            } else {
                                theme::categorical(curve.class)
                            };
                            painter.circle_filled(egui::pos2(x, y), 3.2, dot_col);
                            painter.circle_stroke(
                                egui::pos2(x, y),
                                3.2,
                                egui::Stroke::new(1.0, theme::surface()),
                            );
                            if in_track {
                                let tip_painter = ctx.layer_painter(egui::LayerId::new(
                                    egui::Order::Tooltip,
                                    egui::Id::new("pred_lane_tip"),
                                ));
                                let short_lbl = s.prediction_label
                                    .split(" · ")
                                    .next()
                                    .unwrap_or(s.prediction_label);
                                let txt = format!(
                                    "{short_lbl} = {p:.2} · {}",
                                    crate::format::format_seconds_fixed(t + s.time_origin, 2),
                                );
                                draw_chip(
                                    &tip_painter,
                                    x,
                                    (rect.top() - 22.0).max(plot_rect.top() + 2.0),
                                    (rect.left() + 2.0, rect.right() - 2.0),
                                    &txt,
                                    theme::text_primary(),
                                );
                            } else {
                                let txt = format!("{p:.2}");
                                draw_chip(
                                    painter,
                                    x,
                                    rect.top() + 2.0,
                                    (rect.left() + 2.0, rect.right() - 2.0),
                                    &txt,
                                    dot_col,
                                );
                            }
                            ctx.request_repaint();
                        }
                    }
                    None => {
                        if in_track {
                            if let Some(sp) = s.predictions.iter().find(|sp| sp.start_s <= t && t <= sp.end_s) {
                                let tip_painter = ctx.layer_painter(egui::LayerId::new(
                                    egui::Order::Tooltip,
                                    egui::Id::new("pred_lane_tip"),
                                ));
                                let txt = format!(
                                    "{} · {}–{}",
                                    sp.label,
                                    crate::format::format_seconds_fixed(sp.start_s + s.time_origin, 1),
                                    crate::format::format_seconds_fixed(sp.end_s + s.time_origin, 1),
                                );
                                draw_chip(
                                    &tip_painter,
                                    x,
                                    (rect.top() - 22.0).max(plot_rect.top() + 2.0),
                                    (rect.left() + 2.0, rect.right() - 2.0),
                                    &txt,
                                    theme::text_primary(),
                                );
                                ctx.request_repaint();
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Draw one class's probability as a step area over the lane.
///
/// **The vertical scale is fixed at 0..1, never auto-scaled.**  Auto-scaling would make an
/// uncalibrated detector's 0.14 peak fill the lane and read as certainty, and would make a
/// recording where the model found nothing look identical to one where it found something —
/// the noise floor would simply be stretched to the top.  A fixed axis keeps two recordings
/// comparable and keeps "it never crosses the decision line" visible, which for this class
/// of model is the finding, not a rendering problem.
///
/// Steps rather than a smoothed line: the model emits one value per window and interpolating
/// between them would draw times it never scored.
fn draw_prediction_curve(painter: &egui::Painter, curve: &PredCurve<'_>,
                         top: f32, bot: f32, x0: f64, x1: f64,
                         to_px: &dyn Fn(f64) -> f32) {
    let h = bot - top;
    if h <= 0.0 || x1 <= x0 { return; }
    let to_y = |p: f32| bot - p.clamp(0.0, 1.0) * h;

    let px_l = to_px(x0);
    let px_r = to_px(x1);
    let plot_w = (px_r - px_l).max(1.0);
    let cols = (plot_w.ceil() as usize).clamp(1, 4096);

    // Aggregate per-pixel-column maximum so narrow above-threshold peaks never alias away
    // when zoomed out over a long recording.
    let mut col_max = vec![-1.0f32; cols];
    let sp = x1 - x0;
    for &(a, b, p) in curve.points {
        if b < x0 || a > x1 || !p.is_finite() { continue; }
        let ca = (((a.max(x0) - x0) / sp) * (cols as f64 - 1.0)).clamp(0.0, cols as f64 - 1.0) as usize;
        let cb = (((b.min(x1) - x0) / sp) * (cols as f64 - 1.0)).clamp(0.0, cols as f64 - 1.0) as usize;
        for slot in &mut col_max[ca..=cb.max(ca)] {
            *slot = slot.max(p.clamp(0.0, 1.0));
        }
    }

    let color = theme::categorical(curve.class);
    let fill  = color.gamma_multiply(0.45);
    let thr = curve.threshold.unwrap_or(0.5);
    let warn = theme::warn();
    let warn_fill = warn.gamma_multiply(0.65);

    let col_w = plot_w / cols as f32;
    let mut vis_max = -1.0f32;
    for (c, &p) in col_max.iter().enumerate() {
        if p < 0.0 { continue; }
        vis_max = vis_max.max(p);
        let l = px_l + c as f32 * col_w;
        let r = (l + col_w).max(l + 1.0);
        let y = to_y(p);
        painter.rect_filled(egui::Rect::from_min_max(egui::pos2(l, y), egui::pos2(r, bot)),
                            0.0, fill);
        if curve.threshold.is_some() && p >= thr {
            painter.rect_filled(egui::Rect::from_min_max(egui::pos2(l, y), egui::pos2(r, to_y(thr))),
                                0.0, warn_fill);
            painter.line_segment([egui::pos2(l, y), egui::pos2(r, y)],
                                 egui::Stroke::new(theme::TRACE_W, warn));
        } else {
            painter.line_segment([egui::pos2(l, y), egui::pos2(r, y)],
                                 egui::Stroke::new(theme::TRACE_W, color));
        }
    }

    // Threshold / decision line drawn over the fill so it stays crisp.
    let thr_y = to_y(thr);
    let thr_col = if curve.threshold.is_some() { warn } else { theme::grid() };
    painter.line_segment([egui::pos2(px_l, thr_y), egui::pos2(px_r, thr_y)],
                         egui::Stroke::new(theme::BORDER_W, thr_col));

    // Crisp micro Y-axis scale ticks (1.0 / 0.0) and top-right summary (max · thr).
    let tick_font = theme::num_font(theme::text::MICRO);
    painter.text(
        egui::pos2(px_l + 3.0, top),
        egui::Align2::LEFT_TOP,
        "1.0",
        tick_font.clone(),
        theme::text_faint(),
    );
    painter.text(
        egui::pos2(px_l + 3.0, bot),
        egui::Align2::LEFT_BOTTOM,
        "0.0",
        tick_font.clone(),
        theme::text_faint(),
    );
    let summary = match (vis_max >= 0.0, curve.threshold.is_some()) {
        (true, true)   => format!("max {vis_max:.2} · thr {thr:.2}"),
        (true, false)  => format!("max {vis_max:.2}"),
        (false, true)  => format!("thr {thr:.2}"),
        (false, false) => String::new(),
    };
    if !summary.is_empty() {
        let galley = painter.layout_no_wrap(summary, tick_font, theme::text_muted());
        let pad = egui::vec2(3.0, 1.0);
        let pill_sz = galley.size() + pad * 2.0;
        let pill_min = egui::pos2((px_r - 3.0 - pill_sz.x).max(px_l + 24.0), top + 1.0);
        let pill = egui::Rect::from_min_size(pill_min, pill_sz);
        painter.rect_filled(pill, 2.0, theme::axis_bg().gamma_multiply(0.85));
        painter.galley(pill.min + pad, galley, theme::text_muted());
    }
}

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

    // ASR calibration window — a translucent band behind everything, marking the clean
    // reference segment the model was learned from.  A *live* calibration being recorded
    // right now is drawn prominently (amber tint + leading edge + a "CALIBRATING" label) so
    // it's unmistakable; a settled reference window stays a subtle grey.
    if let Some((cs, ce)) = s.calib_window {
        let (l, r) = (plot_rect.left(), plot_rect.right());
        let x_a = to_px_x(cs).clamp(l, r);
        let x_b = to_px_x(ce).clamp(l, r);
        if x_b > x_a {
            let fill = if s.calib_active { theme::calib_band_active() } else { theme::calib_band() };
            painter.rect_filled(
                egui::Rect::from_min_max(egui::pos2(x_a, plot_rect.top()), egui::pos2(x_b, plot_rect.bottom())),
                0.0, fill,
            );
            if s.calib_active {
                painter.line_segment(
                    [egui::pos2(x_a, plot_rect.top()), egui::pos2(x_a, plot_rect.bottom())],
                    egui::Stroke::new(1.0, theme::calib_edge()));
                painter.text(
                    egui::pos2(x_a + 4.0, plot_rect.top() + 3.0),
                    egui::Align2::LEFT_TOP, "CALIBRATING",
                    egui::FontId::proportional(theme::text::TICK), theme::calib_edge());
            } else {
                painter.text(
                    egui::pos2(x_a + 4.0, plot_rect.top() + 3.0),
                    egui::Align2::LEFT_TOP, "ASR REF",
                    egui::FontId::proportional(theme::text::TICK), theme::text_muted());
            }
        }
    }

    // BCI calibration windows & live sliding-window decode bracket — painted behind
    // traces with crisp top accent bars + pills so it's unmistakable which exact
    // signal slices are calibrating or feeding the live Riemannian decoder.
    if !s.bci_overlays.is_empty() {
        let (l, r) = (plot_rect.left(), plot_rect.right());
        let (top, bot) = (plot_rect.top(), plot_rect.bottom());
        let page = s.view_width;
        let head = s.sweep.then(|| cache.timestamps.last().copied()).flatten();
        let mut lane_right = [f32::NEG_INFINITY; 2];
        let mut active_pill: Option<(f32, String, egui::Color32)> = None;
        for span in s.bci_overlays {
            // Map span into screen x (handling sweep-mode page wrap for recent windows).
            let mut segs: Vec<(f64, f64)> = Vec::with_capacity(2);
            if let Some(h) = head {
                // Only show windows within the last full sweep page behind `h`.
                if span.end_s <= h - page || span.start_s > h {
                    continue;
                }
                let a = span.start_s.max(h - page);
                let b = span.end_s.min(h);
                if b <= x0 {
                    // Entirely on the previous (stale) half of the sweep page → shift +page.
                    segs.push((a + page, b + page));
                } else if a >= x0 {
                    // Entirely on the fresh half of the sweep page.
                    segs.push((a, b));
                } else {
                    // Straddles the page boundary x0: split into stale right + fresh left.
                    segs.push((a + page, x0 + page));
                    segs.push((x0, b));
                }
            } else {
                if span.end_s < x0 || span.start_s > x1 {
                    continue;
                }
                segs.push((span.start_s, span.end_s));
            }

            let base_col = match span.class_color {
                Some(ci) => theme::categorical(ci),
                None     => theme::asr_clean(),
            };
            let [cr, cg, cb, _] = base_col.to_array();
            let fill_alpha = if span.active { 46 } else { 26 };
            let fill = egui::Color32::from_rgba_unmultiplied(cr, cg, cb, fill_alpha);
            let edge_col = egui::Color32::from_rgba_unmultiplied(cr, cg, cb, if span.active { 215 } else { 150 });

            for (idx, &(sa, sb)) in segs.iter().enumerate() {
                let x_a = to_px_x(sa).clamp(l, r);
                let x_b = to_px_x(sb).clamp(l, r);
                if x_b <= x_a + 0.5 { continue; }
                let band = egui::Rect::from_min_max(egui::pos2(x_a, top), egui::pos2(x_b, bot));
                painter.rect_filled(band, 0.0, fill);
                // Top accent bar makes the window span pop cleanly against dark/light grounds.
                painter.rect_filled(
                    egui::Rect::from_min_max(egui::pos2(x_a, top), egui::pos2(x_b, top + 3.0)),
                    0.0,
                    edge_col,
                );
                let stroke = egui::Stroke::new(if span.active { 1.4 } else { 1.0 }, edge_col);
                painter.line_segment([egui::pos2(x_a, top), egui::pos2(x_a, bot)], stroke);
                painter.line_segment([egui::pos2(x_b, top), egui::pos2(x_b, bot)], stroke);
                if idx == 0 && (x_b - x_a) >= 24.0 && !span.label.is_empty() {
                    if span.active {
                        active_pill = Some((x_a + 4.0, span.label.clone(), edge_col));
                    } else {
                        let font = egui::FontId::proportional(theme::text::TICK);
                        let g = painter.layout_no_wrap(span.label.clone(), font, edge_col);
                        let lw = g.size().x;
                        let x_lbl = x_a + 4.0;
                        let chosen_lane = if x_lbl >= lane_right[0] + 6.0 {
                            Some(0)
                        } else if x_lbl >= lane_right[1] + 6.0 {
                            Some(1)
                        } else {
                            None
                        };
                        if let Some(lane) = chosen_lane {
                            let y_lbl = if lane == 0 { top + 14.0 } else { top + 28.0 };
                            painter.galley(egui::pos2(x_lbl, y_lbl), g, edge_col);
                            lane_right[lane] = x_lbl + lw;
                        }
                    }
                }
            }
        }
        // Paint the latest active CAPTURING / DECODE label on a crisp translucent pill so it
        // stays legible even at rapid 0.15 s P300 ISIs.
        if let Some((x_lbl, lbl, col)) = active_pill {
            let font = egui::FontId::proportional(theme::text::TICK);
            let g = painter.layout_no_wrap(lbl, font, col);
            let pad = egui::vec2(4.0, 1.5);
            let max_x = (r - g.size().x - pad.x * 2.0 - 2.0).max(l + 2.0);
            let x0_p = x_lbl.min(max_x);
            let pill = egui::Rect::from_min_size(
                egui::pos2(x0_p, top + 14.0),
                g.size() + pad * 2.0,
            );
            painter.rect(
                pill,
                theme::RADIUS_SM,
                theme::panel().gamma_multiply(0.88),
                egui::Stroke::new(theme::BORDER_W, col.gamma_multiply(0.65)),
            );
            painter.galley(pill.min + pad, g, col);
        }
    }

    // ── Time grid + X-axis tick labels ────────────────────────────────────────
    // Ticks target ~8 across the view, snapped to a 1/2/5 × 10ⁿ interval.  Labels are
    // always decimal seconds; precision follows the *interval* (not the value's
    // magnitude), so a zoomed-in view of a long recording never prints colliding
    // "3600 3600 3601"s.  `time_origin` shifts the numbers onto the shared session clock.
    let raw_interval = (x1 - x0) / 8.0;
    let exp = raw_interval.log10().floor();
    let base = 10f64.powf(exp);
    let interval = [1.0f64, 2.0, 5.0, 10.0]
        .iter()
        .map(|&m| m * base)
        .find(|&v| v >= raw_interval)
        .unwrap_or(10.0 * base);
    let decimals = crate::format::tick_decimals(interval);
    // In sweep mode the page slot right of the write head holds the *previous* page's
    // ink, standing one page later on screen than it truly occurred.  The same
    // correction `time_at` applies to clicks (annotation / crop placement) is applied to
    // the tick labels, so a label always names the true time of the ink beneath it.
    let sweep_head = s.sweep.then(|| cache.timestamps.last().copied()).flatten();
    let true_time = |t: f64| -> f64 {
        match sweep_head {
            Some(h) if t > h => t - (x1 - x0),   // stale ink: one page back
            _ => t,
        }
    };
    // Seconds label for a local data-time `t`.  `readout` resolves finer than the grid so
    // a hovered / "now" instant isn't rounded to the nearest tick.
    let axis_label    = |t: f64| crate::format::format_seconds_fixed(t + s.time_origin, decimals);
    let readout_label = |t: f64| crate::format::format_seconds_fixed(t + s.time_origin, decimals.max(3));

    // Minor ticks — 5 subdivisions per major, short marks in the axis strip only (full
    // gridlines here would clutter), for reading positions between the labels.
    let minor = interval / 5.0;
    let mut mt = (x0 / minor).ceil() * minor;
    while mt <= x1 {
        let px = to_px_x(mt);
        painter.line_segment(
            [egui::pos2(px, axis_rect.top()), egui::pos2(px, axis_rect.top() + 3.0)],
            egui::Stroke::new(1.0, theme::grid()),
        );
        mt += minor;
    }

    // Unit label at the far right — measured first so nearby ticks skip cleanly
    // rather than colliding with `"s"` or clipping past the right edge.
    let unit_galley = painter.layout_no_wrap(
        "s".to_string(),
        theme::num_font(theme::text::UNIT),
        theme::unit_label(),
    );
    let unit_w = unit_galley.size().x;
    let tick_left_min = axis_rect.left() + 3.0;
    let tick_right_max = axis_rect.right() - unit_w - 12.0;
    let tick_font = theme::num_font(theme::text::TICK);

    let mut tick = (x0 / interval).ceil() * interval;
    while tick <= x1 {
        let px = to_px_x(tick);
        painter.line_segment(
            [
                egui::pos2(px, plot_rect.top()),
                egui::pos2(px, plot_rect.bottom()),
            ],
            egui::Stroke::new(0.75, theme::grid()),
        );
        painter.line_segment(
            [
                egui::pos2(px, axis_rect.top()),
                egui::pos2(px, axis_rect.top() + 5.0),
            ],
            egui::Stroke::new(1.0, theme::tick()),
        );
        // On the very first oscilloscope sweep (before a full page has wrapped),
        // slots ahead of the write head have no previous page and `true_time` goes
        // negative — keep the subtle gridline/notch, but omit bogus negative labels.
        let tt = true_time(tick);
        if tt >= -1e-6 {
            let galley = painter.layout_no_wrap(
                axis_label(tt.max(0.0)),
                tick_font.clone(),
                theme::tick_label(),
            );
            let lw = galley.size().x;
            let lh = galley.size().y;
            // Keep the leftmost tick cleanly inside the axis (never sliced in half at
            // `plot_rect.left()`), and skip any tick that would collide with `"s"`.
            let draw_left = (px - lw * 0.5).max(tick_left_min);
            if draw_left + lw <= tick_right_max {
                painter.galley(
                    egui::pos2(draw_left, axis_rect.center().y + 1.0 - lh * 0.5),
                    galley,
                    theme::tick_label(),
                );
            }
        }
        tick += interval;
    }
    painter.galley(
        egui::pos2(
            axis_rect.right() - 4.0 - unit_w,
            axis_rect.center().y + 1.0 - unit_galley.size().y * 0.5,
        ),
        unit_galley,
        theme::unit_label(),
    );

    // Channel baselines + inter-channel separators (over the projected rows).
    // On dense 48–64 ch views (`row_px < 22`), omit redundant baselines and soften
    // separators so 64 traces aren't cluttered by 128 horizontal lines.
    let n_vis = s.vis_offset.len();
    let row_px = if n_vis > 0 { plot_rect.height() / n_vis as f32 } else { 80.0 };
    for k in 0..n_vis {
        let off = s.vis_offset[k];
        if row_px >= 22.0 {
            let cy = to_px_y(off);
            painter.line_segment(
                [
                    egui::pos2(plot_rect.left(), cy),
                    egui::pos2(plot_rect.right(), cy),
                ],
                egui::Stroke::new(1.0, theme::baseline()),
            );
        }
        if k + 1 < n_vis {
            let sy = to_px_y((off + s.vis_offset[k + 1]) * 0.5);
            // A *group* boundary (accel → gyro, …) draws a stronger rule than an ordinary
            // inter-channel separator, so several sensors on one pane read as distinct
            // blocks rather than one undifferentiated stack.  Single-modality documents
            // have no groups, so every separator stays exactly as it was.
            let boundary = s.vis_group.get(k)
                .zip(s.vis_group.get(k + 1))
                .is_some_and(|(a, b)| !a.is_empty() && a != b);
            let stroke = if boundary {
                egui::Stroke::new(2.0, theme::group_rule())
            } else if row_px >= 34.0 {
                egui::Stroke::new(1.5, theme::separator())
            } else if row_px >= 22.0 {
                egui::Stroke::new(1.0, theme::separator())
            } else {
                egui::Stroke::new(0.75, theme::baseline())
            };
            painter.line_segment(
                [
                    egui::pos2(plot_rect.left(), sy),
                    egui::pos2(plot_rect.right(), sy),
                ],
                stroke,
            );
        }
    }

    // Vertical hover cursor — the pointer's time read-out.  Suppressed while sweeping:
    // the write head is already a moving vertical line (two would just compete), and
    // the pointer no longer selects anything there — a sweeping plot feeds its topomap
    // from the head, not the pointer.  Pausing (Follow off) leaves sweep and brings the
    // cursor back for scrubbing.
    if !s.sweep {
        if let Some(hover_pos) = ctx.pointer_hover_pos() {
            if plot_rect.contains(hover_pos) {
                painter.line_segment(
                    [
                        egui::pos2(hover_pos.x, plot_rect.top()),
                        egui::pos2(hover_pos.x, plot_rect.bottom()),
                    ],
                    egui::Stroke::new(1.0, theme::cursor()),
                );
                // Time read-out chip at the cursor — the value the axis rounds away.
                let t = x0 + (hover_pos.x as f64 - plot_rect.left() as f64) / pw * (x1 - x0);
                draw_chip(painter, hover_pos.x, plot_rect.top() + 2.0,
                          (plot_rect.left(), plot_rect.right()),
                          &readout_label(t), theme::tick_label());
                ctx.request_repaint();
            }
        }
    }

    // ── Signal traces — GPU (`plot_wgpu`) with a CPU polyline fallback ─────────
    // Both paths draw the same min/max-envelope points over the visible window;
    // only the *draw* differs.  Ghost (ASR original) underneath, cleaned/plain
    // trace on top.  `drew_gpu == false` when there is no wgpu render state → CPU below.
    let main_color = if s.ghost.is_some() { theme::asr_clean() } else { theme::trace() };
    let ts = &cache.timestamps;
    let win = |t: &[f64]| -> (usize, usize) {
        let i0 = t.partition_point(|&v| v < x0).saturating_sub(1);
        let i1 = (t.partition_point(|&v| v <= x1) + 1).min(t.len());
        (i0, i1)
    };

    // Split `[i0, i1)` into the runs of *valid* points — the maximal stretches backed by
    // real samples.  A live stream that dropped data has filler in the gap; drawing a
    // line across it would fabricate signal, so each run is emitted separately and the
    // trace simply breaks over the hole.  `cache.valid` empty = all valid (every file),
    // in which case this is one run and costs nothing.
    let runs = |valid: &[bool], i0: usize, i1: usize| -> Vec<(usize, usize)> {
        if valid.is_empty() {
            return vec![(i0, i1)];
        }
        let mut out = Vec::new();
        let mut i = i0;
        while i < i1 {
            while i < i1 && !valid.get(i).copied().unwrap_or(true) { i += 1; }
            let start = i;
            while i < i1 && valid.get(i).copied().unwrap_or(true) { i += 1; }
            if i > start {
                out.push((start, i));
            }
        }
        out
    };

    let drew_gpu = s.gpu && {
        // Vertex times are relative to this epoch — the decoded window's start, which
        // is stable while the cache is (unlike the viewport), so the buffer survives a
        // pan.  Keeping it relative also keeps `f32` precise on long recordings.
        let epoch = ts.first().copied().unwrap_or(0.0);
        // Emit one channel.  In sweep mode the slice straddles the page boundary
        // (`x0`): samples before it belong to the *previous* page and are redrawn one
        // page (`x1 - x0`) to the right — the stale ink ahead of the write head — while
        // the rest draws at its true time.  Emitting them as two separate strips is
        // also what breaks the wrap seam: no segment ever joins the right edge back to
        // the left.  Outside sweep it's a single unshifted strip.
        let page = x1 - x0;
        // Sweep decodes exactly the trailing page-width, and its stale samples sit
        // *before* `x0` — so take the slice whole rather than clipping it to the view.
        let slice = |t: &[f64]| -> (usize, usize) { if s.sweep { (0, t.len()) } else { win(t) } };
        // Emit one channel: each run of real (non-dropped) samples becomes its own
        // strip, so the trace breaks over a dropout; and in sweep each run is further
        // split at the page boundary, the earlier part redrawn one page right as the
        // stale ink ahead of the write head (which is also what breaks the wrap seam).
        let emit = |verts: &mut Vec<f32>, chans: &mut Vec<super::trace::Chan>,
                    t: &[f64], v: &[f32], valid: &[bool], i0: usize, i1: usize, off: f64, gain: f64| {
            let lim = clip_limit(s.uv_per_div, gain);
            for (a, b) in runs(valid, i0, i1) {
                let (t, v) = (&t[a..b], &v[a..b]);
                if s.sweep {
                    let cut = t.partition_point(|&x| x < x0);
                    push_strip(verts, chans, &t[..cut], &v[..cut], epoch, off, gain, page, lim); // stale
                    push_strip(verts, chans, &t[cut..], &v[cut..], epoch, off, gain, 0.0, lim);  // fresh
                } else {
                    push_strip(verts, chans, t, v, epoch, off, gain, 0.0, lim);
                }
            }
        };

        // Times the CPU half of the per-frame re-upload (this whole build), for the HUD.
        #[cfg(feature = "dev-profiler")]
        let build_t0 = std::time::Instant::now();

        let mut passes: Vec<super::trace::Pass> = Vec::new();
        // Ghost pass (ASR original), if shown — drawn first so it sits underneath.
        if let Some(g) = s.ghost {
            let (mut verts, mut chans) = (Vec::new(), Vec::new());
            let (i0, i1) = slice(&g.timestamps);
            for k in 0..n_vis {
                if let Some(gt) = g.trace(s.vis_src[k]) {
                    emit(&mut verts, &mut chans, &g.timestamps, gt, &g.valid, i0, i1, s.vis_offset[k], s.vis_gain[k]);
                }
            }
            passes.push(super::trace::Pass { color: rgba(theme::ghost()), verts, chans });
        }
        // Main traces, batched by colour — one pass per distinct colour (a plain EEG
        // document has exactly one, so this collapses to what it always did; a multi-modal
        // one gets a pass per axis, keeping the draw-call count at 3–4 rather than one per
        // channel).
        let (i0, i1) = slice(ts);
        let mut by_color: Vec<(egui::Color32, Vec<f32>, Vec<super::trace::Chan>)> = Vec::new();
        for k in 0..n_vis {
            let col = row_color(s, k, main_color);
            let idx = match by_color.iter().position(|(c, _, _)| *c == col) {
                Some(i) => i,
                None => { by_color.push((col, Vec::new(), Vec::new())); by_color.len() - 1 }
            };
            let (_, verts, chans) = &mut by_color[idx];
            let tr = cache.trace(s.vis_src[k]).unwrap_or(&[]);
            emit(verts, chans, ts, tr, &cache.valid, i0, i1, s.vis_offset[k], s.vis_gain[k]);
        }
        for (col, verts, chans) in by_color {
            passes.push(super::trace::Pass { color: rgba(col), verts, chans });
        }

        // Accumulated (not stored) — several panes may paint per frame; the HUD takes
        // and resets the total once a frame.
        #[cfg(feature = "dev-profiler")]
        {
            use std::sync::atomic::Ordering;
            let vbytes: usize = passes.iter().map(|p| p.verts.len() * 4).sum();
            crate::profiler::GPU_BUILD_NS.fetch_add(build_t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            crate::profiler::GPU_VERT_BYTES.fetch_add(vbytes as u64, Ordering::Relaxed);
        }

        // Phosphor age-fade parameters.  The head is the newest decoded sample (the live
        // write head); the decay length scales with the visible span so the trail keeps
        // its look across zoom.  `Off` yields floor 1.0 → the shader leaves traces untouched.
        let (floor, decay_frac) = s.phosphor.params();
        let head = ts.last().copied().unwrap_or(0.0) - epoch;

        // Pan / gain / stacking are all uniforms now — the vertices stay raw.
        let xf = super::trace::Xform {
            x0:       (x0 - epoch) as f32,
            x_span:   (x1 - x0) as f32,
            y_lo:     y_lo as f32,
            y_hi:     y_hi as f32,
            amp:      amp as f32,
            head:     head as f32,
            phosphor: (decay_frac as f64 * (x1 - x0)) as f32,
            floor,
        };
        // Adaptive trace stroke thickness: keeps 32–64 ch views razor-sharp without bleeding.
        let (core_half, feather) = if row_px >= 36.0 {
            (super::trace::CORE_HALF_PX, super::trace::FEATHER_PX)
        } else if row_px >= 22.0 {
            (0.55, 0.85)
        } else {
            (0.35, 0.75)
        };
        // `resp.id` is this pane's stable interaction id — the key the wgpu path files its
        // per-pane buffers under, so two plot panes never share (and clobber) one buffer.
        super::plot_wgpu::draw(painter, plot_rect, resp.id, xf, (core_half, feather), passes)
    };

    if !drew_gpu {
        let cpu_w = if row_px >= 36.0 { 1.5 } else if row_px >= 22.0 { 1.15 } else { 0.9 };
        let page = x1 - x0;
        // Mirror the GPU path exactly (including the sweep page-shift + seam break), so
        // the fallback is a pixel-for-pixel stand-in rather than a different plot.
        let line = |t: &[f64], v: &[f32], valid: &[bool], i0: usize, i1: usize,
                    offset: f64, gain: f64, stroke: egui::Stroke| {
            let lim = clip_limit(s.uv_per_div, gain) as f64;
            let run = |t: &[f64], v: &[f32], shift: f64| {
                let pts: Vec<egui::Pos2> = t.iter().zip(v.iter())
                    .map(|(&t, &v)| egui::pos2(to_px_x(t + shift),
                                               to_px_y((v as f64).clamp(-lim, lim) * amp * gain + offset)))
                    .collect();
                if pts.len() >= 2 {
                    painter.add(egui::Shape::line(pts, stroke));
                }
            };
            for (a, b) in runs(valid, i0, i1) {
                let (t, v) = (&t[a..b], &v[a..b]);
                if s.sweep {
                    let cut = t.partition_point(|&x| x < x0);
                    run(&t[..cut], &v[..cut], page); // stale ink (previous page)
                    run(&t[cut..], &v[cut..], 0.0);  // fresh ink
                } else {
                    run(t, v, 0.0);
                }
            }
        };

        for k in 0..n_vis {
            let src = s.vis_src[k];
            let offset = s.vis_offset[k];
            let gain = s.vis_gain[k];

            // Dimmed original ghost underneath (ASR cleaned-vs-original comparison).
            if let Some(g) = s.ghost {
                if let Some(gtrace) = g.trace(src) {
                    let (i0, i1) = if s.sweep { (0, g.timestamps.len()) } else { win(&g.timestamps) };
                    line(&g.timestamps, gtrace, &g.valid, i0, i1, offset, gain,
                        egui::Stroke::new(1.0, theme::ghost()));
                }
            }

            let trace = cache.trace(src).unwrap_or(&[]);
            let (i0, i1) = if s.sweep { (0, ts.len()) } else { win(ts) };
            line(ts, trace, &cache.valid, i0, i1, offset, gain,
                egui::Stroke::new(cpu_w, row_color(s, k, main_color)));
        }
    }

    // Sweep write head — the scope cursor at the newest sample, marking where fresh ink
    // is being laid down and (to its right) where the previous page's stale ink still
    // stands.  Styled as a *data* marker (bright, opaque, in the gold accent), not like
    // the pointer's faint grey hover cursor — the two are easy to confuse otherwise.  A
    // short glow ahead of it (over the ink about to be overwritten) gives the sweep a
    // direction of travel.
    if s.sweep {
        if let Some(&head) = ts.last() {
            let (l, r) = (plot_rect.left(), plot_rect.right());
            let hx = to_px_x(head);
            if hx >= l && hx <= r {
                let glow_w = s.phosphor.glow_px();
                let glow_r = (hx + glow_w).min(r);
                if glow_r > hx {
                    painter.rect_filled(
                        egui::Rect::from_min_max(
                            egui::pos2(hx, plot_rect.top()),
                            egui::pos2(glow_r, plot_rect.bottom()),
                        ),
                        0.0,
                        theme::sweep_glow(),
                    );
                }
                painter.line_segment(
                    [egui::pos2(hx, plot_rect.top()), egui::pos2(hx, plot_rect.bottom())],
                    egui::Stroke::new(1.5, theme::sweep_head()),
                );
                // "now" time at the write head — the sweep otherwise labels no instant.
                draw_chip(painter, hx, plot_rect.top() + 2.0,
                          (plot_rect.left(), plot_rect.right()),
                          &format!("now {}", readout_label(head)), theme::sweep_head());
            }
        }
    }

    // Annotation markers — class-colored top header ribbons for duration spans
    // (keeping the trace canvas clean in both Light and Dark themes) and crisp
    // onset vertical lines.  Distinct labels get stable categorical colors across
    // pan/zoom; selecting an annotation highlights its full span.
    let ann_font = egui::FontId::proportional(theme::text::ANNOTATION);
    let (top, bot) = (plot_rect.top(), plot_rect.bottom());
    let (pl, pr) = (plot_rect.left(), plot_rect.right());
    let mut ann_labels: Vec<&str> = s
        .annotations
        .iter()
        .map(|m| m.text)
        .filter(|t| !t.is_empty())
        .collect();
    ann_labels.sort_unstable();
    ann_labels.dedup();
    let label_color = |text: &str| -> egui::Color32 {
        super::annotations::label_color(text, &ann_labels)
    };

    const RIBBON_H: f32 = 20.0;
    let drag_pointer = resp.interact_pointer_pos();
    let mut last_label_right = f32::NEG_INFINITY;
    for m in s.annotations {
        // Live preview geometry when this marker is currently being moved/resized.
        let (eff_onset, eff_dur) = match (s.ann_drag, drag_pointer) {
            (Some(super::AnnDrag::Move { id, grab_offset_s, duration_s }), Some(p)) if id == m.id => {
                let t = x0 + (p.x.clamp(pl, pr) as f64 - pl as f64) / pw * (x1 - x0);
                ((t - grab_offset_s).clamp(0.0, s.duration_s), duration_s)
            }
            (Some(super::AnnDrag::ResizeStart { id, orig_end_s }), Some(p)) if id == m.id => {
                let t = (x0 + (p.x.clamp(pl, pr) as f64 - pl as f64) / pw * (x1 - x0)).clamp(0.0, s.duration_s);
                let (lo, hi) = (t.min(orig_end_s), t.max(orig_end_s));
                (lo, (hi - lo).max(0.0))
            }
            (Some(super::AnnDrag::ResizeEnd { id, orig_onset_s }), Some(p)) if id == m.id => {
                let t = (x0 + (p.x.clamp(pl, pr) as f64 - pl as f64) / pw * (x1 - x0)).clamp(0.0, s.duration_s);
                let (lo, hi) = (orig_onset_s.min(t), orig_onset_s.max(t));
                (lo, (hi - lo).max(0.0))
            }
            _ => (m.onset_s, m.duration_s),
        };
        let end_s = eff_onset + eff_dur;
        if end_s < x0 || eff_onset > x1 {
            continue;
        }
        let col = label_color(m.text);
        let is_bad = super::annotations::is_bad_label(m.text);
        let [cr, cg, cb, _] = col.to_array();
        let px = to_px_x(eff_onset);
        let width = if m.selected { 2.0 } else { 1.0 };

        if eff_dur > 0.0 {
            let x_a = px.clamp(pl, pr);
            let x_b = to_px_x(end_s).clamp(pl, pr);
            if x_b > x_a {
                // Selected spans tint the full body softly; `BAD_*` artifact spans also
                // carry a subtle translucent red wash even when unselected so rejected
                // segments stand out immediately across every channel.
                if m.selected || is_bad {
                    let body_alpha = match (m.selected, is_bad) {
                        (true, true)   => 38,
                        (true, false)  => 26,
                        (false, true)  => 18,
                        (false, false) => 0,
                    };
                    painter.rect_filled(
                        egui::Rect::from_min_max(egui::pos2(x_a, top + RIBBON_H), egui::pos2(x_b, bot)),
                        0.0,
                        egui::Color32::from_rgba_unmultiplied(cr, cg, cb, body_alpha),
                    );
                }
                let ribbon_rect = egui::Rect::from_min_max(
                    egui::pos2(x_a, top),
                    egui::pos2(x_b, top + RIBBON_H),
                );
                let ribbon_fill = egui::Color32::from_rgba_unmultiplied(
                    cr, cg, cb, if m.selected { 72 } else { 36 },
                );
                painter.rect_filled(ribbon_rect, 0.0, ribbon_fill);
                // Crisp top accent stripe makes contiguous spans read as clear blocks.
                painter.rect_filled(
                    egui::Rect::from_min_max(egui::pos2(x_a, top), egui::pos2(x_b, top + 2.5)),
                    0.0,
                    egui::Color32::from_rgba_unmultiplied(
                        cr, cg, cb, if m.selected { 255 } else { 215 },
                    ),
                );
            }
            // Subtle end divider (only when inside view).
            let end_px = to_px_x(end_s);
            if end_px >= pl && end_px <= pr {
                painter.line_segment(
                    [egui::pos2(end_px, top), egui::pos2(end_px, bot)],
                    egui::Stroke::new(
                        if m.selected { 1.5 } else { 0.75 },
                        egui::Color32::from_rgba_unmultiplied(
                            cr, cg, cb, if m.selected { 190 } else { 75 },
                        ),
                    ),
                );
            }
        }

        // Onset line (only when inside view).
        if px >= pl && px <= pr {
            painter.line_segment(
                [egui::pos2(px, top), egui::pos2(px, bot)],
                egui::Stroke::new(
                    width,
                    egui::Color32::from_rgba_unmultiplied(
                        cr, cg, cb, if m.selected { 245 } else { 155 },
                    ),
                ),
            );
        }

        if m.text.is_empty() {
            continue;
        }
        let anchor_x = if eff_dur > 0.0 { px.max(pl) } else { px };
        let label_x = anchor_x + 4.0;
        if !m.selected && label_x <= last_label_right {
            continue;
        }
        let galley = painter.layout_no_wrap(m.text.to_string(), ann_font.clone(), col);
        let lw = galley.size().x;
        let lh = galley.size().y;
        if eff_dur > 0.0 {
            let x_b = to_px_x(end_s).clamp(pl, pr);
            if x_b - anchor_x >= 16.0 {
                let clip = egui::Rect::from_min_max(
                    egui::pos2(anchor_x, top),
                    egui::pos2(x_b - 2.0, top + RIBBON_H),
                );
                painter.with_clip_rect(clip).galley(
                    egui::pos2(label_x, top + 2.5 + (RIBBON_H - 2.5 - lh) * 0.5),
                    galley,
                    col,
                );
                last_label_right = (label_x + lw + 4.0).min(x_b);
            }
        } else {
            painter.with_clip_rect(plot_rect).galley(egui::pos2(label_x, top + 3.0), galley, col);
            last_label_right = label_x + lw + 4.0;
        }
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
                    theme::crop_dim(),
                );
            }
            x = x.max(b);
        }
        if x < r {
            painter.rect_filled(
                egui::Rect::from_min_max(egui::pos2(x, top), egui::pos2(r, bot)),
                0.0,
                theme::crop_dim(),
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
                    egui::Stroke::new(w, theme::crop_edge()),
                );
            }
        }
    }
    // Duration read-out on the crop drag in progress, centred over the previewed band.
    if let Some((cs, ce)) = preview {
        let mid = (to_px_x(cs) + to_px_x(ce)) * 0.5;
        draw_chip(painter, mid, top + 2.0, (l, r),
                  &crate::format::format_duration(ce - cs), theme::text_primary());
    }

    // Scale bar — a vertical I-beam exactly one division (one channel row) tall,
    // a fixed screen height that reads as the amplitude reference.  Hugged to the
    // plot's left edge so it barely touches the traces; its *label* lives in the
    // left gutter (drawn by the caller) so text never overlaps the signal.  Drawn
    // in the plot painter so it bakes into a future PNG export.  Skipped when
    // nothing is visible.
    if n_vis > 0 && (y_hi - y_lo) > 0.0 {
        let cap = 4.0;
        let bar_x = plot_rect.left() + cap + 1.0;
        // Pinned to the bottom of the plot, one division tall.
        let div_px = (cache.row_height_uv / (y_hi - y_lo) * ph) as f32;
        let bar_bot = plot_rect.bottom();
        let bar_top = bar_bot - div_px;
        let stroke = egui::Stroke::new(1.5, theme::text_primary());
        // Vertical bar + end caps (I-beam).
        painter.line_segment(
            [egui::pos2(bar_x, bar_top), egui::pos2(bar_x, bar_bot)],
            stroke,
        );
        painter.line_segment(
            [egui::pos2(bar_x - cap, bar_top), egui::pos2(bar_x + cap, bar_top)],
            stroke,
        );
        painter.line_segment(
            [egui::pos2(bar_x - cap, bar_bot), egui::pos2(bar_x + cap, bar_bot)],
            stroke,
        );
    }

    // Legend for the cleaned-vs-original overlay (ASR / ZapLine-plus) — framed in a
    // translucent top-right card so it stands out legibly above the traces.
    if s.ghost.is_some() {
        let font = egui::FontId::proportional(theme::text::BODY);
        let items = [
            (painter.layout_no_wrap(s.ghost_label.to_string(), font.clone(), theme::text_primary()), theme::asr_clean()),
            (painter.layout_no_wrap("Original".to_string(), font, theme::text_primary()), theme::ghost()),
        ];
        let max_tw = items.iter().map(|(g, _)| g.size().x).fold(0.0_f32, f32::max);
        let row_h  = items.iter().map(|(g, _)| g.size().y).fold(0.0_f32, f32::max);
        let pad_x      = theme::space::PAD_X;
        let pad_y      = theme::space::GAP;
        let swatch_w   = 22.0_f32;
        let swatch_gap = theme::space::MD;
        let row_gap    = theme::space::SM;
        let card_w = pad_x * 2.0 + swatch_w + swatch_gap + max_tw;
        let card_h = pad_y * 2.0 + row_h * 2.0 + row_gap;
        let card = egui::Rect::from_min_size(
            egui::pos2(plot_rect.right() - 10.0 - card_w, plot_rect.top() + 10.0),
            egui::vec2(card_w, card_h),
        );
        painter.rect_filled(card, theme::RADIUS, theme::panel().gamma_multiply(0.92));
        painter.rect_stroke(card, theme::RADIUS, egui::Stroke::new(theme::BORDER_W, theme::border()));

        let sw_x0 = card.left() + pad_x;
        let sw_x1 = sw_x0 + swatch_w;
        let tx_x  = sw_x1 + swatch_gap;
        let mut y = card.top() + pad_y;
        for (galley, color) in items {
            let cy = y + row_h * 0.5;
            painter.line_segment(
                [egui::pos2(sw_x0, cy), egui::pos2(sw_x1, cy)],
                egui::Stroke::new(3.0, color),
            );
            let ty = y + (row_h - galley.size().y) * 0.5;
            painter.galley(egui::pos2(tx_x, ty), galley, theme::text_primary());
            y += row_h + row_gap;
        }
    }

    // ── Interactions ─────────────────────────────────────────────────────────
    let plot_width = plot_rect.width() as f64;
    // Feed the viewport width back so the next decode can size its point budget to it.
    cmd.plot_px_w = Some(plot_rect.width());
    // Screen x → the *true data time* under it.  In sweep mode the page position is not
    // the data time: everything to the right of the write head is the previous page's
    // ink, standing one page (`x1 - x0`) later on screen than it actually occurred.  So
    // pixels past the head map back a page.  Every consumer below (hover→topomap,
    // annotation placement, crop edges) goes through here, so they all agree — and the
    // axis tick labels (via `true_time`) agree with it too.
    let time_at = |sx: f32| -> f64 {
        let t = x0 + (sx as f64 - plot_rect.left() as f64) / pw * (x1 - x0);
        match sweep_head {
            Some(head) if t > head => t - (x1 - x0), // stale ink: one page back
            _ => t,
        }
    };
    // Time a topomap / spectrum of this file samples at.  A sweeping live plot reports
    // the **write head** — the newest sample — so those views animate at "now" rather
    // than tracking the pointer: in a live scope the interesting instant is always the
    // present, and hovering over the stale ink ahead of the head is a meaningless
    // gesture (which is also why the hover cursor is suppressed in sweep).  Any other
    // plot reports the hovered time, so the user can scrub the past.
    if let Some(head) = sweep_head {
        cmd.hover_time = Some(head.clamp(0.0, s.duration_s));
    } else if let Some(hp) = ctx.pointer_hover_pos() {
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

    // Hit-test helpers shared by hover tooltip, ribbon click, and Annotate drag/resize.
    #[derive(Clone, Copy)]
    enum AnnHit {
        ResizeStart(u64, f64), // (id, orig_end_s)
        ResizeEnd(u64, f64),   // (id, orig_onset_s)
        Move(u64, f64, f64),   // (id, onset_s, duration_s)
    }
    impl AnnHit {
        fn id(self) -> u64 {
            match self {
                AnnHit::ResizeStart(id, _) | AnnHit::ResizeEnd(id, _) | AnnHit::Move(id, _, _) => id,
            }
        }
    }
    let hit_ann = |pos: egui::Pos2| -> Option<AnnHit> {
        if !plot_rect.contains(pos) {
            return None;
        }
        const HIT: f32 = 6.0;
        let mut best: Option<(AnnHit, f32, u8)> = None; // (hit, dist, priority: 0=edge, 1=point, 2=body)
        for m in s.annotations {
            let px = to_px_x(m.onset_s);
            if m.duration_s > 0.0 {
                let epx = to_px_x(m.onset_s + m.duration_s);
                let d_start = (pos.x - px).abs();
                let d_end = (pos.x - epx).abs();
                if d_end <= HIT && best.map_or(true, |(_, bd, bp)| (0, d_end) < (bp, bd)) {
                    best = Some((AnnHit::ResizeEnd(m.id, m.onset_s), d_end, 0));
                }
                if d_start <= HIT && best.map_or(true, |(_, bd, bp)| (0, d_start) < (bp, bd)) {
                    best = Some((AnnHit::ResizeStart(m.id, m.onset_s + m.duration_s), d_start, 0));
                }
                if pos.x >= px && pos.x <= epx && best.map_or(true, |(_, _, bp)| 2 < bp) {
                    best = Some((AnnHit::Move(m.id, m.onset_s, m.duration_s), 0.0, 2));
                }
            } else {
                let d = (pos.x - px).abs();
                if d <= HIT && best.map_or(true, |(_, bd, bp)| (1, d) < (bp, bd)) {
                    best = Some((AnnHit::Move(m.id, m.onset_s, 0.0), d, 1));
                }
            }
        }
        best.map(|(h, _, _)| h)
    };

    // Hover tooltip on marker onset lines or top header ribbon (surfaces labels
    // hidden by dense packing or narrow `< 16 px` spans).
    if s.ann_drag.is_none() && s.crop_pending.is_none() {
        if let Some(hp) = ctx.pointer_hover_pos() {
            let in_ribbon = plot_rect.contains(hp) && hp.y <= plot_rect.top() + RIBBON_H;
            if let Some(h) = hit_ann(hp) {
                let near_line = !matches!(h, AnnHit::Move(_, _, d) if d > 0.0);
                if in_ribbon || near_line {
                    if let Some(m) = s.annotations.iter().find(|m| m.id == h.id()) {
                        let lbl = if m.text.is_empty() { "(unlabeled)" } else { m.text };
                        let t_str = if s.duration_s >= 3600.0 {
                            let tot = m.onset_s.max(0.0).floor() as u64;
                            format!("{}:{:02}:{:02}", tot / 3600, (tot % 3600) / 60, tot % 60)
                        } else {
                            format!("{:.2}s", m.onset_s)
                        };
                        let tip = if m.duration_s > 0.0 {
                            format!("{lbl}  ·  {t_str}  ({:.2}s)", m.duration_s)
                        } else {
                            format!("{lbl}  ·  {t_str}")
                        };
                        draw_chip(
                            painter,
                            hp.x,
                            plot_rect.top() + RIBBON_H + 4.0,
                            (plot_rect.left() + 2.0, plot_rect.right() - 2.0),
                            &tip,
                            label_color(m.text),
                        );
                    }
                }
            }
        }
    }

    let shift_held = ctx.input(|i| i.modifiers.shift);
    let mid_pan = resp.dragged_by(egui::PointerButton::Middle);

    if s.mode == super::PlotMode::Annotate {
        let pointer = resp.interact_pointer_pos();

        // Hover / drag cursor feedback.
        if resp.hovered() || s.ann_drag.is_some() {
            let cursor = match s.ann_drag {
                Some(super::AnnDrag::Move { .. }) => egui::CursorIcon::Grabbing,
                Some(super::AnnDrag::ResizeStart { .. } | super::AnnDrag::ResizeEnd { .. }) => {
                    egui::CursorIcon::ResizeHorizontal
                }
                Some(super::AnnDrag::NewSpan { .. }) => egui::CursorIcon::Crosshair,
                None => match ctx.pointer_hover_pos().and_then(hit_ann) {
                    Some(AnnHit::ResizeStart(_, _) | AnnHit::ResizeEnd(_, _)) => {
                        egui::CursorIcon::ResizeHorizontal
                    }
                    Some(AnnHit::Move(_, _, _)) => egui::CursorIcon::Grab,
                    None => egui::CursorIcon::Crosshair,
                },
            };
            ctx.set_cursor_icon(cursor);
        }

        // Live preview chip/band while dragging a new span, move, or resize.
        if let (Some(drag), Some(p)) = (s.ann_drag, pointer) {
            match drag {
                super::AnnDrag::NewSpan { anchor_s, anchor_px } if (p.x - anchor_px).abs() >= 4.0 => {
                    let a = to_px_x(anchor_s);
                    let b = p.x.clamp(plot_rect.left(), plot_rect.right());
                    let (lo, hi) = (a.min(b), a.max(b));
                    painter.rect_filled(
                        egui::Rect::from_min_max(
                            egui::pos2(lo, plot_rect.top()),
                            egui::pos2(hi, plot_rect.bottom()),
                        ),
                        0.0,
                        theme::annotation_fill(),
                    );
                    for x in [lo, hi] {
                        painter.line_segment(
                            [egui::pos2(x, plot_rect.top()), egui::pos2(x, plot_rect.bottom())],
                            egui::Stroke::new(1.0, theme::annotation()),
                        );
                    }
                    draw_chip(
                        painter,
                        (lo + hi) * 0.5,
                        plot_rect.top() + 2.0,
                        (plot_rect.left(), plot_rect.right()),
                        &crate::format::format_duration(time_at(p.x).clamp(0.0, s.duration_s) - anchor_s),
                        theme::text_primary(),
                    );
                }
                super::AnnDrag::Move { grab_offset_s, duration_s, .. } => {
                    let new_on = (time_at(p.x) - grab_offset_s).clamp(0.0, s.duration_s);
                    let lbl = if duration_s > 0.0 {
                        format!("{:.2}s ({:.2}s)", new_on, duration_s)
                    } else {
                        format!("{:.2}s", new_on)
                    };
                    draw_chip(
                        painter,
                        p.x,
                        plot_rect.top() + 2.0,
                        (plot_rect.left(), plot_rect.right()),
                        &lbl,
                        theme::text_primary(),
                    );
                }
                super::AnnDrag::ResizeStart { orig_end_s, .. } => {
                    let t = time_at(p.x).clamp(0.0, s.duration_s);
                    draw_chip(
                        painter,
                        p.x,
                        plot_rect.top() + 2.0,
                        (plot_rect.left(), plot_rect.right()),
                        &crate::format::format_duration(orig_end_s - t),
                        theme::text_primary(),
                    );
                }
                super::AnnDrag::ResizeEnd { orig_onset_s, .. } => {
                    let t = time_at(p.x).clamp(0.0, s.duration_s);
                    draw_chip(
                        painter,
                        p.x,
                        plot_rect.top() + 2.0,
                        (plot_rect.left(), plot_rect.right()),
                        &crate::format::format_duration(t - orig_onset_s),
                        theme::text_primary(),
                    );
                }
                _ => {}
            }
        }

        // Middle-drag or Shift+primary drag pans even while in Annotate mode.
        if mid_pan || (shift_held && resp.dragged_by(egui::PointerButton::Primary)) {
            let dx = resp.drag_delta().x as f64;
            if plot_width > 0.0 {
                cmd.new_view_x0 = Some(s.view_x0 - dx * (s.view_width / plot_width));
            }
        } else {
            if resp.drag_started_by(egui::PointerButton::Primary) {
                if let Some(p) = pointer {
                    let t = time_at(p.x).clamp(0.0, s.duration_s);
                    let drag = match hit_ann(p) {
                        Some(AnnHit::ResizeStart(id, orig_end_s)) => {
                            super::AnnDrag::ResizeStart { id, orig_end_s }
                        }
                        Some(AnnHit::ResizeEnd(id, orig_onset_s)) => {
                            super::AnnDrag::ResizeEnd { id, orig_onset_s }
                        }
                        Some(AnnHit::Move(id, onset_s, duration_s)) => {
                            super::AnnDrag::Move { id, grab_offset_s: t - onset_s, duration_s }
                        }
                        None => super::AnnDrag::NewSpan { anchor_s: t, anchor_px: p.x },
                    };
                    cmd.ann_drag_set = Some(Some(drag));
                }
            }
            if resp.drag_stopped_by(egui::PointerButton::Primary) {
                if let (Some(drag), Some(p)) = (s.ann_drag, pointer) {
                    let t = time_at(p.x).clamp(0.0, s.duration_s);
                    match drag {
                        super::AnnDrag::NewSpan { anchor_px, .. } => {
                            if (p.x - anchor_px).abs() >= 4.0 {
                                cmd.ann_span_commit = Some(t);
                            }
                        }
                        super::AnnDrag::Move { id, grab_offset_s, duration_s } => {
                            cmd.ann_move_commit = Some((id, (t - grab_offset_s).clamp(0.0, s.duration_s), duration_s));
                        }
                        super::AnnDrag::ResizeStart { id, orig_end_s } => {
                            let (lo, hi) = (t.min(orig_end_s), t.max(orig_end_s));
                            cmd.ann_move_commit = Some((id, lo, (hi - lo).max(0.0)));
                        }
                        super::AnnDrag::ResizeEnd { id, orig_onset_s } => {
                            let (lo, hi) = (orig_onset_s.min(t), orig_onset_s.max(t));
                            cmd.ann_move_commit = Some((id, lo, (hi - lo).max(0.0)));
                        }
                    }
                }
                cmd.ann_drag_set = Some(None);
            }
            if resp.clicked_by(egui::PointerButton::Primary) {
                if let Some(p) = pointer {
                    match hit_ann(p) {
                        Some(h) => cmd.ann_select = Some(h.id()),
                        None => cmd.ann_add_at = Some(time_at(p.x).clamp(0.0, s.duration_s)),
                    }
                }
            }
        }
    } else if s.mode == super::PlotMode::Crop {
        if resp.hovered() {
            ctx.set_cursor_icon(egui::CursorIcon::Crosshair);
        }
        if mid_pan || (shift_held && resp.dragged_by(egui::PointerButton::Primary)) {
            let dx = resp.drag_delta().x as f64;
            if plot_width > 0.0 {
                cmd.new_view_x0 = Some(s.view_x0 - dx * (s.view_width / plot_width));
            }
        } else {
            // Drag selects the keep-range (anchor → release).
            if resp.drag_started_by(egui::PointerButton::Primary) {
                if let Some(p) = resp.interact_pointer_pos() {
                    cmd.crop_begin = Some(time_at(p.x).max(0.0));
                }
            }
            if resp.drag_stopped_by(egui::PointerButton::Primary) {
                if let Some(p) = resp.interact_pointer_pos() {
                    cmd.crop_commit = Some(time_at(p.x).max(0.0));
                }
            }
        }
    } else {
        // Normal mode: clicking a marker in the top ribbon selects it without leaving Pan mode.
        if let Some(hp) = ctx.pointer_hover_pos() {
            if plot_rect.contains(hp) && hp.y <= plot_rect.top() + RIBBON_H && hit_ann(hp).is_some() {
                ctx.set_cursor_icon(egui::CursorIcon::PointingHand);
            }
        }
        if resp.clicked_by(egui::PointerButton::Primary) {
            if let Some(p) = resp.interact_pointer_pos() {
                if p.y <= plot_rect.top() + RIBBON_H {
                    if let Some(h) = hit_ann(p) {
                        cmd.ann_select = Some(h.id());
                    }
                }
            }
        }
        if resp.dragged_by(egui::PointerButton::Primary) || mid_pan {
            let dx = resp.drag_delta().x as f64;
            if plot_width > 0.0 {
                cmd.new_view_x0 = Some(s.view_x0 - dx * (s.view_width / plot_width));
            }
        }
    }

    if resp.hovered() {
        let scroll = ctx.input(|i| i.smooth_scroll_delta.y);
        let shift = ctx.input(|i| i.modifiers.shift);
        let alt = ctx.input(|i| i.modifiers.alt);
        if scroll != 0.0 {
            if alt && s.max_scroll > 0 {
                let new_f = (s.ch_scroll_f - scroll as f64 / 30.0).clamp(0.0, s.max_scroll as f64);
                cmd.ch_scroll = Some((new_f.round() as usize, new_f));
            } else if shift {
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

/// A small rounded read-out chip centred horizontally on `cx`, its top at `top_y`,
/// kept within the `clamp` = (left, right) x-bounds.  Floats over the plot for the
/// hover-time, sweep-"now", and span-duration labels — a filled axis-toned box so the
/// figures stay legible over any trace ink underneath.
fn draw_chip(
    painter: &egui::Painter,
    cx: f32,
    top_y: f32,
    clamp: (f32, f32),
    text: &str,
    fg: egui::Color32,
) {
    let galley = painter.layout_no_wrap(
        text.to_string(), theme::num_font(theme::text::TICK), fg);
    let pad  = egui::vec2(5.0, 2.0);
    let size = galley.size() + pad * 2.0;
    let (lo, hi) = clamp;
    let left = (cx - size.x * 0.5).clamp(lo, (hi - size.x).max(lo));
    let rect = egui::Rect::from_min_size(egui::pos2(left, top_y), size);
    painter.rect_filled(rect, 3.0, theme::axis_bg());
    painter.rect_stroke(rect, 3.0, egui::Stroke::new(1.0, theme::border()));
    painter.galley(rect.min + pad, galley, fg);
}

/// Append one channel's window slice to the shared GPU pass buffers as **raw points**,
/// plus its `Chan` entry.  That's the whole job: `plot_wgpu` draws each consecutive pair
/// as an instanced capsule and derives all the geometry (width, round joins, round
/// caps) in the shader, so there is nothing to tessellate here.
///
/// The points are raw: `x = t + t_shift - epoch` (seconds, kept relative so `f32` stays
/// precise on long recordings) and `y = v` (mean-subtracted µV, *no* gain, *no*
/// stacking offset).  The shader applies pan / gain / offset from uniforms, so this
/// buffer is viewport-independent and survives a pan or gain change untouched.
/// `t_shift` moves a run bodily along the time axis — used by sweep mode to redraw the
/// previous page's stale ink one page to the right.
///
/// `lim` clips each value to `±lim` (raw units) — see [`clip_limit`].
#[allow(clippy::too_many_arguments)]
fn push_strip(verts: &mut Vec<f32>, chans: &mut Vec<super::trace::Chan>, ts: &[f64], vals: &[f32], epoch: f64, offset: f64, gain: f64, t_shift: f64, lim: f32) {
    let n = ts.len().min(vals.len());
    if n < 2 {
        return;
    }
    let first = (verts.len() / super::trace::VERT_STRIDE) as i32;
    for i in 0..n {
        // `x` still narrows: timestamps are absolute f64 and only survive f32 once rebased
        // on the epoch.  `y` doesn't — the samples are already f32 all the way from
        // `read_raw`, which is the point of the flat cache.
        verts.push((ts[i] + t_shift - epoch) as f32);
        verts.push(vals[i].clamp(-lim, lim));
    }
    // `count` is a point count; the draw issues `count - 1` segment instances.
    chans.push(super::trace::Chan {
        first, count: n as i32, offset: offset as f32, gain: gain as f32,
    });
}

/// How far (in rows) a trace may swing from its baseline before it is clipped flat.  The
/// auto-scale fits the *typical* channel, so an outlier — a 20× noisy lead, a blink, a
/// trigger line — would otherwise scribble across every other row; clamping it at 1.5 rows
/// (MNE's default clipping) keeps it visibly "too big" while the rest stay readable.
/// Rescaling (−/+, Shift-scroll) moves the clip with the scale, so nothing is hidden for good.
const CLIP_ROWS: f64 = 1.5;

/// The clip bound in a row's **raw** units (pre-gain µV): `CLIP_ROWS` rows on screen is
/// `CLIP_ROWS · uv_per_div / gain` of signal.  `uv_per_div = row_height / amplitude` folds
/// in the view's amplitude, so the bound tracks the −/+ gain.
fn clip_limit(uv_per_div: f64, gain: f64) -> f32 {
    let g = gain.abs().max(1e-12);
    let lim = CLIP_ROWS * uv_per_div / g;
    if lim.is_finite() && lim > 0.0 { lim as f32 } else { f32::MAX }
}

/// The colour of on-screen row `k`.  A multi-modal document colours by axis (so the three
/// lines of a sensor are distinguishable); everything else — every EEG file — keeps the
/// single trace colour, including the ASR-cleaned accent when a ghost is shown.
fn row_color(s: &PlotState<'_>, k: usize, main: egui::Color32) -> egui::Color32 {
    if s.ghost.is_some() {
        return main;                       // ASR comparison owns the colour channel
    }
    s.vis_color.get(k).copied().unwrap_or(main)
}

/// egui premultiplied `Color32` → normalized `[f32; 4]` for a GPU colour uniform.
fn rgba(c: egui::Color32) -> [f32; 4] {
    [c.r() as f32 / 255.0, c.g() as f32 / 255.0, c.b() as f32 / 255.0, c.a() as f32 / 255.0]
}

/// Vertical channel scrollbar within `rect` (supports both smooth drag and click-to-jump).
fn draw_ch_scrollbar(ui: &mut egui::Ui, rect: egui::Rect, s: &PlotState<'_>, cmd: &mut AppCmd) {
    if s.n_total == 0 {
        return;
    }
    let resp = ui.allocate_rect(rect, egui::Sense::click_and_drag());
    let active = resp.hovered() || resp.dragged();
    let pad = if active { 1.0_f32 } else { 2.0 };
    let thumb_color = if s.max_scroll == 0 {
        theme::scroll_thumb_disabled()
    } else if active {
        theme::scroll_thumb_hover()
    } else {
        theme::scroll_thumb()
    };

    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 0.0, theme::scroll_track());

    let vis = s.n_visible.min(s.n_total);
    let thumb_frac_top = s.ch_scroll as f32 / s.n_total as f32;
    let thumb_frac_h = vis as f32 / s.n_total as f32;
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

    if s.max_scroll == 0 {
        return;
    }
    if resp.clicked() {
        if let Some(pos) = resp.interact_pointer_pos() {
            let frac = ((pos.y - rect.top()) / rect.height().max(1.0)).clamp(0.0, 1.0) as f64;
            let new_f = (frac * s.n_total as f64 - vis as f64 * 0.5).clamp(0.0, s.max_scroll as f64);
            cmd.ch_scroll = Some((new_f.round() as usize, new_f));
        }
    } else if resp.drag_started() || resp.dragged() {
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
        theme::scroll_thumb_hover()
    } else {
        theme::scroll_thumb()
    };

    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 0.0, theme::scroll_track());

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

#[cfg(test)]
mod tests {
    use super::elide_to_width;

    /// A stand-in for the painter's text layout: every character is 10 units wide, and the
    /// ellipsis counts as one.  Proportional enough to exercise the logic without a
    /// font stack.
    fn measure(t: &str) -> f32 { t.chars().count() as f32 * 10.0 }

    /// **The freeze.**  A label wider than its gutter must terminate — an earlier version
    /// oscillated between two lengths forever and hung the render thread as soon as an
    /// inference result appeared.  This test hangs rather than fails if that returns,
    /// which is the honest signal: an infinite loop is not a wrong answer, it is no answer.
    #[test]
    fn a_label_wider_than_the_gutter_terminates() {
        let got = elide_to_width("SleepFM-clinical sleep staging", 66.0, measure);
        assert!(measure(&got) <= 66.0, "{got:?} is still too wide");
        assert!(got.ends_with('…'), "a trimmed label must say it was trimmed: {got:?}");
        // 66 units fits 6 glyphs at 10 apiece, and the ellipsis is one of them.
        assert_eq!(got, "Sleep…");
    }

    /// A label that already fits is returned untouched — no gratuitous ellipsis.
    #[test]
    fn a_label_that_fits_is_left_alone() {
        assert_eq!(elide_to_width("Demo", 100.0, measure), "Demo");
        // Exactly at the limit still fits.
        assert_eq!(elide_to_width("Demo", 40.0, measure), "Demo");
    }

    /// Degenerate widths must not loop or panic: with no room for even one glyph the
    /// answer is nothing at all.
    #[test]
    fn no_room_yields_an_empty_label() {
        assert_eq!(elide_to_width("anything", 0.0, measure), "");
        assert_eq!(elide_to_width("anything", -5.0, measure), "");
        assert_eq!(elide_to_width("", 0.0, measure), "");
    }

    /// Multi-byte characters are popped as characters, not bytes — popping a byte would
    /// panic on a char boundary.
    #[test]
    fn multibyte_labels_are_trimmed_by_character() {
        let got = elide_to_width("Ééé—né staging", 55.0, measure);
        assert!(measure(&got) <= 55.0, "{got:?}");
        assert_eq!(got, "Ééé—…");
    }

    /// Whatever the width, the result always fits and always terminates.
    #[test]
    fn every_width_terminates_and_fits() {
        for avail in 0..40 {
            let avail = avail as f32 * 5.0;
            let got = elide_to_width("a moderately long model name", avail, measure);
            assert!(measure(&got) <= avail || got.is_empty(),
                    "avail {avail}: {got:?} does not fit");
        }
    }
}
