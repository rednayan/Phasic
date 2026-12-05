//! ERP renderer, built on `egui_plot` for a fully interactive butterfly plot:
//! scroll to zoom, drag to pan, box-zoom, double-click to reset, a clickable
//! legend and hover read-out.  Like the spectrum, an ERP is a textbook X/Y line
//! chart (amplitude vs peri-event time), so it leans on the plotting crate
//! rather than hand-drawing axes.
//!
//! The caller computes each channel's averaged waveform (see `dsp::epoch`) and
//! passes them in; this module maps them to plot series, dims the non-selected
//! channels when one is highlighted, marks the event onset (t = 0) and baseline
//! window, and optionally overlays the Global Field Power.

use eframe::egui::{self, Color32};
use egui_plot::{HLine, LineStyle, Polygon, VLine};
use super::chart::{self, Chart};
use super::plotnav::Nav;

/// One channel's averaged ERP waveform.
pub struct Trace<'a> {
    /// Display-channel index (the selection key + colour index).
    pub ch:     usize,
    pub label:  &'a str,
    /// Peri-event times (s, relative to onset) — shared across traces.
    pub times:  &'a [f64],
    /// Baseline-corrected, epoch-averaged amplitude (µV).
    pub mean:   &'a [f64],
    /// Standard error of the mean across epochs (µV).
    pub stderr: &'a [f64],
}

/// Optional second-condition overlay (drawn dashed alongside Condition A).
pub struct Overlay<'a> {
    pub traces:  &'a [Trace<'a>],
    pub gfp:     Option<(&'a [f64], &'a [f64])>,
    pub label_a: &'a str,
    pub label_b: &'a str,
}

/// Scalp-field snapshot at a single ERP latency for the live side topomap
/// (MNE `plot_joint` / EEGLAB `timtopo` style).
pub struct TopoSlice<'a> {
    /// `(display_ch, [x, y] disc pos, value, label)` for positioned EEG channels.
    pub markers:   Vec<(usize, [f32; 2], f32, String)>,
    /// Latency (s) represented by this scalp slice.
    pub time_s:    f64,
    /// Whether `time_s` is pinned by the user (vs live hover / default GFP peak).
    pub pinned:    bool,
    /// Short caption (e.g. `"Target − Standard"` or `"Standard"`).
    pub title:     &'a str,
    /// Peak channel readout at `time_s` (e.g. `"Pz +3.9 µV"`).
    pub peak_text: String,
}

/// The outcome of drawing the ERP: the plot's response (for pane focus +
/// floating nav placement), any channel click (`Some(Some(ch))` toggles display
/// channel `ch`, `Some(None)` clears back to All), the live hovered latency,
/// and any pin/unpin action (`Some(Some(t))` pins latency `t`, `Some(None)` unpins).
pub struct DrawResult {
    pub response:     egui::Response,
    pub clicked:      Option<Option<usize>>,
    pub hovered_time: Option<f64>,
    pub pin_time:     Option<Option<f64>>,
}

/// Draw the ERP butterfly into an interactive plot with an optional right-hand
/// latency scalp topomap and scrollable channel legend.  `selected` lists active
/// display-channel indices (`Trace.ch`; empty = all channels).  When 1–6 channels
/// are selected and `show_sem` is true, each channel gets a shaded `mean ± SEM`
/// confidence band.  Y-axis auto-scales to the currently visible traces (+ SEM + GFP).
#[allow(clippy::too_many_arguments)]
pub fn draw(
    ui:          &mut egui::Ui,
    traces:      &[Trace],
    overlay:     Option<&Overlay>,
    selected:    &[usize],
    show_legend: bool,
    show_sem:    bool,
    neg_up:      bool,
    baseline:    Option<(f64, f64)>,
    gfp:         Option<(&[f64], &[f64])>, // (times, gfp)
    topo:        Option<&TopoSlice>,
    nav:         Option<Nav>,
    unit:        &str,
) -> DrawResult {
    // Stable per-channel line ids keyed by display-channel index `t.ch`.
    let line_base = ui.id().with("erp_line");
    let line_b_base = ui.id().with("erp_line_b");
    let gfp_id = ui.id().with("erp_gfp");
    let gfp_b_id = ui.id().with("erp_gfp_b");
    let filtering = !selected.is_empty();
    let draw_sem = show_sem && filtering && selected.len() <= 6;
    let sign = if neg_up { -1.0 } else { 1.0 };

    // ── Optional right-hand side panel (Latency Topomap + scrollable Legend) ──
    let mut legend_clicked: Option<Option<usize>> = None;
    let mut unpin_clicked = false;
    let show_side = (show_legend && !traces.is_empty()) || topo.is_some();
    if show_side {
        let side_w = if topo.is_some() { 168.0 } else { 134.0 };
        egui::SidePanel::right(ui.id().with("erp_legend_panel"))
            .exact_width(side_w)
            .resizable(false)
            .frame(
                egui::Frame::none()
                    .fill(super::theme::panel())
                    .inner_margin(egui::Margin::symmetric(super::theme::space::MD, super::theme::space::GAP))
                    .stroke(egui::Stroke::new(super::theme::BORDER_W, super::theme::border())),
            )
            .show_inside(ui, |ui| {
                // ── Live Latency Scalp Topomap ────────────────────────────────
                if let Some(ts) = topo {
                    if draw_mini_topomap(ui, ts, selected, unit) {
                        unpin_clicked = true;
                    }
                    if show_legend && !traces.is_empty() {
                        ui.add_space(super::theme::space::SM);
                        ui.separator();
                        ui.add_space(super::theme::space::XS);
                    }
                }

                // ── Scrollable Channel Legend ─────────────────────────────────
                if show_legend && !traces.is_empty() {
                    ui.horizontal(|ui| {
                        let all_active = !filtering;
                        if super::theme::chip_toggle(ui, "All", all_active, None)
                            .on_hover_text("Show all channels (butterfly)")
                            .clicked()
                        {
                            legend_clicked = Some(None);
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let count_txt = if filtering {
                                format!("{}/{}", selected.len(), traces.len())
                            } else {
                                format!("{} ch", traces.len())
                            };
                            ui.label(
                                egui::RichText::new(count_txt)
                                    .small()
                                    .color(super::theme::text_faint()),
                            );
                        });
                    });
                    ui.add_space(super::theme::space::XS);
                    ui.separator();
                    ui.add_space(super::theme::space::XS);
                    egui::ScrollArea::vertical()
                        .id_salt(ui.id().with("erp_legend_scroll"))
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            ui.spacing_mut().item_spacing.y = super::theme::space::XS;
                            let font = egui::FontId::proportional(super::theme::text::SMALL);
                            for t in traces {
                                let is_sel = selected.contains(&t.ch);
                                let (rect, resp) = ui.allocate_exact_size(
                                    egui::vec2(ui.available_width(), super::theme::CHIP_H),
                                    egui::Sense::click(),
                                );
                                let resp = resp
                                    .on_hover_cursor(egui::CursorIcon::PointingHand)
                                    .on_hover_text(if is_sel {
                                        "Click to remove channel from view"
                                    } else if filtering {
                                        "Click to add channel to comparison"
                                    } else {
                                        "Click to focus this channel (then click more to compare)"
                                    });
                                if is_sel {
                                    ui.painter().rect_filled(rect, super::theme::RADIUS_SM, super::theme::accent_weak());
                                } else if resp.hovered() {
                                    ui.painter().rect_filled(rect, super::theme::RADIUS_SM, super::theme::bg());
                                }
                                let cy = rect.center().y;
                                let col = curve_color(t.ch);
                                let swatch_col = if filtering && !is_sel {
                                    col.gamma_multiply(0.35)
                                } else {
                                    col
                                };
                                ui.painter().line_segment(
                                    [egui::pos2(rect.left() + 4.0, cy), egui::pos2(rect.left() + 14.0, cy)],
                                    egui::Stroke::new(2.2, swatch_col),
                                );
                                let txt_col = if is_sel {
                                    super::theme::text_primary()
                                } else if filtering {
                                    super::theme::text_faint()
                                } else {
                                    super::theme::text_muted()
                                };
                                let clip = egui::Rect::from_min_max(
                                    egui::pos2(rect.left() + 18.0, rect.top()),
                                    egui::pos2(rect.right() - if is_sel { 18.0 } else { 4.0 }, rect.bottom()),
                                );
                                ui.painter().with_clip_rect(clip).text(
                                    egui::pos2(rect.left() + 18.0, cy),
                                    egui::Align2::LEFT_CENTER,
                                    t.label,
                                    font.clone(),
                                    txt_col,
                                );
                                if is_sel {
                                    ui.painter().text(
                                        egui::pos2(rect.right() - 4.0, cy),
                                        egui::Align2::RIGHT_CENTER,
                                        egui_phosphor::regular::CHECK,
                                        font.clone(),
                                        super::theme::accent(),
                                    );
                                }
                                if resp.clicked() {
                                    legend_clicked = Some(Some(t.ch));
                                }
                            }
                        });
                }
            });
    }

    // Y domain from the currently visible channels (+ SEM + overlay + GFP).
    let mut y_max = 1e-6f64;
    let mut scan_traces = |ts: &[Trace]| {
        for t in ts {
            if filtering && !selected.contains(&t.ch) {
                continue;
            }
            for (k, &v) in t.mean.iter().enumerate() {
                if !v.is_finite() { continue; }
                let sem = if draw_sem {
                    t.stderr.get(k).copied().filter(|s| s.is_finite() && *s > 0.0).unwrap_or(0.0)
                } else {
                    0.0
                };
                y_max = y_max.max((v.abs() + sem).abs());
            }
        }
    };
    scan_traces(traces);
    if let Some(ov) = overlay {
        scan_traces(ov.traces);
        if let Some((_, g)) = ov.gfp {
            for &v in g { if v.is_finite() { y_max = y_max.max(v.abs()); } }
        }
    }
    if let Some((_, g)) = gfp {
        for &v in g { if v.is_finite() { y_max = y_max.max(v.abs()); } }
    }
    let y_pad = y_max * 1.12;

    // Time bounds for clamping hovered latency.
    let (t_min, t_max) = traces.first()
        .and_then(|t| Some((*t.times.first()?, *t.times.last()?)))
        .unwrap_or((-0.2, 0.8));

    // Snapshot the baseline span (owned) so the closure doesn't borrow it.
    let base_span = baseline.map(|(lo, hi)| (lo.min(hi), lo.max(hi)));

    let unit_owned = unit.to_string();
    let y_lbl = if neg_up {
        format!("Amplitude ({unit}, −Up)")
    } else {
        format!("Amplitude ({unit})")
    };
    let mut chart = Chart::new("erp_plot")
        .x_label("Latency (ms)")
        .y_label(&y_lbl)
        .include_y(-y_pad, y_pad)
        .x_steps([1.0, 0.2, 0.1])
        .x_formatter(|mark, _| {
            let ms = mark.value * 1000.0;
            let ms = if ms.abs() < 0.5 { 0.0 } else { ms };
            format!("{ms:.0}")
        })
        .nav(nav)
        .tooltip(move |name, p| {
            let ms = p.x * 1000.0;
            let is_gfp = name.starts_with("GFP");
            let val = if is_gfp { p.y.abs() } else { p.y * sign };
            if name.is_empty() {
                format!("{ms:+.0} ms\n{val:+.2} {unit_owned}")
            } else {
                format!("{name}\n{ms:+.0} ms\n{val:+.2} {unit_owned}")
            }
        });
    if neg_up {
        chart = chart.y_formatter(|mark, _| {
            let v = -mark.value;
            let v = if v.abs() < 1e-9 { 0.0 } else { v };
            if (v - v.round()).abs() < 1e-6 {
                format!("{v:.0}")
            } else {
                format!("{v:.1}")
            }
        });
    }

    let plot_response = chart.show(ui, |pui| {
        // ── Baseline window shading (under the curves) ────────────────────
        if let Some((lo, hi)) = base_span {
            let tint = Color32::from_rgba_unmultiplied(0x5A, 0x60, 0x68, 28);
            pui.polygon(Polygon::new(vec![
                [lo, -y_pad], [hi, -y_pad], [hi, y_pad], [lo, y_pad],
            ]).fill_color(tint).stroke(egui::Stroke::NONE));
        }

        // ── Explicit 0 µV horizontal baseline reference line ──────────────
        pui.hline(
            HLine::new(0.0)
                .color(super::theme::border_strong().gamma_multiply(0.9))
                .width(1.1),
        );

        // ── Event onset marker (t = 0) — distinct dashed attention line ───
        pui.vline(
            VLine::new(0.0)
                .color(super::theme::warn().gamma_multiply(0.85))
                .width(1.6)
                .style(LineStyle::Dashed { length: 6.0 }),
        );

        // ── Active latency cursor (tracks hover/peak or pinned time) ──────
        if let Some(ts) = topo {
            let vline = VLine::new(ts.time_s)
                .color(if ts.pinned {
                    super::theme::accent()
                } else {
                    super::theme::accent().gamma_multiply(0.55)
                })
                .width(if ts.pinned { 1.5 } else { 1.1 });
            pui.vline(if ts.pinned {
                vline
            } else {
                vline.style(LineStyle::Dashed { length: 4.0 })
            });
        }

        // ── Helper to draw ±SEM bands ─────────────────────────────────────
        let draw_sem_bands = |pui: &mut egui_plot::PlotUi, ts: &[Trace], alpha: f32| {
            for t in ts {
                if !selected.contains(&t.ch) { continue; }
                let n = t.times.len().min(t.mean.len()).min(t.stderr.len());
                if n < 2 { continue; }
                let has_sem = t.stderr[..n].iter().any(|&s| s.is_finite() && s > 1e-9);
                if !has_sem { continue; }
                let fill = curve_color(t.ch).gamma_multiply(alpha);
                let stride = (n / 180).max(1);
                let mut pts: Vec<(f64, f64, f64)> = Vec::with_capacity(n / stride + 2);
                let mut k = 0usize;
                while k < n {
                    let (x, m, s) = (t.times[k], t.mean[k] * sign, t.stderr[k]);
                    if x.is_finite() && m.is_finite() && s.is_finite() {
                        pts.push((x, m + s, m - s));
                    }
                    if k == n - 1 { break; }
                    k = (k + stride).min(n - 1);
                }
                for w in pts.windows(2) {
                    let (x0, hi0, lo0) = w[0];
                    let (x1, hi1, lo1) = w[1];
                    pui.polygon(
                        Polygon::new(vec![[x0, hi0], [x1, hi1], [x1, lo1], [x0, lo0]])
                            .fill_color(fill)
                            .stroke(egui::Stroke::NONE),
                    );
                }
            }
        };

        if draw_sem {
            if let Some(ov) = overlay {
                draw_sem_bands(pui, ov.traces, 0.10);
            }
            draw_sem_bands(pui, traces, 0.16);
        }

        // ── Optional Condition B overlay traces (dashed, behind Condition A)
        if let Some(ov) = overlay {
            for t in ov.traces {
                if filtering && !selected.contains(&t.ch) { continue; }
                let pts = t.times.iter().zip(t.mean.iter()).map(|(x, v)| [*x, *v * sign]);
                let Some(line) = chart::finite_line(pts) else { continue };
                let width = if filtering { 1.7 } else { 1.0 };
                let col = curve_color(t.ch).gamma_multiply(if filtering { 0.78 } else { 0.45 });
                let lbl = format!("{} ({})", t.label, ov.label_b);
                pui.line(line
                    .color(col).width(width)
                    .style(LineStyle::Dashed { length: 5.0 })
                    .name(lbl)
                    .id(line_b_base.with(t.ch)));
            }
        }

        // ── Primary channel mean waveforms ────────────────────────────────
        for t in traces {
            if filtering && !selected.contains(&t.ch) { continue; }
            let pts = t.times.iter().zip(t.mean.iter()).map(|(x, v)| [*x, *v * sign]);
            let Some(line) = chart::finite_line(pts) else { continue };
            let width = if filtering { 2.0 } else { 1.2 };
            let lbl = match overlay {
                Some(ov) => format!("{} ({})", t.label, ov.label_a),
                None     => t.label.to_string(),
            };
            pui.line(line
                .color(curve_color(t.ch)).width(width).name(lbl)
                .id(line_base.with(t.ch)));
        }

        // ── Global Field Power overlay (always oriented upward) ───────────
        if let Some(ov) = overlay {
            if let Some((times, g)) = ov.gfp {
                let pts = times.iter().zip(g.iter()).map(|(x, v)| [*x, *v]);
                if let Some(line) = chart::finite_line(pts) {
                    pui.line(line
                        .color(super::theme::text_muted())
                        .width(1.8)
                        .style(LineStyle::Dashed { length: 5.0 })
                        .name(format!("GFP ({})", ov.label_b))
                        .id(gfp_b_id));
                }
            }
        }
        if let Some((times, g)) = gfp {
            let pts = times.iter().zip(g.iter()).map(|(x, v)| [*x, *v]);
            if let Some(line) = chart::finite_line(pts) {
                let gfp_name = match overlay {
                    Some(ov) => format!("GFP ({})", ov.label_a),
                    None     => "GFP".to_string(),
                };
                pui.line(line
                    .color(super::theme::text_primary())
                    .width(2.2)
                    .name(gfp_name)
                    .id(gfp_id));
            }
        }
    });

    // Live hovered latency on the ERP plot (clamped to epoch bounds).
    let response = plot_response.response;
    let hovered_time = response.hover_pos().map(|pos| {
        plot_response.transform.value_from_position(pos).x.clamp(t_min, t_max)
    });

    let shift_held = ui.input(|i| i.modifiers.shift);
    let pin_time = if unpin_clicked {
        Some(None)
    } else if response.clicked() && shift_held {
        hovered_time.map(Some)
    } else {
        None
    };

    // Map a normal (non-Shift) click on the plot body to a channel selection.
    let plot_clicked = if response.clicked() && !shift_held {
        match plot_response.hovered_plot_item {
            None => Some(None),
            Some(id) if id == gfp_id || id == gfp_b_id => None,
            Some(id) => traces.iter()
                .find(|t| line_base.with(t.ch) == id || line_b_base.with(t.ch) == id)
                .map(|t| Some(t.ch)),
        }
    } else {
        None
    };

    DrawResult {
        response,
        clicked: legend_clicked.or(plot_clicked),
        hovered_time,
        pin_time,
    }
}

/// Compact smooth Thin-Plate-Spline scalp topomap rendered at the top of the
/// ERP right-hand panel.  Returns `true` if the user clicked `Unpin`.
fn draw_mini_topomap(
    ui:       &mut egui::Ui,
    ts:       &TopoSlice,
    selected: &[usize],
    unit:     &str,
) -> bool {
    let mut unpinned = false;
    let avail_w = ui.available_width().max(120.0);

    // Header row: latency readout + unpin chip when pinned.
    ui.horizontal(|ui| {
        let ms = ts.time_s * 1000.0;
        let ms = if ms.abs() < 0.5 { 0.0 } else { ms };
        ui.label(
            egui::RichText::new(format!("@ {ms:+.0} ms"))
                .small()
                .strong()
                .color(if ts.pinned { super::theme::accent() } else { super::theme::text_primary() }),
        );
        if ts.pinned {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("Unpin")
                    .on_hover_text("Return to live hover / GFP peak tracking")
                    .clicked()
                {
                    unpinned = true;
                }
            });
        }
    });

    // Disc canvas.
    let disc_side = avail_w.min(144.0);
    let (rect, _) = ui.allocate_exact_size(egui::vec2(avail_w, disc_side), egui::Sense::hover());
    let painter = ui.painter_at(rect);
    let center = rect.center();

    let r_outer = ts.markers.iter()
        .map(|(_, p, _, _)| (p[0] * p[0] + p[1] * p[1]).sqrt())
        .fold(1.0f32, f32::max)
        .clamp(1.0, 1.28);
    let r_head = (disc_side * 0.5) * 0.84 / r_outer;
    let r_disp = r_head * r_outer;
    let to_screen = |p: [f32; 2]| super::scalp::to_screen(center, r_head, p);

    let vmax = ts.markers.iter().fold(1e-6f32, |m, (_, _, v, _)| m.max(v.abs()));
    let points: Vec<([f32; 2], f32)> = ts.markers.iter().map(|&(_, p, v, _)| (p, v)).collect();
    let color = |v: f32| chart::diverging(v / vmax);
    let grid = super::scalp::field_mesh_ext(&painter, center, r_head, r_outer, &points, 48, color);

    let cstroke = egui::Stroke::new(0.7, Color32::from_rgba_unmultiplied(20, 20, 25, 85));
    for k in 1..=5 {
        let level = -vmax + (2.0 * vmax) * k as f32 / 6.0;
        for (a, b) in super::topomap::contour_segments(&grid, level) {
            painter.line_segment([to_screen(a), to_screen(b)], cstroke);
        }
    }
    if r_outer > 1.02 {
        painter.circle_stroke(center, r_disp, egui::Stroke::new(0.8, super::theme::border_strong()));
    }
    super::scalp::head_outline(&painter, center, r_head, egui::Stroke::new(1.3, super::theme::text_primary()), true);

    for &(ch, pos, _, _) in &ts.markers {
        let p = to_screen(pos);
        let is_sel = selected.contains(&ch);
        let r = if is_sel { 2.6 } else { 1.5 };
        painter.circle_filled(p, r, super::theme::text_primary());
        if is_sel {
            painter.circle_stroke(p, 4.5, egui::Stroke::new(1.3, super::theme::accent()));
        }
    }

    // Compact horizontal diverging colorbar strip.
    let (bar_rect, _) = ui.allocate_exact_size(egui::vec2(avail_w, 7.0), egui::Sense::hover());
    let steps = 28usize;
    let sw = bar_rect.width() / steps as f32;
    for s in 0..steps {
        let t = -1.0 + 2.0 * (s as f32 + 0.5) / steps as f32;
        let r = egui::Rect::from_min_max(
            egui::pos2(bar_rect.left() + s as f32 * sw, bar_rect.top()),
            egui::pos2(bar_rect.left() + (s + 1) as f32 * sw + 0.5, bar_rect.bottom()),
        );
        ui.painter().rect_filled(r, 0.0, chart::diverging(t));
    }
    ui.painter().rect_stroke(bar_rect, 1.0, egui::Stroke::new(0.6, super::theme::border()));

    // Scale endpoints + peak readout.
    let hi_txt = super::topomap::fmt_tick(vmax, 2.0 * vmax);
    ui.horizontal(|ui| {
        ui.label(egui::RichText::new(format!("−{hi_txt}")).small().color(super::theme::text_faint()));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(egui::RichText::new(format!("+{hi_txt} {unit}")).small().color(super::theme::text_faint()));
        });
    });
    if !ts.peak_text.is_empty() {
        ui.label(
            egui::RichText::new(&ts.peak_text)
                .small()
                .color(super::theme::text_muted()),
        );
    }
    if !ts.title.is_empty() {
        ui.label(
            egui::RichText::new(ts.title)
                .small()
                .color(super::theme::text_faint()),
        );
    }
    if !ts.pinned {
        ui.label(
            egui::RichText::new("Hover · Shift+click pin")
                .small()
                .color(super::theme::text_faint()),
        );
    }
    unpinned
}

/// Distinct, theme-friendly line colours cycled by channel order (shared palette
/// with the spectrum so the same channel reads the same colour across panes).
pub fn curve_color(i: usize) -> Color32 {
    super::spectrum::curve_color(i)
}
