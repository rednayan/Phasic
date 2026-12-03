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
use egui_plot::{LineStyle, Polygon, VLine};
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

/// The outcome of drawing the ERP: the plot's response (for pane focus +
/// floating nav placement) plus any channel click from either the plot curves
/// or the scrollable side legend (`Some(Some(i))` toggles channel `i`,
/// `Some(None)` clears back to All).
pub struct DrawResult {
    pub response: egui::Response,
    pub clicked:  Option<Option<usize>>,
}

/// Draw the ERP butterfly into an interactive plot with an optional scrollable
/// right-hand channel legend.  `selected` lists active channel indices (empty =
/// all channels).  When 1–6 channels are selected and `show_sem` is true, each
/// channel gets a shaded `mean ± SEM` confidence band.  Y-axis auto-scales to
/// the currently visible traces (+ SEM + GFP).
#[allow(clippy::too_many_arguments)]
pub fn draw(
    ui:          &mut egui::Ui,
    traces:      &[Trace],
    selected:    &[usize],
    show_legend: bool,
    show_sem:    bool,
    baseline:    Option<(f64, f64)>,
    gfp:         Option<(&[f64], &[f64])>, // (times, gfp)
    nav:         Option<Nav>,
    unit:        &str,
) -> DrawResult {
    // Stable per-channel line ids so `hovered_plot_item` maps back to a channel.
    let line_base = ui.id().with("erp_line");
    let gfp_id = ui.id().with("erp_gfp");
    let filtering = !selected.is_empty();
    let draw_sem = show_sem && filtering && selected.len() <= 6;

    // ── Optional scrollable right-hand channel legend (never overlaps data) ──
    let mut legend_clicked: Option<Option<usize>> = None;
    if show_legend && !traces.is_empty() {
        egui::SidePanel::right(ui.id().with("erp_legend_panel"))
            .exact_width(134.0)
            .resizable(false)
            .frame(
                egui::Frame::none()
                    .fill(super::theme::panel())
                    .inner_margin(egui::Margin::symmetric(super::theme::space::MD, super::theme::space::GAP))
                    .stroke(egui::Stroke::new(super::theme::BORDER_W, super::theme::border())),
            )
            .show_inside(ui, |ui| {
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
                        for (idx, t) in traces.iter().enumerate() {
                            let is_sel = selected.contains(&idx);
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
                                legend_clicked = Some(Some(idx));
                            }
                        }
                    });
            });
    }

    // Y domain from the currently visible channels (+ SEM if shown) + GFP.
    let mut y_max = 1e-6f64;
    for (idx, t) in traces.iter().enumerate() {
        if filtering && !selected.contains(&idx) {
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
    if let Some((_, g)) = gfp {
        for &v in g { if v.is_finite() { y_max = y_max.max(v.abs()); } }
    }
    let y_pad = y_max * 1.12;

    // Snapshot the baseline span (owned) so the closure doesn't borrow it.
    let base_span = baseline.map(|(lo, hi)| (lo.min(hi), lo.max(hi)));

    let unit_owned = unit.to_string();
    let y_lbl = format!("Amplitude ({unit})");
    let plot_response = Chart::new("erp_plot")
        .x_label("Time from event (s)")
        .y_label(&y_lbl)
        .include_y(-y_pad, y_pad)
        .x_steps([1.0, 0.2, 0.1])
        .nav(nav)
        .tooltip(move |name, p| {
            if name.is_empty() {
                format!("{:.3} s\n{:.2} {}", p.x, p.y, unit_owned)
            } else {
                format!("{name}\n{:.3} s\n{:.2} {}", p.x, p.y, unit_owned)
            }
        })
        .show(ui, |pui| {
            // ── Baseline window shading (under the curves) ────────────────────
            if let Some((lo, hi)) = base_span {
                let tint = Color32::from_rgba_unmultiplied(0x5A, 0x60, 0x68, 28);
                pui.polygon(Polygon::new(vec![
                    [lo, -y_pad], [hi, -y_pad], [hi, y_pad], [lo, y_pad],
                ]).fill_color(tint).stroke(egui::Stroke::NONE));
            }

            // ── Event onset marker (t = 0) — distinct dashed attention line ───
            pui.vline(
                VLine::new(0.0)
                    .color(super::theme::warn().gamma_multiply(0.85))
                    .width(1.6)
                    .style(LineStyle::Dashed { length: 6.0 }),
            );

            // ── Optional ±SEM confidence bands (adjacent convex quads — egui's
            //    `Polygon` triangulates as a convex fan, so each consecutive
            //    step is emitted as its own convex 4-vertex trapezoid) ────────
            if draw_sem {
                for (idx, t) in traces.iter().enumerate() {
                    if !selected.contains(&idx) { continue; }
                    let n = t.times.len().min(t.mean.len()).min(t.stderr.len());
                    if n < 2 { continue; }
                    let has_sem = t.stderr[..n].iter().any(|&s| s.is_finite() && s > 1e-9);
                    if !has_sem { continue; }
                    let fill = curve_color(t.ch).gamma_multiply(0.16);
                    let stride = (n / 180).max(1);
                    let mut pts: Vec<(f64, f64, f64)> = Vec::with_capacity(n / stride + 2);
                    let mut k = 0usize;
                    while k < n {
                        let (x, m, s) = (t.times[k], t.mean[k], t.stderr[k]);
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
            }

            // ── Channel mean waveforms ───────────────────────────────────────
            for (idx, t) in traces.iter().enumerate() {
                if filtering && !selected.contains(&idx) { continue; }
                let pts = t.times.iter().zip(t.mean.iter()).map(|(x, v)| [*x, *v]);
                let Some(line) = chart::finite_line(pts) else { continue };
                let width = if filtering { 2.0 } else { 1.2 };
                pui.line(line
                    .color(curve_color(t.ch)).width(width).name(t.label)
                    .id(line_base.with(idx)));
            }

            // ── Global Field Power overlay (bold, on top) ─────────────────────
            if let Some((times, g)) = gfp {
                let pts = times.iter().zip(g.iter()).map(|(x, v)| [*x, *v]);
                if let Some(line) = chart::finite_line(pts) {
                    pui.line(line
                        .color(super::theme::text_primary())
                        .width(2.2)
                        .name("GFP")
                        .id(gfp_id));
                }
            }
        });

    // Map a click on the plot body to a channel selection: the hovered item's id
    // back to its channel (empty space → deselect; GFP → no change).
    let response = plot_response.response;
    let plot_clicked = if response.clicked() {
        match plot_response.hovered_plot_item {
            None => Some(None), // clicked empty space → clear selection
            Some(id) if id == gfp_id => None, // clicked GFP → leave selection as-is
            Some(id) => (0..traces.len()).find(|&idx| line_base.with(idx) == id).map(Some),
        }
    } else {
        None
    };

    DrawResult {
        response,
        clicked: legend_clicked.or(plot_clicked),
    }
}

/// Distinct, theme-friendly line colours cycled by channel order (shared palette
/// with the spectrum so the same channel reads the same colour across panes).
pub fn curve_color(i: usize) -> Color32 {
    super::spectrum::curve_color(i)
}
