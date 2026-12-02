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
use egui_plot::{Polygon, VLine};
use super::chart::{self, Chart};
use super::plotnav::Nav;

/// One channel's averaged ERP waveform.
pub struct Trace<'a> {
    /// Display-channel index (the selection key + colour index).
    pub ch:    usize,
    pub label: &'a str,
    /// Peri-event times (s, relative to onset) — shared across traces.
    pub times: &'a [f64],
    /// Baseline-corrected, epoch-averaged amplitude (µV).
    pub mean:  &'a [f64],
}

/// The outcome of drawing the ERP: the plot's response (for pane focus) plus, if
/// the plot body was clicked, which channel the pointer was over — `Some(i)` for a
/// trace, `None` for empty space.  The caller maps this onto its selection state
/// so clicking a trace and the channel dropdown drive the *same* `view.channel`.
pub struct DrawResult {
    pub response: egui::Response,
    /// `Some(Some(i))` = clicked trace `i`; `Some(None)` = clicked empty space;
    /// `None` = no click this frame (or clicked a non-selectable item like GFP).
    pub clicked:  Option<Option<usize>>,
}

/// Draw the ERP butterfly into an interactive plot.  With no `selected` channel
/// every trace is drawn (butterfly); with one selected, *only* that trace is drawn
/// (it's either in the plot or not — no dimming).  `baseline` is the shaded
/// pre-stimulus window; `gfp` the Global Field Power overlay; `nav` a one-shot
/// toolbar navigation.  Clicking a trace selects it (returned in
/// `DrawResult::clicked`); the legend is a non-interactive colour key (its
/// click-to-hide is neutralised so it can't fight the dropdown/click selection).
#[allow(clippy::too_many_arguments)]
pub fn draw(
    ui:       &mut egui::Ui,
    traces:   &[Trace],
    selected: Option<usize>,
    baseline: Option<(f64, f64)>,
    gfp:      Option<(&[f64], &[f64])>, // (times, gfp)
    nav:      Option<Nav>,
    unit:     &str,
) -> DrawResult {
    // Stable per-channel line ids so `hovered_plot_item` maps back to a channel.
    let line_base = ui.id().with("erp_line");
    let gfp_id = ui.id().with("erp_gfp");

    // Y domain from the data (channel means + gfp), with a little headroom.
    let mut y_max = 1e-6f64;
    for t in traces {
        for &v in t.mean {
            if v.is_finite() { y_max = y_max.max(v.abs()); }
        }
    }
    if let Some((_, g)) = gfp {
        for &v in g { if v.is_finite() { y_max = y_max.max(v.abs()); } }
    }
    let y_pad = y_max * 1.1;

    // Snapshot the baseline span (owned) so the closure doesn't borrow it.
    let base_span = baseline.map(|(lo, hi)| (lo.min(hi), lo.max(hi)));

    // A colour-key legend (non-interactive): its click-to-hide is neutralised so it
    // can't fight the dropdown/click channel selection.
    let unit_owned = unit.to_string();
    let y_lbl = format!("Amplitude ({unit})");
    let plot_response = Chart::new("erp_plot")
        .legend_static()
        .x_label("Time from event (s)")
        .y_label(&y_lbl)
        .include_y(-y_pad, y_pad)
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
                let tint = Color32::from_rgba_unmultiplied(0x5A, 0x60, 0x68, 18);
                pui.polygon(Polygon::new(vec![
                    [lo, -y_pad], [hi, -y_pad], [hi, y_pad], [lo, y_pad],
                ]).fill_color(tint).stroke(egui::Stroke::NONE));
            }

            // ── Event onset marker (t = 0) ────────────────────────────────────
            pui.vline(VLine::new(0.0)
                .color(super::theme::baseline())
                .width(1.0));

            // ── Channel lines: all when none selected (butterfly), else only the
            //    selected one (no dimming — a channel is either in the plot or not).
            for t in traces {
                if let Some(sel) = selected {
                    if sel != t.ch { continue; }
                }
                let pts = t.times.iter().zip(t.mean.iter()).map(|(x, v)| [*x, *v]);
                let Some(line) = chart::finite_line(pts) else { continue };
                let width = if selected == Some(t.ch) { 1.8 } else { 1.2 };
                pui.line(line
                    .color(curve_color(t.ch)).width(width).name(t.label)
                    .id(line_base.with(t.ch)));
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
    let clicked = if response.clicked() {
        match plot_response.hovered_plot_item {
            None => Some(None), // clicked empty space → clear selection
            Some(id) if id == gfp_id => None, // clicked GFP → leave selection as-is
            Some(id) => traces.iter().find(|t| line_base.with(t.ch) == id)
                .map(|t| Some(t.ch)),
        }
    } else {
        None
    };

    DrawResult { response, clicked }
}

/// Distinct, theme-friendly line colours cycled by channel order (shared palette
/// with the spectrum so the same channel reads the same colour across panes).
pub fn curve_color(i: usize) -> Color32 {
    super::spectrum::curve_color(i)
}
