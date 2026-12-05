//! Renderers for the ICA review pane.
//!
//! Two surfaces: a compact **component scalp map** (`mini_map`) — the
//! interpolated field of a component's mixing-matrix column, drawn small enough
//! to tile into a grid — and the selected component's **activation** time course
//! and **spectrum**, both interactive charts.  The map derives from the shared
//! scalp painter (`ui::scalp`) and the two line charts from the shared line-chart
//! builder (`ui::chart`), so they carry the same house style (zoom / drag /
//! scroll, axis labels, hover read-out) as the spectrum / ERP panes.  Pure drawing
//! — the caller resolves electrode positions (`crate::topo`) and supplies the
//! component values.

use eframe::egui::{self, Color32};
use super::chart::{self, Chart};
use super::{scalp, theme};

/// Interpolation grid resolution for a compact map (coarser than the full
/// topomap — these are thumbnails).
const GRID: usize = 40;
/// Higher grid resolution for the enlarged selected-component detail map.
const GRID_DETAIL: usize = 64;

/// Draw a component's scalp map into `rect`: the interpolated field of the
/// component's per-channel projection, clipped to a head disc, plus electrode
/// dots and a nose.  `markers` are `(disc position, value)` per positioned
/// channel; `vmax` sets the symmetric ± colour scale (pass a grid-wide maximum so
/// components are visually comparable).  Diverging colours — an ICA map is a
/// signed projection with no privileged zero side.
pub fn mini_map(painter: &egui::Painter, rect: egui::Rect, markers: &[([f32; 2], f32)], vmax: f32) {
    let r = rect.width().min(rect.height()) * 0.5 * 0.90;
    let center = rect.center();

    if markers.is_empty() {
        scalp::empty_disc(painter, center, r);
        return;
    }
    let vmax = vmax.max(1e-6);

    scalp::field_mesh(painter, center, r, markers, GRID, |v| chart::diverging(v / vmax));
    scalp::head_outline(painter, center, r, egui::Stroke::new(1.2, theme::text_primary()), false);

    // Electrode dots.
    for &(p, _) in markers {
        painter.circle_filled(scalp::to_screen(center, r, p), 1.2, theme::text_muted());
    }
}

/// Draw an enlarged scalp map for the selected component in the detail strip:
/// higher interpolation resolution, full head outline (ears + nose), and crisp
/// electrode markers.
pub fn detail_map(painter: &egui::Painter, rect: egui::Rect, markers: &[([f32; 2], f32)], vmax: f32) {
    let r = rect.width().min(rect.height()) * 0.5 * 0.84;
    let center = rect.center();

    if markers.is_empty() {
        scalp::empty_disc(painter, center, r);
        return;
    }
    let vmax = vmax.max(1e-6);

    scalp::field_mesh(painter, center, r, markers, GRID_DETAIL, |v| chart::diverging(v / vmax));
    scalp::head_outline(painter, center, r, egui::Stroke::new(1.5, theme::text_primary()), true);

    for &(p, _) in markers {
        let pt = scalp::to_screen(center, r, p);
        painter.circle_filled(pt, 2.0, Color32::from_rgba_unmultiplied(255, 255, 255, 190));
        painter.circle_filled(pt, 1.3, theme::text_primary());
    }
}

/// Draw the selected component's activation time course (µV·arb, unit-variance)
/// into an interactive plot.  Returns the plot response for pane focus.
pub fn draw_activation(ui: &mut egui::Ui, times: &[f64], activation: &[f64], color: Color32) -> egui::Response {
    // `finite_line` drops non-finite samples (e.g. from the zero-phase decode
    // filter on a residual transient) and skips a <2-point series, so a stray NaN
    // can't poison the plot bounds.
    let pts = times.iter().zip(activation).map(|(&t, &v)| [t, v]);
    Chart::new("ica_act")
        .x_label("Time (s)")
        .y_label("Amplitude (arb)")
        .x_steps([10.0, 5.0, 1.0])
        .tooltip(|_, p| format!("{:.3} s\n{:.2}", p.x, p.y))
        .show(ui, |pui| {
            if let Some(line) = chart::finite_line(pts) {
                pui.line(line.color(color).width(1.3));
            }
        }).response
}

/// Draw the selected component's Welch spectrum (log power) into an interactive
/// plot.  `fmax` caps the plotted frequency range (e.g. `Some(60.0)` for EEG
/// readability, `None` for full Nyquist).  Returns the plot response for focus.
pub fn draw_spectrum(
    ui:    &mut egui::Ui,
    freqs: &[f64],
    psd:   &[f64],
    color: Color32,
    fmax:  Option<f64>,
) -> egui::Response {
    // Log power (dB) — the same convention as the spectrum pane's default.
    let pts = freqs.iter().zip(psd)
        .filter(|(&f, _)| fmax.is_none_or(|hi| f <= hi))
        .map(|(&f, &p)| [f, 10.0 * (p.max(1e-20)).log10()]);
    let chart = Chart::new("ica_psd")
        .x_label("Frequency (Hz)")
        .y_label("Power (dB)")
        .tooltip(|_, p| format!("{:.1} Hz\n{:.2} dB", p.x, p.y));
    let chart = match fmax {
        Some(hi) => chart.include_x(0.0, hi).x_steps([20.0, 10.0, 5.0]),
        None => chart,
    };
    chart.show(ui, |pui| {
        if let Some(line) = chart::finite_line(pts) {
            pui.line(line.color(color).width(1.4));
        }
    }).response
}
