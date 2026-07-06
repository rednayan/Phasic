//! PSD spectrum renderer, built on `egui_plot` for a fully interactive X/Y line
//! chart: scroll to zoom, drag to pan, box-zoom, double-click to reset, a
//! clickable legend (toggle channels), and hover read-out.  A spectrum is a
//! textbook line chart, so — unlike the bespoke signal plot / topomap — it's worth
//! leaning on the ecosystem's plotting crate rather than hand-drawing axes.
//!
//! The caller computes each channel's [`Psd`] and picks colours; this module maps
//! them to plot series, applies the log/linear power transform, and shades the
//! EEG bands.

use eframe::egui::{self, Color32};
use egui_plot::{Corner, Legend, Line, Plot, PlotPoint, Polygon, Text};
use crate::dsp::Psd;
use super::plotnav::{self, Nav};

/// One channel's spectrum plus how to draw and identify it.
pub struct Curve<'a> {
    /// Channel index (into the source cache).  Unused by the plot itself (the
    /// legend identifies series by name) but kept so callers can key off it.
    pub ch:    usize,
    pub label: &'a str,
    pub color: Color32,
    pub psd:   &'a Psd,
}

/// A shaded frequency band (δ/θ/α/…): `[lo, hi]` Hz and a tint.
pub struct BandSpan {
    pub label: &'static str,
    pub lo:    f64,
    pub hi:    f64,
    pub color: Color32,
}

/// Distinct, theme-friendly line colours cycled by channel order.
const PALETTE: [Color32; 10] = [
    Color32::from_rgb(0x0D, 0x94, 0x88), // teal (accent)
    Color32::from_rgb(0xE0, 0x6C, 0x1F), // orange
    Color32::from_rgb(0x3B, 0x6F, 0xD6), // blue
    Color32::from_rgb(0xC6, 0x3B, 0x6E), // magenta
    Color32::from_rgb(0x6A, 0xA8, 0x2E), // green
    Color32::from_rgb(0x9A, 0x5B, 0xD6), // purple
    Color32::from_rgb(0xC9, 0xA2, 0x27), // gold
    Color32::from_rgb(0x2E, 0xA8, 0x9A), // cyan-teal
    Color32::from_rgb(0xD1, 0x4A, 0x3E), // red
    Color32::from_rgb(0x7A, 0x82, 0x8C), // grey
];

/// The line colour for the `i`-th drawn channel.
pub fn curve_color(i: usize) -> Color32 {
    PALETTE[i % PALETTE.len()]
}

/// Dynamic range (dB below the peak) shown in log mode — keeps the noise floor
/// from stretching the axis on the initial (auto) view.
const DYN_DB: f64 = 70.0;

/// Draw the spectra into an interactive plot.  `log_y` selects dB vs linear
/// power; `fmax` sets the initial upper frequency (the user can zoom past it);
/// `nav`, when set, applies a one-shot button navigation to the view this frame.
/// Mouse interaction (zoom / pan / legend / hover) is handled by `egui_plot`;
/// returns the plot's `Response` so the caller can focus the pane on interaction.
pub fn draw(
    ui:     &mut egui::Ui,
    curves: &[Curve],
    bands:  &[BandSpan],
    log_y:  bool,
    fmax:   f64,
    nav:    Option<Nav>,
) -> egui::Response {
    let fmax = fmax.max(1.0);

    // Peak power (µV²/Hz) over the shown range → sets the display y domain and,
    // in log mode, the noise floor.
    let mut peak = 0.0f64;
    for c in curves {
        for (k, &f) in c.psd.freqs.iter().enumerate() {
            if f <= fmax {
                let v = c.psd.psd[k];
                if v.is_finite() && v > peak { peak = v; }
            }
        }
    }

    // Display transform + y domain (band rectangles span this).
    let floor_lin = peak * 10f64.powf(-DYN_DB / 10.0);
    let to_disp = move |p: f64| if log_y { 10.0 * p.max(floor_lin).max(1e-30).log10() } else { p };
    let (y_lo, y_hi) = if log_y {
        let hi = if peak > 0.0 { 10.0 * peak.log10() } else { 0.0 };
        (hi - DYN_DB, hi + 2.0)
    } else {
        (0.0, (peak * 1.05).max(1e-9))
    };

    let y_label = if log_y { "Power (dB µV²/Hz)" } else { "Power (µV²/Hz)" };
    let legend = Legend::default().position(Corner::RightTop).background_alpha(0.5);

    // Snapshot band spans (owned) so the closure doesn't borrow `bands`.
    let band_rects: Vec<(f64, f64, &'static str, Color32)> = bands.iter()
        .filter_map(|b| {
            let (lo, hi) = (b.lo.max(0.0), b.hi.min(fmax));
            (hi > lo).then_some((lo, hi, b.label, b.color))
        })
        .collect();

    let plot_response = Plot::new(ui.id().with("psd_plot"))
        .legend(legend)
        .x_axis_label("Frequency (Hz)")
        .y_axis_label(y_label)
        .include_x(0.0)
        .include_x(fmax)
        .include_y(y_lo)
        .include_y(y_hi)
        .allow_zoom(true)
        .allow_drag(true)
        .allow_scroll(true)
        .label_formatter(move |name, p| {
            // `p.y` is already in display units (dB or µV²/Hz).
            let unit = if log_y { "dB" } else { "µV²/Hz" };
            if name.is_empty() {
                format!("{:.1} Hz\n{:.2} {unit}", p.x, p.y)
            } else {
                format!("{name}\n{:.1} Hz\n{:.2} {unit}", p.x, p.y)
            }
        })
        .show(ui, |pui| {
            // ── One-shot button navigation (mouse gestures handled natively) ──
            if let Some(nav) = nav {
                plotnav::apply(pui, nav);
            }

            // ── Band shading (under the curves) ───────────────────────────────
            for (lo, hi, label, color) in &band_rects {
                let poly = Polygon::new(vec![
                    [*lo, y_lo], [*hi, y_lo], [*hi, y_hi], [*lo, y_hi],
                ])
                .fill_color(*color)
                .stroke(egui::Stroke::NONE);
                pui.polygon(poly);
                pui.text(Text::new(
                    PlotPoint::new((lo + hi) * 0.5, y_hi),
                    egui::RichText::new(*label).color(super::theme::TEXT_FAINT).small(),
                ));
            }

            // ── One line per channel ──────────────────────────────────────────
            for c in curves {
                let pts: Vec<[f64; 2]> = c.psd.freqs.iter().zip(c.psd.psd.iter())
                    .filter(|(f, v)| **f <= fmax && v.is_finite())
                    .map(|(f, v)| [*f, to_disp(*v)])
                    .collect();
                if pts.len() >= 2 {
                    pui.line(Line::new(pts).color(c.color).width(1.2).name(c.label));
                }
            }
        });

    plot_response.response
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn palette_cycles() {
        assert_eq!(curve_color(0), curve_color(10));
        assert_ne!(curve_color(0), curve_color(1));
    }
}
