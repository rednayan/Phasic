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
use egui_plot::{LineStyle, PlotPoint, Points, Polygon, Text};
use crate::dsp::{Psd, SpecParamResult};
use super::chart::{self, Chart};
use super::plotnav::Nav;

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
#[allow(clippy::too_many_arguments)]
pub fn draw(
    ui:        &mut egui::Ui,
    curves:    &[Curve],
    bands:     &[BandSpan],
    method:    crate::dsp::SpectrumMethod,
    log_y:     bool,
    fmax:      f64,
    nav:       Option<Nav>,
    csd:       bool,
    specparam: Option<&SpecParamResult>,
) -> egui::Response {
    let fmax = fmax.max(1.0);

    // Welch curves are power density (µV²/Hz, 10·log₁₀ for dB); raw curves are
    // magnitude (µV, 20·log₁₀ — a field quantity).  When CSD is active the field
    // unit is µV/m² instead of µV.
    let (db, kind, unit) = match (method, csd) {
        (crate::dsp::SpectrumMethod::Welch | crate::dsp::SpectrumMethod::Multitaper, false) =>
            (10.0, "Power",     "µV²/Hz"),
        (crate::dsp::SpectrumMethod::Raw, false) =>
            (20.0, "Magnitude", "µV"),
        (crate::dsp::SpectrumMethod::Welch | crate::dsp::SpectrumMethod::Multitaper, true) =>
            (10.0, "Power",     "(µV/m²)²/Hz"),
        (crate::dsp::SpectrumMethod::Raw, true) =>
            (20.0, "Magnitude", "µV/m²"),
    };

    // Peak value over the shown range → sets the display y domain and, in log mode,
    // the noise floor.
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
    let floor_lin = peak * 10f64.powf(-DYN_DB / db);
    let to_disp = move |p: f64| if log_y { db * p.max(floor_lin).max(1e-30).log10() } else { p };
    let (y_lo, y_hi) = if log_y {
        let hi = if peak > 0.0 { db * peak.log10() } else { 0.0 };
        (hi - DYN_DB, hi + 2.0)
    } else {
        (0.0, (peak * 1.05).max(1e-9))
    };

    let y_label = if log_y { format!("{kind} (dB {unit})") } else { format!("{kind} ({unit})") };

    // Snapshot band spans (owned) so the closure doesn't borrow `bands`.
    let band_rects: Vec<(f64, f64, &'static str, Color32)> = bands.iter()
        .filter_map(|b| {
            let (lo, hi) = (b.lo.max(0.0), b.hi.min(fmax));
            (hi > lo).then_some((lo, hi, b.label, b.color))
        })
        .collect();

    let plot_response = Chart::new("psd_plot")
        .legend()
        .x_label("Frequency (Hz)")
        .y_label(&y_label)
        .include_x(0.0, fmax)
        .include_y(y_lo, y_hi)
        .nav(nav)
        .tooltip(move |name, p| {
            // `p.y` is already in display units (dB, or the linear unit).
            let unit = if log_y { "dB" } else { unit };
            if name.is_empty() {
                format!("{:.1} Hz\n{:.2} {unit}", p.x, p.y)
            } else {
                format!("{name}\n{:.1} Hz\n{:.2} {unit}", p.x, p.y)
            }
        })
        .show(ui, |pui| {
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
                    egui::RichText::new(*label).color(super::theme::text_faint()).small(),
                ));
            }

            // ── One line per channel ──────────────────────────────────────────
            for c in curves {
                let pts = c.psd.freqs.iter().zip(c.psd.psd.iter())
                    .filter(|(f, v)| **f <= fmax && v.is_finite())
                    .map(|(f, v)| [*f, to_disp(*v)]);
                if let Some(line) = chart::finite_line(pts) {
                    pui.line(line.color(c.color).width(1.2).name(c.label));
                }
            }

            // ── FOOOF / specparam 1/f aperiodic + full model + peak markers ──
            if let Some(sp) = specparam {
                let ap_pts = sp.freqs.iter().zip(&sp.aperiodic_fit_log10)
                    .filter(|(f, _)| **f <= fmax)
                    .map(|(&f, &y)| [f, to_disp(10f64.powf(y))]);
                if let Some(line) = chart::finite_line(ap_pts) {
                    pui.line(
                        line.color(super::theme::warn())
                            .width(2.0)
                            .style(LineStyle::dashed_loose())
                            .name("1/f aperiodic"),
                    );
                }

                let mod_pts = sp.freqs.iter().zip(&sp.modeled_log10)
                    .filter(|(f, _)| **f <= fmax)
                    .map(|(&f, &y)| [f, to_disp(10f64.powf(y))]);
                if let Some(line) = chart::finite_line(mod_pts) {
                    pui.line(
                        line.color(super::theme::text_primary())
                            .width(1.6)
                            .name("1/f + peaks"),
                    );
                }

                // Mark each detected oscillatory peak at its apex with its CF label.
                let mut apexes = Vec::with_capacity(sp.peaks.len());
                for pk in &sp.peaks {
                    if pk.cf_hz > fmax { continue; }
                    let y_log10 = sp.aperiodic.eval_log10(pk.cf_hz) + pk.pw_log10;
                    let y_disp = to_disp(10f64.powf(y_log10));
                    apexes.push([pk.cf_hz, y_disp]);
                    pui.text(Text::new(
                        PlotPoint::new(pk.cf_hz, y_disp),
                        egui::RichText::new(format!("{:.1} Hz", pk.cf_hz))
                            .color(super::theme::warn())
                            .small()
                            .strong(),
                    ).anchor(egui::Align2::CENTER_BOTTOM));
                }
                if !apexes.is_empty() {
                    pui.points(
                        Points::new(apexes)
                            .radius(4.0)
                            .color(super::theme::warn())
                            .name("Oscillatory peaks"),
                    );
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
