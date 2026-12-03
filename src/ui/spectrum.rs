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

/// Outcome of drawing the spectrum: the plot's response (for pane focus +
/// floating nav placement) plus any channel click from either the plot curves
/// or the scrollable side legend (`Some(Some(idx))` selects/toggles a channel,
/// `Some(None)` clears back to All).
pub struct DrawResult {
    pub response: egui::Response,
    pub clicked:  Option<Option<usize>>,
}

/// Draw the spectra into an interactive plot with an optional scrollable right-hand
/// channel legend.  `selected` isolates a single curve (`None` = all channels);
/// clicking a curve or a legend row reports the clicked channel in `DrawResult::clicked`.
#[allow(clippy::too_many_arguments)]
pub fn draw(
    ui:          &mut egui::Ui,
    curves:      &[Curve],
    bands:       &[BandSpan],
    method:      crate::dsp::SpectrumMethod,
    log_y:       bool,
    fmax:        f64,
    nav:         Option<Nav>,
    csd:         bool,
    selected:    Option<usize>,
    show_legend: bool,
    specparam:   Option<&SpecParamResult>,
) -> DrawResult {
    let fmax = fmax.max(1.0);
    let line_base = ui.id().with("psd_line");
    let sp_ap_id  = ui.id().with("psd_sp_ap");
    let sp_mod_id = ui.id().with("psd_sp_mod");
    let sp_pk_id  = ui.id().with("psd_sp_pk");

    // ── Optional scrollable right-hand channel legend (never overlaps data) ──
    let mut legend_clicked: Option<Option<usize>> = None;
    if show_legend && !curves.is_empty() {
        egui::SidePanel::right(ui.id().with("psd_legend_panel"))
            .exact_width(114.0)
            .resizable(false)
            .frame(
                egui::Frame::none()
                    .fill(super::theme::panel())
                    .inner_margin(egui::Margin::symmetric(6.0, 4.0))
                    .stroke(egui::Stroke::new(1.0, super::theme::border())),
            )
            .show_inside(ui, |ui| {
                ui.horizontal(|ui| {
                    let all_active = selected.is_none();
                    if ui
                        .selectable_label(all_active, egui::RichText::new("All").small())
                        .on_hover_text("Show all channels")
                        .clicked()
                    {
                        legend_clicked = Some(None);
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            egui::RichText::new(format!("{} ch", curves.len()))
                                .small()
                                .color(super::theme::text_faint()),
                        );
                    });
                });
                ui.separator();
                egui::ScrollArea::vertical()
                    .id_salt(ui.id().with("psd_legend_scroll"))
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        ui.spacing_mut().item_spacing.y = 1.0;
                        let font = egui::FontId::proportional(super::theme::text::SMALL);
                        for (idx, c) in curves.iter().enumerate() {
                            let is_sel = selected == Some(idx);
                            let (rect, resp) = ui.allocate_exact_size(
                                egui::vec2(ui.available_width(), 19.0),
                                egui::Sense::click(),
                            );
                            let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
                            if is_sel {
                                ui.painter().rect_filled(rect, super::theme::RADIUS_SM, super::theme::accent_weak());
                            } else if resp.hovered() {
                                ui.painter().rect_filled(rect, super::theme::RADIUS_SM, super::theme::bg());
                            }
                            let cy = rect.center().y;
                            // Crisp colored line swatch matching the curve color.
                            ui.painter().line_segment(
                                [egui::pos2(rect.left() + 4.0, cy), egui::pos2(rect.left() + 14.0, cy)],
                                egui::Stroke::new(if is_sel { 2.5 } else { 1.8 }, c.color),
                            );
                            let col = if is_sel {
                                super::theme::text_primary()
                            } else if selected.is_some() {
                                super::theme::text_faint()
                            } else {
                                super::theme::text_muted()
                            };
                            let clip = egui::Rect::from_min_max(
                                egui::pos2(rect.left() + 18.0, rect.top()),
                                egui::pos2(rect.right() - 2.0, rect.bottom()),
                            );
                            ui.painter().with_clip_rect(clip).text(
                                egui::pos2(rect.left() + 18.0, cy),
                                egui::Align2::LEFT_CENTER,
                                c.label,
                                font.clone(),
                                col,
                            );
                            if resp.clicked() {
                                legend_clicked = Some(Some(idx));
                            }
                        }
                    });
            });
    }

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

    // Peak value over the shown curves & frequency range → sets the display y domain
    // and, in log mode, the noise floor.
    let mut peak = 0.0f64;
    for (idx, c) in curves.iter().enumerate() {
        if selected.is_some_and(|s| s != idx) { continue; }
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

            // ── One line per channel (all overlaid, or isolated single channel) ─
            for (idx, c) in curves.iter().enumerate() {
                if selected.is_some_and(|s| s != idx) {
                    continue;
                }
                let pts = c.psd.freqs.iter().zip(c.psd.psd.iter())
                    .filter(|(f, v)| **f <= fmax && v.is_finite())
                    .map(|(f, v)| [*f, to_disp(*v)]);
                if let Some(line) = chart::finite_line(pts) {
                    let width = if selected == Some(idx) { 1.8 } else { 1.2 };
                    pui.line(line.color(c.color).width(width).name(c.label).id(line_base.with(idx)));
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
                            .name("1/f aperiodic")
                            .id(sp_ap_id),
                    );
                }

                let mod_pts = sp.freqs.iter().zip(&sp.modeled_log10)
                    .filter(|(f, _)| **f <= fmax)
                    .map(|(&f, &y)| [f, to_disp(10f64.powf(y))]);
                if let Some(line) = chart::finite_line(mod_pts) {
                    pui.line(
                        line.color(super::theme::text_primary())
                            .width(1.6)
                            .name("1/f + peaks")
                            .id(sp_mod_id),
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
                            .name("Oscillatory peaks")
                            .id(sp_pk_id),
                    );
                }
            }
        });

    let response = plot_response.response;
    let plot_clicked = if response.clicked() {
        match plot_response.hovered_plot_item {
            None => Some(None),
            Some(id) if id == sp_ap_id || id == sp_mod_id || id == sp_pk_id => None,
            Some(id) => (0..curves.len())
                .find(|&idx| line_base.with(idx) == id)
                .map(Some),
        }
    } else {
        None
    };

    DrawResult {
        response,
        clicked: legend_clicked.or(plot_clicked),
    }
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
