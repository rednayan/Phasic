//! Spectrogram (time × frequency heat-map) renderer, built on `egui_plot`.
//!
//! The power grid is turned into an RGBA image ([`build_image`]) coloured with the
//! shared sequential map, uploaded as a texture by the caller, then drawn as a
//! `PlotImage` so it inherits the plot's zoom / pan / fit.  A compact colour bar is
//! overlaid in the corner.  Data-agnostic: takes raw grid slices, not app types.

use eframe::egui::{self, Color32};
use egui_plot::{PlotImage, PlotPoint};
use super::chart::{self, Chart};
use super::plotnav::Nav;

/// Dynamic range (dB below the peak) mapped to the colour scale in log mode.
const DYN_DB: f64 = 60.0;

/// Build an RGBA image from a row-major `n_time × n_freq` power grid, clipped to
/// `fmax` and coloured by power using robust 2nd–98th percentile scaling (Prerau
/// et al. 2017) so transient artifacts never crush cortical oscillations.
/// Returns `(image, vmin, vmax, f_lo, f_hi)` where `(f_lo, f_hi)` are the exact
/// half-bin-padded frequency bounds (Hz) covered by the shown bins.
/// Image row 0 is the highest shown frequency (so the map reads high-freq-up).
pub fn build_image(
    power:  &[f32],
    n_time: usize,
    n_freq: usize,
    freqs:  &[f64],
    fmax:   f64,
    log:    bool,
) -> (egui::ColorImage, f32, f32, f64, f64) {
    // Rows to show: frequency bins up to fmax.
    let n_shown = freqs.iter().take_while(|&&f| f <= fmax).count().min(n_freq);
    if n_time == 0 || n_shown == 0 {
        return (egui::ColorImage::new([1, 1], Color32::TRANSPARENT), 0.0, 1.0, 0.0, fmax.max(1.0));
    }

    let f0 = freqs[0];
    let f1 = freqs[n_shown - 1];
    let df = if n_shown >= 2 { (freqs[1] - freqs[0]).abs().max(1e-6) } else { 1.0 };
    let f_lo = (f0 - 0.5 * df).max(0.0);
    let f_hi = (f1 + 0.5 * df).max(f_lo + 0.5);

    // Robust 2nd–98th percentile contrast (falls back cleanly on tiny/uniform grids).
    let mut vals: Vec<f32> = Vec::with_capacity(n_time * n_shown);
    let mut peak = 0.0f32;
    for t in 0..n_time {
        for f in 0..n_shown {
            let v = power[t * n_freq + f];
            if v.is_finite() {
                if v > peak { peak = v; }
                if log {
                    if v > 0.0 {
                        vals.push(10.0 * v.max(1e-30).log10());
                    }
                } else {
                    vals.push(v.max(0.0));
                }
            }
        }
    }

    let (vmin, vmax) = if log {
        if vals.len() >= 16 {
            let n = vals.len();
            let i98 = ((n as f64 * 0.98) as usize).min(n - 1);
            let (_, &mut p98, _) = vals.select_nth_unstable_by(i98, |a, b| a.total_cmp(b));
            let i02 = ((n as f64 * 0.02) as usize).min(i98);
            let (_, &mut p02, _) = vals[..=i98].select_nth_unstable_by(i02, |a, b| a.total_cmp(b));
            let hi = p98;
            let lo = p02.max(hi - DYN_DB as f32).min(hi - 10.0);
            (lo, hi)
        } else {
            let hi = if peak > 0.0 { 10.0 * peak.log10() } else { 0.0 };
            (hi - DYN_DB as f32, hi)
        }
    } else if vals.len() >= 16 {
        let n = vals.len();
        let i98 = ((n as f64 * 0.98) as usize).min(n - 1);
        let (_, &mut p98, _) = vals.select_nth_unstable_by(i98, |a, b| a.total_cmp(b));
        (0.0, if p98 > 0.0 { p98 } else { peak.max(1e-9) })
    } else {
        (0.0, peak.max(1e-9))
    };

    let floor = if log { 10f32.powf(vmin / 10.0) } else { 0.0 };
    let disp = |p: f32| if log { 10.0 * p.max(floor).max(1e-30).log10() } else { p };
    let span = (vmax - vmin).max(1e-9);

    let (w, h) = (n_time, n_shown);
    let mut pixels = vec![Color32::TRANSPARENT; w * h];
    for row in 0..h {
        // Row 0 = top = highest shown frequency bin.
        let bin = n_shown - 1 - row;
        for col in 0..w {
            let v = power[col * n_freq + bin];
            let t = ((disp(v) - vmin) / span).clamp(0.0, 1.0);
            pixels[row * w + col] = chart::sequential(t);
        }
    }
    (egui::ColorImage { size: [w, h], pixels }, vmin, vmax, f_lo, f_hi)
}

/// Draw the spectrogram texture in an interactive plot (time X, frequency Y)
/// aligned to exact shown frequency bounds `[f_lo, f_hi]`, applying any one-shot
/// `nav`, with a live power hover tooltip and right-corner colour bar.
#[allow(clippy::too_many_arguments)]
pub fn draw(
    ui:          &mut egui::Ui,
    texture:     &egui::TextureHandle,
    power:       &[f32],
    n_time:      usize,
    n_freq:      usize,
    freqs:       &[f64],
    duration:    f64,
    f_lo:        f64,
    f_hi:        f64,
    vmin:        f32,
    vmax:        f32,
    log:         bool,
    nav:         Option<Nav>,
    csd:         bool,
    is_superlet: bool,
) -> egui::Response {
    let dur = duration.max(1e-6);
    let f_span = (f_hi - f_lo).max(0.5);
    let unit = if log {
        "dB"
    } else if is_superlet {
        if csd { "(µV/m²)²" } else { "µV²" }
    } else if csd {
        "(µV/m²)²/Hz"
    } else {
        "µV²/Hz"
    };

    let resp = Chart::new("spectrogram_plot")
        .x_label("Time (s)")
        .y_label("Frequency (Hz)")
        .include_x(0.0, dur)
        .include_y(f_lo.min(0.0), f_hi)
        .nav(nav)
        .tooltip(move |_, p| {
            if n_time > 0 && n_freq > 0 && p.x >= 0.0 && p.x <= dur && p.y >= f_lo && p.y <= f_hi {
                let col = ((p.x / dur) * n_time as f64).floor().clamp(0.0, (n_time - 1) as f64) as usize;
                let fi = freqs.partition_point(|&f| f < p.y).min(n_freq - 1);
                let fi = if fi > 0 && (freqs[fi] - p.y).abs() > (p.y - freqs[fi - 1]).abs() {
                    fi - 1
                } else {
                    fi
                };
                let raw = power.get(col * n_freq + fi).copied().unwrap_or(0.0);
                if raw.is_finite() {
                    if log {
                        let db = 10.0 * raw.max(1e-30).log10();
                        return format!("{:.1} s · {:.1} Hz\n{:.1} dB", p.x, p.y, db);
                    } else {
                        return format!("{:.1} s · {:.1} Hz\n{:.2} {unit}", p.x, p.y, raw);
                    }
                }
            }
            format!("{:.1} s\n{:.1} Hz", p.x, p.y)
        })
        .show(ui, |pui| {
            // Image spans exact [0, dur] × [f_lo, f_hi] — never stretched past Nyquist!
            let img = PlotImage::new(
                texture.id(),
                PlotPoint::new(dur * 0.5, 0.5 * (f_lo + f_hi)),
                egui::vec2(dur as f32, f_span as f32),
            );
            pui.image(img);
        });

    draw_colorbar(ui, resp.response.rect, vmin, vmax, unit);
    resp.response
}

/// A compact vertical colour bar in the plot's top-right corner.
fn draw_colorbar(ui: &egui::Ui, plot_rect: egui::Rect, vmin: f32, vmax: f32, unit: &str) {
    use super::theme;
    if plot_rect.height() < 76.0 || plot_rect.width() < 90.0 {
        return;
    }
    let painter = ui.painter_at(plot_rect);
    let h = (plot_rect.height() * 0.42).min(156.0);
    let w = 12.0;
    let top = plot_rect.top() + 26.0;
    let left = plot_rect.right() - w - 42.0;
    let bar = egui::Rect::from_min_size(egui::pos2(left, top), egui::vec2(w, h));

    // Soft backdrop card so the colorbar and its labels stay legible over the
    // spectrogram heatmap and `"dB"` never clips or collides with the max tick.
    let card = egui::Rect::from_min_max(
        egui::pos2(bar.left() - 6.0, top - 18.0),
        egui::pos2(plot_rect.right() - 8.0, bar.bottom() + 8.0),
    );
    painter.rect_filled(card, theme::RADIUS_SM, theme::panel().gamma_multiply(0.88));
    painter.rect_stroke(card, theme::RADIUS_SM, egui::Stroke::new(1.0, theme::border()));

    let steps = 48;
    for i in 0..steps {
        let (f0, f1) = (i as f32 / steps as f32, (i + 1) as f32 / steps as f32);
        let seg = egui::Rect::from_min_max(
            egui::pos2(bar.left(), bar.bottom() - f1 * h),
            egui::pos2(bar.right(), bar.bottom() - f0 * h));
        // t=0 at the bottom (vmin) → 1 at the top (vmax).
        painter.rect_filled(seg, 0.0, chart::sequential((f0 + f1) * 0.5));
    }
    painter.rect_stroke(bar, 0.0, egui::Stroke::new(1.0, theme::text_faint()));

    let num  = theme::num_font(theme::text::MICRO);
    let font = egui::FontId::proportional(theme::text::MICRO);
    painter.text(egui::pos2(bar.left(), bar.top() - 4.0), egui::Align2::LEFT_BOTTOM,
        unit, font, theme::text_muted());
    painter.text(egui::pos2(bar.right() + 4.0, bar.top()), egui::Align2::LEFT_TOP,
        format!("{vmax:.0}"), num.clone(), theme::text_primary());
    painter.text(egui::pos2(bar.right() + 4.0, bar.bottom()), egui::Align2::LEFT_BOTTOM,
        format!("{vmin:.0}"), num, theme::text_primary());
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A grid of `n_time` columns × `n_freq` bins with 1 Hz spacing.
    fn grid(n_time: usize, n_freq: usize, fill: impl Fn(usize, usize) -> f32)
        -> (Vec<f32>, Vec<f64>) {
        let mut power = vec![0.0f32; n_time * n_freq];
        for t in 0..n_time {
            for f in 0..n_freq {
                power[t * n_freq + f] = fill(t, f);
            }
        }
        let freqs = (0..n_freq).map(|f| f as f64).collect();
        (power, freqs)
    }

    #[test]
    fn image_size_clips_to_fmax() {
        let (power, freqs) = grid(3, 11, |_, _| 1.0); // freqs 0..10 Hz
        let (img, _, _, f_lo, f_hi) = build_image(&power, 3, 11, &freqs, 5.0, false);
        // fmax=5 ⇒ 6 shown bins (0..=5); width = n_time.
        assert_eq!(img.size, [3, 6]);
        assert!((f_lo - 0.0).abs() < 1e-6 && (f_hi - 5.5).abs() < 1e-6);
    }

    #[test]
    fn high_frequency_maps_to_the_top_row() {
        // All power in the highest bin (10 Hz); the top image row must be the
        // "hot" end of the colour map and the bottom row the "cold" end.
        let n_freq = 11;
        let (power, freqs) = grid(2, n_freq, |_, f| if f == n_freq - 1 { 100.0 } else { 0.0 });
        let (img, _, _, _, _) = build_image(&power, 2, n_freq, &freqs, 10.0, false);
        let w = img.size[0];
        let top = img.pixels[0];                       // row 0, col 0
        let bottom = img.pixels[(img.size[1] - 1) * w]; // last row, col 0
        assert!(top.r() > top.b(), "top row should be hot (reddish): {top:?}");
        assert!(bottom.b() > bottom.r(), "bottom row should be cold (bluish): {bottom:?}");
    }

    #[test]
    fn degenerate_grid_is_1x1() {
        let (img, _, _, _, _) = build_image(&[], 0, 0, &[], 45.0, true);
        assert_eq!(img.size, [1, 1]);
    }
}
