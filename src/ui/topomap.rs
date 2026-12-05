//! Scalp topomap renderer: draws the flattened-head disc, the interpolated heat
//! field, contour lines, and the electrode markers for a set of positioned channel
//! values.  Data-agnostic — the caller resolves 10-20 positions (`crate::topo`)
//! and picks the scalar; interpolation, contouring, colour mapping, selection
//! read-out, and hit-testing happen here.  Pure egui drawing, no new dependencies.

use eframe::egui;
use super::theme;

/// One positioned electrode plus its sampled value.
pub struct Marker {
    /// Channel index (into the source cache), returned on click for selection.
    pub ch:    usize,
    /// Azimuthal-equidistant disc position (`+x` right, `+y` front), `|pos| ≤ 1`.
    pub pos:   [f32; 2],
    /// Sampled scalar driving the colour (µV; signed for instant, magnitude else).
    pub value: f32,
    pub label: String,
}

/// Interpolation grid resolution (cells per side of the bounding box).
const GRID: usize = 72;
/// Number of interior contour levels drawn over the field.
const CONTOURS: usize = 5;

/// Format a colorbar tick adaptively so small values (`< 2`) never collapse to `"0"`.
pub(crate) fn fmt_tick(v: f32, span: f32) -> String {
    if span < 2.0 {
        format!("{v:.2}")
    } else if span < 20.0 {
        format!("{v:.1}")
    } else {
        format!("{v:.0}")
    }
}

/// Draw the topomap.  `signed` selects the diverging (around 0) vs sequential
/// colour map; `free_min` (used for dB band power) scales sequentially from
/// `[min_val, max_val]` instead of `[0, max_val]`; `show_labels` toggles all
/// electrode labels (hovered/selected are always labelled); `hover_pos` drives
/// live electrode hover readout; `click_pos` hit-tests clicks.
#[allow(clippy::too_many_arguments)]
pub fn draw(
    ui:          &mut egui::Ui,
    markers:     &[Marker],
    n_unplaced:  usize,
    signed:      bool,
    free_min:    bool,
    show_labels: bool,
    selected:    Option<usize>,
    hover_pos:   Option<egui::Pos2>,
    click_pos:   Option<egui::Pos2>,
    unit:        &str,
) -> Option<usize> {
    let rect = ui.available_rect_before_wrap();
    let painter = ui.painter_at(rect);

    let avail = rect.shrink2(egui::vec2(14.0, 18.0));
    // Reserve clean horizontal space on the right for the colour bar + labels so
    // the right ear and temporal electrodes (T8 / T10) never collide with it.
    const BAR_RESERVE: f32 = 72.0;
    let disc_w = (avail.width() - BAR_RESERVE).max(40.0);
    // Support sub-equatorial 10-10 electrodes (Iz, T9, T10, P9, P10 with |pos| > 1.0)
    // via EEGLAB/MNE skirt geometry: draw the field out to `r_outer` while keeping
    // the head outline + nose + ears at `r_head` (`|pos| = 1.0`).
    let r_outer = markers.iter()
        .map(|m| (m.pos[0] * m.pos[0] + m.pos[1] * m.pos[1]).sqrt())
        .fold(1.0f32, f32::max)
        .clamp(1.0, 1.28);
    let r_head = (disc_w.min(avail.height()) * 0.5) * 0.84 / r_outer;
    let r_disp = r_head * r_outer;
    let center = egui::pos2(avail.left() + disc_w * 0.5, avail.center().y);
    let to_screen = |p: [f32; 2]| egui::pos2(center.x + p[0] * r_head, center.y - p[1] * r_head);

    if markers.is_empty() {
        painter.circle_stroke(center, r_head, egui::Stroke::new(1.5, theme::text_faint()));
        painter.text(center, egui::Align2::CENTER_CENTER,
            "No channels with standard 10-20 positions",
            egui::FontId::proportional(theme::text::BODY), theme::text_faint());
        return None;
    }

    // Colour scale domain: signed => [-vmax, +vmax]; free_min (dB) => [vmin, vmax]; else [0, vmax].
    let (dom_lo, dom_hi) = if signed {
        let vmax = markers.iter().fold(1e-6f32, |m, mk| m.max(mk.value.abs()));
        (-vmax, vmax)
    } else if free_min {
        let vmin = markers.iter().map(|m| m.value).fold(f32::INFINITY, f32::min);
        let vmax = markers.iter().map(|m| m.value).fold(f32::NEG_INFINITY, f32::max);
        if (vmax - vmin).abs() < 1e-4 { (vmin - 0.5, vmax + 0.5) } else { (vmin, vmax) }
    } else {
        let vmax = markers.iter().fold(1e-6f32, |m, mk| m.max(mk.value.max(0.0)));
        (0.0, vmax)
    };
    let span = (dom_hi - dom_lo).max(1e-6);
    let color = |v: f32| if signed {
        super::chart::diverging(v / dom_hi.max(1e-6))
    } else {
        super::chart::sequential(((v - dom_lo) / span).clamp(0.0, 1.0))
    };

    // ── Smooth Thin-Plate Spline heat field (polar disc mesh out to `r_outer`) + grid for contours.
    let points: Vec<([f32; 2], f32)> = markers.iter().map(|m| (m.pos, m.value)).collect();
    let grid = super::scalp::field_mesh_ext(&painter, center, r_head, r_outer, &points, GRID, color);

    // ── Contour lines at evenly-spaced levels across the shown value domain.
    let cstroke = egui::Stroke::new(0.8, egui::Color32::from_rgba_unmultiplied(20, 20, 25, 95));
    for k in 1..=CONTOURS {
        let level = dom_lo + span * k as f32 / (CONTOURS + 1) as f32;
        for (a, b) in contour_segments(&grid, level) {
            painter.line_segment([to_screen(a), to_screen(b)], cstroke);
        }
    }

    // ── Head outline: disc at equator (r_head), nose, ears; subtle skirt rim if r_outer > 1.02.
    if r_outer > 1.02 {
        painter.circle_stroke(center, r_disp, egui::Stroke::new(0.9, theme::border_strong()));
    }
    super::scalp::head_outline(&painter, center, r_head, egui::Stroke::new(1.5, theme::text_primary()), true);

    // Live hover hit-test against nearest electrode.
    let hovered_ch = hover_pos.and_then(|hp| {
        markers.iter()
            .map(|m| (m.ch, to_screen(m.pos).distance(hp)))
            .filter(|&(_, d)| d <= 10.0)
            .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(ch, _)| ch)
    });

    // ── Electrode markers (selected / hovered highlighted) + optional labels.
    for m in markers {
        let p = to_screen(m.pos);
        let sel = selected == Some(m.ch);
        let hov = hovered_ch == Some(m.ch);
        let dot_r = if sel || hov { 3.5 } else { 2.3 };
        painter.circle_filled(p, dot_r, theme::text_primary());
        painter.circle_stroke(p, dot_r, egui::Stroke::new(1.0, theme::panel()));
        if sel {
            painter.circle_stroke(p, 6.5, egui::Stroke::new(1.5, theme::accent()));
        } else if hov {
            painter.circle_stroke(p, 6.0, egui::Stroke::new(1.2, theme::text_muted()));
        }
        if show_labels || sel || hov {
            let lbl_col = if sel || hov { theme::text_primary() } else { theme::text_muted() };
            painter.text(egui::pos2(p.x, p.y - 6.0), egui::Align2::CENTER_BOTTOM,
                &m.label, egui::FontId::proportional(theme::text::MICRO), lbl_col);
        }
    }

    // ── Live hover / selected-electrode read-out (top-left).
    let readout_ch = hovered_ch.or(selected);
    if let Some(m) = readout_ch.and_then(|s| markers.iter().find(|m| m.ch == s)) {
        let val_str = if signed {
            format!("{:+.2}", m.value)
        } else {
            fmt_tick(m.value, span.min(10.0))
        };
        painter.text(egui::pos2(avail.left(), avail.top()), egui::Align2::LEFT_TOP,
            format!("{}  {val_str} {unit}", m.label),
            egui::FontId::proportional(theme::text::BODY), theme::text_primary());
    }

    // ── Colour bar (right edge) with adaptive domain labels.
    let bar = egui::Rect::from_min_max(
        egui::pos2(avail.right() - 12.0, center.y - r_disp),
        egui::pos2(avail.right() - 2.0,  center.y + r_disp));
    let steps = 40;
    let h = bar.height();
    for i in 0..steps {
        let (f0, f1) = (i as f32 / steps as f32, (i + 1) as f32 / steps as f32);
        let seg = egui::Rect::from_min_max(
            egui::pos2(bar.left(), bar.bottom() - f1 * h),
            egui::pos2(bar.right(), bar.bottom() - f0 * h));
        let mid = (f0 + f1) * 0.5;
        let col = if signed { super::chart::diverging(2.0 * mid - 1.0) } else { super::chart::sequential(mid) };
        painter.rect_filled(seg, 0.0, col);
    }
    painter.rect_stroke(bar, 0.0, egui::Stroke::new(1.0, theme::text_faint()));
    let num = theme::num_font(theme::text::MICRO);
    painter.text(egui::pos2(bar.left() - 5.0, bar.top()), egui::Align2::RIGHT_TOP,
        fmt_tick(dom_hi, span), num.clone(), theme::text_muted());
    painter.text(egui::pos2(bar.left() - 5.0, bar.bottom()), egui::Align2::RIGHT_BOTTOM,
        format!("{} {unit}", fmt_tick(dom_lo, span)), num, theme::text_muted());

    if n_unplaced > 0 {
        painter.text(egui::pos2(avail.left(), avail.bottom()), egui::Align2::LEFT_BOTTOM,
            format!("{n_unplaced} channel(s) without a standard position"),
            egui::FontId::proportional(theme::text::SMALL), theme::text_faint());
    }

    // ── Hit-test a click against the nearest electrode.
    click_pos.and_then(|cp| {
        markers.iter()
            .map(|m| (m.ch, to_screen(m.pos).distance(cp)))
            .filter(|&(_, d)| d <= 10.0)
            .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(ch, _)| ch)
    })
}

/// The `[-radius, radius]²` disc coordinate of grid cell centre `(row, col)` (`+y` up).
fn cell_xy(n: usize, radius: f32, row: usize, col: usize) -> [f32; 2] {
    let (x, y) = crate::topo::Grid::cell_xy_r(n, radius, row, col);
    [x, y]
}

/// Marching-squares line segments of the iso-`level` contour over `grid`, in
/// disc coordinates.  Cells touching a `NaN` (outside the disc) are skipped,
/// so the contours stay inside the head/skirt.
pub(crate) fn contour_segments(grid: &crate::topo::Grid, level: f32) -> Vec<([f32; 2], [f32; 2])> {
    let n = grid.n;
    let rad = grid.radius;
    let mut out = Vec::new();
    let at = |r: usize, c: usize| grid.values[r * n + c];
    for r in 0..n.saturating_sub(1) {
        for c in 0..n.saturating_sub(1) {
            // Corners A,B,C,D of the cell, clockwise from top-left.
            let (va, vb, vc, vd) = (at(r, c), at(r, c + 1), at(r + 1, c + 1), at(r + 1, c));
            if !(va.is_finite() && vb.is_finite() && vc.is_finite() && vd.is_finite()) {
                continue;
            }
            let (pa, pb, pc, pd) = (
                cell_xy(n, rad, r, c),
                cell_xy(n, rad, r, c + 1),
                cell_xy(n, rad, r + 1, c + 1),
                cell_xy(n, rad, r + 1, c),
            );
            // Crossings on the four edges, in order.
            let mut pts = Vec::with_capacity(4);
            for (p, vp, q, vq) in [(pa, va, pb, vb), (pb, vb, pc, vc), (pc, vc, pd, vd), (pd, vd, pa, va)] {
                if (vp - level) * (vq - level) < 0.0 {
                    let t = (level - vp) / (vq - vp);
                    pts.push([p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t]);
                }
            }
            match pts.len() {
                2 => out.push((pts[0], pts[1])),
                4 => { out.push((pts[0], pts[1])); out.push((pts[2], pts[3])); }
                _ => {}
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contour_encircles_a_central_peak() {
        // A radial peak at the centre: a mid-level contour should produce a closed
        // loop of several segments around it.
        let n = 32;
        let mut values = vec![f32::NAN; n * n];
        for r in 0..n {
            for c in 0..n {
                let p = cell_xy_n(n, r, c);
                if p[0] * p[0] + p[1] * p[1] <= 1.0 {
                    values[r * n + c] = 1.0 - (p[0] * p[0] + p[1] * p[1]).sqrt();
                }
            }
        }
        let grid = crate::topo::Grid { n, radius: 1.0, values };
        let segs = contour_segments(&grid, 0.5);
        assert!(segs.len() > 6, "expected a ring of segments, got {}", segs.len());
    }

    // GRID-independent cell centre, for the test's own grid size.
    fn cell_xy_n(n: usize, row: usize, col: usize) -> [f32; 2] {
        let step = 2.0 / n as f32;
        [-1.0 + (col as f32 + 0.5) * step, 1.0 - (row as f32 + 0.5) * step]
    }
}
