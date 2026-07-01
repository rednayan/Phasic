//! Scalp topomap renderer: draws the flattened-head disc, the interpolated heat
//! field, contour lines, and the electrode markers for a set of positioned channel
//! values.  Data-agnostic — the caller resolves 10-20 positions (`crate::topo`)
//! and picks the scalar; interpolation, contouring, colour mapping, selection
//! read-out, and hit-testing happen here.  Pure egui drawing, no new dependencies.

use eframe::egui::{self, epaint};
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

/// Draw the topomap.  `signed` selects the diverging (around 0) vs sequential
/// (from 0) colour map; `selected` highlights an electrode and shows a read-out;
/// `click_pos`, when set, hit-tests the electrodes.  Returns the clicked
/// electrode's channel index (or `None` for a click on empty space).
pub fn draw(
    ui:        &mut egui::Ui,
    markers:   &[Marker],
    n_unplaced: usize,
    signed:    bool,
    selected:  Option<usize>,
    click_pos: Option<egui::Pos2>,
) -> Option<usize> {
    let rect = ui.available_rect_before_wrap();
    let painter = ui.painter_at(rect);

    let avail = rect.shrink2(egui::vec2(12.0, 16.0));
    let r = (avail.width().min(avail.height()) * 0.5) * 0.9;
    let center = egui::pos2(avail.center().x - 14.0, avail.center().y);
    let to_screen = |p: [f32; 2]| egui::pos2(center.x + p[0] * r, center.y - p[1] * r);

    if markers.is_empty() {
        painter.circle_stroke(center, r, egui::Stroke::new(1.5, theme::TEXT_FAINT));
        painter.text(center, egui::Align2::CENTER_CENTER,
            "No channels with standard 10-20 positions",
            egui::FontId::proportional(theme::text::BODY), theme::TEXT_FAINT);
        return None;
    }

    // Colour scale: signed ⇒ symmetric ±vmax; magnitude ⇒ 0..vmax.
    let vmax = markers.iter().fold(1e-6f32, |m, mk| m.max(mk.value.abs()));
    let color = |v: f32| if signed { diverging(v / vmax) } else { sequential((v / vmax).clamp(0.0, 1.0)) };

    // ── Interpolated heat field, as one vertex-coloured mesh clipped to the disc.
    let points: Vec<([f32; 2], f32)> = markers.iter().map(|m| (m.pos, m.value)).collect();
    let grid = crate::topo::idw(&points, GRID, 2.0);
    let mut mesh = epaint::Mesh::default();
    let cell = (2.0 / GRID as f32) * r;
    let half = cell * 0.5 + 0.6; // slight overlap hides inter-cell seams
    for row in 0..GRID {
        for col in 0..GRID {
            let v = grid.values[row * GRID + col];
            if !v.is_finite() {
                continue;
            }
            let c = to_screen(cell_xy(row, col));
            let vc = color(v);
            let base = mesh.vertices.len() as u32;
            for corner in [
                egui::pos2(c.x - half, c.y - half), egui::pos2(c.x + half, c.y - half),
                egui::pos2(c.x + half, c.y + half), egui::pos2(c.x - half, c.y + half),
            ] {
                mesh.vertices.push(epaint::Vertex { pos: corner, uv: epaint::WHITE_UV, color: vc });
            }
            mesh.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    }
    painter.add(egui::Shape::mesh(mesh));

    // ── Contour lines at evenly-spaced levels across the shown value domain.
    let (dom_lo, dom_hi) = if signed { (-vmax, vmax) } else { (0.0, vmax) };
    let cstroke = egui::Stroke::new(0.8, egui::Color32::from_rgba_unmultiplied(20, 20, 25, 90));
    for k in 1..=CONTOURS {
        let level = dom_lo + (dom_hi - dom_lo) * k as f32 / (CONTOURS + 1) as f32;
        for (a, b) in contour_segments(&grid, level) {
            painter.line_segment([to_screen(a), to_screen(b)], cstroke);
        }
    }

    // ── Head outline: disc, nose, ears.
    let stroke = egui::Stroke::new(1.5, theme::TEXT);
    painter.circle_stroke(center, r, stroke);
    painter.add(egui::Shape::line(vec![
        egui::pos2(center.x - 0.12 * r, center.y - 0.97 * r),
        egui::pos2(center.x,            center.y - 1.13 * r),
        egui::pos2(center.x + 0.12 * r, center.y - 0.97 * r),
    ], stroke));
    for sx in [-1.0f32, 1.0] {
        painter.add(egui::Shape::line(vec![
            egui::pos2(center.x + sx * 0.98 * r, center.y - 0.16 * r),
            egui::pos2(center.x + sx * 1.09 * r, center.y),
            egui::pos2(center.x + sx * 0.98 * r, center.y + 0.16 * r),
        ], stroke));
    }

    // ── Electrode markers (selected one ringed) + labels.
    for m in markers {
        let p = to_screen(m.pos);
        let sel = selected == Some(m.ch);
        painter.circle_filled(p, if sel { 3.5 } else { 2.5 }, theme::TEXT);
        painter.circle_stroke(p, if sel { 3.5 } else { 2.5 }, egui::Stroke::new(1.0, theme::PANEL));
        if sel {
            painter.circle_stroke(p, 6.5, egui::Stroke::new(1.5, theme::ACCENT));
        }
        painter.text(egui::pos2(p.x, p.y - 6.0), egui::Align2::CENTER_BOTTOM,
            &m.label, egui::FontId::proportional(theme::text::SMALL - 1.0), theme::TEXT_MUTED);
    }

    // ── Selected-electrode read-out (top-left).
    if let Some(m) = selected.and_then(|s| markers.iter().find(|m| m.ch == s)) {
        painter.text(egui::pos2(avail.left(), avail.top()), egui::Align2::LEFT_TOP,
            format!("{}  {:+.1} µV", m.label, m.value),
            egui::FontId::proportional(theme::text::BODY), theme::TEXT);
    }

    // ── Colour bar (right edge) with domain labels.
    let bar = egui::Rect::from_min_max(
        egui::pos2(avail.right() - 10.0, center.y - r),
        egui::pos2(avail.right(),        center.y + r));
    let steps = 32;
    let h = bar.height();
    for i in 0..steps {
        let (f0, f1) = (i as f32 / steps as f32, (i + 1) as f32 / steps as f32);
        let seg = egui::Rect::from_min_max(
            egui::pos2(bar.left(), bar.bottom() - f1 * h),
            egui::pos2(bar.right(), bar.bottom() - f0 * h));
        let mid = (f0 + f1) * 0.5;
        let col = if signed { diverging(2.0 * mid - 1.0) } else { sequential(mid) };
        painter.rect_filled(seg, 0.0, col);
    }
    painter.rect_stroke(bar, 0.0, egui::Stroke::new(1.0, theme::TEXT_FAINT));
    let font = egui::FontId::proportional(theme::text::SMALL - 1.0);
    painter.text(egui::pos2(bar.left() - 3.0, bar.top()), egui::Align2::RIGHT_TOP,
        format!("{dom_hi:.0}"), font.clone(), theme::TEXT_MUTED);
    painter.text(egui::pos2(bar.left() - 3.0, bar.bottom()), egui::Align2::RIGHT_BOTTOM,
        format!("{dom_lo:.0}µV"), font, theme::TEXT_MUTED);

    if n_unplaced > 0 {
        painter.text(egui::pos2(avail.left(), avail.bottom()), egui::Align2::LEFT_BOTTOM,
            format!("{n_unplaced} channel(s) without a standard position"),
            egui::FontId::proportional(theme::text::SMALL), theme::TEXT_FAINT);
    }

    // ── Hit-test a click against the nearest electrode.
    click_pos.and_then(|cp| {
        markers.iter()
            .map(|m| (m.ch, to_screen(m.pos).distance(cp)))
            .filter(|&(_, d)| d <= 9.0)
            .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(ch, _)| ch)
    })
}

/// The `[-1, 1]²` disc coordinate of grid cell centre `(row, col)` (`+y` up).
fn cell_xy(row: usize, col: usize) -> [f32; 2] {
    let step = 2.0 / GRID as f32;
    [-1.0 + (col as f32 + 0.5) * step, 1.0 - (row as f32 + 0.5) * step]
}

/// Marching-squares line segments of the iso-`level` contour over `grid`, in
/// `[-1, 1]²` disc coordinates.  Cells touching a `NaN` (outside the disc) are
/// skipped, so the contours stay inside the head.
fn contour_segments(grid: &crate::topo::Grid, level: f32) -> Vec<([f32; 2], [f32; 2])> {
    let n = grid.n;
    let mut out = Vec::new();
    let at = |r: usize, c: usize| grid.values[r * n + c];
    for r in 0..n.saturating_sub(1) {
        for c in 0..n.saturating_sub(1) {
            // Corners A,B,C,D of the cell, clockwise from top-left.
            let (va, vb, vc, vd) = (at(r, c), at(r, c + 1), at(r + 1, c + 1), at(r + 1, c));
            if !(va.is_finite() && vb.is_finite() && vc.is_finite() && vd.is_finite()) {
                continue;
            }
            let (pa, pb, pc, pd) = (cell_xy(r, c), cell_xy(r, c + 1), cell_xy(r + 1, c + 1), cell_xy(r + 1, c));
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

/// Diverging blue → white → red colour map for `t ∈ [−1, 1]`.
pub(crate) fn diverging(t: f32) -> egui::Color32 {
    let t = t.clamp(-1.0, 1.0);
    let white = [245.0f32, 245.0, 245.0];
    let (a, end) = if t < 0.0 { (-t, [56.0f32, 96.0, 205.0]) } else { (t, [205.0f32, 64.0, 60.0]) };
    let mix = |i: usize| (white[i] + (end[i] - white[i]) * a) as u8;
    egui::Color32::from_rgb(mix(0), mix(1), mix(2))
}

/// Sequential dark-blue → cyan → green → yellow → red map for `t ∈ [0, 1]`.
pub(crate) fn sequential(t: f32) -> egui::Color32 {
    const STOPS: [[f32; 3]; 5] = [
        [30.0, 30.0, 90.0], [30.0, 120.0, 200.0], [30.0, 180.0, 120.0],
        [230.0, 200.0, 40.0], [210.0, 50.0, 40.0],
    ];
    let t = t.clamp(0.0, 1.0) * (STOPS.len() - 1) as f32;
    let i = (t.floor() as usize).min(STOPS.len() - 2);
    let f = t - i as f32;
    let mix = |k: usize| (STOPS[i][k] + (STOPS[i + 1][k] - STOPS[i][k]) * f) as u8;
    egui::Color32::from_rgb(mix(0), mix(1), mix(2))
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
        let grid = crate::topo::Grid { n, values };
        let segs = contour_segments(&grid, 0.5);
        assert!(segs.len() > 6, "expected a ring of segments, got {}", segs.len());
    }

    // GRID-independent cell centre, for the test's own grid size.
    fn cell_xy_n(n: usize, row: usize, col: usize) -> [f32; 2] {
        let step = 2.0 / n as f32;
        [-1.0 + (col as f32 + 0.5) * step, 1.0 - (row as f32 + 0.5) * step]
    }

    #[test]
    fn colormaps_span_their_ranges() {
        // Diverging endpoints are distinctly blue and red; sequential ends differ.
        assert!(diverging(-1.0).b() > diverging(-1.0).r(), "neg should be blue-ish");
        assert!(diverging(1.0).r() > diverging(1.0).b(), "pos should be red-ish");
        assert_ne!(sequential(0.0), sequential(1.0));
    }
}
