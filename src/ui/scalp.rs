//! Shared scalp-field drawing for the topographic surfaces.
//!
//! Both the full 2D topomap (`ui::topomap`) and the compact ICA component map
//! (`ui::ica::mini_map`) render the same core: an inverse-distance-weighted field
//! over the electrode values, drawn as a vertex-coloured mesh clipped to a head
//! disc, under a head outline.  That core lives here so the two callers can't
//! drift; each then adds its own chrome (the topomap: contours, ears, colour bar,
//! read-out, hit-testing; the mini-map: just electrode dots).
//!
//! Pure `egui` painting — the caller owns the layout (`center`, radius `r`) and the
//! value→colour mapping (typically [`super::chart::diverging`] /
//! [`super::chart::sequential`]); this module only rasterises the field and the
//! head.

use eframe::egui::{self, epaint, Color32};
use super::theme;

/// Map a disc coordinate (`+x` right, `+y` front, `|p| ≤ 1`) to a screen position,
/// given the disc `center` and radius `r` (`+y` is up on screen).
pub fn to_screen(center: egui::Pos2, r: f32, p: [f32; 2]) -> egui::Pos2 {
    egui::pos2(center.x + p[0] * r, center.y - p[1] * r)
}

/// Draw the interpolated field as one vertex-coloured mesh, one quad per grid cell,
/// clipped to the head disc (cells the interpolator marks non-finite — outside the
/// disc — are skipped).  `markers` are `(disc position, value)`; `grid_n` is the
/// interpolation resolution (coarser for thumbnails); `color` maps a field value to
/// its colour.  Cells overlap slightly to hide inter-cell seams.  Returns the
/// interpolated [`crate::topo::Grid`] so a caller that also draws contours over the
/// same field doesn't interpolate twice.
pub fn field_mesh(
    painter: &egui::Painter,
    center:  egui::Pos2,
    r:       f32,
    markers: &[([f32; 2], f32)],
    grid_n:  usize,
    color:   impl Fn(f32) -> Color32,
) -> crate::topo::Grid {
    let grid = crate::topo::idw(markers, grid_n, 2.0);
    let step = 2.0 / grid_n as f32;
    let half = (step * r) * 0.5 + 0.6; // slight overlap hides seams
    let mut mesh = epaint::Mesh::default();
    for row in 0..grid_n {
        for col in 0..grid_n {
            let v = grid.values[row * grid_n + col];
            if !v.is_finite() { continue; }
            let xy = [-1.0 + (col as f32 + 0.5) * step, 1.0 - (row as f32 + 0.5) * step];
            let c = to_screen(center, r, xy);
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
    grid
}

/// Draw the head outline: the disc, the nose (a small triangle at the top), and —
/// when `ears` is set — the two ear bumps.  `stroke` styles all of it.
pub fn head_outline(painter: &egui::Painter, center: egui::Pos2, r: f32, stroke: egui::Stroke, ears: bool) {
    painter.circle_stroke(center, r, stroke);
    painter.add(egui::Shape::line(vec![
        egui::pos2(center.x - 0.12 * r, center.y - 0.97 * r),
        egui::pos2(center.x,            center.y - 1.13 * r),
        egui::pos2(center.x + 0.12 * r, center.y - 0.97 * r),
    ], stroke));
    if ears {
        for sx in [-1.0f32, 1.0] {
            painter.add(egui::Shape::line(vec![
                egui::pos2(center.x + sx * 0.98 * r, center.y - 0.16 * r),
                egui::pos2(center.x + sx * 1.09 * r, center.y),
                egui::pos2(center.x + sx * 0.98 * r, center.y + 0.16 * r),
            ], stroke));
        }
    }
}

/// The empty-state placeholder: a faint disc outline, drawn when there are no
/// positioned channels to interpolate.
pub fn empty_disc(painter: &egui::Painter, center: egui::Pos2, r: f32) {
    painter.circle_stroke(center, r, egui::Stroke::new(1.0, theme::text_faint()));
}
