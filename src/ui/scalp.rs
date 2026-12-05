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

/// Draw the Thin-Plate-Spline interpolated field as a smooth, Gouraud-shaded
/// concentric polar disc mesh covering `0..=r_outer` (in `r_head` units, so
/// `r_outer = 1.0` matches the equator and `r_outer > 1.0` adds a clean skirt
/// for sub-equatorial 10-10 electrodes like `Iz`/`T9`/`T10`).  Eliminates both
/// IDW bull's-eye artifacts and blocky square-quad overhangs past the head rim.
/// Returns the Cartesian [`crate::topo::Grid`] over `[-r_outer, r_outer]²` so
/// callers that also draw contours don't solve the spline twice.
#[allow(clippy::too_many_arguments)]
pub fn field_mesh_ext(
    painter: &egui::Painter,
    center:  egui::Pos2,
    r_head:  f32,
    r_outer: f32,
    markers: &[([f32; 2], f32)],
    grid_n:  usize,
    color:   impl Fn(f32) -> Color32,
) -> crate::topo::Grid {
    let r_outer = r_outer.max(1.0);
    if markers.is_empty() || grid_n == 0 {
        return crate::topo::Grid { n: grid_n, radius: r_outer, values: vec![f32::NAN; grid_n * grid_n] };
    }

    let tps = crate::topo::Tps2D::fit(markers);
    let eval = |x: f32, y: f32| -> f32 {
        if let Some(ref s) = tps {
            s.eval(x, y)
        } else {
            // Fallback IDW for < 3 or collinear electrodes.
            let (mut num, mut den) = (0.0f32, 0.0f32);
            for &([px, py], v) in markers {
                let d2 = (x - px) * (x - px) + (y - py) * (y - py);
                if d2 < 1e-12 { return v; }
                let w = 1.0 / d2;
                num += w * v;
                den += w;
            }
            if den > 0.0 { num / den } else { 0.0 }
        }
    };

    // Smooth concentric polar disc mesh: 1 center vertex + n_rings × n_theta ring vertices.
    let n_rings = (grid_n / 2).clamp(18, 36);
    let n_theta = 96usize;
    let mut mesh = epaint::Mesh::default();
    mesh.vertices.reserve(1 + n_rings * n_theta);
    mesh.indices.reserve(n_theta * 3 + (n_rings - 1) * n_theta * 6);

    let c0 = color(eval(0.0, 0.0));
    mesh.vertices.push(epaint::Vertex { pos: center, uv: epaint::WHITE_UV, color: c0 });

    let d_theta = std::f32::consts::TAU / n_theta as f32;
    for ring in 1..=n_rings {
        let rr = r_outer * (ring as f32 / n_rings as f32);
        for k in 0..n_theta {
            let ang = k as f32 * d_theta;
            let (x, y) = (rr * ang.cos(), rr * ang.sin());
            let pos = to_screen(center, r_head, [x, y]);
            let vc = color(eval(x, y));
            mesh.vertices.push(epaint::Vertex { pos, uv: epaint::WHITE_UV, color: vc });
        }
    }

    // Center fan (ring 1)
    for k in 0..n_theta {
        let k_next = (k + 1) % n_theta;
        mesh.indices.extend_from_slice(&[0, (1 + k) as u32, (1 + k_next) as u32]);
    }
    // Concentric quads (ring r -> ring r+1)
    for ring in 1..n_rings {
        let row0 = 1 + (ring - 1) * n_theta;
        let row1 = 1 + ring * n_theta;
        for k in 0..n_theta {
            let k_next = (k + 1) % n_theta;
            let a = (row0 + k) as u32;
            let b = (row0 + k_next) as u32;
            let c = (row1 + k_next) as u32;
            let d = (row1 + k) as u32;
            mesh.indices.extend_from_slice(&[a, b, c, a, c, d]);
        }
    }
    painter.add(egui::Shape::mesh(mesh));

    match tps {
        Some(ref s) => s.eval_grid(grid_n, r_outer),
        None        => crate::topo::idw_r(markers, grid_n, r_outer, 2.0),
    }
}

/// Draw the interpolated scalp field over the standard unit head disc (`r_outer = 1.0`).
/// Shared by ICA mini/detail maps and unit-disc callers.
pub fn field_mesh(
    painter: &egui::Painter,
    center:  egui::Pos2,
    r:       f32,
    markers: &[([f32; 2], f32)],
    grid_n:  usize,
    color:   impl Fn(f32) -> Color32,
) -> crate::topo::Grid {
    field_mesh_ext(painter, center, r, 1.0, markers, grid_n, color)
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
