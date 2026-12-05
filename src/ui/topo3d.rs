//! 3D topomap: the scalp scalar field draped on a procedural head sphere, drawn
//! with a raw-GPU paint callback inside the pane, with egui-painted electrode
//! markers / labels / colour bar on top.  The head sphere shares the electrode
//! frame (`+x` right, `+y` front, `+z` up), so `coords::pos3` points land on the
//! surface directly.
//!
//! Only the drawing is GPU-side, and it is delegated to `super::topo3d_wgpu`, which renders
//! the coloured mesh and keeps its per-pane resources in egui-wgpu's own callback-resource
//! map.  The geometry, interpolation, and camera maths here are pure (and unit-tested).
//! Colour reuses the 2D map's palettes (`super::topomap`).

use std::sync::{Arc, OnceLock};
use eframe::egui;
use super::theme;

/// One positioned electrode plus its sampled value, in 3D.
pub struct Marker3 {
    pub ch:    usize,
    pub pos3:  [f32; 3],
    pub value: f32,
    pub label: String,
}

/// Orbit camera: azimuth (around the up axis `+z`, from front `+y`), elevation,
/// and distance.  Angles in radians.
#[derive(Clone, Copy)]
pub struct Camera {
    pub az:   f32,
    pub el:   f32,
    pub dist: f32,
}

impl Default for Camera {
    fn default() -> Self { Self { az: 0.0, el: 0.45, dist: 3.4 } }
}

impl Camera {
    fn orbit(&mut self, daz: f32, del: f32) {
        self.az -= daz;
        self.el = (self.el + del).clamp(-1.4, 1.4);
    }
    fn zoom(&mut self, f: f32) {
        self.dist = (self.dist * f).clamp(1.8, 8.0);
    }
    /// Unit eye direction in the electrode frame.
    fn eye_dir(&self) -> [f32; 3] {
        let (ce, se) = (self.el.cos(), self.el.sin());
        [ce * self.az.sin(), ce * self.az.cos(), se]
    }
}

/// The head mesh, built once and shared across panes: the bundled OBJ aligned to
/// the electrode frame, or a sphere if it fails to parse.
fn head_mesh() -> &'static Arc<crate::topo::Mesh3> {
    static M: OnceLock<Arc<crate::topo::Mesh3>> = OnceLock::new();
    M.get_or_init(|| Arc::new(load_head()))
}

fn load_head() -> crate::topo::Mesh3 {
    const OBJ: &str = include_str!("../../assets/head.obj");
    match crate::topo::from_obj(OBJ) {
        Some(mut m) => { align_head(&mut m); m }
        None => crate::topo::sphere(48, 64),
    }
}

/// Height (`+z`) to raycast electrodes from — a proxy for the ear/brow-level head
/// centre.  The bounding-box centre sits too low because the asset includes a neck
/// and shoulders, so we use the mean height of the upper half of the mesh instead;
/// this keeps frontal electrodes on the scalp/hairline rather than the face.  Tune
/// the threshold / result here if electrodes still ride too low or too high.
fn head_center_z() -> f32 {
    static Z: OnceLock<f32> = OnceLock::new();
    *Z.get_or_init(|| {
        let m = head_mesh();
        let up: Vec<f32> = m.pos.iter().map(|p| p[2]).filter(|&z| z > 0.0).collect();
        let mean = if up.is_empty() { 0.0 } else { up.iter().sum::<f32>() / up.len() as f32 };
        // Small extra lift so the frontal chain (Fp1/Fp2) sits at the hairline
        // rather than the brow ridge.
        mean + 0.10
    })
}

/// Rotate/centre/scale the loaded head into the electrode frame (`+x` right,
/// `+y` front, `+z` up).  The asset is Y-up with the face toward `+z`, so
/// `X→right, Z→front, Y→up`; then centre on the bounding box and scale to a unit
/// bounding radius.  Tune these if the head looks rotated or mis-sized.
fn align_head(m: &mut crate::topo::Mesh3) {
    // Axis remap (positions and normals).
    m.map(|p| [p[0], p[2], p[1]], |n| [n[0], n[2], n[1]]);
    let (lo, hi) = m.bounds();
    let c = [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, (lo[2] + hi[2]) * 0.5];
    let half = (hi[0] - lo[0]).max(hi[1] - lo[1]).max(hi[2] - lo[2]) * 0.5;
    let s = if half > 1e-6 { 1.0 / half } else { 1.0 };
    m.map(|p| [(p[0] - c[0]) * s, (p[1] - c[1]) * s, (p[2] - c[2]) * s], |n| n);
}

/// Draw the 3D topomap and handle orbit/zoom/pick.  `resp` is a click-and-drag
/// interaction over `rect`.  Returns the clicked electrode's channel index.
#[allow(clippy::too_many_arguments)]
pub fn show(
    ui:          &mut egui::Ui,
    rect:        egui::Rect,
    resp:        &egui::Response,
    markers:     &[Marker3],
    signed:      bool,
    free_min:    bool,
    show_labels: bool,
    selected:    Option<usize>,
    cam:         &mut Camera,
    unit:        &str,
) -> Option<usize> {
    // ── Interaction: drag to orbit, scroll to zoom.
    if resp.dragged() {
        let d = resp.drag_delta();
        cam.orbit(d.x * 0.01, d.y * 0.01);
    }
    if resp.hovered() {
        let scroll = ui.input(|i| i.smooth_scroll_delta.y);
        if scroll != 0.0 {
            cam.zoom(if scroll > 0.0 { 0.9 } else { 1.0 / 0.9 });
        }
    }

    if markers.is_empty() {
        ui.painter_at(rect).text(rect.center(), egui::Align2::CENTER_CENTER,
            "No channels with standard 10-20 positions",
            egui::FontId::proportional(theme::text::BODY), theme::text_faint());
        return None;
    }

    // ── Per-vertex colours from Perrin Spherical Spline (m=4) over the cranial scalp,
    //    smoothly masked back to neutral anatomical grey on the face, nose, and neck.
    let mesh = head_mesh().clone();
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

    let origin = [0.0, 0.0, head_center_z()];
    let elec_dirs: Vec<[f32; 3]> = markers.iter().map(|m| normalize(m.pos3)).collect();
    let surf: Vec<[f32; 3]> = elec_dirs.iter()
        .map(|&d| mesh.ray_surface(origin, d).unwrap_or(add(origin, d)))
        .collect();
    let pts: Vec<([f32; 3], f32)> = elec_dirs.iter().zip(markers).map(|(&d, m)| (d, m.value)).collect();
    let vert_dirs: Vec<[f32; 3]> = mesh.pos.iter().map(|&p| normalize(sub(p, origin))).collect();
    let scalars = crate::topo::spherical_spline3(&pts, &vert_dirs);

    // Neutral anatomical head tone for non-scalp vertices (face, nose, ears, neck).
    let base_col = theme::border();
    let neutral = [
        (base_col.r() as f32 / 255.0).clamp(0.32, 0.80),
        (base_col.g() as f32 / 255.0).clamp(0.32, 0.80),
        (base_col.b() as f32 / 255.0).clamp(0.34, 0.82),
    ];
    // Smooth cosine mask: full colour within 26° of any electrode, fading to neutral by 42°.
    let cos_inner = 26.0f32.to_radians().cos();
    let cos_outer = 42.0f32.to_radians().cos();

    let mut colors = Vec::with_capacity(scalars.len() * 3);
    for (&s, &vd) in scalars.iter().zip(&vert_dirs) {
        let c = if signed {
            super::chart::diverging(s / dom_hi.max(1e-6))
        } else {
            super::chart::sequential(((s - dom_lo) / span).clamp(0.0, 1.0))
        };
        let max_dot = elec_dirs.iter().fold(-1.0f32, |acc, &ed| acc.max(dot(vd, ed)));
        let alpha = ((max_dot - cos_outer) / (cos_inner - cos_outer)).clamp(0.0, 1.0);
        // Smoothstep for organic scalp-to-face transition.
        let alpha = alpha * alpha * (3.0 - 2.0 * alpha);
        let r = neutral[0] + (c.r() as f32 / 255.0 - neutral[0]) * alpha;
        let g = neutral[1] + (c.g() as f32 / 255.0 - neutral[1]) * alpha;
        let b = neutral[2] + (c.b() as f32 / 255.0 - neutral[2]) * alpha;
        colors.extend_from_slice(&[r, g, b]);
    }

    // ── Camera matrices.
    let aspect = (rect.width() / rect.height().max(1.0)).max(0.1);
    let eye = {
        let d = cam.eye_dir();
        [d[0] * cam.dist, d[1] * cam.dist, d[2] * cam.dist]
    };
    let view = look_at(eye, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
    let proj = perspective(45f32.to_radians(), aspect, 0.1, 100.0);
    let mvp = mat4_mul(proj, view);
    let nrm = mat3_of(view);

    super::topo3d_wgpu::draw(&ui.painter_at(rect), rect, resp.id, mesh, colors, mvp, nrm);

    // ── 2D overlays: project front-facing electrodes, hover/click hit-test, colour bar.
    let painter = ui.painter_at(rect);
    let eye_dir = cam.eye_dir();
    let project = |p: [f32; 3]| -> Option<egui::Pos2> {
        let c = mat4_transform(&mvp, p);
        if c[3] <= 0.0 { return None; }
        let (nx, ny) = (c[0] / c[3], c[1] / c[3]);
        Some(egui::pos2(
            rect.left() + (nx * 0.5 + 0.5) * rect.width(),
            rect.top() + (1.0 - (ny * 0.5 + 0.5)) * rect.height(),
        ))
    };
    let front = |p: [f32; 3]| dot(sub(p, origin), eye_dir) > 0.0;

    let hover = resp.hover_pos();
    let click = resp.clicked().then(|| resp.interact_pointer_pos()).flatten();
    let mut hovered_ch: Option<(usize, f32)> = None;
    let mut hit: Option<(usize, f32)> = None;
    let mut projected: Vec<(usize, egui::Pos2, &str)> = Vec::with_capacity(markers.len());
    for (m, &sp) in markers.iter().zip(&surf) {
        if !front(sp) { continue; }
        let Some(p) = project(sp) else { continue };
        projected.push((m.ch, p, &m.label));
        if let Some(hp) = hover {
            let d = p.distance(hp);
            if d <= 10.0 && hovered_ch.map_or(true, |(_, bd)| d < bd) {
                hovered_ch = Some((m.ch, d));
            }
        }
        if let Some(cp) = click {
            let d = p.distance(cp);
            if d <= 10.0 && hit.map_or(true, |(_, bd)| d < bd) {
                hit = Some((m.ch, d));
            }
        }
    }
    let hov_id = hovered_ch.map(|(ch, _)| ch);
    for (ch, p, label) in projected {
        let sel = selected == Some(ch);
        let hov = hov_id == Some(ch);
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
            painter.text(egui::pos2(p.x, p.y - 6.0), egui::Align2::CENTER_BOTTOM, label,
                egui::FontId::proportional(theme::text::MICRO), lbl_col);
        }
    }

    // Live hover / selected-electrode read-out (top-left).
    let readout_ch = hov_id.or(selected);
    if let Some(m) = readout_ch.and_then(|s| markers.iter().find(|m| m.ch == s)) {
        let val_str = if signed {
            format!("{:+.2}", m.value)
        } else {
            super::topomap::fmt_tick(m.value, span.min(10.0))
        };
        painter.text(egui::pos2(rect.left() + 12.0, rect.top() + 10.0), egui::Align2::LEFT_TOP,
            format!("{}  {val_str} {unit}", m.label),
            egui::FontId::proportional(theme::text::BODY), theme::text_primary());
    }

    // Right-edge vertical colour bar (matching 2D topomap style).
    if rect.height() >= 140.0 && rect.width() >= 180.0 {
        let bar_h = (rect.height() * 0.52).min(240.0);
        let cy = rect.center().y;
        let bar = egui::Rect::from_min_max(
            egui::pos2(rect.right() - 22.0, cy - bar_h * 0.5),
            egui::pos2(rect.right() - 12.0, cy + bar_h * 0.5),
        );
        let steps = 40;
        for i in 0..steps {
            let (f0, f1) = (i as f32 / steps as f32, (i + 1) as f32 / steps as f32);
            let seg = egui::Rect::from_min_max(
                egui::pos2(bar.left(), bar.bottom() - f1 * bar_h),
                egui::pos2(bar.right(), bar.bottom() - f0 * bar_h),
            );
            let mid = (f0 + f1) * 0.5;
            let col = if signed { super::chart::diverging(2.0 * mid - 1.0) } else { super::chart::sequential(mid) };
            painter.rect_filled(seg, 0.0, col);
        }
        painter.rect_stroke(bar, 0.0, egui::Stroke::new(1.0, theme::text_faint()));
        let num = theme::num_font(theme::text::MICRO);
        painter.text(egui::pos2(bar.left() - 5.0, bar.top()), egui::Align2::RIGHT_TOP,
            super::topomap::fmt_tick(dom_hi, span), num.clone(), theme::text_muted());
        painter.text(egui::pos2(bar.left() - 5.0, bar.bottom()), egui::Align2::RIGHT_BOTTOM,
            format!("{} {unit}", super::topomap::fmt_tick(dom_lo, span)), num, theme::text_muted());
    }

    // Hint.
    painter.text(egui::pos2(rect.left() + 12.0, rect.bottom() - 8.0), egui::Align2::LEFT_BOTTOM,
        "drag to rotate · scroll to zoom",
        egui::FontId::proportional(theme::text::SMALL), theme::text_faint());

    hit.map(|(ch, _)| ch)
}

// ── Column-major 4×4 / 3×3 matrix maths (no external crate) ──────────────────────

/// `a · b` (column-major).
fn mat4_mul(a: [f32; 16], b: [f32; 16]) -> [f32; 16] {
    let mut m = [0.0f32; 16];
    for col in 0..4 {
        for row in 0..4 {
            let mut s = 0.0;
            for k in 0..4 {
                s += a[k * 4 + row] * b[col * 4 + k];
            }
            m[col * 4 + row] = s;
        }
    }
    m
}

/// Right-handed perspective (maps to NDC z ∈ [−1, 1]).
fn perspective(fovy: f32, aspect: f32, near: f32, far: f32) -> [f32; 16] {
    let t = (fovy * 0.5).tan();
    let mut m = [0.0f32; 16];
    m[0] = 1.0 / (aspect * t);
    m[5] = 1.0 / t;
    m[10] = -(far + near) / (far - near);
    m[11] = -1.0;
    m[14] = -(2.0 * far * near) / (far - near);
    m
}

/// Right-handed look-at view matrix.
fn look_at(eye: [f32; 3], center: [f32; 3], up: [f32; 3]) -> [f32; 16] {
    let f = normalize(sub(center, eye));
    let s = normalize(cross(f, up));
    let u = cross(s, f);
    [
        s[0], u[0], -f[0], 0.0,
        s[1], u[1], -f[1], 0.0,
        s[2], u[2], -f[2], 0.0,
        -dot(s, eye), -dot(u, eye), dot(f, eye), 1.0,
    ]
}

/// Upper-left 3×3 of a 4×4 (column-major) — the rotation part for normals.
fn mat3_of(m: [f32; 16]) -> [f32; 9] {
    [m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10]]
}

/// `m · [p, 1]` → clip-space `[x, y, z, w]`.
fn mat4_transform(m: &[f32; 16], p: [f32; 3]) -> [f32; 4] {
    let mut o = [0.0f32; 4];
    for row in 0..4 {
        o[row] = m[row] * p[0] + m[4 + row] * p[1] + m[8 + row] * p[2] + m[12 + row];
    }
    o
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] { [a[0] + b[0], a[1] + b[1], a[2] + b[2]] }
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn normalize(a: [f32; 3]) -> [f32; 3] {
    let n = dot(a, a).sqrt().max(1e-9);
    [a[0] / n, a[1] / n, a[2] / n]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f32, b: f32) -> bool { (a - b).abs() < 1e-5 }

    #[test]
    fn identity_multiply() {
        let id = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let m = perspective(1.0, 1.5, 0.1, 10.0);
        let p = mat4_mul(id, m);
        for i in 0..16 { assert!(approx(p[i], m[i])); }
    }

    #[test]
    fn look_at_puts_eye_at_origin() {
        // The view matrix maps the eye point to the origin in view space.
        let eye = [0.0, 3.0, 0.0];
        let v = look_at(eye, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
        let o = mat4_transform(&v, eye);
        assert!(approx(o[0], 0.0) && approx(o[1], 0.0) && approx(o[2], 0.0), "eye→{o:?}");
    }

    #[test]
    fn perspective_point_in_front_has_positive_w() {
        let p = perspective(45f32.to_radians(), 1.0, 0.1, 100.0);
        let v = look_at([0.0, 3.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
        let mvp = mat4_mul(p, v);
        // A point on the sphere facing the camera projects with w > 0 (visible).
        let c = mat4_transform(&mvp, [0.0, 1.0, 0.0]);
        assert!(c[3] > 0.0, "expected positive w, got {}", c[3]);
    }

    #[test]
    fn bundled_head_loads_and_aligns() {
        let m = load_head();
        assert!(m.pos.len() > 5000, "head should have many vertices: {}", m.pos.len());
        assert_eq!(m.pos.len(), m.normal.len());
        let (lo, hi) = m.bounds();
        for k in 0..3 {
            assert!((lo[k] + hi[k]).abs() < 0.05, "axis {k} not centred: {} {}", lo[k], hi[k]);
            assert!(hi[k] - lo[k] <= 2.01, "axis {k} span too large");
        }
        // After alignment the vertical (up) axis is +z and is the tallest.
        assert!(hi[2] - lo[2] > hi[0] - lo[0], "expected +z (up) to be the tallest axis");
        assert!((hi[2] - lo[2] - 2.0).abs() < 1e-3, "tallest axis should fit the unit radius");
    }

    #[test]
    fn camera_orbit_and_zoom_clamp() {
        let mut c = Camera::default();
        c.orbit(0.0, 100.0);
        assert!(c.el <= 1.4, "elevation clamped");
        c.zoom(0.0001);
        assert!(c.dist >= 1.8, "distance clamped near");
        c.zoom(10000.0);
        assert!(c.dist <= 8.0, "distance clamped far");
    }
}
