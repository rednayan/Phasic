//! 3D topomap: the scalp scalar field draped on a procedural head sphere, drawn
//! with a raw glow (OpenGL) paint callback inside the pane, with egui-painted
//! electrode markers / labels / colour bar on top.  The head sphere shares the
//! electrode frame (`+x` right, `+y` front, `+z` up), so `coords::pos3` points
//! land on the surface directly.
//!
//! Only the drawing is GL; the geometry, interpolation, and camera maths are pure
//! (and unit-tested).  Colour reuses the 2D map's palettes (`super::topomap`).

use std::sync::{Arc, Mutex, OnceLock};
use eframe::egui;
use eframe::glow::{self, HasContext};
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

/// Shared, lazily-initialised GL resources for a topomap pane.  Tri-state so a
/// failed GL init (broken driver / lost context) is cached as `Failed` — the 3D
/// head just doesn't render, rather than crashing the whole app, and we don't retry
/// (or log) every frame.
pub enum GlState { Untried, Failed, Ready(GlObjects) }
pub type GlCell = Arc<Mutex<GlState>>;
pub fn new_gl_cell() -> GlCell { Arc::new(Mutex::new(GlState::Untried)) }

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
    ui:       &mut egui::Ui,
    rect:     egui::Rect,
    resp:     &egui::Response,
    markers:  &[Marker3],
    signed:   bool,
    selected: Option<usize>,
    cam:      &mut Camera,
    gl_cell:  &GlCell,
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

    // ── Per-vertex colours from the scalar field (3D IDW over electrodes).
    let mesh = head_mesh().clone();
    let vmax = markers.iter().fold(1e-6f32, |m, mk| m.max(mk.value.abs()));
    // Project each electrode from the head centre (raised above the neck) onto the
    // scalp, along its 10-20 direction, so its dot sits on the surface and the
    // field is interpolated over real surface points.
    let origin = [0.0, 0.0, head_center_z()];
    let surf: Vec<[f32; 3]> = markers.iter()
        .map(|m| mesh.ray_surface(origin, normalize(m.pos3)).unwrap_or(add(origin, normalize(m.pos3))))
        .collect();
    let pts: Vec<([f32; 3], f32)> = markers.iter().zip(&surf).map(|(m, s)| (*s, m.value)).collect();
    let scalars = crate::topo::idw3(&pts, &mesh.pos, 2.0);
    let mut colors = Vec::with_capacity(scalars.len() * 3);
    for &s in &scalars {
        let c = if signed {
            super::chart::diverging(s / vmax)
        } else {
            super::chart::sequential((s / vmax).clamp(0.0, 1.0))
        };
        colors.extend_from_slice(&[c.r() as f32 / 255.0, c.g() as f32 / 255.0, c.b() as f32 / 255.0]);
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

    // ── GL paint callback: the coloured, lit sphere.
    let cell = gl_cell.clone();
    let cb = egui_glow::CallbackFn::new(move |info, painter| {
        let gl = painter.gl();
        // Poison-tolerant: a prior panic elsewhere must not brick the 3D pane.
        let mut guard = cell.lock().unwrap_or_else(|e| e.into_inner());
        if matches!(*guard, GlState::Untried) {
            *guard = match GlObjects::new(gl, &mesh) {
                Some(o) => GlState::Ready(o),
                None    => GlState::Failed,
            };
        }
        if let GlState::Ready(objs) = &*guard {
            objs.paint(gl, &colors, &mvp, &nrm, &info);
        }
    });
    ui.painter_at(rect).add(egui::PaintCallback { rect, callback: Arc::new(cb) });

    // ── 2D overlays: project the (front-facing) electrodes and draw markers.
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

    let mut hit: Option<(usize, f32)> = None;
    let click = resp.clicked().then(|| resp.interact_pointer_pos()).flatten();
    for (m, &sp) in markers.iter().zip(&surf) {
        if !front(sp) {
            continue;
        }
        let Some(p) = project(sp) else { continue };
        let sel = selected == Some(m.ch);
        painter.circle_filled(p, if sel { 3.5 } else { 2.5 }, theme::text_primary());
        painter.circle_stroke(p, if sel { 3.5 } else { 2.5 }, egui::Stroke::new(1.0, theme::panel()));
        if sel {
            painter.circle_stroke(p, 6.5, egui::Stroke::new(1.5, theme::accent()));
        }
        painter.text(egui::pos2(p.x, p.y - 6.0), egui::Align2::CENTER_BOTTOM, &m.label,
            egui::FontId::proportional(theme::text::SMALL - 1.0), theme::text_muted());
        if let Some(cp) = click {
            let d = p.distance(cp);
            if d <= 9.0 && hit.map_or(true, |(_, bd)| d < bd) {
                hit = Some((m.ch, d));
            }
        }
    }

    // Read-out for the selected electrode.
    if let Some(m) = selected.and_then(|s| markers.iter().find(|m| m.ch == s)) {
        painter.text(egui::pos2(rect.left() + 4.0, rect.top() + 2.0), egui::Align2::LEFT_TOP,
            format!("{}  {:+.1} µV", m.label, m.value),
            egui::FontId::proportional(theme::text::BODY), theme::text_primary());
    }
    // Hint.
    painter.text(egui::pos2(rect.left() + 4.0, rect.bottom() - 2.0), egui::Align2::LEFT_BOTTOM,
        "drag to rotate · scroll to zoom",
        egui::FontId::proportional(theme::text::SMALL), theme::text_faint());

    hit.map(|(ch, _)| ch)
}

// ── GL resources ───────────────────────────────────────────────────────────────

/// Compiled program + buffers for the head sphere.  Positions/indices are static;
/// the colour buffer is re-uploaded each frame.
pub struct GlObjects {
    program:   glow::Program,
    vao:       glow::VertexArray,
    _pos_vbo:  glow::Buffer,
    _norm_vbo: glow::Buffer,
    col_vbo:   glow::Buffer,
    _ebo:      glow::Buffer,
    n_indices: i32,
}

const VS: &str = r#"#version 330 core
layout(location=0) in vec3 a_pos;
layout(location=1) in vec3 a_norm;
layout(location=2) in vec3 a_col;
uniform mat4 u_mvp;
uniform mat3 u_nrm;
out vec3 v_col;
out vec3 v_n;
void main() {
    gl_Position = u_mvp * vec4(a_pos, 1.0);
    v_n = u_nrm * a_norm;
    v_col = a_col;
}
"#;

const FS: &str = r#"#version 330 core
in vec3 v_col;
in vec3 v_n;
out vec4 o_col;
void main() {
    float d = max(dot(normalize(v_n), vec3(0.0, 0.0, 1.0)), 0.0);
    o_col = vec4(v_col * (0.4 + 0.6 * d), 1.0);
}
"#;

impl GlObjects {
    /// Build the GL resources, or `None` if any allocation/compile/link fails (a
    /// broken or lost driver context) — the caller caches that as `Failed` and skips
    /// the 3D render instead of panicking.
    fn new(gl: &glow::Context, mesh: &crate::topo::Mesh3) -> Option<Self> {
        unsafe {
            let program = gl.create_program().ok()?;
            for (ty, src) in [(glow::VERTEX_SHADER, VS), (glow::FRAGMENT_SHADER, FS)] {
                let sh = gl.create_shader(ty).ok()?;
                gl.shader_source(sh, src);
                gl.compile_shader(sh);
                if !gl.get_shader_compile_status(sh) {
                    eprintln!("[topo3d] shader compile failed: {}", gl.get_shader_info_log(sh));
                    return None;
                }
                gl.attach_shader(program, sh);
                gl.delete_shader(sh);
            }
            gl.link_program(program);
            if !gl.get_program_link_status(program) {
                eprintln!("[topo3d] program link failed: {}", gl.get_program_info_log(program));
                return None;
            }

            let vao = gl.create_vertex_array().ok()?;
            gl.bind_vertex_array(Some(vao));

            // Positions (static, location 0).
            let pos_flat: Vec<f32> = mesh.pos.iter().flat_map(|p| *p).collect();
            let pos_vbo = gl.create_buffer().ok()?;
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(pos_vbo));
            gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, bytes(&pos_flat), glow::STATIC_DRAW);
            gl.enable_vertex_attrib_array(0);
            gl.vertex_attrib_pointer_f32(0, 3, glow::FLOAT, false, 0, 0);

            // Normals (static, location 1).
            let norm_flat: Vec<f32> = mesh.normal.iter().flat_map(|n| *n).collect();
            let norm_vbo = gl.create_buffer().ok()?;
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(norm_vbo));
            gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, bytes(&norm_flat), glow::STATIC_DRAW);
            gl.enable_vertex_attrib_array(1);
            gl.vertex_attrib_pointer_f32(1, 3, glow::FLOAT, false, 0, 0);

            // Colours (dynamic, location 2) — allocate now, fill each frame.
            let col_vbo = gl.create_buffer().ok()?;
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(col_vbo));
            gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, bytes(&vec![0.0f32; mesh.pos.len() * 3]), glow::DYNAMIC_DRAW);
            gl.enable_vertex_attrib_array(2);
            gl.vertex_attrib_pointer_f32(2, 3, glow::FLOAT, false, 0, 0);

            // Indices.
            let ebo = gl.create_buffer().ok()?;
            gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(ebo));
            gl.buffer_data_u8_slice(glow::ELEMENT_ARRAY_BUFFER, bytes(&mesh.idx), glow::STATIC_DRAW);

            gl.bind_vertex_array(None);
            Some(GlObjects { program, vao, _pos_vbo: pos_vbo, _norm_vbo: norm_vbo, col_vbo, _ebo: ebo, n_indices: mesh.idx.len() as i32 })
        }
    }

    fn paint(&self, gl: &glow::Context, colors: &[f32], mvp: &[f32; 16], nrm: &[f32; 9], info: &egui::PaintCallbackInfo) {
        unsafe {
            let vp = info.viewport_in_pixels();
            gl.viewport(vp.left_px, vp.from_bottom_px, vp.width_px, vp.height_px);
            let clip = info.clip_rect_in_pixels();
            gl.enable(glow::SCISSOR_TEST);
            gl.scissor(clip.left_px, clip.from_bottom_px, clip.width_px, clip.height_px);
            // Depth-test our own geometry (own region cleared via scissor).
            gl.enable(glow::DEPTH_TEST);
            gl.depth_func(glow::LESS);
            gl.clear_depth_f32(1.0);
            gl.clear(glow::DEPTH_BUFFER_BIT);

            gl.use_program(Some(self.program));
            if let Some(l) = gl.get_uniform_location(self.program, "u_mvp") {
                gl.uniform_matrix_4_f32_slice(Some(&l), false, mvp);
            }
            if let Some(l) = gl.get_uniform_location(self.program, "u_nrm") {
                gl.uniform_matrix_3_f32_slice(Some(&l), false, nrm);
            }

            gl.bind_vertex_array(Some(self.vao));
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.col_vbo));
            gl.buffer_sub_data_u8_slice(glow::ARRAY_BUFFER, 0, bytes(colors));
            gl.draw_elements(glow::TRIANGLES, self.n_indices, glow::UNSIGNED_INT, 0);

            gl.bind_vertex_array(None);
            gl.disable(glow::DEPTH_TEST);
            gl.disable(glow::SCISSOR_TEST);
        }
    }
}

/// Reinterpret a `[f32]`/`[u32]` slice as bytes for a GL upload.
fn bytes<T>(s: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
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
