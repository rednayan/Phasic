//! **OpenGL/glow** rendering of the 3D topomap's head mesh.  The geometry, camera maths and
//! electrode overlays live in `ui::topo3d`; this module only turns a coloured mesh plus a pair
//! of matrices into GL calls.  `ui::topo3d_wgpu` is the same picture through wgpu.

use eframe::egui;
use eframe::glow::{self, HasContext};
use std::sync::{Arc, Mutex};

/// Shared, lazily-initialised GL resources for a topomap pane.  Tri-state so a
/// failed GL init (broken driver / lost context) is cached as `Failed` — the 3D
/// head just doesn't render, rather than crashing the whole app, and we don't retry
/// (or log) every frame.
pub enum GlState { Untried, Failed, Ready(GlObjects) }
pub type GlCell = Arc<Mutex<GlState>>;
pub fn new_gl_cell() -> GlCell { Arc::new(Mutex::new(GlState::Untried)) }

/// Submit the head-mesh paint callback to `painter`, drawing into `rect`.  A failed init is
/// cached (see [`GlState`]) and simply draws nothing — the egui-painted electrode markers and
/// labels still render, so the pane degrades rather than going blank.
pub fn draw(
    painter: &egui::Painter,
    rect:    egui::Rect,
    cell:    &GlCell,
    mesh:    Arc<crate::topo::Mesh3>,
    colors:  Vec<f32>,
    mvp:     [f32; 16],
    nrm:     [f32; 9],
) {
    let cell = cell.clone();
    let cb = egui_glow::CallbackFn::new(move |info, gpainter| {
        let gl = gpainter.gl();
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
    painter.add(egui::PaintCallback { rect, callback: Arc::new(cb) });
}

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
