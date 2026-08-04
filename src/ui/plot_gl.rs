//! **OpenGL/glow** rendering of the signal-trace layer.  What is drawn — the instanced
//! capsule model, the vertex layout, the phosphor fade — lives in `ui::trace`; this module is
//! only the GL half of it.  `ui::plot_wgpu` is the same picture through wgpu, and
//! `crate::renderer` picks between them at startup.
//!
//! This replaces the *static trace drawing* of `ui::plot` — the per-channel signal
//! polylines (and the ASR ghost underneath) — with a raw-GL `PaintCallback`, while
//! every other thing the plot draws (grid, axis, baselines, cursor, annotations,
//! crop bands, scale bar, scrollbars) stays egui-painted on top.  Same hybrid
//! seam, crash discipline, and lazy tri-state init as the 3D topomap
//! (`ui::topo3d_gl`): a failed/absent GL context is cached as `Failed` and the plot
//! silently falls back to the CPU polyline painter — the viewer never goes dark.

use super::trace::{half_px, Pass, Xform, FEATHER_PX, POINT_BYTES, QUAD};
use eframe::egui;
use eframe::glow::{self, HasContext};
use std::sync::{Arc, Mutex};

/// Lazily-initialised, shared GL resources for the trace layer.  Tri-state so a
/// failed init (broken driver / lost context) is cached as `Failed` — the plot
/// falls back to the CPU painter rather than crashing, and we don't retry (or log)
/// every frame.  Mirrors `topo3d::GlState`.
pub enum GlState {
    Untried,
    Failed,
    Ready(TraceGl),
}
pub type GlCell = Arc<Mutex<GlState>>;
pub fn new_gl_cell() -> GlCell {
    Arc::new(Mutex::new(GlState::Untried))
}

/// Submit the trace paint-callback to `painter`, drawing into `rect` (the plot
/// body).  Returns `false` when GL is known-failed — the caller must then draw the
/// traces with the CPU painter instead.  Returns `true` when the callback was
/// submitted (including the first-frame lazy-init attempt).
pub fn draw(
    painter: &egui::Painter,
    rect: egui::Rect,
    cell: &GlCell,
    xf: Xform,
    passes: Vec<Pass>,
) -> bool {
    // Known-failed → let the caller fall back to CPU this frame.
    if matches!(
        *cell.lock().unwrap_or_else(|e| e.into_inner()),
        GlState::Failed
    ) {
        return false;
    }
    let cell = cell.clone();
    let cb = egui_glow::CallbackFn::new(move |info, gpainter| {
        let gl = gpainter.gl();
        // Poison-tolerant: a prior panic elsewhere must not brick the plot.
        let mut guard = cell.lock().unwrap_or_else(|e| e.into_inner());
        if matches!(*guard, GlState::Untried) {
            *guard = match TraceGl::new(gl) {
                Some(o) => GlState::Ready(o),
                None => GlState::Failed,
            };
        }
        if let GlState::Ready(o) = &*guard {
            o.paint(gl, &info, &xf, &passes);
        }
    });
    painter.add(egui::PaintCallback {
        rect,
        callback: Arc::new(cb),
    });
    true
}

/// Compiled program + one reusable dynamic VBO/VAO for the traces.  The vertex data
/// is re-uploaded per pass per frame (small — just the visible window).
pub struct TraceGl {
    program: glow::Program,
    vao: glow::VertexArray,
    /// The static unit quad every segment instances over (kept alive; the VAO holds
    /// the binding, so nothing reads it again).
    _quad: glow::Buffer,
    /// The dynamic point buffer (`(t, µV)` pairs), re-uploaded per pass.
    vbo: glow::Buffer,
    /// Diagnostic only (see `profiler::ablating_upload`): the vertex count last uploaded,
    /// so the ablation can recognise a size-identical buffer and skip re-sending it.
    #[cfg(feature = "dev-profiler")]
    last_len: std::cell::Cell<usize>,
}

const VS: &str = r#"#version 330 core
layout(location=0) in vec2 a_corner; // unit quad: x along the segment, y across it
layout(location=1) in vec2 a_p0;     // segment start — RAW (t - epoch, mean-sub uV)
layout(location=2) in vec2 a_p1;     // segment end   — the next point in the buffer
uniform float u_x0;                  // window start, relative to the epoch (s)
uniform float u_xspan;               // window width (s)
uniform float u_ylo;
uniform float u_yhi;
uniform float u_amp;                 // vertical gain (user)
uniform float u_gain;                // this channel's group scale
uniform float u_row;                 // this channel's stacking offset
uniform vec2  u_vp;                  // viewport size (px)
uniform float u_half;                // capsule half-extent (px)
uniform float u_head;                // live write-head time (epoch-relative s)
uniform float u_phosphor;            // phosphor decay length (s); <=0 disables
uniform float u_floor;               // min brightness of fully-aged ink (1 = no fade)
out vec2 v_pos;                      // this fragment's pixel position
out vec2 v_p0;                       // the segment, in pixels
out vec2 v_p1;
out float v_bright;                  // phosphor brightness for this segment

// Raw sample → pixel space.  The whole viewport transform lives here: pan (u_x0), gain
// (u_amp) and channel stacking (u_row) are uniforms, so the buffer stays raw.
vec2 to_px(vec2 raw) {
    float x = (raw.x - u_x0) / u_xspan;
    float y = (raw.y * u_amp * u_gain + u_row - u_ylo) / (u_yhi - u_ylo);
    return vec2(x * u_vp.x, y * u_vp.y);
}

void main() {
    vec2 p0 = to_px(a_p0);
    vec2 p1 = to_px(a_p1);
    vec2 d  = p1 - p0;
    float len = length(d);
    // A zero-length segment (repeated sample) still draws its round cap — a dot.
    vec2 dir = len > 1e-6 ? d / len : vec2(1.0, 0.0);
    vec2 nrm = vec2(-dir.y, dir.x);

    // Expand the unit quad by the half-extent: across the segment (the line's width)
    // and *past* both ends (so the round caps have somewhere to rasterize).  No miter,
    // no angle-dependent stretching — this is why a spike can't distort it.
    vec2 pos = mix(p0, p1, a_corner.x)
             + nrm * (a_corner.y * u_half)
             + dir * ((a_corner.x * 2.0 - 1.0) * u_half);

    v_pos = pos;
    v_p0  = p0;
    v_p1  = p1;

    // Phosphor age-fade: brightest at the write head, dimming to u_floor over u_phosphor
    // seconds behind it.  Age is measured on the segment's *newest* endpoint (raw time,
    // pre-viewport).  In sweep mode the ink drawn one page ahead of the head is the
    // oldest, so a negative age wraps by one page (u_xspan) into the correct positive age.
    // u_floor == 1 collapses mix() to 1.0, so files and paused views are untouched.
    float t_new = max(a_p0.x, a_p1.x);
    float age   = u_head - t_new;
    if (age < 0.0) age += u_xspan;
    float f = (u_phosphor > 0.0) ? clamp(age / u_phosphor, 0.0, 1.0) : 0.0;
    v_bright = mix(1.0, u_floor, f);

    gl_Position = vec4(pos / u_vp * 2.0 - 1.0, 0.0, 1.0);
}
"#;

const FS: &str = r#"#version 330 core
uniform vec4  u_color;   // premultiplied RGBA
uniform float u_half;    // capsule half-extent (px)
uniform float u_feather; // AA falloff width (px)
in vec2 v_pos;
in vec2 v_p0;
in vec2 v_p1;
in float v_bright;
out vec4 o_col;
void main() {
    // True distance from this pixel to the segment — exact at any angle, which is the
    // whole point: coverage can't be wrong where the trace is steep.  Clamping the
    // projection to [0,1] rounds the ends, giving free round caps and round joins.
    vec2 pa = v_pos - v_p0;
    vec2 ba = v_p1  - v_p0;
    float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
    float dist = length(pa - ba * h);
    float cov  = clamp((u_half - dist) / u_feather, 0.0, 1.0);
    // Premultiplied → scaling rgb & a together by coverage *and* the phosphor brightness
    // dims older ink toward transparent, so it fades into the background like a trail.
    o_col = u_color * (cov * v_bright);
}
"#;

impl TraceGl {
    /// Build the GL resources, or `None` if any allocation/compile/link fails (a
    /// broken or lost driver context) — the caller caches that as `Failed` and
    /// draws the CPU traces instead of panicking.
    fn new(gl: &glow::Context) -> Option<Self> {
        unsafe {
            let program = gl.create_program().ok()?;
            for (ty, src) in [(glow::VERTEX_SHADER, VS), (glow::FRAGMENT_SHADER, FS)] {
                let sh = gl.create_shader(ty).ok()?;
                gl.shader_source(sh, src);
                gl.compile_shader(sh);
                if !gl.get_shader_compile_status(sh) {
                    eprintln!(
                        "[plot_gl] shader compile failed: {}",
                        gl.get_shader_info_log(sh)
                    );
                    return None;
                }
                gl.attach_shader(program, sh);
                gl.delete_shader(sh);
            }
            gl.link_program(program);
            if !gl.get_program_link_status(program) {
                eprintln!(
                    "[plot_gl] program link failed: {}",
                    gl.get_program_info_log(program)
                );
                return None;
            }

            let vao = gl.create_vertex_array().ok()?;
            let quad = gl.create_buffer().ok()?;
            let vbo = gl.create_buffer().ok()?;
            gl.bind_vertex_array(Some(vao));

            // The unit quad, one instance per segment (divisor 0 → same for every one).
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(quad));
            gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, bytes(&QUAD), glow::STATIC_DRAW);
            gl.enable_vertex_attrib_array(0);
            gl.vertex_attrib_pointer_f32(0, 2, glow::FLOAT, false, 8, 0);
            gl.vertex_attrib_divisor(0, 0);

            // The segment endpoints are the *same* point buffer read twice, one point
            // apart (divisor 1 → advance per instance).  So instance `i` sees points
            // `i` and `i+1`, and consecutive segments share their vertex data — the
            // buffer stores each point exactly once.  The byte offsets are re-specified
            // per channel at draw time (see `paint`), which is what selects its range.
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(vbo));
            for loc in [1, 2] {
                gl.enable_vertex_attrib_array(loc);
                gl.vertex_attrib_divisor(loc, 1);
            }
            gl.bind_vertex_array(None);

            Some(TraceGl {
                program,
                vao,
                _quad: quad,
                vbo,
                #[cfg(feature = "dev-profiler")]
                last_len: std::cell::Cell::new(0),
            })
        }
    }

    fn paint(
        &self,
        gl: &glow::Context,
        info: &egui::PaintCallbackInfo,
        xf: &Xform,
        passes: &[Pass],
    ) {
        unsafe {
            let vp = info.viewport_in_pixels();
            gl.viewport(vp.left_px, vp.from_bottom_px, vp.width_px, vp.height_px);
            let clip = info.clip_rect_in_pixels();
            gl.enable(glow::SCISSOR_TEST);
            gl.scissor(
                clip.left_px,
                clip.from_bottom_px,
                clip.width_px,
                clip.height_px,
            );
            gl.disable(glow::DEPTH_TEST);
            gl.disable(glow::CULL_FACE); // ribbon winding alternates in the strip.
                                         // Premultiplied-alpha blend (same convention as egui / theme colours) so
                                         // the AA-feathered edges and the translucent ASR ghost composite right.
            gl.enable(glow::BLEND);
            gl.blend_func(glow::ONE, glow::ONE_MINUS_SRC_ALPHA);

            gl.use_program(Some(self.program));
            let half = half_px();
            let vpw = vp.width_px.max(1) as f32;
            let vph = vp.height_px.max(1) as f32;
            if let Some(l) = gl.get_uniform_location(self.program, "u_x0") {
                gl.uniform_1_f32(Some(&l), xf.x0);
            }
            if let Some(l) = gl.get_uniform_location(self.program, "u_amp") {
                gl.uniform_1_f32(Some(&l), xf.amp);
            }
            if let Some(l) = gl.get_uniform_location(self.program, "u_xspan") {
                gl.uniform_1_f32(Some(&l), xf.x_span.max(1e-9));
            }
            if let Some(l) = gl.get_uniform_location(self.program, "u_ylo") {
                gl.uniform_1_f32(Some(&l), xf.y_lo);
            }
            if let Some(l) = gl.get_uniform_location(self.program, "u_yhi") {
                gl.uniform_1_f32(Some(&l), xf.y_hi);
            }
            if let Some(l) = gl.get_uniform_location(self.program, "u_vp") {
                gl.uniform_2_f32(Some(&l), vpw, vph);
            }
            if let Some(l) = gl.get_uniform_location(self.program, "u_half") {
                gl.uniform_1_f32(Some(&l), half);
            }
            if let Some(l) = gl.get_uniform_location(self.program, "u_feather") {
                gl.uniform_1_f32(Some(&l), FEATHER_PX);
            }
            if let Some(l) = gl.get_uniform_location(self.program, "u_head") {
                gl.uniform_1_f32(Some(&l), xf.head);
            }
            if let Some(l) = gl.get_uniform_location(self.program, "u_phosphor") {
                gl.uniform_1_f32(Some(&l), xf.phosphor);
            }
            if let Some(l) = gl.get_uniform_location(self.program, "u_floor") {
                gl.uniform_1_f32(Some(&l), xf.floor);
            }
            let color_loc = gl.get_uniform_location(self.program, "u_color");
            let row_loc = gl.get_uniform_location(self.program, "u_row");
            let gain_loc = gl.get_uniform_location(self.program, "u_gain");

            gl.bind_vertex_array(Some(self.vao));
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.vbo));
            let pt = POINT_BYTES as i32; // bytes per point
            for pass in passes {
                if pass.verts.is_empty() {
                    continue;
                }
                if let Some(l) = &color_loc {
                    gl.uniform_4_f32_slice(Some(l), &pass.color);
                }
                // Normally: re-upload the whole visible window, every pass, every frame.
                // Under the `PHASIC_GL_NO_UPLOAD=1` ablation, skip that when the resident
                // buffer is already this size — the steady live state, and the case an
                // append/ring VBO would make cheap.  Restricted to a lone pass because
                // the VBO is *shared*: with 2+ passes each upload overwrites the last, so
                // skipping would leave one pass drawing another's samples (and, worse, a
                // different length → out-of-range attribute reads).  Same-size guarantees
                // the draw stays in bounds; the pixels are stale, which is the point.
                #[cfg(feature = "dev-profiler")]
                let skip = crate::profiler::ablating_upload()
                    && passes.len() == 1
                    && self.last_len.get() == pass.verts.len();
                #[cfg(not(feature = "dev-profiler"))]
                let skip = false;
                if !skip {
                    gl.buffer_data_u8_slice(
                        glow::ARRAY_BUFFER,
                        bytes(&pass.verts),
                        glow::DYNAMIC_DRAW,
                    );
                }
                #[cfg(feature = "dev-profiler")]
                if skip {
                    crate::profiler::GL_UPLOADS_SKIPPED
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                #[cfg(feature = "dev-profiler")]
                self.last_len.set(pass.verts.len());
                // One instanced draw per channel: the points are shared and raw, so only
                // the stacking offset (a uniform) and the buffer range differ.  The two
                // endpoint attributes point at the same buffer one point apart, so
                // instance `i` picks up points `i` and `i+1` of this channel's range.
                for ch in &pass.chans {
                    let segments = ch.count - 1;
                    if segments < 1 {
                        continue;
                    }
                    if let Some(l) = &row_loc {
                        gl.uniform_1_f32(Some(l), ch.offset);
                    }
                    if let Some(l) = &gain_loc {
                        gl.uniform_1_f32(Some(l), ch.gain);
                    }
                    let base = ch.first * pt;
                    gl.vertex_attrib_pointer_f32(1, 2, glow::FLOAT, false, pt, base);
                    gl.vertex_attrib_pointer_f32(2, 2, glow::FLOAT, false, pt, base + pt);
                    gl.draw_arrays_instanced(glow::TRIANGLE_STRIP, 0, 4, segments);
                }
            }

            gl.bind_vertex_array(None);
            gl.disable(glow::BLEND);
            gl.disable(glow::SCISSOR_TEST);
        }
    }
}

/// Reinterpret an `f32` slice as bytes for a GL upload.
fn bytes(s: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}
