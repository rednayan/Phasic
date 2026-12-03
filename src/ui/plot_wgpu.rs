//! **wgpu** rendering of the signal-trace layer.  What is drawn — the instanced capsule
//! model, the vertex layout, the phosphor fade — lives in `ui::trace`; this module only
//! turns that model into wgpu draw commands.
//!
//! The draw loop is one instanced draw per channel, sharing a raw `(t, µV)` point buffer with
//! pan/gain/stacking applied from uniforms.  Two details are shaped by the fact that it draws
//! inside egui's own render pass rather than a pass of its own (see `ui::gpu`):
//!
//! - **Uploads happen in `prepare`, draws in `paint`.**  Since *every* callback prepares
//!   before *any* callback paints, a shared vertex buffer would let a second plot pane
//!   overwrite the first's samples before it drew.  So buffers are per pane, keyed by
//!   `egui::Id`, and grown rather than reallocated — which also makes the steady state
//!   cheaper than GL's `buffer_data`-every-pass-every-frame.
//! - **Per-channel uniforms become dynamic offsets.**  GL re-set `u_row`/`u_gain`/`u_color`
//!   between draws; wgpu writes one [`ChanParams`] record per (pass, channel) into a single
//!   uniform buffer and selects it with a dynamic bind-group offset.

use eframe::egui;
use eframe::egui_wgpu::{self, wgpu};
use std::collections::HashMap;

use super::gpu;
use super::trace::{Pass, Xform, POINT_BYTES, QUAD};

/// Frame-wide vertex-shader uniforms, packed into `vec4`s so the Rust struct and the WGSL
/// one agree without per-field padding rules to remember.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Globals {
    /// `x0`, `x_span`, `y_lo`, `y_hi` — the window, in raw sample units.
    win:  [f32; 4],
    /// `amp`, `head`, `phosphor`, `floor` — vertical gain and the phosphor age-fade.
    fade: [f32; 4],
    /// `vp.x`, `vp.y`, capsule half-extent, feather width — all in pixels.
    px:   [f32; 4],
}

impl Globals {
    fn new(xf: &Xform, vp: (f32, f32), stroke: (f32, f32)) -> Self {
        Self {
            win:  [xf.x0, xf.x_span.max(1e-9), xf.y_lo, xf.y_hi],
            fade: [xf.amp, xf.head, xf.phosphor, xf.floor],
            px:   [vp.0, vp.1, stroke.0 + stroke.1, stroke.1],
        }
    }
}

/// One channel's per-draw uniforms: its pass colour, stacking offset and group gain.  Written
/// once per (pass, channel) into a dynamic uniform buffer; the draw loop selects a record by
/// byte offset instead of re-uploading between draws.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ChanParams {
    /// Premultiplied RGBA.
    color: [f32; 4],
    /// `row` (stacking offset, µV), `gain` (group scale), then padding to a `vec4`.
    rg:    [f32; 4],
}

const SHADER: &str = r#"
struct Globals {
    win:  vec4<f32>,   // x0, x_span, y_lo, y_hi
    fade: vec4<f32>,   // amp, head, phosphor, floor
    px:   vec4<f32>,   // viewport w/h, capsule half-extent, feather
};
@group(0) @binding(0) var<uniform> g: Globals;

struct Chan {
    color: vec4<f32>,
    rg:    vec4<f32>,  // row, gain, _, _
};
@group(1) @binding(0) var<uniform> c: Chan;

struct VOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) pos:    vec2<f32>,   // this fragment's pixel position
    @location(1) p0:     vec2<f32>,   // the segment, in pixels
    @location(2) p1:     vec2<f32>,
    @location(3) bright: f32,         // phosphor brightness for this segment
};

// Raw sample -> pixel space.  The whole viewport transform lives here: pan, gain and channel
// stacking are uniforms, so the vertex buffer stays raw.
fn to_px(raw: vec2<f32>) -> vec2<f32> {
    let x = (raw.x - g.win.x) / g.win.y;
    let y = (raw.y * g.fade.x * c.rg.y + c.rg.x - g.win.z) / (g.win.w - g.win.z);
    return vec2<f32>(x * g.px.x, y * g.px.y);
}

@vertex
fn vs(
    @location(0) corner: vec2<f32>,   // unit quad: x along the segment, y across it
    @location(1) a0:     vec2<f32>,   // segment start - RAW (t - epoch, mean-sub uV)
    @location(2) a1:     vec2<f32>,   // segment end   - the next point in the buffer
) -> VOut {
    let p0 = to_px(a0);
    let p1 = to_px(a1);
    let d  = p1 - p0;
    let l  = length(d);
    // A zero-length segment (repeated sample) still draws its round cap - a dot.
    var dir = vec2<f32>(1.0, 0.0);
    if (l > 1e-6) { dir = d / l; }
    let nrm = vec2<f32>(-dir.y, dir.x);
    let hx  = g.px.z;

    // Expand the unit quad by the half-extent: across the segment (the line's width) and
    // *past* both ends (so the round caps have somewhere to rasterize).  No miter, no
    // angle-dependent stretching - this is why a spike can't distort it.
    let pos = mix(p0, p1, corner.x)
            + nrm * (corner.y * hx)
            + dir * ((corner.x * 2.0 - 1.0) * hx);

    var o: VOut;
    o.pos = pos;
    o.p0  = p0;
    o.p1  = p1;

    // Phosphor age-fade: brightest at the write head, dimming to `floor` over `phosphor`
    // seconds behind it.  Age is measured on the segment's *newest* endpoint (raw time,
    // pre-viewport).  In sweep mode the ink drawn one page ahead of the head is the oldest,
    // so a negative age wraps by one page (x_span) into the correct positive age.
    // floor == 1 collapses the mix to 1.0, so files and paused views are untouched.
    let t_new = max(a0.x, a1.x);
    var age   = g.fade.y - t_new;
    if (age < 0.0) { age = age + g.win.y; }
    var f = 0.0;
    if (g.fade.z > 0.0) { f = clamp(age / g.fade.z, 0.0, 1.0); }
    o.bright = mix(1.0, g.fade.w, f);

    o.clip = vec4<f32>(pos / g.px.xy * 2.0 - 1.0, 0.0, 1.0);
    return o;
}

@fragment
fn fs(i: VOut) -> @location(0) vec4<f32> {
    // True distance from this pixel to the segment - exact at any angle, which is the whole
    // point: coverage can't be wrong where the trace is steep.  Clamping the projection to
    // [0,1] rounds the ends, giving free round caps and round joins.
    let pa = i.pos - i.p0;
    let ba = i.p1  - i.p0;
    let h  = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
    let dist = length(pa - ba * h);
    let cov  = clamp((g.px.z - dist) / g.px.w, 0.0, 1.0);
    // Premultiplied -> scaling rgb & a together by coverage *and* the phosphor brightness
    // dims older ink toward transparent, so it fades into the background like a trail.
    return c.color * (cov * i.bright);
}
"#;

/// Submit the trace paint-callback to `painter`, drawing into `rect` (the plot body).  `id` is
/// the pane's stable interaction id, which keys its per-pane buffers.  Always returns `true`:
/// unlike GL there is no context to lose, so the caller never falls back to the CPU painter.
pub fn draw(
    painter: &egui::Painter,
    rect:    egui::Rect,
    id:      egui::Id,
    xf:      Xform,
    stroke:  (f32, f32),
    passes:  Vec<Pass>,
) -> bool {
    let frame = painter.ctx().cumulative_pass_nr();
    painter.add(egui_wgpu::Callback::new_paint_callback(
        rect,
        TraceCallback { key: id.value(), frame, rect, xf, stroke, passes },
    ));
    true
}

struct TraceCallback {
    key:    u64,
    frame:  u64,
    /// The callback's own rect.  `prepare` needs it to derive the viewport size the shader
    /// maps pixels to clip space with — `PaintCallbackInfo` only reaches `paint`, which is
    /// too late to write a uniform buffer.
    rect:   egui::Rect,
    xf:     Xform,
    /// `(core_half_px, feather_px)` — adapts stroke thickness for dense 32–64 ch views.
    stroke: (f32, f32),
    passes: Vec<Pass>,
}

/// Where one pass's data sits within the pane's two buffers.  Computed identically in
/// `prepare` (which writes) and `paint` (which draws), so the two never disagree.
#[derive(Clone, Copy, PartialEq, Debug)]
struct PassSpan {
    /// Byte offset of this pass's points within the shared vertex buffer.
    vert_base: u64,
    /// Index of this pass's first per-channel parameter record.
    param0:    usize,
}

/// Lay the passes out back-to-back.  Empty passes are still assigned a span (they simply
/// occupy nothing), so a pass index means the same thing on both sides.
fn spans(passes: &[Pass]) -> Vec<PassSpan> {
    let mut out = Vec::with_capacity(passes.len());
    let (mut vert_base, mut param0) = (0u64, 0usize);
    for p in passes {
        out.push(PassSpan { vert_base, param0 });
        // `verts` is a flat list of `(t, µV)` pairs, so its byte length is always a multiple
        // of `POINT_BYTES` — which keeps every pass's base aligned for the vertex attributes.
        vert_base += (p.verts.len() * std::mem::size_of::<f32>()) as u64;
        param0 += p.chans.len();
    }
    out
}

/// Round a record size up to the device's dynamic-uniform-offset granularity (256 bytes on
/// most hardware).  Every `set_bind_group` offset must be a multiple of it.
fn param_stride(size: u64, align: u64) -> u64 {
    align.max(1) * size.div_ceil(align.max(1))
}

/// The pipeline and unit quad, shared by every plot pane, plus each pane's own buffers.
struct TraceRes {
    pipeline:  wgpu::RenderPipeline,
    g_layout:  wgpu::BindGroupLayout,
    p_layout:  wgpu::BindGroupLayout,
    quad:      wgpu::Buffer,
    /// Byte stride between consecutive [`ChanParams`] records.
    stride:    u64,
    views:     HashMap<u64, ViewBufs>,
}

struct ViewBufs {
    verts:    wgpu::Buffer,
    /// Capacity in bytes; the buffer is recreated only when a frame needs more.
    verts_cap: u64,
    params:    wgpu::Buffer,
    params_cap: u64,
    globals:   wgpu::Buffer,
    g_bind:    wgpu::BindGroup,
    /// Rebuilt whenever `params` is reallocated.
    p_bind:    wgpu::BindGroup,
    /// Pass number this pane was last drawn in, for `gpu::STALE_FRAMES` eviction.
    seen:      u64,
    /// Diagnostic only (see `profiler::ablating_upload`): the float count last uploaded, so
    /// the ablation can recognise a size-identical buffer and skip re-sending it.
    #[cfg(feature = "dev-profiler")]
    last_len:  usize,
}

impl TraceRes {
    fn new(device: &wgpu::Device, color_format: wgpu::TextureFormat) -> Self {
        use wgpu::util::DeviceExt as _;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label:  Some("trace_shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let uniform = |dynamic: bool, min: u64| wgpu::BindGroupLayoutEntry {
            binding:    0,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty:                 wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: dynamic,
                min_binding_size:   std::num::NonZeroU64::new(min),
            },
            count: None,
        };
        let g_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label:   Some("trace_globals_layout"),
            entries: &[uniform(false, std::mem::size_of::<Globals>() as u64)],
        });
        let p_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label:   Some("trace_chan_layout"),
            entries: &[uniform(true, std::mem::size_of::<ChanParams>() as u64)],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label:                Some("trace_pipeline_layout"),
            bind_group_layouts:   &[&g_layout, &p_layout],
            push_constant_ranges: &[],
        });

        // Slot 0 is the unit quad (one per vertex); slots 1 and 2 are the *same* point buffer
        // read one point apart, advancing per instance — so instance `i` sees points `i` and
        // `i+1` and every point is stored exactly once.
        let vec2 = |step: wgpu::VertexStepMode, attrs: &'static [wgpu::VertexAttribute]| {
            wgpu::VertexBufferLayout { array_stride: POINT_BYTES as u64, step_mode: step, attributes: attrs }
        };
        const A0: [wgpu::VertexAttribute; 1] = [wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 0, shader_location: 0 }];
        const A1: [wgpu::VertexAttribute; 1] = [wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 0, shader_location: 1 }];
        const A2: [wgpu::VertexAttribute; 1] = [wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 0, shader_location: 2 }];

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label:  Some("trace_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module:      &shader,
                entry_point: "vs",
                buffers: &[
                    vec2(wgpu::VertexStepMode::Vertex,   &A0),
                    vec2(wgpu::VertexStepMode::Instance, &A1),
                    vec2(wgpu::VertexStepMode::Instance, &A2),
                ],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module:      &shader,
                entry_point: "fs",
                targets:     &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    // Premultiplied-alpha (the same convention as egui and the theme colours)
                    // so the AA-feathered edges and the translucent ASR ghost composite right.
                    blend:      Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology:  wgpu::PrimitiveTopology::TriangleStrip,
                cull_mode: None,
                ..Default::default()
            },
            // Traces are flat 2D ink, but the pass owns a depth attachment, so the pipeline
            // has to declare one that matches — read-nothing, write-nothing.
            depth_stencil: Some(gpu::depth_ignore()),
            multisample:   wgpu::MultisampleState { count: gpu::SAMPLES, ..Default::default() },
            multiview:     None,
            cache:         None,
        });

        let quad = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label:    Some("trace_quad"),
            contents: bytemuck::cast_slice(&QUAD),
            usage:    wgpu::BufferUsages::VERTEX,
        });

        Self {
            pipeline,
            g_layout,
            p_layout,
            quad,
            stride: param_stride(
                std::mem::size_of::<ChanParams>() as u64,
                device.limits().min_uniform_buffer_offset_alignment as u64,
            ),
            views: HashMap::new(),
        }
    }
}

impl ViewBufs {
    fn new(device: &wgpu::Device, res_g: &wgpu::BindGroupLayout, res_p: &wgpu::BindGroupLayout, stride: u64) -> Self {
        let globals = device.create_buffer(&wgpu::BufferDescriptor {
            label:              Some("trace_globals"),
            size:               std::mem::size_of::<Globals>() as u64,
            usage:              wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let g_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label:   Some("trace_globals_bind"),
            layout:  res_g,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: globals.as_entire_binding() }],
        });
        let (params, p_bind) = alloc_params(device, res_p, stride, stride);
        Self {
            verts: empty_vertex_buffer(device),
            verts_cap: 0,
            params,
            params_cap: stride,
            globals,
            g_bind,
            p_bind,
            seen: 0,
            #[cfg(feature = "dev-profiler")]
            last_len: 0,
        }
    }
}

/// A zero-length placeholder so `ViewBufs` always holds a real buffer; the first frame with
/// any samples replaces it.
fn empty_vertex_buffer(device: &wgpu::Device) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label:              Some("trace_verts"),
        size:               POINT_BYTES as u64,
        usage:              wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn alloc_params(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    size:   u64,
    stride: u64,
) -> (wgpu::Buffer, wgpu::BindGroup) {
    let params = device.create_buffer(&wgpu::BufferDescriptor {
        label:              Some("trace_chan_params"),
        size:               size.max(stride),
        usage:              wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label:   Some("trace_chan_bind"),
        layout,
        entries: &[wgpu::BindGroupEntry {
            binding:  0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &params,
                offset: 0,
                // A dynamic-offset binding exposes one record at a time, not the whole buffer.
                size:   std::num::NonZeroU64::new(std::mem::size_of::<ChanParams>() as u64),
            }),
        }],
    });
    (params, bind)
}

impl egui_wgpu::CallbackTrait for TraceCallback {
    fn prepare(
        &self,
        device:    &wgpu::Device,
        queue:     &wgpu::Queue,
        screen:    &egui_wgpu::ScreenDescriptor,
        _encoder:  &mut wgpu::CommandEncoder,
        resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(&gpu::Target { color }) = resources.get::<gpu::Target>() else { return Vec::new() };
        if resources.get::<TraceRes>().is_none() {
            resources.insert(TraceRes::new(device, color));
        }
        let Some(res) = resources.get_mut::<TraceRes>() else { return Vec::new() };
        let frame = self.frame;
        res.views.retain(|_, v| frame.saturating_sub(v.seen) <= gpu::STALE_FRAMES);

        let (stride, g_layout, p_layout) = (res.stride, &res.g_layout, &res.p_layout);
        let view = res.views.entry(self.key)
            .or_insert_with(|| ViewBufs::new(device, g_layout, p_layout, stride));
        view.seen = frame;

        // ── Frame globals.  The viewport is derived exactly as `PaintCallbackInfo` will
        // derive it in `paint` (and as egui-wgpu will when it sets the viewport), so the
        // shader's pixel space and the hardware's agree to the pixel.
        let vp = egui::PaintCallbackInfo {
            viewport:         self.rect,
            clip_rect:        self.rect,
            pixels_per_point: screen.pixels_per_point,
            screen_size_px:   screen.size_in_pixels,
        }
        .viewport_in_pixels();
        let globals = Globals::new(
            &self.xf,
            (vp.width_px.max(1) as f32, vp.height_px.max(1) as f32),
            self.stroke,
        );
        queue.write_buffer(&view.globals, 0, bytemuck::bytes_of(&globals));

        // ── Vertices: all passes concatenated, so one buffer serves the frame.
        let spans = spans(&self.passes);
        let total: usize = self.passes.iter().map(|p| p.verts.len()).sum();
        if total > 0 {
            let bytes = (total * std::mem::size_of::<f32>()) as u64;
            if bytes > view.verts_cap {
                // Grow generously: a live view creeps up in size, and reallocating is far more
                // expensive than holding some slack.
                let cap = (bytes * 3 / 2).max(bytes);
                view.verts = device.create_buffer(&wgpu::BufferDescriptor {
                    label:              Some("trace_verts"),
                    size:               cap,
                    usage:              wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                view.verts_cap = cap;
            }
            // Under the `PHASIC_NO_UPLOAD=1` ablation, skip the upload when the resident
            // buffer already holds this many floats — the steady live state.  Restricted to a
            // lone pass because the passes share one buffer: with 2+, skipping would leave one
            // pass drawing another's samples.  Same-size guarantees the draw stays in bounds;
            // the pixels are stale, which is the point.
            #[cfg(feature = "dev-profiler")]
            let skip = crate::profiler::ablating_upload()
                && self.passes.len() == 1
                && view.last_len == total;
            #[cfg(not(feature = "dev-profiler"))]
            let skip = false;
            if !skip {
                for (p, s) in self.passes.iter().zip(&spans) {
                    if !p.verts.is_empty() {
                        queue.write_buffer(&view.verts, s.vert_base, bytemuck::cast_slice(&p.verts));
                    }
                }
            }
            #[cfg(feature = "dev-profiler")]
            if skip {
                crate::profiler::GPU_UPLOADS_SKIPPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            #[cfg(feature = "dev-profiler")]
            {
                view.last_len = total;
            }
        }

        // ── Per-channel uniforms: one strided record per (pass, channel).
        let n_params: usize = self.passes.iter().map(|p| p.chans.len()).sum();
        if n_params > 0 {
            let need = n_params as u64 * stride;
            if need > view.params_cap {
                let (buf, bind) = alloc_params(device, p_layout, need * 3 / 2, stride);
                view.params = buf;
                view.p_bind = bind;
                view.params_cap = need * 3 / 2;
            }
            let mut blob = vec![0u8; (n_params as u64 * stride) as usize];
            for (p, s) in self.passes.iter().zip(&spans) {
                for (i, ch) in p.chans.iter().enumerate() {
                    let rec = ChanParams { color: p.color, rg: [ch.offset, ch.gain, 0.0, 0.0] };
                    let at = (s.param0 + i) as u64 * stride;
                    blob[at as usize..at as usize + std::mem::size_of::<ChanParams>()]
                        .copy_from_slice(bytemuck::bytes_of(&rec));
                }
            }
            queue.write_buffer(&view.params, 0, &blob);
        }

        Vec::new()
    }

    fn paint(
        &self,
        _info:     egui::PaintCallbackInfo,
        pass:      &mut wgpu::RenderPass<'static>,
        resources: &egui_wgpu::CallbackResources,
    ) {
        // Viewport and scissor are already set to this callback's rect by egui-wgpu, and the
        // uniforms were written in `prepare` — all that's left is binding and drawing.
        let Some(res) = resources.get::<TraceRes>() else { return };
        let Some(view) = res.views.get(&self.key) else { return };

        pass.set_pipeline(&res.pipeline);
        pass.set_bind_group(0, &view.g_bind, &[]);
        pass.set_vertex_buffer(0, res.quad.slice(..));

        let spans = spans(&self.passes);
        let point = POINT_BYTES as u64;
        for (p, s) in self.passes.iter().zip(&spans) {
            if p.verts.is_empty() {
                continue;
            }
            for (i, ch) in p.chans.iter().enumerate() {
                let segments = ch.count - 1;
                if segments < 1 {
                    continue;
                }
                let segments = segments as u64;
                // The two endpoint attributes are the same buffer one point apart, sliced to
                // exactly the instances this draw reads.
                let b0 = s.vert_base + ch.first as u64 * point;
                let b1 = b0 + point;
                pass.set_vertex_buffer(1, view.verts.slice(b0..b0 + segments * point));
                pass.set_vertex_buffer(2, view.verts.slice(b1..b1 + segments * point));
                pass.set_bind_group(1, &view.p_bind, &[((s.param0 + i) as u64 * res.stride) as u32]);
                pass.draw(0..4, 0..segments as u32);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{param_stride, spans, ChanParams, Globals, PassSpan};
    use crate::ui::trace::{Chan, Pass};

    fn pass(n_pts: usize, n_ch: usize) -> Pass {
        Pass {
            color: [0.0; 4],
            verts: vec![0.0; n_pts * 2],
            chans: (0..n_ch).map(|_| Chan { first: 0, count: 2, offset: 0.0, gain: 1.0 }).collect(),
        }
    }

    #[test]
    fn spans_pack_passes_back_to_back() {
        let ps = [pass(3, 2), pass(5, 1), pass(0, 0)];
        let s = spans(&ps);
        assert_eq!(s[0], PassSpan { vert_base: 0, param0: 0 });
        // 3 points × 2 floats × 4 bytes = 24, and the first pass owns parameter records 0..2.
        assert_eq!(s[1], PassSpan { vert_base: 24, param0: 2 });
        assert_eq!(s[2], PassSpan { vert_base: 24 + 40, param0: 3 });
    }

    #[test]
    fn every_span_is_point_aligned() {
        // A vertex-buffer offset that isn't a whole number of points would shear every
        // channel's samples by half a point.
        let ps = [pass(7, 1), pass(3, 1), pass(11, 1)];
        for s in spans(&ps) {
            assert_eq!(s.vert_base % super::POINT_BYTES as u64, 0, "{s:?}");
        }
    }

    #[test]
    fn param_stride_rounds_up_to_the_alignment() {
        // wgpu rejects a dynamic offset that isn't a multiple of the device's granularity, so
        // records are spaced out even though `ChanParams` is only 32 bytes.
        assert_eq!(param_stride(32, 256), 256);
        assert_eq!(param_stride(32, 32), 32);
        assert_eq!(param_stride(300, 256), 512);
        // A device reporting no alignment requirement must not divide by zero.
        assert_eq!(param_stride(32, 0), 32);
    }

    #[test]
    fn uniform_structs_match_the_wgsl_layout() {
        // Both are packed as whole `vec4`s, so their sizes must stay 16-byte multiples — WGSL
        // would otherwise place the fields somewhere the Rust side isn't writing.
        assert_eq!(std::mem::size_of::<Globals>(), 48);
        assert_eq!(std::mem::size_of::<ChanParams>(), 32);
        assert_eq!(std::mem::size_of::<Globals>() % 16, 0);
        assert_eq!(std::mem::size_of::<ChanParams>() % 16, 0);
    }
}
