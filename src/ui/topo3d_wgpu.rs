//! **wgpu** rendering of the 3D topomap's head mesh — the counterpart to `ui::topo3d_gl`.
//! The geometry, camera maths and electrode overlays live in `ui::topo3d`; this module only
//! turns a coloured mesh plus a pair of matrices into wgpu draw commands.
//!
//! Two things differ from the GL version, both forced by drawing inside egui's own render
//! pass (see `ui::gpu`):
//!
//! - **No depth clear.**  GL cleared the depth buffer inside the pane's scissor rect at the
//!   top of every paint.  wgpu cannot clear inside a pass — but it doesn't need to: egui-wgpu
//!   begins the pass with `LoadOp::Clear(1.0)` on depth and its own pipeline never writes
//!   depth, so the buffer is already clear and ours is the only geometry in it.  Several
//!   topomap panes are still safe: egui scissors each callback to its own rect.
//! - **Resources live in egui-wgpu's map, not in the pane.**  There is no `GlCell` to thread
//!   through the app; `HeadRes` below is created on first use and keyed per pane by
//!   `egui::Id`.

use eframe::egui;
use eframe::egui_wgpu::{self, wgpu};
use std::collections::HashMap;
use std::sync::Arc;

use super::gpu;

/// Vertex-shader uniforms.  `nrm` is a `mat3x3` on the shader side, whose columns WGSL
/// aligns to 16 bytes — so it is uploaded as three `vec4`s, not nine tight floats.  Getting
/// this wrong doesn't fail validation, it just lights the head with garbage normals.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Globals {
    mvp: [f32; 16],
    nrm: [[f32; 4]; 3],
}

impl Globals {
    fn new(mvp: &[f32; 16], nrm: &[f32; 9]) -> Self {
        Self {
            mvp: *mvp,
            nrm: [
                [nrm[0], nrm[1], nrm[2], 0.0],
                [nrm[3], nrm[4], nrm[5], 0.0],
                [nrm[6], nrm[7], nrm[8], 0.0],
            ],
        }
    }
}

const SHADER: &str = r#"
struct Globals {
    mvp: mat4x4<f32>,
    nrm: mat3x3<f32>,
};
@group(0) @binding(0) var<uniform> g: Globals;

struct VOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) col: vec3<f32>,
    @location(1) n:   vec3<f32>,
};

@vertex
fn vs(
    @location(0) pos:  vec3<f32>,
    @location(1) norm: vec3<f32>,
    @location(2) col:  vec3<f32>,
) -> VOut {
    var o: VOut;
    o.clip = g.mvp * vec4<f32>(pos, 1.0);
    o.n    = g.nrm * norm;
    o.col  = col;
    return o;
}

@fragment
fn fs(i: VOut) -> @location(0) vec4<f32> {
    // Head-on directional light in view space — the same 0.4 ambient + 0.6 diffuse the GL
    // shader uses, so both backends shade the scalp identically.
    let d = max(dot(normalize(i.n), vec3<f32>(0.0, 0.0, 1.0)), 0.0);
    return vec4<f32>(i.col * (0.4 + 0.6 * d), 1.0);
}
"#;

/// Submit the head-mesh paint callback to `painter`, drawing into `rect`.  `id` is the pane's
/// stable interaction id, which keys its per-pane colour/uniform buffers.
pub fn draw(
    painter: &egui::Painter,
    rect:    egui::Rect,
    id:      egui::Id,
    mesh:    Arc<crate::topo::Mesh3>,
    colors:  Vec<f32>,
    mvp:     [f32; 16],
    nrm:     [f32; 9],
) {
    let frame = painter.ctx().cumulative_pass_nr();
    painter.add(egui_wgpu::Callback::new_paint_callback(
        rect,
        HeadCallback { key: id.value(), frame, mesh, colors, globals: Globals::new(&mvp, &nrm) },
    ));
}

struct HeadCallback {
    key:     u64,
    frame:   u64,
    mesh:    Arc<crate::topo::Mesh3>,
    colors:  Vec<f32>,
    globals: Globals,
}

/// Everything the head mesh needs on the GPU: one pipeline and one copy of the (static)
/// mesh shared by every pane, plus the per-pane buffers that change each frame.
struct HeadRes {
    pipeline: wgpu::RenderPipeline,
    layout:   wgpu::BindGroupLayout,
    pos:      wgpu::Buffer,
    norm:     wgpu::Buffer,
    idx:      wgpu::Buffer,
    n_idx:    u32,
    /// Bytes one pane's colour buffer needs — three floats per mesh vertex.
    col_bytes: u64,
    panes:    HashMap<u64, PaneBufs>,
}

struct PaneBufs {
    colors:  wgpu::Buffer,
    globals: wgpu::Buffer,
    bind:    wgpu::BindGroup,
    /// Pass number this pane was last drawn in, for [`gpu::STALE_FRAMES`] eviction.
    seen:    u64,
}

impl HeadRes {
    fn new(device: &wgpu::Device, color_format: wgpu::TextureFormat, mesh: &crate::topo::Mesh3) -> Self {
        use wgpu::util::DeviceExt as _;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label:  Some("topo3d_shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label:   Some("topo3d_globals_layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding:    0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty:                 wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size:   None,
                },
                count: None,
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label:                Some("topo3d_pipeline_layout"),
            bind_group_layouts:   &[&layout],
            push_constant_ranges: &[],
        });
        // One `vec3` buffer per attribute, matching the GL layout: positions and normals are
        // static and shared; colours are per pane and rewritten every frame.
        const POS:  [wgpu::VertexAttribute; 1] = [wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 }];
        const NORM: [wgpu::VertexAttribute; 1] = [wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 1 }];
        const COL:  [wgpu::VertexAttribute; 1] = [wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 2 }];
        let vec3 = |attrs: &'static [wgpu::VertexAttribute]| wgpu::VertexBufferLayout {
            array_stride: (3 * std::mem::size_of::<f32>()) as u64,
            step_mode:    wgpu::VertexStepMode::Vertex,
            attributes:   attrs,
        };
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label:  Some("topo3d_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module:              &shader,
                entry_point:         "vs",
                buffers:             &[vec3(&POS), vec3(&NORM), vec3(&COL)],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module:      &shader,
                entry_point: "fs",
                targets:     &[Some(wgpu::ColorTargetState {
                    format:     color_format,
                    // Opaque: the scalp replaces whatever the pane background painted, which
                    // is what the GL path did by simply never enabling blending.
                    blend:      None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology:    wgpu::PrimitiveTopology::TriangleList,
                // The asset's winding isn't guaranteed, and the head is closed anyway — the
                // depth test does the hiding, so culling would only risk dropping faces.
                cull_mode:   None,
                ..Default::default()
            },
            depth_stencil: Some(gpu::depth_write()),
            multisample:   wgpu::MultisampleState { count: gpu::SAMPLES, ..Default::default() },
            multiview:     None,
            cache:         None,
        });

        let flat = |v: &[[f32; 3]]| -> Vec<f32> { v.iter().flat_map(|p| *p).collect() };
        let pos = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label:    Some("topo3d_pos"),
            contents: bytemuck::cast_slice(&flat(&mesh.pos)),
            usage:    wgpu::BufferUsages::VERTEX,
        });
        let norm = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label:    Some("topo3d_norm"),
            contents: bytemuck::cast_slice(&flat(&mesh.normal)),
            usage:    wgpu::BufferUsages::VERTEX,
        });
        let idx = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label:    Some("topo3d_idx"),
            contents: bytemuck::cast_slice(&mesh.idx),
            usage:    wgpu::BufferUsages::INDEX,
        });

        Self {
            pipeline,
            layout,
            pos,
            norm,
            idx,
            n_idx:     mesh.idx.len() as u32,
            col_bytes: (mesh.pos.len() * 3 * std::mem::size_of::<f32>()) as u64,
            panes:     HashMap::new(),
        }
    }

    /// This pane's buffers, created on first sight.
    fn pane(&mut self, device: &wgpu::Device, key: u64) -> &PaneBufs {
        let (layout, col_bytes) = (&self.layout, self.col_bytes);
        self.panes.entry(key).or_insert_with(|| {
            let colors = device.create_buffer(&wgpu::BufferDescriptor {
                label:              Some("topo3d_colors"),
                size:               col_bytes,
                usage:              wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let globals = device.create_buffer(&wgpu::BufferDescriptor {
                label:              Some("topo3d_globals"),
                size:               std::mem::size_of::<Globals>() as u64,
                usage:              wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label:   Some("topo3d_globals_bind"),
                layout,
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: globals.as_entire_binding() }],
            });
            PaneBufs { colors, globals, bind, seen: 0 }
        })
    }
}

impl egui_wgpu::CallbackTrait for HeadCallback {
    fn prepare(
        &self,
        device:    &wgpu::Device,
        queue:     &wgpu::Queue,
        _screen:   &egui_wgpu::ScreenDescriptor,
        _encoder:  &mut wgpu::CommandEncoder,
        resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        // The colour format is only knowable from the `RenderState` (see `gpu::install`); with
        // no `Target` there is nothing valid to build a pipeline against, so skip the frame.
        let Some(&gpu::Target { color }) = resources.get::<gpu::Target>() else { return Vec::new() };
        if resources.get::<HeadRes>().is_none() {
            resources.insert(HeadRes::new(device, color, &self.mesh));
        }
        let Some(res) = resources.get_mut::<HeadRes>() else { return Vec::new() };
        // Drop panes that stopped drawing (closed or hidden tiles) before adding this one, so
        // a long session doesn't accumulate their buffers.
        let frame = self.frame;
        res.panes.retain(|_, p| frame.saturating_sub(p.seen) <= gpu::STALE_FRAMES);

        let bufs = res.pane(device, self.key);
        queue.write_buffer(&bufs.globals, 0, bytemuck::bytes_of(&self.globals));
        queue.write_buffer(&bufs.colors, 0, bytemuck::cast_slice(&self.colors));
        if let Some(p) = res.panes.get_mut(&self.key) {
            p.seen = frame;
        }
        Vec::new()
    }

    fn paint(
        &self,
        _info:     egui::PaintCallbackInfo,
        pass:      &mut wgpu::RenderPass<'static>,
        resources: &egui_wgpu::CallbackResources,
    ) {
        // Viewport and scissor are already set to this callback's rect by egui-wgpu.
        let Some(res) = resources.get::<HeadRes>() else { return };
        let Some(bufs) = res.panes.get(&self.key) else { return };
        pass.set_pipeline(&res.pipeline);
        pass.set_bind_group(0, &bufs.bind, &[]);
        pass.set_vertex_buffer(0, res.pos.slice(..));
        pass.set_vertex_buffer(1, res.norm.slice(..));
        pass.set_vertex_buffer(2, bufs.colors.slice(..));
        pass.set_index_buffer(res.idx.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..res.n_idx, 0, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::Globals;

    #[test]
    fn normal_matrix_is_padded_to_vec4_columns() {
        // WGSL aligns each `mat3x3` column to 16 bytes.  Uploading 9 tight floats would put
        // column 1 where the shader expects column 0's padding — silently wrong lighting.
        let nrm: [f32; 9] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let g = Globals::new(&[0.0; 16], &nrm);
        assert_eq!(g.nrm[0], [1.0, 2.0, 3.0, 0.0]);
        assert_eq!(g.nrm[1], [4.0, 5.0, 6.0, 0.0]);
        assert_eq!(g.nrm[2], [7.0, 8.0, 9.0, 0.0]);
    }

    #[test]
    fn globals_match_the_wgsl_layout() {
        // mat4x4 (64 B, align 16) + mat3x3 as three vec4s (48 B) = 112, already a multiple
        // of the struct's 16-byte alignment, so the shader needs no trailing padding.
        assert_eq!(std::mem::size_of::<Globals>(), 112);
        assert_eq!(std::mem::size_of::<Globals>() % 16, 0);
    }
}
