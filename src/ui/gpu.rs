//! Shared wgpu plumbing for the raw-GPU layers (`ui::plot_wgpu`, `ui::topo3d_wgpu`).
//!
//! Both draw *inside* egui's own render pass, via `egui_wgpu`'s paint callbacks.  That has
//! two consequences worth stating once, here, rather than rediscovering in each module:
//!
//! 1. **The pass's attachment formats are fixed by egui**, and a pipeline whose
//!    colour/depth state disagrees with them fails validation.  The colour format is only
//!    known once the surface exists, so [`install`] stashes it at startup ([`Target`]) and
//!    the layers build their pipelines lazily from it.
//! 2. **Every callback's `prepare` runs before any callback's `paint`.** So per-pane data
//!    (vertices, colours, matrices) cannot share one buffer across panes — the second
//!    pane's upload would land before the first pane's draw.  Both layers key their
//!    buffers by the pane's `egui::Id` and sweep the stale ones (see [`STALE_FRAMES`]).

use eframe::egui_wgpu;
use eframe::wgpu;

/// Depth bits requested of the window in `crate::run`.  Named here so the request and the
/// format the pipelines declare below can't drift apart (`depth_bits_match_the_format`).
pub const DEPTH_BITS: u8 = 24;

/// The depth format egui-wgpu's render pass is created with, given [`DEPTH_BITS`].  Every
/// pipeline drawing inside that pass must declare it — including the trace layer, which
/// doesn't depth-test at all but still has to match the attachment.
pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth24Plus;

/// egui-wgpu never asks for MSAA on the eframe path (`multisampling` defaults to 0, which
/// eframe raises to 1), so every pipeline is single-sampled.
pub const SAMPLES: u32 = 1;

/// How many frames a pane's buffers are kept after it was last drawn.  Closing a pane (or
/// tabbing away from it) simply stops touching its entry; this is what eventually frees it.
/// Generous on purpose — reallocating is far more expensive than a few idle buffers.
pub const STALE_FRAMES: u64 = 120;

/// The format of the colour attachment our pipelines render into.  Stashed in egui-wgpu's
/// callback-resource map at startup by [`install`], because it is only knowable from the
/// `RenderState` and the paint callbacks never see one.
pub struct Target {
    pub color: wgpu::TextureFormat,
}

/// Record the render target's colour format so the GPU layers can build pipelines against
/// it.  Call once from the eframe creation closure; a no-op on the OpenGL backend, which
/// never has a `RenderState`.
pub fn install(rs: &egui_wgpu::RenderState) {
    rs.renderer.write().callback_resources.insert(Target { color: rs.target_format });
}

/// Depth state for a pipeline that reads and writes depth (the 3D head mesh).
pub fn depth_write() -> wgpu::DepthStencilState {
    depth_state(true, wgpu::CompareFunction::Less)
}

/// Depth state for a pipeline that ignores depth but must still match the attachment
/// (the 2D trace layer) — exactly what egui's own pipeline declares.
pub fn depth_ignore() -> wgpu::DepthStencilState {
    depth_state(false, wgpu::CompareFunction::Always)
}

fn depth_state(write: bool, compare: wgpu::CompareFunction) -> wgpu::DepthStencilState {
    wgpu::DepthStencilState {
        format: DEPTH_FORMAT,
        depth_write_enabled: write,
        depth_compare: compare,
        stencil: wgpu::StencilState::default(),
        bias: wgpu::DepthBiasState::default(),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn depth_bits_match_the_format() {
        // `run()` asks for `DEPTH_BITS` and eframe maps that onto the pass's depth
        // attachment; our pipelines hard-code `DEPTH_FORMAT`.  If those two ever disagree,
        // every 3D draw fails pipeline validation at run time — so pin it here instead.
        assert_eq!(
            eframe::egui_wgpu::depth_format_from_bits(super::DEPTH_BITS, 0),
            Some(super::DEPTH_FORMAT),
        );
    }
}
