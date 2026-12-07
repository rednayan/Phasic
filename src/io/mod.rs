//! Readers: the shared contract re-exported from `phasic-core`, plus the desktop-only ones.
//!
//! `SignalSource`, the processed decode path, the export types and the BDF/EDF reader live in
//! `phasic-core`; the glob below preserves every `crate::io::…` path.  BIDS folders, LSL
//! sockets, audio and the corpus generator are desktop-only and stay here, as does `xdf` until
//! web-plan Phase 4.

pub use phasic_core::io::*;

pub mod bake;
pub mod audio;
pub mod bids;
pub mod brainvision;
pub mod svg_export;
#[cfg(feature = "dev-profiler")]
pub mod corpus;
pub mod lsl;
pub mod mem;
pub mod writer;
pub mod xdf;

/// The `io → infer` edge, kept **out** of `phasic-core` and expressed as an extension trait.
///
/// `ExportData` itself is core — it only needs `dsp::{normalize, resample, FilterChain}` and
/// `montage` — but borrowing its channels as inference input pulls in `infer`, which is
/// app-only.  A local trait implemented for a foreign type keeps that edge on this side of the
/// crate boundary without making `phasic-core` know inference exists.
#[cfg(feature = "onnx")]
pub trait ChannelRefs {
    /// Borrow these channels as the pure inference layer's input.
    ///
    /// The caller still has to supply [`Applied`](crate::infer::tensorize::Applied) when
    /// building the [`Recording`](crate::infer::Recording) — an `ExportData` cannot know which
    /// preprocessing its samples already went through.
    fn channel_refs(&self) -> Vec<crate::infer::ChannelRef<'_>>;

    /// Borrow these channels using caller-supplied measured 3D electrode positions (falling
    /// back to standard 10-20 lookup when an entry is `None`).
    fn channel_refs_with_positions(&self, positions: &[Option<[f32; 3]>])
        -> Vec<crate::infer::ChannelRef<'_>>;
}

#[cfg(feature = "onnx")]
impl ChannelRefs for ExportData {
    fn channel_refs(&self) -> Vec<crate::infer::ChannelRef<'_>> {
        self.channels.iter().map(|ch| crate::infer::ChannelRef {
            name:          &ch.name,
            kind:          ch.kind,
            unit:          &ch.unit,
            unit_declared: !ch.unit.trim().is_empty(),
            pos:           crate::topo::lookup(&ch.name).map(|e| e.pos3),
            samples:       &ch.samples,
        }).collect()
    }

    fn channel_refs_with_positions(&self, positions: &[Option<[f32; 3]>])
        -> Vec<crate::infer::ChannelRef<'_>>
    {
        self.channels.iter().enumerate().map(|(i, ch)| crate::infer::ChannelRef {
            name:          &ch.name,
            kind:          ch.kind,
            unit:          &ch.unit,
            unit_declared: !ch.unit.trim().is_empty(),
            pos:           positions.get(i).copied().flatten()
                               .or_else(|| crate::topo::lookup(&ch.name).map(|e| e.pos3)),
            samples:       &ch.samples,
        }).collect()
    }
}
