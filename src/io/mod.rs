//! File and stream readers, and the export path.
//!
//! **Phase 1.1 layout** (web-plan): the `SignalSource` contract and the shared decode path live
//! in `source` — `phasic-core` content, re-exported below so every `crate::io::…` path callers
//! use is preserved.  `bdf` joins core at 1.4 and `xdf` at Phase 4.  Everything else here is
//! app-only: the desktop-only readers (BIDS folders, LSL sockets, audio, the corpus generator)
//! and the `io → infer` edge, which is expressed as the `ChannelRefs` extension trait rather
//! than a method — that one method was `ExportData`'s only reason not to be core.

// ── phasic-core ──────────────────────────────────────────────────────────────────────
mod source;
pub mod bdf;

// `decode_processed` is deliberately absent: it is reached only through
// `SignalSource::decode_view`'s default body, so it stays private to `source`.
pub(crate) use source::{decode_ram_fast, sample_range, view_timestamps, view_valid};

// ── app-only (stays behind at 1.4) ───────────────────────────────────────────────────
pub mod bake;
pub mod audio;
pub mod bids;
#[cfg(feature = "dev-profiler")]
pub mod corpus;
pub mod lsl;
pub mod mem;
pub mod writer;
pub mod xdf;

pub use source::{Annotation, BdfEncoding, ExportChannel, ExportData, FiniteSource, Normalize,
                 SignalSource};

/// The `io → infer` edge, kept **out** of `phasic-core` and expressed as an extension trait.
///
/// `ExportData` itself is core — it only needs `dsp::{normalize, resample, FilterChain}` and
/// `montage` — but borrowing its channels as inference input pulls in `infer`, which is
/// app-only.  A local trait implemented for a foreign type keeps that edge on this side of the
/// crate boundary without making `phasic-core` know inference exists.
pub trait ChannelRefs {
    /// Borrow these channels as the pure inference layer's input.
    ///
    /// The caller still has to supply [`Applied`](crate::infer::tensorize::Applied) when
    /// building the [`Recording`](crate::infer::Recording) — an `ExportData` cannot know which
    /// preprocessing its samples already went through.
    fn channel_refs(&self) -> Vec<crate::infer::ChannelRef<'_>>;
}

impl ChannelRefs for ExportData {
    fn channel_refs(&self) -> Vec<crate::infer::ChannelRef<'_>> {
        self.channels.iter().map(|ch| crate::infer::ChannelRef {
            name: &ch.name, kind: ch.kind, samples: &ch.samples,
        }).collect()
    }
}
