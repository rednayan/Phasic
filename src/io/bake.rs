//! The pure whole-signal export bake: turn a source + already-compiled processing
//! plans into a fully-baked [`ExportData`], ready for cropping + `writer::write`.
//!
//! This is the shared core of both the interactive export (`App::do_export`) and
//! the headless batch runner (`app::batch`), lifted out so the two can never drift.
//! It is UI/thread free — the callers own the file dialog, threading and crop/write
//! tail; here we only apply the fixed transform chain.
//!
//! Order (matches the on-screen decode): **ASR (overwrite raw) → interp → montage →
//! filter → resample → normalize → projection**.  Everything is whole-signal so it
//! runs before any crop seam.

use super::{ExportData, SignalSource};
use crate::dsp::{FilterChain, FilterSpec};
use crate::montage::MontageChannel;

/// Bake the full processing chain into an `ExportData`.
///
/// - `asr_channels` — cleaned per-channel samples (source order) to overwrite the
///   raw signal with, or `None` for no ASR.  Applied only where lengths match.
/// - `interp` / `montage` — compiled channel plans (each a `&[MontageChannel]`),
///   applied in that order (interpolation is channel-preserving, so it runs first).
/// - `filters` — the filter spec list, compiled here against the source rate.
/// - `resample_hz` / `normalize` — the `Preprocess` fields (passed raw so `io`
///   keeps no dependency on `app::edits`).
/// - `proj` — the visible-channel `(src, name)` projection (hide/reorder/rename);
///   skipped when a montage owns the channel set (caller passes `None` then).
#[allow(clippy::too_many_arguments)]
pub fn bake(
    source:       &dyn SignalSource,
    asr_channels: Option<&[Vec<f32>]>,
    interp:       Option<&[MontageChannel]>,
    montage:      Option<&[MontageChannel]>,
    filters:      &[FilterSpec],
    resample_hz:  Option<f32>,
    normalize:    bool,
    proj:         Option<&[(usize, String)]>,
) -> ExportData {
    let mut data = source.export();
    // Bake ASR cleaning first (it sits below everything): overwrite the raw samples
    // with the materialized cleaned signal, matching the decode path.
    if let Some(clean) = asr_channels {
        for (dst, src_ch) in data.channels.iter_mut().zip(clean) {
            if dst.samples.len() == src_ch.len() { dst.samples.clone_from(src_ch); }
        }
    }
    // Reconstruct bad channels (spherical-spline interpolation), then re-derive
    // channels (montage), then filter — all before any crop/projection so processing
    // never crosses a seam and matches the on-screen (zero-phase) view.  Interpolation
    // is channel-preserving so the montage's source indices still line up.  Montage
    // and filter commute; montage first is cheaper.
    if let Some(i) = interp  { data.apply_montage(i); }
    if let Some(m) = montage { data.apply_montage(m); }
    let chain = FilterChain::design(filters, source.sfreq());
    data.apply_filter(&chain);
    // Preprocessing on the full signal (before crop/projection): resample first — its
    // anti-alias low-pass composes with the filter above — then robust-normalize,
    // matching the DANCE minimal protocol.
    if let Some(hz) = resample_hz { data.resample(hz); }
    if normalize { data.normalize_robust(16.0); }
    if let Some(p) = proj { data = data.project_channels(p); }
    data
}
