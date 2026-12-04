//! Cached bad-channel detection results for a document.
//!
//! Detection runs on the *source* channels (raw + the active filters only — no
//! montage or interpolation), because channel badness is a property of the
//! physical electrode.  The metrics are computed in the background, mirroring the
//! spectrum/spectrogram caches, and drive the review UI where the user confirms
//! which channels to spline-interpolate.

use crate::dsp::FilterSpec;
use crate::interp::detect::ChannelMetrics;

/// The processing signature that determines detection: filter chain + scope,
/// manual channel-kind overrides (which control EEG scoping), and mains frequency.
#[derive(Clone, PartialEq)]
pub(crate) struct BadChanKey {
    pub(crate) filters:      Vec<FilterSpec>,
    pub(crate) filter_scope: crate::dsp::FilterScope,
    pub(crate) ch_kinds_sig: u64,
    pub(crate) line_hz_bits: u64,
}

/// Per-source-channel quality metrics from a completed detection pass.
pub(crate) struct BadChanData {
    pub(crate) metrics: Vec<ChannelMetrics>,
}
