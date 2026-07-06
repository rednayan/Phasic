//! Cached bad-channel detection results for a document.
//!
//! Detection runs on the *source* channels (raw + the active filters only — no
//! montage or interpolation), because channel badness is a property of the
//! physical electrode.  The metrics are computed in the background, mirroring the
//! spectrum/spectrogram caches, and drive the review UI where the user confirms
//! which channels to spline-interpolate.

use crate::dsp::FilterSpec;
use crate::interp::detect::ChannelMetrics;

/// The processing signature that determines detection: only the filter chain
/// (montage/interpolation/projection don't change per-electrode badness).
#[derive(Clone, PartialEq)]
pub(crate) struct BadChanKey {
    pub(crate) filters: Vec<FilterSpec>,
}

/// Per-source-channel quality metrics from a completed detection pass.
pub(crate) struct BadChanData {
    pub(crate) metrics: Vec<ChannelMetrics>,
}
