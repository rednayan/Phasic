//! A spectrum pane: a Welch-PSD line-plot of one document's channels.
//!
//! Like `TopoView`, it targets a `Document` by id and has no viewport of its own.
//! It has two data scopes:
//!
//! * **Whole recording** (default) — a stable Welch average over the entire file,
//!   computed once in the background (`Document::ensure_spectrum`) and cached as
//!   [`SpectrumData`] on the document, recomputed only when the processing that
//!   shapes the spectrum (filters / montage / channel projection) changes.  This
//!   doesn't move as you pan/zoom, and averages many segments for a low-variance
//!   estimate.
//! * **Current view** — the PSD of just the visible, zoomed-in window (read from
//!   the plot pane's decoded cache).  Useful for deliberately inspecting one
//!   segment, at the cost of a noisier, view-dependent curve.

use crate::dsp::{AperiodicMode, FilterSpec, Psd, SpecParamResult, SpectrumMethod};
use crate::montage::MontageSpec;

/// Which slice of the recording the spectrum is estimated over.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum SpectrumScope {
    /// The entire recording (stable, background-computed, cached).
    WholeRecording,
    /// Only the currently-visible plot window (noisier, follows pan/zoom).
    CurrentView,
    /// A live recording's recent trailing window, refreshed on a throttle so the
    /// spectrum tracks the incoming signal.  Live documents default to this.
    LiveRolling,
}

impl SpectrumScope {
    pub(crate) fn label(self) -> &'static str {
        match self {
            SpectrumScope::WholeRecording => "Whole recording",
            SpectrumScope::CurrentView    => "Current view",
            SpectrumScope::LiveRolling    => "Live (recent)",
        }
    }
}

/// The whole-recording PSD result: one Welch spectrum per displayed channel (in
/// projection order, with display names).  Each [`Psd`] carries its own frequency
/// axis.  Cached on the `Document` and shared (`Arc`) into every spectrum pane.
pub(crate) struct SpectrumData {
    pub(crate) method:   SpectrumMethod,
    pub(crate) channels: Vec<(String, Psd)>,
}

/// The processing inputs that determine the whole-recording PSD.  When any of
/// these change the cached spectrum is stale and gets recomputed; annotations,
/// crops, and viewport (which don't affect the full-file spectrum) are excluded
/// so it isn't rebuilt needlessly.
#[derive(Clone, PartialEq)]
pub(crate) struct SpectrumKey {
    pub(crate) filters:      Vec<FilterSpec>,
    pub(crate) filter_scope: crate::dsp::FilterScope,
    pub(crate) montage: Option<MontageSpec>,
    /// Bad-channel interpolation spec; changes the reconstructed samples, so the
    /// PSD must rebuild when it changes.
    pub(crate) interp:  Option<crate::interp::InterpSpec>,
    /// ICA artifact-rejection spec; cleaning the signal changes the PSD, so it
    /// must rebuild when the rejected set changes.
    pub(crate) ica:     Option<crate::ica::IcaSpec>,
    /// The visible-channel projection `(source_index, display_name)`; `None` when
    /// a montage owns the channel set (matching the export pipeline).
    pub(crate) proj:         Option<Vec<(usize, String)>>,
    /// Channel-kind override signature (filter scoping / montage depend on it).
    pub(crate) ch_kinds_sig: u64,
    /// Welch PSD vs raw single-window magnitude — a different estimator produces a
    /// different spectrum, so switching it invalidates the cached whole-recording
    /// build.  A Band/RMS topomap always requests [`SpectrumMethod::Welch`].
    pub(crate) method:  SpectrumMethod,
}

/// A viewport-less pane rendering the PSD spectrum for `doc`.
pub(crate) struct SpectrumView {
    /// The document this spectrum visualises.
    pub(crate) doc:        super::DocId,
    /// Whole-recording (stable) vs current-view (segment) estimate.
    pub(crate) scope:      SpectrumScope,
    /// Welch PSD (smooth, averaged) vs raw single-window magnitude (sharp, noisy).
    pub(crate) method:     SpectrumMethod,
    /// Logarithmic (dB) vs linear power on the y-axis.
    pub(crate) log_y:      bool,
    /// Logarithmic vs linear frequency on the x-axis (Log Hz makes `1/f` a straight line).
    pub(crate) log_x:      bool,
    /// Scope displayed channels & Auto `1/f` mean to scalp EEG on mixed-modality files.
    pub(crate) eeg_only:   bool,
    /// Shade the canonical EEG bands (δ/θ/α/β/γ) behind the curves.
    pub(crate) show_bands: bool,
    /// Show the scrollable side channel legend beside the plot (on by default).
    pub(crate) show_legend: bool,
    /// Selected display-channel indices to display (`empty` = show all channels).
    pub(crate) selected_channels: Vec<usize>,
    /// Overlay FOOOF / `specparam` 1/f aperiodic fit + detected oscillatory peaks.
    pub(crate) show_specparam: bool,
    /// Aperiodic background model (`Fixed` 1/f vs `Knee`).
    pub(crate) ap_mode: AperiodicMode,
    /// Channel index to parameterize (`None` = mean across all displayed channels).
    pub(crate) fit_channel: Option<usize>,
    /// Cached `specparam` fit keyed by `(content_hash, result)` so pan/zoom/hover
    /// never refits on unchanged spectra.
    pub(crate) specparam_cache: Option<(u64, Option<SpecParamResult>)>,
    /// Initial upper frequency shown (Hz); the axis starts at 0..fmax and the
    /// user can zoom/pan past it.
    pub(crate) fmax:       f64,
    /// A one-shot navigation set by the toolbar's zoom/pan/fit buttons, consumed
    /// (and applied to the plot) on the next render.  Mouse gestures on the plot
    /// don't use this — `egui_plot` handles those directly.
    pub(crate) pending_nav: Option<crate::ui::plotnav::Nav>,
}

impl SpectrumView {
    pub(crate) fn new(doc: super::DocId) -> Self {
        Self {
            doc,
            scope:           SpectrumScope::WholeRecording,
            method:          SpectrumMethod::Welch,
            log_y:           true,
            log_x:           false,
            eeg_only:        true,
            show_bands:        true,
            show_legend:       true,
            selected_channels: Vec::new(),
            show_specparam:    false,
            ap_mode:         AperiodicMode::Fixed,
            fit_channel:     None,
            specparam_cache: None,
            fmax:            45.0,
            pending_nav:     None,
        }
    }

    /// Frequency-range presets offered in the control bar.
    pub(crate) const FMAX_CHOICES: [f64; 4] = [30.0, 45.0, 60.0, 100.0];
}
