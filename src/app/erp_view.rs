//! An ERP pane: the event-related potential (evoked response) averaged over all
//! epochs time-locked to one event type.
//!
//! Like the other analysis panes it targets a `Document` by id and owns no
//! viewport.  The heavy part — slicing peri-event windows out of the recording,
//! baseline-correcting and averaging them — is computed in the background and
//! cached on the `Document` as [`ErpData`] (see `Document::ensure_erp`).  The
//! pane draws the resulting butterfly of channel waveforms in an interactive
//! `egui_plot` (zoom / pan / fit), optionally highlighting one channel and
//! overlaying the Global Field Power.
//!
//! Unlike the spectrum/spectrogram, an ERP depends on the *events*, so its cache
//! key includes the selected event label and the matching onsets — editing
//! annotations correctly invalidates it.

use crate::dsp::FilterSpec;
use crate::dsp::epoch::Erp;
use crate::montage::MontageSpec;

/// A computed ERP for one event type: the averaged waveforms plus the caption
/// facts the pane shows (which event, how many epochs, how many were repaired or
/// dropped by Autoreject / file bounds).
pub(crate) struct ErpData {
    pub(crate) erp:          Erp,
    /// The event label this ERP was averaged for.
    pub(crate) event:        String,
    /// Epochs whose window fell (partly) outside the recording and were skipped.
    pub(crate) n_dropped:    usize,
    /// Kept epochs that had ≥1 channel locally spline-repaired by Autoreject.
    pub(crate) n_repaired:   usize,
    /// Epochs rejected by Autoreject's cross-validated consensus rule.
    pub(crate) n_ar_dropped: usize,
    /// Whether this cached ERP was computed with Autoreject enabled.
    pub(crate) autoreject:   bool,
}

/// The inputs that determine an ERP: the event + epoch window on top of the same
/// filter / montage / interp / projection that shape every analysis view.  A
/// change in any of these — including editing the matching event onsets —
/// invalidates the cached average.
#[derive(Clone, PartialEq)]
pub(crate) struct ErpKey {
    /// Selected event label.
    pub(crate) event:      String,
    /// Onsets (s) of every matching event — so annotation edits invalidate.
    pub(crate) onsets:     Vec<f64>,
    pub(crate) pre_s:      f64,
    pub(crate) post_s:     f64,
    /// Baseline window `(lo_s, hi_s)` in relative seconds, or `None` = no
    /// baseline correction.
    pub(crate) baseline:   Option<(f64, f64)>,
    /// Whether local Autoreject (Jas et al. 2017) is enabled on epochs.
    pub(crate) autoreject: bool,
    pub(crate) filters:      Vec<FilterSpec>,
    pub(crate) filter_scope: crate::dsp::FilterScope,
    pub(crate) montage:    Option<MontageSpec>,
    pub(crate) interp:     Option<crate::interp::InterpSpec>,
    /// ICA artifact-rejection spec; cleaning changes the average, so it rebuilds
    /// when the rejected set changes.
    pub(crate) ica:        Option<crate::ica::IcaSpec>,
    pub(crate) proj:       Option<Vec<(usize, String)>>,
}

/// A viewport-less pane rendering the ERP for `doc`.
pub(crate) struct ErpView {
    /// The document this ERP visualises.
    pub(crate) doc:               super::DocId,
    /// Selected event label; `None` until first chosen (defaults to the most
    /// frequent label the first time the pane renders).
    pub(crate) event:             Option<String>,
    /// Display-channel indices to show; empty = all channels (butterfly).
    /// Selecting 1..N channels compares those channels cleanly (e.g. Fz/Cz/Pz).
    pub(crate) selected_channels: Vec<usize>,
    /// Show the scrollable right-hand channel-key legend beside the plot.
    pub(crate) show_legend:       bool,
    /// Shade per-channel ±SEM confidence bands when viewing a small channel subset.
    pub(crate) show_sem:          bool,
    /// Overlay the Global Field Power trace.
    pub(crate) show_gfp:          bool,
    /// Run Autoreject (cross-validated epoch rejection + local spherical-spline repair).
    pub(crate) autoreject:        bool,
    /// Epoch window start (s, relative to the event; negative = before).
    pub(crate) pre_s:             f64,
    /// Epoch window end (s, relative to the event).
    pub(crate) post_s:            f64,
    /// Baseline-correction window `(lo_s, hi_s)`; `None` = off.
    pub(crate) baseline:          Option<(f64, f64)>,
    /// Remembered baseline span when toggled off, so re-enabling restores it.
    pub(crate) last_baseline:     (f64, f64),
    /// A one-shot navigation from the toolbar's zoom/pan/fit buttons.
    pub(crate) pending_nav:       Option<crate::ui::plotnav::Nav>,
}

impl ErpView {
    pub(crate) fn new(doc: super::DocId) -> Self {
        Self {
            doc,
            event:             None,
            selected_channels: Vec::new(),
            show_legend:       true,
            show_sem:          true,
            show_gfp:          false,
            autoreject:        false,
            pre_s:             -0.2,
            post_s:            0.8,
            baseline:          Some((-0.2, 0.0)),
            last_baseline:     (-0.2, 0.0),
            pending_nav:       None,
        }
    }
}
