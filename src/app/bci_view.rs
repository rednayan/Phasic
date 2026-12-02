//! BCI pane state: hosts both **Phase Tracker (ecHT)** and **Riemannian
//! Decoder (MDM / TSM + Shrinkage LDA with EA / RPA)** in one analysis pane.
//!
//! - **Phase Tracker** runs instantaneously on the currently visible plot
//!   window (both recorded files and live LSL streams) with zero background
//!   latency.
//! - **Riemannian Decoder** slices peri-event epochs for the chosen event
//!   classes off-thread via `Document::ensure_bci`, runs leakage-free
//!   stratified K-fold cross-validation (`phasic_core::bci::cross_validate`),
//!   and scores a sliding-window class-probability timeline across the file.

use crate::bci::{BciAlignKind, BciDecoderKind, CvReport};
use crate::dsp::FilterSpec;
use crate::montage::MontageSpec;

/// Which BCI sub-view is shown inside `Pane::Bci`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BciTab {
    /// Real-time causal Endpoint-Corrected Hilbert Transform (Schreglmann 2021).
    PhaseTracker,
    /// Riemannian MDM / TSM+LDA classifier + EA / RPA alignment (Barachant 2012/2013).
    Decoder,
}

/// Cached output of a background Riemannian BCI evaluation + timeline pass.
pub(crate) struct BciData {
    /// Human-readable event names corresponding to class indices `0..K`.
    pub(crate) class_names:    Vec<String>,
    /// Leakage-free stratified K-fold CV report (accuracy, balanced accuracy, confusion).
    pub(crate) report:         CvReport,
    /// Sliding-window timeline timestamps (seconds from file start).
    pub(crate) timeline_t:     Vec<f64>,
    /// Per-class posterior probabilities along `timeline_t`: `probs[cls][i] ∈ [0, 1]`.
    pub(crate) timeline_probs: Vec<Vec<f64>>,
    /// Event onsets per class for overlaying markers on the probability timeline.
    pub(crate) event_onsets:   Vec<Vec<f64>>,
    /// Number of scalp-EEG channels used to build SPD covariances.
    pub(crate) n_channels:     usize,
    /// Total epochs included across selected classes.
    pub(crate) n_epochs:       usize,
}

/// Cache key for `Document::bci`: any change to classes, decoder, alignment,
/// window, folds, or upstream signal processing triggers a background rebuild.
#[derive(Clone, PartialEq)]
pub(crate) struct BciKey {
    /// Selected event labels (sorted, ≥ 2 classes).
    pub(crate) classes:  Vec<String>,
    /// Matching `(class_idx, onset_s)` pairs so annotation edits invalidate.
    pub(crate) events:   Vec<(usize, f64)>,
    pub(crate) decoder:  BciDecoderKind,
    pub(crate) align:    BciAlignKind,
    pub(crate) pre_s:    f64,
    pub(crate) post_s:   f64,
    pub(crate) n_folds:  usize,
    pub(crate) filters:  Vec<FilterSpec>,
    pub(crate) montage:  Option<MontageSpec>,
    pub(crate) interp:   Option<crate::interp::InterpSpec>,
    pub(crate) ica:      Option<crate::ica::IcaSpec>,
    pub(crate) proj:     Option<Vec<(usize, String)>>,
}

/// Viewport-less BCI pane targeting `doc`.
pub(crate) struct BciView {
    pub(crate) doc:              super::DocId,
    pub(crate) tab:              BciTab,
    // ── Phase Tracker (ecHT) controls ─────────────────────────────────────────
    /// Selected display-channel index (`None` → auto-pick occipital/central EEG).
    pub(crate) phase_ch:         Option<usize>,
    /// Bandpass edges (Hz) for causal ecHT (default 8.0–12.5 Hz alpha).
    pub(crate) band_lo_hz:       f64,
    pub(crate) band_hi_hz:       f64,
    /// Target phase in degrees ∈ (−180, 180] for causal trigger detection.
    pub(crate) target_deg:       f64,
    /// Minimum amplitude threshold (in signal units, e.g. µV) to arm trigger.
    pub(crate) min_amp:          f64,
    /// Minimum refractory interval between consecutive triggers (s).
    pub(crate) refractory_s:     f64,
    // ── Riemannian Decoder controls ───────────────────────────────────────────
    pub(crate) decoder:          BciDecoderKind,
    pub(crate) align:            BciAlignKind,
    /// Event labels selected as classes (empty until auto-seeded from annotations).
    pub(crate) selected_classes: Vec<String>,
    /// Epoch window relative to event onset (s).
    pub(crate) pre_s:            f64,
    pub(crate) post_s:           f64,
    /// Number of stratified CV folds.
    pub(crate) n_folds:          usize,
    /// Optional one-shot plot navigation.
    pub(crate) pending_nav:      Option<crate::ui::plotnav::Nav>,
}

impl BciView {
    pub(crate) fn new(doc: super::DocId) -> Self {
        Self {
            doc,
            tab:              BciTab::PhaseTracker,
            phase_ch:         None,
            band_lo_hz:       8.0,
            band_hi_hz:       12.5,
            target_deg:       0.0,
            min_amp:          2.0,
            refractory_s:     0.08,
            decoder:          BciDecoderKind::TangentSpaceLda,
            align:            BciAlignKind::Euclidean,
            selected_classes: Vec::new(),
            pre_s:            0.0,
            post_s:           0.8,
            n_folds:          5,
            pending_nav:      None,
        }
    }
}
