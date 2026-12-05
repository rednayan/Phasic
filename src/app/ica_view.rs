//! An ICA review pane: the independent-component decomposition of a document,
//! shown as a grid of component scalp maps with a selected component's time
//! course and spectrum, and per-component reject toggles.
//!
//! Like the other analysis panes it targets a `Document` by id and owns no
//! viewport.  The heavy part — assembling a bounded sample of the (montaged /
//! filtered / interpolated) display channels and running FastICA on it — is
//! computed in the background and cached on the `Document` as [`IcaData`] (see
//! `Document::ensure_ica`).  Rejecting components commits an
//! [`crate::ica::IcaSpec`] into `Edits`, whose compiled reconstruction cleans the
//! signal everywhere (plot, spectrum, export) via the same channel-remap
//! machinery as a montage.

use std::sync::Arc;
use crate::dsp::{FilterSpec, Psd};
use crate::ica::IcaModel;
use crate::montage::MontageSpec;

/// A finished ICA decomposition plus the per-component previews the pane draws:
/// each component's activation time course over a short contiguous window, its
/// Welch PSD, and the fraction of scalp variance it accounts for (for ordering /
/// labelling).  Maps are read straight off `model.mixing` columns.
pub(crate) struct IcaData {
    pub(crate) model:         Arc<IcaModel>,
    /// Time axis (s) of the activation previews.
    pub(crate) times:         Vec<f64>,
    /// Per-component activation over the preview window (`times`-aligned).
    pub(crate) activations:   Vec<Vec<f64>>,
    /// Per-component Welch PSD of the activation (averaged across fit windows).
    pub(crate) spectra:       Vec<Psd>,
    /// Per-component fraction of total EEG scalp variance (0..1), for labelling.
    pub(crate) var_explained: Vec<f64>,
    /// Per-component canonical biophysical artifact scores.
    pub(crate) scores:        Vec<crate::ica::classify::IcScore>,
    /// Solver that produced this decomposition.
    pub(crate) method:        crate::ica::IcaMethod,
    /// Whether an internal 1.0 Hz high-pass filter was applied to the fit copy
    /// (Winkler et al. 2015) because the active filter chain lacked ≥0.8 Hz HP.
    pub(crate) hp_applied:    bool,
    /// Whether the solver converged within `tol` before hitting `max_iter`.
    pub(crate) converged:     bool,
    /// Number of iterations executed by the solver.
    pub(crate) n_iter:        usize,
    /// Retained PCA rank after canonical singular-value truncation.
    pub(crate) pca_rank:      usize,
    /// Fraction of total EEG variance captured by the retained PCA subspace.
    pub(crate) pca_var_frac:  f64,
    /// Number of time samples fed to the ICA solver.
    pub(crate) n_fit_samples: usize,
}

/// The inputs that determine an ICA fit: the same filter / montage / interp /
/// projection that shape every analysis view, plus the fit parameters.  The
/// rejected-component set is *not* part of the key — rejection reuses the same
/// decomposition and needs no refit.
#[derive(Clone, PartialEq)]
pub(crate) struct IcaKey {
    pub(crate) filters:      Vec<FilterSpec>,
    pub(crate) filter_scope: crate::dsp::FilterScope,
    pub(crate) montage:      Option<MontageSpec>,
    pub(crate) interp:       Option<crate::interp::InterpSpec>,
    pub(crate) proj:         Option<Vec<(usize, String)>>,
    /// PCA dimensionality cap (`None` = full channel count, `Some(m)` = top-`m` PCA subspace).
    pub(crate) n_components: Option<usize>,
    /// Selected ICA solver (FastICA or Extended Infomax).
    pub(crate) method:       crate::ica::IcaMethod,
    /// Channel-kind override signature (EEG scoping and external EOG/ECG refs depend on it).
    pub(crate) ch_kinds_sig: u64,
    /// Mains frequency (tenths of Hz, e.g. 500 or 600) for line-noise IC classification.
    pub(crate) mains_hz_x10: u32,
    /// Solver max iterations + seed — part of the reproducibility signature.
    pub(crate) max_iter:     usize,
    pub(crate) seed:         u64,
}

/// A viewport-less pane rendering the ICA components for `doc`.
pub(crate) struct IcaView {
    /// The document this decomposition visualises.
    pub(crate) doc:          super::DocId,
    /// Selected component (its time course + spectrum are shown); auto-selects
    /// `Some(0)` (highest scalp variance) once the model is ready.
    pub(crate) selected:     Option<usize>,
    /// Requested PCA component cap (`Some(20)` default — matches MNE's standard
    /// tutorial cap on high-density EEG; `None` = all channels).
    pub(crate) n_components: Option<usize>,
    /// ICA algorithm used to fit the decomposition.
    pub(crate) method:       crate::ica::IcaMethod,
    /// Component PSD range: `false` = EEG focus (`0–60 Hz`), `true` = full Nyquist.
    pub(crate) psd_full:     bool,
}

impl IcaView {
    pub(crate) fn new(doc: super::DocId) -> Self {
        Self {
            doc,
            selected: None,
            n_components: Some(20),
            method: crate::ica::IcaMethod::FastIca,
            psd_full: false,
        }
    }
}
