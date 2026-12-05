//! A topomap pane: a scalp heat-map of one document's channels at a query time.
//!
//! Like `PlotView`, it targets a `Document` by id; unlike it, it has no viewport
//! or decode pipeline — it reads the document's already-decoded per-channel values
//! (see `crate::topo`) and projects them onto the 10-20 head.  Its own state is
//! the chosen scalar (what the colour encodes) and the selected electrode.

/// What the topomap colour encodes.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum ScalarMode {
    /// Instantaneous voltage at the cursor time (signed, diverging colour).
    Instant,
    /// Root-mean-square amplitude over the decoded window (magnitude).
    Rms,
    /// Band-limited RMS amplitude over the decoded window (magnitude).
    Band,
}

impl ScalarMode {
    pub(crate) const ALL: [ScalarMode; 3] = [ScalarMode::Instant, ScalarMode::Rms, ScalarMode::Band];

    pub(crate) fn label(self) -> &'static str {
        match self {
            ScalarMode::Instant => "Instant µV",
            ScalarMode::Rms     => "RMS",
            ScalarMode::Band    => "Band power",
        }
    }

    /// Whether the scalar is signed (diverging colour map around 0) vs a
    /// non-negative magnitude (sequential map from 0).
    pub(crate) fn signed(self) -> bool {
        matches!(self, ScalarMode::Instant)
    }
}

/// A canonical EEG frequency band.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Band {
    Delta,
    Theta,
    Alpha,
    Beta,
    Gamma,
}

impl Band {
    pub(crate) const ALL: [Band; 5] = [Band::Delta, Band::Theta, Band::Alpha, Band::Beta, Band::Gamma];

    /// Pass-band edges (Hz).
    pub(crate) fn range(self) -> (f64, f64) {
        match self {
            Band::Delta => (1.0, 4.0),
            Band::Theta => (4.0, 8.0),
            Band::Alpha => (8.0, 13.0),
            Band::Beta  => (13.0, 30.0),
            Band::Gamma => (30.0, 45.0),
        }
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            Band::Delta => "δ 1–4 Hz",
            Band::Theta => "θ 4–8 Hz",
            Band::Alpha => "α 8–13 Hz",
            Band::Beta  => "β 13–30 Hz",
            Band::Gamma => "γ 30–45 Hz",
        }
    }

    /// Just the Greek symbol, for compact labels (e.g. spectrum band shading).
    pub(crate) fn symbol(self) -> &'static str {
        match self {
            Band::Delta => "δ",
            Band::Theta => "θ",
            Band::Alpha => "α",
            Band::Beta  => "β",
            Band::Gamma => "γ",
        }
    }
}

/// How Band-mode scalp values are scaled.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum BandScale {
    /// Band-limited RMS amplitude `√(∫ P(f) df)` in µV (or µV/m² under CSD).
    #[default]
    AmplitudeUv,
    /// Log band power `10·log₁₀(∫ P(f) df)` in dB µV².
    PowerDb,
    /// Relative band power `100 · P_band / P_{1–45 Hz}` in %.
    RelativePct,
}

impl BandScale {
    pub(crate) const ALL: [BandScale; 3] = [
        BandScale::AmplitudeUv, BandScale::PowerDb, BandScale::RelativePct,
    ];

    pub(crate) fn label(self) -> &'static str {
        match self {
            BandScale::AmplitudeUv => "µV RMS",
            BandScale::PowerDb     => "dB µV²",
            BandScale::RelativePct => "Rel %",
        }
    }
}

/// Whether the topomap renders the flattened 2D disc or the 3D head sphere.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Dim {
    D2,
    D3,
}

/// A viewport-less pane rendering the scalp topomap for `doc`.
pub(crate) struct TopoView {
    /// The document this topomap visualises.
    pub(crate) doc:      super::DocId,
    /// What the colour encodes.
    pub(crate) scalar:   ScalarMode,
    /// The band used when `scalar == Band`.
    pub(crate) band:        Band,
    /// Scaling for `scalar == Band` (µV RMS, dB µV², or Relative %).
    pub(crate) band_scale:  BandScale,
    /// For the aggregate modes (RMS / Band): whether the scalar is taken over the
    /// whole recording (stable, from the cached PSD) or the current plot window.
    /// Ignored for `Instant` (always a cursor-time snapshot).
    pub(crate) scope:       super::SpectrumScope,
    /// Selected electrode's channel index (into the cache), for the readout.
    pub(crate) selected:    Option<usize>,
    /// Show electrode text labels (`None` = auto: on for ≤ 32 electrodes, off for > 32).
    pub(crate) show_labels: Option<bool>,
    /// Subtract per-channel window mean in `Instant` mode (removes raw BioSemi DC offsets).
    pub(crate) ac_detrend:  bool,
    /// 2D disc vs 3D head.
    pub(crate) dim:         Dim,
    /// Orbit camera for the 3D view.
    pub(crate) cam:         crate::ui::topo3d::Camera,
    /// Whether the 3D head auto-rotates each frame.
    pub(crate) spin:        bool,
}

impl TopoView {
    pub(crate) fn new(doc: super::DocId) -> Self {
        Self {
            doc,
            scalar:      ScalarMode::Instant,
            band:        Band::Alpha,
            band_scale:  BandScale::AmplitudeUv,
            scope:       super::SpectrumScope::WholeRecording,
            selected:    None,
            show_labels: None,
            ac_detrend:  false,
            dim:         Dim::D3,
            cam:         crate::ui::topo3d::Camera::default(),
            spin:        false,
        }
    }
}
