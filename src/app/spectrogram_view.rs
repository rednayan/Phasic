//! A spectrogram pane: a time × frequency power heat-map of one channel.
//!
//! Like the other analysis panes it targets a `Document` by id and owns no
//! viewport.  The heavy part — a Short-Time Fourier power grid over the whole
//! recording for the selected channel — is computed in the background and cached
//! on the `Document` as [`SpectrogramData`] (see `Document::ensure_spectrogram`),
//! bounded to a fixed number of uniformly-spaced time columns so cost doesn't grow
//! with file length.  The pane turns that grid into a texture and draws it in an
//! `egui_plot` image (zoom / pan / fit), plus a colour bar.

use crate::dsp::FilterSpec;
use crate::montage::MontageSpec;

/// Estimator used for each time column of the spectrogram.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(crate) enum SpectrogramMethod {
    /// Single-taper Hann Welch STFT (fast classic baseline).
    #[default]
    Welch,
    /// Multitaper DPSS (Prerau et al. 2017; NW = 3 → 5 Slepian tapers, Thomson
    /// adaptive weighting) — sharper oscillatory tracks with lower variance.
    Multitaper,
    /// Adaptive Fractional Superlets (Moca et al., *Nature Communications* 2021) —
    /// time-frequency super-resolution for brief bursts (spindles, gamma, ripples).
    Superlet,
}

impl SpectrogramMethod {
    pub(crate) fn label(self) -> &'static str {
        match self {
            SpectrogramMethod::Welch      => "Welch STFT",
            SpectrogramMethod::Multitaper => "Multitaper",
            SpectrogramMethod::Superlet   => "Superlet",
        }
    }
}

/// A computed spectrogram for one channel: a row-major `n_time × n_freq` grid of
/// power (µV²/Hz), plus the frequency axis.  `power[t * n_freq + f]` is the power
/// in time column `t` at frequency `freqs[f]`.  Columns are uniform across
/// `0..duration_s`, so the renderer places them from the duration alone.
pub(crate) struct SpectrogramData {
    /// Frequency-bin centres (Hz), 0 … Nyquist.
    pub(crate) freqs:        Vec<f64>,
    /// Row-major power grid, `n_time * n_freq` long (µV²/Hz).
    pub(crate) power:        Vec<f32>,
    pub(crate) n_time:       usize,
    pub(crate) n_freq:       usize,
    /// Which displayed-channel index this grid is for.
    pub(crate) channel:      usize,
    /// Estimator that produced this grid.
    pub(crate) method:       SpectrogramMethod,
    /// Analysis window length (s) used per column (for Welch / Multitaper).
    pub(crate) win_s:        f64,
    pub(crate) duration_s:   f64,
}

/// The inputs that determine a spectrogram: the selected channel plus the same
/// filter / montage / projection that shape every analysis view.  A change in any
/// of these invalidates the cached grid.
#[derive(Clone, PartialEq)]
pub(crate) struct SpectrogramKey {
    pub(crate) channel:      usize,
    pub(crate) method:       SpectrogramMethod,
    pub(crate) win_ms:       u32,
    pub(crate) filters:      Vec<FilterSpec>,
    pub(crate) filter_scope: crate::dsp::FilterScope,
    pub(crate) montage:      Option<MontageSpec>,
    pub(crate) interp:       Option<crate::interp::InterpSpec>,
    /// ICA artifact-rejection spec; rebuilds the grid when the rejected set changes.
    pub(crate) ica:          Option<crate::ica::IcaSpec>,
    pub(crate) proj:         Option<Vec<(usize, String)>>,
    pub(crate) ch_kinds_sig: u64,
}

/// A viewport-less pane rendering the spectrogram for `doc`.
pub(crate) struct SpectrogramView {
    /// The document this spectrogram visualises.
    pub(crate) doc:         super::DocId,
    /// Selected displayed-channel index (into the projected / montage channel set).
    pub(crate) channel:     usize,
    /// Estimator (Welch STFT vs Multitaper DPSS vs Superlet).
    pub(crate) method:      SpectrogramMethod,
    /// Per-column analysis window length (s) for Welch / Multitaper.
    pub(crate) win_s:       f64,
    /// Logarithmic (dB) vs linear power for the colour scale.
    pub(crate) log:         bool,
    /// Upper frequency shown (Hz); the colour grid is clipped to this.
    pub(crate) fmax:        f64,
    /// A one-shot navigation from the toolbar's zoom/pan/fit buttons.
    pub(crate) pending_nav: Option<crate::ui::plotnav::Nav>,
    /// Cached GPU texture of the current grid + display options, rebuilt when the
    /// data or the colour-affecting options change.
    pub(crate) texture:     Option<eframe::egui::TextureHandle>,
    /// Signature the `texture` was built for: `(data_ptr, channel, log, fmax_bits)`.
    /// A mismatch triggers a rebuild.
    pub(crate) tex_for:     Option<(usize, usize, bool, u64)>,
    /// Display-value range `(vmin, vmax)` of the built texture, for the colour bar.
    pub(crate) tex_range:   (f32, f32),
    /// Exact frequency extent `(f_lo, f_hi)` (Hz) covered by the built texture.
    pub(crate) tex_freq_range: (f64, f64),
}

impl SpectrogramView {
    pub(crate) fn new(doc: super::DocId) -> Self {
        Self {
            doc,
            channel:     0,
            method:      SpectrogramMethod::Multitaper,
            win_s:       2.0,
            log:         true,
            fmax:        45.0,
            pending_nav: None,
            texture:     None,
            tex_for:     None,
            tex_range:   (0.0, 1.0),
            tex_freq_range: (0.0, 45.0),
        }
    }

    /// Frequency-range presets offered in the control bar.
    pub(crate) const FMAX_CHOICES: [f64; 4] = [30.0, 45.0, 60.0, 100.0];
    /// Analysis window presets (s) for Welch STFT and Multitaper.
    pub(crate) const WIN_CHOICES:  [f64; 3] = [1.0, 2.0, 4.0];
}
