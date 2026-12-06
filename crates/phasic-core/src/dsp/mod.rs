//! Pure DSP: filter specs and the compiled cascade, Welch PSD, normalization, resampling.
//!
//! No UI/IO dependencies — plain data + math, unit-tested in isolation.  `epoch`, `quality`
//! and `spread_windows` stayed in the app crate (analysis, not shared).

mod filter;
mod resample;
pub mod dejitter;
pub mod detrend;
pub mod multitaper;
pub mod normalize;
pub mod specparam;
pub mod spectrum;
pub mod superlet;
pub mod zapline;

pub use detrend::DetrendMode;
pub use filter::{band_preset, band_preset_mains, eeg_preset, eeg_preset_mains, FilterChain, FilterKind, FilterScope, FilterSpec, FilterState, EEG_PRESET_BAND};
pub use multitaper::{
    multitaper, multitaper_segmented, DpssTapers, MultitaperScratch, MultitaperWeighting,
    DEFAULT_NW, DEFAULT_SPECTRO_NW,
};
pub use normalize::Normalize;
pub use resample::{resample, resample_poly, resample_with, resampled_len, resampled_len_with,
                   ResampleMethod};
pub use specparam::{AperiodicMode, AperiodicParams, PeakParams, SpecParamConfig, SpecParamResult};
pub use spectrum::{default_nperseg, default_nperseg_for_fs, magnitude_spectrum, welch, Psd, SpectrumMethod};
pub use superlet::{superlet_column, superlet_transform, SuperletBank, SuperletConfig};
pub use zapline::{zapline_clean, zapline_clean_with_cancel, zapline_clean_with_progress, ZapLineConfig, ZapLineReport};
