//! Pure DSP: filter specs and the compiled cascade, Welch PSD, normalization, resampling.
//!
//! No UI/IO dependencies — plain data + math, unit-tested in isolation.  `epoch`, `quality`
//! and `spread_windows` stayed in the app crate (analysis, not shared).

mod filter;
mod resample;
pub mod dejitter;
pub mod normalize;
pub mod spectrum;

pub use filter::{eeg_preset, eeg_preset_mains, FilterChain, FilterKind, FilterSpec, FilterState, EEG_PRESET_BAND};
pub use normalize::Normalize;
pub use resample::{resample, resample_poly, resample_with, resampled_len, resampled_len_with,
                   ResampleMethod};
pub use spectrum::{default_nperseg, magnitude_spectrum, welch, Psd, SpectrumMethod};
