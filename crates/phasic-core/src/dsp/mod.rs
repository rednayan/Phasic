//! Pure DSP: filter specs and the compiled cascade, Welch PSD, normalization, resampling.
//!
//! No UI/IO dependencies — plain data + math, unit-tested in isolation.  `epoch`, `quality`
//! and `spread_windows` stayed in the app crate (analysis, not shared); `dejitter` joins at
//! web-plan Phase 4 with XDF.

mod filter;
mod resample;
pub mod normalize;
pub mod spectrum;

pub use filter::{FilterChain, FilterKind, FilterSpec, FilterState};
pub use normalize::Normalize;
pub use resample::{resample, resample_poly, resample_with, resampled_len, resampled_len_with,
                   ResampleMethod};
pub use spectrum::{default_nperseg, magnitude_spectrum, welch, Psd, SpectrumMethod};
