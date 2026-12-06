//! Signal readers and the contract they implement.
//!
//! One trait every reader satisfies ([`SignalSource`]), the format-independent processed
//! decode behind it, and the BDF/EDF reader.  XDF joins at web-plan Phase 4; the desktop-only
//! readers (BIDS, LSL, audio, corpus) stay in the app crate.

mod source;
pub mod bdf;
pub mod xdf;

pub use source::{Annotation, BdfEncoding, ExportChannel, ExportData, FiniteSource, Normalize,
                 SignalSource, bdf_record_geometry};
// Reached from the app's own readers (`io/mem.rs`, `io/xdf/`) and live plumbing, so these are
// `pub` rather than crate-visible — the four names the crate boundary forced open.
pub use source::{decode_ram_fast, sample_range, view_timestamps, view_valid};
