//! Decoded-view plumbing: the shared model re-exported from `phasic-core`, plus the live
//! ingest this app keeps.
//!
//! `PlotCache`, the assembly path and the scale ladder live in `phasic-core`; the glob below
//! preserves every `crate::data::…` path.  `live` and `scope` are LSL-facing and stay here.

pub use phasic_core::data::*;

pub mod live;
pub mod scope;

pub use scope::SweepScope;
