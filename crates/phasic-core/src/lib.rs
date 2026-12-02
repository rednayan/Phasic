//! `phasic-core` — the pure signal layers, shared by the desktop shell (the `phasic` crate in
//! this repo) and, via wasm, by the web viewer in `phasic-web`.
//!
//! **No UI, no shell, no filesystem assumptions.**  Everything here is plain data + math plus
//! the readers that feed it, so the same code renders a recording on a desktop and in a
//! browser and cannot disagree with itself about what the signal is.  That is the whole point:
//! numerics bugs are silent, so there must only ever be one implementation of them.
//!
//! The module layout deliberately mirrors what the app crate exposes under the same names, so
//! `crate::dsp::…` inside these files means the same thing it did before the split.
//!
//! See `docs/roadmap/web-plan.md` — Phase 1.

pub mod bci;
pub mod data;
pub mod dsp;
pub mod format;
pub mod io;
pub mod linalg;
pub mod montage;
pub mod profiler;
pub mod signal;
pub mod trace;
