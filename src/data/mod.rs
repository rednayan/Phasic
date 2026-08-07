//! Decoded-view plumbing: the `PlotCache` overview/detail model and the helpers that
//! build one.
//!
//! **Phase 1.1 layout** (web-plan): `cache` / `session_clock` / `stats` / `assemble` / `scale`
//! are `phasic-core` content; `live` and `scope` are app-only (live LSL ingest) and stay
//! behind when the crate splits at 1.4.  Every path callers use — `crate::data::PlotCache`,
//! `crate::data::step_auto_scale`, … — is preserved by the re-exports below, so the split
//! costs zero call-site changes.

// ── phasic-core ──────────────────────────────────────────────────────────────────────
mod cache;
mod assemble;
mod scale;
pub mod session_clock;
pub mod stats;

pub use cache::{assemble_cache, empty_cache, PlotCache};
pub use assemble::{envelope_minmax, envelope_minmax_into, flatten_traces_f32,
                   processed_cache, view_n_points};
// `round_ladder` / `step_auto_scale` are the only two names in the whole core set that cross
// into `app/` (panes, view, loader), so they are the only widening the crate split needs.
// `pick_round_scale` has no app user — `signal.rs` and `data/cache.rs` are both core.
pub use scale::{round_ladder, step_auto_scale};
pub(crate) use scale::pick_round_scale;

// ── app-only (stays behind at 1.4) ───────────────────────────────────────────────────
pub mod live;
pub mod scope;

pub use scope::SweepScope;
