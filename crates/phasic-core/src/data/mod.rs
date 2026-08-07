//! The decoded-view model: `PlotCache` (min/max overview + detail), the assembly path that
//! builds one, and the round-number scale ladder.
//!
//! `live` and `scope` stayed in the app crate — they are LSL-facing, and live ingest is not
//! part of the web scope.

mod assemble;
mod cache;
mod scale;
pub mod session_clock;
pub mod stats;

pub use assemble::{envelope_minmax, envelope_minmax_into, flatten_traces_f32, processed_cache,
                   view_n_points};
pub use cache::{assemble_cache, empty_cache, PlotCache};
pub use scale::{round_ladder, step_auto_scale};
pub(crate) use scale::pick_round_scale;
