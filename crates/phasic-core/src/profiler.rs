//! The counters this crate increments, so the app's performance HUD can read them.
//!
//! Only the atomics live here — the HUD, the counting allocator and the ablation switches stay
//! in the app crate's `profiler`, which re-exports these.  Splitting it this way keeps the
//! `dev-profiler` instrumentation in the decode path working across the crate boundary instead
//! of quietly losing a counter to the split.

#[cfg(feature = "dev-profiler")]
use std::sync::atomic::AtomicU64;

/// Nanoseconds spent assembling a `PlotCache` from decoded traces.
#[cfg(feature = "dev-profiler")]
pub static ASSEMBLE_NS: AtomicU64 = AtomicU64::new(0);
