//! `phasic-core` — the pure signal layers, shared by the desktop shell in this repo and, via
//! wasm, by the web viewer in `phasic-web`.
//!
//! **Empty by design at Phase 1.0.**  This is the scaffold step: the workspace wiring is proven
//! green before a single line moves, so that when code does move (1.4) a build failure can only
//! mean the motion was wrong.  See `docs/roadmap/web-plan.md` — Phase 1.
//!
//! What lands here, and why this split is cheap:
//!
//! - `io/` — `SignalSource`, the shared `decode_processed` path, BDF/EDF (XDF at Phase 4)
//! - `dsp/` — filter specs / biquads / `FilterChain`, Welch PSD, normalize, resample
//! - `montage/`, `signal.rs`, `data/` (`PlotCache` + min/max envelope), `format.rs`
//! - trace geometry (today `ui/trace.rs`; it is not `ui` anything and wants renaming here)
//!
//! The layering contract CLAUDE.md declares is what makes this mechanical rather than
//! archaeological: those modules hold **zero** references into `app/` or `ui/`, and only two
//! `pub(crate)` names in the whole set cross the boundary.
