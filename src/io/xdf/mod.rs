//! XDF: the read path lives in `phasic-core`; writing stays here.
//!
//! Reading an XDF is shared with the web build — it is the format the whole "extract the core
//! rather than reimplement it" decision was made for, since no TypeScript XDF reader exists.
//! *Writing* one is desktop-only: it exists to record live LSL sessions, which a browser tab
//! cannot do.
//!
//! This module re-exports core's `xdf` and adds `write` beside it, so every existing
//! `crate::io::xdf::…` path — including `crate::io::xdf::write::XdfSpooler` — keeps resolving.

pub use phasic_core::io::xdf::*;

pub mod write;
