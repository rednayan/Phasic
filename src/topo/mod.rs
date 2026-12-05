//! Spatial / electrode-geometry core for the scalp topomap (and, later, a 3D head
//! view and position-aware models).  Renderer-agnostic: it turns channel names
//! into standard 10-20 positions and scattered electrode values into a dense
//! field.  No UI/IO dependencies — pure data + math, unit-tested like `dsp`.
//!
//! * [`coords`] — name normalisation + the 10-20/10-10 position registry.
//! * [`interp`] — scattered-point → grid interpolation for the heat field.

pub mod coords;
pub mod interp;
pub mod mesh;

pub use coords::{canonical, lookup, match_key, place, place_measured, Electrode, Placement};
pub use interp::{idw, idw3, idw_r, spherical_spline3, tps_2d_grid, Grid, Tps2D};
pub use mesh::{from_obj, sphere, Mesh3};
