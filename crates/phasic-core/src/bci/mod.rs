//! Pure-Rust Online & Offline BCI Core (Phase A4 — zero ONNX, zero external
//! linear-algebra crates, native + `wasm32` compatible).
//!
//! - [`align`]: **BCI-6** — Euclidean Alignment (He & Wu 2020) and Riemannian
//!   Procrustes Analysis (Rodrigues et al. 2019).
//! - [`riemann`]: **BCI-1** — Riemannian MDM (Barachant et al. 2012) and
//!   Tangent Space Mapping + analytical Ledoit–Wolf Shrinkage LDA (Barachant
//!   et al. 2013) with exact Woodbury dual acceleration + stratified CV.
//! - [`echt`]: **BCI-7** — Endpoint-Corrected Hilbert Transform (Schreglmann
//!   et al. 2021) for causal live instantaneous phase & amplitude tracking.
//! - [`xdawn`]: **BCI-3** — xDAWN spatial filtering + Riemannian super-trials
//!   (Rivet et al. 2009; Barachant & Congedo 2014) for phase-locked ERP / P300 decoding.

pub mod align;
pub mod echt;
pub mod riemann;
pub mod xdawn;

pub use align::{EuclideanAligner, RiemannProcrustes};
pub use echt::{safe_hop_for_band, Echt, EchtConfig, EchtSample, EchtStream, PhaseTrigger};
pub use riemann::{
    binary_roc_auc, binomial_p_value, cohen_kappa, cross_validate, cross_validate_with,
    evaluate_transfer, wolpaw_itr_bits_per_trial, BciAlignKind, BciDecoder, BciDecoderKind,
    CvReport, CvScheme, RiemannMdm, TangentSpaceLda,
};
pub use xdawn::{Xdawn, DEFAULT_XDAWN_FILTERS};
