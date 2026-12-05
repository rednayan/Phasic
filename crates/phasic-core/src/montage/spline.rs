//! Spherical-spline interpolation and Current Source Density (Surface Laplacian)
//! weights (Perrin, Pernier, Bertrand & Echallier 1989; Corrigendum 1990;
//! Kayser & Tenke 2006; MNE-Python `compute_current_source_density`).
//!
//! ## Potential interpolation
//! The interpolated potential on the unit sphere is modeled as
//!
//! ```text
//!   V(r) = c₀ + Σⱼ cⱼ · gₘ(r · rⱼ)
//! ```
//!
//! where `gₘ(x) = (1 / 4π) · Σₙ₌₁ᴺ (2n + 1) / (n(n + 1))ᵐ · Pₙ(x)`, `Pₙ` are
//! Legendre polynomials, and `m` is the spline order (stiffness; default 4).
//! Fitting solves the symmetric bordered system:
//!
//! ```text
//!   ⎡ G + λI   1 ⎤ ⎡ c  ⎤   ⎡ v ⎤
//!   ⎣   1ᵀ     0 ⎦ ⎣ c₀ ⎦ = ⎣ 0 ⎦
//! ```
//!
//! ## Current Source Density (Surface Laplacian)
//! Because Legendre polynomials are eigenfunctions of the spherical
//! Laplace-Beltrami operator on a sphere of radius `R` with eigenvalue
//! `Δ_S Pₙ(x) = −n(n + 1) / R² · Pₙ(x)`, the physical Current Source Density
//! (negative surface Laplacian, `CSD = −Δ_S V`, positive for outward radial
//! current sources at voltage peaks and negative for inward sinks at troughs,
//! matching Perrin 1990 / Kayser & Tenke 2006 / MNE-Python) evaluates to:
//!
//! ```text
//!   CSD(rᵢ) = (1 / R²) · Σⱼ cⱼ · hₘ(rᵢ · rⱼ)
//! ```
//!
//! where `hₘ(x) = (1 / 4π) · Σₙ₌₁ᴺ (2n + 1) / (n(n + 1))ᵐ⁻¹ · Pₙ(x)` and the
//! constant term `c₀` vanishes under the Laplacian (`Δ_S c₀ = 0`).
//!
//! By symmetry of the bordered matrix `A`, solving `A · yᵢ = [hᵢ; 0]` yields
//! row `i` of the linear CSD operator directly as `wᵢ = yᵢ[0..N] / R²`.
//! The last equation of `A` enforces `Σⱼ wᵢⱼ = 0` to machine precision,
//! guaranteeing exact reference invariance.

use std::f64::consts::PI;

/// Spline order `m` for bad-channel interpolation — 4 is the Perrin/MNE default.
const INTERP_SPLINE_ORDER: u32 = 4;
/// Legendre terms for potential interpolation (matches MNE `_calc_g` = 50 terms,
/// bringing spherical-spline interpolation parity to ~1.5e-9 µV).
const INTERP_LEGENDRE_TERMS: usize = 50;
/// Conditioning ridge for potential interpolation (matches MNE).
const INTERP_RIDGE: f64 = 1e-5;

/// Default CSD spline order / stiffness `m` (Perrin 1989 / MNE default).
pub const DEFAULT_CSD_STIFFNESS: u32 = 4;
/// Default CSD Legendre truncation limit (matches MNE `n_legendre_terms = 50`).
pub const DEFAULT_CSD_LEGENDRE_TERMS: usize = 50;
/// Default CSD Tikhonov smoothing parameter `λ²` (matches MNE / Kayser & Tenke).
pub const DEFAULT_CSD_LAMBDA: f64 = 1e-5;
/// Default spherical head radius in meters (9.5 cm, standard adult head sphere).
pub const DEFAULT_CSD_HEAD_RADIUS_M: f64 = 0.095;

/// Evaluate the potential kernel `gₘ(cos γ)` and Laplacian kernel `hₘ(cos γ)`
/// simultaneously in a single Legendre recurrence pass.
///
/// Requires `stiffness >= 2` (so `hₘ`'s denominator `(n(n+1))^(m-1)` converges).
pub fn gh_kernels(cos_gamma: f64, stiffness: u32, n_terms: usize) -> (f64, f64) {
    let x = cos_gamma.clamp(-1.0, 1.0);
    let m = stiffness.max(2) as i32;
    // Legendre recurrence: P₀ = 1, P₁ = x, Pₙ₊₁ = ((2n + 1) x Pₙ − n Pₙ₋₁) / (n + 1).
    let mut p_prev = 1.0; // P₀
    let mut p_cur = x;    // P₁
    let mut g_acc = 0.0;
    let mut h_acc = 0.0;
    for n in 1..=n_terms {
        let nf = n as f64;
        let nn1 = nf * (nf + 1.0);
        let h_denom = nn1.powi(m - 1);
        let g_denom = h_denom * nn1;
        let num = (2.0 * nf + 1.0) * p_cur;
        g_acc += num / g_denom;
        h_acc += num / h_denom;
        let p_next = ((2.0 * nf + 1.0) * x * p_cur - nf * p_prev) / (nf + 1.0);
        p_prev = p_cur;
        p_cur = p_next;
    }
    let scale = 1.0 / (4.0 * PI);
    (g_acc * scale, h_acc * scale)
}

/// The potential spline kernel `gₘ(cos γ)` with default interpolation parameters.
fn g_kernel(cos_gamma: f64) -> f64 {
    gh_kernels(cos_gamma, INTERP_SPLINE_ORDER, INTERP_LEGENDRE_TERMS).0
}

/// Normalize a vector onto the unit sphere; a zero vector maps to `+z`.
fn unit(v: [f64; 3]) -> [f64; 3] {
    let m = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if m < 1e-12 { [0.0, 0.0, 1.0] } else { [v[0] / m, v[1] / m, v[2] / m] }
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Spherical-spline interpolation weights: for each `target`, a weight vector
/// over `good` such that `value(target) ≈ Σ wᵢ·value(goodᵢ)`.  Weights sum to 1
/// (constant fields are reproduced exactly).  Returns an empty per-target vector
/// when `good` has fewer than 3 electrodes (interpolation is underdetermined).
pub fn weights(good: &[[f64; 3]], targets: &[[f64; 3]]) -> Vec<Vec<f64>> {
    let n = good.len();
    if n < 3 {
        return targets.iter().map(|_| Vec::new()).collect();
    }
    let g: Vec<[f64; 3]> = good.iter().map(|&v| unit(v)).collect();

    // Bordered matrix A = [[G + λI, 1], [1ᵀ, 0]], size (n + 1)×(n + 1).
    let dim = n + 1;
    let mut a = vec![0.0f64; dim * dim];
    for i in 0..n {
        for j in 0..n {
            let mut val = g_kernel(dot(g[i], g[j]));
            if i == j { val += INTERP_RIDGE; }
            a[i * dim + j] = val;
        }
        a[i * dim + n] = 1.0; // border column
        a[n * dim + i] = 1.0; // border row
    }

    let lu = LuDecomp::new(a, dim);

    targets.iter().map(|&t| {
        let tu = unit(t);
        // rhs = [g(target·goodᵢ) …, 1]; solving A·y = rhs gives weights = y[0..n]
        // (derivation: value = [gᵀ 1]·A⁻¹·[x; 0], and A is symmetric).
        let mut rhs = vec![0.0f64; dim];
        for i in 0..n { rhs[i] = g_kernel(dot(tu, g[i])); }
        rhs[n] = 1.0;
        match &lu {
            Some(lu) => { let y = lu.solve(&rhs); y[..n].to_vec() }
            None => Vec::new(), // singular geometry (e.g. all coincident) → no interp
        }
    }).collect()
}

/// Precompute the symmetric `N × N` Perrin spherical-spline Gram matrix
/// `G[i, j] = gₘ(unit(pts[i]) · unit(pts[j]))` (row-major, length `N * N`).
/// Useful when solving many electrode subsets over the same sensor layout
/// (e.g., per-epoch local Autoreject repair) without recomputing 50-term
/// Legendre sums on every subset.
pub fn gram_matrix(pts: &[[f64; 3]]) -> Vec<f64> {
    let n = pts.len();
    let u: Vec<[f64; 3]> = pts.iter().map(|&v| unit(v)).collect();
    let mut gram = vec![0.0f64; n * n];
    for i in 0..n {
        for j in i..n {
            let val = g_kernel(dot(u[i], u[j]));
            gram[i * n + j] = val;
            gram[j * n + i] = val;
        }
    }
    gram
}

/// Spherical-spline interpolation weights computed directly from a precomputed
/// [`gram_matrix`] of size `n_pts × n_pts`.  Bit-for-bit equivalent to
/// [`weights`] over the corresponding subsets of `pts`, without re-evaluating
/// the Legendre kernel.
pub fn weights_from_gram(
    gram:    &[f64],
    n_pts:   usize,
    good:    &[usize],
    targets: &[usize],
) -> Vec<Vec<f64>> {
    let m = good.len();
    if m < 3 || gram.len() < n_pts * n_pts {
        return targets.iter().map(|_| Vec::new()).collect();
    }
    let dim = m + 1;
    let mut a = vec![0.0f64; dim * dim];
    for (i, &gi) in good.iter().enumerate() {
        let row_off = gi * n_pts;
        for (j, &gj) in good.iter().enumerate() {
            let mut val = gram[row_off + gj];
            if i == j { val += INTERP_RIDGE; }
            a[i * dim + j] = val;
        }
        a[i * dim + m] = 1.0;
        a[m * dim + i] = 1.0;
    }

    let lu = LuDecomp::new(a, dim);

    targets.iter().map(|&ti| {
        let row_off = ti * n_pts;
        let mut rhs = vec![0.0f64; dim];
        for (i, &gi) in good.iter().enumerate() {
            rhs[i] = gram[row_off + gi];
        }
        rhs[m] = 1.0;
        match &lu {
            Some(lu) => { let y = lu.solve(&rhs); y[..m].to_vec() }
            None => Vec::new(),
        }
    }).collect()
}

/// Current Source Density (Surface Laplacian) linear operator rows for a set of
/// positioned scalp electrodes.
///
/// Returns one weight vector of length `N` per electrode such that:
/// `CSD(electrodeᵢ) = Σⱼ wᵢⱼ · V(electrodeⱼ)` in `unit / m²` (e.g. `µV/m²` when
/// input potentials are in `µV` and `head_radius_m` is in meters).
///
/// Properties guaranteed by construction:
/// - **Reference-free:** `Σⱼ wᵢⱼ = 0` for every row `i`.
/// - **Sign convention:** positive at local potential maxima (current sources),
///   negative at local potential minima (current sinks), matching Perrin (1990),
///   Kayser & Tenke (2006), and MNE-Python `compute_current_source_density`.
/// - **Safe fallback:** returns an empty `Vec` per electrode when `electrodes`
///   has fewer than 4 channels, parameters are non-finite / out of domain, or
///   the spline system is singular.
pub fn csd_weights(
    electrodes:    &[[f64; 3]],
    lambda:        f64,
    stiffness:     u32,
    n_legendre:    usize,
    head_radius_m: f64,
) -> Vec<Vec<f64>> {
    let n = electrodes.len();
    let valid_params = n >= 4
        && lambda.is_finite() && lambda >= 0.0
        && head_radius_m.is_finite() && head_radius_m > 0.0
        && stiffness >= 2
        && n_legendre >= 1;
    if !valid_params {
        return vec![Vec::new(); n];
    }

    let u: Vec<[f64; 3]> = electrodes.iter().map(|&v| unit(v)).collect();
    let dim = n + 1;
    let mut a = vec![0.0f64; dim * dim];
    let mut h = vec![0.0f64; n * n];

    let (g_diag, h_diag) = gh_kernels(1.0, stiffness, n_legendre);
    for i in 0..n {
        a[i * dim + i] = g_diag + lambda;
        h[i * n + i] = h_diag;
        for j in (i + 1)..n {
            let (g_ij, h_ij) = gh_kernels(dot(u[i], u[j]), stiffness, n_legendre);
            a[i * dim + j] = g_ij;
            a[j * dim + i] = g_ij;
            h[i * n + j] = h_ij;
            h[j * n + i] = h_ij;
        }
        a[i * dim + n] = 1.0; // border column
        a[n * dim + i] = 1.0; // border row
    }
    // a[n * dim + n] stays 0.0.

    let Some(lu) = LuDecomp::new(a, dim) else {
        return vec![Vec::new(); n];
    };

    let inv_r2 = 1.0 / (head_radius_m * head_radius_m);
    let mut rhs = vec![0.0f64; dim];
    (0..n).map(|i| {
        // rhs = [H[i, 0..N], 0]: the trailing 0 drops c₀ (Laplacian of a constant is 0)
        // and enforces Σⱼ yⱼ = 0 via the last equation of the symmetric system A.
        rhs[..n].copy_from_slice(&h[i * n..(i + 1) * n]);
        rhs[n] = 0.0;
        let y = lu.solve(&rhs);
        y[..n].iter().map(|&v| v * inv_r2).collect()
    }).collect()
}

/// Dense LU decomposition with partial pivoting for the small `(n+1)×(n+1)` spline
/// system.  Factor once, back-substitute for each target.  No external linalg
/// dependency — the matrix is tiny (≤ a few hundred electrodes) and factored a
/// single time per montage compile.
struct LuDecomp {
    lu:  Vec<f64>,   // row-major, combined L\U
    piv: Vec<usize>, // row permutation
    dim: usize,
}

impl LuDecomp {
    fn new(mut lu: Vec<f64>, dim: usize) -> Option<LuDecomp> {
        let mut piv: Vec<usize> = (0..dim).collect();
        for col in 0..dim {
            let mut pivot_row = col;
            let mut best = lu[col * dim + col].abs();
            for r in (col + 1)..dim {
                let v = lu[r * dim + col].abs();
                if v > best { best = v; pivot_row = r; }
            }
            if best < 1e-18 { return None; } // singular
            if pivot_row != col {
                for c in 0..dim { lu.swap(col * dim + c, pivot_row * dim + c); }
                piv.swap(col, pivot_row);
            }
            let diag = lu[col * dim + col];
            for r in (col + 1)..dim {
                let factor = lu[r * dim + col] / diag;
                lu[r * dim + col] = factor;
                for c in (col + 1)..dim {
                    lu[r * dim + c] -= factor * lu[col * dim + c];
                }
            }
        }
        Some(LuDecomp { lu, piv, dim })
    }

    fn solve(&self, rhs: &[f64]) -> Vec<f64> {
        let dim = self.dim;
        let mut y: Vec<f64> = (0..dim).map(|i| rhs[self.piv[i]]).collect();
        // Forward solve L·z = P·b (unit lower triangular).
        for r in 0..dim {
            let row = &self.lu[r * dim..r * dim + r];
            let s: f64 = row.iter().zip(&y[..r]).map(|(&l, &yc)| l * yc).sum();
            y[r] -= s;
        }
        // Back solve U·x = z.
        for r in (0..dim).rev() {
            let row = &self.lu[r * dim + r + 1..(r + 1) * dim];
            let s: f64 = row.iter().zip(&y[r + 1..dim]).map(|(&u, &yc)| u * yc).sum();
            y[r] = (y[r] - s) / self.lu[r * dim + r];
        }
        y
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Generate `n` well-distributed points on the unit sphere (Fibonacci lattice),
    /// ideal for verifying spherical harmonic eigenfunctions analytically.
    fn fibonacci_sphere(n: usize) -> Vec<[f64; 3]> {
        let golden = (1.0 + 5.0f64.sqrt()) / 2.0;
        (0..n).map(|i| {
            let z = 1.0 - 2.0 * (i as f64 + 0.5) / n as f64;
            let r = (1.0 - z * z).max(0.0).sqrt();
            let phi = 2.0 * PI * (i as f64) / golden;
            [r * phi.cos(), r * phi.sin(), z]
        }).collect()
    }

    /// Approximate 19-channel 10-20 positions on the upper hemisphere.
    fn montage_10_20() -> Vec<[f64; 3]> {
        let angles: &[(f64, f64)] = &[
            (0.0, 0.0),      // Cz
            (45.0, 0.0),     // Fz
            (45.0, 180.0),   // Pz
            (45.0, -90.0),   // C3
            (45.0, 90.0),    // C4
            (90.0, -90.0),   // T7
            (90.0, 90.0),    // T8
            (90.0, -18.0),   // Fp1
            (90.0, 18.0),    // Fp2
            (90.0, -54.0),   // F7
            (90.0, 54.0),    // F8
            (90.0, -126.0),  // P7
            (90.0, 126.0),   // P8
            (90.0, -162.0),  // O1
            (90.0, 162.0),   // O2
            (62.0, -39.0),   // F3
            (62.0, 39.0),    // F4
            (62.0, -141.0),  // P3
            (62.0, 141.0),   // P4
        ];
        angles.iter().map(|&(ecc_deg, az_deg)| {
            let (e, a) = (ecc_deg.to_radians(), az_deg.to_radians());
            [e.sin() * a.sin(), e.sin() * a.cos(), e.cos()]
        }).collect()
    }

    // ── Interpolation tests (preserved verbatim from src/interp/spline.rs) ───

    #[test]
    fn weights_form_partition_of_unity() {
        let good = vec![
            [1.0, 0.0, 0.3], [-1.0, 0.0, 0.3], [0.0, 1.0, 0.3],
            [0.0, -1.0, 0.3], [0.0, 0.0, 1.0],
        ];
        let targets = vec![[0.5, 0.5, 0.7], [0.2, -0.3, 0.9]];
        let w = weights(&good, &targets);
        for wv in &w {
            let sum: f64 = wv.iter().sum();
            assert!((sum - 1.0).abs() < 1e-6, "weights sum = {sum}");
        }
    }

    #[test]
    fn reconstructs_constant_field() {
        let good = vec![
            [1.0, 0.0, 0.2], [-1.0, 0.0, 0.2], [0.0, 1.0, 0.2],
            [0.0, -1.0, 0.2], [0.5, 0.5, 0.7], [0.0, 0.0, 1.0],
        ];
        let vals = vec![4.2; good.len()];
        let targets = vec![[0.3, 0.1, 0.9]];
        let w = weights(&good, &targets);
        let recon: f64 = w[0].iter().zip(&vals).map(|(&wi, &v)| wi * v).sum();
        assert!((recon - 4.2).abs() < 1e-5, "reconstructed = {recon}");
    }

    #[test]
    fn target_on_electrode_reproduces_it() {
        let good = vec![
            [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0],
        ];
        let targets = vec![good[1]];
        let w = weights(&good, &targets);
        assert!((w[0][1] - 1.0).abs() < 1e-2, "self weight = {}", w[0][1]);
        for (i, &wi) in w[0].iter().enumerate() {
            if i != 1 { assert!(wi.abs() < 1e-2, "leak on {i} = {wi}"); }
        }
    }

    #[test]
    fn symmetric_geometry_gives_equal_weights() {
        let good = vec![
            [1.0, 0.0, 0.5], [-1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, -1.0, 0.5],
        ];
        let targets = vec![[0.0, 0.0, 1.0]];
        let w = weights(&good, &targets);
        let w0 = w[0][0];
        for &wi in &w[0] { assert!((wi - w0).abs() < 1e-9, "asymmetry: {wi} vs {w0}"); }
    }

    #[test]
    fn too_few_electrodes_yields_empty() {
        let good = vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let w = weights(&good, &[[0.0, 0.0, 1.0]]);
        assert!(w[0].is_empty());
    }

    #[test]
    fn kernel_peaks_at_zero_angle() {
        let g0 = g_kernel(1.0);
        let g_ortho = g_kernel(0.0);
        let g_anti = g_kernel(-1.0);
        assert!(g0.is_finite() && g0 > g_ortho, "{g0} vs {g_ortho}");
        assert!(g_ortho.abs() >= g_anti.abs() || g0 > g_anti);
    }

    // ── CSD mathematical correctness tests ───────────────────────────────────

    /// Every CSD row sums to zero (reference-free): adding any constant or common
    /// reference offset to all channels leaves CSD identically unchanged.
    #[test]
    fn csd_is_reference_free() {
        let elec = montage_10_20();
        let w = csd_weights(
            &elec, DEFAULT_CSD_LAMBDA, DEFAULT_CSD_STIFFNESS,
            DEFAULT_CSD_LEGENDRE_TERMS, DEFAULT_CSD_HEAD_RADIUS_M,
        );
        assert_eq!(w.len(), elec.len());
        for (i, row) in w.iter().enumerate() {
            assert_eq!(row.len(), elec.len());
            let sum: f64 = row.iter().sum();
            assert!(sum.abs() < 1e-10, "row {i} weight sum = {sum} (expected 0)");
        }

        // Arbitrary signal vs same signal + 1234.5 µV common reference offset.
        let v: Vec<f64> = (0..elec.len()).map(|i| (i as f64 * 0.7).sin() * 25.0).collect();
        let v_shifted: Vec<f64> = v.iter().map(|&x| x + 1234.5).collect();
        for (i, row) in w.iter().enumerate() {
            let a: f64 = row.iter().zip(&v).map(|(&wi, &vi)| wi * vi).sum();
            let b: f64 = row.iter().zip(&v_shifted).map(|(&wi, &vi)| wi * vi).sum();
            assert!((a - b).abs() < 1e-9, "row {i} reference shift leaked: {a} vs {b}");
        }
    }

    /// Exact algebraic parity against MNE-Python's `_compute_csd` Schur-complement
    /// algorithm (`mne/preprocessing/_csd.py`):
    ///   Gi = inv(G + λI), TC = Gi·1, sgi = 1ᵀ·Gi·1,
    ///   Z = I − mean(I), Cp2 = Gi·Z, c02 = sum(Cp2)/sgi, C2 = Cp2 − TC·c02,
    ///   X = (C2ᵀ · H)ᵀ / R² = H · C2 / R².
    #[test]
    fn csd_matches_mne_schur_complement_formula_exactly() {
        let elec = montage_10_20();
        let n = elec.len();
        let lambda = DEFAULT_CSD_LAMBDA;
        let m = DEFAULT_CSD_STIFFNESS;
        let n_leg = DEFAULT_CSD_LEGENDRE_TERMS;
        let radius = DEFAULT_CSD_HEAD_RADIUS_M;

        let ours = csd_weights(&elec, lambda, m, n_leg, radius);

        // Build G + λI and H independently and invert G + λI directly.
        let u: Vec<[f64; 3]> = elec.iter().map(|&v| unit(v)).collect();
        let mut g_reg = vec![0.0; n * n];
        let mut h = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                let (g_ij, h_ij) = gh_kernels(dot(u[i], u[j]), m, n_leg);
                g_reg[i * n + j] = g_ij + if i == j { lambda } else { 0.0 };
                h[i * n + j] = h_ij;
            }
        }
        let lu_g = LuDecomp::new(g_reg, n).expect("G + λI is SPD");
        // Gi columns by solving (G + λI)·col = eⱼ.
        let mut gi = vec![0.0; n * n];
        for j in 0..n {
            let mut e = vec![0.0; n];
            e[j] = 1.0;
            let col = lu_g.solve(&e);
            for i in 0..n { gi[i * n + j] = col[i]; }
        }
        // TC = sum(Gi, axis=1) = Gi·1, sgi = sum(TC).
        let tc: Vec<f64> = (0..n).map(|i| (0..n).map(|j| gi[i * n + j]).sum()).collect();
        let sgi: f64 = tc.iter().sum();

        // For each canonical basis input column k (v = eₖ, Z = eₖ − 1/n):
        let inv_r2 = 1.0 / (radius * radius);
        let mut max_err = 0.0f64;
        for k in 0..n {
            let z: Vec<f64> = (0..n).map(|i| if i == k { 1.0 } else { 0.0 } - 1.0 / n as f64).collect();
            let cp2: Vec<f64> = (0..n).map(|i| (0..n).map(|j| gi[i * n + j] * z[j]).sum()).collect();
            let c02: f64 = cp2.iter().sum::<f64>() / sgi;
            let c2: Vec<f64> = (0..n).map(|i| cp2[i] - tc[i] * c02).collect();
            for (i, ours_row) in ours.iter().enumerate() {
                let mne_ik: f64 = (0..n).map(|j| h[i * n + j] * c2[j]).sum::<f64>() * inv_r2;
                let err = (ours_row[k] - mne_ik).abs();
                if err > max_err { max_err = err; }
            }
        }
        assert!(max_err < 1e-9, "max diff vs MNE _compute_csd = {max_err}");
    }

    /// Frozen external oracle generated independently with Python `numpy.polynomial.legendre.legval`
    /// and MNE-Python's `_compute_csd` (`mne/preprocessing/_csd.py`) at both `m = 3` and `m = 4`.
    #[test]
    fn csd_matches_python_numpy_mne_golden_oracle() {
        let elec = montage_10_20();
        let v: Vec<f64> = (0..elec.len()).map(|i| (i as f64 * 0.7).sin() * 25.0).collect();

        // Expected first 5 CSD channels (µV/m², λ² = 1e-5, n_leg = 50, R = 0.095 m):
        let expected_m3 = [
            -54895.38455331, 80779.23944804, 72276.91622198, 61486.79882709, 38279.78866848,
        ];
        let expected_m4 = [
            -12990.24016648, 26609.04845768, 22786.22635929, 23475.91595800,  8131.54532043,
        ];

        for (m, expected) in [(3u32, expected_m3), (4u32, expected_m4)] {
            let w = csd_weights(&elec, 1e-5, m, 50, 0.095);
            for (i, &exp) in expected.iter().enumerate() {
                let got: f64 = w[i].iter().zip(&v).map(|(&wi, &vi)| wi * vi).sum();
                assert!(
                    (got - exp).abs() < 1e-5,
                    "m={m} ch{i}: got {got:.8}, expected {exp:.8}"
                );
            }
        }
    }

    /// Analytical spherical harmonic eigenfunction verification:
    /// On a sphere of radius R, −Δ_S P_ℓ(z) = +ℓ(ℓ + 1)/R² · P_ℓ(z).
    /// This independently validates BOTH the sign convention AND the 1/R² & 1/4π
    /// normalization factors against closed-form mathematics!
    #[test]
    fn csd_matches_analytical_spherical_harmonic_eigenvalues() {
        let elec = fibonacci_sphere(128);
        let radius = 0.095;
        let inv_r2 = 1.0 / (radius * radius);
        // Tiny λ so spline stays virtually exact on smooth low-degree harmonics.
        let w = csd_weights(&elec, 1e-10, 4, 50, radius);

        // Degree ℓ = 1: V = P₁(z) = z  ⇒  −Δ_S V = +2/R² · z
        let v1: Vec<f64> = elec.iter().map(|p| p[2]).collect();
        let expected1: Vec<f64> = v1.iter().map(|&z| 2.0 * inv_r2 * z).collect();
        // Degree ℓ = 2: V = P₂(z) = (3z² − 1)/2  ⇒  −Δ_S V = +6/R² · P₂(z)
        let v2: Vec<f64> = elec.iter().map(|p| 0.5 * (3.0 * p[2] * p[2] - 1.0)).collect();
        let expected2: Vec<f64> = v2.iter().map(|&p| 6.0 * inv_r2 * p).collect();
        // Degree ℓ = 3: V = P₃(z) = (5z³ − 3z)/2  ⇒  −Δ_S V = +12/R² · P₃(z)
        let v3: Vec<f64> = elec.iter().map(|p| 0.5 * (5.0 * p[2].powi(3) - 3.0 * p[2])).collect();
        let expected3: Vec<f64> = v3.iter().map(|&p| 12.0 * inv_r2 * p).collect();

        for (deg, v, exp, tol) in [
            (1, &v1, &expected1, 2e-3),
            (2, &v2, &expected2, 5e-3),
            (3, &v3, &expected3, 1e-2),
        ] {
            let mut num = 0.0;
            let mut den = 0.0;
            for (row, &e) in w.iter().zip(exp) {
                let got: f64 = row.iter().zip(v).map(|(&wi, &vi)| wi * vi).sum();
                num += (got - e) * (got - e);
                den += e * e;
            }
            let rel_l2 = (num / den).sqrt();
            assert!(rel_l2 < tol, "degree ℓ={deg} spherical harmonic rel L2 err = {rel_l2}");
        }
    }

    /// Physical sign convention: a focal positive potential peak at Cz (index 0)
    /// must produce a strictly POSITIVE CSD current source at Cz and negative
    /// current sinks at its nearest ring neighbors (Fz, Pz, C3, C4).
    #[test]
    fn csd_positive_peak_is_positive_source() {
        let elec = montage_10_20();
        let w = csd_weights(
            &elec, DEFAULT_CSD_LAMBDA, DEFAULT_CSD_STIFFNESS,
            DEFAULT_CSD_LEGENDRE_TERMS, DEFAULT_CSD_HEAD_RADIUS_M,
        );
        let mut v = vec![0.0; elec.len()];
        v[0] = 10.0; // +10 µV focal peak at Cz

        let csd: Vec<f64> = w.iter()
            .map(|row| row.iter().zip(&v).map(|(&wi, &vi)| wi * vi).sum())
            .collect();
        assert!(csd[0] > 0.0, "Cz peak must yield positive CSD source, got {}", csd[0]);
        // Nearest neighbors Fz(1), Pz(2), C3(3), C4(4) form a negative sink ring around Cz,
        // with exact front-back symmetry (Fz == Pz) and left-right symmetry (C3 == C4).
        for &nb in &[1usize, 2, 3, 4] {
            assert!(csd[nb] < 0.0, "neighbor {nb} should be negative sink, got {}", csd[nb]);
        }
        assert!((csd[1] - csd[2]).abs() < 1e-9, "Fz vs Pz asymmetry: {} vs {}", csd[1], csd[2]);
        assert!((csd[3] - csd[4]).abs() < 1e-9, "C3 vs C4 asymmetry: {} vs {}", csd[3], csd[4]);
    }

    /// Scaling law: CSD is strictly proportional to 1 / head_radius².
    #[test]
    fn csd_scales_as_inverse_radius_squared() {
        let elec = montage_10_20();
        let w1 = csd_weights(&elec, 1e-5, 4, 50, 0.10);
        let w2 = csd_weights(&elec, 1e-5, 4, 50, 0.05); // half radius ⇒ 4× weights
        for (r1, r2) in w1.iter().zip(&w2) {
            for (&a, &b) in r1.iter().zip(r2) {
                assert!((b - 4.0 * a).abs() < 1e-9, "{b} vs 4*{a}");
            }
        }
    }

    /// Invalid parameters or too few electrodes return empty weights safely (no NaN/panic).
    #[test]
    fn csd_invalid_inputs_return_empty() {
        let three = vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        assert!(csd_weights(&three, 1e-5, 4, 50, 0.095).iter().all(Vec::is_empty));

        let elec = montage_10_20();
        assert!(csd_weights(&elec, -1.0, 4, 50, 0.095).iter().all(Vec::is_empty));
        assert!(csd_weights(&elec, f64::NAN, 4, 50, 0.095).iter().all(Vec::is_empty));
        assert!(csd_weights(&elec, 1e-5, 1, 50, 0.095).iter().all(Vec::is_empty));
        assert!(csd_weights(&elec, 1e-5, 4, 0, 0.095).iter().all(Vec::is_empty));
        assert!(csd_weights(&elec, 1e-5, 4, 50, 0.0).iter().all(Vec::is_empty));

        // Coincident electrodes with λ = 0 ⇒ singular ⇒ safe empty fallback.
        let dup = vec![[0.0, 0.0, 1.0]; 5];
        assert!(csd_weights(&dup, 0.0, 4, 50, 0.095).iter().all(Vec::is_empty));
    }

    #[test]
    fn weights_from_gram_matches_weights() {
        let elec = montage_10_20();
        let gram = gram_matrix(&elec);
        let good_idx: Vec<usize> = (0..elec.len()).filter(|&i| i != 0 && i != 2 && i != 7).collect();
        let target_idx = vec![0usize, 2, 7];
        let good_pts: Vec<[f64; 3]> = good_idx.iter().map(|&i| elec[i]).collect();
        let target_pts: Vec<[f64; 3]> = target_idx.iter().map(|&i| elec[i]).collect();

        let w_ref = weights(&good_pts, &target_pts);
        let w_gram = weights_from_gram(&gram, elec.len(), &good_idx, &target_idx);
        assert_eq!(w_ref.len(), w_gram.len());
        for (r, g) in w_ref.iter().zip(&w_gram) {
            assert_eq!(r.len(), g.len());
            for (&a, &b) in r.iter().zip(g) {
                assert!((a - b).abs() < 1e-12, "mismatch {a} vs {b}");
            }
        }
    }
}
