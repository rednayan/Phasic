//! Spherical-spline interpolation weights (Perrin, Pernier, Bertrand & Echallier
//! 1989) — the MNE/EEGLAB standard for reconstructing a bad EEG channel from the
//! good ones.
//!
//! The interpolated potential at an electrode is a smooth function on the sphere
//! fit to the good electrodes' values.  Because the fit is *linear* in the data,
//! each target electrode's reconstructed value is a fixed weighted sum of the good
//! channels — `value(target) = Σ wᵢ · value(goodᵢ)` — with weights that depend
//! only on geometry.  We solve for those weights once (per montage), then the
//! decode/export paths apply them as plain [`crate::montage::MontageChannel`]
//! terms, exactly like a re-reference.
//!
//! The spline kernel is `g(cosγ) = 1/4π · Σₙ (2n+1)/(n(n+1))ᵐ · Pₙ(cosγ)` where
//! `γ` is the angle between two electrodes on the unit sphere, `Pₙ` the Legendre
//! polynomials, and `m` the spline order (4 = the standard stiffness).  Fitting
//! solves the bordered system
//!
//! ```text
//!   ⎡ G + λI   1 ⎤ ⎡ C  ⎤   ⎡ x ⎤
//!   ⎣   1ᵀ     0 ⎦ ⎣ c₀ ⎦ = ⎣ 0 ⎦
//! ```
//!
//! where `Gᵢⱼ = g(cos∠(goodᵢ,goodⱼ))`, the border enforces `Σ Cᵢ = 0`, and `λ`
//! is a tiny ridge for numerical conditioning.  The value at a target is then
//! `Σᵢ Cᵢ g(cos∠(target,goodᵢ)) + c₀`; collecting the linear map from `x` to that
//! value gives the per-target weight vector this module returns.

/// Spline order `m` — controls stiffness.  4 is the Perrin/MNE default.
const SPLINE_ORDER: i32 = 4;
/// Number of Legendre terms in the kernel series.  Terms decay like `n⁻⁷` for
/// `m = 4`, so the series is numerically converged well before this; 20 is
/// comfortable headroom.
const LEGENDRE_TERMS: usize = 20;
/// Ridge added to the `G` diagonal for conditioning (MNE uses a comparable
/// regularization).  Small enough to leave interpolation essentially exact.
const RIDGE: f64 = 1e-5;

/// The spline kernel `g(cosγ)` evaluated at `cos_gamma ∈ [-1, 1]`.
fn g_kernel(cos_gamma: f64) -> f64 {
    let x = cos_gamma.clamp(-1.0, 1.0);
    // Legendre recurrence: P₀ = 1, P₁ = x, Pₙ₊₁ = ((2n+1)x·Pₙ − n·Pₙ₋₁)/(n+1).
    let mut p_prev = 1.0; // P₀
    let mut p_cur = x; // P₁
    let mut acc = 0.0;
    for n in 1..=LEGENDRE_TERMS {
        let nf = n as f64;
        // stiffness denominator (n(n+1))^m
        let denom = (nf * (nf + 1.0)).powi(SPLINE_ORDER);
        acc += (2.0 * nf + 1.0) / denom * p_cur;
        // advance recurrence to P_{n+1}
        let p_next = ((2.0 * nf + 1.0) * x * p_cur - nf * p_prev) / (nf + 1.0);
        p_prev = p_cur;
        p_cur = p_next;
    }
    acc / (4.0 * std::f64::consts::PI)
}

/// Normalize a vector onto the unit sphere; a zero vector maps to `+z`.
fn unit(v: [f64; 3]) -> [f64; 3] {
    let m = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if m < 1e-12 { [0.0, 0.0, 1.0] } else { [v[0] / m, v[1] / m, v[2] / m] }
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }

/// Spherical-spline weights: for each `target`, a weight vector over `good` such
/// that `value(target) ≈ Σ wᵢ·value(goodᵢ)`.  Weights sum to 1 (constant fields
/// are reproduced exactly).  Returns an empty per-target vector when `good` has
/// fewer than 3 electrodes (interpolation is underdetermined).
pub fn weights(good: &[[f64; 3]], targets: &[[f64; 3]]) -> Vec<Vec<f64>> {
    let n = good.len();
    if n < 3 {
        return targets.iter().map(|_| Vec::new()).collect();
    }
    let g: Vec<[f64; 3]> = good.iter().map(|&v| unit(v)).collect();

    // Bordered matrix A = [[G+λI, 1], [1ᵀ, 0]], size (n+1)×(n+1).
    let dim = n + 1;
    let mut a = vec![0.0f64; dim * dim];
    for i in 0..n {
        for j in 0..n {
            let mut val = g_kernel(dot(g[i], g[j]));
            if i == j { val += RIDGE; }
            a[i * dim + j] = val;
        }
        a[i * dim + n] = 1.0; // border column
        a[n * dim + i] = 1.0; // border row
    }
    // a[n*dim + n] stays 0.

    let lu = LuDecomp::new(a, dim);

    targets.iter().map(|&t| {
        let tu = unit(t);
        // rhs = [g(target·goodᵢ) …, 1]; solving A·y = rhs gives weights = y[0..n]
        // (the derivation: value = [gᵀ 1]·A⁻¹·[x; 0], and A is symmetric).
        let mut rhs = vec![0.0f64; dim];
        for i in 0..n { rhs[i] = g_kernel(dot(tu, g[i])); }
        rhs[n] = 1.0;
        match &lu {
            Some(lu) => { let y = lu.solve(&rhs); y[..n].to_vec() }
            None => Vec::new(), // singular geometry (e.g. all coincident) → no interp
        }
    }).collect()
}

/// Dense LU decomposition with partial pivoting for the small (n+1)×(n+1) spline
/// system.  Factor once, back-substitute for each target.  No external linalg
/// dependency — the matrix is tiny (≤ a few hundred electrodes) and factored a
/// single time per montage compile.
struct LuDecomp {
    lu:   Vec<f64>,     // row-major, combined L\U
    piv:  Vec<usize>,   // row permutation
    dim:  usize,
}

impl LuDecomp {
    fn new(mut lu: Vec<f64>, dim: usize) -> Option<LuDecomp> {
        let mut piv: Vec<usize> = (0..dim).collect();
        for col in 0..dim {
            // partial pivot: largest magnitude in this column at or below the diagonal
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
        // apply the row permutation
        let mut y: Vec<f64> = (0..dim).map(|i| rhs[self.piv[i]]).collect();
        // forward solve L·z = Pb (unit lower triangular)
        for r in 0..dim {
            let mut s = y[r];
            for c in 0..r { s -= self.lu[r * dim + c] * y[c]; }
            y[r] = s;
        }
        // back solve U·x = z
        for r in (0..dim).rev() {
            let mut s = y[r];
            for c in (r + 1)..dim { s -= self.lu[r * dim + c] * y[c]; }
            y[r] = s / self.lu[r * dim + r];
        }
        y
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A few electrodes spread over the sphere; the interpolation of a constant
    /// field must be that constant everywhere ⇒ each target's weights sum to 1.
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

    /// A constant field reconstructs exactly (uses the partition-of-unity above).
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

    /// A target coinciding with a good electrode reproduces that channel: its
    /// weight is ≈1 and the others ≈0.  (Ridge is tiny, so near-exact.)
    #[test]
    fn target_on_electrode_reproduces_it() {
        let good = vec![
            [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0],
        ];
        let targets = vec![good[1]]; // coincides with electrode index 1
        let w = weights(&good, &targets);
        assert!((w[0][1] - 1.0).abs() < 1e-2, "self weight = {}", w[0][1]);
        for (i, &wi) in w[0].iter().enumerate() {
            if i != 1 { assert!(wi.abs() < 1e-2, "leak on {i} = {wi}"); }
        }
    }

    /// Symmetry: a target on the +z axis, with four good electrodes arranged
    /// symmetrically around it, must weight them equally.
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

    /// Fewer than three good electrodes ⇒ underdetermined ⇒ empty weights.
    #[test]
    fn too_few_electrodes_yields_empty() {
        let good = vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let w = weights(&good, &[[0.0, 0.0, 1.0]]);
        assert!(w[0].is_empty());
    }

    /// The kernel is finite and symmetric, and largest at coincidence (γ = 0).
    #[test]
    fn kernel_peaks_at_zero_angle() {
        let g0 = g_kernel(1.0);
        let g_ortho = g_kernel(0.0);
        let g_anti = g_kernel(-1.0);
        assert!(g0.is_finite() && g0 > g_ortho, "{g0} vs {g_ortho}");
        assert!(g_ortho.abs() >= g_anti.abs() || g0 > g_anti);
    }
}
