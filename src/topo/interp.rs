//! Scattered-point → dense-grid interpolation for the topomap heat field.
//!
//! Inverse-distance weighting (Shepard's method): each grid cell inside the head
//! disc takes a distance-weighted average of the electrode values, so the field
//! passes (near-)exactly through the electrodes and varies smoothly between them.
//! Cheap, dependency-free, and robust with the handful of points a scalp montage
//! has.  A thin-plate/RBF variant can replace this later behind the same `Grid`
//! output without changing callers.

/// A square scalar field sampled over the `[-radius, radius]²` box that bounds
/// the head disc (and optional sub-equatorial skirt), row-major
/// (`values[row * n + col]`, row 0 = top / +y).  Cells outside the circle of
/// radius `radius` are `f32::NAN` so the renderer can clip cleanly.
pub struct Grid {
    /// Grid resolution (cells per side).
    pub n:      usize,
    /// Outer disc radius covered by `[-radius, radius]²` (`1.0` = equator).
    pub radius: f32,
    /// `n × n` interpolated values, `NaN` outside the disc.
    pub values: Vec<f32>,
}

impl Grid {
    /// The `[-radius, radius]²` coordinate of cell `(row, col)`'s centre (`+y` up / front).
    #[inline]
    pub fn cell_xy_r(n: usize, radius: f32, row: usize, col: usize) -> (f32, f32) {
        let step = 2.0 * radius / n as f32;
        let x = -radius + (col as f32 + 0.5) * step;
        let y = radius - (row as f32 + 0.5) * step;
        (x, y)
    }
}

/// Interpolate `points` — each `(position, value)` with a position in the disc —
/// onto an `n × n` [`Grid`] using inverse-distance weighting with exponent
/// `power` (2.0 is the usual choice).  Returns an all-`NaN` grid when `points` is
/// empty.  A cell that coincides with an electrode takes that electrode's value
/// exactly.
pub fn idw(points: &[([f32; 2], f32)], n: usize, power: f32) -> Grid {
    idw_r(points, n, 1.0, power)
}

/// Inverse-distance weighting over `[-radius, radius]²` clipped to `|p| <= radius`.
pub fn idw_r(points: &[([f32; 2], f32)], n: usize, radius: f32, power: f32) -> Grid {
    let radius = radius.max(1e-3);
    let mut values = vec![f32::NAN; n * n];
    if points.is_empty() || n == 0 {
        return Grid { n, radius, values };
    }
    let r2 = radius * radius;
    let half = power * 0.5; // combine with the squared distance to avoid a sqrt

    for row in 0..n {
        for col in 0..n {
            let (x, y) = Grid::cell_xy_r(n, radius, row, col);
            if x * x + y * y > r2 {
                continue; // outside the disc → leave NaN
            }
            let mut num = 0.0f32;
            let mut den = 0.0f32;
            let mut exact: Option<f32> = None;
            for &([px, py], v) in points {
                let d2 = (x - px) * (x - px) + (y - py) * (y - py);
                if d2 < 1e-12 {
                    exact = Some(v);
                    break;
                }
                let w = d2.powf(-half);
                num += w * v;
                den += w;
            }
            values[row * n + col] = exact.unwrap_or(num / den);
        }
    }
    Grid { n, radius, values }
}

/// Fitted 2D Thin-Plate Spline (Sandwell 1987 / EEGLAB `v4` biharmonic RBF):
/// `f(x, y) = Σ wᵢ φ(‖p − pᵢ‖) + a₀ + a₁ x + a₂ y`, with `φ(r) = r² ln(r)`.
/// Eliminates IDW bull's-eye artifacts and reproduces smooth dipolar gradients
/// accurately across both dense (64-ch) and sparse (6–19 ch) scalp montages.
pub struct Tps2D {
    pts:     Vec<[f64; 2]>,
    weights: Vec<f64>,
    affine:  [f64; 3],
}

impl Tps2D {
    /// Fit a regularized 2D thin-plate spline (`reg = 1e-4`) to scattered
    /// `(pos2, value)` points.  Returns `None` when fewer than 3 distinct
    /// non-collinear points are provided (caller falls back to IDW).
    pub fn fit(points: &[([f32; 2], f32)]) -> Option<Self> {
        // Deduplicate near-coincident points by averaging their values so the
        // Gram matrix never becomes singular on duplicate electrode coords.
        let mut pts: Vec<[f64; 2]> = Vec::with_capacity(points.len());
        let mut vals: Vec<f64> = Vec::with_capacity(points.len());
        let mut counts: Vec<usize> = Vec::with_capacity(points.len());
        for &([x, y], v) in points {
            if !x.is_finite() || !y.is_finite() || !v.is_finite() { continue; }
            let (xf, yf, vf) = (x as f64, y as f64, v as f64);
            if let Some(idx) = pts.iter().position(|p| (p[0] - xf).hypot(p[1] - yf) < 1e-5) {
                vals[idx] += vf;
                counts[idx] += 1;
            } else {
                pts.push([xf, yf]);
                vals.push(vf);
                counts.push(1);
            }
        }
        let n = pts.len();
        if n < 3 { return None; }
        for i in 0..n { vals[i] /= counts[i] as f64; }

        let m = n + 3;
        let mut a = vec![0.0f64; m * m];
        let mut rhs = vec![0.0f64; m];
        const REG: f64 = 1e-4;
        for i in 0..n {
            a[i * m + i] = REG;
            rhs[i] = vals[i];
            for j in (i + 1)..n {
                let dx = pts[i][0] - pts[j][0];
                let dy = pts[i][1] - pts[j][1];
                let r2 = dx * dx + dy * dy;
                let k = if r2 > 1e-24 { 0.5 * r2 * r2.ln() } else { 0.0 };
                a[i * m + j] = k;
                a[j * m + i] = k;
            }
            // Affine block P = [1, x, y]
            a[i * m + n]     = 1.0;
            a[i * m + n + 1] = pts[i][0];
            a[i * m + n + 2] = pts[i][1];
            a[n * m + i]     = 1.0;
            a[(n + 1) * m + i] = pts[i][0];
            a[(n + 2) * m + i] = pts[i][1];
        }
        let sol = solve_linear_system(a, rhs, m)?;
        if sol.iter().any(|v| !v.is_finite()) { return None; }
        Some(Self {
            pts,
            weights: sol[..n].to_vec(),
            affine:  [sol[n], sol[n + 1], sol[n + 2]],
        })
    }

    /// Evaluate the fitted thin-plate spline at 2D disc coordinate `(x, y)`.
    #[inline]
    pub fn eval(&self, x: f32, y: f32) -> f32 {
        let (xf, yf) = (x as f64, y as f64);
        let mut s = self.affine[0] + self.affine[1] * xf + self.affine[2] * yf;
        for (p, &w) in self.pts.iter().zip(&self.weights) {
            let dx = xf - p[0];
            let dy = yf - p[1];
            let r2 = dx * dx + dy * dy;
            if r2 > 1e-24 {
                s += w * 0.5 * r2 * r2.ln();
            }
        }
        s as f32
    }

    /// Sample the fitted spline onto an `n × n` [`Grid`] over `[-radius, radius]²`.
    pub fn eval_grid(&self, n: usize, radius: f32) -> Grid {
        let radius = radius.max(1e-3);
        let mut values = vec![f32::NAN; n * n];
        if n == 0 { return Grid { n, radius, values }; }
        let r2 = radius * radius;
        for row in 0..n {
            for col in 0..n {
                let (x, y) = Grid::cell_xy_r(n, radius, row, col);
                if x * x + y * y <= r2 {
                    values[row * n + col] = self.eval(x, y);
                }
            }
        }
        Grid { n, radius, values }
    }
}

/// Interpolate scattered 2D electrode values onto an `n × n` [`Grid`] of outer
/// radius `radius` using a 2D Thin-Plate Spline (falling back to IDW when `< 3`
/// points or collinear).
pub fn tps_2d_grid(points: &[([f32; 2], f32)], n: usize, radius: f32) -> Grid {
    match Tps2D::fit(points) {
        Some(tps) => tps.eval_grid(n, radius),
        None      => idw_r(points, n, radius, 2.0),
    }
}

/// Perrin et al. (1989) spherical-spline Legendre kernel `g(cos γ)` (`m = 4`,
/// 50 Legendre terms — matches MNE-Python `_calc_g`).
#[inline]
fn perrin_g(cos_gamma: f64) -> f64 {
    let x = cos_gamma.clamp(-1.0, 1.0);
    let mut p_prev = 1.0; // P_0(x)
    let mut p_curr = x;   // P_1(x)
    let mut sum = 3.0 / 16.0 * p_curr; // n = 1: (2*1+1) / (1*2)^4 = 3 / 16
    for n in 2..=50 {
        let nf = n as f64;
        let p_next = ((2.0 * nf - 1.0) * x * p_curr - (nf - 1.0) * p_prev) / nf;
        let nn1 = nf * (nf + 1.0);
        let denom = nn1 * nn1 * nn1 * nn1; // (n(n+1))^4
        sum += (2.0 * nf + 1.0) / denom * p_next;
        p_prev = p_curr;
        p_curr = p_next;
    }
    sum / (4.0 * std::f64::consts::PI)
}

/// Perrin et al. (1989) 3D spherical-spline interpolation (`m = 4`, 50 Legendre
/// terms) of scattered 3D `(direction, value)` electrode samples onto `targets`
/// (unit directions from the head centre).  Falls back to [`idw3`] if `< 3`
/// distinct directions or singular.
pub fn spherical_spline3(points: &[([f32; 3], f32)], targets: &[[f32; 3]]) -> Vec<f32> {
    if points.is_empty() {
        return vec![0.0; targets.len()];
    }
    let norm3 = |v: [f32; 3]| -> Option<[f64; 3]> {
        let (x, y, z) = (v[0] as f64, v[1] as f64, v[2] as f64);
        let l = (x * x + y * y + z * z).sqrt();
        (l > 1e-9 && l.is_finite()).then_some([x / l, y / l, z / l])
    };
    let mut dirs: Vec<[f64; 3]> = Vec::with_capacity(points.len());
    let mut vals: Vec<f64> = Vec::with_capacity(points.len());
    let mut counts: Vec<usize> = Vec::with_capacity(points.len());
    for &(p, v) in points {
        if !v.is_finite() { continue; }
        let Some(u) = norm3(p) else { continue };
        if let Some(idx) = dirs.iter().position(|d| {
            let dot = d[0] * u[0] + d[1] * u[1] + d[2] * u[2];
            dot > 1.0 - 1e-8
        }) {
            vals[idx] += v as f64;
            counts[idx] += 1;
        } else {
            dirs.push(u);
            vals.push(v as f64);
            counts.push(1);
        }
    }
    let n = dirs.len();
    if n < 3 {
        return idw3(points, targets, 2.0);
    }
    for i in 0..n { vals[i] /= counts[i] as f64; }

    let m = n + 1;
    let mut a = vec![0.0f64; m * m];
    let mut rhs = vec![0.0f64; m];
    const REG: f64 = 1e-5;
    let g_self = perrin_g(1.0) + REG;
    for i in 0..n {
        a[i * m + i] = g_self;
        rhs[i] = vals[i];
        for j in (i + 1)..n {
            let cos_g = dirs[i][0] * dirs[j][0] + dirs[i][1] * dirs[j][1] + dirs[i][2] * dirs[j][2];
            let g = perrin_g(cos_g);
            a[i * m + j] = g;
            a[j * m + i] = g;
        }
        a[i * m + n] = 1.0;
        a[n * m + i] = 1.0;
    }
    let Some(sol) = solve_linear_system(a, rhs, m) else {
        return idw3(points, targets, 2.0);
    };
    if sol.iter().any(|v| !v.is_finite()) {
        return idw3(points, targets, 2.0);
    }
    let c = &sol[..n];
    let c0 = sol[n];

    targets.iter().map(|&t| {
        let Some(u) = norm3(t) else { return c0 as f32 };
        let mut s = c0;
        for (d, &ci) in dirs.iter().zip(c) {
            let cos_g = d[0] * u[0] + d[1] * u[1] + d[2] * u[2];
            s += ci * perrin_g(cos_g);
        }
        s as f32
    }).collect()
}

/// Dense Gaussian elimination with partial pivoting (`m × m`, `f64`).
fn solve_linear_system(mut a: Vec<f64>, mut b: Vec<f64>, m: usize) -> Option<Vec<f64>> {
    for col in 0..m {
        let mut piv = col;
        let mut best = a[col * m + col].abs();
        for r in (col + 1)..m {
            let v = a[r * m + col].abs();
            if v > best { best = v; piv = r; }
        }
        if !best.is_finite() || best < 1e-14 { return None; }
        if piv != col {
            for c in col..m { a.swap(col * m + c, piv * m + c); }
            b.swap(col, piv);
        }
        let diag = a[col * m + col];
        for r in (col + 1)..m {
            let f = a[r * m + col] / diag;
            b[r] -= f * b[col];
            for c in (col + 1)..m {
                a[r * m + c] -= f * a[col * m + c];
            }
        }
    }
    let mut x = vec![0.0; m];
    for r in (0..m).rev() {
        let mut s = b[r];
        for c in (r + 1)..m { s -= a[r * m + c] * x[c]; }
        x[r] = s / a[r * m + r];
    }
    Some(x)
}

/// Inverse-distance interpolation of scattered 3D `points` (each `(position,
/// value)`) onto `targets` (e.g. head-mesh vertices), by chordal distance with
/// exponent `power`.  Returns one value per target (0 for an empty point set); a
/// target coinciding with a point takes that point's value exactly.  The 3D twin
/// of [`idw`], used to colour the sphere in the 3D topomap.
pub fn idw3(points: &[([f32; 3], f32)], targets: &[[f32; 3]], power: f32) -> Vec<f32> {
    let half = power * 0.5;
    targets.iter().map(|&[tx, ty, tz]| {
        if points.is_empty() {
            return 0.0;
        }
        let (mut num, mut den) = (0.0f32, 0.0f32);
        for &([px, py, pz], v) in points {
            let d2 = (tx - px).powi(2) + (ty - py).powi(2) + (tz - pz).powi(2);
            if d2 < 1e-12 {
                return v;
            }
            let w = d2.powf(-half);
            num += w * v;
            den += w;
        }
        num / den
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Nearest grid cell centre to a disc coordinate.
    fn sample(g: &Grid, x: f32, y: f32) -> f32 {
        let step = 2.0 / g.n as f32;
        let col = (((x + 1.0) / step - 0.5).round() as usize).min(g.n - 1);
        let row = (((1.0 - y) / step - 0.5).round() as usize).min(g.n - 1);
        g.values[row * g.n + col]
    }

    #[test]
    fn empty_input_is_all_nan() {
        let g = idw(&[], 8, 2.0);
        assert!(g.values.iter().all(|v| v.is_nan()));
    }

    #[test]
    fn passes_through_electrodes() {
        // Two electrodes with distinct values: the field near each ≈ its value.
        let pts = [([-0.6f32, 0.0], 10.0f32), ([0.6, 0.0], -4.0)];
        let g = idw(&pts, 64, 2.0);
        assert!((sample(&g, -0.6, 0.0) - 10.0).abs() < 0.5, "left electrode value off");
        assert!((sample(&g, 0.6, 0.0) - (-4.0)).abs() < 0.5, "right electrode value off");
    }

    #[test]
    fn interpolates_monotonically_between_two_points() {
        let pts = [([-0.6f32, 0.0], 0.0f32), ([0.6, 0.0], 12.0)];
        let g = idw(&pts, 128, 2.0);
        let (a, b, c) = (sample(&g, -0.3, 0.0), sample(&g, 0.0, 0.0), sample(&g, 0.3, 0.0));
        assert!(a < b && b < c, "not monotone across the midline: {a} {b} {c}");
        assert!((b - 6.0).abs() < 1.0, "midpoint should be ~average: {b}");
    }

    #[test]
    fn single_point_fills_disc_with_its_value() {
        let g = idw(&[([0.0f32, 0.0], 7.5f32)], 16, 2.0);
        for v in &g.values {
            assert!(v.is_nan() || (v - 7.5).abs() < 1e-4);
        }
    }

    #[test]
    fn corners_are_clipped_out() {
        let g = idw(&[([0.0f32, 0.0], 1.0f32)], 32, 2.0);
        assert!(g.values[0].is_nan(), "top-left corner should be outside the disc");
        assert!(g.values[g.n * g.n - 1].is_nan(), "bottom-right corner should be outside");
    }

    #[test]
    fn idw3_passes_through_and_blends() {
        let pts = [([0.0f32, 0.0, 1.0], 10.0f32), ([0.0, 0.0, -1.0], -10.0)];
        // At a point → its value; at the equator (equidistant) → the average.
        let out = idw3(&pts, &[[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]], 2.0);
        assert!((out[0] - 10.0).abs() < 1e-4);
        assert!((out[1] + 10.0).abs() < 1e-4);
        assert!(out[2].abs() < 1e-4, "equidistant midpoint should blend to ~0: {}", out[2]);
    }

    #[test]
    fn tps_2d_reproduces_linear_plane_and_electrodes_exactly() {
        let f = |x: f32, y: f32| 2.0 * x - 3.0 * y + 1.0;
        let pts: Vec<([f32; 2], f32)> = [
            [-0.7, 0.0], [0.7, 0.0], [0.0, -0.7], [0.0, 0.7],
            [-0.5, 0.5], [0.5, 0.5], [-0.5, -0.5], [0.5, -0.5],
        ].iter().map(|&p| (p, f(p[0], p[1]))).collect();
        let tps = Tps2D::fit(&pts).expect("TPS fits 8 electrodes");
        for &(p, v) in &pts {
            assert!((tps.eval(p[0], p[1]) - v).abs() < 1e-2, "at {p:?}");
        }
        // Check interior AND extrapolated rim points (impossible for IDW!)
        for &[x, y] in &[[0.0f32, 0.0], [0.25, -0.35], [0.9, 0.2], [-0.85, -0.4]] {
            let got = tps.eval(x, y);
            let want = f(x, y);
            assert!((got - want).abs() < 2e-2, "at ({x},{y}): got {got}, want {want}");
        }
    }

    #[test]
    fn tps_2d_handles_skirt_radius_gt_1() {
        let pts = [
            ([0.0f32, 0.0], 1.0f32),
            ([1.2, 0.0], 5.0),
            ([-1.2, 0.0], -5.0),
            ([0.0, 1.2], 2.0),
            ([0.0, -1.2], -2.0),
        ];
        let g = tps_2d_grid(&pts, 48, 1.25);
        assert!((g.radius - 1.25).abs() < 1e-6);
        // Sub-equatorial point (0, -1.2) is inside radius 1.25 so finite!
        let step = 2.0 * g.radius / g.n as f32;
        let col = (((0.0 + g.radius) / step - 0.5).round() as usize).min(g.n - 1);
        let row = (((g.radius - (-1.2)) / step - 0.5).round() as usize).min(g.n - 1);
        assert!(g.values[row * g.n + col].is_finite());
    }

    #[test]
    fn spherical_spline3_reproduces_dipole_field() {
        // Vertical dipole f(x, y, z) = z sampled at 16 points on the sphere.
        let mut pts = Vec::new();
        for k in 0..16 {
            let z = 1.0 - 2.0 * (k as f32 + 0.5) / 16.0;
            let r = (1.0 - z * z).max(0.0).sqrt();
            let phi = k as f32 * 2.399_963_2; // golden angle
            let p = [r * phi.cos(), r * phi.sin(), z];
            pts.push((p, z));
        }
        let targets = [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]];
        let out = spherical_spline3(&pts, &targets);
        for (t, &got) in targets.iter().zip(&out) {
            assert!((got - t[2]).abs() < 0.08, "at {t:?}: got {got}, want {}", t[2]);
        }
    }
}
