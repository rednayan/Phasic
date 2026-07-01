//! Scattered-point → dense-grid interpolation for the topomap heat field.
//!
//! Inverse-distance weighting (Shepard's method): each grid cell inside the head
//! disc takes a distance-weighted average of the electrode values, so the field
//! passes (near-)exactly through the electrodes and varies smoothly between them.
//! Cheap, dependency-free, and robust with the handful of points a scalp montage
//! has.  A thin-plate/RBF variant can replace this later behind the same `Grid`
//! output without changing callers.

/// A square scalar field sampled over the `[-1, 1]²` box that bounds the head
/// disc, row-major (`values[row * n + col]`, row 0 = top / +y).  Cells outside the
/// unit circle are `f32::NAN` so the renderer can clip to the head outline.
pub struct Grid {
    /// Grid resolution (cells per side).
    pub n:      usize,
    /// `n × n` interpolated values, `NaN` outside the disc.
    pub values: Vec<f32>,
}

impl Grid {
    /// The `[-1, 1]²` coordinate of cell `(row, col)`'s centre (`+y` up / front).
    #[inline]
    fn cell_xy(n: usize, row: usize, col: usize) -> (f32, f32) {
        let step = 2.0 / n as f32;
        let x = -1.0 + (col as f32 + 0.5) * step;
        let y = 1.0 - (row as f32 + 0.5) * step;
        (x, y)
    }
}

/// Interpolate `points` — each `(position, value)` with a position in the disc —
/// onto an `n × n` [`Grid`] using inverse-distance weighting with exponent
/// `power` (2.0 is the usual choice).  Returns an all-`NaN` grid when `points` is
/// empty.  A cell that coincides with an electrode takes that electrode's value
/// exactly.
pub fn idw(points: &[([f32; 2], f32)], n: usize, power: f32) -> Grid {
    let mut values = vec![f32::NAN; n * n];
    if points.is_empty() || n == 0 {
        return Grid { n, values };
    }
    let half = power * 0.5; // combine with the squared distance to avoid a sqrt

    for row in 0..n {
        for col in 0..n {
            let (x, y) = Grid::cell_xy(n, row, col);
            if x * x + y * y > 1.0 {
                continue; // outside the head disc → leave NaN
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
    Grid { n, values }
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
}
