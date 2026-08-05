//! Head geometry for the 3D topomap — a procedural sphere (fallback) or a loaded
//! OBJ head — plus the ray-to-surface projection that drops electrodes onto the
//! scalp.  Renderer-agnostic: emits plain vertex/normal/index buffers; the GPU
//! layer (`ui::topo3d_wgpu`) uploads them.  The frame is `+x` right, `+y` front,
//! `+z` up, matching `coords::pos3` (asset alignment is applied by the caller).

use std::f32::consts::{PI, TAU};

/// A triangle mesh: per-vertex positions and outward normals, plus a triangle
/// index list.
pub struct Mesh3 {
    pub pos:    Vec<[f32; 3]>,
    pub normal: Vec<[f32; 3]>,
    pub idx:    Vec<u32>,
}

impl Mesh3 {
    /// Axis-aligned bounding box `(min, max)` of the positions.
    pub fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for p in &self.pos {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        (lo, hi)
    }

    /// Apply `f` to every position (and, unchanged in direction, `g` to every
    /// normal) — used to rotate/centre/scale a loaded asset into the electrode
    /// frame.  `g` should be the orthogonal (rotation/permutation) part of `f`.
    pub fn map(&mut self, f: impl Fn([f32; 3]) -> [f32; 3], g: impl Fn([f32; 3]) -> [f32; 3]) {
        for p in &mut self.pos {
            *p = f(*p);
        }
        for n in &mut self.normal {
            *n = normalize(g(*n));
        }
    }

    /// Cast a ray from `origin` along `dir`, returning the farthest triangle hit's
    /// surface point — the outer scalp along that direction.  `None` if the ray
    /// misses every triangle.  O(#triangles); called ~once per electrode.
    pub fn ray_surface(&self, origin: [f32; 3], dir: [f32; 3]) -> Option<[f32; 3]> {
        let mut best_t = f32::NEG_INFINITY;
        for tri in self.idx.chunks_exact(3) {
            let (a, b, c) = (self.pos[tri[0] as usize], self.pos[tri[1] as usize], self.pos[tri[2] as usize]);
            if let Some(t) = ray_triangle(origin, dir, a, b, c) {
                if t > best_t {
                    best_t = t;
                }
            }
        }
        (best_t.is_finite()).then(|| add(origin, scale(dir, best_t)))
    }
}

/// A UV sphere (unit radius) with `rings` latitude bands and `sectors` longitude
/// segments; normals equal positions.
pub fn sphere(rings: usize, sectors: usize) -> Mesh3 {
    let rings = rings.max(2);
    let sectors = sectors.max(3);
    let stride = sectors + 1;

    let mut pos = Vec::with_capacity((rings + 1) * stride);
    for i in 0..=rings {
        let phi = i as f32 / rings as f32 * PI;
        let (sp, cp) = phi.sin_cos();
        for j in 0..=sectors {
            let theta = j as f32 / sectors as f32 * TAU;
            let (st, ct) = theta.sin_cos();
            pos.push([sp * ct, sp * st, cp]);
        }
    }
    let normal = pos.clone();

    let mut idx = Vec::with_capacity(rings * sectors * 6);
    for i in 0..rings {
        for j in 0..sectors {
            let a = (i * stride + j) as u32;
            let (b, c, d) = (a + 1, ((i + 1) * stride + j) as u32, ((i + 1) * stride + j + 1) as u32);
            idx.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }
    Mesh3 { pos, normal, idx }
}

/// Parse a Wavefront OBJ (`v`, optional `vn`, `f` with `v`, `v/vt`, `v//vn`, or
/// `v/vt/vn`; faces of any valence, fan-triangulated).  De-indexed: one vertex is
/// emitted per face-corner so per-corner normals are preserved; missing normals
/// are computed from face geometry.  Ignores materials/textures.  `None` if there
/// are no usable faces.
pub fn from_obj(text: &str) -> Option<Mesh3> {
    let mut v: Vec<[f32; 3]> = Vec::new();
    let mut vn: Vec<[f32; 3]> = Vec::new();
    let mut pos: Vec<[f32; 3]> = Vec::new();
    let mut normal: Vec<[f32; 3]> = Vec::new();
    let mut need_normals = false;

    // Resolve a possibly-negative (relative) 1-based OBJ index against `len`.
    let resolve = |i: i64, len: usize| -> Option<usize> {
        let idx = if i < 0 { len as i64 + i } else { i - 1 };
        (idx >= 0 && (idx as usize) < len).then_some(idx as usize)
    };

    for line in text.lines() {
        let mut it = line.split_whitespace();
        match it.next() {
            Some("v") => {
                let c: Vec<f32> = it.filter_map(|t| t.parse().ok()).collect();
                if c.len() >= 3 {
                    v.push([c[0], c[1], c[2]]);
                }
            }
            Some("vn") => {
                let c: Vec<f32> = it.filter_map(|t| t.parse().ok()).collect();
                if c.len() >= 3 {
                    vn.push([c[0], c[1], c[2]]);
                }
            }
            Some("f") => {
                // Each corner is "v[/vt[/vn]]"; collect (pos, normal?) then fan.
                let corners: Vec<([f32; 3], Option<[f32; 3]>)> = it.filter_map(|tok| {
                    let mut parts = tok.split('/');
                    let vi: i64 = parts.next()?.parse().ok()?;
                    let p = *v.get(resolve(vi, v.len())?)?;
                    let _vt = parts.next();
                    let n = parts.next()
                        .and_then(|s| s.parse::<i64>().ok())
                        .and_then(|ni| resolve(ni, vn.len()))
                        .map(|k| vn[k]);
                    Some((p, n))
                }).collect();
                if corners.len() < 3 {
                    continue;
                }
                for i in 1..corners.len() - 1 {
                    for &(cp, cn) in &[corners[0], corners[i], corners[i + 1]] {
                        pos.push(cp);
                        match cn {
                            Some(n) => normal.push(n),
                            None => { normal.push([0.0; 3]); need_normals = true; }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    if pos.is_empty() {
        return None;
    }
    if need_normals {
        // Flat per-triangle normals for corners that lacked one.
        for tri in (0..pos.len()).step_by(3) {
            let n = normalize(cross(sub(pos[tri + 1], pos[tri]), sub(pos[tri + 2], pos[tri])));
            for k in 0..3 {
                if normal[tri + k] == [0.0; 3] {
                    normal[tri + k] = n;
                }
            }
        }
    }
    let idx = (0..pos.len() as u32).collect();
    Some(Mesh3 { pos, normal, idx })
}

/// Möller–Trumbore ray/triangle intersection; returns the ray parameter `t > 0`.
fn ray_triangle(o: [f32; 3], d: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> Option<f32> {
    const EPS: f32 = 1e-7;
    let (e1, e2) = (sub(b, a), sub(c, a));
    let h = cross(d, e2);
    let det = dot(e1, h);
    if det.abs() < EPS {
        return None;
    }
    let inv = 1.0 / det;
    let s = sub(o, a);
    let u = dot(s, h) * inv;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = cross(s, e1);
    let vv = dot(d, q) * inv;
    if vv < 0.0 || u + vv > 1.0 {
        return None;
    }
    let t = dot(e2, q) * inv;
    (t > EPS).then_some(t)
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] { [a[0] + b[0], a[1] + b[1], a[2] + b[2]] }
fn scale(a: [f32; 3], s: f32) -> [f32; 3] { [a[0] * s, a[1] * s, a[2] * s] }
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn normalize(a: [f32; 3]) -> [f32; 3] {
    let n = dot(a, a).sqrt();
    if n < 1e-12 { a } else { scale(a, 1.0 / n) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sphere_is_unit_with_normals() {
        let m = sphere(16, 24);
        assert_eq!(m.pos.len(), m.normal.len());
        assert_eq!(m.idx.len(), 16 * 24 * 6);
        for p in &m.pos {
            assert!((dot(*p, *p).sqrt() - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn ray_hits_sphere_along_direction() {
        let m = sphere(24, 32);
        let hit = m.ray_surface([0.0, 0.0, 0.0], [0.0, 1.0, 0.0]).unwrap();
        // A ray from the centre along +y hits the sphere near (0,1,0).
        assert!((hit[1] - 1.0).abs() < 0.05, "hit {hit:?}");
        assert!(hit[0].abs() < 0.05 && hit[2].abs() < 0.05);
    }

    #[test]
    fn parses_quads_and_triangulates() {
        // A single quad → two triangles (6 corners), with a supplied normal.
        let obj = "\
v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
vn 0 0 1
f 1//1 2//1 3//1 4//1
";
        let m = from_obj(obj).unwrap();
        assert_eq!(m.pos.len(), 6, "quad → 2 tris = 6 corners");
        assert_eq!(m.idx.len(), 6);
        for n in &m.normal {
            assert!((n[2] - 1.0).abs() < 1e-6, "normal should be +z");
        }
    }

    #[test]
    fn empty_obj_is_none() {
        assert!(from_obj("# just a comment\n").is_none());
    }
}
