//! Standard 10-20 / 10-10 electrode positions and channel-name → position lookup.
//!
//! Each electrode is defined by two idealised angles of the international 10-20
//! system: `ecc`, the eccentricity (polar angle from the vertex Cz, degrees, 0 at
//! Cz and 90 at the equator/rim), and `az`, the azimuth (degrees, 0 = front/nose,
//! +90 = right ear, ±180 = back, −90 = left ear).  These are exact along the
//! sagittal (front-back) and coronal (left-right) midlines by construction and a
//! close idealisation off-axis — good enough to render a recognisable head and to
//! feed a position-aware model; the numbers can be refined against a measured
//! montage later without touching the API.
//!
//! Two derived coordinate forms are produced (see [`Electrode`]):
//!   * `pos3` — a point on the unit sphere (`+x` right, `+y` front, `+z` up), the
//!     basis a future 3D head view and a spatial model both consume.
//!   * `pos2` — the standard azimuthal-equidistant projection onto the flattened
//!     head disc (`+x` right, `+y` front); radius = `ecc / 90`, so the equator
//!     lands on the unit circle and Cz sits at the origin.

/// A resolved electrode position in both the 3D (unit-sphere) and 2D (disc) forms.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Electrode {
    /// Unit-sphere position: `+x` right, `+y` front (nasion), `+z` up (Cz).
    pub pos3: [f32; 3],
    /// Azimuthal-equidistant disc position: `+x` right, `+y` front.  `|pos2|` is
    /// `ecc / 90`, i.e. 0 at Cz and 1 at the equator.
    pub pos2: [f32; 2],
}

impl Electrode {
    /// Build an electrode from a measured 3D position (e.g. BIDS
    /// `electrodes.tsv`), assuming RAS-like axes (`+x` right, `+y` front, `+z`
    /// up).  The vector is normalised onto the unit sphere; the 2D disc position
    /// is the same azimuthal-equidistant projection [`from_angles`] uses, so
    /// measured and idealised electrodes render in one consistent frame.  The
    /// input's native units and length are irrelevant (only its direction).
    pub fn from_xyz(v: [f64; 3]) -> Self {
        let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        if len < 1e-9 {
            return Electrode { pos3: [0.0, 0.0, 1.0], pos2: [0.0, 0.0] };
        }
        let (x, y, z) = ((v[0] / len) as f32, (v[1] / len) as f32, (v[2] / len) as f32);
        let ecc = z.clamp(-1.0, 1.0).acos();        // polar angle from +z (Cz)
        let r   = ecc.to_degrees() / 90.0;          // disc radius (1 at equator)
        let s   = (1.0 - z * z).max(0.0).sqrt();     // sin(ecc)
        let pos2 = if s < 1e-6 { [0.0, 0.0] } else { [r * x / s, r * y / s] };
        Electrode { pos3: [x, y, z], pos2 }
    }

    /// Build both coordinate forms from the `(ecc, az)` angles (degrees).
    fn from_angles(ecc_deg: f32, az_deg: f32) -> Self {
        let (ecc, az) = (ecc_deg.to_radians(), az_deg.to_radians());
        let s = ecc.sin();
        // 3D unit sphere.
        let pos3 = [s * az.sin(), s * az.cos(), ecc.cos()];
        // 2D azimuthal-equidistant: radius proportional to eccentricity.
        let r = ecc_deg / 90.0;
        let pos2 = [r * az.sin(), r * az.cos()];
        Electrode { pos3, pos2 }
    }
}

/// The result of resolving a set of channel names against the registry.
pub struct Placement {
    /// `(channel_index, position)` for every name that resolved to an electrode.
    pub placed:   Vec<(usize, Electrode)>,
    /// Channel indices whose names did not resolve (non-standard / non-EEG).
    pub unplaced: Vec<usize>,
}

/// Resolve `names` to placed electrodes plus the indices that could not be placed.
pub fn place(names: &[String]) -> Placement {
    let mut placed = Vec::new();
    let mut unplaced = Vec::new();
    for (i, name) in names.iter().enumerate() {
        match lookup(name) {
            Some(e) => placed.push((i, e)),
            None => unplaced.push(i),
        }
    }
    Placement { placed, unplaced }
}

/// Normalise a channel name and look up its standard position, if any.
pub fn lookup(name: &str) -> Option<Electrode> {
    let key = normalize(name);
    TABLE.iter()
        .find(|(label, ..)| label.eq_ignore_ascii_case(&key))
        .map(|&(_, ecc, az)| Electrode::from_angles(ecc, az))
}

/// The canonical electrode label a channel name resolves to, if any — for
/// display (e.g. `EEG Fp1-REF` → `Fp1`).
pub fn canonical(name: &str) -> Option<&'static str> {
    let key = normalize(name);
    TABLE.iter().find(|(label, ..)| label.eq_ignore_ascii_case(&key)).map(|&(l, ..)| l)
}

/// The normalised key used to match a channel name to an electrode position
/// (drops an `EEG ` prefix / `-REF` suffix, upper-cases, maps legacy names).
/// Both [`place_measured`] and its lookups key off this so a measured montage
/// resolves the same names the built-in registry does.
pub fn match_key(name: &str) -> String {
    normalize(name)
}

/// Fit a least-squares sphere `(center)` to 3D electrode points by solving the
/// linearised normal equations `[2 qx, 2 qy, 2 qz, 1] · [cx, cy, cz, d]^T = ‖q‖²`
/// (matching MNE-Python's `_fit_sphere`).  Returns `None` when fewer than 4 points
/// are given or the cloud is degenerate/nearly coplanar (caller falls back to centroid).
fn fit_sphere_center(pts: &[[f64; 3]]) -> Option<[f64; 3]> {
    if pts.len() < 4 {
        return None;
    }
    let n = pts.len() as f64;
    let mut m = [0.0f64; 3];
    for p in pts {
        for k in 0..3 { m[k] += p[k]; }
    }
    for k in 0..3 { m[k] /= n; }

    let mut max_r = 0.0f64;
    let mut ata = [[0.0f64; 4]; 4];
    let mut atb = [0.0f64; 4];
    for p in pts {
        let q = [p[0] - m[0], p[1] - m[1], p[2] - m[2]];
        let r2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2];
        max_r = max_r.max(r2.sqrt());
        let row = [2.0 * q[0], 2.0 * q[1], 2.0 * q[2], 1.0];
        for i in 0..4 {
            atb[i] += row[i] * r2;
            for j in 0..4 {
                ata[i][j] += row[i] * row[j];
            }
        }
    }
    if max_r < 1e-9 {
        return None;
    }
    let max_diag = (0..4).map(|i| ata[i][i].abs()).fold(0.0f64, f64::max);
    if max_diag <= 0.0 {
        return None;
    }

    // 4×4 Gaussian elimination with partial pivoting.
    let mut aug = [[0.0f64; 5]; 4];
    for i in 0..4 {
        for j in 0..4 { aug[i][j] = ata[i][j]; }
        aug[i][4] = atb[i];
    }
    for col in 0..4 {
        let mut piv = col;
        let mut best = aug[col][col].abs();
        for r in (col + 1)..4 {
            let v = aug[r][col].abs();
            if v > best { best = v; piv = r; }
        }
        if !best.is_finite() || best < 1e-12 * max_diag {
            return None;
        }
        if piv != col {
            aug.swap(col, piv);
        }
        let diag = aug[col][col];
        for r in (col + 1)..4 {
            let f = aug[r][col] / diag;
            for c in col..5 {
                aug[r][c] -= f * aug[col][c];
            }
        }
    }
    let mut sol = [0.0f64; 4];
    for r in (0..4).rev() {
        let mut s = aug[r][4];
        for c in (r + 1)..4 { s -= aug[r][c] * sol[c]; }
        sol[r] = s / aug[r][r];
        if !sol[r].is_finite() {
            return None;
        }
    }
    let (cx, cy, cz, d) = (sol[0], sol[1], sol[2], sol[3]);
    let c_norm = (cx * cx + cy * cy + cz * cz).sqrt();
    let r_sq = d + cx * cx + cy * cy + cz * cz;
    if r_sq <= 0.0 || c_norm > 5.0 * max_r {
        return None;
    }
    Some([m[0] + cx, m[1] + cy, m[2] + cz])
}

/// Resolve measured electrode positions (e.g. BIDS `electrodes.tsv`) into a
/// `match_key → Electrode` map.  Fits a least-squares sphere (matching MNE's
/// `_fit_sphere`, avoiding the upward centroid bias of an upper-hemisphere cap;
/// falls back to the arithmetic centroid for `< 4` or degenerate points) and
/// projects each electrode onto the unit sphere.
pub fn place_measured(electrodes: &[(String, [f64; 3])]) -> std::collections::HashMap<String, Electrode> {
    if electrodes.is_empty() {
        return std::collections::HashMap::new();
    }
    let pts: Vec<[f64; 3]> = electrodes.iter().map(|(_, p)| *p).collect();
    let c = fit_sphere_center(&pts).unwrap_or_else(|| {
        let n = pts.len() as f64;
        let mut mean = [0.0f64; 3];
        for p in &pts {
            for k in 0..3 { mean[k] += p[k]; }
        }
        for k in 0..3 { mean[k] /= n; }
        mean
    });
    electrodes.iter()
        .map(|(name, p)| (match_key(name), Electrode::from_xyz([p[0] - c[0], p[1] - c[1], p[2] - c[2]])))
        .collect()
}

/// Canonicalise a raw channel label to a bare electrode name:
/// trim, drop a leading `EEG ` marker, take the part before any `-` (dropping a
/// `-REF` / `-LE` / `-A1` reference suffix), upper-case, and map the legacy
/// T3/T4/T5/T6 names onto their modern T7/T8/P7/P8 equivalents.
fn normalize(name: &str) -> String {
    let mut s = name.trim();
    // Drop a leading "EEG " channel-type marker (case-insensitive, byte-safe for non-ASCII labels).
    if s.as_bytes().get(..4).is_some_and(|b| b.eq_ignore_ascii_case(b"eeg ")) {
        s = s[4..].trim_start();
    }
    // A referential label ("Fp1-REF", "C3-A1") keeps only the electrode before '-'.
    // Strip trailing dots used by BCI2000 / PhysioNet EEGMMIDB fixed-width EDF+ headers
    // ("Fc5.", "Cz..", "Oz..").
    let base = s.split('-').next().unwrap_or(s).trim().trim_end_matches('.');
    let upper = base.to_ascii_uppercase();
    match upper.as_str() {
        "T3" => "T7".to_string(),
        "T4" => "T8".to_string(),
        "T5" => "P7".to_string(),
        "T6" => "P8".to_string(),
        _ => upper,
    }
}

/// Standard symmetric spherical 10-20 / 10-10 electrode angles: `(label, ecc_deg, az_deg)`.
/// Based on the EasyCap M1 / BioSemi / Oostenveld-Praamstra spherical 10-10 layout
/// (`Cz = 0°`, concentric rings at `23° / 46° / 69° / 92° / 115°`) extended to cover
/// all 94 `standard_1020` positions plus `Nz` (with `T3/T4/T5/T6` aliased in `normalize`).
/// Azimuth: 0 = front, +90 = right, ±180 = back, −90 = left.
#[rustfmt::skip]
const TABLE: &[(&str, f32, f32)] = &[
    // ── Vertex & sagittal midline ──
    ("Cz",   0.0,   0.0),
    ("FCz", 23.0,   0.0), ("CPz", 23.0, 180.0),
    ("Fz",  46.0,   0.0), ("Pz",  46.0, 180.0),
    ("AFz", 69.0,   0.0), ("POz", 69.0, 180.0),
    ("Fpz", 92.0,   0.0), ("Oz",  92.0, 180.0),
    ("Nz", 115.0,   0.0), ("Iz", 115.0, 180.0),
    // ── Frontopolar / anterior-frontal ──
    ("Fp1",  92.0,  -18.0), ("Fp2",  92.0,   18.0),
    ("AF1",  70.0,  -12.0), ("AF2",  70.0,   12.0),
    ("AF3",  74.0,  -25.0), ("AF4",  74.0,   25.0),
    ("AF5",  83.0,  -31.0), ("AF6",  83.0,   31.0),
    ("AF7",  92.0,  -36.0), ("AF8",  92.0,   36.0),
    ("AF9", 115.0,  -36.0), ("AF10",115.0,   36.0),
    // ── Frontal ──
    ("F1",  50.0,  -22.0), ("F2",  50.0,   22.0),
    ("F3",  60.0,  -39.0), ("F4",  60.0,   39.0),
    ("F5",  75.0,  -49.0), ("F6",  75.0,   49.0),
    ("F7",  92.0,  -54.0), ("F8",  92.0,   54.0),
    ("F9", 115.0,  -54.0), ("F10",115.0,   54.0),
    // ── Fronto-central ──
    ("FC1",  32.0,  -45.0), ("FC2",  32.0,   45.0),
    ("FC3",  53.0,  -57.0), ("FC4",  53.0,   57.0),
    ("FC5",  72.0,  -69.0), ("FC6",  72.0,   69.0),
    ("FT7",  92.0,  -72.0), ("FT8",  92.0,   72.0),
    ("FT9", 115.0,  -72.0), ("FT10",115.0,   72.0),
    // ── Central (coronal) ──
    ("C1",  23.0,  -90.0), ("C2",  23.0,   90.0),
    ("C3",  46.0,  -90.0), ("C4",  46.0,   90.0),
    ("C5",  69.0,  -90.0), ("C6",  69.0,   90.0),
    ("T7",  92.0,  -90.0), ("T8",  92.0,   90.0),
    ("T9", 115.0,  -90.0), ("T10",115.0,   90.0),
    // ── Centro-parietal ──
    ("CP1",  32.0, -135.0), ("CP2",  32.0,  135.0),
    ("CP3",  52.0, -123.0), ("CP4",  52.0,  123.0),
    ("CP5",  72.0, -111.0), ("CP6",  72.0,  111.0),
    ("TP7",  92.0, -108.0), ("TP8",  92.0,  108.0),
    ("TP9", 115.0, -108.0), ("TP10",115.0,  108.0),
    // ── Parietal ──
    ("P1",  50.0, -158.0), ("P2",  50.0,  158.0),
    ("P3",  60.0, -141.0), ("P4",  60.0,  141.0),
    ("P5",  75.0, -131.0), ("P6",  75.0,  131.0),
    ("P7",  92.0, -126.0), ("P8",  92.0,  126.0),
    ("P9", 115.0, -126.0), ("P10",115.0,  126.0),
    // ── Parieto-occipital ──
    ("PO1",  70.0, -168.0), ("PO2",  70.0,  168.0),
    ("PO3",  74.0, -155.0), ("PO4",  74.0,  155.0),
    ("PO5",  83.0, -149.0), ("PO6",  83.0,  149.0),
    ("PO7",  92.0, -144.0), ("PO8",  92.0,  144.0),
    ("PO9", 115.0, -144.0), ("PO10",115.0,  144.0),
    // ── Occipital ──
    ("O1",   92.0, -162.0), ("O2",   92.0,  162.0),
    ("O9",  115.0, -162.0), ("O10", 115.0,  162.0),
    // ── Auricular / mastoids ──
    ("A1",  126.0,  -96.0), ("A2",  126.0,   96.0),
    ("M1",  125.5, -108.0), ("M2",  125.5,  108.0),
];

#[cfg(test)]
mod tests {
    use super::*;

    fn pos2(name: &str) -> [f32; 2] {
        lookup(name).unwrap_or_else(|| panic!("{name} should resolve")).pos2
    }

    #[test]
    fn vertex_is_centred() {
        let cz = lookup("Cz").unwrap();
        assert!(cz.pos2[0].abs() < 1e-6 && cz.pos2[1].abs() < 1e-6, "Cz not at origin");
        assert!((cz.pos3[2] - 1.0).abs() < 1e-6, "Cz not at the pole");
    }

    #[test]
    fn hemispheres_are_oriented() {
        // Front is +y, back −y, right +x, left −x (both 2D and 3D consistent).
        assert!(pos2("Fpz")[1] > 0.5, "Fpz should be front (+y)");
        assert!(pos2("Oz")[1]  < -0.5, "Oz should be back (−y)");
        assert!(pos2("T8")[0]  > 0.5, "T8 should be right (+x)");
        assert!(pos2("T7")[0]  < -0.5, "T7 should be left (−x)");
        // A left/right pair mirrors across the sagittal midline.
        let (l, r) = (pos2("C3"), pos2("C4"));
        assert!((l[0] + r[0]).abs() < 1e-5 && (l[1] - r[1]).abs() < 1e-5, "C3/C4 not mirrored");
    }

    #[test]
    fn positions_lie_on_unit_sphere() {
        for &(label, ..) in TABLE {
            let p = lookup(label).unwrap().pos3;
            let n = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
            assert!((n - 1.0).abs() < 1e-5, "{label} off the unit sphere: |p|={n}");
        }
    }

    #[test]
    fn normalization_handles_real_labels() {
        // Prefix, reference suffix, and case are all stripped.
        assert_eq!(lookup("EEG Fp1-REF"), lookup("Fp1"));
        assert_eq!(lookup("  fp1  "),      lookup("Fp1"));
        assert_eq!(lookup("C3-A1"),        lookup("C3"));
        // Legacy temporal names alias onto the modern ones.
        assert_eq!(lookup("T3"), lookup("T7"));
        assert_eq!(lookup("T6"), lookup("P8"));
    }

    #[test]
    fn non_standard_names_are_unplaced() {
        assert!(lookup("EKG").is_none());
        assert!(lookup("Status").is_none());
        assert!(lookup("").is_none());
    }

    #[test]
    fn place_splits_known_and_unknown() {
        let names = ["Fp1", "EKG", "Cz", "Trigger", "O2"].map(String::from);
        let p = place(&names);
        assert_eq!(p.placed.iter().map(|(i, _)| *i).collect::<Vec<_>>(), vec![0, 2, 4]);
        assert_eq!(p.unplaced, vec![1, 3]);
    }

    #[test]
    fn from_xyz_projects_axes() {
        // Straight up (+z) → the disc centre / the pole.
        let up = Electrode::from_xyz([0.0, 0.0, 2.0]);
        assert!(up.pos2[0].abs() < 1e-6 && up.pos2[1].abs() < 1e-6, "up not centred");
        assert!((up.pos3[2] - 1.0).abs() < 1e-6);
        // Front (+y) and right (+x) sit on their axes at the equator (r = 1).
        let front = Electrode::from_xyz([0.0, 1.0, 0.0]);
        assert!(front.pos2[0].abs() < 1e-6 && (front.pos2[1] - 1.0).abs() < 1e-5);
        let right = Electrode::from_xyz([3.0, 0.0, 0.0]);
        assert!((right.pos2[0] - 1.0).abs() < 1e-5 && right.pos2[1].abs() < 1e-6);
    }

    #[test]
    fn measured_placement_keys_and_orients() {
        // A symmetric front/back/left/right/up set (centroid on the z-axis, so
        // recentring keeps the left/right and front/back symmetry).
        let els = [
            ("Fpz", [0.0, 1.0, 0.2]), ("Oz", [0.0, -1.0, 0.2]),
            ("T7", [-1.0, 0.0, 0.2]), ("T8", [1.0, 0.0, 0.2]),
            ("Cz", [0.0, 0.0, 1.0]),
        ].map(|(n, p)| (n.to_string(), p));
        let map = place_measured(&els);
        assert_eq!(map.len(), 5);
        // Lookups go through the same normalisation as channel names.
        let front = map.get(&match_key("EEG Fpz-REF")).expect("Fpz present");
        let right = map.get(&match_key("T8")).expect("T8 present");
        assert!(front.pos2[1] > 0.0, "Fpz should project toward +y");
        assert!(right.pos2[0] > 0.0, "T8 should project toward +x");
        // Cz (highest, on the z-axis) is nearer the centre than the rim electrodes.
        let cz = map.get(&match_key("Cz")).unwrap();
        let cz_r    = cz.pos2[0].hypot(cz.pos2[1]);
        let front_r = front.pos2[0].hypot(front.pos2[1]);
        assert!(cz_r < front_r, "Cz should sit nearer the disc centre than Fpz");
    }

    #[test]
    fn trailing_dots_from_bci2000_edf_resolve() {
        assert_eq!(canonical("Fc5."), Some("FC5"));
        assert_eq!(canonical("Cz.."), Some("Cz"));
        assert_eq!(canonical("Oz.."), Some("Oz"));
        assert_eq!(canonical("C3.."), Some("C3"));
        assert!(lookup("Pz..").is_some());
    }

    #[test]
    fn sphere_fit_recovers_hemisphere_origin() {
        let origin = [0.01, -0.02, -0.01];
        let r = 0.095;
        let mut els = Vec::new();
        // 32 points on the upper hemisphere (ecc in 0..=90 deg): centroid is strongly
        // biased in +z, whereas the 4×4 LSQ sphere fit recovers `origin` exactly.
        els.push(("Cz".to_string(), [origin[0], origin[1], origin[2] + r]));
        for ring in 1..=3 {
            let ecc = (ring as f64) * 30.0_f64.to_radians();
            let count = if ring == 3 { 12 } else { 10 };
            for k in 0..count {
                let az = 2.0 * std::f64::consts::PI * (k as f64) / (count as f64);
                let p = [
                    origin[0] + r * ecc.sin() * az.sin(),
                    origin[1] + r * ecc.sin() * az.cos(),
                    origin[2] + r * ecc.cos(),
                ];
                let lbl = if ring == 3 && k == 0 { "Fpz".to_string() } else { format!("E{ring}_{k}") };
                els.push((lbl, p));
            }
        }
        let pts: Vec<[f64; 3]> = els.iter().map(|(_, p)| *p).collect();
        let fit = fit_sphere_center(&pts).expect("sphere fit should succeed");
        for k in 0..3 {
            assert!((fit[k] - origin[k]).abs() < 1e-9, "origin[{k}]: got {} vs {}", fit[k], origin[k]);
        }
        let map = place_measured(&els);
        let fpz = map.get(&match_key("Fpz")).expect("Fpz present");
        assert!(fpz.pos3[2].abs() < 1e-6, "equator electrode must stay at z=0, got {}", fpz.pos3[2]);
    }

    #[test]
    fn extended_10_10_includes_biosemi_and_mastoids() {
        for lbl in ["P9", "P10", "M1", "M2", "A1", "A2", "FT9", "FT10", "TP9", "TP10", "PO9", "PO10"] {
            assert!(lookup(lbl).is_some(), "expected standard 10-10 electrode {lbl} to resolve");
        }
    }

    #[test]
    fn non_ascii_labels_do_not_panic() {
        for lbl in ["SpO₂", "EEGµ", "Ch1°", "µV-Fp1"] {
            let _ = lookup(lbl);
            let _ = match_key(lbl);
        }
        assert!(lookup("EEG Fp1").is_some());
    }
}
