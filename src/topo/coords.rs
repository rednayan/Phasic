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

/// Resolve measured electrode positions (e.g. BIDS `electrodes.tsv`) into a
/// `match_key → Electrode` map.  Positions are recentred on their centroid (so
/// the head origin is the electrode cloud's centre) and projected onto the unit
/// sphere, making the result independent of the file's units and absolute
/// origin.  Used to override the idealised 10-20 table per dataset.
pub fn place_measured(electrodes: &[(String, [f64; 3])]) -> std::collections::HashMap<String, Electrode> {
    if electrodes.is_empty() {
        return std::collections::HashMap::new();
    }
    let n = electrodes.len() as f64;
    let mut c = [0.0f64; 3];
    for (_, p) in electrodes {
        for k in 0..3 { c[k] += p[k]; }
    }
    for k in 0..3 { c[k] /= n; }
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
    // Drop a leading "EEG " channel-type marker (case-insensitive).
    if s.len() >= 4 && s[..4].eq_ignore_ascii_case("eeg ") {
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

/// Idealised 10-20 / 10-10 electrode angles: `(label, ecc_deg, az_deg)`.
/// Azimuth: 0 = front, +90 = right, ±180 = back, −90 = left.  Right-hemisphere
/// entries mirror their left counterparts (`az` sign flipped).
#[rustfmt::skip]
const TABLE: &[(&str, f32, f32)] = &[
    // ── Midline (sagittal) ──
    ("Nz", 90.0, 0.0),   ("Fpz", 72.0, 0.0),  ("AFz", 54.0, 0.0),  ("Fz", 36.0, 0.0),
    ("FCz", 18.0, 0.0),  ("Cz", 0.0, 0.0),    ("CPz", 18.0, 180.0),("Pz", 36.0, 180.0),
    ("POz", 54.0, 180.0),("Oz", 72.0, 180.0), ("Iz", 90.0, 180.0),
    // ── Frontopolar / anterior-frontal ──
    ("Fp1", 81.0, -18.0),("Fp2", 81.0, 18.0),
    ("AF7", 81.0, -54.0),("AF3", 69.0, -32.0),("AF4", 69.0, 32.0), ("AF8", 81.0, 54.0),
    // ── Frontal ──
    ("F7", 72.0, -72.0), ("F5", 66.0, -56.0), ("F3", 55.0, -40.0), ("F1", 44.0, -24.0),
    ("F2", 44.0, 24.0),  ("F4", 55.0, 40.0),  ("F6", 66.0, 56.0),  ("F8", 72.0, 72.0),
    // ── Fronto-central ──
    ("FT7", 72.0, -81.0),("FC5", 60.0, -73.0),("FC3", 48.0, -60.0),("FC1", 33.0, -43.0),
    ("FC2", 33.0, 43.0), ("FC4", 48.0, 60.0), ("FC6", 60.0, 73.0), ("FT8", 72.0, 81.0),
    // ── Central (coronal) ──
    ("T9", 104.0, -90.0),("T7", 90.0, -90.0), ("C5", 72.0, -90.0), ("C3", 54.0, -90.0), ("C1", 36.0, -90.0),
    ("C2", 36.0, 90.0),  ("C4", 54.0, 90.0),  ("C6", 72.0, 90.0),  ("T8", 90.0, 90.0),  ("T10", 104.0, 90.0),
    // ── Centro-parietal ──
    ("TP7", 72.0, -99.0),("CP5", 60.0, -107.0),("CP3", 48.0, -120.0),("CP1", 33.0, -137.0),
    ("CP2", 33.0, 137.0),("CP4", 48.0, 120.0),("CP6", 60.0, 107.0),("TP8", 72.0, 99.0),
    // ── Parietal ──
    ("P7", 72.0, -108.0),("P5", 64.0, -124.0),("P3", 55.0, -140.0),("P1", 45.0, -156.0),
    ("P2", 45.0, 156.0), ("P4", 55.0, 140.0), ("P6", 64.0, 124.0), ("P8", 72.0, 108.0),
    // ── Parieto-occipital ──
    ("PO7", 81.0, -126.0),("PO3", 69.0, -148.0),("PO4", 69.0, 148.0),("PO8", 81.0, 126.0),
    // ── Occipital ──
    ("O1", 81.0, -162.0),("O2", 81.0, 162.0),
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
}
