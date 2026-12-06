//! Signal semantics — what a channel actually *is*.
//!
//! Everything downstream of decode used to assume EEG in microvolts: the scale bar
//! printed "µV/div", and the exporter stamped `uV`.  That is fine while the only modality
//! is EEG, and quietly wrong the moment an accelerometer arrives — it plots, but it is
//! mislabelled, and a BDF export quantises ±2 g onto an EEG range, spending most of its
//! 24 bits on headroom that can never occur.
//!
//! This module is the fix, and the reason a *fourth* modality will be nearly free: a
//! channel carries its [`ChannelKind`], its `unit`, and its `group`, and the plot,
//! exporter and recorder read those instead of assuming.  There is deliberately **no plot
//! type per modality** — an accelerometer trace is drawn exactly like an EEG trace; only
//! the unit, the sensible scale and the grouping differ, and those are *data*.
//!
//! [`phys_range_for`] exists for BDF, whose fixed-point grid has to be told what range to
//! cover.  Live recording no longer needs it: an XDF session stores `f32` as it arrived, so
//! there is no grid, no range to guess, and nothing to clip.
//!
//! Semantics are **discovered, not hardcoded**: LSL streams may declare a channel's type
//! and unit in their XML metadata, and many devices declare nothing useful — so
//! [`ChannelKind::infer`] falls back to the channel name.  Nothing here is specific to one
//! device.
//!
//! Pure layer: no UI, no IO, unit-tested in isolation.

/// What a channel measures.  Drives its unit, its natural scale, and how it groups with
/// its siblings.  `Misc` is the honest answer when a device tells us nothing.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, serde::Serialize, serde::Deserialize)]
pub enum ChannelKind {
    #[default]
    Eeg,
    Eog,
    Ecg,
    Emg,
    /// Linear acceleration (x/y/z).
    Accel,
    /// Angular rate (x/y/z).
    Gyro,
    /// Magnetic field (x/y/z).
    Mag,
    /// Orientation as a quaternion (w/x/y/z) — dimensionless, each component in ±1.
    /// Either published by an IMU that fuses on-chip, or *derived* by our own fusion.
    Quat,
    /// Orientation as Euler angles (roll/pitch/yaw), in degrees.  Same two origins as
    /// [`ChannelKind::Quat`], and shares its group so the two read on one scale.
    Euler,
    /// Audio waveform (mic, stimulus, etc.) — normalised float samples, ~±1.
    Audio,
    Ppg,
    /// Electrodermal activity / galvanic skin response.
    Eda,
    Resp,
    /// Blood-oxygen saturation (pulse oximetry), a percentage 0–100 %.  A staple of
    /// polysomnography recordings.
    Spo2,
    /// Body position / posture — a discrete state (supine / left / right / prone),
    /// recorded as a small coded number.  A PSG channel.
    Position,
    /// Snoring sensor — a respiratory sound amplitude.  A PSG channel; kept distinct
    /// from `Audio` because it is an un-normalised effort trace, not a waveform.
    Snore,
    /// Body / skin / core temperature, in degrees Celsius.  A PSG channel.
    Temp,
    /// Unknown — plotted, but excluded from EEG-only analyses.
    Misc,
}

/// Everything intrinsic to a channel kind, in **one table row** rather than scattered
/// across parallel `match`es.  This is the seam that makes "many modalities" tractable:
/// a new kind is a variant plus a single arm in [`ChannelKind::info`] plus its name
/// patterns — not an edit to six separate functions.
pub struct KindInfo {
    /// Conventional unit when the stream declares none.
    pub unit:         &'static str,
    /// Full-scale ± range in that unit, for BDF encoding (see [`phys_range_for`]).
    pub phys_range:   f64,
    /// Fixed display span for kinds whose range is *inherent* (orientation); `None` for
    /// amplitude-varying signals, which auto-range.
    pub display_span: Option<f64>,
    /// The vertical-scale group this kind shares with its siblings.
    pub group:        &'static str,
    /// Whether EEG-only analyses (PSD / ICA / ASR / topomap) apply to it.
    pub electrophys:  bool,
}

impl ChannelKind {
    /// The one place a kind's intrinsic properties live.  Every accessor below reads from
    /// here, so adding a modality means filling in exactly one row.
    pub const fn info(self) -> KindInfo {
        use ChannelKind::*;
        // Fields: unit, phys_range, display_span, group, electrophys.
        match self {
            // Electrophysiology — µV, generous range (electrode DC offset), one shared
            // "signal" lane as on a paper chart.
            Eeg | Eog | Ecg | Emg =>
                KindInfo { unit: "µV", phys_range: 375_000.0, display_span: None, group: "signal", electrophys: true },
            // IMU — each axis-triple shares a group; ranges sized to the widest consumer
            // hardware so nothing clips (a declared milli-unit scales these, see
            // `phys_range_for`).
            Accel => KindInfo { unit: "g",   phys_range: 16.0,    display_span: None,        group: "accel",       electrophys: false },
            Gyro  => KindInfo { unit: "°/s", phys_range: 4_000.0, display_span: None,        group: "gyro",        electrophys: false },
            Mag   => KindInfo { unit: "µT",  phys_range: 5_000.0, display_span: None,        group: "mag",         electrophys: false },
            // Orientation — an inherent range, so it is *pinned*, not auto-ranged.  A
            // quaternion is dimensionless (empty unit → bare number).
            Quat  => KindInfo { unit: "",    phys_range: 1.0,     display_span: Some(2.0),   group: "orientation", electrophys: false },
            Euler => KindInfo { unit: "°",   phys_range: 360.0,   display_span: Some(360.0), group: "orientation", electrophys: false },
            // Audio — normalised float, **pinned to full scale** (±1 = 0 dBFS) like every
            // DAW/waveform view, so headroom and clipping read directly off the lane; a
            // quiet stream shows small (its true level), and the live level meter reports
            // the actual dBFS.  Span 2.0 = ±1.
            Audio => KindInfo { unit: "dBFS", phys_range: 2.0, display_span: Some(2.0), group: "audio", electrophys: false },
            // Other biosignals — kept as their own groups; unknown ranges stay generous.
            Ppg   => KindInfo { unit: "a.u.", phys_range: 1e6, display_span: None, group: "ppg",    electrophys: false },
            Eda   => KindInfo { unit: "µS",   phys_range: 1e6, display_span: None, group: "eda",    electrophys: false },
            Resp  => KindInfo { unit: "a.u.", phys_range: 1e6, display_span: None, group: "resp",   electrophys: false },
            // PSG modalities — SpO2 has a real bounded % range (so it encodes tightly when
            // declared); position/snore are open-ended like resp.  None are electrophys.
            Spo2     => KindInfo { unit: "%",    phys_range: 100.0, display_span: None, group: "spo2",     electrophys: false },
            Position => KindInfo { unit: "",     phys_range: 1e6,   display_span: None, group: "position", electrophys: false },
            Snore    => KindInfo { unit: "a.u.", phys_range: 1e6,   display_span: None, group: "snore",    electrophys: false },
            Temp     => KindInfo { unit: "°C",   phys_range: 100.0, display_span: None, group: "temp",     electrophys: false },
            Misc  => KindInfo { unit: "a.u.", phys_range: 1e6, display_span: None, group: "signal", electrophys: false },
        }
    }

    /// Conventional unit when the stream declares none — an explicitly declared unit
    /// always wins (see [`ChannelMeta::resolve`]).
    pub fn default_unit(self) -> &'static str { self.info().unit }

    /// Full-scale ± range in the kind's conventional unit, for BDF encoding.  Wide enough
    /// to never clip a realistic device, tight enough not to waste the 24-bit grid.
    pub fn phys_range(self) -> f64 { self.info().phys_range }

    /// Fixed full-scale display span for a kind whose range is *inherent* (orientation);
    /// `None` for amplitude-varying signals, which auto-range to fit.
    pub fn display_span(self) -> Option<f64> { self.info().display_span }

    /// The group a channel of this kind belongs to — channels in a group share one
    /// vertical scale so their axes stay comparable.
    pub fn group(self) -> &'static str { self.info().group }

    /// Whether EEG-only analyses (PSD, ICA, ASR, topomap) should treat this as brain
    /// signal.  An accelerometer run through ICA is nonsense, not insight.
    pub fn is_electrophys(self) -> bool { self.info().electrophys }

    /// Infer the kind from whatever the stream actually told us.  `stream_type` is LSL's
    /// stream-level type ("EEG", "Gyroscope", …), `ch_type` the per-channel one (often
    /// absent), `name` the channel label.  Most specific wins: an explicit channel type
    /// beats the stream's, which beats guessing from the name.
    ///
    /// Deliberately forgiving — devices spell these every possible way — and it always
    /// terminates at `Misc` rather than pretending something is EEG.
    pub fn infer(stream_type: &str, ch_type: &str, name: &str) -> ChannelKind {
        for hint in [ch_type, stream_type, name] {
            if let Some(k) = Self::from_hint(hint) {
                return k;
            }
        }
        ChannelKind::Misc
    }

    /// Match one free-text hint, case- and separator-insensitively.
    fn from_hint(hint: &str) -> Option<ChannelKind> {
        let h: String = hint.to_ascii_lowercase();
        let h = h.trim();
        if h.is_empty() {
            return None;
        }

        // Terse axis names (`ax`/`gy`/`mz`) are common — explorepy's ORN uses exactly
        // these.  They must be matched **whole**, not as substrings: "max" contains "ax",
        // and an EEG label could easily contain any two letters.  Exact-match first, so a
        // short name is decided here and never reaches the substring pass below.
        const SHORT: &[(&str, ChannelKind)] = &[
            ("ax", ChannelKind::Accel), ("ay", ChannelKind::Accel), ("az", ChannelKind::Accel),
            ("gx", ChannelKind::Gyro),  ("gy", ChannelKind::Gyro),  ("gz", ChannelKind::Gyro),
            ("mx", ChannelKind::Mag),   ("my", ChannelKind::Mag),   ("mz", ChannelKind::Mag),
            // Standard AASM clinical PSG abbreviations (exact-matched so short tokens like
            // "e1"/"abd" never false-match arbitrary EEG labels).
            ("e1", ChannelKind::Eog),    ("e2", ChannelKind::Eog),
            ("e1-m1", ChannelKind::Eog), ("e1-m2", ChannelKind::Eog),
            ("e2-m1", ChannelKind::Eog), ("e2-m2", ChannelKind::Eog),
            ("loc", ChannelKind::Eog),   ("roc", ChannelKind::Eog),
            ("abd", ChannelKind::Resp),  ("chest", ChannelKind::Resp),
            ("status", ChannelKind::Misc), ("trig", ChannelKind::Misc),
            ("misc", ChannelKind::Misc), ("other", ChannelKind::Misc),
        ];
        if let Some(&(_, k)) = SHORT.iter().find(|(s, _)| *s == h) {
            return Some(k);
        }
        // Substring matching, longest/most-specific patterns first — "gyroscope" must not
        // be caught by a bare "g", and "mag" must not catch "magnitude"-free EEG labels.
        const PATTERNS: &[(&str, ChannelKind)] = &[
            // Orientation first: some IMUs fuse on-chip and publish this instead of
            // (or alongside) the raw axes, and it is also what our own fusion emits.
            ("quat",   ChannelKind::Quat),  ("orientation", ChannelKind::Quat),
            ("attitude", ChannelKind::Quat),
            ("euler",  ChannelKind::Euler),
            ("roll",   ChannelKind::Euler), ("pitch", ChannelKind::Euler),
            ("yaw",    ChannelKind::Euler),
            ("accel",  ChannelKind::Accel), ("acc",   ChannelKind::Accel),
            ("gyro",   ChannelKind::Gyro),
            ("magnet", ChannelKind::Mag),   ("mag",   ChannelKind::Mag),
            ("eeg",    ChannelKind::Eeg),
            // "ExG" is the umbrella term for electrophysiology (EEG/EMG/ECG) that several
            // vendors use as their stream type — Mentalab's among them.  Treat it as EEG:
            // it is electrophysiology in µV, which is all the distinction drives.
            ("exg",    ChannelKind::Eeg),
            ("eog",    ChannelKind::Eog),
            ("ecg",    ChannelKind::Ecg),   ("ekg",   ChannelKind::Ecg),
            ("emg",    ChannelKind::Emg),
            // Leg/limb & submental chin movement in PSG are EMG traces — electrophysiology
            // (Emg), not a modality of its own — matched before the generic biosignals.
            ("tibial", ChannelKind::Emg),   ("leg",   ChannelKind::Emg),
            ("chin",   ChannelKind::Emg),   ("subment", ChannelKind::Emg),
            ("ppg",    ChannelKind::Ppg),
            ("eda",    ChannelKind::Eda),   ("gsr",   ChannelKind::Eda),
            // Pulse oximetry — before "resp" so an "SpO2" label is never mis-caught.
            ("spo2",   ChannelKind::Spo2),  ("sao2",  ChannelKind::Spo2),
            ("snore",  ChannelKind::Snore),
            ("position", ChannelKind::Position), ("posture", ChannelKind::Position),
            // Temperature (body/skin/core) — before "resp" so it isn't shadowed.
            ("temp",   ChannelKind::Temp),
            // Respiratory effort / airflow sensors common to polysomnography.  A nasal
            // "thermistor" measures airflow, not temperature — so it maps to Resp.
            ("resp",   ChannelKind::Resp),  ("airflow", ChannelKind::Resp),
            ("nasal",  ChannelKind::Resp),  ("thorax",  ChannelKind::Resp),
            ("chest",  ChannelKind::Resp),  ("effort",  ChannelKind::Resp),
            ("abdom",  ChannelKind::Resp),  ("cannula", ChannelKind::Resp),
            ("thermistor", ChannelKind::Resp), ("pleth", ChannelKind::Resp),
            ("audio",  ChannelKind::Audio), ("mic",   ChannelKind::Audio),
            ("status", ChannelKind::Misc),  ("trigger", ChannelKind::Misc),
        ];
        PATTERNS.iter().find(|(p, _)| h.contains(p)).map(|&(_, k)| k)
    }
}

/// Normalise a unit string to one spelling, so equivalent units compare equal.
///
/// Devices spell the same unit many ways — `uV` / `µV` / `microvolt`, `dps` / `deg/s`,
/// and `1` for a dimensionless quantity.  Getting this wrong is not cosmetic: `uV` failing
/// to match `µV` would look like a *micro-prefixed* form of volts and blow the EEG
/// encoding range up by 10⁶, wrecking its precision.
pub fn canonical_unit(unit: &str) -> String {
    let t = unit.trim();
    match t.to_ascii_lowercase().as_str() {
        "uv" | "µv" | "microvolt" | "microvolts" => "µV".to_string(),
        "uv/m2" | "µv/m²" | "µv/m2" | "uv/m²"    => "µV/m²".to_string(),
        "dps" | "deg/s" | "degrees/s" | "°/s"    => "°/s".to_string(),
        "ut" | "µt" | "microtesla"               => "µT".to_string(),
        // A dimensionless quantity (a quaternion component): print as a bare number.
        "1" | "unitless" | "none" | "n/a"        => String::new(),
        _ => t.to_string(),
    }
}

/// Multiplier taking a physical value in `unit` into the internal *display space* the
/// plot and overview cache work in.  Electrophysiology is unified to microvolts, so the
/// voltage units convert to µV (µV → 1, mV → 1000, V → 1e6, nV → 1e-3); **every other
/// modality keeps its own units** (factor 1), so an SpO2 %, a temperature °C or an
/// accelerometer g reads on its own natural scale rather than a spurious ×10⁶.  A decode
/// multiplies a channel's physical samples by this; a scale read-out divides `per_row`
/// back by it — so the internal magnitude and the printed unit always agree.
pub fn uv_factor(unit: &str) -> f64 {
    match unit.trim().to_ascii_lowercase().as_str() {
        "uv" | "µv" | "μv" | "microvolt" | "microvolts" => 1.0,
        "mv" | "millivolt" | "millivolts"               => 1e3,
        "v"  | "volt" | "volts"                         => 1e6,
        "nv" | "nanovolt" | "nanovolts"                 => 1e-3,
        _                  => 1.0,
    }
}

/// Split a metric prefix off `unit`, returning `(multiplier, base unit)` — `mg` → `(1000,
/// "g")`.  The multiplier converts *base → this unit*, so ±16 g becomes ±16 000 mg.
fn split_prefix(unit: &str) -> Option<(f64, String)> {
    // Longest first, so "milli" is not mistaken for "m" + "illi".
    for (p, mult) in [("milli", 1e3), ("micro", 1e6), ("kilo", 1e-3),
                      ("m", 1e3), ("µ", 1e6), ("u", 1e6), ("k", 1e-3)] {
        if let Some(rest) = unit.strip_prefix(p) {
            if !rest.is_empty() {
                return Some((mult, canonical_unit(rest)));
            }
        }
    }
    None
}

/// The BDF encoding range (±) for a channel of `kind` reporting in `unit`.
///
/// `declared` says whether the *stream itself* told us the unit.  That distinction is the
/// whole point:
///
/// - **Declared, and recognisably the kind's unit** (possibly metric-prefixed) → we know
///   the magnitude exactly, so use a tight grid and keep the full 24 bits.  `mg` scales
///   ±16 g to ±16 000 mg — which is what stops an Explore-style stream being clipped.
/// - **Anything else** — undeclared, or declared in a unit we cannot relate to the one we
///   expect (`mgauss` vs `µT`, `m/s²` vs `g`) → we do *not* know the scale, and a guess
///   that is too tight destroys the recording, while one that is too wide merely costs
///   resolution.  So be generous.  Lost precision is recoverable; clipped data is not.
pub fn phys_range_for(kind: ChannelKind, unit: &str, declared: bool) -> f64 {
    let base = kind.phys_range();
    // EEG's own range is already generous enough to hold anything realistic.
    let generous = if kind.is_electrophys() { base } else { base.max(1e6) };
    if !declared {
        return generous;
    }
    let u  = canonical_unit(unit);
    let du = canonical_unit(kind.default_unit());
    if u == du {
        return base;                       // exactly the expected unit
    }
    match split_prefix(&u) {
        // A prefixed form of the expected unit — scale the grid with it.
        Some((mult, rest)) if rest == du => base * mult,
        // Declared, but in something we cannot relate to what we expected.  We know the
        // number; we do not know its scale.  Refuse to be tight.
        _ => generous,
    }
}

/// One channel's semantics.  Travels with the source, so the plot, exporter and recorder
/// can each ask rather than assume.
#[derive(Clone, Debug)]
pub struct ChannelMeta {
    pub name:  String,
    pub kind:  ChannelKind,
    /// Physical unit as it should be displayed and recorded — the stream's declared unit
    /// when it gave one, else the kind's conventional default.
    pub unit:  String,
    /// Whether `unit` came from the *stream* rather than being our guess.  Drives how
    /// tightly the channel may be encoded — see [`phys_range_for`].
    pub unit_declared: bool,
    /// Channels sharing a group share a vertical scale.
    pub group: String,
}

impl ChannelMeta {
    /// Resolve a channel's semantics from whatever the stream published.  Empty strings
    /// mean "not declared", which is the common case.
    pub fn resolve(name: &str, stream_type: &str, ch_type: &str, declared_unit: &str) -> Self {
        let kind = ChannelKind::infer(stream_type, ch_type, name);
        let unit_declared = !declared_unit.trim().is_empty();
        // Audio level is *always* displayed in dBFS — it is a display convention, not a
        // property of the samples, so whatever raw unit a stream declares for its audio
        // (`au`, `1`, even volts) is ignored for display.  Every other kind honours a
        // declared unit (`uV` → `µV`, `1` → dimensionless), else takes the kind default.
        let is_trigger = {
            let n = name.trim().to_ascii_lowercase();
            let t = ch_type.trim().to_ascii_lowercase();
            n == "status" || n == "trig" || n.contains("trigger") || t == "trig" || t == "status"
        };
        let unit = if kind == ChannelKind::Audio {
            kind.default_unit().to_string()        // "dBFS"
        } else if is_trigger && !unit_declared {
            String::new()                          // unitless digital trigger codes
        } else if unit_declared {
            canonical_unit(declared_unit)
        } else {
            kind.default_unit().to_string()
        };
        ChannelMeta {
            name: name.to_string(), kind, unit, unit_declared,
            group: kind.group().to_string(),
        }
    }

    /// Resolve a *file* channel's semantics from its name + declared unit.  A file
    /// (BDF/EDF) carries no stream/channel type, so the kind is inferred from the name:
    /// a name that matches a specific modality (ECG, SpO2, airflow, accelerometer, …)
    /// wins.  An unrecognised channel recorded in **microvolts** falls back to `Eeg` —
    /// the long-standing file convention that "a BDF/EDF recording is EEG in µV until
    /// something says otherwise" — so ordinary EEG files (whose bare 10-20 electrode
    /// names match nothing) keep their EEG typing, and with it PSD / ICA / topomap.  A
    /// non-µV unknown stays `Misc` rather than being mislabelled brain signal.
    pub fn resolve_file(name: &str, declared_unit: &str) -> Self {
        let mut m = ChannelMeta::resolve(name, "", "", declared_unit);
        if m.kind == ChannelKind::Misc && canonical_unit(declared_unit) == "µV" {
            m.kind  = ChannelKind::Eeg;
            m.group = ChannelKind::Eeg.group().to_string();
        }
        m
    }

    /// This channel's BDF encoding range — see [`phys_range_for`].
    pub fn phys_range(&self) -> f64 {
        phys_range_for(self.kind, &self.unit, self.unit_declared)
    }

    /// The plain-EEG default, for every file source (a BDF/EDF recording is EEG in µV
    /// until something says otherwise), so those paths need no changes at all.
    pub fn eeg(name: &str) -> Self {
        ChannelMeta {
            name:  name.to_string(),
            kind:  ChannelKind::Eeg,
            unit:  ChannelKind::Eeg.default_unit().to_string(),
            unit_declared: false,
            group: ChannelKind::Eeg.group().to_string(),
        }
    }
}

/// Per-channel display gains that put every *group* on its own vertical scale.
///
/// A row on the plot is a fixed height.  If every channel were drawn at its raw
/// magnitude, a gyroscope swinging ±500 °/s and an accelerometer moving ±0.2 g would
/// share one scale and the accelerometer would be a flat line.  So each group gets the
/// scale *it* needs, and the returned gain maps that group's samples onto the common row
/// height: `plotted = value × gain[ch]`.
///
/// Within a group the gain is **shared**, deliberately — three accelerometer axes scaled
/// independently could not be compared against each other, which is the whole reason to
/// plot them together.
///
/// Returns the gains, plus each group's scale in its own unit (what one row *means*, for
/// the read-out).  `ranges[ch]` is the channel's robust spread; `row_height` is the scale
/// the reference group already sits at, so a single-group document (every EEG file) comes
/// back with all-1.0 gains and is completely unaffected.
pub fn group_gains(
    meta:       &[ChannelMeta],
    ranges:     &[f64],
    row_height: f64,
) -> (Vec<f64>, Vec<GroupScale>) {
    let n = meta.len();
    if n == 0 || ranges.len() < n || row_height <= 0.0 {
        return (vec![1.0; n], Vec::new());
    }

    // One scale per group.  A group whose kind has an *inherent* range (orientation) is
    // pinned to it; everything else gets the same treatment a single-modality document
    // does — the *median* channel's robust spread with headroom, on the fine ladder
    // (`data::row_height_from_spreads`), so one loud or dead channel in a group can't
    // flatten the rest of it.  `fixed` carries a bounded group's span untouched.
    let mut groups: Vec<(GroupScale, Option<f64>, Vec<f64>)> = Vec::new();
    for (i, m) in meta.iter().enumerate() {
        let r = ranges[i].max(0.0);
        match groups.iter_mut().find(|(g, _, _)| g.group == m.group) {
            Some((_, _, rs)) => rs.push(r),
            None => groups.push((
                GroupScale { group: m.group.clone(), unit: m.unit.clone(), per_row: 0.0 },
                m.kind.display_span(),
                vec![r],
            )),
        }
    }
    let mut groups: Vec<GroupScale> = groups.into_iter().map(|(mut g, fixed, rs)| {
        let axes = meta.iter().filter(|m| m.group == g.group).all(|m| axis_index(&m.name).is_some());
        g.per_row = match fixed {
            Some(span) => span,                                             // inherent range
            None => group_scale(&rs, axes).unwrap_or(1.0),
        };
        g
    }).collect();

    // A single *unbounded* group is the existing world: it simply *is* the reference scale
    // (`row_height`, which for a live view auto-ranges), gain 1.0 — an EEG file is exactly
    // this, and stays untouched.  A single *bounded* group (a quaternion-only device) is
    // not: its scale is its inherent span, mapped onto the row, so it does not auto-range.
    let single_unbounded = groups.len() <= 1
        && meta.first().is_none_or(|m| m.kind.display_span().is_none());
    if single_unbounded {
        for g in groups.iter_mut() {
            g.per_row = row_height;
        }
        return (vec![1.0; n], groups);
    }

    // Otherwise every channel's gain maps its group's scale onto the common row height.
    let gains = meta.iter().map(|m| {
        let span = groups.iter().find(|g| g.group == m.group).map_or(row_height, |g| g.per_row);
        if span > 0.0 { row_height / span } else { 1.0 }
    }).collect();
    (gains, groups)
}

/// One channel group's vertical scale from its channels' robust spreads.
///
/// Separate leads (EEG, EMG, …) use the median-channel rule (`data::row_height_from_spreads`)
/// so one bad lead can't flatten the rest.  The axes of **one sensor** (`axes`: every channel
/// named …x/…y/…z) are different: they share a scale so they stay comparable, and the axis
/// that is actually moving is the one that matters — the median would let it clip.  So an
/// axis group fits its largest axis (with the classic 1.25 headroom, it *is* the max).
pub fn group_scale(spreads: &[f64], axes: bool) -> Option<f64> {
    if axes {
        let m = spreads.iter().copied().filter(|r| r.is_finite()).fold(0.0_f64, f64::max);
        (m > 0.0).then(|| crate::data::nice_scale(m * 1.25))
    } else {
        crate::data::row_height_from_spreads(spreads)
    }
}

/// What one plot row means for a channel group, in that group's own unit — the scale
/// read-out.  Every group is normalised to the same row height, so a single scale bar
/// still describes them all; it just needs one line per group.
#[derive(Clone, Debug)]
pub struct GroupScale {
    pub group:   String,
    pub unit:    String,
    /// Amount of `unit` spanned by one row.
    pub per_row: f64,
}

/// Which spatial axis a channel is, from its name — `acc_x`/`ax` → 0, `…y` → 1, `…z` → 2,
/// `quat_w` → 3.  `None` when the name carries no axis (an EEG electrode).
///
/// Used only for *colour*: the three axes of a sensor are otherwise three identical lines
/// and impossible to tell apart, which is the whole difficulty of reading an IMU trace.
pub fn axis_index(name: &str) -> Option<usize> {
    let n = name.trim().to_ascii_lowercase();
    let last = n.chars().last()?;
    // Guard against an EEG label that merely happens to end in one of these letters — the
    // 10-20 system is full of them (`Fz`, `Cz`, `Pz`, `Oz`).  An axis suffix is either a
    // *terse sensor* name (`ax`/`gy`/`mz` — two chars, led by the sensor's initial) or a
    // suffix after a separator (`acc_x`, `quat.w`, `Acc X`).
    let terse = n.len() == 2 && n.starts_with(['a', 'g', 'm']);
    let after_sep = n.len() > 2
        && n.chars().nth(n.len() - 2).is_some_and(|c| matches!(c, '_' | '.' | '-' | ' '));
    if !(terse || after_sep) {
        return None;
    }
    match last {
        'x' => Some(0),
        'y' => Some(1),
        'z' => Some(2),
        'w' => Some(3),
        _ => None,
    }
}

/// Linear amplitude → decibels relative to full scale (0 dBFS = ±1).  A silent signal
/// floors at [`DBFS_FLOOR`] rather than −∞.  This is the audio-native level unit — the
/// waveform is pinned to full scale, and this reports how loud it actually is.
pub const DBFS_FLOOR: f64 = -120.0;
pub fn linear_to_dbfs(amp: f64) -> f64 {
    let a = amp.abs();
    if a <= 1e-6 { DBFS_FLOOR } else { (20.0 * a.log10()).max(DBFS_FLOOR) }
}

/// A sample within this of full scale counts as clipping (0 dBFS), for the clip indicator.
pub const CLIP_LEVEL: f64 = 0.999;

/// Format a per-division scale in its own unit — the scale-bar label.  Generalises the
/// old µV-only formatter: microvolts still promote to volts at 10⁶ (an EEG habit), and
/// every other unit is printed as given.
pub fn format_scale(value: f64, unit: &str) -> String {
    if unit == "µV" || unit.eq_ignore_ascii_case("uv") {
        if value >= 1_000_000.0 {
            return format!("{:.0} V/div", value / 1_000_000.0);
        }
        return if value >= 10.0 || value.fract() == 0.0 {
            format!("{value:.0} µV/div")
        } else if value >= 1.0 {
            format!("{value:.1} µV/div")                 // the fine ladder's 1.5 µV
        } else {
            format!("{} µV/div", fmt_small(value))
        };
    }
    if unit == "µV/m²" {
        if value >= 1_000_000.0 {
            let v = value / 1_000_000.0;
            return if v >= 10.0 { format!("{v:.0} V/m²/div") } else { format!("{v:.2} V/m²/div") };
        }
        if value >= 1_000.0 {
            let v = value / 1_000.0;
            return if v >= 10.0 || v.fract() == 0.0 {
                format!("{v:.0} mV/m²/div")
            } else {
                format!("{v:.1} mV/m²/div")
            };
        }
        return if value >= 10.0 || value.fract() == 0.0 {
            format!("{value:.0} µV/m²/div")
        } else if value >= 1.0 {
            format!("{value:.1} µV/m²/div")
        } else {
            format!("{} µV/m²/div", fmt_small(value))
        };
    }
    // Audio is pinned to full scale, so `value` is the ± linear amount one lane edge sits
    // at.  Report that edge in dBFS (0 = the rails at clipping) — the audio-native scale
    // reference, not a "/div" amount.
    if unit == "dBFS" {
        let edge = (value * 0.5).max(1e-9);           // value = full peak-to-peak span
        return format!("{:.0} dBFS", linear_to_dbfs(edge));
    }
    // Non-EEG units span very different magnitudes (2 g vs 2000 °/s), so pick the
    // precision from the value rather than fixing it.  A dimensionless quantity (a
    // quaternion component) has an empty unit and prints as a bare number.
    let sep = if unit.is_empty() { "" } else { " " };
    if value >= 100.0 {
        format!("{value:.0}{sep}{unit}/div")
    } else if value >= 1.0 {
        format!("{value:.1}{sep}{unit}/div")
    } else {
        format!("{}{sep}{unit}/div", fmt_small(value))
    }
}

/// A sub-unit scale value: two decimals while that still shows something (`0.25`), an
/// exponent once it's tiny (`5e-5`).  The auto-scale now follows the data's own magnitude,
/// so a stream in volts lands near 1e-5, which a fixed `{:.2}` printed as `0.00`.
fn fmt_small(v: f64) -> String {
    if v.abs() >= 0.01 || v == 0.0 { format!("{v:.2}") } else { format!("{v:.1e}").replace(".0e", "e") }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The channel type wins over the stream type, which wins over the name — most
    /// specific declaration first.
    #[test]
    fn inference_prefers_the_most_specific_hint() {
        // A per-channel type overrides a (wrong) stream type.
        assert_eq!(ChannelKind::infer("EEG", "Gyroscope", "ch3"), ChannelKind::Gyro);
        // No channel type → the stream's type.
        assert_eq!(ChannelKind::infer("Accelerometer", "", "ch1"), ChannelKind::Accel);
        // Neither → the channel name.
        assert_eq!(ChannelKind::infer("", "", "gyro_z"), ChannelKind::Gyro);
    }

    /// Devices spell these every possible way; be forgiving, case- and shape-insensitively.
    #[test]
    fn inference_is_forgiving_about_spelling() {
        for (name, want) in [
            ("ACC_X",     ChannelKind::Accel),
            ("acc.y",     ChannelKind::Accel),
            ("Accel Z",   ChannelKind::Accel),
            ("GyroX",     ChannelKind::Gyro),
            ("magnetometer_y", ChannelKind::Mag),
            ("Mag_Z",     ChannelKind::Mag),
            ("Fp1",       ChannelKind::Misc),   // a bare electrode name says nothing
        ] {
            assert_eq!(ChannelKind::infer("", "", name), want, "name {name}");
        }
    }

    /// Nothing declared and an unrecognisable name ⇒ `Misc`.  It must never *guess* EEG:
    /// silently treating an unknown channel as brain signal is how it ends up in an ICA.
    #[test]
    fn unknown_channels_are_misc_not_eeg() {
        assert_eq!(ChannelKind::infer("", "", "ch7"), ChannelKind::Misc);
        assert_eq!(ChannelKind::infer("Widget", "", "sensor1"), ChannelKind::Misc);
        assert!(!ChannelKind::Misc.is_electrophys());
    }

    /// A declared unit always beats the kind's conventional default.
    #[test]
    fn declared_unit_wins_over_the_default() {
        let m = ChannelMeta::resolve("acc_x", "Accelerometer", "", "m/s^2");
        assert_eq!(m.kind, ChannelKind::Accel);
        assert_eq!(m.unit, "m/s^2");           // not the default "g"

        let d = ChannelMeta::resolve("acc_x", "Accelerometer", "", "  ");
        assert_eq!(d.unit, "g");               // blank → the kind's default
    }

    /// The three axes of a sensor share a group, so they share a vertical scale.  EEG-ish
    /// kinds all share one, as they do on a paper chart.
    #[test]
    fn axes_of_a_sensor_share_a_group() {
        let g = |n: &str| ChannelMeta::resolve(n, "", "", "").group;
        assert_eq!(g("acc_x"), g("acc_z"));
        assert_eq!(g("gyro_x"), "gyro");
        assert_ne!(g("acc_x"), g("gyro_x"));   // …but different sensors do not
        assert_eq!(ChannelKind::Eeg.group(), ChannelKind::Emg.group());
    }

    /// The BDF encoding range is per-kind, so an accelerometer is not quantised onto an
    /// EEG grid (the bug this replaces: ±2 g stored on a ±375 000 µV range).
    #[test]
    fn phys_range_is_per_kind() {
        assert_eq!(ChannelKind::Eeg.phys_range(), 375_000.0);
        assert_eq!(ChannelKind::Accel.phys_range(), 16.0);
        assert!(ChannelKind::Gyro.phys_range() > ChannelKind::Accel.phys_range());
    }

    /// Devices very often report an IMU in **milli**-units (Mentalab's Explore sends
    /// `mg` / `mdps` / `mgauss`).  A declared milli-unit must scale the encoding grid with
    /// it — otherwise ±2000 mg of real movement clips against a ±16 grid and the recording
    /// is destroyed, while the plot still looks fine.
    #[test]
    fn declared_milli_units_scale_the_encoding_grid() {
        let acc = ChannelMeta::resolve("acc_x", "", "", "mg");
        assert_eq!(acc.kind, ChannelKind::Accel);
        assert_eq!(acc.phys_range(), 16_000.0, "±16 g must become ±16000 mg");

        let gyr = ChannelMeta::resolve("gyro_x", "", "", "mdps");
        assert_eq!(gyr.phys_range(), 4_000_000.0);

        // The plain unit is unchanged.
        assert_eq!(ChannelMeta::resolve("acc_x", "", "", "g").phys_range(), 16.0);
    }

    /// When the stream declares **no** unit we are only guessing, and a guess that is too
    /// tight silently clips the recording.  So an undeclared non-EEG channel gets a
    /// generous grid: precision lost is recoverable, clipped data is not.
    #[test]
    fn an_undeclared_unit_never_encodes_tightly() {
        // Undeclared: we guess "g", but the device might really be sending mg — so the
        // grid must not be the tight ±16 that would clip it.
        let guessed = ChannelMeta::resolve("acc_x", "", "", "");
        assert!(!guessed.unit_declared);
        assert!(guessed.phys_range() >= 1e6,
                "an undeclared unit must not encode tightly: {}", guessed.phys_range());

        // Declared: we know, so we may be tight and keep the full 24 bits.
        let known = ChannelMeta::resolve("acc_x", "", "", "g");
        assert!(known.unit_declared);
        assert_eq!(known.phys_range(), 16.0);

        // EEG's own range is already generous enough to hold anything realistic.
        assert_eq!(ChannelMeta::eeg("Fz").phys_range(), 375_000.0);
    }

    /// A single-modality document (every EEG file) must come back completely unchanged —
    /// all gains 1.0.  This is the guard that Phase A cannot regress the existing world.
    #[test]
    fn single_group_is_left_exactly_alone() {
        let meta: Vec<_> = ["Fz", "Cz", "Pz"].iter().map(|n| ChannelMeta::eeg(n)).collect();
        let (gains, scales) = group_gains(&meta, &[40.0, 55.0, 30.0], 100.0);
        assert_eq!(gains, vec![1.0, 1.0, 1.0]);
        assert_eq!(scales.len(), 1);
        assert_eq!(scales[0].per_row, 100.0);   // the row height it already had
    }

    /// Mixed modalities: each group is scaled so it fills a row, and the three axes of a
    /// sensor share one gain — otherwise they could not be read against each other.
    #[test]
    fn groups_get_independent_scales_but_axes_within_one_share() {
        let m = |n: &str| ChannelMeta::resolve(n, "", "", "");
        let meta = vec![m("acc_x"), m("acc_y"), m("acc_z"), m("gyro_x"), m("gyro_y")];
        // Accel spreads ~0.2 g, gyro ~400 °/s — three orders apart.
        let ranges = [0.20, 0.15, 0.05, 400.0, 250.0];
        let (gains, scales) = group_gains(&meta, &ranges, 100.0);

        // The three accel axes share one gain (even though their own spreads differ)…
        assert_eq!(gains[0], gains[1]);
        assert_eq!(gains[1], gains[2]);
        // …and the two gyro axes share theirs.
        assert_eq!(gains[3], gains[4]);
        // The tiny accel signal is amplified far more than the large gyro one, so both
        // fill a row instead of the accel being a flat line.
        assert!(gains[0] > gains[3] * 100.0, "accel {} vs gyro {}", gains[0], gains[3]);

        // Each group reports what one row means, in its own unit.
        assert_eq!(scales.len(), 2);
        let acc = scales.iter().find(|g| g.group == "accel").unwrap();
        let gyr = scales.iter().find(|g| g.group == "gyro").unwrap();
        assert!(acc.per_row < 1.0 && gyr.per_row >= 500.0,
                "accel row {}, gyro row {}", acc.per_row, gyr.per_row);
        // …each reported in its own unit, which is what the scale read-out prints.
        assert_eq!(acc.unit, "g");
        assert_eq!(gyr.unit, "°/s");
    }

    /// IMUs are not all 9-axis, and some fuse on-chip and publish orientation directly.
    /// Those channels must land on a real kind — not `Misc` — because they are also what
    /// our own fusion will emit, so they need somewhere to go.
    #[test]
    fn on_chip_orientation_channels_are_recognised() {
        for (name, want) in [
            ("quat_w",      ChannelKind::Quat),
            ("Quaternion X", ChannelKind::Quat),
            ("orientation_z", ChannelKind::Quat),
            ("roll",        ChannelKind::Euler),
            ("Pitch",       ChannelKind::Euler),
            ("yaw",         ChannelKind::Euler),
            ("euler_x",     ChannelKind::Euler),
        ] {
            assert_eq!(ChannelKind::infer("", "", name), want, "name {name}");
        }
        // The two encodings of orientation share a scale — a device may publish one and
        // our fusion derive the other.
        assert_eq!(ChannelKind::Quat.group(), ChannelKind::Euler.group());
        // A quaternion is dimensionless, and prints as a bare number.
        assert_eq!(ChannelKind::Quat.default_unit(), "");
        assert_eq!(format_scale(0.5, ""), "0.50/div");
    }

    /// IMU shapes vary — 3-axis (accel only), 6-axis (no magnetometer), 9-axis, or a
    /// fused quaternion.  Nothing counts channels; each resolves to however many groups
    /// it happens to have.
    #[test]
    fn imu_shapes_resolve_by_content_not_by_count() {
        let groups = |names: &[&str]| -> Vec<String> {
            let meta: Vec<_> = names.iter().map(|n| ChannelMeta::resolve(n, "", "", "")).collect();
            let ranges = vec![1.0; meta.len()];
            let (_, scales) = group_gains(&meta, &ranges, 100.0);
            let mut g: Vec<String> = scales.into_iter().map(|s| s.group).collect();
            g.sort();
            g
        };
        // 3-axis accel-only headset → one group.
        assert_eq!(groups(&["acc_x", "acc_y", "acc_z"]), ["accel"]);
        // 6-axis (no mag) → two.
        assert_eq!(groups(&["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"]),
                   ["accel", "gyro"]);
        // 9-axis → three.
        assert_eq!(groups(&["acc_x", "gyro_x", "mag_x"]), ["accel", "gyro", "mag"]);
        // On-chip fused quaternion → one orientation group.
        assert_eq!(groups(&["quat_w", "quat_x", "quat_y", "quat_z"]), ["orientation"]);
    }

    /// Orientation is bounded by definition, so its scale is *pinned* to its inherent
    /// range — never fitted to the measured spread.  The failing case this fixes: a still
    /// device sends a barely-moving quaternion, whose spread is ~0; auto-ranging that would
    /// lock onto an absurd gain and a real rotation would be off the scale.  Pinned to ±1
    /// it is stable and correct, whatever the initial spread.
    #[test]
    fn orientation_scale_is_pinned_not_auto_ranged() {
        let meta: Vec<_> = ["quat_w", "quat_x", "quat_y", "quat_z"]
            .iter().map(|n| ChannelMeta::resolve(n, "", "", "1")).collect();

        // Device dead still at connect — the quaternion barely moves.
        let (_, still) = group_gains(&meta, &[1e-6, 1e-6, 1e-6, 1e-6], 100.0);
        // Later, mid-rotation, the spread is large.
        let (_, moving) = group_gains(&meta, &[0.8, 0.9, 0.7, 0.5], 100.0);

        // Same scale both times — the inherent ±1 span, not the measured one.
        assert_eq!(still[0].per_row, 2.0);
        assert_eq!(moving[0].per_row, 2.0, "orientation must not rescale with motion");
    }

    /// An unbounded group *does* still fit its data (contrast with orientation above).  It
    /// must be a non-reference group to observe this — a lone group is simply the reference
    /// scale — so pair the gyro with an accelerometer, as a real IMU does.
    #[test]
    fn unbounded_groups_still_fit_their_spread() {
        let meta: Vec<_> = ["ax", "ay", "az", "gx", "gy", "gz"].iter()
            .map(|n| ChannelMeta::resolve(n, "", "", "")).collect();
        let gyro = |g: &[GroupScale]| g.iter().find(|s| s.group == "gyro").unwrap().per_row;

        let (_, small) = group_gains(&meta, &[0.1, 0.1, 0.1, 10.0, 8.0, 5.0], 100.0);
        let (_, big)   = group_gains(&meta, &[0.1, 0.1, 0.1, 400.0, 250.0, 300.0], 100.0);
        assert!(gyro(&big) > gyro(&small), "gyro scale should track its amplitude");
    }

    /// Accelerometers report `g` *or* `m/s²` — a 9.8× difference.  We cannot divine which
    /// when the device says nothing, but a declared unit must always be honoured.
    #[test]
    fn declared_accel_unit_is_honoured() {
        let si = ChannelMeta::resolve("acc_x", "", "", "m/s^2");
        assert_eq!(si.kind, ChannelKind::Accel);
        assert_eq!(si.unit, "m/s^2");          // not silently relabelled "g"
    }

    /// A real device, end to end.  Mentalab's Explore (firmware ≥ 7) publishes its ORN
    /// stream as 13 channels — the 9 raw axes plus an on-chip fused quaternion — with
    /// terse names and milli-units.  Every channel must land on the right kind, group and
    /// unit purely from what the stream declares.
    #[test]
    fn a_real_orn_stream_resolves_end_to_end() {
        // Exactly explorepy's ORN_CHANNELS / ORN_UNITS, stream type "ORN".
        let decl = [
            ("ax", "mg"), ("ay", "mg"), ("az", "mg"),
            ("gx", "mdps"), ("gy", "mdps"), ("gz", "mdps"),
            ("mx", "mgauss"), ("my", "mgauss"), ("mz", "mgauss"),
            ("quat_w", "1"), ("quat_x", "1"), ("quat_y", "1"), ("quat_z", "1"),
        ];
        let meta: Vec<_> = decl.iter()
            .map(|(n, u)| ChannelMeta::resolve(n, "ORN", "ORN", u))
            .collect();

        // Kinds — inferred from the terse names, since "ORN" itself says nothing.
        let kinds: Vec<_> = meta.iter().map(|m| m.kind).collect();
        assert_eq!(&kinds[0..3], &[ChannelKind::Accel; 3]);
        assert_eq!(&kinds[3..6], &[ChannelKind::Gyro; 3]);
        assert_eq!(&kinds[6..9], &[ChannelKind::Mag; 3]);
        assert_eq!(&kinds[9..13], &[ChannelKind::Quat; 4]);

        // Four groups, so four independent vertical scales.
        let (_, scales) = group_gains(&meta, &vec![1.0; 13], 100.0);
        let mut names: Vec<_> = scales.iter().map(|g| g.group.as_str()).collect();
        names.sort();
        assert_eq!(names, ["accel", "gyro", "mag", "orientation"]);

        // The quaternion is dimensionless ("1" → bare number), and encodes on a tight ±1.
        assert_eq!(meta[9].unit, "");
        assert_eq!(meta[9].phys_range(), 1.0);

        // The accelerometer's declared milli-g scales its grid, so ±2000 mg cannot clip.
        assert_eq!(meta[0].unit, "mg");
        assert_eq!(meta[0].phys_range(), 16_000.0);

        // The gyro likewise: "mdps" is milli-"dps", which canonicalises to °/s.
        assert_eq!(meta[3].phys_range(), 4_000_000.0);

        // The magnetometer declares mgauss, which is *not* a prefixed µT — we know the
        // number but not the scale, so it must stay generous rather than clip.
        assert!(meta[6].phys_range() >= 1e6, "mgauss must not encode tightly");
    }

    /// The unit-spelling trap.  explorepy declares ExG as ASCII `"uV"`; if that failed to
    /// match "µV" it would look like a *micro*-prefixed volt and blow the EEG encoding
    /// range up by 10⁶ — silently destroying EEG precision on every live recording.
    #[test]
    fn ascii_uv_is_microvolts_not_micro_prefixed_volts() {
        let m = ChannelMeta::resolve("Fz", "ExG", "ExG", "uV");
        assert_eq!(m.kind, ChannelKind::Eeg);
        assert_eq!(m.unit, "µV");                       // normalised for display
        assert_eq!(m.phys_range(), 375_000.0, "must NOT be 375_000 × 1e6");
    }

    /// Audio is a first-class modality: an LSL stream typed "Audio" (or a `mic`/`audio`
    /// channel) resolves to its own group, is **pinned to full scale** (±1 = 0 dBFS) like
    /// a DAW waveform, and is excluded from EEG-only analyses.
    #[test]
    fn audio_is_a_first_class_modality() {
        let m = ChannelMeta::resolve("audio", "Audio", "Audio", "");
        assert_eq!(m.kind, ChannelKind::Audio);
        assert_eq!(m.group, "audio");
        assert_eq!(m.unit, "dBFS");
        assert_eq!(ChannelKind::Audio.display_span(), Some(2.0), "audio is pinned to ±1");
        assert!(!ChannelKind::Audio.is_electrophys(), "audio is not brain signal");
        // A mic channel on an untyped stream still resolves.
        assert_eq!(ChannelKind::infer("", "", "mic_1"), ChannelKind::Audio);

        // Audio always *displays* in dBFS, even when the stream declares a raw sample unit
        // (the mock declares "au") — dBFS is a display convention, not the sample's unit.
        let declared = ChannelMeta::resolve("audio", "Audio", "Audio", "au");
        assert_eq!(declared.unit, "dBFS", "declared 'au' must not override the dBFS display");
    }

    /// dBFS: full scale is 0, half-scale is −6, silence floors instead of −∞; the scale
    /// bar reports the lane edge in dBFS, not a "/div" amount.
    #[test]
    fn audio_reads_in_dbfs() {
        assert!((linear_to_dbfs(1.0) - 0.0).abs() < 1e-9);
        assert!((linear_to_dbfs(0.5) + 6.0206).abs() < 1e-3);
        assert_eq!(linear_to_dbfs(0.0), DBFS_FLOOR);
        // A pinned ±1 lane (span 2.0) reads as "0 dBFS".
        assert_eq!(format_scale(2.0, "dBFS"), "0 dBFS");
        // Zoomed 2× (rails at ±0.5) reads "−6 dBFS".
        assert_eq!(format_scale(1.0, "dBFS"), "-6 dBFS");
    }

    /// The axis suffix drives per-axis colour — three identical lines are unreadable.  It
    /// must not fire on an EEG label that merely ends in the same letter (`Fz`, `Cz`, `Oz`
    /// all end in 'z' and are emphatically not a z-axis).
    #[test]
    fn axis_is_detected_without_catching_eeg_labels() {
        assert_eq!(axis_index("ax"),      Some(0));
        assert_eq!(axis_index("acc_y"),   Some(1));
        assert_eq!(axis_index("gyro.z"),  Some(2));
        assert_eq!(axis_index("quat_w"),  Some(3));
        assert_eq!(axis_index("Acc X"),   Some(0));
        // Electrode names must not be mistaken for axes.
        assert_eq!(axis_index("Fz"),      None);
        assert_eq!(axis_index("Cz"),      None);
        assert_eq!(axis_index("Oz"),      None);
        assert_eq!(axis_index("Fp1"),     None);
    }

    /// The PSG modalities added for polysomnography files resolve from their names, land
    /// on their own groups, and are never treated as brain signal.
    #[test]
    fn psg_modalities_resolve_from_names() {
        for (name, want) in [
            ("SpO2",       ChannelKind::Spo2),
            ("SaO2",       ChannelKind::Spo2),
            ("Snore",      ChannelKind::Snore),
            ("Position",   ChannelKind::Position),
            ("Body Posture", ChannelKind::Position),
            ("Airflow",    ChannelKind::Resp),
            ("Nasal Pressure", ChannelKind::Resp),
            ("Thorax",     ChannelKind::Resp),
            ("ABDOMEN",    ChannelKind::Resp),
            ("Nasal Thermistor", ChannelKind::Resp), // airflow sensor, not temperature
            ("Body Temp",  ChannelKind::Temp),
            ("Core Temperature", ChannelKind::Temp),
            // Leg movement is a tibialis EMG trace — electrophysiology, not its own kind.
            ("Leg EMG",    ChannelKind::Emg),
            ("Tibial L",   ChannelKind::Emg),
        ] {
            assert_eq!(ChannelKind::infer("", "", name), want, "name {name}");
        }
        for k in [ChannelKind::Spo2, ChannelKind::Position, ChannelKind::Snore, ChannelKind::Temp] {
            assert!(!k.is_electrophys(), "{k:?} is not brain signal");
        }
        assert_eq!(ChannelKind::Spo2.group(), "spo2");
        assert_eq!(ChannelKind::Spo2.default_unit(), "%");
        assert_eq!(ChannelKind::Temp.default_unit(), "°C");
    }

    /// A kind round-trips through its `Debug` spelling — the channel `kind` an XDF export
    /// stamps as `{kind:?}` must infer back to the same kind on reload.
    #[test]
    fn new_kinds_round_trip_through_debug_name() {
        for k in [ChannelKind::Spo2, ChannelKind::Position, ChannelKind::Snore, ChannelKind::Temp] {
            let debug = format!("{k:?}");
            assert_eq!(ChannelKind::infer(&debug, "", ""), k, "round-trip {debug}");
        }
    }

    /// `resolve_file` types a PSG file: named modalities win, an unrecognised **µV**
    /// channel falls back to EEG (so ordinary EEG files keep PSD/ICA/topomap), and a
    /// non-µV unknown stays Misc rather than being mislabelled brain signal.
    #[test]
    fn resolve_file_types_a_psg_recording() {
        // A bare 10-20 electrode name matches nothing, but µV ⇒ EEG.
        let c3 = ChannelMeta::resolve_file("C3", "uV");
        assert_eq!(c3.kind, ChannelKind::Eeg, "a µV channel defaults to EEG");
        assert_eq!(c3.unit, "µV");
        assert!(c3.kind.is_electrophys());

        // Named non-EEG modalities are typed correctly even in µV-adjacent files.
        assert_eq!(ChannelMeta::resolve_file("SpO2", "%").kind, ChannelKind::Spo2);
        assert_eq!(ChannelMeta::resolve_file("ECG", "mV").kind, ChannelKind::Ecg);
        assert_eq!(ChannelMeta::resolve_file("Airflow", "").kind, ChannelKind::Resp);

        // An unrecognised, non-µV channel must NOT be guessed as EEG.
        assert_eq!(ChannelMeta::resolve_file("Sensor7", "").kind, ChannelKind::Misc);

        // Standard AASM clinical PSG names (PhysioNet 2018 tr03-0005.edf) & BioSemi Status.
        assert_eq!(ChannelMeta::resolve_file("F3-M2", "uV").kind, ChannelKind::Eeg);
        assert_eq!(ChannelMeta::resolve_file("E1-M2", "uV").kind, ChannelKind::Eog);
        assert_eq!(ChannelMeta::resolve_file("Chin1-Chin2", "uV").kind, ChannelKind::Emg);
        assert_eq!(ChannelMeta::resolve_file("ABD", "uV").kind, ChannelKind::Resp);
        assert_eq!(ChannelMeta::resolve_file("CHEST", "uV").kind, ChannelKind::Resp);
        assert_eq!(ChannelMeta::resolve_file("AIRFLOW", "uV").kind, ChannelKind::Resp);
        assert_eq!(ChannelMeta::resolve_file("SaO2", "%").kind, ChannelKind::Spo2);
        assert_eq!(ChannelMeta::resolve_file("ECG", "mV").kind, ChannelKind::Ecg);
        let status = ChannelMeta::resolve_file("Status", "");
        assert_eq!(status.kind, ChannelKind::Misc);
        assert_eq!(status.unit, "");
    }

    /// The scale bar reads in the channel's own unit; µV keeps its V promotion.
    #[test]
    fn scale_bar_formats_in_the_channels_unit() {
        assert_eq!(format_scale(50.0, "µV"),        "50 µV/div");
        assert_eq!(format_scale(2_000_000.0, "µV"), "2 V/div");
        assert_eq!(format_scale(0.5, "µV"),         "0.50 µV/div");
        assert_eq!(format_scale(500.0, "µV/m²"),       "500 µV/m²/div");
        assert_eq!(format_scale(2_500.0, "µV/m²"),     "2.5 mV/m²/div");
        assert_eq!(format_scale(20_000.0, "µV/m²"),    "20 mV/m²/div");
        assert_eq!(format_scale(2_500_000.0, "µV/m²"), "2.50 V/m²/div");
        assert_eq!(canonical_unit("uV/m2"),            "µV/m²");
        assert_eq!(format_scale(2.0, "g"),          "2.0 g/div");
        assert_eq!(format_scale(0.25, "g"),         "0.25 g/div");
        assert_eq!(format_scale(500.0, "°/s"),      "500 °/s/div");
    }
}
