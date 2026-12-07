//! Pure dataset-profile layer: declarative facts about *what* a recording is (channel
//! renames, kinds, scaling, virtual bipolar pairs, drops, reference, cap template, and
//! mains frequency) — kept separate from DSP cleaning recipes and model contracts.
//!
//! Reuses [`ChannelSetupStep`] from [`crate::recipe`] so dry preview, inference execution,
//! and batch recipes share one 5-step channel-setup semantics:
//! `retype → scale → derive_bipolar → rename → drop`.

pub mod presets;

use std::collections::{HashMap, HashSet};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::io::{ExportChannel, ExportData};
use crate::recipe::{glob_match, ChannelSetupStep, RenameRule, RetypeRule, ScaleRule};
use crate::signal::ChannelKind;
use crate::topo::Electrode;

/// Current profile schema version.
pub const PROFILE_VERSION: u32 = 1;

/// Filename recognized when saving/auto-loading a profile beside a dataset or recording.
pub const FOLDER_PROFILE_NAME: &str = "phasic-profile.json";

fn default_version() -> u32 { PROFILE_VERSION }

/// How a recording's scalp EEG channels are referenced on disk.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ReferenceKind {
    #[default]
    Unknown,
    Monopolar,
    CommonAverage,
    Bipolar,
    Csd,
}

impl ReferenceKind {
    pub const ALL: &'static [Self] = &[
        Self::Unknown, Self::Monopolar, Self::CommonAverage, Self::Bipolar, Self::Csd,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Unknown       => "Unknown",
            Self::Monopolar     => "Monopolar",
            Self::CommonAverage => "CAR",
            Self::Bipolar       => "Bipolar",
            Self::Csd           => "CSD",
        }
    }
}

/// Electrode layout template describing the physical cap or channel-naming convention.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CapTemplate {
    #[default]
    Auto,
    Standard1020,
    Standard1010,
    Standard1005,
    BioSemi32,
    BioSemi64,
    Custom,
}

impl CapTemplate {
    pub const ALL: &'static [Self] = &[
        Self::Auto, Self::Standard1020, Self::Standard1010, Self::Standard1005,
        Self::BioSemi32, Self::BioSemi64, Self::Custom,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto         => "Auto",
            Self::Standard1020 => "10-20",
            Self::Standard1010 => "10-10",
            Self::Standard1005 => "10-05",
            Self::BioSemi32    => "BioSemi 32",
            Self::BioSemi64    => "BioSemi 64",
            Self::Custom       => "Custom",
        }
    }
}

/// Declarative, model-agnostic description of a dataset or headset's channel quirks and
/// recording metadata.  Serialisable to JSON and reusable across any number of models.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DatasetProfile {
    #[serde(default = "default_version")]
    pub version:      u32,
    pub name:         String,
    #[serde(default)]
    pub description:  String,
    #[serde(default)]
    pub reference:    ReferenceKind,
    #[serde(default)]
    pub cap_template: CapTemplate,
    #[serde(default)]
    pub mains_hz:     Option<f32>,
    #[serde(default)]
    pub channels:     ChannelSetupStep,
}

/// Why a [`DatasetProfile`] could not be loaded, validated, or saved.
#[derive(Debug)]
pub enum ProfileError {
    Io(std::io::Error),
    Json(serde_json::Error),
    UnsupportedVersion { found: u32, supported: u32 },
    Invalid { what: &'static str, detail: String },
}

impl std::fmt::Display for ProfileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e)   => write!(f, "profile I/O error: {e}"),
            Self::Json(e) => write!(f, "invalid profile JSON: {e}"),
            Self::UnsupportedVersion { found, supported } =>
                write!(f, "profile version {found} is not supported (expected 1..={supported})"),
            Self::Invalid { what, detail } =>
                write!(f, "invalid profile {what}: {detail}"),
        }
    }
}

impl std::error::Error for ProfileError {}

impl From<std::io::Error> for ProfileError {
    fn from(e: std::io::Error) -> Self { Self::Io(e) }
}

impl From<serde_json::Error> for ProfileError {
    fn from(e: serde_json::Error) -> Self { Self::Json(e) }
}

impl DatasetProfile {
    /// An empty profile carrying no rules or overrides.
    pub fn empty(name: impl Into<String>) -> Self {
        Self {
            version:      PROFILE_VERSION,
            name:         name.into(),
            description:  String::new(),
            reference:    ReferenceKind::Unknown,
            cap_template: CapTemplate::Auto,
            mains_hz:     None,
            channels:     ChannelSetupStep::default(),
        }
    }

    /// True when this profile declares any metadata fact or channel rule.
    pub fn is_active(&self) -> bool {
        self.channels.is_active()
            || self.reference != ReferenceKind::Unknown
            || self.cap_template != CapTemplate::Auto
            || self.mains_hz.is_some()
    }

    /// Validate schema version, name, numeric bounds, and all channel rules.
    pub fn validate(&self) -> Result<(), ProfileError> {
        let bad = |what, detail: String| ProfileError::Invalid { what, detail };
        if self.version == 0 || self.version > PROFILE_VERSION {
            return Err(ProfileError::UnsupportedVersion {
                found: self.version, supported: PROFILE_VERSION,
            });
        }
        if self.name.trim().is_empty() {
            return Err(bad("name", "must not be empty".into()));
        }
        if let Some(hz) = self.mains_hz {
            if !hz.is_finite() || hz <= 0.0 {
                return Err(bad("mains_hz", format!("must be finite and > 0, got {hz}")));
            }
        }
        for r in &self.channels.retype {
            if r.pattern.trim().is_empty() {
                return Err(bad("channels.retype", "pattern must not be empty".into()));
            }
        }
        for r in &self.channels.rename {
            if r.from.trim().is_empty() || r.to.trim().is_empty() {
                return Err(bad("channels.rename", "from and to must not be empty".into()));
            }
        }
        for p in &self.channels.drop {
            if p.trim().is_empty() {
                return Err(bad("channels.drop", "pattern must not be empty".into()));
            }
        }
        for s in &self.channels.scale {
            if s.pattern.trim().is_empty() {
                return Err(bad("channels.scale", "pattern must not be empty".into()));
            }
            if !s.factor.is_finite() || s.factor == 0.0 {
                return Err(bad("channels.scale", format!("factor must be finite and non-zero, got {}", s.factor)));
            }
        }
        for vb in &self.channels.derive_bipolar {
            if vb.name.trim().is_empty() || vb.pos.trim().is_empty() || vb.neg.trim().is_empty() {
                return Err(bad("channels.derive_bipolar", "name, pos, and neg must not be empty".into()));
            }
        }
        Ok(())
    }

    /// Parse and validate a profile from a JSON string.
    pub fn from_json_str(s: &str) -> Result<Self, ProfileError> {
        let p: Self = serde_json::from_str(s)?;
        p.validate()?;
        Ok(p)
    }

    /// Serialise to formatted JSON.
    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    /// Read and validate a profile JSON file from disk.
    pub fn load_file(path: &Path) -> Result<Self, ProfileError> {
        let text = std::fs::read_to_string(path)?;
        Self::from_json_str(&text)
    }

    /// Validate and write this profile atomically to `path` (creating parent dirs as needed).
    pub fn save_file(&self, path: &Path) -> Result<(), ProfileError> {
        self.validate()?;
        let json = self.to_json_pretty()?;
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or(FOLDER_PROFILE_NAME);
        let tmp = path.with_file_name(format!(".{fname}.phasic-tmp"));
        if let Err(e) = std::fs::write(&tmp, &json) {
            let _ = std::fs::remove_file(&tmp);
            return Err(ProfileError::Io(e));
        }
        #[cfg(windows)]
        if path.exists() {
            let _ = std::fs::remove_file(path);
        }
        if let Err(e) = std::fs::rename(&tmp, path) {
            let _ = std::fs::remove_file(&tmp);
            return Err(ProfileError::Io(e));
        }
        Ok(())
    }

    /// Stable FNV-1a signature over all fields, used to invalidate cached contracts and
    /// flag stale predictions whenever any profile rule changes.
    pub fn sig(&self) -> u64 {
        let mut h = 0xcbf29ce484222325u64;
        let mut eat = |bytes: &[u8]| {
            for &b in bytes {
                h = (h ^ b as u64).wrapping_mul(0x100000001b3);
            }
        };
        eat(&self.version.to_le_bytes());
        eat(self.name.as_bytes());
        eat(&[0xff]);
        eat(self.description.as_bytes());
        eat(&[self.reference as u8, self.cap_template as u8]);
        match self.mains_hz {
            Some(hz) => { eat(&[1]); eat(&hz.to_bits().to_le_bytes()); }
            None     => eat(&[0]),
        }
        for r in &self.channels.retype {
            eat(r.pattern.as_bytes());
            eat(&[r.kind as u8, 0xfe]);
        }
        for r in &self.channels.rename {
            eat(r.from.as_bytes());
            eat(&[0xfd]);
            eat(r.to.as_bytes());
            eat(&[0xfc]);
        }
        for p in &self.channels.drop {
            eat(p.as_bytes());
            eat(&[0xfb]);
        }
        for s in &self.channels.scale {
            eat(s.pattern.as_bytes());
            eat(&s.factor.to_bits().to_le_bytes());
            eat(&[0xfa]);
        }
        for vb in &self.channels.derive_bipolar {
            eat(vb.name.as_bytes()); eat(&[0xf9]);
            eat(vb.pos.as_bytes());  eat(&[0xf9]);
            eat(vb.neg.as_bytes());  eat(&[vb.kind as u8, 0xf8]);
        }
        h
    }

    /// Safe lowercase filename stem derived from a human profile name.
    pub fn slug(name: &str) -> String {
        let mut out = String::with_capacity(name.len().min(64));
        let mut prev_dash = true;
        for ch in name.chars() {
            if out.len() >= 64 { break; }
            if ch.is_ascii_alphanumeric() {
                out.push(ch.to_ascii_lowercase());
                prev_dash = false;
            } else if !prev_dash {
                out.push('-');
                prev_dash = true;
            }
        }
        let trimmed = out.trim_matches('-').to_string();
        if trimmed.is_empty() { "profile".to_string() } else { trimmed }
    }
}

/// Per-channel metadata carried through dry contract compilation (zero sample I/O).
#[derive(Clone, Debug, PartialEq)]
pub struct DryChannelMeta {
    pub name:          String,
    pub kind:          ChannelKind,
    pub unit:          String,
    pub unit_declared: bool,
    pub pos:           Option<[f32; 3]>,
    pub scale:         f64,
    /// Index into the underlying source recording when 1-to-1 (e.g. no montage/derivation).
    pub source_idx:    Option<usize>,
}

/// How [`apply_export_data`] should handle `cs.scale` rules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScaleMode {
    /// Apply full multiplicative scale factors.
    Full,
    /// Apply only the sign (`-1.0` polarity flip), leaving magnitude unchanged (used when
    /// upstream `bake` already z-scored/robust-normalized the signal).
    SignOnly,
    /// Skip scaling (already applied in `BakeOptions::channel_scales`).
    Skip,
}

/// Multiplicative scale factor matching `name` across all `cs.scale` rules (`1.0` if none).
pub fn scale_factor_for(name: &str, cs: &ChannelSetupStep) -> f64 {
    let mut fac = 1.0_f64;
    for sr in &cs.scale {
        if glob_match(&sr.pattern, name) && sr.factor.is_finite() && sr.factor != 0.0 {
            fac *= sr.factor;
        }
    }
    fac
}

/// Pure electrode matcher mirroring `ui::montage::find_electrode`: strips `EEG ` prefix,
/// reference suffixes (`-REF`, `-M1`, `-A2`, …), trailing BCI2000 dots, rejects already-bipolar
/// scalp pairs (`FP1-F7`), and maps legacy `T3/T4/T5/T6` ⇄ `T7/T8/P7/P8`.
pub fn find_electrode_pure(names: &[String], label: &str) -> Option<usize> {
    const REF_SUFFIXES: &[&str] = &["REF", "LE", "AR", "AVG", "CAR", "M1", "M2", "A1", "A2"];
    let label_up = label.trim().to_ascii_uppercase();
    if label_up.is_empty() { return None; }
    let alias = match label_up.as_str() {
        "T7" => "T3", "T8" => "T4", "P7" => "T5", "P8" => "T6",
        "T3" => "T7", "T4" => "T8", "T5" => "P7", "T6" => "P8",
        _ => "",
    };
    names.iter().position(|raw| {
        let mut s = raw.trim();
        if s.len() >= 4 && s[..4].eq_ignore_ascii_case("eeg ") {
            s = s[4..].trim_start();
        }
        let base = if let Some((l, r)) = s.split_once('-') {
            let r_clean = r.trim().trim_end_matches('.');
            if REF_SUFFIXES.iter().any(|&suf| r_clean.eq_ignore_ascii_case(suf)) {
                l.trim()
            } else {
                return false;
            }
        } else {
            s
        };
        let clean = base.trim_end_matches('.');
        clean.eq_ignore_ascii_case(&label_up)
            || (!alias.is_empty() && clean.eq_ignore_ascii_case(alias))
    })
}

fn resolve_pos(name: &str, electrodes: Option<&HashMap<String, Electrode>>) -> Option<[f32; 3]> {
    let measured = electrodes
        .and_then(|m| m.get(&crate::topo::match_key(name)))
        .map(|e| e.pos3);
    measured.or_else(|| crate::topo::lookup(name).map(|e| e.pos3))
}

/// Apply `cs` to dry channel metadata in the exact 5-step order used by `apply_export_data`
/// and `batch.rs`: `1. retype → 2. scale → 3. derive_bipolar → 4. rename → 5. drop`.
pub fn apply_dry(
    channels:   &[DryChannelMeta],
    cs:         &ChannelSetupStep,
    electrodes: Option<&HashMap<String, Electrode>>,
) -> Vec<DryChannelMeta> {
    let mut out = channels.to_vec();
    if !cs.is_active() { return out; }

    // 1. Retype
    for ch in &mut out {
        for rule in &cs.retype {
            if glob_match(&rule.pattern, &ch.name) {
                ch.kind = rule.kind;
            }
        }
    }
    // 2. Scale
    for ch in &mut out {
        let fac = scale_factor_for(&ch.name, cs);
        if (fac - 1.0).abs() > 1e-12 {
            ch.scale *= fac;
        }
    }
    // 3. Derive virtual bipolar channels (`pos - neg`)
    if !cs.derive_bipolar.is_empty() {
        let cur_names: Vec<String> = out.iter().map(|c| c.name.clone()).collect();
        for vb in &cs.derive_bipolar {
            let p_idx = find_electrode_pure(&cur_names, &vb.pos);
            let n_idx = find_electrode_pure(&cur_names, &vb.neg);
            if let (Some(pi), Some(ni)) = (p_idx, n_idx) {
                if pi < out.len() && ni < out.len() {
                    let (unit, unit_declared) = if out[pi].unit.is_empty() {
                        ("uV".to_string(), false)
                    } else {
                        (out[pi].unit.clone(), out[pi].unit_declared)
                    };
                    out.push(DryChannelMeta {
                        name: vb.name.clone(),
                        kind: vb.kind,
                        unit,
                        unit_declared,
                        pos: None,
                        scale: 1.0,
                        source_idx: None,
                    });
                }
            }
        }
    }
    // 4. Rename
    for rr in &cs.rename {
        let from = rr.from.trim();
        let to   = rr.to.trim();
        if from.is_empty() || to.is_empty() { continue; }
        for ch in &mut out {
            if ch.name.trim().eq_ignore_ascii_case(from) {
                ch.name = to.to_string();
                ch.pos  = resolve_pos(&ch.name, electrodes);
            }
        }
    }
    // 5. Drop
    if !cs.drop.is_empty() {
        out.retain(|ch| !cs.drop.iter().any(|p| glob_match(p, &ch.name)));
    }
    out
}

/// Apply `cs` to a baked [`ExportData`] in the exact same 5-step order as [`apply_dry`] and
/// `batch.rs`.  Returns non-fatal warnings (e.g. skipped virtual bipolar derivations).
pub fn apply_export_data(
    data:       &mut ExportData,
    cs:         &ChannelSetupStep,
    scale_mode: ScaleMode,
) -> Vec<String> {
    let mut warnings = Vec::new();
    if !cs.is_active() { return warnings; }

    // 1. Retype
    for ch in &mut data.channels {
        for rule in &cs.retype {
            if glob_match(&rule.pattern, &ch.name) {
                ch.kind = rule.kind;
            }
        }
    }
    // 2. Scale
    if !cs.scale.is_empty() && scale_mode != ScaleMode::Skip {
        let factors: Vec<f64> = data.channels.iter().map(|ch| {
            let fac = scale_factor_for(&ch.name, cs);
            match scale_mode {
                ScaleMode::Full     => fac,
                ScaleMode::SignOnly => if fac < 0.0 { -1.0 } else { 1.0 },
                ScaleMode::Skip     => 1.0,
            }
        }).collect();
        data.scale_channels(&factors);
    }
    // 3. Derive virtual bipolar channels (`pos - neg`)
    if !cs.derive_bipolar.is_empty() {
        let cur_names: Vec<String> = data.channels.iter().map(|c| c.name.clone()).collect();
        for vb in &cs.derive_bipolar {
            let p_idx = find_electrode_pure(&cur_names, &vb.pos);
            let n_idx = find_electrode_pure(&cur_names, &vb.neg);
            match (p_idx, n_idx) {
                (Some(pi), Some(ni)) if pi < data.channels.len() && ni < data.channels.len() => {
                    let len = data.channels[pi].samples.len().min(data.channels[ni].samples.len());
                    let derived: Vec<f32> = (0..len)
                        .map(|k| data.channels[pi].samples[k] - data.channels[ni].samples[k])
                        .collect();
                    let unit = if data.channels[pi].unit.is_empty() {
                        "uV".to_string()
                    } else {
                        data.channels[pi].unit.clone()
                    };
                    data.channels.push(ExportChannel {
                        name: vb.name.clone(),
                        unit,
                        kind: vb.kind,
                        samples: derived,
                        bdf: None,
                    });
                }
                _ => {
                    warnings.push(format!(
                        "virtual bipolar '{}' ({} - {}) skipped (electrodes missing)",
                        vb.name, vb.pos, vb.neg,
                    ));
                }
            }
        }
    }
    // 4. Rename
    for rr in &cs.rename {
        let from = rr.from.trim();
        let to   = rr.to.trim();
        if from.is_empty() || to.is_empty() { continue; }
        for ch in &mut data.channels {
            if ch.name.trim().eq_ignore_ascii_case(from) {
                ch.name = to.to_string();
            }
        }
    }
    // 5. Drop
    if !cs.drop.is_empty() {
        let drop_set: HashSet<usize> = data.channels.iter().enumerate()
            .filter(|(_, ch)| cs.drop.iter().any(|p| glob_match(p, &ch.name)))
            .map(|(i, _)| i)
            .collect();
        if !drop_set.is_empty() {
            let mut idx = 0usize;
            data.channels.retain(|_| {
                let keep = !drop_set.contains(&idx);
                idx += 1;
                keep
            });
        }
    }
    warnings
}

// ── Inline-override rule helpers ──────────────────────────────────────────────────────────
// Keyed by the original (pre-profile) channel name for `rename`, `retype`, and `scale` so
// that editing multiple attributes on one channel works cleanly under the 5-step order
// (`retype → scale → derive_bipolar → rename → drop`).

/// Current explicit rename target for `orig_name`, if any.
pub fn rename_of<'a>(cs: &'a ChannelSetupStep, orig_name: &str) -> Option<&'a str> {
    let key = orig_name.trim();
    cs.rename.iter().rev()
        .find(|r| r.from.trim().eq_ignore_ascii_case(key))
        .map(|r| r.to.as_str())
}

/// Set or clear an exact rename rule for `orig_name`.  Also keeps any exact drop rule for
/// the channel's previous effective name in sync so dropping does not silently detach.
pub fn set_rename(cs: &mut ChannelSetupStep, orig_name: &str, new_name: Option<&str>) {
    let key = orig_name.trim();
    let old_eff = rename_of(cs, key).unwrap_or(key).to_string();
    let new_clean = new_name.map(str::trim).filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case(key));
    let new_eff = new_clean.unwrap_or(key).to_string();

    cs.rename.retain(|r| !r.from.trim().eq_ignore_ascii_case(key));
    if let Some(to) = new_clean {
        cs.rename.push(RenameRule { from: key.to_string(), to: to.to_string() });
    }
    if !old_eff.eq_ignore_ascii_case(&new_eff) {
        for p in &mut cs.drop {
            if !p.contains('*') && p.trim().eq_ignore_ascii_case(&old_eff) {
                *p = new_eff.clone();
            }
        }
    }
}

/// Set or clear an exact retype rule keyed by `orig_name`.
pub fn set_retype_exact(cs: &mut ChannelSetupStep, orig_name: &str, kind: Option<ChannelKind>) {
    let key = orig_name.trim();
    cs.retype.retain(|r| r.pattern.contains('*') || !r.pattern.trim().eq_ignore_ascii_case(key));
    if let Some(k) = kind {
        cs.retype.push(RetypeRule { pattern: key.to_string(), kind: k });
    }
}

/// Set or clear an exact scale rule keyed by `orig_name`.  `None` or `1.0` clears it.
pub fn set_scale_exact(cs: &mut ChannelSetupStep, orig_name: &str, factor: Option<f64>) {
    let key = orig_name.trim();
    cs.scale.retain(|r| r.pattern.contains('*') || !r.pattern.trim().eq_ignore_ascii_case(key));
    if let Some(f) = factor {
        if f.is_finite() && f != 0.0 && (f - 1.0).abs() > 1e-12 {
            cs.scale.push(ScaleRule { pattern: key.to_string(), factor: f });
        }
    }
}

/// Whether `effective_name` (post-rename) is currently dropped by `cs.drop`.
pub fn is_dropped(cs: &ChannelSetupStep, effective_name: &str) -> bool {
    cs.drop.iter().any(|p| glob_match(p, effective_name))
}

/// Set or clear an exact drop entry for `effective_name` (post-rename).
pub fn set_dropped_exact(cs: &mut ChannelSetupStep, effective_name: &str, dropped: bool) {
    let key = effective_name.trim();
    if dropped {
        if !cs.drop.iter().any(|p| !p.contains('*') && p.trim().eq_ignore_ascii_case(key)) {
            cs.drop.push(key.to_string());
        }
    } else {
        cs.drop.retain(|p| !glob_match(p, key));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recipe::VirtualBipolar;

    fn full_profile() -> DatasetProfile {
        DatasetProfile {
            version:      PROFILE_VERSION,
            name:         "Lab OpenBCI 16ch".into(),
            description:  "Test profile".into(),
            reference:    ReferenceKind::Monopolar,
            cap_template: CapTemplate::Standard1020,
            mains_hz:     Some(50.0),
            channels:     ChannelSetupStep {
                retype: vec![RetypeRule { pattern: "AUX1".into(), kind: ChannelKind::Ecg }],
                rename: vec![RenameRule { from: "Ch1".into(), to: "Fp1".into() }],
                drop:   vec!["Status".into()],
                derive_bipolar: vec![VirtualBipolar {
                    name: "HEOG".into(), pos: "EXG1".into(), neg: "EXG2".into(), kind: ChannelKind::Eog,
                }],
                scale:  vec![ScaleRule { pattern: "Ch1".into(), factor: 1000.0 }],
            },
        }
    }

    #[test]
    fn json_round_trip_covers_all_enum_variants() {
        for &r in ReferenceKind::ALL {
            for &c in CapTemplate::ALL {
                let mut p = full_profile();
                p.reference = r;
                p.cap_template = c;
                let json = p.to_json_pretty().expect("serialize");
                let back = DatasetProfile::from_json_str(&json).expect("deserialize");
                assert_eq!(p, back);
            }
        }
    }

    #[test]
    fn validate_rejects_bad_version_name_and_rules() {
        let mut p = full_profile();
        p.version = 0;
        assert!(matches!(p.validate(), Err(ProfileError::UnsupportedVersion { .. })));
        p.version = PROFILE_VERSION + 1;
        assert!(matches!(p.validate(), Err(ProfileError::UnsupportedVersion { .. })));

        let mut p = full_profile();
        p.name = "   ".into();
        assert!(matches!(p.validate(), Err(ProfileError::Invalid { what: "name", .. })));

        for bad_hz in [0.0, -50.0, f32::NAN, f32::INFINITY] {
            let mut p = full_profile();
            p.mains_hz = Some(bad_hz);
            assert!(matches!(p.validate(), Err(ProfileError::Invalid { what: "mains_hz", .. })));
        }

        for bad_fac in [0.0, f64::NAN, f64::INFINITY] {
            let mut p = full_profile();
            p.channels.scale[0].factor = bad_fac;
            assert!(matches!(p.validate(), Err(ProfileError::Invalid { what: "channels.scale", .. })));
        }

        let mut p = full_profile();
        p.channels.rename[0].to = " ".into();
        assert!(matches!(p.validate(), Err(ProfileError::Invalid { what: "channels.rename", .. })));

        let mut p = full_profile();
        p.channels.retype[0].pattern = "".into();
        assert!(matches!(p.validate(), Err(ProfileError::Invalid { what: "channels.retype", .. })));

        let mut p = full_profile();
        p.channels.drop[0] = " ".into();
        assert!(matches!(p.validate(), Err(ProfileError::Invalid { what: "channels.drop", .. })));

        let mut p = full_profile();
        p.channels.derive_bipolar[0].neg = "".into();
        assert!(matches!(p.validate(), Err(ProfileError::Invalid { what: "channels.derive_bipolar", .. })));
    }

    #[test]
    fn builtin_presets_validate_and_biosemi32_maps_to_known_electrodes() {
        let list = presets::builtin();
        assert!(!list.is_empty());
        let mut ids = HashSet::new();
        let mut names = HashSet::new();
        for (id, p) in &list {
            p.validate().unwrap_or_else(|e| panic!("preset {id} invalid: {e}"));
            assert!(ids.insert(*id), "duplicate preset id {id}");
            assert!(names.insert(p.name.as_str()), "duplicate preset name {}", p.name);
        }

        let bio = presets::find("biosemi-32").expect("biosemi-32 preset");
        assert_eq!(bio.channels.rename.len(), 32);
        let mut targets = HashSet::new();
        for r in &bio.channels.rename {
            assert!(targets.insert(r.to.clone()), "duplicate biosemi target {}", r.to);
            assert!(crate::topo::lookup(&r.to).is_some(), "unknown 10-20 target {}", r.to);
        }
    }

    #[test]
    fn apply_dry_and_apply_export_data_agree_across_all_five_steps() {
        let mut cs = ChannelSetupStep::default();
        set_retype_exact(&mut cs, "Ch1", Some(ChannelKind::Eeg));
        set_scale_exact(&mut cs, "Ch1", Some(1000.0));
        set_rename(&mut cs, "Ch1", Some("Fp1"));
        set_retype_exact(&mut cs, "AUX1", Some(ChannelKind::Ecg));
        set_dropped_exact(&mut cs, "Status", true);
        cs.derive_bipolar.push(VirtualBipolar {
            name: "HEOG".into(), pos: "EXG1".into(), neg: "EXG2".into(), kind: ChannelKind::Eog,
        });

        let dry_in = vec![
            DryChannelMeta { name: "Ch1".into(), kind: ChannelKind::Misc, unit: "mV".into(), unit_declared: true, pos: None, scale: 1.0, source_idx: Some(0) },
            DryChannelMeta { name: "AUX1".into(), kind: ChannelKind::Misc, unit: "uV".into(), unit_declared: true, pos: None, scale: 1.0, source_idx: Some(1) },
            DryChannelMeta { name: "EXG1".into(), kind: ChannelKind::Misc, unit: "uV".into(), unit_declared: true, pos: None, scale: 1.0, source_idx: Some(2) },
            DryChannelMeta { name: "EXG2".into(), kind: ChannelKind::Misc, unit: "uV".into(), unit_declared: true, pos: None, scale: 1.0, source_idx: Some(3) },
            DryChannelMeta { name: "Status".into(), kind: ChannelKind::Misc, unit: "".into(), unit_declared: false, pos: None, scale: 1.0, source_idx: Some(4) },
        ];
        let dry_out = apply_dry(&dry_in, &cs, None);

        let mut wet = ExportData {
            channels: vec![
                ExportChannel { name: "Ch1".into(), unit: "mV".into(), kind: ChannelKind::Misc, samples: vec![0.05, -0.05], bdf: None },
                ExportChannel { name: "AUX1".into(), unit: "uV".into(), kind: ChannelKind::Misc, samples: vec![1.0, 2.0], bdf: None },
                ExportChannel { name: "EXG1".into(), unit: "uV".into(), kind: ChannelKind::Misc, samples: vec![10.0, 20.0], bdf: None },
                ExportChannel { name: "EXG2".into(), unit: "uV".into(), kind: ChannelKind::Misc, samples: vec![3.0, 5.0], bdf: None },
                ExportChannel { name: "Status".into(), unit: "".into(), kind: ChannelKind::Misc, samples: vec![0.0, 0.0], bdf: None },
            ],
            sfreq: 100.0,
            samples_per_record: 0,
            record_duration_s: 0.0,
            start: None,
            n_samples: 2,
        };
        let warnings = apply_export_data(&mut wet, &cs, ScaleMode::Full);
        assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");

        let dry_names: Vec<&str> = dry_out.iter().map(|c| c.name.as_str()).collect();
        let wet_names: Vec<&str> = wet.channels.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(dry_names, vec!["Fp1", "AUX1", "EXG1", "EXG2", "HEOG"]);
        assert_eq!(dry_names, wet_names);

        let dry_kinds: Vec<ChannelKind> = dry_out.iter().map(|c| c.kind).collect();
        let wet_kinds: Vec<ChannelKind> = wet.channels.iter().map(|c| c.kind).collect();
        assert_eq!(dry_kinds, vec![
            ChannelKind::Eeg, ChannelKind::Ecg, ChannelKind::Misc, ChannelKind::Misc, ChannelKind::Eog,
        ]);
        assert_eq!(dry_kinds, wet_kinds);

        assert!(dry_out[0].pos.is_some(), "renaming Ch1 → Fp1 should populate 10-20 position");
        assert!((dry_out[0].scale - 1000.0).abs() < 1e-9);
        assert_eq!(wet.channels[0].samples, vec![50.0, -50.0]);
        assert_eq!(wet.channels[4].samples, vec![7.0, 15.0]);
    }

    #[test]
    fn scale_mode_sign_only_flips_sign_without_changing_magnitude() {
        let mut cs = ChannelSetupStep::default();
        set_scale_exact(&mut cs, "A", Some(1000.0));
        set_scale_exact(&mut cs, "B", Some(-1000.0));
        let mut data = ExportData {
            channels: vec![
                ExportChannel { name: "A".into(), unit: "uV".into(), kind: ChannelKind::Eeg, samples: vec![1.0, -2.0], bdf: None },
                ExportChannel { name: "B".into(), unit: "uV".into(), kind: ChannelKind::Eeg, samples: vec![1.0, -2.0], bdf: None },
            ],
            sfreq: 100.0, samples_per_record: 0, record_duration_s: 0.0, start: None, n_samples: 2,
        };
        apply_export_data(&mut data, &cs, ScaleMode::SignOnly);
        assert_eq!(data.channels[0].samples, vec![1.0, -2.0]);
        assert_eq!(data.channels[1].samples, vec![-1.0, 2.0]);
    }

    #[test]
    fn save_load_round_trip_and_slug_sanitization() {
        let dir = std::env::temp_dir().join(format!("phasic-profile-io-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let p = full_profile();
        let path = dir.join(format!("{}.json", DatasetProfile::slug(&p.name)));
        p.save_file(&path).expect("save");
        let loaded = DatasetProfile::load_file(&path).expect("load");
        assert_eq!(loaded, p);
        std::fs::remove_dir_all(&dir).unwrap();

        assert_eq!(DatasetProfile::slug("Lab OpenBCI 16ch (EU)!"), "lab-openbci-16ch-eu");
        assert_eq!(DatasetProfile::slug("../../../"), "profile");
        assert_eq!(DatasetProfile::slug(""), "profile");
    }

    #[test]
    fn sig_changes_when_any_field_changes() {
        let p0 = full_profile();
        let mut p1 = p0.clone(); p1.reference = ReferenceKind::Bipolar;
        let mut p2 = p0.clone(); p2.mains_hz = Some(60.0);
        let mut p3 = p0.clone(); set_scale_exact(&mut p3.channels, "Ch1", Some(-1.0));
        assert_ne!(p0.sig(), p1.sig());
        assert_ne!(p0.sig(), p2.sig());
        assert_ne!(p0.sig(), p3.sig());
    }
}
