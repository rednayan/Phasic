//! Parsers for BIDS sidecar files: the TSV tables (`channels`, `events`,
//! `electrodes`, `participants`) and the JSON metadata (`dataset_description`,
//! `_eeg`, `coordsystem`).
//!
//! These consume the *paths* resolved by the inheritance principle in
//! `mod.rs` and turn them into typed values the loader (Phase 5) layers onto a
//! document.  Every parser is lenient: a missing file, missing column, or `n/a`
//! cell yields an empty/`None` result rather than an error — a malformed sidecar
//! should never stop a recording from opening.

use std::collections::HashMap;
use std::path::Path;
use serde_json::Value;

// ── channels.tsv ────────────────────────────────────────────────────────────

/// One row of `channels.tsv`: the authoritative channel name, its type
/// (`EEG`/`EOG`/`ECG`/…, uppercased per spec), units (`uV`, `V`, …), and
/// whether the BIDS `status` column flags it `"bad"`.
/// `kind`/`units` are empty when the column is absent or `n/a`.
#[derive(Clone, Debug, PartialEq)]
pub struct ChannelMeta {
    pub name:  String,
    pub kind:  String,
    pub units: String,
    pub bad:   bool,
}

/// Parse `channels.tsv` in file order (which matches the signal order in the
/// recording).  Rows without a `name` are skipped.
pub fn parse_channels(path: &Path) -> Vec<ChannelMeta> {
    let Some(tsv) = Tsv::read(path) else { return Vec::new() };
    let (name_i, type_i, unit_i, status_i) = (
        tsv.col("name"),
        tsv.col("type"),
        tsv.col("units"),
        tsv.col("status"),
    );
    tsv.rows.iter().filter_map(|row| {
        let name = cell(row, name_i)?;
        if name.is_empty() { return None; }
        let bad = cell(row, status_i).is_some_and(|s| s.eq_ignore_ascii_case("bad"));
        Some(ChannelMeta {
            name,
            kind:  cell(row, type_i).unwrap_or_default(),
            units: cell(row, unit_i).unwrap_or_default(),
            bad,
        })
    }).collect()
}

// ── events.tsv ──────────────────────────────────────────────────────────────

/// Parse `events.tsv` into annotations on the recording's own time axis.  Text
/// prefers `trial_type`, then `value`, falling back to `"event"`.  A missing or
/// `n/a` duration becomes 0.  Rows without a numeric `onset` are skipped.
pub fn parse_events(path: &Path) -> Vec<crate::io::Annotation> {
    let Some(tsv) = Tsv::read(path) else { return Vec::new() };
    let onset_i = tsv.col("onset");
    let dur_i   = tsv.col("duration");
    let text_i  = tsv.col("trial_type").or_else(|| tsv.col("value"));
    tsv.rows.iter().filter_map(|row| {
        let onset = num(row, onset_i)?;
        let text  = cell(row, text_i).filter(|s| !s.is_empty())
            .unwrap_or_else(|| "event".to_string());
        Some(crate::io::Annotation {
            onset_s:    onset,
            duration_s: num(row, dur_i).unwrap_or(0.0),
            text,
        })
    }).collect()
}

/// Format annotations as a BIDS-compliant `_events.tsv` string (`onset\tduration\ttrial_type`).
pub fn format_events_tsv(anns: &[crate::io::Annotation]) -> String {
    use std::fmt::Write as _;
    let mut out = String::from("onset\tduration\ttrial_type\n");
    for a in anns {
        let label = sanitize_tsv_cell(&a.text);
        let _ = writeln!(out, "{:.6}\t{:.6}\t{label}", a.onset_s.max(0.0), a.duration_s.max(0.0));
    }
    out
}

/// Format annotations as a BIDS `_events.tsv` with optional model provenance columns
/// (`onset\tduration\ttrial_type\tconfidence\tsource_model`).  Extra columns are valid
/// under BIDS and ignored cleanly by standard readers while preserving model attribution.
pub fn format_events_tsv_with_provenance(
    rows: &[(crate::io::Annotation, Option<f32>, Option<&str>)],
) -> String {
    use std::fmt::Write as _;
    let mut out = String::from("onset\tduration\ttrial_type\tconfidence\tsource_model\n");
    for (a, conf, model) in rows {
        let label = sanitize_tsv_cell(&a.text);
        let onset = if a.onset_s.is_finite() { a.onset_s.max(0.0) } else { 0.0 };
        let dur   = if a.duration_s.is_finite() { a.duration_s.max(0.0) } else { 0.0 };
        let conf_s = match conf {
            Some(c) if c.is_finite() => format!("{c:.6}"),
            _ => "n/a".to_string(),
        };
        let model_s = match model {
            Some(m) => sanitize_tsv_cell(m),
            None    => "n/a".to_string(),
        };
        let _ = writeln!(out, "{onset:.6}\t{dur:.6}\t{label}\t{conf_s}\t{model_s}");
    }
    out
}

/// Companion BIDS `_events.json` sidecar path for a given `_events.tsv` path.
pub fn companion_events_json_path(events_tsv: &Path) -> std::path::PathBuf {
    events_tsv.with_extension("json")
}

/// Format a valid BIDS `_events.json` sidecar describing the standard columns
/// (`onset`, `duration`, `trial_type`, `confidence`, `source_model`) plus an optional
/// nested `"PhasicProvenance"` object.
pub fn format_events_json_sidecar(phasic_provenance: Option<&Value>) -> String {
    let mut obj = serde_json::Map::new();
    obj.insert("onset".into(), serde_json::json!({
        "Description": "Onset (in seconds) of the event measured from the beginning of the acquisition.",
        "Units": "s",
    }));
    obj.insert("duration".into(), serde_json::json!({
        "Description": "Duration of the event (measured from onset).",
        "Units": "s",
    }));
    obj.insert("trial_type".into(), serde_json::json!({
        "Description": "Primary categorisation of each event or predicted class label.",
    }));
    obj.insert("confidence".into(), serde_json::json!({
        "Description": "Model predicted probability or duration-weighted mean confidence for the event (0 to 1, n/a for non-model annotations).",
        "Units": "n/a",
    }));
    obj.insert("source_model".into(), serde_json::json!({
        "Description": "Name of the ONNX model that generated the event, or n/a for recording/manual annotations.",
    }));
    if let Some(prov) = phasic_provenance {
        obj.insert("PhasicProvenance".into(), prov.clone());
    }
    let mut s = serde_json::to_string_pretty(&Value::Object(obj))
        .unwrap_or_else(|_| "{}".to_string());
    s.push('\n');
    s
}

fn sanitize_tsv_cell(raw: &str) -> String {
    let safe: String = raw.chars()
        .map(|c| match c { '\t' | '\r' | '\n' => ' ', _ => c })
        .collect();
    let trimmed = safe.trim();
    if trimmed.is_empty() { "n/a".to_string() } else { trimmed.to_string() }
}

/// Split one RFC-4180 CSV line, handling quoted fields containing commas and `""` escapes.
fn split_csv_line(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' if in_quotes => {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    cur.push('"');
                } else {
                    in_quotes = false;
                }
            }
            '"' if !in_quotes && cur.trim().is_empty() => {
                cur.clear();
                in_quotes = true;
            }
            ',' if !in_quotes => {
                out.push(cur.trim().to_string());
                cur.clear();
            }
            _ => cur.push(c),
        }
    }
    out.push(cur.trim().to_string());
    out
}

/// Parse annotations from either a BIDS `_events.tsv` (tab-separated) or a headered `.csv`
/// (`onset|time|start_s`, `duration|dur|duration_s` or `end_s`, `trial_type|label|description|value|class`).
pub fn parse_events_file(path: &Path) -> Vec<crate::io::Annotation> {
    let is_csv = path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("csv"));
    if !is_csv {
        return parse_events(path);
    }
    let Ok(text) = std::fs::read_to_string(path) else { return Vec::new() };
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let Some(hdr_line) = lines.next() else { return Vec::new() };
    let hdr: Vec<String> = split_csv_line(hdr_line.trim_start_matches('\u{feff}'))
        .into_iter()
        .map(|s| s.to_ascii_lowercase())
        .collect();
    let col = |name: &str| hdr.iter().position(|h| h == name);
    let onset_i = col("onset").or_else(|| col("time")).or_else(|| col("start_s"));
    let dur_i   = col("duration").or_else(|| col("dur")).or_else(|| col("duration_s"));
    let end_i   = col("end_s");
    let text_i  = col("trial_type")
        .or_else(|| col("label"))
        .or_else(|| col("description"))
        .or_else(|| col("value"))
        .or_else(|| col("class"));
    lines.filter_map(|line| {
        let cells = split_csv_line(line);
        let onset: f64 = cells.get(onset_i?)?.parse().ok()?;
        if !onset.is_finite() {
            return None;
        }
        let duration = dur_i
            .and_then(|i| cells.get(i))
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|v| v.is_finite())
            .or_else(|| {
                end_i
                    .and_then(|i| cells.get(i))
                    .and_then(|s| s.parse::<f64>().ok())
                    .filter(|v| v.is_finite())
                    .map(|end| (end - onset).max(0.0))
            })
            .unwrap_or(0.0)
            .max(0.0);
        let text = text_i.and_then(|i| cells.get(i))
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("n/a"))
            .cloned()
            .unwrap_or_else(|| "event".to_string());
        Some(crate::io::Annotation { onset_s: onset.max(0.0), duration_s: duration, text })
    }).collect()
}

// ── electrodes.tsv ──────────────────────────────────────────────────────────

/// Parse `electrodes.tsv` into `(name, [x, y, z])` positions in the file's
/// native units (see `coordsystem.json`).  The topomap normalises to a unit
/// sphere, so the units are not applied here.  Electrodes missing any coordinate
/// are skipped.
pub fn parse_electrodes(path: &Path) -> Vec<(String, [f64; 3])> {
    let Some(tsv) = Tsv::read(path) else { return Vec::new() };
    let name_i = tsv.col("name");
    let (xi, yi, zi) = (tsv.col("x"), tsv.col("y"), tsv.col("z"));
    tsv.rows.iter().filter_map(|row| {
        let name = cell(row, name_i).filter(|s| !s.is_empty())?;
        Some((name, [num(row, xi)?, num(row, yi)?, num(row, zi)?]))
    }).collect()
}

// ── participants.tsv ────────────────────────────────────────────────────────

/// Parse `participants.tsv` into `participant_id` → (column → value), excluding
/// the id column itself and `n/a` cells.  Used for browser labels / tooltips.
pub fn parse_participants(path: &Path) -> HashMap<String, HashMap<String, String>> {
    let Some(tsv) = Tsv::read(path) else { return HashMap::new() };
    let Some(id_i) = tsv.col("participant_id") else { return HashMap::new() };
    let mut out = HashMap::new();
    for row in &tsv.rows {
        let Some(id) = cell(row, Some(id_i)).filter(|s| !s.is_empty()) else { continue };
        let mut cols = HashMap::new();
        for (i, key) in tsv.header.iter().enumerate() {
            if i == id_i { continue; }
            if let Some(v) = cell(row, Some(i)).filter(|s| !s.is_empty()) {
                cols.insert(key.clone(), v);
            }
        }
        out.insert(id, cols);
    }
    out
}

// ── dataset_description.json ─────────────────────────────────────────────────

#[derive(Clone, Debug, Default, PartialEq)]
pub struct DatasetDescription {
    pub name:         Option<String>,
    pub bids_version: Option<String>,
}

pub fn parse_dataset_description(path: &Path) -> DatasetDescription {
    let v = read_json(path);
    DatasetDescription {
        name:         v.as_ref().and_then(|v| str_field(v, "Name")),
        bids_version: v.as_ref().and_then(|v| str_field(v, "BIDSVersion")),
    }
}

// ── _eeg.json ────────────────────────────────────────────────────────────────

/// High-level filter summary extracted from BIDS `_eeg.json` `SoftwareFilters`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SoftwareFilterSummary {
    pub highpass_hz: Option<f64>,
    pub lowpass_hz:  Option<f64>,
    pub notches_hz:  Vec<f64>,
}

impl SoftwareFilterSummary {
    pub fn is_empty(&self) -> bool {
        self.highpass_hz.is_none() && self.lowpass_hz.is_none() && self.notches_hz.is_empty()
    }

    /// Merge another filter summary into `self`, keeping the tightest bandpass bounds
    /// (`max` high-pass, `min` low-pass) and deduplicated sorted notch frequencies.
    pub fn merge_from(&mut self, other: &Self) {
        if let Some(hp) = other.highpass_hz {
            if hp.is_finite() && hp > 0.0 {
                self.highpass_hz = Some(self.highpass_hz.map_or(hp, |a| a.max(hp)));
            }
        }
        if let Some(lp) = other.lowpass_hz {
            if lp.is_finite() && lp > 0.0 {
                self.lowpass_hz = Some(self.lowpass_hz.map_or(lp, |a| a.min(lp)));
            }
        }
        for &f in &other.notches_hz {
            if f.is_finite() && f > 0.0
                && !self.notches_hz.iter().any(|&x| (x - f).abs() <= 0.1)
            {
                self.notches_hz.push(f);
            }
        }
        self.notches_hz.sort_by(|a, b| a.total_cmp(b));
    }
}

/// The `_eeg.json` fields we consume.  `PowerLineFrequency` is a number or the
/// string `"n/a"`; the latter yields `None`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EegJson {
    pub sampling_frequency:   Option<f64>,
    pub power_line_frequency: Option<f64>,
    pub eeg_reference:        Option<String>,
    pub task_name:            Option<String>,
    pub manufacturer:         Option<String>,
    pub software_filters:     SoftwareFilterSummary,
}

fn push_notch_unique(out: &mut Vec<f64>, f: f64) {
    if f.is_finite() && f > 0.0 && !out.iter().any(|&x| (x - f).abs() <= 0.1) {
        out.push(f);
    }
}

/// Best-effort extraction of high-pass, low-pass, and notch frequencies from a BIDS
/// `_eeg.json` `"SoftwareFilters"` object (handles MNE-BIDS, EEGLAB, BrainVision, and
/// FieldTrip conventions; `"n/a"` and malformed entries are ignored safely).
pub fn parse_software_filters(v: &serde_json::Value) -> SoftwareFilterSummary {
    let mut out = SoftwareFilterSummary::default();
    let Some(sf) = v.get("SoftwareFilters").and_then(|x| x.as_object()) else {
        return out;
    };
    let mut set_hp = |hp: f64| {
        if hp.is_finite() && hp > 0.0 {
            out.highpass_hz = Some(out.highpass_hz.map_or(hp, |a| a.max(hp)));
        }
    };
    let mut set_lp = |lp: f64| {
        if lp.is_finite() && lp > 0.0 {
            out.lowpass_hz = Some(out.lowpass_hz.map_or(lp, |a| a.min(lp)));
        }
    };

    for (fname, params) in sf {
        let Some(obj) = params.as_object() else { continue };
        let fl = fname.to_ascii_lowercase();
        let is_notch_name = fl.contains("notch") || fl.contains("line")
            || fl.contains("zapline") || fl.contains("bandstop");
        let is_hp_name = fl.contains("highpass") || fl.contains("high-pass")
            || fl.contains("high_pass") || fl.contains("high pass") || fl == "hp";
        let is_lp_name = fl.contains("lowpass") || fl.contains("low-pass")
            || fl.contains("low_pass") || fl.contains("low pass")
            || fl.contains("anti-alias") || fl.contains("antialias") || fl == "lp";

        for (k, val) in obj {
            let kl = k.to_ascii_lowercase();
            let pos_num = || val.as_f64().filter(|x| x.is_finite() && *x > 0.0);
            let pos_arr = || -> Option<Vec<f64>> {
                let arr = val.as_array()?;
                let nums: Vec<f64> = arr.iter()
                    .filter_map(|x| x.as_f64().filter(|v| v.is_finite() && *v > 0.0))
                    .collect();
                (!nums.is_empty()).then_some(nums)
            };

            if kl.contains("highpass") || kl.contains("high_pass") || kl.contains("lowercutoff")
                || kl.contains("lower_cutoff") || kl.contains("lowcutoff")
            {
                if let Some(n) = pos_num() { set_hp(n); }
            } else if kl.contains("lowpass") || kl.contains("low_pass") || kl.contains("uppercutoff")
                || kl.contains("upper_cutoff") || kl.contains("highcutoff")
            {
                if let Some(n) = pos_num() { set_lp(n); }
            } else if kl.contains("notch") || kl.contains("stopband")
                || (is_notch_name && (kl.contains("freq") || kl.contains("cutoff") || kl.contains("hz")))
            {
                if let Some(nums) = pos_arr() {
                    if kl.contains("stopband") && nums.len() == 2 && nums[0] < nums[1] {
                        push_notch_unique(&mut out.notches_hz, 0.5 * (nums[0] + nums[1]));
                    } else {
                        for n in nums { push_notch_unique(&mut out.notches_hz, n); }
                    }
                } else if let Some(n) = pos_num() {
                    push_notch_unique(&mut out.notches_hz, n);
                }
            } else if kl.contains("cutoff") || kl.contains("cut_off") || kl.contains("passband") {
                if let Some(nums) = pos_arr() {
                    if nums.len() == 2 && nums[0] < nums[1] {
                        if is_notch_name {
                            push_notch_unique(&mut out.notches_hz, 0.5 * (nums[0] + nums[1]));
                        } else {
                            set_hp(nums[0]);
                            set_lp(nums[1]);
                        }
                    } else if is_notch_name {
                        for n in nums { push_notch_unique(&mut out.notches_hz, n); }
                    }
                } else if let Some(n) = pos_num() {
                    if is_notch_name {
                        push_notch_unique(&mut out.notches_hz, n);
                    } else if is_hp_name {
                        set_hp(n);
                    } else if is_lp_name {
                        set_lp(n);
                    }
                }
            }
        }
    }
    out.notches_hz.sort_by(|a, b| a.total_cmp(b));
    out
}

/// Map a BIDS `EEGReference` string (e.g. `"Cz"`, `"average"`, `"bipolar"`, `"CSD"`,
/// `"CMS/DRL"`, `"n/a"`) to [`crate::profile::ReferenceKind`].
pub fn infer_reference_kind(eeg_reference: &str) -> crate::profile::ReferenceKind {
    use crate::profile::ReferenceKind;
    let trimmed = eeg_reference.trim();
    let lower = trimmed.to_ascii_lowercase();
    if lower.is_empty() || matches!(lower.as_str(), "n/a" | "unknown" | "none" | "other" | "various") {
        return ReferenceKind::Unknown;
    }
    if lower.contains("csd") || lower.contains("laplacian")
        || lower.contains("hjorth") || lower.contains("current source density")
    {
        return ReferenceKind::Csd;
    }
    if lower.contains("average") || lower == "car" || lower == "avg"
        || lower.split(|c: char| !c.is_alphanumeric()).any(|w| w == "car")
    {
        return ReferenceKind::CommonAverage;
    }
    if lower.contains("bipolar") || lower.contains("double banana") || lower.contains("double-banana")
        || lower.contains("tcp") || lower.contains("longitudinal") || lower.contains("transverse")
    {
        return ReferenceKind::Bipolar;
    }
    if lower.contains("monopolar") || lower.contains("linked") || lower.contains("mastoid")
        || lower.contains("ear") || lower.contains("cms") || lower.contains("nose")
        || lower.contains("vertex") || lower.contains("single") || lower.contains("offline")
        || crate::topo::lookup(trimmed).is_some()
    {
        return ReferenceKind::Monopolar;
    }
    ReferenceKind::Unknown
}

/// Parse and deep-merge a chain of `_eeg.json` files ordered least→most specific
/// (as `mod.rs` produces them), so a nearer sidecar overrides a farther one.
pub fn parse_eeg_json(paths: &[std::path::PathBuf]) -> EegJson {
    let mut out = EegJson::default();
    for p in paths {
        let Some(v) = read_json(p) else { continue };
        if let Some(x) = num_field(&v, "SamplingFrequency")   { out.sampling_frequency   = Some(x); }
        if let Some(x) = num_field(&v, "PowerLineFrequency")  { out.power_line_frequency = Some(x); }
        if let Some(x) = str_field(&v, "EEGReference")        { out.eeg_reference        = Some(x); }
        if let Some(x) = str_field(&v, "TaskName")            { out.task_name            = Some(x); }
        if let Some(x) = str_field(&v, "Manufacturer")        { out.manufacturer         = Some(x); }
        out.software_filters.merge_from(&parse_software_filters(&v));
    }
    out
}

// ── coordsystem.json ─────────────────────────────────────────────────────────

#[derive(Clone, Debug, Default, PartialEq)]
pub struct CoordSystem {
    /// `EEGCoordinateUnits` — `"m"`, `"cm"`, `"mm"` (informational; the topomap
    /// normalises regardless).
    pub units:  Option<String>,
    /// `EEGCoordinateSystem` — e.g. `"CapTrak"`, `"EEGLAB"`.
    pub system: Option<String>,
}

pub fn parse_coordsystem(path: &Path) -> CoordSystem {
    let v = read_json(path);
    CoordSystem {
        units:  v.as_ref().and_then(|v| str_field(v, "EEGCoordinateUnits")),
        system: v.as_ref().and_then(|v| str_field(v, "EEGCoordinateSystem")),
    }
}

// ── shared helpers ───────────────────────────────────────────────────────────

/// A parsed TSV: a header row plus data rows, split on tabs.  Blank lines are
/// dropped.  Cells are kept raw; callers `clean` them on read.
struct Tsv {
    header: Vec<String>,
    rows:   Vec<Vec<String>>,
}

impl Tsv {
    fn read(path: &Path) -> Option<Tsv> {
        let text = std::fs::read_to_string(path).ok()?;
        let mut lines = text.lines().filter(|l| !l.trim().is_empty());
        let header: Vec<String> = lines.next()?
            .split('\t').map(|s| s.trim().to_string()).collect();
        let rows = lines
            .map(|l| l.split('\t').map(|s| s.to_string()).collect())
            .collect();
        Some(Tsv { header, rows })
    }

    /// Column index by header name (case-insensitive).
    fn col(&self, name: &str) -> Option<usize> {
        self.header.iter().position(|h| h.eq_ignore_ascii_case(name))
    }
}

/// A trimmed cell value, treating `n/a` (any case) and empty as absent.
fn cell(row: &[String], idx: Option<usize>) -> Option<String> {
    let s = idx.and_then(|i| row.get(i))?.trim();
    if s.is_empty() || s.eq_ignore_ascii_case("n/a") { None } else { Some(s.to_string()) }
}

/// A numeric cell, `None` for missing / `n/a` / unparsable.
fn num(row: &[String], idx: Option<usize>) -> Option<f64> {
    cell(row, idx)?.parse().ok()
}

fn read_json(path: &Path) -> Option<Value> {
    serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()
}

fn str_field(v: &Value, key: &str) -> Option<String> {
    let s = v.get(key)?.as_str()?.trim();
    if s.is_empty() || s.eq_ignore_ascii_case("n/a") {
        None
    } else {
        Some(s.to_string())
    }
}

fn num_field(v: &Value, key: &str) -> Option<f64> {
    v.get(key).and_then(Value::as_f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str, body: &str) -> std::path::PathBuf {
        let p = std::env::temp_dir()
            .join(format!("phasic_sidecar_{}_{name}", std::process::id()));
        std::fs::write(&p, body).unwrap();
        p
    }

    #[test]
    fn channels_names_types_units_and_na() {
        let p = tmp("channels.tsv",
            "name\ttype\tunits\tstatus\nFp1\tEEG\tuV\tgood\nEOG1\tEOG\tuV\tbad\nTRIG\tTRIG\tn/a\tgood\n");
        let ch = parse_channels(&p);
        std::fs::remove_file(&p).ok();
        assert_eq!(ch.len(), 3);
        assert_eq!(ch[0], ChannelMeta { name: "Fp1".into(), kind: "EEG".into(), units: "uV".into(), bad: false });
        assert_eq!(ch[1].kind, "EOG");
        assert!(ch[1].bad, "status=bad must be flagged");
        assert_eq!(ch[2].units, "", "n/a units become empty");
        assert!(!ch[2].bad);
    }

    #[test]
    fn events_onset_duration_text_and_fallback() {
        let p = tmp("events.tsv",
            "onset\tduration\ttrial_type\n0.5\t0.2\tstim\n1.0\tn/a\t\n2.0\t0.1\ttarget\n");
        let ev = parse_events(&p);
        std::fs::remove_file(&p).ok();
        assert_eq!(ev.len(), 3);
        assert!((ev[0].onset_s - 0.5).abs() < 1e-9 && (ev[0].duration_s - 0.2).abs() < 1e-9);
        assert_eq!(ev[0].text, "stim");
        assert_eq!(ev[1].duration_s, 0.0, "n/a duration → 0");
        assert_eq!(ev[1].text, "event", "empty trial_type → fallback");
    }

    #[test]
    fn electrodes_xyz_skips_incomplete() {
        let p = tmp("electrodes.tsv",
            "name\tx\ty\tz\nFp1\t-0.03\t0.08\t0.01\nBad\tn/a\t0.0\t0.0\n");
        let el = parse_electrodes(&p);
        std::fs::remove_file(&p).ok();
        assert_eq!(el.len(), 1, "electrode with n/a coord skipped");
        assert_eq!(el[0].0, "Fp1");
        assert!((el[0].1[1] - 0.08).abs() < 1e-9);
    }

    #[test]
    fn dataset_description_and_coordsystem_json() {
        let p = tmp("dataset_description.json",
            r#"{"Name": "My EEG Study", "BIDSVersion": "1.8.0"}"#);
        let dd = parse_dataset_description(&p);
        std::fs::remove_file(&p).ok();
        assert_eq!(dd.name.as_deref(), Some("My EEG Study"));
        assert_eq!(dd.bids_version.as_deref(), Some("1.8.0"));

        let c = tmp("coordsystem.json",
            r#"{"EEGCoordinateUnits": "mm", "EEGCoordinateSystem": "CapTrak"}"#);
        let cs = parse_coordsystem(&c);
        std::fs::remove_file(&c).ok();
        assert_eq!(cs.units.as_deref(), Some("mm"));
    }

    #[test]
    fn eeg_json_merges_nearest_wins_and_na_powerline() {
        // Root: sfreq + powerline; nearest overrides sfreq and adds reference.
        let root = tmp("root_eeg.json",
            r#"{"SamplingFrequency": 500, "PowerLineFrequency": 60, "Manufacturer": "Biosemi", "EEGReference": "n/a"}"#);
        let near = tmp("near_eeg.json",
            r#"{"SamplingFrequency": 256, "EEGReference": "Cz", "PowerLineFrequency": "n/a"}"#);
        let merged = parse_eeg_json(&[root.clone(), near.clone()]);
        let root_only = parse_eeg_json(&[root.clone()]);
        std::fs::remove_file(&root).ok();
        std::fs::remove_file(&near).ok();
        assert_eq!(root_only.eeg_reference, None, "n/a string must be filtered to None");
        assert_eq!(merged.sampling_frequency, Some(256.0), "nearest wins");
        assert_eq!(merged.eeg_reference.as_deref(), Some("Cz"));
        assert_eq!(merged.manufacturer.as_deref(), Some("Biosemi"));
        // "n/a" string is not a number → the field stays whatever the last
        // NUMERIC value set it to (the root's 60).
        assert_eq!(merged.power_line_frequency, Some(60.0));
    }

    #[test]
    fn events_tsv_round_trip_and_csv_import() {
        let orig = vec![
            crate::io::Annotation { onset_s: 1.25, duration_s: 30.0, text: "Sleep\tstage\nN2".into() },
            crate::io::Annotation { onset_s: 45.5, duration_s: 0.0, text: "BAD_muscle".into() },
        ];
        let tsv = format_events_tsv(&orig);
        let p = tmp("rt_events.tsv", &tsv);
        let back = parse_events_file(&p);
        std::fs::remove_file(&p).ok();
        assert_eq!(back.len(), 2);
        assert!((back[0].onset_s - 1.25).abs() < 1e-6);
        assert!((back[0].duration_s - 30.0).abs() < 1e-6);
        assert_eq!(back[0].text, "Sleep stage N2");
        assert_eq!(back[1].text, "BAD_muscle");

        let pcsv = tmp("events.csv", "onset,duration,label\n2.5,1.0,Spike\n10.0,n/a,Artifact\n");
        let csv = parse_events_file(&pcsv);
        std::fs::remove_file(&pcsv).ok();
        assert_eq!(csv.len(), 2);
        assert_eq!(csv[0].text, "Spike");
        assert!((csv[0].duration_s - 1.0).abs() < 1e-9);
        assert_eq!(csv[1].text, "Artifact");
        assert_eq!(csv[1].duration_s, 0.0);
    }

    #[test]
    fn provenance_events_tsv_and_model_csv_round_trip() {
        let rows = vec![
            (crate::io::Annotation { onset_s: 0.0, duration_s: 30.0, text: "Wake".into() },
             Some(0.95f32), Some("SleepFM\tv2")),
            (crate::io::Annotation { onset_s: 30.0, duration_s: 0.0, text: "Manual\nmarker".into() },
             None, None),
        ];
        let tsv = format_events_tsv_with_provenance(&rows);
        assert!(tsv.starts_with("onset\tduration\ttrial_type\tconfidence\tsource_model\n"));
        assert!(tsv.contains("0.950000\tSleepFM v2\n"));
        assert!(tsv.contains("Manual marker\tn/a\tn/a\n"));

        let ptsv = tmp("prov_events.tsv", &tsv);
        let back = parse_events(&ptsv);
        std::fs::remove_file(&ptsv).ok();
        assert_eq!(back.len(), 2);
        assert_eq!(back[0].text, "Wake");
        assert!((back[0].duration_s - 30.0).abs() < 1e-6);
        assert_eq!(back[1].text, "Manual marker");

        // Model-pane epochs CSV (`start_s,end_s,class,...`) with quoted comma & escaped quote.
        let epochs_csv = "start_s,end_s,class,p_Wake,p_N2\n\
                          0.000,30.000,\"Sleep, \"\"stage\"\" 2\",0.10,0.90\n\
                          30.000,60.000,REM,0.05,0.95\n";
        let pep = tmp("model_epochs.csv", epochs_csv);
        let ep = parse_events_file(&pep);
        std::fs::remove_file(&pep).ok();
        assert_eq!(ep.len(), 2);
        assert_eq!(ep[0].text, "Sleep, \"stage\" 2");
        assert!((ep[0].duration_s - 30.0).abs() < 1e-6);
        assert_eq!(ep[1].text, "REM");

        // Model-pane detection events CSV (`start_s,end_s,duration_s,class,peak_p,threshold`).
        let events_csv = "start_s,end_s,duration_s,class,peak_p,threshold\n\
                          2990.000,3030.000,40.000,seizure,0.880000,0.500\n";
        let pev = tmp("model_events.csv", events_csv);
        let ev = parse_events_file(&pev);
        std::fs::remove_file(&pev).ok();
        assert_eq!(ev.len(), 1);
        assert!((ev[0].onset_s - 2990.0).abs() < 1e-6);
        assert!((ev[0].duration_s - 40.0).abs() < 1e-6);
        assert_eq!(ev[0].text, "seizure");
    }

    #[test]
    fn software_filters_parse_and_merge_across_bids_sidecars() {
        let root = tmp("sf_root_eeg.json", r#"{
            "SoftwareFilters": {
                "Anti-aliasing filter": { "HalfAmplitudeCutOffHz": 100.0 },
                "HighPass": { "CutoffFrequency": 0.1 }
            }
        }"#);
        let near = tmp("sf_near_eeg.json", r#"{
            "SoftwareFilters": {
                "BandPass": { "HalfAmplitudeCutOffHz": [0.5, 45.0] },
                "NotchFilter": { "NotchFrequencies": [50.0, 100.0] }
            }
        }"#);
        let na = tmp("sf_na_eeg.json", r#"{"SoftwareFilters": "n/a"}"#);

        let merged = parse_eeg_json(&[root.clone(), near.clone(), na.clone()]);
        std::fs::remove_file(&root).ok();
        std::fs::remove_file(&near).ok();
        std::fs::remove_file(&na).ok();

        assert_eq!(merged.software_filters.highpass_hz, Some(0.5));
        assert_eq!(merged.software_filters.lowpass_hz, Some(45.0));
        assert_eq!(merged.software_filters.notches_hz, vec![50.0, 100.0]);
    }

    #[test]
    fn infer_reference_kind_maps_common_bids_strings() {
        use crate::profile::ReferenceKind;
        assert_eq!(infer_reference_kind("Cz"), ReferenceKind::Monopolar);
        assert_eq!(infer_reference_kind("CMS/DRL"), ReferenceKind::Monopolar);
        assert_eq!(infer_reference_kind("linked mastoids"), ReferenceKind::Monopolar);
        assert_eq!(infer_reference_kind("common average"), ReferenceKind::CommonAverage);
        assert_eq!(infer_reference_kind("CAR"), ReferenceKind::CommonAverage);
        assert_eq!(infer_reference_kind("bipolar double-banana"), ReferenceKind::Bipolar);
        assert_eq!(infer_reference_kind("Surface Laplacian (CSD)"), ReferenceKind::Csd);
        assert_eq!(infer_reference_kind("n/a"), ReferenceKind::Unknown);
        assert_eq!(infer_reference_kind("custom unknown"), ReferenceKind::Unknown);
    }

    #[test]
    fn events_json_sidecar_is_valid_bids_with_optional_provenance() {
        let p = companion_events_json_path(Path::new("/data/sub-01_task-rest_events.tsv"));
        assert_eq!(p, std::path::PathBuf::from("/data/sub-01_task-rest_events.json"));

        let without = format_events_json_sidecar(None);
        assert!(without.ends_with('\n'));
        let v0: Value = serde_json::from_str(&without).expect("valid json without provenance");
        for k in ["onset", "duration", "trial_type", "confidence", "source_model"] {
            assert!(v0.get(k).is_some(), "missing BIDS column descriptor {k}");
        }
        assert!(v0.get("PhasicProvenance").is_none());

        let prov = serde_json::json!({ "model_name": "BIOT", "windows": 42 });
        let with = format_events_json_sidecar(Some(&prov));
        let v1: Value = serde_json::from_str(&with).expect("valid json with provenance");
        assert_eq!(v1["PhasicProvenance"]["model_name"], "BIOT");
        assert_eq!(v1["PhasicProvenance"]["windows"], 42);
    }
}
