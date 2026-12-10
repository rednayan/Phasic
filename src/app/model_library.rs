//! Model Library workspace tab — discover, filter, inspect, install, import, and manage
//! local ONNX biosignal models in a scalable Master–Detail layout.
//!
//! Designed to work smoothly from 2 models to 100+:
//! - Top bar (`theme::pane_bar_wrapped`) with target recording selector, Refresh, Import
//!   folder…, and conversion-tools disk cleanup.
//! - Search & filter bar (text query, All / Ready / Available scope, Task, Modality,
//!   Licence, and live "Fits file" compatibility toggle).
//! - Left compact selectable list + right rich inspector with per-model actions, inline
//!   licence consent, live dry-compile compatibility against the open recording,
//!   requirements table, and provenance/licence details.
//! - Non-blocking bottom status strip when a download/conversion/import runs in the
//!   background (continues cleanly even if the user closes the Models tab).

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, TryRecvError};
use std::sync::{Arc, Mutex};

use eframe::egui;
use egui_phosphor::regular as icon;

use crate::infer::catalog::{self, InstallRecipe, TaskCategory};
use crate::infer::manifest::{ModelManifest, OutputKind};
use crate::signal::ChannelKind;
use crate::ui::theme::{self, RichTextExt, UiExt};
use super::document::DryChannels;
use super::model_install::{self as install, InstallError, InstallProgress, Step, JOB};
use super::model_visuals::{self, ModelVisualKind};
use super::DocId;

// ── Unified catalog model ─────────────────────────────────────────────────────────────────

#[derive(Clone)]
pub(crate) enum EntryStatus {
    InstalledRecipe { recipe: &'static InstallRecipe, manifest_path: PathBuf },
    AvailableRecipe { recipe: &'static InstallRecipe },
    InstalledDirect { recipe: Box<catalog::DirectRecipe>, manifest_path: PathBuf },
    AvailableDirect { recipe: Box<catalog::DirectRecipe> },
    Imported        { manifest_path: PathBuf },
    LocalZoo        { manifest_path: PathBuf },
}

impl EntryStatus {
    pub(crate) fn is_ready(&self) -> bool {
        !matches!(self, Self::AvailableRecipe { .. } | Self::AvailableDirect { .. })
    }

    pub(crate) fn manifest_path(&self) -> Option<&Path> {
        match self {
            Self::InstalledRecipe { manifest_path, .. }
            | Self::InstalledDirect { manifest_path, .. }
            | Self::Imported { manifest_path }
            | Self::LocalZoo { manifest_path } => Some(manifest_path.as_path()),
            Self::AvailableRecipe { .. } | Self::AvailableDirect { .. } => None,
        }
    }

    pub(crate) fn recipe(&self) -> Option<&'static InstallRecipe> {
        match self {
            Self::InstalledRecipe { recipe, .. } | Self::AvailableRecipe { recipe } => Some(*recipe),
            Self::InstalledDirect { .. }
            | Self::AvailableDirect { .. }
            | Self::Imported { .. }
            | Self::LocalZoo { .. } => None,
        }
    }

    pub(crate) fn direct_recipe(&self) -> Option<&catalog::DirectRecipe> {
        match self {
            Self::InstalledDirect { recipe, .. } | Self::AvailableDirect { recipe } => Some(recipe),
            Self::InstalledRecipe { .. }
            | Self::AvailableRecipe { .. }
            | Self::Imported { .. }
            | Self::LocalZoo { .. } => None,
        }
    }

    pub(crate) fn install_kind(&self) -> Option<catalog::InstallKind> {
        match self {
            Self::InstalledRecipe { recipe, .. } | Self::AvailableRecipe { recipe } => Some(recipe.install_kind),
            Self::InstalledDirect { .. } | Self::AvailableDirect { .. } => Some(catalog::InstallKind::DirectOnnx),
            Self::Imported { .. } | Self::LocalZoo { .. } => None,
        }
    }

    pub(crate) fn removable(&self) -> bool {
        matches!(self, Self::InstalledRecipe { .. } | Self::InstalledDirect { .. } | Self::Imported { .. })
    }

    pub(crate) fn badge_label(&self) -> &'static str {
        match self {
            Self::InstalledRecipe { .. } | Self::InstalledDirect { .. } => "Installed",
            Self::AvailableRecipe { .. } | Self::AvailableDirect { .. } => "Available",
            Self::Imported { .. }        => "Imported",
            Self::LocalZoo { .. }        => "Local zoo",
        }
    }
}

#[derive(Clone)]
pub(crate) struct LibraryEntry {
    pub id:               String,
    pub dir_name:         String,
    pub name:             String,
    pub summary:          String,
    pub category:         TaskCategory,
    pub modalities:       Vec<ChannelKind>,
    pub status:           EntryStatus,
    pub manifest:         Option<ModelManifest>,
    pub license_name:     String,
    pub license_url:      Option<String>,
    pub commercial_ok:    bool,
    pub attribution:      Option<String>,
    pub source_url:       Option<String>,
    pub source_label:     Option<String>,
    pub sfreq_hz:         Option<f32>,
    pub window_s:         Option<f64>,
    pub span_s:           Option<f64>,
    pub labels:           Vec<String>,
    pub channels_summary: String,
    pub stage_count:      Option<usize>,
    pub notes:             Option<String>,
    pub disk_bytes:        Option<u64>,
    pub parity_err:        Option<f64>,
    pub is_python_backend: bool,
    pub update_available:  bool,
}

/// Live compatibility verdict of one [`LibraryEntry`] against an open recording.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum CompatVerdict {
    Exact,
    Adapted(Vec<String>),
    Failed(String),
    LikelyFits,
    LikelyMissing(Vec<ChannelKind>),
}

impl CompatVerdict {
    pub(crate) fn is_compatible(&self) -> bool {
        matches!(self, Self::Exact | Self::Adapted(_) | Self::LikelyFits)
    }
}

/// Evaluate whether `entry` can run on `dry` without decoding any samples.
pub(crate) fn evaluate_compat(entry: &LibraryEntry, dry: &DryChannels) -> CompatVerdict {
    if let Some(m) = &entry.manifest {
        let metas = dry.dry_channel_metas();
        let refs: Vec<crate::infer::ChannelRef<'_>> = metas.iter().map(|c| crate::infer::ChannelRef {
            name:          &c.name,
            kind:          c.kind,
            unit:          &c.unit,
            unit_declared: c.unit_declared,
            pos:           c.pos,
            samples:       &[],
        }).collect();
        let rec = crate::infer::Recording::dry(&refs, dry.sfreq, dry.n_samples, dry.applied());
        match m.compile(&rec) {
            Ok(plan) if plan.adaptations.is_empty() => CompatVerdict::Exact,
            Ok(plan) => CompatVerdict::Adapted(
                plan.adaptations.iter().map(ToString::to_string).collect(),
            ),
            Err(e) => CompatVerdict::Failed(e.to_string()),
        }
    } else {
        // Pre-install estimate for an available recipe whose manifest is not on disk yet.
        let mut missing = Vec::new();
        let mut has_brain = false;
        let mut wants_brain = false;
        for &k in &entry.modalities {
            if matches!(k, ChannelKind::Eeg | ChannelKind::Eog) {
                wants_brain = true;
                if dry.kinds.contains(&k) { has_brain = true; }
            } else if !dry.kinds.contains(&k) && !missing.contains(&k) {
                missing.push(k);
            }
        }
        if wants_brain && !has_brain {
            missing.insert(0, ChannelKind::Eeg);
        }
        if missing.is_empty() {
            CompatVerdict::LikelyFits
        } else {
            CompatVerdict::LikelyMissing(missing)
        }
    }
}

// ── Filtering ─────────────────────────────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum ScopeFilter {
    #[default]
    All,
    Ready,
    Available,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum LicenceFilter {
    #[default]
    All,
    CommercialOk,
    NonCommercial,
}

impl LicenceFilter {
    fn label(self) -> &'static str {
        match self {
            Self::All           => "All licences",
            Self::CommercialOk  => "Commercial OK",
            Self::NonCommercial => "Non-commercial",
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct LibraryFilter {
    pub query:           String,
    pub scope:           ScopeFilter,
    pub category:        Option<TaskCategory>,
    pub modality:        Option<ChannelKind>,
    pub licence:         LicenceFilter,
    pub only_compatible: bool,
}

impl LibraryFilter {
    pub(crate) fn is_active(&self) -> bool {
        !self.query.trim().is_empty()
            || self.scope != ScopeFilter::All
            || self.category.is_some()
            || self.modality.is_some()
            || self.licence != LicenceFilter::All
            || self.only_compatible
    }

    pub(crate) fn clear(&mut self) {
        *self = Self::default();
    }

    pub(crate) fn matches(&self, entry: &LibraryEntry, compat: Option<&CompatVerdict>) -> bool {
        match self.scope {
            ScopeFilter::All       => {}
            ScopeFilter::Ready     => if !entry.status.is_ready() { return false; }
            ScopeFilter::Available => if entry.status.is_ready()  { return false; }
        }
        if let Some(cat) = self.category {
            if entry.category != cat { return false; }
        }
        if let Some(mod_k) = self.modality {
            if !entry.modalities.contains(&mod_k) { return false; }
        }
        match self.licence {
            LicenceFilter::All           => {}
            LicenceFilter::CommercialOk  => if !entry.commercial_ok { return false; }
            LicenceFilter::NonCommercial => if entry.commercial_ok  { return false; }
        }
        if self.only_compatible {
            if let Some(c) = compat {
                if !c.is_compatible() { return false; }
            }
        }
        self.query_score(entry).is_some()
    }

    /// Relevance score for `self.query` against `entry`, or `None` when a query token does not match.
    /// Multi-token (AND across words), punctuation-insensitive, domain-synonym aware, and typo-tolerant.
    pub(crate) fn query_score(&self, entry: &LibraryEntry) -> Option<i32> {
        let trimmed = self.query.trim();
        if trimmed.is_empty() {
            return Some(0);
        }
        let tokens: Vec<String> = trimmed
            .split_whitespace()
            .map(|t| t.to_ascii_lowercase())
            .filter(|t| !t.is_empty())
            .collect();
        if tokens.is_empty() {
            return Some(0);
        }

        let primary_raw = format!(
            "{} {} {}",
            entry.name.to_ascii_lowercase(),
            entry.id.to_ascii_lowercase(),
            entry.dir_name.to_ascii_lowercase(),
        );
        let primary_compact = normalize_compact(&primary_raw);
        let primary_words: Vec<&str> = primary_raw
            .split(|c: char| !c.is_ascii_alphanumeric())
            .filter(|w| !w.is_empty())
            .collect();

        let mut secondary_parts = vec![
            entry.category.label().to_ascii_lowercase(),
            entry.summary.to_ascii_lowercase(),
            entry.channels_summary.to_ascii_lowercase(),
        ];
        for l in &entry.labels {
            secondary_parts.push(l.to_ascii_lowercase());
        }
        for &m in &entry.modalities {
            secondary_parts.push(modality_search_terms(m).to_string());
        }
        let secondary_raw = secondary_parts.join(" ");
        let secondary_compact = normalize_compact(&secondary_raw);
        let secondary_words: Vec<&str> = secondary_raw
            .split(|c: char| !c.is_ascii_alphanumeric())
            .filter(|w| !w.is_empty())
            .collect();

        let mut tertiary_parts = vec![
            entry.license_name.to_ascii_lowercase(),
            entry.status.badge_label().to_ascii_lowercase(),
            if entry.is_python_backend { "python".into() } else { "onnx".into() },
            if entry.commercial_ok {
                "commercial permissive open free".into()
            } else {
                "non-commercial noncommercial academic nc research".into()
            },
            if entry.status.is_ready() { "ready installed local".into() } else { "available download online".into() },
            domain_synonyms(entry).to_string(),
        ];
        if let Some(n) = &entry.notes { tertiary_parts.push(n.to_ascii_lowercase()); }
        if let Some(a) = &entry.attribution { tertiary_parts.push(a.to_ascii_lowercase()); }
        if let Some(s) = &entry.source_label { tertiary_parts.push(s.to_ascii_lowercase()); }
        if let Some(hz) = entry.sfreq_hz {
            tertiary_parts.push(format!("{hz}hz {hz}"));
        }
        if let Some(win) = entry.window_s {
            tertiary_parts.push(format!("{win}s {win}"));
        }
        if entry.manifest.as_ref().is_some_and(|m| m.output.kind == OutputKind::Embedding) {
            tertiary_parts.push("embedding embeddings encoder foundation probe few-shot".into());
        }
        if entry.modalities.contains(&ChannelKind::Eeg)
            && entry.modalities.contains(&ChannelKind::Resp)
            && entry.modalities.contains(&ChannelKind::Ecg)
        {
            tertiary_parts.push("psg polysomnography".into());
        }
        let tertiary_raw = tertiary_parts.join(" ");
        let tertiary_compact = normalize_compact(&tertiary_raw);

        let mut total = 0i32;
        let bump = |best: &mut Option<i32>, score: i32| {
            *best = Some(best.map_or(score, |cur| cur.max(score)));
        };
        for tok in &tokens {
            let tok_c = normalize_compact(tok);
            let mut best: Option<i32> = None;

            if primary_words.iter().any(|&w| w == tok.as_str() || (!tok_c.is_empty() && w == tok_c.as_str())) {
                bump(&mut best, 100);
            } else if primary_words.iter().any(|&w| w.starts_with(tok.as_str()) || (!tok_c.is_empty() && w.starts_with(tok_c.as_str()))) {
                bump(&mut best, 80);
            } else if primary_raw.contains(tok.as_str()) || (!tok_c.is_empty() && primary_compact.contains(tok_c.as_str())) {
                bump(&mut best, 60);
            }

            if secondary_words.iter().any(|&w| w.starts_with(tok.as_str()) || (!tok_c.is_empty() && w.starts_with(tok_c.as_str()))) {
                bump(&mut best, 45);
            } else if secondary_raw.contains(tok.as_str()) || (!tok_c.is_empty() && secondary_compact.contains(tok_c.as_str())) {
                bump(&mut best, 35);
            }

            if tertiary_raw.contains(tok.as_str()) || (!tok_c.is_empty() && tertiary_compact.contains(tok_c.as_str())) {
                bump(&mut best, 22);
            }

            if best.is_none() && tok_c.len() >= 3 {
                let max_d = if tok_c.len() >= 7 { 2 } else if tok_c.len() >= 4 { 1 } else { 0 };
                if max_d > 0 {
                    let tb = tok_c.as_bytes();
                    if primary_words.iter().any(|w| w.len().abs_diff(tb.len()) <= max_d && damerau_levenshtein(tb, w.as_bytes()) <= max_d) {
                        bump(&mut best, 20);
                    } else if secondary_words.iter().any(|w| w.len().abs_diff(tb.len()) <= max_d && damerau_levenshtein(tb, w.as_bytes()) <= max_d) {
                        bump(&mut best, 12);
                    }
                }
                if best.is_none() && is_subsequence(tok_c.as_bytes(), primary_compact.as_bytes()) {
                    bump(&mut best, 14);
                }
            }

            total += best?;
        }
        Some(total)
    }
}

fn normalize_compact(s: &str) -> String {
    s.chars()
        .filter(char::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

fn is_subsequence(needle: &[u8], haystack: &[u8]) -> bool {
    let mut ni = 0usize;
    for &b in haystack {
        if ni < needle.len() && b == needle[ni] {
            ni += 1;
        }
    }
    ni == needle.len()
}

/// Optimal string alignment (Damerau–Levenshtein) distance for ASCII lowercase words.
fn damerau_levenshtein(a: &[u8], b: &[u8]) -> usize {
    let (m, n) = (a.len(), b.len());
    if m == 0 { return n; }
    if n == 0 { return m; }
    let mut prev2 = vec![0usize; n + 1];
    let mut prev1: Vec<usize> = (0..=n).collect();
    let mut curr = vec![0usize; n + 1];
    for i in 1..=m {
        curr[0] = i;
        for j in 1..=n {
            let cost = usize::from(a[i - 1] != b[j - 1]);
            let mut v = (prev1[j] + 1).min(curr[j - 1] + 1).min(prev1[j - 1] + cost);
            if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                v = v.min(prev2[j - 2] + 1);
            }
            curr[j] = v;
        }
        std::mem::swap(&mut prev2, &mut prev1);
        std::mem::swap(&mut prev1, &mut curr);
    }
    prev1[n]
}

fn domain_synonyms(entry: &LibraryEntry) -> &'static str {
    match entry.category {
        TaskCategory::Seizure    => "epilepsy ictal spike seizure detection",
        TaskCategory::Sleep      => "sleep staging hypnogram psg polysomnography rem nrem wake",
        TaskCategory::Foundation => "foundation embedding embeddings encoder pretrained probe few-shot representation backbone",
        TaskCategory::Bci        => "bci motor imagery mi decoding",
        TaskCategory::Erp        => "erp p300 evoked triggered event",
        TaskCategory::Artifacts  => "artifact noise blink muscle ic",
        TaskCategory::Pathology  => "abnormal pathology clinical",
        TaskCategory::Other      => "",
    }
}

fn modality_search_terms(k: ChannelKind) -> &'static str {
    match k {
        ChannelKind::Eeg   => "eeg scalp electroencephalogram brain",
        ChannelKind::Eog   => "eog eye ocular",
        ChannelKind::Ecg   => "ecg ekg heart cardiac",
        ChannelKind::Emg   => "emg muscle electromyogram",
        ChannelKind::Resp  => "resp respiration breathing airflow",
        ChannelKind::Spo2  => "spo2 oxygen oximetry",
        ChannelKind::Snore => "snore",
        ChannelKind::Temp  => "temp temperature",
        ChannelKind::Ppg   => "ppg photoplethysmography pulse",
        ChannelKind::Eda   => "eda gsr skin conductance",
        ChannelKind::Accel => "accel accelerometer imu motion",
        ChannelKind::Gyro  => "gyro gyroscope imu",
        ChannelKind::Mag   => "mag magnetometer",
        ChannelKind::Audio => "audio sound mic",
        _                  => "other",
    }
}

// ── Catalog builder ───────────────────────────────────────────────────────────────────────

fn dir_shallow_bytes(dir: &Path) -> Option<u64> {
    let entries = std::fs::read_dir(dir).ok()?;
    let mut sum = 0u64;
    for e in entries.filter_map(Result::ok) {
        if let Ok(m) = e.metadata() {
            if m.is_file() { sum = sum.saturating_add(m.len()); }
        }
    }
    (sum > 0).then_some(sum)
}

fn manifest_modalities(m: &ModelManifest) -> Vec<ChannelKind> {
    let mut out = Vec::new();
    for g in &m.groups {
        for &k in g.kinds() {
            if !out.contains(&k) { out.push(k); }
        }
    }
    if out.is_empty() && !m.groups.is_empty() {
        out.push(ChannelKind::Eeg);
    }
    out
}

fn manifest_channels_summary(m: &ModelManifest) -> String {
    m.groups.iter().map(|g| match g.count {
        Some(n) => format!("{} ({n} ch)", g.name),
        None    => format!("{} (dyn)", g.name),
    }).collect::<Vec<_>>().join(" · ")
}

fn entry_from_recipe(r: &'static InstallRecipe) -> LibraryEntry {
    let installed_path = install::installed_manifest_path(r.id);
    let parsed = installed_path.as_ref().and_then(|p| {
        std::fs::read_to_string(p).ok()
            .and_then(|s| serde_json::from_str::<ModelManifest>(&s).ok())
    });
    let disk_bytes = installed_path.as_ref()
        .and_then(|p| p.parent())
        .and_then(dir_shallow_bytes)
        .or_else(|| Some(u64::from(r.specs.output_mb) * 1_000_000));
    let parity_err  = parsed.as_ref().and_then(ModelManifest::max_abs_error);
    let stage_count = parsed.as_ref().map(|m| m.stages().len());
    let short_commit = r.upstream.commit.get(..7).unwrap_or(r.upstream.commit);

    let status = match installed_path {
        Some(manifest_path) => EntryStatus::InstalledRecipe { recipe: r, manifest_path },
        None                => EntryStatus::AvailableRecipe { recipe: r },
    };

    LibraryEntry {
        id:               r.id.to_string(),
        dir_name:         r.id.to_string(),
        name:             r.display_name.to_string(),
        summary:          r.task.to_string(),
        category:         r.category,
        modalities:       r.specs.modalities.to_vec(),
        status,
        manifest:         parsed,
        license_name:     r.licence.name.to_string(),
        license_url:      Some(r.licence.url.to_string()),
        commercial_ok:    r.licence.commercial_ok,
        attribution:      Some(r.attribution.to_string()),
        source_url:       Some(r.upstream.page_url()),
        source_label:     Some(format!("{} @ {short_commit}", r.upstream.repo)),
        sfreq_hz:         Some(r.specs.sfreq_hz),
        window_s:         Some(r.specs.window_s),
        span_s:           r.specs.span_s,
        labels:           r.specs.classes.iter().map(|s| (*s).to_string()).collect(),
        channels_summary: r.specs.channels_summary.to_string(),
        stage_count,
        notes:            (!r.notes.is_empty()).then(|| r.notes.to_string()),
        disk_bytes,
        parity_err,
        is_python_backend: false,
        update_available: false,
    }
}

fn entry_from_direct(r: &catalog::DirectRecipe) -> LibraryEntry {
    let installed_path = install::installed_manifest_path(&r.id);
    let update_available = installed_path
        .as_ref()
        .is_some_and(|p| install::direct_update_available(r, p));
    let parsed = installed_path.as_ref().and_then(|p| {
        std::fs::read_to_string(p).ok()
            .and_then(|s| serde_json::from_str::<ModelManifest>(&s).ok())
    });
    let disk_bytes = installed_path.as_ref()
        .and_then(|p| p.parent())
        .and_then(dir_shallow_bytes)
        .or_else(|| Some(r.total_bytes()));
    let parity_err  = parsed.as_ref().and_then(ModelManifest::max_abs_error).or(r.parity_err);
    let stage_count = parsed.as_ref().map(|m| m.stages().len());
    let status = match installed_path {
        Some(manifest_path) => EntryStatus::InstalledDirect { recipe: Box::new(r.clone()), manifest_path },
        None                => EntryStatus::AvailableDirect { recipe: Box::new(r.clone()) },
    };
    let source_url = (!r.source_url.is_empty()).then(|| r.source_url.clone());
    let source_label = (!r.source_label.is_empty())
        .then(|| r.source_label.clone())
        .or_else(|| source_url.as_ref().map(|u| {
            u.trim_start_matches("https://").trim_start_matches("http://").to_string()
        }));
    LibraryEntry {
        id:               r.id.clone(),
        dir_name:         r.id.clone(),
        name:             r.display_name.clone(),
        summary:          r.task.clone(),
        category:         r.category,
        modalities:       r.specs.modalities.clone(),
        status,
        manifest:         parsed,
        license_name:     r.licence.name.clone(),
        license_url:      (!r.licence.url.is_empty()).then(|| r.licence.url.clone()),
        commercial_ok:    r.licence.commercial_ok,
        attribution:      (!r.attribution.is_empty()).then(|| r.attribution.clone()),
        source_url,
        source_label,
        sfreq_hz:         Some(r.specs.sfreq_hz),
        window_s:         Some(r.specs.window_s),
        span_s:           r.specs.span_s,
        labels:           r.specs.classes.clone(),
        channels_summary: r.specs.channels_summary.clone(),
        stage_count,
        notes:            (!r.notes.is_empty()).then(|| r.notes.clone()),
        disk_bytes,
        parity_err,
        is_python_backend: false,
        update_available,
    }
}

fn entry_from_disk(manifest_path: PathBuf, dir_name: String, imported: bool) -> LibraryEntry {
    let parsed = std::fs::read_to_string(&manifest_path).ok()
        .and_then(|s| serde_json::from_str::<ModelManifest>(&s).ok());
    let disk_bytes = manifest_path.parent().and_then(dir_shallow_bytes);
    let id = if imported { format!("user:{dir_name}") } else { format!("zoo:{dir_name}") };
    let status = if imported {
        EntryStatus::Imported { manifest_path }
    } else {
        EntryStatus::LocalZoo { manifest_path }
    };

    match parsed {
        Some(m) => {
            let name = if m.name.trim().is_empty() { dir_name.clone() } else { m.name.clone() };
            let is_emb = m.output.kind == OutputKind::Embedding;
            let category = TaskCategory::infer(&name, "", &m.output.labels, is_emb);
            let modalities = manifest_modalities(&m);
            let channels_summary = manifest_channels_summary(&m);
            let commercial_ok = !m.licence_is_restrictive();
            let license_name = m.license.clone().unwrap_or_else(|| "Unspecified".into());
            let source_url = m.source.clone().filter(|s| s.starts_with("https://") || s.starts_with("http://"));
            let source_label = m.source.clone();
            let parity_err = m.max_abs_error();
            let stage_count = Some(m.stages().len());
            let summary = if m.output.labels.is_empty() {
                format!("{:?} model", m.output.kind)
            } else {
                format!("{} classes: {}", m.output.labels.len(), m.output.labels.join(", "))
            };
            let sfreq_hz = Some(m.input.sfreq_hz);
            let window_s = Some(m.input.window_s);
            let span_s   = m.output.span_s;
            let labels   = m.output.labels.clone();
            let is_python_backend = m.is_python();
            LibraryEntry {
                id, dir_name, name, summary, category, modalities, status,
                manifest: Some(m), license_name, license_url: None, commercial_ok,
                attribution: None, source_url, source_label, sfreq_hz, window_s, span_s,
                labels, channels_summary, stage_count, notes: None, disk_bytes, parity_err,
                is_python_backend,
                update_available: false,
            }
        }
        None => LibraryEntry {
            id,
            dir_name:         dir_name.clone(),
            name:             dir_name,
            summary:          "Could not parse manifest.json".into(),
            category:         TaskCategory::Other,
            modalities:       Vec::new(),
            status,
            manifest:         None,
            license_name:     "Unknown".into(),
            license_url:      None,
            commercial_ok:    true,
            attribution:      None,
            source_url:       None,
            source_label:     None,
            sfreq_hz:         None,
            window_s:         None,
            span_s:           None,
            labels:           Vec::new(),
            channels_summary: "—".into(),
            stage_count:      None,
            notes:            None,
            disk_bytes,
            parity_err:       None,
            is_python_backend: false,
            update_available: false,
        },
    }
}

fn build_catalog_entries(cached: &install::CachedCatalog) -> Vec<LibraryEntry> {
    let mut entries = Vec::new();
    let mut installed_dirs: HashSet<String> = HashSet::new();
    let mut known_ids: HashSet<String> = HashSet::new();

    for r in catalog::builtin() {
        let e = entry_from_recipe(r);
        if e.status.is_ready() {
            installed_dirs.insert(e.dir_name.clone());
        }
        known_ids.insert(r.id.to_ascii_lowercase());
        entries.push(e);
    }

    for r in &cached.models {
        if !known_ids.insert(r.id.to_ascii_lowercase()) {
            continue;
        }
        let e = entry_from_direct(r);
        if e.status.is_ready() {
            installed_dirs.insert(e.dir_name.clone());
        }
        entries.push(e);
    }

    for manifest in crate::paths::installed_manifests() {
        let Some(dir) = manifest.parent().and_then(|p| p.file_name()).and_then(|s| s.to_str()).map(str::to_string) else {
            continue;
        };
        if catalog::find(&dir).is_some()
            || known_ids.contains(&dir.to_ascii_lowercase())
            || !installed_dirs.insert(dir.clone())
        {
            continue;
        }
        entries.push(entry_from_disk(manifest, dir, true));
    }

    for manifest in crate::paths::zoo_manifests() {
        let Some(dir) = manifest.parent().and_then(|p| p.file_name()).and_then(|s| s.to_str()).map(str::to_string) else {
            continue;
        };
        if installed_dirs.contains(&dir) {
            continue;
        }
        entries.push(entry_from_disk(manifest, dir, false));
    }

    // Ready models first, then available recipes; alphabetical inside each bucket.
    entries.sort_by(|a, b| {
        b.status.is_ready().cmp(&a.status.is_ready())
            .then_with(|| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()))
    });
    entries
}

// ── Shared runtime state & background jobs ────────────────────────────────────────────────

enum InstallTarget {
    Builtin(&'static InstallRecipe),
    Direct(Box<catalog::DirectRecipe>),
}

impl InstallTarget {
    fn id(&self) -> &str {
        match self {
            Self::Builtin(r) => r.id,
            Self::Direct(r)  => &r.id,
        }
    }

    fn attribution(&self) -> &str {
        match self {
            Self::Builtin(r) => r.attribution,
            Self::Direct(r)  => &r.attribution,
        }
    }

    fn licence_name(&self) -> &str {
        match self {
            Self::Builtin(r) => r.licence.name,
            Self::Direct(r)  => &r.licence.name,
        }
    }

    fn licence_url(&self) -> &str {
        match self {
            Self::Builtin(r) => r.licence.url,
            Self::Direct(r)  => &r.licence.url,
        }
    }

    fn commercial_ok(&self) -> bool {
        match self {
            Self::Builtin(r) => r.licence.commercial_ok,
            Self::Direct(r)  => r.licence.commercial_ok,
        }
    }

    fn download_bytes(&self) -> Option<u64> {
        match self {
            Self::Builtin(_) => None,
            Self::Direct(r)  => Some(r.total_bytes()),
        }
    }
}

const CATALOG_AUTO_REFRESH_SECS: u64 = 15 * 60;

struct BgResult {
    ok:              bool,
    message:         String,
    imported:        Option<PathBuf>,
    refresh_size:    bool,
    refresh_catalog: bool,
    new_catalog:     Option<install::CachedCatalog>,
    silent:          bool,
}

#[derive(Default)]
struct SharedState {
    initialized:       bool,
    auto_checked:      bool,
    entries:           Vec<LibraryEntry>,
    catalog_gen:       u64,
    cached_catalog:    install::CachedCatalog,
    custom_urls:       Vec<String>,
    results:           Vec<(String, Result<PathBuf, InstallError>)>,
    confirm_overwrite: Option<(PathBuf, String)>,
    tools_bytes:       Option<u64>,
    bg_size:           Option<Receiver<u64>>,
    bg_action:         Option<(String, Receiver<BgResult>)>,
    note:              Option<(bool, String)>,
}

static STATE: Mutex<SharedState> = Mutex::new(SharedState {
    initialized: false,
    auto_checked: false,
    entries: Vec::new(),
    catalog_gen: 0,
    cached_catalog: install::CachedCatalog {
        fetched_unix_s: 0,
        sources: Vec::new(),
        models: Vec::new(),
    },
    custom_urls: Vec::new(),
    results: Vec::new(),
    confirm_overwrite: None,
    tools_bytes: None,
    bg_size: None,
    bg_action: None,
    note: None,
});

fn spawn_fetch_catalog(urls: Vec<String>, ctx: &egui::Context, silent: bool) -> Receiver<BgResult> {
    let (tx, rx) = std::sync::mpsc::channel();
    let ctx = ctx.clone();
    std::thread::spawn(move || {
        let (fetched, warnings) = install::fetch_and_merge_catalogs(&urls, true);
        let res = if !fetched.sources.is_empty() {
            let save_warn = install::save_cached_catalog(&fetched).err().map(|e| format!(" (cache save failed: {e})"));
            let n = fetched.models.len();
            let mut msg = format!("Catalog updated: {n} downloadable model{}.", if n == 1 { "" } else { "s" });
            if !warnings.is_empty() {
                msg.push_str(&format!(" {} source{} unreachable.", warnings.len(), if warnings.len() == 1 { "" } else { "s" }));
            }
            if let Some(w) = save_warn { msg.push_str(&w); }
            BgResult {
                ok: true,
                message: msg,
                imported: None,
                refresh_size: false,
                refresh_catalog: true,
                new_catalog: Some(fetched),
                silent,
            }
        } else {
            let detail = warnings.first().cloned().unwrap_or_else(|| "no catalog URLs configured".into());
            BgResult {
                ok: false,
                message: format!("Could not reach catalog ({detail}). Keeping cached list."),
                imported: None,
                refresh_size: false,
                refresh_catalog: false,
                new_catalog: None,
                silent,
            }
        };
        let _ = tx.send(res);
        ctx.request_repaint();
    });
    rx
}

fn spawn_test_catalog_url(url: String, ctx: &egui::Context) -> Receiver<BgResult> {
    let (tx, rx) = std::sync::mpsc::channel();
    let ctx = ctx.clone();
    std::thread::spawn(move || {
        let res = match install::fetch_catalog_index(&url, true) {
            Ok(idx) => BgResult {
                ok: true,
                message: format!("Catalog OK ({url}): {} model(s).", idx.models.len()),
                imported: None,
                refresh_size: false,
                refresh_catalog: false,
                new_catalog: None,
                silent: false,
            },
            Err(e) => BgResult {
                ok: false,
                message: format!("Catalog check failed ({url}): {e}"),
                imported: None,
                refresh_size: false,
                refresh_catalog: false,
                new_catalog: None,
                silent: false,
            },
        };
        let _ = tx.send(res);
        ctx.request_repaint();
    });
    rx
}

fn spawn_verify_direct(
    recipe:        catalog::DirectRecipe,
    manifest_path: PathBuf,
    ctx:           &egui::Context,
) -> Receiver<BgResult> {
    let (tx, rx) = std::sync::mpsc::channel();
    let ctx = ctx.clone();
    std::thread::spawn(move || {
        let res = match install::verify_installed_direct(&recipe, &manifest_path) {
            Ok(n) => BgResult {
                ok: true,
                message: format!("{}: integrity OK ({n} files verified).", recipe.display_name),
                imported: None,
                refresh_size: false,
                refresh_catalog: false,
                new_catalog: None,
                silent: false,
            },
            Err(e) => BgResult {
                ok: false,
                message: format!("{}: integrity check failed — {e}", recipe.display_name),
                imported: None,
                refresh_size: false,
                refresh_catalog: false,
                new_catalog: None,
                silent: false,
            },
        };
        let _ = tx.send(res);
        ctx.request_repaint();
    });
    rx
}

fn format_age_since(unix_s: u64) -> String {
    if unix_s == 0 {
        return "Never".into();
    }
    let now = install::now_unix();
    let dt = now.saturating_sub(unix_s);
    if dt < 60 {
        "just now".into()
    } else if dt < 3600 {
        format!("{}m ago", dt / 60)
    } else if dt < 86_400 {
        format!("{}h ago", dt / 3600)
    } else {
        format!("{}d ago", dt / 86_400)
    }
}

fn spawn_tools_size(ctx: &egui::Context) -> Receiver<u64> {
    let (tx, rx) = std::sync::mpsc::channel();
    let ctx = ctx.clone();
    std::thread::spawn(move || {
        let _ = tx.send(install::tools_size());
        ctx.request_repaint();
    });
    rx
}

fn spawn_import(dir: PathBuf, allow_overwrite: bool, ctx: &egui::Context) -> Receiver<BgResult> {
    let (tx, rx) = std::sync::mpsc::channel();
    let ctx = ctx.clone();
    std::thread::spawn(move || {
        let res = match install::import_folder(&dir, allow_overwrite) {
            Ok(m) => BgResult {
                ok: true,
                message: format!("Imported {}.", dir.display()),
                imported: Some(m),
                refresh_size: false,
                refresh_catalog: true,
                new_catalog: None,
                silent: false,
            },
            Err(e) => BgResult {
                ok: false,
                message: e,
                imported: None,
                refresh_size: false,
                refresh_catalog: false,
                new_catalog: None,
                silent: false,
            },
        };
        let _ = tx.send(res);
        ctx.request_repaint();
    });
    rx
}

fn spawn_free_tools(ctx: &egui::Context) -> Receiver<BgResult> {
    let (tx, rx) = std::sync::mpsc::channel();
    let ctx = ctx.clone();
    std::thread::spawn(move || {
        let res = match install::free_tools() {
            Ok(()) => BgResult {
                ok: true,
                message: "Conversion tools removed.".into(),
                imported: None,
                refresh_size: true,
                refresh_catalog: false,
                new_catalog: None,
                silent: false,
            },
            Err(e) => BgResult {
                ok: false,
                message: format!("Could not remove the tools: {e}"),
                imported: None,
                refresh_size: true,
                refresh_catalog: false,
                new_catalog: None,
                silent: false,
            },
        };
        let _ = tx.send(res);
        ctx.request_repaint();
    });
    rx
}

fn reload_entries(s: &mut SharedState) {
    s.entries = build_catalog_entries(&s.cached_catalog);
    s.catalog_gen = s.catalog_gen.wrapping_add(1);
}

fn ensure_initialized(s: &mut SharedState, ctx: &egui::Context) -> bool {
    if s.initialized {
        return false;
    }
    s.cached_catalog = install::load_cached_catalog();
    s.custom_urls = install::load_custom_catalog_urls();
    s.initialized = true;
    reload_entries(s);
    s.bg_size = Some(spawn_tools_size(ctx));
    true
}

fn maybe_auto_fetch_catalog(s: &mut SharedState, ctx: &egui::Context) {
    if s.auto_checked || s.bg_action.is_some() {
        return;
    }
    s.auto_checked = true;
    let stale = s.cached_catalog.models.is_empty()
        || install::now_unix().saturating_sub(s.cached_catalog.fetched_unix_s) >= CATALOG_AUTO_REFRESH_SECS;
    if stale {
        let urls = install::effective_catalog_urls(&s.custom_urls);
        s.bg_action = Some(("Checking online catalog…".into(), spawn_fetch_catalog(urls, ctx, true)));
    }
}

/// Refresh the cached catalog entries and conversion-tools disk measurement.
pub(crate) fn refresh(ctx: &egui::Context) {
    if let Ok(mut s) = STATE.lock() {
        if !ensure_initialized(&mut s, ctx) {
            reload_entries(&mut s);
            s.bg_size = Some(spawn_tools_size(ctx));
        }
    }
    super::infer_view::invalidate_model_list();
}

/// Poll in-flight install / import / tools-size background tasks.  Called every frame from
/// `App::show_windows` so installs complete cleanly even when the Models tab is closed.
pub(crate) fn poll_background(ctx: &egui::Context) {
    let completed = {
        let Ok(mut job) = JOB.lock() else { return };
        let Some(j) = job.as_ref() else {
            drop(job);
            if let Ok(mut s) = STATE.lock() {
                poll_bg(&mut s, ctx);
            }
            return;
        };
        match j.rx.try_recv() {
            Ok(result) => {
                let id = j.id.clone();
                *job = None;
                Some((id, result))
            }
            Err(TryRecvError::Disconnected) => {
                let id = j.id.clone();
                let step = j.progress.step();
                *job = None;
                Some((id, Err(InstallError::Failed {
                    step,
                    message: "installer thread terminated unexpectedly".into(),
                })))
            }
            Err(TryRecvError::Empty) => None,
        }
    };
    if let Some((id, result)) = completed {
        if let Ok(path) = &result { super::infer_view::push_recent(path); }
        super::infer_view::invalidate_model_list();
        if let Ok(mut s) = STATE.lock() {
            s.results.retain(|(r, _)| *r != id);
            s.results.push((id, result));
            reload_entries(&mut s);
            s.bg_size = Some(spawn_tools_size(ctx));
            poll_bg(&mut s, ctx);
        }
    } else if let Ok(mut s) = STATE.lock() {
        poll_bg(&mut s, ctx);
    }
}

/// Progress percentage `0..=100` when a model install is in flight (for the tab title).
pub(crate) fn active_install_pct() -> Option<u8> {
    let guard = JOB.lock().ok()?;
    let j = guard.as_ref()?;
    Some((j.progress.fraction().clamp(0.0, 1.0) * 100.0).round() as u8)
}

fn poll_bg(s: &mut SharedState, ctx: &egui::Context) {
    if let Some(rx) = &s.bg_size {
        match rx.try_recv() {
            Ok(bytes) => {
                s.tools_bytes = Some(bytes);
                s.bg_size = None;
            }
            Err(TryRecvError::Disconnected) => { s.bg_size = None; }
            Err(TryRecvError::Empty) => {}
        }
    }
    if let Some((_, rx)) = &s.bg_action {
        match rx.try_recv() {
            Ok(res) => {
                s.bg_action = None;
                if let Some(p) = res.imported { super::infer_view::push_recent(&p); }
                if let Some(cat) = res.new_catalog { s.cached_catalog = cat; }
                if res.refresh_catalog {
                    super::infer_view::invalidate_model_list();
                    reload_entries(s);
                }
                if res.refresh_size { s.bg_size = Some(spawn_tools_size(ctx)); }
                if res.silent {
                    if !res.ok && s.cached_catalog.models.is_empty() {
                        s.note = Some((true, "Offline — showing local models. Click Check updates when back online.".into()));
                    }
                } else {
                    s.note = Some((res.ok, res.message));
                }
            }
            Err(TryRecvError::Disconnected) => {
                s.bg_action = None;
                s.note = Some((false, "Background action stopped unexpectedly.".into()));
            }
            Err(TryRecvError::Empty) => {}
        }
    }
}

/// Kick off an install of `target` for this user.  At most one runs at a time.
fn start_install(target: InstallTarget, consented_at: Option<u64>, ctx: &egui::Context) -> Result<(), InstallError> {
    let Ok(mut job) = JOB.lock() else { return Ok(()) };
    if job.is_none() {
        let spawned = match target {
            InstallTarget::Builtin(r) => {
                install::spawn(r, install::Env::for_user(r, consented_at)?, ctx.clone())
            }
            InstallTarget::Direct(r) => {
                install::spawn_direct(*r, install::DirectEnv::for_user(consented_at)?, ctx.clone())
            }
        };
        *job = Some(spawned);
    }
    Ok(())
}

// ── Per-pane view state ───────────────────────────────────────────────────────────────────

/// State owned by one `Pane::ModelLibrary` tab.
pub(crate) struct ModelLibraryView {
    /// Target document for compatibility preview and "Use now" (`None` when no file is open).
    pub doc:           Option<DocId>,
    selected_id:       Option<String>,
    filter:            LibraryFilter,
    consent:           Option<(String, bool)>,
    confirm_remove:    Option<String>,
    catalog_urls_open: bool,
    new_catalog_url:   String,
    compat_key:        Option<(DocId, u64, u64)>,
    compat_cache:      HashMap<String, CompatVerdict>,
    /// One-shot request to open the Batch Cohort Inference dialog (optionally pre-selecting a model).
    pub open_batch_request: Option<Option<PathBuf>>,
}

impl ModelLibraryView {
    pub(crate) fn new(doc: Option<DocId>) -> Self {
        Self {
            doc,
            selected_id:       None,
            filter:            LibraryFilter::default(),
            consent:           None,
            confirm_remove:    None,
            catalog_urls_open: false,
            new_catalog_url:   String::new(),
            compat_key:        None,
            compat_cache:      HashMap::new(),
            open_batch_request: None,
        }
    }

    fn ensure_compat_cache(
        &mut self,
        doc:         Option<&super::Document>,
        entries:     &[LibraryEntry],
        catalog_gen: u64,
    ) {
        let Some(doc) = doc else {
            self.compat_key = None;
            self.compat_cache.clear();
            return;
        };
        let Some(dry) = doc.dry_channels() else {
            self.compat_key = None;
            self.compat_cache.clear();
            return;
        };
        let key = (doc.id, dry.sig(), catalog_gen);
        if self.compat_key == Some(key) {
            return;
        }
        self.compat_cache.clear();
        for e in entries {
            self.compat_cache.insert(e.id.clone(), evaluate_compat(e, &dry));
        }
        self.compat_key = Some(key);
    }
}

// ── Pane rendering ────────────────────────────────────────────────────────────────────────

/// Draw the full-pane Model Library tab.  Returns `true` if the user interacted with it.
pub(crate) fn render(
    ui:           &mut egui::Ui,
    view:         &mut ModelLibraryView,
    documents:    &[super::Document],
    use_manifest: &mut Option<(Option<DocId>, PathBuf)>,
) -> bool {
    let ctx = ui.ctx().clone();
    let resp = ui.interact(ui.max_rect(), ui.id().with("model_library_pane"), egui::Sense::click());

    // Snapshot `JOB` *before* locking `STATE` so lock order stays strictly `JOB` → `STATE`.
    let running: Option<(String, String, catalog::InstallKind, Arc<InstallProgress>)> = JOB
        .lock()
        .ok()
        .and_then(|j| j.as_ref().map(|j| (j.id.clone(), j.display_name.clone(), j.install_kind, j.progress.clone())));

    let target_doc = view.doc.and_then(|id| documents.iter().find(|d| d.id == id));
    let has_doc = target_doc.is_some();

    let mut to_start: Option<(InstallTarget, Option<u64>)> = None;

    {
        let Ok(mut s) = STATE.lock() else { return resp.clicked() };
        ensure_initialized(&mut s, &ctx);
        maybe_auto_fetch_catalog(&mut s, &ctx);

        if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
            if view.confirm_remove.is_some() {
                view.confirm_remove = None;
            } else if view.consent.is_some() {
                view.consent = None;
            } else if s.confirm_overwrite.is_some() {
                s.confirm_overwrite = None;
            } else if view.catalog_urls_open {
                view.catalog_urls_open = false;
            } else if view.selected_id.is_some() {
                view.selected_id = None;
            }
        }

        view.ensure_compat_cache(target_doc, &s.entries, s.catalog_gen);

        let job_busy = running.is_some();
        let any_busy = job_busy || s.bg_action.is_some();

        // ── 1. Top pane bar ───────────────────────────────────────────────────
        theme::pane_bar_wrapped(ui, |ui| {
            ui.spacing_mut().button_padding = egui::vec2(10.0, 4.0);
            ui.spacing_mut().interact_size.y = theme::CONTROL_H;
            ui.spacing_mut().item_spacing = egui::vec2(theme::space::MD, theme::space::GAP);

            ui.label(egui::RichText::new(icon::STACK)
                .size(theme::text::BODY).color(theme::accent()));
            ui.label(egui::RichText::new("Model Library")
                .size(theme::text::BODY).strong().color(theme::text_primary()));
            theme::bar_divider(ui);

            if documents.is_empty() {
                ui.label(egui::RichText::new("No recording open")
                    .size(theme::text::SMALL).color(theme::text_faint()));
            } else if documents.len() == 1 {
                let name = documents[0].file_name.as_deref().unwrap_or("(unsaved)");
                ui.label(egui::RichText::new(format!("{}  {name}", icon::WAVEFORM))
                    .size(theme::text::SMALL).color(theme::text_muted()));
            } else {
                let sel_name = target_doc
                    .and_then(|d| d.file_name.as_deref())
                    .unwrap_or("Choose recording…");
                egui::ComboBox::from_id_salt(ui.id().with("ml_doc_pick"))
                    .selected_text(egui::RichText::new(sel_name).size(theme::text::SMALL))
                    .width(180.0)
                    .show_ui(ui, |ui| {
                        for d in documents {
                            let lbl = d.file_name.as_deref().unwrap_or("(unsaved)");
                            if ui.selectable_label(view.doc == Some(d.id), lbl).clicked() {
                                view.doc = Some(d.id);
                            }
                        }
                    });
            }

            let show_actions = |ui: &mut egui::Ui, s: &mut SharedState, view: &mut ModelLibraryView| {
                ui.spacing_mut().item_spacing = egui::vec2(theme::space::MD, theme::space::GAP);
                ui.spacing_mut().button_padding = egui::vec2(10.0, 4.0);
                ui.spacing_mut().interact_size.y = theme::CONTROL_H;

                if ui.add_enabled(
                        !any_busy,
                        egui::Button::new(format!("{}  Check updates", icon::ARROW_CLOCKWISE))
                            .min_size(egui::vec2(0.0, theme::CONTROL_H)),
                    )
                    .on_hover_text("Refresh local models and check online catalog for updates")
                    .clicked()
                {
                    reload_entries(s);
                    s.bg_size = Some(spawn_tools_size(&ctx));
                    super::infer_view::invalidate_model_list();
                    let urls = install::effective_catalog_urls(&s.custom_urls);
                    s.bg_action = Some(("Checking online catalog…".into(), spawn_fetch_catalog(urls, &ctx, false)));
                }
                ui.menu_button(format!("{}  Catalog  {}", icon::CLOUD_ARROW_DOWN, icon::CARET_DOWN), |ui| {
                    ui.spacing_mut().item_spacing.y = theme::space::SM;
                    if ui.add_enabled(!any_busy, egui::Button::new("Check for online updates"))
                        .on_hover_text("Fetch catalog.json from configured HTTPS sources")
                        .clicked()
                    {
                        let urls = install::effective_catalog_urls(&s.custom_urls);
                        s.bg_action = Some(("Checking online catalog…".into(), spawn_fetch_catalog(urls, &ctx, false)));
                        ui.close_menu();
                    }
                    if ui.add_enabled(!any_busy, egui::Button::new("Load local catalog.json…"))
                        .on_hover_text("Load a local catalog.json index for air-gapped or private registries")
                        .clicked()
                    {
                        if let Some(path) = rfd::FileDialog::new()
                            .set_title("Choose a catalog.json file")
                            .add_filter("Catalog JSON", &["json"])
                            .pick_file()
                        {
                            match std::fs::read_to_string(&path)
                                .map_err(|e| e.to_string())
                                .and_then(|text| catalog::CatalogIndex::from_json_str(&text, true))
                            {
                                Ok(idx) => {
                                    let mut added = 0usize;
                                    let mut updated = 0usize;
                                    for m in idx.models {
                                        if catalog::find(&m.id).is_some() { continue; }
                                        let key = m.id.to_ascii_lowercase();
                                        if let Some(slot) = s.cached_catalog.models.iter_mut()
                                            .find(|e| e.id.to_ascii_lowercase() == key)
                                        {
                                            *slot = m;
                                            updated += 1;
                                        } else {
                                            s.cached_catalog.models.push(m);
                                            added += 1;
                                        }
                                    }
                                    s.cached_catalog.fetched_unix_s = install::now_unix();
                                    let _ = install::save_cached_catalog(&s.cached_catalog);
                                    reload_entries(s);
                                    super::infer_view::invalidate_model_list();
                                    s.note = Some((true, format!(
                                        "Loaded local catalog ({added} added, {updated} updated)."
                                    )));
                                }
                                Err(e) => {
                                    s.note = Some((false, format!("Invalid catalog.json: {e}")));
                                }
                            }
                        }
                        ui.close_menu();
                    }
                    if ui.button("Manage catalog URLs…").clicked() {
                        view.catalog_urls_open = !view.catalog_urls_open;
                        ui.close_menu();
                    }
                    if !s.cached_catalog.models.is_empty() && ui.button("Clear cached catalog").clicked() {
                        s.cached_catalog = install::CachedCatalog::default();
                        let _ = install::clear_cached_catalog();
                        reload_entries(s);
                        s.note = Some((true, "Cleared cached remote catalog.".into()));
                        ui.close_menu();
                    }
                    ui.separator();
                    let n_cached = s.cached_catalog.models.len();
                    let age = format_age_since(s.cached_catalog.fetched_unix_s);
                    let status_line = if n_cached == 0 {
                        format!("No cached remote models · Last checked: {age}")
                    } else {
                        format!(
                            "{n_cached} cached model{} · Last checked: {age}",
                            if n_cached == 1 { "" } else { "s" }
                        )
                    };
                    ui.label(egui::RichText::new(status_line)
                        .size(theme::text::SMALL).color(theme::text_faint()));
                });
                if ui.add_enabled(
                        !any_busy,
                        egui::Button::new(format!("{}  Batch folder / BIDS…", icon::FOLDERS))
                            .min_size(egui::vec2(0.0, theme::CONTROL_H)),
                    )
                    .on_hover_text("Score a whole BIDS dataset or plain folder with zero-decode preflight")
                    .clicked()
                {
                    view.open_batch_request = Some(None);
                }
                if ui.add_enabled(
                        !any_busy,
                        egui::Button::new(format!("{}  Import folder…", icon::FOLDER_OPEN))
                            .min_size(egui::vec2(0.0, theme::CONTROL_H)),
                    )
                    .on_hover_text("Install a converted model folder (containing manifest.json)")
                    .clicked()
                {
                    if let Some(dir) = rfd::FileDialog::new()
                        .set_title("Choose a converted model folder")
                        .pick_folder()
                    {
                        if let Some(existing) = install::import_target_exists(&dir) {
                            s.confirm_overwrite = Some((dir, existing));
                        } else {
                            s.bg_action = Some(("Importing model…".into(), spawn_import(dir, false, &ctx)));
                        }
                    }
                }
                let bytes = s.tools_bytes.unwrap_or(0);
                if bytes > 0
                    && ui.add_enabled(
                            !any_busy,
                            egui::Button::new(format!("{}  Free tools ({:.1} GB)",
                                                      icon::TRASH, bytes as f64 / 1e9))
                                .min_size(egui::vec2(0.0, theme::CONTROL_H)),
                        )
                        .on_hover_text("Delete downloaded Python/PyTorch conversion tools; installed models stay")
                        .clicked()
                {
                    s.bg_action = Some(("Removing conversion tools…".into(), spawn_free_tools(&ctx)));
                }
            };

            if ui.available_width() >= 640.0 {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.horizontal(|ui| show_actions(ui, &mut s, view));
                });
            } else {
                show_actions(ui, &mut s, view);
            }
        });

        if view.catalog_urls_open {
            theme::pane_bar(ui, |ui| {
                ui.spacing_mut().item_spacing = egui::vec2(theme::space::MD, theme::space::GAP);
                ui.spacing_mut().button_padding = egui::vec2(10.0, 4.0);
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new("Catalog URLs")
                        .size(theme::text::SMALL).strong().color(theme::text_primary()));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.add(egui::Button::new("Done").min_size(egui::vec2(0.0, theme::CONTROL_H))).clicked() {
                            view.catalog_urls_open = false;
                        }
                    });
                });
                let primary = crate::paths::catalog_url_override()
                    .unwrap_or_else(|| catalog::DEFAULT_CATALOG_URL.to_string());
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new("Default:").size(theme::text::MICRO).color(theme::text_faint()));
                    ui.label(egui::RichText::new(&primary)
                        .size(theme::text::SMALL).color(theme::text_muted()));
                    if ui.add_enabled(!any_busy, egui::Button::new("Test").min_size(egui::vec2(0.0, 22.0)))
                        .on_hover_text("Test fetching this catalog URL")
                        .clicked()
                    {
                        s.bg_action = Some(("Testing catalog URL…".into(), spawn_test_catalog_url(primary.clone(), &ctx)));
                    }
                });
                let mut remove_idx = None;
                let mut test_url = None;
                for (i, u) in s.custom_urls.iter().enumerate() {
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new("Custom:").size(theme::text::MICRO).color(theme::text_faint()));
                        ui.label(egui::RichText::new(u)
                            .size(theme::text::SMALL).color(theme::text_primary()));
                        if ui.add_enabled(!any_busy, egui::Button::new("Test").min_size(egui::vec2(0.0, 22.0)))
                            .on_hover_text("Test fetching this custom catalog URL")
                            .clicked()
                        {
                            test_url = Some(u.clone());
                        }
                        if ui.add(egui::Button::new(icon::X).frame(false))
                            .on_hover_text("Remove custom catalog URL")
                            .clicked()
                        {
                            remove_idx = Some(i);
                        }
                    });
                }
                if let Some(u) = test_url {
                    s.bg_action = Some(("Testing catalog URL…".into(), spawn_test_catalog_url(u, &ctx)));
                }
                if let Some(i) = remove_idx {
                    s.custom_urls.remove(i);
                    let _ = install::save_custom_catalog_urls(&s.custom_urls);
                }
                ui.horizontal(|ui| {
                    ui.add(egui::TextEdit::singleline(&mut view.new_catalog_url)
                        .desired_width(340.0)
                        .hint_text("https://…/catalog.json"));
                    if ui.add(egui::Button::new("Add").min_size(egui::vec2(0.0, theme::CONTROL_H))).clicked() {
                        let candidate = view.new_catalog_url.trim().to_string();
                        if candidate.starts_with("https://") {
                            if !s.custom_urls.iter().any(|u| u == &candidate) {
                                s.custom_urls.push(candidate);
                                let _ = install::save_custom_catalog_urls(&s.custom_urls);
                                if !any_busy {
                                    let urls = install::effective_catalog_urls(&s.custom_urls);
                                    s.bg_action = Some(("Checking online catalog…".into(), spawn_fetch_catalog(urls, &ctx, false)));
                                }
                            }
                            view.new_catalog_url.clear();
                        } else {
                            s.note = Some((false, "Catalog URL must start with https://".into()));
                        }
                    }
                });
            });
        }

        // ── 2. Search & filter bar (clean 2-row layout) ───────────────────────
        let total_n = s.entries.len();
        let ready_n = s.entries.iter().filter(|e| e.status.is_ready()).count();
        let avail_n = total_n.saturating_sub(ready_n);
        let all_lbl   = format!("All ({total_n})");
        let ready_lbl = format!("Ready ({ready_n})");
        let avail_lbl = format!("Available ({avail_n})");

        let mut scored_visible: Vec<(usize, i32)> = s.entries.iter().enumerate()
            .filter_map(|(i, e)| {
                if !view.filter.matches(e, view.compat_cache.get(&e.id)) {
                    return None;
                }
                let sc = view.filter.query_score(e).unwrap_or(0);
                Some((i, sc))
            })
            .collect();
        if !view.filter.query.trim().is_empty() {
            scored_visible.sort_by(|&(ia, sa), &(ib, sb)| {
                sb.cmp(&sa)
                    .then_with(|| s.entries[ib].status.is_ready().cmp(&s.entries[ia].status.is_ready()))
                    .then_with(|| s.entries[ia].name.to_ascii_lowercase().cmp(&s.entries[ib].name.to_ascii_lowercase()))
            });
        }
        let visible_indices: Vec<usize> = scored_visible.into_iter().map(|(i, _)| i).collect();

        theme::pane_bar_wrapped(ui, |ui| {
            ui.spacing_mut().item_spacing = egui::vec2(theme::space::MD, theme::space::GAP);
            ui.spacing_mut().button_padding = egui::vec2(10.0, 4.0);
            ui.spacing_mut().interact_size.y = theme::CONTROL_H;

            egui::Frame::none()
                .fill(theme::surface())
                .stroke(egui::Stroke::new(theme::BORDER_W, theme::border()))
                .rounding(theme::RADIUS_SM)
                .inner_margin(egui::Margin::symmetric(8.0, 0.0))
                .show(ui, |ui| {
                    ui.set_height(theme::CONTROL_H - 2.0);
                    ui.horizontal_centered(|ui| {
                        ui.spacing_mut().item_spacing.x = theme::space::GAP;
                        ui.label(egui::RichText::new(icon::MAGNIFYING_GLASS)
                            .size(theme::text::SMALL).color(theme::text_faint()));
                        ui.add(egui::TextEdit::singleline(&mut view.filter.query)
                            .frame(false)
                            .font(egui::FontId::proportional(theme::text::SMALL))
                            .desired_width(230.0)
                            .hint_text(egui::RichText::new("Search models, tasks, keywords…")
                                .size(theme::text::SMALL).color(theme::text_faint())));
                        if !view.filter.query.is_empty()
                            && ui.add(egui::Button::new(icon::X).frame(false))
                                .on_hover_text("Clear search")
                                .clicked()
                        {
                            view.filter.query.clear();
                        }
                    });
                });

            theme::bar_divider(ui);
            let scope_idx = match view.filter.scope {
                ScopeFilter::All       => 0,
                ScopeFilter::Ready     => 1,
                ScopeFilter::Available => 2,
            };
            if let Some(pick) = theme::segmented(ui, &[&all_lbl, &ready_lbl, &avail_lbl], scope_idx) {
                view.filter.scope = match pick {
                    1 => ScopeFilter::Ready,
                    2 => ScopeFilter::Available,
                    _ => ScopeFilter::All,
                };
            }

            theme::bar_divider(ui);
            let cat_lbl = view.filter.category.map_or("All tasks", TaskCategory::label);
            egui::ComboBox::from_id_salt(ui.id().with("ml_cat"))
                .selected_text(egui::RichText::new(cat_lbl).size(theme::text::SMALL))
                .width(104.0)
                .show_ui(ui, |ui| {
                    if ui.selectable_label(view.filter.category.is_none(), "All tasks").clicked() {
                        view.filter.category = None;
                    }
                    for &c in TaskCategory::ALL {
                        if ui.selectable_label(view.filter.category == Some(c), c.label()).clicked() {
                            view.filter.category = Some(c);
                        }
                    }
                });

            let mod_lbl = view.filter.modality.map_or("All modalities", modality_label);
            egui::ComboBox::from_id_salt(ui.id().with("ml_mod"))
                .selected_text(egui::RichText::new(mod_lbl).size(theme::text::SMALL))
                .width(114.0)
                .show_ui(ui, |ui| {
                    if ui.selectable_label(view.filter.modality.is_none(), "All modalities").clicked() {
                        view.filter.modality = None;
                    }
                    for &k in FILTER_MODALITIES {
                        if ui.selectable_label(view.filter.modality == Some(k), modality_label(k)).clicked() {
                            view.filter.modality = Some(k);
                        }
                    }
                });

            egui::ComboBox::from_id_salt(ui.id().with("ml_lic"))
                .selected_text(egui::RichText::new(view.filter.licence.label()).size(theme::text::SMALL))
                .width(116.0)
                .show_ui(ui, |ui| {
                    for l in [LicenceFilter::All, LicenceFilter::CommercialOk, LicenceFilter::NonCommercial] {
                        if ui.selectable_label(view.filter.licence == l, l.label()).clicked() {
                            view.filter.licence = l;
                        }
                    }
                });

            if has_doc && theme::chip_toggle(ui, "Fits file", view.filter.only_compatible, None)
                .on_hover_text("Show only models compatible with the open recording")
                .clicked()
            {
                view.filter.only_compatible = !view.filter.only_compatible;
            }

            if view.filter.is_active()
                && ui.add(egui::Button::new(egui::RichText::new("Reset").size(theme::text::SMALL))
                    .min_size(egui::vec2(0.0, theme::CONTROL_H)))
                    .clicked()
            {
                view.filter.clear();
            }

            let shown_n = visible_indices.len();
            let count_txt = if shown_n == total_n {
                format!("{total_n} model{}", if total_n == 1 { "" } else { "s" })
            } else {
                format!("{shown_n} of {total_n}")
            };
            ui.label(egui::RichText::new(count_txt)
                .size(theme::text::SMALL).color(theme::text_faint()));
        });

        // ── 3. Non-blocking status / overwrite / advisory banner ──────────────
        if let Some(advisory) = catalog::platform_convert_note() {
            theme::pane_bar_wrapped(ui, |ui| {
                ui.label(egui::RichText::new(format!("{}  {advisory}", icon::WARNING))
                    .size(theme::text::SMALL).color(theme::warn()));
            });
        }
        status_strip(ui, &mut s, running.as_ref(), &ctx);

        // ── 4. Browse-first Gallery OR Master–Detail body ─────────────────────
        // Never auto-select a model by default: start in the full-width gallery.
        let sel_valid = view.selected_id.as_deref()
            .is_some_and(|sid| visible_indices.iter().any(|&i| s.entries[i].id == sid));
        if !sel_valid {
            view.selected_id = None;
        }

        let avail = ui.available_size();
        let wide = avail.x >= 680.0;
        let running_id = running.as_ref().map(|(id, _, _, _)| id.as_str());

        if view.selected_id.is_none() {
            egui::Frame::none()
                .inner_margin(egui::Margin::symmetric(theme::space::XL, theme::space::LG))
                .show(ui, |ui| {
                    render_gallery(
                        ui, view, &s.entries, &visible_indices, running.as_ref(), has_doc, use_manifest,
                    );
                });
        } else {
            egui::Frame::none()
                .inner_margin(egui::Margin::symmetric(theme::space::LG, theme::space::MD))
                .show(ui, |ui| {
                    let inner_w = ui.available_width();
                    if wide {
                        let list_w = (inner_w * 0.34).clamp(250.0, 340.0);
                        let detail_w = (inner_w - list_w - theme::space::LG * 2.0).max(280.0);
                        ui.horizontal_top(|ui| {
                            ui.spacing_mut().item_spacing.x = theme::space::LG;
                            ui.allocate_ui_with_layout(
                                egui::vec2(list_w, ui.available_height()),
                                egui::Layout::top_down(egui::Align::Min),
                                |ui| {
                                    render_list(ui, view, &s.entries, &visible_indices, running_id);
                                },
                            );
                            ui.separator();
                            ui.allocate_ui_with_layout(
                                egui::vec2(detail_w, ui.available_height()),
                                egui::Layout::top_down(egui::Align::Min),
                                |ui| {
                                    let out = render_detail(
                                        ui, view, &mut s, running.as_ref(), has_doc, use_manifest,
                                    );
                                    if out.is_some() { to_start = out; }
                                },
                            );
                        });
                    } else {
                        let list_h = (ui.available_height() * 0.34).clamp(130.0, 220.0);
                        ui.allocate_ui_with_layout(
                            egui::vec2(inner_w, list_h),
                            egui::Layout::top_down(egui::Align::Min),
                            |ui| {
                                render_list(ui, view, &s.entries, &visible_indices, running_id);
                            },
                        );
                        ui.add_space(theme::space::SM);
                        ui.separator();
                        ui.add_space(theme::space::SM);
                        let out = render_detail(
                            ui, view, &mut s, running.as_ref(), has_doc, use_manifest,
                        );
                        if out.is_some() { to_start = out; }
                    }
                });
        }
    }

    // Start the install job outside the `STATE` lock so lock ordering stays strictly `JOB` → `STATE`.
    if let Some((target, consented)) = to_start {
        let target_id = target.id().to_string();
        if let Err(e) = start_install(target, consented, &ctx) {
            if let Ok(mut s) = STATE.lock() {
                s.results.retain(|(id, _)| *id != target_id);
                s.results.push((target_id, Err(e)));
            }
        }
    }

    resp.clicked()
}

fn status_strip(
    ui:      &mut egui::Ui,
    s:       &mut SharedState,
    running: Option<&(String, String, catalog::InstallKind, Arc<InstallProgress>)>,
    ctx:     &egui::Context,
) {
    if let Some((_, name, _, p)) = running {
        theme::pane_bar_wrapped(ui, |ui| {
            let pct = (p.fraction().clamp(0.0, 1.0) * 100.0).round() as u8;
            ui.label(egui::RichText::new(format!("{}  Installing {name} · {} ({pct}%)",
                                                 icon::CIRCLE_NOTCH, p.step().label()))
                .size(theme::text::SMALL).color(theme::accent()));
            if ui.add(egui::Button::new("Cancel").min_size(egui::vec2(0.0, theme::CONTROL_H))).clicked() {
                p.cancel();
            }
        });
    }
    if let Some((dir, name)) = s.confirm_overwrite.clone() {
        theme::pane_bar_wrapped(ui, |ui| {
            ui.label(egui::RichText::new(format!("Overwrite already-installed \"{name}\"?"))
                .size(theme::text::SMALL).color(theme::warn()));
            if ui.add(egui::Button::new(egui::RichText::new("Overwrite").color(theme::warn()))
                .min_size(egui::vec2(0.0, theme::CONTROL_H)))
                .clicked()
            {
                s.confirm_overwrite = None;
                s.bg_action = Some(("Importing model…".into(), spawn_import(dir, true, ctx)));
            }
            if ui.add(egui::Button::new("Cancel").min_size(egui::vec2(0.0, theme::CONTROL_H))).clicked() {
                s.confirm_overwrite = None;
            }
        });
    } else if let Some((label, _)) = &s.bg_action {
        theme::pane_bar_wrapped(ui, |ui| {
            ui.label(egui::RichText::new(format!("{}  {label}", icon::CIRCLE_NOTCH))
                .size(theme::text::SMALL).color(theme::accent()));
        });
    } else if let Some((ok, text)) = s.note.clone() {
        theme::pane_bar_wrapped(ui, |ui| {
            ui.label(egui::RichText::new(&text)
                .size(theme::text::SMALL)
                .color(if ok { theme::text_muted() } else { theme::error() }));
            if ui.add(egui::Button::new(icon::X).frame(false)).clicked() {
                s.note = None;
            }
        });
    }
}

fn render_gallery(
    ui:              &mut egui::Ui,
    view:            &mut ModelLibraryView,
    entries:         &[LibraryEntry],
    visible_indices: &[usize],
    running:         Option<&(String, String, catalog::InstallKind, Arc<InstallProgress>)>,
    has_doc:         bool,
    use_manifest:    &mut Option<(Option<DocId>, PathBuf)>,
) {
    if visible_indices.is_empty() {
        ui.add_space(theme::space::XL);
        ui.vertical_centered(|ui| {
            ui.label(egui::RichText::new("No models match your filters.")
                .size(theme::text::BODY).color(theme::text_muted()));
            if view.filter.is_active() {
                ui.add_space(theme::space::MD);
                if ui.add(egui::Button::new("Clear filters")
                    .min_size(egui::vec2(0.0, theme::CONTROL_H)))
                    .clicked()
                {
                    view.filter.clear();
                }
            }
        });
        return;
    }

    let searching = !view.filter.query.trim().is_empty();
    let split_sections = view.filter.scope == ScopeFilter::All && !searching;

    egui::ScrollArea::vertical()
        .id_salt(ui.id().with("ml_gallery_scroll"))
        .auto_shrink([false, false])
        .show(ui, |ui| {
            let avail_w = (ui.available_width() - 14.0).max(240.0);
            let gap = theme::space::LG;
            let cols = ((avail_w + gap) / 340.0).floor().clamp(1.0, 3.0) as usize;
            let card_w = ((avail_w - gap * (cols.saturating_sub(1)) as f32) / cols as f32).max(240.0);

            if split_sections {
                let ready: Vec<usize> = visible_indices.iter().copied()
                    .filter(|&i| entries[i].status.is_ready()).collect();
                let avail: Vec<usize> = visible_indices.iter().copied()
                    .filter(|&i| !entries[i].status.is_ready()).collect();
                if !ready.is_empty() {
                    render_gallery_section(
                        ui,
                        &format!("INSTALLED & READY ({})", ready.len()),
                        &ready, cols, card_w, gap, view, entries, running, has_doc, use_manifest,
                    );
                }
                if !ready.is_empty() && !avail.is_empty() {
                    ui.add_space(theme::space::XL);
                }
                if !avail.is_empty() {
                    render_gallery_section(
                        ui,
                        &format!("AVAILABLE TO INSTALL ({})", avail.len()),
                        &avail, cols, card_w, gap, view, entries, running, has_doc, use_manifest,
                    );
                }
            } else {
                let heading = if searching {
                    format!("MATCHING MODELS ({})", visible_indices.len())
                } else {
                    format!("MODELS ({})", visible_indices.len())
                };
                render_gallery_section(
                    ui, &heading, visible_indices, cols, card_w, gap, view, entries, running, has_doc, use_manifest,
                );
            }
        });
}

const GALLERY_CARD_H: f32 = 244.0;

fn visual_kind_for(e: &LibraryEntry) -> (ModelVisualKind, Option<&'static str>) {
    let hay = format!("{} {} {}", e.id, e.dir_name, e.name).to_ascii_lowercase();
    if hay.contains("biot") || hay.contains("chbmit") {
        return (ModelVisualKind::BiotBipolar16, None);
    }
    if hay.contains("cbramod") {
        return (ModelVisualKind::CbramodEeg, None);
    }
    if hay.contains("labram") {
        return (ModelVisualKind::LabramEeg, None);
    }
    if hay.contains("universal-brain") || hay.contains("universal_brain") || hay.contains("universal brain") {
        return (ModelVisualKind::UniversalBrainEeg, None);
    }
    if hay.contains("sleepfm") {
        return (ModelVisualKind::SleepFmPsg, None);
    }
    match e.category {
        TaskCategory::Seizure    => (ModelVisualKind::BiotBipolar16, Some("P(seizure)")),
        TaskCategory::Sleep      => (ModelVisualKind::SleepFmPsg, Some("sleep staging")),
        TaskCategory::Foundation => (ModelVisualKind::CbramodEeg, Some("embeddings")),
        TaskCategory::Artifacts  => (ModelVisualKind::ArtifactDetection, None),
        TaskCategory::Erp        => (ModelVisualKind::ErpWaveform, None),
        TaskCategory::Bci        => (ModelVisualKind::BciMotorImagery, None),
        TaskCategory::Pathology  => (ModelVisualKind::PathologyScore, None),
        TaskCategory::Other      => (ModelVisualKind::GenericBiosignal, e.is_python_backend.then_some("Python model")),
    }
}

#[allow(clippy::too_many_arguments)]
fn render_gallery_section(
    ui:           &mut egui::Ui,
    heading:      &str,
    indices:      &[usize],
    cols:         usize,
    card_w:       f32,
    gap:          f32,
    view:         &mut ModelLibraryView,
    entries:      &[LibraryEntry],
    running:      Option<&(String, String, catalog::InstallKind, Arc<InstallProgress>)>,
    has_doc:      bool,
    use_manifest: &mut Option<(Option<DocId>, PathBuf)>,
) {
    ui.label(egui::RichText::new(heading)
        .size(theme::text::MICRO).strong().color(theme::text_faint()));
    ui.add_space(theme::space::MD);
    for (row_i, row) in indices.chunks(cols).enumerate() {
        if row_i > 0 {
            ui.add_space(gap);
        }
        ui.horizontal_top(|ui| {
            ui.spacing_mut().item_spacing.x = gap;
            for &idx in row {
                let e = &entries[idx];
                ui.allocate_ui_with_layout(
                    egui::vec2(card_w, GALLERY_CARD_H),
                    egui::Layout::top_down(egui::Align::Min),
                    |ui| {
                        ui.set_min_size(egui::vec2(card_w, GALLERY_CARD_H));
                        ui.set_max_width(card_w);
                        render_gallery_card(ui, card_w, view, e, running, has_doc, use_manifest);
                    },
                );
            }
        });
    }
}

fn render_gallery_card(
    ui:           &mut egui::Ui,
    card_w:       f32,
    view:         &mut ModelLibraryView,
    e:            &LibraryEntry,
    running:      Option<&(String, String, catalog::InstallKind, Arc<InstallProgress>)>,
    has_doc:      bool,
    use_manifest: &mut Option<(Option<DocId>, PathBuf)>,
) {
    let installing_pct = running
        .filter(|(rid, _, _, _)| rid == &e.id)
        .map(|(_, _, _, p)| (p.fraction().clamp(0.0, 1.0) * 100.0).round() as u8);
    let compat = view.compat_cache.get(&e.id);
    let inner_w = (card_w - 28.0 - 2.0).max(180.0);
    let inner_h = GALLERY_CARD_H - 24.0 - 2.0;
    let card_hover_id = ui.id().with(("ml_gallery_card_hover", &e.id));
    let hovered = ui.ctx().memory(|m| m.data.get_temp::<bool>(card_hover_id).unwrap_or(false));
    let stroke_col = if hovered { theme::accent() } else { theme::border() };

    let frame_resp = egui::Frame::none()
        .fill(theme::panel())
        .stroke(egui::Stroke::new(theme::BORDER_W, stroke_col))
        .rounding(theme::RADIUS)
        .inner_margin(egui::Margin::symmetric(14.0, 12.0))
        .show(ui, |ui| {
            ui.allocate_ui_with_layout(
                egui::vec2(inner_w, inner_h),
                egui::Layout::top_down(egui::Align::Min),
                |ui| {
                    ui.set_max_width(inner_w);
                    let body_h = (inner_h - theme::CONTROL_H - 13.0).max(70.0);

                    // Clickable top/body region (kept strictly separate from footer buttons).
                    let body_resp = ui.allocate_ui_with_layout(
                        egui::vec2(inner_w, body_h),
                        egui::Layout::top_down(egui::Align::Min),
                        |ui| {
                            ui.spacing_mut().item_spacing.y = theme::space::GAP;

                            // Painted miniature scientific preview strip.
                            let (vkind, vtag) = visual_kind_for(e);
                            model_visuals::paint_model_preview_tagged(ui, vkind, 58.0, false, vtag);
                            ui.add_space(theme::space::XS);

                            // Row 1: Title + right status badge + compat dot
                            ui.horizontal(|ui| {
                                ui.set_width(inner_w);
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    ui.spacing_mut().item_spacing.x = theme::space::GAP;
                                    let status_col = if installing_pct.is_some() {
                                        theme::accent()
                                    } else if e.status.is_ready() {
                                        theme::success()
                                    } else {
                                        theme::text_muted()
                                    };
                                    let badge_txt = if let Some(pct) = installing_pct {
                                        format!("{pct}%")
                                    } else {
                                        e.status.badge_label().to_string()
                                    };
                                    theme::chip_badge(ui, &badge_txt, status_col);

                                    if let Some(c) = compat {
                                        let (dot_col, dot_tip) = match c {
                                            CompatVerdict::Exact            => (theme::success(), "Fits recording exactly"),
                                            CompatVerdict::Adapted(_)       => (theme::warn(),    "Fits recording with adaptations"),
                                            CompatVerdict::Failed(_)        => (theme::error(),   "Does not fit current recording"),
                                            CompatVerdict::LikelyFits       => (theme::success(), "Modalities present (estimated)"),
                                            CompatVerdict::LikelyMissing(_) => (theme::warn(),    "Some modalities missing (estimated)"),
                                        };
                                        paint_compat_dot(ui, dot_col, dot_tip);
                                    }

                                    ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                                        ui.add(egui::Label::new(
                                            egui::RichText::new(&e.name)
                                                .size(theme::text::BODY)
                                                .strong()
                                                .color(theme::text_primary()),
                                        ).truncate());
                                    });
                                });
                            });

                            // Row 2: Left-aligned wrapped summary
                            let summary_txt = if e.summary.is_empty() { "—" } else { e.summary.as_str() };
                            ui.allocate_ui_with_layout(
                                egui::vec2(inner_w, 34.0),
                                egui::Layout::top_down(egui::Align::Min),
                                |ui| {
                                    ui.add(egui::Label::new(
                                        egui::RichText::new(summary_txt)
                                            .size(theme::text::SMALL)
                                            .color(theme::text_muted()),
                                    ).wrap());
                                },
                            );

                            // Row 3: Metadata chips
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing = egui::vec2(theme::space::GAP, theme::space::SM);
                                theme::chip_badge(ui, e.category.label(), theme::text_muted());
                                let mods = format_modalities_short(&e.modalities);
                                if mods != "—" {
                                    theme::chip_badge(ui, &mods, theme::text_muted());
                                }
                                if let Some(hz) = e.sfreq_hz {
                                    let spec = match e.disk_bytes {
                                        Some(b) => format!("{hz} Hz · {}", fmt_bytes(b)),
                                        None    => format!("{hz} Hz"),
                                    };
                                    ui.label(egui::RichText::new(spec)
                                        .size(theme::text::MICRO).color(theme::text_faint()));
                                }
                                if e.is_python_backend {
                                    theme::chip_badge(ui, "Python", theme::warn());
                                } else if e.status.is_ready() {
                                    theme::chip_badge(ui, "ONNX", theme::text_muted());
                                }
                                if !e.commercial_ok {
                                    theme::chip_badge(ui, "NC", theme::warn());
                                }
                                if e.update_available {
                                    theme::chip_badge(ui, "Update", theme::accent());
                                }
                            });
                        },
                    ).response;

                    let body_click = ui.interact(
                        body_resp.rect,
                        ui.id().with(("ml_card_body", &e.id)),
                        egui::Sense::click(),
                    ).on_hover_cursor(egui::CursorIcon::PointingHand);
                    if body_click.clicked() {
                        view.selected_id = Some(e.id.clone());
                        view.consent = None;
                        view.confirm_remove = None;
                    }

                    // Crisp 1 px horizontal divider above footer (never ui.separator()).
                    let (div_rect, _) = ui.allocate_exact_size(egui::vec2(inner_w, 9.0), egui::Sense::hover());
                    let dy = div_rect.center().y;
                    ui.painter().line_segment(
                        [egui::pos2(div_rect.left(), dy), egui::pos2(div_rect.right(), dy)],
                        egui::Stroke::new(theme::BORDER_W, theme::border()),
                    );

                    // Row 4: Footer action buttons (unoccluded)
                    ui.horizontal(|ui| {
                        ui.set_width(inner_w);
                        ui.spacing_mut().item_spacing.x = theme::space::SM;
                        ui.spacing_mut().button_padding = egui::vec2(8.0, 4.0);
                        if let Some(pct) = installing_pct {
                            ui.label(egui::RichText::new(format!("{}  Installing ({pct}%)", icon::CIRCLE_NOTCH))
                                .size(theme::text::SMALL).color(theme::accent()));
                        } else if let Some(mpath) = e.status.manifest_path() {
                            let lbl = if has_doc {
                                format!("{}  Use now", icon::PLAY)
                            } else {
                                format!("{}  Open file…", icon::FOLDER_OPEN)
                            };
                            if ui.primary_button(lbl).clicked() {
                                *use_manifest = Some((view.doc, mpath.to_path_buf()));
                            }
                            if ui.add(egui::Button::new(format!("{}  Batch…", icon::FOLDERS))
                                    .min_size(egui::vec2(0.0, theme::CONTROL_H)))
                                .on_hover_text("Batch score a folder or BIDS dataset with this model")
                                .clicked()
                            {
                                view.open_batch_request = Some(Some(mpath.to_path_buf()));
                            }
                        } else {
                            let another_running = running.is_some();
                            let resp = if another_running {
                                ui.add_enabled(false, egui::Button::new(format!("{}  Install…", icon::DOWNLOAD_SIMPLE))
                                    .min_size(egui::vec2(0.0, theme::CONTROL_H)))
                                    .on_disabled_hover_text("Wait for the current install to finish")
                            } else {
                                ui.primary_button(format!("{}  Install…", icon::DOWNLOAD_SIMPLE))
                            };
                            if resp.clicked() {
                                view.selected_id = Some(e.id.clone());
                                view.consent = Some((e.id.clone(), false));
                                view.confirm_remove = None;
                            }
                        }

                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.add(egui::Button::new("Details")
                                .min_size(egui::vec2(0.0, theme::CONTROL_H)))
                                .clicked()
                            {
                                view.selected_id = Some(e.id.clone());
                                view.consent = None;
                                view.confirm_remove = None;
                            }
                        });
                    });
                },
            );
        })
        .response;

    ui.ctx().memory_mut(|m| m.data.insert_temp(card_hover_id, frame_resp.contains_pointer()));
}

fn render_list(
    ui:              &mut egui::Ui,
    view:            &mut ModelLibraryView,
    entries:         &[LibraryEntry],
    visible_indices: &[usize],
    running_id:      Option<&str>,
) {
    if visible_indices.is_empty() {
        ui.add_space(theme::space::LG);
        ui.label(egui::RichText::new("No models match your filters.")
            .size(theme::text::SMALL).color(theme::text_muted()));
        if view.filter.is_active() {
            ui.add_space(theme::space::SM);
            if ui.add(egui::Button::new("Clear filters").min_size(egui::vec2(0.0, theme::CONTROL_H))).clicked() {
                view.filter.clear();
            }
        }
        return;
    }

    egui::ScrollArea::vertical()
        .id_salt(ui.id().with("ml_list_scroll"))
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = theme::space::GAP;
            let row_w = ui.available_width();
            for &idx in visible_indices {
                let e = &entries[idx];
                let selected = view.selected_id.as_deref() == Some(e.id.as_str());
                let is_installing = running_id.is_some_and(|rid| rid == e.id);
                let compat = view.compat_cache.get(&e.id);

                let fill = if selected {
                    theme::accent_weak()
                } else {
                    theme::panel()
                };
                let stroke = if selected {
                    egui::Stroke::new(theme::BORDER_W, theme::accent())
                } else {
                    egui::Stroke::new(theme::BORDER_W, theme::border())
                };

                let frame_resp = egui::Frame::none()
                    .fill(fill)
                    .stroke(stroke)
                    .rounding(theme::RADIUS_SM)
                    .inner_margin(egui::Margin::symmetric(10.0, 8.0))
                    .show(ui, |ui| {
                        ui.set_width((row_w - 20.0 - 2.0).max(100.0));
                        ui.spacing_mut().item_spacing.y = theme::space::SM;
                        ui.horizontal(|ui| {
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                ui.spacing_mut().item_spacing.x = theme::space::GAP;
                                let (glyph, col, tip) = if is_installing {
                                    (icon::CIRCLE_NOTCH, theme::accent(), "Installing…")
                                } else if e.status.is_ready() {
                                    (icon::CHECK_CIRCLE, theme::success(), e.status.badge_label())
                                } else {
                                    (icon::DOWNLOAD_SIMPLE, theme::text_faint(), "Available to install")
                                };
                                ui.label(egui::RichText::new(glyph).size(theme::text::SMALL).color(col))
                                    .on_hover_text(tip);

                                if let Some(c) = compat {
                                    let (dot_col, dot_tip) = match c {
                                        CompatVerdict::Exact          => (theme::success(), "Fits recording exactly"),
                                        CompatVerdict::Adapted(_)     => (theme::warn(),    "Fits recording with adaptations"),
                                        CompatVerdict::Failed(_)      => (theme::error(),   "Does not fit current recording"),
                                        CompatVerdict::LikelyFits     => (theme::success(), "Modalities present (estimated)"),
                                        CompatVerdict::LikelyMissing(_) => (theme::warn(),  "Some modalities missing (estimated)"),
                                    };
                                    paint_compat_dot(ui, dot_col, dot_tip);
                                }

                                ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                                    ui.add(egui::Label::new(
                                        egui::RichText::new(&e.name)
                                            .size(theme::text::SMALL)
                                            .strong()
                                            .color(theme::text_primary()),
                                    ).truncate());
                                });
                            });
                        });

                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing.x = theme::space::GAP;
                            let mods = format_modalities_short(&e.modalities);
                            let sub = format!("{} · {} · {}", e.category.label(), mods, e.status.badge_label());
                            ui.label(egui::RichText::new(sub)
                                .size(theme::text::MICRO).color(theme::text_muted()));
                            if !e.commercial_ok {
                                theme::chip_badge(ui, "NC", theme::warn());
                            }
                            if e.update_available {
                                theme::chip_badge(ui, "Update", theme::accent());
                            }
                            if e.is_python_backend {
                                theme::chip_badge(ui, "Python", theme::warn())
                                    .on_hover_text("Runs out-of-process via local Python (requires explicit trust before first run)");
                            } else if e.status.is_ready() {
                                theme::chip_badge(ui, "ONNX", theme::text_muted());
                            }
                        });
                    });

                let click = ui.interact(
                    frame_resp.response.rect,
                    ui.id().with(("ml_row", &e.id)),
                    egui::Sense::click(),
                ).on_hover_cursor(egui::CursorIcon::PointingHand);
                if click.clicked() && !selected {
                    view.selected_id = Some(e.id.clone());
                    view.consent = None;
                    view.confirm_remove = None;
                }
            }
        });
}

fn render_detail(
    ui:           &mut egui::Ui,
    view:         &mut ModelLibraryView,
    s:            &mut SharedState,
    running:      Option<&(String, String, catalog::InstallKind, Arc<InstallProgress>)>,
    has_doc:      bool,
    use_manifest: &mut Option<(Option<DocId>, PathBuf)>,
) -> Option<(InstallTarget, Option<u64>)> {
    let Some(entry) = view.selected_id.as_deref()
        .and_then(|sid| s.entries.iter().find(|e| e.id == sid))
        .cloned()
    else {
        ui.add_space(theme::space::LG);
        ui.label(egui::RichText::new("Select a model from the list to inspect its requirements and licence.")
            .size(theme::text::SMALL).color(theme::text_faint()));
        return None;
    };

    let mut start_req = None;
    let compat = view.compat_cache.get(&entry.id).cloned();

    egui::ScrollArea::vertical()
        .id_salt(ui.id().with("ml_detail_scroll"))
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing = egui::vec2(theme::space::MD, theme::space::MD);
            ui.spacing_mut().button_padding = egui::vec2(12.0, 5.0);

            // ── Back to gallery breadcrumb ────────────────────────────────────
            ui.horizontal(|ui| {
                if ui.add(egui::Button::new(format!("{}  All models", icon::ARROW_LEFT))
                    .min_size(egui::vec2(0.0, theme::CONTROL_H)))
                    .on_hover_text("Return to the full model gallery (Esc)")
                    .clicked()
                {
                    view.selected_id = None;
                    view.consent = None;
                    view.confirm_remove = None;
                }
            });

            // ── Header ────────────────────────────────────────────────────────
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(theme::space::GAP, theme::space::SM);
                ui.label(egui::RichText::new(&entry.name)
                    .size(theme::text::HEADING).strong().color(theme::text_primary()));
                let status_col = if entry.status.is_ready() { theme::success() } else { theme::text_muted() };
                theme::chip_badge(ui, entry.status.badge_label(), status_col);
                if !entry.commercial_ok {
                    theme::chip_badge(ui, "NON-COMMERCIAL", theme::warn())
                        .on_hover_text("Commercial use is not permitted under this model's licence");
                }
                if let Some(kind) = entry.status.install_kind() {
                    theme::chip_badge(ui, kind.label(), theme::text_muted());
                }
                if entry.update_available {
                    theme::chip_badge(ui, "UPDATE AVAILABLE", theme::accent())
                        .on_hover_text("A newer version or updated weights are available in the catalog");
                }
                if entry.is_python_backend {
                    theme::chip_badge(ui, "Python", theme::warn())
                        .on_hover_text("Out-of-process local Python model backend — requires explicit trust consent before first run");
                } else if entry.status.is_ready() {
                    theme::chip_badge(ui, "ONNX", theme::text_muted());
                }
            });

            if !entry.summary.is_empty() {
                ui.label(egui::RichText::new(&entry.summary)
                    .size(theme::text::SMALL).color(theme::text_muted()));
            }

            // ── Per-model action area ─────────────────────────────────────────
            let recipe = entry.status.recipe();
            let direct = entry.status.direct_recipe();
            let install_target = recipe
                .map(InstallTarget::Builtin)
                .or_else(|| direct.map(|d| InstallTarget::Direct(Box::new(d.clone()))));
            let installing_this = running.filter(|(rid, _, _, _)| rid == &entry.id);

            if let Some((_, _, kind, prog)) = installing_this {
                theme::card(ui, |ui| {
                    ui.set_width(ui.available_width());
                    progress_view(ui, *kind, prog);
                });
            } else if let (Some(target), Some((cid, ticked))) = (install_target.as_ref(), view.consent.as_mut()) {
                let mut consent_act = ConsentAction::None;
                if cid == target.id() {
                    theme::card(ui, |ui| {
                        ui.set_width(ui.available_width());
                        consent_act = consent_view(ui, target, ticked);
                    });
                }
                match consent_act {
                    ConsentAction::None => {}
                    ConsentAction::Back => view.consent = None,
                    ConsentAction::Install => {
                        view.consent = None;
                        let tid = target.id().to_string();
                        s.results.retain(|(id, _)| *id != tid);
                        let consented = (!target.commercial_ok()).then(install::now_unix);
                        start_req = install_target.map(|t| (t, consented));
                    }
                }
            } else if view.confirm_remove.as_deref() == Some(entry.id.as_str()) {
                theme::card(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal_wrapped(|ui| {
                        ui.label(egui::RichText::new(format!("Delete {} from this computer?", entry.name))
                            .size(theme::text::SMALL).color(theme::warn()));
                        if ui.add(egui::Button::new(egui::RichText::new("Confirm delete").color(theme::error()))
                                .min_size(egui::vec2(0.0, theme::CONTROL_H)))
                            .clicked()
                        {
                            view.confirm_remove = None;
                            let res = match &entry.status {
                                EntryStatus::InstalledRecipe { recipe, .. } => install::remove(recipe.id),
                                EntryStatus::InstalledDirect { .. }
                                | EntryStatus::Imported { .. } => install::remove_user_model(&entry.dir_name),
                                _ => Ok(()),
                            };
                            s.note = Some(match res {
                                Ok(()) => {
                                    super::infer_view::invalidate_model_list();
                                    s.results.retain(|(id, _)| *id != entry.id);
                                    reload_entries(s);
                                    (true, format!("Removed {}.", entry.name))
                                }
                                Err(e) => (false, format!("Could not remove: {e}")),
                            });
                        }
                        if ui.add(egui::Button::new("Cancel")
                                .min_size(egui::vec2(0.0, theme::CONTROL_H)))
                            .clicked()
                        {
                            view.confirm_remove = None;
                        }
                    });
                });
            } else {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(theme::space::MD, theme::space::GAP);
                    ui.spacing_mut().button_padding = egui::vec2(12.0, 5.0);
                    if let Some(mpath) = entry.status.manifest_path() {
                        let use_lbl = if has_doc {
                            format!("{}  Use now", icon::PLAY)
                        } else {
                            format!("{}  Open recording…", icon::FOLDER_OPEN)
                        };
                        if ui.primary_button(use_lbl).clicked() {
                            *use_manifest = Some((view.doc, mpath.to_path_buf()));
                        }
                        if ui.add(egui::Button::new(format!("{}  Batch folder / BIDS…", icon::FOLDERS))
                                .min_size(egui::vec2(0.0, theme::CONTROL_H)))
                            .on_hover_text("Score a whole BIDS dataset or folder with this model")
                            .clicked()
                        {
                            view.open_batch_request = Some(Some(mpath.to_path_buf()));
                        }
                    }

                    if let Some(target) = &install_target {
                        let another_running = running.is_some();
                        if entry.status.is_ready() {
                            let btn_lbl = if entry.update_available { "Update…" } else { "Reinstall…" };
                            let resp = if entry.update_available && !another_running {
                                ui.primary_button(btn_lbl)
                            } else {
                                ui.add_enabled(!another_running,
                                    egui::Button::new(btn_lbl)
                                        .min_size(egui::vec2(0.0, theme::CONTROL_H)))
                            };
                            if resp.clicked() {
                                view.consent = Some((target.id().to_string(), false));
                            }
                        } else {
                            let failed = s.results.iter().any(|(id, res)| id == target.id() && res.is_err());
                            let lbl = if failed { "Try again…" } else { "Install…" };
                            let resp = if another_running {
                                ui.add_enabled(false, egui::Button::new(lbl)
                                    .min_size(egui::vec2(0.0, theme::CONTROL_H)))
                                    .on_disabled_hover_text("Wait for the current install to finish")
                            } else {
                                ui.primary_button(lbl)
                            };
                            if resp.clicked() {
                                view.consent = Some((target.id().to_string(), false));
                            }
                        }
                    }
                    if let Some(r) = recipe {
                        if ui.add(egui::Button::new(format!("{}  Save script…", icon::TERMINAL_WINDOW))
                                .min_size(egui::vec2(0.0, theme::CONTROL_H)))
                            .on_hover_text("Save this model's conversion script and copy the command to clipboard")
                            .clicked()
                        {
                            if let Some(dir) = rfd::FileDialog::new()
                                .set_title("Save converter script into…")
                                .pick_folder()
                            {
                                s.note = Some(save_single_converter(ui.ctx(), r, &dir));
                            }
                        }
                    }

                    if let EntryStatus::InstalledDirect { recipe: dr, manifest_path } = &entry.status {
                        let busy_now = running.is_some() || s.bg_action.is_some();
                        if ui.add_enabled(!busy_now,
                                egui::Button::new(format!("{}  Verify integrity", icon::SHIELD_CHECK))
                                    .min_size(egui::vec2(0.0, theme::CONTROL_H)))
                            .on_hover_text("Re-hash installed weights against the catalog's SHA-256 checksums")
                            .clicked()
                        {
                            s.bg_action = Some((
                                format!("Verifying {}…", entry.name),
                                spawn_verify_direct((**dr).clone(), manifest_path.clone(), ui.ctx()),
                            ));
                        }
                    }

                    if entry.status.removable()
                        && ui.add(egui::Button::new("Remove")
                            .min_size(egui::vec2(0.0, theme::CONTROL_H)))
                            .on_hover_text("Delete this model from your user models folder")
                            .clicked()
                    {
                        view.confirm_remove = Some(entry.id.clone());
                    }
                });
            }

            // Post-install feedback for this model.
            if entry.status.install_kind().is_some() {
                if let Some((_, res)) = s.results.iter().find(|(id, _)| *id == entry.id) {
                    match res {
                        Ok(_) => {
                            let hint = if has_doc {
                                "Installed and ready — click Use now to score your open recording."
                            } else {
                                "Installed and ready — click Open recording… to load a file and run it."
                            };
                            ui.label(egui::RichText::new(format!("{}  {hint}", icon::CHECK_CIRCLE))
                                .size(theme::text::SMALL).color(theme::success()));
                        }
                        Err(InstallError::Cancelled) => {
                            ui.label(egui::RichText::new("Install cancelled.")
                                .size(theme::text::SMALL).color(theme::text_muted()));
                        }
                        Err(e) => {
                            ui.label(egui::RichText::new(format!("{}  {e}", icon::WARNING_CIRCLE))
                                .size(theme::text::SMALL).color(theme::error()));
                        }
                    }
                }
            }

            // ── Compatibility with open recording ─────────────────────────────
            if let Some(c) = &compat {
                theme::card(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(egui::RichText::new("CURRENT RECORDING")
                        .size(theme::text::MICRO).strong().color(theme::text_faint()));
                    ui.add_space(theme::space::XS);
                    match c {
                        CompatVerdict::Exact => {
                            ui.label(egui::RichText::new(format!("{}  Fits exactly", icon::CHECK_CIRCLE))
                                .size(theme::text::SMALL).color(theme::success()));
                        }
                        CompatVerdict::Adapted(items) => {
                            ui.label(egui::RichText::new(format!(
                                    "{}  Fits ({} automatic adaptation{})",
                                    icon::CHECK_CIRCLE, items.len(),
                                    if items.len() == 1 { "" } else { "s" }))
                                .size(theme::text::SMALL).color(theme::warn()));
                            for a in items {
                                ui.label(egui::RichText::new(format!("· {a}"))
                                    .size(theme::text::SMALL).color(theme::text_muted()));
                            }
                        }
                        CompatVerdict::Failed(reason) => {
                            ui.label(egui::RichText::new(format!("{}  {reason}", icon::WARNING_CIRCLE))
                                .size(theme::text::SMALL).color(theme::error()));
                            ui.label(egui::RichText::new(
                                    "Tip: open in the Model pane to remap, retype, or scale channels with a DatasetProfile.")
                                .size(theme::text::SMALL).color(theme::text_muted()));
                        }
                        CompatVerdict::LikelyFits => {
                            ui.label(egui::RichText::new(format!(
                                    "{}  Required modalities present (estimated — install to verify exact contract)",
                                    icon::CHECK))
                                .size(theme::text::SMALL).color(theme::success()));
                        }
                        CompatVerdict::LikelyMissing(kinds) => {
                            let names: Vec<&str> = kinds.iter().map(|&k| modality_label(k)).collect();
                            ui.label(egui::RichText::new(format!(
                                    "{}  Recording appears to lack: {} (estimated)",
                                    icon::WARNING, names.join(", ")))
                                .size(theme::text::SMALL).color(theme::warn()));
                        }
                    }
                });
            }

            // ── Output visual showcase card ──────────────────────────────────
            let (vkind, vtag) = visual_kind_for(&entry);
            theme::card(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(
                    egui::RichText::new("OUTPUT PREVIEW  ·  WHAT THIS MODEL ADDS TO YOUR PLOT")
                        .size(theme::text::MICRO)
                        .strong()
                        .color(theme::text_faint()),
                );
                ui.add_space(theme::space::SM);
                model_visuals::paint_model_preview_tagged(ui, vkind, 108.0, true, vtag);
                ui.add_space(theme::space::SM);
                ui.add(
                    egui::Label::new(
                        egui::RichText::new(model_visuals::output_caption(vkind))
                            .size(theme::text::SMALL)
                            .color(theme::text_muted()),
                    )
                    .wrap(),
                );
            });

            // ── Requirements card ─────────────────────────────────────────────
            theme::card(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(egui::RichText::new("REQUIREMENTS")
                    .size(theme::text::MICRO).strong().color(theme::text_faint()));
                ui.add_space(theme::space::XS);
                egui::Grid::new(ui.id().with("ml_req_grid"))
                    .num_columns(2)
                    .spacing([theme::space::XL, theme::space::GAP])
                    .show(ui, |ui| {
                        kv_row(ui, "Task", entry.category.label());
                        if let Some(hz) = entry.sfreq_hz {
                            kv_row(ui, "Sample rate", &format!("{hz} Hz"));
                        }
                        if let Some(win) = entry.window_s {
                            let val = match entry.span_s {
                                Some(sp) => format!("{win} s window (emits every {sp} s)"),
                                None     => format!("{win} s window"),
                            };
                            kv_row(ui, "Window", &val);
                        }
                        if !entry.channels_summary.is_empty() {
                            kv_row(ui, "Channels", &entry.channels_summary);
                        }
                        if !entry.labels.is_empty() {
                            kv_row(ui, "Classes", &entry.labels.join(", "));
                        }
                        if let Some(n) = entry.stage_count {
                            kv_row(ui, "Pipeline", &format!("{n} ONNX stage{}", if n == 1 { "" } else { "s" }));
                        }
                        if let Some(b) = entry.disk_bytes {
                            kv_row(ui, "Model size", &fmt_bytes(b));
                        }
                        if let Some(r) = recipe {
                            if !entry.status.is_ready() {
                                kv_row(ui, "First install", &format!(
                                    "≈{:.1} GB temp tools, ~{} min",
                                    r.approx.disk_mb as f32 / 1000.0, r.approx.minutes));
                            }
                        }
                    });
            });

            // ── About & provenance card ───────────────────────────────────────
            theme::card(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(egui::RichText::new("ABOUT & PROVENANCE")
                    .size(theme::text::MICRO).strong().color(theme::text_faint()));
                ui.add_space(theme::space::XS);
                if let Some(notes) = &entry.notes {
                    ui.label(egui::RichText::new(notes)
                        .size(theme::text::SMALL).color(theme::text_primary()));
                    ui.add_space(theme::space::XS);
                }
                ui.horizontal_wrapped(|ui| {
                    ui.label(egui::RichText::new("Licence:").size(theme::text::SMALL).color(theme::text_faint()));
                    if let Some(url) = &entry.license_url {
                        ui.hyperlink_to(egui::RichText::new(&entry.license_name).size(theme::text::SMALL), url);
                    } else {
                        ui.label(egui::RichText::new(&entry.license_name)
                            .size(theme::text::SMALL).color(theme::text_muted()));
                    }
                });
                if let Some(src_lbl) = &entry.source_label {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(egui::RichText::new("Source:").size(theme::text::SMALL).color(theme::text_faint()));
                        if let Some(url) = &entry.source_url {
                            ui.hyperlink_to(
                                egui::RichText::new(format!("{}  {src_lbl}", icon::LINK)).size(theme::text::SMALL),
                                url,
                            );
                        } else {
                            ui.label(egui::RichText::new(src_lbl)
                                .size(theme::text::SMALL).color(theme::text_muted()));
                        }
                    });
                }
                if let Some(err) = entry.parity_err {
                    ui.label(egui::RichText::new(format!("Verified parity vs PyTorch: max |Δ| = {err:.2e}"))
                        .num().size(theme::text::SMALL).color(theme::text_muted()));
                }
                if let Some(attr) = &entry.attribution {
                    ui.add_space(theme::space::XS);
                    ui.label(egui::RichText::new(attr)
                        .size(theme::text::SMALL).color(theme::text_faint()));
                }
                if let Some(p) = entry.status.manifest_path() {
                    ui.add_space(theme::space::XS);
                    ui.label(egui::RichText::new(format!("Path: {}", p.display()))
                        .size(theme::text::MICRO).color(theme::text_faint()));
                }
            });
        });

    start_req
}

fn paint_compat_dot(ui: &mut egui::Ui, col: egui::Color32, tip: &str) {
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(10.0, 14.0), egui::Sense::hover());
    ui.painter().circle_filled(rect.center(), 3.5, col);
    resp.on_hover_text(tip);
}

fn kv_row(ui: &mut egui::Ui, k: &str, v: &str) {
    ui.label(egui::RichText::new(k).size(theme::text::SMALL).color(theme::text_faint()));
    ui.label(egui::RichText::new(v).size(theme::text::SMALL).color(theme::text_primary()));
    ui.end_row();
}

#[derive(PartialEq, Eq)]
enum ConsentAction { None, Back, Install }

fn consent_view(ui: &mut egui::Ui, target: &InstallTarget, ticked: &mut bool) -> ConsentAction {
    let mut action = ConsentAction::None;
    let attr = target.attribution();
    if !attr.is_empty() {
        ui.label(egui::RichText::new(attr).size(theme::text::SMALL).color(theme::text_muted()));
    }
    ui.horizontal_wrapped(|ui| {
        ui.label(egui::RichText::new("Licence:").size(theme::text::SMALL).color(theme::text_faint()));
        let lic_url = target.licence_url();
        if !lic_url.is_empty() {
            ui.hyperlink_to(egui::RichText::new(target.licence_name()).size(theme::text::SMALL), lic_url);
        } else {
            ui.label(egui::RichText::new(target.licence_name()).size(theme::text::SMALL).color(theme::text_primary()));
        }
        if let Some(bytes) = target.download_bytes() {
            ui.label(egui::RichText::new(format!("· Download: {}", fmt_bytes(bytes)))
                .size(theme::text::SMALL).color(theme::text_muted()));
        }
    });
    let restricted = !target.commercial_ok();
    if restricted {
        ui.label(egui::RichText::new(
            "Non-commercial use only. You may not use this model, or results produced with it, \
             in any commercial activity.")
            .size(theme::text::SMALL).strong().color(theme::warn()));
        ui.checkbox(ticked, egui::RichText::new("I will use this model only for non-commercial purposes")
            .size(theme::text::SMALL));
    }
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = theme::space::MD;
        ui.spacing_mut().button_padding = egui::vec2(12.0, 5.0);
        let ok = !restricted || *ticked;
        let resp = if ok {
            ui.primary_button(format!("{}  Install", icon::DOWNLOAD_SIMPLE))
        } else {
            ui.add_enabled(false, egui::Button::new(format!("{}  Install", icon::DOWNLOAD_SIMPLE))
                .min_size(egui::vec2(0.0, theme::CONTROL_H)))
                .on_disabled_hover_text("Tick the box to accept the licence")
        };
        if resp.clicked() { action = ConsentAction::Install; }
        if ui.add(egui::Button::new("Back").min_size(egui::vec2(0.0, theme::CONTROL_H))).clicked() {
            action = ConsentAction::Back;
        }
    });
    action
}

fn progress_view(ui: &mut egui::Ui, install_kind: catalog::InstallKind, p: &InstallProgress) {
    let current = p.step();
    let steps: &[Step] = match install_kind {
        catalog::InstallKind::DirectOnnx   => &Step::DIRECT,
        catalog::InstallKind::LocalConvert => &Step::ALL,
    };
    for &step in steps {
        let (glyph, col) = if (step as u8) < (current as u8) { (icon::CHECK, theme::success()) }
                           else if step == current         { (icon::CIRCLE_NOTCH, theme::accent()) }
                           else                             { (icon::CIRCLE, theme::text_faint()) };
        ui.label(egui::RichText::new(format!("{glyph}  {}", step.label())).size(theme::text::SMALL)
            .color(if step == current { theme::text_primary() } else { col }));
    }
    ui.add(egui::ProgressBar::new(p.fraction()).show_percentage());
    let detail = p.detail();
    if !detail.is_empty() {
        ui.label(egui::RichText::new(detail).size(theme::text::SMALL).color(theme::text_muted()));
    }
    if ui.add(egui::Button::new("Cancel").min_size(egui::vec2(0.0, theme::CONTROL_H))).clicked() {
        p.cancel();
    }
}

/// Write ONE recipe's converter + lock into `dir` and copy its command to the clipboard.
fn save_single_converter(ctx: &egui::Context, r: &'static InstallRecipe, dir: &Path) -> (bool, String) {
    let models = crate::paths::user_models_dir().unwrap_or_else(|| PathBuf::from("<models dir>"));
    let script = dir.join(format!("export_{}.py", r.id));
    let lock   = dir.join(format!("export_{}.py.lock", r.id));
    if let Err(e) = std::fs::write(&script, r.converter.script)
        .and_then(|()| std::fs::write(&lock, r.converter.lock))
    {
        return (false, format!("Could not save converter: {e}"));
    }
    let cmd = install::manual_command(r, &script, &models);
    ctx.output_mut(|o| o.copied_text = cmd);
    (true, format!("Saved export_{}.py to {} — command copied to clipboard.", r.id, dir.display()))
}

const FILTER_MODALITIES: &[ChannelKind] = &[
    ChannelKind::Eeg, ChannelKind::Eog, ChannelKind::Ecg, ChannelKind::Emg,
    ChannelKind::Resp, ChannelKind::Spo2, ChannelKind::Ppg, ChannelKind::Eda,
    ChannelKind::Accel, ChannelKind::Audio,
];

fn modality_label(k: ChannelKind) -> &'static str {
    match k {
        ChannelKind::Eeg   => "EEG",
        ChannelKind::Eog   => "EOG",
        ChannelKind::Ecg   => "ECG",
        ChannelKind::Emg   => "EMG",
        ChannelKind::Resp  => "Resp",
        ChannelKind::Spo2  => "SpO2",
        ChannelKind::Snore => "Snore",
        ChannelKind::Temp  => "Temp",
        ChannelKind::Ppg   => "PPG",
        ChannelKind::Eda   => "EDA",
        ChannelKind::Accel => "Accel",
        ChannelKind::Gyro  => "Gyro",
        ChannelKind::Mag   => "Mag",
        ChannelKind::Audio => "Audio",
        _                  => "Other",
    }
}

fn format_modalities_short(mods: &[ChannelKind]) -> String {
    if mods.is_empty() { return "—".into(); }
    let has_psg = mods.contains(&ChannelKind::Eeg)
        && mods.contains(&ChannelKind::Resp)
        && mods.contains(&ChannelKind::Ecg);
    if has_psg { return "PSG".into(); }
    if mods.len() <= 3 {
        mods.iter().map(|&k| modality_label(k)).collect::<Vec<_>>().join("/")
    } else {
        format!("{}/+{}", modality_label(mods[0]), mods.len() - 1)
    }
}

fn fmt_bytes(b: u64) -> String {
    const K: f64 = 1024.0;
    let v = b as f64;
    if      v >= K * K * K { format!("{:.1} GiB", v / (K * K * K)) }
    else if v >= K * K     { format!("{:.1} MiB", v / (K * K)) }
    else if v >= K         { format!("{:.0} KiB", v / K) }
    else                   { format!("{b} B") }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::infer::manifest::{ChannelSelect, GroupSpec, InputSpec, OnMissing, OutputSpec, MANIFEST_VERSION};

    fn dummy_dry(names: &[&str], kinds: &[ChannelKind]) -> DryChannels {
        DryChannels {
            names:           names.iter().map(|s| (*s).to_string()).collect(),
            kinds:           kinds.to_vec(),
            units:           vec!["uV".into(); names.len()],
            unit_declared:   vec![true; names.len()],
            positions:       vec![None; names.len()],
            source_indices:  (0..names.len()).map(Some).collect(),
            sfreq:           200.0,
            n_samples:       4000,
            normalize:       crate::dsp::Normalize::Off,
            normalize_scope: crate::dsp::FilterScope::All,
            normalize_clamp: None,
            resampled:       false,
            resample_method: None,
            hidden_count:    0,
            reference:       crate::profile::ReferenceKind::Unknown,
            provenance:      crate::infer::SignalProvenance::default(),
        }
    }

    fn dummy_entry(id: &str, name: &str, cat: TaskCategory, mods: &[ChannelKind],
                   commercial_ok: bool, ready: bool, manifest: Option<ModelManifest>) -> LibraryEntry {
        LibraryEntry {
            id: id.into(), dir_name: id.into(), name: name.into(),
            summary: "test model".into(), category: cat, modalities: mods.to_vec(),
            status: if ready {
                EntryStatus::LocalZoo { manifest_path: PathBuf::from("m.json") }
            } else {
                EntryStatus::AvailableRecipe { recipe: &catalog::SLEEPFM }
            },
            manifest,
            license_name: if commercial_ok { "MIT".into() } else { "CC BY-NC 4.0".into() },
            license_url: None, commercial_ok, attribution: None, source_url: None,
            source_label: None, sfreq_hz: Some(200.0), window_s: Some(10.0), span_s: None,
            labels: vec!["normal".into(), "seizure".into()],
            channels_summary: "eeg".into(), stage_count: Some(1), notes: None,
            disk_bytes: None, parity_err: None, is_python_backend: false,
            update_available: false,
        }
    }

    #[test]
    fn filter_matches_query_scope_category_modality_licence_and_compat() {
        let biot = dummy_entry("biot", "BIOT Seizure", TaskCategory::Seizure,
                               &[ChannelKind::Eeg], true, true, None);
        let mut sleep = dummy_entry("sleepfm", "SleepFM Staging", TaskCategory::Sleep,
                                    &[ChannelKind::Eeg, ChannelKind::Resp], false, false, None);
        sleep.labels = vec!["Wake".into(), "N1".into(), "REM".into()];

        let mut f = LibraryFilter::default();
        assert!(!f.is_active());
        assert!(f.matches(&biot, None) && f.matches(&sleep, None));

        f.query = "seizure".into();
        assert!(f.matches(&biot, None) && !f.matches(&sleep, None));
        f.query = "rem".into();
        assert!(!f.matches(&biot, None) && f.matches(&sleep, None));
        f.clear();

        f.scope = ScopeFilter::Ready;
        assert!(f.matches(&biot, None) && !f.matches(&sleep, None));
        f.scope = ScopeFilter::Available;
        assert!(!f.matches(&biot, None) && f.matches(&sleep, None));
        f.clear();

        f.category = Some(TaskCategory::Sleep);
        assert!(!f.matches(&biot, None) && f.matches(&sleep, None));
        f.clear();

        f.modality = Some(ChannelKind::Resp);
        assert!(!f.matches(&biot, None) && f.matches(&sleep, None));
        f.clear();

        f.licence = LicenceFilter::CommercialOk;
        assert!(f.matches(&biot, None) && !f.matches(&sleep, None));
        f.licence = LicenceFilter::NonCommercial;
        assert!(!f.matches(&biot, None) && f.matches(&sleep, None));
        f.clear();

        f.only_compatible = true;
        assert!(f.matches(&biot, Some(&CompatVerdict::Exact)));
        assert!(f.matches(&biot, Some(&CompatVerdict::LikelyFits)));
        assert!(!f.matches(&biot, Some(&CompatVerdict::Failed("missing".into()))));
        assert!(!f.matches(&biot, Some(&CompatVerdict::LikelyMissing(vec![ChannelKind::Resp]))));
    }

    #[test]
    fn evaluate_compat_checks_manifest_and_preinstall_modalities() {
        let m = ModelManifest {
            version: MANIFEST_VERSION,
            name:    "tiny".into(),
            input:   InputSpec { sfreq_hz: 200.0, window_s: 10.0, hop_s: 10.0,
                                 normalize: crate::dsp::Normalize::Off, ..InputSpec::default() },
            groups:  vec![GroupSpec {
                name: "eeg".into(), count: Some(1),
                select: ChannelSelect::Names { names: vec!["Fp1".into()] },
                on_missing: OnMissing::Error, input_name: String::new(), optional: false,
            }],
            stages: Vec::new(),
            output: OutputSpec { kind: OutputKind::Logits, dim: 2,
                                 labels: vec!["a".into(), "b".into()], ..OutputSpec::default() },
            ..ModelManifest::default()
        };
        let with_m = dummy_entry("m", "Tiny", TaskCategory::Other, &[ChannelKind::Eeg], true, true, Some(m));
        let dry_ok  = dummy_dry(&["Fp1"], &[ChannelKind::Eeg]);
        let dry_bad = dummy_dry(&["O1"],  &[ChannelKind::Eeg]);
        assert_eq!(evaluate_compat(&with_m, &dry_ok), CompatVerdict::Exact);
        assert!(matches!(evaluate_compat(&with_m, &dry_bad), CompatVerdict::Failed(_)));

        let avail = dummy_entry("sleepfm", "SleepFM", TaskCategory::Sleep,
                                &[ChannelKind::Eeg, ChannelKind::Resp], false, false, None);
        let dry_psg = dummy_dry(&["C3", "Airflow"], &[ChannelKind::Eeg, ChannelKind::Resp]);
        assert_eq!(evaluate_compat(&avail, &dry_psg), CompatVerdict::LikelyFits);
        assert_eq!(evaluate_compat(&avail, &dry_ok), CompatVerdict::LikelyMissing(vec![ChannelKind::Resp]));
    }

    #[test]
    fn smart_search_handles_multi_token_punctuation_synonyms_typos_and_ranking() {
        let mut biot = dummy_entry("biot-chbmit", "BIOT — CHB-MIT Seizure", TaskCategory::Seizure,
                                   &[ChannelKind::Eeg], true, true, None);
        biot.summary = "Seizure detection on scalp EEG".into();
        let mut cbra = dummy_entry("cbramod-base", "CBraMod — EEG Foundation", TaskCategory::Foundation,
                                   &[ChannelKind::Eeg], true, false, None);
        cbra.summary = "Arbitrary-montage 200 Hz EEG foundation embeddings".into();
        cbra.labels.clear();
        let mut sleep = dummy_entry("sleepfm", "SleepFM Staging", TaskCategory::Sleep,
                                    &[ChannelKind::Eeg, ChannelKind::Resp, ChannelKind::Ecg], false, false, None);
        sleep.labels = vec!["Wake".into(), "N1".into(), "REM".into()];

        let mut f = LibraryFilter::default();

        // Multi-token AND across different fields.
        f.query = "eeg foundation".into();
        assert!(f.matches(&cbra, None) && !f.matches(&biot, None) && !f.matches(&sleep, None));

        f.query = "mit seizure".into();
        assert!(f.matches(&biot, None) && !f.matches(&cbra, None));

        // Punctuation-insensitive compact match.
        f.query = "chbmit".into();
        assert!(f.matches(&biot, None) && !f.matches(&cbra, None));

        // Domain synonyms.
        f.query = "epilepsy".into();
        assert!(f.matches(&biot, None) && !f.matches(&sleep, None));

        f.query = "embedding probe".into();
        assert!(f.matches(&cbra, None) && !f.matches(&biot, None));

        f.query = "hypnogram psg".into();
        assert!(f.matches(&sleep, None) && !f.matches(&biot, None));

        // Typo tolerance (transposition / 1-char edit) and ordered subsequence.
        f.query = "cbramdo".into();
        assert!(f.matches(&cbra, None) && !f.matches(&biot, None));

        f.query = "slpefm".into();
        assert!(f.matches(&sleep, None) && !f.matches(&cbra, None));

        f.query = "cbm".into();
        assert!(f.matches(&cbra, None));

        // Relevance ranking: primary name match outranks tertiary/synonym match.
        f.query = "cbramod".into();
        let sc_cbra = f.query_score(&cbra).unwrap_or(0);
        assert!(sc_cbra >= 80, "expected strong primary match score, got {sc_cbra}");
    }

    #[test]
    fn reload_entries_does_not_mark_state_initialized() {
        let mut s = SharedState::default();
        assert!(!s.initialized);
        reload_entries(&mut s);
        assert!(!s.initialized, "reload_entries must not bypass ensure_initialized()");
        assert_eq!(s.catalog_gen, 1);
    }

    #[test]
    fn visual_kind_maps_curated_models_and_category_fallbacks() {
        let biot = dummy_entry("biot-chbmit", "BIOT — seizure detection", TaskCategory::Seizure,
                               &[ChannelKind::Eeg], true, true, None);
        let chbmit = dummy_entry("chbmit", "CHB-MIT detector", TaskCategory::Seizure,
                                 &[ChannelKind::Eeg], true, true, None);
        let cbramod = dummy_entry("cbramod-base", "CBraMod", TaskCategory::Foundation,
                                  &[ChannelKind::Eeg], true, true, None);
        let labram = dummy_entry("labram-base", "LaBraM", TaskCategory::Foundation,
                                 &[ChannelKind::Eeg], true, true, None);
        let ubrain = dummy_entry("universal-brain-xtiny", "Universal Brain (xtiny)", TaskCategory::Foundation,
                                 &[ChannelKind::Eeg], false, true, None);
        let sleepfm = dummy_entry("sleepfm", "SleepFM-clinical", TaskCategory::Sleep,
                                  &[ChannelKind::Eeg], false, false, None);

        assert_eq!(visual_kind_for(&biot), (ModelVisualKind::BiotBipolar16, None));
        assert_eq!(visual_kind_for(&chbmit), (ModelVisualKind::BiotBipolar16, None));
        assert_eq!(visual_kind_for(&cbramod), (ModelVisualKind::CbramodEeg, None));
        assert_eq!(visual_kind_for(&labram), (ModelVisualKind::LabramEeg, None));
        assert_eq!(visual_kind_for(&ubrain), (ModelVisualKind::UniversalBrainEeg, None));
        assert_eq!(visual_kind_for(&sleepfm), (ModelVisualKind::SleepFmPsg, None));

        let art = dummy_entry("custom-art", "Blink Clean", TaskCategory::Artifacts,
                              &[ChannelKind::Eeg], true, true, None);
        let erp = dummy_entry("custom-erp", "P300 Oddball", TaskCategory::Erp,
                              &[ChannelKind::Eeg], true, true, None);
        let bci = dummy_entry("custom-bci", "Motor Imagery", TaskCategory::Bci,
                              &[ChannelKind::Eeg], true, true, None);
        let path = dummy_entry("custom-path", "TUH Abnormal", TaskCategory::Pathology,
                               &[ChannelKind::Eeg], true, true, None);
        let mut py_other = dummy_entry("custom-py", "My Custom Model", TaskCategory::Other,
                                       &[ChannelKind::Eeg], true, true, None);
        py_other.is_python_backend = true;

        assert_eq!(visual_kind_for(&art), (ModelVisualKind::ArtifactDetection, None));
        assert_eq!(visual_kind_for(&erp), (ModelVisualKind::ErpWaveform, None));
        assert_eq!(visual_kind_for(&bci), (ModelVisualKind::BciMotorImagery, None));
        assert_eq!(visual_kind_for(&path), (ModelVisualKind::PathologyScore, None));
        assert_eq!(visual_kind_for(&py_other), (ModelVisualKind::GenericBiosignal, Some("Python model")));
    }
}
