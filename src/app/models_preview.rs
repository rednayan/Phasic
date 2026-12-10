//! Interactive AI Models ready-check & discovery pane for default (non-`onnx`) builds.
//!
//! Never shows startup popups or paywalls. When the user opens **AI Models** from the welcome
//! screen, toolbar, BIDS sidebar, or a script hand-off, this pane runs a live zero-decode
//! compatibility check against their currently open recording (and open BIDS dataset),
//! renders a Phasic-native visual gallery + Master–Detail inspector with painted scientific
//! output previews, and presents both the signed ready-to-run download
//! (`https://phasicapp.com/download`) and the free Apache-2.0 self-build command
//! (`cargo run --release --features onnx`).

use std::collections::{BTreeSet, HashSet};

use eframe::egui;
use egui_phosphor::regular as icon;

use crate::signal::ChannelKind;
use crate::ui::theme::{self, UiExt as _};

use super::document::Document;
use super::DocId;

pub(crate) const DOWNLOAD_URL: &str = "https://phasicapp.com/download";
pub(crate) const MANUAL_URL: &str = "https://phasicapp.com/manual/models/";
pub(crate) const BUILD_CMD: &str = "cargo run --release --features onnx";

/// Canonical 16 TCP AR bipolar pairs expected by BIOT (CHB-MIT).
const BIOT_PAIRS: &[(&str, &str)] = &[
    ("FP1", "F7"), ("F7", "T7"), ("T7", "P7"), ("P7", "O1"),
    ("FP2", "F8"), ("F8", "T8"), ("T8", "P8"), ("P8", "O2"),
    ("FP1", "F3"), ("F3", "C3"), ("C3", "P3"), ("P3", "O1"),
    ("FP2", "F4"), ("F4", "C4"), ("C4", "P4"), ("P4", "O2"),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PreviewKind {
    BiotBipolar16,
    CbramodEeg,
    LabramEeg,
    UniversalBrainEeg,
    SleepFmPsg,
}

pub(crate) struct PreviewModelSpec {
    pub id:             &'static str,
    pub short_name:     &'static str,
    pub name:           &'static str,
    pub category:       &'static str,
    pub modality:       &'static str,
    pub task:           &'static str,
    pub channels_spec:  &'static str,
    pub pipeline_spec:  &'static str,
    pub output_summary: &'static str,
    pub sfreq_hz:       f32,
    pub window_s:       f64,
    pub hop_s:          f64,
    pub size_mb:        u32,
    pub license:        &'static str,
    pub commercial_ok:  bool,
    pub install_route:  &'static str,
    pub source_label:   &'static str,
    pub source_url:     &'static str,
    pub kind:           PreviewKind,
}

pub(crate) const PREVIEW_MODELS: &[PreviewModelSpec] = &[
    PreviewModelSpec {
        id:             "biot-chbmit",
        short_name:     "BIOT — Seizure Detection",
        name:           "BIOT — Seizure Detection (CHB-MIT)",
        category:       "Seizure",
        modality:       "EEG",
        task:           "Per-window seizure probability curve & detection bouts on 16-ch TCP bipolar EEG",
        channels_spec:  "16-ch TCP AR bipolar (auto-derived from 10-20)",
        pipeline_spec:  "1 ONNX graph · 16 MB",
        output_summary: "Probability lane P(seizure) + threshold slider + ROC-AUC vs annotations + BIDS _events.tsv",
        sfreq_hz:       200.0,
        window_s:       10.0,
        hop_s:          10.0,
        size_mb:        16,
        license:        "MIT / ODC-By 1.0",
        commercial_ok:  true,
        install_route:  "Direct ONNX download",
        source_label:   "ycq091044/BIOT",
        source_url:     "https://github.com/ycq091044/BIOT",
        kind:           PreviewKind::BiotBipolar16,
    },
    PreviewModelSpec {
        id:             "cbramod-base",
        short_name:     "CBraMod",
        name:           "CBraMod — EEG Foundation Encoder",
        category:       "Foundation",
        modality:       "EEG",
        task:           "Arbitrary-montage 200 Hz EEG foundation embeddings for few-shot classification",
        channels_spec:  "Arbitrary montage (any scalp EEG)",
        pipeline_spec:  "Transformer encoder · 200-D · 20 MB",
        output_summary: "200-D feature fingerprint heatmap + Cosine / Ridge few-shot probes + .f32/.json export",
        sfreq_hz:       200.0,
        window_s:       4.0,
        hop_s:          4.0,
        size_mb:        20,
        license:        "MIT / BSD-3-Clause",
        commercial_ok:  true,
        install_route:  "Direct ONNX download",
        source_label:   "wjq-learning/CBraMod",
        source_url:     "https://github.com/wjq-learning/CBraMod",
        kind:           PreviewKind::CbramodEeg,
    },
    PreviewModelSpec {
        id:             "labram-base",
        short_name:     "LaBraM",
        name:           "LaBraM — EEG Foundation Encoder",
        category:       "Foundation",
        modality:       "EEG",
        task:           "10-20 / 10-10 scalp EEG foundation embeddings with channel vocabulary tokens",
        channels_spec:  "10-20 / 10-10 scalp EEG (channel vocab)",
        pipeline_spec:  "Neural tokenizer + encoder · 200-D · 23 MB",
        output_summary: "200-D feature fingerprint heatmap + Cosine / Ridge few-shot probes + .f32/.json export",
        sfreq_hz:       200.0,
        window_s:       4.0,
        hop_s:          4.0,
        size_mb:        23,
        license:        "MIT",
        commercial_ok:  true,
        install_route:  "Direct ONNX download",
        source_label:   "935963004/LaBraM",
        source_url:     "https://github.com/935963004/LaBraM",
        kind:           PreviewKind::LabramEeg,
    },
    PreviewModelSpec {
        id:             "universal-brain-xtiny",
        short_name:     "Universal Brain (xtiny)",
        name:           "Universal Brain (xtiny) — EEG Foundation Encoder",
        category:       "Foundation",
        modality:       "EEG",
        task:           "Meta's arbitrary-montage EEG encoder using Phasic's automatic 3D electrode coordinates",
        channels_spec:  "Arbitrary montage + automatic 3D coords",
        pipeline_spec:  "3D-coord encoder · 128-D · 7 MB",
        output_summary: "128-D feature fingerprint heatmap + Cosine / Ridge few-shot probes + .f32/.json export",
        sfreq_hz:       200.0,
        window_s:       8.0,
        hop_s:          4.0,
        size_mb:        7,
        license:        "CC BY-NC 4.0",
        commercial_ok:  false,
        install_route:  "Local ONNX convert (non-commercial)",
        source_label:   "facebookresearch/universal-brain",
        source_url:     "https://github.com/facebookresearch/universal-brain",
        kind:           PreviewKind::UniversalBrainEeg,
    },
    PreviewModelSpec {
        id:             "sleepfm",
        short_name:     "SleepFM-clinical",
        name:           "SleepFM-clinical — Sleep Staging",
        category:       "Sleep",
        modality:       "PSG",
        task:           "5-stage sleep hypnogram (Wake, N1, N2, N3, REM) from EEG-only or full PSG",
        channels_spec:  "EEG/EOG (BAS) + optional RESP, ECG, EMG",
        pipeline_spec:  "2-stage ONNX (encoder + staging) · 41 MB",
        output_summary: "Hypnogram + probability ribbon + sleep-architecture metrics + BIDS _events.tsv export",
        sfreq_hz:       128.0,
        window_s:       300.0,
        hop_s:          300.0,
        size_mb:        41,
        license:        "CC BY-NC 4.0",
        commercial_ok:  false,
        install_route:  "Local ONNX convert (non-commercial)",
        source_label:   "zou-group/sleepfm-clinical",
        source_url:     "https://github.com/zou-group/sleepfm-clinical",
        kind:           PreviewKind::SleepFmPsg,
    },
];

/// Zero-decode summary of an open recording used for live compatibility checks.
#[derive(Clone, Debug)]
pub(crate) struct RecordingSummary {
    pub name:                   String,
    pub sfreq_hz:               f32,
    pub duration_s:             f64,
    pub n_channels:             usize,
    pub is_live:                bool,
    pub n_eeg:                  usize,
    pub n_eog:                  usize,
    pub n_ecg:                  usize,
    pub n_emg:                  usize,
    pub n_resp:                 usize,
    pub n_placed_eeg:           usize,
    pub biot_native_pairs:      usize,
    pub biot_derivable_pairs:   usize,
    pub annotation_classes:     Vec<String>,
}

/// Summary of an open BIDS dataset for batch-scoring readiness preview.
#[derive(Clone, Debug)]
pub(crate) struct BidsSummary {
    pub name:       String,
    pub subjects:   usize,
    pub recordings: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum CompatVerdict {
    Ready {
        windows:   usize,
        summary:   String,
        auto_prep: Vec<String>,
    },
    NeedsData {
        reason: String,
    },
}

/// Normalize a 10-20/10-10 channel label (stripping `EEG ` prefix, reference suffix, trailing
/// dots, and mapping legacy T3/T4/T5/T6 aliases to T7/T8/P7/P8).
fn norm_label(raw: &str) -> String {
    let mut s = raw.trim().to_ascii_uppercase();
    for pfx in ["EEG ", "EEG-", "EEG_"] {
        if let Some(rest) = s.strip_prefix(pfx) {
            s = rest.trim().to_string();
        }
    }
    let s = s.trim_end_matches('.');
    match s {
        "T3" => "T7".into(),
        "T4" => "T8".into(),
        "T5" => "P7".into(),
        "T6" => "P8".into(),
        other => other.to_string(),
    }
}

fn count_biot_pairs(ch_names: &[String]) -> (usize, usize) {
    let mut monopolar: HashSet<String> = HashSet::new();
    let mut bipolar: HashSet<(String, String)> = HashSet::new();

    for raw in ch_names {
        let cleaned = raw.trim().to_ascii_uppercase();
        let cleaned = cleaned
            .strip_prefix("EEG ")
            .or_else(|| cleaned.strip_prefix("EEG-"))
            .or_else(|| cleaned.strip_prefix("EEG_"))
            .unwrap_or(&cleaned)
            .trim();
        if let Some((a, b)) = cleaned.split_once('-') {
            let na = norm_label(a);
            let nb = norm_label(b);
            if !na.is_empty() && !nb.is_empty() {
                bipolar.insert((na.clone(), nb.clone()));
                if matches!(nb.as_str(), "REF" | "AVG" | "CAR" | "A1" | "A2" | "M1" | "M2" | "LE") {
                    monopolar.insert(na);
                }
            }
        } else {
            let n = norm_label(cleaned);
            if !n.is_empty() {
                monopolar.insert(n);
            }
        }
    }

    let mut native = 0usize;
    let mut derivable = 0usize;
    for &(a, b) in BIOT_PAIRS {
        if bipolar.contains(&(a.into(), b.into())) {
            native += 1;
            derivable += 1;
        } else if monopolar.contains(a) && monopolar.contains(b) {
            derivable += 1;
        }
    }
    (native, derivable)
}

impl RecordingSummary {
    pub(crate) fn from_document(doc: &Document) -> Option<Self> {
        let src = doc.source.as_ref()?;
        let ch_names = src.channel_names();
        let n_channels = ch_names.len();
        let mut n_eeg = 0usize;
        let mut n_eog = 0usize;
        let mut n_ecg = 0usize;
        let mut n_emg = 0usize;
        let mut n_resp = 0usize;
        let mut eeg_names: Vec<String> = Vec::new();

        for (i, name) in ch_names.iter().enumerate() {
            let kind = doc
                .ch_meta
                .get(i)
                .map(|m| m.kind)
                .unwrap_or(ChannelKind::Eeg);
            match kind {
                ChannelKind::Eeg  => { n_eeg += 1; eeg_names.push(name.clone()); }
                ChannelKind::Eog  => n_eog += 1,
                ChannelKind::Ecg  => n_ecg += 1,
                ChannelKind::Emg  => n_emg += 1,
                ChannelKind::Resp => n_resp += 1,
                _ => {}
            }
        }
        let placement = crate::topo::place(&eeg_names);
        let n_placed_eeg = placement.placed.len();
        let (biot_native_pairs, biot_derivable_pairs) = count_biot_pairs(&eeg_names);

        let mut classes: BTreeSet<String> = BTreeSet::new();
        for ann in &doc.edits.annotations {
            let t = ann.text.trim();
            if !t.is_empty() && !t.to_ascii_uppercase().starts_with("BAD") {
                classes.insert(t.to_string());
            }
        }

        Some(Self {
            name: doc.file_name.clone().unwrap_or_else(|| "Recording".into()),
            sfreq_hz: src.sfreq(),
            duration_s: src.duration_s(),
            n_channels,
            is_live: doc.is_live(),
            n_eeg,
            n_eog,
            n_ecg,
            n_emg,
            n_resp,
            n_placed_eeg,
            biot_native_pairs,
            biot_derivable_pairs,
            annotation_classes: classes.into_iter().collect(),
        })
    }
}

fn count_windows(duration_s: f64, window_s: f64, hop_s: f64) -> usize {
    if !duration_s.is_finite() || duration_s < window_s || window_s <= 0.0 || hop_s <= 0.0 {
        return 0;
    }
    (((duration_s - window_s) / hop_s).floor() as usize) + 1
}

fn fmt_dur(sec: f64) -> String {
    let s = sec.max(0.0).round() as u64;
    if s >= 3600 {
        format!("{}:{:02}:{:02}", s / 3600, (s % 3600) / 60, s % 60)
    } else {
        format!("{}:{:02}", s / 60, s % 60)
    }
}

pub(crate) fn assess_model(spec: &PreviewModelSpec, rec: &RecordingSummary) -> CompatVerdict {
    if rec.is_live {
        return CompatVerdict::NeedsData {
            reason: "Live stream — stop & record to run offline models".into(),
        };
    }

    let windows = count_windows(rec.duration_s, spec.window_s, spec.hop_s);
    if windows == 0 {
        return CompatVerdict::NeedsData {
            reason: format!(
                "Recording is {} (needs at least {} contiguous signal)",
                fmt_dur(rec.duration_s),
                fmt_dur(spec.window_s),
            ),
        };
    }

    let mut auto_prep: Vec<String> = Vec::new();
    if (rec.sfreq_hz - spec.sfreq_hz).abs() > 0.5 {
        let verb = if rec.sfreq_hz < spec.sfreq_hz { "Auto-upsample" } else { "Resample" };
        auto_prep.push(format!("{verb} {:.0} -> {:.0} Hz", rec.sfreq_hz, spec.sfreq_hz));
    }

    match spec.kind {
        PreviewKind::BiotBipolar16 => {
            if rec.n_eeg == 0 {
                return CompatVerdict::NeedsData {
                    reason: "No scalp EEG channels found".into(),
                };
            }
            if rec.biot_derivable_pairs < 16 {
                return CompatVerdict::NeedsData {
                    reason: format!(
                        "Matched {}/16 TCP AR bipolar pairs (missing standard 10-20 electrodes)",
                        rec.biot_derivable_pairs,
                    ),
                };
            }
            if rec.biot_native_pairs < 16 {
                let derived = 16 - rec.biot_native_pairs;
                auto_prep.push(format!("Auto-derive {derived} bipolar pairs"));
            }
            CompatVerdict::Ready {
                windows,
                summary: format!("{windows} windows (10 s) · 16 bipolar EEG ch"),
                auto_prep,
            }
        }
        PreviewKind::CbramodEeg => {
            if rec.n_eeg == 0 {
                return CompatVerdict::NeedsData {
                    reason: "No scalp EEG channels found".into(),
                };
            }
            auto_prep.push("0.3-75 Hz bandpass + notch".into());
            let mut summary = format!("{windows} windows -> {windows} x 200-D embeddings ({} EEG ch)", rec.n_eeg);
            if rec.annotation_classes.len() >= 2 {
                summary.push_str(&format!(" · {} probe classes", rec.annotation_classes.len()));
            }
            CompatVerdict::Ready { windows, summary, auto_prep }
        }
        PreviewKind::LabramEeg => {
            if rec.n_placed_eeg == 0 {
                return CompatVerdict::NeedsData {
                    reason: "No standard 10-20 / 10-10 named EEG channels found".into(),
                };
            }
            auto_prep.push("0.1-75 Hz bandpass + notch".into());
            let mut summary = format!(
                "{windows} windows -> {windows} x 200-D embeddings ({}/{} 10-10 ch)",
                rec.n_placed_eeg, rec.n_eeg,
            );
            if rec.annotation_classes.len() >= 2 {
                summary.push_str(&format!(" · {} probe classes", rec.annotation_classes.len()));
            }
            CompatVerdict::Ready { windows, summary, auto_prep }
        }
        PreviewKind::UniversalBrainEeg => {
            if rec.n_eeg == 0 {
                return CompatVerdict::NeedsData {
                    reason: "No scalp EEG channels found".into(),
                };
            }
            auto_prep.push("0.1-75 Hz bandpass + Robust (+/-20)".into());
            let mut summary = format!(
                "{windows} windows -> {windows} x 128-D embeddings · {}/{} electrodes auto-placed (3D)",
                rec.n_placed_eeg, rec.n_eeg,
            );
            if rec.annotation_classes.len() >= 2 {
                summary.push_str(&format!(" · {} probe classes", rec.annotation_classes.len()));
            }
            CompatVerdict::Ready { windows, summary, auto_prep }
        }
        PreviewKind::SleepFmPsg => {
            let bas = rec.n_eeg + rec.n_eog;
            if bas == 0 {
                return CompatVerdict::NeedsData {
                    reason: "Needs at least 1 EEG or EOG channel (BAS group)".into(),
                };
            }
            let mut groups = vec![format!("BAS ({bas})")];
            if rec.n_resp > 0 { groups.push(format!("RESP ({})", rec.n_resp)); }
            if rec.n_ecg > 0 { groups.push(format!("ECG ({})", rec.n_ecg)); }
            if rec.n_emg > 0 { groups.push(format!("EMG ({})", rec.n_emg)); }
            let epochs_5s = windows * 60;
            CompatVerdict::Ready {
                windows,
                summary: format!("{epochs_5s} epochs (5 s) · {}", groups.join(" + ")),
                auto_prep,
            }
        }
    }
}

pub(crate) fn matches_filter(
    spec:            &PreviewModelSpec,
    verdict:         Option<&CompatVerdict>,
    query:           &str,
    category_filter: Option<&str>,
    fits_only:       bool,
) -> bool {
    if let Some(cat) = category_filter {
        if !spec.category.eq_ignore_ascii_case(cat) {
            return false;
        }
    }
    if fits_only && !matches!(verdict, Some(CompatVerdict::Ready { .. })) {
        return false;
    }
    let q = query.trim();
    if q.is_empty() {
        return true;
    }
    let haystack = format!(
        "{} {} {} {} {} {} {} {}",
        spec.id,
        spec.short_name,
        spec.name,
        spec.category,
        spec.modality,
        spec.task,
        spec.license,
        spec.source_label,
    )
    .to_ascii_lowercase();
    q.split_whitespace()
        .all(|tok| haystack.contains(&tok.to_ascii_lowercase()))
}

/// Persistent UI state for the non-`onnx` interactive AI Models preview tab.
pub(crate) struct ModelsPreviewView {
    pub doc:             Option<DocId>,
    pub bids_idx:        Option<usize>,
    pub copied_cmd_at:   Option<f64>,
    pub show_build_help: bool,
    pub search:          String,
    pub category_filter: Option<&'static str>,
    pub fits_only:       bool,
    pub selected_id:     Option<&'static str>,
}

impl ModelsPreviewView {
    pub(crate) fn new(doc: Option<DocId>, bids_idx: Option<usize>) -> Self {
        Self {
            doc,
            bids_idx,
            copied_cmd_at: None,
            show_build_help: false,
            search: String::new(),
            category_filter: None,
            fits_only: false,
            selected_id: None,
        }
    }
}

// ── Small painting helpers ────────────────────────────────────────────────────────────────

fn status_dot(ui: &mut egui::Ui, col: egui::Color32) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(10.0, 14.0), egui::Sense::hover());
    ui.painter().circle_filled(rect.center(), 3.5, col);
}

fn lerp_color(a: egui::Color32, b: egui::Color32, t: f32) -> egui::Color32 {
    let t = t.clamp(0.0, 1.0);
    let mix = |u: u8, v: u8| -> u8 { (u as f32 + (v as f32 - u as f32) * t).round().clamp(0.0, 255.0) as u8 };
    egui::Color32::from_rgba_unmultiplied(
        mix(a.r(), b.r()),
        mix(a.g(), b.g()),
        mix(a.b(), b.b()),
        mix(a.a(), b.a()),
    )
}

fn hero_backdrop_shapes(rect: egui::Rect, dark: bool) -> Vec<egui::Shape> {
    let wave_col = if dark {
        theme::trace().gamma_multiply(0.16)
    } else {
        theme::on_accent().gamma_multiply(0.11)
    };
    let band_col = if dark {
        theme::warn().gamma_multiply(0.07)
    } else {
        theme::on_accent().gamma_multiply(0.055)
    };

    let mut shapes = Vec::with_capacity(4);
    let band = egui::Rect::from_min_max(
        egui::pos2(rect.left() + rect.width() * 0.62, rect.top() + 1.0),
        egui::pos2(rect.left() + rect.width() * 0.80, rect.bottom() - 1.0),
    );
    shapes.push(egui::Shape::rect_filled(band, 0.0, band_col));

    let x0 = rect.left() + rect.width() * 0.34;
    let span_x = (rect.right() - x0 - 2.0).max(1.0);
    let steps = 96usize;
    for ch in 0..3 {
        let base_y = rect.top() + rect.height() * (0.24 + ch as f32 * 0.26);
        let phase = ch as f32 * 1.9;
        let pts: Vec<egui::Pos2> = (0..=steps)
            .map(|i| {
                let u = i as f32 / steps as f32;
                let burst = (-((u - 0.56) * 7.5).powi(2)).exp();
                let amp = (5.0 + 9.0 * burst) * (0.35 + 0.65 * u);
                let y = base_y
                    + ((u * 26.0 + phase).sin() * 0.65 + (u * 61.0 + phase * 1.7).sin() * 0.35)
                        * amp;
                egui::pos2(x0 + u * span_x, y.clamp(rect.top() + 3.0, rect.bottom() - 3.0))
            })
            .collect();
        shapes.push(egui::Shape::line(pts, egui::Stroke::new(1.25, wave_col)));
    }
    shapes
}

fn paint_corner_tag(p: &egui::Painter, rect: egui::Rect, text: &str) {
    let font = theme::num_font(9.5);
    let galley = p.layout_no_wrap(text.to_owned(), font, theme::text_muted());
    let pad = egui::vec2(5.0, 2.0);
    let size = galley.size() + pad * 2.0;
    let tag_rect = egui::Rect::from_min_size(
        egui::pos2(rect.right() - size.x - 5.0, rect.top() + 4.0),
        size,
    );
    p.rect(
        tag_rect,
        2.5,
        theme::panel().gamma_multiply(0.88),
        egui::Stroke::new(0.8, theme::border()),
    );
    p.galley(tag_rect.min + pad, galley, theme::text_muted());
}

fn paint_model_preview(ui: &mut egui::Ui, kind: PreviewKind, height: f32, detailed: bool) {
    let w = ui.available_width().max(120.0);
    let (rect, _) = ui.allocate_exact_size(egui::vec2(w, height), egui::Sense::hover());
    let p = ui.painter().with_clip_rect(rect);

    p.rect(
        rect,
        theme::RADIUS_SM,
        theme::surface(),
        egui::Stroke::new(theme::BORDER_W, theme::border()),
    );

    // Subtle background gridlines.
    let inner = rect.shrink2(egui::vec2(6.0, 5.0));
    let vlines = if detailed { 8 } else { 5 };
    for i in 1..vlines {
        let x = inner.left() + inner.width() * (i as f32 / vlines as f32);
        p.line_segment(
            [egui::pos2(x, inner.top()), egui::pos2(x, inner.bottom())],
            egui::Stroke::new(0.75, theme::grid()),
        );
    }

    match kind {
        PreviewKind::BiotBipolar16 => {
            // Top 40%: 2 bipolar EEG traces with rhythmic ictal burst over [0.46, 0.72].
            let eeg_h = inner.height() * 0.40;
            let steps = 90usize;
            for ch in 0..2 {
                let cy = inner.top() + eeg_h * (0.30 + ch as f32 * 0.48);
                let pts: Vec<egui::Pos2> = (0..=steps)
                    .map(|i| {
                        let u = i as f32 / steps as f32;
                        let ictal = (-((u - 0.59) * 8.5).powi(2)).exp();
                        let amp = (2.2 + (eeg_h * 0.24) * ictal).min(eeg_h * 0.32);
                        let y = cy
                            + ((u * 34.0 + ch as f32 * 1.6).sin() * 0.6
                                + (u * 88.0 + ch as f32).sin() * 0.4)
                                * amp;
                        egui::pos2(inner.left() + u * inner.width(), y)
                    })
                    .collect();
                p.add(egui::Shape::line(
                    pts,
                    egui::Stroke::new(1.1, theme::trace().gamma_multiply(0.72)),
                ));
            }

            // Bottom 56%: detection bout shade + threshold line + P(seizure) curve.
            let lane = egui::Rect::from_min_max(
                egui::pos2(inner.left(), inner.top() + eeg_h + 2.0),
                inner.max,
            );
            let bout = egui::Rect::from_min_max(
                egui::pos2(lane.left() + lane.width() * 0.46, lane.top()),
                egui::pos2(lane.left() + lane.width() * 0.72, lane.bottom()),
            );
            p.rect_filled(bout, 2.0, theme::error().gamma_multiply(0.15));

            // Dashed threshold line at P = 0.50.
            let thr_y = lane.bottom() - lane.height() * 0.52;
            let mut dx = lane.left();
            while dx < lane.right() {
                let x2 = (dx + 4.5).min(lane.right());
                p.line_segment(
                    [egui::pos2(dx, thr_y), egui::pos2(x2, thr_y)],
                    egui::Stroke::new(1.0, theme::warn().gamma_multiply(0.75)),
                );
                dx += 8.0;
            }

            let curve: Vec<egui::Pos2> = (0..=steps)
                .map(|i| {
                    let u = i as f32 / steps as f32;
                    let prob = 0.08
                        + 0.05 * (u * 13.0).sin().abs()
                        + 0.82 * (-((u - 0.59) * 8.2).powi(2)).exp();
                    let prob = prob.clamp(0.04, 0.94);
                    let y = lane.bottom() - lane.height() * prob;
                    egui::pos2(lane.left() + u * lane.width(), y)
                })
                .collect();
            p.add(egui::Shape::line(curve, egui::Stroke::new(1.8, theme::error())));

            if detailed {
                p.text(
                    egui::pos2(lane.left() + 3.0, thr_y - 12.0),
                    egui::Align2::LEFT_TOP,
                    "thr 0.50",
                    theme::num_font(9.0),
                    theme::warn(),
                );
                p.text(
                    egui::pos2(bout.left() + 5.0, lane.top() + 2.0),
                    egui::Align2::LEFT_TOP,
                    "seizure bout",
                    egui::FontId::proportional(9.5),
                    theme::error(),
                );
            }
            paint_corner_tag(&p, rect, "P(seizure) 0.91");
        }

        PreviewKind::CbramodEeg => {
            // Crisp 24 x 6 FEATURE FINGERPRINT heatmap showing 3 structured brain-state regimes.
            let cols = if detailed { 32 } else { 24 };
            let rows = if detailed { 8 } else { 6 };
            let gap = 1.2;
            let cw = (inner.width() - gap * (cols as f32 - 1.0)) / cols as f32;
            let ch = (inner.height() - gap * (rows as f32 - 1.0)) / rows as f32;
            let c_lo = theme::accent_weak();
            let c_mid = theme::trace();
            let c_hi = theme::warn();

            for c in 0..cols {
                let u = c as f32 / cols as f32;
                let regime = if u < 0.34 { 0.0 } else if u < 0.68 { 1.7 } else { 3.2 };
                for r in 0..rows {
                    let v = r as f32 / rows as f32;
                    let raw = 0.5
                        + 0.34 * (v * 5.2 + regime).sin()
                        + 0.16 * (u * 14.0 - v * 3.0 + regime).cos();
                    let val = raw.clamp(0.0, 1.0);
                    let col = if val < 0.55 {
                        lerp_color(c_lo, c_mid, val / 0.55)
                    } else {
                        lerp_color(c_mid, c_hi, (val - 0.55) / 0.45)
                    };
                    let cell = egui::Rect::from_min_size(
                        egui::pos2(
                            inner.left() + c as f32 * (cw + gap),
                            inner.top() + r as f32 * (ch + gap),
                        ),
                        egui::vec2(cw.max(1.0), ch.max(1.0)),
                    );
                    p.rect_filled(cell, 1.0, col.gamma_multiply(0.86));
                }
            }
            paint_corner_tag(&p, rect, "200-D fingerprint");
        }

        PreviewKind::LabramEeg => {
            // Left scalp contour + 10-20 electrode dots; right 10-10 token activation heatmap.
            let head_w = (inner.height() * 1.05).min(inner.width() * 0.28);
            let center = egui::pos2(inner.left() + head_w * 0.5, inner.center().y + 1.0);
            let rad = (head_w.min(inner.height()) * 0.42).max(10.0);

            // Nose triangle tick at top.
            p.line_segment(
                [
                    egui::pos2(center.x - rad * 0.16, center.y - rad * 0.96),
                    egui::pos2(center.x, center.y - rad * 1.15),
                ],
                egui::Stroke::new(1.1, theme::border_strong()),
            );
            p.line_segment(
                [
                    egui::pos2(center.x + rad * 0.16, center.y - rad * 0.96),
                    egui::pos2(center.x, center.y - rad * 1.15),
                ],
                egui::Stroke::new(1.1, theme::border_strong()),
            );
            p.circle_stroke(center, rad, egui::Stroke::new(1.2, theme::border_strong()));

            let electrodes: [(f32, f32, bool); 9] = [
                (-0.32, -0.62, false),
                (0.32, -0.62, false),
                (-0.58, 0.0, true),
                (0.0, 0.0, true),
                (0.58, 0.0, true),
                (-0.36, 0.56, false),
                (0.36, 0.56, false),
                (0.0, -0.34, true),
                (0.0, 0.36, false),
            ];
            for (ex, ey, hot) in electrodes {
                let pt = egui::pos2(center.x + ex * rad, center.y + ey * rad);
                let col = if hot { theme::trace() } else { theme::accent() };
                p.circle_filled(pt, if detailed { 2.8 } else { 2.1 }, col);
            }

            let hm_left = inner.left() + head_w + 8.0;
            let hm_w = (inner.right() - hm_left).max(20.0);
            let cols = if detailed { 22 } else { 16 };
            let rows = if detailed { 7 } else { 5 };
            let gap = 1.4;
            let cw = (hm_w - gap * (cols as f32 - 1.0)) / cols as f32;
            let ch = (inner.height() - gap * (rows as f32 - 1.0)) / rows as f32;
            let c0 = theme::accent_weak();
            let c1 = theme::categorical(0);
            let c2 = theme::trace();
            for c in 0..cols {
                for r in 0..rows {
                    let phase = (c as f32 * 0.45 + r as f32 * 1.1).cos() * 0.5 + 0.5;
                    let col = if phase < 0.5 {
                        lerp_color(c0, c1, phase * 2.0)
                    } else {
                        lerp_color(c1, c2, (phase - 0.5) * 2.0)
                    };
                    let cell = egui::Rect::from_min_size(
                        egui::pos2(
                            hm_left + c as f32 * (cw + gap),
                            inner.top() + r as f32 * (ch + gap),
                        ),
                        egui::vec2(cw.max(1.0), ch.max(1.0)),
                    );
                    p.rect_filled(cell, 1.0, col.gamma_multiply(0.85));
                }
            }
            paint_corner_tag(&p, rect, "10-10 tokens");
        }

        PreviewKind::UniversalBrainEeg => {
            // Left 3D hemisphere wireframe dome + electrode coordinates; right 128-D barcode.
            let dome_w = (inner.height() * 1.15).min(inner.width() * 0.30);
            let cx = inner.left() + dome_w * 0.5;
            let cy = inner.center().y + 1.0;
            let rx = (dome_w * 0.44).max(11.0);
            let ry = (inner.height() * 0.42).max(11.0);

            // Outer ellipse + latitude/longitude wireframe arcs.
            let wire_col = theme::border_strong().gamma_multiply(0.85);
            for ring in [1.0f32, 0.58] {
                let pts: Vec<egui::Pos2> = (0..=32)
                    .map(|i| {
                        let a = i as f32 / 32.0 * std::f32::consts::TAU;
                        egui::pos2(cx + a.cos() * rx * ring, cy + a.sin() * ry * ring * 0.85)
                    })
                    .collect();
                p.add(egui::Shape::line(pts, egui::Stroke::new(0.95, wire_col)));
            }
            // Meridian arc.
            let mer: Vec<egui::Pos2> = (0..=20)
                .map(|i| {
                    let a = -std::f32::consts::FRAC_PI_2
                        + (i as f32 / 20.0) * std::f32::consts::PI;
                    egui::pos2(cx + a.cos() * rx * 0.36, cy + a.sin() * ry * 0.85)
                })
                .collect();
            p.add(egui::Shape::line(mer, egui::Stroke::new(0.9, wire_col)));

            let nodes: [(f32, f32); 11] = [
                (-0.62, -0.32), (-0.20, -0.58), (0.28, -0.52), (0.64, -0.22),
                (-0.70, 0.12),  (-0.22, -0.05), (0.26, 0.04),  (0.68, 0.20),
                (-0.42, 0.48),  (0.04, 0.56),   (0.46, 0.46),
            ];
            for (idx, (nx, ny)) in nodes.iter().enumerate() {
                let pt = egui::pos2(cx + nx * rx, cy + ny * ry * 0.85);
                let col = if idx % 3 == 0 { theme::warn() } else { theme::trace() };
                p.circle_filled(pt, if detailed { 2.7 } else { 2.0 }, col);
            }

            // Right 128-D vertical embedding barcode.
            let bar_left = inner.left() + dome_w + 8.0;
            let bar_w = (inner.right() - bar_left).max(20.0);
            let n_bars = if detailed { 34 } else { 26 };
            let gap = 1.6;
            let bw = ((bar_w - gap * (n_bars as f32 - 1.0)) / n_bars as f32).max(1.5);
            let mid_y = inner.center().y;
            for i in 0..n_bars {
                let u = i as f32 / n_bars as f32;
                let mag = ((u * 17.0).sin() * 0.55 + (u * 31.0 + 0.8).cos() * 0.45).clamp(-0.92, 0.92);
                let h = mag.abs() * (inner.height() * 0.44);
                let (y0, y1) = if mag >= 0.0 { (mid_y - h, mid_y) } else { (mid_y, mid_y + h) };
                let col = if mag >= 0.35 {
                    theme::trace()
                } else if mag >= 0.0 {
                    theme::categorical(4)
                } else {
                    theme::accent()
                };
                let bar = egui::Rect::from_min_max(
                    egui::pos2(bar_left + i as f32 * (bw + gap), y0),
                    egui::pos2(bar_left + i as f32 * (bw + gap) + bw, y1),
                );
                p.rect_filled(bar, 1.0, col.gamma_multiply(0.85));
            }
            p.line_segment(
                [egui::pos2(bar_left, mid_y), egui::pos2(inner.right(), mid_y)],
                egui::Stroke::new(0.8, theme::baseline()),
            );
            paint_corner_tag(&p, rect, "3D coords · 128-D");
        }

        PreviewKind::SleepFmPsg => {
            // 5-stage clinical hypnogram staircase: 0=W, 1=REM, 2=N1, 3=N2, 4=N3.
            let stages: &[usize] = &[
                0, 2, 3, 4, 4, 3, 1, 1, 2, 3, 4, 3, 3, 1, 1, 1, 2, 3, 1, 0,
            ];
            let label_w = if detailed { 22.0 } else { 16.0 };
            let plot = egui::Rect::from_min_max(
                egui::pos2(inner.left() + label_w, inner.top() + 2.0),
                egui::pos2(inner.right(), inner.bottom() - 2.0),
            );
            let y_for = |st: usize| -> f32 {
                plot.top() + plot.height() * (st as f32 / 4.0)
            };

            // Tiny stage axis labels on the left.
            for (st, lbl) in [(0usize, "W"), (1, "R"), (3, "N2"), (4, "N3")] {
                p.text(
                    egui::pos2(inner.left() + 1.0, y_for(st)),
                    egui::Align2::LEFT_CENTER,
                    lbl,
                    theme::num_font(if detailed { 9.0 } else { 8.0 }),
                    theme::text_faint(),
                );
            }

            let step_w = plot.width() / stages.len() as f32;
            for (i, &st) in stages.iter().enumerate() {
                let x0 = plot.left() + i as f32 * step_w;
                let x1 = x0 + step_w;
                let y = y_for(st);
                let col = theme::categorical(st);
                let fill_rect = egui::Rect::from_min_max(
                    egui::pos2(x0, y),
                    egui::pos2(x1, plot.bottom()),
                );
                p.rect_filled(fill_rect, 0.0, col.gamma_multiply(0.18));
                p.line_segment(
                    [egui::pos2(x0, y), egui::pos2(x1, y)],
                    egui::Stroke::new(2.0, col),
                );
                if i + 1 < stages.len() {
                    let y_next = y_for(stages[i + 1]);
                    p.line_segment(
                        [egui::pos2(x1, y), egui::pos2(x1, y_next)],
                        egui::Stroke::new(1.2, theme::border_strong()),
                    );
                }
            }
            paint_corner_tag(&p, rect, "5-stage hypnogram");
        }
    }
}

// ── Hero banner & detail sub-views ────────────────────────────────────────────────────────

fn render_hero_banner(
    ui:          &mut egui::Ui,
    view:        &mut ModelsPreviewView,
    rec:         Option<&RecordingSummary>,
    bids:        Option<&BidsSummary>,
    ready_count: usize,
    interacted:  &mut bool,
) {
    let dark = theme::is_dark();
    let (bg_fill, bg_stroke, fg_primary, fg_muted, btn_fill, btn_stroke) = if dark {
        (
            theme::accent_weak(),
            egui::Stroke::new(1.0, theme::accent().gamma_multiply(0.45)),
            theme::text_primary(),
            theme::text_muted(),
            theme::panel().gamma_multiply(0.85),
            egui::Stroke::new(1.0, theme::border_strong()),
        )
    } else {
        (
            theme::accent(),
            egui::Stroke::new(1.0, theme::accent_active()),
            theme::on_accent(),
            theme::on_accent().gamma_multiply(0.82),
            theme::on_accent().gamma_multiply(0.11),
            egui::Stroke::new(1.0, theme::on_accent().gamma_multiply(0.24)),
        )
    };

    let avail_w = ui.available_width();

    let frame = egui::Frame::none()
        .fill(bg_fill)
        .stroke(bg_stroke)
        .rounding(theme::RADIUS)
        .inner_margin(egui::Margin::symmetric(18.0, 15.0));

    let resp = frame.show(ui, |ui| {
        ui.set_width((avail_w - 36.0).max(200.0));
        // Reserve a background painter slot so the EEG waveform motif spans the
        // full measured hero height behind all text and buttons.
        let backdrop_idx = ui.painter().add(egui::Shape::Noop);
        let copy_w = ui.available_width().min(680.0);

        ui.allocate_ui_with_layout(
            egui::vec2(copy_w, 0.0),
            egui::Layout::top_down(egui::Align::LEFT),
            |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        egui::RichText::new(format!(
                            "{}  ONNX INFERENCE ENGINE  ·  COREML · DIRECTML · CUDA · F16",
                            icon::CPU
                        ))
                        .size(theme::text::MICRO)
                        .strong()
                        .color(if dark {
                            theme::accent()
                        } else {
                            theme::on_accent().gamma_multiply(0.86)
                        }),
                    );
                });
                ui.add_space(4.0);
                ui.add(
                    egui::Label::new(
                        egui::RichText::new("Run EEG & PSG Foundation Models Locally")
                            .size(19.0)
                            .strong()
                            .color(fg_primary),
                    )
                    .wrap(),
                );
                ui.add_space(4.0);
                ui.add(
                    egui::Label::new(
                        egui::RichText::new(
                            "Zero Python setup. Native GPU acceleration with F16 graphs, interactive \
                             embedding fingerprints + few-shot probes, Smart Fit auto-prep, and BIDS batch cohort scoring.",
                        )
                        .size(theme::text::SMALL)
                        .color(fg_muted),
                    )
                    .wrap(),
                );

                ui.add_space(8.0);
                if let Some(r) = rec {
                    let dot_col = if ready_count > 0 { theme::success() } else { theme::warn() };
                    ui.horizontal_wrapped(|ui| {
                        status_dot(ui, dot_col);
                        ui.label(
                            egui::RichText::new(format!(
                                "{ready_count} of {} models fit {}",
                                PREVIEW_MODELS.len(),
                                r.name,
                            ))
                            .size(theme::text::SMALL)
                            .strong()
                            .color(fg_primary),
                        );
                    });
                    let mut parts = vec![
                        format!("{} ch", r.n_channels),
                        format!("{:.0} Hz", r.sfreq_hz),
                        fmt_dur(r.duration_s),
                    ];
                    if r.n_eeg > 0 {
                        parts.push(format!("{}/{} placed EEG", r.n_placed_eeg, r.n_eeg));
                    }
                    if r.annotation_classes.len() >= 2 {
                        let preview: Vec<&str> = r
                            .annotation_classes
                            .iter()
                            .take(4)
                            .map(String::as_str)
                            .collect();
                        parts.push(format!(
                            "{} classes ({}) ready for Few-Shot Probes",
                            r.annotation_classes.len(),
                            preview.join(", "),
                        ));
                    }
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(parts.join(" · "))
                                .size(theme::text::MICRO)
                                .color(fg_muted),
                        )
                        .wrap(),
                    );
                    if let Some(b) = bids {
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(format!(
                                    "{}  BIDS \"{}\" · {} subjects · {} files ready for Batch Cohort Scoring",
                                    icon::FOLDERS, b.name, b.subjects, b.recordings,
                                ))
                                .size(theme::text::MICRO)
                                .color(fg_muted),
                            )
                            .wrap(),
                        );
                    }
                } else if let Some(b) = bids {
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(format!(
                                "{}  BIDS \"{}\" · {} subjects · {} files ready for Batch Cohort Scoring",
                                icon::FOLDERS, b.name, b.subjects, b.recordings,
                            ))
                            .size(theme::text::SMALL)
                            .color(fg_primary),
                        )
                        .wrap(),
                    );
                } else {
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(format!(
                                "{}  Open any EDF, BDF, XDF, or BrainVision recording for a live compatibility check.",
                                icon::INFO
                            ))
                            .size(theme::text::MICRO)
                            .color(fg_muted),
                        )
                        .wrap(),
                    );
                }

                ui.add_space(10.0);
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(8.0, 6.0);
                    let cta_clicked = if dark {
                        ui.primary_button(format!("{}  Get Phasic AI Build", icon::DOWNLOAD_SIMPLE))
                            .on_hover_text(DOWNLOAD_URL)
                            .clicked()
                    } else {
                        ui.add(
                            egui::Button::new(
                                egui::RichText::new(format!(
                                    "{}  Get Phasic AI Build",
                                    icon::DOWNLOAD_SIMPLE
                                ))
                                .strong()
                                .color(theme::accent()),
                            )
                            .fill(theme::surface())
                            .stroke(egui::Stroke::new(1.0, theme::surface()))
                            .rounding(theme::RADIUS_SM)
                            .min_size(egui::vec2(0.0, theme::CONTROL_H + 2.0)),
                        )
                        .on_hover_text(DOWNLOAD_URL)
                        .clicked()
                    };
                    if cta_clicked {
                        ui.ctx().output_mut(|o| o.open_url = Some(egui::OpenUrl::new_tab(DOWNLOAD_URL)));
                        *interacted = true;
                    }

                    let build_btn = egui::Button::new(
                        egui::RichText::new(format!(
                            "{}  Build Free (Apache-2.0)",
                            icon::TERMINAL_WINDOW
                        ))
                        .size(theme::text::SMALL)
                        .color(fg_primary),
                    )
                    .fill(btn_fill)
                    .stroke(btn_stroke)
                    .rounding(theme::RADIUS_SM)
                    .min_size(egui::vec2(0.0, theme::CONTROL_H + 2.0));
                    if ui.add(build_btn).clicked() {
                        view.show_build_help = !view.show_build_help;
                        *interacted = true;
                    }

                    if ui
                        .add(
                            egui::Button::new(
                                egui::RichText::new(format!("{}  Manual", icon::LINK))
                                    .size(theme::text::SMALL)
                                    .color(fg_muted),
                            )
                            .frame(false),
                        )
                        .on_hover_text(MANUAL_URL)
                        .clicked()
                    {
                        ui.ctx().output_mut(|o| o.open_url = Some(egui::OpenUrl::new_tab(MANUAL_URL)));
                        *interacted = true;
                    }
                });
            },
        );

        let full_rect = egui::Rect::from_min_max(
            egui::pos2(ui.min_rect().left() - 18.0, ui.min_rect().top() - 15.0),
            egui::pos2(ui.min_rect().left() - 18.0 + avail_w, ui.min_rect().bottom() + 15.0),
        );
        ui.painter().set(backdrop_idx, egui::Shape::Vec(hero_backdrop_shapes(full_rect, dark)));
    });
    let _ = resp;
}

fn render_build_help_drawer(
    ui:         &mut egui::Ui,
    view:       &mut ModelsPreviewView,
    now:        f64,
    interacted: &mut bool,
) {
    let recently_copied = view.copied_cmd_at.is_some_and(|t| now - t < 2.5);
    egui::Frame::none()
        .fill(theme::panel())
        .stroke(egui::Stroke::new(theme::BORDER_W, theme::border()))
        .inner_margin(egui::Margin::symmetric(theme::space::BAR_PAD_X, 10.0))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    egui::RichText::new(format!(
                        "{}  Build from source (free, Apache-2.0 · Rust 1.88+)",
                        icon::TERMINAL_WINDOW
                    ))
                    .size(theme::text::SMALL)
                    .strong()
                    .color(theme::text_primary()),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .add(
                            egui::Button::new(
                                egui::RichText::new(icon::X)
                                    .size(theme::text::SMALL)
                                    .color(theme::text_muted()),
                            )
                            .frame(false),
                        )
                        .on_hover_text("Close")
                        .clicked()
                    {
                        view.show_build_help = false;
                        *interacted = true;
                    }
                    if ui
                        .link(egui::RichText::new("Models manual").size(theme::text::MICRO))
                        .clicked()
                    {
                        ui.ctx().output_mut(|o| o.open_url = Some(egui::OpenUrl::new_tab(MANUAL_URL)));
                        *interacted = true;
                    }
                    let copy_lbl = if recently_copied {
                        format!("{}  Copied", icon::CHECK)
                    } else {
                        format!("{}  Copy", icon::COPY)
                    };
                    if ui.button(copy_lbl).clicked() {
                        ui.ctx().output_mut(|o| o.copied_text = BUILD_CMD.to_string());
                        view.copied_cmd_at = Some(now);
                        *interacted = true;
                    }
                });
            });
            ui.add_space(4.0);
            egui::Frame::none()
                .fill(theme::surface())
                .stroke(egui::Stroke::new(theme::BORDER_W, theme::border()))
                .rounding(theme::RADIUS_SM)
                .inner_margin(egui::Margin::symmetric(10.0, 6.0))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(
                        egui::RichText::new(
                            "./runtime/fetch.sh   # Linux only (once)\ncargo run --release --features onnx",
                        )
                        .monospace()
                        .size(theme::text::MICRO)
                        .color(theme::text_primary()),
                    );
                });
        });
}

fn render_model_card(
    ui:         &mut egui::Ui,
    spec:       &PreviewModelSpec,
    verdict:    Option<&CompatVerdict>,
    view:       &mut ModelsPreviewView,
    interacted: &mut bool,
) {
    let card_id = ui.id().with(("preview_card", spec.id));
    let hovered = ui.ctx().memory(|m| m.data.get_temp::<bool>(card_id).unwrap_or(false));
    let stroke_col = if hovered { theme::accent() } else { theme::border() };

    let resp = egui::Frame::none()
        .fill(theme::panel())
        .stroke(egui::Stroke::new(theme::BORDER_W, stroke_col))
        .rounding(theme::RADIUS)
        .inner_margin(egui::Margin::symmetric(12.0, 11.0))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());

            // Painted miniature scientific preview strip.
            paint_model_preview(ui, spec.kind, 56.0, false);
            ui.add_space(8.0);

            // Title + status badge row.
            ui.horizontal(|ui| {
                ui.add(
                    egui::Label::new(
                        egui::RichText::new(spec.short_name)
                            .size(theme::text::BODY)
                            .strong()
                            .color(theme::text_primary()),
                    )
                    .truncate(),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    match verdict {
                        Some(CompatVerdict::Ready { .. }) => {
                            theme::chip_badge(ui, "Fits", theme::success());
                        }
                        Some(CompatVerdict::NeedsData { .. }) => {
                            theme::chip_badge(ui, "Needs data", theme::warn());
                        }
                        None => {
                            if spec.commercial_ok {
                                theme::chip_badge(ui, "Direct ONNX", theme::accent());
                            } else {
                                theme::chip_badge(ui, "Local convert", theme::text_muted());
                            }
                        }
                    }
                });
            });

            ui.add_space(3.0);
            ui.add(
                egui::Label::new(
                    egui::RichText::new(spec.task)
                        .size(theme::text::SMALL)
                        .color(theme::text_muted()),
                )
                .wrap(),
            );

            ui.add_space(6.0);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(5.0, 4.0);
                theme::chip_badge(ui, spec.category, theme::text_muted());
                theme::chip_badge(ui, spec.modality, theme::text_muted());
                ui.label(
                    egui::RichText::new(format!("{:.0} Hz · {} MB", spec.sfreq_hz, spec.size_mb))
                        .font(theme::num_font(theme::text::MICRO))
                        .color(theme::text_faint()),
                );
                if !spec.commercial_ok {
                    theme::chip_badge(ui, "NC", theme::warn());
                }
            });

            if let Some(v) = verdict {
                ui.add_space(6.0);
                let (tint_fill, tint_stroke) = match v {
                    CompatVerdict::Ready { .. } => (
                        theme::success().gamma_multiply(0.10),
                        theme::success().gamma_multiply(0.35),
                    ),
                    CompatVerdict::NeedsData { .. } => (
                        theme::warn().gamma_multiply(0.09),
                        theme::warn().gamma_multiply(0.32),
                    ),
                };
                egui::Frame::none()
                    .fill(tint_fill)
                    .stroke(egui::Stroke::new(0.8, tint_stroke))
                    .rounding(theme::RADIUS_SM)
                    .inner_margin(egui::Margin::symmetric(8.0, 5.0))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        match v {
                            CompatVerdict::Ready { summary, auto_prep, .. } => {
                                ui.horizontal_wrapped(|ui| {
                                    status_dot(ui, theme::success());
                                    ui.label(
                                        egui::RichText::new(summary)
                                            .size(theme::text::MICRO)
                                            .strong()
                                            .color(theme::success()),
                                    );
                                });
                                if !auto_prep.is_empty() {
                                    ui.add(
                                        egui::Label::new(
                                            egui::RichText::new(format!("Auto-prep: {}", auto_prep.join(" · ")))
                                                .size(theme::text::MICRO)
                                                .color(theme::text_muted()),
                                        )
                                        .wrap(),
                                    );
                                }
                            }
                            CompatVerdict::NeedsData { reason } => {
                                ui.horizontal_wrapped(|ui| {
                                    status_dot(ui, theme::warn());
                                    ui.label(
                                        egui::RichText::new(reason)
                                            .size(theme::text::MICRO)
                                            .color(theme::text_muted()),
                                    );
                                });
                            }
                        }
                    });
            }

            ui.add_space(7.0);
            ui.separator();
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                if ui
                    .button(format!("Inspect specs  {}", icon::ARROW_RIGHT))
                    .clicked()
                {
                    view.selected_id = Some(spec.id);
                    *interacted = true;
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .add(
                            egui::Button::new(
                                egui::RichText::new(format!("{}  Get AI Build", icon::DOWNLOAD_SIMPLE))
                                    .size(theme::text::SMALL)
                                    .color(theme::accent()),
                            )
                            .frame(false),
                        )
                        .on_hover_text(DOWNLOAD_URL)
                        .clicked()
                    {
                        ui.ctx().output_mut(|o| o.open_url = Some(egui::OpenUrl::new_tab(DOWNLOAD_URL)));
                        *interacted = true;
                    }
                });
            });
        })
        .response;

    ui.ctx().memory_mut(|m| m.data.insert_temp(card_id, resp.hovered()));
}

fn render_detail_inspector(
    ui:         &mut egui::Ui,
    spec:       &PreviewModelSpec,
    verdict:    Option<&CompatVerdict>,
    rec:        Option<&RecordingSummary>,
    bids:       Option<&BidsSummary>,
    view:       &mut ModelsPreviewView,
    interacted: &mut bool,
) {
    // Header row: Back + title + primary CTA.
    ui.horizontal_wrapped(|ui| {
        if ui
            .button(format!("{}  All models", icon::ARROW_LEFT))
            .clicked()
        {
            view.selected_id = None;
            *interacted = true;
        }
        ui.add_space(4.0);
        ui.label(
            egui::RichText::new(spec.name)
                .size(theme::text::HEADING)
                .strong()
                .color(theme::text_primary()),
        );
        theme::chip_badge(ui, spec.category, theme::text_muted());
        theme::chip_badge(ui, spec.modality, theme::text_muted());
        theme::chip_badge(ui, "ONNX", theme::accent());
        if !spec.commercial_ok {
            theme::chip_badge(ui, "NC", theme::warn());
        }
    });
    ui.add_space(4.0);
    ui.add(
        egui::Label::new(
            egui::RichText::new(spec.task)
                .size(theme::text::SMALL)
                .color(theme::text_muted()),
        )
        .wrap(),
    );
    ui.add_space(8.0);
    ui.horizontal_wrapped(|ui| {
        if ui
            .primary_button(format!("{}  Get Phasic AI Build", icon::DOWNLOAD_SIMPLE))
            .on_hover_text(DOWNLOAD_URL)
            .clicked()
        {
            ui.ctx().output_mut(|o| o.open_url = Some(egui::OpenUrl::new_tab(DOWNLOAD_URL)));
            *interacted = true;
        }
        if ui
            .button(format!("{}  Build Free (Apache-2.0)", icon::TERMINAL_WINDOW))
            .clicked()
        {
            view.show_build_help = !view.show_build_help;
            *interacted = true;
        }
        if ui
            .link(egui::RichText::new(format!("{}  {}", icon::LINK, spec.source_label)).size(theme::text::SMALL))
            .clicked()
        {
            ui.ctx().output_mut(|o| o.open_url = Some(egui::OpenUrl::new_tab(spec.source_url)));
            *interacted = true;
        }
    });

    ui.add_space(10.0);

    // Output visual showcase card.
    theme::card(ui, |ui| {
        ui.label(
            egui::RichText::new("OUTPUT PREVIEW  ·  WHAT THIS MODEL ADDS TO YOUR PLOT")
                .size(theme::text::MICRO)
                .strong()
                .color(theme::text_faint()),
        );
        ui.add_space(4.0);
        paint_model_preview(ui, spec.kind, 110.0, true);
        ui.add_space(4.0);
        ui.add(
            egui::Label::new(
                egui::RichText::new(spec.output_summary)
                    .size(theme::text::SMALL)
                    .color(theme::text_muted()),
            )
            .wrap(),
        );
    });

    // Live recording compatibility card (when a recording is open).
    if let (Some(r), Some(v)) = (rec, verdict) {
        ui.add_space(8.0);
        theme::card(ui, |ui| {
            ui.label(
                egui::RichText::new(format!("LIVE COMPATIBILITY  ·  {}", r.name))
                    .size(theme::text::MICRO)
                    .strong()
                    .color(theme::text_faint()),
            );
            ui.add_space(4.0);
            match v {
                CompatVerdict::Ready { summary, auto_prep, .. } => {
                    ui.horizontal_wrapped(|ui| {
                        status_dot(ui, theme::success());
                        ui.label(
                            egui::RichText::new(format!("Fits your recording · {summary}"))
                                .size(theme::text::BODY)
                                .strong()
                                .color(theme::success()),
                        );
                    });
                    if !auto_prep.is_empty() {
                        ui.add_space(4.0);
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                egui::RichText::new("Auto-prep on run:")
                                    .size(theme::text::MICRO)
                                    .color(theme::text_muted()),
                            );
                            for step in auto_prep {
                                theme::chip_badge(ui, step, theme::accent());
                            }
                        });
                    }
                    if r.annotation_classes.len() >= 2
                        && matches!(
                            spec.kind,
                            PreviewKind::CbramodEeg | PreviewKind::LabramEeg | PreviewKind::UniversalBrainEeg
                        )
                    {
                        ui.add_space(4.0);
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(format!(
                                    "{}  {} annotation classes ({}) detected — ready for instant Cosine & Ridge Few-Shot Probes.",
                                    icon::FLASK,
                                    r.annotation_classes.len(),
                                    r.annotation_classes.iter().take(5).cloned().collect::<Vec<_>>().join(", "),
                                ))
                                .size(theme::text::MICRO)
                                .color(theme::text_muted()),
                            )
                            .wrap(),
                        );
                    }
                }
                CompatVerdict::NeedsData { reason } => {
                    ui.horizontal_wrapped(|ui| {
                        status_dot(ui, theme::warn());
                        ui.label(
                            egui::RichText::new(reason)
                                .size(theme::text::SMALL)
                                .color(theme::text_primary()),
                        );
                    });
                }
            }
            if let Some(b) = bids {
                ui.add_space(4.0);
                ui.add(
                    egui::Label::new(
                        egui::RichText::new(format!(
                            "{}  BIDS dataset \"{}\" ({} subjects · {} files) can be batch-scored with this model.",
                            icon::FOLDERS, b.name, b.subjects, b.recordings,
                        ))
                        .size(theme::text::MICRO)
                        .color(theme::text_muted()),
                    )
                    .wrap(),
                );
            }
        });
    }

    // Structured specifications table.
    ui.add_space(8.0);
    theme::card(ui, |ui| {
        ui.label(
            egui::RichText::new("SPECIFICATIONS")
                .size(theme::text::MICRO)
                .strong()
                .color(theme::text_faint()),
        );
        ui.add_space(4.0);
        let rows: [(&str, String); 8] = [
            ("Task", spec.category.to_string()),
            ("Modality", spec.modality.to_string()),
            ("Sample rate", format!("{:.0} Hz", spec.sfreq_hz)),
            ("Window / Hop", format!("{:.0} s window · {:.0} s hop", spec.window_s, spec.hop_s)),
            ("Channels", spec.channels_spec.to_string()),
            ("Pipeline", spec.pipeline_spec.to_string()),
            ("Install route", spec.install_route.to_string()),
            ("Licence", spec.license.to_string()),
        ];
        egui::Grid::new("preview_specs_grid")
            .num_columns(2)
            .spacing([18.0, 6.0])
            .show(ui, |ui| {
                for (k, v) in rows {
                    ui.label(
                        egui::RichText::new(k)
                            .size(theme::text::SMALL)
                            .color(theme::text_muted()),
                    );
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(v)
                                .size(theme::text::SMALL)
                                .color(theme::text_primary()),
                        )
                        .wrap(),
                    );
                    ui.end_row();
                }
            });
    });
}

fn render_comparison_strip(
    ui:         &mut egui::Ui,
    view:       &mut ModelsPreviewView,
    now:        f64,
    interacted: &mut bool,
) {
    let recently_copied = view.copied_cmd_at.is_some_and(|t| now - t < 2.5);
    let wide = ui.available_width() >= 680.0;

    let left_card = |ui: &mut egui::Ui, view: &mut ModelsPreviewView, interacted: &mut bool| {
        theme::card(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    egui::RichText::new(format!("{}  Build from Source", icon::TERMINAL_WINDOW))
                        .size(theme::text::BODY)
                        .strong()
                        .color(theme::text_primary()),
                );
                theme::chip_badge(ui, "Free · Apache-2.0", theme::success());
            });
            ui.add(
                egui::Label::new(
                    egui::RichText::new(
                        "Phasic's full ONNX inference engine, Model Library, Few-Shot Probes, and Batch runner are 100% open source on GitHub.",
                    )
                    .size(theme::text::SMALL)
                    .color(theme::text_muted()),
                )
                .wrap(),
            );
            ui.add_space(4.0);
            egui::Frame::none()
                .fill(theme::surface())
                .stroke(egui::Stroke::new(theme::BORDER_W, theme::border()))
                .rounding(theme::RADIUS_SM)
                .inner_margin(egui::Margin::symmetric(8.0, 5.0))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(
                        egui::RichText::new(BUILD_CMD)
                            .monospace()
                            .size(theme::text::MICRO)
                            .color(theme::text_primary()),
                    );
                });
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                let lbl = if recently_copied {
                    format!("{}  Copied command", icon::CHECK)
                } else {
                    format!("{}  Copy command", icon::COPY)
                };
                if ui.button(lbl).clicked() {
                    ui.ctx().output_mut(|o| o.copied_text = BUILD_CMD.to_string());
                    view.copied_cmd_at = Some(now);
                    *interacted = true;
                }
                if ui
                    .link(egui::RichText::new("Read Models manual").size(theme::text::SMALL))
                    .clicked()
                {
                    ui.ctx().output_mut(|o| o.open_url = Some(egui::OpenUrl::new_tab(MANUAL_URL)));
                    *interacted = true;
                }
            });
        });
    };

    let right_card = |ui: &mut egui::Ui, interacted: &mut bool| {
        theme::card(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    egui::RichText::new(format!("{}  Phasic AI Build", icon::SHIELD_CHECK))
                        .size(theme::text::BODY)
                        .strong()
                        .color(theme::text_primary()),
                );
                theme::chip_badge(ui, "Ready-to-run", theme::accent());
            });
            ui.add(
                egui::Label::new(
                    egui::RichText::new(
                        "Signed desktop installers for Windows, macOS & Linux with ONNX Runtime pre-bundled (CoreML / DirectML / CUDA) — zero Rust toolchain or runtime setup.",
                    )
                    .size(theme::text::SMALL)
                    .color(theme::text_muted()),
                )
                .wrap(),
            );
            ui.add_space(6.0);
            ui.horizontal_wrapped(|ui| {
                if ui
                    .primary_button(format!("{}  Download at phasicapp.com", icon::DOWNLOAD_SIMPLE))
                    .on_hover_text(DOWNLOAD_URL)
                    .clicked()
                {
                    ui.ctx().output_mut(|o| o.open_url = Some(egui::OpenUrl::new_tab(DOWNLOAD_URL)));
                    *interacted = true;
                }
            });
        });
    };

    if wide {
        let gap = 12.0;
        let col_w = ((ui.available_width() - gap) * 0.5).max(240.0);
        ui.horizontal_top(|ui| {
            ui.spacing_mut().item_spacing.x = gap;
            ui.allocate_ui_with_layout(
                egui::vec2(col_w, 0.0),
                egui::Layout::top_down(egui::Align::LEFT),
                |ui| left_card(ui, view, interacted),
            );
            ui.allocate_ui_with_layout(
                egui::vec2(col_w, 0.0),
                egui::Layout::top_down(egui::Align::LEFT),
                |ui| right_card(ui, interacted),
            );
        });
    } else {
        right_card(ui, interacted);
        ui.add_space(8.0);
        left_card(ui, view, interacted);
    }
}

// ── Main entry point ──────────────────────────────────────────────────────────────────────

pub(crate) fn render(
    ui:        &mut egui::Ui,
    view:      &mut ModelsPreviewView,
    documents: &[Document],
    bids:      Option<&BidsSummary>,
) -> bool {
    let rec = view
        .doc
        .and_then(|id| documents.iter().find(|d| d.id == id))
        .or_else(|| documents.first())
        .and_then(RecordingSummary::from_document);

    let verdicts: Vec<Option<CompatVerdict>> = PREVIEW_MODELS
        .iter()
        .map(|m| rec.as_ref().map(|r| assess_model(m, r)))
        .collect();
    let ready_count = verdicts
        .iter()
        .filter(|v| matches!(v, Some(CompatVerdict::Ready { .. })))
        .count();

    let now = ui.input(|i| i.time);
    let recently_copied = view.copied_cmd_at.is_some_and(|t| now - t < 2.5);
    let mut interacted = false;

    // ── Top Sticky Pane Bar ───────────────────────────────────────────────────────────────
    theme::pane_bar_wrapped(ui, |ui| {
        let bar_w = ui.available_width();
        ui.label(
            egui::RichText::new(format!("{}  AI Models", icon::STACK))
                .size(theme::text::BODY)
                .strong()
                .color(theme::text_primary()),
        );
        if bar_w >= 460.0 {
            theme::bar_divider(ui);
            if let Some(r) = &rec {
                let dot_col = if ready_count > 0 { theme::success() } else { theme::warn() };
                status_dot(ui, dot_col);
                ui.add(
                    egui::Label::new(
                        egui::RichText::new(format!("{ready_count}/{} fit {}", PREVIEW_MODELS.len(), r.name))
                            .size(theme::text::SMALL)
                            .color(theme::text_muted()),
                    )
                    .truncate(),
                );
            } else {
                ui.label(
                    egui::RichText::new("ONNX Inference Preview")
                        .size(theme::text::SMALL)
                        .color(theme::text_muted()),
                );
            }
        }

        if bar_w >= 420.0 {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .primary_button(format!("{}  Get Phasic AI Build", icon::DOWNLOAD_SIMPLE))
                    .on_hover_text(DOWNLOAD_URL)
                    .clicked()
                {
                    ui.ctx().output_mut(|o| o.open_url = Some(egui::OpenUrl::new_tab(DOWNLOAD_URL)));
                    interacted = true;
                }
                if bar_w >= 640.0 {
                    if ui
                        .button(format!("{}  Build free", icon::TERMINAL_WINDOW))
                        .on_hover_text("Show free Apache-2.0 source build instructions")
                        .clicked()
                    {
                        view.show_build_help = !view.show_build_help;
                        interacted = true;
                    }
                    let copy_lbl = if recently_copied {
                        format!("{}  Copied", icon::CHECK)
                    } else {
                        format!("{}  Copy build cmd", icon::COPY)
                    };
                    if ui
                        .button(copy_lbl)
                        .on_hover_text(format!("Copy `{BUILD_CMD}`"))
                        .clicked()
                    {
                        ui.ctx().output_mut(|o| o.copied_text = BUILD_CMD.to_string());
                        view.copied_cmd_at = Some(now);
                        interacted = true;
                    }
                }
            });
        }
    });

    if view.show_build_help {
        render_build_help_drawer(ui, view, now, &mut interacted);
    }

    // ── Scrollable Workspace Body ─────────────────────────────────────────────────────────
    egui::ScrollArea::vertical()
        .id_salt("models_preview_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            let avail_w = ui.available_width();
            let inner_w = (avail_w - 28.0).clamp(300.0, 1240.0);
            let pad_x = ((avail_w - inner_w) * 0.5).max(14.0);

            ui.add_space(12.0);
            ui.horizontal(|ui| {
                ui.add_space(pad_x);
                ui.vertical(|ui| {
                    ui.set_width(inner_w);

                    if let Some(sel_id) = view.selected_id {
                        if let Some((sel_idx, spec)) = PREVIEW_MODELS
                            .iter()
                            .enumerate()
                            .find(|(_, m)| m.id == sel_id)
                        {
                            let verdict = verdicts[sel_idx].as_ref();
                            if inner_w >= 860.0 {
                                let rail_w = 250.0;
                                let gap = 14.0;
                                let right_w = (inner_w - rail_w - gap).max(360.0);
                                ui.horizontal_top(|ui| {
                                    ui.spacing_mut().item_spacing.x = gap;
                                    // Left compact model rail.
                                    ui.allocate_ui_with_layout(
                                        egui::vec2(rail_w, 0.0),
                                        egui::Layout::top_down(egui::Align::LEFT),
                                        |ui| {
                                            for (i, m) in PREVIEW_MODELS.iter().enumerate() {
                                                let active = m.id == sel_id;
                                                let fill = if active { theme::accent_weak() } else { theme::panel() };
                                                let stroke = if active { theme::accent() } else { theme::border() };
                                                let r = egui::Frame::none()
                                                    .fill(fill)
                                                    .stroke(egui::Stroke::new(theme::BORDER_W, stroke))
                                                    .rounding(theme::RADIUS_SM)
                                                    .inner_margin(egui::Margin::symmetric(10.0, 8.0))
                                                    .show(ui, |ui| {
                                                        ui.set_width(ui.available_width());
                                                        ui.horizontal(|ui| {
                                                            if let Some(v) = &verdicts[i] {
                                                                let col = match v {
                                                                    CompatVerdict::Ready { .. } => theme::success(),
                                                                    CompatVerdict::NeedsData { .. } => theme::warn(),
                                                                };
                                                                status_dot(ui, col);
                                                            }
                                                            ui.add(
                                                                egui::Label::new(
                                                                    egui::RichText::new(m.short_name)
                                                                        .size(theme::text::SMALL)
                                                                        .strong()
                                                                        .color(if active {
                                                                            theme::accent_active()
                                                                        } else {
                                                                            theme::text_primary()
                                                                        }),
                                                                )
                                                                .truncate(),
                                                            );
                                                        });
                                                        ui.add_space(2.0);
                                                        ui.horizontal_wrapped(|ui| {
                                                            ui.label(
                                                                egui::RichText::new(format!(
                                                                    "{} · {} · {} MB",
                                                                    m.category, m.modality, m.size_mb
                                                                ))
                                                                .size(theme::text::MICRO)
                                                                .color(theme::text_muted()),
                                                            );
                                                            if !m.commercial_ok {
                                                                theme::chip_badge(ui, "NC", theme::warn());
                                                            }
                                                        });
                                                    })
                                                    .response
                                                    .interact(egui::Sense::click())
                                                    .on_hover_cursor(egui::CursorIcon::PointingHand);
                                                if r.clicked() {
                                                    view.selected_id = Some(m.id);
                                                    interacted = true;
                                                }
                                                ui.add_space(6.0);
                                            }
                                        },
                                    );
                                    // Right detail inspector.
                                    ui.allocate_ui_with_layout(
                                        egui::vec2(right_w, 0.0),
                                        egui::Layout::top_down(egui::Align::LEFT),
                                        |ui| {
                                            render_detail_inspector(
                                                ui,
                                                spec,
                                                verdict,
                                                rec.as_ref(),
                                                bids,
                                                view,
                                                &mut interacted,
                                            );
                                        },
                                    );
                                });
                            } else {
                                render_detail_inspector(
                                    ui,
                                    spec,
                                    verdict,
                                    rec.as_ref(),
                                    bids,
                                    view,
                                    &mut interacted,
                                );
                            }
                            ui.add_space(16.0);
                            return;
                        } else {
                            view.selected_id = None;
                        }
                    }

                    // ── Gallery Showcase Mode ─────────────────────────────────────────────
                    render_hero_banner(ui, view, rec.as_ref(), bids, ready_count, &mut interacted);
                    ui.add_space(12.0);

                    // ── Search & Category Filter Bar ──────────────────────────────────────
                    let n_found = PREVIEW_MODELS.iter().filter(|m| m.category == "Foundation").count();
                    let n_seiz = PREVIEW_MODELS.iter().filter(|m| m.category == "Seizure").count();
                    let n_sleep = PREVIEW_MODELS.iter().filter(|m| m.category == "Sleep").count();

                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = egui::vec2(6.0, 6.0);

                        let search_w = (inner_w * 0.28).clamp(160.0, 260.0);
                        ui.add_sized(
                            [search_w, theme::CONTROL_H],
                            egui::TextEdit::singleline(&mut view.search)
                                .hint_text(format!("{}  Search models, tasks, licences…", icon::MAGNIFYING_GLASS)),
                        );
                        if !view.search.is_empty()
                            && ui
                                .add(
                                    egui::Button::new(
                                        egui::RichText::new(icon::X)
                                            .size(theme::text::SMALL)
                                            .color(theme::text_muted()),
                                    )
                                    .frame(false),
                                )
                                .on_hover_text("Clear search")
                                .clicked()
                        {
                            view.search.clear();
                            interacted = true;
                        }

                        if theme::chip_toggle(
                            ui,
                            &format!("All ({})", PREVIEW_MODELS.len()),
                            view.category_filter.is_none(),
                            None,
                        )
                        .clicked()
                        {
                            view.category_filter = None;
                            interacted = true;
                        }
                        if theme::chip_toggle(
                            ui,
                            &format!("Foundation ({n_found})"),
                            view.category_filter == Some("Foundation"),
                            None,
                        )
                        .clicked()
                        {
                            view.category_filter = Some("Foundation");
                            interacted = true;
                        }
                        if theme::chip_toggle(
                            ui,
                            &format!("Seizure ({n_seiz})"),
                            view.category_filter == Some("Seizure"),
                            None,
                        )
                        .clicked()
                        {
                            view.category_filter = Some("Seizure");
                            interacted = true;
                        }
                        if theme::chip_toggle(
                            ui,
                            &format!("Sleep ({n_sleep})"),
                            view.category_filter == Some("Sleep"),
                            None,
                        )
                        .clicked()
                        {
                            view.category_filter = Some("Sleep");
                            interacted = true;
                        }

                        if rec.is_some()
                            && theme::chip_toggle(
                                ui,
                                &format!("Fits file ({ready_count})"),
                                view.fits_only,
                                Some(theme::success()),
                            )
                            .clicked()
                        {
                            view.fits_only = !view.fits_only;
                            interacted = true;
                        }
                    });

                    let filtered: Vec<(usize, &PreviewModelSpec)> = PREVIEW_MODELS
                        .iter()
                        .enumerate()
                        .filter(|(i, m)| {
                            matches_filter(
                                m,
                                verdicts[*i].as_ref(),
                                &view.search,
                                view.category_filter,
                                view.fits_only && rec.is_some(),
                            )
                        })
                        .collect();

                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new(format!(
                                "CURATED MODEL ZOO  ·  {} OF {} SHOWN",
                                filtered.len(),
                                PREVIEW_MODELS.len()
                            ))
                            .size(theme::text::MICRO)
                            .strong()
                            .color(theme::text_faint()),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(
                                egui::RichText::new("100% local execution · no cloud uploads")
                                    .size(theme::text::MICRO)
                                    .color(theme::text_faint()),
                            );
                        });
                    });
                    ui.add_space(6.0);

                    // ── Responsive Model Gallery Grid ─────────────────────────────────────
                    if filtered.is_empty() {
                        theme::card(ui, |ui| {
                            ui.vertical_centered(|ui| {
                                ui.add_space(8.0);
                                ui.label(
                                    egui::RichText::new("No models match the active filters.")
                                        .size(theme::text::BODY)
                                        .color(theme::text_muted()),
                                );
                                ui.add_space(6.0);
                                if ui.button("Reset filters").clicked() {
                                    view.search.clear();
                                    view.category_filter = None;
                                    view.fits_only = false;
                                    interacted = true;
                                }
                                ui.add_space(8.0);
                            });
                        });
                    } else {
                        let cols = if inner_w >= 980.0 {
                            3usize
                        } else if inner_w >= 600.0 {
                            2usize
                        } else {
                            1usize
                        };
                        let gap = 12.0;
                        let col_w = ((inner_w - gap * (cols as f32 - 1.0)) / cols as f32).max(240.0);

                        for row in filtered.chunks(cols) {
                            ui.horizontal_top(|ui| {
                                ui.spacing_mut().item_spacing.x = gap;
                                for &(idx, spec) in row {
                                    ui.allocate_ui_with_layout(
                                        egui::vec2(col_w, 0.0),
                                        egui::Layout::top_down(egui::Align::LEFT),
                                        |ui| {
                                            render_model_card(
                                                ui,
                                                spec,
                                                verdicts[idx].as_ref(),
                                                view,
                                                &mut interacted,
                                            );
                                        },
                                    );
                                }
                            });
                            ui.add_space(12.0);
                        }
                    }

                    // ── Bottom Transparent Comparison Strip ───────────────────────────────
                    ui.add_space(4.0);
                    render_comparison_strip(ui, view, now, &mut interacted);
                    ui.add_space(18.0);
                });
            });
        });

    interacted
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(id: &str) -> &'static PreviewModelSpec {
        PREVIEW_MODELS.iter().find(|m| m.id == id).unwrap()
    }

    #[test]
    fn assess_eegmmidb_like_recording_fits_four_models_and_detects_probe_classes() {
        let rec = RecordingSummary {
            name:                 "eegmmidb_S001R04_mi.edf".into(),
            sfreq_hz:             160.0,
            duration_s:           125.0,
            n_channels:           64,
            is_live:              false,
            n_eeg:                64,
            n_eog:                0,
            n_ecg:                0,
            n_emg:                0,
            n_resp:               0,
            n_placed_eeg:         64,
            biot_native_pairs:    0,
            biot_derivable_pairs: 16,
            annotation_classes:   vec!["T0".into(), "T1".into(), "T2".into()],
        };

        let biot = assess_model(spec("biot-chbmit"), &rec);
        assert!(matches!(biot, CompatVerdict::Ready { windows: 12, .. }));

        let cbramod = assess_model(spec("cbramod-base"), &rec);
        match cbramod {
            CompatVerdict::Ready { windows, summary, auto_prep } => {
                assert_eq!(windows, 31);
                assert!(summary.contains("3 probe classes"));
                assert!(auto_prep.iter().any(|s| s.contains("160 -> 200 Hz")));
            }
            other => panic!("expected Ready, got {other:?}"),
        }

        let ub = assess_model(spec("universal-brain-xtiny"), &rec);
        match ub {
            CompatVerdict::Ready { windows, summary, .. } => {
                assert_eq!(windows, 30);
                assert!(summary.contains("64/64 electrodes auto-placed"));
            }
            other => panic!("expected Ready, got {other:?}"),
        }

        let labram = assess_model(spec("labram-base"), &rec);
        assert!(matches!(labram, CompatVerdict::Ready { windows: 31, .. }));

        let sleepfm = assess_model(spec("sleepfm"), &rec);
        assert!(matches!(sleepfm, CompatVerdict::NeedsData { .. }));
    }

    #[test]
    fn assess_ten_minute_psg_fits_sleepfm_with_all_groups() {
        let rec = RecordingSummary {
            name:                 "night_psg.edf".into(),
            sfreq_hz:             128.0,
            duration_s:           600.0,
            n_channels:           8,
            is_live:              false,
            n_eeg:                2,
            n_eog:                2,
            n_ecg:                1,
            n_emg:                1,
            n_resp:               2,
            n_placed_eeg:         2,
            biot_native_pairs:    0,
            biot_derivable_pairs: 0,
            annotation_classes:   Vec::new(),
        };

        match assess_model(spec("sleepfm"), &rec) {
            CompatVerdict::Ready { windows, summary, .. } => {
                assert_eq!(windows, 2);
                assert!(summary.contains("BAS (4)"));
                assert!(summary.contains("RESP (2)"));
                assert!(summary.contains("ECG (1)"));
                assert!(summary.contains("EMG (1)"));
            }
            other => panic!("expected SleepFM Ready, got {other:?}"),
        }
    }

    #[test]
    fn assess_live_stream_returns_needs_data() {
        let rec = RecordingSummary {
            name:                 "Live LSL".into(),
            sfreq_hz:             250.0,
            duration_s:           30.0,
            n_channels:           32,
            is_live:              true,
            n_eeg:                32,
            n_eog:                0,
            n_ecg:                0,
            n_emg:                0,
            n_resp:               0,
            n_placed_eeg:         32,
            biot_native_pairs:    0,
            biot_derivable_pairs: 16,
            annotation_classes:   Vec::new(),
        };

        for m in PREVIEW_MODELS {
            assert!(matches!(assess_model(m, &rec), CompatVerdict::NeedsData { .. }));
        }
    }

    #[test]
    fn biot_pair_matcher_handles_monopolar_and_legacy_aliases() {
        let chs: Vec<String> = [
            "EEG Fp1-REF", "EEG Fp2-REF", "EEG F7-REF", "EEG F8-REF",
            "EEG T3-REF", "EEG T4-REF", "EEG T5-REF", "EEG T6-REF",
            "EEG F3-REF", "EEG F4-REF", "EEG C3-REF", "EEG C4-REF",
            "EEG P3-REF", "EEG P4-REF", "EEG O1-REF", "EEG O2-REF",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        let (native, derivable) = count_biot_pairs(&chs);
        assert_eq!(native, 0);
        assert_eq!(derivable, 16);
    }

    #[test]
    fn filter_matches_category_query_and_fits_only() {
        let ready = CompatVerdict::Ready {
            windows:   10,
            summary:   "ok".into(),
            auto_prep: Vec::new(),
        };
        let needs = CompatVerdict::NeedsData {
            reason: "short".into(),
        };
        assert!(matches_filter(spec("universal-brain-xtiny"), Some(&ready), "meta 3d", Some("Foundation"), true));
        assert!(!matches_filter(spec("universal-brain-xtiny"), Some(&ready), "meta 3d", Some("Seizure"), false));
        assert!(!matches_filter(spec("sleepfm"), Some(&needs), "", None, true));
        assert!(matches_filter(spec("sleepfm"), Some(&needs), "psg hypnogram", Some("Sleep"), false));
    }
}
