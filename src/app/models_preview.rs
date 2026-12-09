//! Interactive AI Models ready-check & discovery pane for default (non-`onnx`) builds.
//!
//! Never shows startup popups or paywalls. When the user opens **AI Models** from the welcome
//! screen, toolbar, BIDS sidebar, or a script hand-off, this pane runs a live zero-decode
//! compatibility check against their currently open recording (and open BIDS dataset) and
//! presents both the signed ready-to-run download (`https://phasicapp.com/download`) and the
//! free Apache-2.0 self-build command (`cargo run --release --features onnx`).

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
    pub name:           &'static str,
    pub category:       &'static str,
    pub task:           &'static str,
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
        name:           "BIOT — Seizure Detection (CHB-MIT)",
        category:       "Seizure",
        task:           "Per-window seizure probability curve & detection bouts on 16-ch TCP bipolar EEG",
        output_summary: "Probability lane P(seizure) + threshold slider + ROC-AUC vs annotations",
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
        name:           "CBraMod — EEG Foundation Encoder",
        category:       "Foundation",
        task:           "Arbitrary-montage 200 Hz EEG foundation embeddings for few-shot classification",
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
        name:           "LaBraM — EEG Foundation Encoder",
        category:       "Foundation",
        task:           "10-20 / 10-10 scalp EEG foundation embeddings with channel vocabulary tokens",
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
        name:           "Universal Brain (xtiny) — EEG Foundation Encoder",
        category:       "Foundation",
        task:           "Meta's arbitrary-montage EEG encoder using Phasic's automatic 3D electrode coordinates",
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
        name:           "SleepFM-clinical — Sleep Staging",
        category:       "Sleep",
        task:           "5-stage sleep hypnogram (Wake, N1, N2, N3, REM) from EEG-only or full PSG",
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

/// Persistent UI state for the non-`onnx` interactive AI Models preview tab.
pub(crate) struct ModelsPreviewView {
    pub doc:             Option<DocId>,
    pub bids_idx:        Option<usize>,
    pub copied_cmd_at:   Option<f64>,
    pub show_build_help: bool,
    pub expanded:        HashSet<&'static str>,
}

impl ModelsPreviewView {
    pub(crate) fn new(doc: Option<DocId>, bids_idx: Option<usize>) -> Self {
        Self {
            doc,
            bids_idx,
            copied_cmd_at: None,
            show_build_help: false,
            expanded: HashSet::new(),
        }
    }
}

fn status_dot(ui: &mut egui::Ui, col: egui::Color32) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(10.0, 14.0), egui::Sense::hover());
    ui.painter().circle_filled(rect.center(), 3.5, col);
}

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

    let mut interacted = false;

    egui::ScrollArea::vertical()
        .id_salt("models_preview_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.add_space(theme::space::SM);
            let avail_w = ui.available_width();
            let inner_w = (avail_w - 24.0).clamp(320.0, 760.0);
            let pad_x = ((avail_w - inner_w) * 0.5).max(12.0);

            ui.horizontal(|ui| {
                ui.add_space(pad_x);
                ui.vertical(|ui| {
                    ui.set_width(inner_w);

                    // ── Hero Card ──────────────────────────────────────────────
                    theme::card(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                egui::RichText::new(format!("{}  AI Models & Inference", icon::CPU))
                                    .size(theme::text::HEADING)
                                    .strong()
                                    .color(theme::text_primary()),
                            );
                            theme::chip_badge(ui, "ONNX build", theme::accent());
                        });
                        ui.add_space(theme::space::XS);
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(
                                    "Run pretrained EEG & PSG foundation models locally with zero Python setup: \
                                     GPU acceleration (CoreML / DirectML / CUDA), F16 support, interactive \
                                     embedding fingerprints + few-shot probes, and BIDS batch cohort scoring.",
                                )
                                .size(theme::text::SMALL)
                                .color(theme::text_muted()),
                            )
                            .wrap(),
                        );
                        ui.add_space(theme::space::SM);

                        let now = ui.input(|i| i.time);
                        let recently_copied = view
                            .copied_cmd_at
                            .is_some_and(|t| now - t < 2.5);

                        ui.horizontal_wrapped(|ui| {
                            if ui
                                .primary_button(format!("{}  Get Phasic AI Build", icon::DOWNLOAD_SIMPLE))
                                .on_hover_text(DOWNLOAD_URL)
                                .clicked()
                            {
                                ui.ctx().output_mut(|o| o.open_url = Some(egui::OpenUrl::new_tab(DOWNLOAD_URL)));
                                interacted = true;
                            }

                            let copy_lbl = if recently_copied {
                                format!("{}  Copied build command", icon::CHECK)
                            } else {
                                format!("{}  Copy build command", icon::COPY)
                            };
                            if ui
                                .button(copy_lbl)
                                .on_hover_text(format!("Copy `{BUILD_CMD}` (free, Apache-2.0 open source)"))
                                .clicked()
                            {
                                ui.ctx().output_mut(|o| o.copied_text = BUILD_CMD.to_string());
                                view.copied_cmd_at = Some(now);
                                interacted = true;
                            }

                            let arrow = if view.show_build_help {
                                icon::CARET_DOWN
                            } else {
                                icon::CARET_RIGHT
                            };
                            if ui
                                .add(
                                    egui::Button::new(
                                        egui::RichText::new(format!("{arrow}  Build from source (free)"))
                                            .size(theme::text::SMALL)
                                            .color(theme::text_muted()),
                                    )
                                    .frame(false),
                                )
                                .clicked()
                            {
                                view.show_build_help = !view.show_build_help;
                                interacted = true;
                            }
                        });

                        if view.show_build_help {
                            ui.add_space(theme::space::XS);
                            egui::Frame::none()
                                .fill(theme::panel())
                                .stroke(egui::Stroke::new(1.0, theme::border()))
                                .rounding(4.0)
                                .inner_margin(egui::Margin::symmetric(10.0, 8.0))
                                .show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    ui.add(
                                        egui::Label::new(
                                            egui::RichText::new(
                                                "Phasic is 100% open source (Apache-2.0). Enable ONNX inference locally with Rust 1.88+:",
                                            )
                                            .size(theme::text::MICRO)
                                            .color(theme::text_muted()),
                                        )
                                        .wrap(),
                                    );
                                    ui.add_space(4.0);
                                    ui.label(
                                        egui::RichText::new("./runtime/fetch.sh   # Linux only (once)\ncargo run --release --features onnx")
                                            .monospace()
                                            .size(theme::text::MICRO)
                                            .color(theme::text_primary()),
                                    );
                                    ui.add_space(4.0);
                                    if ui
                                        .link(
                                            egui::RichText::new("Read the Models & Inference manual")
                                                .size(theme::text::MICRO),
                                        )
                                        .clicked()
                                    {
                                        ui.ctx().output_mut(|o| o.open_url = Some(egui::OpenUrl::new_tab(MANUAL_URL)));
                                        interacted = true;
                                    }
                                });
                        }
                    });

                    ui.add_space(theme::space::SM);

                    // ── Live Recording / BIDS Compatibility Banner ──────────────
                    let verdicts: Vec<Option<CompatVerdict>> = PREVIEW_MODELS
                        .iter()
                        .map(|m| rec.as_ref().map(|r| assess_model(m, r)))
                        .collect();

                    theme::card(ui, |ui| {
                        ui.set_width(ui.available_width());
                        if let Some(r) = &rec {
                            let ready_count = verdicts
                                .iter()
                                .filter(|v| matches!(v, Some(CompatVerdict::Ready { .. })))
                                .count();
                            let dot_col = if ready_count > 0 {
                                theme::success()
                            } else {
                                theme::warn()
                            };
                            ui.horizontal_wrapped(|ui| {
                                status_dot(ui, dot_col);
                                ui.label(
                                    egui::RichText::new(format!(
                                        "{ready_count} of {} models fit {}",
                                        PREVIEW_MODELS.len(),
                                        r.name,
                                    ))
                                    .size(theme::text::BODY)
                                    .strong()
                                    .color(theme::text_primary()),
                                );
                            });
                            ui.add_space(2.0);
                            let mut spec_parts = vec![
                                format!("{} ch", r.n_channels),
                                format!("{:.0} Hz", r.sfreq_hz),
                                fmt_dur(r.duration_s),
                            ];
                            if r.n_eeg > 0 {
                                spec_parts.push(format!("{}/{} placed EEG", r.n_placed_eeg, r.n_eeg));
                            }
                            if r.annotation_classes.len() >= 2 {
                                let preview: Vec<&str> = r
                                    .annotation_classes
                                    .iter()
                                    .take(4)
                                    .map(String::as_str)
                                    .collect();
                                spec_parts.push(format!(
                                    "{} annotation classes ({}) ready for Few-Shot Probes",
                                    r.annotation_classes.len(),
                                    preview.join(", "),
                                ));
                            }
                            ui.add(
                                egui::Label::new(
                                    egui::RichText::new(spec_parts.join(" · "))
                                        .size(theme::text::MICRO)
                                        .color(theme::text_muted()),
                                )
                                .wrap(),
                            );
                        } else {
                            ui.horizontal_wrapped(|ui| {
                                ui.label(
                                    egui::RichText::new(format!(
                                        "{}  Live compatibility check",
                                        icon::MAGNIFYING_GLASS,
                                    ))
                                    .size(theme::text::BODY)
                                    .strong()
                                    .color(theme::text_primary()),
                                );
                            });
                            ui.add_space(2.0);
                            ui.add(
                                egui::Label::new(
                                    egui::RichText::new(
                                        "Open any EDF, BDF, XDF, or BrainVision recording (or BIDS folder) \
                                         to see which models fit your channels, sample rate, and annotations.",
                                    )
                                    .size(theme::text::MICRO)
                                    .color(theme::text_muted()),
                                )
                                .wrap(),
                            );
                        }

                        if let Some(b) = bids {
                            ui.add_space(theme::space::XS);
                            ui.separator();
                            ui.add_space(theme::space::XS);
                            ui.horizontal_wrapped(|ui| {
                                ui.label(
                                    egui::RichText::new(format!(
                                        "{}  BIDS dataset \"{}\" · {} subjects · {} recordings ready for Batch Cohort Scoring",
                                        icon::FOLDERS,
                                        b.name,
                                        b.subjects,
                                        b.recordings,
                                    ))
                                    .size(theme::text::MICRO)
                                    .color(theme::text_muted()),
                                );
                            });
                        }
                    });

                    ui.add_space(theme::space::SM);
                    ui.label(
                        egui::RichText::new(format!("AVAILABLE IN PHASIC AI BUILD · {}", PREVIEW_MODELS.len()))
                            .size(theme::text::MICRO)
                            .strong()
                            .color(theme::text_faint()),
                    );
                    ui.add_space(theme::space::XS);

                    // ── Curated Model Cards ────────────────────────────────────
                    for (spec, verdict) in PREVIEW_MODELS.iter().zip(&verdicts) {
                        theme::card(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.horizontal_wrapped(|ui| {
                                ui.label(
                                    egui::RichText::new(spec.name)
                                        .size(theme::text::BODY)
                                        .strong()
                                        .color(theme::text_primary()),
                                );
                                theme::chip_badge(ui, spec.category, theme::text_muted());
                                theme::chip_badge(
                                    ui,
                                    &format!("{} MB ONNX", spec.size_mb),
                                    theme::text_faint(),
                                );
                                if !spec.commercial_ok {
                                    theme::chip_badge(ui, "NC", theme::warn());
                                }
                            });

                            ui.add_space(2.0);
                            ui.add(
                                egui::Label::new(
                                    egui::RichText::new(spec.task)
                                        .size(theme::text::SMALL)
                                        .color(theme::text_muted()),
                                )
                                .wrap(),
                            );

                            if let Some(v) = verdict {
                                ui.add_space(4.0);
                                match v {
                                    CompatVerdict::Ready { summary, auto_prep, .. } => {
                                        ui.horizontal_wrapped(|ui| {
                                            status_dot(ui, theme::success());
                                            ui.label(
                                                egui::RichText::new(format!("Fits your recording · {summary}"))
                                                    .size(theme::text::MICRO)
                                                    .strong()
                                                    .color(theme::success()),
                                            );
                                        });
                                        if !auto_prep.is_empty() {
                                            ui.add(
                                                egui::Label::new(
                                                    egui::RichText::new(format!(
                                                        "Auto-prep on run: {}",
                                                        auto_prep.join(" · "),
                                                    ))
                                                    .size(theme::text::MICRO)
                                                    .color(theme::text_faint()),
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
                            }

                            ui.add_space(4.0);
                            let is_open = view.expanded.contains(spec.id);
                            let arrow = if is_open { icon::CARET_DOWN } else { icon::CARET_RIGHT };
                            if ui
                                .add(
                                    egui::Button::new(
                                        egui::RichText::new(format!(
                                            "{arrow}  Details · {} · {}",
                                            spec.license, spec.install_route,
                                        ))
                                        .size(theme::text::MICRO)
                                        .color(theme::text_faint()),
                                    )
                                    .frame(false),
                                )
                                .clicked()
                            {
                                if is_open {
                                    view.expanded.remove(spec.id);
                                } else {
                                    view.expanded.insert(spec.id);
                                }
                                interacted = true;
                            }

                            if is_open {
                                ui.add_space(4.0);
                                ui.add(
                                    egui::Label::new(
                                        egui::RichText::new(format!("Output: {}", spec.output_summary))
                                            .size(theme::text::MICRO)
                                            .color(theme::text_muted()),
                                    )
                                    .wrap(),
                                );
                                ui.add(
                                    egui::Label::new(
                                        egui::RichText::new(format!(
                                            "Input: {:.0} Hz · {:.0} s window ({:.0} s hop) · Licence: {}",
                                            spec.sfreq_hz, spec.window_s, spec.hop_s, spec.license,
                                        ))
                                        .size(theme::text::MICRO)
                                        .color(theme::text_muted()),
                                    )
                                    .wrap(),
                                );
                                if ui
                                    .link(
                                        egui::RichText::new(format!("Upstream: {}", spec.source_label))
                                            .size(theme::text::MICRO),
                                    )
                                    .clicked()
                                {
                                    ui.ctx().output_mut(|o| o.open_url = Some(egui::OpenUrl::new_tab(spec.source_url)));
                                    interacted = true;
                                }
                            }
                        });
                        ui.add_space(theme::space::XS);
                    }

                    ui.add_space(theme::space::MD);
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
}
