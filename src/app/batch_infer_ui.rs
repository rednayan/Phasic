//! Batch Cohort Inference workspace pane (`Pane::BatchInfer`): folder / BIDS picker,
//! model + profile selector, async zero-decode Preflight Readiness Matrix, streaming
//! batch run with cancel & Retry failed, and `batch_inference_qc.tsv` summary.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Receiver;
use std::sync::Arc;

use eframe::egui;
use egui_phosphor::regular as icon;

use crate::infer::manifest::{ModelManifest, Presentation};
use crate::infer::CompileOptions;
use crate::profile::DatasetProfile;
use crate::ui::theme::{self, RichTextExt, UiExt};

use super::batch_infer::{
    default_batch_size, default_pipeline_name, format_duration_short, preflight_cohort,
    run_batch_infer, scan_cohort, BatchInferMsg, BatchInferOptions, BatchOutputLayout, CohortScan,
    FileRunRecord, FileRunStatus, PreflightRow, PreflightStatus, ProfileChoice,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum StatusFilter {
    All,
    Ready,
    Adapted,
    Blocked,
}

struct PreflightJob {
    rx: Receiver<(CohortScan, Vec<PreflightRow>)>,
}

struct RunJob {
    rx:           Receiver<BatchInferMsg>,
    cancel:       Arc<AtomicBool>,
    current_file: String,
    file_pos:     usize,
    file_total:   usize,
    win_done:     usize,
    win_total:    usize,
}

/// State owned by one `Pane::BatchInfer` workspace tab.
pub(crate) struct BatchInferView {
    pub root:                Option<PathBuf>,
    pub model_path:          Option<PathBuf>,
    pub manifest:            Option<ModelManifest>,
    pub model_error:         Option<String>,
    pub graph_override:      Option<PathBuf>,
    pub available_models:    Vec<(PathBuf, String)>,
    pub profile_choice:      ProfileChoice,
    pub profile_label:       String,
    pub allow_interp:        bool,
    pub override_interp_cap: bool,
    pub threshold:           f32,
    pub pipeline_name:       String,
    pub output_dir:          Option<PathBuf>,
    pub write_beside_source: bool,
    pub overwrite:           bool,
    pub session_config:      crate::infer::onnx::SessionConfig,
    filter:                  StatusFilter,
    scan:                    Option<CohortScan>,
    rows:                    Vec<PreflightRow>,
    selected:                Vec<bool>,
    preflight_dirty:         bool,
    preflight_job:           Option<PreflightJob>,
    run_job:                 Option<RunJob>,
    records:                 HashMap<usize, FileRunRecord>,
    last_qc_path:            Option<PathBuf>,
    last_error:              Option<String>,
}

fn load_manifest_file(path: &std::path::Path) -> Result<ModelManifest, String> {
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    serde_json::from_str(&text).map_err(|e| e.to_string())
}

impl Drop for BatchInferView {
    fn drop(&mut self) {
        if let Some(job) = self.run_job.as_ref() {
            job.cancel.store(true, Ordering::Relaxed);
        }
    }
}

impl BatchInferView {
    pub(crate) fn new(initial_model: Option<PathBuf>, initial_root: Option<PathBuf>) -> Self {
        let mut available_models: Vec<(PathBuf, String)> = Vec::new();
        for p in crate::paths::installed_manifests()
            .into_iter()
            .chain(crate::paths::zoo_manifests())
        {
            if available_models.iter().any(|(q, _)| q == &p) {
                continue;
            }
            if let Ok(m) = load_manifest_file(&p) {
                available_models.push((p, m.name));
            }
        }
        let chosen_model = initial_model.or_else(|| available_models.first().map(|(p, _)| p.clone()));
        let mut dlg = Self {
            root: initial_root,
            model_path: None,
            manifest: None,
            model_error: None,
            graph_override: None,
            available_models,
            profile_choice: ProfileChoice::AutoFolder,
            profile_label: "Auto (folder phasic-profile.json)".into(),
            allow_interp: false,
            override_interp_cap: false,
            threshold: 0.5,
            pipeline_name: "phasic-infer".into(),
            output_dir: None,
            write_beside_source: false,
            overwrite: false,
            session_config: crate::infer::onnx::load_session_config(),
            filter: StatusFilter::All,
            scan: None,
            rows: Vec::new(),
            selected: Vec::new(),
            preflight_dirty: true,
            preflight_job: None,
            run_job: None,
            records: HashMap::new(),
            last_qc_path: None,
            last_error: None,
        };
        if let Some(p) = chosen_model {
            dlg.set_model(p);
        }
        dlg
    }

    fn set_model(&mut self, path: PathBuf) {
        self.model_path = Some(path.clone());
        self.graph_override = None;
        match load_manifest_file(&path) {
            Ok(m) => {
                self.pipeline_name = default_pipeline_name(&m.name);
                self.manifest = Some(m);
                self.model_error = None;
            }
            Err(e) => {
                self.manifest = None;
                self.model_error = Some(format!("could not load manifest: {e}"));
            }
        }
        self.invalidate_preflight();
    }

    fn invalidate_preflight(&mut self) {
        self.preflight_dirty = true;
        self.records.clear();
        self.last_qc_path = None;
        self.last_error = None;
    }

    fn needs_graph_override(&self) -> bool {
        self.manifest.as_ref().is_some_and(|m| !m.is_python() && m.stages().iter().any(|s| match &s.kind {
            crate::infer::manifest::StageKind::Windows { graph }
            | crate::infer::manifest::StageKind::Sequence { graph }
            | crate::infer::manifest::StageKind::PerGroup { graph, .. } => graph.file.is_empty(),
        }))
    }

    fn effective_layout(&self) -> Option<BatchOutputLayout> {
        let is_bids = self.scan.as_ref().map_or_else(
            || self.root.as_ref().is_some_and(|r| r.join("dataset_description.json").is_file()),
            |s| s.is_bids,
        );
        if is_bids {
            Some(BatchOutputLayout::BidsDerivatives { pipeline: self.pipeline_name.clone() })
        } else if self.write_beside_source {
            Some(BatchOutputLayout::BesideSource)
        } else {
            self.output_dir.clone().map(|dir| BatchOutputLayout::OutputDir { dir })
        }
    }

    fn compile_opts(&self) -> CompileOptions {
        CompileOptions {
            allow_interpolate_on_error: self.allow_interp,
            override_interp_cap:        self.override_interp_cap,
            ..Default::default()
        }
    }

    fn trigger_preflight(&mut self, app_mains_hz: f64, ctx: &egui::Context) {
        self.preflight_dirty = false;
        let (Some(root), Some(manifest)) = (self.root.clone(), self.manifest.clone()) else {
            self.scan = None;
            self.rows.clear();
            self.selected.clear();
            self.preflight_job = None;
            return;
        };
        let layout = self.effective_layout().unwrap_or(BatchOutputLayout::BesideSource);
        let exclude_dir = match &layout {
            BatchOutputLayout::OutputDir { dir } => Some(dir.clone()),
            _ => None,
        };
        let profile_choice = self.profile_choice.clone();
        let compile_opts = self.compile_opts();
        let (tx, rx) = std::sync::mpsc::channel();
        let repaint = ctx.clone();
        std::thread::spawn(move || {
            let scan = scan_cohort(&root, exclude_dir.as_deref());
            let rows = preflight_cohort(&scan, &manifest, &layout, &profile_choice, compile_opts, app_mains_hz);
            let _ = tx.send((scan, rows));
            repaint.request_repaint();
        });
        self.preflight_job = Some(PreflightJob { rx });
    }

    fn start_run(&mut self, indices: Vec<usize>, app_mains_hz: f64, ctx: &egui::Context) {
        let (Some(root), Some(manifest), Some(manifest_path), Some(layout)) = (
            self.root.clone(),
            self.manifest.clone(),
            self.model_path.clone(),
            self.effective_layout(),
        ) else {
            return;
        };
        let rows = self.rows.clone();
        let prior: Vec<FileRunRecord> = self.records.values().cloned().collect();
        let opts = BatchInferOptions {
            manifest,
            manifest_path,
            graph_override: self.graph_override.clone(),
            layout,
            profile_choice: self.profile_choice.clone(),
            compile_opts: self.compile_opts(),
            app_mains_hz,
            threshold: self.threshold,
            overwrite: self.overwrite,
            batch_size: default_batch_size(),
            session_config: self.session_config,
        };
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_bg = Arc::clone(&cancel);
        let (tx, rx) = std::sync::mpsc::channel();
        let total = indices.len();
        let repaint = ctx.clone();
        std::thread::spawn(move || {
            run_batch_infer(&root, &rows, &indices, &prior, &opts, &cancel_bg, Some(&tx));
            repaint.request_repaint();
        });
        self.last_error = None;
        self.run_job = Some(RunJob {
            rx,
            cancel,
            current_file: String::new(),
            file_pos: 0,
            file_total: total,
            win_done: 0,
            win_total: 0,
        });
    }

    pub(crate) fn active_pct(&self) -> Option<u8> {
        let job = self.run_job.as_ref()?;
        if job.file_total == 0 {
            return Some(0);
        }
        let win_f = if job.win_total > 0 {
            job.win_done as f32 / job.win_total as f32
        } else {
            0.0
        };
        let frac = ((job.file_pos as f32 + win_f) / job.file_total as f32).clamp(0.0, 1.0);
        Some((frac * 100.0).round() as u8)
    }

    pub(crate) fn apply_target(
        &mut self,
        initial_model: Option<PathBuf>,
        explicit_root: Option<PathBuf>,
        fallback_root: Option<PathBuf>,
    ) {
        if self.run_job.is_some() {
            return;
        }
        if let Some(m) = initial_model {
            if self.model_path.as_ref() != Some(&m) {
                self.set_model(m);
            }
        }
        if let Some(r) = explicit_root {
            if self.root.as_ref() != Some(&r) {
                self.root = Some(r);
                self.invalidate_preflight();
            }
        } else if let Some(r) = fallback_root {
            if self.root.is_none() {
                self.root = Some(r);
                self.invalidate_preflight();
            }
        }
    }

    pub(crate) fn poll(&mut self, ctx: &egui::Context) {
        if let Some(job) = self.preflight_job.take() {
            match job.rx.try_recv() {
                Ok((scan, rows)) => {
                    self.selected = rows.iter().map(|r| r.status != PreflightStatus::Blocked).collect();
                    self.scan = Some(scan);
                    self.rows = rows;
                    ctx.request_repaint();
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {
                    self.preflight_job = Some(job);
                    ctx.request_repaint_after(std::time::Duration::from_millis(80));
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {}
            }
        }

        let mut finished = false;
        if let Some(job) = self.run_job.as_mut() {
            loop {
                match job.rx.try_recv() {
                    Ok(BatchInferMsg::FileStarted { pos, total, rel_path }) => {
                        job.file_pos = pos;
                        job.file_total = total;
                        job.current_file = rel_path;
                        job.win_done = 0;
                        job.win_total = 0;
                    }
                    Ok(BatchInferMsg::WindowProgress { done, total }) => {
                        job.win_done = done;
                        job.win_total = total;
                    }
                    Ok(BatchInferMsg::FileDone(rec)) => {
                        if let Some(row) = self.rows.get_mut(rec.index) {
                            if rec.status == FileRunStatus::Scored {
                                row.output_exists = true;
                            }
                        }
                        self.records.insert(rec.index, rec);
                    }
                    Ok(BatchInferMsg::Finished { qc_path, records, error }) => {
                        for rec in records {
                            self.records.insert(rec.index, rec);
                        }
                        self.last_qc_path = Some(qc_path);
                        self.last_error = error;
                        finished = true;
                        break;
                    }
                    Err(std::sync::mpsc::TryRecvError::Empty) => break,
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        self.last_error = Some("batch inference worker stopped unexpectedly".into());
                        finished = true;
                        break;
                    }
                }
            }
            if !finished {
                ctx.request_repaint_after(std::time::Duration::from_millis(80));
            }
        }
        if finished {
            self.run_job = None;
            ctx.request_repaint();
        }
    }
}

/// Render the `Pane::BatchInfer` workspace tab. Returns `true` if the user interacted with it.
pub(crate) fn render(
    ui:       &mut egui::Ui,
    dlg:      &mut BatchInferView,
    mains_hz: f64,
) -> bool {
    let ctx = ui.ctx().clone();
    let resp = ui.interact(ui.max_rect(), ui.id().with("batch_infer_pane"), egui::Sense::click());
    dlg.poll(&ctx);
    if dlg.preflight_dirty && dlg.run_job.is_none() {
        dlg.trigger_preflight(mains_hz, &ctx);
    }

    let busy = dlg.run_job.is_some();
    let pane_w = ui.available_width().max(320.0);

    // ── Top pane bar (strictly left-to-right within pane_w) ───────────────────
    theme::pane_bar_wrapped(ui, |ui| {
        ui.set_max_width(pane_w);
        ui.label(egui::RichText::new(icon::FOLDERS).size(theme::text::BODY).color(theme::accent()));
        ui.label(egui::RichText::new("Batch Cohort Inference")
            .size(theme::text::BODY).strong().color(theme::text_primary()));
        if let Some(scan) = &dlg.scan {
            let badge = if scan.is_bids { "BIDS" } else { "Plain folder" };
            theme::chip_badge(ui, badge, theme::accent());
        }
        theme::bar_divider(ui);
        if ui.add_enabled(!busy, egui::Button::new("Select runnable")
                .min_size(egui::vec2(0.0, theme::CONTROL_H))).clicked() {
            for (s, r) in dlg.selected.iter_mut().zip(&dlg.rows) {
                *s = r.status != PreflightStatus::Blocked;
            }
        }
        if ui.add_enabled(!busy, egui::Button::new("Select none")
                .min_size(egui::vec2(0.0, theme::CONTROL_H))).clicked() {
            for s in &mut dlg.selected { *s = false; }
        }
        if ui.add_enabled(!busy, egui::Button::new("Refresh")
                .min_size(egui::vec2(0.0, theme::CONTROL_H))).clicked() {
            dlg.invalidate_preflight();
        }
    });

    egui::Frame::none()
        .inner_margin(egui::Margin::symmetric(theme::space::LG, theme::space::MD))
        .show(ui, |ui| {
            let inner_w = (pane_w - theme::space::LG * 2.0).max(260.0);
            ui.set_max_width(inner_w);
                // ── Configuration card ────────────────────────────────────────────
                theme::card(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.spacing_mut().item_spacing.y = theme::space::SM;
                    let lbl_w = 82.0;
                    let val_w = (inner_w - theme::space::PAD_X * 2.0 - lbl_w - theme::space::MD).max(160.0);
                    let combo_w = (val_w - 96.0).clamp(140.0, 260.0);
                    fn cfg_row(
                        ui:    &mut egui::Ui,
                        lbl_w: f32,
                        val_w: f32,
                        label: &str,
                        body:  impl FnOnce(&mut egui::Ui),
                    ) {
                        ui.horizontal_top(|ui| {
                            ui.spacing_mut().item_spacing.x = theme::space::MD;
                            ui.allocate_ui_with_layout(
                                egui::vec2(lbl_w, theme::CONTROL_H),
                                egui::Layout::left_to_right(egui::Align::Center),
                                |ui| {
                                    ui.label(egui::RichText::new(label).color(theme::text_muted()));
                                },
                            );
                            ui.allocate_ui_with_layout(
                                egui::vec2(val_w, 0.0),
                                egui::Layout::top_down(egui::Align::Min),
                                |ui| {
                                    ui.set_max_width(val_w);
                                    body(ui);
                                },
                            );
                        });
                    }

                    // Cohort folder / BIDS root
                    cfg_row(ui, lbl_w, val_w, "Folder / BIDS", |ui| {
                        ui.horizontal_wrapped(|ui| {
                            let label = dlg.root.as_ref()
                                .map(|p| p.display().to_string())
                                .unwrap_or_else(|| "No folder selected".into());
                            ui.add(egui::Label::new(
                                egui::RichText::new(label).color(
                                    if dlg.root.is_some() { theme::text_primary() } else { theme::text_faint() },
                                ),
                            ).truncate());
                            if ui.add_enabled(!busy, egui::Button::new("Choose…")).clicked() {
                                if let Some(dir) = rfd::FileDialog::new()
                                    .set_title("Choose BIDS dataset or recording folder")
                                    .pick_folder()
                                {
                                    dlg.root = Some(dir);
                                    dlg.invalidate_preflight();
                                }
                            }
                            if let Some(scan) = &dlg.scan {
                                let badge = if scan.is_bids { "BIDS" } else { "Plain folder" };
                                ui.label(egui::RichText::new(badge).size(theme::text::MICRO)
                                    .color(theme::accent()));
                            }
                        });
                    });

                    // Model selector
                    cfg_row(ui, lbl_w, val_w, "Model", |ui| {
                        ui.horizontal_wrapped(|ui| {
                            let cur_name = dlg.manifest.as_ref()
                                .map(|m| m.name.clone())
                                .unwrap_or_else(|| "Select model…".into());
                            ui.add_enabled_ui(!busy, |ui| {
                                egui::ComboBox::from_id_salt(ui.id().with("batch_infer_model"))
                                    .selected_text(&cur_name)
                                    .width(combo_w)
                                    .show_ui(ui, |ui| {
                                        let choices = dlg.available_models.clone();
                                        for (p, name) in choices {
                                            let sel = dlg.model_path.as_ref() == Some(&p);
                                            if ui.selectable_label(sel, &name).clicked() {
                                                dlg.set_model(p);
                                            }
                                        }
                                    });
                                if ui.button("Browse…").clicked() {
                                    if let Some(p) = rfd::FileDialog::new()
                                        .set_title("Load model manifest")
                                        .add_filter("Model manifest", &["json"])
                                        .pick_file()
                                    {
                                        dlg.set_model(p);
                                    }
                                }
                            });
                        });
                    });

                    // Optional v1 `.onnx` graph file picker
                    if dlg.needs_graph_override() {
                        cfg_row(ui, lbl_w, val_w, "ONNX graph", |ui| {
                            ui.horizontal_wrapped(|ui| {
                                let lbl = dlg.graph_override.as_ref()
                                    .and_then(|p| p.file_name())
                                    .and_then(|s| s.to_str())
                                    .unwrap_or("Select .onnx file…");
                                ui.label(lbl);
                                if ui.add_enabled(!busy, egui::Button::new("Browse…")).clicked() {
                                    if let Some(p) = rfd::FileDialog::new()
                                        .set_title("Select ONNX model file")
                                        .add_filter("ONNX", &["onnx"])
                                        .pick_file()
                                    {
                                        dlg.graph_override = Some(p);
                                    }
                                }
                            });
                        });
                    }

                    // Dataset profile selector
                    cfg_row(ui, lbl_w, val_w, "Profile", |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.add_enabled_ui(!busy, |ui| {
                                egui::ComboBox::from_id_salt(ui.id().with("batch_infer_profile"))
                                    .selected_text(&dlg.profile_label)
                                    .width(combo_w)
                                    .show_ui(ui, |ui| {
                                        if ui.selectable_label(
                                            matches!(dlg.profile_choice, ProfileChoice::AutoFolder),
                                            "Auto (folder phasic-profile.json)",
                                        ).clicked() {
                                            dlg.profile_choice = ProfileChoice::AutoFolder;
                                            dlg.profile_label = "Auto (folder phasic-profile.json)".into();
                                            dlg.invalidate_preflight();
                                        }
                                        if ui.selectable_label(
                                            matches!(dlg.profile_choice, ProfileChoice::None),
                                            "None",
                                        ).clicked() {
                                            dlg.profile_choice = ProfileChoice::None;
                                            dlg.profile_label = "None".into();
                                            dlg.invalidate_preflight();
                                        }
                                        ui.separator();
                                        for (_id, preset) in crate::profile::presets::builtin() {
                                            let lbl = format!("Preset · {}", preset.name);
                                            let sel = dlg.profile_label == lbl;
                                            if ui.selectable_label(sel, &lbl).clicked() {
                                                dlg.profile_choice = ProfileChoice::Explicit(preset);
                                                dlg.profile_label = lbl;
                                                dlg.invalidate_preflight();
                                            }
                                        }
                                        let user_files = crate::paths::user_profile_files();
                                        if !user_files.is_empty() {
                                            ui.separator();
                                            for p in user_files {
                                                if let Ok(prof) = DatasetProfile::load_file(&p) {
                                                    let lbl = format!("Saved · {}", prof.name);
                                                    let sel = dlg.profile_label == lbl;
                                                    if ui.selectable_label(sel, &lbl).clicked() {
                                                        dlg.profile_choice = ProfileChoice::Explicit(prof);
                                                        dlg.profile_label = lbl;
                                                        dlg.invalidate_preflight();
                                                    }
                                                }
                                            }
                                        }
                                    });
                                if ui.button("Load JSON…").clicked() {
                                    if let Some(p) = rfd::FileDialog::new()
                                        .set_title("Load DatasetProfile JSON")
                                        .add_filter("Profile JSON", &["json"])
                                        .pick_file()
                                    {
                                        match DatasetProfile::load_file(&p) {
                                            Ok(prof) => {
                                                dlg.profile_label = prof.name.clone();
                                                dlg.profile_choice = ProfileChoice::Explicit(prof);
                                                dlg.invalidate_preflight();
                                            }
                                            Err(e) => {
                                                dlg.last_error = Some(format!("profile error: {e}"));
                                            }
                                        }
                                    }
                                }
                            });
                        });
                    });

                    // Output destination
                    let is_bids = dlg.scan.as_ref().is_some_and(|s| s.is_bids);
                    cfg_row(ui, lbl_w, val_w, "Output", |ui| {
                        if is_bids {
                            ui.horizontal_wrapped(|ui| {
                                ui.label(egui::RichText::new("derivatives/").color(theme::text_faint()));
                                let resp = ui.add_enabled(
                                    !busy,
                                    egui::TextEdit::singleline(&mut dlg.pipeline_name)
                                        .desired_width(combo_w.min(200.0)),
                                );
                                if resp.changed() {
                                    dlg.invalidate_preflight();
                                }
                            });
                        } else {
                            ui.horizontal_wrapped(|ui| {
                                if !dlg.write_beside_source {
                                    let lbl = dlg.output_dir.as_ref()
                                        .map(|p| p.display().to_string())
                                        .unwrap_or_else(|| "Pick output folder (non-destructive)…".into());
                                    ui.add(egui::Label::new(
                                        egui::RichText::new(lbl).color(
                                            if dlg.output_dir.is_some() { theme::text_primary() } else { theme::warn() },
                                        ),
                                    ).truncate());
                                    if ui.add_enabled(!busy, egui::Button::new("Choose…")).clicked() {
                                        if let Some(dir) = rfd::FileDialog::new()
                                            .set_title("Choose output directory for _events.tsv + _events.json")
                                            .pick_folder()
                                        {
                                            dlg.output_dir = Some(dir);
                                            dlg.invalidate_preflight();
                                        }
                                    }
                                }
                                if ui.add_enabled(
                                    !busy,
                                    egui::Checkbox::new(&mut dlg.write_beside_source, "Write beside source files"),
                                ).changed() {
                                    dlg.invalidate_preflight();
                                }
                            });
                        }
                    });

                    // Options row
                    cfg_row(ui, lbl_w, val_w, "Options", |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing.x = theme::space::MD;
                            if ui.add_enabled(
                                !busy,
                                egui::Checkbox::new(&mut dlg.allow_interp, "Spline interpolate missing (≤ 25%)"),
                            ).changed() {
                                if !dlg.allow_interp {
                                    dlg.override_interp_cap = false;
                                }
                                dlg.invalidate_preflight();
                            }
                            if ui.add_enabled(
                                !busy && dlg.allow_interp,
                                egui::Checkbox::new(&mut dlg.override_interp_cap, "Override 25% cap"),
                            ).changed() {
                                dlg.invalidate_preflight();
                            }
                            ui.add_enabled(
                                !busy,
                                egui::Checkbox::new(&mut dlg.overwrite, "Overwrite existing"),
                            );
                            if dlg.manifest.as_ref().is_some_and(|m| m.presentation(None) == Presentation::Detection) {
                                ui.label("Threshold:");
                                ui.add_enabled(
                                    !busy,
                                    egui::DragValue::new(&mut dlg.threshold)
                                        .range(0.01..=0.99)
                                        .speed(0.01)
                                        .fixed_decimals(2),
                                );
                            }
                        });
                    });

                    if dlg.manifest.as_ref().is_some_and(|m| !m.is_python()) {
                        cfg_row(ui, lbl_w, val_w, "Runtime", |ui| {
                            ui.horizontal_wrapped(|ui| {
                                use crate::infer::onnx::{
                                    default_intra_threads, default_max_threads,
                                    platform_gpu_label, save_session_config, DevicePref,
                                };
                                let gpu_lbl = platform_gpu_label();
                                let mut changed = false;
                                for pref in DevicePref::all() {
                                    let tip = match pref {
                                        DevicePref::Auto => format!("Use {gpu_lbl} when available and fall back to CPU"),
                                        DevicePref::Cpu  => "Force CPU execution".to_string(),
                                        DevicePref::Gpu  => format!("Prefer {gpu_lbl} (falls back to CPU if unavailable)"),
                                    };
                                    let resp = ui.add_enabled_ui(!busy, |ui| {
                                        theme::chip_toggle(ui, pref.label(), dlg.session_config.device == pref, None)
                                    }).inner.on_hover_text(tip);
                                    if resp.clicked() {
                                        dlg.session_config.device = pref;
                                        changed = true;
                                    }
                                }
                                ui.add_space(theme::space::SM);
                                ui.label(egui::RichText::new("Threads:").color(theme::text_muted()));
                                let def_t = default_intra_threads();
                                let max_t = default_max_threads();
                                let cur_t_lbl = match dlg.session_config.intra_threads {
                                    None => format!("Auto ({def_t})"),
                                    Some(n) => n.clamp(1, max_t).to_string(),
                                };
                                ui.add_enabled_ui(!busy, |ui| {
                                    egui::ComboBox::from_id_salt(ui.id().with("batch_infer_threads"))
                                        .selected_text(cur_t_lbl)
                                        .width(92.0)
                                        .show_ui(ui, |ui| {
                                            if ui.selectable_label(dlg.session_config.intra_threads.is_none(), format!("Auto ({def_t})")).clicked() {
                                                dlg.session_config.intra_threads = None;
                                                changed = true;
                                            }
                                            let mut presets: Vec<usize> = [1, 2, 4, 8, 16, max_t]
                                                .into_iter()
                                                .filter(|&n| n >= 1 && n <= max_t)
                                                .collect();
                                            presets.sort_unstable();
                                            presets.dedup();
                                            for n in presets {
                                                if ui.selectable_label(dlg.session_config.intra_threads == Some(n), format!("{n}")).clicked() {
                                                    dlg.session_config.intra_threads = Some(n);
                                                    changed = true;
                                                }
                                            }
                                        });
                                });
                                if changed {
                                    let _ = save_session_config(&dlg.session_config);
                                }
                            });
                        });
                    }
                });

                if let Some(err) = &dlg.model_error {
                    ui.add_space(theme::space::XS);
                    ui.label(egui::RichText::new(err).color(theme::error()));
                }

                ui.add_space(theme::space::SM);

                // ── Preflight summary strip & filter chips ────────────────────────
                let n_ready   = dlg.rows.iter().filter(|r| r.status == PreflightStatus::Ready).count();
                let n_adapted = dlg.rows.iter().filter(|r| r.status == PreflightStatus::Adapted).count();
                let n_blocked = dlg.rows.iter().filter(|r| r.status == PreflightStatus::Blocked).count();

                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = theme::space::SM;
                    if dlg.preflight_job.is_some() {
                        ui.spinner();
                        ui.label(egui::RichText::new("Scanning headers (zero-decode)…").color(theme::text_muted()));
                    } else {
                        let chip = |ui: &mut egui::Ui, active: bool, text: &str, col: egui::Color32| -> bool {
                            let rt = egui::RichText::new(text).size(theme::text::MICRO).color(
                                if active { theme::text_primary() } else { col },
                            );
                            ui.selectable_label(active, rt).clicked()
                        };
                        if chip(ui, dlg.filter == StatusFilter::All, &format!("All ({})", dlg.rows.len()), theme::text_muted()) {
                            dlg.filter = StatusFilter::All;
                        }
                        if chip(ui, dlg.filter == StatusFilter::Ready, &format!("Ready ({n_ready})"), theme::success()) {
                            dlg.filter = StatusFilter::Ready;
                        }
                        if chip(ui, dlg.filter == StatusFilter::Adapted, &format!("Adapted ({n_adapted})"), theme::warn()) {
                            dlg.filter = StatusFilter::Adapted;
                        }
                        if chip(ui, dlg.filter == StatusFilter::Blocked, &format!("Blocked ({n_blocked})"), theme::error()) {
                            dlg.filter = StatusFilter::Blocked;
                        }
                    }
                });

                ui.add_space(theme::space::XS);

                // ── Preflight Readiness Matrix table ──────────────────────────────
                let table_h = (ui.available_height() - 88.0).max(160.0);
                egui::ScrollArea::both()
                    .id_salt(ui.id().with("batch_infer_scroll"))
                    .max_height(table_h)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        if dlg.rows.is_empty() && dlg.preflight_job.is_none() {
                            ui.add_space(theme::space::MD);
                            let msg = if dlg.root.is_none() {
                                "Choose a BIDS dataset or recording folder above."
                            } else if dlg.manifest.is_none() {
                                "Select a model manifest above to run zero-decode preflight."
                            } else {
                                "No .edf, .bdf, .vhdr, or .xdf recordings found in this folder."
                            };
                            ui.label(egui::RichText::new(msg).color(theme::text_faint()));
                        } else {
                            egui::Grid::new("batch_infer_matrix")
                                .striped(true)
                                .num_columns(7)
                                .spacing([theme::space::SM, theme::space::XS])
                                .show(ui, |ui| {
                                    for hdr in ["", "Status", "File", "Ch", "Rate", "Dur / Win", "Notes"] {
                                        ui.label(egui::RichText::new(hdr).size(theme::text::MICRO).color(theme::text_faint()));
                                    }
                                    ui.end_row();

                                    for (i, row) in dlg.rows.iter().enumerate() {
                                        let show = match dlg.filter {
                                            StatusFilter::All     => true,
                                            StatusFilter::Ready   => row.status == PreflightStatus::Ready,
                                            StatusFilter::Adapted => row.status == PreflightStatus::Adapted,
                                            StatusFilter::Blocked => row.status == PreflightStatus::Blocked,
                                        };
                                        if !show { continue; }

                                        let mut checked = dlg.selected.get(i).copied().unwrap_or(false);
                                        let can_check = !busy && row.status != PreflightStatus::Blocked;
                                        if ui.add_enabled(can_check, egui::Checkbox::without_text(&mut checked)).changed() {
                                            if let Some(slot) = dlg.selected.get_mut(i) {
                                                *slot = checked;
                                            }
                                        }

                                        // Status badge (post-run status takes precedence when present).
                                        let (st_lbl, st_col) = match dlg.records.get(&row.index) {
                                            Some(r) => match r.status {
                                                FileRunStatus::Scored          => ("Scored",  theme::success()),
                                                FileRunStatus::SkippedBlocked  => ("Blocked", theme::error()),
                                                FileRunStatus::SkippedExisting => ("Exists",  theme::text_faint()),
                                                FileRunStatus::Failed          => ("Failed",  theme::error()),
                                                FileRunStatus::Cancelled       => ("Stopped", theme::warn()),
                                            },
                                            None => match row.status {
                                                PreflightStatus::Ready   => ("Ready",   theme::success()),
                                                PreflightStatus::Adapted => ("Adapted", theme::warn()),
                                                PreflightStatus::Blocked => ("Blocked", theme::error()),
                                            },
                                        };
                                        ui.label(egui::RichText::new(st_lbl).size(theme::text::MICRO).color(st_col));

                                        let rel = row.entry.rel_path.to_string_lossy();
                                        let tip = match &row.xdf_stream_name {
                                            Some(sn) => format!(
                                                "{}\nXDF stream: {sn}\nOutput: {}",
                                                row.entry.path.display(), row.output_tsv.display()
                                            ),
                                            None => format!(
                                                "{}\nOutput: {}",
                                                row.entry.path.display(), row.output_tsv.display()
                                            ),
                                        };
                                        ui.add(egui::Label::new(
                                            egui::RichText::new(rel.as_ref()).size(theme::text::MICRO),
                                        ).truncate()).on_hover_text(tip);

                                        ui.label(egui::RichText::new(format!("{}", row.n_channels))
                                            .num().size(theme::text::MICRO).color(theme::text_muted()));

                                        let rate_s = row.sfreq.map_or_else(|| "?".into(), |sf| format!("{sf:.0} Hz"));
                                        ui.label(egui::RichText::new(rate_s)
                                            .num().size(theme::text::MICRO).color(theme::text_muted()));

                                        let dw = match (row.duration_s, row.windows) {
                                            (Some(d), Some(w)) => format!("{} · {w}w", format_duration_short(d)),
                                            (Some(d), None)    => format_duration_short(d),
                                            _                  => "on read".into(),
                                        };
                                        ui.label(egui::RichText::new(dw)
                                            .num().size(theme::text::MICRO).color(theme::text_muted()));

                                        let note = match dlg.records.get(&row.index) {
                                            Some(r) if r.status == FileRunStatus::Failed =>
                                                r.error.clone().unwrap_or_else(|| "failed".into()),
                                            Some(r) if r.status == FileRunStatus::Scored => {
                                                let mut parts = vec![format!("{} ev", r.events_written)];
                                                if let Some(c) = r.mean_confidence {
                                                    parts.push(format!("conf {:.0}%", c * 100.0));
                                                }
                                                if let Some(b) = r.bad_overlap_pct {
                                                    if b >= 0.1 {
                                                        parts.push(format!("BAD {b:.1}%"));
                                                    }
                                                }
                                                if !r.trust_warnings.is_empty() {
                                                    parts.push(format!("{} {}", icon::WARNING, r.trust_warnings[0]));
                                                }
                                                parts.join(" · ")
                                            }
                                            _ => match row.status {
                                                PreflightStatus::Blocked =>
                                                    row.reason.clone().unwrap_or_else(|| "blocked".into()),
                                                PreflightStatus::Adapted => {
                                                    let mut s = row.adaptations.join("; ");
                                                    if row.output_exists && !dlg.overwrite {
                                                        s.push_str(" · exists");
                                                    }
                                                    s
                                                }
                                                PreflightStatus::Ready => {
                                                    if row.output_exists && !dlg.overwrite {
                                                        "output exists (skip)".into()
                                                    } else {
                                                        "exact fit".into()
                                                    }
                                                }
                                            },
                                        };
                                        let note_col = match dlg.records.get(&row.index) {
                                            Some(r) if r.status == FileRunStatus::Failed => theme::error(),
                                            Some(r) if !r.trust_warnings.is_empty()      => theme::warn(),
                                            _ if row.status == PreflightStatus::Blocked  => theme::error(),
                                            _ if row.status == PreflightStatus::Adapted  => theme::warn(),
                                            _                                            => theme::text_faint(),
                                        };
                                        ui.add(egui::Label::new(
                                            egui::RichText::new(&note).size(theme::text::MICRO).color(note_col),
                                        ).truncate()).on_hover_text(&note);
                                        ui.end_row();
                                    }
                                });
                        }
                    });

                ui.add_space(theme::space::SM);
                ui.separator();
                ui.add_space(theme::space::XS);

                // ── Footer action bar / live progress ─────────────────────────────
                if let Some(job) = dlg.run_job.as_ref() {
                    let frac = if job.file_total > 0 {
                        let win_f = if job.win_total > 0 {
                            job.win_done as f32 / job.win_total as f32
                        } else {
                            0.0
                        };
                        ((job.file_pos as f32 + win_f) / job.file_total as f32).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let txt = if job.current_file.is_empty() {
                        format!("Loading model… ({}/{})", job.file_pos, job.file_total)
                    } else if job.win_total > 0 {
                        format!(
                            "Scoring {}/{}: {} ({}/{} windows)",
                            job.file_pos + 1, job.file_total, job.current_file, job.win_done, job.win_total,
                        )
                    } else {
                        format!("Scoring {}/{}: {}", job.file_pos + 1, job.file_total, job.current_file)
                    };
                    ui.horizontal(|ui| {
                        ui.add(egui::ProgressBar::new(frac).text(txt).desired_width(ui.available_width() - 90.0));
                        if ui.button(egui::RichText::new("Cancel").color(theme::error())).clicked() {
                            job.cancel.store(true, Ordering::Relaxed);
                        }
                    });
                } else {
                    let selected_indices: Vec<usize> = dlg.rows.iter().enumerate()
                        .filter(|(i, r)| {
                            dlg.selected.get(*i).copied().unwrap_or(false)
                                && r.status != PreflightStatus::Blocked
                        })
                        .map(|(i, _)| i)
                        .collect();
                    let failed_indices: Vec<usize> = dlg.records.values()
                        .filter(|r| r.status == FileRunStatus::Failed)
                        .map(|r| r.index)
                        .collect();
                    let missing_graph = dlg.needs_graph_override() && dlg.graph_override.is_none();
                    let missing_out   = dlg.effective_layout().is_none();
                    let python_untrusted: Option<(PathBuf, String)> = dlg.manifest.as_ref()
                        .filter(|m| m.is_python())
                        .and_then(|m| {
                            let dir = dlg.model_path.as_ref()
                                .and_then(|p| p.parent())
                                .unwrap_or(std::path::Path::new("."));
                            match crate::infer::python_runner::script_trust_info(m, dir) {
                                Ok((p, sha, false)) => Some((p, sha)),
                                _ => None,
                            }
                        });
                    let can_run = dlg.preflight_job.is_none()
                        && dlg.manifest.is_some()
                        && !selected_indices.is_empty()
                        && !missing_graph
                        && !missing_out
                        && python_untrusted.is_none();

                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing.x = theme::space::SM;
                        if let Some((ref py_path, ref sha)) = python_untrusted {
                            if ui.button(egui::RichText::new(format!("{}  Trust Python script", icon::WARNING)).color(theme::warn()))
                                .on_hover_text(format!("{}\nSHA-256: {}…", py_path.display(), sha.get(..16).unwrap_or(sha)))
                                .clicked()
                            {
                                let _ = crate::script::trust::record_trusted(py_path, sha);
                            }
                        }
                        let run_lbl = format!("{}  Run batch ({})", icon::PLAY, selected_indices.len());
                        let run_clicked = if can_run {
                            ui.primary_button(&run_lbl).clicked()
                        } else {
                            ui.add_enabled(false, egui::Button::new(&run_lbl)).clicked()
                        };
                        if run_clicked {
                            // Include blocked rows in the run list only if we want them recorded in QC:
                            // pass all rows whose index is selected OR blocked so QC TSV reflects the cohort.
                            let mut run_list = selected_indices.clone();
                            for (i, r) in dlg.rows.iter().enumerate() {
                                if r.status == PreflightStatus::Blocked && !run_list.contains(&i) {
                                    run_list.push(i);
                                }
                            }
                            run_list.sort_unstable();
                            dlg.records.clear();
                            dlg.start_run(run_list, mains_hz, &ctx);
                        }

                        if !failed_indices.is_empty() {
                            let retry_lbl = format!("{}  Retry failed ({})", icon::ARROW_COUNTER_CLOCKWISE, failed_indices.len());
                            if ui.button(egui::RichText::new(retry_lbl).color(theme::warn())).clicked() {
                                let mut retry = failed_indices;
                                retry.sort_unstable();
                                dlg.start_run(retry, mains_hz, &ctx);
                            }
                        }

                        if missing_out {
                            ui.label(egui::RichText::new("Pick an output folder or enable 'Write beside source files'")
                                .size(theme::text::MICRO).color(theme::warn()));
                        } else if missing_graph {
                            ui.label(egui::RichText::new("Select the v1 .onnx graph file above")
                                .size(theme::text::MICRO).color(theme::warn()));
                        }
                    });

                    if let Some(err) = &dlg.last_error {
                        ui.add_space(theme::space::XS);
                        ui.label(egui::RichText::new(err).size(theme::text::MICRO).color(theme::error()));
                    } else if let Some(qc) = &dlg.last_qc_path {
                        let scored  = dlg.records.values().filter(|r| r.status == FileRunStatus::Scored).count();
                        let skipped = dlg.records.values().filter(|r| matches!(
                            r.status, FileRunStatus::SkippedBlocked | FileRunStatus::SkippedExisting
                        )).count();
                        let failed  = dlg.records.values().filter(|r| r.status == FileRunStatus::Failed).count();
                        ui.add_space(theme::space::XS);
                        ui.label(egui::RichText::new(format!(
                            "Done: {scored} scored · {skipped} skipped · {failed} failed  ·  QC: {}",
                            qc.display(),
                        )).size(theme::text::MICRO).color(
                            if failed > 0 { theme::warn() } else { theme::success() },
                        ));
                    }
                }
        });

    resp.clicked()
}
