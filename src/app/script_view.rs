//! Lightweight `Pane::Script` workspace tab — run out-of-process Python scripts
//! (`phasic-script/v1`) over an open recording (finite or live LSL snapshot) or
//! standalone with zero recordings open, inspect `# phasic:param` controls, apply
//! annotations / derived channels / prediction lanes / bad-channel flags / seek /
//! model hand-off, inspect metrics & logs, or edit in an external editor with
//! auto-reload on save.

use std::collections::BTreeMap;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc::{Receiver, TryRecvError};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use eframe::egui;
use egui_phosphor::regular as icon;

use crate::io::{Annotation, ExportData};
use crate::script::env::{
    detect_python_envs, load_env_config, probe_env, save_env_config, PythonEnv, PythonEnvConfig,
};
use crate::script::params::{
    default_param_values, params_to_json, parse_script_params, ParamKind, ParamSpec, ParamValue,
};
use crate::script::templates::TEMPLATES;
use crate::script::{
    run_script_blocking, AnnotationItem, ChannelDesc, RequestMeta, ScriptError, ScriptMode,
    ScriptOutput, ScriptProgress, ScriptRunOpts,
};
use crate::ui::theme::{self, UiExt};

use super::document::ExportPlan;
use super::{DocId, Document};

/// Action bubbled up from `Pane::Script` to `App` after the tile tree renders.
pub(crate) enum ScriptAction {
    MergeAnnotations {
        doc_id:  DocId,
        anns:    Vec<Annotation>,
        replace: bool,
        label:   String,
    },
    OpenDerivedTab {
        title: String,
        data:  ExportData,
        anns:  Vec<Annotation>,
        #[cfg(feature = "onnx")]
        preds: Option<(String, PathBuf, crate::infer::Predictions, Duration)>,
        #[cfg(feature = "onnx")]
        run_model: Option<String>,
    },
    #[cfg(feature = "onnx")]
    ApplyPredictions {
        doc_id:      DocId,
        name:        String,
        script_path: PathBuf,
        preds:       crate::infer::Predictions,
        elapsed:     Duration,
    },
    #[cfg(feature = "onnx")]
    ClearPredictions {
        doc_id: DocId,
    },
    FlagBadChannels {
        doc_id: DocId,
        names:  Vec<String>,
    },
    SeekTo {
        doc_id: DocId,
        time_s: f64,
    },
    #[cfg(feature = "onnx")]
    RunModel {
        doc_id:     DocId,
        model_spec: String,
    },
    #[cfg(not(feature = "onnx"))]
    OpenModelsPreview,
}

enum PendingReplace {
    Template(usize),
    File(PathBuf),
}

struct RunningScript {
    progress:     Arc<ScriptProgress>,
    rx:           Receiver<Result<ScriptOutput, ScriptError>>,
    started:      Instant,
    doc_id:       Option<DocId>,
    script_label: String,
    script_path:  PathBuf,
}

struct UvInstallJob {
    progress:  Arc<crate::app::model_install::InstallProgress>,
    rx:        Receiver<Result<(PathBuf, String), crate::app::model_install::InstallError>>,
    run_after: bool,
}

/// State owned by one `Pane::Script` workspace tab.
pub(crate) struct ScriptView {
    pub doc:                  Option<DocId>,
    script_path:              Option<PathBuf>,
    code:                     String,
    saved_code:               String,
    last_mtime:               Option<SystemTime>,
    last_poll:                Instant,
    auto_reload:              bool,
    disk_changed_while_dirty: bool,
    use_edited_signal:        bool,
    env_config:               PythonEnvConfig,
    detected_envs:            Vec<(String, PythonEnv)>,
    uv_available:             Option<bool>,
    bg_envs:                  Option<Receiver<(bool, Vec<(String, PythonEnv)>)>>,
    uv_install:               Option<UvInstallJob>,
    pending_run_after_uv:     bool,
    bg_probe:                 Option<Receiver<Result<String, String>>>,
    env_probe_msg:            Option<(bool, String)>,
    pending_trust:            Option<(PathBuf, String)>,
    pending_replace:          Option<PendingReplace>,
    param_specs:              Vec<ParamSpec>,
    param_values:             BTreeMap<String, ParamValue>,
    param_code_sig:           u64,
    job:                      Option<RunningScript>,
    last_output:              Option<(Option<DocId>, String, PathBuf, ScriptOutput)>,
    last_error:               Option<String>,
    logs:                     Vec<String>,
    note:                     Option<(bool, String)>,
    applied_annotations:      bool,
    applied_predictions:      bool,
    output_open:              bool,
    opened_derived_note:      Option<String>,
    ran_model_note:           Option<String>,
}

fn hash_code(s: &str) -> u64 {
    let mut h = DefaultHasher::new();
    s.hash(&mut h);
    h.finish()
}

fn spawn_env_detect(saved: Vec<PathBuf>) -> Receiver<(bool, Vec<(String, PythonEnv)>)> {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let uv_ok = crate::script::env::find_uv().is_some();
        let envs = detect_python_envs(&saved);
        let _ = tx.send((uv_ok, envs));
    });
    rx
}

impl ScriptView {
    pub(crate) fn new(doc: Option<DocId>) -> Self {
        let tpl = &TEMPLATES[0];
        let env_config = load_env_config();
        let seed_envs = vec![(env_config.active.short_label(), env_config.active.clone())];
        let bg_envs = Some(spawn_env_detect(env_config.saved_executables.clone()));
        let code = tpl.code.to_string();
        let param_specs = parse_script_params(&code);
        let param_values = default_param_values(&param_specs);
        let param_code_sig = hash_code(&code);
        Self {
            doc,
            script_path: None,
            saved_code: code.clone(),
            code,
            last_mtime: None,
            last_poll: Instant::now(),
            auto_reload: true,
            disk_changed_while_dirty: false,
            use_edited_signal: true,
            env_config,
            detected_envs: seed_envs,
            uv_available: None,
            bg_envs,
            uv_install: None,
            pending_run_after_uv: false,
            bg_probe: None,
            env_probe_msg: None,
            pending_trust: None,
            pending_replace: None,
            param_specs,
            param_values,
            param_code_sig,
            job: None,
            last_output: None,
            last_error: None,
            logs: Vec::new(),
            note: None,
            applied_annotations: false,
            applied_predictions: false,
            output_open: true,
            opened_derived_note: None,
            ran_model_note: None,
        }
    }

    pub(crate) fn is_dirty(&self) -> bool {
        self.code != self.saved_code
    }

    /// Progress percentage `0..=100` while a script is running (for the tab title).
    pub(crate) fn active_pct(&self) -> Option<u8> {
        let j = self.job.as_ref()?;
        if j.progress.is_preparing() {
            return None;
        }
        Some((j.progress.fraction().clamp(0.0, 1.0) * 100.0).round() as u8)
    }

    fn sync_params(&mut self) {
        let sig = hash_code(&self.code);
        if sig == self.param_code_sig {
            return;
        }
        self.param_code_sig = sig;
        let specs = parse_script_params(&self.code);
        let mut next_vals = BTreeMap::new();
        for s in &specs {
            let kept = self.param_values.get(&s.key).and_then(|old| {
                match (old, &s.default) {
                    (ParamValue::Float(v), ParamValue::Float(_)) => Some(ParamValue::Float(*v)),
                    (ParamValue::Int(v), ParamValue::Int(_)) => Some(ParamValue::Int(*v)),
                    (ParamValue::Bool(v), ParamValue::Bool(_)) => Some(ParamValue::Bool(*v)),
                    (ParamValue::Str(v), ParamValue::Str(_)) => {
                        if let ParamKind::Choice { options } = &s.kind {
                            if options.contains(v) {
                                Some(ParamValue::Str(v.clone()))
                            } else {
                                None
                            }
                        } else {
                            Some(ParamValue::Str(v.clone()))
                        }
                    }
                    (ParamValue::Channel(v), ParamValue::Channel(_)) => Some(ParamValue::Channel(*v)),
                    _ => None,
                }
            });
            next_vals.insert(s.key.clone(), kept.unwrap_or_else(|| s.default.clone()));
        }
        self.param_specs = specs;
        self.param_values = next_vals;
    }

    /// Poll in-flight script job, background env detection, and env probe.
    pub(crate) fn poll_job(&mut self) -> bool {
        let mut changed = false;

        if let Some(rx) = self.bg_envs.as_ref() {
            match rx.try_recv() {
                Ok((uv_ok, envs)) => {
                    self.bg_envs = None;
                    self.uv_available = Some(uv_ok);
                    if !envs.is_empty() {
                        self.detected_envs = envs;
                    }
                    changed = true;
                }
                Err(TryRecvError::Disconnected) => {
                    self.bg_envs = None;
                    changed = true;
                }
                Err(TryRecvError::Empty) => {}
            }
        }

        if let Some(inst) = self.uv_install.as_ref() {
            match inst.rx.try_recv() {
                Ok(res) => {
                    let done = self.uv_install.take().unwrap();
                    match res {
                        Ok((_path, ver)) => {
                            self.uv_available = Some(true);
                            self.env_config.active = PythonEnv::UvRun;
                            let _ = save_env_config(&self.env_config);
                            self.refresh_envs();
                            self.env_probe_msg = Some((
                                true,
                                format!("Installed {ver} — ready to run Python scripts."),
                            ));
                            self.last_error = None;
                            if done.run_after {
                                self.pending_run_after_uv = true;
                            }
                        }
                        Err(crate::app::model_install::InstallError::Cancelled) => {
                            self.env_probe_msg = Some((false, "uv installation cancelled.".into()));
                        }
                        Err(e) => {
                            self.env_probe_msg = Some((false, format!("Could not install uv: {e}")));
                        }
                    }
                    changed = true;
                }
                Err(TryRecvError::Disconnected) => {
                    self.uv_install = None;
                    self.env_probe_msg = Some((false, "uv installer terminated unexpectedly.".into()));
                    changed = true;
                }
                Err(TryRecvError::Empty) => {}
            }
        }

        if let Some(rx) = self.bg_probe.as_ref() {
            match rx.try_recv() {
                Ok(res) => {
                    self.bg_probe = None;
                    self.env_probe_msg = Some(match res {
                        Ok(v) => (true, v),
                        Err(e) => (false, e),
                    });
                    changed = true;
                }
                Err(TryRecvError::Disconnected) => {
                    self.bg_probe = None;
                    self.env_probe_msg = Some((false, "Environment probe terminated unexpectedly.".into()));
                    changed = true;
                }
                Err(TryRecvError::Empty) => {}
            }
        }

        if let Some(j) = self.job.as_ref() {
            match j.rx.try_recv() {
                Ok(res) => {
                    let done = self.job.take().unwrap();
                    match res {
                        Ok(out) => {
                            self.logs = out.logs.clone();
                            self.last_error = None;
                            self.last_output = Some((done.doc_id, done.script_label, done.script_path, out));
                            self.applied_annotations = false;
                            self.applied_predictions = false;
                            self.opened_derived_note = None;
                            self.ran_model_note = None;
                        }
                        Err(ScriptError::Cancelled) => {
                            self.logs = done.progress.logs_snapshot();
                            self.last_error = Some("Cancelled.".into());
                        }
                        Err(e) => {
                            self.logs = done.progress.logs_snapshot();
                            self.last_error = Some(e.to_string());
                        }
                    }
                    changed = true;
                }
                Err(TryRecvError::Disconnected) => {
                    let done = self.job.take().unwrap();
                    self.logs = done.progress.logs_snapshot();
                    self.last_error = Some("Script worker terminated unexpectedly.".into());
                    changed = true;
                }
                Err(TryRecvError::Empty) => {}
            }
        }

        changed
    }

    fn load_template(&mut self, idx: usize) {
        if let Some(tpl) = TEMPLATES.get(idx) {
            self.code = tpl.code.to_string();
            self.saved_code = tpl.code.to_string();
            self.script_path = None;
            self.last_mtime = None;
            self.disk_changed_while_dirty = false;
            self.pending_trust = None;
            self.pending_replace = None;
            self.applied_annotations = false;
            self.applied_predictions = false;
            self.opened_derived_note = None;
            self.ran_model_note = None;
            self.note = Some((true, format!("Loaded template: {}", tpl.name)));
            self.sync_params();
        }
    }

    fn load_from_path(&mut self, path: PathBuf) {
        match std::fs::read_to_string(&path) {
            Ok(text) => {
                let mtime = std::fs::metadata(&path).and_then(|m| m.modified()).ok();
                self.code = text.clone();
                self.saved_code = text;
                self.script_path = Some(path);
                self.last_mtime = mtime;
                self.disk_changed_while_dirty = false;
                self.pending_trust = None;
                self.pending_replace = None;
                self.applied_annotations = false;
                self.applied_predictions = false;
                self.opened_derived_note = None;
                self.ran_model_note = None;
                self.note = None;
                self.sync_params();
            }
            Err(e) => {
                self.note = Some((false, format!("Could not open {}: {e}", path.display())));
            }
        }
    }

    fn request_replace(&mut self, target: PendingReplace) {
        if self.is_dirty() {
            self.pending_replace = Some(target);
        } else {
            self.apply_replace(target);
        }
    }

    fn apply_replace(&mut self, target: PendingReplace) {
        match target {
            PendingReplace::Template(idx) => self.load_template(idx),
            PendingReplace::File(path) => self.load_from_path(path),
        }
    }

    fn save_to_path(&mut self, path: PathBuf) -> bool {
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        match std::fs::write(&path, &self.code) {
            Ok(()) => {
                let mtime = std::fs::metadata(&path).and_then(|m| m.modified()).ok();
                self.saved_code = self.code.clone();
                self.script_path = Some(path.clone());
                self.last_mtime = mtime;
                self.disk_changed_while_dirty = false;
                // User just saved this exact content inside Phasic — trust it automatically.
                let sha = crate::script::trust::sha256_hex(self.code.as_bytes());
                let _ = crate::script::trust::record_trusted(&path, &sha);
                if let Some(parent) = path.parent() {
                    if crate::paths::user_scripts_dir().as_deref() == Some(parent) {
                        let _ = crate::script::sdk::ensure_sdk_stub(parent);
                    }
                }
                self.pending_trust = None;
                self.note = Some((true, format!("Saved {}.", path.display())));
                true
            }
            Err(e) => {
                self.note = Some((false, format!("Could not save {}: {e}", path.display())));
                false
            }
        }
    }

    fn poll_external_reload(&mut self) {
        if !self.auto_reload {
            return;
        }
        let Some(path) = self.script_path.as_ref() else {
            return;
        };
        if self.last_poll.elapsed() < Duration::from_millis(500) {
            return;
        }
        self.last_poll = Instant::now();
        let Ok(mtime) = std::fs::metadata(path).and_then(|m| m.modified()) else {
            return;
        };
        if self.last_mtime == Some(mtime) {
            return;
        }
        if !self.is_dirty() {
            if let Ok(text) = std::fs::read_to_string(path) {
                self.code = text.clone();
                self.saved_code = text;
                self.last_mtime = Some(mtime);
                self.disk_changed_while_dirty = false;
                self.note = Some((true, "Reloaded from disk.".into()));
                self.sync_params();
            }
        } else {
            self.disk_changed_while_dirty = true;
        }
    }

    fn refresh_envs(&mut self) {
        self.bg_envs = Some(spawn_env_detect(self.env_config.saved_executables.clone()));
    }

    fn spawn_probe(&mut self, ctx: &egui::Context) {
        let env = self.env_config.active.clone();
        let ctx_bg = ctx.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let res = probe_env(&env);
            let _ = tx.send(res);
            ctx_bg.request_repaint();
        });
        self.env_probe_msg = None;
        self.bg_probe = Some(rx);
    }

    fn spawn_uv_install(&mut self, ctx: &egui::Context, run_after: bool) {
        if self.uv_install.is_some() {
            return;
        }
        let progress = Arc::new(crate::app::model_install::InstallProgress::new_tools_only());
        let prog_bg = Arc::clone(&progress);
        let ctx_bg = ctx.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let tick = || ctx_bg.request_repaint();
            let res = crate::app::model_install::install_uv(&prog_bg, &tick);
            let _ = tx.send(res);
            ctx_bg.request_repaint();
        });
        self.env_probe_msg = None;
        self.uv_install = Some(UvInstallJob { progress, rx, run_after });
    }
}

/// Open a saved `.py` script file with the operating system's default editor.
pub(crate) fn open_in_external_editor(path: &Path) -> Result<(), String> {
    if !path.is_file() {
        return Err(format!("file does not exist: {}", path.display()));
    }
    #[cfg(target_os = "macos")]
    let mut cmd = {
        let mut c = Command::new("open");
        c.arg(path);
        c
    };
    #[cfg(target_os = "windows")]
    let mut cmd = {
        let mut c = Command::new("cmd");
        crate::script::env::hide_console_window(&mut c);
        c.args(["/C", "start", ""]).arg(path);
        c
    };
    #[cfg(all(unix, not(target_os = "macos")))]
    let mut cmd = {
        let mut c = Command::new("xdg-open");
        c.arg(path);
        c
    };
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map(|_| ())
        .map_err(|e| format!("could not launch external editor: {e}"))
}

fn list_user_scripts() -> Vec<PathBuf> {
    let Some(dir) = crate::paths::user_scripts_dir() else {
        return Vec::new();
    };
    let Ok(rd) = std::fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("py"))
        })
        .collect();
    files.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
    files
}

/// Render the `Pane::Script` tab. Returns `true` if the user interacted with the pane.
pub(crate) fn render(
    ui:         &mut egui::Ui,
    view:       &mut ScriptView,
    documents:  &[Document],
    action_out: &mut Option<ScriptAction>,
) -> bool {
    let ctx = ui.ctx().clone();
    let resp = ui.interact(ui.max_rect(), ui.id().with("script_pane"), egui::Sense::click());

    view.poll_job();
    view.poll_external_reload();
    view.sync_params();

    if view.job.is_some() || view.bg_envs.is_some() || view.bg_probe.is_some() || view.uv_install.is_some() {
        ctx.request_repaint_after(Duration::from_millis(100));
    }

    let target_doc = view.doc.and_then(|id| documents.iter().find(|d| d.id == id));
    let busy = view.job.is_some() || view.uv_install.is_some();
    // Capture true pane width BEFORE rendering any toolbars so wrapped controls never
    // inflate `available_width()` or shift the pane leftward in side-by-side splits.
    let pane_w = ui.available_width().max(260.0);
    let compact = pane_w < 680.0;
    let wide = pane_w >= 760.0;

    let editor_id = ui.id().with("sc_code_edit");
    let loading_doc = target_doc.is_some_and(|d| d.source.is_none());
    let mod_k = if ctx.os() == egui::os::OperatingSystem::Mac { "Cmd" } else { "Ctrl" };
    let mut trigger_run = false;
    if !busy && !loading_doc && std::mem::take(&mut view.pending_run_after_uv) {
        trigger_run = true;
    }
    if !busy
        && !loading_doc
        && ui.memory(|m| m.has_focus(editor_id))
        && ui.ctx().input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::Enter))
    {
        trigger_run = true;
    }

    // ── 1. Top bar (strictly left-to-right; never overflows narrow side splits) ──
    theme::pane_bar_wrapped(ui, |ui| {
        ui.set_max_width(pane_w);
        if compact {
            ui.spacing_mut().item_spacing.x = theme::space::SM;
        }
        ui.label(egui::RichText::new(icon::CODE).size(theme::text::BODY).color(theme::accent()));
        let title = if view.is_dirty() { "Script *" } else { "Script" };
        ui.label(egui::RichText::new(title).size(theme::text::BODY).strong().color(theme::text_primary()));
        if !compact {
            theme::bar_divider(ui);
        }

        if documents.is_empty() {
            ui.label(egui::RichText::new("Standalone")
                .size(theme::text::SMALL).color(theme::text_faint()))
                .on_hover_text("No recording open — scripts can still load or synthesize signals and return a derived tab");
        } else {
            let sel_name = match target_doc {
                Some(d) => {
                    let base = d.file_name.as_deref().unwrap_or("(unsaved)");
                    if d.is_live() {
                        format!("{base} (live)")
                    } else {
                        base.to_string()
                    }
                }
                None => "(None — standalone)".to_string(),
            };
            egui::ComboBox::from_id_salt(ui.id().with("sc_doc_pick"))
                .selected_text(egui::RichText::new(sel_name).size(theme::text::SMALL))
                .width(if compact { 112.0 } else { 185.0 })
                .show_ui(ui, |ui| {
                    if ui.selectable_label(view.doc.is_none(), "(None — standalone)").clicked() {
                        view.doc = None;
                    }
                    for d in documents {
                        let base = d.file_name.as_deref().unwrap_or("(unsaved)");
                        let lbl = if d.is_live() {
                            format!("{base} (live)")
                        } else {
                            base.to_string()
                        };
                        if ui.selectable_label(view.doc == Some(d.id), lbl).clicked() {
                            view.doc = Some(d.id);
                        }
                    }
                });
        }

        ui.menu_button(format!("Templates {}", icon::CARET_DOWN), |ui| {
            for (idx, tpl) in TEMPLATES.iter().enumerate() {
                if ui
                    .add_enabled(!busy, egui::Button::new(tpl.name))
                    .on_hover_text(tpl.description)
                    .clicked()
                {
                    view.request_replace(PendingReplace::Template(idx));
                    ui.close_menu();
                }
            }
        });

        ui.menu_button(format!("File {}", icon::CARET_DOWN), |ui| {
            if ui.add_enabled(!busy, egui::Button::new(format!("{}  Open…", icon::FOLDER_OPEN))).clicked() {
                let mut dlg = rfd::FileDialog::new()
                    .set_title("Open Python script")
                    .add_filter("Python script", &["py"]);
                if let Some(dir) = crate::paths::user_scripts_dir().filter(|d| d.is_dir()) {
                    dlg = dlg.set_directory(dir);
                }
                if let Some(p) = dlg.pick_file() {
                    view.request_replace(PendingReplace::File(p));
                }
                ui.close_menu();
            }
            if ui.add_enabled(
                !busy && (view.is_dirty() || view.script_path.is_none()),
                egui::Button::new(format!("{}  Save", icon::FLOPPY_DISK)),
            ).clicked() {
                if let Some(p) = view.script_path.clone() {
                    view.save_to_path(p);
                } else {
                    let mut dlg = rfd::FileDialog::new()
                        .set_title("Save Python script")
                        .set_file_name("phasic_script.py")
                        .add_filter("Python script", &["py"]);
                    if let Some(dir) = crate::paths::user_scripts_dir() {
                        let _ = std::fs::create_dir_all(&dir);
                        dlg = dlg.set_directory(dir);
                    }
                    if let Some(p) = dlg.save_file() {
                        view.save_to_path(p);
                    }
                }
                ui.close_menu();
            }
            if ui.add_enabled(!busy, egui::Button::new("Save as…")).clicked() {
                let mut dlg = rfd::FileDialog::new()
                    .set_title("Save Python script as…")
                    .set_file_name(
                        view.script_path
                            .as_ref()
                            .and_then(|p| p.file_name())
                            .and_then(|s| s.to_str())
                            .unwrap_or("phasic_script.py"),
                    )
                    .add_filter("Python script", &["py"]);
                if let Some(dir) = crate::paths::user_scripts_dir() {
                    let _ = std::fs::create_dir_all(&dir);
                    dlg = dlg.set_directory(dir);
                }
                if let Some(p) = dlg.save_file() {
                    view.save_to_path(p);
                }
                ui.close_menu();
            }
            ui.separator();
            ui.menu_button("My Scripts", |ui| {
                let scripts = list_user_scripts();
                if scripts.is_empty() {
                    ui.label(egui::RichText::new("(No saved scripts yet)")
                        .size(theme::text::SMALL).color(theme::text_faint()));
                } else {
                    for p in scripts {
                        let name = p
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or("script.py")
                            .to_string();
                        if ui
                            .add_enabled(!busy, egui::Button::new(&name))
                            .on_hover_text(p.display().to_string())
                            .clicked()
                        {
                            view.request_replace(PendingReplace::File(p));
                            ui.close_menu();
                        }
                    }
                }
                ui.separator();
                let external_dir = view
                    .script_path
                    .as_ref()
                    .and_then(|p| p.parent())
                    .filter(|d| crate::paths::user_scripts_dir().as_deref() != Some(*d))
                    .map(Path::to_path_buf);
                let (stub_lbl, stub_dir) = if let Some(d) = external_dir {
                    ("Write phasic.pyi beside script", Some(d))
                } else {
                    ("Refresh phasic.pyi in My Scripts", crate::paths::user_scripts_dir())
                };
                if let Some(dir) = stub_dir {
                    if ui
                        .button(stub_lbl)
                        .on_hover_text("Write PEP 484 type stubs so external editors (VS Code, PyCharm, Cursor) autocomplete `import phasic`")
                        .clicked()
                    {
                        match crate::script::sdk::ensure_sdk_stub(&dir) {
                            Ok(p) => view.note = Some((true, format!("Wrote IDE type stub {}.", p.display()))),
                            Err(e) => view.note = Some((false, format!("Could not write phasic.pyi: {e}"))),
                        }
                        ui.close_menu();
                    }
                }
            });
            ui.separator();
            if ui.add_enabled(!busy, egui::Button::new(format!("{}  Open in external editor", icon::ARROW_SQUARE_OUT)))
                .on_hover_text("Open this script file in your external code editor")
                .clicked()
            {
                let path_to_open = if let Some(p) = view.script_path.clone() {
                    if view.is_dirty() {
                        view.save_to_path(p.clone());
                    }
                    Some(p)
                } else {
                    let mut dlg = rfd::FileDialog::new()
                        .set_title("Save script before opening in external editor")
                        .set_file_name("phasic_script.py")
                        .add_filter("Python script", &["py"]);
                    if let Some(dir) = crate::paths::user_scripts_dir() {
                        let _ = std::fs::create_dir_all(&dir);
                        dlg = dlg.set_directory(dir);
                    }
                    dlg.save_file().filter(|p| view.save_to_path(p.clone()))
                };
                if let Some(p) = path_to_open {
                    if let Some(parent) = p.parent() {
                        if crate::paths::user_scripts_dir().as_deref() == Some(parent) {
                            let _ = crate::script::sdk::ensure_sdk_stub(parent);
                        }
                    }
                    if let Err(e) = open_in_external_editor(&p) {
                        view.note = Some((false, e));
                    }
                }
                ui.close_menu();
            }
            ui.checkbox(&mut view.auto_reload, "Auto-reload on disk change")
                .on_hover_text("Reload the script automatically when saved in an external editor");
            ui.separator();
            ui.menu_button("Trusted scripts", |ui| {
                let entries = crate::script::trust::list_trusted();
                if entries.is_empty() {
                    ui.label(egui::RichText::new("No trusted external scripts.")
                        .size(theme::text::SMALL).color(theme::text_faint()));
                } else {
                    ui.label(egui::RichText::new(format!("Trusted scripts ({})", entries.len()))
                        .size(theme::text::MICRO).strong().color(theme::text_faint()));
                    ui.separator();
                    egui::ScrollArea::vertical().max_height(200.0).show(ui, |ui| {
                        for (key, sha) in &entries {
                            let short_name = Path::new(key)
                                .file_name()
                                .and_then(|s| s.to_str())
                                .unwrap_or(key.as_str());
                            let short_sha = sha.get(..12).unwrap_or(sha.as_str());
                            ui.horizontal(|ui| {
                                ui.label(egui::RichText::new(format!("{short_name} ({short_sha}…)"))
                                    .size(theme::text::SMALL))
                                    .on_hover_text(key);
                                if ui.small_button("Revoke").clicked() {
                                    let _ = crate::script::trust::revoke_trusted(key);
                                    view.note = Some((true, format!("Revoked trust for {short_name}.")));
                                }
                            });
                        }
                    });
                    ui.separator();
                    if ui.button("Clear all trusted scripts").clicked() {
                        let _ = crate::script::trust::clear_trusted();
                        view.note = Some((true, "Cleared all trusted scripts.".into()));
                        ui.close_menu();
                    }
                }
            });
        });

        if view.is_dirty() && !busy {
            if ui.add(
                egui::Button::new(format!("{} Save", icon::FLOPPY_DISK))
                    .min_size(egui::vec2(0.0, theme::CONTROL_H)),
            )
            .on_hover_text("Save edits to disk")
            .clicked()
            {
                if let Some(p) = view.script_path.clone() {
                    view.save_to_path(p);
                } else {
                    let mut dlg = rfd::FileDialog::new()
                        .set_title("Save Python script")
                        .set_file_name("phasic_script.py")
                        .add_filter("Python script", &["py"]);
                    if let Some(dir) = crate::paths::user_scripts_dir() {
                        let _ = std::fs::create_dir_all(&dir);
                        dlg = dlg.set_directory(dir);
                    }
                    if let Some(p) = dlg.save_file() {
                        view.save_to_path(p);
                    }
                }
            }
        }

        if let Some(j) = &view.job {
            let preparing = j.progress.is_preparing();
            let cancel_lbl = if preparing {
                format!("{}  Cancel", icon::STOP)
            } else {
                let pct = (j.progress.fraction().clamp(0.0, 1.0) * 100.0).round() as u8;
                format!("{}  Cancel ({pct}%)", icon::STOP)
            };
            if ui.add(egui::Button::new(cancel_lbl)
                .min_size(egui::vec2(0.0, theme::CONTROL_H)))
                .clicked()
            {
                j.progress.cancel();
            }
            if preparing {
                ui.spinner();
            }
            ui.label(egui::RichText::new(format!("{:.1}s", j.started.elapsed().as_secs_f32()))
                .size(theme::text::SMALL).color(theme::accent()));
        } else if !loading_doc && view.uv_install.is_none() {
            let lbl = if target_doc.is_none() {
                format!("{}  Run standalone", icon::PLAY)
            } else {
                format!("{}  Run", icon::PLAY)
            };
            if ui.primary_button(lbl)
                .on_hover_text(format!("Run script  ·  {mod_k}+Enter"))
                .clicked()
            {
                trigger_run = true;
            }
        } else {
            let tip = if view.uv_install.is_some() {
                "Installing uv…"
            } else {
                "Waiting for recording to finish loading"
            };
            let _ = ui.add_enabled(
                false,
                egui::Button::new(format!("{}  Run", icon::PLAY))
                    .min_size(egui::vec2(0.0, theme::CONTROL_H)),
            )
            .on_disabled_hover_text(tip);
        }
    });

    // ── 2. Compact execution context strip ────────────────────────────────────
    theme::pane_bar_wrapped(ui, |ui| {
        ui.set_max_width(pane_w);
        if compact {
            ui.spacing_mut().item_spacing.x = theme::space::SM;
        }
        ui.label(egui::RichText::new("Python:")
            .size(theme::text::SMALL).color(theme::text_faint()));
        let active_lbl = view.env_config.active.short_label();
        egui::ComboBox::from_id_salt(ui.id().with("sc_env_pick"))
            .selected_text(egui::RichText::new(active_lbl).size(theme::text::SMALL))
            .width(if compact { 96.0 } else { 165.0 })
            .show_ui(ui, |ui| {
                let envs = view.detected_envs.clone();
                for (lbl, env) in envs {
                    if ui.selectable_label(view.env_config.active == env, lbl).clicked() {
                        view.env_config.active = env;
                        let _ = save_env_config(&view.env_config);
                        view.env_probe_msg = None;
                    }
                }
            });

        if ui.add_enabled(!busy, egui::Button::new("Browse…").min_size(egui::vec2(0.0, theme::CONTROL_H)))
            .on_hover_text("Select an existing venv, conda, or system Python executable")
            .clicked()
        {
            if let Some(py) = rfd::FileDialog::new()
                .set_title("Choose Python executable")
                .pick_file()
            {
                if !view.env_config.saved_executables.contains(&py) {
                    view.env_config.saved_executables.push(py.clone());
                }
                view.env_config.active = PythonEnv::Executable(py);
                let _ = save_env_config(&view.env_config);
                view.refresh_envs();
                view.env_probe_msg = None;
            }
        }

        let probing = view.bg_probe.is_some();
        let test_lbl = if probing { "Testing…" } else { "Test" };
        if ui.add_enabled(!busy && !probing, egui::Button::new(test_lbl).min_size(egui::vec2(0.0, theme::CONTROL_H)))
            .on_hover_text("Check that the selected Python environment runs")
            .clicked()
        {
            view.spawn_probe(&ctx);
        }

        if let Some(inst) = &view.uv_install {
            let pct = (inst.progress.fraction().clamp(0.0, 1.0) * 100.0).round() as u8;
            ui.label(egui::RichText::new(format!("Installing uv… {pct}%"))
                .size(theme::text::SMALL).color(theme::accent()));
            if ui.add(egui::Button::new("Cancel").min_size(egui::vec2(0.0, theme::CONTROL_H))).clicked() {
                inst.progress.cancel();
            }
        } else if view.uv_available == Some(false) {
            let uv_lbl = format!("{}  Install uv", icon::DOWNLOAD_SIMPLE);
            let uv_tip = "Download uv (~15 MB, SHA-256 verified) into Phasic's tools folder so scripts run automatically without installing Python";
            let uv_resp = if view.env_config.active == PythonEnv::UvRun {
                ui.primary_button(uv_lbl).on_hover_text(uv_tip)
            } else {
                ui.add_enabled(!busy, egui::Button::new(uv_lbl).min_size(egui::vec2(0.0, theme::CONTROL_H)))
                    .on_hover_text(uv_tip)
            };
            if uv_resp.clicked() {
                view.spawn_uv_install(&ctx, false);
            }
        }

        if target_doc.is_some() {
            if theme::chip_toggle(ui, "Edited view", view.use_edited_signal, None)
                .on_hover_text("Pass the full edited view (ASR, interpolation, montage/ICA, filters, preprocessing, crops). Off = raw source samples.")
                .clicked()
            {
                view.use_edited_signal = !view.use_edited_signal;
            }
        }

        let (path_lbl, path_tip) = match &view.script_path {
            Some(p) => {
                let full = p.display().to_string();
                let short = if compact {
                    p.file_name().and_then(|s| s.to_str()).unwrap_or(&full).to_string()
                } else {
                    full.clone()
                };
                (short, Some(full))
            }
            None => (if compact { "Scratchpad" } else { "Unsaved scratchpad" }.into(), None),
        };
        let path_resp = ui.label(egui::RichText::new(path_lbl)
            .size(theme::text::MICRO).color(theme::text_faint()));
        if let Some(tip) = path_tip {
            path_resp.on_hover_text(tip);
        }
        if view.auto_reload && view.script_path.is_some() {
            ui.label(egui::RichText::new("· auto-reload")
                .size(theme::text::MICRO).color(theme::text_faint()));
        }
    });

    // ── 2b. Declarative `# phasic:param` UI bar ───────────────────────────────
    if !view.param_specs.is_empty() {
        let ch_names: Vec<String> = target_doc
            .and_then(|d| d.source.as_ref())
            .map(|s| s.channel_names().to_vec())
            .unwrap_or_default();
        let specs = view.param_specs.clone();
        theme::pane_bar_wrapped(ui, |ui| {
            ui.label(egui::RichText::new("Params:")
                .size(theme::text::SMALL).color(theme::text_faint()));
            for spec in &specs {
                let val = view
                    .param_values
                    .entry(spec.key.clone())
                    .or_insert_with(|| spec.default.clone());
                ui.label(egui::RichText::new(format!("{}:", spec.label))
                    .size(theme::text::SMALL).color(theme::text_muted()));
                match (&spec.kind, val) {
                    (ParamKind::Float { min, max }, ParamValue::Float(v)) => {
                        let mut dv = egui::DragValue::new(v).speed(0.1).max_decimals(4);
                        if let (Some(lo), Some(hi)) = (*min, *max) {
                            dv = dv.range(lo..=hi);
                        } else if let Some(lo) = *min {
                            dv = dv.range(lo..=f64::INFINITY);
                        } else if let Some(hi) = *max {
                            dv = dv.range(f64::NEG_INFINITY..=hi);
                        }
                        ui.add_enabled(!busy, dv);
                    }
                    (ParamKind::Int { min, max }, ParamValue::Int(v)) => {
                        let mut dv = egui::DragValue::new(v).speed(1.0);
                        if let (Some(lo), Some(hi)) = (*min, *max) {
                            dv = dv.range(lo..=hi);
                        } else if let Some(lo) = *min {
                            dv = dv.range(lo..=i64::MAX);
                        } else if let Some(hi) = *max {
                            dv = dv.range(i64::MIN..=hi);
                        }
                        ui.add_enabled(!busy, dv);
                    }
                    (ParamKind::Bool, ParamValue::Bool(b)) => {
                        ui.add_enabled(!busy, egui::Checkbox::without_text(b));
                    }
                    (ParamKind::Str, ParamValue::Str(s)) => {
                        ui.add_enabled(
                            !busy,
                            egui::TextEdit::singleline(s).desired_width(82.0),
                        );
                    }
                    (ParamKind::Choice { options }, ParamValue::Str(s)) => {
                        egui::ComboBox::from_id_salt(ui.id().with(("sc_p_choice", &spec.key)))
                            .selected_text(egui::RichText::new(s.as_str()).size(theme::text::SMALL))
                            .width(92.0)
                            .show_ui(ui, |ui| {
                                for opt in options {
                                    ui.selectable_value(s, opt.clone(), opt);
                                }
                            });
                    }
                    (ParamKind::Channel, ParamValue::Channel(idx)) => {
                        if ch_names.is_empty() {
                            ui.add_enabled(!busy, egui::DragValue::new(idx).speed(1.0));
                        } else {
                            let cur_lbl = ch_names
                                .get(*idx)
                                .cloned()
                                .unwrap_or_else(|| format!("Ch {idx}"));
                            egui::ComboBox::from_id_salt(ui.id().with(("sc_p_ch", &spec.key)))
                                .selected_text(egui::RichText::new(cur_lbl).size(theme::text::SMALL))
                                .width(92.0)
                                .show_ui(ui, |ui| {
                                    for (i, nm) in ch_names.iter().enumerate() {
                                        ui.selectable_value(idx, i, nm);
                                    }
                                });
                        }
                    }
                    (ParamKind::Model, ParamValue::Str(s)) => {
                        #[cfg(feature = "onnx")]
                        {
                            let choices = super::infer_view::available_model_choices();
                            let sel_lbl = if s.trim().is_empty() {
                                "(None)".to_string()
                            } else if let Some((_, name)) = choices.iter().find(|(id, nm)| {
                                id.eq_ignore_ascii_case(s.trim()) || nm.eq_ignore_ascii_case(s.trim())
                            }) {
                                short_model_label(name)
                            } else {
                                format!("{s} (not found)")
                            };
                            egui::ComboBox::from_id_salt(ui.id().with(("sc_p_model", &spec.key)))
                                .selected_text(egui::RichText::new(sel_lbl).size(theme::text::SMALL))
                                .width(if compact { 128.0 } else { 175.0 })
                                .show_ui(ui, |ui| {
                                    if ui.selectable_label(s.trim().is_empty(), "(None)").clicked() {
                                        s.clear();
                                    }
                                    if choices.is_empty() {
                                        ui.label(egui::RichText::new("(No models installed — open Models to install)")
                                            .size(theme::text::MICRO).color(theme::text_faint()));
                                    }
                                    for (spec_id, display_name) in &choices {
                                        let selected = s.trim().eq_ignore_ascii_case(spec_id);
                                        if ui.selectable_label(selected, display_name)
                                            .on_hover_text(format!("ID: {spec_id}"))
                                            .clicked()
                                        {
                                            *s = spec_id.clone();
                                        }
                                    }
                                });
                        }
                        #[cfg(not(feature = "onnx"))]
                        {
                            ui.add_enabled(!busy, egui::TextEdit::singleline(s).desired_width(110.0));
                        }
                    }
                    _ => {}
                }
            }
            if ui.add_enabled(!busy, egui::Button::new("Reset").frame(false))
                .on_hover_text("Reset parameters to script defaults")
                .clicked()
            {
                view.param_values = default_param_values(&view.param_specs);
            }
        });
    }

    // ── 3. Notices, dirty-buffer guard, external-change banner, and trust gate ─
    if view.pending_replace.is_some() {
        theme::pane_bar_wrapped(ui, |ui| {
            ui.label(egui::RichText::new(format!(
                "{}  You have unsaved edits in the current script.",
                icon::WARNING
            )).size(theme::text::SMALL).color(theme::warn()));
            if let Some(p) = view.script_path.clone() {
                if ui.primary_button("Save & load").clicked() && view.save_to_path(p) {
                    if let Some(target) = view.pending_replace.take() {
                        view.apply_replace(target);
                    }
                }
            }
            if ui.button("Discard & load").clicked() {
                if let Some(target) = view.pending_replace.take() {
                    view.apply_replace(target);
                }
            }
            if ui.button("Cancel").clicked() {
                view.pending_replace = None;
            }
        });
    }

    if view.disk_changed_while_dirty {
        theme::pane_bar_wrapped(ui, |ui| {
            ui.label(egui::RichText::new("Script changed on disk while you have unsaved edits.")
                .size(theme::text::SMALL).color(theme::warn()));
            if ui.button("Reload from disk").clicked() {
                if let Some(p) = view.script_path.clone() {
                    view.load_from_path(p);
                }
            }
            if ui.button("Keep mine").clicked() {
                view.disk_changed_while_dirty = false;
                if let Some(p) = view.script_path.as_ref() {
                    view.last_mtime = std::fs::metadata(p).and_then(|m| m.modified()).ok();
                }
            }
        });
    }

    if let Some(inst) = &view.uv_install {
        let detail = inst.progress.detail();
        let frac = inst.progress.fraction().clamp(0.0, 1.0);
        theme::pane_bar_wrapped(ui, |ui| {
            ui.label(
                egui::RichText::new(if detail.is_empty() { "Installing uv…".into() } else { detail })
                    .size(theme::text::SMALL)
                    .color(theme::text_muted()),
            );
            ui.add(
                egui::ProgressBar::new(frac)
                    .desired_width(140.0)
                    .show_percentage(),
            );
        });
    } else if view.uv_available == Some(false) && view.env_config.active == PythonEnv::UvRun {
        theme::pane_bar_wrapped(ui, |ui| {
            ui.label(
                egui::RichText::new(format!(
                    "{}  uv is not installed yet — install Phasic's managed uv (~15 MB) to run scripts automatically without installing Python.",
                    icon::INFO
                ))
                .size(theme::text::SMALL)
                .color(theme::text_muted()),
            );
            if ui.add_enabled(!busy, egui::Button::new(format!("{}  Install uv", icon::DOWNLOAD_SIMPLE))
                .min_size(egui::vec2(0.0, theme::CONTROL_H)))
                .clicked()
            {
                view.spawn_uv_install(&ctx, false);
            }
            if !loading_doc
                && ui.primary_button(format!("{}  Install uv & Run", icon::PLAY)).clicked()
            {
                view.spawn_uv_install(&ctx, true);
            }
        });
    }

    if let Some((ok, msg)) = view.env_probe_msg.clone() {
        theme::pane_bar_wrapped(ui, |ui| {
            ui.label(egui::RichText::new(&msg)
                .size(theme::text::SMALL)
                .color(if ok { theme::success() } else { theme::error() }));
            if ui.add(egui::Button::new(icon::X).frame(false)).clicked() {
                view.env_probe_msg = None;
            }
        });
    } else if let Some((ok, msg)) = view.note.clone() {
        theme::pane_bar_wrapped(ui, |ui| {
            ui.label(egui::RichText::new(&msg)
                .size(theme::text::SMALL)
                .color(if ok { theme::text_muted() } else { theme::error() }));
            if ui.add(egui::Button::new(icon::X).frame(false)).clicked() {
                view.note = None;
            }
        });
    }

    if trigger_run && view.uv_available == Some(false) && view.env_config.active == PythonEnv::UvRun {
        trigger_run = false;
        view.env_probe_msg = Some((
            false,
            "uv is not installed yet — click \"Install uv & Run\" above or select an existing Python executable.".into(),
        ));
    }

    // Check first-run trust for externally opened scripts.
    if trigger_run {
        if let Some(path) = view.script_path.clone() {
            let sha = crate::script::trust::sha256_hex(view.code.as_bytes());
            if !crate::script::trust::is_trusted(&path, &sha) {
                view.pending_trust = Some((path, sha));
                trigger_run = false;
            }
        }
    }

    if let Some((path, sha)) = view.pending_trust.clone() {
        theme::pane_bar_wrapped(ui, |ui| {
            ui.label(egui::RichText::new(format!(
                "{}  Trust external script {} (SHA-256 {}…)? Scripts run with your user permissions and never auto-run on file open.",
                icon::WARNING,
                path.display(),
                sha.get(..12).unwrap_or(&sha),
            )).size(theme::text::SMALL).color(theme::warn()));
            if ui.primary_button("Trust & Run").clicked() {
                let _ = crate::script::trust::record_trusted(&path, &sha);
                view.pending_trust = None;
                trigger_run = true;
            }
            if ui.button("Cancel").clicked() {
                view.pending_trust = None;
            }
        });
    }

    if trigger_run {
        spawn_script(view, target_doc, &ctx);
    }

    // ── 4. Responsive split body: code editor + collapsible outputs/logs ─────
    let target_doc_name = target_doc.and_then(|d| d.file_name.as_deref());
    egui::Frame::none()
        .inner_margin(egui::Margin::symmetric(theme::space::MD, theme::space::SM))
        .show(ui, |ui| {
            let inner_w = (pane_w - theme::space::MD * 2.0).max(220.0);
            ui.set_max_width(inner_w);
            if !view.output_open {
                let ed_h = (ui.available_height() - 34.0).max(160.0);
                ui.allocate_ui_with_layout(
                    egui::vec2(inner_w, ed_h),
                    egui::Layout::top_down(egui::Align::Min),
                    |ui| render_editor(ui, view, busy, editor_id, 30),
                );
                ui.add_space(theme::space::XS);
                theme::card(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        if ui.add(egui::Button::new(
                            egui::RichText::new(format!("{}  Output", icon::CARET_UP))
                                .size(theme::text::MICRO).strong().color(theme::text_muted()),
                        ).frame(false))
                            .on_hover_text("Expand script outputs & console")
                            .clicked()
                        {
                            view.output_open = true;
                        }
                        if let Some(j) = &view.job {
                            if j.progress.is_preparing() {
                                ui.spinner();
                                let st = j.progress.status();
                                let lbl = if st.is_empty() { "Preparing environment…".into() } else { st };
                                ui.add(egui::Label::new(
                                    egui::RichText::new(lbl)
                                        .size(theme::text::MICRO).color(theme::accent()),
                                ).truncate());
                            } else {
                                let pct = (j.progress.fraction().clamp(0.0, 1.0) * 100.0).round() as u8;
                                ui.label(egui::RichText::new(format!("Running… {pct}%"))
                                    .size(theme::text::MICRO).color(theme::accent()));
                            }
                        } else if view.last_error.is_some() {
                            ui.label(egui::RichText::new(format!("{}  Error", icon::WARNING_CIRCLE))
                                .size(theme::text::MICRO).color(theme::error()));
                        } else if let Some((_, _, _, out)) = &view.last_output {
                            let summary = out.response.summary.as_deref().unwrap_or("Finished");
                            ui.add(egui::Label::new(
                                egui::RichText::new(format!("{}  {summary}", icon::CHECK_CIRCLE))
                                    .size(theme::text::MICRO).color(theme::success()),
                            ).truncate());
                        } else {
                            ui.label(egui::RichText::new(format!("Ready · {mod_k}+Enter to run"))
                                .size(theme::text::MICRO).color(theme::text_faint()));
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.add(egui::Button::new(
                                egui::RichText::new("Show output")
                                    .size(theme::text::MICRO).color(theme::accent()),
                            ).frame(false)).clicked() {
                                view.output_open = true;
                            }
                        });
                    });
                });
            } else if wide {
                let left_w = (inner_w * 0.56).clamp(320.0, (inner_w - 260.0).max(320.0));
                let right_w = (inner_w - left_w - theme::space::MD * 2.0).max(240.0);
                ui.horizontal_top(|ui| {
                    ui.allocate_ui_with_layout(
                        egui::vec2(left_w, ui.available_height()),
                        egui::Layout::top_down(egui::Align::Min),
                        |ui| render_editor(ui, view, busy, editor_id, 24),
                    );
                    ui.separator();
                    ui.allocate_ui_with_layout(
                        egui::vec2(right_w, ui.available_height()),
                        egui::Layout::top_down(egui::Align::Min),
                        |ui| render_outputs(ui, view, action_out, wide, target_doc_name),
                    );
                });
            } else {
                let top_h = (ui.available_height() * 0.48).clamp(150.0, 320.0);
                ui.allocate_ui_with_layout(
                    egui::vec2(inner_w, top_h),
                    egui::Layout::top_down(egui::Align::Min),
                    |ui| render_editor(ui, view, busy, editor_id, 11),
                );
                ui.separator();
                render_outputs(ui, view, action_out, wide, target_doc_name);
            }
        });

    resp.clicked()
}

fn render_editor(
    ui:           &mut egui::Ui,
    view:         &mut ScriptView,
    busy:         bool,
    editor_id:    egui::Id,
    desired_rows: usize,
) {
    // Convert bare Tab presses into 4 spaces while this code editor has focus.
    if !busy && ui.memory(|m| m.has_focus(editor_id)) {
        ui.ctx().input_mut(|i| {
            for ev in &mut i.events {
                if let egui::Event::Key {
                    key: egui::Key::Tab,
                    pressed: true,
                    modifiers,
                    ..
                } = ev
                {
                    if !modifiers.shift && !modifiers.ctrl && !modifiers.command && !modifiers.alt {
                        *ev = egui::Event::Text("    ".to_string());
                    }
                }
            }
        });
    }

    let font = egui::TextStyle::Monospace.resolve(ui.style());
    let dark = theme::is_dark();
    let line_count = view.code.split('\n').count().max(1);
    let digits = line_count.to_string().len().max(2);
    let mut gutter = String::with_capacity(line_count * (digits + 1));
    for n in 1..=line_count {
        if n > 1 {
            gutter.push('\n');
        }
        use std::fmt::Write;
        let _ = write!(gutter, "{n:>digits$}");
    }

    let mut layouter = move |ui: &egui::Ui, text: &str, _wrap_width: f32| {
        let job = highlight_python(text, font.clone(), dark);
        ui.fonts(|f| f.layout_job(job))
    };

    egui::ScrollArea::both()
        .id_salt(ui.id().with("sc_code_scroll"))
        .auto_shrink([false, false])
        .show(ui, |ui| {
            let gutter_font = egui::TextStyle::Monospace.resolve(ui.style());
            ui.horizontal_top(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                ui.vertical(|ui| {
                    ui.add_space(4.0);
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(&gutter)
                                .font(gutter_font.clone())
                                .color(theme::text_faint()),
                        )
                        .selectable(false),
                    );
                });
                ui.add_enabled(
                    !busy,
                    egui::TextEdit::multiline(&mut view.code)
                        .id(editor_id)
                        .font(gutter_font)
                        .code_editor()
                        .margin(egui::Margin::symmetric(6.0, 4.0))
                        .desired_width(f32::INFINITY)
                        .desired_rows(desired_rows)
                        .lock_focus(true)
                        .layouter(&mut layouter),
                );
            });
        });
}

fn is_py_keyword(word: &str) -> bool {
    matches!(
        word,
        "False" | "None" | "True" | "and" | "as" | "assert" | "async" | "await" | "break"
            | "case" | "class" | "continue" | "def" | "del" | "elif" | "else" | "except"
            | "finally" | "for" | "from" | "global" | "if" | "import" | "in" | "is" | "lambda"
            | "match" | "nonlocal" | "not" | "or" | "pass" | "raise" | "return" | "try"
            | "while" | "with" | "yield"
    )
}

fn is_py_builtin(word: &str) -> bool {
    matches!(
        word,
        "Exception" | "IndexError" | "KeyError" | "RuntimeError" | "TypeError" | "ValueError"
            | "abs" | "all" | "any" | "bool" | "bytes" | "dict" | "enumerate" | "float" | "int"
            | "isinstance" | "len" | "list" | "max" | "min" | "open" | "print" | "range"
            | "round" | "set" | "sorted" | "str" | "sum" | "tuple" | "zip"
    )
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_ident_cont(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Lightweight zero-dependency Python syntax highlighter for `Pane::Script`.
/// Emits contiguous byte ranges tiling `0..text.len()` with `wrap.max_width = INFINITY`
/// so logical lines stay aligned 1-to-1 with the line-number gutter.
fn highlight_python(text: &str, font: egui::FontId, dark: bool) -> egui::text::LayoutJob {
    use egui::text::{LayoutJob, TextFormat};
    use egui::Color32;

    let c_plain   = if dark { Color32::from_rgb(218, 224, 232) } else { Color32::from_rgb(32, 37, 44) };
    let c_kw      = if dark { Color32::from_rgb(198, 134, 240) } else { Color32::from_rgb(142, 42, 168) };
    let c_builtin = if dark { Color32::from_rgb(112, 186, 244) } else { Color32::from_rgb(18, 98, 178) };
    let c_str     = if dark { Color32::from_rgb(154, 206, 126) } else { Color32::from_rgb(36, 122, 54) };
    let c_num     = if dark { Color32::from_rgb(228, 166, 108) } else { Color32::from_rgb(174, 88, 16) };
    let c_comment = if dark { Color32::from_rgb(118, 130, 146) } else { Color32::from_rgb(114, 124, 138) };
    let c_deco    = if dark { Color32::from_rgb(230, 198, 114) } else { Color32::from_rgb(156, 108, 10) };
    let c_param   = theme::accent();

    let mut job = LayoutJob::default();
    job.wrap.max_width = f32::INFINITY;
    let push = |job: &mut LayoutJob, slice: &str, color: Color32| {
        if !slice.is_empty() {
            job.append(slice, 0.0, TextFormat::simple(font.clone(), color));
        }
    };

    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    let mut plain_start = 0usize;

    let flush_plain = |job: &mut LayoutJob, start: &mut usize, end: usize| {
        if *start < end {
            push(job, &text[*start..end], c_plain);
            *start = end;
        }
    };

    while i < n {
        let b = bytes[i];

        // Comment (`# ...` to end of line); highlight `# phasic:param` directives in accent.
        if b == b'#' {
            flush_plain(&mut job, &mut plain_start, i);
            let mut end = i + 1;
            while end < n && bytes[end] != b'\n' {
                end += 1;
            }
            let slice = &text[i..end];
            let color = if slice.starts_with("# phasic:param") || slice.starts_with("#phasic:param") {
                c_param
            } else {
                c_comment
            };
            push(&mut job, slice, color);
            i = end;
            plain_start = i;
            continue;
        }

        // String literal (optional prefix like f/r/b/u + `"""`, `'''`, `"`, or `'`).
        let mut str_q_pos: Option<usize> = None;
        if b == b'"' || b == b'\'' {
            str_q_pos = Some(i);
        } else if matches!(b, b'f' | b'F' | b'r' | b'R' | b'b' | b'B' | b'u' | b'U')
            && (i == 0 || !is_ident_cont(bytes[i - 1]))
        {
            if i + 1 < n && (bytes[i + 1] == b'"' || bytes[i + 1] == b'\'') {
                str_q_pos = Some(i + 1);
            } else if i + 2 < n
                && matches!(bytes[i + 1], b'f' | b'F' | b'r' | b'R' | b'b' | b'B')
                && (bytes[i + 2] == b'"' || bytes[i + 2] == b'\'')
            {
                str_q_pos = Some(i + 2);
            }
        }
        if let Some(qpos) = str_q_pos {
            flush_plain(&mut job, &mut plain_start, i);
            let q = bytes[qpos];
            let triple = qpos + 2 < n && bytes[qpos + 1] == q && bytes[qpos + 2] == q;
            let mut end = qpos + if triple { 3 } else { 1 };
            while end < n {
                let c = bytes[end];
                if c == b'\\' {
                    end += 1;
                    if end < n {
                        let ch_len = text[end..].chars().next().map_or(1, char::len_utf8);
                        end += ch_len;
                    }
                    continue;
                }
                if triple {
                    if end + 2 < n && bytes[end] == q && bytes[end + 1] == q && bytes[end + 2] == q {
                        end += 3;
                        break;
                    }
                } else if c == q {
                    end += 1;
                    break;
                } else if c == b'\n' {
                    break;
                }
                let ch_len = text[end..].chars().next().map_or(1, char::len_utf8);
                end += ch_len;
            }
            push(&mut job, &text[i..end], c_str);
            i = end;
            plain_start = i;
            continue;
        }

        // Decorator (`@identifier`).
        if b == b'@' && i + 1 < n && is_ident_start(bytes[i + 1]) {
            flush_plain(&mut job, &mut plain_start, i);
            let mut end = i + 2;
            while end < n && (is_ident_cont(bytes[end]) || bytes[end] == b'.') {
                end += 1;
            }
            push(&mut job, &text[i..end], c_deco);
            i = end;
            plain_start = i;
            continue;
        }

        // Numeric literal.
        if b.is_ascii_digit() && (i == 0 || !is_ident_cont(bytes[i - 1])) {
            flush_plain(&mut job, &mut plain_start, i);
            let mut end = i + 1;
            while end < n
                && (bytes[end].is_ascii_alphanumeric()
                    || bytes[end] == b'_'
                    || bytes[end] == b'.')
            {
                if matches!(bytes[end], b'e' | b'E')
                    && end + 1 < n
                    && matches!(bytes[end + 1], b'+' | b'-')
                {
                    end += 2;
                } else {
                    end += 1;
                }
            }
            push(&mut job, &text[i..end], c_num);
            i = end;
            plain_start = i;
            continue;
        }

        // Identifier (keyword or builtin).
        if is_ident_start(b) {
            let mut end = i + 1;
            while end < n && is_ident_cont(bytes[end]) {
                end += 1;
            }
            let word = &text[i..end];
            if is_py_keyword(word) {
                flush_plain(&mut job, &mut plain_start, i);
                push(&mut job, word, c_kw);
                plain_start = end;
            } else if is_py_builtin(word) {
                flush_plain(&mut job, &mut plain_start, i);
                push(&mut job, word, c_builtin);
                plain_start = end;
            }
            i = end;
            continue;
        }

        let ch_len = text[i..].chars().next().map_or(1, char::len_utf8);
        i += ch_len;
    }

    flush_plain(&mut job, &mut plain_start, n);
    job
}

#[cfg(feature = "onnx")]
fn short_model_label(name: &str) -> String {
    let base = name.split(" — ").next().unwrap_or(name).trim();
    if base.chars().count() <= 28 {
        base.to_string()
    } else {
        let mut s: String = base.chars().take(27).collect();
        s.push('…');
        s
    }
}

fn render_outputs(
    ui:              &mut egui::Ui,
    view:            &mut ScriptView,
    action_out:      &mut Option<ScriptAction>,
    wide:            bool,
    target_doc_name: Option<&str>,
) {
    #[cfg(not(feature = "onnx"))]
    let _ = target_doc_name;

    ui.horizontal(|ui| {
        ui.label(egui::RichText::new("OUTPUT")
            .size(theme::text::MICRO).strong().color(theme::text_faint()));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let arrow = if wide { icon::CARET_RIGHT } else { icon::CARET_DOWN };
            if ui.add(egui::Button::new(
                egui::RichText::new(format!("{arrow}  Hide output"))
                    .size(theme::text::MICRO).color(theme::text_faint()),
            ).frame(false))
                .on_hover_text("Collapse output panel to give full space to the script editor")
                .clicked()
            {
                view.output_open = false;
            }
        });
    });
    ui.add_space(theme::space::XS);

    egui::ScrollArea::vertical()
        .id_salt(ui.id().with("sc_out_scroll"))
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = theme::space::SM;

            if let Some(j) = &view.job {
                theme::card(ui, |ui| {
                    ui.set_width(ui.available_width());
                    let preparing = j.progress.is_preparing();
                    let st = j.progress.status();
                    let elapsed = j.started.elapsed();
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.add(egui::Label::new(
                            egui::RichText::new(if st.is_empty() { "Running script…".into() } else { st })
                                .size(theme::text::SMALL).color(theme::accent()),
                        ).truncate());
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(egui::RichText::new(format!("{:.1}s", elapsed.as_secs_f32()))
                                .size(theme::text::MICRO).color(theme::text_faint()));
                        });
                    });
                    if preparing {
                        ui.add(
                            egui::ProgressBar::new(j.progress.fraction().max(0.12))
                                .animate(true)
                                .text("Installing / preparing…"),
                        );
                        if view.env_config.active == PythonEnv::UvRun && elapsed >= Duration::from_secs(3) {
                            ui.label(
                                egui::RichText::new(
                                    "First run downloads & caches Python and declared # /// script packages into Phasic's tools folder; subsequent runs reuse the cache.",
                                )
                                .size(theme::text::MICRO)
                                .color(theme::text_faint()),
                            );
                        }
                    } else {
                        ui.add(
                            egui::ProgressBar::new(j.progress.fraction())
                                .animate(true)
                                .show_percentage(),
                        );
                    }
                });
            }

            if let Some(err) = &view.last_error {
                theme::card(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(egui::RichText::new(format!("{}  {err}", icon::WARNING_CIRCLE))
                        .size(theme::text::SMALL).color(theme::error()));
                });
            }

            let mut next_note: Option<(bool, String)> = None;
            let mut mark_applied_anns = false;
            #[cfg(feature = "onnx")]
            let mut mark_applied_preds = false;
            #[cfg(feature = "onnx")]
            let mut clear_applied_preds = false;
            let mut next_derived_note: Option<String> = None;
            #[cfg(feature = "onnx")]
            let mut next_ran_model_note: Option<String> = None;
            if let Some((doc_id, label, script_path, out)) = &view.last_output {
                #[cfg(not(feature = "onnx"))]
                let _ = script_path;

                #[cfg(feature = "onnx")]
                let decoded_preds: Option<Result<(String, crate::infer::Predictions), String>> =
                    out.response.predictions.as_ref().and_then(|track| {
                        let has_any = !track.items.is_empty() || out.pred_values.is_some();
                        if !has_any {
                            return None;
                        }
                        let name = if track.name.trim().is_empty() {
                            label.clone()
                        } else {
                            track.name.clone()
                        };
                        Some(
                            crate::infer::python_runner::decode_raw_prediction_track(
                                track,
                                out.pred_values.as_ref(),
                                &[],
                            )
                            .map(|p| (name, p)),
                        )
                    });

                theme::card(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal_wrapped(|ui| {
                        let summary = out
                            .response
                            .summary
                            .as_deref()
                            .unwrap_or("Script finished");
                        ui.label(egui::RichText::new(format!("{}  {summary}", icon::CHECK_CIRCLE))
                            .size(theme::text::SMALL).strong().color(theme::success()));
                        ui.label(egui::RichText::new(format!("({:.2} s)", out.elapsed.as_secs_f32()))
                            .size(theme::text::MICRO).color(theme::text_faint()));
                    });

                    // ── 1. Annotations output ─────────────────────────────────
                    let replace_anns = out.response.annotation_mode.eq_ignore_ascii_case("replace");
                    if !out.annotations.is_empty() {
                        ui.add_space(theme::space::XS);
                        let n = out.annotations.len();
                        let mut uniq: Vec<&str> = Vec::new();
                        let mut first_t = f64::INFINITY;
                        let mut last_t = f64::NEG_INFINITY;
                        for a in &out.annotations {
                            first_t = first_t.min(a.onset_s);
                            last_t = last_t.max(a.onset_s);
                            let t = a.text.trim();
                            if !t.is_empty() && !uniq.contains(&t) && uniq.len() < 3 {
                                uniq.push(t);
                            }
                        }
                        let lbl_preview = if uniq.is_empty() {
                            "unlabeled".to_string()
                        } else {
                            uniq.join(", ")
                        };
                        ui.label(egui::RichText::new(format!(
                            "{n} annotation{} ({lbl_preview}) · {} – {}",
                            if n == 1 { "" } else { "s" },
                            fmt_clock_s(first_t),
                            fmt_clock_s(last_t),
                        )).size(theme::text::SMALL).color(theme::text_muted()));

                        ui.horizontal_wrapped(|ui| {
                            if let Some(doc_id) = *doc_id {
                                if !view.applied_annotations {
                                    let btn_lbl = if replace_anns {
                                        format!("{}  Replace annotations ({n}) on plot", icon::TAG)
                                    } else {
                                        format!("{}  Apply {n} annotation{} to plot", icon::TAG, if n == 1 { "" } else { "s" })
                                    };
                                    let tip = if replace_anns {
                                        "Replace the recording's annotations with the script's output (single undoable step)"
                                    } else {
                                        "Add returned annotations onto the recording plot (single undoable step)"
                                    };
                                    if ui.primary_button(btn_lbl).on_hover_text(tip).clicked() {
                                        *action_out = Some(ScriptAction::MergeAnnotations {
                                            doc_id,
                                            anns:    out.annotations.clone(),
                                            replace: replace_anns,
                                            label:   label.clone(),
                                        });
                                        mark_applied_anns = true;
                                    }
                                } else {
                                    ui.label(egui::RichText::new(format!("{}  Applied to plot", icon::CHECK))
                                        .size(theme::text::SMALL).strong().color(theme::success()));
                                    if ui.button("Re-apply").clicked() {
                                        *action_out = Some(ScriptAction::MergeAnnotations {
                                            doc_id,
                                            anns:    out.annotations.clone(),
                                            replace: replace_anns,
                                            label:   label.clone(),
                                        });
                                    }
                                    ui.label(egui::RichText::new("Ctrl+Z to undo")
                                        .size(theme::text::MICRO).color(theme::text_faint()));
                                }
                                if first_t.is_finite()
                                    && ui.button(format!("{}  Jump to first ({})", icon::CROSSHAIR, fmt_clock_s(first_t)))
                                        .on_hover_text("Scroll the EEG plot to the earliest detected annotation")
                                        .clicked()
                                {
                                    *action_out = Some(ScriptAction::SeekTo { doc_id, time_s: first_t });
                                }
                            }
                            if ui.button(format!("{}  Save _events.tsv…", icon::EXPORT)).clicked() {
                                if let Some(path) = rfd::FileDialog::new()
                                    .set_title("Save script annotations as BIDS _events.tsv")
                                    .set_file_name("script_events.tsv")
                                    .add_filter("TSV", &["tsv"])
                                    .save_file()
                                {
                                    let mut tsv = String::from("onset\tduration\ttrial_type\n");
                                    for a in &out.annotations {
                                        let txt = a.text.replace(['\t', '\n', '\r'], " ");
                                        tsv.push_str(&format!("{:.6}\t{:.6}\t{txt}\n", a.onset_s, a.duration_s));
                                    }
                                    match std::fs::write(&path, tsv) {
                                        Ok(()) => next_note = Some((true, format!("Saved {}.", path.display()))),
                                        Err(e) => next_note = Some((false, format!("Could not save {}: {e}", path.display()))),
                                    }
                                }
                            }
                        });
                    }

                    // ── 2. Predictions / score lane output ────────────────────
                    #[cfg(feature = "onnx")]
                    if let Some(res) = &decoded_preds {
                        ui.add_space(theme::space::XS);
                        match res {
                            Ok((name, preds)) => {
                                let (preview_line, peak_t) = if preds.labels.len() == 2 {
                                    let pos_lbl = &preds.labels[1];
                                    let mut min_p = f32::INFINITY;
                                    let mut max_p = f32::NEG_INFINITY;
                                    let mut n_above = 0usize;
                                    let mut best_t: Option<f64> = None;
                                    for it in &preds.items {
                                        let p = it.probs.get(1).copied().unwrap_or(0.0);
                                        if !p.is_finite() { continue; }
                                        min_p = min_p.min(p);
                                        if p > max_p {
                                            max_p = p;
                                            best_t = Some(it.start_s);
                                        }
                                        if p >= 0.5 { n_above += 1; }
                                    }
                                    let line = if min_p.is_finite() && max_p.is_finite() {
                                        format!(
                                            "P({pos_lbl}) · {} windows · range {min_p:.2}–{max_p:.2} · {n_above} ≥ 0.50",
                                            preds.len(),
                                        )
                                    } else {
                                        format!("P({pos_lbl}) · {} windows", preds.len())
                                    };
                                    (line, best_t)
                                } else {
                                    (
                                        format!("{name} · {} windows · {}", preds.len(), preds.labels.join(", ")),
                                        None,
                                    )
                                };
                                ui.label(egui::RichText::new(preview_line)
                                    .size(theme::text::SMALL).color(theme::text_muted()));

                                if let Some(doc_id) = *doc_id {
                                    ui.horizontal_wrapped(|ui| {
                                        if !view.applied_predictions {
                                            let btn_lbl = format!(
                                                "{}  Show lane on plot ({} windows)",
                                                icon::CHART_BAR,
                                                preds.len(),
                                            );
                                            if ui.primary_button(btn_lbl)
                                                .on_hover_text("Attach this prediction lane below the EEG plot (hover the lane to inspect exact values)")
                                                .clicked()
                                            {
                                                *action_out = Some(ScriptAction::ApplyPredictions {
                                                    doc_id,
                                                    name:        name.clone(),
                                                    script_path: script_path.clone(),
                                                    preds:       preds.clone(),
                                                    elapsed:     out.elapsed,
                                                });
                                                mark_applied_preds = true;
                                            }
                                        } else {
                                            ui.label(egui::RichText::new(format!("{}  Shown on plot", icon::CHECK))
                                                .size(theme::text::SMALL).strong().color(theme::success()));
                                            if ui.button("Clear lane")
                                                .on_hover_text("Remove this prediction lane from the recording plot")
                                                .clicked()
                                            {
                                                *action_out = Some(ScriptAction::ClearPredictions { doc_id });
                                                clear_applied_preds = true;
                                            }
                                        }
                                        if let Some(pt) = peak_t {
                                            if ui.button(format!("{}  Jump to peak ({})", icon::CROSSHAIR, fmt_clock_s(pt)))
                                                .on_hover_text("Scroll the EEG plot to the highest-scoring window")
                                                .clicked()
                                            {
                                                *action_out = Some(ScriptAction::SeekTo { doc_id, time_s: pt });
                                            }
                                        }
                                    });
                                }
                            }
                            Err(e) => {
                                ui.label(egui::RichText::new(format!("Prediction decode error: {e}"))
                                    .size(theme::text::MICRO).color(theme::error()));
                            }
                        }
                    }

                    #[cfg(not(feature = "onnx"))]
                    if let Some(track) = &out.response.predictions {
                        let count = if !track.items.is_empty() {
                            track.items.len()
                        } else {
                            out.pred_values
                                .as_ref()
                                .and_then(|(s, _)| s.first().copied())
                                .unwrap_or(0)
                        };
                        if count > 0 {
                            ui.label(egui::RichText::new(format!(
                                "{count} predictions returned (build with --features onnx to attach lane)"
                            ))
                            .size(theme::text::MICRO).color(theme::text_faint()));
                        }
                    }

                    // ── 3. Derived signal output ──────────────────────────────
                    if let Some(derived) = &out.derived {
                        ui.add_space(theme::space::XS);
                        let n_ch = derived.channels.len();
                        let dur_s = if derived.sfreq > 0.0 {
                            derived.n_samples as f64 / derived.sfreq as f64
                        } else {
                            0.0
                        };
                        let title = out
                            .response
                            .derived
                            .as_ref()
                            .map(|d| d.title.trim())
                            .filter(|s| !s.is_empty())
                            .unwrap_or(label.as_str())
                            .to_string();
                        let ch_preview = {
                            let first: Vec<&str> = derived.channels.iter().take(3).map(|c| c.name.as_str()).collect();
                            if n_ch > 3 {
                                format!("{}, +{}", first.join(", "), n_ch - 3)
                            } else {
                                first.join(", ")
                            }
                        };
                        let ann_note = if out.annotations.is_empty() {
                            String::new()
                        } else {
                            format!(" · {} ann.", out.annotations.len())
                        };
                        ui.add(egui::Label::new(
                            egui::RichText::new(format!(
                                "New tab \"{title}\" · {n_ch} ch ({ch_preview}) · {:.0} Hz · {}{ann_note}",
                                derived.sfreq,
                                fmt_clock_s(dur_s),
                            )).size(theme::text::SMALL).color(theme::text_muted()),
                        ).wrap());

                        #[cfg(feature = "onnx")]
                        let run_model_spec = out
                            .response
                            .run_model
                            .as_deref()
                            .map(str::trim)
                            .filter(|s| !s.is_empty());

                        #[cfg(feature = "onnx")]
                        let resolved_model = run_model_spec.map(|spec| {
                            (spec, super::infer_view::model_display_name_for_spec(spec))
                        });

                        #[cfg(feature = "onnx")]
                        if let Some((spec, None)) = &resolved_model {
                            ui.add(egui::Label::new(
                                egui::RichText::new(format!(
                                    "{}  Model \"{spec}\" not found locally — pick an installed model in Params above or install it from Models.",
                                    icon::WARNING,
                                )).size(theme::text::MICRO).color(theme::warn()),
                            ).wrap());
                        }

                        ui.horizontal_wrapped(|ui| {
                            #[cfg(feature = "onnx")]
                            let handled_with_model = if let Some((spec, Some(full_name))) = &resolved_model {
                                let short = short_model_label(full_name);
                                if ui.primary_button(format!("{}  Open \"{title}\" & run {short}", icon::PLAY))
                                    .on_hover_text(format!(
                                        "Creates tab \"{title}\" beside script, opens Model pane, and runs {full_name}."
                                    ))
                                    .clicked()
                                {
                                    let bundled_preds = decoded_preds
                                        .as_ref()
                                        .and_then(|r| r.as_ref().ok())
                                        .map(|(nm, p)| (nm.clone(), script_path.clone(), p.clone(), out.elapsed));
                                    *action_out = Some(ScriptAction::OpenDerivedTab {
                                        title: title.clone(),
                                        data: clone_export_data(derived),
                                        anns: out.annotations.clone(),
                                        preds: bundled_preds,
                                        run_model: Some((*spec).to_string()),
                                    });
                                    next_derived_note = Some(format!(
                                        "Opened \"{title}\" beside script & started {short} in Model pane"
                                    ));
                                }
                                if ui.button(format!("{}  Open \"{title}\" only", icon::WAVEFORM))
                                    .on_hover_text(format!("Creates tab \"{title}\" beside script without running a model"))
                                    .clicked()
                                {
                                    let bundled_preds = decoded_preds
                                        .as_ref()
                                        .and_then(|r| r.as_ref().ok())
                                        .map(|(nm, p)| (nm.clone(), script_path.clone(), p.clone(), out.elapsed));
                                    *action_out = Some(ScriptAction::OpenDerivedTab {
                                        title: title.clone(),
                                        data: clone_export_data(derived),
                                        anns: out.annotations.clone(),
                                        preds: bundled_preds,
                                        run_model: None,
                                    });
                                    next_derived_note = Some(format!("Opened \"{title}\" beside script"));
                                }
                                true
                            } else {
                                false
                            };
                            #[cfg(not(feature = "onnx"))]
                            let handled_with_model = false;

                            if !handled_with_model {
                                let clicked = if view.opened_derived_note.is_none() {
                                    ui.primary_button(format!("{}  Open \"{title}\" beside script", icon::WAVEFORM))
                                        .on_hover_text(format!("Creates a new baked tab \"{title}\" in a side pane beside this script"))
                                        .clicked()
                                } else {
                                    ui.button(format!("{}  Open another copy of \"{title}\"", icon::WAVEFORM))
                                        .on_hover_text(format!("Creates a fresh duplicate tab \"{title}\" beside this script"))
                                        .clicked()
                                };
                                if clicked {
                                    #[cfg(feature = "onnx")]
                                    let bundled_preds = decoded_preds
                                        .as_ref()
                                        .and_then(|r| r.as_ref().ok())
                                        .map(|(nm, p)| (nm.clone(), script_path.clone(), p.clone(), out.elapsed));
                                    *action_out = Some(ScriptAction::OpenDerivedTab {
                                        title: title.clone(),
                                        data:  clone_export_data(derived),
                                        anns:  out.annotations.clone(),
                                        #[cfg(feature = "onnx")]
                                        preds: bundled_preds,
                                        #[cfg(feature = "onnx")]
                                        run_model: None,
                                    });
                                    next_derived_note = Some(format!("Opened \"{title}\" beside script"));
                                }
                            }
                        });

                        if let Some(note) = &view.opened_derived_note {
                            ui.add(egui::Label::new(
                                egui::RichText::new(format!("{}  {note}", icon::CHECK))
                                    .size(theme::text::MICRO).color(theme::success()),
                            ).wrap());
                        }
                        #[cfg(not(feature = "onnx"))]
                        if out.response.run_model.as_deref().is_some_and(|s| !s.trim().is_empty()) {
                            ui.add_space(theme::space::XS);
                            ui.horizontal_wrapped(|ui| {
                                ui.label(
                                    egui::RichText::new("Model hand-off requires Phasic Pro (--features onnx).")
                                        .size(theme::text::MICRO)
                                        .color(theme::text_muted()),
                                );
                                if ui.button(format!("{}  View AI Models…", icon::CPU)).clicked() {
                                    *action_out = Some(ScriptAction::OpenModelsPreview);
                                }
                            });
                        }
                    }

                    // ── 4. Secondary actions (bad channels, seek, model handoff) ─
                    if let Some(doc_id) = *doc_id {
                        #[cfg(feature = "onnx")]
                        let direct_run_model = if out.derived.is_none() {
                            out.response
                                .run_model
                                .as_deref()
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                        } else {
                            None
                        };
                        let has_secondary = !out.response.flag_bad_channels.is_empty()
                            || out.response.seek_s.is_some_and(f64::is_finite)
                            || {
                                #[cfg(feature = "onnx")]
                                { direct_run_model.is_some() }
                                #[cfg(not(feature = "onnx"))]
                                { false }
                            };
                        if has_secondary {
                            ui.add_space(theme::space::XS);
                            ui.horizontal_wrapped(|ui| {
                                if !out.response.flag_bad_channels.is_empty()
                                    && ui.button(format!(
                                        "{}  Flag bad channels ({})",
                                        icon::WARNING,
                                        out.response.flag_bad_channels.len()
                                    ))
                                    .on_hover_text("Mark returned channels as bad for interpolation (single undoable step)")
                                    .clicked()
                                {
                                    *action_out = Some(ScriptAction::FlagBadChannels {
                                        doc_id,
                                        names: out.response.flag_bad_channels.clone(),
                                    });
                                }

                                if let Some(t) = out.response.seek_s.filter(|t| t.is_finite()) {
                                    if ui.button(format!("{}  Seek to {}", icon::CROSSHAIR, fmt_clock_s(t)))
                                        .on_hover_text("Jump the recording plot to this timestamp")
                                        .clicked()
                                    {
                                        *action_out = Some(ScriptAction::SeekTo { doc_id, time_s: t });
                                    }
                                }

                                #[cfg(feature = "onnx")]
                                if let Some(spec) = direct_run_model {
                                    let rec_name = target_doc_name.unwrap_or("recording");
                                    if let Some(full_name) = super::infer_view::model_display_name_for_spec(spec) {
                                        let short = short_model_label(&full_name);
                                        if ui.button(format!("{}  Run {short} on {rec_name}", icon::CPU))
                                            .on_hover_text(format!("Opens Model pane for {rec_name} and runs {full_name}"))
                                            .clicked()
                                        {
                                            *action_out = Some(ScriptAction::RunModel {
                                                doc_id,
                                                model_spec: spec.to_string(),
                                            });
                                            next_ran_model_note = Some(format!(
                                                "Started {short} on {rec_name} in Model pane"
                                            ));
                                        }
                                    } else {
                                        ui.label(egui::RichText::new(format!(
                                            "{}  Model \"{spec}\" not found locally",
                                            icon::WARNING,
                                        )).size(theme::text::MICRO).color(theme::warn()));
                                    }
                                }
                            });
                            if let Some(note) = &view.ran_model_note {
                                ui.add(egui::Label::new(
                                    egui::RichText::new(format!("{}  {note}", icon::CHECK))
                                        .size(theme::text::MICRO).color(theme::success()),
                                ).wrap());
                            }
                        }
                    }

                    if !out.response.metrics.is_empty() {
                        ui.add_space(theme::space::XS);
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("METRICS")
                                .size(theme::text::MICRO).strong().color(theme::text_faint()));
                            if ui.add(egui::Button::new("Copy TSV").frame(false)).clicked() {
                                let mut tsv = String::from("channel\tmetric\tvalue\n");
                                for m in &out.response.metrics {
                                    tsv.push_str(&format!(
                                        "{}\t{}\t{}\n",
                                        m.channel.as_deref().unwrap_or(""),
                                        m.name,
                                        m.value
                                    ));
                                }
                                ui.ctx().output_mut(|o| o.copied_text = tsv);
                            }
                        });
                        egui::Grid::new(ui.id().with("sc_metrics_grid"))
                            .num_columns(3)
                            .spacing([theme::space::MD, theme::space::XS])
                            .show(ui, |ui| {
                                for m in &out.response.metrics {
                                    ui.label(egui::RichText::new(m.channel.as_deref().unwrap_or("—"))
                                        .size(theme::text::SMALL).color(theme::text_faint()));
                                    ui.label(egui::RichText::new(&m.name)
                                        .size(theme::text::SMALL).color(theme::text_muted()));
                                    ui.label(egui::RichText::new(&m.value)
                                        .size(theme::text::SMALL).color(theme::text_primary()));
                                    ui.end_row();
                                }
                            });
                    }
                });
            }
            if mark_applied_anns {
                view.applied_annotations = true;
            }
            #[cfg(feature = "onnx")]
            if mark_applied_preds {
                view.applied_predictions = true;
            }
            #[cfg(feature = "onnx")]
            if clear_applied_preds {
                view.applied_predictions = false;
            }
            if let Some(note) = next_derived_note {
                view.opened_derived_note = Some(note);
            }
            #[cfg(feature = "onnx")]
            if let Some(note) = next_ran_model_note {
                view.ran_model_note = Some(note);
            }
            if let Some(n) = next_note {
                view.note = Some(n);
            }

            // ── Live log console ──────────────────────────────────────────────
            let live_logs: Vec<String> = view
                .job
                .as_ref()
                .map(|j| j.progress.logs_snapshot())
                .unwrap_or_else(|| view.logs.clone());

            theme::card(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new(format!("CONSOLE ({})", live_logs.len()))
                        .size(theme::text::MICRO).strong().color(theme::text_faint()));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if !live_logs.is_empty() && ui.add(egui::Button::new("Copy").frame(false)).clicked() {
                            ui.ctx().output_mut(|o| o.copied_text = live_logs.join("\n"));
                        }
                        if view.job.is_none()
                            && !view.logs.is_empty()
                            && ui.add(egui::Button::new("Clear").frame(false)).clicked()
                        {
                            view.logs.clear();
                        }
                    });
                });
                if live_logs.is_empty() {
                    ui.label(egui::RichText::new("No console output yet.")
                        .size(theme::text::MICRO).color(theme::text_faint()));
                } else {
                    egui::ScrollArea::vertical()
                        .id_salt(ui.id().with("sc_log_scroll"))
                        .max_height(220.0)
                        .stick_to_bottom(true)
                        .show(ui, |ui| {
                            for line in &live_logs {
                                ui.label(egui::RichText::new(line)
                                    .monospace().size(theme::text::MICRO).color(theme::text_muted()));
                            }
                        });
                }
            });
        });
}

fn fmt_clock_s(secs: f64) -> String {
    let s = secs.max(0.0);
    let m = (s / 60.0).floor() as u64;
    let rem = s - (m as f64 * 60.0);
    if m > 0 {
        format!("{m}:{rem:04.1}")
    } else {
        format!("{rem:.1} s")
    }
}

fn clone_export_data(d: &ExportData) -> ExportData {
    ExportData {
        channels: d
            .channels
            .iter()
            .map(|c| crate::io::ExportChannel {
                name:    c.name.clone(),
                unit:    c.unit.clone(),
                kind:    c.kind,
                samples: c.samples.clone(),
                bdf:     c.bdf,
            })
            .collect(),
        sfreq:              d.sfreq,
        samples_per_record: d.samples_per_record,
        record_duration_s:  d.record_duration_s,
        start:              d.start.clone(),
        n_samples:          d.n_samples,
    }
}

struct DocSnapshot {
    plan:         ExportPlan,
    use_edited:   bool,
    crops:        Vec<(f64, f64)>,
    source_name:  Option<String>,
    source_path:  Option<String>,
    bad_channels: Vec<String>,
    reference:    String,
    annotations:  Vec<AnnotationItem>,
}

fn spawn_script(view: &mut ScriptView, doc: Option<&Document>, ctx: &egui::Context) {
    let (doc_id, snapshot) = if let Some(doc) = doc {
        let Some(plan) = doc.export_plan() else {
            view.last_error = Some("Waiting for recording to finish loading.".into());
            return;
        };
        let src_names = plan.source.channel_names();
        let mut bad_channels: Vec<String> = Vec::new();
        if let Some(interp_spec) = &doc.edits.interp {
            for &bi in &interp_spec.bad {
                if let Some(nm) = src_names.get(bi) {
                    if !bad_channels.contains(nm) {
                        bad_channels.push(nm.clone());
                    }
                }
            }
        }
        for nm in &doc.bids_bad_channels {
            if !bad_channels.contains(nm) {
                bad_channels.push(nm.clone());
            }
        }
        let annotations: Vec<AnnotationItem> = doc
            .edits
            .annotations_io()
            .into_iter()
            .map(|a| AnnotationItem {
                onset_s:    a.onset_s,
                duration_s: a.duration_s,
                text:       a.text,
            })
            .collect();
        let crops: Vec<(f64, f64)> = doc
            .edits
            .crops
            .iter()
            .map(|c| (c.start_s, c.end_s))
            .collect();
        let reference = format!("{:?}", plan.reference);
        let snap = DocSnapshot {
            plan,
            use_edited: view.use_edited_signal,
            crops,
            source_name: doc.file_name.clone(),
            source_path: doc.path.as_ref().map(|p| p.display().to_string()),
            bad_channels,
            reference,
            annotations,
        };
        (Some(doc.id), Some(snap))
    } else {
        (None, None)
    };

    let code = view.code.clone();
    let saved_path = view.script_path.clone();
    let is_dirty = view.is_dirty();
    let env = view.env_config.active.clone();
    let params = params_to_json(&view.param_specs, &view.param_values);
    let script_label = saved_path
        .as_ref()
        .and_then(|p| p.file_stem())
        .and_then(|s| s.to_str())
        .unwrap_or("script")
        .to_string();
    let display_path = saved_path.clone().unwrap_or_else(|| PathBuf::from("<scratchpad>"));

    let progress = Arc::new(ScriptProgress::new());
    let progress_bg = Arc::clone(&progress);
    let (tx, rx) = std::sync::mpsc::channel();
    let ctx_bg = ctx.clone();

    std::thread::spawn(move || {
        let res = run_worker(
            snapshot,
            code,
            saved_path,
            is_dirty,
            env,
            params,
            &progress_bg,
            &ctx_bg,
        );
        let _ = tx.send(res);
        ctx_bg.request_repaint();
    });

    view.last_error = None;
    view.logs.clear();
    view.job = Some(RunningScript {
        progress,
        rx,
        started: Instant::now(),
        doc_id,
        script_label,
        script_path: display_path,
    });
}

#[allow(clippy::too_many_arguments)]
fn run_worker(
    snapshot:   Option<DocSnapshot>,
    code:       String,
    saved_path: Option<PathBuf>,
    is_dirty:   bool,
    env:        PythonEnv,
    params:     serde_json::Value,
    progress:   &ScriptProgress,
    ctx:        &egui::Context,
) -> Result<ScriptOutput, ScriptError> {
    let mut temp_script_guard: Option<PathBuf> = None;
    let script_path = match saved_path {
        Some(ref p) if !is_dirty && p.is_file() => p.clone(),
        _ => {
            let tmp = std::env::temp_dir().join(format!(
                "phasic-scratch-{}-{}.py",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos())
                    .unwrap_or(0)
            ));
            std::fs::write(&tmp, &code)
                .map_err(|e| ScriptError::Launch(format!("cannot write temp script: {e}")))?;
            temp_script_guard = Some(tmp.clone());
            tmp
        }
    };

    let working_dir = saved_path.as_ref().and_then(|p| p.parent()).map(Path::to_path_buf);
    let opts = ScriptRunOpts {
        script_path,
        env,
        working_dir,
        mode: ScriptMode::Script,
        timeout: None,
        params,
    };
    let tick = || ctx.request_repaint();

    let out = if let Some(snap) = snapshot {
        progress.set(0.01, "Preparing recording samples");
        ctx.request_repaint();
        let time_offset_s = snap.plan.source.export_offset_s();
        let mut data = if snap.use_edited {
            crate::io::bake::bake_with_options(
                &*snap.plan.source,
                &crate::io::bake::BakeOptions {
                    asr_channels:    snap.plan.asr_clean.as_ref().map(|c| c.channels.as_slice()),
                    interp:          snap.plan.interp.as_deref(),
                    montage:         snap.plan.montage.as_deref(),
                    is_csd:          snap.plan.is_csd,
                    detrend:         snap.plan.preprocess.detrend,
                    detrend_scope:   snap.plan.preprocess.detrend_scope,
                    filters:         &snap.plan.filters,
                    filter_scope:    snap.plan.filter_scope,
                    resample_hz:     snap.plan.preprocess.resample_hz,
                    normalize:       snap.plan.preprocess.normalize,
                    normalize_scope: snap.plan.preprocess.normalize_scope,
                    normalize_clamp: snap.plan.preprocess.normalize_clamp,
                    proj:            snap.plan.proj.as_deref(),
                    kind_overrides:  Some(&snap.plan.kind_overrides),
                    channel_scales:  None,
                },
            )
            .map_err(|e| ScriptError::Launch(format!("failed to prepare recording: {e}")))?
        } else {
            crate::io::bake::bake_with_options(
                &*snap.plan.source,
                &crate::io::bake::BakeOptions {
                    asr_channels:    None,
                    interp:          None,
                    montage:         None,
                    is_csd:          false,
                    detrend:         crate::dsp::DetrendMode::Off,
                    detrend_scope:   snap.plan.preprocess.detrend_scope,
                    filters:         &[],
                    filter_scope:    snap.plan.filter_scope,
                    resample_hz:     None,
                    normalize:       crate::dsp::Normalize::Off,
                    normalize_scope: snap.plan.preprocess.normalize_scope,
                    normalize_clamp: None,
                    proj:            None,
                    kind_overrides:  Some(&snap.plan.kind_overrides),
                    channel_scales:  None,
                },
            )
            .map_err(|e| ScriptError::Launch(format!("failed to prepare recording: {e}")))?
        };

        if snap.use_edited && !snap.crops.is_empty() {
            data = data.with_regions(&snap.crops);
        }

        let ch_names: Vec<String> = data.channels.iter().map(|c| c.name.clone()).collect();
        let positions = crate::interp::positions_for(&ch_names, snap.plan.electrodes.as_deref());
        let channels: Vec<ChannelDesc> = data
            .channels
            .iter()
            .zip(positions)
            .map(|(c, pos)| ChannelDesc {
                name:  c.name.clone(),
                kind:  format!("{:?}", c.kind),
                unit:  c.unit.clone(),
                valid: true,
                pos,
            })
            .collect();
        let rows: Vec<Option<&[f32]>> = data
            .channels
            .iter()
            .map(|c| Some(c.samples.as_slice()))
            .collect();
        let meta = RequestMeta {
            source_file:  snap.source_name.as_deref(),
            source_path:  snap.source_path.as_deref(),
            bad_channels: snap.bad_channels,
            reference:    snap.reference,
        };
        run_script_blocking(
            &rows,
            data.n_samples,
            data.sfreq,
            time_offset_s,
            meta,
            channels,
            snap.annotations,
            None,
            &opts,
            progress,
            &tick,
        )
    } else {
        progress.set(0.01, "Starting standalone script");
        ctx.request_repaint();
        run_script_blocking(
            &[],
            0,
            0.0,
            0.0,
            RequestMeta::default(),
            Vec::new(),
            Vec::new(),
            None,
            &opts,
            progress,
            &tick,
        )
    };

    if let Some(tmp) = temp_script_guard {
        let _ = std::fs::remove_file(tmp);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn highlight_python_tiles_utf8_input_contiguously() {
        let sample = r#"# phasic:param threshold float 2.5 min=0.5 label="Threshold (µV)"
"""Multiline docstring — EEG → µV"""
@decorator
def detect(x):
    # comment with unicode: α β γ — →
    msg = f"peak={3.14e-2} \"µV\""
    return len(x) if x is not None else 0
"#;
        for dark in [true, false] {
            let job = highlight_python(sample, egui::FontId::monospace(13.0), dark);
            assert_eq!(job.text, sample);
            assert!(job.wrap.max_width.is_infinite());
            let mut cursor = 0usize;
            for sec in &job.sections {
                assert_eq!(sec.byte_range.start, cursor, "gap/overlap at {cursor}");
                assert!(sec.byte_range.end >= sec.byte_range.start);
                assert!(sample.is_char_boundary(sec.byte_range.start));
                assert!(sample.is_char_boundary(sec.byte_range.end));
                cursor = sec.byte_range.end;
            }
            assert_eq!(cursor, sample.len());
        }
    }
}
