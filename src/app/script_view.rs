//! Lightweight `Pane::Script` workspace tab — run out-of-process Python scripts
//! (`phasic-script/v1`) over the open recording via raw `f32` mmap + JSON, apply
//! annotations / derived channels / prediction lanes, inspect metrics & logs, or
//! edit in an external editor with auto-reload on save.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc::{Receiver, TryRecvError};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use eframe::egui;
use egui_phosphor::regular as icon;

use crate::io::{Annotation, ExportData, FiniteSource};
use crate::script::env::{
    detect_python_envs, load_env_config, probe_env, save_env_config, PythonEnv, PythonEnvConfig,
};
use crate::script::templates::TEMPLATES;
use crate::script::{
    run_script_blocking, AnnotationItem, ChannelDesc, ScriptError, ScriptMode, ScriptOutput,
    ScriptProgress, ScriptRunOpts,
};
use crate::ui::theme::{self, UiExt};

use super::{DocId, Document};

/// Action bubbled up from `Pane::Script` to `App` after the tile tree renders.
pub(crate) enum ScriptAction {
    MergeAnnotations {
        doc_id: DocId,
        anns:   Vec<Annotation>,
        label:  String,
    },
    OpenDerivedTab {
        #[allow(dead_code)]
        source_doc: DocId,
        title:      String,
        data:       ExportData,
    },
    #[cfg(feature = "onnx")]
    ApplyPredictions {
        doc_id:      DocId,
        name:        String,
        script_path: PathBuf,
        preds:       crate::infer::Predictions,
        elapsed:     Duration,
    },
}

struct RunningScript {
    progress:     Arc<ScriptProgress>,
    rx:           Receiver<Result<ScriptOutput, ScriptError>>,
    started:      Instant,
    doc_id:       DocId,
    script_label: String,
    script_path:  PathBuf,
}

/// State owned by one `Pane::Script` workspace tab.
pub(crate) struct ScriptView {
    pub doc:                 Option<DocId>,
    script_path:             Option<PathBuf>,
    code:                    String,
    saved_code:              String,
    last_mtime:              Option<SystemTime>,
    last_poll:               Instant,
    auto_reload:             bool,
    disk_changed_while_dirty: bool,
    use_edited_signal:       bool,
    env_config:              PythonEnvConfig,
    detected_envs:           Vec<(String, PythonEnv)>,
    env_probe_msg:           Option<(bool, String)>,
    pending_trust:           Option<(PathBuf, String)>,
    job:                     Option<RunningScript>,
    last_output:             Option<(DocId, String, PathBuf, ScriptOutput)>,
    last_error:              Option<String>,
    logs:                    Vec<String>,
    note:                    Option<(bool, String)>,
}

impl ScriptView {
    pub(crate) fn new(doc: Option<DocId>) -> Self {
        let tpl = &TEMPLATES[0];
        let env_config = load_env_config();
        let detected_envs = detect_python_envs(&env_config.saved_executables);
        Self {
            doc,
            script_path: None,
            code: tpl.code.to_string(),
            saved_code: tpl.code.to_string(),
            last_mtime: None,
            last_poll: Instant::now(),
            auto_reload: true,
            disk_changed_while_dirty: false,
            use_edited_signal: true,
            env_config,
            detected_envs,
            env_probe_msg: None,
            pending_trust: None,
            job: None,
            last_output: None,
            last_error: None,
            logs: Vec::new(),
            note: None,
        }
    }

    pub(crate) fn is_dirty(&self) -> bool {
        self.code != self.saved_code
    }

    /// Progress percentage `0..=100` while a script is running (for the tab title).
    pub(crate) fn active_pct(&self) -> Option<u8> {
        let j = self.job.as_ref()?;
        Some((j.progress.fraction().clamp(0.0, 1.0) * 100.0).round() as u8)
    }

    /// Poll an in-flight script job (called from both `App::poll_background` and `render`).
    pub(crate) fn poll_job(&mut self) -> bool {
        let Some(j) = self.job.as_ref() else { return false };
        match j.rx.try_recv() {
            Ok(res) => {
                let done = self.job.take().unwrap();
                match res {
                    Ok(out) => {
                        self.logs = out.logs.clone();
                        self.last_error = None;
                        self.last_output = Some((done.doc_id, done.script_label, done.script_path, out));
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
                true
            }
            Err(TryRecvError::Disconnected) => {
                let done = self.job.take().unwrap();
                self.logs = done.progress.logs_snapshot();
                self.last_error = Some("Script worker terminated unexpectedly.".into());
                true
            }
            Err(TryRecvError::Empty) => false,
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
                self.note = None;
            }
            Err(e) => {
                self.note = Some((false, format!("Could not open {}: {e}", path.display())));
            }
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
            }
        } else {
            self.disk_changed_while_dirty = true;
        }
    }

    fn refresh_envs(&mut self) {
        self.detected_envs = detect_python_envs(&self.env_config.saved_executables);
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

    if view.job.is_some() {
        ctx.request_repaint_after(Duration::from_millis(100));
    }

    let target_doc = view.doc.and_then(|id| documents.iter().find(|d| d.id == id));
    let busy = view.job.is_some();

    // ── 1. Top bar ────────────────────────────────────────────────────────────
    theme::pane_bar_wrapped(ui, |ui| {
        ui.label(egui::RichText::new(icon::CODE).size(theme::text::BODY).color(theme::accent()));
        let title = if view.is_dirty() { "Script *" } else { "Script" };
        ui.label(egui::RichText::new(title).size(theme::text::BODY).strong().color(theme::text_primary()));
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
            egui::ComboBox::from_id_salt(ui.id().with("sc_doc_pick"))
                .selected_text(egui::RichText::new(sel_name).size(theme::text::SMALL))
                .width(175.0)
                .show_ui(ui, |ui| {
                    for d in documents {
                        let lbl = d.file_name.as_deref().unwrap_or("(unsaved)");
                        if ui.selectable_label(view.doc == Some(d.id), lbl).clicked() {
                            view.doc = Some(d.id);
                        }
                    }
                });
        }

        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if theme::chip_toggle(ui, "Auto-reload", view.auto_reload, None)
                .on_hover_text("Reload the script automatically when saved in an external editor")
                .clicked()
            {
                view.auto_reload = !view.auto_reload;
            }

            if ui.add_enabled(
                !busy,
                egui::Button::new(format!("{}  Open in editor", icon::ARROW_SQUARE_OUT))
                    .min_size(egui::vec2(0.0, theme::CONTROL_H)),
            )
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
                    if let Err(e) = open_in_external_editor(&p) {
                        view.note = Some((false, e));
                    }
                }
            }

            if ui.add_enabled(
                !busy,
                egui::Button::new("Save as…").min_size(egui::vec2(0.0, theme::CONTROL_H)),
            )
            .clicked()
            {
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
            }

            if ui.add_enabled(
                !busy && (view.is_dirty() || view.script_path.is_none()),
                egui::Button::new(format!("{}  Save", icon::FLOPPY_DISK))
                    .min_size(egui::vec2(0.0, theme::CONTROL_H)),
            )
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

            if ui.add_enabled(
                !busy,
                egui::Button::new(format!("{}  Open…", icon::FOLDER_OPEN))
                    .min_size(egui::vec2(0.0, theme::CONTROL_H)),
            )
            .clicked()
            {
                let mut dlg = rfd::FileDialog::new()
                    .set_title("Open Python script")
                    .add_filter("Python script", &["py"]);
                if let Some(dir) = crate::paths::user_scripts_dir().filter(|d| d.is_dir()) {
                    dlg = dlg.set_directory(dir);
                }
                if let Some(p) = dlg.pick_file() {
                    view.load_from_path(p);
                }
            }

            ui.menu_button("Templates ▾", |ui| {
                for tpl in TEMPLATES {
                    if ui
                        .add_enabled(!busy, egui::Button::new(tpl.name))
                        .on_hover_text(tpl.description)
                        .clicked()
                    {
                        view.code = tpl.code.to_string();
                        view.saved_code = tpl.code.to_string();
                        view.script_path = None;
                        view.last_mtime = None;
                        view.disk_changed_while_dirty = false;
                        view.pending_trust = None;
                        view.note = Some((true, format!("Loaded template: {}", tpl.name)));
                        ui.close_menu();
                    }
                }
            });
        });
    });

    // ── 2. Python environment & Run bar ───────────────────────────────────────
    let mut trigger_run = false;
    theme::pane_bar_wrapped(ui, |ui| {
        ui.label(egui::RichText::new("Python:")
            .size(theme::text::SMALL).color(theme::text_faint()));
        let active_lbl = view.env_config.active.short_label();
        egui::ComboBox::from_id_salt(ui.id().with("sc_env_pick"))
            .selected_text(egui::RichText::new(active_lbl).size(theme::text::SMALL))
            .width(170.0)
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

        if ui.add_enabled(!busy, egui::Button::new("Test").min_size(egui::vec2(0.0, theme::CONTROL_H)))
            .on_hover_text("Check that the selected Python environment runs")
            .clicked()
        {
            view.env_probe_msg = Some(match probe_env(&view.env_config.active) {
                Ok(v) => (true, v),
                Err(e) => (false, e),
            });
        }

        theme::bar_divider(ui);
        if theme::chip_toggle(ui, "Edited view", view.use_edited_signal, None)
            .on_hover_text("Pass the filtered/montaged signal currently viewed (off = raw source samples)")
            .clicked()
        {
            view.use_edited_signal = !view.use_edited_signal;
        }

        let path_lbl = view
            .script_path
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "Unsaved scratchpad".into());
        ui.label(egui::RichText::new(path_lbl)
            .size(theme::text::MICRO).color(theme::text_faint()));

        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if let Some(j) = &view.job {
                let pct = (j.progress.fraction().clamp(0.0, 1.0) * 100.0).round() as u8;
                if ui.add(egui::Button::new(format!("{}  Cancel ({pct}%)", icon::STOP))
                    .min_size(egui::vec2(0.0, theme::CONTROL_H)))
                    .clicked()
                {
                    j.progress.cancel();
                }
                ui.label(egui::RichText::new(format!("{:.1}s", j.started.elapsed().as_secs_f32()))
                    .size(theme::text::SMALL).color(theme::accent()));
            } else {
                let can_run = target_doc.is_some_and(|d| d.source.is_some() && !d.is_live());
                let run_resp = if can_run {
                    ui.primary_button(format!("{}  Run", icon::PLAY))
                } else {
                    ui.add_enabled(
                        false,
                        egui::Button::new(format!("{}  Run", icon::PLAY))
                            .min_size(egui::vec2(0.0, theme::CONTROL_H)),
                    )
                    .on_disabled_hover_text("Open a finite recording to run a script")
                };
                if run_resp.clicked() {
                    trigger_run = true;
                }
            }
        });
    });

    // ── 3. Notices, external-change banner, and trust gate ────────────────────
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
        if let Some(doc) = target_doc {
            spawn_script_for_doc(view, doc, &ctx);
        }
    }

    // ── 4. Responsive split body: code editor + outputs/logs ──────────────────
    let avail = ui.available_size();
    let wide = avail.x >= 720.0;
    egui::Frame::none()
        .inner_margin(egui::Margin::symmetric(theme::space::MD, theme::space::SM))
        .show(ui, |ui| {
            let inner_w = ui.available_width();
            if wide {
                let left_w = (inner_w * 0.56).clamp(320.0, inner_w - 260.0);
                let right_w = (inner_w - left_w - theme::space::MD * 2.0).max(240.0);
                ui.horizontal_top(|ui| {
                    ui.allocate_ui_with_layout(
                        egui::vec2(left_w, ui.available_height()),
                        egui::Layout::top_down(egui::Align::Min),
                        |ui| render_editor(ui, view, busy),
                    );
                    ui.separator();
                    ui.allocate_ui_with_layout(
                        egui::vec2(right_w, ui.available_height()),
                        egui::Layout::top_down(egui::Align::Min),
                        |ui| render_outputs(ui, view, action_out),
                    );
                });
            } else {
                let top_h = (ui.available_height() * 0.50).clamp(160.0, 360.0);
                ui.allocate_ui_with_layout(
                    egui::vec2(inner_w, top_h),
                    egui::Layout::top_down(egui::Align::Min),
                    |ui| render_editor(ui, view, busy),
                );
                ui.separator();
                render_outputs(ui, view, action_out);
            }
        });

    resp.clicked()
}

fn render_editor(ui: &mut egui::Ui, view: &mut ScriptView, busy: bool) {
    egui::ScrollArea::both()
        .id_salt(ui.id().with("sc_code_scroll"))
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.add_enabled(
                !busy,
                egui::TextEdit::multiline(&mut view.code)
                    .code_editor()
                    .desired_width(f32::INFINITY)
                    .desired_rows(26)
                    .lock_focus(true),
            );
        });
}

fn render_outputs(
    ui:         &mut egui::Ui,
    view:       &mut ScriptView,
    action_out: &mut Option<ScriptAction>,
) {
    egui::ScrollArea::vertical()
        .id_salt(ui.id().with("sc_out_scroll"))
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = theme::space::SM;

            if let Some(j) = &view.job {
                theme::card(ui, |ui| {
                    ui.set_width(ui.available_width());
                    let st = j.progress.status();
                    ui.label(egui::RichText::new(if st.is_empty() { "Running script…".into() } else { st })
                        .size(theme::text::SMALL).color(theme::accent()));
                    ui.add(egui::ProgressBar::new(j.progress.fraction()).show_percentage());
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
            if let Some((doc_id, label, script_path, out)) = &view.last_output {
                #[cfg(not(feature = "onnx"))]
                let _ = script_path;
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

                    ui.horizontal_wrapped(|ui| {
                        if !out.annotations.is_empty()
                            && ui.primary_button(format!(
                                "{}  Apply annotations ({})",
                                icon::TAG,
                                out.annotations.len()
                            ))
                            .on_hover_text("Merge returned annotations onto the recording as a single undoable step")
                            .clicked()
                        {
                            *action_out = Some(ScriptAction::MergeAnnotations {
                                doc_id: *doc_id,
                                anns:   out.annotations.clone(),
                                label:  label.clone(),
                            });
                        }

                        if let Some(derived) = &out.derived {
                            let n_ch = derived.channels.len();
                            if ui.button(format!("{}  Open derived tab ({n_ch} ch)", icon::WAVEFORM))
                                .on_hover_text("Open the script's derived channels in a new BAKED tab")
                                .clicked()
                            {
                                let title = out
                                    .response
                                    .derived
                                    .as_ref()
                                    .map(|d| d.title.trim())
                                    .filter(|s| !s.is_empty())
                                    .unwrap_or(label.as_str())
                                    .to_string();
                                *action_out = Some(ScriptAction::OpenDerivedTab {
                                    source_doc: *doc_id,
                                    title,
                                    data: clone_export_data(derived),
                                });
                            }
                        }

                        if let Some(track) = &out.response.predictions {
                            if !track.items.is_empty() {
                                #[cfg(feature = "onnx")]
                                {
                                    if ui.button(format!(
                                        "{}  Apply predictions ({})",
                                        icon::CHART_BAR,
                                        track.items.len()
                                    ))
                                    .on_hover_text("Attach returned predictions as a lane on the recording plot")
                                    .clicked()
                                    {
                                        let preds = crate::infer::Predictions {
                                            labels: track.labels.clone(),
                                            items: track
                                                .items
                                                .iter()
                                                .enumerate()
                                                .map(|(window, it)| crate::infer::predict::Prediction {
                                                    window,
                                                    start_s: it.start_s,
                                                    end_s:   it.end_s,
                                                    class:   it.class,
                                                    score:   it.score.clamp(0.0, 1.0),
                                                    probs:   it.probs.clone(),
                                                })
                                                .collect(),
                                        };
                                        let name = if track.name.trim().is_empty() {
                                            label.clone()
                                        } else {
                                            track.name.clone()
                                        };
                                        *action_out = Some(ScriptAction::ApplyPredictions {
                                            doc_id: *doc_id,
                                            name,
                                            script_path: script_path.clone(),
                                            preds,
                                            elapsed: out.elapsed,
                                        });
                                    }
                                }
                                #[cfg(not(feature = "onnx"))]
                                {
                                    ui.label(egui::RichText::new(
                                        format!("{} predictions returned (build with --features onnx to attach lane)", track.items.len())
                                    ).size(theme::text::MICRO).color(theme::text_faint()));
                                }
                            }
                        }

                        if !out.annotations.is_empty()
                            && ui.button(format!("{}  Save _events.tsv…", icon::EXPORT))
                                .clicked()
                        {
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

fn spawn_script_for_doc(view: &mut ScriptView, doc: &Document, ctx: &egui::Context) {
    let Some(source) = doc.source.as_ref().filter(|_| !doc.is_live()).cloned() else {
        view.last_error = Some("Open a finite recording before running a script.".into());
        return;
    };
    let doc_id = doc.id;
    let source_name = doc.file_name.clone();
    let n_src_ch = source.channel_names().len();
    let kind_overrides: Vec<crate::signal::ChannelKind> = if doc.ch_meta.len() == n_src_ch {
        doc.ch_meta.iter().map(|m| m.kind).collect()
    } else {
        source
            .channel_meta()
            .map(|ms| ms.iter().map(|m| m.kind).collect())
            .unwrap_or_else(|| vec![crate::signal::ChannelKind::Eeg; n_src_ch])
    };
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

    let use_edited = view.use_edited_signal;
    let filters = if use_edited { doc.edits.filters.clone() } else { Vec::new() };
    let filter_scope = doc.edits.filter_scope;
    let detrend = if use_edited { doc.edits.preprocess.detrend } else { crate::dsp::DetrendMode::Off };
    let detrend_scope = doc.edits.preprocess.detrend_scope;
    let resample_hz = if use_edited { doc.edits.preprocess.resample_hz } else { None };
    let normalize = if use_edited { doc.edits.preprocess.normalize } else { crate::dsp::Normalize::Off };
    let normalize_scope = doc.edits.preprocess.normalize_scope;
    let normalize_clamp = doc.edits.preprocess.normalize_clamp;

    let code = view.code.clone();
    let saved_path = view.script_path.clone();
    let is_dirty = view.is_dirty();
    let env = view.env_config.active.clone();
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
        let res = run_for_doc_worker(
            source,
            source_name,
            kind_overrides,
            annotations,
            filters,
            filter_scope,
            detrend,
            detrend_scope,
            resample_hz,
            normalize,
            normalize_scope,
            normalize_clamp,
            code,
            saved_path,
            is_dirty,
            env,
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
fn run_for_doc_worker(
    source:          Arc<dyn FiniteSource>,
    source_name:     Option<String>,
    kind_overrides:  Vec<crate::signal::ChannelKind>,
    annotations:     Vec<AnnotationItem>,
    filters:         Vec<crate::dsp::FilterSpec>,
    filter_scope:    crate::dsp::FilterScope,
    detrend:         crate::dsp::DetrendMode,
    detrend_scope:   crate::dsp::FilterScope,
    resample_hz:     Option<f32>,
    normalize:       crate::dsp::Normalize,
    normalize_scope: crate::dsp::FilterScope,
    normalize_clamp: Option<f32>,
    code:            String,
    saved_path:      Option<PathBuf>,
    is_dirty:        bool,
    env:             PythonEnv,
    progress:        &ScriptProgress,
    ctx:             &egui::Context,
) -> Result<ScriptOutput, ScriptError> {
    progress.set(0.01, "Preparing recording samples");
    ctx.request_repaint();
    let data = crate::io::bake::bake_with_options(
        &*source,
        &crate::io::bake::BakeOptions {
            asr_channels:    None,
            interp:          None,
            montage:         None,
            is_csd:          false,
            detrend,
            detrend_scope,
            filters:         &filters,
            filter_scope,
            resample_hz,
            normalize,
            normalize_scope,
            normalize_clamp,
            proj:            None,
            kind_overrides:  Some(&kind_overrides),
            channel_scales:  None,
        },
    )
    .map_err(|e| ScriptError::Launch(format!("failed to prepare recording: {e}")))?;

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

    let channels: Vec<ChannelDesc> = data
        .channels
        .iter()
        .map(|c| ChannelDesc {
            name:  c.name.clone(),
            kind:  format!("{:?}", c.kind),
            unit:  c.unit.clone(),
            valid: true,
        })
        .collect();
    let rows: Vec<Option<&[f32]>> = data
        .channels
        .iter()
        .map(|c| Some(c.samples.as_slice()))
        .collect();
    let working_dir = saved_path.as_ref().and_then(|p| p.parent()).map(Path::to_path_buf);
    let opts = ScriptRunOpts {
        script_path,
        env,
        working_dir,
        mode: ScriptMode::Script,
        timeout: None,
        params: serde_json::json!({}),
    };
    let tick = || ctx.request_repaint();
    let out = run_script_blocking(
        &rows,
        data.n_samples,
        data.sfreq,
        0.0,
        source_name.as_deref(),
        channels,
        annotations,
        None,
        &opts,
        progress,
        &tick,
    );
    if let Some(tmp) = temp_script_guard {
        let _ = std::fs::remove_file(tmp);
    }
    out
}
