//! The "Get models" window — the user-facing side of `model_install`.
//!
//! One window for the whole app, drawn once per frame from `App::show_windows`; any
//! inference pane can open it.  A restricted-licence model cannot be installed without the
//! user ticking an explicit non-commercial undertaking, and the window says plainly that
//! the model comes from its authors and is converted on this computer — Phasic does not
//! distribute it.  See `docs/roadmap/model-installer-plan.md`.

use std::path::PathBuf;
use std::sync::mpsc::{Receiver, TryRecvError};
use std::sync::{Arc, Mutex};

use eframe::egui;
use egui_phosphor::regular as icon;

use crate::infer::catalog::{self, InstallRecipe};
use crate::ui::theme::{self, UiExt};
use super::model_install::{self as install, InstallError, InstallProgress, Step, JOB};

struct BgResult {
    ok:              bool,
    message:         String,
    imported:        Option<PathBuf>,
    refresh_size:    bool,
    refresh_catalog: bool,
}

#[derive(Default)]
struct LibraryState {
    open:              bool,
    /// The recipe whose consent panel is showing, and whether its box is ticked.
    consent:           Option<(&'static str, bool)>,
    /// Inline confirmation before deleting an installed model.
    confirm_remove:    Option<&'static str>,
    /// Inline confirmation before overwriting an existing model on folder import.
    confirm_overwrite: Option<(PathBuf, String)>,
    /// The last finished install, per recipe id: the manifest, or what went wrong.
    results:           Vec<(&'static str, Result<PathBuf, InstallError>)>,
    /// Disk used by the conversion tools, measured off-thread.
    tools_bytes:       Option<u64>,
    bg_size:           Option<Receiver<u64>>,
    bg_action:         Option<(String, Receiver<BgResult>)>,
    /// A one-line outcome of a footer action (import, save, free, remove).
    note:              Option<(bool, String)>,
}

static STATE: Mutex<LibraryState> = Mutex::new(LibraryState {
    open: false,
    consent: None,
    confirm_remove: None,
    confirm_overwrite: None,
    results: Vec::new(),
    tools_bytes: None,
    bg_size: None,
    bg_action: None,
    note: None,
});

/// Whether the "Get models" modal is currently open (used by `App::handle_keys`).
pub(crate) fn is_open() -> bool {
    STATE.lock().map(|s| s.open).unwrap_or(false)
}

/// Open the window (from an inference pane or toolbar "Get models…").
pub(crate) fn open(ctx: &egui::Context) {
    if let Ok(mut s) = STATE.lock() {
        s.open = true;
        s.bg_size = Some(spawn_tools_size(ctx));
    }
    super::infer_view::invalidate_model_list();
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
            },
            Err(e) => BgResult {
                ok: false,
                message: e,
                imported: None,
                refresh_size: false,
                refresh_catalog: false,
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
            },
            Err(e) => BgResult {
                ok: false,
                message: format!("Could not remove the tools: {e}"),
                imported: None,
                refresh_size: true,
                refresh_catalog: false,
            },
        };
        let _ = tx.send(res);
        ctx.request_repaint();
    });
    rx
}

/// Draw the window if open, and collect finished install / background tasks.  Called once per frame.
pub(crate) fn show(ctx: &egui::Context) {
    poll_job(ctx);
    // Snapshot `JOB` *before* locking `STATE` so we never invert lock order (`JOB` → `STATE`).
    let running: Option<(&'static str, Arc<InstallProgress>)> = JOB
        .lock()
        .ok()
        .and_then(|j| j.as_ref().map(|j| (j.recipe.id, j.progress.clone())));

    let mut to_start: Option<(&'static InstallRecipe, Option<u64>)> = None;

    {
        let Ok(mut s) = STATE.lock() else { return };
        poll_bg(&mut s, ctx);
        if !s.open { return; }

        if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            if s.confirm_remove.is_some() {
                s.confirm_remove = None;
            } else if s.confirm_overwrite.is_some() {
                s.confirm_overwrite = None;
            } else if s.consent.is_some() {
                s.consent = None;
            } else {
                s.open = false;
                s.note = None;
                return;
            }
        }

        let mut open = true;
        egui::Window::new(format!("{}  Get models", icon::DOWNLOAD_SIMPLE))
            .collapsible(false)
            .resizable(false)
            .default_width(500.0)
            .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
            .open(&mut open)
            .show(ctx, |ui| {
                ui.spacing_mut().item_spacing.y = theme::space::GAP;
                ui.label(egui::RichText::new(
                    "Models are downloaded from their authors and converted on this computer. \
                     Phasic does not distribute them; each keeps its own licence.")
                    .size(theme::text::SMALL).color(theme::text_muted()));

                if let Some(advisory) = catalog::platform_convert_note() {
                    ui.label(egui::RichText::new(advisory)
                        .size(theme::text::SMALL).color(theme::warn()));
                }

                for recipe in catalog::builtin() {
                    if let Some(req) = recipe_card(ui, &mut s, recipe, running.as_ref()) {
                        to_start = Some(req);
                    }
                }

                ui.add_space(theme::space::XS);
                ui.separator();
                footer(ui, &mut s, running.is_some());
            });
        if !open {
            s.open = false;
            s.consent = None;
            s.confirm_remove = None;
            s.confirm_overwrite = None;
            s.note = None;
        }
    }

    // Start the install job outside the `STATE` lock so lock ordering stays strictly `JOB` → `STATE`.
    if let Some((r, consented)) = to_start {
        if let Err(e) = start(r, consented, ctx) {
            if let Ok(mut s) = STATE.lock() {
                s.results.retain(|(id, _)| *id != r.id);
                s.results.push((r.id, Err(e)));
            }
        }
    }
}

/// Move a finished job's result into the window state, and remember a new install.
fn poll_job(ctx: &egui::Context) {
    let completed = {
        let Ok(mut job) = JOB.lock() else { return };
        let Some(j) = job.as_ref() else { return };
        match j.rx.try_recv() {
            Ok(result) => {
                let id = j.recipe.id;
                *job = None;
                Some((id, result))
            }
            Err(TryRecvError::Disconnected) => {
                let id = j.recipe.id;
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
    let Some((id, result)) = completed else { return };
    if let Ok(path) = &result { super::infer_view::push_recent(path); }
    super::infer_view::invalidate_model_list();
    if let Ok(mut s) = STATE.lock() {
        s.results.retain(|(r, _)| *r != id);
        s.results.push((id, result));
        s.bg_size = Some(spawn_tools_size(ctx));
    }
}

fn poll_bg(s: &mut LibraryState, ctx: &egui::Context) {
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
                if res.refresh_catalog { super::infer_view::invalidate_model_list(); }
                if res.refresh_size { s.bg_size = Some(spawn_tools_size(ctx)); }
                s.note = Some((res.ok, res.message));
            }
            Err(TryRecvError::Disconnected) => {
                s.bg_action = None;
                s.note = Some((false, "Background action stopped unexpectedly.".into()));
            }
            Err(TryRecvError::Empty) => {}
        }
    }
}

fn recipe_card(
    ui:      &mut egui::Ui,
    s:       &mut LibraryState,
    r:       &'static InstallRecipe,
    running: Option<&(&'static str, Arc<InstallProgress>)>,
) -> Option<(&'static InstallRecipe, Option<u64>)> {
    let mut start_req = None;
    theme::card(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal_wrapped(|ui| {
            ui.label(egui::RichText::new(r.display_name).size(theme::text::BODY).strong()
                         .color(theme::text_primary()));
            if !r.licence.commercial_ok {
                theme::chip_badge(ui, "NON-COMMERCIAL", theme::warn())
                    .on_hover_text(format!("{} — commercial use is not permitted", r.licence.name));
            }
        });
        ui.label(egui::RichText::new(r.task).size(theme::text::SMALL).color(theme::text_muted()));
        let short_commit = r.upstream.commit.get(..7).unwrap_or(r.upstream.commit);
        ui.horizontal_wrapped(|ui| {
            ui.label(egui::RichText::new("From").size(theme::text::SMALL).color(theme::text_faint()));
            ui.hyperlink_to(egui::RichText::new(r.upstream.repo).size(theme::text::SMALL),
                            r.upstream.page_url());
            ui.label(egui::RichText::new(format!("@ {short_commit} · {} · ≈{:.1} GB disk, ~{} min first time",
                                                 r.licence.name,
                                                 r.approx.disk_mb as f32 / 1000.0, r.approx.minutes))
                         .size(theme::text::SMALL).color(theme::text_faint()));
        });
        ui.add_space(theme::space::XS);

        // A job in flight for this recipe owns the card.
        match running {
            Some((id, p)) if *id == r.id => { progress_view(ui, p); return; }
            Some(_) => {
                ui.label(egui::RichText::new("Another model is installing…")
                             .size(theme::text::SMALL).color(theme::text_faint()));
                return;
            }
            None => {}
        }

        if let Some((id, ticked)) = s.consent.as_mut() {
            if *id == r.id {
                match consent_view(ui, r, ticked) {
                    ConsentAction::None    => {}
                    ConsentAction::Back    => s.consent = None,
                    ConsentAction::Install => {
                        s.consent = None;
                        s.results.retain(|(id, _)| *id != r.id);
                        // Consent is recorded as the moment the box-ticked Install was clicked.
                        let consented = (!r.licence.commercial_ok).then(install::now_unix);
                        start_req = Some((r, consented));
                    }
                }
                return;
            }
        }

        if let Some((_, res)) = s.results.iter().find(|(id, _)| *id == r.id) {
            match res {
                Ok(_)  => {}
                Err(InstallError::Cancelled) => {
                    ui.label(egui::RichText::new("Install cancelled.").size(theme::text::SMALL)
                                 .color(theme::text_muted()));
                }
                Err(e) => {
                    ui.label(egui::RichText::new(format!("{}  {e}", icon::WARNING_CIRCLE))
                                 .size(theme::text::SMALL).color(theme::error()));
                }
            }
        }

        if s.confirm_remove == Some(r.id) {
            ui.horizontal_wrapped(|ui| {
                ui.label(egui::RichText::new(format!("Delete installed {}?", r.display_name))
                             .size(theme::text::SMALL).color(theme::warn()));
                if ui.add(egui::Button::new(egui::RichText::new("Confirm delete").color(theme::error()))
                          .min_size(egui::vec2(0.0, theme::CONTROL_H)))
                    .clicked()
                {
                    s.confirm_remove = None;
                    s.note = Some(match install::remove(r.id) {
                        Ok(()) => {
                            super::infer_view::invalidate_model_list();
                            (true, format!("Removed {}.", r.display_name))
                        }
                        Err(e) => (false, format!("Could not remove: {e}")),
                    });
                    s.results.retain(|(id, _)| *id != r.id);
                }
                if ui.add(egui::Button::new("Cancel").min_size(egui::vec2(0.0, theme::CONTROL_H)))
                    .clicked()
                {
                    s.confirm_remove = None;
                }
            });
            return;
        }

        ui.horizontal(|ui| {
            if install::installed(r.id) {
                ui.label(egui::RichText::new(format!("{}  Installed", icon::CHECK_CIRCLE))
                             .size(theme::text::SMALL).color(theme::success()));
                if ui.add(egui::Button::new("Reinstall…").min_size(egui::vec2(0.0, theme::CONTROL_H)))
                    .clicked()
                {
                    s.consent = Some((r.id, false));
                }
                if ui.add(egui::Button::new("Remove").min_size(egui::vec2(0.0, theme::CONTROL_H)))
                    .on_hover_text("Delete this model from this computer")
                    .clicked()
                {
                    s.confirm_remove = Some(r.id);
                }
            } else {
                let failed = s.results.iter().any(|(id, res)| *id == r.id && res.is_err());
                let label = if failed { "Try again…" } else { "Install…" };
                if ui.primary_button(label).clicked() {
                    s.consent = Some((r.id, false));
                }
            }
        });
    });
    start_req
}

#[derive(PartialEq, Eq)]
enum ConsentAction { None, Back, Install }

/// The licence terms and the required undertaking.  `Install` only once they are accepted.
fn consent_view(ui: &mut egui::Ui, r: &'static InstallRecipe, ticked: &mut bool) -> ConsentAction {
    let mut action = ConsentAction::None;
    ui.label(egui::RichText::new(r.attribution).size(theme::text::SMALL).color(theme::text_muted()));
    ui.horizontal_wrapped(|ui| {
        ui.label(egui::RichText::new("Licence:").size(theme::text::SMALL).color(theme::text_faint()));
        ui.hyperlink_to(egui::RichText::new(r.licence.name).size(theme::text::SMALL), r.licence.url);
    });
    let restricted = !r.licence.commercial_ok;
    if restricted {
        ui.label(egui::RichText::new(
            "Non-commercial use only. You may not use this model, or results produced with it, \
             in any commercial activity.")
            .size(theme::text::SMALL).strong().color(theme::warn()));
        ui.checkbox(ticked, egui::RichText::new("I will use this model only for non-commercial purposes")
                                .size(theme::text::SMALL));
    }
    ui.horizontal(|ui| {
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

/// Kick off an install of `r` for this user.  At most one runs at a time.
fn start(r: &'static InstallRecipe, consented_at: Option<u64>, ctx: &egui::Context) -> Result<(), InstallError> {
    let Ok(mut job) = JOB.lock() else { return Ok(()) };
    if job.is_none() {
        *job = Some(install::spawn(r, install::Env::for_user(r, consented_at)?, ctx.clone()));
    }
    Ok(())
}

/// The stepped progress list, the bar, the current detail, and Cancel.
fn progress_view(ui: &mut egui::Ui, p: &InstallProgress) {
    let current = p.step();
    for step in Step::ALL {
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

fn footer(ui: &mut egui::Ui, s: &mut LibraryState, job_busy: bool) {
    let busy = job_busy || s.bg_action.is_some();

    if let Some((dir, name)) = s.confirm_overwrite.clone() {
        ui.horizontal_wrapped(|ui| {
            ui.label(egui::RichText::new(format!("Overwrite already-installed \"{name}\"?"))
                         .size(theme::text::SMALL).color(theme::warn()));
            if ui.add(egui::Button::new(egui::RichText::new("Overwrite").color(theme::warn()))
                      .min_size(egui::vec2(0.0, theme::CONTROL_H)))
                .clicked()
            {
                s.confirm_overwrite = None;
                s.bg_action = Some(("Importing model…".into(), spawn_import(dir, true, ui.ctx())));
            }
            if ui.add(egui::Button::new("Cancel").min_size(egui::vec2(0.0, theme::CONTROL_H)))
                .clicked()
            {
                s.confirm_overwrite = None;
            }
        });
    }

    ui.horizontal_wrapped(|ui| {
        if ui.add_enabled(
                !busy,
                egui::Button::new(format!("{}  Import converted folder…", icon::FOLDER_OPEN))
                    .min_size(egui::vec2(0.0, theme::CONTROL_H)),
            )
            .on_hover_text("Install a model folder (with a manifest.json) converted elsewhere")
            .on_disabled_hover_text("Wait for the current model operation to finish")
            .clicked()
        {
            if let Some(dir) = rfd::FileDialog::new().set_title("Choose a converted model folder").pick_folder() {
                if let Some(existing) = install::import_target_exists(&dir) {
                    s.confirm_overwrite = Some((dir, existing));
                } else {
                    s.bg_action = Some(("Importing model…".into(), spawn_import(dir, false, ui.ctx())));
                }
            }
        }
        if ui.add(egui::Button::new(format!("{}  Save converter…", icon::TERMINAL_WINDOW))
                  .min_size(egui::vec2(0.0, theme::CONTROL_H)))
            .on_hover_text("Save the conversion script to run it yourself; the command is copied to the clipboard")
            .clicked()
        {
            if let Some(dir) = rfd::FileDialog::new().set_title("Save the converter into…").pick_folder() {
                s.note = Some(save_converter(ui.ctx(), &dir));
            }
        }
        let bytes = s.tools_bytes.unwrap_or(0);
        if bytes > 0
            && ui.add_enabled(
                    !busy,
                    egui::Button::new(format!("{}  Free conversion tools ({:.1} GB)",
                                              icon::TRASH, bytes as f64 / 1e9))
                        .min_size(egui::vec2(0.0, theme::CONTROL_H)),
                )
                .on_hover_text("Delete the downloaded Python, PyTorch and sources. Installed models stay")
                .clicked()
        {
            s.bg_action = Some(("Removing conversion tools…".into(), spawn_free_tools(ui.ctx())));
        }
    });
    if let Some((label, _)) = &s.bg_action {
        ui.label(egui::RichText::new(label).size(theme::text::SMALL).color(theme::text_muted()));
    } else if let Some((ok, text)) = &s.note {
        ui.label(egui::RichText::new(text).size(theme::text::SMALL)
                     .color(if *ok { theme::text_muted() } else { theme::error() }));
    }
}

/// Write each recipe's converter + lock into `dir` and copy the commands to the clipboard.
fn save_converter(ctx: &egui::Context, dir: &std::path::Path) -> (bool, String) {
    let models = crate::paths::user_models_dir().unwrap_or_else(|| PathBuf::from("<models dir>"));
    let mut commands = Vec::new();
    for r in catalog::builtin() {
        let script = dir.join(format!("export_{}.py", r.id));
        let lock   = dir.join(format!("export_{}.py.lock", r.id));
        if let Err(e) = std::fs::write(&script, r.converter.script)
            .and_then(|()| std::fs::write(&lock, r.converter.lock))
        {
            return (false, format!("Could not save the converter: {e}"));
        }
        commands.push(install::manual_command(r, &script, &models));
    }
    let text = commands.join("\n\n");
    ctx.output_mut(|o| o.copied_text = text);
    (true, format!("Saved to {} — commands copied (manual runs skip SHA-256 verification; each model's licence still applies).", dir.display()))
}
