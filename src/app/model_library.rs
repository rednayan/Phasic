//! The "Get models" window — the user-facing side of `model_install`.
//!
//! One window for the whole app, drawn once per frame from `App::show_windows`; any
//! inference pane can open it.  A restricted-licence model cannot be installed without the
//! user ticking an explicit non-commercial undertaking, and the window says plainly that
//! the model comes from its authors and is converted on this computer — Phasic does not
//! distribute it.  See `docs/roadmap/model-installer-plan.md`.

use std::path::PathBuf;
use std::sync::Mutex;

use eframe::egui;
use egui_phosphor::regular as icon;

use crate::infer::catalog::{self, InstallRecipe};
use crate::ui::theme;
use super::model_install::{self as install, InstallError, Step, JOB};

#[derive(Default)]
struct LibraryState {
    open:    bool,
    /// The recipe whose consent panel is showing, and whether its box is ticked.
    consent: Option<(&'static str, bool)>,
    /// The last finished install, per recipe id: the manifest, or what went wrong.
    results: Vec<(&'static str, Result<PathBuf, InstallError>)>,
    /// Disk used by the conversion tools, measured when the window opens.
    tools_bytes: Option<u64>,
    /// A one-line outcome of a footer action (import, save, free).
    note:    Option<(bool, String)>,
}

static STATE: Mutex<LibraryState> = Mutex::new(LibraryState {
    open: false, consent: None, results: Vec::new(), tools_bytes: None, note: None,
});

/// Open the window (from an inference pane's "Get models…" button).
pub(crate) fn open() {
    if let Ok(mut s) = STATE.lock() {
        s.open = true;
        s.tools_bytes = Some(install::tools_size());
    }
}

/// Draw the window if open, and collect a finished install.  Called once per frame.
pub(crate) fn show(ctx: &egui::Context) {
    poll_job();
    let Ok(mut s) = STATE.lock() else { return };
    if !s.open { return; }

    let mut open = true;
    egui::Window::new(format!("{}  Get models", icon::DOWNLOAD_SIMPLE))
        .collapsible(false)
        .resizable(false)
        .default_width(480.0)
        .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
        .open(&mut open)
        .show(ctx, |ui| {
            ui.spacing_mut().item_spacing.y = theme::space::SM;
            ui.label(egui::RichText::new(
                "Models are downloaded from their authors and converted on this computer. \
                 Phasic does not distribute them; each keeps its own licence.")
                .size(theme::text::SMALL).color(theme::text_muted()));
            ui.add_space(theme::space::SM);

            for recipe in catalog::builtin() {
                recipe_card(ui, &mut s, recipe);
            }

            ui.add_space(theme::space::SM);
            ui.separator();
            footer(ui, &mut s);
        });
    if !open { s.open = false; s.consent = None; s.note = None; }
}

/// Move a finished job's result into the window state, and remember a new install.
fn poll_job() {
    let Ok(mut job) = JOB.lock() else { return };
    let Some(j) = job.as_ref() else { return };
    let Ok(result) = j.rx.try_recv() else { return };
    let id = j.recipe.id;
    *job = None;
    if let Ok(path) = &result { super::infer_view::push_recent(path); }
    if let Ok(mut s) = STATE.lock() {
        s.results.retain(|(r, _)| *r != id);
        s.results.push((id, result));
        s.tools_bytes = Some(install::tools_size());
    }
}

fn recipe_card(ui: &mut egui::Ui, s: &mut LibraryState, r: &'static InstallRecipe) {
    egui::Frame::group(ui.style())
        .inner_margin(egui::Margin::symmetric(theme::space::PAD_X, theme::space::PAD_Y))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new(r.display_name).size(theme::text::BODY).strong()
                             .color(theme::text_primary()));
                if !r.licence.commercial_ok {
                    ui.label(egui::RichText::new(format!("{}  NON-COMMERCIAL", icon::WARNING))
                                 .size(theme::text::MICRO).strong().color(theme::warn()))
                      .on_hover_text(format!("{} — commercial use is not permitted", r.licence.name));
                }
            });
            ui.label(egui::RichText::new(r.task).size(theme::text::SMALL).color(theme::text_muted()));
            ui.horizontal_wrapped(|ui| {
                ui.label(egui::RichText::new("From").size(theme::text::SMALL).color(theme::text_faint()));
                ui.hyperlink_to(egui::RichText::new(r.upstream.repo).size(theme::text::SMALL),
                                r.upstream.page_url());
                ui.label(egui::RichText::new(format!("@ {} · {} · ≈{:.1} GB disk, ~{} min first time",
                                                     &r.upstream.commit[..7], r.licence.name,
                                                     r.approx.disk_mb as f32 / 1000.0, r.approx.minutes))
                             .size(theme::text::SMALL).color(theme::text_faint()));
            });
            ui.add_space(theme::space::XS);

            // A job in flight for this recipe owns the card.
            let running = JOB.lock().ok().and_then(|j| j.as_ref().map(|j| (j.recipe.id, j.progress.clone())));
            match running {
                Some((id, p)) if id == r.id => { progress_view(ui, &p); return; }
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
                            if let Err(e) = start(r, consented, ui.ctx()) { s.results.push((r.id, Err(e))); }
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

            ui.horizontal(|ui| {
                if install::installed(r.id) {
                    ui.label(egui::RichText::new(format!("{}  Installed", icon::CHECK_CIRCLE))
                                 .size(theme::text::SMALL).color(theme::success()));
                    if ui.small_button("Reinstall…").clicked() { s.consent = Some((r.id, false)); }
                    if ui.small_button("Remove").on_hover_text("Delete this model from this computer").clicked() {
                        s.note = Some(match install::remove(r.id) {
                            Ok(())  => (true, format!("Removed {}.", r.display_name)),
                            Err(e)  => (false, format!("Could not remove: {e}")),
                        });
                        s.results.retain(|(id, _)| *id != r.id);
                    }
                } else {
                    let failed = s.results.iter().any(|(id, res)| *id == r.id && res.is_err());
                    let label = if failed { "Try again…" } else { "Install…" };
                    if ui.button(egui::RichText::new(label).strong()).clicked() {
                        s.consent = Some((r.id, false));
                    }
                }
            });
        });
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
        if ui.add_enabled(ok, egui::Button::new(egui::RichText::new(format!("{}  Install", icon::DOWNLOAD_SIMPLE)).strong()))
            .on_disabled_hover_text("Tick the box to accept the licence")
            .clicked()
        {
            action = ConsentAction::Install;
        }
        if ui.button("Back").clicked() { action = ConsentAction::Back; }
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
fn progress_view(ui: &mut egui::Ui, p: &install::InstallProgress) {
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
    if ui.button("Cancel").clicked() { p.cancel(); }
}

fn footer(ui: &mut egui::Ui, s: &mut LibraryState) {
    ui.horizontal_wrapped(|ui| {
        if ui.button(format!("{}  Import converted folder…", icon::FOLDER_OPEN))
            .on_hover_text("Install a model folder (with a manifest.json) converted elsewhere")
            .clicked()
        {
            if let Some(dir) = rfd::FileDialog::new().set_title("Choose a converted model folder").pick_folder() {
                s.note = Some(match install::import_folder(&dir) {
                    Ok(m)  => { super::infer_view::push_recent(&m); (true, format!("Imported {}.", dir.display())) }
                    Err(e) => (false, e),
                });
            }
        }
        if ui.button(format!("{}  Save converter…", icon::TERMINAL_WINDOW))
            .on_hover_text("Save the conversion script to run it yourself; the command is copied to the clipboard")
            .clicked()
        {
            if let Some(dir) = rfd::FileDialog::new().set_title("Save the converter into…").pick_folder() {
                s.note = Some(save_converter(ui.ctx(), &dir));
            }
        }
        let bytes = s.tools_bytes.unwrap_or(0);
        let busy = JOB.lock().map(|j| j.is_some()).unwrap_or(true);
        if bytes > 0
            && ui.add_enabled(!busy, egui::Button::new(format!("{}  Free conversion tools ({:.1} GB)",
                                                                icon::TRASH, bytes as f64 / 1e9)))
                 .on_hover_text("Delete the downloaded Python, PyTorch and sources. Installed models stay")
                 .clicked()
        {
            s.note = Some(match install::free_tools() {
                Ok(())  => (true, "Conversion tools removed.".into()),
                Err(e)  => (false, format!("Could not remove the tools: {e}")),
            });
            s.tools_bytes = Some(install::tools_size());
        }
    });
    if let Some((ok, text)) = &s.note {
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
    (true, format!("Saved to {} — the commands are on the clipboard.", dir.display()))
}
