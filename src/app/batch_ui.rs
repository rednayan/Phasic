//! Recipe actions and the batch-run dialog — the shell around [`crate::recipe`] and
//! [`crate::app::batch`].
//!
//! A recipe is a set of processing *intents* lifted out of one document's edits; the batch
//! runner replays it over every recording in a BIDS dataset. Neither of those needs the UI,
//! and neither lives here. What lives here is the wiring: pulling a recipe out of a file or
//! a `.json`, pushing it onto another file, opening the run dialog, spawning the worker, and
//! draining its progress.
//!
//! [`App::handle_recipe_meta`] runs *after* the tree has rendered, because a recipe pane's
//! action needs full `App` access that the pane closure cannot be given while the tree holds
//! it borrowed.
//!
//! The `App` methods live in an `impl` block here rather than in `app.rs`; `App`'s fields
//! are private to the parent module, which a child module can still see.

use super::{App, Batch, BatchJob, BatchMsg, DocId, OutputLayout, Pane, batch, panes};
use egui_tiles::Tile;
use eframe::egui;

impl App {
    /// Run a recipe pane's meta action after the tree has rendered (it needs full
    /// `App` access the pane closure can't have): replace the recipe from a file's
    /// edits, apply it to a file, or save / load it to `.json`.
    pub(super) fn handle_recipe_meta(&mut self, doc_id: DocId, meta: panes::RecipeMeta) {
        use panes::RecipeMeta;
        match meta {
            RecipeMeta::Extract => {
                if let Some(doc) = self.documents.iter().find(|d| d.id == doc_id) {
                    let name = self.recipe.name.clone();
                    self.recipe = crate::recipe::Recipe::from_edits(&doc.edits);
                    self.recipe.name = name;      // an extract keeps the current name
                    let active = self.recipe.active_stage_count();
                    let msg = if active == 0 {
                        "Extracted recipe (no active stages on current file)".to_string()
                    } else if active == 1 {
                        "Extracted recipe (1 active stage)".to_string()
                    } else {
                        format!("Extracted recipe ({active} active stages)")
                    };
                    self.notice = Some((msg, std::time::Instant::now()));
                    self.invalidate_recipe_panes();
                }
            }
            RecipeMeta::Apply => {
                // Clone the recipe so the commit closure doesn't borrow `self`.
                let recipe = self.recipe.clone();
                if let Some(doc) = self.documents.iter_mut().find(|d| d.id == doc_id) {
                    doc.commit(|e| recipe.apply_to(e));
                }
                // Bad channels can't be resolved without the file's data — defer to
                // the background detector (applied in `poll_background`).
                self.pending_badchan_apply = recipe.wants_auto_badchan().then_some(doc_id);
                let active = recipe.active_stage_count();
                let msg = if recipe.wants_auto_badchan() {
                    format!("Applied “{}” (detecting bad channels…)", recipe.name)
                } else if active == 0 {
                    format!("Applied “{}” (cleared processing stages)", recipe.name)
                } else if active == 1 {
                    format!("Applied “{}” (1 active stage)", recipe.name)
                } else {
                    format!("Applied “{}” ({active} active stages)", recipe.name)
                };
                self.notice = Some((msg, std::time::Instant::now()));
            }
            RecipeMeta::Save => {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("Recipe", &["json"])
                    .set_file_name("recipe.json")
                    .save_file()
                {
                    match serde_json::to_string_pretty(&self.recipe) {
                        Ok(json) => if let Err(e) = std::fs::write(&path, json) {
                            self.save_error = Some(format!("Could not write recipe: {e}"));
                        },
                        Err(e) => self.save_error = Some(format!("Could not serialize recipe: {e}")),
                    }
                }
            }
            RecipeMeta::Load => self.load_recipe_from_file(),
        }
    }

    /// Pick a recipe `.json` and load it as the working recipe (shared by the recipe
    /// pane's Load button and the batch dialog).  Errors surface in `save_error`.
    fn load_recipe_from_file(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("Recipe", &["json"])
            .pick_file()
        {
            match std::fs::read_to_string(&path)
                .map_err(|e| e.to_string())
                .and_then(|s| serde_json::from_str::<crate::recipe::Recipe>(&s).map_err(|e| e.to_string()))
            {
                Ok(r)  => { self.recipe = r; self.invalidate_recipe_panes(); }
                Err(e) => self.save_error = Some(format!("Could not load recipe: {e}")),
            }
        }
    }

    /// Open the batch-run dialog for dataset `di` (config phase; Run spawns the job).
    pub(super) fn open_batch_dialog(&mut self, di: usize) {
        let Some(ds) = self.datasets.get(di) else { return };
        let (name, root) = (ds.name.clone(), ds.root.clone());
        let pipeline_buf = batch::sanitize(&self.recipe.name);
        self.batch = Some(Batch {
            dataset_idx: di, dataset_name: name, root, pipeline_buf,
            derivatives: true, flat_dir: None, job: None,
        });
    }

    /// Spawn the batch worker for the configured dialog, snapshotting the recipe +
    /// recordings into the thread (both `Clone`/`Send`).
    fn start_batch(&mut self) {
        let (idx, derivatives, flat_dir, pipeline_raw) = match &self.batch {
            Some(b) if b.job.is_none() => (b.dataset_idx, b.derivatives, b.flat_dir.clone(), b.pipeline_buf.clone()),
            _ => return,
        };
        let layout = if derivatives {
            OutputLayout::Derivatives
        } else {
            match flat_dir { Some(d) => OutputLayout::Flat(d), None => return }
        };
        let Some(ds) = self.datasets.get(idx) else { self.batch = None; return };
        let (recordings, root) = (ds.recordings.clone(), ds.root.clone());
        let pipeline = batch::sanitize(&pipeline_raw);
        let recipe = self.recipe.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || batch::run(recipe, recordings, root, layout, pipeline, tx));
        if let Some(b) = self.batch.as_mut() {
            b.job = Some(BatchJob { rx, total: 0, statuses: Vec::new(), done: false });
        }
    }

    /// Drain the batch worker's progress channel into the dialog's job state; toast
    /// a one-line summary once when it finishes.
    pub(super) fn poll_batch(&mut self, ctx: &egui::Context) {
        let mut just_done = false;
        if let Some(job) = self.batch.as_mut().and_then(|b| b.job.as_mut()) {
            if job.done { return; }
            loop {
                match job.rx.try_recv() {
                    Ok(BatchMsg::Started { total }) => job.total = total,
                    Ok(BatchMsg::File { status }) => job.statuses.push(status),
                    Ok(BatchMsg::Done) => { job.done = true; just_done = true; break; }
                    Err(std::sync::mpsc::TryRecvError::Empty) => break,
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => { job.done = true; just_done = true; break; }
                }
            }
            if !job.done { ctx.request_repaint(); }
        }
        if just_done {
            let summary = self.batch.as_ref().and_then(|b| b.job.as_ref()).map(|job| {
                let ok = job.statuses.iter().filter(|s| s.result.is_ok()).count();
                (ok, job.statuses.len() - ok)
            });
            if let Some((ok, bad)) = summary {
                self.set_notice(format!("Batch: {ok} ok, {bad} failed"));
            }
            ctx.request_repaint();
        }
    }

    /// Force every recipe pane to reseed its edit buffers (after the recipe is
    /// replaced wholesale by an extract or a load).
    fn invalidate_recipe_panes(&mut self) {
        for (_, tile) in self.tree.tiles.iter_mut() {
            if let Tile::Pane(Pane::Recipe(v)) = tile {
                v.invalidate();
            }
        }
    }
    /// The "Run recipe on dataset" modal: a config phase (pick pipeline name +
    /// output layout, Run) then a running/done phase (progress + per-file status).
    pub(super) fn show_batch_window(&mut self, ctx: &egui::Context) {
        use crate::ui::theme::{self, UiExt};
        use egui_phosphor::regular as icon;
        let ok_color = egui::Color32::from_rgb(70, 170, 100);
        let recipe_name = self.recipe.name.clone();
        let active_stages = self.recipe.active_stage_count();
        let mut open = true;
        let (mut run, mut load, mut pick_folder, mut close) = (false, false, false, false);
        if let Some(batch) = self.batch.as_mut() {
            egui::Window::new("Run recipe on dataset")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
                .open(&mut open)
                .show(ctx, |ui| {
                    ui.set_min_width(400.0);
                    ui.spacing_mut().item_spacing.y = theme::space::SM;
                    ui.label(egui::RichText::new(&batch.dataset_name).strong());
                    ui.separator();
                    match &batch.job {
                        None => {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = theme::space::GAP;
                                ui.muted_label("Recipe");
                                ui.label(egui::RichText::new(&recipe_name).italics());
                                let st_col = if active_stages > 0 { theme::accent_active() } else { theme::text_muted() };
                                let _ = theme::chip_kv(ui, "Active", theme::text_muted(), &format!("{active_stages}/6"), st_col);
                                if ui.button("Load…").on_hover_text("Load a recipe .json to run").clicked() {
                                    load = true;
                                }
                            });
                            ui.horizontal(|ui| {
                                ui.muted_label("Pipeline name");
                                ui.text_edit_singleline(&mut batch.pipeline_buf);
                            });
                            ui.add_space(theme::space::XS);
                            ui.horizontal(|ui| {
                                ui.muted_label("Output");
                                let cur = if batch.derivatives { 0 } else { 1 };
                                if let Some(i) = theme::segmented(ui, &["BIDS derivatives", "Flat folder"], cur) {
                                    batch.derivatives = i == 0;
                                }
                            });
                            if !batch.derivatives {
                                ui.horizontal(|ui| {
                                    if ui.button("Choose folder…").clicked() { pick_folder = true; }
                                    let f = batch.flat_dir.as_ref()
                                        .map(|p| p.display().to_string()).unwrap_or_else(|| "(none)".into());
                                    ui.label(egui::RichText::new(f).small().color(theme::text_muted()));
                                });
                            }
                            let pipeline = crate::app::batch::sanitize(&batch.pipeline_buf);
                            let preview = if batch.derivatives {
                                format!("{}/derivatives/{}/sub-*/…", batch.root.display(), pipeline)
                            } else {
                                batch.flat_dir.as_ref().map(|p| p.display().to_string())
                                    .unwrap_or_else(|| "(choose a folder)".into())
                            };
                            theme::card(ui, |ui| {
                                ui.label(egui::RichText::new(preview).small().color(theme::text_muted()));
                            });
                            ui.add_space(theme::space::SM);
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                ui.spacing_mut().item_spacing.x = theme::space::MD;
                                let ready = batch.derivatives || batch.flat_dir.is_some();
                                ui.add_enabled_ui(ready, |ui| {
                                    if ui.primary_button(format!("{}  Run batch", icon::PLAY)).clicked() {
                                        run = true;
                                    }
                                });
                                if ui.button("Cancel").clicked() { close = true; }
                            });
                        }
                        Some(job) => {
                            let done = job.statuses.len();
                            ui.add_space(theme::space::XS);
                            ui.label(format!("{done} / {} processed", job.total));
                            let frac = if job.total == 0 { 0.0 } else { done as f32 / job.total as f32 };
                            ui.add(egui::ProgressBar::new(frac).desired_width(380.0));
                            ui.add_space(theme::space::XS);
                            egui::ScrollArea::vertical().max_height(220.0).auto_shrink([false, false]).show(ui, |ui| {
                                for s in &job.statuses {
                                    ui.horizontal(|ui| {
                                        match &s.result {
                                            Ok(_)  => ui.colored_label(ok_color, icon::CHECK),
                                            Err(_) => ui.colored_label(theme::error(), icon::X),
                                        };
                                        ui.label(egui::RichText::new(&s.name).small());
                                    });
                                    if let Err(e) = &s.result {
                                        ui.label(egui::RichText::new(format!("    {e}")).small().color(theme::error()));
                                    }
                                }
                            });
                            ui.add_space(theme::space::SM);
                            if job.done {
                                let ok = job.statuses.iter().filter(|s| s.result.is_ok()).count();
                                let bad = job.statuses.len() - ok;
                                ui.label(egui::RichText::new(format!("Done — {ok} ok, {bad} failed.")).strong());
                                if ui.button("Close").clicked() { close = true; }
                            } else {
                                ui.label(egui::RichText::new("Processing…").color(theme::text_muted()));
                            }
                        }
                    }
                });
        }
        if !open { close = true; }
        if load { self.load_recipe_from_file(); }
        if pick_folder {
            if let Some(dir) = rfd::FileDialog::new().set_title("Batch output folder").pick_folder() {
                if let Some(b) = self.batch.as_mut() { b.flat_dir = Some(dir); }
            }
        }
        if run {
            self.start_batch();
        } else if close {
            self.batch = None;
        }
    }
}
