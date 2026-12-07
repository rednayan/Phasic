//! Recipe actions, single-undo async interactive apply, and the overhauled
//! "Run recipe on dataset" BIDS batch modal.

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use eframe::egui;
use egui_tiles::Tile;

use super::{App, Batch, BatchJob, BatchMsg, DocId, Document, LoadMsg, OutputLayout, Pane, batch, panes};
use crate::app::edits::{AsrSpec, ZapLineSpec};
use crate::recipe::{
    BadChannelSource, BatchFormat, DetectBadStep, IcaRecipeStep, Recipe, RecipeMontage, StepKind,
    TrimMode, ValidationContext, ValidationSeverity, glob_match, slugify_filename,
};

/// Maximum recipe undo history depth.
const RECIPE_UNDO_MAX: usize = 50;

/// How an interactive recipe apply handles detected bad channels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BadApplyAction {
    Interpolate,
    FlagOnly,
    Drop,
}

/// Deferred stages of an interactive recipe apply on a single document:
/// - When `bad_step` needs signal-based PREP detection, `deferred_asr` is held back until
///   detection finishes so ASR runs **once** on good scalp-EEG channels (never twice!) and
///   everything lands in the **same single undo step** via `doc.apply_live(...)`.
/// - When `deferred_ica` is `Some`, triggers background ICA and auto-flags matching
///   artifact classes once the decomposition lands.
pub(crate) struct PendingRecipeApply {
    pub doc_id:           DocId,
    pub bad_step:         Option<DetectBadStep>,
    pub bad_action:       BadApplyAction,
    pub deferred_zapline: Option<ZapLineSpec>,
    pub deferred_asr:     Option<AsrSpec>,
    pub deferred_ica:     Option<IcaRecipeStep>,
    pub mains_hz:         f64,
}

impl App {
    /// Push a snapshot of `prev` onto the recipe undo stack and mark the recipe dirty.
    pub(super) fn push_recipe_undo(&mut self, prev: Recipe) {
        if self.recipe_undo.last() != Some(&prev) {
            self.recipe_undo.push(prev);
            if self.recipe_undo.len() > RECIPE_UNDO_MAX {
                self.recipe_undo.remove(0);
            }
        }
        self.recipe_redo.clear();
        self.recipe_dirty = true;
    }

    /// Run a recipe pane's meta action after the tree has rendered.
    pub(super) fn handle_recipe_meta(
        &mut self,
        ctx:        &egui::Context,
        target_doc: Option<DocId>,
        meta:       panes::RecipeMeta,
    ) {
        use panes::RecipeMeta;
        match meta {
            RecipeMeta::Undo => {
                if let Some(prev) = self.recipe_undo.pop() {
                    let cur = std::mem::replace(&mut self.recipe, prev);
                    self.recipe_redo.push(cur);
                    self.recipe_dirty = true;
                    self.invalidate_recipe_panes();
                }
            }
            RecipeMeta::Redo => {
                if let Some(next) = self.recipe_redo.pop() {
                    let cur = std::mem::replace(&mut self.recipe, next);
                    self.recipe_undo.push(cur);
                    self.recipe_dirty = true;
                    self.invalidate_recipe_panes();
                }
            }
            RecipeMeta::Extract => {
                let Some(doc_id) = target_doc else { return };
                if let Some(doc) = self.documents.iter().find(|d| d.id == doc_id) {
                    let prev = self.recipe.clone();
                    let name = self.recipe.name.clone();
                    let names: Vec<String> = doc.source.as_ref()
                        .map(|s| s.channel_names().to_vec())
                        .unwrap_or_default();
                    let mut extracted = Recipe::from_edits_named(&doc.edits, &names);
                    extracted.name = name;
                    self.push_recipe_undo(prev);
                    self.recipe = extracted;
                    let active = self.recipe.active_step_count();
                    let msg = match active {
                        0 => "Extracted recipe (no active steps on target file)".to_string(),
                        1 => "Extracted recipe (1 active step)".to_string(),
                        n => format!("Extracted recipe ({n} active steps)"),
                    };
                    self.set_notice(msg);
                    self.invalidate_recipe_panes();
                }
            }
            RecipeMeta::Apply => {
                let Some(doc_id) = target_doc else { return };
                let warns = self.apply_recipe_to_doc(doc_id);
                let active = self.recipe.active_step_count();
                let mut msg = if self.recipe.wants_auto_badchan() {
                    format!("Applied “{}” (detecting bad channels…)", self.recipe.name)
                } else if self.recipe.first_auto_ica().is_some() {
                    format!("Applied “{}” (fitting Auto-ICA…)", self.recipe.name)
                } else if active == 0 {
                    format!("Applied “{}” (cleared processing steps)", self.recipe.name)
                } else if active == 1 {
                    format!("Applied “{}” (1 active step)", self.recipe.name)
                } else {
                    format!("Applied “{}” ({active} active steps)", self.recipe.name)
                };
                if !warns.is_empty() {
                    msg.push_str(&format!(" · ⚠ {}", warns[0]));
                }
                self.set_notice(msg);
                ctx.request_repaint();
            }
            RecipeMeta::BakeToTab => {
                let Some(doc_id) = target_doc else { return };
                self.bake_recipe_to_tab(ctx, doc_id);
            }
            RecipeMeta::ApplyAll => {
                let ids: Vec<DocId> = self.documents.iter()
                    .filter(|d| d.source.is_some() && !d.is_live())
                    .map(|d| d.id)
                    .collect();
                let count = ids.len();
                for id in ids {
                    let _ = self.apply_recipe_to_doc(id);
                }
                self.set_notice(format!("Applied “{}” to {count} open recording(s)", self.recipe.name));
                ctx.request_repaint();
            }
            RecipeMeta::RunBatch(di) => {
                self.open_batch_dialog(di);
            }
            RecipeMeta::ConvertLegacyMontage(step_idx) => {
                let Some(doc_id) = target_doc else { return };
                let names: Vec<String> = self.documents.iter().find(|d| d.id == doc_id)
                    .and_then(|d| d.source.as_ref().map(|s| s.channel_names().to_vec()))
                    .unwrap_or_default();
                let converted = self.recipe.steps.get(step_idx).and_then(|s| match &s.kind {
                    StepKind::Montage(RecipeMontage::LegacyIndices { spec }) => {
                        let c = RecipeMontage::from_spec(spec, &names);
                        (!c.is_legacy()).then_some(c)
                    }
                    _ => None,
                });
                if let Some(c) = converted {
                    let prev = self.recipe.clone();
                    self.push_recipe_undo(prev);
                    if let Some(step) = self.recipe.steps.get_mut(step_idx) {
                        step.kind = StepKind::Montage(c);
                    }
                    self.invalidate_recipe_panes();
                    self.set_notice("Converted legacy index montage to portable electrode names".to_string());
                }
            }
            RecipeMeta::Save => {
                let default_name = slugify_filename(&self.recipe.name);
                if let Some(mut path) = rfd::FileDialog::new()
                    .add_filter("Recipe", &["json"])
                    .set_file_name(&default_name)
                    .save_file()
                {
                    if path.extension().is_none() {
                        path.set_extension("json");
                    }
                    match serde_json::to_string_pretty(&self.recipe) {
                        Ok(json) => match std::fs::write(&path, json) {
                            Ok(()) => {
                                self.recipe_dirty = false;
                                self.recipe_path = Some(path.clone());
                                let fname = path.file_name().and_then(|n| n.to_str()).unwrap_or("recipe.json");
                                self.set_notice(format!("Saved recipe {fname}"));
                            }
                            Err(e) => self.save_error = Some(format!("Could not write recipe: {e}")),
                        },
                        Err(e) => self.save_error = Some(format!("Could not serialize recipe: {e}")),
                    }
                }
            }
            RecipeMeta::Load => self.load_recipe_from_file(),
        }
    }

    /// Execute `self.recipe` sequentially on `doc_id` in a background worker and open
    /// the resulting [`BakedSource`](crate::io::mem::BakedSource) as a new interactive tab.
    fn bake_recipe_to_tab(&mut self, ctx: &egui::Context, doc_id: DocId) {
        let Some(doc) = self.documents.iter().find(|d| d.id == doc_id) else { return };
        let Some(source) = doc.source.as_ref().filter(|_| !doc.is_live()).cloned() else {
            self.set_notice("Bake to tab requires a loaded finite recording".to_string());
            return;
        };
        let names = source.channel_names().to_vec();
        let init_meta = if doc.ch_meta.len() == names.len() {
            doc.ch_meta.clone()
        } else if doc.bids_ch_meta.len() == names.len() {
            doc.bids_ch_meta.clone()
        } else {
            source.channel_meta()
                .map(<[_]>::to_vec)
                .unwrap_or_else(|| names.iter().map(|n| crate::signal::ChannelMeta::eeg(n)).collect())
        };
        let init_visible: Vec<bool> = match doc.edits.visible_projection(names.len()) {
            Some(v) => {
                let vis_set: HashSet<usize> = v.into_iter().map(|(i, _)| i).collect();
                (0..names.len()).map(|i| vis_set.contains(&i)).collect()
            }
            None => vec![true; names.len()],
        };
        let init_anns = doc.edits.annotations_io();
        let bids_bad: Vec<usize> = doc.edits.interp.as_ref()
            .map(|s| s.bad.clone())
            .unwrap_or_default();
        let electrodes = doc.electrodes.clone();
        let file_line_hz = doc.info.as_ref().and_then(|i| i.power_line_hz);
        let app_mains_hz = self.mains_hz;
        let stem = doc.file_name.as_deref()
            .and_then(|f| std::path::Path::new(f).file_stem().and_then(|s| s.to_str()))
            .unwrap_or("recording")
            .to_string();
        let recipe = self.recipe.clone();
        let recipe_name = recipe.name.trim().to_string();
        let tab_title = format!("{stem} [{recipe_name}]");

        let id = self.next_doc_id;
        self.next_doc_id += 1;
        let (tx, rx) = std::sync::mpsc::channel();
        let status = Arc::new(std::sync::Mutex::new(String::from("Baking pipeline")));
        let mut new_doc = Document::loading(id, Some(tab_title), None, rx);
        new_doc.loading_status = Some(Arc::clone(&status));
        new_doc.electrodes = electrodes.clone();
        #[cfg(feature = "onnx")]
        {
            let mut applied = doc.baked_applied.clone().unwrap_or_default();
            let mut cur_sfreq = source.sfreq() as f64;
            for step in recipe.steps.iter().filter(|s| s.enabled) {
                match &step.kind {
                    StepKind::Resample(r) if r.target_hz.is_finite() && r.target_hz > 0.0
                        && (r.target_hz as f64 - cur_sfreq).abs() > 1e-3 =>
                    {
                        applied.resampled = true;
                        applied.resample_method = Some(crate::dsp::ResampleMethod::default());
                        cur_sfreq = r.target_hz as f64;
                    }
                    StepKind::Normalize(n) if n.mode.is_on() => {
                        applied.normalize = n.mode;
                        applied.normalize_scope = n.scope;
                        applied.normalize_clamp = n.clamp;
                    }
                    StepKind::Filters(f) => {
                        applied.merge_filter_specs(&f.filters);
                        if f.notch_auto_mains {
                            if let Some(hz) = file_line_hz.or(Some(self.mains_hz)) {
                                applied.add_notch(hz);
                            }
                        }
                    }
                    StepKind::ZapLine(z) if z.enabled => {
                        applied.add_notch(z.line_mode.resolve(file_line_hz, self.mains_hz));
                    }
                    StepKind::Asr(a) if a.enabled => {
                        applied.asr_applied = true;
                    }
                    StepKind::AutoIca(ica) if ica.enabled => {
                        applied.ica_applied = true;
                    }
                    StepKind::Montage(rm) => {
                        use crate::profile::ReferenceKind;
                        use crate::recipe::RecipeMontage;
                        let r = match rm {
                            RecipeMontage::Average => ReferenceKind::CommonAverage,
                            RecipeMontage::Reference { channels, fallback_car, .. } => {
                                if !channels.is_empty() { ReferenceKind::Monopolar }
                                else if *fallback_car   { ReferenceKind::CommonAverage }
                                else                    { ReferenceKind::Unknown }
                            }
                            RecipeMontage::BipolarPreset { .. } => ReferenceKind::Bipolar,
                            RecipeMontage::Bipolar { pairs } if !pairs.is_empty() => ReferenceKind::Bipolar,
                            RecipeMontage::Bipolar { .. } => ReferenceKind::Unknown,
                            RecipeMontage::Csd { .. } => ReferenceKind::Csd,
                            RecipeMontage::LegacyIndices { spec } =>
                                super::document::reference_from_montage(spec),
                        };
                        if r != ReferenceKind::Unknown {
                            applied.reference = r;
                        }
                    }
                    _ => {}
                }
            }
            if applied != crate::infer::SignalProvenance::default() {
                new_doc.baked_applied = Some(applied);
            }
        }
        self.documents.push(new_doc);
        self.add_pane(id);

        let ctx_bg = ctx.clone();
        std::thread::spawn(move || {
            let on_step = |k: usize, total: usize, label: &str| {
                if let Ok(mut s) = status.lock() {
                    *s = format!("Baking {k}/{total} · {label}");
                }
                ctx_bg.request_repaint();
            };
            let res = batch::execute_pipeline(
                &source,
                &recipe,
                init_meta,
                init_visible,
                init_anns,
                bids_bad,
                electrodes.as_deref(),
                file_line_hz,
                app_mains_hz,
                None,
                Some(&on_step),
            ).map(|out| {
                let anns = out.anns.clone();
                let baked = crate::io::mem::BakedSource::new(out.data, out.anns, out.meta);
                LoadMsg::LoadedWithMarkers(Box::new(baked), anns)
            });
            let _ = tx.send(res);
            ctx_bg.request_repaint();
        });
        self.set_notice(format!("Baking “{recipe_name}” into new tab…"));
    }

    /// Apply `self.recipe` to `doc_id` as a single undoable step, deferring ASR until
    /// async bad-channel detection finishes when both are enabled (preventing double ASR).
    fn apply_recipe_to_doc(&mut self, doc_id: DocId) -> Vec<String> {
        let recipe = self.recipe.clone();
        let app_mains = self.mains_hz;
        let Some(doc) = self.documents.iter_mut().find(|d| d.id == doc_id) else {
            return Vec::new();
        };
        let names: Vec<String> = doc.source.as_ref()
            .map(|s| s.channel_names().to_vec())
            .unwrap_or_default();
        let file_line_hz = doc.info.as_ref().and_then(|i| i.power_line_hz);
        let first_bad = recipe.first_detect_bad().copied();
        let need_async_bad = recipe.wants_auto_badchan();
        let first_zap = recipe.steps.iter().find_map(|s| match s.kind {
            StepKind::ZapLine(z) if s.enabled => {
                let sp = z.to_spec(true, file_line_hz, app_mains);
                (!sp.is_empty()).then_some(sp)
            }
            _ => None,
        });
        let first_asr = recipe.steps.iter().find_map(|s| match s.kind {
            StepKind::Asr(a) if s.enabled => Some(AsrSpec { enabled: true, ..a }),
            _ => None,
        });
        let bad_action = if recipe.steps.iter().any(|s| s.enabled && matches!(s.kind, StepKind::InterpolateBadChannels)) {
            BadApplyAction::Interpolate
        } else if recipe.steps.iter().any(|s| s.enabled && matches!(s.kind, StepKind::DropBadChannels)) {
            BadApplyAction::Drop
        } else {
            BadApplyAction::FlagOnly
        };
        let deferred_zapline = if need_async_bad { first_zap } else { None };
        let deferred_asr = if need_async_bad { first_asr } else { None };

        doc.snapshot();
        let mut warns = Vec::new();
        let dur_s = doc.source.as_ref().map_or(0.0, |s| s.duration_s());
        doc.apply_live(|e| {
            warns = recipe.apply_to_named(e, &names, file_line_hz, app_mains);
            // Apply portable ChannelSetup retype / rename / drop to open document edits.
            for step in recipe.steps.iter().filter(|s| s.enabled) {
                if let StepKind::ChannelSetup(cs) = &step.kind {
                    if cs.is_active() && !names.is_empty() {
                        for (i, nm) in names.iter().enumerate() {
                            for rule in &cs.retype {
                                if glob_match(&rule.pattern, nm) {
                                    e.set_channel_kind(i, rule.kind, String::new());
                                }
                            }
                        }
                        if !cs.drop.is_empty() || !cs.rename.is_empty() {
                            e.ensure_channels(&names);
                            if let Some(chs) = &mut e.channels {
                                for ce in chs.iter_mut() {
                                    if let Some(orig) = names.get(ce.src) {
                                        if cs.drop.iter().any(|p| glob_match(p, orig)) {
                                            ce.visible = false;
                                        }
                                        for rr in &cs.rename {
                                            if orig.trim().eq_ignore_ascii_case(rr.from.trim()) {
                                                ce.name = rr.to.trim().to_string();
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            // Drop reference channels after re-referencing if requested.
            let wants_drop_refs = recipe.steps.iter().any(|s| {
                s.enabled && matches!(s.kind, StepKind::Montage(RecipeMontage::Reference { drop_refs: true, .. }))
            });
            if wants_drop_refs {
                let drop_ref_idxs: Vec<usize> = match &e.montage {
                    Some(crate::montage::MontageSpec::Reference { refs }) => refs.clone(),
                    _ => Vec::new(),
                };
                if !names.is_empty() && !drop_ref_idxs.is_empty() {
                    e.ensure_channels(&names);
                    if let Some(chs) = &mut e.channels {
                        for ce in chs.iter_mut() {
                            if drop_ref_idxs.contains(&ce.src) {
                                ce.visible = false;
                            }
                        }
                    }
                }
            }
            // Apply portable Trim as a named `"Recipe trim"` CropRegion on the document.
            e.crops.retain(|c| c.name != "Recipe trim");
            if let Some(trim) = recipe.steps.iter().find_map(|s| match &s.kind {
                StepKind::Trim(t) if s.enabled => Some(t),
                _ => None,
            }) {
                match trim {
                    TrimMode::Off => {}
                    TrimMode::Edge { start_s, end_s } if (*start_s > 0.0 || *end_s > 0.0) && dur_s > 0.0 => {
                        let s0 = (*start_s).max(0.0);
                        let s1 = (dur_s - (*end_s).max(0.0)).max(0.0);
                        if s1 > s0 + 1e-3 {
                            e.add_crop(s0, s1, dur_s, "Recipe trim".to_string());
                        }
                    }
                    TrimMode::EventWindow { start_marker, end_marker, pad_before_s, pad_after_s } if dur_s > 0.0 => {
                        let t0 = if start_marker.trim().is_empty() {
                            e.annotations.first().map(|a| a.onset_s)
                        } else {
                            e.annotations.iter().find(|a| glob_match(start_marker, &a.text)).map(|a| a.onset_s)
                        };
                        let t1 = if end_marker.trim().is_empty() {
                            e.annotations.last().map(|a| a.onset_s + a.duration_s.max(0.0))
                        } else {
                            e.annotations.iter().rev().find(|a| glob_match(end_marker, &a.text))
                                .map(|a| a.onset_s + a.duration_s.max(0.0))
                        };
                        if let (Some(a), Some(b)) = (t0, t1) {
                            let s0 = (a - *pad_before_s).clamp(0.0, dur_s);
                            let s1 = (b + *pad_after_s).clamp(0.0, dur_s);
                            if s1 > s0 + 1e-3 {
                                e.add_crop(s0, s1, dur_s, "Recipe trim".to_string());
                            }
                        } else {
                            warns.push("Event-window marker(s) not found on target file".into());
                        }
                    }
                    _ => {}
                }
            }
            if deferred_zapline.is_some() {
                // Hold back ZapLine until bad channels settle so ZapLine runs once on good EEG.
                e.zapline = None;
            }
            if deferred_asr.is_some() {
                // Hold back ASR until bad channels settle so ASR runs once on good EEG.
                e.asr = None;
            }
            if let Some(bc) = first_bad {
                if bc.source == BadChannelSource::BidsOnly {
                    match bad_action {
                        BadApplyAction::FlagOnly => { e.interp = None; }
                        BadApplyAction::Drop => {
                            let bad = e.interp.take().map(|s| s.bad).unwrap_or_default();
                            if !bad.is_empty() && !names.is_empty() {
                                e.ensure_channels(&names);
                                if let Some(chs) = &mut e.channels {
                                    for ce in chs.iter_mut() {
                                        if bad.contains(&ce.src) { ce.visible = false; }
                                    }
                                }
                            }
                        }
                        BadApplyAction::Interpolate => {}
                    }
                }
            }
        });

        if let Some(ica) = recipe.first_auto_ica() {
            if ica.thresholds != crate::ica::classify::IcThresholds::default() {
                warns.push("Custom Auto-ICA thresholds run on 'Bake to tab' and BIDS batch export".into());
            }
        }
        self.pending_recipe_applies.retain(|p| p.doc_id != doc_id);
        let deferred_ica = recipe.first_auto_ica().filter(|i| i.reject.any()).copied();
        if need_async_bad || deferred_ica.is_some() {
            self.pending_recipe_applies.push(PendingRecipeApply {
                doc_id,
                bad_step: first_bad.filter(|_| need_async_bad),
                bad_action,
                deferred_zapline,
                deferred_asr,
                deferred_ica,
                mains_hz: file_line_hz.unwrap_or(app_mains),
            });
        }
        warns
    }

    /// Pick a recipe `.json` and load it as the working recipe (with v1→v2 migration).
    fn load_recipe_from_file(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("Recipe", &["json"])
            .pick_file()
        {
            match std::fs::read_to_string(&path)
                .map_err(|e| e.to_string())
                .and_then(|s| Recipe::from_json_str(&s))
            {
                Ok((r, migrated)) => {
                    let prev = self.recipe.clone();
                    self.push_recipe_undo(prev);
                    let name = r.name.clone();
                    self.recipe = r;
                    self.recipe_dirty = false;
                    self.recipe_path = Some(path);
                    self.invalidate_recipe_panes();
                    if migrated {
                        self.set_notice(format!("Loaded “{name}” (migrated to v{} format)", crate::recipe::RECIPE_VERSION));
                    } else {
                        self.set_notice(format!("Loaded recipe “{name}”"));
                    }
                }
                Err(e) => self.save_error = Some(format!("Could not load recipe: {e}")),
            }
        }
    }

    /// Open the batch-run dialog for dataset `di` (config phase; Run spawns the job).
    pub(super) fn open_batch_dialog(&mut self, di: usize) {
        let Some(ds) = self.datasets.get(di) else { return };
        let (name, root) = (ds.name.clone(), ds.root.clone());
        let pipeline_buf = batch::sanitize(&self.recipe.name);
        let summary = batch::scan_dataset_summary(&ds.recordings);
        let selected: HashSet<usize> = ds.recordings.iter().enumerate()
            .filter(|(_, r)| r.is_supported())
            .map(|(i, _)| i)
            .collect();
        self.batch = Some(Batch {
            dataset_idx: di,
            dataset_name: name,
            root,
            pipeline_buf,
            derivatives: true,
            flat_dir: None,
            format: self.recipe.output.format,
            overwrite: false,
            write_sidecars: self.recipe.output.write_bids_sidecars,
            max_workers: None,
            summary,
            selected,
            filter_task: None,
            filter_session: None,
            show_rec_list: false,
            job: None,
        });
    }

    /// Spawn the batch worker for the configured dialog (or a `retry_subset` of failed recordings).
    fn start_batch(&mut self, retry_subset: Option<Vec<crate::io::bids::Recording>>) {
        let (idx, derivatives, flat_dir, pipeline_raw, format, overwrite, write_sidecars, max_workers, sel) = match &self.batch {
            Some(b) => (
                b.dataset_idx, b.derivatives, b.flat_dir.clone(), b.pipeline_buf.clone(),
                b.format, b.overwrite, b.write_sidecars, b.max_workers, b.selected.clone(),
            ),
            None => return,
        };
        let layout = if derivatives {
            OutputLayout::Derivatives
        } else {
            match flat_dir { Some(d) => OutputLayout::Flat(d), None => return }
        };
        let Some(ds) = self.datasets.get(idx) else { self.batch = None; return };
        let recordings: Vec<crate::io::bids::Recording> = match retry_subset {
            Some(sub) => sub,
            None => ds.recordings.iter().enumerate()
                .filter(|(i, r)| r.is_supported() && sel.contains(i))
                .map(|(_, r)| r.clone())
                .collect(),
        };
        if recordings.is_empty() {
            self.set_notice("No supported recordings selected for batch run".to_string());
            return;
        }
        let root = ds.root.clone();
        let pipeline = batch::sanitize(&pipeline_raw);
        let out_dir = batch::provenance_dir(&root, &layout, &pipeline);
        let opts = batch::BatchOptions {
            layout,
            pipeline,
            format,
            overwrite,
            write_sidecars,
            max_workers,
            app_mains_hz: self.mains_hz,
        };
        let recipe = self.recipe.clone();
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_worker = Arc::clone(&cancel);
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || batch::run(recipe, recordings, root, opts, cancel_worker, tx));
        if let Some(b) = self.batch.as_mut() {
            b.job = Some(BatchJob {
                rx,
                cancel,
                started_at: Instant::now(),
                out_dir,
                qc_path: None,
                total: 0,
                statuses: Vec::new(),
                done: false,
                cancelled: false,
                filter: batch::ResultFilter::All,
            });
        }
    }

    /// Drain the batch worker's progress channel into the dialog's job state.
    pub(super) fn poll_batch(&mut self, ctx: &egui::Context) {
        let mut just_done = false;
        if let Some(job) = self.batch.as_mut().and_then(|b| b.job.as_mut()) {
            if job.done { return; }
            loop {
                match job.rx.try_recv() {
                    Ok(BatchMsg::Started { total }) => job.total = total,
                    Ok(BatchMsg::File { status })   => job.statuses.push(status),
                    Ok(BatchMsg::Done { qc_path, cancelled }) => {
                        job.qc_path = qc_path;
                        job.cancelled = cancelled;
                        job.done = true;
                        just_done = true;
                        break;
                    }
                    Err(std::sync::mpsc::TryRecvError::Empty) => break,
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        job.done = true;
                        just_done = true;
                        break;
                    }
                }
            }
            if !job.done { ctx.request_repaint(); }
        }
        if just_done {
            let summary = self.batch.as_ref().and_then(|b| b.job.as_ref()).map(|job| {
                let ok = job.statuses.iter().filter(|s| s.result.is_ok()).count();
                let bad = job.statuses.len() - ok;
                (ok, bad, job.cancelled)
            });
            if let Some((ok, bad, cancelled)) = summary {
                if cancelled {
                    self.set_notice(format!("Batch cancelled ({ok} ok, {bad} failed)"));
                } else {
                    self.set_notice(format!("Batch complete: {ok} ok, {bad} failed"));
                }
            }
            ctx.request_repaint();
        }
    }

    /// Force every open Recipe Workbench pane to reseed its edit buffers.
    pub(super) fn invalidate_recipe_panes(&mut self) {
        for (_, tile) in self.tree.tiles.iter_mut() {
            if let Tile::Pane(Pane::Recipe(v)) = tile {
                v.invalidate();
            }
        }
    }

    /// The overhauled "Run recipe on dataset" modal: config phase (presets, edit recipe,
    /// active chips, preflight heterogeneity checks, recording filter, format/existing/workers)
    /// and running/done phase (progress + ETA, cooperative Cancel, per-file QC rows, Retry failed).
    pub(super) fn show_batch_window(&mut self, ctx: &egui::Context) {
        use crate::ui::theme::{self, UiExt};
        use egui_phosphor::regular as icon;
        let recipe_name = self.recipe.name.clone();
        let active_steps = self.recipe.active_step_count();
        let chips = self.recipe.pipeline_chips();
        let mains_hz = self.mains_hz;
        let preflight_issues = self.batch.as_ref().map(|b| {
            let vctx = ValidationContext {
                app_mains_hz: mains_hz,
                dataset_powerlines: &b.summary.powerlines,
                dataset_sfreqs:     &b.summary.sfreqs,
                ..Default::default()
            };
            self.recipe.validate(&vctx)
        }).unwrap_or_default();

        let ds_recordings: Vec<(usize, String, Option<String>, Option<String>, bool)> = self.batch.as_ref()
            .and_then(|b| self.datasets.get(b.dataset_idx))
            .map(|ds| ds.recordings.iter().enumerate().map(|(i, r)| {
                (i, r.file_name().to_string(), r.entities.task.clone(), r.entities.ses.clone(), r.is_supported())
            }).collect())
            .unwrap_or_default();

        let mut open = true;
        let mut run = false;
        let mut retry_failed: Option<Vec<crate::io::bids::Recording>> = None;
        let mut load = false;
        let mut load_preset: Option<Recipe> = None;
        let mut edit_recipe = false;
        let mut pick_folder = false;
        let mut close = false;
        let mut open_out_dir: Option<PathBuf> = None;

        let can_escape = self.batch.as_ref()
            .is_some_and(|b| b.job.as_ref().is_none_or(|j| j.done));

        if let Some(batch) = self.batch.as_mut() {
            egui::Window::new(format!("{}  Run recipe on dataset", icon::FLASK))
                .collapsible(false)
                .resizable(false)
                .default_width(520.0)
                .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
                .open(&mut open)
                .show(ctx, |ui| {
                    ui.set_min_width(500.0);
                    ui.set_max_width(560.0);
                    ui.spacing_mut().item_spacing.y = theme::space::SM;

                    // Dataset title + recording counts (truncate long titles so badge never overlaps).
                    ui.horizontal(|ui| {
                        let unsup = if batch.summary.unsupported > 0 {
                            format!(" · {} unsupported", batch.summary.unsupported)
                        } else { String::new() };
                        let count_text = format!("{} supported{unsup}", batch.summary.supported);
                        let reserve_w = if batch.summary.unsupported > 0 { 190.0 } else { 115.0 };
                        let title_w = (ui.available_width() - reserve_w).max(160.0);
                        ui.allocate_ui_with_layout(
                            egui::vec2(title_w, 18.0),
                            egui::Layout::left_to_right(egui::Align::Center),
                            |ui| {
                                ui.add(
                                    egui::Label::new(egui::RichText::new(&batch.dataset_name).strong()).truncate(),
                                ).on_hover_text(&batch.dataset_name);
                            },
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.faint_label(count_text);
                        });
                    });
                    ui.separator();

                    match &mut batch.job {
                        None => {
                            // Recipe header + Presets + Edit recipe + Load.
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing = egui::vec2(theme::space::GAP, theme::space::XS);
                                ui.muted_label("Recipe");
                                ui.label(egui::RichText::new(&recipe_name).strong());
                                let st_col = if active_steps > 0 { theme::accent_active() } else { theme::warn() };
                                let _ = theme::chip_kv(
                                    ui, "Steps", theme::text_muted(),
                                    &format!("{active_steps}"), st_col,
                                );
                                ui.menu_button(format!("{}  Presets", icon::SPARKLE), |ui| {
                                    ui.set_min_width(260.0);
                                    for (title, sub, preset) in Recipe::presets(mains_hz) {
                                        if ui.button(title).on_hover_text(sub).clicked() {
                                            load_preset = Some(preset);
                                            ui.close_menu();
                                        }
                                    }
                                });
                                if ui.button(format!("{}  Edit…", icon::SLIDERS_HORIZONTAL))
                                    .on_hover_text("Open the Recipe Pipeline Workbench")
                                    .clicked()
                                {
                                    edit_recipe = true;
                                }
                                if ui.button("Load…").on_hover_text("Load a recipe .json").clicked() {
                                    load = true;
                                }
                            });

                            // Active pipeline summary chips.
                            if !chips.is_empty() {
                                ui.horizontal_wrapped(|ui| {
                                    ui.spacing_mut().item_spacing = egui::vec2(4.0, 4.0);
                                    for (i, ch) in chips.iter().enumerate() {
                                        if i > 0 {
                                            ui.faint_label("→");
                                        }
                                        theme::chip_badge(ui, ch, theme::accent());
                                    }
                                });
                            }

                            // Preflight & dataset heterogeneity warnings.
                            let warn_issues: Vec<&crate::recipe::ValidationIssue> = preflight_issues.iter()
                                .filter(|i| matches!(i.severity, ValidationSeverity::Warn | ValidationSeverity::Error))
                                .collect();
                            if !warn_issues.is_empty() || active_steps == 0 {
                                theme::card(ui, |ui| {
                                    if active_steps == 0 {
                                        ui.colored_label(
                                            theme::warn(),
                                            format!("{}  0 active stages — running will copy recordings raw.", icon::WARNING),
                                        );
                                    }
                                    for iss in warn_issues.iter().take(4) {
                                        let col = if iss.severity == ValidationSeverity::Error {
                                            theme::error()
                                        } else {
                                            theme::warn()
                                        };
                                        ui.colored_label(col, format!("{}  {}", icon::WARNING, iss.message));
                                    }
                                });
                            }

                            // Recording scope / task / session filters + subset selection.
                            theme::card(ui, |ui| {
                                let n_sel = batch.selected.len();
                                ui.horizontal(|ui| {
                                    ui.muted_label("Recordings");
                                    ui.label(egui::RichText::new(format!("{n_sel} / {} selected", batch.summary.supported)).strong());
                                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                        let lbl = if batch.show_rec_list { "Hide list" } else { "Select…" };
                                        if ui.small_button(lbl).clicked() {
                                            batch.show_rec_list = !batch.show_rec_list;
                                        }
                                        if ui.small_button("None").clicked() { batch.selected.clear(); }
                                        if ui.small_button("All").clicked() {
                                            batch.selected = ds_recordings.iter()
                                                .filter(|(_, _, _, _, sup)| *sup)
                                                .map(|(i, _, _, _, _)| *i)
                                                .collect();
                                        }
                                    });
                                });
                                // Quick task / session filter chips when dataset has > 1 task or session.
                                if batch.summary.tasks.len() > 1 || batch.summary.sessions.len() > 1 {
                                    ui.add_space(theme::space::XS);
                                    let mut refilter = false;
                                    if batch.summary.tasks.len() > 1 {
                                        ui.horizontal_wrapped(|ui| {
                                            ui.faint_label("Task:");
                                            if theme::chip_toggle(ui, "All", batch.filter_task.is_none(), None).clicked() {
                                                batch.filter_task = None;
                                                refilter = true;
                                            }
                                            for t in &batch.summary.tasks {
                                                let on = batch.filter_task.as_deref() == Some(t.as_str());
                                                if theme::chip_toggle(ui, t, on, None).clicked() {
                                                    batch.filter_task = Some(t.clone());
                                                    refilter = true;
                                                }
                                            }
                                        });
                                    }
                                    if batch.summary.sessions.len() > 1 {
                                        ui.horizontal_wrapped(|ui| {
                                            ui.faint_label("Session:");
                                            if theme::chip_toggle(ui, "All", batch.filter_session.is_none(), None).clicked() {
                                                batch.filter_session = None;
                                                refilter = true;
                                            }
                                            for s in &batch.summary.sessions {
                                                let on = batch.filter_session.as_deref() == Some(s.as_str());
                                                if theme::chip_toggle(ui, s, on, None).clicked() {
                                                    batch.filter_session = Some(s.clone());
                                                    refilter = true;
                                                }
                                            }
                                        });
                                    }
                                    if refilter {
                                        batch.selected = ds_recordings.iter()
                                            .filter(|(_, _, t, s, sup)| {
                                                *sup
                                                    && batch.filter_task.as_ref().is_none_or(|ft| t.as_deref() == Some(ft.as_str()))
                                                    && batch.filter_session.as_ref().is_none_or(|fs| s.as_deref() == Some(fs.as_str()))
                                            })
                                            .map(|(i, _, _, _, _)| *i)
                                            .collect();
                                    }
                                }
                                if batch.show_rec_list {
                                    ui.add_space(theme::space::XS);
                                    egui::ScrollArea::vertical()
                                        .id_salt("batch_rec_pick")
                                        .max_height(130.0)
                                        .auto_shrink([false, true])
                                        .show(ui, |ui| {
                                            for (i, fname, _, _, sup) in &ds_recordings {
                                                if !*sup { continue; }
                                                let mut on = batch.selected.contains(i);
                                                if ui.checkbox(&mut on, egui::RichText::new(fname).small()).changed() {
                                                    if on { batch.selected.insert(*i); } else { batch.selected.remove(i); }
                                                }
                                            }
                                        });
                                }
                            });

                            // Pipeline slug + Output layout + Format + Existing + Workers.
                            ui.horizontal(|ui| {
                                ui.muted_label("Pipeline name");
                                ui.add(egui::TextEdit::singleline(&mut batch.pipeline_buf).desired_width(180.0));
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
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing = egui::vec2(theme::space::GAP, theme::space::XS);
                                ui.muted_label("Format");
                                let cur_f = match batch.format {
                                    BatchFormat::Bdf         => 0,
                                    BatchFormat::BrainVision => 1,
                                    BatchFormat::Xdf         => 2,
                                };
                                if let Some(i) = theme::segmented(ui, &["BDF", "BrainVision", "XDF"], cur_f) {
                                    batch.format = match i {
                                        1 => BatchFormat::BrainVision,
                                        2 => BatchFormat::Xdf,
                                        _ => BatchFormat::Bdf,
                                    };
                                }
                                ui.muted_label("Existing");
                                if let Some(i) = theme::segmented(ui, &["Skip", "Overwrite"], if batch.overwrite { 1 } else { 0 }) {
                                    batch.overwrite = i == 1;
                                }
                                ui.muted_label("Workers");
                                let cur_w = match batch.max_workers {
                                    None    => 0,
                                    Some(1) => 1,
                                    Some(2) => 2,
                                    _       => 3,
                                };
                                if let Some(i) = theme::segmented(ui, &["Auto", "1", "2", "4"], cur_w) {
                                    batch.max_workers = match i {
                                        1 => Some(1),
                                        2 => Some(2),
                                        3 => Some(4),
                                        _ => None,
                                    };
                                }
                            });
                            ui.checkbox(
                                &mut batch.write_sidecars,
                                "Write BIDS Derivatives sidecars (_eeg.json, _channels.tsv, _events.tsv) + batch_qc.tsv + methods.txt",
                            );

                            let pipeline = batch::sanitize(&batch.pipeline_buf);
                            let preview = if batch.derivatives {
                                format!("{}/derivatives/{}/sub-*/eeg/*_desc-{pipeline}_eeg.{}", batch.root.display(), pipeline, batch.format.ext())
                            } else {
                                batch.flat_dir.as_ref().map(|p| p.display().to_string())
                                    .unwrap_or_else(|| "(choose a folder)".into())
                            };
                            theme::card(ui, |ui| {
                                ui.label(egui::RichText::new(preview).small().color(theme::text_muted()));
                            });

                            ui.add_space(theme::space::XS);
                            // Wrapped in `ui.horizontal` so right_to_left doesn't stretch vertically!
                            ui.horizontal(|ui| {
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    ui.spacing_mut().item_spacing.x = theme::space::MD;
                                    let ready = !batch.selected.is_empty() && (batch.derivatives || batch.flat_dir.is_some());
                                    let run_lbl = if active_steps == 0 {
                                        format!("{}  Copy raw ({})", icon::PLAY, batch.selected.len())
                                    } else {
                                        format!("{}  Run batch ({})", icon::PLAY, batch.selected.len())
                                    };
                                    ui.add_enabled_ui(ready, |ui| {
                                        if ui.primary_button(run_lbl).clicked() {
                                            run = true;
                                        }
                                    });
                                    if ui.button("Cancel").clicked() { close = true; }
                                });
                            });
                        }
                        Some(job) => {
                            let done = job.statuses.len();
                            let elapsed_s = job.started_at.elapsed().as_secs_f64();
                            let eta = if !job.done && done > 0 && job.total > done {
                                let rem = elapsed_s * ((job.total - done) as f64 / done as f64);
                                format!(" · ETA ~{rem:.0}s")
                            } else {
                                String::new()
                            };
                            ui.horizontal(|ui| {
                                ui.label(format!("{done} / {} processed ({elapsed_s:.1}s{eta})", job.total));
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    let cur_flt = match job.filter {
                                        batch::ResultFilter::All      => 0,
                                        batch::ResultFilter::Warnings => 1,
                                        batch::ResultFilter::Failed   => 2,
                                    };
                                    if let Some(i) = theme::segmented(ui, &["All", "Warnings", "Failed"], cur_flt) {
                                        job.filter = match i {
                                            1 => batch::ResultFilter::Warnings,
                                            2 => batch::ResultFilter::Failed,
                                            _ => batch::ResultFilter::All,
                                        };
                                    }
                                });
                            });
                            let frac = if job.total == 0 { 0.0 } else { done as f32 / job.total as f32 };
                            ui.add(egui::ProgressBar::new(frac).desired_width(f32::INFINITY));

                            egui::ScrollArea::vertical()
                                .id_salt("batch_status_scroll")
                                .max_height(240.0)
                                .auto_shrink([false, false])
                                .show(ui, |ui| {
                                    for s in &job.statuses {
                                        let has_warn = !s.qc.warnings.is_empty();
                                        let is_err = s.result.is_err();
                                        match job.filter {
                                            batch::ResultFilter::Warnings if !has_warn => continue,
                                            batch::ResultFilter::Failed   if !is_err   => continue,
                                            _ => {}
                                        }
                                        ui.horizontal(|ui| {
                                            if is_err {
                                                ui.colored_label(theme::error(), icon::X);
                                            } else if has_warn {
                                                ui.colored_label(theme::warn(), icon::WARNING)
                                                    .on_hover_text(s.qc.warnings.join("\n"));
                                            } else {
                                                ui.colored_label(theme::accent(), icon::CHECK);
                                            }
                                            ui.label(egui::RichText::new(&s.name).small().strong());
                                            let sum = s.qc.compact_summary();
                                            if !sum.is_empty() {
                                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                                    ui.label(egui::RichText::new(sum).small().color(theme::text_muted()));
                                                });
                                            }
                                        });
                                        if let Err(e) = &s.result {
                                            ui.label(egui::RichText::new(format!("    {e}")).small().color(theme::error()));
                                        }
                                    }
                                });

                            ui.add_space(theme::space::XS);
                            ui.horizontal(|ui| {
                                if job.done {
                                    let ok = job.statuses.iter().filter(|s| s.result.is_ok()).count();
                                    let bad = job.statuses.len() - ok;
                                    let warn_n = job.statuses.iter().filter(|s| s.result.is_ok() && !s.qc.warnings.is_empty()).count();
                                    let lbl = if job.cancelled {
                                        format!("Cancelled — {ok} ok, {bad} failed")
                                    } else if warn_n > 0 {
                                        format!("Done — {ok} ok ({warn_n} with warnings), {bad} failed")
                                    } else {
                                        format!("Done — {ok} ok, {bad} failed")
                                    };
                                    ui.label(egui::RichText::new(lbl).strong());
                                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                        if ui.primary_button("Close").clicked() { close = true; }
                                        if bad > 0 && ui.button(format!("{}  Retry failed ({bad})", icon::ARROWS_CLOCKWISE)).clicked() {
                                            let failed: Vec<crate::io::bids::Recording> = job.statuses.iter()
                                                .filter(|s| s.result.is_err())
                                                .map(|s| s.recording.clone())
                                                .collect();
                                            retry_failed = Some(failed);
                                        }
                                        if ui.button(format!("{}  Open folder", icon::FOLDER_OPEN)).clicked() {
                                            open_out_dir = Some(job.out_dir.clone());
                                        }
                                        if let Some(qcp) = &job.qc_path {
                                            if ui.button("Copy QC path").on_hover_text(qcp.display().to_string()).clicked() {
                                                ui.ctx().copy_text(qcp.display().to_string());
                                            }
                                        }
                                    });
                                } else {
                                    ui.muted_label("Processing…");
                                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                        if ui.button(egui::RichText::new(format!("{}  Cancel run", icon::STOP)).color(theme::error()))
                                            .clicked()
                                        {
                                            job.cancel.store(true, Ordering::Relaxed);
                                        }
                                    });
                                }
                            });
                        }
                    }
                });
        }

        if can_escape && !ctx.wants_keyboard_input() && ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            open = false;
        }
        if !open { close = true; }
        if let Some(preset) = load_preset {
            let prev = self.recipe.clone();
            self.push_recipe_undo(prev);
            self.recipe = preset;
            if let Some(b) = self.batch.as_mut() {
                b.pipeline_buf = batch::sanitize(&self.recipe.name);
            }
            self.invalidate_recipe_panes();
        }
        if load {
            self.load_recipe_from_file();
            if let Some(b) = self.batch.as_mut() {
                b.pipeline_buf = batch::sanitize(&self.recipe.name);
            }
        }
        if pick_folder {
            if let Some(dir) = rfd::FileDialog::new().set_title("Batch output folder").pick_folder() {
                if let Some(b) = self.batch.as_mut() { b.flat_dir = Some(dir); }
            }
        }
        if let Some(dir) = open_out_dir {
            open_folder_best_effort(&dir);
        }
        if edit_recipe {
            self.batch = None;
            self.add_recipe_pane(self.focused_doc_id());
        } else if let Some(subset) = retry_failed {
            self.start_batch(Some(subset));
        } else if run {
            self.start_batch(None);
        } else if close {
            if let Some(job) = self.batch.as_ref().and_then(|b| b.job.as_ref()) {
                job.cancel.store(true, Ordering::Relaxed);
            }
            self.batch = None;
        }
    }
}

/// Best-effort OS file manager launch for a batch output directory.
fn open_folder_best_effort(dir: &std::path::Path) {
    #[cfg(target_os = "linux")]
    let _ = std::process::Command::new("xdg-open").arg(dir).spawn();
    #[cfg(target_os = "macos")]
    let _ = std::process::Command::new("open").arg(dir).spawn();
    #[cfg(target_os = "windows")]
    let _ = std::process::Command::new("explorer").arg(dir).spawn();
}
