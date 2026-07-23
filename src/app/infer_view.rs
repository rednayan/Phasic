//! Model inference pane — pick a model, see what it will do to this recording, run it.
//!
//! The pure layers already do all the work ([`crate::infer`]): a `ModelManifest` compiles
//! against a recording into a `TensorPlan`, running it yields `Predictions`.  This module
//! is only the shell: choose a model + contract, surface the compiled plan **before**
//! running it, drive the run off-thread with progress, and hand the result to the
//! `Document` so the plot can draw it.
//!
//! Two things it refuses to hide from the user:
//!
//! - **Every adaptation.**  If the contract wanted 10 EEG channels and the file has 3, the
//!   pane says so before anything runs, not after a plausible-looking result appears.
//! - **Which model a result came from.**  A result outlives the selection that produced it
//!   — loading a different model leaves the last run on the document — so the result is
//!   labelled with its own model's name and flagged when the two disagree.
//!
//! There is deliberately **no built-in model.**  A synthetic stand-in can only produce a
//! track that looks like a prediction and is not one, and the pane's whole job is to keep
//! that distinction visible.  A model is a manifest on disk or nothing.

use eframe::egui;

use crate::infer::{ModelManifest, Prediction, Predictions};
use crate::ui::theme;
use super::DocId;

/// Predictions attached to a document, prepared for drawing.
///
/// Lives on the `Document` rather than on the view because the *plot* pane draws the track
/// while the *inference* pane produces it — and several plot views can target one document.
pub(crate) struct DocPredictions {
    /// Which model produced this — the lane's gutter caption, and the provenance a result
    /// must never lose.
    pub model:       String,
    /// Merged contiguous spans with their label text resolved, ready to draw.
    pub spans:       Vec<(Prediction, String)>,
    /// The full per-window result, kept for export.
    pub raw:         Predictions,
    /// What the contract had to bend to fit this recording, already rendered to text.
    pub adaptations: Vec<String>,
}

impl DocPredictions {
    /// Built by the inference worker, which only exists in a build with a runtime.
    #[cfg(feature = "onnx")]
    pub(crate) fn new(model: String, raw: Predictions, adaptations: Vec<String>) -> Self {
        let spans = raw.merge_runs().into_iter()
            .map(|p| { let l = p.label(&raw.labels).to_string(); (p, l) })
            .collect();
        Self { model, spans, raw, adaptations }
    }
}

/// A model the pane can run: its parsed contract and where it came from.
///
/// One value rather than a choice plus a separately-stored manifest, so the contract shown
/// on screen and the model that would run can never describe different things.
#[derive(Clone)]
pub(crate) struct LoadedModel {
    pub manifest: ModelManifest,
    /// The manifest's own path — graph files resolve relative to its directory, so a
    /// pipeline's files travel together.
    pub path:     std::path::PathBuf,
    /// The `.onnx` picked by hand for a v1 manifest, which has no field to name one.
    /// `None` for a v2 manifest, which names its own graphs.
    pub graph:    Option<std::path::PathBuf>,
}

/// Live progress, shared with the worker.
///
/// Two plain atomics rather than a channel of updates: the UI only ever wants the *latest*
/// value, and a queue of superseded progress ticks is exactly what it does not need.
#[derive(Default)]
pub(crate) struct Progress {
    pub done:  std::sync::atomic::AtomicUsize,
    pub total: std::sync::atomic::AtomicUsize,
}

/// An in-flight run.
///
/// **Everything happens on the worker thread** — baking, tensorizing, loading the graphs
/// and running them.  The UI thread only reads [`Progress`] and waits for the result on
/// `rx`; the worker holds a cloned `egui::Context` and calls `request_repaint` as it goes,
/// which is what makes progress visible without the render loop polling.
///
/// An earlier version ran the model *inside the frame*, one batch at a time, to work
/// around a suspected off-thread deadlock in ONNX Runtime.  There is no such deadlock —
/// the runtime tests here create and run sessions on cargo-test's worker threads — and the
/// workaround guaranteed the freeze it was meant to avoid: a single batch of a real model
/// is seconds of compute in the middle of a repaint.
pub(crate) struct InferJob {
    pub rx:       std::sync::mpsc::Receiver<Result<Box<DocPredictions>, String>>,
    pub progress: std::sync::Arc<Progress>,
}

/// Pane state.  Holds only what the *user* chose — the result lives on the `Document`.
pub(crate) struct InferView {
    pub doc:   DocId,
    /// The loaded model, parsed at pick time so an invalid manifest is reported
    /// immediately rather than at run time.  `None` until one is chosen.
    pub model: Option<LoadedModel>,
    pub job:   Option<InferJob>,
    /// Last failure, shown until the next run starts.
    pub error: Option<String>,
}

impl InferView {
    pub(crate) fn new(doc: DocId) -> Self {
        Self { doc, model: None, job: None, error: None }
    }

    /// Work units done and total, or `None` before the worker has reported a total (it is
    /// not known until the recording has been baked and tensorized).
    pub(crate) fn progress(&self) -> Option<(usize, usize)> {
        use std::sync::atomic::Ordering::Relaxed;
        let p = &self.job.as_ref()?.progress;
        let total = p.total.load(Relaxed);
        (total > 0).then(|| (p.done.load(Relaxed), total))
    }

    /// Advance the run by one step: collect the prepared recording, or score one batch.
    /// Returns the finished predictions once, for the caller to store on the document.
    ///
    /// Called every frame while a job exists, which is what makes the model call happen on
    /// the main thread — see [`InferJob`].
    pub(crate) fn poll(&mut self, ctx: &egui::Context) -> Option<Box<DocPredictions>> {
        let mut finished = None;
        match self.job.take() {
            None => return None,

            Some(job) => match job.rx.try_recv() {
                Ok(Ok(preds)) => finished = Some(preds),
                Ok(Err(e))    => self.error = Some(e),
                Err(std::sync::mpsc::TryRecvError::Empty) => self.job = Some(job),
                // The worker died without sending — a panic, most likely.  Say so rather
                // than leaving a progress bar that will never move again.
                Err(std::sync::mpsc::TryRecvError::Disconnected) =>
                    self.error = Some("the inference worker stopped unexpectedly".into()),
            },
        }
        // The worker also requests repaints as it progresses; this covers the gap before
        // its first one, so a just-started job still shows its progress bar.
        if self.job.is_some() { ctx.request_repaint(); }
        finished
    }
}

/// What the pane needs to know about the document it targets, gathered by the caller so
/// this module never borrows a `Document` while rendering.
pub(crate) struct InferContext {
    pub file_name: String,
    /// `None` when the document has no finite source to bake (a live stream).
    pub can_run:   bool,
}

/// Render the pane.  Returns `true` when the user asked to start a run.
pub(crate) fn render_infer(
    ui:   &mut egui::Ui,
    view: &mut InferView,
    ctx:  &InferContext,
    predictions: Option<&DocPredictions>,
) -> bool {
    let mut run_requested = false;
    ui.spacing_mut().item_spacing.y = theme::space::SM;

    ui.horizontal(|ui| {
        ui.label(egui::RichText::new("Model").size(theme::text::BODY).color(theme::text_muted()));
        ui.label(egui::RichText::new(&ctx.file_name).size(theme::text::BODY)
                     .color(theme::text_faint()));
    });

    // ── Model ────────────────────────────────────────────────────────────────────
    // The *manifest* is what is picked: it names the model's graphs and describes the
    // contract.  Only a v1 manifest, which has no field for a filename, prompts for an
    // `.onnx` as well.
    ui.horizontal(|ui| {
        let label = if view.model.is_some() { "Change model…" } else { "Load model…" };
        if ui.button(label)
             .on_hover_text("Choose a model manifest (.json); it names the graphs beside it")
             .clicked()
        {
            pick_model(view);
        }
        if view.model.is_none() {
            ui.label(egui::RichText::new("no model loaded")
                         .size(theme::text::TICK).color(theme::text_faint()));
        }
    });

    if let Some(loaded) = &view.model {
        let name = |p: &std::path::Path| p.file_name().and_then(|s| s.to_str())
                                          .unwrap_or("?").to_string();
        ui.label(egui::RichText::new(&loaded.manifest.name)
                     .size(theme::text::BODY));
        // A v2 manifest names its own graphs, so there is only one file to show.
        let files = match &loaded.graph {
            Some(g) => format!("{}  ·  {}", name(&loaded.path), name(g)),
            None    => name(&loaded.path),
        };
        ui.label(egui::RichText::new(files)
                     .size(theme::text::TICK).color(theme::text_faint()));
    }

    // ── The contract this run will use ───────────────────────────────────────────
    let manifest = view.model.as_ref().map(|m| m.manifest.clone());
    if let Some(m) = &manifest {
        ui.add_space(theme::space::SM);
        ui.separator();
        ui.label(egui::RichText::new("Contract").size(theme::text::BODY)
                     .color(theme::text_muted()));
        let patch = m.input.patch
            .map(|p| format!(", {} s patches", p.len_s))
            .unwrap_or_default();
        ui.label(egui::RichText::new(format!(
            "{} Hz · {} s windows, {} s hop{patch}",
            m.input.sfreq_hz, m.input.window_s, m.input.hop_s))
            .size(theme::text::TICK));
        // What the model *reads* and what it *predicts* are not the same rate, and the
        // gap can be large (SleepFM reads 300 s and answers every 5 s).  Left unsaid, the
        // window length reads as the epoch length and the result count looks 60× wrong.
        let grain = m.output.span_s.unwrap_or(m.input.window_s);
        ui.label(egui::RichText::new(format!("one prediction / {grain} s"))
                     .size(theme::text::TICK));
        if m.input.resample == crate::dsp::ResampleMethod::Linear {
            ui.label(egui::RichText::new("linear resampling (matches the reference)")
                         .size(theme::text::TICK).color(theme::text_faint()));
        }
        for g in &m.groups {
            // A dynamic group has no declared width — it takes whatever the recording
            // offers — so showing a number here would invent one.
            let count = g.count.map_or_else(|| "all".to_string(), |n| n.to_string());
            ui.label(egui::RichText::new(format!("  {count} × {}", g.name))
                         .size(theme::text::TICK).color(theme::text_faint()));
        }
    }

    // ── Run ──────────────────────────────────────────────────────────────────────
    ui.add_space(theme::space::SM);
    if view.job.is_some() {
        match view.progress() {
            Some((done, total)) => {
                let frac = if total > 0 { done as f32 / total as f32 } else { 0.0 };
                ui.add(egui::ProgressBar::new(frac)
                           .text(format!("{done} / {total} windows")));
            }
            // Baking + tensorizing off-thread; the work total is not known until the
            // recording has been windowed, which is why this is a separate state.
            None => { ui.add(egui::ProgressBar::new(0.0).text("preparing…")); }
        }
    } else {
        let enabled = manifest.is_some() && ctx.can_run && cfg!(feature = "onnx");
        let btn = ui.add_enabled(enabled, egui::Button::new("Run"));
        if btn.clicked() { run_requested = true; }
        if !cfg!(feature = "onnx") {
            ui.label(egui::RichText::new(
                "Built without ONNX support — rebuild with the `onnx` feature to run models.")
                .size(theme::text::TICK).color(theme::warn()));
        } else if !ctx.can_run {
            ui.label(egui::RichText::new("This document has no file to score.")
                         .size(theme::text::TICK).color(theme::text_faint()));
        }
    }

    if let Some(e) = &view.error {
        ui.add_space(theme::space::SM);
        ui.label(egui::RichText::new(e).size(theme::text::TICK).color(theme::error()));
    }

    // ── Result ───────────────────────────────────────────────────────────────────
    if let Some(p) = predictions {
        ui.add_space(theme::space::MD);
        ui.separator();
        // **Name the model that produced this.**  The result outlives the selection above
        // it — switching models, or loading a different one, leaves the last run on the
        // document — so without this the contract on screen can describe one model while
        // the numbers below it came from another.
        ui.label(egui::RichText::new(&p.model).size(theme::text::BODY)
                     .color(theme::text_muted()));
        if manifest.as_ref().is_none_or(|m| m.name != p.model) {
            ui.label(egui::RichText::new(
                "This result is from a previous run, not the model loaded above.")
                .size(theme::text::TICK).color(theme::warn()));
        }
        // "Predictions", not "windows": a model may predict at a finer grain than it
        // reads, and SleepFM does — 1740 predictions over 29 windows.
        ui.label(egui::RichText::new(format!("{} predictions · {} span(s)",
                                             p.raw.len(), p.spans.len()))
                     .size(theme::text::TICK).color(theme::text_muted()));
        if !p.adaptations.is_empty() {
            ui.label(egui::RichText::new("Adaptations").size(theme::text::TICK)
                         .color(theme::text_muted()));
            for a in &p.adaptations {
                ui.label(egui::RichText::new(format!("  • {a}"))
                             .size(theme::text::TICK).color(theme::warn()));
            }
        }
        // Class legend — the colours the lane uses, so a bar too narrow for its label is
        // still readable.
        ui.add_space(theme::space::SM);
        for (i, label) in p.raw.labels.iter().enumerate() {
            ui.horizontal(|ui| {
                let (rect, _) = ui.allocate_exact_size(egui::vec2(10.0, 10.0),
                                                       egui::Sense::hover());
                ui.painter().rect_filled(rect, 1.0, theme::categorical(i));
                ui.label(egui::RichText::new(label).size(theme::text::TICK));
            });
        }
    }

    run_requested
}

/// Prepare a run off-thread: bake the recording, compile the contract, build the tensor.
///
/// The whole recording goes through the *same* `io::bake` path an export uses, so what the
/// model sees is exactly what the file would export as — no second, subtly different
/// preprocessing chain.  `Applied` is filled from that plan, which is what stops the
/// tensorizer from resampling or normalizing a second time.
///
/// The **whole run** happens here, including the model: an ONNX session is perfectly happy
/// on a worker thread, and keeping it here is what stops a slow model from freezing the UI.
///
/// Gated with the runtime: without it there is nothing to spawn, and the pane says so
/// instead of offering a Run button.
#[cfg(feature = "onnx")]
pub(crate) fn spawn_run(
    plan:     super::document::ExportPlan,
    model:    LoadedModel,
    progress: std::sync::Arc<Progress>,
    ctx:      egui::Context,
) -> std::sync::mpsc::Receiver<Result<Box<DocPredictions>, String>> {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let out = run_blocking(plan, model, &progress, &ctx);
        let _ = tx.send(out);
        // The result is only visible once a frame renders, and the UI thread may well be
        // idle waiting for input by now.  Without this the finished predictions would sit
        // in the channel until the user happened to move the mouse.
        ctx.request_repaint();
    });
    rx
}

/// Bake → tensorize → load → run → decode, off the render thread.  Errors come back as
/// text because that is all the pane can do with them.
#[cfg(feature = "onnx")]
fn run_blocking(
    plan:     super::document::ExportPlan,
    model:    LoadedModel,
    progress: &Progress,
    ctx:      &egui::Context,
) -> Result<Box<DocPredictions>, String> {
    use std::sync::atomic::Ordering::Relaxed;
    use crate::infer::tensorize::{Applied, Recording};

    let super::document::ExportPlan {
        source, asr_clean, interp, montage, proj, filters, resample_hz, normalize,
    } = plan;

    let data = crate::io::bake::bake(
        &*source,
        asr_clean.as_ref().map(|c| c.channels.as_slice()),
        interp.as_deref(), montage.as_deref(),
        &filters, resample_hz, normalize, proj.as_deref(),
    );

    let refs = data.channel_refs();
    let rec = Recording {
        channels: &refs,
        sfreq:    data.sfreq,
        // What `bake` already did — without this the tensorizer would redo it.
        applied:  Applied { resampled: resample_hz.is_some(), normalize },
    };

    let manifest = &model.manifest;
    let compiled = manifest.compile(&rec).map_err(|e| e.to_string())?;
    let adaptations: Vec<String> = compiled.adaptations.iter().map(|a| a.to_string()).collect();
    let input = compiled.run(&rec);

    let mut pipeline = load_pipeline(&model)?;
    let mut tick = |done, total| {
        progress.done.store(done, Relaxed);
        progress.total.store(total, Relaxed);
        ctx.request_repaint();
    };
    let preds = pipeline.run(&input, crate::infer::runner::DEFAULT_BATCH, &mut tick)
        .map_err(|e| format!("{e:#}"))?;

    Ok(Box::new(DocPredictions::new(manifest.name.clone(), preds, adaptations)))
}

/// Open every graph the manifest needs.  Three sources, because a pipeline's graphs can
/// come from two places: files named by a v2 manifest relative to itself, or the single
/// `.onnx` a v1 manifest could not name.
#[cfg(feature = "onnx")]
fn load_pipeline(model: &LoadedModel) -> Result<crate::infer::runner::Pipeline, String> {
    use crate::infer::onnx::OnnxModel;
    use crate::infer::runner::Pipeline;

    let dir = model.path.parent().unwrap_or(std::path::Path::new(".")).to_path_buf();
    Pipeline::load_with(&model.manifest, |file| {
        match (file.is_empty(), model.graph.as_ref()) {
            // A v1 manifest names no graph; the user picked one alongside it.
            (true, Some(p)) => OnnxModel::from_path(p),
            (true, None)    => anyhow::bail!(
                "this manifest declares no graph file, and no .onnx was chosen"),
            _ => OnnxModel::from_path(&dir.join(file)),
        }
    }).map_err(|e| format!("{e:#}"))
}

/// Prompt for a manifest, parsing it immediately so a bad file is reported at pick time
/// rather than at run time.
///
/// The manifest comes first because it is the thing that describes the model: a v2 manifest
/// names its own graphs (relative to itself), so there is nothing else to ask for.  Only a
/// v1 manifest — which has no field for a filename — still needs the `.onnx` picked by hand,
/// and the second dialog appears only then.
fn pick_model(view: &mut InferView) {
    let Some(manifest_path) = rfd::FileDialog::new()
        .set_title("Choose a model manifest")
        .add_filter("Model manifest", &["json"])
        .pick_file() else { return };

    let parsed = std::fs::read_to_string(&manifest_path)
        .map_err(|e| e.to_string())
        .and_then(|s| serde_json::from_str::<ModelManifest>(&s).map_err(|e| e.to_string()));

    let m = match parsed {
        Ok(m) => m,
        Err(e) => {
            // Keep whatever was loaded before: a mistyped pick should not silently leave
            // the pane with no model at all.
            view.error = Some(format!("could not read manifest: {e}"));
            return;
        }
    };

    // Does every stage name a file?  If not, this is the v1 shape and we need the graph.
    let needs_graph = m.stages().iter().any(|s| match &s.kind {
        crate::infer::manifest::StageKind::Windows { graph }
        | crate::infer::manifest::StageKind::Sequence { graph } => graph.file.is_empty(),
        crate::infer::manifest::StageKind::PerGroup { graph, .. } => graph.file.is_empty(),
    });
    let graph = if needs_graph {
        match rfd::FileDialog::new()
            .set_title("Choose the ONNX model this manifest describes")
            .add_filter("ONNX model", &["onnx"])
            .pick_file()
        {
            Some(p) => Some(p),
            None    => return,
        }
    } else {
        None
    };

    view.model = Some(LoadedModel { manifest: m, path: manifest_path, graph });
    view.error = None;
}
