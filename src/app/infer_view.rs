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
use egui_phosphor::regular as icon;

use crate::infer::{ModelManifest, Prediction, Predictions};
use crate::ui::theme::{self, RichTextExt, StageStatus};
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
    /// Wall-clock time the whole run took (bake → tensorize → load → score), measured on
    /// the worker.  The RESULT module's "it did real work" readout.
    pub elapsed:     std::time::Duration,
    /// How many windows were scored — the numerator of the run's throughput.
    pub windows:     usize,
}

impl DocPredictions {
    /// Built by the inference worker, which only exists in a build with a runtime.
    #[cfg(feature = "onnx")]
    pub(crate) fn new(model: String, raw: Predictions, adaptations: Vec<String>,
                      elapsed: std::time::Duration, windows: usize) -> Self {
        let spans = raw.merge_runs().into_iter()
            .map(|p| { let l = p.label(&raw.labels).to_string(); (p, l) })
            .collect();
        Self { model, spans, raw, adaptations, elapsed, windows }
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

/// Which stage of a run the worker is in — the RUN module's phase LEDs read this.  The
/// four working phases advance in order; [`Phase::Done`] is the terminal state once the
/// result has been produced.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Phase { Bake, Tensorize, Load, Score, Done }

impl Phase {
    /// The four phases a run passes *through*, in order — the chips the RUN module draws.
    pub(crate) const WORKING: [Phase; 4] = [Phase::Bake, Phase::Tensorize, Phase::Load, Phase::Score];

    /// Stable ordinal, also the atomic encoding (see [`Phase::from_u8`]).
    fn as_u8(self) -> u8 {
        match self {
            Phase::Bake => 0, Phase::Tensorize => 1, Phase::Load => 2,
            Phase::Score => 3, Phase::Done => 4,
        }
    }
    fn from_u8(v: u8) -> Phase {
        match v {
            0 => Phase::Bake, 1 => Phase::Tensorize, 2 => Phase::Load,
            3 => Phase::Score, _ => Phase::Done,
        }
    }
    /// Lower-case name for the chip label.
    pub(crate) fn label(self) -> &'static str {
        match self {
            Phase::Bake => "bake", Phase::Tensorize => "tensorize", Phase::Load => "load",
            Phase::Score => "score", Phase::Done => "done",
        }
    }
}

/// Live progress, shared with the worker.
///
/// Plain atomics rather than a channel of updates: the UI only ever wants the *latest*
/// value, and a queue of superseded progress ticks is exactly what it does not need.  The
/// worker writes; the UI thread reads, lock-free, once per frame.
pub(crate) struct Progress {
    pub done:  std::sync::atomic::AtomicUsize,
    pub total: std::sync::atomic::AtomicUsize,
    /// Current [`Phase`], encoded (see [`Phase::from_u8`]).
    pub phase: std::sync::atomic::AtomicU8,
    /// Whole-run elapsed in milliseconds, refreshed on every tick and phase change — the
    /// clock the live throughput/ETA readout is derived from.
    pub elapsed_ms: std::sync::atomic::AtomicU64,
    /// Elapsed in milliseconds at the instant scoring began, the origin for throughput so
    /// bake/tensorize/load time doesn't drag the windows/sec figure down.  `u64::MAX` until
    /// scoring starts.
    pub score_started_ms: std::sync::atomic::AtomicU64,
}

impl Default for Progress {
    fn default() -> Self {
        use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize};
        Self {
            done: AtomicUsize::new(0), total: AtomicUsize::new(0),
            phase: AtomicU8::new(0), elapsed_ms: AtomicU64::new(0),
            score_started_ms: AtomicU64::new(u64::MAX),
        }
    }
}

impl Progress {
    /// Record the phase the worker just entered.
    #[cfg(feature = "onnx")]
    pub(crate) fn set_phase(&self, p: Phase) {
        self.phase.store(p.as_u8(), std::sync::atomic::Ordering::Relaxed);
    }
    /// The worker's current phase.
    pub(crate) fn phase(&self) -> Phase {
        Phase::from_u8(self.phase.load(std::sync::atomic::Ordering::Relaxed))
    }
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

/// A snapshot of live scoring performance, for the RUN module's readout.
pub(crate) struct RunStats {
    /// Windows scored per second, measured from the start of scoring.
    pub windows_per_s: f32,
    /// Estimated seconds until the run finishes, or `None` when it can't be projected.
    pub eta_s:         Option<f32>,
}

/// A one-shot action a toolbar quick action queues for the inference pane, consumed on the
/// pane's next frame — where it has the egui context and its document.  The state itself
/// (the model, the run) still lives on the pane; this is only how the toolbar reaches it.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PendingInfer {
    /// Prompt for a model (toolbar "Load model…").
    PickModel,
    /// Score the recording with the loaded model (toolbar "Re-run last").
    Run,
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
    /// A toolbar-queued action to run on the next frame (see [`PendingInfer`]).
    pub pending: Option<PendingInfer>,
}

impl InferView {
    pub(crate) fn new(doc: DocId) -> Self {
        Self { doc, model: None, job: None, error: None, pending: None }
    }

    /// Open the model picker — the toolbar "Load model…" action; mirrors the pane's own
    /// Load button so both paths behave identically.
    pub(crate) fn pick_model_dialog(&mut self) { pick_model(self); }

    /// Work units done and total, or `None` before the worker has reported a total (it is
    /// not known until the recording has been baked and tensorized).
    pub(crate) fn progress(&self) -> Option<(usize, usize)> {
        use std::sync::atomic::Ordering::Relaxed;
        let p = &self.job.as_ref()?.progress;
        let total = p.total.load(Relaxed);
        (total > 0).then(|| (p.done.load(Relaxed), total))
    }

    /// The worker's current [`Phase`], or `None` when no run is in flight.
    pub(crate) fn phase(&self) -> Option<Phase> {
        Some(self.job.as_ref()?.progress.phase())
    }

    /// Live scoring throughput and estimated time remaining, or `None` until scoring has
    /// begun and produced at least one window in a non-zero span of time.
    pub(crate) fn run_stats(&self) -> Option<RunStats> {
        use std::sync::atomic::Ordering::Relaxed;
        let p = &self.job.as_ref()?.progress;
        let started = p.score_started_ms.load(Relaxed);
        if started == u64::MAX { return None; }                 // scoring hasn't started
        let secs = p.elapsed_ms.load(Relaxed).saturating_sub(started) as f32 / 1000.0;
        let done = p.done.load(Relaxed);
        if secs <= 0.0 || done == 0 { return None; }            // no rate yet
        let rate  = done as f32 / secs;
        let total = p.total.load(Relaxed);
        let eta_s = (rate > 0.0 && total >= done).then(|| (total - done) as f32 / rate);
        Some(RunStats { windows_per_s: rate, eta_s })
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

/// Below this winning-class probability a prediction is flagged low-confidence in the
/// timeline — the model was unsure, and that is worth surfacing rather than smoothing over.
const CONF_THRESH: f32 = 0.75;

/// Render the pane.  Returns `true` when the user asked to start a run.
///
/// The pane is an **instrument rack**: a stack of non-foldable modules (MODEL, CONTRACT,
/// RUN, RESULT), each with a status LED, mirroring the DSP tools panel's visual language.
/// The RUN module animates the worker's phases live; the RESULT module leads with a
/// **stacked timeline hero** — a recording lane, a stepped hypnogram, and a confidence area
/// on one shared time axis — so a result reads as a prediction *over this recording*.
///
/// `overview` is the document's whole-file signal overview, drawn (real, never synthetic) as
/// the recording lane; `None` while it is still building, in which case the lane is omitted.
pub(crate) fn render_infer(
    ui:   &mut egui::Ui,
    view: &mut InferView,
    ctx:  &InferContext,
    predictions: Option<&DocPredictions>,
    overview:    Option<&crate::data::PlotCache>,
) -> bool {
    let mut run_requested = false;

    egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
        ui.spacing_mut().item_spacing.y = theme::space::SM;

        // Target recording — a small caption sitting above the rack.
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new(icon::WAVEFORM).size(theme::text::SMALL)
                         .color(theme::text_faint()));
            ui.label(egui::RichText::new(&ctx.file_name).size(theme::text::SMALL)
                         .color(theme::text_faint()));
        });

        // ── MODEL ─────────────────────────────────────────────────────────────────
        // The *manifest* is what is picked: it names the model's graphs and describes the
        // contract.  Only a v1 manifest, which has no field for a filename, prompts for an
        // `.onnx` as well.
        let model_status = if view.model.is_some() { StageStatus::On } else { StageStatus::Off };
        module(ui, icon::BRAIN, "MODEL", model_status, |ui| {
            // Name on the left, the pick button pinned right.
            ui.horizontal(|ui| {
                let name = view.model.as_ref().map(|m| m.manifest.name.clone());
                ui.label(egui::RichText::new(name.as_deref().unwrap_or("No model loaded"))
                             .size(theme::text::BODY + 1.0).strong()
                             .color(if name.is_some() { theme::text_primary() } else { theme::text_faint() }));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let label = if view.model.is_some() { "Change…" } else { "Load…" };
                    if ui.button(label)
                         .on_hover_text("Choose a model manifest (.json); it names the graphs beside it")
                         .clicked()
                    {
                        pick_model(view);
                    }
                });
            });
            if let Some(loaded) = &view.model {
                ui.horizontal(|ui| {
                    badge(ui, &format!("v{}", loaded.manifest.version));
                    let n = loaded.manifest.output.labels.len();
                    if n > 0 { badge(ui, &format!("{n} classes")); }
                    let stages = loaded.manifest.stages.len();
                    if stages > 0 { badge(ui, &format!("{stages}-stage pipeline")); }
                });
                let name = |p: &std::path::Path| p.file_name().and_then(|s| s.to_str())
                                                  .unwrap_or("?").to_string();
                // A v2 manifest names its own graphs, so there is only one file to show.
                let files = match &loaded.graph {
                    Some(g) => format!("{}  ·  {}", name(&loaded.path), name(g)),
                    None    => name(&loaded.path),
                };
                ui.label(egui::RichText::new(files).size(theme::text::TICK)
                             .color(theme::text_faint()).family(egui::FontFamily::Monospace));
            }
        });

        // Picked *after* the MODEL module so choosing a model this frame shows its contract
        // immediately.
        let manifest = view.model.as_ref().map(|m| m.manifest.clone());

        // ── CONTRACT ──────────────────────────────────────────────────────────────
        if let Some(m) = &manifest {
            module(ui, icon::SLIDERS_HORIZONTAL, "CONTRACT", StageStatus::Off, |ui| {
                // A spec sheet: the load-bearing numbers as a key/value grid.
                let grain = m.output.span_s.unwrap_or(m.input.window_s);
                egui::Frame::none()
                    .fill(theme::control())
                    .stroke(egui::Stroke::new(theme::BORDER_W, theme::border()))
                    .rounding(theme::RADIUS)
                    .inner_margin(egui::Margin::symmetric(10.0, 8.0))
                    .show(ui, |ui| {
                        let col_w = ((ui.available_width() - theme::space::LG) / 2.0).max(60.0);
                        egui::Grid::new(ui.id().with("infer_contract")).num_columns(2)
                            .spacing([theme::space::LG, theme::space::SM])
                            .min_col_width(col_w)
                            .show(ui, |ui| {
                                spec_cell(ui, "Sample rate", &format!("{} Hz", m.input.sfreq_hz));
                                spec_cell(ui, "Grain",       &format!("1 / {grain} s"));
                                ui.end_row();
                                spec_cell(ui, "Window", &format!("{} s", m.input.window_s));
                                spec_cell(ui, "Hop",    &format!("{} s", m.input.hop_s));
                                ui.end_row();
                            });
                    });
                // Channel groups as chips.
                ui.add_space(theme::space::SM);
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(theme::space::SM, theme::space::SM);
                    for g in &m.groups {
                        // A dynamic group has no declared width — it takes whatever the
                        // recording offers — so "all" rather than an invented number.
                        let count = g.count.map_or_else(|| "all".to_string(), |n| n.to_string());
                        badge(ui, &format!("{count} × {}", g.name));
                    }
                });
                // Footnotes: patching and the reference-matching resample.
                let mut notes = Vec::new();
                if let Some(pt) = m.input.patch { notes.push(format!("{} s patches", pt.len_s)); }
                if m.input.resample == crate::dsp::ResampleMethod::Linear {
                    notes.push("linear resampling (matches the reference)".into());
                }
                if !notes.is_empty() {
                    ui.label(egui::RichText::new(notes.join("  ·  "))
                                 .size(theme::text::TICK).color(theme::text_faint()));
                }
            });
        }

        // ── RUN ───────────────────────────────────────────────────────────────────
        let run_status = if view.job.is_some() { StageStatus::Busy }
                         else if predictions.is_some() { StageStatus::On }
                         else { StageStatus::Off };
        module(ui, icon::PLAY, "RUN", run_status, |ui| {
            // Pipeline flow: the live phase while running, all-done once a result exists.
            let pipe_phase = if view.job.is_some() { view.phase() }
                             else if predictions.is_some() { Some(Phase::Done) }
                             else { None };
            pipeline_row(ui, pipe_phase);
            ui.add_space(theme::space::SM);

            if view.job.is_some() {
                match view.progress() {
                    Some((done, total)) => {
                        let frac = if total > 0 { done as f32 / total as f32 } else { 0.0 };
                        ui.add(egui::ProgressBar::new(frac)
                                   .text(format!("{done} / {total} windows")));
                        // Live throughput / ETA, once scoring has produced a rate.
                        if let Some(s) = view.run_stats() {
                            ui.horizontal(|ui| {
                                ui.label(egui::RichText::new(format!("{:.0} win/s", s.windows_per_s))
                                             .num().size(theme::text::TICK).color(theme::text_muted()));
                                if let Some(eta) = s.eta_s {
                                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                        ui.label(egui::RichText::new(format!("ETA {}", fmt_eta(eta)))
                                                     .num().size(theme::text::TICK).color(theme::text_faint()));
                                    });
                                }
                            });
                        }
                    }
                    // Baking + tensorizing off-thread; the work total is not known until the
                    // recording has been windowed.  The phase LEDs above carry the state.
                    None => { ui.add(egui::ProgressBar::new(0.0).text("preparing…")); }
                }
            } else {
                // A finished result shows its run time; the button re-runs.
                if let Some(p) = predictions {
                    if p.elapsed > std::time::Duration::ZERO {
                        ui.label(egui::RichText::new(format!("Completed in {}", fmt_dur(p.elapsed)))
                                     .size(theme::text::TICK).color(theme::success()));
                    }
                }
                let enabled = manifest.is_some() && ctx.can_run && cfg!(feature = "onnx");
                let label = if predictions.is_some() { "Re-run" } else { "Run" };
                if ui.add_enabled(enabled, egui::Button::new(label)).clicked() {
                    run_requested = true;
                }
                if !cfg!(feature = "onnx") {
                    ui.label(egui::RichText::new(
                        "Built without ONNX support — rebuild with the `onnx` feature to run models.")
                        .size(theme::text::TICK).color(theme::warn()));
                } else if !ctx.can_run {
                    ui.label(egui::RichText::new("This document has no file to score.")
                                 .size(theme::text::TICK).color(theme::text_faint()));
                }
            }
        });

        if let Some(e) = &view.error {
            ui.add_space(theme::space::XS);
            ui.label(egui::RichText::new(e).size(theme::text::TICK).color(theme::error()));
        }

        // ── RESULT ────────────────────────────────────────────────────────────────
        if let Some(p) = predictions {
            // **Name the model that produced this.**  A result outlives the selection above
            // it — switching models leaves the last run on the document — so the title
            // carries its own provenance.
            let title = format!("RESULT · {}", p.model);
            module(ui, icon::CHART_BAR, &title, StageStatus::On, |ui| {
                if manifest.as_ref().is_none_or(|m| m.name != p.model) {
                    ui.label(egui::RichText::new(
                        "This result is from a previous run, not the model loaded above.")
                        .size(theme::text::TICK).color(theme::warn()));
                    ui.add_space(theme::space::XS);
                }

                // Timeline hero: recording · stepped hypnogram · confidence, hover to inspect.
                ui.label(egui::RichText::new("Prediction timeline — hover to inspect")
                             .size(theme::text::TICK).color(theme::text_faint()));
                ui.add_space(theme::space::XS);
                draw_timeline(ui, p, overview);

                // Stage distribution as meter bars: swatch · name · bar · share of time.
                ui.add_space(theme::space::MD);
                let mix = p.raw.class_mix();
                for (i, label) in p.raw.labels.iter().enumerate() {
                    dist_bar(ui, label, theme::categorical(i), mix.get(i).copied().unwrap_or(0.0));
                }

                // KPI tiles — the run's headline numbers, no longer a loose text line.
                ui.add_space(theme::space::MD);
                let mut tiles: Vec<(String, &str)> = vec![
                    (p.raw.len().to_string(),                     "Predictions"),
                    (p.spans.len().to_string(),                   "Spans"),
                    (format!("{:.2}", p.raw.mean_score()),        "Mean conf."),
                ];
                if p.elapsed > std::time::Duration::ZERO {
                    let secs = p.elapsed.as_secs_f32();
                    let rate = if secs > 0.0 { p.windows as f32 / secs } else { 0.0 };
                    tiles.push((fmt_dur(p.elapsed), "Runtime"));
                    tiles.push((format!("{rate:.0}"), "Win/s"));
                }
                stat_tiles(ui, &tiles);

                // Adaptations — what the contract had to bend to fit this recording.
                if !p.adaptations.is_empty() {
                    ui.add_space(theme::space::MD);
                    adapt_callout(ui, &p.adaptations);
                }
            });
        }
    });

    run_requested
}

/// One non-foldable instrument module: an accent glyph + caps title with a right-aligned
/// status LED and a hairline rule, then its body.  The inference pane's answer to the DSP
/// tools panel's foldable `section` — same visual family, but nothing here collapses.
fn module(ui: &mut egui::Ui, glyph: &str, title: &str, status: StageStatus,
          body: impl FnOnce(&mut egui::Ui)) {
    ui.add_space(theme::space::LG);        // clear separation between modules
    module_header(ui, glyph, title, status);
    ui.add_space(theme::space::MD);        // header rule → body
    body(ui);
    ui.add_space(theme::space::XS);
}

/// Paint a module header: `glyph  TITLE` on the left (accent glyph, muted caps), a status
/// LED at the right edge, and a hairline beneath separating it from the body.
fn module_header(ui: &mut egui::Ui, glyph: &str, title: &str, status: StageStatus) {
    let w = ui.available_width();
    let (rect, _) = ui.allocate_exact_size(egui::vec2(w, 21.0), egui::Sense::hover());
    let font_g = egui::FontId::proportional(theme::text::BODY);
    let font_t = egui::FontId::proportional(theme::text::SMALL);
    let gw = ui.fonts(|f| f.layout_no_wrap(glyph.to_owned(), font_g.clone(), theme::accent()).size().x);

    let cy = rect.center().y;
    let p = ui.painter();
    let mut x = rect.left();
    p.text(egui::pos2(x, cy), egui::Align2::LEFT_CENTER, glyph, font_g, theme::accent());
    x += gw + 6.0;
    p.text(egui::pos2(x, cy), egui::Align2::LEFT_CENTER, title, font_t, theme::text_muted());

    // Status LED, right-aligned.
    let c = egui::pos2(rect.right() - 3.0, cy);
    let col = status.color();
    if status != StageStatus::Off { p.circle_filled(c, 5.5, col.gamma_multiply(0.30)); }
    p.circle_filled(c, 3.2, col);
    p.circle_stroke(c, 3.2, egui::Stroke::new(1.0, col.gamma_multiply(0.6)));

    // Hairline under the header.
    let y = (rect.bottom() - 1.0).round();
    p.line_segment([egui::pos2(rect.left(), y), egui::pos2(rect.right(), y)],
                   egui::Stroke::new(theme::BORDER_W, theme::border()));
}

/// A small rounded chip — a version tag, a class count — laid out at the cursor.
fn badge(ui: &mut egui::Ui, text: &str) {
    let font   = egui::FontId::proportional(theme::text::SMALL);
    let galley = ui.fonts(|f| f.layout_no_wrap(text.to_owned(), font, theme::text_muted()));
    let pad    = egui::vec2(5.0, 2.0);
    let (rect, _) = ui.allocate_exact_size(galley.size() + pad * 2.0, egui::Sense::hover());
    let p = ui.painter();
    p.rect_filled(rect, 3.0, theme::control());
    p.rect_stroke(rect, 3.0, egui::Stroke::new(theme::BORDER_W, theme::border()));
    p.galley(rect.min + pad, galley, theme::text_muted());
}

/// This phase's status relative to where the run currently is: passed phases read `On`, the
/// running one `Busy`, and phases still ahead `Off`.  `Done` lights them all.
fn phase_status(current: Option<Phase>, ph: Phase) -> StageStatus {
    match current {
        None                                  => StageStatus::Off,
        Some(Phase::Done)                     => StageStatus::On,
        Some(cur) if ph == cur                => StageStatus::Busy,
        Some(cur) if ph.as_u8() < cur.as_u8() => StageStatus::On,
        Some(_)                               => StageStatus::Off,
    }
}

/// The run pipeline as a connected row of LED nodes: `bake → tensorize → load → score`, with
/// connectors that fill accent as the run advances.  One custom-painted line so the flow
/// reads as a pipeline rather than four loose chips.
fn pipeline_row(ui: &mut egui::Ui, current: Option<Phase>) {
    let font = egui::FontId::proportional(theme::text::SMALL);
    let lw: Vec<f32> = Phase::WORKING.iter()
        .map(|ph| ui.fonts(|f| f.layout_no_wrap(ph.label().to_owned(), font.clone(), theme::text_muted()).size().x))
        .collect();
    let (led_w, gap) = (12.0_f32, 4.0_f32);
    let node_w: Vec<f32> = lw.iter().map(|l| led_w + gap + l).collect();
    let nodes_sum: f32 = node_w.iter().sum();

    let w = ui.available_width();
    let conn = ((w - nodes_sum) / (Phase::WORKING.len() - 1) as f32).clamp(6.0, 44.0);
    let (rect, _) = ui.allocate_exact_size(egui::vec2(w, 16.0), egui::Sense::hover());
    let cy = rect.center().y;
    let p = ui.painter();

    let mut x = rect.left();
    for (i, &ph) in Phase::WORKING.iter().enumerate() {
        let status = phase_status(current, ph);
        // LED dot.
        let led = egui::pos2(x + led_w / 2.0, cy);
        let col = status.color();
        if status != StageStatus::Off { p.circle_filled(led, 5.5, col.gamma_multiply(0.30)); }
        p.circle_filled(led, 3.2, col);
        p.circle_stroke(led, 3.2, egui::Stroke::new(1.0, col.gamma_multiply(0.6)));
        // Label.
        let text_col = match status {
            StageStatus::Busy => theme::warn(),
            StageStatus::On   => theme::text_muted(),
            StageStatus::Off  => theme::text_faint(),
        };
        p.text(egui::pos2(x + led_w + gap, cy), egui::Align2::LEFT_CENTER, ph.label(), font.clone(), text_col);
        x += node_w[i];
        // Connector to the next node — accent once this node is behind us.
        if i < Phase::WORKING.len() - 1 {
            let done = status == StageStatus::On;
            let y = cy.round();
            p.line_segment([egui::pos2(x, y), egui::pos2(x + conn, y)],
                           egui::Stroke::new(2.0, if done { theme::accent() } else { theme::border() }));
            x += conn;
        }
    }
}

/// A colour at an explicit alpha — for the translucent fills the painter overlays over the
/// surface (the confidence area, the low-confidence wash).
fn alpha(c: egui::Color32, a: u8) -> egui::Color32 {
    egui::Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), a)
}

/// The timeline hero: three lanes on one shared time axis — a real **recording** preview
/// (from the overview, or nothing), a **stepped hypnogram** with a lane per class, and a
/// **confidence area** flagging where the model was unsure.  Hovering reports the epoch under
/// the pointer.  Purely a painter over data the result (and overview) already hold.
fn draw_timeline(ui: &mut egui::Ui, p: &DocPredictions, overview: Option<&crate::data::PlotCache>) {
    let items = &p.raw.items;
    if items.is_empty() { return; }
    let labels = &p.raw.labels;
    let rows = labels.len().max(1);
    let t0 = items.first().map_or(0.0, |i| i.start_s);
    let t1 = items.last().map_or(t0 + 1.0, |i| i.end_s);
    let span = (t1 - t0).max(1e-9);

    // Recording channels to preview — real overview data only, never a synthetic trace.
    let rec_chs: Vec<usize> = overview
        .filter(|o| o.n_points() > 0 && o.n_channels > 0)
        .map(|o| (0..o.n_channels.min(3)).collect())
        .unwrap_or_default();
    let show_rec = !rec_chs.is_empty();

    // ── geometry ──
    let w = ui.available_width();
    let (pad_l, pad_r) = (46.0_f32, 8.0_f32);
    let rec_h   = if show_rec { 40.0 } else { 0.0 };
    let gap_rec = if show_rec { 12.0 } else { 0.0 };
    let row_h = 24.0_f32;
    let hyp_h = rows as f32 * row_h;
    let (gap_hc, conf_h, axis_h) = (14.0_f32, 60.0_f32, 16.0_f32);
    let total_h = rec_h + gap_rec + hyp_h + gap_hc + conf_h + axis_h;

    let (rect, resp) = ui.allocate_exact_size(egui::vec2(w, total_h), egui::Sense::hover());
    let plot_l = rect.left() + pad_l;
    let plot_r = rect.right() - pad_r;
    let plot_w = (plot_r - plot_l).max(1.0);
    let x_at = |t: f64| plot_l + ((t - t0) / span * plot_w as f64) as f32;

    let rec_top  = rect.top();
    let hyp_top  = rec_top + rec_h + gap_rec;
    let row_y    = |r: usize| hyp_top + r as f32 * row_h + row_h / 2.0;
    let hyp_bot  = hyp_top + hyp_h;
    let conf_top = hyp_bot + gap_hc;
    let conf_bot = conf_top + conf_h;
    let c_at     = |v: f32| conf_bot - v.clamp(0.0, 1.0) * conf_h;
    let axis_y   = conf_bot + 2.0;

    let font_lbl = egui::FontId::new(theme::text::TICK - 1.0, egui::FontFamily::Monospace);
    let p_ = ui.painter();

    // ── shared time gridlines + axis ──
    let ticks = time_ticks(t0, t1);
    let grid_top = if show_rec { rec_top } else { hyp_top };
    for (t, _) in &ticks {
        let x = x_at(*t).round() + 0.5;
        p_.line_segment([egui::pos2(x, grid_top), egui::pos2(x, conf_bot)],
                        egui::Stroke::new(1.0, theme::grid()));
    }

    // ── recording lane (real overview envelope) ──
    if let Some(o) = overview.filter(|_| show_rec) {
        let per_h = rec_h / rec_chs.len() as f32;
        for (slot, &ch) in rec_chs.iter().enumerate() {
            let yc = rec_top + per_h * (slot as f32 + 0.5);
            let name = o.channel_names.get(ch).map(String::as_str).unwrap_or("?");
            p_.text(egui::pos2(rect.left() + pad_l - 8.0, yc), egui::Align2::RIGHT_CENTER,
                    name, font_lbl.clone(), theme::text_faint());
            draw_overview_channel(p_, o, ch, plot_l, plot_w, yc, per_h * 0.42);
        }
    }

    // ── hypnogram: a lane per class + a stepped colour profile ──
    for r in 0..rows {
        let yc = row_y(r);
        p_.line_segment([egui::pos2(plot_l, yc.round() + 0.5), egui::pos2(plot_r, yc.round() + 0.5)],
                        egui::Stroke::new(1.0, theme::grid()));
        p_.rect_filled(egui::Rect::from_min_size(egui::pos2(rect.left() + 6.0, yc - 3.0),
                                                 egui::vec2(6.0, 6.0)), 1.0, theme::categorical(r));
        p_.text(egui::pos2(rect.left() + pad_l - 8.0, yc), egui::Align2::RIGHT_CENTER,
                labels.get(r).map(String::as_str).unwrap_or("?"), font_lbl.clone(), theme::text_muted());
    }
    let mut prev: Option<(f32, usize)> = None;                 // (segment end x, class row)
    for (sp, _l) in &p.spans {
        if sp.class >= rows { continue; }
        let y = row_y(sp.class);
        let (l, r) = (x_at(sp.start_s.max(t0)), x_at(sp.end_s.min(t1)));
        if r <= l { continue; }
        p_.line_segment([egui::pos2(l, y), egui::pos2(r, y)],
                        egui::Stroke::new(3.0, theme::categorical(sp.class)));
        if let Some((xr, prow)) = prev {
            if prow != sp.class {                              // riser between stages
                p_.line_segment([egui::pos2(xr, row_y(prow)), egui::pos2(xr, y)],
                                egui::Stroke::new(1.5, alpha(theme::text_muted(), 120)));
            }
        }
        prev = Some((r, sp.class));
    }

    // ── confidence: y-axis, area, low-confidence wash, threshold + mean ──
    for v in [0.0_f32, 0.5, 1.0] {
        let y = c_at(v);
        p_.line_segment([egui::pos2(plot_l, y.round() + 0.5), egui::pos2(plot_r, y.round() + 0.5)],
                        egui::Stroke::new(1.0, theme::grid()));
        let lbl = if v == 1.0 { "1.0" } else if v == 0.0 { "0" } else { "0.5" };
        p_.text(egui::pos2(rect.left() + pad_l - 8.0, y), egui::Align2::RIGHT_CENTER,
                lbl, font_lbl.clone(), theme::text_faint());
    }
    p_.text(egui::pos2(plot_l, conf_top - 2.0), egui::Align2::LEFT_BOTTOM,
            "confidence", font_lbl.clone(), theme::text_faint());

    // Per-pixel-column mean score, forward-filled so a sparse track still reads as an area.
    let cols = plot_w.floor().max(1.0) as usize;
    let mut vals = vec![f32::NAN; cols];
    let mut cnt  = vec![0u32; cols];
    for it in items {
        let mid = (it.start_s + it.end_s) * 0.5;
        let ci = ((mid - t0) / span * (cols as f64 - 1.0)).clamp(0.0, cols as f64 - 1.0) as usize;
        vals[ci] = if vals[ci].is_nan() { it.score } else { vals[ci] + it.score };
        cnt[ci] += 1;
    }
    let mut last = vals.iter().copied().zip(&cnt).find(|(_, &n)| n > 0).map_or(0.0, |(v, &n)| v / n as f32);
    for c in 0..cols {
        if cnt[c] > 0 { vals[c] /= cnt[c] as f32; last = vals[c]; } else { vals[c] = last; }
    }
    let teal = alpha(theme::trace(), 40);
    let wash = alpha(theme::warn(), 90);
    for (c, &v) in vals.iter().enumerate() {
        let x = plot_l + c as f32;
        let cell = egui::Rect::from_min_max(egui::pos2(x, c_at(v)), egui::pos2(x + 1.0, conf_bot));
        p_.rect_filled(cell, 0.0, teal);
        if v < CONF_THRESH { p_.rect_filled(cell, 0.0, wash); }
    }
    let curve: Vec<egui::Pos2> = vals.iter().enumerate()
        .map(|(c, &v)| egui::pos2(plot_l + c as f32, c_at(v))).collect();
    p_.add(egui::Shape::line(curve, egui::Stroke::new(1.4, theme::trace())));
    // Threshold (amber) and mean (muted) reference lines.
    p_.line_segment([egui::pos2(plot_l, c_at(CONF_THRESH)), egui::pos2(plot_r, c_at(CONF_THRESH))],
                    egui::Stroke::new(1.0, alpha(theme::warn(), 130)));
    let mean = p.raw.mean_score();
    p_.line_segment([egui::pos2(plot_l, c_at(mean)), egui::pos2(plot_r, c_at(mean))],
                    egui::Stroke::new(1.0, alpha(theme::text_muted(), 150)));
    p_.text(egui::pos2(plot_r - 1.0, c_at(mean) - 3.0), egui::Align2::RIGHT_BOTTOM,
            format!("x̄ {mean:.2}"), font_lbl.clone(), theme::text_muted());

    // ── hover cursor + tooltip ──
    if let Some(pos) = resp.hover_pos() {
        if pos.x >= plot_l && pos.x <= plot_r {
            let t = t0 + (pos.x - plot_l) as f64 / plot_w as f64 * span;
            let idx = items.partition_point(|it| it.end_s <= t).min(items.len() - 1);
            let it = &items[idx];
            let cx = x_at((it.start_s + it.end_s) * 0.5).round();
            p_.line_segment([egui::pos2(cx, grid_top), egui::pos2(cx, conf_bot)],
                            egui::Stroke::new(1.0, alpha(theme::accent(), 160)));
            let marker = |c: egui::Pos2, col: egui::Color32, r: f32| {
                p_.circle_filled(c, r, col);
                p_.circle_stroke(c, r, egui::Stroke::new(1.5, theme::surface()));
            };
            if it.class < rows { marker(egui::pos2(cx, row_y(it.class)), theme::categorical(it.class), 4.0); }
            marker(egui::pos2(cx, c_at(it.score)), theme::trace(), 3.2);
            draw_tooltip(p_, rect, cx, idx, it, labels);
        }
    }

    // ── time axis labels ──
    p_.line_segment([egui::pos2(plot_l, axis_y + 0.5), egui::pos2(plot_r, axis_y + 0.5)],
                    egui::Stroke::new(1.0, theme::border()));
    for (t, lbl) in &ticks {
        p_.text(egui::pos2(x_at(*t), axis_y + 3.0), egui::Align2::CENTER_TOP,
                lbl, font_lbl.clone(), theme::text_faint());
    }
}

/// Draw one overview channel as a per-column min/max envelope, scaled to fit `half_h` about
/// `yc` from its robust range.  Maps the decimated points across the plot by index (the
/// overview spans the same recording the predictions do).
fn draw_overview_channel(p: &egui::Painter, o: &crate::data::PlotCache, ch: usize,
                         x0: f32, w: f32, yc: f32, half_h: f32) {
    let trace = match o.trace(ch) { Some(t) if !t.is_empty() => t, _ => return };
    let np = trace.len();
    let range = o.ch_range.get(ch).copied().filter(|r| *r > 0.0).unwrap_or_else(|| {
        let (mn, mx) = trace.iter().fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
        ((mx - mn).max(1e-6)) as f64
    });
    let scale = half_h as f64 / (range * 0.5).max(1e-9);
    let cols = w.floor().max(1.0) as usize;
    let col = alpha(theme::text_faint(), 120);
    for c in 0..cols {
        let a = c * np / cols;
        let b = ((c + 1) * np / cols).clamp(a + 1, np);
        let (mut mn, mut mx) = (f32::MAX, f32::MIN);
        for &v in &trace[a..b] { mn = mn.min(v); mx = mx.max(v); }
        if mn > mx { continue; }
        let x = x0 + c as f32;
        let y_lo = (yc - (mn as f64 * scale) as f32).clamp(yc - half_h, yc + half_h);
        let y_hi = (yc - (mx as f64 * scale) as f32).clamp(yc - half_h, yc + half_h);
        p.line_segment([egui::pos2(x, y_lo), egui::pos2(x, y_hi)], egui::Stroke::new(1.0, col));
    }
}

/// Paint the hover tooltip near cursor `cx`: the epoch's clock time, its class (with swatch),
/// and its confidence (amber + "unsure" below the threshold).  Clamped inside `area`.
fn draw_tooltip(p: &egui::Painter, area: egui::Rect, cx: f32, idx: usize,
                it: &Prediction, labels: &[String]) {
    let font = egui::FontId::proportional(theme::text::TICK);
    let low  = it.score < CONF_THRESH;
    let stage = labels.get(it.class).map(String::as_str).unwrap_or("?");
    let conf_col = if low { theme::warn() } else { theme::text_primary() };
    let g_time  = p.layout_no_wrap(format!("{} · epoch {}", fmt_clock(it.start_s), idx + 1),
                                   font.clone(), theme::text_primary());
    let g_stage = p.layout_no_wrap(stage.to_string(), font.clone(), theme::text_muted());
    let g_conf  = p.layout_no_wrap(format!("{:.0}%{}", it.score * 100.0, if low { "  unsure" } else { "" }),
                                   font.clone(), conf_col);

    let (pad, dot, gap) = (egui::vec2(8.0, 6.0), 8.0_f32, 4.0_f32);
    let lh = g_time.size().y;
    let cw = g_time.size().x.max(dot + 5.0 + g_stage.size().x).max(g_conf.size().x);
    let box_w = cw + pad.x * 2.0;
    let box_h = lh * 3.0 + gap * 2.0 + pad.y * 2.0;
    let bx = (cx - box_w / 2.0).clamp(area.left(), (area.right() - box_w).max(area.left()));
    let brect = egui::Rect::from_min_size(egui::pos2(bx, area.top()), egui::vec2(box_w, box_h));
    p.rect_filled(brect, theme::RADIUS, theme::panel());
    p.rect_stroke(brect, theme::RADIUS, egui::Stroke::new(theme::BORDER_W, theme::border_strong()));

    let mut y = area.top() + pad.y;
    p.galley(egui::pos2(bx + pad.x, y), g_time, theme::text_primary());
    y += lh + gap;
    p.rect_filled(egui::Rect::from_min_size(egui::pos2(bx + pad.x, y + lh / 2.0 - 3.0),
                                            egui::vec2(6.0, 6.0)), 1.0, theme::categorical(it.class));
    p.galley(egui::pos2(bx + pad.x + dot + 5.0, y), g_stage, theme::text_muted());
    y += lh + gap;
    p.galley(egui::pos2(bx + pad.x, y), g_conf, conf_col);
}

/// Even time-axis ticks over `[t0, t1]` — a step off a ladder so there are ~4–8, labelled in
/// hours for a long recording and minutes for a short one.
fn time_ticks(t0: f64, t1: f64) -> Vec<(f64, String)> {
    const LADDER: [f64; 8] = [60.0, 300.0, 600.0, 900.0, 1800.0, 3600.0, 7200.0, 14400.0];
    let span = (t1 - t0).max(1e-9);
    let step = LADDER.iter().copied().find(|&s| span / s <= 8.0).unwrap_or(14400.0);
    let mut out = Vec::new();
    let mut t = (t0 / step).ceil() * step;
    while t <= t1 + 1e-6 {
        out.push((t, fmt_tick(t, step)));
        t += step;
    }
    if out.is_empty() { out.push((t0, fmt_tick(t0, step))); }
    out
}

/// A tick label: whole hours (`3h`) for hour-scale steps, else minutes (`5m` / `5:30`).
fn fmt_tick(t: f64, step: f64) -> String {
    let s = t.max(0.0) as u64;
    if step >= 3600.0 { format!("{}h", s / 3600) }
    else {
        let (m, sec) = (s / 60, s % 60);
        if sec == 0 { format!("{m}m") } else { format!("{m}:{sec:02}") }
    }
}

/// Wall-clock `h:mm:ss` (or `m:ss` under an hour) for a time offset in seconds.
fn fmt_clock(secs: f64) -> String {
    let s = secs.max(0.0) as u64;
    let (h, m, sec) = (s / 3600, (s % 3600) / 60, s % 60);
    if h > 0 { format!("{h}:{m:02}:{sec:02}") } else { format!("{m}:{sec:02}") }
}

/// One CONTRACT spec cell: an uppercase caption over its monospace value.
fn spec_cell(ui: &mut egui::Ui, key: &str, val: &str) {
    ui.vertical(|ui| {
        ui.spacing_mut().item_spacing.y = 1.0;
        ui.label(egui::RichText::new(key.to_uppercase()).size(theme::text::SMALL - 1.0)
                     .color(theme::text_faint()));
        ui.label(egui::RichText::new(val).num().size(theme::text::BODY));
    });
}

/// One stage-distribution meter row: swatch · name · proportional bar · share of time.
fn dist_bar(ui: &mut egui::Ui, label: &str, color: egui::Color32, frac: f32) {
    ui.horizontal(|ui| {
        let (sw, _) = ui.allocate_exact_size(egui::vec2(11.0, 11.0), egui::Sense::hover());
        ui.painter().rect_filled(sw, 2.0, color);
        ui.add_sized([44.0, 12.0],
                     egui::Label::new(egui::RichText::new(label).size(theme::text::TICK)).truncate());
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.add_sized([36.0, 12.0], egui::Label::new(
                egui::RichText::new(format!("{:.0}%", frac * 100.0)).num()
                    .size(theme::text::TICK).color(theme::text_muted())));
            let tw = ui.available_width().max(8.0);
            let (tr, _) = ui.allocate_exact_size(egui::vec2(tw, 8.0), egui::Sense::hover());
            let p = ui.painter();
            p.rect_filled(tr, 4.0, theme::control());
            let fw = (tw * frac.clamp(0.0, 1.0)).max(0.0);
            p.rect_filled(egui::Rect::from_min_size(tr.min, egui::vec2(fw, tr.height())), 4.0, color);
        });
    });
}

/// The run's headline numbers as a wrapping row of bordered tiles.
fn stat_tiles(ui: &mut egui::Ui, tiles: &[(String, &str)]) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(theme::space::SM, theme::space::SM);
        for (val, label) in tiles {
            egui::Frame::none()
                .fill(theme::panel())
                .stroke(egui::Stroke::new(theme::BORDER_W, theme::border()))
                .rounding(theme::RADIUS)
                .inner_margin(egui::Margin::symmetric(9.0, 7.0))
                .show(ui, |ui| {
                    ui.set_min_width(60.0);
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 2.0;
                        ui.label(egui::RichText::new(val).num().size(theme::text::HEADING).strong());
                        ui.label(egui::RichText::new(label.to_uppercase()).size(theme::text::SMALL - 1.0)
                                     .color(theme::text_faint()));
                    });
                });
        }
    });
}

/// The adaptations callout — what the contract had to bend, each on a warn-dotted row.
fn adapt_callout(ui: &mut egui::Ui, adaptations: &[String]) {
    egui::Frame::none()
        .fill(theme::surface())
        .stroke(egui::Stroke::new(theme::BORDER_W, theme::border()))
        .rounding(theme::RADIUS)
        .inner_margin(egui::Margin::symmetric(10.0, 8.0))
        .show(ui, |ui| {
            ui.label(egui::RichText::new("ADAPTATIONS APPLIED").size(theme::text::SMALL - 1.0)
                         .color(theme::text_faint()));
            ui.add_space(theme::space::XS);
            for a in adaptations {
                ui.horizontal(|ui| {
                    let (d, _) = ui.allocate_exact_size(egui::vec2(7.0, 12.0), egui::Sense::hover());
                    ui.painter().circle_filled(d.center(), 3.0, theme::warn());
                    ui.label(egui::RichText::new(a).size(theme::text::TICK));
                });
            }
        });
}

/// `MM:SS` for an ETA in seconds — minutes may exceed 60 for a very long run.
fn fmt_eta(secs: f32) -> String {
    let s = secs.max(0.0).round() as u64;
    format!("{:02}:{:02}", s / 60, s % 60)
}

/// Human run time: sub-minute as seconds to one decimal ("3.2 s"), longer as `M:SS min`.
fn fmt_dur(d: std::time::Duration) -> String {
    let s = d.as_secs_f32();
    if s < 60.0 { format!("{s:.1} s") }
    else { let t = s.round() as u64; format!("{}:{:02} min", t / 60, t % 60) }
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

    // One clock for the whole run; every phase change and tick stamps its elapsed so the UI
    // can derive throughput and ETA without a second timer.
    let started = std::time::Instant::now();
    let stamp = |p: &Progress| p.elapsed_ms.store(started.elapsed().as_millis() as u64, Relaxed);

    let super::document::ExportPlan {
        source, asr_clean, interp, montage, proj, filters, resample_hz, normalize,
    } = plan;

    progress.set_phase(Phase::Bake);
    stamp(progress);
    ctx.request_repaint();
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

    progress.set_phase(Phase::Tensorize);
    stamp(progress);
    ctx.request_repaint();
    let manifest = &model.manifest;
    let compiled = manifest.compile(&rec).map_err(|e| e.to_string())?;
    let adaptations: Vec<String> = compiled.adaptations.iter().map(|a| a.to_string()).collect();
    let input = compiled.run(&rec);

    progress.set_phase(Phase::Load);
    stamp(progress);
    ctx.request_repaint();
    let mut pipeline = load_pipeline(&model)?;

    progress.set_phase(Phase::Score);
    // Origin for throughput: scoring time only, so the loading tail doesn't understate it.
    progress.score_started_ms.store(started.elapsed().as_millis() as u64, Relaxed);
    ctx.request_repaint();
    let mut tick = |done, total| {
        progress.done.store(done, Relaxed);
        progress.total.store(total, Relaxed);
        stamp(progress);
        ctx.request_repaint();
    };
    let preds = pipeline.run(&input, crate::infer::runner::DEFAULT_BATCH, &mut tick)
        .map_err(|e| format!("{e:#}"))?;

    progress.set_phase(Phase::Done);
    Ok(Box::new(DocPredictions::new(
        manifest.name.clone(), preds, adaptations, started.elapsed(), input.n)))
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

#[cfg(test)]
mod tests {
    use super::{fmt_clock, fmt_dur, fmt_eta, time_ticks, Phase};
    use std::time::Duration;

    /// The time axis picks a step giving a handful of ticks and labels them by scale.
    #[test]
    fn time_ticks_scale_to_the_span() {
        // A ~7 h night → hourly ticks, labelled in hours, starting at 0.
        let t = time_ticks(0.0, 7.1 * 3600.0);
        assert!(t.len() >= 7 && t.len() <= 9, "count {}", t.len());
        assert_eq!(t[0], (0.0, "0h".into()));
        assert_eq!(t[1].1, "1h");
        // A 4-minute clip → minute-scale ticks labelled in minutes.
        let s = time_ticks(0.0, 240.0);
        assert!(s.iter().all(|(_, l)| l.ends_with('m') || l.contains(':')), "{s:?}");
        assert!(s.len() <= 8);
        // Never empty, even for a degenerate span.
        assert!(!time_ticks(10.0, 10.0).is_empty());
    }

    /// Clock formatting rolls into hours only when needed.
    #[test]
    fn clock_formats_minutes_then_hours() {
        assert_eq!(fmt_clock(0.0),    "0:00");
        assert_eq!(fmt_clock(95.0),   "1:35");
        assert_eq!(fmt_clock(3725.0), "1:02:05");
        assert_eq!(fmt_clock(-4.0),   "0:00");
    }

    /// ETA reads as `MM:SS`, never negative, and keeps counting minutes past an hour.
    #[test]
    fn eta_formats_as_mm_ss() {
        assert_eq!(fmt_eta(8.0),    "00:08");
        assert_eq!(fmt_eta(95.4),   "01:35");
        assert_eq!(fmt_eta(-3.0),   "00:00");
        assert_eq!(fmt_eta(3600.0), "60:00");
    }

    /// Run time is seconds-with-a-decimal under a minute, `M:SS min` above it.
    #[test]
    fn dur_formats_by_magnitude() {
        assert_eq!(fmt_dur(Duration::from_millis(3200)), "3.2 s");
        assert_eq!(fmt_dur(Duration::from_secs_f32(0.0)), "0.0 s");
        assert_eq!(fmt_dur(Duration::from_secs(95)), "1:35 min");
    }

    /// The phase encoding round-trips through its `u8`, and the working phases are strictly
    /// ordered before `Done` — the ordering `phase_row` relies on to light past phases.
    #[test]
    fn phase_encoding_round_trips_and_orders() {
        for p in [Phase::Bake, Phase::Tensorize, Phase::Load, Phase::Score, Phase::Done] {
            assert_eq!(Phase::from_u8(p.as_u8()), p);
        }
        assert!(Phase::Bake.as_u8() < Phase::Score.as_u8());
        assert!(Phase::Score.as_u8() < Phase::Done.as_u8());
        assert_eq!(Phase::WORKING.len(), 4);
        assert!(!Phase::WORKING.contains(&Phase::Done));
    }
}
