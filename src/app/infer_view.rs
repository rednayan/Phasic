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
    /// Draw the lane as this class's probability instead of argmax bars.  `None` = bars.
    ///
    /// Chosen when the result arrives rather than left to the user to discover: a track
    /// whose argmax never changes draws as one edge-to-edge bar that states only what the
    /// model *failed* to commit to.  See [`Self::default_track`].
    pub track_class: Option<usize>,
    /// The full per-window result, kept for export.
    pub raw:         Predictions,
    /// What the contract had to bend to fit this recording, already rendered to text.
    pub adaptations: Vec<String>,
    /// Wall-clock time the whole run took (bake → tensorize → load → score), measured on
    /// the worker.  The RESULT module's "it did real work" readout.
    pub elapsed:     std::time::Duration,
    /// How many windows were scored — the numerator of the run's throughput.
    pub windows:     usize,
    /// Seconds spent in each working phase, in [`Phase::WORKING`] order.
    ///
    /// The worker already stamped every transition; keeping the four turns "it took 3.2 s"
    /// into "reading the recording took 1.4 s of it", which is the difference between
    /// knowing a run was slow and knowing what to blame.
    pub phase_secs:  Option<[Option<f32>; 4]>,
    /// Epoch length the track is *displayed* at, in seconds; `0` means the model's own grain.
    ///
    /// A staging model predicting every 5 s produces several thousand steps over a night —
    /// visual hash, and on a granularity nothing else uses.  Clinical scoring is 30 s, so a
    /// recognised staging track defaults there: it is both the legible view and the only one
    /// that can be compared against a technician's.
    pub epoch_s:     f64,
    /// Detector threshold on the positive class, in `[0, 1]`.
    ///
    /// The **user's** to set, not the model's to assume: a head trained on rare positives is
    /// typically well-ranked and badly calibrated, so it can order a recording correctly
    /// while never crossing 0.5.
    pub threshold:   f32,
}

impl DocPredictions {
    /// Built by the inference worker.
    pub(crate) fn new(model: String, raw: Predictions, adaptations: Vec<String>,
                      elapsed: std::time::Duration, windows: usize,
                      phase_secs: Option<[Option<f32>; 4]>) -> Self {
        let spans = raw.merge_runs().into_iter()
            .map(|p| { let l = p.label(&raw.labels).to_string(); (p, l) })
            .collect();
        let track_class = Self::default_track(&raw);
        let epoch_s     = Self::default_epoch(&raw);
        Self { model, spans, track_class, raw, adaptations, elapsed, windows, phase_secs,
               epoch_s, threshold: 0.5 }
    }

    /// The epoch length a fresh result is shown at.
    ///
    /// 30 s for a recognised staging track predicting finer than that; the model's own grain
    /// otherwise.  Aggregating is only meaningful when the classes are sleep stages — a
    /// majority vote over six windows of an arbitrary label set is not obviously the right
    /// summary of them, so nothing else is touched.
    fn default_epoch(raw: &Predictions) -> f64 {
        let grain = raw.items.first().map_or(0.0, |p| p.end_s - p.start_s);
        if crate::infer::sleep::stage_roles(&raw.labels).is_some() && grain > 0.0 && grain < 30.0 {
            30.0
        } else {
            0.0
        }
    }

    /// The track re-gridded to [`Self::epoch_s`] — what every part of the RESULT module
    /// reads, so the picture, the metrics and the export can never disagree.
    pub(crate) fn epochs(&self) -> Vec<crate::infer::sleep::Epoch> {
        crate::infer::sleep::aggregate(&self.raw.items, self.epoch_s)
    }

    /// Which class to plot as a curve, or `None` to draw argmax bars.
    ///
    /// The rule is narrow on purpose: **only** when argmax picked one class for the entire
    /// recording.  A track whose class actually changes is telling the user something and
    /// must keep its bars; a track that never changes is telling them nothing, and the
    /// probabilities underneath are the only remaining signal.  That is not a hypothetical
    /// — a detector trained on rare positives ranks a recording correctly while never
    /// crossing 0.5, so bars show a flat "nothing here" over a perfectly located event.
    ///
    /// Picking the *runner-up* rather than the winner: the winning class is the flat one
    /// (that is what made the track degenerate), so its probability is a near-constant line
    /// near the top.  The class argmax never chose is the one carrying the variation.
    fn default_track(raw: &Predictions) -> Option<usize> {
        raw.runner_up(raw.only_class()?)
    }

    /// Gutter caption for the lane: the model, or `P(class) · model` in curve mode, so a
    /// screenshot of the curve can never be mistaken for a different class's.
    pub(crate) fn lane_label(&self) -> String {
        match self.track_class.and_then(|c| self.raw.labels.get(c)) {
            Some(l) => format!("P({l}) · {}", self.model),
            None    => self.model.clone(),
        }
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
    /// The phase's name **in the user's vocabulary**, for the track's segment labels.
    ///
    /// Not the internal one.  "Bake" is a Phasic term for applying the edit chain to samples
    /// and appears nowhere in the world of someone scoring a recording; "read" says the same
    /// thing from the other side of the screen.  The internal names survive in the code, in
    /// the variants, and in `Progress`.
    pub(crate) fn label(self) -> &'static str {
        match self {
            Phase::Bake => "read", Phase::Tensorize => "prepare", Phase::Load => "load",
            Phase::Score => "score", Phase::Done => "done",
        }
    }

    /// Present participle, for the header's live verdict.
    pub(crate) fn verb(self) -> &'static str {
        match self {
            Phase::Bake => "reading", Phase::Tensorize => "preparing", Phase::Load => "loading",
            Phase::Score => "scoring", Phase::Done => "done",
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
    /// Elapsed in milliseconds when each [`Phase`] was **entered**, indexed by its ordinal
    /// (so slot 4 is `Done`, i.e. the whole run).  `u64::MAX` until a phase is reached.
    ///
    /// This is what turns "it took 3.2 s" into "reading the recording took 1.4 s of it".
    /// The transitions were already being stamped into `elapsed_ms` and thrown away; keeping
    /// them costs four words and is the only way to see which phase to blame.
    pub phase_at_ms: [std::sync::atomic::AtomicU64; 5],
    /// Set by the UI to ask the worker to stop.  Observed between scoring batches (see
    /// [`crate::infer::runner::Pipeline::run`]); the bake and tensorize phases are single
    /// blocking calls with no cancellation point, so a cancel raised during one takes effect
    /// when it ends.  The pane says so rather than pretending the button is instant.
    pub cancel: std::sync::atomic::AtomicBool,
}

impl Default for Progress {
    fn default() -> Self {
        use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize};
        Self {
            done: AtomicUsize::new(0), total: AtomicUsize::new(0),
            phase: AtomicU8::new(0), elapsed_ms: AtomicU64::new(0),
            score_started_ms: AtomicU64::new(u64::MAX),
            phase_at_ms: std::array::from_fn(|_| AtomicU64::new(u64::MAX)),
            cancel: AtomicBool::new(false),
        }
    }
}

impl Progress {
    /// Record the phase the worker just entered, at `elapsed_ms` into the run.
    pub(crate) fn set_phase(&self, p: Phase, elapsed_ms: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        self.phase.store(p.as_u8(), Relaxed);
        self.phase_at_ms[p.as_u8() as usize].store(elapsed_ms, Relaxed);
        self.elapsed_ms.store(elapsed_ms, Relaxed);
    }
    /// The worker's current phase.
    pub(crate) fn phase(&self) -> Phase {
        Phase::from_u8(self.phase.load(std::sync::atomic::Ordering::Relaxed))
    }
    /// Ask the worker to stop at its next cancellation point.
    pub(crate) fn request_cancel(&self) {
        self.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    pub(crate) fn cancelled(&self) -> bool {
        self.cancel.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// How long each working phase took, in seconds — `None` for a phase that was never
    /// reached, or whose successor has not started yet (so its length is not known).
    pub(crate) fn phase_secs(&self) -> [Option<f32>; 4] {
        use std::sync::atomic::Ordering::Relaxed;
        let at = |i: usize| match self.phase_at_ms[i].load(Relaxed) {
            u64::MAX => None,
            v        => Some(v),
        };
        std::array::from_fn(|i| {
            let (start, end) = (at(i)?, at(i + 1)?);
            Some(end.saturating_sub(start) as f32 / 1000.0)
        })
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
    /// `Ok(None)` means the run was cancelled — not a failure, so it carries no message.
    pub rx:       std::sync::mpsc::Receiver<Result<Option<Box<DocPredictions>>, String>>,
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
    /// Display settings the RESULT module changed this frame, applied to the *document's*
    /// result once the pane's borrow of it has ended.
    ///
    /// Routed through the view rather than mutated in place because the setting belongs to
    /// the result (several plot panes may draw one document) while the control lives here —
    /// the same one-shot hand-off [`PendingInfer`] already uses.
    pub epoch_request:     Option<f64>,
    pub threshold_request: Option<f32>,
    /// A time the user clicked in the result, for the plot panes to navigate to.
    pub seek_request:      Option<f64>,
    /// Set when the user asked for the result's bouts to become annotations.
    pub annotate_request:  bool,
    /// The loaded model's contract, compiled against this document **without decoding**.
    ///
    /// Cached because it is recomputed whenever the model or the edit chain changes, not
    /// every frame — and because CONTRACT, RUN and the run itself all read the same verdict,
    /// which is what keeps the button, the channel map and the outcome in agreement.
    pub contract: Option<ContractState>,
    /// Signature of the channel set `contract` was compiled against — see
    /// [`super::document::DryChannels::sig`].  Recompiling only on a change is what keeps a
    /// per-frame verdict affordable.
    pub contract_sig: Option<u64>,
}

/// What a dry compile said about this recording meeting the loaded model's contract.
pub(crate) enum ContractState {
    /// It compiles.  The plan carries the channel map and any adaptations.
    Fits(Box<crate::infer::tensorize::TensorPlan>),
    /// It cannot run, and why — the same message the run would have produced, shown before
    /// the run instead of after it.
    Failed(String),
}

impl ContractState {
    pub(crate) fn plan(&self) -> Option<&crate::infer::tensorize::TensorPlan> {
        match self { Self::Fits(p) => Some(p), Self::Failed(_) => None }
    }
}

impl InferView {
    pub(crate) fn new(doc: DocId) -> Self {
        Self { doc, model: None, job: None, error: None, pending: None,
               epoch_request: None, threshold_request: None,
               seek_request: None, annotate_request: false,
               contract: None, contract_sig: None }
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

    /// Ask the running job to stop at its next cancellation point.
    pub(crate) fn cancel(&self) {
        if let Some(j) = self.job.as_ref() { j.progress.request_cancel(); }
    }
    /// Whether a stop has been requested but the worker has not finished unwinding.
    pub(crate) fn cancelling(&self) -> bool {
        self.job.as_ref().is_some_and(|j| j.progress.cancelled())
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

    /// Collect a finished run, once, for the caller to store on the document.
    ///
    /// Called every frame while a job exists.  A **cancelled** run arrives as `Ok(None)`:
    /// the job is dropped and nothing else happens — no result, and deliberately no error,
    /// because the user stopping something they started is not a failure to report back
    /// to them.
    pub(crate) fn poll(&mut self, ctx: &egui::Context) -> Option<Box<DocPredictions>> {
        let mut finished = None;
        match self.job.take() {
            None => return None,

            Some(job) => match job.rx.try_recv() {
                Ok(Ok(Some(preds))) => finished = Some(preds),
                Ok(Ok(None))        => {}                    // cancelled — nothing to report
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
    /// The channel names a model would see — **after** the edit chain, not the source's own,
    /// so the CONTRACT map names the channels the tensor will actually be built from.
    pub channel_names: Vec<String>,
    /// Recording length in seconds, once a source is loaded.
    pub duration_s: Option<f64>,
    /// How many windows the contract yields over this recording, and how big the tensor
    /// would be in bytes — the forecast RUN states before committing to the allocation.
    pub windows:      Option<usize>,
    pub tensor_bytes: Option<usize>,
    pub tensor_shape: Option<(usize, usize)>,
}


/// How much larger this pane's type runs than the app's shared scale.
///
/// The rack is read, not scanned: a contract verdict, a channel map, a hypnogram legend —
/// all of it is prose-shaped detail the app's `MICRO`/`TICK` steps size for chrome, not for
/// reading.  Rather than pull those shared constants up (they set axis ticks and chips
/// everywhere else), the pane keeps its own step and routes every size through [`sz`].
///
/// Anything that *holds* text scales with it — row heights, label gutters, swatches — so a
/// bigger step does not clip. Pure plot geometry (hypnogram lanes, the ribbon, detection
/// curves) is deliberately left alone: those are sized by the data, not by the type.
const FONT_SCALE: f32 = 1.2;

/// A pane-local size, in points, at the current [`FONT_SCALE`].
#[inline]
fn sz(base: f32) -> f32 { base * FONT_SCALE }

/// Colour-swatch geometry.  Two sizes because they play different parts: [`SWATCH`] sits
/// inline beside text (a class chip, a channel-map group), [`SWATCH_ROW`] leads a metered
/// list row where it has a bar to hold its own against.  Both scale with the type they sit
/// beside.
const SWATCH:     f32 = 9.0 * FONT_SCALE;
const SWATCH_ROW: f32 = 11.0 * FONT_SCALE;

/// How wide the pane currently is, as a layout decision rather than a pixel count.
///
/// The pane is an `egui_tiles` tile, not a fixed rail: it opens at roughly half the window
/// and the user can drag it anywhere.  These thresholds come from where the *content* stops
/// fitting, not from any device ladder — a pane has no devices, only a splitter.
///
/// The rule at every step is that extra width buys **density, not stretch**: each breakpoint
/// moves content up into reclaimed vertical space.  Nothing is ever hidden, only rearranged,
/// because a module that drops a row when narrow means the narrow user silently never learns
/// their EKG went unmatched.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub(crate) enum Span { Rail, Split, Table, Capped }

impl Span {
    pub(crate) fn of(w: f32) -> Span {
        if      w < 520.0  { Span::Rail }
        else if w < 760.0  { Span::Split }
        else if w < 1000.0 { Span::Table }
        else               { Span::Capped }
    }
    /// Room for two columns.
    fn two_col(self) -> bool { self >= Span::Split }
    /// Room for a group's channels to sit on one line beside its name.
    fn tabular(self) -> bool { self >= Span::Table }
}

/// Most recently loaded model manifests, newest first.
///
/// Global rather than per-pane because a model is not a property of one document, and the
/// pane lives inside an `egui_tiles` behaviour where the `App` is out of reach.  Persisted by
/// [`recents_blob`] / [`load_recents`], mirroring the recent-*files* list in `app::loader`.
static MODEL_RECENTS: std::sync::Mutex<Vec<std::path::PathBuf>> =
    std::sync::Mutex::new(Vec::new());

/// How many to remember — enough to cover the models in play, short enough to stay a list
/// you read rather than one you search.
const MODEL_RECENT_MAX: usize = 8;

fn recents() -> Vec<std::path::PathBuf> {
    MODEL_RECENTS.lock().map(|r| r.clone()).unwrap_or_default()
}

/// Promote `path` to the front, deduped and capped.
pub(super) fn push_recent(path: &std::path::Path) {
    if let Ok(mut r) = MODEL_RECENTS.lock() {
        r.retain(|p| p != path);
        r.insert(0, path.to_path_buf());
        r.truncate(MODEL_RECENT_MAX);
    }
}

/// Serialise for persistence (newline-separated paths).
///
/// Written through [`crate::paths::portable`], so a model that lives in the project's own
/// zoo is stored as `@root/models/…` and still resolves after the project is moved.
pub(crate) fn recents_blob() -> String {
    recents().iter().map(|p| crate::paths::portable(p))
             .collect::<Vec<_>>().join("\n")
}

/// Restore at startup.  Paths that have since disappeared are dropped rather than offered:
/// a recents list whose entries fail when clicked is worse than a shorter one.  Each entry
/// is re-anchored on the current app root first, so a move costs nothing.
pub(crate) fn load_recents(blob: &str) {
    if let Ok(mut r) = MODEL_RECENTS.lock() {
        *r = blob.lines().filter(|l| !l.is_empty())
                 .map(crate::paths::resolve)
                 .filter(|p| p.exists())
                 .take(MODEL_RECENT_MAX)
                 .collect();
    }
}

/// A manifest's display name without opening it — the file's parent directory, which is how
/// the model zoo is laid out (`models/sleepfm/manifest.json`).
fn recent_label(p: &std::path::Path) -> String {
    p.parent().and_then(|d| d.file_name()).and_then(|s| s.to_str())
     .map(str::to_string)
     .unwrap_or_else(|| p.file_name().and_then(|s| s.to_str()).unwrap_or("?").to_string())
}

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
    // Measured once, before the scroll area takes its bar out of the budget, so a module's
    // layout does not flip as the content grows past a scrollable height.
    let span = Span::of(ui.available_width());

    egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
        ui.spacing_mut().item_spacing.y = theme::space::SM;

        // Target recording — a small caption sitting above the rack.
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new(icon::WAVEFORM).size(sz(theme::text::SMALL))
                         .color(theme::text_faint()));
            ui.label(egui::RichText::new(&ctx.file_name).size(sz(theme::text::SMALL))
                         .color(theme::text_faint()));
        });

        // ── MODEL ─────────────────────────────────────────────────────────────────
        // The *manifest* is what is picked: it names the model's graphs and describes the
        // contract.  Only a v1 manifest, which has no field for a filename, prompts for an
        // `.onnx` as well.
        let model_status = if view.model.is_some() { StageStatus::On } else { StageStatus::Off };
        module(ui, icon::BRAIN, "MODEL", model_status, |ui| {
            match view.model.clone() {
                Some(loaded) => model_card(ui, view, &loaded, span),
                None         => model_empty(ui, view),
            }
        });

        // Picked *after* the MODEL module so choosing a model this frame shows its contract
        // immediately.
        let manifest = view.model.as_ref().map(|m| m.manifest.clone());

        // ── CONTRACT ──────────────────────────────────────────────────────────────
        // Not a spec sheet: a **verdict**.  The dry compile in `refresh_contract` has
        // already resolved every group against this recording, so the header states the
        // outcome and the body shows the working — before Run, not after it.
        if let Some(m) = &manifest {
            let (status, verdict) = contract_verdict(view.contract.as_ref());
            module_titled(ui, icon::SLIDERS_HORIZONTAL, "CONTRACT", status, &verdict, |ui| {
                cadence_strip(ui, m);
                ui.add_space(theme::space::SM);
                match view.contract.as_ref() {
                    Some(ContractState::Fits(plan)) => contract_body(ui, m, plan, ctx, span),
                    Some(ContractState::Failed(e))  => {
                        callout(ui, theme::error(), icon::WARNING, e);
                    }
                    // Only reachable before the first refresh, or for a live stream.
                    None => {
                        ui.label(egui::RichText::new(
                            "No finite recording to compile this contract against.")
                            .size(sz(theme::text::TICK)).color(theme::text_faint()));
                    }
                }
            });
        }

        // ── RUN ───────────────────────────────────────────────────────────────────
        let blocker = run_blocker(&manifest, ctx, view.contract.as_ref());
        let (run_status, run_verdict) =
            if view.job.is_some() {
                let v = if view.cancelling() { "stopping" } else { view.phase().map_or("running", Phase::verb) };
                (StageStatus::Busy, v.to_string())
            } else if blocker.is_some()      { (StageStatus::Error, "blocked".into()) }
              else if predictions.is_some()  { (StageStatus::On,    "done".into()) }
              else                           { (StageStatus::Off,   "ready".into()) };

        module_titled(ui, icon::PLAY, "RUN", run_status, &run_verdict, |ui| {
            if view.job.is_some() {
                // One track for the whole run.  Finished segments are solid, the active one
                // shimmers when its length is genuinely unknowable, and scoring fills for
                // real — so there is always a position and it is never a fiction.
                let phase = view.phase().unwrap_or(Phase::Bake);
                phase_track(ui, phase, view.progress(), true);
                ui.add_space(theme::space::SM);

                if view.cancelling() {
                    ui.label(egui::RichText::new("Stopping after the current batch…")
                                 .size(sz(theme::text::TICK)).color(theme::warn()));
                } else {
                    live_line(ui, view, phase, ctx);
                    ui.add_space(theme::space::XS);
                    if ui.add_sized([ui.available_width(), 0.0],
                                    egui::Button::new(egui::RichText::new("Cancel")
                                                          .color(theme::error())))
                         .on_hover_text("Stops at the next batch boundary; reading and \
                                         preparing cannot be interrupted mid-way")
                         .clicked()
                    {
                        view.cancel();
                    }
                }
            } else if let Some(p) = predictions.filter(|_| blocker.is_none()) {
                // Finished: the same segments, keeping their widths and gaining their real
                // times.  Reading a recording routinely costs more than scoring it, which
                // the four equal LEDs actively obscured.
                phase_track(ui, Phase::Done, None, false);
                if let Some(secs) = p.phase_secs {
                    ui.add_space(theme::space::XS);
                    phase_times(ui, &secs);
                }
                ui.add_space(theme::space::SM);
                run_summary(ui, p);
                ui.add_space(theme::space::XS);
                if ui.add_sized([ui.available_width(), 0.0], egui::Button::new("Re-run")).clicked() {
                    run_requested = true;
                }
            } else {
                // Idle: what a run would cost, before committing to it.
                if let Some((n, (rows, len), bytes)) =
                    ctx.windows.zip(ctx.tensor_shape).zip(ctx.tensor_bytes)
                       .map(|((n, s), b)| (n, s, b))
                {
                    forecast_box(ui, n, rows, len, bytes);
                    ui.add_space(theme::space::SM);
                }
                let enabled = blocker.is_none();
                let label   = if predictions.is_some() { "Re-run" } else { "Run" };
                if ui.add_enabled(enabled, egui::Button::new(label)
                                      .min_size(egui::vec2(ui.available_width(), 0.0)))
                     .clicked()
                {
                    run_requested = true;
                }
                if let Some(why) = &blocker {
                    ui.add_space(theme::space::XS);
                    callout(ui, theme::error(), icon::WARNING, why);
                }
            }
        });

        if let Some(e) = &view.error {
            ui.add_space(theme::space::XS);
            ui.label(egui::RichText::new(e).size(sz(theme::text::TICK)).color(theme::error()));
        }

        // ── RESULT ────────────────────────────────────────────────────────────────
        if let Some(p) = predictions {
            // **Name the model that produced this.**  A result outlives the selection above
            // it — switching models leaves the last run on the document — so the title
            // carries its own provenance.
            let title = format!("RESULT · {}", p.model);
            // Which instrument this result gets drawn on.  A staging track and a rare-event
            // detector are not two styles of one picture: argmax over time *is* the content
            // of the first, and is nearly always "no" for the second.
            let roles = crate::infer::sleep::stage_roles(&p.raw.labels);
            let detection = manifest.as_ref()
                .map(|m| m.presentation(Some(&p.raw)))
                .unwrap_or(if p.raw.labels.len() == 2 && p.raw.only_class().is_some() {
                    crate::infer::manifest::Presentation::Detection
                } else {
                    crate::infer::manifest::Presentation::StateSequence
                }) == crate::infer::manifest::Presentation::Detection;

            module(ui, icon::CHART_BAR, &title, StageStatus::On, |ui| {
                if manifest.as_ref().is_none_or(|m| m.name != p.model) {
                    ui.label(egui::RichText::new(
                        "This result is from a previous run, not the model loaded above.")
                        .size(sz(theme::text::TICK)).color(theme::warn()));
                    ui.add_space(theme::space::XS);
                }

                if detection {
                    detection_body(ui, view, p, span);
                } else {
                    sequence_body(ui, view, p, roles.as_ref(), overview, span);
                }

                // Adaptations — what the contract had to bend to fit this recording.  Kept
                // here as well as in CONTRACT because a result outlives the contract state
                // that produced it: this list describes *this* run, whatever is loaded now.
                if !p.adaptations.is_empty() {
                    ui.add_space(theme::space::MD);
                    adapt_callout(ui, &p.adaptations);
                }
            });
        }
    });

    run_requested
}

/// The **state-sequence** presentation: a hypnogram, what the model was torn between, and
/// what the night amounted to.
fn sequence_body(ui: &mut egui::Ui, view: &mut InferView, p: &DocPredictions,
                 roles: Option<&crate::infer::sleep::StageRoles>,
                 overview: Option<&crate::data::PlotCache>, span: Span) {
    let epochs = p.epochs();
    if epochs.is_empty() { return; }
    let grain = p.raw.items.first().map_or(0.0, |i| i.end_s - i.start_s);

    // Epoch control.  Offered only when aggregating means something — a recognised staging
    // track predicting finer than the clinical epoch.
    let aggregatable = roles.is_some() && grain > 0.0 && grain < 30.0;
    ui.horizontal(|ui| {
        if aggregatable {
            let native = p.epoch_s == 0.0;
            if ui.selectable_label(native, format!("{} native", fmt_secs(grain)))
                 .on_hover_text("Every prediction the model made").clicked() {
                view.epoch_request = Some(0.0);
            }
            if ui.selectable_label(!native, "30 s clinical")
                 .on_hover_text("Majority vote onto the 30 s epochs sleep is scored in")
                 .clicked() {
                view.epoch_request = Some(30.0);
            }
        }
        let total: f64 = epochs.iter().map(|e| e.duration_s()).sum();
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(egui::RichText::new(format!("{} scored", fmt_hms(total)))
                         .num().size(sz(theme::text::MICRO)).color(theme::text_faint()));
        });
    });
    ui.add_space(theme::space::SM);

    // The hypnogram, then the probability ribbon on the same axis.
    if let Some(t) = draw_hypnogram(ui, p, &epochs, roles, overview, span) {
        view.seek_request = Some(t);
    }
    ui.add_space(theme::space::XS);
    draw_ribbon(ui, p, &epochs, roles);

    // Architecture — only for a track whose classes are actually sleep stages.
    if let Some(r) = roles {
        let arch = crate::infer::sleep::architecture(&epochs, p.raw.labels.len(), r.wake, r.rem);
        ui.add_space(theme::space::MD);
        sub_head(ui, "ARCHITECTURE", Some((
            format!("from {} · {} epochs", p.model,
                    fmt_secs(if p.epoch_s > 0.0 { p.epoch_s } else { grain })),
            theme::text_faint())));
        ui.add_space(theme::space::XS);
        arch_tiles(ui, &arch, span);

        ui.add_space(theme::space::MD);
        sub_head(ui, "STAGES", Some(("share of total sleep time".into(), theme::text_faint())));
        ui.add_space(theme::space::XS);
        stage_rows(ui, p, &arch, r);
    } else {
        // No recognised stage roles: report the plain class mix, which is all that is true.
        ui.add_space(theme::space::MD);
        sub_head(ui, "CLASSES", Some(("share of recording".into(), theme::text_faint())));
        ui.add_space(theme::space::XS);
        let mix = p.raw.class_mix();
        for (i, label) in p.raw.labels.iter().enumerate() {
            dist_bar(ui, label, theme::categorical(i), mix.get(i).copied().unwrap_or(0.0));
        }
    }

    ui.add_space(theme::space::MD);
    result_actions(ui, view, p, roles);
}

/// The **detection** presentation: one class's probability against a threshold the user sets,
/// and the events that threshold implies.
fn detection_body(ui: &mut egui::Ui, view: &mut InferView, p: &DocPredictions, span: Span) {
    // The class being detected is the one argmax keeps declining to choose.
    let positive = p.track_class
        .or_else(|| p.raw.only_class().and_then(|c| p.raw.runner_up(c)))
        .unwrap_or(p.raw.labels.len().saturating_sub(1));
    let label = p.raw.labels.get(positive).map(String::as_str).unwrap_or("positive");
    let curve = p.raw.class_curve(positive);
    if curve.is_empty() { return; }

    ui.horizontal(|ui| {
        ui.label(egui::RichText::new("THRESHOLD").size(sz(theme::text::MICRO))
                     .color(theme::text_faint()));
        let mut thr = p.threshold;
        let r = ui.add(egui::Slider::new(&mut thr, 0.01..=0.99)
                           .show_value(false).clamping(egui::SliderClamping::Always));
        if r.changed() { view.threshold_request = Some(thr); }
        ui.label(egui::RichText::new(format!("{thr:.2}")).num().size(sz(theme::text::TICK)).strong());
    });
    ui.add_space(theme::space::SM);

    if let Some(t) = draw_detection(ui, &curve, positive, p.threshold, span) {
        view.seek_request = Some(t);
    }

    let events = detect_events(&curve, p.threshold);
    ui.add_space(theme::space::MD);
    sub_head(ui, "EVENTS", Some((
        format!("{} at p ≥ {:.2}", if events.len() == 1 { "1 event".to_string() }
                                   else { format!("{} events", events.len()) }, p.threshold),
        if events.is_empty() { theme::text_faint() } else { theme::warn() })));
    ui.add_space(theme::space::XS);

    if events.is_empty() {
        ui.label(egui::RichText::new("No window reaches this threshold.")
                     .size(sz(theme::text::TICK)).color(theme::text_faint()));
    } else {
        for (i, ev) in events.iter().enumerate() {
            ui.horizontal(|ui| {
                ui.add_sized([sz(18.0), sz(12.0)], egui::Label::new(
                    egui::RichText::new(format!("{}", i + 1)).size(sz(theme::text::MICRO))
                        .color(theme::text_faint())));
                if ui.add(egui::Label::new(egui::RichText::new(fmt_clock(ev.start_s))
                                               .num().size(sz(theme::text::TICK)))
                              .sense(egui::Sense::click()))
                     .on_hover_text("Show this in the plot").clicked() {
                    view.seek_request = Some(ev.start_s);
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(egui::RichText::new(format!("peak {:.2}", ev.peak)).num()
                                 .size(sz(theme::text::TICK)).color(theme::warn()));
                    ui.add_space(theme::space::MD);
                    ui.label(egui::RichText::new(fmt_secs(ev.end_s - ev.start_s)).num()
                                 .size(sz(theme::text::TICK)).color(theme::text_muted()));
                });
            });
        }
    }

    // Why a threshold exists at all, said plainly.
    if p.raw.only_class().is_some() {
        ui.add_space(theme::space::SM);
        let other = p.raw.labels.get(1 - positive.min(1)).map(String::as_str).unwrap_or("the other class");
        callout(ui, theme::text_muted(), icon::INFO, &format!(
            "Argmax chose {other} for all {} windows. The model ranks the recording without \
             ever crossing 0.5, so the threshold is yours to set.", p.raw.len()));
    }

    ui.add_space(theme::space::MD);
    ui.label(egui::RichText::new(format!("Detecting: {label}"))
                 .size(sz(theme::text::TICK)).color(theme::text_faint()));
    ui.add_space(theme::space::XS);
    result_actions(ui, view, p, None);
}

/// The hypnogram: **one stepped trajectory**, lanes in clinical order, REM emphasised.
///
/// Three deliberate departures from what this replaces:
///
/// - **Lane order comes from [`StageRoles`], not the manifest.**  A hypnogram is read by
///   shape, and the shape only exists with wake on top and depth running downward.  Listing
///   lanes in whatever order the JSON happens to use destroys it before anything else matters.
/// - **One polyline, not five tracks.**  The vertical movement *is* the information; five
///   independent lanes of coloured segments throw it away.
/// - **REM bouts are filled**, its conventional emphasis, so the REM periods read at a glance.
///
/// Colour stays keyed to the class index so the swatches introduced in MODEL still match:
/// position carries depth, colour carries identity.  Returns a clicked time, if any.
fn draw_hypnogram(ui: &mut egui::Ui, p: &DocPredictions,
                  epochs: &[crate::infer::sleep::Epoch],
                  roles: Option<&crate::infer::sleep::StageRoles>,
                  overview: Option<&crate::data::PlotCache>, span: Span) -> Option<f64> {
    let labels = &p.raw.labels;
    // Clinical order when the labels are stages; manifest order otherwise.
    let order: Vec<usize> = roles.map(|r| r.order.clone())
                                 .unwrap_or_else(|| (0..labels.len()).collect());
    let rows = order.len().max(1);
    let t0 = epochs.first().map_or(0.0, |e| e.start_s);
    let t1 = epochs.last().map_or(t0 + 1.0, |e| e.end_s);
    let sp = (t1 - t0).max(1e-9);

    // A context lane only when there is room; at rail width the hypnogram needs the height.
    let rec_chs: Vec<usize> = overview
        .filter(|_| span >= Span::Split)
        .filter(|o| o.n_points() > 0 && o.n_channels > 0)
        .map(|o| (0..o.n_channels.min(2)).collect())
        .unwrap_or_default();

    let w = ui.available_width();
    // The left pad is a *label* gutter and the axis strip holds tick text, so both track the
    // type scale; the lanes themselves are sized by the data and do not.
    let (pad_l, pad_r) = (sz(44.0), 6.0_f32);
    let rec_h  = if rec_chs.is_empty() { 0.0 } else { 26.0 };
    let gap    = if rec_chs.is_empty() { 0.0 } else { 8.0 };
    let row_h  = if span >= Span::Table { 22.0 } else { 18.0 };
    let axis_h = sz(15.0);
    let total  = rec_h + gap + rows as f32 * row_h + axis_h;

    let (rect, resp) = ui.allocate_exact_size(egui::vec2(w, total),
                                              egui::Sense::click_and_drag());
    let plot_l = rect.left() + pad_l;
    let plot_r = rect.right() - pad_r;
    let plot_w = (plot_r - plot_l).max(1.0);
    let x_at = |t: f64| plot_l + ((t - t0) / sp * plot_w as f64) as f32;

    let rec_top = rect.top();
    let hyp_top = rec_top + rec_h + gap;
    // Row index of a class in the display order.
    let row_of = |c: usize| order.iter().position(|&o| o == c).unwrap_or(0);
    let y_of   = |c: usize| hyp_top + row_of(c) as f32 * row_h + row_h / 2.0;
    let axis_y = hyp_top + rows as f32 * row_h + 1.0;

    let font = egui::FontId::new(sz(theme::text::MICRO), egui::FontFamily::Monospace);
    let pt   = ui.painter();

    // Shared gridlines.
    let ticks = time_ticks(t0, t1);
    for (t, _) in &ticks {
        let x = x_at(*t).round() + 0.5;
        pt.line_segment([egui::pos2(x, rect.top()), egui::pos2(x, axis_y)],
                        egui::Stroke::new(theme::BORDER_W, theme::grid()));
    }

    // Context lane — the recording itself, when the pane is wide enough to afford it.
    if let Some(o) = overview.filter(|_| !rec_chs.is_empty()) {
        let per = rec_h / rec_chs.len() as f32;
        for (slot, &ch) in rec_chs.iter().enumerate() {
            let yc = rec_top + per * (slot as f32 + 0.5);
            let name = o.channel_names.get(ch).map(String::as_str).unwrap_or("?");
            pt.text(egui::pos2(rect.left() + pad_l - 6.0, yc), egui::Align2::RIGHT_CENTER,
                    name, font.clone(), theme::text_faint());
            draw_overview_channel(pt, o, ch, plot_l, plot_w, yc, per * 0.40);
        }
    }

    // Lanes, in display order.
    for (r, &c) in order.iter().enumerate() {
        let yc = hyp_top + r as f32 * row_h + row_h / 2.0;
        pt.line_segment([egui::pos2(plot_l, yc.round() + 0.5), egui::pos2(plot_r, yc.round() + 0.5)],
                        egui::Stroke::new(theme::BORDER_W, theme::grid()));
        pt.rect_filled(egui::Rect::from_min_size(egui::pos2(rect.left() + 4.0, yc - 3.0),
                                                 egui::vec2(6.0, 6.0)), 1.0, theme::categorical(c));
        pt.text(egui::pos2(rect.left() + pad_l - 6.0, yc), egui::Align2::RIGHT_CENTER,
                labels.get(c).map(String::as_str).unwrap_or("?"), font.clone(), theme::text_muted());
    }

    // REM bouts as filled bars — drawn under the trajectory so the line still reads.
    if let Some(rem) = roles.and_then(|r| r.rem) {
        for e in epochs.iter().filter(|e| e.class == rem) {
            let (a, b) = (x_at(e.start_s), x_at(e.end_s));
            pt.rect_filled(egui::Rect::from_min_max(egui::pos2(a, y_of(rem) - 4.5),
                                                    egui::pos2(b.max(a + 0.8), y_of(rem) + 4.5)),
                           1.0, theme::categorical(rem));
        }
    }

    // The trajectory: one continuous stepped line, risers included.
    let mut pts: Vec<egui::Pos2> = Vec::with_capacity(epochs.len() * 2 + 2);
    for e in epochs {
        let (a, b) = (x_at(e.start_s), x_at(e.end_s));
        let y = y_of(e.class);
        match pts.last() {
            Some(last) if (last.y - y).abs() > 0.5 => { pts.push(egui::pos2(a, last.y)); }
            _ => {}
        }
        pts.push(egui::pos2(a, y));
        pts.push(egui::pos2(b.max(a + 0.5), y));
    }
    pt.add(egui::Shape::line(pts, egui::Stroke::new(theme::TRACE_W, theme::text_primary())));

    // Hover readout + click to navigate.
    let mut clicked = None;
    if let Some(pos) = resp.hover_pos() {
        if pos.x >= plot_l && pos.x <= plot_r {
            let t   = t0 + (pos.x - plot_l) as f64 / plot_w as f64 * sp;
            let idx = epochs.partition_point(|e| e.end_s <= t).min(epochs.len() - 1);
            let e   = &epochs[idx];
            let cx  = x_at((e.start_s + e.end_s) * 0.5).round();
            pt.line_segment([egui::pos2(cx, rect.top()), egui::pos2(cx, axis_y)],
                            egui::Stroke::new(theme::BORDER_W, alpha(theme::accent(), 160)));
            pt.circle_filled(egui::pos2(cx, y_of(e.class)), 3.5, theme::categorical(e.class));
            pt.circle_stroke(egui::pos2(cx, y_of(e.class)), 3.5,
                             egui::Stroke::new(theme::TRACE_W, theme::surface()));
            resp.clone().on_hover_text(format!(
                "{}  ·  {}\n{:.0}% confident",
                fmt_clock(e.start_s), labels.get(e.class).map(String::as_str).unwrap_or("?"),
                e.probs.get(e.class).copied().unwrap_or(0.0) * 100.0));
            if resp.clicked() { clicked = Some((e.start_s + e.end_s) * 0.5); }
        }
    }

    // Time axis.
    pt.line_segment([egui::pos2(plot_l, axis_y + 0.5), egui::pos2(plot_r, axis_y + 0.5)],
                    egui::Stroke::new(theme::BORDER_W, theme::border()));
    for (t, lbl) in &ticks {
        pt.text(egui::pos2(x_at(*t), axis_y + 2.0), egui::Align2::CENTER_TOP,
                lbl, font.clone(), theme::text_faint());
    }
    clicked
}

/// The **stacked probability ribbon**: every class's probability, summing to one.
///
/// This replaces a scalar confidence band and its 0.75 threshold — a level chosen for a
/// binary head, which on five classes (chance 0.20) washed most of a perfectly ordinary night
/// amber.  A warning that is always on is not a warning.
///
/// The scalar band answered *how sure*; stacked, the ribbon answers *between what*, which is
/// the more useful question and the one the full `probs` row was already carrying.
fn draw_ribbon(ui: &mut egui::Ui, p: &DocPredictions, epochs: &[crate::infer::sleep::Epoch],
               roles: Option<&crate::infer::sleep::StageRoles>) {
    let n = p.raw.labels.len();
    if n == 0 || epochs.is_empty() { return; }
    // Deepest at the bottom, matching the lanes above.
    let order: Vec<usize> = roles.map(|r| r.order.clone())
                                 .unwrap_or_else(|| (0..n).collect());

    let w = ui.available_width();
    // Same gutter as the hypnogram above it — they must stay column-aligned.
    let (pad_l, pad_r, h) = (sz(44.0), 6.0_f32, 34.0_f32);
    let (rect, _) = ui.allocate_exact_size(egui::vec2(w, h), egui::Sense::hover());
    let plot_l = rect.left() + pad_l;
    let plot_w = (rect.right() - pad_r - plot_l).max(1.0);
    let pt = ui.painter();

    let cols = plot_w.floor().max(1.0) as usize;
    for c in 0..cols {
        let i0 = c * epochs.len() / cols;
        let i1 = ((c + 1) * epochs.len() / cols).clamp(i0 + 1, epochs.len());
        let mut acc = vec![0.0f32; n];
        for e in &epochs[i0..i1] {
            for (a, v) in acc.iter_mut().zip(&e.probs) { *a += *v; }
        }
        let k = (i1 - i0).max(1) as f32;
        let x = plot_l + c as f32;
        let mut y = rect.bottom();
        // Painted bottom-up in reverse display order, so the deepest stage sits lowest.
        for &cls in order.iter().rev() {
            let band = (acc[cls] / k).clamp(0.0, 1.0) * h;
            if band > 0.05 {
                pt.rect_filled(egui::Rect::from_min_max(egui::pos2(x, y - band),
                                                        egui::pos2(x + 1.0, y)),
                               0.0, theme::categorical(cls));
            }
            y -= band;
        }
    }
    pt.rect_stroke(egui::Rect::from_min_size(egui::pos2(plot_l, rect.top()),
                                             egui::vec2(plot_w, h)),
                   0.0, egui::Stroke::new(theme::BORDER_W, theme::border()));
    pt.text(egui::pos2(rect.left() + pad_l - 6.0, rect.center().y), egui::Align2::RIGHT_CENTER,
            "P", egui::FontId::new(sz(theme::text::MICRO), egui::FontFamily::Monospace),
            theme::text_faint());
}

/// The detector's curve: one class's probability with the user's threshold across it.
fn draw_detection(ui: &mut egui::Ui, curve: &[(f64, f64, f32)], class: usize,
                  thr: f32, span: Span) -> Option<f64> {
    let t0 = curve.first().map_or(0.0, |c| c.0);
    let t1 = curve.last().map_or(t0 + 1.0, |c| c.1);
    let sp = (t1 - t0).max(1e-9);

    let w = ui.available_width();
    let (pad_l, pad_r) = (sz(30.0), 6.0_f32);
    let h = if span >= Span::Table { 78.0 } else { 60.0 };
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(w, h + sz(15.0)),
                                              egui::Sense::click_and_drag());
    let plot_l = rect.left() + pad_l;
    let plot_r = rect.right() - pad_r;
    let plot_w = (plot_r - plot_l).max(1.0);
    let bot = rect.top() + h;
    let x_at = |t: f64| plot_l + ((t - t0) / sp * plot_w as f64) as f32;
    let y_at = |v: f32| bot - v.clamp(0.0, 1.0) * h;

    let font = egui::FontId::new(sz(theme::text::MICRO), egui::FontFamily::Monospace);
    let pt = ui.painter();
    for v in [0.0_f32, 0.5, 1.0] {
        let y = y_at(v);
        pt.line_segment([egui::pos2(plot_l, y.round() + 0.5), egui::pos2(plot_r, y.round() + 0.5)],
                        egui::Stroke::new(theme::BORDER_W, theme::grid()));
        pt.text(egui::pos2(rect.left() + pad_l - 5.0, y), egui::Align2::RIGHT_CENTER,
                format!("{v:.1}"), font.clone(), theme::text_faint());
    }

    // Per-pixel-column maximum, not mean: a detector's peak is the whole point, and averaging
    // a narrow event across a column of a long recording would flatten it out of existence.
    let cols = plot_w.floor().max(1.0) as usize;
    let mut vals = vec![0.0f32; cols];
    for &(s, e, v) in curve {
        let a = (((s - t0) / sp) * (cols as f64 - 1.0)).clamp(0.0, cols as f64 - 1.0) as usize;
        let b = (((e - t0) / sp) * (cols as f64 - 1.0)).clamp(0.0, cols as f64 - 1.0) as usize;
        for slot in &mut vals[a..=b.max(a)] { *slot = slot.max(v); }
    }
    let col = theme::categorical(class);
    for (c, &v) in vals.iter().enumerate() {
        let x = plot_l + c as f32;
        pt.rect_filled(egui::Rect::from_min_max(egui::pos2(x, y_at(v)), egui::pos2(x + 1.0, bot)),
                       0.0, alpha(col, 45));
        // Above the threshold the fill goes solid — the events, visible without reading the list.
        if v >= thr {
            pt.rect_filled(egui::Rect::from_min_max(egui::pos2(x, y_at(v)),
                                                    egui::pos2(x + 1.0, y_at(thr))), 0.0,
                           alpha(theme::warn(), 130));
        }
    }
    pt.add(egui::Shape::line(vals.iter().enumerate()
        .map(|(c, &v)| egui::pos2(plot_l + c as f32, y_at(v))).collect(),
        egui::Stroke::new(theme::TRACE_W, col)));
    pt.line_segment([egui::pos2(plot_l, y_at(thr)), egui::pos2(plot_r, y_at(thr))],
                    egui::Stroke::new(theme::TRACE_W, theme::warn()));

    pt.line_segment([egui::pos2(plot_l, bot + 1.5), egui::pos2(plot_r, bot + 1.5)],
                    egui::Stroke::new(theme::BORDER_W, theme::border()));
    for (t, lbl) in time_ticks(t0, t1) {
        pt.text(egui::pos2(x_at(t), bot + 3.0), egui::Align2::CENTER_TOP,
                &lbl, font.clone(), theme::text_faint());
    }

    (resp.clicked() && resp.hover_pos().is_some_and(|q| q.x >= plot_l && q.x <= plot_r))
        .then(|| t0 + (resp.hover_pos().unwrap().x - plot_l) as f64 / plot_w as f64 * sp)
}

/// The night's headline numbers.  Wake is not among them: it is the thing the others are
/// defined against.
fn arch_tiles(ui: &mut egui::Ui, a: &crate::infer::sleep::Architecture, span: Span) {
    let mut tiles: Vec<(String, &str)> = vec![
        (fmt_hms(a.tst_s),                                "Total sleep"),
        (format!("{:.0} %", a.efficiency * 100.0),        "Efficiency"),
        (fmt_mins(a.onset_latency_s),                     "Sleep onset"),
    ];
    tiles.push((a.rem_latency_s.map_or_else(|| "—".into(), fmt_mins), "REM latency"));
    tiles.push((fmt_mins(a.waso_s),                       "WASO"));
    tiles.push((a.awakenings.to_string(),                 "Awakenings"));
    if span == Span::Rail { tiles.truncate(4); }          // the four nobody can do without
    stat_tiles(ui, &tiles);
}

/// Per-stage minutes and share of **total sleep time**.
///
/// Not `class_mix`, which divides by the whole recording and so reads every stage low against
/// the figure a sleep report states.  Wake keeps its minutes but has no share — it is outside
/// the quantity by definition — and saying "excluded" is more honest than printing a number
/// against a denominator it is not part of.
fn stage_rows(ui: &mut egui::Ui, p: &DocPredictions,
              a: &crate::infer::sleep::Architecture,
              r: &crate::infer::sleep::StageRoles) {
    for &c in &r.order {
        if c == r.wake { continue; }
        let secs = a.per_class_s.get(c).copied().unwrap_or(0.0);
        let frac = a.share_of_tst(c, r.wake).unwrap_or(0.0);
        stage_row(ui, p.raw.labels.get(c).map(String::as_str).unwrap_or("?"),
                  theme::categorical(c), secs, Some(frac));
    }
    let wake_s = a.per_class_s.get(r.wake).copied().unwrap_or(0.0);
    stage_row(ui, p.raw.labels.get(r.wake).map(String::as_str).unwrap_or("Wake"),
              theme::led_off(), wake_s, None);
}

/// One stage row: swatch · name · minutes · bar · share.
fn stage_row(ui: &mut egui::Ui, label: &str, color: egui::Color32,
             secs: f64, frac: Option<f32>) {
    ui.horizontal(|ui| {
        let (sw, _) = ui.allocate_exact_size(egui::vec2(SWATCH_ROW, SWATCH_ROW), egui::Sense::hover());
        ui.painter().rect_filled(sw, 2.0, color);
        ui.add_sized([sz(40.0), sz(12.0)], egui::Label::new(
            egui::RichText::new(label).size(sz(theme::text::TICK))).truncate());
        ui.add_sized([sz(46.0), sz(12.0)], egui::Label::new(
            egui::RichText::new(fmt_mins(secs)).num().size(sz(theme::text::TICK))
                .color(theme::text_muted())));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            match frac {
                Some(f) => {
                    ui.add_sized([sz(40.0), sz(12.0)], egui::Label::new(
                        egui::RichText::new(format!("{:.1} %", f * 100.0)).num()
                            .size(sz(theme::text::TICK)).color(theme::text_muted())));
                    let tw = ui.available_width().max(8.0);
                    let (tr, _) = ui.allocate_exact_size(egui::vec2(tw, 8.0), egui::Sense::hover());
                    let p = ui.painter();
                    p.rect_filled(tr, 4.0, theme::control());
                    p.rect_filled(egui::Rect::from_min_size(
                        tr.min, egui::vec2(tw * f.clamp(0.0, 1.0), tr.height())), 4.0, color);
                }
                None => {
                    ui.label(egui::RichText::new("excluded from TST")
                                 .size(sz(theme::text::MICRO)).color(theme::text_faint()));
                }
            }
        });
    });
}

/// What you can do with a result, rather than only look at it.
fn result_actions(ui: &mut egui::Ui, view: &mut InferView, p: &DocPredictions,
                  roles: Option<&crate::infer::sleep::StageRoles>) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(theme::space::SM, theme::space::SM);
        if ui.button("Export epochs…")
             .on_hover_text("Write one row per epoch: start, end, class, probabilities")
             .clicked()
        {
            export_epochs(view, p);
        }
        if ui.button("Add as annotations")
             .on_hover_text("Turn each bout into an editable, undoable annotation")
             .clicked()
        {
            view.annotate_request = true;
        }
        // A shortcut to the first thing anyone looks for in a night.
        if let Some(rem) = roles.and_then(|r| r.rem) {
            if let Some(first) = p.spans.iter().find(|(s, _)| s.class == rem) {
                if ui.button("Jump to first REM").clicked() {
                    view.seek_request = Some(first.0.start_s);
                }
            }
        }
    });
}

/// Write one row per epoch: start, end, class, and every class probability.
///
/// Exports what is **on screen** — the aggregated epochs at the chosen grain, not the raw
/// windows — so a figure and its CSV can never describe different things.  `raw` was already
/// documented as "kept for export"; this is the export.
fn export_epochs(view: &mut InferView, p: &DocPredictions) {
    let Some(path) = rfd::FileDialog::new()
        .set_title("Export predicted epochs")
        .add_filter("CSV", &["csv"])
        .set_file_name("epochs.csv")
        .save_file() else { return };

    let mut out = String::from("start_s,end_s,class");
    for l in &p.raw.labels { out.push_str(&format!(",p_{l}")); }
    out.push('\n');
    for e in p.epochs() {
        out.push_str(&format!("{:.3},{:.3},{}", e.start_s, e.end_s,
                              p.raw.labels.get(e.class).map(String::as_str).unwrap_or("?")));
        for v in &e.probs { out.push_str(&format!(",{v:.6}")); }
        out.push('\n');
    }
    if let Err(e) = std::fs::write(&path, out) {
        view.error = Some(format!("could not write {}: {e}", path.display()));
    }
}

/// `41 m` / `6 h 02 m` — a duration in the unit a sleep report uses.
fn fmt_mins(secs: f64) -> String {
    let m = (secs / 60.0).round() as i64;
    if m >= 60 { format!("{} h {:02} m", m / 60, m % 60) } else { format!("{m} m") }
}

/// A contiguous run of windows at or above the threshold.
struct Event { start_s: f64, end_s: f64, peak: f32 }

/// Merge windows over the threshold into events.  Pure list-walking over the *unmerged*
/// curve, so a change of threshold re-derives them with no model involved.
fn detect_events(curve: &[(f64, f64, f32)], thr: f32) -> Vec<Event> {
    let mut out: Vec<Event> = Vec::new();
    for &(s, e, v) in curve {
        if v < thr { continue; }
        match out.last_mut() {
            // Contiguous (or overlapping) with the previous event — extend it.
            Some(last) if s <= last.end_s + 1e-6 => {
                last.end_s = last.end_s.max(e);
                last.peak  = last.peak.max(v);
            }
            _ => out.push(Event { start_s: s, end_s: e, peak: v }),
        }
    }
    out
}

/// Why a run cannot start, or `None` when it can.
///
/// Everything the button needs to be honest, in one place: the contract's verdict flows
/// straight through, so a model whose EKG group found nothing greys the button out *and*
/// says why, instead of failing on a worker thread thirty seconds later.
fn run_blocker(manifest: &Option<ModelManifest>, ctx: &InferContext,
               contract: Option<&ContractState>) -> Option<String> {
    if manifest.is_none() { return Some("No model loaded.".into()); }
    if !ctx.can_run       { return Some("This document has no file to score.".into()); }
    match contract {
        Some(ContractState::Failed(e)) => Some(format!("Contract cannot be met — {e}")),
        Some(ContractState::Fits(_))   => None,
        None => Some("The contract has not been compiled against this recording.".into()),
    }
}

/// Nominal share of a run each phase takes, for the track's segment widths.
///
/// Fixed weights rather than measured ones: the split is not knowable before a run, and a
/// segment that resized itself mid-run would be worse than one that is merely approximate.
/// Reading dominates because decoding, filtering and resampling a whole night is the slowest
/// thing here — the four equal LEDs this replaces implied the opposite.
const PHASE_WEIGHTS: [f32; 4] = [0.38, 0.28, 0.12, 0.22];

/// The run as one segmented track: read · prepare · load · score.
///
/// `live` shimmers the active segment, which is the honest signal for a phase whose duration
/// cannot be known — the old bar rendered `ProgressBar::new(0.0)` there, a *determinate* bar
/// pinned at zero, during the longest work of the run.
fn phase_track(ui: &mut egui::Ui, current: Phase, progress: Option<(usize, usize)>, live: bool) {
    let w = ui.available_width();
    let (rect, _) = ui.allocate_exact_size(egui::vec2(w, 14.0), egui::Sense::hover());
    let p = ui.painter();
    let gap = 2.0_f32;
    let usable = (w - gap * 3.0).max(4.0);

    let mut x = rect.left();
    for (i, ph) in Phase::WORKING.iter().enumerate() {
        let sw = usable * PHASE_WEIGHTS[i];
        let seg = egui::Rect::from_min_size(egui::pos2(x, rect.top()), egui::vec2(sw, 14.0));
        let done  = current.as_u8() > ph.as_u8();
        let here  = current.as_u8() == ph.as_u8();

        p.rect_filled(seg, 2.0, theme::control());
        let (fill, edge) = if here { (theme::warn(), theme::warn()) }
                           else    { (theme::accent(), theme::border()) };
        let frac = if done { 1.0 }
                   else if here {
                       // Only scoring can report a real fraction; the rest shimmer.
                       match progress.filter(|_| *ph == Phase::Score) {
                           Some((d, t)) if t > 0 => d as f32 / t as f32,
                           _ => 0.0,
                       }
                   } else { 0.0 };
        if frac > 0.0 {
            p.rect_filled(egui::Rect::from_min_size(seg.min, egui::vec2(sw * frac, 14.0)), 2.0, fill);
        }
        if here && live && frac == 0.0 {
            // A travelling band: motion without a claim about how far along we are.
            let t = ui.input(|i| i.time) as f32;
            let band = (sw * 0.34).max(10.0);
            let pos  = ((t * 0.55).fract()) * (sw + band) - band;
            let bx0  = (seg.left() + pos).max(seg.left());
            let bx1  = (seg.left() + pos + band).min(seg.right());
            if bx1 > bx0 {
                p.rect_filled(egui::Rect::from_min_max(egui::pos2(bx0, seg.top()),
                                                       egui::pos2(bx1, seg.bottom())),
                              2.0, fill.gamma_multiply(0.45));
            }
            ui.ctx().request_repaint();
        }
        p.rect_stroke(seg, 2.0, egui::Stroke::new(theme::BORDER_W, edge));
        x += sw + gap;
    }

    // Labels under the segments, on the same weights.
    let (lrect, _) = ui.allocate_exact_size(egui::vec2(w, sz(12.0)), egui::Sense::hover());
    let font = egui::FontId::proportional(sz(theme::text::MICRO));
    let p = ui.painter();
    let mut x = lrect.left();
    for (i, ph) in Phase::WORKING.iter().enumerate() {
        let sw = usable * PHASE_WEIGHTS[i];
        let col = if current.as_u8() == ph.as_u8() { theme::warn() }
                  else if current.as_u8() > ph.as_u8() { theme::text_muted() }
                  else { theme::text_faint() };
        p.text(egui::pos2(x + sw / 2.0, lrect.center().y), egui::Align2::CENTER_CENTER,
               ph.label(), font.clone(), col);
        x += sw + gap;
    }
}

/// Measured per-phase durations under the finished track, on the same segment widths.
fn phase_times(ui: &mut egui::Ui, secs: &[Option<f32>; 4]) {
    let w = ui.available_width();
    let (rect, _) = ui.allocate_exact_size(egui::vec2(w, sz(12.0)), egui::Sense::hover());
    let usable = (w - 2.0 * 3.0).max(4.0);
    let font = egui::FontId::new(sz(theme::text::MICRO), egui::FontFamily::Monospace);
    // The slowest phase is the one worth noticing.
    let worst = secs.iter().flatten().copied().fold(0.0_f32, f32::max);
    let p = ui.painter();
    let mut x = rect.left();
    for (i, s) in secs.iter().enumerate() {
        let sw = usable * PHASE_WEIGHTS[i];
        if let Some(v) = s {
            let col = if *v >= worst && worst > 0.0 { theme::warn() } else { theme::text_faint() };
            p.text(egui::pos2(x + sw / 2.0, rect.center().y), egui::Align2::CENTER_CENTER,
                   format!("{v:.1} s"), font.clone(), col);
        }
        x += sw + 2.0;
    }
}

/// What the run is doing right now, and how fast.
fn live_line(ui: &mut egui::Ui, view: &InferView, phase: Phase, ctx: &InferContext) {
    ui.horizontal(|ui| {
        let left = match (phase, view.progress()) {
            (Phase::Score, Some((d, t))) => format!("window {d} of {t}"),
            (Phase::Bake, _)      => ctx.duration_s.map_or_else(
                || "reading the recording".into(), |d| format!("reading {}", fmt_hms(d))),
            (Phase::Tensorize, _) => ctx.tensor_shape.map_or_else(
                || "building tensor".into(), |(r, l)| format!("building tensor · {r} × {l}")),
            (Phase::Load, _)      => "loading the model".into(),
            _ => "scoring".into(),
        };
        ui.label(egui::RichText::new(left).size(sz(theme::text::TICK)));
        if let Some(s) = view.run_stats() {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let mut txt = format!("{:.0} win/s", s.windows_per_s);
                if let Some(eta) = s.eta_s { txt = format!("{txt} · ETA {}", fmt_eta(eta)); }
                ui.label(egui::RichText::new(txt).num().size(sz(theme::text::MICRO))
                             .color(theme::text_faint()));
            });
        }
    });
}

/// The run's own numbers, which RESULT used to carry as KPI tiles.  They are facts about the
/// program, so they belong here — and moving them frees that space for facts about the night.
fn run_summary(ui: &mut egui::Ui, p: &DocPredictions) {
    ui.horizontal(|ui| {
        let secs = p.elapsed.as_secs_f32();
        ui.label(egui::RichText::new(format!("{} windows in {}", p.windows, fmt_dur(p.elapsed)))
                     .num().size(sz(theme::text::TICK)).color(theme::success()));
        if secs > 0.0 {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(egui::RichText::new(format!("{:.0} win/s", p.windows as f32 / secs))
                             .num().size(sz(theme::text::MICRO)).color(theme::text_faint()));
            });
        }
    });
}

/// What a run is about to cost, stated before committing to it.
///
/// The tensor is `[windows, rows, len]` f32 built in one piece — for a night of PSG that is
/// ~150 MiB, and it used to be allocated with no warning at all.  Every term comes from the
/// compiled plan, so the forecast is free.
fn forecast_box(ui: &mut egui::Ui, windows: usize, rows: usize, len: usize, bytes: usize) {
    egui::Frame::none()
        .fill(theme::surface())
        .stroke(egui::Stroke::new(theme::BORDER_W, theme::border()))
        .rounding(theme::RADIUS)
        .inner_margin(egui::Margin::symmetric(theme::space::PAD_X, theme::space::PAD_Y))
        .show(ui, |ui| {
            kv_row(ui, "Windows", &windows.to_string(), None, theme::text_faint());
            kv_row(ui, "Tensor", &format!("{rows} × {len} × f32"), None, theme::text_faint());
            let big = bytes >= 512 << 20;
            ui.horizontal(|ui| {
                ui.add_sized([sz(56.0), sz(12.0)], egui::Label::new(
                    egui::RichText::new("Memory").size(sz(theme::text::TICK))
                        .color(theme::text_faint())));
                ui.label(egui::RichText::new(format!("≈ {}", fmt_bytes(bytes)))
                             .num().size(sz(theme::text::TICK))
                             .color(if big { theme::warn() } else { theme::text_primary() }));
            });
        });
}

/// `151 MiB` — a byte count at the scale a person reads.
fn fmt_bytes(b: usize) -> String {
    const K: f64 = 1024.0;
    let v = b as f64;
    if      v >= K * K * K { format!("{:.1} GiB", v / (K * K * K)) }
    else if v >= K * K     { format!("{:.0} MiB", v / (K * K)) }
    else if v >= K         { format!("{:.0} KiB", v / K) }
    else                   { format!("{b} B") }
}

/// The CONTRACT header's LED and its one-line outcome.
///
/// Three states, because the question has three answers: it fits exactly, it fits but
/// something had to bend, or it cannot run at all.  The old module hardcoded
/// `StageStatus::Off` here — a light that could never turn on, on the one module whose
/// status is both computable and load-bearing.
fn contract_verdict(state: Option<&ContractState>) -> (StageStatus, String) {
    match state {
        None => (StageStatus::Off, String::new()),
        Some(ContractState::Failed(_)) => (StageStatus::Error, "cannot run".into()),
        Some(ContractState::Fits(plan)) => {
            let n = plan.adaptations.len();
            if n == 0 { (StageStatus::On, "fits exactly".into()) }
            else { (StageStatus::Busy,
                    format!("fits · {n} adaptation{}", if n == 1 { "" } else { "s" })) }
        }
    }
}

/// What the model reads against what it emits, drawn rather than tabulated.
///
/// SleepFM reads 300 s of context and emits a stage every 5 s — sixty predictions per window.
/// As four numbers in a grid (`Window 300 s · Hop 300 s · Grain 1/5 s`) that relationship has
/// to be reconstructed by the reader; as a bar with sixty ticks under it, it is simply
/// visible.  It also gives the 30 s clinical-epoch mismatch somewhere to live.
fn cadence_strip(ui: &mut egui::Ui, m: &ModelManifest) {
    let window = m.input.window_s;
    let grain  = m.output.span_s.unwrap_or(window);
    let emits  = if grain > 0.0 { (window / grain).round().max(1.0) as usize } else { 1 };

    egui::Frame::none()
        .fill(theme::surface())
        .stroke(egui::Stroke::new(theme::BORDER_W, theme::border()))
        .rounding(theme::RADIUS)
        .inner_margin(egui::Margin::symmetric(theme::space::PAD_X, theme::space::PAD_Y))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new(format!("reads {}", fmt_secs(window)))
                             .size(sz(theme::text::SMALL)).strong());
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let what = if emits == 1 { "1 class".to_string() }
                               else { format!("{emits} × {}", fmt_secs(grain)) };
                    ui.label(egui::RichText::new(format!("emits {what}"))
                                 .size(sz(theme::text::SMALL)).color(theme::text_muted()));
                });
            });
            ui.add_space(theme::space::XS);

            let w = ui.available_width().max(24.0);
            let (rect, _) = ui.allocate_exact_size(egui::vec2(w, 18.0), egui::Sense::hover());
            let p = ui.painter();
            // The context window.
            let bar = egui::Rect::from_min_size(rect.min, egui::vec2(w, 10.0));
            p.rect_filled(bar, 2.0, theme::accent_weak());
            p.rect_stroke(bar, 2.0, egui::Stroke::new(theme::BORDER_W, theme::accent()));
            // One tick per emitted prediction, capped so a fine grain stays legible rather
            // than collapsing into a solid block that says nothing.
            let ticks = emits.min(w as usize / 2).max(1);
            let step  = w / ticks as f32;
            for i in 0..ticks {
                let x = rect.left() + i as f32 * step;
                p.rect_filled(egui::Rect::from_min_size(egui::pos2(x, rect.top() + 12.0),
                                                        egui::vec2((step - 1.0).max(1.0), 6.0)),
                              0.5, theme::categorical(0).gamma_multiply(0.62));
            }
        });

    // 5 s is not the epoch anyone will compare this against.
    if grain > 0.0 && grain < 30.0 && crate::infer::sleep::stage_roles(&m.output.labels).is_some() {
        ui.add_space(theme::space::XS);
        ui.label(egui::RichText::new(
            "Clinical scoring uses 30 s epochs — the result can aggregate to them.")
            .size(sz(theme::text::TICK)).color(theme::text_muted()));
    }
}

/// The compiled contract's working: what happens to the signal, and which of *this
/// recording's* channels landed in which group.
fn contract_body(ui: &mut egui::Ui, m: &ModelManifest,
                 plan: &crate::infer::tensorize::TensorPlan,
                 ctx: &InferContext, span: Span) {
    let signal   = |ui: &mut egui::Ui| contract_signal(ui, m, plan, ctx);
    let channels = |ui: &mut egui::Ui| contract_channels(ui, plan, ctx, span);

    if span.two_col() {
        // Wide: the two halves side by side.  The signal column is capped — a three-row
        // key/value list spread over 700 px is harder to read, not easier — and the channel
        // map takes the surplus, because there more width genuinely means more legible.
        let total = ui.available_width();
        let left  = (total * 0.42).clamp(180.0, 340.0);
        ui.horizontal_top(|ui| {
            ui.allocate_ui(egui::vec2(left, 0.0), |ui| { ui.vertical(signal); });
            ui.add_space(theme::space::LG);
            ui.vertical(channels);
        });
    } else {
        signal(ui);
        ui.add_space(theme::space::MD);
        channels(ui);
    }

    if let Some(pt) = m.input.patch {
        ui.add_space(theme::space::XS);
        ui.label(egui::RichText::new(format!("{} s patches", pt.len_s))
                     .size(sz(theme::text::TICK)).color(theme::text_faint()));
    }
}

/// Rate, scaling and length — including the normalization the old module never mentioned.
fn contract_signal(ui: &mut egui::Ui, m: &ModelManifest,
                   plan: &crate::infer::tensorize::TensorPlan, ctx: &InferContext) {
    sub_head(ui, "SIGNAL", None);
    ui.add_space(theme::space::XS);

    let resampled = plan.adaptations.iter().find_map(|a| match a {
        crate::infer::Adaptation::Resampled { from_hz, to_hz } => Some((*from_hz, *to_hz)),
        _ => None,
    });
    match resampled {
        Some((from, to)) => {
            let how = match m.input.resample {
                crate::dsp::ResampleMethod::Linear => "linear",
                _                                  => "polyphase",
            };
            kv_row(ui, "Rate", &format!("{} → {} Hz", fmt_hz(from), fmt_hz(to)), Some(how),
                   theme::warn());
        }
        None => kv_row(ui, "Rate", &format!("{} Hz", fmt_hz(m.input.sfreq_hz)),
                       Some("already matches"), theme::text_faint()),
    }

    // Normalization is a transform applied to the user's data before the model sees it, and
    // it was reported nowhere in the old module.
    let norm = plan.adaptations.iter().find_map(|a| match a {
        crate::infer::Adaptation::Normalized { mode, .. }      => Some((*mode, "by model")),
        crate::infer::Adaptation::NormalizeSkipped { mode }    => Some((*mode, "already applied")),
        _ => None,
    });
    match norm {
        Some((mode, note)) => kv_row(ui, "Scaling", &format!("{mode:?} / window"), Some(note),
                                     theme::warn()),
        None => kv_row(ui, "Scaling", "none", Some("baked into graph"), theme::text_faint()),
    }

    if let Some(dur) = ctx.duration_s {
        let windows = ctx.windows.unwrap_or(0);
        kv_row(ui, "Length", &fmt_hms(dur),
               Some(&format!("{windows} window{}", if windows == 1 { "" } else { "s" })),
               theme::text_faint());
    }
}

/// Which of this recording's channels the model will actually see, per group.
///
/// This is the module's reason to exist.  `TensorPlan` resolves the source channel behind
/// every tensor row (`None` = zero padding) and the row range of every group; the old module
/// reduced all of it to a chip reading `all × BAS`.  Group resolution is subtle — an explicit
/// channel name beats a kind inference precisely so a chin EMG declared in µV is not
/// swallowed by a brain-signal group listed first — and a mis-assignment produces a
/// plausible wrong answer, which is the worst failure this pane can have.
fn contract_channels(ui: &mut egui::Ui, plan: &crate::infer::tensorize::TensorPlan,
                     ctx: &InferContext, span: Span) {
    let rows   = plan.rows();
    let used   = rows.iter().flatten().count();
    let total  = ctx.channel_names.len();
    sub_head(ui, "CHANNELS", Some((format!("{used} of {total} matched"),
                                   if used == total { theme::success() } else { theme::warn() })));
    ui.add_space(theme::space::XS);

    let mut claimed = vec![false; total];
    for (gi, (name, range)) in plan.groups().iter().enumerate() {
        let members: Vec<&str> = range.clone().filter_map(|r| rows.get(r).copied().flatten())
            .map(|i| { if i < total { claimed[i] = true; } ctx.channel_names[i].as_str() })
            .collect();
        let pad = range.len() - members.len();
        group_row(ui, theme::categorical(gi), name, members.len(), pad, &members, span);
    }

    // Channels no group took.  Shown rather than omitted: "my EOG is missing from the
    // result" is answered here, and nowhere else.
    let spare: Vec<&str> = claimed.iter().enumerate().filter(|(_, c)| !**c)
        .map(|(i, _)| ctx.channel_names[i].as_str()).collect();
    if !spare.is_empty() {
        group_row(ui, theme::led_off(), "not used", spare.len(), 0, &spare, span);
    }
}

/// One group of the channel map: swatch, name, count, then its channels.
fn group_row(ui: &mut egui::Ui, color: egui::Color32, name: &str,
             n: usize, pad: usize, members: &[&str], span: Span) {
    let head = |ui: &mut egui::Ui| {
        let (sw, _) = ui.allocate_exact_size(egui::vec2(SWATCH, SWATCH), egui::Sense::hover());
        ui.painter().rect_filled(sw, 2.0, color);
        ui.label(egui::RichText::new(name).size(sz(theme::text::TICK)).strong());
        let count = if pad > 0 { format!("{n} + {pad} pad") } else { n.to_string() };
        ui.label(egui::RichText::new(count).size(sz(theme::text::MICRO))
                     .color(theme::text_faint()));
    };
    let chans = |ui: &mut egui::Ui| {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(theme::space::XS, theme::space::XS);
            if members.is_empty() && pad == 0 {
                ui.label(egui::RichText::new("—").size(sz(theme::text::TICK))
                             .color(theme::text_faint()));
            }
            for c in members { chan_tag(ui, c, false); }
            for _ in 0..pad  { chan_tag(ui, "zero-pad", true); }
        });
    };

    if span.tabular() {
        // Wide enough for the map to stop being a list and become a table.
        ui.horizontal_top(|ui| {
            ui.allocate_ui(egui::vec2(sz(112.0), 0.0), |ui| { ui.horizontal(head); });
            ui.add_space(theme::space::SM);
            ui.vertical(chans);
        });
    } else {
        ui.horizontal(head);
        ui.horizontal(|ui| {
            // Align the tags under the group's name, past its swatch.
            ui.add_space(SWATCH + theme::space::SM);
            ui.vertical(chans);
        });
    }
    ui.add_space(theme::space::XS);
}

/// One channel name in the map.  A padded row is dashed and muted — it is a row the model
/// will read as zeros, which is worth looking different from a real signal.
fn chan_tag(ui: &mut egui::Ui, text: &str, pad: bool) {
    let col    = if pad { theme::text_faint() } else { theme::text_muted() };
    let font   = egui::FontId::new(sz(theme::text::MICRO), egui::FontFamily::Monospace);
    let galley = ui.fonts(|f| f.layout_no_wrap(text.to_owned(), font, col));
    let padxy  = egui::vec2(4.0, 1.0);
    let (rect, _) = ui.allocate_exact_size(galley.size() + padxy * 2.0, egui::Sense::hover());
    let p = ui.painter();
    if !pad { p.rect_filled(rect, 2.0, theme::control()); }
    p.rect_stroke(rect, 2.0, egui::Stroke::new(theme::BORDER_W,
                  if pad { theme::border_strong() } else { theme::border() }));
    p.galley(rect.min + padxy, galley, col);
}

/// A small caps sub-heading inside a module, with an optional right-aligned readout.
fn sub_head(ui: &mut egui::Ui, title: &str, right: Option<(String, egui::Color32)>) {
    ui.horizontal(|ui| {
        ui.label(egui::RichText::new(title).size(sz(theme::text::MICRO))
                     .color(theme::text_faint()));
        if let Some((text, col)) = right {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(egui::RichText::new(text).size(sz(theme::text::MICRO)).color(col));
            });
        }
    });
}

/// `Key   value   note` — the signal rows.
fn kv_row(ui: &mut egui::Ui, key: &str, val: &str, note: Option<&str>, note_col: egui::Color32) {
    ui.horizontal(|ui| {
        ui.add_sized([sz(56.0), sz(12.0)], egui::Label::new(
            egui::RichText::new(key).size(sz(theme::text::TICK)).color(theme::text_faint())));
        ui.label(egui::RichText::new(val).num().size(sz(theme::text::TICK)));
        if let Some(n) = note {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(egui::RichText::new(n).size(sz(theme::text::MICRO)).color(note_col));
            });
        }
    });
}

/// A bordered notice with a leading glyph, tinted by severity.
fn callout(ui: &mut egui::Ui, color: egui::Color32, glyph: &str, text: &str) {
    egui::Frame::none()
        .fill(theme::surface())
        .stroke(egui::Stroke::new(theme::BORDER_W, theme::border()))
        .rounding(theme::RADIUS)
        .inner_margin(egui::Margin::symmetric(theme::space::PAD_X, theme::space::PAD_Y))
        .show(ui, |ui| {
            ui.horizontal_top(|ui| {
                ui.label(egui::RichText::new(glyph).size(sz(theme::text::SMALL)).color(color));
                ui.label(egui::RichText::new(text).size(sz(theme::text::TICK)).color(color));
            });
        });
}

/// `300 s` / `5 min` — seconds, in the unit that reads.
fn fmt_secs(s: f64) -> String {
    if s >= 120.0 && (s % 60.0).abs() < 1e-6 { format!("{} min", (s / 60.0).round() as i64) }
    else if s >= 1.0 && (s - s.round()).abs() < 1e-6 { format!("{} s", s.round() as i64) }
    else { format!("{s:.1} s") }
}

/// `7 h 12 m` / `59 m 04 s` — a recording's length.
fn fmt_hms(secs: f64) -> String {
    let t = secs.max(0.0).round() as u64;
    let (h, m, s) = (t / 3600, (t % 3600) / 60, t % 60);
    if h > 0 { format!("{h} h {m:02} m") } else { format!("{m} m {s:02} s") }
}

/// The MODEL module with nothing loaded: one list of every model on this computer, then
/// the ways to get more.
///
/// One list, not one per provenance.  Separate RECENT / IN THIS PROJECT / INSTALLED sections
/// made a model jump between headings once it was used, and showed two identical "sleepfm"
/// rows with nothing to tell them apart.  Where a model came from is a tag on its row;
/// recency survives as the order, because a model is picked from a small stable set — you
/// run the same two or three against everything.
fn model_empty(ui: &mut egui::Ui, view: &mut InferView) {
    ui.label(egui::RichText::new("No model loaded").size(sz(theme::text::SUBHEAD))
                 .color(theme::text_faint()));

    let installed = crate::paths::installed_manifests();
    let entries = model_entries(&recents(), &installed, &crate::paths::zoo_manifests(),
                                &crate::paths::models_dir(),
                                crate::paths::user_models_dir().as_deref());
    // The same model in two places (a developer export and an installed copy) is one row:
    // the user picks a *model*, and which copy runs is decided by a fixed rule, not by them.
    let entries = collapse_copies(&entries, |p| manifest_brief(p).map(|b| b.name));
    if !entries.is_empty() {
        ui.add_space(theme::space::SM);
        ui.label(egui::RichText::new(format!("MODELS · {}", entries.len()))
                     .size(sz(theme::text::MICRO)).color(theme::text_faint()));
        ui.add_space(theme::space::XS);
        for (path, source, others) in &entries {
            model_row(ui, view, path, *source, others);
        }
        ui.add_space(theme::space::SM);
    }

    // The count answers "do I already have it?" before the window is even opened.
    let get = if installed.is_empty() { format!("{}  Get models…", icon::DOWNLOAD_SIMPLE) }
              else { format!("{}  Get models…  ({} installed)", icon::DOWNLOAD_SIMPLE, installed.len()) };
    if ui.add_sized([ui.available_width(), 0.0], egui::Button::new(get))
         .on_hover_text("Download a model from its authors and convert it on this computer")
         .clicked()
    {
        super::model_library::open();
        // The window is drawn by `App` after the panes; without this it would only appear
        // on the next input event.
        ui.ctx().request_repaint();
    }

    if ui.add_sized([ui.available_width(), 0.0], egui::Button::new("Load from file…"))
         .on_hover_text("Choose a model manifest (.json); it names the graphs beside it")
         .clicked()
    {
        pick_model(view);
    }
}

/// Where a listed model lives — shown as a tag, since the same model can exist in more
/// than one place (a project export and an installed copy).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ModelSource {
    /// Installed for this user by Get models.
    Installed,
    /// In the project's own `models/` (a developer export).
    Project,
    /// A manifest loaded from anywhere else.
    File,
}

impl ModelSource {
    /// Which copy wins when one model exists in several places: the installed one (what a
    /// user of a release has, converted and checked on this machine), then a project export,
    /// then a loose file.
    fn rank(self) -> u8 {
        match self { Self::Installed => 0, Self::Project => 1, Self::File => 2 }
    }

    /// A sentence for the loaded-model card: where this copy came from.
    fn origin(self) -> &'static str {
        match self {
            Self::Installed => "Installed with Get models",
            Self::Project   => "Developer copy, from the source tree's models/ folder",
            Self::File      => "Opened from a file",
        }
    }

    /// The row's tag — only for the unusual cases.  An installed model is the normal case
    /// for every user of a release, so it carries no tag at all: a tag on every row is a word
    /// to decode on every row.  A developer copy only exists in a source checkout (a release
    /// ships no models), and a file-loaded model is one the user chose by hand.
    fn tag(self) -> Option<&'static str> {
        match self { Self::Installed => None, Self::Project => Some("dev copy"), Self::File => Some("from file") }
    }

    fn of(path: &std::path::Path, project_dir: &std::path::Path, user_dir: Option<&std::path::Path>) -> Self {
        if user_dir.is_some_and(|u| path.starts_with(u)) { Self::Installed }
        else if path.starts_with(project_dir)              { Self::Project }
        else                                               { Self::File }
    }
}

/// Every model on this computer, once each: recently used first (most recent on top), then
/// installed, then the project's, each group in its discovery order.
fn model_entries(
    recent:      &[std::path::PathBuf],
    installed:   &[std::path::PathBuf],
    project:     &[std::path::PathBuf],
    project_dir: &std::path::Path,
    user_dir:    Option<&std::path::Path>,
) -> Vec<(std::path::PathBuf, ModelSource)> {
    let mut out: Vec<(std::path::PathBuf, ModelSource)> = Vec::new();
    for p in recent.iter().chain(installed).chain(project) {
        if !out.iter().any(|(q, _)| q == p) {
            out.push((p.clone(), ModelSource::of(p, project_dir, user_dir)));
        }
    }
    out
}

/// Fold copies of the same model (same manifest `name`) into one row each.
///
/// The row keeps the position of the model's first appearance — so recency still orders the
/// list — but runs the best-ranked copy ([`ModelSource::rank`]); the rest are returned beside
/// it so the row can say they exist.  A manifest whose name cannot be read is never merged.
fn collapse_copies(
    entries: &[(std::path::PathBuf, ModelSource)],
    name:    impl Fn(&std::path::Path) -> Option<String>,
) -> Vec<(std::path::PathBuf, ModelSource, Vec<std::path::PathBuf>)> {
    // (model name, every copy of it in list order)
    type Group = (Option<String>, Vec<(std::path::PathBuf, ModelSource)>);
    let mut groups: Vec<Group> = Vec::new();
    for (p, src) in entries {
        let n = name(p);
        match groups.iter_mut().find(|(g, _)| n.is_some() && *g == n) {
            Some((_, copies)) => copies.push((p.clone(), *src)),
            None              => groups.push((n, vec![(p.clone(), *src)])),
        }
    }
    groups.into_iter().map(|(_, mut copies)| {
        copies.sort_by_key(|(_, s)| s.rank());            // stable: ties keep list order
        let (best, src) = copies.remove(0);
        (best, src, copies.into_iter().map(|(p, _)| p).collect())
    }).collect()
}

/// `~/…` for a path under the home directory — the readable form of a location.
fn pretty_path(p: &std::path::Path) -> String {
    match std::env::var_os("HOME").map(std::path::PathBuf::from) {
        Some(h) if p.starts_with(&h) => format!("~/{}", p.strip_prefix(&h).unwrap_or(p).display()),
        _ => p.display().to_string(),
    }
}

/// What a row needs from a manifest — read once per file version, not every frame.
#[derive(Clone)]
struct ManifestBrief { name: String, restrictive: bool, licence: Option<String> }

/// One cached read: the manifest path, the modification time it was read at, the result.
type BriefEntry = (std::path::PathBuf, Option<std::time::SystemTime>, Option<ManifestBrief>);

/// Per-path cache of [`ManifestBrief`], keyed on modification time so a reinstall shows up.
static BRIEFS: std::sync::Mutex<Vec<BriefEntry>> = std::sync::Mutex::new(Vec::new());

/// The manifest's own name and licence; `None` if it cannot be read (the row then falls back
/// to the directory name, and loading it reports the actual error).
fn manifest_brief(path: &std::path::Path) -> Option<ManifestBrief> {
    let mtime = std::fs::metadata(path).and_then(|m| m.modified()).ok();
    let mut cache = BRIEFS.lock().ok()?;
    if let Some((_, t, b)) = cache.iter().find(|(p, _, _)| p == path) {
        if *t == mtime { return b.clone(); }
    }
    let brief = std::fs::read_to_string(path).ok()
        .and_then(|s| serde_json::from_str::<ModelManifest>(&s).ok())
        .map(|m| ManifestBrief { restrictive: m.licence_is_restrictive(), licence: m.license.clone(), name: m.name });
    cache.retain(|(p, _, _)| p != path);
    cache.push((path.to_path_buf(), mtime, brief.clone()));
    brief
}

/// One pickable model: its name, where it lives, and a NON-COMMERCIAL mark when its licence
/// says so — the mark belongs at the point of choice, not only after loading.
fn model_row(ui: &mut egui::Ui, view: &mut InferView, path: &std::path::Path, source: ModelSource,
             others: &[std::path::PathBuf]) {
    let brief = manifest_brief(path);
    let name  = brief.as_ref().map(|b| b.name.clone()).unwrap_or_else(|| recent_label(path));

    let mut job = egui::text::LayoutJob::default();
    let fmt = |size: f32, color: egui::Color32| egui::TextFormat {
        font_id: egui::FontId::proportional(sz(size)), color, ..Default::default()
    };
    job.append(&name, 0.0, fmt(theme::text::BODY, theme::text_primary()));
    if let Some(tag) = source.tag() {
        job.append(tag, 8.0, fmt(theme::text::SMALL, theme::text_faint()));
    }
    if brief.as_ref().is_some_and(|b| b.restrictive) {
        job.append("NC", 6.0, fmt(theme::text::MICRO, theme::warn()));
    }

    let mut hover = format!("{}\n{}", source.origin(), pretty_path(path.parent().unwrap_or(path)));
    if let Some(l) = brief.as_ref().and_then(|b| b.licence.as_deref()) {
        hover = format!("{l}\n{hover}");
    }
    if !others.is_empty() {
        hover.push_str("\n\nAnother copy of this model is not used:");
        for o in others { hover.push_str(&format!("\n{}", pretty_path(o.parent().unwrap_or(o)))); }
    }
    let r = ui.add_sized([ui.available_width(), 0.0],
                         egui::Button::new(job).wrap_mode(egui::TextWrapMode::Truncate));
    if r.on_hover_text(hover).clicked() {
        load_manifest(view, path.to_path_buf());
    }
}

/// The MODEL module with a model loaded — its identity, what it predicts, and where it
/// came from.
///
/// Everything here is about the *model*.  The manifest version, the stage count and the file
/// paths are diagnostics about our own format: they move to the name's tooltip, and reappear
/// unconditionally in the error state, which is the only place they are load-bearing.
fn model_card(ui: &mut egui::Ui, view: &mut InferView, loaded: &LoadedModel, span: Span) {
    let m = &loaded.manifest;

    let name_block = |ui: &mut egui::Ui| {
        ui.vertical(|ui| {
            ui.spacing_mut().item_spacing.y = theme::space::XS;
            let file = |p: &std::path::Path| p.file_name().and_then(|s| s.to_str())
                                              .unwrap_or("?").to_string();
            let mut diag = format!("manifest v{} · {} stage(s)\n{}",
                                   m.version, m.stages().len(), loaded.path.to_string_lossy());
            if let Some(g) = &loaded.graph { diag.push_str(&format!("\ngraph: {}", file(g))); }
            ui.label(egui::RichText::new(&m.name).size(sz(theme::text::SUBHEAD)).strong())
              .on_hover_text(diag);
            ui.label(egui::RichText::new(task_line(m)).size(sz(theme::text::SMALL))
                         .color(theme::text_muted()));
            // Where this copy lives, always visible: the same model can exist in more than one
            // place, and "which one is running?" should never need a tooltip to answer.
            let dir = loaded.path.parent().unwrap_or(&loaded.path);
            let src = ModelSource::of(&loaded.path, &crate::paths::models_dir(),
                                      crate::paths::user_models_dir().as_deref());
            ui.label(egui::RichText::new(format!("{}  {} · {}", icon::FOLDER_SIMPLE, src.origin(), pretty_path(dir)))
                         .size(sz(theme::text::SMALL)).color(theme::text_faint()))
              .on_hover_text(dir.to_string_lossy());
        });
    };

    // Name (+ task) left, the change button pinned right; trust rows join them on the same
    // row once there is width for a second column.
    ui.horizontal_top(|ui| {
        name_block(ui);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::TOP), |ui| {
            if ui.button("Change…")
                 .on_hover_text("Choose a different model manifest").clicked()
            {
                pick_model(view);
            }
            if span.two_col() {
                ui.add_space(theme::space::LG);
                // `top_down(Align::Max)` right-aligns each row against the pane edge without
                // any row itself having to know which side it is on.
                ui.with_layout(egui::Layout::top_down(egui::Align::Max), |ui| {
                    ui.spacing_mut().item_spacing.y = theme::space::XS;
                    trust_rows(ui, m);
                });
            }
        });
    });

    // Class swatches — the colour key for the whole pane.  Introducing them here means that
    // by the time a hypnogram or a distribution bar appears, its colours are already learnt.
    if !m.output.labels.is_empty() {
        ui.add_space(theme::space::SM);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(theme::space::SM, theme::space::SM);
            for (i, label) in m.output.labels.iter().enumerate() {
                class_chip(ui, label, theme::categorical(i));
            }
        });
    }

    if !span.two_col() {
        ui.add_space(theme::space::SM);
        ui.vertical(|ui| {
            ui.spacing_mut().item_spacing.y = theme::space::XS;
            trust_rows(ui, m);
        });
    }
}

/// `Sleep staging · 5 stages · 128 Hz` — what this model does, in the user's terms.
///
/// Built from the presentation, the label count and the contract rather than from the free
/// text `name`, so it is true even for a manifest whose author named it something opaque.
fn task_line(m: &ModelManifest) -> String {
    let kind = match m.presentation(None) {
        crate::infer::manifest::Presentation::Detection     => "Detection",
        crate::infer::manifest::Presentation::StateSequence => "Classification",
    };
    let n = m.output.labels.len().max(m.output.dim);
    let unit = if crate::infer::sleep::stage_roles(&m.output.labels).is_some() { "stages" }
               else { "classes" };
    format!("{kind} · {n} {unit} · {} Hz", fmt_hz(m.input.sfreq_hz))
}

/// A sample rate without a pointless decimal: `128`, but `12.5` when it earns one.
fn fmt_hz(hz: f32) -> String {
    if (hz - hz.round()).abs() < 1e-3 { format!("{}", hz.round() as i64) }
    else                              { format!("{hz:.1}") }
}

/// Provenance: how far this export drifted from its reference, what the licence permits, and
/// where it came from.  All three are in the manifest and none of them used to be shown.
fn trust_rows(ui: &mut egui::Ui, m: &ModelManifest) {
    // `ui.horizontal`, never `with_layout(.., Align::Center)`.  That `Align` is the
    // **cross**-axis one — vertical, for a horizontal layout — and inside a `ScrollArea` the
    // available rect runs to the bottom of the pane, so `Center` drops the row hundreds of
    // pixels down and lets it eat the height everything below it needed.
    let row = |ui: &mut egui::Ui, glyph: &str, text: String, col: egui::Color32, hover: &str| {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = theme::space::SM;
            ui.label(egui::RichText::new(glyph).size(sz(theme::text::SMALL)).color(col));
            ui.label(egui::RichText::new(text).size(sz(theme::text::TICK)).color(col));
        }).response.on_hover_text(hover);
    };

    // Parity against the reference implementation — the strongest evidence available that
    // this graph still computes what its author trained.
    if let Some(e) = m.max_abs_error() {
        row(ui, icon::CHECK, format!("matches reference {e:.1e}"), theme::success(),
            "Largest deviation this export measured against the original implementation");
    }
    if let Some(l) = &m.license {
        let restrictive = m.licence_is_restrictive();
        let col = if restrictive { theme::warn() } else { theme::text_faint() };
        let glyph = if restrictive { icon::WARNING } else { icon::SCALES };
        row(ui, glyph, l.clone(), col,
            if restrictive { "This licence restricts what results may be used for" }
            else { "The model's licence, as declared by its manifest" });
    }
    if let Some(s) = &m.source {
        // Show the repo/host, not the whole URL — the full thing is one hover away.
        let short = s.rsplit('/').take(2).collect::<Vec<_>>().into_iter()
                     .rev().collect::<Vec<_>>().join("/");
        let short = short.trim_end_matches(".git").to_string();
        row(ui, icon::LINK, short, theme::text_faint(), s);
    }
}

/// A class swatch + name, coloured by [`theme::categorical`] — the same index-keyed colour
/// the timeline lanes and distribution bars use.
fn class_chip(ui: &mut egui::Ui, label: &str, color: egui::Color32) {
    let font   = egui::FontId::proportional(sz(theme::text::SMALL));
    let galley = ui.fonts(|f| f.layout_no_wrap(label.to_owned(), font, theme::text_primary()));
    let pad    = egui::vec2(6.0, 2.0);
    let (sw, gap) = (SWATCH, theme::space::SM);
    let size = egui::vec2(galley.size().x + sw + gap + pad.x * 2.0, galley.size().y + pad.y * 2.0);
    let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
    let p = ui.painter();
    p.rect_filled(rect, theme::RADIUS_SM, theme::control());
    p.rect_stroke(rect, theme::RADIUS_SM, egui::Stroke::new(theme::BORDER_W, theme::border()));
    let cy = rect.center().y;
    p.rect_filled(egui::Rect::from_center_size(egui::pos2(rect.left() + pad.x + sw / 2.0, cy),
                                               egui::vec2(sw, sw)), 2.0, color);
    p.galley(egui::pos2(rect.left() + pad.x + sw + gap, rect.top() + pad.y),
             galley, theme::text_primary());
}

/// One non-foldable instrument module: an accent glyph + caps title with a right-aligned
/// status LED and a hairline rule, then its body.  The inference pane's answer to the DSP
/// tools panel's foldable `section` — same visual family, but nothing here collapses.
fn module(ui: &mut egui::Ui, glyph: &str, title: &str, status: StageStatus,
          body: impl FnOnce(&mut egui::Ui)) {
    module_titled(ui, glyph, title, status, "", body);
}

/// A module whose header also carries a short **verdict** to the left of its LED — the
/// outcome, stated where the light is, so the two can never say different things.
fn module_titled(ui: &mut egui::Ui, glyph: &str, title: &str, status: StageStatus,
                 verdict: &str, body: impl FnOnce(&mut egui::Ui)) {
    ui.add_space(theme::space::LG);        // clear separation between modules
    module_header(ui, glyph, title, status, verdict);
    ui.add_space(theme::space::MD);        // header rule → body
    body(ui);
    ui.add_space(theme::space::XS);
}

/// Paint a module header: `glyph  TITLE` on the left (accent glyph, muted caps), a status
/// LED at the right edge, and a hairline beneath separating it from the body.
fn module_header(ui: &mut egui::Ui, glyph: &str, title: &str, status: StageStatus,
                 verdict: &str) {
    let w = ui.available_width();
    let (rect, _) = ui.allocate_exact_size(egui::vec2(w, sz(21.0)), egui::Sense::hover());
    let font_g = egui::FontId::proportional(sz(theme::text::BODY));
    let font_t = egui::FontId::proportional(sz(theme::text::SMALL));
    let gw = ui.fonts(|f| f.layout_no_wrap(glyph.to_owned(), font_g.clone(), theme::accent()).size().x);

    let cy = rect.center().y;
    let p = ui.painter();
    let mut x = rect.left();
    p.text(egui::pos2(x, cy), egui::Align2::LEFT_CENTER, glyph, font_g, theme::accent());
    x += gw + 6.0;
    p.text(egui::pos2(x, cy), egui::Align2::LEFT_CENTER, title, font_t, theme::text_muted());

    // Verdict, just inside the LED and tinted to match it.
    if !verdict.is_empty() {
        p.text(egui::pos2(rect.right() - 14.0, cy), egui::Align2::RIGHT_CENTER, verdict,
               egui::FontId::proportional(sz(theme::text::MICRO)), status.color());
    }

    // Status LED, right-aligned.
    let c = egui::pos2(rect.right() - 3.0, cy);
    let col = status.color();
    if status != StageStatus::Off { p.circle_filled(c, 5.5, col.gamma_multiply(0.30)); }
    p.circle_filled(c, 3.2, col);
    p.circle_stroke(c, 3.2, egui::Stroke::new(theme::BORDER_W, col.gamma_multiply(0.6)));

    // Hairline under the header.
    let y = (rect.bottom() - 1.0).round();
    p.line_segment([egui::pos2(rect.left(), y), egui::pos2(rect.right(), y)],
                   egui::Stroke::new(theme::BORDER_W, theme::border()));
}




/// A colour at an explicit alpha — for the translucent fills the painter overlays over the
/// surface (the confidence area, the low-confidence wash).
fn alpha(c: egui::Color32, a: u8) -> egui::Color32 {
    egui::Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), a)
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
        p.line_segment([egui::pos2(x, y_lo), egui::pos2(x, y_hi)], egui::Stroke::new(theme::BORDER_W, col));
    }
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


/// One stage-distribution meter row: swatch · name · proportional bar · share of time.
fn dist_bar(ui: &mut egui::Ui, label: &str, color: egui::Color32, frac: f32) {
    ui.horizontal(|ui| {
        let (sw, _) = ui.allocate_exact_size(egui::vec2(SWATCH_ROW, SWATCH_ROW), egui::Sense::hover());
        ui.painter().rect_filled(sw, 2.0, color);
        ui.add_sized([sz(44.0), sz(12.0)],
                     egui::Label::new(egui::RichText::new(label).size(sz(theme::text::TICK))).truncate());
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.add_sized([sz(36.0), sz(12.0)], egui::Label::new(
                egui::RichText::new(format!("{:.0}%", frac * 100.0)).num()
                    .size(sz(theme::text::TICK)).color(theme::text_muted())));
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
                .inner_margin(egui::Margin::symmetric(theme::space::PAD_X, theme::space::PAD_Y))
                .show(ui, |ui| {
                    ui.set_min_width(sz(60.0));
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = theme::space::XS;
                        ui.label(egui::RichText::new(val).num().size(sz(theme::text::HEADING)).strong());
                        ui.label(egui::RichText::new(label.to_uppercase()).size(sz(theme::text::MICRO))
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
        .inner_margin(egui::Margin::symmetric(theme::space::PAD_X, theme::space::PAD_Y))
        .show(ui, |ui| {
            ui.label(egui::RichText::new("ADAPTATIONS APPLIED").size(sz(theme::text::MICRO))
                         .color(theme::text_faint()));
            ui.add_space(theme::space::XS);
            for a in adaptations {
                ui.horizontal(|ui| {
                    let (d, _) = ui.allocate_exact_size(egui::vec2(sz(7.0), sz(12.0)), egui::Sense::hover());
                    ui.painter().circle_filled(d.center(), 3.0, theme::warn());
                    ui.label(egui::RichText::new(a).size(sz(theme::text::TICK)));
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
pub(crate) fn spawn_run(
    plan:     super::document::ExportPlan,
    model:    LoadedModel,
    progress: std::sync::Arc<Progress>,
    ctx:      egui::Context,
) -> std::sync::mpsc::Receiver<Result<Option<Box<DocPredictions>>, String>> {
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
fn run_blocking(
    plan:     super::document::ExportPlan,
    model:    LoadedModel,
    progress: &Progress,
    ctx:      &egui::Context,
) -> Result<Option<Box<DocPredictions>>, String> {
    use std::sync::atomic::Ordering::Relaxed;
    use crate::infer::tensorize::{Applied, Recording};

    // One clock for the whole run; every phase change and tick stamps its elapsed so the UI
    // can derive throughput and ETA without a second timer.
    let started = std::time::Instant::now();
    let ms      = || started.elapsed().as_millis() as u64;
    let stamp   = |p: &Progress| p.elapsed_ms.store(ms(), Relaxed);

    let super::document::ExportPlan {
        source, asr_clean, interp, montage, is_csd, proj, filters, filter_scope,
        resample_hz, normalize, preprocess, kind_overrides,
    } = plan;

    progress.set_phase(Phase::Bake, ms());
    ctx.request_repaint();
    let data = crate::io::bake::bake_with_options(
        &*source,
        &crate::io::bake::BakeOptions {
            asr_channels:    asr_clean.as_ref().map(|c| c.channels.as_slice()),
            interp:          interp.as_deref(),
            montage:         montage.as_deref(),
            is_csd,
            detrend:         preprocess.detrend,
            detrend_scope:   preprocess.detrend_scope,
            filters:         &filters,
            filter_scope,
            resample_hz:     preprocess.resample_hz,
            normalize:       preprocess.normalize,
            normalize_scope: preprocess.normalize_scope,
            normalize_clamp: preprocess.normalize_clamp,
            proj:            proj.as_deref(),
            kind_overrides:  Some(&kind_overrides),
            channel_scales:  None,
        },
    ).map_err(|e| format!("bake failed: {e}"))?;

    use crate::io::ChannelRefs;
    let refs = data.channel_refs();
    // `Applied` is what `bake` already did — without it the tensorizer would redo it.
    let rec = Recording::new(&refs, data.sfreq,
                             Applied { resampled: resample_hz.is_some(), normalize });

    // Baking is a single blocking call, so this is the first place a cancel raised during it
    // can be seen.  Nothing has been allocated for the model yet — a cheap place to stop.
    if progress.cancelled() { return Ok(None); }

    progress.set_phase(Phase::Tensorize, ms());
    ctx.request_repaint();
    let manifest = &model.manifest;
    let compiled = manifest.compile(&rec).map_err(|e| e.to_string())?;
    let adaptations: Vec<String> = compiled.adaptations.iter().map(|a| a.to_string()).collect();
    let input = compiled.run(&rec);

    if progress.cancelled() { return Ok(None); }

    progress.set_phase(Phase::Load, ms());
    ctx.request_repaint();
    let mut pipeline = load_pipeline(&model)?;

    progress.set_phase(Phase::Score, ms());
    // Origin for throughput: scoring time only, so the loading tail doesn't understate it.
    progress.score_started_ms.store(ms(), Relaxed);
    ctx.request_repaint();
    let mut tick = |done, total| {
        progress.done.store(done, Relaxed);
        progress.total.store(total, Relaxed);
        stamp(progress);
        ctx.request_repaint();
        if progress.cancelled() { std::ops::ControlFlow::Break(()) }
        else                    { std::ops::ControlFlow::Continue(()) }
    };
    let scored = pipeline.run(&input, crate::infer::runner::DEFAULT_BATCH, &mut tick)
        .map_err(|e| format!("{e:#}"))?;
    let Some(preds) = scored else { return Ok(None) };       // cancelled between batches

    progress.set_phase(Phase::Done, ms());
    Ok(Some(Box::new(DocPredictions::new(
        manifest.name.clone(), preds, adaptations, started.elapsed(), input.n,
        Some(progress.phase_secs())))))
}

/// Open every graph the manifest needs.  Three sources, because a pipeline's graphs can
/// come from two places: files named by a v2 manifest relative to itself, or the single
/// `.onnx` a v1 manifest could not name.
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
    let Some(manifest_path) = model_dialog("Choose a model manifest")
        .add_filter("Model manifest", &["json"])
        .pick_file() else { return };
    load_manifest(view, manifest_path);
}

/// A file dialog opened on the project's own zoo when it exists.  The starting directory is
/// resolved at run time, so it follows the project rather than pointing at wherever it sat
/// when the binary was built.
fn model_dialog(title: &str) -> rfd::FileDialog {
    let d = rfd::FileDialog::new().set_title(title);
    let zoo = crate::paths::models_dir();
    if zoo.is_dir() { d.set_directory(zoo) } else { d }
}

/// Load a manifest already chosen — by the file dialog, or by clicking a recent.
///
/// Split out so both routes behave identically: the same parse, the same v1 graph prompt, and
/// the same promotion to the front of the recents list.  A recent that fails to parse (the
/// file moved, or was edited into invalidity) reports the failure and leaves the previously
/// loaded model alone.
fn load_manifest(view: &mut InferView, manifest_path: std::path::PathBuf) {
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
        match model_dialog("Choose the ONNX model this manifest describes")
            .add_filter("ONNX model", &["onnx"])
            .pick_file()
        {
            Some(p) => Some(p),
            None    => return,
        }
    } else {
        None
    };

    push_recent(&manifest_path);
    view.model = Some(LoadedModel { manifest: m, path: manifest_path, graph });
    view.error = None;
    // The contract's verdict is a function of (model, recording); a new model invalidates it.
    view.contract = None;
    view.contract_sig = None;
}

/// Recompile the loaded model's contract against this document, if anything it depends on
/// has moved.  Called once per frame before rendering, from `panes::render_infer_pane`.
///
/// This is the whole point of [`super::document::DryChannels`]: no decoding, no bake, no
/// worker — so the pane can say *before* a run which channels land where, what will be
/// adapted, and whether it can run at all.  Because the verdict and the run go through the
/// same [`ModelManifest::compile`], the two cannot disagree.
pub(crate) fn refresh_contract(view: &mut InferView, doc: &super::Document) {
    let Some(model) = view.model.as_ref() else {
        view.contract = None;
        view.contract_sig = None;
        return;
    };
    let Some(dry) = doc.dry_channels() else {
        // A live stream has no finite channel set to compile against; RUN reports why.
        view.contract = None;
        view.contract_sig = None;
        return;
    };
    let sig = dry.sig();
    if view.contract_sig == Some(sig) && view.contract.is_some() { return; }

    let refs = dry.refs();
    let rec  = crate::infer::Recording::dry(&refs, dry.sfreq, dry.n_samples, dry.applied());
    view.contract = Some(match model.manifest.compile(&rec) {
        Ok(plan) => ContractState::Fits(Box::new(plan)),
        Err(e)   => ContractState::Failed(e.to_string()),
    });
    view.contract_sig = Some(sig);
}

#[cfg(test)]
mod tests {

    #[test]
    fn model_entries_are_one_deduped_list_recent_first() {
        use std::path::PathBuf;
        use super::{model_entries, ModelSource};
        let proj = PathBuf::from("/proj/models");
        let user = PathBuf::from("/home/u/.local/share/phasic/models");
        let p_sleep = proj.join("sleepfm/manifest.json");
        let p_chb   = proj.join("chbmit/manifest.json");
        let u_sleep = user.join("sleepfm/manifest.json");
        let file    = PathBuf::from("/tmp/mine/manifest.json");

        let got = model_entries(&[u_sleep.clone(), file.clone()], std::slice::from_ref(&u_sleep),
                                &[p_chb.clone(), p_sleep.clone()], &proj, Some(&user));
        assert_eq!(got, vec![
            (u_sleep, ModelSource::Installed),   // recent, and not repeated as installed
            (file,    ModelSource::File),
            (p_chb,   ModelSource::Project),
            (p_sleep, ModelSource::Project),     // same model, different place: both listed
        ]);
        assert!(model_entries(&[], &[], &[], &proj, None).is_empty());
    }

    #[test]
    fn copies_of_one_model_collapse_to_the_installed_one() {
        use std::path::{Path, PathBuf};
        use super::{collapse_copies, ModelSource as S};
        let p_sleep = PathBuf::from("/proj/models/sleepfm/manifest.json");
        let p_biot  = PathBuf::from("/proj/models/chbmit/manifest.json");
        let u_sleep = PathBuf::from("/user/models/sleepfm/manifest.json");
        let broken  = PathBuf::from("/x/a/manifest.json");
        let broken2 = PathBuf::from("/x/b/manifest.json");
        let name = |p: &Path| match p.parent()?.file_name()?.to_str()? {
            "sleepfm" => Some("SleepFM".to_string()),
            "chbmit"  => Some("BIOT".to_string()),
            _         => None,
        };
        // The project copy was used more recently, so it is listed first — but the row runs
        // the installed copy and names the other one.
        let got = collapse_copies(&[(p_sleep.clone(), S::Project), (p_biot.clone(), S::Project),
                                    (u_sleep.clone(), S::Installed),
                                    (broken.clone(), S::File), (broken2.clone(), S::File)], name);
        assert_eq!(got, vec![
            (u_sleep, S::Installed, vec![p_sleep]),
            (p_biot,  S::Project,   vec![]),
            (broken,  S::File,      vec![]),   // unreadable names never merge
            (broken2, S::File,      vec![]),
        ]);
    }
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
