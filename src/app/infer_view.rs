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

use crate::infer::manifest::Presentation;
use crate::infer::{ModelManifest, Prediction, Predictions};
use crate::ui::theme::{self, RichTextExt, StageStatus, UiExt};
use super::DocId;

pub(crate) type CurvePoint = (f64, f64, f32);

/// Predictions attached to a document, prepared for drawing.
///
/// Lives on the `Document` rather than on the view because the *plot* pane draws the track
/// while the *inference* pane produces it — and several plot views can target one document.
pub(crate) struct DocPredictions {
    /// Which model produced this — the lane's gutter caption, and the provenance a result
    /// must never lose.
    pub model:       String,
    /// Manifest path of the model that produced this result (for provenance gating).
    pub model_path:  std::path::PathBuf,
    /// Presentation mode resolved from the producing manifest + track.
    pub presentation: Presentation,
    /// Document edit signature when this run started (for staleness detection).
    pub edit_sig:    u64,
    /// Whether the prediction lane is visible in the plot pane.
    pub lane_visible: bool,
    /// Draw the lane as this class's probability instead of argmax bars.  `None` = bars.
    pub track_class: Option<usize>,
    /// The full per-window result, kept for export.
    pub raw:         Predictions,
    /// What the contract had to bend to fit this recording, already rendered to text.
    pub adaptations: Vec<String>,
    /// Wall-clock time the whole run took (bake → tensorize → load → score), measured on
    /// the worker.
    pub elapsed:     std::time::Duration,
    /// How many windows were scored — the numerator of the run's throughput.
    pub windows:     usize,
    /// Seconds spent in each working phase, in [`Phase::WORKING`] order.
    pub phase_secs:  Option<[Option<f32>; 4]>,
    /// Epoch length the track is *displayed* at, in seconds; `0` means the model's own grain.
    pub epoch_s:     f64,
    /// Detector threshold on the positive class, in `[0, 1]`.
    pub threshold:   f32,
    /// Signal provenance captured at run time (for companion `*_events.json` sidecars).
    pub provenance:  crate::infer::SignalProvenance,
    /// Active dataset profile name at run time, if any.
    pub profile_name: Option<String>,
    /// Active execution provider label (e.g. `"CPU"`, `"CUDA"`, `"CoreML"`, `"DirectML"`, `"Python"`).
    pub execution_provider: Option<String>,
    /// Actionable fallback note when the user explicitly requested GPU and fell back to CPU.
    pub ep_fallback_note: Option<String>,
    /// Cached derived views (rebuilt only when `epoch_s` changes, never per frame).
    cached_epochs:   Vec<crate::infer::sleep::Epoch>,
    cached_spans:    Vec<(Prediction, String)>,
    cached_arch:     Option<crate::infer::sleep::Architecture>,
    cached_curve:    Option<(usize, Vec<CurvePoint>)>,
}

impl DocPredictions {
    /// Built by the inference worker.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        model:        String,
        model_path:   std::path::PathBuf,
        presentation: Presentation,
        edit_sig:     u64,
        raw:          Predictions,
        adaptations:  Vec<String>,
        elapsed:      std::time::Duration,
        windows:      usize,
        phase_secs:   Option<[Option<f32>; 4]>,
        provenance:   crate::infer::SignalProvenance,
        profile_name: Option<String>,
    ) -> Self {
        let track_class = if presentation == Presentation::Detection {
            Some(Self::resolve_positive_class(&raw))
        } else {
            Self::default_track(&raw)
        };
        let epoch_s = Self::default_epoch(&raw);
        let cached_curve = track_class.map(|c| (c, raw.class_curve(c)));
        let mut out = Self {
            model, model_path, presentation, edit_sig, lane_visible: true,
            track_class, raw, adaptations, elapsed, windows, phase_secs,
            epoch_s, threshold: 0.5, provenance, profile_name,
            execution_provider: None,
            ep_fallback_note: None,
            cached_epochs: Vec::new(),
            cached_spans: Vec::new(),
            cached_arch: None,
            cached_curve,
        };
        out.rebuild_epoch_caches();
        out
    }

    /// Build a full [`crate::infer::EventsProvenance`] payload for companion `*_events.json`.
    pub(crate) fn events_provenance(
        &self,
        source_file: Option<&str>,
        annotations: &[crate::io::Annotation],
    ) -> crate::infer::EventsProvenance {
        let generated_unix_s = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let presentation = match self.presentation {
            Presentation::StateSequence => "StateSequence",
            Presentation::Detection     => "Detection",
        }.to_string();
        let trust = crate::infer::compute_trust_summary(&self.raw, self.presentation, annotations);
        crate::infer::EventsProvenance {
            phasic_version:    env!("CARGO_PKG_VERSION").to_string(),
            generated_unix_s,
            model_name:        self.model.clone(),
            manifest_path:     crate::paths::portable(&self.model_path),
            source_file:       source_file.map(str::to_string),
            profile_name:      self.profile_name.clone(),
            presentation,
            signal_provenance: self.provenance.clone(),
            adaptations:       self.adaptations.clone(),
            windows:           self.windows,
            elapsed_s:         self.elapsed.as_secs_f64(),
            epoch_s:            self.epoch_s,
            threshold:          self.is_detection().then_some(self.threshold),
            execution_provider: self.execution_provider.clone(),
            trust,
        }
    }

    fn resolve_positive_class(raw: &Predictions) -> usize {
        raw.only_class()
            .and_then(|c| raw.runner_up(c))
            .unwrap_or_else(|| raw.labels.len().saturating_sub(1))
    }

    fn rebuild_epoch_caches(&mut self) {
        self.cached_epochs = crate::infer::sleep::aggregate(&self.raw.items, self.epoch_s);
        // Merge consecutive aggregated epochs of the same class for the plot lane & annotations,
        // keeping a duration-weighted mean probability for exported confidence.
        let mut merged: Vec<(Prediction, String, f64, f64)> = Vec::new();
        for e in &self.cached_epochs {
            let label = self.raw.labels.get(e.class).cloned().unwrap_or_else(|| "?".into());
            let score = e.probs.get(e.class).copied().unwrap_or(0.0);
            let dur = (e.end_s - e.start_s).max(0.0);
            match merged.last_mut() {
                Some((prev, _, w_sum, d_sum)) if prev.class == e.class && e.start_s <= prev.end_s + 1e-6 => {
                    prev.end_s = prev.end_s.max(e.end_s);
                    *w_sum += (score as f64) * dur;
                    *d_sum += dur;
                    prev.score = if *d_sum > 0.0 { (*w_sum / *d_sum) as f32 } else { score };
                }
                _ => {
                    merged.push((
                        Prediction {
                            window: 0, start_s: e.start_s, end_s: e.end_s,
                            class: e.class, score, probs: e.probs.clone(),
                        },
                        label,
                        (score as f64) * dur,
                        dur,
                    ));
                }
            }
        }
        self.cached_spans = merged.into_iter().map(|(p, l, _, _)| (p, l)).collect();
        self.cached_arch = crate::infer::sleep::stage_roles(&self.raw.labels).map(|r| {
            crate::infer::sleep::architecture(
                &self.cached_epochs, self.raw.labels.len(), r.wake, r.rem,
            )
        });
    }

    /// Update displayed epoch granularity and refresh cached epochs/spans/architecture.
    pub(crate) fn set_epoch_s(&mut self, epoch_s: f64) {
        if (self.epoch_s - epoch_s).abs() > 1e-9 {
            self.epoch_s = epoch_s;
            self.rebuild_epoch_caches();
        }
    }

    /// The epoch length a fresh result is shown at.
    fn default_epoch(raw: &Predictions) -> f64 {
        let grain = raw.items.first().map_or(0.0, |p| p.end_s - p.start_s);
        if crate::infer::sleep::stage_roles(&raw.labels).is_some() && grain > 0.0 && grain < 30.0 {
            30.0
        } else {
            0.0
        }
    }

    /// Cached track re-gridded to [`Self::epoch_s`].
    pub(crate) fn epochs(&self) -> &[crate::infer::sleep::Epoch] {
        &self.cached_epochs
    }

    /// Cached sleep architecture summary (when labels are sleep stages).
    pub(crate) fn architecture(&self) -> Option<&crate::infer::sleep::Architecture> {
        self.cached_arch.as_ref()
    }

    pub(crate) fn is_detection(&self) -> bool {
        self.presentation == Presentation::Detection
    }

    pub(crate) fn positive_class(&self) -> usize {
        self.track_class.unwrap_or_else(|| Self::resolve_positive_class(&self.raw))
    }

    /// Probability curve for the plot lane when in detection / curve mode.
    pub(crate) fn display_curve(&self) -> Option<(usize, &[CurvePoint])> {
        self.cached_curve.as_ref().map(|(c, v)| (*c, v.as_slice()))
    }

    /// Merged spans matching the active epoch granularity for the plot lane.
    pub(crate) fn display_spans(&self) -> &[(Prediction, String)] {
        &self.cached_spans
    }

    /// Bouts with confidence scores (`0.0..=1.0`): thresholded events in detection mode
    /// (`text = label`, confidence = `ev.peak`) or merged stage spans at the active epoch
    /// grain in sequence mode (`text = label`, confidence = duration-weighted mean `score`).
    pub(crate) fn annotation_bouts_scored(&self) -> Vec<(crate::io::Annotation, f32)> {
        if self.is_detection() {
            let pos = self.positive_class();
            let label = self.raw.labels.get(pos).map(String::as_str).unwrap_or("event");
            let curve = self.display_curve()
                .map(|(_, pts)| pts.to_vec())
                .unwrap_or_else(|| self.raw.class_curve(pos));
            detect_events(&curve, self.threshold)
                .into_iter()
                .map(|ev| (
                    crate::io::Annotation {
                        onset_s:    ev.start_s,
                        duration_s: (ev.end_s - ev.start_s).max(0.0),
                        text:       label.to_string(),
                    },
                    ev.peak,
                ))
                .collect()
        } else {
            self.cached_spans.iter().map(|(s, l)| (
                crate::io::Annotation {
                    onset_s:    s.start_s,
                    duration_s: (s.end_s - s.start_s).max(0.0),
                    text:       l.clone(),
                },
                s.score,
            )).collect()
        }
    }

    /// Bouts to convert into editable document annotations: thresholded events in
    /// detection mode, or merged stage spans at the active epoch grain in sequence mode.
    pub(crate) fn annotation_bouts(&self) -> Vec<crate::io::Annotation> {
        self.annotation_bouts_scored().into_iter().map(|(a, _)| a).collect()
    }

    /// Which class to plot as a curve, or `None` to draw argmax bars.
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
    pub cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// Live stdout/stderr log lines streamed from a `ModelBackend::Python` run.
    pub py_logs: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
}

impl Default for Progress {
    fn default() -> Self {
        use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize};
        Self {
            done: AtomicUsize::new(0), total: AtomicUsize::new(0),
            phase: AtomicU8::new(0), elapsed_ms: AtomicU64::new(0),
            score_started_ms: AtomicU64::new(u64::MAX),
            phase_at_ms: std::array::from_fn(|_| AtomicU64::new(u64::MAX)),
            cancel: std::sync::Arc::new(AtomicBool::new(false)),
            py_logs: std::sync::Arc::new(std::sync::Mutex::new(Vec::new())),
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
/// Finished inference payload returned by the worker thread.
pub(crate) enum InferOutcome {
    Predictions(Box<DocPredictions>),
    Embeddings(Box<crate::infer::embedding::DocEmbeddings>),
}

pub(crate) struct InferJob {
    /// `Ok(None)` means the run was cancelled — not a failure, so it carries no message.
    pub rx:            std::sync::mpsc::Receiver<Result<Option<InferOutcome>, String>>,
    pub progress:      std::sync::Arc<Progress>,
    /// Manifest path of the running model (for UI provenance while scoring).
    pub running_model: std::path::PathBuf,
}

impl Drop for InferJob {
    fn drop(&mut self) {
        self.progress.request_cancel();
    }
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

/// Where the active [`DatasetProfile`] on an [`InferView`] came from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ProfileSource {
    Folder(std::path::PathBuf),
    User(std::path::PathBuf),
    Preset(&'static str),
    Custom,
}

/// Mix the active [`DatasetProfile`] signature and Smart Fit [`CompileOptions`] into a
/// document's `infer_edit_sig` so changing any profile rule or interpolation opt-in
/// immediately flags existing predictions as stale.
pub(crate) fn effective_edit_sig(
    doc_sig:      u64,
    profile:      Option<&crate::profile::DatasetProfile>,
    compile_opts: crate::infer::CompileOptions,
) -> u64 {
    let mut h = match profile {
        Some(p) if p.is_active() => {
            let mut x = doc_sig;
            for b in p.sig().to_le_bytes() {
                x = (x ^ b as u64).wrapping_mul(0x100000001b3);
            }
            x
        }
        _ => doc_sig,
    };
    if compile_opts.allow_interpolate_on_error || compile_opts.override_interp_cap {
        let bits = u8::from(compile_opts.allow_interpolate_on_error)
            | (u8::from(compile_opts.override_interp_cap) << 1);
        h = (h ^ bits as u64).wrapping_mul(0x100000001b3);
    }
    h
}

fn effective_reference(
    doc_ref: crate::profile::ReferenceKind,
    profile: Option<&crate::profile::DatasetProfile>,
) -> crate::profile::ReferenceKind {
    if doc_ref != crate::profile::ReferenceKind::Unknown {
        doc_ref
    } else {
        profile.map_or(crate::profile::ReferenceKind::Unknown, |p| p.reference)
    }
}

/// Cached `(path, display_name)` entries from `<user_dir>/profiles/*.json`, refreshed on
/// demand so rendering the Contract card never parses JSON from disk every frame.
static USER_PROFILES_CACHE: std::sync::Mutex<Option<Vec<(std::path::PathBuf, String)>>> =
    std::sync::Mutex::new(None);

fn user_profiles_cached() -> Vec<(std::path::PathBuf, String)> {
    let Ok(mut guard) = USER_PROFILES_CACHE.lock() else { return Vec::new() };
    if let Some(list) = guard.as_ref() {
        return list.clone();
    }
    let list: Vec<(std::path::PathBuf, String)> = crate::paths::user_profile_files()
        .into_iter()
        .map(|p| {
            let label = crate::profile::DatasetProfile::load_file(&p)
                .map(|prof| prof.name)
                .unwrap_or_else(|_| {
                    p.file_stem().and_then(|s| s.to_str()).unwrap_or("profile").to_string()
                });
            (p, label)
        })
        .collect();
    *guard = Some(list.clone());
    list
}

fn invalidate_user_profiles() {
    if let Ok(mut guard) = USER_PROFILES_CACHE.lock() {
        *guard = None;
    }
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
    pub annotate_request:          bool,
    /// Set when the user asked to save merged recording + model annotations to the sibling
    /// BIDS `_events.tsv` sidecar beside the recording.
    pub save_sidecar_request:      bool,
    /// Two-step inline overwrite confirmation when `<prefix>_events.tsv` already exists.
    pub confirm_sidecar_overwrite: bool,
    /// Set when the user asked to toggle the plot prediction lane.
    pub toggle_lane_request:       bool,
    /// Set when the user asked to clear the document's predictions.
    pub clear_request:       bool,
    /// Short feedback notice (e.g. "Added 12 annotations"), cleared on next run/clear.
    pub notice:              Option<String>,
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
    /// Ephemeral dataset profile applied in the inference pane only (never mutates Plot/ICA).
    pub active_profile: Option<crate::profile::DatasetProfile>,
    pub profile_source: Option<ProfileSource>,
    pub profile_dirty:  bool,
    pub profile_auto_checked: bool,
    pub profile_doc_path: Option<std::path::PathBuf>,
    /// Whether the inline Contract Fix-It drawer is open.
    pub fixit_open: bool,
    /// Inline "Save profile" controls.
    pub save_profile_open: bool,
    pub save_profile_name: String,
    pub confirm_folder_profile_overwrite: bool,
    pub profile_notice: Option<(bool, String)>,
    /// Set when the user clicks "Get models…" inside the inference pane; bubbled up to `App`
    /// so it opens or focuses the Model Library workspace tab.
    pub open_library_request: bool,
    /// Set when the user clicks "Open as Recipe / Preview" inside the Contract card.
    pub open_recipe_request: bool,
    /// User opt-in to spline-interpolate missing named electrodes on `on_missing: Error` manifests.
    pub allow_interp: bool,
    /// User opt-in to bypass the default 25% spline-interpolation safety cap.
    pub override_interp_cap: bool,
    /// Background sampled Signal QC probe state (8 × 4 s windows, no full-file decode).
    pub qc_sig:    Option<u64>,
    pub qc_report: Option<crate::infer::qc::QcReport>,
    pub qc_rx:     Option<std::sync::mpsc::Receiver<(u64, crate::infer::qc::QcReport)>>,
    /// Post-profile dry channels cached by [`refresh_contract`] so `contract_channels`
    /// renders the exact channel names feeding the tensor.
    pub effective_channels: Vec<crate::profile::DryChannelMeta>,
    /// Whether the "Compare with annotations" readout is expanded in the RESULT module.
    pub compare_open: bool,
    /// Optional explicit annotation label filter for Detection agreement (`None` = Auto).
    pub compare_label_filter: Option<String>,
    /// Set when the user clicks "Batch folder / BIDS…" from the inference pane bar.
    pub open_batch_infer_request: bool,
    /// Set once when a finished inference run lands, so the pane scrolls to the RESULT card.
    pub scroll_to_result: bool,
    /// Pending explicit trust confirmation for a local `ModelBackend::Python` script.
    pub pending_python_trust: Option<(std::path::PathBuf, String)>,
    /// Optional per-pane Python environment override for `ModelBackend::Python` models.
    pub python_env_override: Option<crate::script::PythonEnv>,
    /// ONNX Runtime execution device & CPU thread settings (persisted in `infer-runtime.json`).
    pub session_config: crate::infer::onnx::SessionConfig,
    /// Captured stdout/stderr logs from the last `ModelBackend::Python` run.
    pub last_python_logs: Vec<String>,
    /// Whether the collapsible Python log console is expanded.
    pub python_logs_open: bool,
    /// Last extracted embeddings for an `OutputKind::Embedding` foundation model.
    pub embeddings: Option<crate::infer::embedding::DocEmbeddings>,
    /// Selected pure-Rust probe family for `OutputKind::Embedding` models.
    pub probe_kind: crate::infer::embedding::ProbeKind,
    /// Short summary from the last fitted embedding probe (e.g. LOO accuracy).
    pub last_probe_summary: Option<String>,
    /// One-shot projected predictions produced by a fitted embedding probe, adopted by `panes.rs`.
    pub projected_preds_request: Option<Box<DocPredictions>>,
    /// Whether the secondary model provenance/licence card (`About`) is expanded.
    pub model_details_open: bool,
    /// Whether the collapsible `CONTRACT & CHANNELS` technical drawer is expanded.
    pub contract_open: bool,
}

/// Whether spherical-spline synthesis can rescue a failed contract.
pub(crate) enum InterpOffer {
    /// Enabling `allow_interp` immediately makes the contract fit within the safety cap.
    WithinCap { channels: Vec<String>, total: usize },
    /// Interpolation is geometrically feasible, but exceeds the default safety cap.
    OverCap { missing: Vec<String>, missing_count: usize, total_count: usize, max_frac: f32 },
}

/// What a dry compile said about this recording meeting the loaded model's contract.
pub(crate) enum ContractState {
    /// It compiles.  The plan carries the channel map and any adaptations.
    Fits(Box<crate::infer::tensorize::TensorPlan>),
    /// It cannot run, and why — the same message the run would have produced, shown before
    /// the run instead of after it.
    Failed {
        message:       String,
        missing_named: Vec<String>,
        interp_offer:  Option<InterpOffer>,
    },
}

impl ContractState {
    pub(crate) fn plan(&self) -> Option<&crate::infer::tensorize::TensorPlan> {
        match self { Self::Fits(p) => Some(p), Self::Failed { .. } => None }
    }
}

impl InferView {
    pub(crate) fn new(doc: DocId) -> Self {
        Self { doc, model: None, job: None, error: None, pending: None,
               epoch_request: None, threshold_request: None,
               seek_request: None, annotate_request: false,
               save_sidecar_request: false, confirm_sidecar_overwrite: false,
               toggle_lane_request: false, clear_request: false, notice: None,
               contract: None, contract_sig: None,
               active_profile: None, profile_source: None, profile_dirty: false,
               profile_auto_checked: false, profile_doc_path: None,
               fixit_open: false, save_profile_open: false,
               save_profile_name: String::new(),
               confirm_folder_profile_overwrite: false,
               profile_notice: None, open_library_request: false,
               open_recipe_request: false,
               allow_interp: false, override_interp_cap: false,
               qc_sig: None, qc_report: None, qc_rx: None,
               effective_channels: Vec::new(),
               compare_open: false, compare_label_filter: None,
               open_batch_infer_request: false, scroll_to_result: false,
               pending_python_trust: None, python_env_override: None,
               session_config: crate::infer::onnx::load_session_config(),
               last_python_logs: Vec::new(), python_logs_open: false,
               embeddings: None,
               probe_kind: crate::infer::embedding::ProbeKind::CosineCentroid,
               last_probe_summary: None,
               projected_preds_request: None,
               model_details_open: false,
               contract_open: false }
    }

    pub(crate) fn compile_options(&self) -> crate::infer::CompileOptions {
        crate::infer::CompileOptions {
            allow_interpolate_on_error: self.allow_interp,
            override_interp_cap:        self.override_interp_cap,
            ..Default::default()
        }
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
    pub(crate) fn poll(&mut self, ctx: &egui::Context) -> Option<InferOutcome> {
        let mut finished = None;
        match self.job.take() {
            None => return None,

            Some(job) => match job.rx.try_recv() {
                Ok(Ok(Some(outcome))) => {
                    if let Ok(l) = job.progress.py_logs.lock() {
                        self.last_python_logs = l.clone();
                    }
                    self.scroll_to_result = true;
                    ctx.request_repaint();
                    finished = Some(outcome);
                }
                Ok(Ok(None)) => {
                    if let Ok(l) = job.progress.py_logs.lock() {
                        self.last_python_logs = l.clone();
                    }
                }
                Ok(Err(e)) => {
                    if let Ok(l) = job.progress.py_logs.lock() {
                        self.last_python_logs = l.clone();
                        if !self.last_python_logs.is_empty() {
                            self.python_logs_open = true;
                        }
                    }
                    self.error = Some(e);
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => self.job = Some(job),
                // The worker died without sending — a panic, most likely.  Say so rather
                // than leaving a progress bar that will never move again.
                Err(std::sync::mpsc::TryRecvError::Disconnected) =>
                    self.error = Some("the inference worker stopped unexpectedly".into()),
            },
        }
        // The worker also requests repaints as it progresses; this covers the gap before
        // its first one, so a just-started job still shows its progress bar.
        if self.job.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }
        finished
    }
}

/// What the pane needs to know about the document it targets, gathered by the caller so
/// this module never borrows a `Document` while rendering.
pub(crate) struct InferContext {
    pub file_name:       String,
    /// File stem for default CSV export filenames (`{stem}_epochs.csv` / `{stem}_events.csv`).
    pub file_stem:       String,
    /// Sibling BIDS `_events.tsv` path beside the recording, if backed by a file on disk.
    pub sidecar_path:    Option<std::path::PathBuf>,
    /// Recording file path on disk (for folder-local `phasic-profile.json` discovery & save).
    pub doc_path:        Option<std::path::PathBuf>,
    /// `true` once any embedded / sidecar annotations have finished loading into the document.
    pub annotations_ready: bool,
    /// `false` when the document has no finite source to bake (a live stream).
    pub can_run:         bool,
    pub loading:         bool,
    pub cleaning_busy:   bool,
    pub asr_failed:      bool,
    pub crop_count:      usize,
    pub hidden_channels: usize,
    pub edit_sig:        u64,
    pub dtype_f16:       bool,
    pub baked_applied:   Option<crate::infer::tensorize::Applied>,
    /// Pre-profile channels (after document edits), used by the inline Fix-It table.
    pub base_channels:   Vec<crate::profile::DryChannelMeta>,
    /// The channel names a model would see — **after** the edit chain and active profile,
    /// so the CONTRACT map names the channels the tensor will actually be built from.
    pub channel_names: Vec<String>,
    /// Recording length in seconds, once a source is loaded.
    pub duration_s: Option<f64>,
    /// How many windows the contract yields over this recording, and how big the tensor
    /// would be in bytes — the forecast RUN states before committing to the allocation.
    pub windows:      Option<usize>,
    pub tensor_bytes: Option<usize>,
    pub tensor_shape: Option<(usize, usize)>,
    /// Existing recording annotations (for post-run trust overlap & 1-click agreement).
    pub annotations:  Vec<crate::io::Annotation>,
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
    invalidate_model_list();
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
        ui.set_max_width(ui.available_width());
        ui.spacing_mut().item_spacing.y = theme::space::SM;

        // ── MODEL ─────────────────────────────────────────────────────────────────
        // The *manifest* is what is picked: it names the model's graphs and describes the
        // contract.  Only a v1 manifest, which has no field for a filename, prompts for an
        // `.onnx` as well.
        let model_status = if view.model.is_some() { StageStatus::On } else { StageStatus::Off };
        module(ui, icon::CPU, "MODEL", model_status, |ui| {
            match view.model.clone() {
                Some(loaded) => model_card(ui, view, &loaded, span),
                None         => model_empty(ui, view),
            }
        });

        // Picked *after* the MODEL module so choosing a model this frame shows its contract
        // immediately.
        let manifest = view.model.as_ref().map(|m| m.manifest.clone());

        // Shared mutable intents triggered from either RUN (quick actions) or CONTRACT.
        let mut enable_interp: Option<bool> = None;
        let mut disable_interp = false;
        let mut qc_scale_action: Option<(crate::signal::ChannelKind, f64)> = None;

        // ── RUN (promoted above technical contract details so Run + Results are immediately visible) ──
        let blocker = run_blocker(&manifest, ctx, view.contract.as_ref());
        let matching_done = predictions.filter(|p| {
            blocker.is_none()
                && view.model.as_ref().is_some_and(|m| m.path == p.model_path)
                && p.edit_sig == ctx.edit_sig
        });
        let (run_status, run_verdict) =
            if view.job.is_some() {
                let v = if view.cancelling() { "stopping" } else { view.phase().map_or("running", Phase::verb) };
                (StageStatus::Busy, v.to_string())
            } else if manifest.is_none()       { (StageStatus::Off,   String::new()) }
              else if blocker.is_some()        { (StageStatus::Error, "blocked".into()) }
              else if matching_done.is_some()  { (StageStatus::On,    "done".into()) }
              else                             { (StageStatus::Off,   "ready".into()) };

        let multi_stage = manifest.as_ref().is_some_and(|m| m.stages().len() > 1);
        module_titled(ui, icon::PLAY, "RUN", run_status, &run_verdict, |ui| {
            if let Some(m) = &manifest {
                runtime_bar(ui, view, m);
                ui.add_space(theme::space::SM);
            }

            if view.job.is_some() {
                let phase = view.phase().unwrap_or(Phase::Bake);
                phase_track(ui, phase, view.progress(), true);
                ui.add_space(theme::space::SM);

                if view.cancelling() {
                    ui.label(egui::RichText::new("Stopping after the current batch…")
                                 .size(sz(theme::text::TICK)).color(theme::warn()));
                } else {
                    live_line(ui, view, phase, ctx, multi_stage);
                    ui.add_space(theme::space::XS);
                    if ui.add_sized([ui.available_width(), theme::CONTROL_H],
                                    egui::Button::new(egui::RichText::new("Cancel")
                                                          .color(theme::error())))
                         .on_hover_text("Stops at the next batch boundary; reading and \
                                         preparing cannot be interrupted mid-way")
                         .clicked()
                    {
                        view.cancel();
                    }
                }
            } else if manifest.is_none() {
                ui.label(egui::RichText::new("Select a model above to run.")
                             .size(sz(theme::text::SMALL)).color(theme::text_faint()));
            } else if let Some(p) = matching_done {
                run_summary(ui, p);
                ui.add_space(theme::space::SM);
                if ui.add_sized(
                    [ui.available_width(), theme::CONTROL_H],
                    egui::Button::new(format!("{}  Re-run", icon::ARROW_CLOCKWISE)),
                ).clicked() {
                    run_requested = true;
                }
            } else {
                // Concise readiness, automatic preprocessing summary, and cost readout.
                let mut toggle_contract = false;
                match view.contract.as_ref() {
                    Some(ContractState::Fits(plan)) => {
                        let (auto_steps, _, _) = split_adaptations(&plan.adaptations);
                        let has_lossy = auto_steps.iter().any(|a| is_lossy_adaptation(a));
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing.x = theme::space::XS;
                            let matched = plan.n_rows();
                            let total = ctx.base_channels.len();
                            let mut parts = vec![format!("{matched}/{total} ch")];
                            if let Some(n) = ctx.windows {
                                parts.push(format!("{n} windows"));
                            }
                            if let Some(bytes) = ctx.tensor_bytes {
                                let dtype_lbl = if ctx.dtype_f16 { "f16" } else { "f32" };
                                parts.push(format!("≈ {} · {dtype_lbl}", fmt_bytes(bytes)));
                            }
                            ui.label(egui::RichText::new(icon::CHECK)
                                .size(sz(theme::text::TICK)).color(theme::success()));
                            ui.label(egui::RichText::new("Ready")
                                .size(sz(theme::text::TICK)).strong().color(theme::success()));
                            ui.label(egui::RichText::new(format!("· {}", parts.join(" · ")))
                                .num().size(sz(theme::text::TICK)).color(theme::text_muted()));
                        });
                        if !auto_steps.is_empty() {
                            ui.add_space(2.0);
                            let mut shown: Vec<String> = auto_steps.iter().take(2)
                                .map(|a| format_auto_step_short(a))
                                .collect();
                            if auto_steps.len() > 2 {
                                shown.push(format!("+{} more", auto_steps.len() - 2));
                            }
                            let all_tip = format!(
                                "Applied automatically when you run (does not modify your recording):\n• {}\n\nClick Details to inspect Contract & Channels.",
                                auto_steps.iter().map(|a| format_auto_step_short(a)).collect::<Vec<_>>().join("\n• "),
                            );
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing.x = theme::space::XS;
                                ui.label(egui::RichText::new("Auto-prep on run:")
                                    .size(sz(theme::text::MICRO)).color(theme::text_faint()));
                                ui.label(egui::RichText::new(shown.join(" · "))
                                    .size(sz(theme::text::MICRO))
                                    .color(if has_lossy { theme::warn() } else { theme::text_muted() }))
                                    .on_hover_text(&all_tip);
                                if ui.add(egui::Button::new(
                                    egui::RichText::new("Details").size(sz(theme::text::MICRO)).color(theme::accent())
                                ).frame(false))
                                    .on_hover_text(&all_tip)
                                    .clicked()
                                {
                                    toggle_contract = true;
                                }
                            });
                        }
                        ui.add_space(theme::space::SM);
                    }
                    Some(ContractState::Failed { message, interp_offer, .. }) => {
                        callout(ui, theme::error(), icon::WARNING, message);
                        ui.add_space(theme::space::XS);
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing.x = theme::space::SM;
                            match interp_offer {
                                Some(InterpOffer::WithinCap { channels, total }) => {
                                    let lbl = format!("{}  Spline interpolate ({}/{})", icon::WAVEFORM, channels.len(), total);
                                    let tip = format!("Synthesize missing electrode(s) via spherical spline: {}", channels.join(", "));
                                    if ui.add(egui::Button::new(lbl).min_size(egui::vec2(0.0, theme::CONTROL_H)))
                                        .on_hover_text(tip)
                                        .clicked()
                                    {
                                        enable_interp = Some(false);
                                    }
                                }
                                Some(InterpOffer::OverCap { missing, missing_count, total_count, max_frac }) => {
                                    let pct = (*missing_count as f32 * 100.0 / (*total_count).max(1) as f32).round() as u32;
                                    let cap = (*max_frac * 100.0).round() as u32;
                                    let lbl = format!("{}  Override {cap}% cap & interpolate ({missing_count}/{total_count})", icon::WARNING);
                                    let tip = format!("{pct}% missing exceeds {cap}% safety cap ({}). Use with caution.", missing.join(", "));
                                    if ui.add(egui::Button::new(egui::RichText::new(lbl).color(theme::warn()))
                                        .min_size(egui::vec2(0.0, theme::CONTROL_H)))
                                        .on_hover_text(tip)
                                        .clicked()
                                    {
                                        enable_interp = Some(true);
                                    }
                                }
                                None => {}
                            }
                            if !view.fixit_open && !ctx.base_channels.is_empty()
                                && ui.add(egui::Button::new(format!("{}  Fix channels…", icon::WRENCH))
                                    .min_size(egui::vec2(0.0, theme::CONTROL_H)))
                                    .clicked()
                            {
                                view.fixit_open = true;
                                view.contract_open = true;
                            }
                        });
                        ui.add_space(theme::space::SM);
                    }
                    None => {}
                }
                if toggle_contract {
                    view.contract_open = !view.contract_open;
                }

                // Surface Signal QC notes & warnings right here so they are never hidden.
                if let Some(rep) = view.qc_report.as_ref() {
                    if !rep.findings.is_empty() {
                        for f in &rep.findings {
                            let (col, glyph) = match f.severity {
                                crate::infer::qc::QcSeverity::Warn => (theme::warn(), icon::WARNING),
                                crate::infer::qc::QcSeverity::Info => (theme::text_muted(), icon::INFO),
                            };
                            callout(ui, col, glyph, &format!("{} — {}", f.title, f.detail));
                            if let Some(crate::infer::qc::QcAction::ScaleKind { kind, factor }) = f.action {
                                let lbl = if factor >= 1_000_000.0 {
                                    "Scale × 1e6".to_string()
                                } else if factor >= 1.0 {
                                    format!("Scale × {}", factor as u64)
                                } else {
                                    format!("Scale × {factor}")
                                };
                                ui.add_space(theme::space::XS);
                                if ui.add(egui::Button::new(lbl)
                                        .min_size(egui::vec2(0.0, theme::CONTROL_H)))
                                    .on_hover_text("Apply this scaling rule to matching channels in the ephemeral DatasetProfile")
                                    .clicked()
                                {
                                    qc_scale_action = Some((kind, factor));
                                }
                            }
                            ui.add_space(theme::space::XS);
                        }
                        ui.add_space(theme::space::XS);
                    }
                }

                let enabled = blocker.is_none();
                let is_emb = manifest.as_ref().is_some_and(|m| m.is_embedding());
                let has_emb = view.embeddings.as_ref()
                    .is_some_and(|e| view.model.as_ref().is_some_and(|m| m.path == e.model_path));
                let label = if is_emb {
                    if has_emb {
                        format!("{}  Re-extract embeddings", icon::PLAY)
                    } else {
                        format!("{}  Extract embeddings", icon::PLAY)
                    }
                } else if predictions.is_some() {
                    format!("{}  Re-run", icon::PLAY)
                } else {
                    format!("{}  Run model", icon::PLAY)
                };
                let clicked = if enabled {
                    ui.add(
                        egui::Button::new(egui::RichText::new(label).strong().color(theme::on_accent()))
                            .fill(theme::accent())
                            .stroke(egui::Stroke::NONE)
                            .rounding(theme::RADIUS)
                            .min_size(egui::vec2(ui.available_width(), theme::CONTROL_H + 4.0)),
                    ).clicked()
                } else {
                    ui.add_enabled(
                        false,
                        egui::Button::new(label)
                            .min_size(egui::vec2(ui.available_width(), theme::CONTROL_H + 4.0)),
                    ).clicked()
                };
                if clicked {
                    run_requested = true;
                }
                if let Some(why) = &blocker {
                    if !matches!(view.contract, Some(ContractState::Failed { .. })) {
                        ui.add_space(theme::space::XS);
                        callout(ui, theme::error(), icon::WARNING, why);
                    }
                }
            }

            if run_requested {
                if let Some(loaded) = &view.model {
                    if loaded.manifest.is_python() {
                        let dir = loaded.path.parent().unwrap_or(std::path::Path::new("."));
                        match crate::infer::python_runner::script_trust_info(&loaded.manifest, dir) {
                            Ok((_, _, true)) => {
                                view.pending_python_trust = None;
                            }
                            Ok((script_path, sha, false)) => {
                                view.pending_python_trust = Some((script_path, sha));
                                run_requested = false;
                            }
                            Err(e) => {
                                view.error = Some(e);
                                run_requested = false;
                            }
                        }
                    }
                }
            }

            if let Some((script_path, sha)) = view.pending_python_trust.clone() {
                ui.add_space(theme::space::XS);
                theme::card(ui, |ui| {
                    ui.label(egui::RichText::new(format!("{}  Trust local Python model script?", icon::WARNING))
                        .size(theme::text::SMALL).strong().color(theme::warn()));
                    ui.label(egui::RichText::new(format!(
                        "{}\nSHA-256: {}…",
                        script_path.display(),
                        sha.get(..16).unwrap_or(&sha)
                    )).size(theme::text::MICRO).color(theme::text_muted()));
                    ui.horizontal(|ui| {
                        if ui.primary_button("Trust & Run").clicked() {
                            let _ = crate::script::trust::record_trusted(&script_path, &sha);
                            view.pending_python_trust = None;
                            run_requested = true;
                        }
                        if ui.button("Cancel").clicked() {
                            view.pending_python_trust = None;
                        }
                    });
                });
            }
        });

        if let Some(e) = &view.error {
            ui.add_space(theme::space::XS);
            callout(ui, theme::error(), icon::WARNING, e);
        }

        if view.model.as_ref().is_some_and(|m| m.manifest.is_python()) {
            let live_logs: Vec<String> = view
                .job
                .as_ref()
                .and_then(|j| j.progress.py_logs.lock().ok().map(|g| g.clone()))
                .unwrap_or_else(|| view.last_python_logs.clone());
            if !live_logs.is_empty() {
                ui.add_space(theme::space::XS);
                theme::card(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        let arrow = if view.python_logs_open { icon::CARET_DOWN } else { icon::CARET_RIGHT };
                        if ui.add(egui::Button::new(format!("{arrow}  Python logs ({})", live_logs.len())).frame(false)).clicked() {
                            view.python_logs_open = !view.python_logs_open;
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.add(egui::Button::new("Copy").frame(false)).clicked() {
                                ui.ctx().output_mut(|o| o.copied_text = live_logs.join("\n"));
                            }
                        });
                    });
                    if view.python_logs_open {
                        egui::ScrollArea::vertical()
                            .id_salt(ui.id().with("infer_py_logs"))
                            .max_height(160.0)
                            .stick_to_bottom(true)
                            .show(ui, |ui| {
                                for line in &live_logs {
                                    ui.label(egui::RichText::new(line)
                                        .monospace().size(theme::text::MICRO).color(theme::text_muted()));
                                }
                            });
                    }
                });
            }
        }

        // ── EMBEDDINGS (OutputKind::Embedding foundation models) ──────────────────
        if let Some(emb) = view.embeddings.clone() {
            if view.model.as_ref().is_some_and(|m| m.path == emb.model_path && m.manifest.is_embedding()) {
                let stale = emb.edit_sig != ctx.edit_sig;
                let emb_title = format!("EMBEDDINGS · {}", emb.model);
                let emb_status = if stale { StageStatus::Busy } else { StageStatus::On };
                let emb_verdict = if stale { "stale" } else { "" };
                let emb_top = ui.cursor().top();
                let n_win = emb.raw.len();
                let dim = emb.raw.dim;
                let emb_bytes = n_win.saturating_mul(dim).saturating_mul(4);
                let win_s = emb.raw.items.first()
                    .map(|w| w.end_s - w.start_s)
                    .or_else(|| manifest.as_ref().map(|m| m.input.window_s))
                    .unwrap_or(0.0);
                let n_ch = view.contract.as_ref()
                    .and_then(|c| c.plan())
                    .map(|p| p.n_rows())
                    .unwrap_or(ctx.channel_names.len());
                let ep = emb.execution_provider.as_deref().unwrap_or("CPU");

                module_titled(ui, icon::CPU, &emb_title, emb_status, emb_verdict, |ui| {
                    // 1. Plain-English explanation of what the foundation encoder produced.
                    ui.add(egui::Label::new(
                        egui::RichText::new(format!(
                            "Encoded each {} EEG window ({n_ch} ch) into a {dim}-number feature vector (neural fingerprint).",
                            fmt_secs(win_s),
                        )).size(sz(theme::text::SMALL)).color(theme::text_muted())
                    ).wrap());
                    ui.add_space(theme::space::XS);

                    // 2. Compact Input → Embedding Matrix summary card.
                    theme::card(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = egui::vec2(theme::space::MD, theme::space::XS);
                            ui.vertical(|ui| {
                                ui.spacing_mut().item_spacing.y = 1.0;
                                ui.label(egui::RichText::new("INPUT")
                                    .size(sz(theme::text::MICRO)).color(theme::text_faint()));
                                ui.label(egui::RichText::new(format!(
                                    "{n_win} windows × {n_ch} ch ({})", fmt_secs(win_s)
                                )).num().size(sz(theme::text::TICK)).color(theme::text_primary()));
                                if let Some(raw_bytes) = ctx.tensor_bytes {
                                    ui.label(egui::RichText::new(format!(
                                        "≈ {} raw EEG", fmt_bytes(raw_bytes)
                                    )).size(sz(theme::text::MICRO)).color(theme::text_faint()));
                                }
                            });
                            ui.label(egui::RichText::new(icon::ARROW_RIGHT)
                                .size(sz(theme::text::BODY)).color(theme::accent()));
                            ui.vertical(|ui| {
                                ui.spacing_mut().item_spacing.y = 1.0;
                                ui.label(egui::RichText::new("EMBEDDING MATRIX")
                                    .size(sz(theme::text::MICRO)).color(theme::text_faint()));
                                ui.label(egui::RichText::new(format!("{n_win} × {dim} features"))
                                    .num().size(sz(theme::text::TICK)).strong().color(theme::success()));
                                ui.label(egui::RichText::new(format!(
                                    "{} · f32 · {} · {ep}", fmt_bytes(emb_bytes), fmt_dur(emb.elapsed)
                                )).size(sz(theme::text::MICRO)).color(theme::text_faint()));
                            });
                        });
                    });

                    if let Some(note) = &emb.ep_fallback_note {
                        ui.add_space(theme::space::XS);
                        ui.label(egui::RichText::new(format!("{}  {note}", icon::WARNING))
                            .size(sz(theme::text::MICRO)).color(theme::warn()));
                    }

                    // 3. Interactive Feature Fingerprint strip.
                    if emb.preview.cols > 0 && emb.preview.bands > 0 {
                        ui.add_space(theme::space::SM);
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("FEATURE FINGERPRINT")
                                .size(sz(theme::text::MICRO)).strong().color(theme::text_faint()));
                            ui.label(egui::RichText::new(format!("({n_win} × {dim})"))
                                .num().size(sz(theme::text::MICRO)).color(theme::text_faint()));
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                ui.label(egui::RichText::new("hover to inspect · click to jump")
                                    .size(sz(theme::text::MICRO)).color(theme::text_faint()));
                            });
                        });
                        ui.add_space(theme::space::XS);
                        if let Some(seek_t) = draw_embedding_heatmap(ui, &emb, &ctx.annotations) {
                            view.seek_request = Some(seek_t);
                        }
                    }

                    // 4. Few-Shot Probe (classify on this recording).
                    ui.add_space(theme::space::SM);
                    ui.separator();
                    ui.add_space(theme::space::XS);
                    ui.label(egui::RichText::new("FEW-SHOT PROBE (CLASSIFY ON THIS RECORDING)")
                        .size(sz(theme::text::MICRO)).strong().color(theme::text_faint()));
                    ui.add(egui::Label::new(
                        egui::RichText::new(format!(
                            "Train a lightweight classifier on these {dim}-D vectors using your recording annotations, then project onto the EEG plot."
                        )).size(sz(theme::text::MICRO)).color(theme::text_faint())
                    ).wrap());
                    ui.add_space(theme::space::XS);
                    let (labels, examples) = crate::infer::embedding::label_windows_from_annotations(
                        &emb.raw, &ctx.annotations, 0.25,
                    );
                    if labels.len() < 2 {
                        ui.add(egui::Label::new(
                            egui::RichText::new(format!(
                                "Add annotations for at least 2 distinct classes on the signal plot to train a probe (found {} class(es) across {} window(s)).",
                                labels.len(), examples.len(),
                            )).size(sz(theme::text::SMALL)).color(theme::text_muted())
                        ).wrap());
                    } else {
                        ui.label(egui::RichText::new(format!(
                            "Matched {}/{n_win} windows across {} classes: {}",
                            examples.len(), labels.len(), labels.join(", "),
                        )).size(sz(theme::text::SMALL)).color(theme::text_muted()));
                        ui.add_space(theme::space::XS);
                        ui.horizontal_wrapped(|ui| {
                            use crate::infer::embedding::ProbeKind;
                            for pk in [ProbeKind::CosineCentroid, ProbeKind::RidgeLinear] {
                                let tip = match pk {
                                    ProbeKind::CosineCentroid =>
                                        "Matches each window to the average feature vector of each class — works even with 1 example per class.",
                                    ProbeKind::RidgeLinear =>
                                        "Fits a regularized linear boundary across all feature dimensions — stronger with several examples per class.",
                                };
                                if theme::chip_toggle(ui, pk.label(), view.probe_kind == pk, None)
                                    .on_hover_text(tip)
                                    .clicked()
                                {
                                    view.probe_kind = pk;
                                }
                            }
                            if ui.primary_button(format!("{}  Fit & project to plot lane", icon::CHART_BAR)).clicked() {
                                match crate::infer::embedding::TrainedProbe::fit(
                                    &emb.raw, labels.clone(), &examples, view.probe_kind,
                                ) {
                                    Ok(probe) => {
                                        let preds = probe.predict(&emb.raw);
                                        let pres = if preds.labels.len() == 2 {
                                            Presentation::Detection
                                        } else {
                                            Presentation::StateSequence
                                        };
                                        let mut dp = DocPredictions::new(
                                            format!("{} ({})", emb.model, probe.kind.label()),
                                            emb.model_path.clone(),
                                            pres,
                                            emb.edit_sig,
                                            preds,
                                            emb.adaptations.clone(),
                                            emb.elapsed,
                                            emb.raw.len(),
                                            emb.phase_secs,
                                            emb.provenance.clone(),
                                            emb.profile_name.clone(),
                                        );
                                        dp.execution_provider = emb.execution_provider.clone();
                                        let loo_txt = probe.loo_accuracy
                                            .map(|a| format!(" · LOO accuracy {:.1}%", a * 100.0))
                                            .unwrap_or_default();
                                        view.last_probe_summary = Some(format!(
                                            "Fitted {} on {} windows ({} classes){loo_txt}",
                                            probe.kind.label(), probe.n_labeled, probe.labels.len(),
                                        ));
                                        view.projected_preds_request = Some(Box::new(dp));
                                    }
                                    Err(e) => view.error = Some(format!("Probe fit failed: {e:#}")),
                                }
                            }
                        });
                    }
                    if let Some(summary) = &view.last_probe_summary {
                        ui.add_space(theme::space::XS);
                        ui.label(egui::RichText::new(summary)
                            .size(sz(theme::text::SMALL)).color(theme::success()))
                            .on_hover_text("LOO = leave-one-out cross-validation accuracy across the labeled windows.");
                        ui.label(egui::RichText::new("Projected to RESULT below and the EEG plot lane.")
                            .size(sz(theme::text::MICRO)).color(theme::text_faint()));
                    }

                    // 5. Export Matrix section.
                    ui.add_space(theme::space::SM);
                    ui.separator();
                    ui.add_space(theme::space::XS);
                    ui.label(egui::RichText::new("EXPORT MATRIX")
                        .size(sz(theme::text::MICRO)).strong().color(theme::text_faint()));
                    ui.add_space(theme::space::XS);
                    ui.horizontal_wrapped(|ui| {
                        if ui.button(format!("{}  Save .f32 + .json…", icon::EXPORT))
                            .on_hover_text(format!(
                                "Export the {n_win} × {dim} float32 embedding matrix + window timestamps JSON for Python or external analysis"
                            ))
                            .clicked()
                        {
                            let stem = crate::infer::embedding::cache_stem(
                                &emb.model,
                                Some(&ctx.file_name),
                                emb.edit_sig,
                            );
                            if let Some(dst) = rfd::FileDialog::new()
                                .set_title("Save embedding bundle (base filename)")
                                .set_file_name(stem)
                                .save_file()
                            {
                                match emb.raw.save_bundle(&dst) {
                                    Ok((_, jp)) => view.notice = Some(format!("Saved {}", jp.display())),
                                    Err(e) => view.error = Some(format!("Could not save embeddings: {e:#}")),
                                }
                            }
                        }
                        if ui.button(format!("{}  Cache locally", icon::FLOPPY_DISK))
                            .on_hover_text("Save embeddings into Phasic's local embeddings cache")
                            .clicked()
                        {
                            if let Some(dir) = crate::infer::embedding::default_cache_dir() {
                                let stem = dir.join(crate::infer::embedding::cache_stem(
                                    &emb.model,
                                    Some(&ctx.file_name),
                                    emb.edit_sig,
                                ));
                                match emb.raw.save_bundle(&stem) {
                                    Ok((_, jp)) => {
                                        if let Some(cur) = view.embeddings.as_mut() {
                                            cur.cached_path = Some(jp.clone());
                                        }
                                        view.notice = Some(format!("Cached {}", jp.display()));
                                    }
                                    Err(e) => view.error = Some(format!("Could not cache embeddings: {e:#}")),
                                }
                            }
                        }
                    });
                    if let Some(cp) = &emb.cached_path {
                        ui.label(egui::RichText::new(format!("Cached: {}", cp.display()))
                            .size(sz(theme::text::MICRO)).color(theme::text_faint()));
                    }
                });
                if predictions.is_none() && std::mem::take(&mut view.scroll_to_result) {
                    let rect = egui::Rect::from_min_max(
                        egui::pos2(ui.min_rect().left(), emb_top),
                        egui::pos2(ui.min_rect().right(), ui.cursor().top()),
                    );
                    ui.scroll_to_rect(rect, Some(egui::Align::TOP));
                    ui.ctx().request_repaint();
                }
                ui.add_space(theme::space::SM);
            }
        }

        // ── RESULT ────────────────────────────────────────────────────────────────
        if let Some(p) = predictions {
            let title = format!("RESULT · {}", p.model);
            let roles = crate::infer::sleep::stage_roles(&p.raw.labels);
            let stale = p.edit_sig != ctx.edit_sig;
            let other_model = view.model.as_ref().is_none_or(|m| m.path != p.model_path);
            let res_status = if stale || other_model { StageStatus::Busy } else { StageStatus::On };
            let res_verdict = if stale { "stale" } else if other_model { "previous model" } else { "" };

            let result_top = ui.cursor().top();
            module_titled(ui, icon::CHART_BAR, &title, res_status, res_verdict, |ui| {
                if other_model {
                    callout(ui, theme::warn(), icon::INFO,
                            "This result is from a previous run, not the model loaded above.");
                    ui.add_space(theme::space::XS);
                }
                if stale {
                    callout(ui, theme::warn(), icon::WARNING,
                            "Processing edits changed since this run — re-run to update predictions.");
                    ui.add_space(theme::space::XS);
                }

                if p.is_detection() {
                    detection_body(ui, view, p, ctx, span);
                } else {
                    sequence_body(ui, view, p, ctx, roles.as_ref(), overview, span);
                }

                trust_and_agreement_section(ui, view, p, ctx);

                if let Some(note) = &view.notice {
                    ui.add_space(theme::space::XS);
                    callout(ui, theme::success(), icon::CHECK, note);
                }

                if !p.adaptations.is_empty() {
                    ui.add_space(theme::space::MD);
                    adapt_callout(ui, &p.adaptations);
                }
            });
            if std::mem::take(&mut view.scroll_to_result) {
                let rect = egui::Rect::from_min_max(
                    egui::pos2(ui.min_rect().left(), result_top),
                    egui::pos2(ui.min_rect().right(), ui.cursor().top()),
                );
                ui.scroll_to_rect(rect, Some(egui::Align::TOP));
                ui.ctx().request_repaint();
            }
        }

        // ── CONTRACT & CHANNELS (collapsible by default when it fits cleanly) ─────
        if let Some(m) = &manifest {
            let (status, verdict) = contract_verdict(view.contract.as_ref());
            let auto_open = matches!(view.contract, Some(ContractState::Failed { .. }))
                || view.fixit_open
                || view.save_profile_open
                || view.allow_interp
                || view.override_interp_cap;
            let open = view.contract_open || auto_open;
            let arrow = if open { icon::CARET_DOWN } else { icon::CARET_RIGHT };
            ui.add_space(theme::space::LG);
            let hdr_resp = module_header_clickable(
                ui,
                arrow,
                "CONTRACT & CHANNELS",
                status,
                &verdict,
            ).on_hover_text("Click to inspect automatic preprocessing, signal contract, and channel mapping");
            if hdr_resp.clicked() {
                view.contract_open = !open;
            }
            if open {
                ui.add_space(theme::space::MD);
                cadence_strip(ui, m);
                ui.add_space(theme::space::SM);
                profile_bar(ui, view, ctx);
                if view.save_profile_open {
                    ui.add_space(theme::space::XS);
                    profile_save_bar(ui, view, ctx);
                }
                if let Some((ok, msg)) = &view.profile_notice {
                    ui.add_space(theme::space::XS);
                    ui.label(egui::RichText::new(msg)
                        .size(sz(theme::text::TICK))
                        .color(if *ok { theme::text_muted() } else { theme::error() }));
                }
                ui.add_space(theme::space::SM);
                let missing_named = match view.contract.as_ref() {
                    Some(ContractState::Failed { missing_named, .. }) => missing_named.clone(),
                    _ => Vec::new(),
                };
                let qc_has_nyquist = view.qc_report.as_ref()
                    .is_some_and(|r| r.findings.iter().any(|f| f.code == "nyquist_upsample"));
                match view.contract.as_ref() {
                    Some(ContractState::Fits(plan)) => {
                        contract_body(ui, m, plan, ctx, span, qc_has_nyquist);
                        if view.allow_interp || view.override_interp_cap {
                            ui.add_space(theme::space::XS);
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing.x = theme::space::SM;
                                let note = if view.override_interp_cap {
                                    "Spline interpolation override active (exceeds 25% cap)"
                                } else {
                                    "Spline interpolation opt-in active"
                                };
                                ui.label(egui::RichText::new(note)
                                    .size(sz(theme::text::MICRO))
                                    .color(if view.override_interp_cap { theme::error() } else { theme::warn() }));
                                if ui.add(egui::Button::new("Disable interpolation")
                                        .min_size(egui::vec2(0.0, theme::CONTROL_H)))
                                    .clicked()
                                {
                                    disable_interp = true;
                                }
                            });
                        }
                        ui.add_space(theme::space::XS);
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing.x = theme::space::SM;
                            if ui.add(egui::Button::new(format!("{}  Open as Recipe / Preview", icon::FLASK))
                                    .min_size(egui::vec2(0.0, theme::CONTROL_H)))
                                .on_hover_text("Synthesize a Recipe v4 reproducing this ephemeral prep in the Recipe Workbench")
                                .clicked()
                            {
                                view.open_recipe_request = true;
                            }
                            if let Some(rep) = view.qc_report.as_ref() {
                                if rep.findings.is_empty() && rep.windows_sampled > 0 {
                                    ui.label(egui::RichText::new(format!(
                                        "{}  Signal QC ok ({} windows)", icon::CHECK, rep.windows_sampled,
                                    )).size(sz(theme::text::MICRO)).color(theme::text_faint()));
                                }
                            }
                        });
                    }
                    Some(ContractState::Failed { .. }) => {}
                    None => {
                        ui.label(egui::RichText::new(
                            "No finite recording to compile this contract against.")
                            .size(sz(theme::text::TICK)).color(theme::text_faint()));
                    }
                }
                if view.fixit_open && !ctx.base_channels.is_empty() {
                    ui.add_space(theme::space::SM);
                    profile_fixit_drawer(ui, view, m, ctx, &missing_named);
                }
                ui.add_space(theme::space::XS);
            }
        }

        if let Some(over_cap) = enable_interp {
            view.allow_interp = true;
            view.override_interp_cap = over_cap;
            view.contract_sig = None;
        }
        if disable_interp {
            view.allow_interp = false;
            view.override_interp_cap = false;
            view.contract_sig = None;
        }
        if let Some((kind, factor)) = qc_scale_action {
            let mut targets: Vec<String> = Vec::new();
            for c in &view.effective_channels {
                if c.kind != kind { continue; }
                let pre_name = c.source_idx
                    .and_then(|si| ctx.base_channels.iter().find(|b| b.source_idx == Some(si)).map(|b| b.name.clone()))
                    .unwrap_or_else(|| c.name.clone());
                if !targets.contains(&pre_name) {
                    targets.push(pre_name);
                }
            }
            let p = ensure_profile_mut(view, ctx);
            for nm in targets {
                let cur = crate::profile::scale_factor_for(&nm, &p.channels);
                crate::profile::set_scale_exact(&mut p.channels, &nm, Some(cur * factor));
            }
            view.profile_dirty = true;
            view.contract_sig  = None;
            view.qc_sig        = None;
            view.profile_notice = Some((true, format!("Applied ×{factor} scaling to {kind:?} channels")));
        }
    });

    run_requested
}

/// The **state-sequence** presentation: a hypnogram, what the model was torn between, and
/// what the night amounted to.
fn sequence_body(ui: &mut egui::Ui, view: &mut InferView, p: &DocPredictions,
                 ctx: &InferContext,
                 roles: Option<&crate::infer::sleep::StageRoles>,
                 overview: Option<&crate::data::PlotCache>, span: Span) {
    let epochs = p.epochs();
    if epochs.is_empty() { return; }
    let grain = p.raw.items.first().map_or(0.0, |i| i.end_s - i.start_s);

    // Epoch control using theme::segmented_tips.
    let aggregatable = roles.is_some() && grain > 0.0 && grain < 30.0;
    ui.horizontal(|ui| {
        if aggregatable {
            let native_lbl = format!("{} native", fmt_secs(grain));
            let selected = if p.epoch_s == 0.0 { 0 } else { 1 };
            if let Some(pick) = theme::segmented_tips(
                ui,
                &[
                    (native_lbl.as_str(), "Every prediction the model made"),
                    ("30 s clinical",     "Majority vote onto the 30 s epochs sleep is scored in"),
                ],
                selected,
            ) {
                view.epoch_request = Some(if pick == 0 { 0.0 } else { 30.0 });
            }
        }
        let total: f64 = epochs.iter().map(|e| e.duration_s()).sum();
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(egui::RichText::new(format!("{} scored", fmt_hms(total)))
                         .num().size(sz(theme::text::MICRO)).color(theme::text_faint()));
        });
    });
    ui.add_space(theme::space::SM);

    // Compute shared dynamic left gutter from widest label so hypnogram and ribbon align.
    let pad_l = measure_label_gutter(ui, &p.raw.labels, overview.filter(|_| span >= Span::Split));

    // The hypnogram, then the probability ribbon on the same axis.
    if let Some(t) = draw_hypnogram(ui, p, epochs, roles, overview, span, pad_l) {
        view.seek_request = Some(t);
    }
    ui.add_space(theme::space::XS);
    draw_ribbon(ui, p, epochs, roles, pad_l);

    // Architecture — only for a track whose classes are actually sleep stages.
    if let (Some(r), Some(arch)) = (roles, p.architecture()) {
        ui.add_space(theme::space::MD);
        sub_head(ui, "ARCHITECTURE", Some((
            format!("from {} · {} epochs", p.model,
                    fmt_secs(if p.epoch_s > 0.0 { p.epoch_s } else { grain })),
            theme::text_faint())));
        ui.add_space(theme::space::XS);
        arch_tiles(ui, arch, span);

        ui.add_space(theme::space::MD);
        sub_head(ui, "STAGES", Some(("share of total sleep time".into(), theme::text_faint())));
        ui.add_space(theme::space::XS);
        stage_rows(ui, p, arch, r);
    } else {
        ui.add_space(theme::space::MD);
        sub_head(ui, "CLASSES", Some(("share of recording".into(), theme::text_faint())));
        ui.add_space(theme::space::XS);
        let mix = p.raw.class_mix();
        for (i, label) in p.raw.labels.iter().enumerate() {
            dist_bar(ui, label, theme::categorical(i), mix.get(i).copied().unwrap_or(0.0));
        }
    }

    ui.add_space(theme::space::MD);
    result_actions(ui, view, p, ctx, roles);
}

/// The **detection** presentation: one class's probability against a threshold the user sets,
/// and the events that threshold implies.
fn detection_body(ui: &mut egui::Ui, view: &mut InferView, p: &DocPredictions,
                  ctx: &InferContext, span: Span) {
    let positive = p.positive_class();
    let label = p.raw.labels.get(positive).map(String::as_str).unwrap_or("positive");
    let owned_curve;
    let curve: &[(f64, f64, f32)] = match p.display_curve() {
        Some((_, pts)) => pts,
        None => {
            owned_curve = p.raw.class_curve(positive);
            &owned_curve
        }
    };
    if curve.is_empty() { return; }

    let mut thr = p.threshold as f64;
    if theme::tick_slider(ui, "Threshold", &mut thr, 0.01..=0.99, 0.005, "") {
        view.threshold_request = Some(thr as f32);
    }
    ui.add_space(theme::space::SM);

    if let Some(t) = draw_detection(ui, curve, positive, label, p.threshold, span) {
        view.seek_request = Some(t);
    }

    let events = detect_events(curve, p.threshold);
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
                ui.add_sized([sz(22.0), 0.0], egui::Label::new(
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
    result_actions(ui, view, p, ctx, None);
}

/// Measure a dynamic left label gutter wide enough for the longest class / overview name.
fn measure_label_gutter(ui: &egui::Ui, labels: &[String], overview: Option<&crate::data::PlotCache>) -> f32 {
    let font = egui::FontId::new(sz(theme::text::MICRO), egui::FontFamily::Monospace);
    let mut widest = sz(24.0);
    ui.fonts(|f| {
        for l in labels {
            let w = f.layout_no_wrap(l.clone(), font.clone(), theme::text_muted()).size().x;
            widest = widest.max(w);
        }
        if let Some(o) = overview {
            for ch in 0..o.n_channels.min(2) {
                if let Some(name) = o.channel_names.get(ch) {
                    let w = f.layout_no_wrap(name.clone(), font.clone(), theme::text_faint()).size().x;
                    widest = widest.max(w);
                }
            }
        }
    });
    (widest + 20.0).clamp(sz(44.0), sz(104.0))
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
                  overview: Option<&crate::data::PlotCache>, span: Span,
                  pad_l: f32) -> Option<f64> {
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
    let pad_r = 6.0_f32;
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
            draw_overview_channel(pt, o, ch, t0, t1, plot_l, plot_w, yc, per * 0.40);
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
               roles: Option<&crate::infer::sleep::StageRoles>, pad_l: f32) {
    let n = p.raw.labels.len();
    if n == 0 || epochs.is_empty() { return; }
    // Deepest at the bottom, matching the lanes above.
    let order: Vec<usize> = roles.map(|r| r.order.clone())
                                 .unwrap_or_else(|| (0..n).collect());

    let t0 = epochs.first().map_or(0.0, |e| e.start_s);
    let t1 = epochs.last().map_or(t0 + 1.0, |e| e.end_s);
    let sp = (t1 - t0).max(1e-9);

    let w = ui.available_width();
    let (pad_r, h) = (6.0_f32, 34.0_f32);
    let (rect, _) = ui.allocate_exact_size(egui::vec2(w, h), egui::Sense::hover());
    let plot_l = rect.left() + pad_l;
    let plot_w = (rect.right() - pad_r - plot_l).max(1.0);
    let pt = ui.painter();

    let cols = plot_w.floor().max(1.0) as usize;
    let mut acc = vec![0.0f32; n];
    for c in 0..cols {
        let ct0 = t0 + (c as f64 / cols as f64) * sp;
        let ct1 = t0 + ((c + 1) as f64 / cols as f64) * sp;
        let i0 = epochs.partition_point(|e| e.end_s <= ct0).min(epochs.len() - 1);
        let i1 = epochs.partition_point(|e| e.start_s < ct1).clamp(i0 + 1, epochs.len());
        acc.fill(0.0);
        for e in &epochs[i0..i1] {
            for (a, v) in acc.iter_mut().zip(&e.probs) { *a += *v; }
        }
        let k = (i1 - i0).max(1) as f32;
        let x = plot_l + c as f32;
        let mut y = rect.bottom();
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
                  class_label: &str, thr: f32, span: Span) -> Option<f64> {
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

    // Per-pixel-column maximum, not mean: a detector's peak is the whole point.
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

    // Hover crosshair + tooltip, matching draw_hypnogram.
    let mut clicked = None;
    if let Some(pos) = resp.hover_pos() {
        if pos.x >= plot_l && pos.x <= plot_r {
            let t = t0 + (pos.x - plot_l) as f64 / plot_w as f64 * sp;
            let ci = ((pos.x - plot_l).floor() as usize).min(cols.saturating_sub(1));
            let v = vals.get(ci).copied().unwrap_or(0.0);
            let cx = pos.x.round();
            pt.line_segment([egui::pos2(cx, rect.top()), egui::pos2(cx, bot)],
                            egui::Stroke::new(theme::BORDER_W, alpha(theme::accent(), 160)));
            let dot_col = if v >= thr { theme::warn() } else { col };
            pt.circle_filled(egui::pos2(cx, y_at(v)), 3.5, dot_col);
            pt.circle_stroke(egui::pos2(cx, y_at(v)), 3.5,
                             egui::Stroke::new(theme::TRACE_W, theme::surface()));
            resp.clone().on_hover_text(format!(
                "{}  ·  P({class_label}) = {v:.2}", fmt_clock(t)));
            if resp.clicked() { clicked = Some(t); }
        }
    }

    pt.line_segment([egui::pos2(plot_l, bot + 1.5), egui::pos2(plot_r, bot + 1.5)],
                    egui::Stroke::new(theme::BORDER_W, theme::border()));
    for (t, lbl) in time_ticks(t0, t1) {
        pt.text(egui::pos2(x_at(t), bot + 3.0), egui::Align2::CENTER_TOP,
                &lbl, font.clone(), theme::text_faint());
    }

    clicked
}

/// The night's headline numbers.  All 6 tiles are always shown (wrapping naturally in Rail).
fn arch_tiles(ui: &mut egui::Ui, a: &crate::infer::sleep::Architecture, _span: Span) {
    let tiles: Vec<(String, &str)> = vec![
        (fmt_hms(a.tst_s),                                "Total sleep"),
        (format!("{:.0} %", a.efficiency * 100.0),        "Efficiency"),
        (fmt_mins(a.onset_latency_s),                     "Sleep onset"),
        (a.rem_latency_s.map_or_else(|| "—".into(), fmt_mins), "REM latency"),
        (fmt_mins(a.waso_s),                              "WASO"),
        (a.awakenings.to_string(),                        "Awakenings"),
    ];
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
        ui.painter().rect_filled(sw, theme::RADIUS_SM, color);
        ui.add_sized([sz(40.0), 0.0], egui::Label::new(
            egui::RichText::new(label).size(sz(theme::text::TICK))).truncate());
        ui.add_sized([sz(48.0), 0.0], egui::Label::new(
            egui::RichText::new(fmt_mins(secs)).num().size(sz(theme::text::TICK))
                .color(theme::text_muted())));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            match frac {
                Some(f) => {
                    ui.add_sized([sz(44.0), 0.0], egui::Label::new(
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
                  ctx: &InferContext,
                  roles: Option<&crate::infer::sleep::StageRoles>) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(theme::space::SM, theme::space::SM);
        ui.menu_button(format!("{}  Export  {}", icon::DOWNLOAD_SIMPLE, icon::CARET_DOWN), |ui| {
            let sidecar_enabled = ctx.sidecar_path.is_some() && ctx.annotations_ready;
            let sidecar_hover = match &ctx.sidecar_path {
                Some(path) => {
                    let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("_events.tsv");
                    format!("Add bouts to annotations and save {fname} beside the recording (auto-loads on reopen)")
                }
                None => "Requires a recording opened from disk".into(),
            };
            let disabled_hover = if ctx.sidecar_path.is_none() {
                "Unavailable for unsaved or live recordings"
            } else {
                "Waiting for existing recording annotations to finish loading"
            };
            if ui.add_enabled(sidecar_enabled, egui::Button::new("Save beside file (_events.tsv)"))
                 .on_hover_text(sidecar_hover)
                 .on_disabled_hover_text(disabled_hover)
                 .clicked()
            {
                if ctx.sidecar_path.as_ref().is_some_and(|path| path.exists()) {
                    view.confirm_sidecar_overwrite = true;
                } else {
                    view.save_sidecar_request = true;
                }
                ui.close_menu();
            }
            if ui.button("BIDS _events.tsv…")
                 .on_hover_text("Write model bouts as a BIDS-compatible TSV with confidence and source_model columns")
                 .clicked()
            {
                export_bids_tsv(view, p, ctx);
                ui.close_menu();
            }
            ui.separator();
            if p.is_detection() {
                if ui.button("Events CSV…")
                     .on_hover_text("Write detected above-threshold events as CSV")
                     .clicked()
                {
                    export_events(view, p, &ctx.file_stem);
                    ui.close_menu();
                }
            } else if ui.button("Epochs CSV…")
                 .on_hover_text("Write one row per epoch: start, end, class, probabilities")
                 .clicked()
            {
                export_epochs(view, p, &ctx.file_stem);
                ui.close_menu();
            }
        });
        if ui.button("Add as annotations")
             .on_hover_text("Turn each bout / detected event into an editable, undoable annotation")
             .clicked()
        {
            view.annotate_request = true;
        }
        // A shortcut to the first REM epoch at the displayed grain.
        if let Some(rem) = roles.and_then(|r| r.rem) {
            if let Some(first) = p.epochs().iter().find(|e| e.class == rem) {
                if ui.button("Jump to first REM").clicked() {
                    view.seek_request = Some(first.start_s);
                }
            }
        }
        let lane_lbl = if p.lane_visible { "Hide lane" } else { "Show lane" };
        if ui.button(lane_lbl)
             .on_hover_text("Toggle the prediction lane under the EEG plot")
             .clicked()
        {
            view.toggle_lane_request = true;
        }
        if ui.button("Clear")
             .on_hover_text("Remove these predictions from the recording")
             .clicked()
        {
            view.clear_request = true;
        }
    });

    if view.confirm_sidecar_overwrite {
        if let Some(path) = &ctx.sidecar_path {
            let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("_events.tsv");
            ui.add_space(theme::space::XS);
            theme::card(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(theme::space::SM, theme::space::XS);
                    ui.add(egui::Label::new(
                        egui::RichText::new(format!(
                            "{fname} already exists — overwrite with merged recording + model annotations?"
                        )).size(sz(theme::text::TICK)).color(theme::warn())
                    ).wrap());
                    if ui.button(egui::RichText::new("Overwrite").color(theme::warn())).clicked() {
                        view.confirm_sidecar_overwrite = false;
                        view.save_sidecar_request = true;
                    }
                    if ui.button("Cancel").clicked() {
                        view.confirm_sidecar_overwrite = false;
                    }
                });
            });
        } else {
            view.confirm_sidecar_overwrite = false;
        }
    }
}

/// Write UTF-8 text atomically via a sibling temporary file + rename.
pub(crate) fn write_atomic_text(path: &std::path::Path, content: &str) -> std::io::Result<()> {
    let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("events.tsv");
    let tmp = path.with_file_name(format!(".{fname}.phasic-tmp"));
    if let Err(e) = std::fs::write(&tmp, content) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    #[cfg(windows)]
    if path.exists() {
        let _ = std::fs::remove_file(path);
    }
    if let Err(e) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(())
}

/// Write model bouts as a standalone BIDS-compatible `_events.tsv` with provenance columns.
fn export_bids_tsv(view: &mut InferView, p: &DocPredictions, ctx: &InferContext) {
    let scored = p.annotation_bouts_scored();
    if scored.is_empty() {
        view.notice = Some("No bouts or detected events to export.".into());
        return;
    }
    let default_name = ctx.sidecar_path.as_ref()
        .and_then(|path| path.file_name())
        .and_then(|s| s.to_str())
        .map(str::to_string)
        .unwrap_or_else(|| format!("{}_events.tsv", ctx.file_stem));
    let Some(mut path) = rfd::FileDialog::new()
        .set_title("Export BIDS events TSV")
        .add_filter("BIDS Events TSV", &["tsv"])
        .set_file_name(&default_name)
        .save_file() else { return };
    if path.extension().is_none() {
        path.set_extension("tsv");
    }

    let rows: Vec<(crate::io::Annotation, Option<f32>, Option<&str>)> = scored.into_iter()
        .map(|(a, conf)| (a, Some(conf), Some(p.model.as_str())))
        .collect();
    let tsv = crate::io::bids::format_events_tsv_with_provenance(&rows);
    if let Err(e) = write_atomic_text(&path, &tsv) {
        view.error = Some(format!("could not write {}: {e}", path.display()));
    } else {
        let json_path = crate::io::bids::companion_events_json_path(&path);
        let json = p.events_provenance(Some(&ctx.file_name), &ctx.annotations).to_events_json();
        let json_note = match write_atomic_text(&json_path, &json) {
            Ok(()) => " + _events.json",
            Err(e) => {
                view.error = Some(format!("wrote TSV, but could not write {}: {e}", json_path.display()));
                ""
            }
        };
        view.notice = Some(format!(
            "Exported {} event{} to {}{json_note}",
            rows.len(),
            if rows.len() == 1 { "" } else { "s" },
            path.file_name().and_then(|s| s.to_str()).unwrap_or("TSV"),
        ));
    }
}

/// Compact post-run trust readout (`BAD_*` overlap, entropy, collapse) plus a collapsible
/// 1-click agreement comparison against existing recording annotations.
fn trust_and_agreement_section(
    ui:   &mut egui::Ui,
    view: &mut InferView,
    p:    &DocPredictions,
    ctx:  &InferContext,
) {
    let trust = crate::infer::compute_trust_summary(&p.raw, p.presentation, &ctx.annotations);
    ui.add_space(theme::space::SM);
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = theme::space::SM;
        let line = format!(
            "Trust  ·  conf {:.0}%  ·  entropy {:.2}  ·  BAD overlap {:.1}%",
            trust.mean_confidence * 100.0,
            trust.mean_entropy_norm,
            trust.bad_overlap_frac * 100.0,
        );
        ui.label(egui::RichText::new(line).num().size(sz(theme::text::MICRO)).color(theme::text_faint()));
    });
    for w in &trust.warnings {
        ui.add_space(theme::space::XS);
        callout(ui, theme::warn(), icon::WARNING, w);
    }

    if ctx.annotations_ready && !ctx.annotations.is_empty() {
        ui.add_space(theme::space::XS);
        let arrow = if view.compare_open { icon::CARET_DOWN } else { icon::CARET_RIGHT };
        if ui.add(egui::Button::new(
            egui::RichText::new(format!("{arrow}  Compare with annotations ({})", ctx.annotations.len()))
                .size(sz(theme::text::MICRO)),
        ).frame(false)).clicked() {
            view.compare_open = !view.compare_open;
        }
        if view.compare_open {
            ui.add_space(theme::space::XS);
            theme::card(ui, |ui| {
                if p.is_detection() {
                    let labels = crate::infer::distinct_annotation_labels(&ctx.annotations);
                    if !labels.is_empty() {
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("Reference label:")
                                .size(sz(theme::text::MICRO)).color(theme::text_muted()));
                            let cur = view.compare_label_filter.as_deref().unwrap_or("Auto");
                            egui::ComboBox::from_id_salt(("infer_cmp_lbl", view.doc))
                                .selected_text(cur)
                                .show_ui(ui, |ui| {
                                    if ui.selectable_label(view.compare_label_filter.is_none(), "Auto").clicked() {
                                        view.compare_label_filter = None;
                                    }
                                    for l in &labels {
                                        let sel = view.compare_label_filter.as_deref() == Some(l.as_str());
                                        if ui.selectable_label(sel, l).clicked() {
                                            view.compare_label_filter = Some(l.clone());
                                        }
                                    }
                                });
                        });
                        ui.add_space(theme::space::XS);
                    }
                    match crate::infer::compare_detection_annotations(
                        &p.raw, p.positive_class(), p.threshold, &ctx.annotations,
                        view.compare_label_filter.as_deref(),
                    ) {
                        Some(ag) => {
                            let auc_s = ag.roc_auc.map_or_else(|| "n/a".into(), |v| format!("{v:.3}"));
                            let prec_s = ag.precision.map_or_else(|| "n/a".into(), |v| format!("{:.1}%", v * 100.0));
                            let rec_s = ag.recall.map_or_else(|| "n/a".into(), |v| format!("{:.1}%", v * 100.0));
                            ui.label(egui::RichText::new(format!(
                                "ROC-AUC {auc_s}  ·  Prec {prec_s}  ·  Rec {rec_s}  (at p ≥ {:.2})",
                                ag.threshold,
                            )).num().size(sz(theme::text::TICK)).color(theme::text_primary()));
                            ui.label(egui::RichText::new(format!(
                                "TP {}  ·  FP {}  ·  FN {}  ·  TN {}  ({} positive windows, matched: {})",
                                ag.tp, ag.fp, ag.fn_count, ag.tn, ag.n_pos_windows,
                                ag.matched_labels.join(", "),
                            )).num().size(sz(theme::text::MICRO)).color(theme::text_faint()));
                        }
                        None => {
                            ui.label(egui::RichText::new(
                                "No annotations matched the positive class label — pick a reference label above."
                            ).size(sz(theme::text::MICRO)).color(theme::text_faint()));
                        }
                    }
                } else {
                    match crate::infer::compare_sequence_annotations(p.epochs(), &p.raw.labels, &ctx.annotations) {
                        Some(ag) => {
                            let kappa_s = ag.kappa.map_or_else(|| "n/a".into(), |k| format!("{k:.3}"));
                            let macro_s = ag.macro_recall.map_or_else(|| "n/a".into(), |r| format!("{:.1}%", r * 100.0));
                            ui.label(egui::RichText::new(format!(
                                "Acc {:.1}%  ·  Cohen's κ {kappa_s}  ·  Macro rec {macro_s}  ({}/{} epochs)",
                                ag.accuracy * 100.0, ag.n_epochs, ag.total_epochs,
                            )).num().size(sz(theme::text::TICK)).color(theme::text_primary()));
                            ui.add_space(theme::space::XS);
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing.x = theme::space::SM;
                                for (lbl, rec) in &ag.per_class {
                                    let txt = match rec {
                                        Some(r) => format!("{lbl} {:.0}%", r * 100.0),
                                        None    => format!("{lbl} —"),
                                    };
                                    ui.label(egui::RichText::new(txt).num()
                                        .size(sz(theme::text::MICRO)).color(theme::text_muted()));
                                }
                            });
                        }
                        None => {
                            ui.label(egui::RichText::new(
                                "No annotations matched this model's class labels."
                            ).size(sz(theme::text::MICRO)).color(theme::text_faint()));
                        }
                    }
                }
            });
        }
    }
}

/// RFC-4180 CSV field escaping (quotes fields containing comma, quote, or newline).
fn csv_escape(s: &str) -> String {
    if s.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

/// Write one row per epoch: start, end, class, and every class probability.
fn export_epochs(view: &mut InferView, p: &DocPredictions, stem: &str) {
    let default_name = format!("{stem}_epochs.csv");
    let Some(mut path) = rfd::FileDialog::new()
        .set_title("Export predicted epochs")
        .add_filter("CSV", &["csv"])
        .set_file_name(&default_name)
        .save_file() else { return };
    if path.extension().is_none() {
        path.set_extension("csv");
    }

    let mut out = String::from("start_s,end_s,class");
    for l in &p.raw.labels {
        out.push(',');
        out.push_str(&csv_escape(&format!("p_{l}")));
    }
    out.push('\n');
    for e in p.epochs() {
        let lbl = p.raw.labels.get(e.class).map(String::as_str).unwrap_or("?");
        out.push_str(&format!("{:.3},{:.3},{}", e.start_s, e.end_s, csv_escape(lbl)));
        for v in &e.probs { out.push_str(&format!(",{v:.6}")); }
        out.push('\n');
    }
    if let Err(e) = std::fs::write(&path, out) {
        view.error = Some(format!("could not write {}: {e}", path.display()));
    } else {
        view.notice = Some(format!("Exported {}", path.file_name().and_then(|s| s.to_str()).unwrap_or("CSV")));
    }
}

/// Write detected above-threshold events as CSV (`start_s,end_s,duration_s,class,peak_p,threshold`).
fn export_events(view: &mut InferView, p: &DocPredictions, stem: &str) {
    let default_name = format!("{stem}_events.csv");
    let Some(mut path) = rfd::FileDialog::new()
        .set_title("Export detected events")
        .add_filter("CSV", &["csv"])
        .set_file_name(&default_name)
        .save_file() else { return };
    if path.extension().is_none() {
        path.set_extension("csv");
    }

    let pos = p.positive_class();
    let label = p.raw.labels.get(pos).map(String::as_str).unwrap_or("positive");
    let owned_curve;
    let curve: &[(f64, f64, f32)] = match p.display_curve() {
        Some((_, pts)) => pts,
        None => { owned_curve = p.raw.class_curve(pos); &owned_curve }
    };
    let events = detect_events(curve, p.threshold);

    let mut out = String::from("start_s,end_s,duration_s,class,peak_p,threshold\n");
    for ev in &events {
        out.push_str(&format!(
            "{:.3},{:.3},{:.3},{},{:.6},{:.3}\n",
            ev.start_s, ev.end_s, (ev.end_s - ev.start_s).max(0.0),
            csv_escape(label), ev.peak, p.threshold,
        ));
    }
    if let Err(e) = std::fs::write(&path, out) {
        view.error = Some(format!("could not write {}: {e}", path.display()));
    } else {
        view.notice = Some(format!("Exported {} event(s)", events.len()));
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
    if ctx.loading        { return Some("Recording is still loading…".into()); }
    if ctx.cleaning_busy  { return Some("Wait for ASR / ZapLine cleaning to finish before scoring.".into()); }
    if !ctx.can_run       { return Some("This document has no file to score.".into()); }
    match contract {
        Some(ContractState::Failed { message, .. }) => Some(format!("Contract cannot be met — {message}")),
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

/// What the run is doing right now, and how fast.
fn live_line(ui: &mut egui::Ui, view: &InferView, phase: Phase, ctx: &InferContext, multi_stage: bool) {
    ui.horizontal(|ui| {
        let unit = if multi_stage { "step" } else { "window" };
        let left = match (phase, view.progress()) {
            (Phase::Score, Some((d, t))) => format!("{unit} {d} of {t}"),
            (Phase::Bake, _)      => ctx.duration_s.map_or_else(
                || "reading the recording".into(), |d| format!("reading {}", fmt_hms(d))),
            (Phase::Tensorize, _) => ctx.tensor_shape.map_or_else(
                || "building tensor".into(), |(r, l)| format!("building tensor · {r} × {l}")),
            (Phase::Load, _)      => "loading the model".into(),
            _ => "scoring".into(),
        };
        let left_lbl = ui.label(egui::RichText::new(left).size(sz(theme::text::TICK)));
        if let Some(job) = view.job.as_ref() {
            left_lbl.on_hover_text(pretty_path(&job.running_model));
        }
        if let Some(s) = view.run_stats() {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let mut txt = if multi_stage {
                    format!("{:.0} step/s", s.windows_per_s)
                } else {
                    format!("{:.0} win/s", s.windows_per_s)
                };
                if let Some(eta) = s.eta_s { txt = format!("{txt} · ETA {}", fmt_eta(eta)); }
                ui.label(egui::RichText::new(txt).num().size(sz(theme::text::MICRO))
                             .color(theme::text_faint()));
            });
        }
    });
}

/// The run's own numbers, using scoring-phase seconds for throughput when available.
fn run_summary(ui: &mut egui::Ui, p: &DocPredictions) {
    ui.horizontal(|ui| {
        let total_secs = p.elapsed.as_secs_f32();
        let score_secs = p.phase_secs
            .and_then(|s| s[3])
            .filter(|&s| s > 0.0)
            .unwrap_or(total_secs);
        ui.label(egui::RichText::new(format!("{} windows in {}", p.windows, fmt_dur(p.elapsed)))
                     .num().size(sz(theme::text::TICK)).color(theme::success()));
        if score_secs > 0.0 {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let speed = format!("{:.0} win/s", p.windows as f32 / score_secs);
                let txt = match p.execution_provider.as_deref() {
                    Some(ep) if !ep.is_empty() => format!("{ep} · {speed}"),
                    _ => speed,
                };
                ui.label(egui::RichText::new(txt)
                             .num().size(sz(theme::text::MICRO)).color(theme::text_faint()));
            });
        }
    });
    if let Some(note) = &p.ep_fallback_note {
        ui.label(egui::RichText::new(format!("{}  {note}", icon::WARNING))
                     .size(sz(theme::text::MICRO)).color(theme::warn()));
    }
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

/// Compact dataset-profile selector + inline edit/save/clear controls above the contract.
fn profile_bar(ui: &mut egui::Ui, view: &mut InferView, ctx: &InferContext) {
    let selected_label = match (&view.active_profile, &view.profile_source) {
        (Some(p), Some(ProfileSource::Folder(_))) => format!("{} (folder)", p.name),
        (Some(p), _) => p.name.clone(),
        (None, _)    => "None (recording as-is)".to_string(),
    };
    let folder_path = ctx.doc_path.as_deref().and_then(crate::paths::folder_profile_for);
    let user_list   = user_profiles_cached();
    let presets     = crate::profile::presets::builtin();

    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = theme::space::XS;
        ui.label(egui::RichText::new("Profile")
            .size(sz(theme::text::TICK)).color(theme::text_faint()));

        egui::ComboBox::from_id_salt(ui.id().with("profile_pick"))
            .selected_text(egui::RichText::new(&selected_label).size(sz(theme::text::TICK)))
            .width(190.0)
            .show_ui(ui, |ui| {
                if ui.selectable_label(view.active_profile.is_none(), "None (recording as-is)").clicked() {
                    view.active_profile = None;
                    view.profile_source = None;
                    view.profile_dirty  = false;
                    view.save_profile_open = false;
                    view.confirm_folder_profile_overwrite = false;
                    view.profile_notice = None;
                    view.contract_sig   = None;
                }
                if let Some(fp) = &folder_path {
                    let is_sel = matches!(&view.profile_source, Some(ProfileSource::Folder(p)) if p == fp);
                    if ui.selectable_label(is_sel, "Folder: phasic-profile.json").clicked() {
                        match crate::profile::DatasetProfile::load_file(fp) {
                            Ok(p) => {
                                view.active_profile = Some(p);
                                view.profile_source = Some(ProfileSource::Folder(fp.clone()));
                                view.profile_dirty  = false;
                                view.save_profile_open = false;
                                view.profile_notice = None;
                                view.contract_sig   = None;
                            }
                            Err(e) => view.profile_notice = Some((false, format!("{e}"))),
                        }
                    }
                }
                if !user_list.is_empty() {
                    ui.separator();
                    ui.label(egui::RichText::new("SAVED PROFILES")
                        .size(theme::text::MICRO).color(theme::text_faint()));
                    for (path, label) in &user_list {
                        let is_sel = matches!(&view.profile_source, Some(ProfileSource::User(p)) if p == path);
                        if ui.selectable_label(is_sel, label).clicked() {
                            match crate::profile::DatasetProfile::load_file(path) {
                                Ok(p) => {
                                    view.active_profile = Some(p);
                                    view.profile_source = Some(ProfileSource::User(path.clone()));
                                    view.profile_dirty  = false;
                                    view.save_profile_open = false;
                                    view.profile_notice = None;
                                    view.contract_sig   = None;
                                }
                                Err(e) => view.profile_notice = Some((false, format!("{e}"))),
                            }
                        }
                    }
                }
                ui.separator();
                ui.label(egui::RichText::new("PRESETS")
                    .size(theme::text::MICRO).color(theme::text_faint()));
                for (id, preset) in &presets {
                    let is_sel = matches!(&view.profile_source, Some(ProfileSource::Preset(pid)) if pid == id);
                    let resp = ui.selectable_label(is_sel, &preset.name);
                    if !preset.description.is_empty() {
                        resp.clone().on_hover_text(&preset.description);
                    }
                    if resp.clicked() {
                        view.active_profile = Some(preset.clone());
                        view.profile_source = Some(ProfileSource::Preset(id));
                        view.profile_dirty  = false;
                        view.save_profile_open = false;
                        view.profile_notice = None;
                        view.contract_sig   = None;
                    }
                }
                ui.separator();
                if ui.button(format!("{}  Load profile JSON…", icon::FOLDER_OPEN)).clicked() {
                    if let Some(path) = rfd::FileDialog::new()
                        .set_title("Load dataset profile")
                        .add_filter("Profile JSON", &["json"])
                        .pick_file()
                    {
                        match crate::profile::DatasetProfile::load_file(&path) {
                            Ok(p) => {
                                view.active_profile = Some(p);
                                view.profile_source = Some(ProfileSource::User(path));
                                view.profile_dirty  = false;
                                view.save_profile_open = false;
                                view.profile_notice = None;
                                view.contract_sig   = None;
                            }
                            Err(e) => view.profile_notice = Some((false, format!("{e}"))),
                        }
                    }
                }
            });

        if view.profile_dirty {
            theme::chip_badge(ui, "modified", theme::warn());
        }

        let rule_n = view.active_profile.as_ref().map_or(0, |p| p.channels.rule_count());
        let edit_lbl = if rule_n > 0 {
            format!("{}  Edit ({rule_n})", icon::WRENCH)
        } else {
            format!("{}  Edit channels", icon::WRENCH)
        };
        if !ctx.base_channels.is_empty()
            && ui.add(egui::Button::new(egui::RichText::new(edit_lbl).size(sz(theme::text::TICK)))
                .selected(view.fixit_open)
                .min_size(egui::vec2(0.0, theme::CONTROL_H)))
                .clicked()
        {
            view.fixit_open = !view.fixit_open;
        }

        let can_save = view.active_profile.is_some()
            && (view.profile_dirty || matches!(view.profile_source, Some(ProfileSource::Custom)));
        if can_save
            && ui.add(egui::Button::new(egui::RichText::new("Save…").size(sz(theme::text::TICK)))
                .min_size(egui::vec2(0.0, theme::CONTROL_H)))
                .clicked()
        {
            view.save_profile_open = !view.save_profile_open;
            view.confirm_folder_profile_overwrite = false;
            if view.save_profile_open {
                view.save_profile_name = view.active_profile.as_ref()
                    .map(|p| p.name.clone())
                    .filter(|n| !n.trim().is_empty())
                    .unwrap_or_else(|| format!("{} profile", ctx.file_stem));
            }
        }

        if view.active_profile.is_some()
            && ui.add(egui::Button::new(egui::RichText::new("Clear").size(sz(theme::text::TICK)))
                .min_size(egui::vec2(0.0, theme::CONTROL_H)))
                .on_hover_text("Remove the active dataset profile for this pane")
                .clicked()
        {
            view.active_profile = None;
            view.profile_source = None;
            view.profile_dirty  = false;
            view.save_profile_open = false;
            view.confirm_folder_profile_overwrite = false;
            view.profile_notice = None;
            view.contract_sig   = None;
        }
    });
}

/// Inline save strip for writing the active profile to `<user_dir>/profiles/` or beside a dataset.
fn profile_save_bar(ui: &mut egui::Ui, view: &mut InferView, ctx: &InferContext) {
    theme::card(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label(egui::RichText::new("Name").size(sz(theme::text::TICK)).color(theme::text_faint()));
            ui.add(egui::TextEdit::singleline(&mut view.save_profile_name)
                .desired_width(170.0)
                .hint_text("e.g. Lab OpenBCI 16ch"));

            let name_ok = !view.save_profile_name.trim().is_empty();
            if ui.add_enabled(name_ok, egui::Button::new("Save to profiles")
                    .min_size(egui::vec2(0.0, theme::CONTROL_H)))
                .on_hover_text("Save into Phasic's user profiles folder for reuse across datasets")
                .clicked()
            {
                if let Some(mut prof) = view.active_profile.clone() {
                    prof.name = view.save_profile_name.trim().to_string();
                    match crate::paths::user_profiles_dir() {
                        Some(dir) => {
                            let path = dir.join(format!("{}.json", crate::profile::DatasetProfile::slug(&prof.name)));
                            match prof.save_file(&path) {
                                Ok(()) => {
                                    invalidate_user_profiles();
                                    view.active_profile = Some(prof);
                                    view.profile_source = Some(ProfileSource::User(path.clone()));
                                    view.profile_dirty  = false;
                                    view.save_profile_open = false;
                                    view.profile_notice = Some((true, format!("Saved {}", path.display())));
                                    view.contract_sig   = None;
                                }
                                Err(e) => view.profile_notice = Some((false, format!("Save failed: {e}"))),
                            }
                        }
                        None => view.profile_notice = Some((false, "Could not resolve user profiles directory.".into())),
                    }
                }
            }

            if let Some(dir) = ctx.doc_path.as_deref().and_then(crate::paths::dataset_profile_dir) {
                let target = dir.join(crate::profile::FOLDER_PROFILE_NAME);
                if view.confirm_folder_profile_overwrite {
                    ui.label(egui::RichText::new("Overwrite phasic-profile.json?")
                        .size(sz(theme::text::TICK)).color(theme::warn()));
                    if ui.add(egui::Button::new(egui::RichText::new("Overwrite").color(theme::warn()))
                            .min_size(egui::vec2(0.0, theme::CONTROL_H)))
                        .clicked()
                    {
                        save_folder_profile(view, &target);
                    }
                    if ui.add(egui::Button::new("Cancel").min_size(egui::vec2(0.0, theme::CONTROL_H)))
                        .clicked()
                    {
                        view.confirm_folder_profile_overwrite = false;
                    }
                } else if ui.add_enabled(name_ok, egui::Button::new("Save beside dataset")
                        .min_size(egui::vec2(0.0, theme::CONTROL_H)))
                    .on_hover_text(format!("Write {} so recordings in this folder auto-load it", target.display()))
                    .clicked()
                {
                    if target.exists() {
                        view.confirm_folder_profile_overwrite = true;
                    } else {
                        save_folder_profile(view, &target);
                    }
                }
            }

            if ui.add(egui::Button::new("Cancel").min_size(egui::vec2(0.0, theme::CONTROL_H))).clicked() {
                view.save_profile_open = false;
                view.confirm_folder_profile_overwrite = false;
            }
        });
    });
}

fn save_folder_profile(view: &mut InferView, target: &std::path::Path) {
    if let Some(mut prof) = view.active_profile.clone() {
        prof.name = view.save_profile_name.trim().to_string();
        match prof.save_file(target) {
            Ok(()) => {
                view.active_profile = Some(prof);
                view.profile_source = Some(ProfileSource::Folder(target.to_path_buf()));
                view.profile_dirty  = false;
                view.save_profile_open = false;
                view.confirm_folder_profile_overwrite = false;
                view.profile_notice = Some((true, format!("Saved {}", target.display())));
                view.contract_sig   = None;
            }
            Err(e) => view.profile_notice = Some((false, format!("Save failed: {e}"))),
        }
    }
}

/// Ensure `view.active_profile` is populated before mutating it inline.
fn ensure_profile_mut<'a>(view: &'a mut InferView, ctx: &InferContext) -> &'a mut crate::profile::DatasetProfile {
    if view.active_profile.is_none() {
        view.active_profile = Some(crate::profile::DatasetProfile::empty(
            format!("{} profile", ctx.file_stem),
        ));
        view.profile_source = Some(ProfileSource::Custom);
    }
    view.active_profile.as_mut().unwrap()
}

/// Positional channel names requested by `manifest`, missing ones first (skipping large
/// `AnyOf` alias tables so dropdowns stay focused and fast).
fn target_name_suggestions(manifest: &ModelManifest, missing_named: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut push_unique = |s: &str| {
        if !s.trim().is_empty() && !out.iter().any(|x| x.eq_ignore_ascii_case(s)) {
            out.push(s.to_string());
        }
    };
    for m in missing_named { push_unique(m); }
    for g in &manifest.groups {
        if !g.names_are_a_set() {
            for n in g.names() { push_unique(n); }
        }
    }
    out
}

const FIXIT_KINDS: &[crate::signal::ChannelKind] = &[
    crate::signal::ChannelKind::Eeg,
    crate::signal::ChannelKind::Eog,
    crate::signal::ChannelKind::Ecg,
    crate::signal::ChannelKind::Emg,
    crate::signal::ChannelKind::Resp,
    crate::signal::ChannelKind::Spo2,
    crate::signal::ChannelKind::Snore,
    crate::signal::ChannelKind::Temp,
    crate::signal::ChannelKind::Position,
    crate::signal::ChannelKind::Ppg,
    crate::signal::ChannelKind::Eda,
    crate::signal::ChannelKind::Accel,
    crate::signal::ChannelKind::Gyro,
    crate::signal::ChannelKind::Mag,
    crate::signal::ChannelKind::Audio,
    crate::signal::ChannelKind::Misc,
];

fn kind_short_label(k: crate::signal::ChannelKind) -> &'static str {
    use crate::signal::ChannelKind::*;
    match k {
        Eeg => "EEG", Eog => "EOG", Ecg => "ECG", Emg => "EMG",
        Resp => "Resp", Spo2 => "SpO2", Snore => "Snore", Temp => "Temp",
        Position => "Pos", Ppg => "PPG", Eda => "EDA",
        Accel => "Accel", Gyro => "Gyro", Mag => "Mag",
        Quat => "Quat", Euler => "Euler", Audio => "Audio", Misc => "Misc",
    }
}

const SCALE_PRESETS: &[(f64, &str)] = &[
    (1.0,     "1×"),
    (1000.0,  "×1000 (mV→µV)"),
    (1e6,     "×1e6 (V→µV)"),
    (0.001,   "×0.001 (µV→mV)"),
    (-1.0,    "×-1 (flip)"),
];

fn fmt_scale(fac: f64) -> String {
    for &(v, lbl) in SCALE_PRESETS {
        if (fac - v).abs() <= 1e-9 * v.abs().max(1.0) {
            return lbl.to_string();
        }
    }
    format!("×{fac}")
}

/// Inline channel Fix-It drawer inside CONTRACT: lets the user remap, retype, scale, or
/// drop channels ephemerally for inference (without altering Plot/Topomap/ICA edits).
fn profile_fixit_drawer(
    ui:            &mut egui::Ui,
    view:          &mut InferView,
    manifest:      &ModelManifest,
    ctx:           &InferContext,
    missing_named: &[String],
) {
    use crate::profile::{
        is_dropped, rename_of, scale_factor_for, set_dropped_exact, set_rename,
        set_retype_exact, set_scale_exact, CapTemplate, ReferenceKind,
    };

    let suggestions = target_name_suggestions(manifest, missing_named);
    let mut changed = false;

    theme::drawer_body(ui, |ui| {
        // Metadata bar: Reference / Cap / Mains Hz.
        let cur_ref   = view.active_profile.as_ref().map_or(ReferenceKind::Unknown, |p| p.reference);
        let cur_cap   = view.active_profile.as_ref().map_or(CapTemplate::Auto, |p| p.cap_template);
        let cur_mains = view.active_profile.as_ref().and_then(|p| p.mains_hz);

        ui.horizontal_wrapped(|ui| {
            ui.label(egui::RichText::new("Ref").size(sz(theme::text::TICK)).color(theme::text_faint()));
            egui::ComboBox::from_id_salt(ui.id().with("prof_ref"))
                .selected_text(egui::RichText::new(cur_ref.label()).size(sz(theme::text::TICK)))
                .width(86.0)
                .show_ui(ui, |ui| {
                    for &r in ReferenceKind::ALL {
                        if ui.selectable_label(cur_ref == r, r.label()).clicked() && cur_ref != r {
                            ensure_profile_mut(view, ctx).reference = r;
                            changed = true;
                        }
                    }
                });

            ui.label(egui::RichText::new("Cap").size(sz(theme::text::TICK)).color(theme::text_faint()));
            egui::ComboBox::from_id_salt(ui.id().with("prof_cap"))
                .selected_text(egui::RichText::new(cur_cap.label()).size(sz(theme::text::TICK)))
                .width(86.0)
                .show_ui(ui, |ui| {
                    for &c in CapTemplate::ALL {
                        if ui.selectable_label(cur_cap == c, c.label()).clicked() && cur_cap != c {
                            ensure_profile_mut(view, ctx).cap_template = c;
                            changed = true;
                        }
                    }
                });

            ui.label(egui::RichText::new("Mains").size(sz(theme::text::TICK)).color(theme::text_faint()));
            for (val, lbl) in [(None, "—"), (Some(50.0_f32), "50 Hz"), (Some(60.0_f32), "60 Hz")] {
                let sel = match (cur_mains, val) {
                    (None, None) => true,
                    (Some(a), Some(b)) => (a - b).abs() < 0.5,
                    _ => false,
                };
                if ui.selectable_label(sel, egui::RichText::new(lbl).size(sz(theme::text::TICK))).clicked() && !sel {
                    ensure_profile_mut(view, ctx).mains_hz = val;
                    changed = true;
                }
            }
        });

        if !missing_named.is_empty() {
            ui.add_space(theme::space::XS);
            let shown = if missing_named.len() > 8 {
                format!("Missing: {}, … (+{} more)", missing_named[..8].join(", "), missing_named.len() - 8)
            } else {
                format!("Missing: {}", missing_named.join(", "))
            };
            ui.label(egui::RichText::new(shown).size(sz(theme::text::TICK)).color(theme::warn()));
        }

        ui.add_space(theme::space::XS);
        egui::ScrollArea::vertical()
            .id_salt(ui.id().with("fixit_scroll"))
            .max_height(240.0)
            .show(ui, |ui| {
                egui::Grid::new(ui.id().with("fixit_grid"))
                    .num_columns(5)
                    .spacing([theme::space::SM, theme::space::XS])
                    .striped(true)
                    .show(ui, |ui| {
                        for h in ["Source", "Map to", "Kind", "Scale", "Drop"] {
                            ui.label(egui::RichText::new(h)
                                .size(theme::text::MICRO).strong().color(theme::text_faint()));
                        }
                        ui.end_row();

                        for (idx, base) in ctx.base_channels.iter().enumerate() {
                            let orig = &base.name;
                            let cs_snap = view.active_profile.as_ref().map(|p| &p.channels);
                            let cur_rename = cs_snap.and_then(|c| rename_of(c, orig)).map(str::to_string);
                            let eff_name = cur_rename.as_deref().unwrap_or(orig.as_str()).to_string();
                            let cur_kind = cs_snap.map(|c| {
                                let mut k = base.kind;
                                for r in &c.retype {
                                    if crate::recipe::glob_match(&r.pattern, orig) { k = r.kind; }
                                }
                                k
                            }).unwrap_or(base.kind);
                            let cur_scale = cs_snap.map_or(1.0, |c| scale_factor_for(orig, c));
                            let cur_drop  = cs_snap.is_some_and(|c| is_dropped(c, &eff_name));

                            // Col 1: source name + unit hover
                            let mut src_lbl = ui.label(
                                egui::RichText::new(orig).size(sz(theme::text::TICK))
                                    .color(if cur_drop { theme::text_faint() } else { theme::text_primary() }));
                            if !base.unit.is_empty() {
                                src_lbl = src_lbl.on_hover_text(format!(
                                    "Unit: {} ({})",
                                    base.unit,
                                    if base.unit_declared { "declared" } else { "inferred" },
                                ));
                            }
                            let _ = src_lbl;

                            // Col 2: Map to (editable text + quick suggestion picker)
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 2.0;
                                let mut edit_txt = cur_rename.clone().unwrap_or_default();
                                let te = ui.add(egui::TextEdit::singleline(&mut edit_txt)
                                    .desired_width(88.0)
                                    .hint_text(orig));
                                if te.changed() {
                                    let p = ensure_profile_mut(view, ctx);
                                    set_rename(&mut p.channels, orig, Some(&edit_txt));
                                    changed = true;
                                }
                                if !suggestions.is_empty() {
                                    egui::ComboBox::from_id_salt(ui.id().with(("map_sug", idx)))
                                        .selected_text("▾")
                                        .width(24.0)
                                        .show_ui(ui, |ui| {
                                            if ui.selectable_label(cur_rename.is_none(), "(keep)").clicked() {
                                                let p = ensure_profile_mut(view, ctx);
                                                set_rename(&mut p.channels, orig, None);
                                                changed = true;
                                            }
                                            for s in &suggestions {
                                                let sel = cur_rename.as_deref()
                                                    .is_some_and(|r| r.eq_ignore_ascii_case(s));
                                                if ui.selectable_label(sel, s).clicked() {
                                                    let p = ensure_profile_mut(view, ctx);
                                                    set_rename(&mut p.channels, orig, Some(s));
                                                    changed = true;
                                                }
                                            }
                                        });
                                }
                            });

                            // Col 3: Kind
                            egui::ComboBox::from_id_salt(ui.id().with(("kind_cb", idx)))
                                .selected_text(egui::RichText::new(kind_short_label(cur_kind))
                                    .size(sz(theme::text::TICK)))
                                .width(64.0)
                                .show_ui(ui, |ui| {
                                    for &k in FIXIT_KINDS {
                                        if ui.selectable_label(cur_kind == k, kind_short_label(k)).clicked()
                                            && cur_kind != k
                                        {
                                            let p = ensure_profile_mut(view, ctx);
                                            let target = (k != base.kind).then_some(k);
                                            set_retype_exact(&mut p.channels, orig, target);
                                            changed = true;
                                        }
                                    }
                                });

                            // Col 4: Scale
                            egui::ComboBox::from_id_salt(ui.id().with(("scale_cb", idx)))
                                .selected_text(egui::RichText::new(fmt_scale(cur_scale))
                                    .size(sz(theme::text::TICK)))
                                .width(84.0)
                                .show_ui(ui, |ui| {
                                    for &(fac, lbl) in SCALE_PRESETS {
                                        let sel = (cur_scale - fac).abs() <= 1e-9 * fac.abs().max(1.0);
                                        if ui.selectable_label(sel, lbl).clicked() && !sel {
                                            let p = ensure_profile_mut(view, ctx);
                                            set_scale_exact(&mut p.channels, orig, Some(fac));
                                            changed = true;
                                        }
                                    }
                                });

                            // Col 5: Drop toggle
                            let drop_lbl = if cur_drop { "Dropped" } else { "Keep" };
                            if ui.add(egui::Button::new(egui::RichText::new(drop_lbl)
                                    .size(theme::text::MICRO)
                                    .color(if cur_drop { theme::warn() } else { theme::text_muted() }))
                                .selected(cur_drop))
                                .clicked()
                            {
                                let p = ensure_profile_mut(view, ctx);
                                set_dropped_exact(&mut p.channels, &eff_name, !cur_drop);
                                changed = true;
                            }

                            ui.end_row();
                        }
                    });
            });
    });

    if changed {
        view.profile_dirty = true;
        view.contract_sig  = None;
        view.profile_notice = None;
    }
}

/// Whether an adaptation alters channel availability or synthesizes missing electrodes
/// (deserving an amber LED) vs routine non-destructive preprocessing (resampling, filtering,
/// unit scaling, normalization, re-referencing).
fn is_lossy_adaptation(a: &crate::infer::Adaptation) -> bool {
    matches!(
        a,
        crate::infer::Adaptation::Interpolated { .. }
            | crate::infer::Adaptation::Padded { .. }
            | crate::infer::Adaptation::Truncated { .. }
            | crate::infer::Adaptation::GroupOmitted { .. }
    )
}

/// Partition `plan.adaptations` into:
/// - `auto_steps`: transforms Phasic will automatically apply on run (recording unchanged),
/// - `already_done`: steps already satisfied in the recording and skipped,
/// - `advisories`: non-blocking provenance/QC notes.
fn split_adaptations(
    adaptations: &[crate::infer::Adaptation],
) -> (Vec<&crate::infer::Adaptation>, Vec<&crate::infer::Adaptation>, Vec<&str>) {
    let mut auto_steps = Vec::new();
    let mut already_done = Vec::new();
    let mut advisories = Vec::new();
    for a in adaptations {
        match a {
            crate::infer::Adaptation::ProvenanceWarning { detail } => advisories.push(detail.as_str()),
            crate::infer::Adaptation::NormalizeSkipped { .. }
            | crate::infer::Adaptation::FilterSkipped { .. } => already_done.push(a),
            _ => auto_steps.push(a),
        }
    }
    (auto_steps, already_done, advisories)
}

/// Short, plain-English imperative description of an automatic on-run preprocessing step.
fn format_auto_step_short(a: &crate::infer::Adaptation) -> String {
    use crate::infer::Adaptation;
    match a {
        Adaptation::Resampled { from_hz, to_hz } =>
            format!("Resample {} → {} Hz", fmt_hz(*from_hz), fmt_hz(*to_hz)),
        Adaptation::Filtered { summary } =>
            format!("Filter ({summary})"),
        Adaptation::UnitScaled { to, n_channels } =>
            format!("Scale {n_channels} ch → {to}"),
        Adaptation::Normalized { mode, clamp } => match clamp {
            Some(c) => format!("Normalize ({mode:?}, ±{c})"),
            None    => format!("Normalize ({mode:?})"),
        },
        Adaptation::WindowNormalized { mode } =>
            format!("Window-normalize ({mode:?})"),
        Adaptation::ReReferenced { to, n_channels } =>
            format!("Re-reference {n_channels} ch → {to:?}"),
        Adaptation::BipolarDerived { derived, total, .. } =>
            format!("Derive {derived}/{total} bipolar pairs"),
        Adaptation::Interpolated { channels, total, over_cap, .. } => {
            let tail = if *over_cap { " (over cap)" } else { "" };
            format!("Spline-interpolate {}/{total} ch{tail}", channels.len())
        }
        Adaptation::Padded { group, found, target } =>
            format!("Zero-pad {group} ({found}/{target} ch)"),
        Adaptation::Truncated { group, found, target, .. } =>
            format!("Use first {target} of {found} ch in {group}"),
        Adaptation::GroupOmitted { group } =>
            format!("Mask absent optional group {group}"),
        _ => a.to_string(),
    }
}

/// The CONTRACT header's LED and its one-line outcome.
///
/// Clearly separates "ready to run (with routine auto-prep)" from "lossy structural adaptation"
/// and "action required", so users never mistake automatic preprocessing for an unpatched error.
fn contract_verdict(state: Option<&ContractState>) -> (StageStatus, String) {
    match state {
        None => (StageStatus::Off, String::new()),
        Some(ContractState::Failed { .. }) => (StageStatus::Error, "action required".into()),
        Some(ContractState::Fits(plan)) => {
            let (auto_steps, _, advisories) = split_adaptations(&plan.adaptations);
            let has_lossy = auto_steps.iter().any(|a| is_lossy_adaptation(a));
            let led = if has_lossy { StageStatus::Busy } else { StageStatus::On };
            if auto_steps.is_empty() && advisories.is_empty() {
                (StageStatus::On, "exact match".into())
            } else if !auto_steps.is_empty() {
                (led, format!("ready · {} auto-prep", auto_steps.len()))
            } else {
                let n = advisories.len();
                (StageStatus::On, format!("ready · {n} note{}", if n == 1 { "" } else { "s" }))
            }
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

    theme::card(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new(format!("reads {}", fmt_secs(window)))
                         .size(sz(theme::text::SMALL)).strong());
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let what = if m.is_embedding() {
                    if m.output.dim > 0 {
                        format!("1 × {}-D vector", m.output.dim)
                    } else {
                        "1 embedding vector".to_string()
                    }
                } else if emits == 1 {
                    "1 class".to_string()
                } else {
                    format!("{emits} × {}", fmt_secs(grain))
                };
                ui.label(egui::RichText::new(format!("emits {what}"))
                             .size(sz(theme::text::SMALL)).color(theme::text_muted()));
            });
        });
        ui.add_space(theme::space::XS);

        let w = ui.available_width().max(24.0);
        let (rect, _) = ui.allocate_exact_size(egui::vec2(w, 18.0), egui::Sense::hover());
        let p = ui.painter();
        let bar = egui::Rect::from_min_size(rect.min, egui::vec2(w, 10.0));
        p.rect_filled(bar, theme::RADIUS_SM, theme::accent_weak());
        p.rect_stroke(bar, theme::RADIUS_SM, egui::Stroke::new(theme::BORDER_W, theme::accent()));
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
                 ctx: &InferContext, span: Span, qc_has_nyquist: bool) {
    let (auto_steps, already_done, advisories) = split_adaptations(&plan.adaptations);
    if !auto_steps.is_empty() || !already_done.is_empty() {
        theme::card(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("AUTO-PREP ON RUN")
                    .size(sz(theme::text::MICRO)).strong().color(theme::text_faint()));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(egui::RichText::new("recording unchanged")
                        .size(sz(theme::text::MICRO)).color(theme::text_faint()));
                });
            });
            ui.add_space(theme::space::XS);
            for a in &auto_steps {
                let dot_col = if is_lossy_adaptation(a) { theme::warn() } else { theme::accent() };
                ui.horizontal_top(|ui| {
                    let (d, _) = ui.allocate_exact_size(egui::vec2(sz(8.0), sz(13.0)), egui::Sense::hover());
                    ui.painter().circle_filled(d.center(), 3.0, dot_col);
                    ui.add(egui::Label::new(
                        egui::RichText::new(format_auto_step_short(a))
                            .size(sz(theme::text::TICK))
                            .color(if is_lossy_adaptation(a) { theme::warn() } else { theme::text_primary() })
                    ).wrap());
                });
            }
            for a in &already_done {
                ui.horizontal_top(|ui| {
                    ui.label(egui::RichText::new(icon::CHECK)
                        .size(sz(theme::text::TICK)).color(theme::success()));
                    ui.add(egui::Label::new(
                        egui::RichText::new(a.to_string())
                            .size(sz(theme::text::TICK)).color(theme::text_faint())
                    ).wrap());
                });
            }
        });
        ui.add_space(theme::space::SM);
    }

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
    if ctx.crop_count > 0 {
        ui.add_space(theme::space::XS);
        callout(ui, theme::text_muted(), icon::INFO, &format!(
            "{} crop region(s) defined — inference scores the full recording.",
            ctx.crop_count));
    }
    if ctx.hidden_channels > 0 {
        ui.add_space(theme::space::XS);
        callout(ui, theme::warn(), icon::INFO, &format!(
            "{} channel(s) are hidden and excluded from the model input.",
            ctx.hidden_channels));
    }
    if ctx.asr_failed {
        ui.add_space(theme::space::XS);
        callout(ui, theme::warn(), icon::WARNING,
                "ASR cleaning is enabled but did not complete — uncleaned signal will be scored.");
    }
    for detail in advisories {
        if qc_has_nyquist && detail.contains("Nyquist") {
            continue;
        }
        ui.add_space(theme::space::XS);
        if detail.contains("Nyquist") {
            callout(ui, theme::text_muted(), icon::INFO, &format!("Note (no action needed): {detail}"));
        } else {
            callout(ui, theme::warn(), icon::WARNING, &format!("Advisory: {detail}"));
        }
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
        Some((mode, note)) => kv_row(ui, "Scaling", &format!("{mode:?} / channel"), Some(note),
                                     theme::warn()),
        None => kv_row(ui, "Scaling", "none", Some("baked into graph"), theme::text_faint()),
    }

    if let Some(dur) = ctx.duration_s {
        let windows = ctx.windows.unwrap_or(0);
        kv_row(ui, "Length", &fmt_hms(dur),
               Some(&format!("{windows} window{}", if windows == 1 { "" } else { "s" })),
               theme::text_faint());
    }
    for a in &plan.adaptations {
        match a {
            crate::infer::Adaptation::BipolarDerived { derived, total, .. } => {
                kv_row(ui, "Montage", &format!("bipolar ({derived}/{total})"),
                       Some("auto-derived"), theme::warn());
            }
            crate::infer::Adaptation::ReReferenced { n_channels, .. } => {
                kv_row(ui, "Montage", &format!("CAR ({n_channels} ch)"),
                       Some("auto-derived"), theme::warn());
            }
            crate::infer::Adaptation::Interpolated { channels, total, over_cap, .. } => {
                let preview = if channels.len() <= 3 {
                    channels.join(", ")
                } else {
                    format!("{}, +{}", channels[..2].join(", "), channels.len() - 2)
                };
                kv_row(
                    ui,
                    "Spline",
                    &format!("{}/{total} ({preview})", channels.len()),
                    Some(if *over_cap { "over cap" } else { "synthesized" }),
                    if *over_cap { theme::error() } else { theme::warn() },
                );
            }
            crate::infer::Adaptation::UnitScaled { to, n_channels } => {
                kv_row(ui, "Units", &format!("{n_channels} ch → {to}"),
                       Some("auto-scaled"), theme::warn());
            }
            crate::infer::Adaptation::Filtered { summary } => {
                kv_row(ui, "Prep", summary, Some("ephemeral"), theme::warn());
            }
            crate::infer::Adaptation::FilterSkipped { what } => {
                kv_row(ui, "Prep", what, Some("already applied"), theme::text_faint());
            }
            crate::infer::Adaptation::WindowNormalized { mode } => {
                kv_row(ui, "Window", &format!("{mode:?}"), Some("per-window"), theme::warn());
            }
            _ => {}
        }
    }
    let omitted: Vec<&str> = plan.adaptations.iter().filter_map(|a| match a {
        crate::infer::Adaptation::GroupOmitted { group } => Some(group.as_str()),
        _ => None,
    }).collect();
    if !omitted.is_empty() {
        kv_row(ui, "Optional", &omitted.join(", "), Some("absent · masked"), theme::warn());
    }
    if ctx.baked_applied.is_some() {
        kv_row(ui, "Source", "baked tab", Some("prior steps carried over"), theme::text_faint());
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TagKind { Normal, Derived, Interpolated, Pad }

fn contract_channels(ui: &mut egui::Ui, plan: &crate::infer::tensorize::TensorPlan,
                     ctx: &InferContext, span: Span) {
    use crate::infer::RowSource;

    let rows  = plan.row_sources();
    let total = ctx.channel_names.len();
    let mut claimed = vec![false; total];
    let mut any_derived = false;
    let mut real_rows = 0usize;
    for r in rows {
        match r {
            RowSource::Pad => {}
            RowSource::Direct(i) => {
                real_rows += 1;
                if *i < total { claimed[*i] = true; }
            }
            RowSource::Derived { terms, .. } => {
                real_rows += 1;
                any_derived = true;
                for &(i, _) in terms {
                    if i < total { claimed[i] = true; }
                }
            }
        }
    }
    let src_used = claimed.iter().filter(|c| **c).count();
    let header_right = if any_derived {
        (format!("{real_rows} rows · {src_used}/{total} ch"), theme::warn())
    } else {
        (format!("{src_used} of {total} matched"),
         if src_used == total { theme::success() } else { theme::warn() })
    };
    sub_head(ui, "CHANNELS", Some(header_right));
    ui.add_space(theme::space::XS);

    for (gi, (name, range)) in plan.groups().iter().enumerate() {
        let mut members: Vec<(String, TagKind)> = Vec::new();
        let mut pad = 0usize;
        for r in range.clone() {
            match rows.get(r) {
                Some(RowSource::Direct(i)) => {
                    let lbl = ctx.channel_names.get(*i).cloned().unwrap_or_else(|| format!("ch{i}"));
                    members.push((lbl, TagKind::Normal));
                }
                Some(RowSource::Derived { label, interpolated, .. }) => {
                    let kind = if *interpolated { TagKind::Interpolated } else { TagKind::Derived };
                    members.push((label.clone(), kind));
                }
                Some(RowSource::Pad) | None => pad += 1,
            }
        }
        let optional_omitted = range.is_empty();
        group_row(ui, theme::categorical(gi), name, members.len(), pad, optional_omitted, &members, span);
    }

    // Channels no group took.  Shown rather than omitted: "my EOG is missing from the
    // result" is answered here, and nowhere else.
    let spare: Vec<(String, TagKind)> = claimed.iter().enumerate().filter(|(_, c)| !**c)
        .map(|(i, _)| (ctx.channel_names[i].clone(), TagKind::Normal)).collect();
    if !spare.is_empty() {
        group_row(ui, theme::led_off(), "not used", spare.len(), 0, false, &spare, span);
    }
}

/// One group of the channel map: swatch, name, count, then its channels.
#[allow(clippy::too_many_arguments)]
fn group_row(ui: &mut egui::Ui, color: egui::Color32, name: &str,
             n: usize, pad: usize, optional_omitted: bool,
             members: &[(String, TagKind)], span: Span) {
    let head = |ui: &mut egui::Ui| {
        let (sw, _) = ui.allocate_exact_size(egui::vec2(SWATCH, SWATCH), egui::Sense::hover());
        ui.painter().rect_filled(sw, 2.0, color);
        ui.label(egui::RichText::new(name).size(sz(theme::text::TICK)).strong());
        let count = if optional_omitted {
            "0 · optional (masked)".to_string()
        } else if pad > 0 {
            format!("{n} + {pad} pad")
        } else {
            n.to_string()
        };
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
            for (c, kind) in members { chan_tag(ui, c, *kind); }
            for _ in 0..pad          { chan_tag(ui, "zero-pad", TagKind::Pad); }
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

/// One channel name in the map.  Padded, derived, and interpolated rows each carry a
/// distinct visual cue so nothing is substituted silently.
fn chan_tag(ui: &mut egui::Ui, text: &str, kind: TagKind) {
    let (col, fill, stroke) = match kind {
        TagKind::Normal       => (theme::text_muted(), Some(theme::control()), theme::border()),
        TagKind::Derived      => (theme::text_primary(), Some(theme::control()), theme::accent()),
        TagKind::Interpolated => (theme::warn(), Some(theme::control()), theme::warn()),
        TagKind::Pad          => (theme::text_faint(), None, theme::border_strong()),
    };
    let font   = egui::FontId::new(sz(theme::text::MICRO), egui::FontFamily::Monospace);
    let galley = ui.fonts(|f| f.layout_no_wrap(text.to_owned(), font, col));
    let padxy  = egui::vec2(4.0, 1.0);
    let (rect, _) = ui.allocate_exact_size(galley.size() + padxy * 2.0, egui::Sense::hover());
    let p = ui.painter();
    if let Some(f) = fill { p.rect_filled(rect, 2.0, f); }
    p.rect_stroke(rect, 2.0, egui::Stroke::new(theme::BORDER_W, stroke));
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
        ui.add_sized([sz(56.0), 0.0], egui::Label::new(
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
    let max_w = ui.available_width();
    theme::card(ui, |ui| {
        ui.set_max_width((max_w - theme::space::PAD_X * 2.0).max(40.0));
        ui.horizontal_top(|ui| {
            ui.label(egui::RichText::new(glyph).size(sz(theme::text::SMALL)).color(color));
            ui.add(egui::Label::new(
                egui::RichText::new(text).size(sz(theme::text::TICK)).color(color)
            ).wrap());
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
type DiscoveredEntry = (std::path::PathBuf, ModelSource, Vec<std::path::PathBuf>);

struct ModelListCache {
    refreshed_at: std::time::Instant,
    installed_n:  usize,
    entries:      Vec<DiscoveredEntry>,
}

static MODEL_LIST_CACHE: std::sync::Mutex<Option<ModelListCache>> = std::sync::Mutex::new(None);

/// Force the next `model_empty` render to re-scan disk for installed / zoo manifests.
pub(crate) fn invalidate_model_list() {
    if let Ok(mut c) = MODEL_LIST_CACHE.lock() { *c = None; }
}

fn cached_model_list() -> (usize, Vec<DiscoveredEntry>) {
    const TTL: std::time::Duration = std::time::Duration::from_secs(2);
    if let Ok(guard) = MODEL_LIST_CACHE.lock() {
        if let Some(c) = guard.as_ref() {
            if c.refreshed_at.elapsed() < TTL {
                return (c.installed_n, c.entries.clone());
            }
        }
    }
    let installed = crate::paths::installed_manifests();
    let installed_n = installed.len();
    let entries = model_entries(&recents(), &installed, &crate::paths::zoo_manifests(),
                                &crate::paths::models_dir(),
                                crate::paths::user_models_dir().as_deref());
    let entries = collapse_copies(&entries, |p| manifest_brief(p).map(|b| b.name));
    if let Ok(mut guard) = MODEL_LIST_CACHE.lock() {
        *guard = Some(ModelListCache {
            refreshed_at: std::time::Instant::now(),
            installed_n,
            entries: entries.clone(),
        });
    }
    (installed_n, entries)
}

/// Canonical `(spec_id, display_name)` pairs for all installed and project models, backed by
/// the 2-second TTL `MODEL_LIST_CACHE` so UI dropdowns never scan disk per frame.
pub(crate) fn available_model_choices() -> Vec<(String, String)> {
    let (_, entries) = cached_model_list();
    let user_dir = crate::paths::user_models_dir();
    let proj_dir = crate::paths::models_dir();
    let mut out: Vec<(String, String)> = Vec::new();
    for (path, _, _) in entries {
        let spec_id = if path.file_name().and_then(|s| s.to_str()) == Some("manifest.json") {
            let parent = path.parent();
            let in_known_root = parent
                .and_then(|p| p.parent())
                .is_some_and(|root| {
                    root == proj_dir.as_path() || user_dir.as_deref() == Some(root)
                });
            if in_known_root {
                parent
                    .and_then(|p| p.file_name())
                    .and_then(|s| s.to_str())
                    .map(str::to_string)
                    .unwrap_or_else(|| path.display().to_string())
            } else {
                path.display().to_string()
            }
        } else {
            path.display().to_string()
        };
        if out.iter().any(|(id, _)| id.eq_ignore_ascii_case(&spec_id)) {
            continue;
        }
        let display_name = manifest_brief(&path)
            .map(|b| b.name)
            .unwrap_or_else(|| spec_id.clone());
        out.push((spec_id, display_name));
    }
    out
}

/// Resolve a model spec (ID, display name, or manifest path) to its human display name if installed.
pub(crate) fn model_display_name_for_spec(spec: &str) -> Option<String> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return None;
    }
    for (id, name) in available_model_choices() {
        if id.eq_ignore_ascii_case(trimmed) || name.eq_ignore_ascii_case(trimmed) {
            return Some(name);
        }
    }
    let direct = std::path::Path::new(trimmed);
    if direct.is_file() {
        return manifest_brief(direct).map(|b| b.name);
    }
    let sub = direct.join("manifest.json");
    if sub.is_file() {
        return manifest_brief(&sub).map(|b| b.name);
    }
    None
}

/// One list, not one per provenance.  Separate RECENT / IN THIS PROJECT / INSTALLED sections
/// made a model jump between headings once it was used, and showed two identical "sleepfm"
/// rows with nothing to tell them apart.  Where a model came from is a tag on its row;
/// recency survives as the order, because a model is picked from a small stable set — you
/// run the same two or three against everything.
fn model_empty(ui: &mut egui::Ui, view: &mut InferView) {
    ui.label(egui::RichText::new("No model loaded").size(sz(theme::text::SUBHEAD))
                 .color(theme::text_faint()));

    let (installed_n, entries) = cached_model_list();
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
    let get = if installed_n == 0 { format!("{}  Get models…", icon::DOWNLOAD_SIMPLE) }
              else { format!("{}  Get models…  ({} installed)", icon::DOWNLOAD_SIMPLE, installed_n) };
    if ui.add_sized([ui.available_width(), theme::CONTROL_H], egui::Button::new(get))
         .on_hover_text("Download a model from its authors and convert it on this computer")
         .clicked()
    {
        view.open_library_request = true;
        ui.ctx().request_repaint();
    }

    if ui.add_sized([ui.available_width(), theme::CONTROL_H], egui::Button::new("Load from file…"))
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
    let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE"))
        .map(std::path::PathBuf::from);
    match home {
        Some(h) if p.starts_with(&h) => format!("~/{}", p.strip_prefix(&h).unwrap_or(p).display()),
        _ => p.display().to_string(),
    }
}

/// What a row needs from a manifest — read once per file version, not every frame.
#[derive(Clone)]
struct ManifestBrief { name: String, restrictive: bool, licence: Option<String> }

/// One cached read: the manifest path, `(mtime, file_len)`, and the parsed summary.
type BriefEntry = (std::path::PathBuf, (Option<std::time::SystemTime>, u64), Option<ManifestBrief>);

const BRIEFS_MAX: usize = 64;

/// Per-path cache of [`ManifestBrief`], keyed on `(mtime, len)` so a reinstall shows up.
static BRIEFS: std::sync::Mutex<Vec<BriefEntry>> = std::sync::Mutex::new(Vec::new());

/// The manifest's own name and licence; `None` if it cannot be read (the row then falls back
/// to the directory name, and loading it reports the actual error).
fn manifest_brief(path: &std::path::Path) -> Option<ManifestBrief> {
    let stamp = std::fs::metadata(path)
        .map(|m| (m.modified().ok(), m.len()))
        .unwrap_or((None, 0));
    let mut cache = BRIEFS.lock().ok()?;
    if let Some((_, t, b)) = cache.iter().find(|(p, _, _)| p == path) {
        if *t == stamp { return b.clone(); }
    }
    let brief = std::fs::read_to_string(path).ok()
        .and_then(|s| serde_json::from_str::<ModelManifest>(&s).ok())
        .map(|m| ManifestBrief { restrictive: m.licence_is_restrictive(), licence: m.license.clone(), name: m.name });
    cache.retain(|(p, _, _)| p != path);
    cache.push((path.to_path_buf(), stamp, brief.clone()));
    if cache.len() > BRIEFS_MAX {
        let excess = cache.len() - BRIEFS_MAX;
        cache.drain(0..excess);
    }
    brief
}

/// One pickable model: its name, where it lives, and a NON-COMMERCIAL mark when its licence
/// says so — the mark belongs at the point of choice, not only after loading.
fn model_row(ui: &mut egui::Ui, view: &mut InferView, path: &std::path::Path, source: ModelSource,
             others: &[std::path::PathBuf]) {
    let brief = manifest_brief(path);
    let name  = brief.as_ref().map(|b| b.name.clone()).unwrap_or_else(|| recent_label(path));
    let restrictive = brief.as_ref().is_some_and(|b| b.restrictive);

    let mut hover = format!("{}\n{}", source.origin(), pretty_path(path.parent().unwrap_or(path)));
    if let Some(l) = brief.as_ref().and_then(|b| b.licence.as_deref()) {
        hover = format!("{l}\n{hover}");
    }
    if !others.is_empty() {
        hover.push_str("\n\nAnother copy of this model is not used:");
        for o in others { hover.push_str(&format!("\n{}", pretty_path(o.parent().unwrap_or(o)))); }
    }

    let row_h = theme::CONTROL_H + 4.0;
    let w = ui.available_width();
    let (rect, _) = ui.allocate_exact_size(egui::vec2(w, row_h), egui::Sense::hover());
    let hovered = ui.rect_contains_pointer(rect);
    let fill = if hovered { theme::control_hover() } else { theme::control() };
    let border = if hovered { theme::accent() } else { theme::border() };
    ui.painter().rect(rect, theme::RADIUS, fill, egui::Stroke::new(theme::BORDER_W, border));

    let inner = rect.shrink2(egui::vec2(theme::space::PAD_X, 0.0));
    ui.allocate_new_ui(egui::UiBuilder::new().max_rect(inner), |ui| {
        ui.style_mut().interaction.selectable_labels = false;
        ui.allocate_ui_with_layout(
            inner.size(),
            egui::Layout::right_to_left(egui::Align::Center),
            |ui| {
                ui.spacing_mut().item_spacing.x = theme::space::GAP;
                if restrictive {
                    theme::chip_badge(ui, "NC", theme::warn());
                }
                if let Some(tag) = source.tag() {
                    theme::chip_badge(ui, tag, theme::text_muted());
                }
                ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                    ui.add(egui::Label::new(
                        egui::RichText::new(&name).size(sz(theme::text::BODY)).color(theme::text_primary())
                    ).truncate().selectable(false));
                });
            },
        );
    });

    // Hit-test AFTER painting children so clicks anywhere on the row — including text and badges — fire.
    let resp = ui.interact(rect, ui.id().with("model_row_hit").with(path), egui::Sense::click());
    if resp.on_hover_text(hover).clicked() {
        load_manifest(view, path.to_path_buf());
    }
}

/// The MODEL module with a model loaded — its identity, what it predicts, and where it
/// came from.
///
/// Everything here is about the *model*.  The manifest version, the stage count and the file
/// paths are diagnostics about our own format: they move to the name's tooltip, and reappear
/// unconditionally in the error state, which is the only place they are load-bearing.
fn model_card(ui: &mut egui::Ui, view: &mut InferView, loaded: &LoadedModel, _span: Span) {
    let m = &loaded.manifest;
    let busy = view.job.is_some();

    let file = |p: &std::path::Path| p.file_name().and_then(|s| s.to_str())
                                      .unwrap_or("?").to_string();
    let mut diag = format!("manifest v{} · {} stage(s)\n{}",
                           m.version, m.stages().len(), loaded.path.to_string_lossy());
    if let Some(g) = &loaded.graph { diag.push_str(&format!("\ngraph: {}", file(g))); }

    // Top row: compact trailing actions (`Switch ▾` + `Models`), full bold model name left.
    ui.allocate_ui_with_layout(
        egui::vec2(ui.available_width(), theme::CONTROL_H),
        egui::Layout::right_to_left(egui::Align::Center),
        |ui| {
            ui.spacing_mut().item_spacing.x = theme::space::SM;
            ui.spacing_mut().button_padding = egui::vec2(8.0, 4.0);
            ui.spacing_mut().interact_size.y = theme::CONTROL_H;
            ui.add_enabled_ui(!busy, |ui| {
                ui.menu_button(format!("Switch  {}", icon::CARET_DOWN), |ui| {
                    if ui.button("Choose installed model").clicked() {
                        view.model = None;
                        view.contract = None;
                        view.contract_sig = None;
                        view.error = None;
                        view.pending_python_trust = None;
                        view.confirm_sidecar_overwrite = false;
                        view.allow_interp = false;
                        view.override_interp_cap = false;
                        view.qc_sig = None;
                        view.qc_report = None;
                        view.qc_rx = None;
                        view.model_details_open = false;
                        ui.close_menu();
                    }
                    if ui.button("Open manifest (.json)…").clicked() {
                        pick_model(view);
                        ui.close_menu();
                    }
                });
            });
            if ui.add(egui::Button::new(format!("{}  Models", icon::STACK))
                      .min_size(egui::vec2(0.0, theme::CONTROL_H)))
                 .on_hover_text("Open the Model Library to browse, download, or import models")
                 .clicked()
            {
                view.open_library_request = true;
                ui.ctx().request_repaint();
            }
            ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                ui.add(egui::Label::new(
                    egui::RichText::new(&m.name).size(sz(theme::text::SUBHEAD)).strong()
                ).truncate())
                .on_hover_text(diag);
                if m.is_python() {
                    theme::chip_badge(ui, "Python", theme::warn())
                        .on_hover_text("Out-of-process local Python model backend");
                }
                if m.licence_is_restrictive() {
                    theme::chip_badge(ui, "NC", theme::warn())
                        .on_hover_text(m.license.as_deref().unwrap_or("Non-commercial licence"));
                }
            });
        },
    );

    // Compact summary + About disclosure toggle.
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(theme::space::MD, theme::space::XS);
        ui.label(egui::RichText::new(task_line(m)).size(sz(theme::text::SMALL))
                     .color(theme::text_muted()));
        let arrow = if view.model_details_open { icon::CARET_DOWN } else { icon::CARET_RIGHT };
        if ui.add(egui::Button::new(
            egui::RichText::new(format!("{arrow} About")).size(sz(theme::text::MICRO)).color(theme::text_faint()),
        ).frame(false)).clicked() {
            view.model_details_open = !view.model_details_open;
        }
    });

    // Class swatches — the colour key for the whole pane.
    if !m.output.labels.is_empty() {
        ui.add_space(theme::space::XS);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(theme::space::SM, theme::space::SM);
            for (i, label) in m.output.labels.iter().enumerate() {
                class_chip(ui, label, theme::categorical(i));
            }
        });
    }

    // Secondary provenance / licence details — 1 click away, never cluttering the top.
    if view.model_details_open {
        ui.add_space(theme::space::XS);
        theme::card(ui, |ui| {
            ui.spacing_mut().item_spacing.y = theme::space::XS;
            let dir = loaded.path.parent().unwrap_or(&loaded.path);
            let src = ModelSource::of(&loaded.path, &crate::paths::models_dir(),
                                      crate::paths::user_models_dir().as_deref());
            ui.add(egui::Label::new(
                egui::RichText::new(format!("{}  {} · {}", icon::FOLDER_SIMPLE, src.origin(), pretty_path(dir)))
                    .size(sz(theme::text::TICK)).color(theme::text_faint())
            ).truncate())
            .on_hover_text(dir.to_string_lossy());
            trust_rows(ui, m);
        });
    }
}

/// Compact 1-line runtime controls (Device + Threads for ONNX, Python env for local Python).
fn runtime_bar(ui: &mut egui::Ui, view: &mut InferView, m: &ModelManifest) {
    let busy = view.job.is_some();
    if m.is_python() {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(theme::space::SM, theme::space::XS);
            ui.label(egui::RichText::new("Python env:")
                .size(theme::text::MICRO).color(theme::text_faint()));
            let cur_lbl = view
                .python_env_override
                .as_ref()
                .map(|e| e.short_label())
                .unwrap_or_else(|| "Default".into());
            egui::ComboBox::from_id_salt(ui.id().with("infer_py_env"))
                .selected_text(egui::RichText::new(cur_lbl).size(theme::text::MICRO))
                .width(150.0)
                .show_ui(ui, |ui| {
                    if ui.selectable_label(view.python_env_override.is_none(), "Default (configured)").clicked() {
                        view.python_env_override = None;
                    }
                    if ui.selectable_label(
                        view.python_env_override == Some(crate::script::PythonEnv::UvRun),
                        "uv run (PEP 723)",
                    ).clicked() {
                        view.python_env_override = Some(crate::script::PythonEnv::UvRun);
                    }
                    let saved = crate::script::env::load_env_config().saved_executables;
                    for p in saved {
                        let env = crate::script::PythonEnv::Executable(p.clone());
                        if ui.selectable_label(view.python_env_override.as_ref() == Some(&env), p.display().to_string()).clicked() {
                            view.python_env_override = Some(env);
                        }
                    }
                });
            if ui.add_enabled(!busy, egui::Button::new("Browse…").frame(false))
                .on_hover_text("Choose a specific Python executable for this model")
                .clicked()
            {
                if let Some(py) = rfd::FileDialog::new()
                    .set_title("Choose Python executable")
                    .pick_file()
                {
                    let mut cfg = crate::script::env::load_env_config();
                    if !cfg.saved_executables.contains(&py) {
                        cfg.saved_executables.push(py.clone());
                        let _ = crate::script::env::save_env_config(&cfg);
                    }
                    view.python_env_override = Some(crate::script::PythonEnv::Executable(py));
                }
            }
        });
    } else {
        ui.horizontal_wrapped(|ui| {
            use crate::infer::onnx::{
                default_intra_threads, default_max_threads, platform_gpu_label,
                save_session_config, DevicePref,
            };
            ui.spacing_mut().item_spacing = egui::vec2(theme::space::SM, theme::space::XS);
            let gpu_lbl = platform_gpu_label();
            let mut changed = false;
            ui.label(egui::RichText::new("Device:")
                .size(theme::text::MICRO).color(theme::text_faint()));
            for pref in DevicePref::all() {
                let tip = match pref {
                    DevicePref::Auto => format!("Use {gpu_lbl} when available and fall back silently to CPU"),
                    DevicePref::Cpu  => "Force CPU execution".to_string(),
                    DevicePref::Gpu  => format!("Prefer {gpu_lbl} (falls back to CPU with a note if unavailable)"),
                };
                let resp = ui.add_enabled_ui(!busy, |ui| {
                    theme::chip_toggle(ui, pref.label(), view.session_config.device == pref, None)
                }).inner.on_hover_text(tip);
                if resp.clicked() {
                    view.session_config.device = pref;
                    changed = true;
                }
            }

            ui.label(egui::RichText::new("Threads:")
                .size(theme::text::MICRO).color(theme::text_faint()));
            let def_t = default_intra_threads();
            let max_t = default_max_threads();
            let cur_t_lbl = match view.session_config.intra_threads {
                None => format!("Auto ({def_t})"),
                Some(n) => n.clamp(1, max_t).to_string(),
            };
            ui.add_enabled_ui(!busy, |ui| {
                egui::ComboBox::from_id_salt(ui.id().with("infer_threads"))
                    .selected_text(egui::RichText::new(cur_t_lbl).size(theme::text::MICRO))
                    .width(82.0)
                    .show_ui(ui, |ui| {
                        if ui.selectable_label(view.session_config.intra_threads.is_none(), format!("Auto ({def_t})")).clicked() {
                            view.session_config.intra_threads = None;
                            changed = true;
                        }
                        let mut presets: Vec<usize> = [1, 2, 4, 8, 16, max_t]
                            .into_iter()
                            .filter(|&n| n >= 1 && n <= max_t)
                            .collect();
                        presets.sort_unstable();
                        presets.dedup();
                        for n in presets {
                            if ui.selectable_label(view.session_config.intra_threads == Some(n), format!("{n}")).clicked() {
                                view.session_config.intra_threads = Some(n);
                                changed = true;
                            }
                        }
                    });
            });
            if changed {
                let _ = save_session_config(&view.session_config);
            }
        });
    }
}

/// `Sleep staging · 5 stages · 128 Hz` — what this model does, in the user's terms.
///
/// Built from the presentation, the label count and the contract rather than from the free
/// text `name`, so it is true even for a manifest whose author named it something opaque.
fn task_line(m: &ModelManifest) -> String {
    if m.is_embedding() {
        let dim = m.output.dim;
        return if dim > 0 {
            format!("Foundation embeddings · {dim} dims · {} Hz", fmt_hz(m.input.sfreq_hz))
        } else {
            format!("Foundation embeddings · {} Hz", fmt_hz(m.input.sfreq_hz))
        };
    }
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
        ui.horizontal_top(|ui| {
            ui.spacing_mut().item_spacing.x = theme::space::SM;
            ui.label(egui::RichText::new(glyph).size(sz(theme::text::SMALL)).color(col));
            ui.add(egui::Label::new(
                egui::RichText::new(text).size(sz(theme::text::TICK)).color(col)
            ).wrap());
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
        let first = s.split(';').next().unwrap_or(s).trim().trim_end_matches('/');
        let short = first
            .trim_start_matches("https://")
            .trim_start_matches("http://")
            .trim_end_matches(".git")
            .to_string();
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
    let _ = module_header_inner(ui, glyph, title, status, verdict, egui::Sense::hover());
}

fn module_header_clickable(ui: &mut egui::Ui, glyph: &str, title: &str, status: StageStatus,
                           verdict: &str) -> egui::Response {
    module_header_inner(ui, glyph, title, status, verdict, egui::Sense::click())
        .on_hover_cursor(egui::CursorIcon::PointingHand)
}

fn module_header_inner(ui: &mut egui::Ui, glyph: &str, title: &str, status: StageStatus,
                       verdict: &str, sense: egui::Sense) -> egui::Response {
    let w = ui.available_width();
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(w, sz(21.0)), sense);
    let font_g = egui::FontId::proportional(sz(theme::text::BODY));
    let font_t = egui::FontId::proportional(sz(theme::text::SMALL));
    let font_v = egui::FontId::proportional(sz(theme::text::MICRO));
    let (gw, vw) = ui.fonts(|f| (
        f.layout_no_wrap(glyph.to_owned(), font_g.clone(), theme::accent()).size().x,
        if verdict.is_empty() { 0.0 }
        else { f.layout_no_wrap(verdict.to_owned(), font_v.clone(), status.color()).size().x + 8.0 },
    ));

    let cy = rect.center().y;
    let p = ui.painter();
    let mut x = rect.left();
    p.text(egui::pos2(x, cy), egui::Align2::LEFT_CENTER, glyph, font_g, theme::accent());
    x += gw + 6.0;

    // Elide title cleanly when narrow so it never collides with verdict + LED.
    let max_title_w = (rect.right() - 18.0 - vw - x).max(12.0);
    let title_job = {
        let mut job = egui::text::LayoutJob::single_section(
            title.to_owned(),
            egui::TextFormat::simple(font_t, theme::text_muted()),
        );
        job.wrap = egui::text::TextWrapping {
            max_width: max_title_w,
            max_rows: 1,
            break_anywhere: true,
            overflow_character: Some('…'),
        };
        ui.fonts(|f| f.layout_job(job))
    };
    p.galley(egui::pos2(x, cy - title_job.size().y * 0.5), title_job, theme::text_muted());

    // Verdict, just inside the LED and tinted to match it.
    if !verdict.is_empty() {
        p.text(egui::pos2(rect.right() - 14.0, cy), egui::Align2::RIGHT_CENTER, verdict,
               font_v, status.color());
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
    resp
}




/// A colour at an explicit alpha — for the translucent fills the painter overlays over the
/// surface (the confidence area, the low-confidence wash).
fn alpha(c: egui::Color32, a: u8) -> egui::Color32 {
    egui::Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), a)
}


/// Draw one overview channel as a per-column min/max envelope, time-aligned to `[t0, t1]`
/// and DC-demeaned so raw recordings with large baseline offsets stay centred in the lane.
#[allow(clippy::too_many_arguments)]
fn draw_overview_channel(p: &egui::Painter, o: &crate::data::PlotCache, ch: usize,
                         t0: f64, t1: f64,
                         x0: f32, w: f32, yc: f32, half_h: f32) {
    let trace = match o.trace(ch) { Some(t) if !t.is_empty() => t, _ => return };
    let np = trace.len();
    let ts = &o.timestamps;
    let mut sum = 0.0_f64;
    let mut cnt = 0usize;
    for &v in trace {
        if v.is_finite() { sum += v as f64; cnt += 1; }
    }
    let mean = if cnt > 0 { sum / cnt as f64 } else { 0.0 };
    let range = o.ch_range.get(ch).copied().filter(|r| *r > 0.0).unwrap_or_else(|| {
        let (mn, mx) = trace.iter().filter(|v| v.is_finite())
            .fold((f64::MAX, f64::MIN), |(a, b), &v| (a.min(v as f64 - mean), b.max(v as f64 - mean)));
        (mx - mn).max(1e-6)
    });
    let scale = half_h as f64 / (range * 0.5).max(1e-9);
    let cols = w.floor().max(1.0) as usize;
    let sp = (t1 - t0).max(1e-9);
    let col = alpha(theme::text_faint(), 120);
    let use_ts = ts.len() == np;
    for c in 0..cols {
        let (a, b) = if use_ts {
            let ct0 = t0 + (c as f64 / cols as f64) * sp;
            let ct1 = t0 + ((c + 1) as f64 / cols as f64) * sp;
            let a = ts.partition_point(|&t| t < ct0).min(np - 1);
            let b = ts.partition_point(|&t| t < ct1).clamp(a + 1, np);
            (a, b)
        } else {
            let a = c * np / cols;
            let b = ((c + 1) * np / cols).clamp(a + 1, np);
            (a, b)
        };
        let (mut mn, mut mx) = (f64::MAX, f64::MIN);
        for &v in &trace[a..b] {
            if v.is_finite() {
                let dv = v as f64 - mean;
                mn = mn.min(dv);
                mx = mx.max(dv);
            }
        }
        if mn > mx { continue; }
        let x = x0 + c as f32;
        let y_lo = (yc - (mn * scale) as f32).clamp(yc - half_h, yc + half_h);
        let y_hi = (yc - (mx * scale) as f32).clamp(yc - half_h, yc + half_h);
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
        ui.painter().rect_filled(sw, theme::RADIUS_SM, color);
        ui.add_sized([sz(44.0), 0.0],
                     egui::Label::new(egui::RichText::new(label).size(sz(theme::text::TICK))).truncate());
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.add_sized([sz(40.0), 0.0], egui::Label::new(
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


/// Interactive Feature Fingerprint heatmap for `OutputKind::Embedding` models.
///
/// Columns correspond to time windows across the recording, rows to binned feature dimensions
/// (per-band z-scored activations). Hovering inspects the window + overlapping annotation;
/// clicking returns the window's start time to seek the signal plot.
fn draw_embedding_heatmap(
    ui:          &mut egui::Ui,
    emb:         &crate::infer::embedding::DocEmbeddings,
    annotations: &[crate::io::Annotation],
) -> Option<f64> {
    let cols = emb.preview.cols;
    let bands = emb.preview.bands;
    let n_win = emb.raw.len();
    if cols == 0 || bands == 0 || n_win == 0 {
        return None;
    }

    let cool = egui::Color32::from_rgb(56, 130, 196);
    let warm = egui::Color32::from_rgb(224, 132, 68);
    let neutral = theme::panel();
    let blend = |a: egui::Color32, b: egui::Color32, t: f32| -> egui::Color32 {
        let t = t.clamp(0.0, 1.0);
        let lerp = |u: u8, v: u8| -> u8 {
            ((u as f32) + (v as f32 - u as f32) * t).round().clamp(0.0, 255.0) as u8
        };
        egui::Color32::from_rgb(lerp(a.r(), b.r()), lerp(a.g(), b.g()), lerp(a.b(), b.b()))
    };

    let w = ui.available_width().max(40.0);
    let h = sz(54.0);
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(w, h), egui::Sense::click());
    let p = ui.painter();

    p.rect_filled(rect, theme::RADIUS_SM, neutral);
    let inner = rect.shrink(1.0);
    let cw = inner.width() / cols as f32;
    let rh = inner.height() / bands as f32;

    for b in 0..bands {
        let y0 = inner.top() + b as f32 * rh;
        let y1 = inner.top() + (b + 1) as f32 * rh;
        for c in 0..cols {
            let z = emb.preview.z_grid.get(b * cols + c).copied().unwrap_or(0.0);
            let col = if z < 0.0 {
                blend(neutral, cool, -z)
            } else {
                blend(neutral, warm, z)
            };
            let x0 = inner.left() + c as f32 * cw;
            let x1 = inner.left() + (c + 1) as f32 * cw;
            p.rect_filled(
                egui::Rect::from_min_max(egui::pos2(x0, y0), egui::pos2(x1, y1)),
                0.0,
                col,
            );
        }
    }
    p.rect_stroke(rect, theme::RADIUS_SM, egui::Stroke::new(theme::BORDER_W, theme::border()));

    let mut seek_t = None;
    if let Some(pos) = resp.hover_pos() {
        let frac = ((pos.x - inner.left()) / inner.width().max(1.0)).clamp(0.0, 0.999_999);
        let win_idx = ((frac * n_win as f32) as usize).min(n_win - 1);
        let col_idx = ((frac * cols as f32) as usize).min(cols - 1);
        let col_rect = egui::Rect::from_min_max(
            egui::pos2(inner.left() + col_idx as f32 * cw, inner.top()),
            egui::pos2(inner.left() + (col_idx + 1) as f32 * cw, inner.bottom()),
        );
        p.rect_stroke(col_rect, 0.0, egui::Stroke::new(1.5, theme::text_primary()));

        if let Some(win) = emb.raw.items.get(win_idx) {
            if resp.clicked() {
                seek_t = Some(win.start_s);
            }
            let norm = emb.preview.norms.get(win_idx).copied().unwrap_or(0.0);
            let ann_lbl = best_overlapping_annotation(annotations, win.start_s, win.end_s);
            let mut tip = format!(
                "Window #{} of {n_win} · {} – {}",
                win_idx + 1,
                fmt_clock(win.start_s),
                fmt_clock(win.end_s),
            );
            if let Some(lbl) = ann_lbl {
                tip.push_str(&format!("\nAnnotation: {lbl}"));
            }
            tip.push_str(&format!(
                "\n{}-D vector · L2 norm {norm:.2}\nClick to jump plot to {}",
                emb.raw.dim,
                fmt_clock(win.start_s),
            ));
            resp.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text(tip);
        }
    }

    // Time ticks + painted activation legend below the strip.
    let t0 = emb.raw.items.first().map_or(0.0, |i| i.start_s);
    let t1 = emb.raw.items.last().map_or(0.0, |i| i.end_s);
    ui.add_space(2.0);
    ui.horizontal(|ui| {
        ui.label(egui::RichText::new(fmt_clock(t0))
            .num().size(sz(theme::text::MICRO)).color(theme::text_faint()));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(egui::RichText::new(fmt_clock(t1))
                .num().size(sz(theme::text::MICRO)).color(theme::text_faint()));
            ui.add_space(theme::space::SM);
            ui.label(egui::RichText::new("high").size(sz(theme::text::MICRO)).color(theme::text_faint()));
            let (sw_hi, _) = ui.allocate_exact_size(egui::vec2(7.0, 7.0), egui::Sense::hover());
            ui.painter().rect_filled(sw_hi, 1.5, warm);
            let (sw_mid, _) = ui.allocate_exact_size(egui::vec2(7.0, 7.0), egui::Sense::hover());
            ui.painter().rect_filled(sw_mid, 1.5, neutral);
            ui.painter().rect_stroke(sw_mid, 1.5, egui::Stroke::new(0.5, theme::border()));
            let (sw_lo, _) = ui.allocate_exact_size(egui::vec2(7.0, 7.0), egui::Sense::hover());
            ui.painter().rect_filled(sw_lo, 1.5, cool);
            ui.label(egui::RichText::new("low").size(sz(theme::text::MICRO)).color(theme::text_faint()));
        });
    });

    seek_t
}

/// Find the non-empty annotation with greatest overlap against `[start_s, end_s)`.
fn best_overlapping_annotation<'a>(
    annotations: &'a [crate::io::Annotation],
    start_s:     f64,
    end_s:       f64,
) -> Option<&'a str> {
    let mut best: Option<(&'a str, f64)> = None;
    for a in annotations {
        let lbl = a.text.trim();
        if lbl.is_empty() { continue; }
        let ov = if a.duration_s <= 0.0 {
            if a.onset_s >= start_s && a.onset_s < end_s { 1e-6 } else { 0.0 }
        } else {
            let a_end = a.onset_s + a.duration_s;
            (end_s.min(a_end) - start_s.max(a.onset_s)).max(0.0)
        };
        if ov > 0.0 && best.is_none_or(|(_, b)| ov > b) {
            best = Some((lbl, ov));
        }
    }
    best.map(|(lbl, _)| lbl)
}

/// The post-run auto-prep callout — what Phasic automatically applied during this run.
fn adapt_callout(ui: &mut egui::Ui, adaptations: &[String]) {
    theme::card(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.label(egui::RichText::new("AUTO-PREP APPLIED THIS RUN").size(sz(theme::text::MICRO))
                     .color(theme::text_faint()));
        ui.add_space(theme::space::XS);
        for a in adaptations {
            let (dot_col, text) = if let Some(rest) = a.strip_prefix("warning: ") {
                let col = if rest.contains("Nyquist") { theme::text_muted() } else { theme::warn() };
                (col, format!("Note: {rest}"))
            } else {
                (theme::accent(), a.clone())
            };
            ui.horizontal_top(|ui| {
                let (d, _) = ui.allocate_exact_size(egui::vec2(sz(7.0), sz(12.0)), egui::Sense::hover());
                ui.painter().circle_filled(d.center(), 3.0, dot_col);
                ui.add(egui::Label::new(
                    egui::RichText::new(text).size(sz(theme::text::TICK))
                ).wrap());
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
#[allow(clippy::too_many_arguments)]
pub(crate) fn spawn_run(
    plan:                super::document::ExportPlan,
    model:               LoadedModel,
    profile:             Option<crate::profile::DatasetProfile>,
    compile_opts:        crate::infer::CompileOptions,
    mains_hz:            f64,
    edit_sig:            u64,
    baked_applied:       Option<crate::infer::tensorize::Applied>,
    python_env_override: Option<crate::script::PythonEnv>,
    session_config:      crate::infer::onnx::SessionConfig,
    annotations:         Vec<crate::io::Annotation>,
    progress:            std::sync::Arc<Progress>,
    ctx:                 egui::Context,
) -> std::sync::mpsc::Receiver<Result<Option<InferOutcome>, String>> {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let out = run_blocking(
            plan, model, profile, compile_opts, mains_hz, edit_sig, baked_applied,
            python_env_override, session_config, annotations, &progress, &ctx,
        );
        let _ = tx.send(out);
        ctx.request_repaint();
    });
    rx
}

/// Pre-bake check that every `.onnx` graph (or local Python script) referenced by `model`
/// resolves safely and exists.
fn verify_graph_files(model: &LoadedModel) -> Result<(), String> {
    use crate::infer::manifest::StageKind;
    let dir = model.path.parent().unwrap_or(std::path::Path::new("."));
    if model.manifest.is_python() {
        return crate::infer::python_runner::resolve_python_script(&model.manifest, dir)
            .map(|_| ())
            .map_err(|e| format!("{e:#}"));
    }
    let check = |file: &str| -> Result<(), String> {
        if file.is_empty() {
            match model.graph.as_ref() {
                Some(p) if p.is_file() => Ok(()),
                Some(p) => Err(format!("ONNX graph file not found: {}", p.display())),
                None => Err("this manifest declares no graph file, and no .onnx was chosen".into()),
            }
        } else {
            let p = crate::infer::runner::resolve_graph_path(dir, file)
                .map_err(|e| format!("{e:#}"))?;
            if !p.is_file() {
                return Err(format!("ONNX graph file not found: {}", p.display()));
            }
            Ok(())
        }
    };
    for s in model.manifest.stages() {
        match &s.kind {
            StageKind::Windows { graph } | StageKind::Sequence { graph } => check(&graph.file)?,
            StageKind::PerGroup { graph, single_channel } => {
                check(&graph.file)?;
                if let Some(sc) = single_channel { check(&sc.file)?; }
            }
        }
    }
    Ok(())
}

/// Bake → tensorize → load → run → decode, off the render thread.  Errors come back as
/// text because that is all the pane can do with them.
#[allow(clippy::too_many_arguments)]
fn run_blocking(
    plan:                super::document::ExportPlan,
    model:               LoadedModel,
    profile:             Option<crate::profile::DatasetProfile>,
    compile_opts:        crate::infer::CompileOptions,
    mains_hz:            f64,
    edit_sig:            u64,
    baked_applied:       Option<crate::infer::tensorize::Applied>,
    python_env_override: Option<crate::script::PythonEnv>,
    session_config:      crate::infer::onnx::SessionConfig,
    annotations:         Vec<crate::io::Annotation>,
    progress:            &Progress,
    ctx:                 &egui::Context,
) -> Result<Option<InferOutcome>, String> {
    use std::sync::atomic::Ordering::Relaxed;
    use crate::infer::tensorize::Recording;
    use crate::profile::ScaleMode;

    // Fail fast if a graph file is missing before spending seconds baking a whole night.
    verify_graph_files(&model)?;

    let started = std::time::Instant::now();
    let ms      = || started.elapsed().as_millis() as u64;
    let stamp   = |p: &Progress| p.elapsed_ms.store(ms(), Relaxed);

    let resampled_now = plan.actually_resampled();
    let super::document::ExportPlan {
        source, asr_clean, interp, montage, is_csd, proj, filters, filter_scope,
        preprocess, kind_overrides, electrodes, reference: plan_reference,
        provenance: mut plan_prov,
    } = plan;
    let offset_s = source.export_offset_s();

    let prev = baked_applied.unwrap_or_default();

    // Wire `DatasetProfile` channel scale rules into `BakeOptions::channel_scales` whenever
    // channels map 1-to-1 to source channels (no montage replacing channels) so scaling runs
    // *before* filters/resample/normalize — avoiding scaling already-normalized outputs.
    let (source_scales, post_scale_mode) = match profile.as_ref() {
        Some(p) if !p.channels.scale.is_empty() && montage.is_none() => {
            let src_names = source.channel_names();
            let mut scales = vec![1.0_f64; src_names.len()];
            if let Some(proj_rows) = proj.as_ref() {
                for (src_idx, disp_name) in proj_rows {
                    if *src_idx < scales.len() {
                        scales[*src_idx] = crate::profile::scale_factor_for(disp_name, &p.channels);
                    }
                }
            } else {
                for (src_idx, name) in src_names.iter().enumerate() {
                    scales[src_idx] = crate::profile::scale_factor_for(name, &p.channels);
                }
            }
            (Some(scales), ScaleMode::Skip)
        }
        Some(p) if !p.channels.scale.is_empty() => {
            let norm_on = preprocess.normalize.is_on() || prev.normalize.is_on();
            (None, if norm_on { ScaleMode::SignOnly } else { ScaleMode::Full })
        }
        _ => (None, ScaleMode::Skip),
    };

    progress.set_phase(Phase::Bake, ms());
    ctx.request_repaint();
    let mut data = crate::io::bake::bake_with_options(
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
            channel_scales:  source_scales.as_deref(),
        },
    ).map_err(|e| format!("bake failed: {e}"))?;

    if progress.cancelled() { return Ok(None); }

    // Apply active ephemeral dataset profile (retype, remaining scale, virtual bipolar, rename, drop).
    let mut profile_notes: Vec<String> = Vec::new();
    if let Some(p) = profile.as_ref() {
        if p.is_active() {
            profile_notes.push(format!("profile \"{}\"", p.name));
        }
        if p.channels.is_active() {
            let warns = crate::profile::apply_export_data(&mut data, &p.channels, post_scale_mode);
            profile_notes.extend(warns);
        }
    }

    // Merge pre-existing `baked_applied` provenance with what `bake` just applied,
    // matching `Document::dry_channels()` identically.
    let resampled = resampled_now || prev.resampled;
    let resample_method = if resampled_now {
        Some(crate::dsp::ResampleMethod::default())
    } else {
        prev.resample_method
    };
    let (normalize, normalize_scope, normalize_clamp) = if preprocess.normalize.is_on() {
        (preprocess.normalize, preprocess.normalize_scope, preprocess.normalize_clamp)
    } else {
        (prev.normalize, prev.normalize_scope, prev.normalize_clamp)
    };

    progress.set_phase(Phase::Tensorize, ms());
    ctx.request_repaint();
    let manifest = &model.manifest;
    let profile_name = profile.as_ref().filter(|p| p.is_active()).map(|p| p.name.clone());
    let (prep, adaptations, prov_snapshot) = {
        use crate::io::ChannelRefs;
        let ch_names: Vec<String> = data.channels.iter().map(|c| c.name.clone()).collect();
        let positions = crate::interp::positions_for(&ch_names, electrodes.as_deref());
        let refs = data.channel_refs_with_positions(&positions);
        plan_prov.resampled       = resampled;
        plan_prov.resample_method = resample_method;
        plan_prov.normalize       = normalize;
        plan_prov.normalize_scope = normalize_scope;
        plan_prov.normalize_clamp = normalize_clamp;
        plan_prov.reference       = effective_reference(plan_reference, profile.as_ref());
        if plan_prov.mains_hz.is_none() {
            plan_prov.mains_hz = profile.as_ref()
                .and_then(|p| p.mains_hz.map(f64::from))
                .or(Some(mains_hz));
        }
        let prov_snapshot = plan_prov.clone();
        let rec = Recording::new(&refs, data.sfreq, plan_prov);
        let compiled = manifest.compile_with(&rec, compile_opts).map_err(|e| e.to_string())?;
        let mut adaptations = profile_notes;
        adaptations.extend(compiled.adaptations.iter().map(|a| a.to_string()));
        let mut prep = compiled.prepare(&rec);
        if matches!(manifest.input.segmentation, crate::infer::Segmentation::Triggered { .. }) {
            let n_ep = prep.apply_triggered_events(&annotations, &manifest.input.segmentation);
            if n_ep == 0 {
                return Err("No matching event annotations fit within the recording for this triggered-epoch model.".into());
            }
        }
        (prep, adaptations, prov_snapshot)
    };
    // Release raw signal buffers before allocating ONNX sessions to reduce peak RAM.
    drop(data);
    drop(asr_clean);
    drop(source);

    if progress.cancelled() { return Ok(None); }

    let (scored, active_ep_label, ep_fallback_note) = if manifest.is_python() {
        progress.set_phase(Phase::Score, ms());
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
        let model_dir = model.path.parent().unwrap_or(std::path::Path::new("."));
        if manifest.is_embedding() {
            let embs_opt = crate::infer::python_runner::run_python_embeddings(
                manifest, model_dir, &prep, None, python_env_override,
                Some(&progress.py_logs), &progress.cancel, &mut tick,
            )
            .map_err(|e| format!("{e:#}"))?;
            let Some(mut embs) = embs_opt else { return Ok(None) };
            if offset_s != 0.0 {
                for item in &mut embs.items {
                    item.start_s += offset_s;
                    item.end_s   += offset_s;
                }
            }
            progress.set_phase(Phase::Done, ms());
            let preview = embs.build_preview(96, 16);
            return Ok(Some(InferOutcome::Embeddings(Box::new(
                crate::infer::embedding::DocEmbeddings {
                    model:              manifest.name.clone(),
                    model_path:         model.path.clone(),
                    edit_sig,
                    raw:                embs,
                    preview,
                    adaptations,
                    elapsed:            started.elapsed(),
                    phase_secs:         Some(progress.phase_secs()),
                    provenance:         prov_snapshot,
                    profile_name,
                    execution_provider: Some("Python".to_string()),
                    ep_fallback_note:   None,
                    cached_path:        None,
                },
            ))));
        }
        let out = crate::infer::python_runner::run_python_model(
            manifest, model_dir, &prep, None, python_env_override,
            Some(&progress.py_logs), &progress.cancel, &mut tick,
        )
        .map_err(|e| format!("{e:#}"))?;
        (out, Some("Python".to_string()), None)
    } else {
        progress.set_phase(Phase::Load, ms());
        ctx.request_repaint();
        let Some(mut pipeline) = load_pipeline(&model, session_config, progress)? else {
            return Ok(None);
        };
        if progress.cancelled() { return Ok(None); }

        let ep_label = Some(pipeline.execution_provider_label());
        let ep_note = (session_config.device == crate::infer::onnx::DevicePref::Gpu)
            .then(|| pipeline.fallback_reason().map(str::to_string))
            .flatten();

        progress.set_phase(Phase::Score, ms());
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
        if manifest.is_embedding() {
            let embs_opt = pipeline
                .run_embeddings_streaming(&prep, crate::infer::runner::DEFAULT_BATCH, &mut tick)
                .map_err(|e| format!("{e:#}"))?;
            let Some(mut embs) = embs_opt else { return Ok(None) };
            if offset_s != 0.0 {
                for item in &mut embs.items {
                    item.start_s += offset_s;
                    item.end_s   += offset_s;
                }
            }
            progress.set_phase(Phase::Done, ms());
            let preview = embs.build_preview(96, 16);
            return Ok(Some(InferOutcome::Embeddings(Box::new(
                crate::infer::embedding::DocEmbeddings {
                    model:              manifest.name.clone(),
                    model_path:         model.path.clone(),
                    edit_sig,
                    raw:                embs,
                    preview,
                    adaptations,
                    elapsed:            started.elapsed(),
                    phase_secs:         Some(progress.phase_secs()),
                    provenance:         prov_snapshot,
                    profile_name,
                    execution_provider: ep_label,
                    ep_fallback_note:   ep_note,
                    cached_path:        None,
                },
            ))));
        }

        let out = pipeline.run_streaming(&prep, crate::infer::runner::DEFAULT_BATCH, &mut tick)
            .map_err(|e| format!("{e:#}"))?;
        (out, ep_label, ep_note)
    };
    let Some(mut preds) = scored else { return Ok(None) };

    // Shift timestamps onto the source's recording clock (non-zero for aged live rings).
    if offset_s != 0.0 {
        for item in &mut preds.items {
            item.start_s += offset_s;
            item.end_s   += offset_s;
        }
    }

    let presentation = manifest.presentation(Some(&preds));
    progress.set_phase(Phase::Done, ms());
    let mut dp = DocPredictions::new(
        manifest.name.clone(), model.path.clone(), presentation, edit_sig,
        preds, adaptations, started.elapsed(), prep.n,
        Some(progress.phase_secs()), prov_snapshot, profile_name,
    );
    dp.execution_provider = active_ep_label;
    dp.ep_fallback_note = ep_fallback_note;
    Ok(Some(InferOutcome::Predictions(Box::new(dp))))
}

/// Open every graph the manifest needs, checking cancellation between graph loads.
fn load_pipeline(
    model:          &LoadedModel,
    session_config: crate::infer::onnx::SessionConfig,
    progress:       &Progress,
) -> Result<Option<crate::infer::runner::Pipeline>, String> {
    use crate::infer::onnx::OnnxModel;
    use crate::infer::runner::{resolve_graph_path, Pipeline};

    let dir = model.path.parent().unwrap_or(std::path::Path::new(".")).to_path_buf();
    let mut cancelled = false;
    let res = Pipeline::load_with(&model.manifest, |file| {
        if progress.cancelled() {
            cancelled = true;
            anyhow::bail!("cancelled");
        }
        match (file.is_empty(), model.graph.as_ref()) {
            (true, Some(p)) => OnnxModel::from_path_with(p, session_config),
            (true, None)    => anyhow::bail!(
                "this manifest declares no graph file, and no .onnx was chosen"),
            _ => {
                let p = resolve_graph_path(&dir, file)?;
                OnnxModel::from_path_with(&p, session_config)
            }
        }
    });
    if cancelled {
        return Ok(None);
    }
    res.map(Some).map_err(|e| format!("{e:#}"))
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
pub(crate) fn load_manifest(view: &mut InferView, manifest_path: std::path::PathBuf) {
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
    let needs_graph = !m.is_python() && m.stages().iter().any(|s| match &s.kind {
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
    view.confirm_sidecar_overwrite = false;
    view.allow_interp = false;
    view.override_interp_cap = false;
    view.qc_sig = None;
    view.qc_report = None;
    view.qc_rx = None;
    // The contract's verdict is a function of (model, recording); a new model invalidates it.
    view.contract = None;
    view.contract_sig = None;
}

/// Poll or launch the lightweight background Signal QC probe (`8 × 4 s` via `read_raw`).
pub(crate) fn poll_qc(
    view:     &mut InferView,
    doc:      &super::Document,
    mains_hz: f64,
    ctx:      &egui::Context,
) {
    if let Some(rx) = view.qc_rx.as_ref() {
        match rx.try_recv() {
            Ok((sig, rep)) => {
                if view.qc_sig == Some(sig) {
                    view.qc_report = Some(rep);
                }
                view.qc_rx = None;
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {}
            Err(std::sync::mpsc::TryRecvError::Disconnected) => { view.qc_rx = None; }
        }
    }

    let (Some(model), Some(source)) = (view.model.as_ref(), doc.source.as_ref()) else {
        view.qc_sig = None;
        view.qc_report = None;
        view.qc_rx = None;
        return;
    };
    if doc.is_live() { return; }
    let Some(dry) = doc.dry_channels() else { return };

    let mut sig = effective_edit_sig(dry.sig(), view.active_profile.as_ref(), view.compile_options());
    for b in model.path.to_string_lossy().as_bytes() {
        sig = (sig ^ *b as u64).wrapping_mul(0x100000001b3);
    }
    for b in mains_hz.to_bits().to_le_bytes() {
        sig = (sig ^ b as u64).wrapping_mul(0x100000001b3);
    }
    if view.qc_sig == Some(sig) { return; }

    view.qc_sig = Some(sig);
    view.qc_report = None;
    let source = std::sync::Arc::clone(source);
    let src_names = source.channel_names().to_vec();
    let src_meta = doc.source_meta(&src_names);
    let profile = view.active_profile.clone();
    let prep_unit = model.manifest.input.prep.as_ref().and_then(|p| p.unit.as_deref());
    let prep_scope = model.manifest.input.prep.as_ref().map(|p| p.filter_scope);
    let mut qc_channels: Vec<crate::infer::qc::QcChannelMeta> = src_names.iter().enumerate().map(|(i, nm)| {
        let m = src_meta.get(i);
        let mut kind = m.map_or(crate::signal::ChannelKind::Eeg, |x| x.kind);
        let scale = profile.as_ref().map_or(1.0, |p| crate::profile::scale_factor_for(nm, &p.channels));
        if let Some(p) = &profile {
            for r in &p.channels.retype {
                if crate::recipe::glob_match(&r.pattern, nm) {
                    kind = r.kind;
                }
            }
        }
        crate::infer::qc::QcChannelMeta {
            name:          nm.clone(),
            kind,
            unit:          m.map_or_else(String::new, |x| x.unit.clone()),
            unit_declared: m.is_some_and(|x| x.unit_declared),
            scale,
        }
    }).collect();
    // Fold declared-unit auto-conversion from `prep.unit` into QC scale so QC inspects
    // post-conversion amplitudes and never suggests double-scaling declared mV/V files.
    if let (Some(target_u), Some(scope)) = (prep_unit.filter(|s| !s.trim().is_empty()), prep_scope) {
        let mask = scope.mask_kinds(qc_channels.iter().map(|c| c.kind));
        for (ch, in_scope) in qc_channels.iter_mut().zip(mask) {
            if in_scope && ch.unit_declared {
                if let Some(u_fac) = crate::infer::voltage_unit_scale(&ch.unit, target_u) {
                    ch.scale *= u_fac;
                }
            }
        }
    }
    let applied = dry.applied();
    let eff_mains = applied.mains_hz
        .or_else(|| profile.as_ref().and_then(|p| p.mains_hz.map(f64::from)))
        .or(Some(mains_hz));
    let qc_ctx = crate::infer::qc::QcContext {
        sfreq:              source.sfreq(),
        target_sfreq:       Some(model.manifest.input.sfreq_hz),
        expected_unit:      model.manifest.input.prep.as_ref().and_then(|p| p.unit.clone()),
        mains_hz:           eff_mains,
        notches_hz:         applied.notches_hz,
        already_normalized: applied.normalize.is_on(),
    };
    let (tx, rx) = std::sync::mpsc::channel();
    let ctx_bg = ctx.clone();
    std::thread::spawn(move || {
        let (chunks, _) = crate::infer::qc::sample_source(
            source.as_ref(), crate::infer::qc::QC_WINDOWS, crate::infer::qc::QC_WIN_S,
        );
        let rep = crate::infer::qc::analyze_samples(&qc_channels, &chunks, &qc_ctx);
        let _ = tx.send((sig, rep));
        ctx_bg.request_repaint();
    });
    view.qc_rx = Some(rx);
}

/// Recompile the loaded model's contract against this document, if anything it depends on
/// has moved.  Called once per frame before rendering, from `panes::render_infer_pane`.
///
/// This is the whole point of [`super::document::DryChannels`]: no decoding, no bake, no
/// worker — so the pane can say *before* a run which channels land where, what will be
/// adapted, and whether it can run at all.  Because the verdict and the run go through the
/// same [`ModelManifest::compile`], the two cannot disagree.
pub(crate) fn refresh_contract(view: &mut InferView, doc: &super::Document, mains_hz: f64) {
    // Auto-check for a folder/BIDS `phasic-profile.json` once per document path.
    if view.profile_doc_path != doc.path {
        view.profile_doc_path = doc.path.clone();
        view.profile_auto_checked = false;
    }
    if !view.profile_auto_checked {
        view.profile_auto_checked = true;
        if view.active_profile.is_none() {
            if let Some(path) = doc.path.as_deref().and_then(crate::paths::folder_profile_for) {
                match crate::profile::DatasetProfile::load_file(&path) {
                    Ok(p) => {
                        view.active_profile = Some(p);
                        view.profile_source = Some(ProfileSource::Folder(path));
                        view.profile_dirty  = false;
                        view.contract_sig   = None;
                    }
                    Err(e) => {
                        view.profile_notice = Some((false, format!("Ignored {}: {e}", path.display())));
                    }
                }
            }
        }
    }

    let Some(model) = view.model.as_ref() else {
        view.contract = None;
        view.contract_sig = None;
        view.effective_channels.clear();
        return;
    };
    let Some(dry) = doc.dry_channels() else {
        // A live stream has no finite channel set to compile against; RUN reports why.
        view.contract = None;
        view.contract_sig = None;
        view.effective_channels.clear();
        return;
    };

    let compile_opts = view.compile_options();
    let mut sig = effective_edit_sig(dry.sig(), view.active_profile.as_ref(), compile_opts);
    for b in model.path.to_string_lossy().as_bytes() {
        sig = (sig ^ *b as u64).wrapping_mul(0x100000001b3);
    }
    if view.contract_sig == Some(sig) && view.contract.is_some() { return; }

    let base = dry.dry_channel_metas();
    let eff = match view.active_profile.as_ref() {
        Some(p) if p.channels.is_active() =>
            crate::profile::apply_dry(&base, &p.channels, doc.electrodes.as_deref()),
        _ => base,
    };
    let refs: Vec<crate::infer::ChannelRef<'_>> = eff.iter().map(|c| crate::infer::ChannelRef {
        name:          &c.name,
        kind:          c.kind,
        unit:          &c.unit,
        unit_declared: c.unit_declared,
        pos:           c.pos,
        samples:       &[],
    }).collect();
    let mut applied = dry.applied();
    applied.reference = effective_reference(applied.reference, view.active_profile.as_ref());
    if applied.mains_hz.is_none() {
        applied.mains_hz = view.active_profile.as_ref()
            .and_then(|p| p.mains_hz.map(f64::from))
            .or(Some(mains_hz));
    }
    let rec = crate::infer::Recording::dry(&refs, dry.sfreq, dry.n_samples, applied);
    view.contract = Some(match model.manifest.compile_with(&rec, compile_opts) {
        Ok(plan) => ContractState::Fits(Box::new(plan)),
        Err(e)   => {
            let (missing_named, interp_offer) = match &e {
                crate::infer::ContractError::MissingNamed { missing, .. } => {
                    let offer = if !view.allow_interp {
                        let probe = crate::infer::CompileOptions {
                            allow_interpolate_on_error: true,
                            ..Default::default()
                        };
                        match model.manifest.compile_with(&rec, probe) {
                            Ok(probe_plan) => probe_plan.adaptations.iter().find_map(|a| match a {
                                crate::infer::Adaptation::Interpolated { channels, total, .. } =>
                                    Some(InterpOffer::WithinCap { channels: channels.clone(), total: *total }),
                                _ => None,
                            }),
                            Err(crate::infer::ContractError::InterpolationCapExceeded {
                                missing, missing_count, total_count, max_frac, ..
                            }) => Some(InterpOffer::OverCap {
                                missing, missing_count, total_count, max_frac,
                            }),
                            Err(_) => None,
                        }
                    } else {
                        None
                    };
                    (missing.clone(), offer)
                }
                crate::infer::ContractError::InterpolationCapExceeded {
                    missing, missing_count, total_count, max_frac, ..
                } => (
                    missing.clone(),
                    Some(InterpOffer::OverCap {
                        missing: missing.clone(),
                        missing_count: *missing_count,
                        total_count: *total_count,
                        max_frac: *max_frac,
                    }),
                ),
                _ => (Vec::new(), None),
            };
            ContractState::Failed { message: e.to_string(), missing_named, interp_offer }
        }
    });
    view.effective_channels = eff;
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
    use super::{fmt_clock, fmt_dur, fmt_eta, time_ticks, DocPredictions, Phase, Prediction, Predictions, Presentation};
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

    #[test]
    fn merged_bouts_compute_duration_weighted_confidence() {
        let preds = Predictions {
            labels: vec!["W".into(), "N2".into()],
            items: vec![
                Prediction { window: 0, start_s: 0.0,  end_s: 10.0, class: 1, score: 0.6, probs: vec![0.4, 0.6] },
                Prediction { window: 1, start_s: 10.0, end_s: 40.0, class: 1, score: 0.9, probs: vec![0.1, 0.9] },
                Prediction { window: 2, start_s: 40.0, end_s: 50.0, class: 0, score: 0.8, probs: vec![0.8, 0.2] },
            ],
        };
        let dp = DocPredictions::new(
            "TestModel".into(), std::path::PathBuf::from("test.json"),
            Presentation::StateSequence, 0, preds, Vec::new(),
            Duration::from_secs(1), 3, None,
            crate::infer::SignalProvenance::default(), None,
        );
        let scored = dp.annotation_bouts_scored();
        assert_eq!(scored.len(), 2);
        assert_eq!(scored[0].0.text, "N2");
        assert!((scored[0].0.onset_s - 0.0).abs() < 1e-6);
        assert!((scored[0].0.duration_s - 40.0).abs() < 1e-6);
        // (0.6*10 + 0.9*30) / 40 = 33/40 = 0.825
        assert!((scored[0].1 - 0.825).abs() < 1e-5, "got {}", scored[0].1);
        assert_eq!(scored[1].0.text, "W");
        assert!((scored[1].1 - 0.8).abs() < 1e-5);
    }

    #[test]
    fn detection_bouts_scored_uses_clean_label_and_peak_confidence() {
        let preds = Predictions {
            labels: vec!["background".into(), "seizure".into()],
            items: vec![
                Prediction { window: 0, start_s: 0.0, end_s: 2.0, class: 0, score: 0.9, probs: vec![0.9, 0.1] },
                Prediction { window: 1, start_s: 2.0, end_s: 4.0, class: 1, score: 0.7, probs: vec![0.3, 0.7] },
                Prediction { window: 2, start_s: 4.0, end_s: 6.0, class: 1, score: 0.92, probs: vec![0.08, 0.92] },
                Prediction { window: 3, start_s: 6.0, end_s: 8.0, class: 0, score: 0.8, probs: vec![0.8, 0.2] },
            ],
        };
        let dp = DocPredictions::new(
            "SeizureNet".into(), std::path::PathBuf::from("seiz.json"),
            Presentation::Detection, 0, preds, Vec::new(),
            Duration::from_secs(1), 4, None,
            crate::infer::SignalProvenance::default(), None,
        );
        let scored = dp.annotation_bouts_scored();
        assert_eq!(scored.len(), 1);
        assert_eq!(scored[0].0.text, "seizure");
        assert!((scored[0].0.onset_s - 2.0).abs() < 1e-6);
        assert!((scored[0].0.duration_s - 4.0).abs() < 1e-6);
        assert!((scored[0].1 - 0.92).abs() < 1e-5);
    }

    #[test]
    fn split_adaptations_separates_auto_prep_skipped_and_advisories() {
        use super::{format_auto_step_short, is_lossy_adaptation, split_adaptations};
        use crate::infer::Adaptation;
        use crate::io::Normalize;
        let list = vec![
            Adaptation::Resampled { from_hz: 160.0, to_hz: 200.0 },
            Adaptation::ProvenanceWarning { detail: "upsampling 160 → 200 Hz cannot recover frequencies above Nyquist (80 Hz)".into() },
            Adaptation::Filtered { summary: "BP 0.3–75 Hz".into() },
            Adaptation::NormalizeSkipped { mode: Normalize::ZScore },
        ];
        let (auto_steps, already_done, advisories) = split_adaptations(&list);
        assert_eq!(auto_steps.len(), 2);
        assert_eq!(already_done.len(), 1);
        assert_eq!(advisories.len(), 1);
        assert!(!auto_steps.iter().any(|a| is_lossy_adaptation(a)));
        assert!(format_auto_step_short(auto_steps[0]).starts_with("Resample "));
        assert!(format_auto_step_short(auto_steps[1]).starts_with("Filter "));
    }

    #[test]
    fn contract_verdict_distinguishes_routine_auto_prep_lossy_and_failed() {
        use super::{contract_verdict, ContractState};
        use crate::ui::theme::StageStatus;
        let failed = ContractState::Failed {
            message: "missing EEG".into(),
            missing_named: Vec::new(),
            interp_offer: None,
        };
        let (st_f, txt_f) = contract_verdict(Some(&failed));
        assert!(st_f == StageStatus::Error);
        assert_eq!(txt_f, "action required");
    }
}
