//! egui_tiles glue: the `Behavior` that renders each plot pane, and the
//! per-pane normalise → draw → apply step.  Each pane owns its viewport, so
//! interactions (pan / zoom / channel scroll / on-plot annotation edits) apply
//! to *that* pane; the toolbar acts on the focused pane separately.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use eframe::egui;
use egui_phosphor::regular as icon;
use rayon::prelude::*;
use crate::data::PlotCache;
use crate::dsp::{self, Psd};
use crate::ui::{self, theme, N_VISIBLE};
use crate::ui::theme::RichTextExt;
use super::{
    Band, BciChannelRoi, BciRequest, BciTab, BciView, CompareMode, Dim, Document, DocId, ErpView,
    IcaView, PlotView, RecipeView, ScalarMode, SessionId, SpectrogramView, SpectrumScope,
    SpectrumView, TopoView,
};
#[cfg(feature = "onnx")]
use super::InferView;
use crate::recipe::Recipe;

/// A meta action from a recipe pane that needs full `App` access (extract/apply/
/// undo/redo/save/load/batch), bubbled up after the tree renders.
pub(crate) enum RecipeMeta {
    Undo,
    Redo,
    Extract,
    Apply,
    BakeToTab,
    ApplyAll,
    RunBatch(usize),
    Save,
    Load,
    ConvertLegacyMontage(usize),
}

/// Time-zoom multipliers per button click (in shrinks the window, out grows it).
const ZOOM_IN:  f64 = 0.8;
const ZOOM_OUT: f64 = 1.0 / ZOOM_IN;
/// Time pan per click, as a fraction of the visible window.
const PAN_STEP:  f64 = 0.25;
/// Time constant (s) and hysteresis for the live per-group auto-range — the same feel as
/// the EEG live scale, applied to each IMU group so they adapt smoothly, not per-frame.
const GROUP_TAU:  f64 = 4.0;
const GROUP_HYST: f64 = super::view::SCALE_HYST;   // same ladder, same band (see there)

/// How often (s) the live throughput read-out re-samples the stream's sample count.
/// Long enough that a burst of chunk arrivals averages out rather than being read as a
/// rate spike, short enough to react within a second or two.
const RATE_SAMPLE_S: f64 = 0.25;
/// Time constant (s) of the throughput EMA — the read-out is a steady number to read,
/// not a flickering one.
const RATE_TAU_S:    f64 = 2.0;

/// Centre-anchored time zoom on a plot view (matches scroll-zoom's behaviour).
fn zoom_view(view: &mut PlotView, factor: f64, dur: f64, min_view: f64) {
    let anchor = 0.5;
    let ax = view.view_x0 + anchor * view.view_width;
    view.view_width = (view.view_width * factor).clamp(min_view, dur);
    view.view_x0 = ax - anchor * view.view_width;
}

/// The floating zoom/pan/fit overlay shared by the analysis panes (spectrum +
/// spectrogram).  Buttons queue a one-shot [`ui::plotnav::Nav`] on the view
/// (`is_time` swaps the pan tooltips between the time and frequency axes).
/// Returns whether a control was used (so the pane can take focus).
fn analysis_nav_overlay(
    ui:      &egui::Ui,
    body:    egui::Rect,
    id:      egui::Id,
    pending: &mut Option<ui::plotnav::Nav>,
    is_time: bool,
) -> bool {
    use ui::plotnav::Nav;
    let (pan_hi, pan_lo) = if is_time {
        ("Pan to later time  ·  drag plot", "Pan to earlier time  ·  drag plot")
    } else {
        ("Pan to higher frequencies  ·  drag plot", "Pan to lower frequencies  ·  drag plot")
    };
    ui::paneoverlay::bar(ui, body, id, |ui| {
        let mut hit = false;
        let mut set = |ui: &mut egui::Ui, ic, hint, nav| {
            if ui::paneoverlay::tool(ui, ic, hint).clicked() {
                *pending = Some(nav);
                hit = true;
            }
        };
        set(ui, icon::ARROWS_OUT, "Fit both axes to the data  ·  double-click", Nav::Reset);
        set(ui, icon::MAGNIFYING_GLASS_PLUS, "Zoom in  ·  scroll up", Nav::ZoomIn);
        set(ui, icon::MAGNIFYING_GLASS_MINUS, "Zoom out  ·  scroll down", Nav::ZoomOut);
        ui.separator();
        set(ui, icon::CARET_LEFT, pan_lo, Nav::PanLeft);
        set(ui, icon::CARET_RIGHT, pan_hi, Nav::PanRight);
        hit
    })
}

/// Floating zoom/pan/fit + Follow overlay for BCI time-series plots (Phase Tracker
/// and Live/Replay Riemannian Decoder).  When `follow` is paused (after panning away),
/// a highlighted `Follow` action appears directly on the chart to snap back to live.
fn bci_nav_overlay(
    ui:      &egui::Ui,
    body:    egui::Rect,
    id:      egui::Id,
    pending: &mut Option<ui::plotnav::Nav>,
    follow:  &mut bool,
    is_live: bool,
) -> bool {
    use ui::plotnav::Nav;
    let follow_tip = if *follow {
        if is_live { "Following live edge  ·  click to pause" }
        else { "Following plot cursor  ·  click to pause" }
    } else if is_live {
        "Paused  ·  click to jump back and follow live edge"
    } else {
        "Paused  ·  click to jump back to plot cursor"
    };
    ui::paneoverlay::bar(ui, body, id, |ui| {
        let mut hit = false;
        if *follow {
            let lbl = egui::RichText::new(icon::FAST_FORWARD).color(theme::accent());
            if ui.add(egui::Button::new(lbl).frame(false)).on_hover_text(follow_tip).clicked() {
                *follow = false;
                hit = true;
            }
        } else {
            let lbl = egui::RichText::new(format!("{} Follow", icon::FAST_FORWARD))
                .color(theme::accent())
                .strong();
            if ui.add(egui::Button::new(lbl).frame(false)).on_hover_text(follow_tip).clicked() {
                *follow = true;
                *pending = Some(Nav::Reset);
                hit = true;
            }
        }
        theme::bar_divider(ui);
        if ui::paneoverlay::tool(ui, icon::ARROWS_OUT, "Fit both axes & resume follow  ·  double-click").clicked() {
            *follow = true;
            *pending = Some(Nav::Reset);
            hit = true;
        }
        if ui::paneoverlay::tool(ui, icon::MAGNIFYING_GLASS_PLUS, "Zoom in  ·  scroll up").clicked() {
            *pending = Some(Nav::ZoomIn);
            hit = true;
        }
        if ui::paneoverlay::tool(ui, icon::MAGNIFYING_GLASS_MINUS, "Zoom out  ·  scroll down").clicked() {
            *pending = Some(Nav::ZoomOut);
            hit = true;
        }
        theme::bar_divider(ui);
        if ui::paneoverlay::tool(ui, icon::CARET_LEFT, "Pan to earlier time  ·  drag plot").clicked() {
            *follow = false;
            *pending = Some(Nav::PanLeft);
            hit = true;
        }
        if ui::paneoverlay::tool(ui, icon::CARET_RIGHT, "Pan to later time  ·  drag plot").clicked() {
            *follow = false;
            *pending = Some(Nav::PanRight);
            hit = true;
        }
        hit
    })
}

/// The per-frame value source for an analysis pane (topomap or spectrum): a plot
/// cache of the same document (best available resolution) and the query time to
/// sample it at (the plot's hovered/centre time; used by the topomap).
pub(crate) struct AnalysisInput {
    pub time:  f64,
    pub cache: Arc<PlotCache>,
}

/// One tile in the plot area: a signal plot, a scalp topomap, or a PSD spectrum.
/// All target a `Document` by id; the analysis panes have no viewport, so
/// viewport/decode logic filters to the `Plot` variant (`as_plot*`).
pub(crate) enum Pane {
    Plot(PlotView),
    Topo(TopoView),
    Spectrum(SpectrumView),
    Spectrogram(SpectrogramView),
    Erp(ErpView),
    Ica(IcaView),
    Bci(BciView),
    Recipe(RecipeView),
    /// Model inference. The variant does not exist in a build without the `onnx` feature, so
    /// no code path can construct, route to or title one.
    #[cfg(feature = "onnx")]
    Infer(InferView),
    /// Document-independent Model Library workspace tab (browse, search, install, inspect).
    #[cfg(feature = "onnx")]
    ModelLibrary(Box<super::model_library::ModelLibraryView>),
    /// Document-independent Batch Cohort Inference workspace tab.
    #[cfg(feature = "onnx")]
    BatchInfer(Box<super::batch_infer_ui::BatchInferView>),
    /// Interactive AI Models ready-check preview tab (default non-`onnx` build).
    #[cfg(not(feature = "onnx"))]
    ModelsPreview(Box<super::models_preview::ModelsPreviewView>),
    /// Interactive Python Scripting preview tab (default non-`onnx` build).
    #[cfg(not(feature = "onnx"))]
    ScriptPreview(Box<super::script_preview::ScriptPreviewView>),
    /// Document-independent Python Script workspace tab (Phasic Pro / `--features onnx`).
    #[cfg(feature = "onnx")]
    Script(Box<super::script_view::ScriptView>),
}

impl Pane {
    /// The document this pane visualises (`None` for a standalone Recipe pane with no open file).
    pub(crate) fn doc(&self) -> Option<DocId> {
        match self {
            Pane::Plot(v)        => Some(v.doc),
            Pane::Topo(v)        => Some(v.doc),
            Pane::Spectrum(v)    => Some(v.doc),
            Pane::Spectrogram(v) => Some(v.doc),
            Pane::Erp(v)         => Some(v.doc),
            Pane::Ica(v)         => Some(v.doc),
            Pane::Bci(v)         => Some(v.doc),
            Pane::Recipe(v)      => v.doc,
            #[cfg(feature = "onnx")]
            Pane::Infer(v)       => Some(v.doc),
            #[cfg(feature = "onnx")]
            Pane::ModelLibrary(v) => v.doc,
            #[cfg(feature = "onnx")]
            Pane::BatchInfer(_)   => None,
            #[cfg(not(feature = "onnx"))]
            Pane::ModelsPreview(v) => v.doc,
            #[cfg(not(feature = "onnx"))]
            Pane::ScriptPreview(v) => v.doc,
            #[cfg(feature = "onnx")]
            Pane::Script(v)      => v.doc,
        }
    }
    /// Whether this pane should show the document's load error in place of its own content.
    ///
    /// Three exceptions, all deliberate. **Plot** renders the error itself, inside its own chrome
    /// (`ui::plot::PlotContent::Error`). **Recipe**, **ModelLibrary**, and **Script** are
    /// document-independent — they work even with zero files open or beside a recording that failed.
    pub(crate) fn shows_load_error(&self) -> bool {
        #[cfg(feature = "onnx")]
        if matches!(self, Pane::ModelLibrary(_) | Pane::BatchInfer(_) | Pane::Script(_)) {
            return false;
        }
        #[cfg(not(feature = "onnx"))]
        if matches!(self, Pane::ModelsPreview(_) | Pane::ScriptPreview(_)) {
            return false;
        }
        !matches!(self, Pane::Plot(_) | Pane::Recipe(_))
    }

    pub(crate) fn as_plot(&self) -> Option<&PlotView> {
        match self { Pane::Plot(v) => Some(v), _ => None }
    }
    pub(crate) fn as_plot_mut(&mut self) -> Option<&mut PlotView> {
        match self { Pane::Plot(v) => Some(v), _ => None }
    }

    /// The background computation this pane needs kept in sync for its document, if
    /// any.  Encapsulates each pane's own gating (spectrum/topo only in
    /// whole-recording scope, ERP only once its event is chosen, …) so the
    /// background scheduler in `app.rs` never has to know pane-internal fields —
    /// adding a pane or a data source touches this method, not that loop.
    pub(crate) fn data_need(&self) -> Option<DataNeed> {
        match self {
            Pane::Spectrum(v) if v.scope == SpectrumScope::WholeRecording =>
                Some(DataNeed::Spectrum(v.doc, v.method)),
            // A topomap in an aggregate mode + whole-recording scope reads its own
            // dedicated Welch PSD cache so it never collides with a Spectrum pane.
            Pane::Topo(v) if v.scope == SpectrumScope::WholeRecording
                && matches!(v.scalar, ScalarMode::Rms | ScalarMode::Band) =>
                Some(DataNeed::TopoPsd(v.doc)),
            Pane::Spectrogram(v) => Some(DataNeed::Spectrogram(v.doc, v.channel, v.method, v.win_s)),
            Pane::Erp(v) => v.event.clone().map(|e|
                DataNeed::Erp(v.doc, e, v.compare_event.clone(), v.pre_s, v.post_s, v.baseline, v.autoreject)),
            Pane::Ica(v) => Some(DataNeed::Ica(v.doc, v.n_components, v.method)),
            Pane::Bci(v) if v.tab == BciTab::Decoder && v.selected_classes.len() >= 2 =>
                Some(DataNeed::Bci(BciRequest {
                    doc:             v.doc,
                    classes:         v.selected_classes.clone(),
                    decoder:         v.decoder,
                    align:           v.align,
                    pre_s:           v.pre_s,
                    post_s:          v.post_s,
                    n_folds:         v.n_folds,
                    roi:             v.roi,
                    cv_scheme:       v.cv_scheme,
                    reject_bad:      v.reject_bad,
                    transfer_target: v.transfer_target,
                })),
            _ => None,
        }
    }

    /// The document of a **Band-mode topomap**, which — when that document is live — wants its
    /// recent-window PSD kept fresh (`Document::update_live_psd`).  Any scope: for a live stream
    /// a band map shows the recent window, not the frozen whole-recording aggregate.  `None` for
    /// every other pane.  Separate from [`data_need`](Self::data_need) because it drives a live,
    /// in-place refresh rather than the background whole-recording builders.
    pub(crate) fn live_band_doc(&self) -> Option<DocId> {
        match self {
            Pane::Topo(v) if v.scalar == ScalarMode::Band => Some(v.doc),
            _ => None,
        }
    }

    /// The document (and estimator) of a **live rolling spectrum** pane, whose recent-window
    /// spectrum wants keeping fresh (`Document::update_live_spectrum`).  `None` for every other
    /// pane / scope.  Like [`live_band_doc`](Self::live_band_doc), separate from
    /// [`data_need`](Self::data_need) because it drives an in-place live refresh, not a background
    /// whole-recording build.
    pub(crate) fn live_spectrum_doc(&self) -> Option<(DocId, crate::dsp::SpectrumMethod)> {
        match self {
            Pane::Spectrum(v) if v.scope == SpectrumScope::LiveRolling => Some((v.doc, v.method)),
            _ => None,
        }
    }
}

/// A background computation an open pane depends on, collected each frame by the
/// scheduler in `app.rs` and dispatched to the owning document's `ensure_*`.
pub(crate) enum DataNeed {
    Spectrum(DocId, crate::dsp::SpectrumMethod),
    TopoPsd(DocId),
    Spectrogram(DocId, usize, super::SpectrogramMethod, f64),
    Erp(DocId, String, Option<String>, f64, f64, Option<(f64, f64)>, bool),
    Ica(DocId, Option<usize>, crate::ica::IcaMethod),
    Bci(BciRequest),
}

pub(crate) struct PaneBehavior<'a> {
    pub documents:     &'a mut Vec<Document>,
    pub mode:          crate::ui::PlotMode,
    pub ann_drag:      &'a mut Option<crate::ui::AnnDrag>,
    pub active_label:  &'a str,
    pub stamp_dur_s:   f64,
    /// Anchor of an in-progress crop drag (the live preview's fixed edge).
    pub crop_pending:  &'a mut Option<f64>,
    /// Per-document value source for analysis panes (topomap / spectrum), keyed
    /// by document id.
    pub analysis:      &'a HashMap<DocId, AnalysisInput>,
    /// The single working recipe (shared by every recipe pane).
    pub recipe:        &'a mut Recipe,
    /// Set by a recipe pane to a meta action for `App` to run after the tree renders.
    pub recipe_meta:   &'a mut Option<(Option<DocId>, RecipeMeta)>,
    /// Snapshot of `recipe` captured right before any inline edit so `App` pushes one undo step.
    pub recipe_prev:   &'a mut Option<Recipe>,
    /// Whether the working recipe was replaced wholesale (preset/reset) and needs sibling invalidation.
    pub recipe_wholesale: &'a mut bool,
    pub recipe_can_undo:  bool,
    pub recipe_can_redo:  bool,
    pub recipe_dirty:     bool,
    /// Open BIDS datasets `(index, name)` for the Recipe Workbench's `Run BIDS…` button.
    pub datasets_info:      &'a [(usize, String)],
    pub dataset_powerlines: &'a [(u32, usize)],
    pub dataset_sfreqs:     &'a [(u32, usize)],
    /// Set to the live document a plot pane's Stop button was pressed for; `App`
    /// finalizes its spool and swaps in the recorded file after the tree renders.
    pub stop_live:     &'a mut Option<DocId>,
    /// Set to the session a plot pane's "Disconnect all" button was pressed for; `App`
    /// stops every stream in it after the tree renders.
    pub stop_session:  &'a mut Option<SessionId>,
    /// Set to the session whose Record / Stop rec button was pressed.
    pub record_toggle: &'a mut Option<SessionId>,
    /// Live sessions that currently hold more than one stream — only these panes show a
    /// "Disconnect all" button.
    pub session_multi: &'a HashSet<SessionId>,
    /// Elapsed recording time (s) for live sessions that are currently recording to XDF.
    pub session_rec_s: &'a std::collections::HashMap<SessionId, f64>,
    /// Set when the user clicks the Export PNG button on a plot pane: `(plot_body_rect, stem)`.
    pub export_png:    &'a mut Option<(egui::Rect, String)>,
    /// Set when the user clicks the Export SVG button on a plot pane: `(spec, stem)`.
    pub export_svg:    &'a mut Option<(crate::io::svg_export::SvgPlotSpec, String)>,
    /// `true` during the single clean screenshot frame so floating overlays are hidden.
    pub hide_overlay:  bool,
    /// Set to the live document whose "Calibrate now" (live ASR) button was pressed; `App`
    /// fits the model on the recent window after the tree renders.
    pub calibrate_asr: &'a mut Option<DocId>,
    /// Set when the user clicks "BCI" inside a live/replay bar to open BCI Studio.
    pub open_bci:         &'a mut Option<DocId>,
    /// Set when a BCI empty-state CTA asks to open the Annotations drawer.
    pub open_annotations: &'a mut bool,
    /// Set when a BCI empty-state CTA asks to start Live Replay for `doc_id`.
    pub start_replay_doc: &'a mut Option<DocId>,
    /// Whether the wgpu render state came up (`App::wgpu`).  `false` sends the traces to
    /// the CPU polyline painter in `ui::plot` instead of the GPU paint-callback.
    pub wgpu:          bool,
    /// Mains frequency for the live bar's one-click EEG filter (`App::mains_hz`).
    pub mains_hz:      f64,
    /// Set when an Inference pane asks to open/focus the Model Library tab.
    #[cfg(feature = "onnx")]
    pub open_model_library: &'a mut bool,
    /// Set when the Model Library asks to open/load a model manifest in an Inference pane.
    #[cfg(feature = "onnx")]
    pub use_model_manifest: &'a mut Option<(Option<DocId>, std::path::PathBuf)>,
    /// Set when an Inference pane clicks "Open as Recipe / Preview".
    #[cfg(feature = "onnx")]
    pub open_infer_recipe:  &'a mut Option<(DocId, Recipe)>,
    /// Set when an Inference pane clicks "Batch folder / BIDS…" (carrying the loaded model path, if any).
    #[cfg(feature = "onnx")]
    pub open_batch_infer:   &'a mut Option<Option<std::path::PathBuf>>,
    /// Open BIDS datasets summary `(name, subjects, recordings)` for the non-`onnx` AI Models preview tab.
    #[cfg(not(feature = "onnx"))]
    pub bids_summaries:     &'a [super::models_preview::BidsSummary],
    /// Set when a `Pane::Script` tab requests applying annotations, derived channels, or predictions.
    #[cfg(feature = "onnx")]
    pub script_action:      &'a mut Option<super::script_view::ScriptAction>,
    /// Set to the pane whose body was interacted with this frame.
    pub new_focus:     Option<egui_tiles::TileId>,
}

impl egui_tiles::Behavior<Pane> for PaneBehavior<'_> {
    fn pane_ui(
        &mut self,
        ui:      &mut egui::Ui,
        tile_id: egui_tiles::TileId,
        pane:    &mut Pane,
    ) -> egui_tiles::UiResponse {
        // A recording that failed to load has exactly one useful thing to say, and every pane but
        // the plot used to fall through to its own placeholder rather than say it — so a spectrum
        // pane sat on "Computing whole-recording spectrum…" forever over a document that would
        // never produce one. The toolbar empties at the same moment (`has_file` needs `info`,
        // which a failed load never sets), so unless a plot pane happened to be open, nothing on
        // screen named the failure at all.
        //
        // Reported here rather than in each `render_*` so a new pane cannot forget to: the
        // decision of *which* panes defer is `Pane::shows_load_error`, and the reporting is one
        // place.
        if pane.shows_load_error() {
            let rect = ui.available_rect_before_wrap();
            let clicked = pane.doc()
                .and_then(|id| self.documents.iter().find(|d| d.id == id))
                .and_then(|d| d.error.as_deref())
                .map(|err| note_error(ui, rect, err));
            if let Some(clicked) = clicked {
                if clicked { self.new_focus = Some(tile_id); }
                return egui_tiles::UiResponse::None;
            }
        }

        let interacted = match pane {
            Pane::Plot(view) => self.documents.iter_mut().find(|d| d.id == view.doc)
                .is_some_and(|doc|
                    render_pane(ui, view, doc, self.mode, self.ann_drag, self.active_label, self.stamp_dur_s, self.crop_pending,
                                self.stop_live, self.stop_session, self.record_toggle,
                                self.session_multi, self.session_rec_s,
                                self.export_png, self.export_svg, self.hide_overlay,
                                self.calibrate_asr, self.open_bci, self.wgpu, self.mains_hz)),
            Pane::Topo(view) => {
                let input = self.analysis.get(&view.doc);
                if let Some(doc) = self.documents.iter().find(|d| d.id == view.doc) {
                    render_topo(ui, view, doc, input)
                } else {
                    false
                }
            }
            Pane::Spectrum(view) => {
                let input = self.analysis.get(&view.doc);
                if let Some(doc) = self.documents.iter().find(|d| d.id == view.doc) {
                    render_spectrum(ui, view, doc, input)
                } else {
                    false
                }
            }
            Pane::Spectrogram(view) => {
                if let Some(doc) = self.documents.iter().find(|d| d.id == view.doc) {
                    render_spectrogram(ui, view, doc)
                } else {
                    false
                }
            }
            Pane::Erp(view) => {
                if let Some(doc) = self.documents.iter().find(|d| d.id == view.doc) {
                    render_erp(ui, view, doc)
                } else {
                    false
                }
            }
            // Rejecting components commits an edit, so this pane needs mutable
            // access to its document (like the plot).
            Pane::Ica(view) => self.documents.iter_mut().find(|d| d.id == view.doc)
                .is_some_and(|doc| render_ica(ui, view, doc)),
            Pane::Bci(view) => {
                let input = self.analysis.get(&view.doc);
                let transfer_candidates: Vec<(DocId, String)> = self.documents.iter()
                    .filter(|d| d.id != view.doc && !d.is_live() && d.source.is_some())
                    .map(|d| (d.id, d.file_name.clone().unwrap_or_else(|| format!("Doc {}", d.id))))
                    .collect();
                let mains_hz = self.mains_hz;
                self.documents.iter_mut().find(|d| d.id == view.doc)
                    .is_some_and(|doc| render_bci(
                        ui,
                        view,
                        doc,
                        input,
                        &transfer_candidates,
                        mains_hz,
                        self.open_annotations,
                        self.start_replay_doc,
                    ))
            }
            // The recipe is document-independent and works even with zero open files.
            Pane::Recipe(view) => {
                // Ensure `view.doc` still points to an open document (or None).
                if let Some(id) = view.doc {
                    if !self.documents.iter().any(|d| d.id == id) {
                        view.doc = self.documents.first().map(|d| d.id);
                    }
                } else if let Some(first) = self.documents.first() {
                    view.doc = Some(first.id);
                }
                render_recipe(
                    ui,
                    view,
                    self.documents,
                    self.recipe,
                    self.mains_hz,
                    self.recipe_can_undo,
                    self.recipe_can_redo,
                    self.recipe_dirty,
                    self.datasets_info,
                    self.dataset_powerlines,
                    self.dataset_sfreqs,
                    self.recipe_prev,
                    self.recipe_wholesale,
                    self.recipe_meta,
                )
            }
            // Running a model attaches its predictions to the document, so this pane needs
            // mutable access (like the plot and ICA).
            #[cfg(feature = "onnx")]
            Pane::Infer(view) => {
                let mains_hz = self.mains_hz;
                let hit = self.documents.iter_mut().find(|d| d.id == view.doc)
                    .is_some_and(|doc| render_infer_pane(ui, view, doc, mains_hz, self.open_infer_recipe));
                if std::mem::take(&mut view.open_library_request) {
                    *self.open_model_library = true;
                }
                if std::mem::take(&mut view.open_batch_infer_request) {
                    *self.open_batch_infer = Some(view.model.as_ref().map(|m| m.path.clone()));
                }
                hit
            }
            // Document-independent Model Library workspace tab.
            #[cfg(feature = "onnx")]
            Pane::ModelLibrary(view) => {
                if let Some(id) = view.doc {
                    if !self.documents.iter().any(|d| d.id == id) {
                        view.doc = self.documents.first().map(|d| d.id);
                    }
                } else if let Some(first) = self.documents.first() {
                    view.doc = Some(first.id);
                }
                let hit = super::model_library::render(ui, view, self.documents, self.use_model_manifest);
                if let Some(m) = view.open_batch_request.take() {
                    *self.open_batch_infer = Some(m);
                }
                hit
            }
            // Document-independent Batch Cohort Inference workspace tab.
            #[cfg(feature = "onnx")]
            Pane::BatchInfer(view) => {
                super::batch_infer_ui::render(ui, view, self.mains_hz)
            }
            // Interactive AI Models ready-check preview tab (default non-`onnx` build).
            #[cfg(not(feature = "onnx"))]
            Pane::ModelsPreview(view) => {
                if let Some(id) = view.doc {
                    if !self.documents.iter().any(|d| d.id == id) {
                        view.doc = self.documents.first().map(|d| d.id);
                    }
                } else if let Some(first) = self.documents.first() {
                    view.doc = Some(first.id);
                }
                let bids = view
                    .bids_idx
                    .and_then(|i| self.bids_summaries.get(i))
                    .or_else(|| self.bids_summaries.first());
                super::models_preview::render(ui, view, self.documents, bids)
            }
            #[cfg(not(feature = "onnx"))]
            Pane::ScriptPreview(view) => {
                if let Some(id) = view.doc {
                    if !self.documents.iter().any(|d| d.id == id) {
                        view.doc = self.documents.first().map(|d| d.id);
                    }
                } else if let Some(first) = self.documents.first() {
                    view.doc = Some(first.id);
                }
                super::script_preview::render(ui, view, self.documents)
            }
            // Document-independent Python Script workspace tab.
            #[cfg(feature = "onnx")]
            Pane::Script(view) => {
                if let Some(id) = view.doc {
                    if !self.documents.iter().any(|d| d.id == id) {
                        view.doc = self.documents.first().map(|d| d.id);
                    }
                } else if let Some(first) = self.documents.first() {
                    view.doc = Some(first.id);
                }
                super::script_view::render(ui, view, self.documents, self.script_action)
            }
        };
        if interacted {
            self.new_focus = Some(tile_id);
        }
        egui_tiles::UiResponse::None
    }

    fn tab_title_for_pane(&mut self, pane: &Pane) -> egui::WidgetText {
        let doc = pane.doc().and_then(|id| self.documents.iter().find(|d| d.id == id));
        let name = doc.and_then(|d| d.file_name.as_deref()).unwrap_or("(file)");
        let multi = self.documents.len() > 1;
        let analysis_title = |glyph: &str, kind: &str| -> egui::WidgetText {
            if multi {
                let stem = std::path::Path::new(name)
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or(name);
                format!("{glyph} {kind} · {stem}").into()
            } else {
                format!("{glyph} {kind}").into()
            }
        };
        match pane {
            Pane::Plot(_) => {
                let dirty = doc.is_some_and(|d| d.dirty);
                if dirty { format!("* {name}").into() } else { name.to_owned().into() }
            }
            Pane::Topo(_)        => analysis_title(icon::CIRCLE_HALF,   "Topomap"),
            Pane::Spectrum(_)    => analysis_title(icon::CHART_LINE,    "Spectrum"),
            Pane::Spectrogram(_) => analysis_title(icon::WAVEFORM,      "Spectrogram"),
            Pane::Erp(_)         => analysis_title(icon::PULSE,         "ERP"),
            Pane::Ica(_)         => analysis_title(icon::CIRCLES_THREE, "ICA"),
            Pane::Bci(_)         => analysis_title(icon::BRAIN,         "BCI"),
            Pane::Recipe(_)      => analysis_title(icon::FLASK,         "Recipe"),
            #[cfg(feature = "onnx")]
            Pane::Infer(v) => {
                if v.job.is_some() {
                    let lbl = match v.progress() {
                        Some((d, t)) if t > 0 => format!("Model · {}%", (d * 100) / t),
                        _ => format!("Model · {}…", v.phase().map_or("running", super::infer_view::Phase::verb)),
                    };
                    analysis_title(icon::CPU, &lbl)
                } else {
                    analysis_title(icon::CPU, "Model")
                }
            }
            #[cfg(feature = "onnx")]
            Pane::ModelLibrary(_) => {
                if let Some(pct) = super::model_library::active_install_pct() {
                    format!("{} Models · {pct}%", icon::STACK).into()
                } else {
                    format!("{} Models", icon::STACK).into()
                }
            }
            #[cfg(feature = "onnx")]
            Pane::BatchInfer(v) => {
                if let Some(pct) = v.active_pct() {
                    format!("{} Batch · {pct}%", icon::FOLDERS).into()
                } else {
                    format!("{} Batch", icon::FOLDERS).into()
                }
            }
            #[cfg(not(feature = "onnx"))]
            Pane::ModelsPreview(_) => format!("{} AI Models", icon::CPU).into(),
            #[cfg(not(feature = "onnx"))]
            Pane::ScriptPreview(_) => format!("{} Script", icon::CODE).into(),
            #[cfg(feature = "onnx")]
            Pane::Script(v) => {
                if let Some(pct) = v.active_pct() {
                    format!("{} Script · {pct}%", icon::CODE).into()
                } else if v.is_dirty() {
                    format!("{} * Script", icon::CODE).into()
                } else {
                    format!("{} Script", icon::CODE).into()
                }
            }
        }
    }

    /// Every pane can be closed individually via its tab's ✕.  Closing the last
    /// pane of a file just hides it from the plot area; the document stays open in
    /// the sidebar and can be reopened from there.  egui_tiles removes the tile
    /// itself (default `on_tab_close`); `reconcile_focus` fixes focus next.
    fn is_tab_closable(
        &self,
        _tiles:   &egui_tiles::Tiles<Pane>,
        _tile_id: egui_tiles::TileId,
    ) -> bool {
        true
    }

    fn simplification_options(&self) -> egui_tiles::SimplificationOptions {
        egui_tiles::SimplificationOptions {
            all_panes_must_have_tabs: true,
            prune_empty_tabs: true,
            prune_empty_containers: true,
            ..egui_tiles::SimplificationOptions::OFF
        }
    }
}

/// Draw the topomap pane: a control bar (scalar mode / band), then resolve each
/// channel to its 10-20 position, compute its scalar, and render the interpolated
/// scalp map with contours + electrode selection.  Returns whether the map body
/// was clicked (so the tile focuses).
fn render_topo(ui: &mut egui::Ui, view: &mut TopoView, doc: &Document, input: Option<&AnalysisInput>) -> bool {
    let eeg_mask = doc.display_eeg_mask();
    let has_eeg = eeg_mask.iter().any(|&e| e);

    // ── Control bar: scalar mode, band/scale/scope, labels, and 2D/3D switch ──
    theme::pane_bar_wrapped(ui, |ui| {
        ui.label(egui::RichText::new("Show").small().color(theme::text_muted()));
        egui::ComboBox::from_id_salt(ui.id().with("topo_mode"))
            .selected_text(view.scalar.label())
            .show_ui(ui, |ui| {
                for m in ScalarMode::ALL {
                    ui.selectable_value(&mut view.scalar, m, m.label());
                }
            });
        if view.scalar == ScalarMode::Band {
            egui::ComboBox::from_id_salt(ui.id().with("topo_band"))
                .selected_text(view.band.label())
                .show_ui(ui, |ui| {
                    for b in Band::ALL {
                        ui.selectable_value(&mut view.band, b, b.label());
                    }
                });
            egui::ComboBox::from_id_salt(ui.id().with("topo_bscale"))
                .selected_text(view.band_scale.label())
                .width(78.0)
                .show_ui(ui, |ui| {
                    for sc in super::topo_view::BandScale::ALL {
                        ui.selectable_value(&mut view.band_scale, sc, sc.label());
                    }
                });
        }
        // Scope (whole recording vs current window) — only meaningful for the
        // aggregate modes; an instantaneous voltage is always a cursor snapshot.
        if matches!(view.scalar, ScalarMode::Rms | ScalarMode::Band) {
            egui::ComboBox::from_id_salt(ui.id().with("topo_scope"))
                .selected_text(view.scope.label())
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut view.scope, SpectrumScope::WholeRecording,
                        SpectrumScope::WholeRecording.label());
                    ui.selectable_value(&mut view.scope, SpectrumScope::CurrentView,
                        SpectrumScope::CurrentView.label());
                });
        } else {
            ui.checkbox(&mut view.ac_detrend, "Detrend")
                .on_hover_text("Subtract each channel's window mean to remove raw DC offsets (e.g. unfiltered BioSemi BDF)");
            if let Some(inp) = input {
                theme::bar_divider(ui);
                let hint = if doc.is_live() {
                    format!("t = {:.2} s · live", inp.time)
                } else {
                    format!("t = {:.2} s · hover plot to scrub", inp.time)
                };
                ui.label(egui::RichText::new(hint).small().color(theme::text_faint()));
            }
        }
        theme::bar_divider(ui);
        let mut lbl_on = view.show_labels.unwrap_or(true);
        if ui.checkbox(&mut lbl_on, "Labels")
            .on_hover_text("Show/hide electrode names on the map (hovered & selected electrodes are always labelled)")
            .changed()
        {
            view.show_labels = Some(lbl_on);
        }
        theme::bar_divider(ui);
        let cur_dim = if view.dim == Dim::D2 { 0 } else { 1 };
        if let Some(i) = theme::segmented(ui, &["2D", "3D"], cur_dim) {
            view.dim = if i == 0 { Dim::D2 } else { Dim::D3 };
        }
    });

    let rect = ui.available_rect_before_wrap();
    let resp = ui.interact(rect, ui.id().with("topo_body"), egui::Sense::click_and_drag());

    // A bipolar montage's channels are edges between two electrodes, not single
    // scalp points, so a topomap is ill-defined — say so rather than mislead.
    if doc.edits.montage.as_ref().is_some_and(|m| m.replaces_channels()) {
        note(ui, rect, "Topomap is unavailable for a bipolar montage");
        return resp.clicked();
    }

    // Resolve a channel name to a scalp position: prefer the dataset's measured
    // electrodes (BIDS electrodes.tsv), else the idealised 10-20 table.
    let resolve = |name: &str| {
        doc.electrodes.as_ref()
            .and_then(|m| m.get(&crate::topo::match_key(name)).copied())
            .or_else(|| crate::topo::lookup(name))
    };
    let label_of = |name: &str| crate::topo::canonical(name).unwrap_or(name).to_string();

    let band_val = |psd: &Psd, band: Band, scale: super::topo_view::BandScale| -> f32 {
        let (lo, hi) = band.range();
        let p = psd.band_power(lo, hi).max(0.0);
        match scale {
            super::topo_view::BandScale::AmplitudeUv => p.sqrt() as f32,
            super::topo_view::BandScale::PowerDb     => (10.0 * p.max(1e-12).log10()) as f32,
            super::topo_view::BandScale::RelativePct => {
                let tot = psd.band_power(1.0, 45.0).max(1e-12);
                ((100.0 * p / tot).clamp(0.0, 100.0)) as f32
            }
        }
    };

    let live_band = doc.is_live() && view.scalar == ScalarMode::Band;
    let whole = matches!(view.scalar, ScalarMode::Rms | ScalarMode::Band)
        && view.scope == SpectrumScope::WholeRecording;

    // One placed electrode per positioned scalp-EEG channel, carrying the chosen scalar.
    let (placed, unplaced): (Vec<(usize, crate::topo::Electrode, f32, String)>, usize) = if live_band {
        if doc.live_psd.is_empty() {
            ui::loading::Busy::new("Measuring live band power").centered(ui, rect);
            return resp.clicked();
        }
        let names = doc.source.as_ref().map(|s| s.channel_names().to_vec()).unwrap_or_default();
        let src_eeg = doc.eeg_mask(&names);
        let src_has_eeg = src_eeg.iter().any(|&e| e);
        let mut placed = Vec::new();
        let mut unplaced = 0usize;
        for (i, psd) in doc.live_psd.iter().enumerate() {
            if src_has_eeg && !src_eeg.get(i).copied().unwrap_or(false) { continue; }
            let Some(name) = names.get(i) else { continue };
            let Some(e) = resolve(name) else { unplaced += 1; continue };
            let value = band_val(psd, view.band, view.band_scale);
            placed.push((i, e, value, label_of(name)));
        }
        (placed, unplaced)
    } else if whole {
        let Some(spec) = doc.topo_psd.value.as_ref() else {
            ui::loading::Busy::new("Computing whole-recording map").centered(ui, rect);
            return resp.clicked();
        };
        let mut placed = Vec::new();
        let mut unplaced = 0usize;
        for (i, (name, psd)) in spec.channels.iter().enumerate() {
            if has_eeg && !eeg_mask.get(i).copied().unwrap_or(false) { continue; }
            let Some(e) = resolve(name) else { unplaced += 1; continue };
            let value = match view.scalar {
                ScalarMode::Band => band_val(psd, view.band, view.band_scale),
                _ => psd.band_power(0.0, f64::INFINITY).max(0.0).sqrt() as f32,
            };
            placed.push((i, e, value, label_of(name)));
        }
        (placed, unplaced)
    } else {
        let Some(input) = input else {
            note(ui, rect, "No decoded data yet — open this file in a plot pane");
            return resp.clicked();
        };
        let cache = &input.cache;
        if view.scalar == ScalarMode::Band && enveloped(cache) {
            note(ui, rect, "Zoom in on the plot to compute band power");
            return resp.clicked();
        }
        let mut placed = Vec::new();
        let mut unplaced = 0usize;
        for (i, name) in cache.channel_names.iter().enumerate() {
            if has_eeg && eeg_mask.len() == cache.channel_names.len() && !eeg_mask[i] { continue; }
            let Some(e) = resolve(name) else { unplaced += 1; continue };
            let value = match view.scalar {
                ScalarMode::Instant => {
                    let v = cache.value_at(i, input.time).unwrap_or(0.0);
                    if view.ac_detrend {
                        let tr = cache.trace(i).unwrap_or(&[]);
                        let mean = if tr.is_empty() {
                            0.0
                        } else {
                            tr.iter().map(|&x| x as f64).sum::<f64>() / tr.len() as f64
                        };
                        (v - mean) as f32
                    } else {
                        v as f32
                    }
                }
                ScalarMode::Rms  => rms(cache.trace(i).unwrap_or(&[])),
                ScalarMode::Band => {
                    let tr = cache.trace(i).unwrap_or(&[]);
                    let nperseg = dsp::default_nperseg_for_fs(tr.len(), cache.sfreq as f64, 4.0);
                    if nperseg == 0 {
                        0.0
                    } else {
                        let psd = dsp::welch(&crate::data::stats::to_f64(tr), cache.sfreq as f64, nperseg, nperseg / 2);
                        band_val(&psd, view.band, view.band_scale)
                    }
                }
            };
            placed.push((i, e, value, label_of(name)));
        }
        (placed, unplaced)
    };

    // Auto-hide dense-cap labels (> 32 electrodes) until the user toggles Labels.
    if view.show_labels.is_none() && !placed.is_empty() {
        view.show_labels = Some(placed.len() <= 32);
    }
    let show_labels = view.show_labels.unwrap_or(true);

    let signed = view.scalar.signed();
    let free_min = view.scalar == ScalarMode::Band && view.band_scale == super::topo_view::BandScale::PowerDb;
    let csd = doc.is_csd_active();
    let unit = match view.scalar {
        ScalarMode::Band => match view.band_scale {
            super::topo_view::BandScale::AmplitudeUv => if csd { "µV/m²" } else { "µV" },
            super::topo_view::BandScale::PowerDb     => if csd { "dB (µV/m²)²" } else { "dB µV²" },
            super::topo_view::BandScale::RelativePct => "%",
        },
        _ => if csd { "µV/m²" } else { "µV" },
    };

    // High-DC advisory banner in Instant mode when unfiltered BioSemi offsets dwarf AC.
    let high_dc = view.scalar == ScalarMode::Instant && !view.ac_detrend && !placed.is_empty() && {
        let mut mags: Vec<f32> = placed.iter().map(|(_, _, v, _)| v.abs()).collect();
        let mid = mags.len() / 2;
        let (_, &mut med, _) = mags.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
        med > 1000.0
    };

    let hit = match view.dim {
        Dim::D2 => {
            let markers: Vec<ui::topomap::Marker> = placed.iter()
                .map(|(ch, e, v, l)| ui::topomap::Marker { ch: *ch, pos: e.pos2, value: *v, label: l.clone() })
                .collect();
            let hover_pos = resp.hover_pos();
            let click_pos = resp.clicked().then(|| resp.interact_pointer_pos()).flatten();
            ui::topomap::draw(
                ui, &markers, unplaced, signed, free_min, show_labels,
                view.selected, hover_pos, click_pos, unit,
            )
        }
        Dim::D3 => {
            if view.spin {
                view.cam.az += 0.012;
                ui.ctx().request_repaint();
            }
            let markers: Vec<ui::topo3d::Marker3> = placed.iter()
                .map(|(ch, e, v, l)| ui::topo3d::Marker3 { ch: *ch, pos3: e.pos3, value: *v, label: l.clone() })
                .collect();
            ui::topo3d::show(
                ui, rect, &resp, &markers, signed, free_min, show_labels,
                view.selected, &mut view.cam, unit,
            )
        }
    };
    if high_dc {
        ui.painter_at(rect).text(
            egui::pos2(rect.center().x, rect.top() + 10.0),
            egui::Align2::CENTER_TOP,
            "High DC offset (> 1 mV) · enable Detrend or apply a High-Pass filter",
            egui::FontId::proportional(theme::text::SMALL),
            theme::warn(),
        );
    }
    // Click an electrode to select it (readout); click empty space clears it.
    if resp.clicked() {
        view.selected = hit;
    }

    // ── Floating head-view controls (3D only — the 2D disc has no camera) ─────
    let mut nav_used = false;
    if view.dim == Dim::D3 {
        nav_used = ui::paneoverlay::bar(ui, rect, ui.id().with("toponav"), |ui| {
            let mut hit = false;
            if ui
                .add(egui::Button::new(icon::ARROWS_CLOCKWISE).frame(false).selected(view.spin))
                .on_hover_text("Auto-rotate the head")
                .clicked()
            {
                view.spin = !view.spin;
                hit = true;
            }
            if ui::paneoverlay::tool(ui, icon::CROSSHAIR, "Recenter the head view").clicked() {
                view.cam = crate::ui::topo3d::Camera::default();
                view.spin = false;
                hit = true;
            }
            hit
        });
    }
    resp.clicked() || resp.dragged() || nav_used
}

/// Draw the spectrum pane: a control bar (data scope / power scale / band shading
/// / frequency range), then draw the PSD line-plot — either the stable
/// whole-recording estimate (cached on the document) or the current view's window.
/// Returns whether the body was interacted with (so the tile focuses).
fn render_spectrum(
    ui:    &mut egui::Ui,
    view:  &mut SpectrumView,
    doc:   &Document,
    input: Option<&AnalysisInput>,
) -> bool {
    // ── Control bar (framed strip, responsive 1-row wide / 2-row split so
    //    nothing ever clips or overflows the pane boundary) ──────────────────
    let names = doc.display_channel_names();
    let eeg_mask = doc.display_eeg_mask();
    let has_eeg = eeg_mask.iter().any(|&e| e);
    let has_non_eeg = eeg_mask.iter().any(|&e| !e);
    let mixed_modalities = has_eeg && has_non_eeg;
    view.selected_channels.retain(|&i| i < names.len());
    theme::pane_bar(ui, |ui| {
        let wide = ui.available_width() >= 960.0;
        let row1 = |ui: &mut egui::Ui, view: &mut SpectrumView| {
            egui::ComboBox::from_id_salt(ui.id().with("spec_scope"))
                .selected_text(view.scope.label())
                .show_ui(ui, |ui| {
                    if doc.is_live() {
                        ui.selectable_value(&mut view.scope, SpectrumScope::LiveRolling,
                            SpectrumScope::LiveRolling.label());
                    }
                    ui.selectable_value(&mut view.scope, SpectrumScope::WholeRecording,
                        SpectrumScope::WholeRecording.label());
                    if !doc.is_live() {
                        ui.selectable_value(&mut view.scope, SpectrumScope::CurrentView,
                            SpectrumScope::CurrentView.label());
                    }
                });
            egui::ComboBox::from_id_salt(ui.id().with("spec_method"))
                .selected_text(view.method.label())
                .show_ui(ui, |ui| {
                    use crate::dsp::SpectrumMethod;
                    ui.selectable_value(&mut view.method, SpectrumMethod::Welch,      SpectrumMethod::Welch.label());
                    ui.selectable_value(&mut view.method, SpectrumMethod::Multitaper, SpectrumMethod::Multitaper.label());
                    ui.selectable_value(&mut view.method, SpectrumMethod::Raw,        SpectrumMethod::Raw.label());
                });
            theme::bar_divider(ui);
            ui.label(egui::RichText::new("Channels").small().color(theme::text_muted()));
            let cur_ch = match view.selected_channels.as_slice() {
                [] if mixed_modalities && view.eeg_only => "EEG".to_string(),
                [] => "All".to_string(),
                [i] => names.get(*i).cloned().unwrap_or_else(|| "1 ch".into()),
                many => format!("{} ch", many.len()),
            };
            ui.menu_button(format!("{cur_ch}  {}", icon::CARET_DOWN), |ui| {
                if mixed_modalities {
                    if ui.selectable_label(view.selected_channels.is_empty() && view.eeg_only, "EEG only").clicked() {
                        view.selected_channels.clear();
                        view.eeg_only = true;
                    }
                    if ui.selectable_label(view.selected_channels.is_empty() && !view.eeg_only, "All channels").clicked() {
                        view.selected_channels.clear();
                        view.eeg_only = false;
                    }
                } else if ui.selectable_label(view.selected_channels.is_empty(), "All").clicked() {
                    view.selected_channels.clear();
                }
                ui.separator();
                egui::ScrollArea::vertical().max_height(260.0).show(ui, |ui| {
                    for (i, n) in names.iter().enumerate() {
                        let mut on = view.selected_channels.contains(&i);
                        if ui.checkbox(&mut on, n).changed() {
                            if on {
                                if !view.selected_channels.contains(&i) {
                                    view.selected_channels.push(i);
                                    view.selected_channels.sort_unstable();
                                }
                            } else {
                                view.selected_channels.retain(|&x| x != i);
                            }
                        }
                    }
                });
            });
            theme::bar_divider(ui);
            egui::ComboBox::from_id_salt(ui.id().with("spec_fmax"))
                .selected_text(format!("0–{:.0} Hz", view.fmax))
                .width(86.0)
                .show_ui(ui, |ui| {
                    for f in SpectrumView::FMAX_CHOICES {
                        ui.selectable_value(&mut view.fmax, f, format!("0–{f:.0} Hz"));
                    }
                });
        };
        let row2 = |ui: &mut egui::Ui, view: &mut SpectrumView| {
            ui.label(egui::RichText::new("Power").small().color(theme::text_muted()));
            if let Some(i) = theme::segmented(ui, &["dB", "Linear"], if view.log_y { 0 } else { 1 }) {
                view.log_y = i == 0;
            }
            theme::bar_divider(ui);
            ui.label(egui::RichText::new("Freq").small().color(theme::text_muted()));
            if let Some(i) = theme::segmented(ui, &["Lin", "Log"], if view.log_x { 1 } else { 0 }) {
                view.log_x = i == 1;
            }
            theme::bar_divider(ui);
            ui.checkbox(&mut view.show_bands, "Bands");
            ui.checkbox(&mut view.show_specparam, "1/f Fit")
                .on_hover_text("FOOOF / specparam: separate 1/f aperiodic background from oscillatory peaks");
            ui.checkbox(&mut view.show_legend, "Legend")
                .on_hover_text("Show/hide scrollable channel legend beside the plot");
        };
        if wide {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(theme::space::MD, theme::space::GAP);
                row1(ui, view);
                theme::bar_divider(ui);
                row2(ui, view);
            });
        } else {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(theme::space::MD, theme::space::GAP);
                row1(ui, view);
            });
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(theme::space::MD, theme::space::GAP);
                row2(ui, view);
            });
        }
    });

    // A one-shot toolbar zoom/pan/fit command, applied to the plot this frame.
    let nav = view.pending_nav.take();
    let rect = ui.available_rect_before_wrap();

    match view.scope {
        // ── Whole recording: the cached, background-built PSD ─────────────────
        SpectrumScope::WholeRecording => {
            let Some(spec) = doc.spectrum.value.as_ref().filter(|s| s.method == view.method) else {
                return ui::loading::Busy::new("Computing whole-recording spectrum").centered_focus(ui, rect);
            };
            if spec.channels.is_empty() {
                return note_focus(ui, rect, "Recording too short for a spectrum");
            }
            let curves: Vec<ui::spectrum::Curve> = spec.channels.iter().enumerate()
                .map(|(i, (name, psd))| ui::spectrum::Curve {
                    ch: i, label: name, color: ui::spectrum::curve_color(i), psd,
                })
                .collect();
            finish_spectrum(ui, view, rect, &curves, &eeg_mask, nav, doc.is_csd_active())
        }
        // ── Current view: PSD of just the visible window (needs true samples) ──
        SpectrumScope::CurrentView => {
            let Some(input) = input else {
                return note_focus(ui, rect, "No decoded data yet — open this file in a plot pane");
            };
            let cache = &input.cache;
            if enveloped(cache) {
                return note_focus(ui, rect, "Zoom in on the plot to compute the spectrum");
            }
            let fs = cache.sfreq as f64;
            let raw = view.method == dsp::SpectrumMethod::Raw;
            let nperseg = dsp::default_nperseg_for_fs(cache.n_points(), fs, 4.0);
            // Welch needs a valid segment; raw just FFTs the whole window (≥ 8 samples).
            if if raw { cache.n_points() < 8 } else { nperseg == 0 } {
                return note_focus(ui, rect, "Window too short for a spectrum — zoom in a little");
            }
            // Projected (visible / renamed) channels, mirroring the plot's channel map;
            // one spectrum each (Welch, Multitaper, or raw magnitude), computed in parallel.
            let mt_tapers = (view.method == dsp::SpectrumMethod::Multitaper && nperseg >= 8)
                .then(|| dsp::DpssTapers::new(
                    nperseg,
                    dsp::DEFAULT_NW.min(nperseg as f64 * 0.45),
                    None,
                ))
                .flatten();
            let proj = doc.edits.channel_projection(&cache.channel_names);
            let psds: Vec<(usize, String, Psd)> = proj.par_iter().map(|(src, name)| {
                let psd = cache.trace(*src).map(|t| {
                    let sig = crate::data::stats::to_f64(t);
                    match view.method {
                        dsp::SpectrumMethod::Raw =>
                            dsp::magnitude_spectrum(&sig, fs),
                        dsp::SpectrumMethod::Welch =>
                            dsp::welch(&sig, fs, nperseg, nperseg / 2),
                        dsp::SpectrumMethod::Multitaper =>
                            mt_tapers.as_ref().map(|tp| tp.psd_segmented(
                                &sig, fs, nperseg / 2, dsp::MultitaperWeighting::Adaptive,
                            )).unwrap_or(Psd { freqs: Vec::new(), psd: Vec::new() }),
                    }
                }).unwrap_or(Psd { freqs: Vec::new(), psd: Vec::new() });
                (*src, name.clone(), psd)
            }).collect();
            let curves: Vec<ui::spectrum::Curve> = psds.iter().enumerate()
                .map(|(i, (src, name, psd))| ui::spectrum::Curve {
                    ch: *src, label: name, color: ui::spectrum::curve_color(i), psd,
                })
                .collect();
            finish_spectrum(ui, view, rect, &curves, &eeg_mask, nav, doc.is_csd_active())
        }
        // ── Live rolling: the recent-window spectrum refreshed on the document ──
        SpectrumScope::LiveRolling => {
            if !doc.is_live() {
                return note_focus(ui, rect, "Not a live recording — pick another scope");
            }
            if doc.live_spectrum.is_empty() {
                return ui::loading::Busy::new("Waiting for live data").centered_focus(ui, rect);
            }
            let curves: Vec<ui::spectrum::Curve> = doc.live_spectrum.iter().enumerate()
                .map(|(i, (name, psd))| ui::spectrum::Curve {
                    ch: i, label: name, color: ui::spectrum::curve_color(i), psd,
                })
                .collect();
            finish_spectrum(ui, view, rect, &curves, &eeg_mask, nav, doc.is_csd_active())
        }
    }
}

/// Shared tail for both scopes: build the band shading and draw the interactive
/// plot, applying any one-shot button navigation.  Returns whether the plot was
/// interacted with (so the tile focuses) — `egui_plot` owns the mouse
/// zoom/pan/legend/hover gestures itself.
fn finish_spectrum(
    ui:       &mut egui::Ui,
    view:     &mut SpectrumView,
    _rect:    egui::Rect,
    curves:   &[ui::spectrum::Curve],
    eeg_mask: &[bool],
    nav:      Option<ui::plotnav::Nav>,
    csd:      bool,
) -> bool {
    let bands: Vec<ui::spectrum::BandSpan> = if view.show_bands {
        Band::ALL.iter().enumerate().map(|(i, b)| {
            let (lo, hi) = b.range();
            ui::spectrum::BandSpan { label: b.symbol(), lo, hi, color: band_tint(i) }
        }).collect()
    } else {
        Vec::new()
    };

    view.selected_channels.retain(|&i| i < curves.len());
    let has_eeg = eeg_mask.len() == curves.len() && eeg_mask.iter().any(|&e| e);
    let has_non_eeg = eeg_mask.len() == curves.len() && eeg_mask.iter().any(|&e| !e);
    let eeg_scope_active = has_eeg && has_non_eeg && view.eeg_only && view.selected_channels.is_empty();
    let effective_selected: Vec<usize> = if eeg_scope_active {
        eeg_mask.iter().enumerate().filter_map(|(i, &e)| e.then_some(i)).collect()
    } else {
        view.selected_channels.clone()
    };

    // ── Optional FOOOF / specparam 1/f parameterization card + overlay ───────
    let sp_result: Option<dsp::SpecParamResult> = if view.show_specparam {
        if view.fit_channel.is_some_and(|i| i >= curves.len()) {
            view.fit_channel = None;
        }
        let fit_res = if view.method == dsp::SpectrumMethod::Raw {
            None
        } else {
            // Compute a lightweight content hash so hover/pan/zoom reuses the cache.
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            (view.ap_mode as u8).hash(&mut h);
            view.fit_channel.hash(&mut h);
            if view.fit_channel.is_none() {
                effective_selected.hash(&mut h);
            }
            view.fmax.to_bits().hash(&mut h);
            (view.method as u8).hash(&mut h);
            curves.len().hash(&mut h);
            let target_psd_opt = match view.fit_channel {
                Some(i) => curves.get(i).map(|c| {
                    c.psd.freqs.len().hash(&mut h);
                    for v in c.psd.psd.iter().step_by(4) { v.to_bits().hash(&mut h); }
                    Psd { freqs: c.psd.freqs.clone(), psd: c.psd.psd.clone() }
                }),
                None => {
                    let refs: Vec<&Psd> = if effective_selected.is_empty() {
                        curves.iter().map(|c| c.psd).collect()
                    } else {
                        effective_selected.iter().filter_map(|&i| curves.get(i).map(|c| c.psd)).collect()
                    };
                    let mean = if refs.len() == 1 {
                        Some(Psd { freqs: refs[0].freqs.clone(), psd: refs[0].psd.clone() })
                    } else {
                        dsp::specparam::mean_psd(&refs)
                    };
                    if let Some(ref m) = mean {
                        m.freqs.len().hash(&mut h);
                        for v in m.psd.iter().step_by(4) { v.to_bits().hash(&mut h); }
                    }
                    mean
                }
            };
            let sig = h.finish();
            if view.specparam_cache.as_ref().is_none_or(|(s, _)| *s != sig) {
                let cfg = dsp::SpecParamConfig {
                    freq_range:     (1.0, view.fmax.max(5.0)),
                    aperiodic_mode: view.ap_mode,
                    ..dsp::SpecParamConfig::default()
                };
                let fitted = target_psd_opt.as_ref().and_then(|p| dsp::specparam::fit(p, &cfg));
                view.specparam_cache = Some((sig, fitted));
            }
            view.specparam_cache.as_ref().and_then(|(_, r)| r.clone())
        };

        // Clean framed 2-row summary card above the plot with consistent outer clearance.
        theme::pane_card(ui, |ui| {
            // ── Row 1: target + mode + aperiodic metrics + inline curve key
            let card_sz = theme::text::SMALL;
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(theme::space::MD, theme::space::GAP);
                let auto_lbl = if eeg_scope_active {
                    format!("Mean (EEG · {})", effective_selected.len())
                } else {
                    match view.selected_channels.as_slice() {
                        []  => "Mean (all)".to_string(),
                        [i] => curves.get(*i).map(|c| c.label.to_string()).unwrap_or_else(|| "Selected".into()),
                        sel => format!("Selected ({} ch)", sel.len()),
                    }
                };
                let target_lbl = match view.fit_channel.and_then(|i| curves.get(i)) {
                    Some(c) => c.label.to_string(),
                    None    => auto_lbl.clone(),
                };
                ui.label(egui::RichText::new("1/f Fit").size(card_sz).strong().color(theme::text_muted()));
                egui::ComboBox::from_id_salt(ui.id().with("sp_target"))
                    .selected_text(target_lbl)
                    .width(114.0)
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut view.fit_channel, None, format!("Auto · {auto_lbl}"));
                        ui.separator();
                        for (i, c) in curves.iter().enumerate() {
                            ui.selectable_value(&mut view.fit_channel, Some(i), c.label);
                        }
                    });
                let cur_ap = if view.ap_mode == dsp::AperiodicMode::Fixed { 0 } else { 1 };
                if let Some(i) = theme::segmented_tips(
                    ui,
                    &[
                        ("Fixed", "Fixed 1/f power law (no low-frequency bend)"),
                        ("Knee", "1/f power law with a low-frequency knee/roll-off"),
                    ],
                    cur_ap,
                ) {
                    view.ap_mode = if i == 0 { dsp::AperiodicMode::Fixed } else { dsp::AperiodicMode::Knee };
                }

                theme::bar_divider(ui);
                if view.method == dsp::SpectrumMethod::Raw {
                    ui.label(egui::RichText::new("Switch to Welch or Multitaper PSD for 1/f fit")
                        .size(card_sz).color(theme::text_faint()));
                } else if let Some(ref sp) = fit_res {
                    let ap = &sp.aperiodic;
                    let stat = |ui: &mut egui::Ui, lbl: &str, val: String, tip: &str| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = theme::space::SM;
                            ui.label(egui::RichText::new(lbl).size(card_sz).color(theme::text_muted()))
                                .on_hover_text(tip);
                            ui.label(egui::RichText::new(val).size(card_sz).strong().color(theme::text_primary()))
                                .on_hover_text(tip);
                        });
                    };
                    stat(ui, "Exponent", format!("{:.2}", ap.exponent),
                        "Aperiodic 1/f slope (χ): higher values mean a steeper 1/f falloff");
                    ui.label(egui::RichText::new("·").size(card_sz).color(theme::text_faint()));
                    stat(ui, "Offset", format!("{:.2}", ap.offset),
                        "Broadband aperiodic power offset (log10) at 1 Hz");
                    if let Some(fk) = ap.knee_freq_hz() {
                        ui.label(egui::RichText::new("·").size(card_sz).color(theme::text_faint()));
                        stat(ui, "Knee", format!("{fk:.1} Hz"),
                            "Frequency where the aperiodic spectrum bends");
                    }
                    ui.label(egui::RichText::new("·").size(card_sz).color(theme::text_faint()));
                    stat(ui, "R²", format!("{:.3}", sp.r_squared),
                        "Model goodness of fit (1.000 = exact fit)");
                    ui.label(egui::RichText::new("·").size(card_sz).color(theme::text_faint()));
                    stat(ui, "MAE", format!("{:.3}", sp.mae),
                        "Mean absolute error in log10 power units");

                    // Inline mini-key for the two fitted curves.
                    theme::bar_divider(ui);
                    let (r1, _) = ui.allocate_exact_size(egui::vec2(14.0, theme::CONTROL_H), egui::Sense::hover());
                    ui.painter().line_segment(
                        [egui::pos2(r1.left(), r1.center().y), egui::pos2(r1.right(), r1.center().y)],
                        egui::Stroke::new(2.2, theme::text_primary()),
                    );
                    ui.label(egui::RichText::new("Model").size(card_sz).color(theme::text_muted()));

                    let (r2, _) = ui.allocate_exact_size(egui::vec2(14.0, theme::CONTROL_H), egui::Sense::hover());
                    let cy = r2.center().y;
                    ui.painter().line_segment(
                        [egui::pos2(r2.left(), cy), egui::pos2(r2.left() + 5.0, cy)],
                        egui::Stroke::new(2.2, theme::warn()),
                    );
                    ui.painter().line_segment(
                        [egui::pos2(r2.left() + 9.0, cy), egui::pos2(r2.right(), cy)],
                        egui::Stroke::new(2.2, theme::warn()),
                    );
                    ui.label(egui::RichText::new("1/f").size(card_sz).color(theme::text_muted()));
                } else {
                    ui.label(egui::RichText::new("Too few frequency bins in 1–fmax Hz")
                        .size(card_sz).color(theme::text_faint()));
                }
            });

            // ── Row 2: Oscillatory peaks as uniform non-breaking pills ───────
            if let Some(ref sp) = fit_res {
                ui.add_space(theme::space::XS);
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(theme::space::GAP, theme::space::GAP);
                    ui.label(egui::RichText::new("Peaks").size(card_sz).color(theme::text_muted()));
                    if sp.peaks.is_empty() {
                        ui.label(egui::RichText::new("None detected above 1/f background")
                            .size(card_sz).color(theme::text_faint()));
                    } else {
                        for pk in &sp.peaks {
                            let cf = format!("{:.1} Hz", pk.cf_hz);
                            let pw = format!("+{:.1} dB", pk.pw_db());
                            theme::chip_kv(ui, &cf, theme::warn(), &pw, theme::text_muted())
                                .on_hover_text(format!(
                                    "Oscillatory peak\nCenter: {:.2} Hz\nPower above 1/f: +{:.2} dB\nBandwidth (2σ): {:.2} Hz (FWHM: {:.2} Hz)",
                                    pk.cf_hz, pk.pw_db(), pk.bw_hz, pk.bw_hz * 1.17741
                                ));
                        }
                    }
                });
            }
        });
        fit_res
    } else {
        None
    };

    let result = ui::spectrum::draw(
        ui, curves, &bands, view.method, view.log_y, view.log_x, view.fmax, nav, csd,
        &effective_selected, view.show_legend, sp_result.as_ref(),
    );
    if let Some(action) = result.clicked {
        match action {
            None => {
                view.selected_channels.clear();
                if eeg_scope_active {
                    view.eeg_only = false;
                }
            }
            Some(i) => {
                if let Some(pos) = view.selected_channels.iter().position(|&x| x == i) {
                    view.selected_channels.remove(pos);
                } else {
                    view.selected_channels.push(i);
                    view.selected_channels.sort_unstable();
                }
            }
        }
    }
    let resp = result.response;
    // Floating zoom/pan/fit overlay anchored to the plot rect (stays clear of
    // the scrollable side legend when Legend is enabled).
    let nav_used = analysis_nav_overlay(
        ui, resp.rect, ui.id().with("specnav"), &mut view.pending_nav, false);
    resp.clicked() || resp.dragged() || nav_used || result.clicked.is_some()
}

/// Draw the spectrogram pane: a control bar (channel / power scale / frequency
/// range), then the cached time×frequency heat-map for the selected channel.  The
/// grid itself is built in the background (`Document::ensure_spectrogram`); here we
/// turn it into a texture (rebuilt only when the data or display options change)
/// and draw it interactively.  Returns whether the body was interacted with.
fn render_spectrogram(ui: &mut egui::Ui, view: &mut SpectrogramView, doc: &Document) -> bool {
    let names = doc.display_channel_names();
    if !names.is_empty() && view.channel >= names.len() {
        view.channel = 0;
    }

    // ── Control bar ───────────────────────────────────────────────────────────
    theme::pane_bar_wrapped(ui, |ui| {
        ui.label(egui::RichText::new("Channel").small().color(theme::text_muted()));
        let cur = names.get(view.channel).cloned().unwrap_or_else(|| "—".into());
        egui::ComboBox::from_id_salt(ui.id().with("spectro_ch"))
            .selected_text(cur)
            .show_ui(ui, |ui| {
                for (i, n) in names.iter().enumerate() {
                    ui.selectable_value(&mut view.channel, i, n);
                }
            });
        theme::bar_divider(ui);
        egui::ComboBox::from_id_salt(ui.id().with("spectro_method"))
            .selected_text(view.method.label())
            .show_ui(ui, |ui| {
                use super::SpectrogramMethod;
                ui.selectable_value(&mut view.method, SpectrogramMethod::Multitaper, SpectrogramMethod::Multitaper.label());
                ui.selectable_value(&mut view.method, SpectrogramMethod::Superlet,   SpectrogramMethod::Superlet.label());
                ui.selectable_value(&mut view.method, SpectrogramMethod::Welch,      SpectrogramMethod::Welch.label());
            });
        if view.method != super::SpectrogramMethod::Superlet {
            ui.label(egui::RichText::new("Win").small().color(theme::text_muted()));
            egui::ComboBox::from_id_salt(ui.id().with("spectro_win"))
                .selected_text(format!("{:.0} s", view.win_s))
                .width(58.0)
                .show_ui(ui, |ui| {
                    for w in SpectrogramView::WIN_CHOICES {
                        ui.selectable_value(&mut view.win_s, w, format!("{w:.0} s"));
                    }
                });
        }
        theme::bar_divider(ui);
        ui.label(egui::RichText::new("Power").small().color(theme::text_muted()));
        if let Some(i) = theme::segmented(ui, &["dB", "Linear"], if view.log { 0 } else { 1 }) {
            view.log = i == 0;
        }
        theme::bar_divider(ui);
        egui::ComboBox::from_id_salt(ui.id().with("spectro_fmax"))
            .selected_text(format!("0–{:.0} Hz", view.fmax))
            .width(86.0)
            .show_ui(ui, |ui| {
                for f in SpectrogramView::FMAX_CHOICES {
                    ui.selectable_value(&mut view.fmax, f, format!("0–{f:.0} Hz"));
                }
            });
    });

    let nav = view.pending_nav.take();
    let rect = ui.available_rect_before_wrap();

    // Data must exist and match the selected channel + method + window.
    let Some(data) = doc.spectrogram.value.as_ref().filter(|d| {
        d.channel == view.channel
            && d.method == view.method
            && (d.method == super::SpectrogramMethod::Superlet || (d.win_s - view.win_s.min(d.duration_s)).abs() < 0.05)
    }) else {
        return ui::loading::Busy::new("Computing spectrogram").centered_focus(ui, rect);
    };
    if data.n_time == 0 || data.n_freq == 0 {
        return note_focus(ui, rect, "Recording too short for a spectrogram");
    }

    // Rebuild the texture only when the grid or a colour-affecting option changes.
    let sig = (
        std::sync::Arc::as_ptr(data) as usize,
        view.channel,
        view.log,
        view.fmax.to_bits(),
    );
    if view.tex_for != Some(sig) {
        let (img, vmin, vmax, f_lo, f_hi) = ui::spectrogram::build_image(
            &data.power, data.n_time, data.n_freq, &data.freqs, view.fmax, view.log);
        view.texture = Some(ui.ctx().load_texture(
            "spectrogram", img, egui::TextureOptions::LINEAR));
        view.tex_for = Some(sig);
        view.tex_range = (vmin, vmax);
        view.tex_freq_range = (f_lo, f_hi);
    }

    let Some(tex) = view.texture.as_ref() else {
        return note_focus(ui, rect, "Preparing spectrogram…");
    };
    let (vmin, vmax) = view.tex_range;
    let (f_lo, f_hi) = view.tex_freq_range;
    let is_superlet = data.method == super::SpectrogramMethod::Superlet;
    let resp = ui::spectrogram::draw(
        ui, tex, &data.power, data.n_time, data.n_freq, &data.freqs,
        data.duration_s, f_lo, f_hi, vmin, vmax, view.log, nav, doc.is_csd_active(), is_superlet,
    );
    // Floating zoom/pan/fit overlay (time axis).
    let nav_used = analysis_nav_overlay(
        ui, rect, ui.id().with("spectronav"), &mut view.pending_nav, true);
    resp.clicked() || resp.dragged() || nav_used
}

/// Draw the ERP pane: a control bar (event / highlighted channel / GFP), then the
/// averaged evoked-response butterfly for the selected event.  The averaging is
/// done in the background (`Document::ensure_erp`) and cached on the document;
/// here we pick the event, build the plot series, and draw interactively.
/// Returns whether the body was interacted with (so the tile focuses).
fn render_erp(ui: &mut egui::Ui, view: &mut ErpView, doc: &Document) -> bool {
    // Distinct event labels with counts, most frequent first (the picker order).
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for a in &doc.edits.annotations {
        *counts.entry(a.text.as_str()).or_default() += 1;
    }
    let rect0 = ui.available_rect_before_wrap();
    if counts.is_empty() {
        return note_focus(ui, rect0, "No events in this file to average");
    }
    let mut labels: Vec<(String, usize)> = counts.into_iter()
        .map(|(k, v)| (k.to_string(), v)).collect();
    labels.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    // Default the selection to the most frequent event the first time round.
    if view.event.is_none() {
        view.event = labels.first().map(|(l, _)| l.clone());
    }
    // Keep comparison event valid and distinct from the primary event.
    if let Some(ref cmp) = view.compare_event {
        let valid = labels.iter().any(|(l, _)| l == cmp) && view.event.as_deref() != Some(cmp.as_str());
        if !valid {
            view.compare_event = None;
        }
    }

    let names = doc.display_channel_names();
    let eeg_mask = doc.display_eeg_mask();
    let has_eeg = eeg_mask.iter().any(|&e| e);
    let has_non_eeg = eeg_mask.iter().any(|&e| !e);
    let mixed_modalities = has_eeg && has_non_eeg;
    let eeg_only_snap = view.eeg_only;
    let active_ch_snap = |i: usize| -> bool {
        !(mixed_modalities && eeg_only_snap) || eeg_mask.get(i).copied().unwrap_or(true)
    };
    view.selected_channels.retain(|&i| i < names.len() && active_ch_snap(i));

    // Ready ERP data matching ALL active parameters (prevents stale data while
    // dragging window/baseline or switching comparison event).
    let selected = view.event.clone().unwrap_or_default();
    let ready_data = doc.erp.value.as_ref().filter(|d| {
        d.event == selected
            && d.compare_event == view.compare_event
            && (d.pre_s - view.pre_s).abs() < 1e-6
            && (d.post_s - view.post_s).abs() < 1e-6
            && d.baseline == view.baseline
            && d.autoreject == view.autoreject
    });

    let is_bipolar = doc.edits.montage.as_ref().is_some_and(|m| m.replaces_channels());

    // ── Control bar (Row 1: event / compare / channels / autoreject / epochs;
    //    Row 2: epoch window / baseline / display options)
    theme::pane_bar(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(theme::space::MD, theme::space::GAP);
            ui.label(egui::RichText::new("Event").small().color(theme::text_muted()));
            let cur = view.event.clone().unwrap_or_else(|| "—".into());
            egui::ComboBox::from_id_salt(ui.id().with("erp_event"))
                .selected_text(cur)
                .width(92.0)
                .show_ui(ui, |ui| {
                    for (l, c) in &labels {
                        let sel = view.event.as_deref() == Some(l.as_str());
                        if ui.selectable_label(sel, format!("{l}  ({c})")).clicked() {
                            view.event = Some(l.clone());
                            if view.compare_event.as_deref() == Some(l.as_str()) {
                                view.compare_event = None;
                            }
                        }
                    }
                });

            if labels.len() >= 2 {
                ui.label(egui::RichText::new("vs").small().color(theme::text_faint()));
                let cur_cmp = view.compare_event.clone().unwrap_or_else(|| "None".into());
                egui::ComboBox::from_id_salt(ui.id().with("erp_compare"))
                    .selected_text(cur_cmp)
                    .width(92.0)
                    .show_ui(ui, |ui| {
                        if ui.selectable_label(view.compare_event.is_none(), "None").clicked() {
                            view.compare_event = None;
                        }
                        for (l, c) in &labels {
                            if view.event.as_deref() == Some(l.as_str()) { continue; }
                            let sel = view.compare_event.as_deref() == Some(l.as_str());
                            if ui.selectable_label(sel, format!("{l}  ({c})")).clicked() {
                                view.compare_event = Some(l.clone());
                            }
                        }
                    });
                if view.compare_event.is_some() {
                    let cur_mode = if view.compare_mode == CompareMode::Overlay { 0 } else { 1 };
                    if let Some(m) = theme::segmented_tips(
                        ui,
                        &[
                            ("Overlay", "Plot Condition A (solid) and Condition B (dashed) together"),
                            ("A − B",   "Plot difference wave (A − B) with combined ±SEM = √(SEM_A² + SEM_B²)"),
                        ],
                        cur_mode,
                    ) {
                        view.compare_mode = if m == 0 { CompareMode::Overlay } else { CompareMode::Difference };
                    }
                }
            }

            theme::bar_divider(ui);
            ui.label(egui::RichText::new("Channels").small().color(theme::text_muted()));
            let cur_ch = match view.selected_channels.as_slice() {
                [] => "All".to_string(),
                [i] => names.get(*i).cloned().unwrap_or_else(|| "1 ch".into()),
                many => format!("{} ch", many.len()),
            };
            ui.menu_button(format!("{cur_ch}  {}", icon::CARET_DOWN), |ui| {
                if ui.selectable_label(view.selected_channels.is_empty(), "All").clicked() {
                    view.selected_channels.clear();
                }
                ui.separator();
                egui::ScrollArea::vertical().max_height(260.0).show(ui, |ui| {
                    for (i, n) in names.iter().enumerate() {
                        if !active_ch_snap(i) { continue; }
                        let mut on = view.selected_channels.contains(&i);
                        if ui.checkbox(&mut on, n).changed() {
                            if on {
                                if !view.selected_channels.contains(&i) {
                                    view.selected_channels.push(i);
                                    view.selected_channels.sort_unstable();
                                }
                            } else {
                                view.selected_channels.retain(|&x| x != i);
                            }
                        }
                    }
                });
            });
            if mixed_modalities {
                if theme::chip_toggle(ui, "EEG", view.eeg_only, None)
                    .on_hover_text("Scope ERP butterfly, GFP, and topomap to scalp EEG channels (excluding EOG/ECG/EAR/EMG)")
                    .clicked()
                {
                    view.eeg_only = !view.eeg_only;
                }
            }

            theme::bar_divider(ui);
            ui.checkbox(&mut view.autoreject, "Autoreject")
                .on_hover_text("Cross-validated EEG epoch rejection & local Perrin spherical-spline sensor repair (Jas et al. 2017)");

            if let Some(data) = ready_data {
                theme::bar_divider(ui);
                let mut detail = vec![format!("{}: {} averaged", data.event, data.erp.n_epochs)];
                let mut val_parts = vec![format!("{}", data.erp.n_epochs)];
                if data.n_repaired > 0 {
                    val_parts.push(format!("{} rep", data.n_repaired));
                    detail.push(format!("  {} locally repaired by Autoreject", data.n_repaired));
                }
                if data.n_ar_dropped > 0 {
                    val_parts.push(format!("{} rej", data.n_ar_dropped));
                    detail.push(format!("  {} rejected by Autoreject", data.n_ar_dropped));
                }
                if data.n_dropped > 0 {
                    val_parts.push(format!("{} OOB", data.n_dropped));
                    detail.push(format!("  {} out-of-bounds", data.n_dropped));
                }
                if let Some(ref st) = data.ar_stats {
                    if st.skipped_too_few {
                        detail.push("  Autoreject skipped (< 4 epochs)".into());
                    } else {
                        let tau_str = st.median_tau_uv
                            .map(|t| format!(" · median τ = {t:.0} µV"))
                            .unwrap_or_default();
                        detail.push(format!(
                            "  Autoreject: ρ* = {} ch/ep · κ* = {:.0}%{tau_str} · {} ch·ep repaired",
                            st.rho, st.kappa * 100.0, st.repaired_channels,
                        ));
                    }
                }
                if let (Some(cmp_ev), Some(erp_b)) = (data.compare_event.as_deref(), data.erp_b.as_ref()) {
                    val_parts.push(format!("vs {}", erp_b.n_epochs));
                    detail.push(format!("{cmp_ev}: {} averaged ({} rep · {} rej · {} OOB)",
                        erp_b.n_epochs, data.n_repaired_b, data.n_ar_dropped_b, data.n_dropped_b));
                    if let Some(ref st) = data.ar_stats_b {
                        if st.skipped_too_few {
                            detail.push("  Autoreject skipped (< 4 epochs)".into());
                        } else {
                            let tau_str = st.median_tau_uv
                                .map(|t| format!(" · median τ = {t:.0} µV"))
                                .unwrap_or_default();
                            detail.push(format!(
                                "  Autoreject: ρ* = {} ch/ep · κ* = {:.0}%{tau_str} · {} ch·ep repaired",
                                st.rho, st.kappa * 100.0, st.repaired_channels,
                            ));
                        }
                    }
                }
                theme::chip_kv(
                    ui,
                    "Epochs",
                    theme::text_muted(),
                    &val_parts.join(" · "),
                    theme::text_primary(),
                )
                .on_hover_text(detail.join("\n"));

                if data.ar_stats.as_ref().is_some_and(|s| s.skipped_too_few)
                    || data.ar_stats_b.as_ref().is_some_and(|s| s.skipped_too_few)
                {
                    ui.label(
                        egui::RichText::new("AR needs ≥4 epochs")
                            .small()
                            .color(theme::warn()),
                    );
                }
            }
        });

        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(theme::space::MD, theme::space::GAP);
            ui.label(egui::RichText::new("Window").small().color(theme::text_muted()));
            let mut pre  = view.pre_s;
            let mut post = view.post_s;
            ui.add(egui::DragValue::new(&mut pre)
                .speed(0.02).range(-2.0..=0.0).fixed_decimals(2).suffix(" s"))
                .on_hover_text("Epoch start relative to event onset (s)");
            ui.label(egui::RichText::new("to").small().color(theme::text_faint()));
            ui.add(egui::DragValue::new(&mut post)
                .speed(0.02).range(0.05..=5.0).fixed_decimals(2).suffix(" s"))
                .on_hover_text("Epoch end relative to event onset (s)");
            if post < pre + 0.05 { post = pre + 0.05; }
            view.pre_s  = (pre  * 100.0).round() / 100.0;
            view.post_s = (post * 100.0).round() / 100.0;

            theme::bar_divider(ui);
            let mut bl_on = view.baseline.is_some();
            if ui.checkbox(&mut bl_on, "Baseline")
                .on_hover_text("Subtract each epoch's mean over this baseline span before Autoreject and averaging")
                .changed()
            {
                if bl_on {
                    let (lo, hi) = view.last_baseline;
                    let lo = lo.clamp(view.pre_s, view.post_s);
                    let hi = hi.clamp(lo, view.post_s);
                    view.baseline = Some((lo, hi));
                } else {
                    if let Some(b) = view.baseline { view.last_baseline = b; }
                    view.baseline = None;
                }
            }
            if let Some((mut lo, mut hi)) = view.baseline {
                lo = lo.clamp(view.pre_s, view.post_s);
                hi = hi.clamp(lo, view.post_s);
                ui.add(egui::DragValue::new(&mut lo)
                    .speed(0.02).range(view.pre_s..=view.post_s).fixed_decimals(2).suffix(" s"))
                    .on_hover_text("Baseline start (s)");
                ui.label(egui::RichText::new("..").small().color(theme::text_faint()));
                ui.add(egui::DragValue::new(&mut hi)
                    .speed(0.02).range(lo..=view.post_s).fixed_decimals(2).suffix(" s"))
                    .on_hover_text("Baseline end (s)");
                lo = (lo * 100.0).round() / 100.0;
                hi = ((hi.max(lo)) * 100.0).round() / 100.0;
                view.baseline      = Some((lo, hi));
                view.last_baseline = (lo, hi);
            }

            theme::bar_divider(ui);
            ui.checkbox(&mut view.show_gfp, "GFP")
                .on_hover_text("Global Field Power: spatial standard deviation across active channels");
            ui.checkbox(&mut view.show_sem, "±SEM")
                .on_hover_text("Shade ±1 Standard Error of the Mean around selected channels (up to 6 channels)");
            if !is_bipolar {
                ui.checkbox(&mut view.show_topomap, "Topomap")
                    .on_hover_text("Live latency scalp topomap (tracks hover or post-stimulus GFP peak; Shift+click to pin)");
            }
            ui.checkbox(&mut view.neg_up, "−Up")
                .on_hover_text("Plot negative voltages upward (classic cognitive/clinical ERP convention)");
            ui.checkbox(&mut view.show_legend, "Legend")
                .on_hover_text("Show/hide scrollable channel legend beside the plot");
        });
    });

    let nav = view.pending_nav.take();
    let rect = ui.available_rect_before_wrap();

    // Data must exist and match all active parameters (a just-switched event,
    // comparison, window, baseline, or autoreject toggle triggers a background
    // rebuild; show progress until it lands).
    let Some(data) = ready_data else {
        let busy_lbl = if view.autoreject { "Running Autoreject + ERP" } else { "Computing ERP" };
        return ui::loading::Busy::new(busy_lbl).centered_focus(ui, rect);
    };
    if data.erp.n_epochs == 0 || data.erp.channels.is_empty() {
        return note_focus(ui, rect,
            &format!("No “{selected}” epochs fit the recording"));
    }

    // Active channel mask (respects `EEG` toggle on mixed-modality files).
    let n_ch = data.erp.channels.len();
    let eeg_only_now = view.eeg_only;
    let active_mask: Vec<bool> = (0..n_ch)
        .map(|i| !(mixed_modalities && eeg_only_now) || eeg_mask.get(i).copied().unwrap_or(true))
        .collect();
    view.selected_channels.retain(|&i| i < n_ch && active_mask[i]);

    // Determine primary ERP (either A or Difference A − B) and optional Overlay B.
    let diff_erp_opt = match (data.erp_b.as_ref(), view.compare_mode) {
        (Some(erp_b), CompareMode::Difference) if erp_b.n_epochs > 0 => data.erp.difference(erp_b),
        _ => None,
    };
    let primary_erp = diff_erp_opt.as_ref().unwrap_or(&data.erp);
    let traces: Vec<ui::erp::Trace> = primary_erp.channels.iter().enumerate()
        .filter(|&(i, _)| active_mask.get(i).copied().unwrap_or(true))
        .map(|(i, c)| ui::erp::Trace {
            ch: i, label: &c.name, times: &primary_erp.times, mean: &c.mean, stderr: &c.stderr,
        })
        .collect();

    let gfp_vec = primary_erp.gfp_masked(&active_mask);
    let gfp = if view.show_gfp {
        Some((primary_erp.times.as_slice(), gfp_vec.as_slice()))
    } else {
        None
    };

    // Optional Condition B overlay traces + GFP (when in Overlay mode).
    let overlay_traces_vec: Vec<ui::erp::Trace>;
    let overlay_gfp_vec: Vec<f64>;
    let overlay_struct: Option<ui::erp::Overlay>;
    if view.compare_mode == CompareMode::Overlay {
        if let (Some(cmp_label), Some(erp_b)) = (data.compare_event.as_deref(), data.erp_b.as_ref()) {
            if erp_b.n_epochs > 0 {
                overlay_traces_vec = erp_b.channels.iter().enumerate()
                    .filter(|&(i, _)| active_mask.get(i).copied().unwrap_or(true))
                    .map(|(i, c)| ui::erp::Trace {
                        ch: i, label: &c.name, times: &erp_b.times, mean: &c.mean, stderr: &c.stderr,
                    })
                    .collect();
                overlay_gfp_vec = if view.show_gfp {
                    erp_b.gfp_masked(&active_mask)
                } else {
                    Vec::new()
                };
                overlay_struct = Some(ui::erp::Overlay {
                    traces:  &overlay_traces_vec,
                    gfp:     if view.show_gfp { Some((erp_b.times.as_slice(), overlay_gfp_vec.as_slice())) } else { None },
                    label_a: &data.event,
                    label_b: cmp_label,
                });
            } else {
                overlay_struct = None;
            }
        } else {
            overlay_struct = None;
        }
    } else {
        overlay_struct = None;
    }

    // Build optional interactive latency scalp topomap (defaults to post-stimulus
    // GFP peak latency, tracks hover live, Shift+click pins/unpins).
    let unit = if doc.is_csd_active() { "µV/m²" } else { "µV" };
    let topo_title = match (data.compare_event.as_deref(), view.compare_mode) {
        (Some(b), CompareMode::Difference) => format!("{} − {b}", data.event),
        (Some(_), CompareMode::Overlay)    => data.event.clone(),
        _                                  => String::new(),
    };
    let topo_slice: Option<ui::erp::TopoSlice> = if view.show_topomap && !is_bipolar && !primary_erp.times.is_empty() {
        let resolve = |name: &str| {
            doc.electrodes.as_ref()
                .and_then(|m| m.get(&crate::topo::match_key(name)).copied())
                .or_else(|| crate::topo::lookup(name))
        };
        let t_min = *primary_erp.times.first().unwrap_or(&-0.2);
        let t_max = *primary_erp.times.last().unwrap_or(&0.8);
        // Default latency: post-stimulus GFP peak (or global GFP peak if window is pre-only).
        let gfp_peak_t = {
            let post_best = primary_erp.times.iter().zip(gfp_vec.iter())
                .filter(|&(&t, _)| t >= 0.0)
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(&t, _)| t);
            post_best.unwrap_or_else(|| {
                primary_erp.times.iter().zip(gfp_vec.iter())
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map_or(0.0, |(&t, _)| t)
            })
        };
        let active_t = view.pinned_time.or(view.hover_time).unwrap_or(gfp_peak_t).clamp(t_min, t_max);
        let ti = {
            let pos = primary_erp.times.partition_point(|&t| t < active_t);
            if pos == 0 {
                0
            } else if pos >= primary_erp.times.len() {
                primary_erp.times.len() - 1
            } else if (primary_erp.times[pos] - active_t).abs() < (active_t - primary_erp.times[pos - 1]).abs() {
                pos
            } else {
                pos - 1
            }
        };
        let mut markers: Vec<(usize, [f32; 2], f32, String)> = Vec::new();
        for (i, ch) in primary_erp.channels.iter().enumerate() {
            if has_eeg && !eeg_mask.get(i).copied().unwrap_or(false) { continue; }
            let Some(e) = resolve(&ch.name) else { continue };
            let val = ch.mean.get(ti).copied().unwrap_or(0.0) as f32;
            if val.is_finite() {
                let lbl = crate::topo::canonical(&ch.name).unwrap_or(&ch.name).to_string();
                markers.push((i, e.pos2, val, lbl));
            }
        }
        if markers.len() >= 3 {
            let peak_text = markers.iter()
                .max_by(|a, b| a.2.abs().total_cmp(&b.2.abs()))
                .map(|(_, _, v, lbl)| format!("Peak {lbl} {v:+.1} {unit}"))
                .unwrap_or_default();
            Some(ui::erp::TopoSlice {
                markers,
                time_s: primary_erp.times[ti],
                pinned: view.pinned_time.is_some(),
                title:  &topo_title,
                peak_text,
            })
        } else {
            None
        }
    } else {
        None
    };

    let result = ui::erp::draw(
        ui,
        &traces,
        overlay_struct.as_ref(),
        &view.selected_channels,
        view.show_legend,
        view.show_sem,
        view.neg_up,
        view.baseline,
        gfp,
        topo_slice.as_ref(),
        nav,
        unit,
    );
    view.hover_time = result.hovered_time;
    if let Some(pin) = result.pin_time {
        view.pinned_time = pin;
    }
    // Clicking a trace or side-legend row toggles that channel in/out of the
    // comparison set; clicking empty space or "All" clears back to butterfly.
    if let Some(action) = result.clicked {
        match action {
            None => view.selected_channels.clear(),
            Some(i) => {
                if let Some(pos) = view.selected_channels.iter().position(|&x| x == i) {
                    view.selected_channels.remove(pos);
                } else {
                    view.selected_channels.push(i);
                    view.selected_channels.sort_unstable();
                }
            }
        }
    }
    let resp = result.response;

    // Floating zoom/pan/fit overlay anchored to the plot rect (stays clear of
    // the scrollable side legend when Legend is enabled).
    let nav_used = analysis_nav_overlay(
        ui, resp.rect, ui.id().with("erpnav"), &mut view.pending_nav, true);
    resp.clicked() || resp.dragged() || nav_used || result.clicked.is_some() || result.pin_time.is_some()
}

/// Draw the BCI pane: switches between **Phase Tracker (ecHT)** (BCI-7) and
/// **Riemannian Decoder (MDM / TSM+LDA / xDAWN+RG + EA / RPA)** (BCI-1 / BCI-3 / BCI-6).
#[allow(clippy::too_many_arguments)]
fn render_bci(
    ui:                  &mut egui::Ui,
    view:                &mut BciView,
    doc:                 &mut Document,
    input:               Option<&AnalysisInput>,
    transfer_candidates: &[(DocId, String)],
    mains_hz:            f64,
    open_annotations:    &mut bool,
    start_replay_doc:    &mut Option<DocId>,
) -> bool {
    // ── Mode bar with collapsible `? Guide` concept toggle ────────────────────
    theme::pane_bar(ui, |ui| {
        ui.allocate_ui_with_layout(
            egui::vec2(ui.available_width(), theme::CONTROL_H),
            egui::Layout::right_to_left(egui::Align::Center),
            |ui| {
                ui.spacing_mut().item_spacing.x = theme::space::GAP;
                let guide_lbl = format!("{} Guide", icon::QUESTION);
                if theme::chip_toggle(ui, &guide_lbl, view.show_guide, None)
                    .on_hover_text("Toggle plain-language BCI concept guide & pipeline overview")
                    .clicked()
                {
                    view.show_guide = !view.show_guide;
                }
                if doc.is_live() || view.tab == BciTab::PhaseTracker {
                    let is_live = doc.is_live();
                    let follow_flag = if view.tab == BciTab::PhaseTracker {
                        &mut view.phase_follow
                    } else {
                        &mut view.live_follow
                    };
                    let follow_lbl = format!("{} Follow", icon::FAST_FORWARD);
                    let tip = if *follow_flag {
                        if is_live {
                            "Keep the graph pinned to the live edge (dragging pauses it; zoom keeps following)"
                        } else {
                            "Follow the main plot cursor window (dragging pauses it; zoom keeps following)"
                        }
                    } else if is_live {
                        "Paused — click to jump back and follow the live edge"
                    } else {
                        "Paused — click to jump back to the main plot cursor window"
                    };
                    if theme::chip_toggle(ui, &follow_lbl, *follow_flag, None)
                        .on_hover_text(tip)
                        .clicked()
                    {
                        if *follow_flag {
                            *follow_flag = false;
                        } else {
                            *follow_flag = true;
                            view.pending_nav = Some(ui::plotnav::Nav::Reset);
                        }
                    }
                }
                ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                    let lbl_phase = format!("{}  Phase Tracker (ecHT)", icon::COMPASS);
                    let lbl_dec = format!("{}  Riemannian Decoder", icon::BRAIN);
                    let cur = if view.tab == BciTab::PhaseTracker { 0 } else { 1 };
                    if let Some(i) = theme::segmented_tips(
                        ui,
                        &[
                            (&lbl_phase, "Causal Endpoint-Corrected Hilbert Transform (Schreglmann 2021): real-time phase dial, envelope & triggers"),
                            (&lbl_dec, "SPD Riemannian MDM, TSM+LDA & xDAWN+RG with Euclidean Alignment / RPA"),
                        ],
                        cur,
                    ) {
                        view.tab = if i == 0 { BciTab::PhaseTracker } else { BciTab::Decoder };
                    }
                });
            },
        );
    });

    if view.show_guide {
        ui::bci::draw_concept_guide(ui, view.tab == BciTab::PhaseTracker, doc.is_live());
    }

    match view.tab {
        BciTab::PhaseTracker => {
            doc.bci_overlays.clear();
            render_bci_phase_tracker(ui, view, doc, input)
        }
        BciTab::Decoder => render_bci_decoder(
            ui, view, doc, transfer_candidates, mains_hz, open_annotations, start_replay_doc,
        ),
    }
}

/// Check if any enabled IIR filter in `filters` attenuates the requested ecHT `[lo, hi]` band.
fn echt_filter_conflict(filters: &[crate::dsp::FilterSpec], lo_hz: f64, hi_hz: f64) -> Option<String> {
    use crate::dsp::FilterKind;
    for f in filters.iter().filter(|f| f.enabled) {
        match f.kind {
            FilterKind::LowPass { cutoff_hz, .. } if cutoff_hz < hi_hz => {
                return Some(format!("Active LP {cutoff_hz:.1} Hz attenuates {lo_hz:.1}–{hi_hz:.1} Hz"));
            }
            FilterKind::HighPass { cutoff_hz, .. } if cutoff_hz > lo_hz => {
                return Some(format!("Active HP {cutoff_hz:.1} Hz attenuates {lo_hz:.1}–{hi_hz:.1} Hz"));
            }
            FilterKind::BandPass { low_hz, high_hz, .. } if low_hz > lo_hz || high_hz < hi_hz => {
                return Some(format!("Active BP {low_hz:.1}–{high_hz:.1} Hz clips {lo_hz:.1}–{hi_hz:.1} Hz"));
            }
            _ => {}
        }
    }
    None
}

/// Phase Tracker tab: causal ecHT polar phase dial + band-limited trace & triggers.
fn render_bci_phase_tracker(
    ui:    &mut egui::Ui,
    view:  &mut BciView,
    doc:   &Document,
    input: Option<&AnalysisInput>,
) -> bool {
    let names = doc.display_channel_names();
    let Some(src) = doc.decode_source() else {
        let r = ui.available_rect_before_wrap();
        return note_focus(ui, r, "No signal loaded");
    };
    let fs  = src.sfreq() as f64;
    let nyq = (fs * 0.48).max(2.0);
    let dur = src.duration_s();

    // Auto-pick occipital alpha landmark first (`Oz/O1/O2`), then `POz/Pz/Cz`,
    // stripping trailing dots from BCI2000 / PhysioNet labels (e.g. "Oz..", "Cz..").
    if view.phase_ch.is_none() && !names.is_empty() {
        let priority = ["oz", "o1", "o2", "poz", "pz", "cz"];
        let pick = priority.iter()
            .find_map(|&want| {
                names.iter().position(|n| crate::topo::match_key(n).eq_ignore_ascii_case(want))
            })
            .unwrap_or(0);
        view.phase_ch = Some(pick);
    }
    let ch_idx = view.phase_ch.unwrap_or(0).min(names.len().saturating_sub(1));

    // Resolve true display unit for the selected channel (respecting CSD µV/m² & non-EEG).
    let disp_meta = doc.display_meta(&names);
    let unit: String = disp_meta.get(ch_idx)
        .map(|m| {
            let u = crate::signal::canonical_unit(&m.unit);
            if u.is_empty() { "a.u.".to_string() } else { u }
        })
        .unwrap_or_else(|| if doc.is_csd_active() { "µV/m²".into() } else { "µV".into() });
    let gate_suffix = format!(" {unit}");

    // ── Control bar: channel + frequency band & target phase + gate ───────────
    theme::pane_bar(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(theme::space::MD, theme::space::GAP);
            ui.label(egui::RichText::new("Ch").small().color(theme::text_muted()));
            let cur_ch = names.get(ch_idx).cloned().unwrap_or_else(|| "—".into());
            egui::ComboBox::from_id_salt(ui.id().with("bci_ph_ch"))
                .selected_text(cur_ch)
                .width(84.0)
                .show_ui(ui, |ui| {
                    for (i, n) in names.iter().enumerate() {
                        if ui.selectable_label(ch_idx == i, n).clicked() {
                            view.phase_ch = Some(i);
                        }
                    }
                });

            theme::bar_divider(ui);
            for (lbl, lo, hi) in [
                ("θ 4–8", 4.0, 8.0),
                ("α 8–12.5", 8.0, 12.5),
                ("β 13–30", 13.0, 30.0),
                ("γ 30–45", 30.0, 45.0),
            ] {
                if hi < nyq {
                    let active = (view.band_lo_hz - lo).abs() < 0.1 && (view.band_hi_hz - hi).abs() < 0.1;
                    if theme::chip_toggle(ui, lbl, active, None).clicked() {
                        view.band_lo_hz = lo;
                        view.band_hi_hz = hi;
                    }
                }
            }
            ui.add(egui::DragValue::new(&mut view.band_lo_hz)
                .speed(0.2).range(0.5..=(nyq - 1.0).max(1.0)).fixed_decimals(1).suffix(" Hz"));
            ui.label(egui::RichText::new("–").small().color(theme::text_faint()));
            let lo_min = (view.band_lo_hz + 0.5).min(nyq);
            ui.add(egui::DragValue::new(&mut view.band_hi_hz)
                .speed(0.2).range(lo_min..=nyq).fixed_decimals(1).suffix(" Hz"));
            if view.band_hi_hz <= view.band_lo_hz + 0.4 {
                view.band_hi_hz = (view.band_lo_hz + 0.5).min(nyq);
            }
        });

        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(theme::space::MD, theme::space::GAP);
            ui.label(egui::RichText::new("Target").small().color(theme::text_muted()));
            ui.add(egui::DragValue::new(&mut view.target_deg)
                .speed(2.0).range(-180.0..=180.0).fixed_decimals(0).suffix("°"));
            for (lbl, deg) in [("Peak 0°", 0.0), ("90°", 90.0), ("Trough 180°", 180.0), ("-90°", -90.0)] {
                if theme::chip_toggle(ui, lbl, (view.target_deg - deg).abs() < 1.0, None).clicked() {
                    view.target_deg = deg;
                }
            }
            theme::bar_divider(ui);
            ui.label(egui::RichText::new("Gate").small().color(theme::text_muted()));
            ui.add(egui::DragValue::new(&mut view.min_amp)
                .speed(0.2).range(0.0..=500.0).fixed_decimals(1).suffix(&gate_suffix))
                .on_hover_text("Minimum instantaneous envelope amplitude required to fire a phase trigger");
            ui.label(egui::RichText::new("Refract").small().color(theme::text_muted()));
            let mut ref_ms = view.refractory_s * 1000.0;
            ui.add(egui::DragValue::new(&mut ref_ms)
                .speed(5.0).range(10.0..=2000.0).fixed_decimals(0).suffix(" ms"))
                .on_hover_text("Minimum refractory interval between consecutive triggers");
            view.refractory_s = ref_ms / 1000.0;
            if theme::chip_toggle(ui, "Triggers", view.show_triggers, Some(theme::warn()))
                .on_hover_text("Show/hide vertical phase-trigger lines on the ecHT trace")
                .clicked()
            {
                view.show_triggers = !view.show_triggers;
            }
            if let Some(conflict) = echt_filter_conflict(&doc.edits.filters, view.band_lo_hz, view.band_hi_hz) {
                theme::chip_badge(ui, &format!("{} {conflict}", icon::WARNING), theme::warn())
                    .on_hover_text("An enabled IIR filter in Tools → Filters narrows the signal before ecHT.");
            }
        });
    });

    let rect = ui.available_rect_before_wrap();
    if dur <= 0.5 || fs <= 4.0 || names.is_empty() {
        return note_focus(ui, rect, "Waiting for signal data…");
    }

    // Read a native-rate 4-second window.  On finite recordings, apply hysteresis
    // against `view.phase_cache` so hovering/scrubbing inside the buffered window
    // moves the dial in O(log N) with ZERO EDF decode and ZERO FFTs!
    let win_span = 4.0f64.min(dur);
    let cursor_t = if doc.is_live() {
        dur
    } else {
        input.map(|inp| inp.time).unwrap_or(dur * 0.5).clamp(0.0, dur)
    };
    let src_ptr = std::sync::Arc::as_ptr(&src) as *const () as usize;
    let probe_key = super::bci_view::PhaseTrackerKey {
        ch_idx,
        band_lo_bits: view.band_lo_hz.to_bits(),
        band_hi_bits: view.band_hi_hz.to_bits(),
        target_bits:  view.target_deg.to_bits(),
        min_amp_bits: view.min_amp.to_bits(),
        refr_bits:    view.refractory_s.to_bits(),
        t0_ms:        0,
        t1_ms:        0,
        filters:      doc.edits.filters.clone(),
        filter_scope: doc.edits.filter_scope,
        montage:      doc.edits.montage.clone(),
        interp:       doc.edits.interp.clone(),
        ica:          doc.edits.ica.clone(),
        ch_kinds_sig: doc.edits.ch_kinds_sig(),
        src_ptr,
    };

    let (t0, t1) = if doc.is_live() {
        ((dur - win_span).max(0.0), dur)
    } else if let Some(pc) = &view.phase_cache {
        let lo_ok = cursor_t >= pc.t0 + 0.45 || pc.t0 <= 1e-3;
        let hi_ok = cursor_t <= pc.t1 - 0.45 || pc.t1 >= dur - 1e-3;
        if pc.key.same_processing(&probe_key) && lo_ok && hi_ok {
            (pc.t0, pc.t1)
        } else {
            let t1_new = (cursor_t + 1.5).clamp(win_span, dur);
            ((t1_new - win_span).max(0.0), t1_new)
        }
    } else {
        let t1_new = (cursor_t + 1.5).clamp(win_span, dur);
        ((t1_new - win_span).max(0.0), t1_new)
    };

    let cache_key = super::bci_view::PhaseTrackerKey {
        t0_ms: (t0 * 1000.0).round() as i64,
        t1_ms: (t1 * 1000.0).round() as i64,
        ..probe_key
    };

    if view.phase_cache.as_ref().is_none_or(|c| c.key != cache_key) {
        let wsamp = ((t1 - t0) * fs).ceil() as usize;
        // True raw (non-enveloped) decode: generous target guarantees raw_per_bin == 1.
        let target = (wsamp.saturating_mul(8)).max(65_536);
        let m_slice = doc.montage.as_deref().map(Vec::as_slice);
        let cache = src.decode_view(t0, t1, target, None, m_slice, doc.chain.as_deref(), doc.montage_fast.as_ref());
        let proj = doc.edits.channel_projection(&cache.channel_names);
        let Some((src_ci, _)) = proj.get(ch_idx) else {
            return note_focus(ui, rect, "Selected channel unavailable");
        };
        let Some(raw_f32) = cache.trace(*src_ci) else {
            return note_focus(ui, rect, "Channel trace empty");
        };
        let sig = crate::data::stats::to_f64(raw_f32);
        let cfg = crate::bci::EchtConfig::band(view.band_lo_hz, view.band_hi_hz, fs);
        let Some(mut echt) = crate::bci::Echt::new(fs, cfg) else {
            return note_focus(ui, rect, "Invalid ecHT frequency band for sample rate");
        };
        if sig.len() < echt.win_len() {
            return note_focus(ui, rect, "Window shorter than ecHT FFT buffer — zoom or wait for more data");
        }

        let hop = crate::bci::safe_hop_for_band(fs, view.band_hi_hz, sig.len());
        let tracked = echt.track_signal(&sig, hop);
        if tracked.is_empty() {
            return note_focus(ui, rect, "Insufficient samples for ecHT");
        }

        let mut times = Vec::with_capacity(tracked.len());
        let mut real  = Vec::with_capacity(tracked.len());
        let mut amp   = Vec::with_capacity(tracked.len());
        let mut phase = Vec::with_capacity(tracked.len());
        let mut triggers = Vec::new();
        let mut trig_det = crate::bci::PhaseTrigger::new(view.target_deg, view.min_amp, view.refractory_s);
        let mut max_amp = 1e-6f64;

        for &(idx, s) in &tracked {
            let ts = cache.timestamps.get(idx).copied().unwrap_or(t0 + idx as f64 / fs);
            times.push(ts);
            real.push(s.real);
            amp.push(s.amplitude);
            phase.push(s.phase_rad);
            if s.amplitude > max_amp { max_amp = s.amplitude; }
            if trig_det.update(ts, s) {
                triggers.push(ts);
            }
        }
        view.phase_cache = Some(super::bci_view::PhaseTrackerCache {
            key: cache_key,
            t0, t1,
            times, real, amp, phase, triggers, max_amp,
            win_len: echt.win_len(),
        });
    }

    let Some(pc) = view.phase_cache.as_ref() else {
        return note_focus(ui, rect, "Insufficient samples for ecHT");
    };
    if pc.times.is_empty() {
        return note_focus(ui, rect, "Insufficient samples for ecHT");
    }

    // Sample the dial at the plot's cursor time (or live right edge).
    let dial_idx = if doc.is_live() {
        pc.times.len() - 1
    } else {
        pc.times.partition_point(|&t| t < cursor_t).min(pc.times.len() - 1)
    };
    let cur_phase = pc.phase[dial_idx];
    let cur_amp   = pc.amp[dial_idx];
    let cur_sample = crate::bci::EchtSample {
        real:      pc.real[dial_idx],
        imag:      cur_amp * cur_phase.sin(),
        amplitude: cur_amp,
        phase_rad: cur_phase,
    };
    let cur_t = pc.times[dial_idx];
    let phase_err = crate::bci::echt::wrap_pi(cur_sample.phase_rad - view.target_deg.to_radians()).abs();
    let near_trig = phase_err < 18.0_f64.to_radians() && cur_sample.amplitude >= view.min_amp;

    let nav = view.pending_nav.take();
    let mut interacted = false;

    egui::SidePanel::left(ui.id().with("bci_phase_dial_col"))
        .exact_width(204.0)
        .resizable(false)
        .frame(egui::Frame::none().inner_margin(egui::Margin::symmetric(theme::space::PAD_X, theme::space::PAD_Y)))
        .show_inside(ui, |ui| {
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                ui::bci::draw_polar_dial(
                    ui, 184.0, cur_sample, pc.max_amp, view.target_deg, view.min_amp, near_trig, &unit,
                );
                ui.add_space(theme::space::GAP);
                let tracked_dur = (pc.times.last().copied().unwrap_or(0.0) - pc.times.first().copied().unwrap_or(0.0)).max(1e-3);
                let rate = pc.triggers.len() as f64 / tracked_dur;
                theme::card(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = theme::space::SM;
                    let row = |ui: &mut egui::Ui, lbl: &str, val: String, col: egui::Color32, bold: bool| {
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new(lbl).small().color(theme::text_muted()));
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                let mut rt = egui::RichText::new(val).small().monospace().color(col);
                                if bold { rt = rt.strong(); }
                                ui.label(rt);
                            });
                        });
                    };
                    row(ui, "Phase", format!("{:+.1}°", cur_sample.phase_deg()),
                        if near_trig { theme::asr_clean() } else { theme::text_primary() }, true);
                    row(ui, "Envelope", format!("{:.2} {unit}", cur_sample.amplitude), theme::text_primary(), false);
                    row(ui, "Triggers", format!("{} ({rate:.1} Hz)", pc.triggers.len()), theme::warn(), false);
                    row(ui, "Cursor", format!("{cur_t:.2} s"), theme::text_muted(), false);
                    ui.label(egui::RichText::new(if doc.is_live() {
                        format!("FFT N = {} · live edge", pc.win_len)
                    } else {
                        format!("FFT N = {} · hover plot to scrub", pc.win_len)
                    }).small().color(theme::text_faint()));
                });
            });
        });

    egui::CentralPanel::default()
        .frame(egui::Frame::none().inner_margin(egui::Margin {
            left: 0.0, right: theme::space::PAD_X, top: theme::space::SM, bottom: theme::space::SM,
        }))
        .show_inside(ui, |ui| {
            let is_live = doc.is_live();
            let resp = ui::bci::draw_echt_trace(
                ui, &pc.times, &pc.real, &pc.amp, &pc.triggers, view.show_triggers,
                Some(cur_t), nav, &unit, &mut view.phase_follow, is_live,
            );
            let nav_used = bci_nav_overlay(
                ui, resp.rect, ui.id().with("echtnav"), &mut view.pending_nav, &mut view.phase_follow, is_live,
            );
            interacted = resp.clicked() || resp.dragged() || nav_used;
        });

    interacted
}

/// Riemannian Decoder tab:
/// - On a **live / replay** document: online 3-state machine
///   (`Collecting calibration trials → Decoding Live`) with probability tiles,
///   causal EA updates, rolling probability ribbon, and online hit-rate.
/// - On an **offline** recording: leakage-free Stratified / Block K-fold CV (or
///   Cross-Recording Transfer `Train on A → Test on B`), standard BCI metrics
///   (`Bal Acc`, `κ`, `AUC`, `ITR`), confusion matrix, xDAWN pattern topomaps,
///   and sliding-window probability timeline with OOF trial markers.
#[allow(clippy::too_many_arguments)]
fn render_bci_decoder(
    ui:                  &mut egui::Ui,
    view:                &mut BciView,
    doc:                 &mut Document,
    transfer_candidates: &[(DocId, String)],
    mains_hz:            f64,
    open_annotations:    &mut bool,
    start_replay_doc:    &mut Option<DocId>,
) -> bool {
    if doc.is_live() {
        return render_bci_decoder_live(ui, view, doc, mains_hz);
    }
    doc.bci_overlays.clear();
    use crate::bci::{BciAlignKind, BciDecoderKind, CvScheme};

    // Prune stale transfer target if that document was closed.
    if let Some(tid) = view.transfer_target {
        if !transfer_candidates.iter().any(|&(id, _)| id == tid) {
            view.transfer_target = None;
        }
    }

    // Collect distinct non-empty, non-`BAD_*` event labels with ≥ 2 occurrences.
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for a in &doc.edits.annotations {
        if a.text.trim().is_empty() || ui::annotations::is_bad_label(&a.text) {
            continue;
        }
        *counts.entry(a.text.as_str()).or_default() += 1;
    }
    let mut eligible: Vec<(String, usize)> = counts.into_iter()
        .filter(|&(_, c)| c >= 2)
        .map(|(k, c)| (k.to_string(), c))
        .collect();
    // Sort alphabetically so chip dot colors ALWAYS match `ensure_bci` & `draw_prob_timeline`.
    eligible.sort_by(|a, b| a.0.cmp(&b.0));

    if eligible.len() < 2 {
        let mut clicked = false;
        ui.add_space(theme::space::XL);
        theme::pane_card(ui, |ui| {
            ui.label(
                egui::RichText::new("Need at least 2 task event classes (≥ 2 trials each)")
                    .strong()
                    .color(theme::text_primary()),
            );
            ui.label(
                egui::RichText::new(
                    "Riemannian BCI decoding trains on labeled event epochs (excluding BAD_* artifact markers). \
                     Add event markers or import a BIDS _events.tsv in Annotations, or launch Live Replay to drop manual cues."
                )
                .small()
                .color(theme::text_muted()),
            );
            ui.horizontal_wrapped(|ui| {
                if ui.button(format!("{}  Open Annotations", icon::TAG)).clicked() {
                    *open_annotations = true;
                    clicked = true;
                }
                if doc.source.is_some()
                    && ui.button(format!("{}  Start Live Replay", icon::PLAY)).clicked()
                {
                    *start_replay_doc = Some(doc.id);
                    clicked = true;
                }
            });
        });
        return clicked;
    }

    // Auto-seed top 2–4 classes on first open (preferring most frequent classes, stored sorted).
    view.selected_classes.retain(|c| eligible.iter().any(|(l, _)| l == c));
    if view.selected_classes.len() < 2 {
        let mut by_freq = eligible.clone();
        by_freq.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut seeded: Vec<String> = by_freq.into_iter().take(4).map(|(l, _)| l).collect();
        seeded.sort();
        view.selected_classes = seeded;
    }

    // Auto-seed paradigm defaults (P300 vs Motor Imagery) once on first open so users
    // never land on a mismatched `TSM+LDA` + `0.0..0.8 s` pairing!
    if !view.paradigm_seeded {
        view.paradigm_seeded = true;
        let mut onsets: Vec<f64> = doc.edits.annotations.iter()
            .filter(|a| view.selected_classes.contains(&a.text))
            .map(|a| a.onset_s)
            .collect();
        onsets.sort_by(f64::total_cmp);
        let mut gaps: Vec<f64> = onsets.windows(2)
            .map(|w| w[1] - w[0])
            .filter(|&g| g > 1e-6)
            .collect();
        gaps.sort_by(f64::total_cmp);
        let med_isi = gaps.get(gaps.len() / 2).copied().unwrap_or(1.5);
        let min_isi = gaps.first().copied().unwrap_or(med_isi);
        let sel_counts: Vec<usize> = view.selected_classes.iter()
            .filter_map(|c| eligible.iter().find(|(l, _)| l == c).map(|&(_, n)| n))
            .collect();
        let min_n = sel_counts.iter().copied().min().unwrap_or(1).max(1);
        let max_n = sel_counts.iter().copied().max().unwrap_or(1);
        let p300_name = view.selected_classes.iter().any(|c| {
            let k = c.to_ascii_lowercase();
            k.contains("target") || k.contains("standard") || k.contains("oddball")
                || k.contains("p300") || k.contains("deviant") || k.contains("frequent")
        });
        if p300_name || med_isi < 1.0 || (max_n as f64 / min_n as f64) >= 2.5 {
            view.decoder   = BciDecoderKind::XdawnRiemann;
            view.pre_s     = 0.0;
            view.post_s    = 0.8;
            view.roi       = BciChannelRoi::P300;
            view.cv_scheme = if min_isi < 0.8 { CvScheme::Block } else { CvScheme::Stratified };
        } else if med_isi >= 2.0 {
            view.decoder   = BciDecoderKind::TangentSpaceLda;
            view.pre_s     = 0.5;
            view.post_s    = 3.5;
            view.roi       = BciChannelRoi::Motor;
            view.cv_scheme = CvScheme::Stratified;
        } else {
            view.decoder   = BciDecoderKind::TangentSpaceLda;
            view.pre_s     = 0.0;
            view.post_s    = 1.0;
            view.roi       = BciChannelRoi::Auto1020;
            view.cv_scheme = CvScheme::Stratified;
        }
    }

    // ── Control bar: Presets · Decoder · Alignment · Eval · Epoch · ROI · CV · Classes ─
    theme::pane_bar(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(theme::space::MD, theme::space::GAP);
            ui.label(egui::RichText::new("Preset").small().color(theme::text_muted()));
            let is_mi = view.decoder == BciDecoderKind::TangentSpaceLda
                && (view.pre_s - 0.5).abs() < 0.05
                && (view.post_s - 3.5).abs() < 0.05;
            let is_p300 = view.decoder == BciDecoderKind::XdawnRiemann
                && view.pre_s.abs() < 0.05
                && (view.post_s - 0.8).abs() < 0.05;
            if theme::chip_toggle(ui, "MI", is_mi, None)
                .on_hover_text("Motor Imagery preset: TSM + LDA, 0.50–3.50 s epoch, Motor ROI")
                .clicked()
            {
                view.decoder = BciDecoderKind::TangentSpaceLda;
                view.pre_s   = 0.5;
                view.post_s  = 3.5;
                view.roi     = BciChannelRoi::Motor;
            }
            if theme::chip_toggle(ui, "P300", is_p300, None)
                .on_hover_text("P300 / Oddball preset: xDAWN + RG, 0.00–0.80 s epoch, P300 ROI")
                .clicked()
            {
                view.decoder = BciDecoderKind::XdawnRiemann;
                view.pre_s   = 0.0;
                view.post_s  = 0.8;
                view.roi     = BciChannelRoi::P300;
            }

            theme::bar_divider(ui);
            ui.label(egui::RichText::new("Decoder").small().color(theme::text_muted()));
            let cur_dec = match view.decoder {
                BciDecoderKind::Mdm             => 0,
                BciDecoderKind::TangentSpaceLda => 1,
                BciDecoderKind::XdawnRiemann    => 2,
            };
            if let Some(i) = theme::segmented_tips(
                ui,
                &[
                    ("MDM", "Minimum Distance to Mean on SPD(C) (Barachant et al. 2012) — zero hyperparameters"),
                    ("TSM + LDA", "Tangent Space Mapping + analytical Ledoit–Wolf Shrinkage LDA (Barachant et al. 2013)"),
                    ("xDAWN + RG", "xDAWN spatial filters + Riemannian super-trial covariances + TSM+LDA (Rivet 2009; Barachant & Congedo 2014) — ideal for P300 / evoked ERPs"),
                ],
                cur_dec,
            ) {
                view.decoder = match i {
                    0 => BciDecoderKind::Mdm,
                    1 => BciDecoderKind::TangentSpaceLda,
                    _ => BciDecoderKind::XdawnRiemann,
                };
            }

            theme::bar_divider(ui);
            ui.label(egui::RichText::new("Align").small().color(theme::text_muted()));
            let cur_aln = match view.align {
                BciAlignKind::None              => 0,
                BciAlignKind::Euclidean         => 1,
                BciAlignKind::RiemannProcrustes => 2,
            };
            if let Some(i) = theme::segmented_tips(
                ui,
                &[
                    ("None", "No covariance alignment"),
                    ("EA", "Euclidean Alignment: whiten trial covariances by R̄^(−1/2) (He & Wu 2020) — shines in Transfer mode"),
                    ("RPA", "Riemannian Procrustes Analysis: recenter Karcher mean + normalize dispersion (Rodrigues 2019)"),
                ],
                cur_aln,
            ) {
                view.align = match i {
                    0 => BciAlignKind::None,
                    1 => BciAlignKind::Euclidean,
                    _ => BciAlignKind::RiemannProcrustes,
                };
            }

            theme::bar_divider(ui);
            ui.label(egui::RichText::new("Eval").small().color(theme::text_muted()));
            let eval_full: Option<String> = view.transfer_target.and_then(|tid| {
                transfer_candidates.iter().find(|&&(id, _)| id == tid).map(|(_, n)| n.clone())
            });
            let eval_lbl = match &eval_full {
                None => "Single CV".to_string(),
                Some(n) => {
                    if n.chars().count() > 14 {
                        let short: String = n.chars().take(13).collect();
                        format!("→ {short}…")
                    } else {
                        format!("→ {n}")
                    }
                }
            };
            let eval_resp = egui::ComboBox::from_id_salt(ui.id().with("bci_eval_mode"))
                .selected_text(eval_lbl)
                .width(124.0)
                .show_ui(ui, |ui| {
                    if ui.selectable_label(view.transfer_target.is_none(), "Single-recording CV").clicked() {
                        view.transfer_target = None;
                    }
                    if transfer_candidates.is_empty() {
                        ui.separator();
                        ui.label(
                            egui::RichText::new("Open a 2nd recording to run Cross-Recording Transfer (EA/RPA)")
                                .small()
                                .color(theme::text_faint()),
                        );
                    } else {
                        ui.separator();
                        ui.label(egui::RichText::new("Transfer: Train here → Test on").small().color(theme::text_faint()));
                        for &(tid, ref tname) in transfer_candidates {
                            if ui.selectable_label(view.transfer_target == Some(tid), format!("→ {tname}")).clicked() {
                                view.transfer_target = Some(tid);
                            }
                        }
                    }
                });
            if let Some(ref full) = eval_full {
                eval_resp.response.on_hover_text(format!(
                    "Cross-Recording Transfer: train here → test on {full}"
                ));
            }
        });

        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(theme::space::MD, theme::space::GAP);
            ui.label(egui::RichText::new("Epoch").small().color(theme::text_muted()));
            ui.add(egui::DragValue::new(&mut view.pre_s).speed(0.05).range(-1.0..=2.0).fixed_decimals(2).suffix(" s"));
            ui.label(egui::RichText::new("to").small().color(theme::text_faint()));
            ui.add(egui::DragValue::new(&mut view.post_s).speed(0.05).range(0.1..=6.0).fixed_decimals(2).suffix(" s"));
            if view.post_s < view.pre_s + 0.1 { view.post_s = view.pre_s + 0.1; }
            view.pre_s  = (view.pre_s  * 100.0).round() / 100.0;
            view.post_s = (view.post_s * 100.0).round() / 100.0;

            theme::bar_divider(ui);
            ui.label(egui::RichText::new("ROI").small().color(theme::text_muted()));
            egui::ComboBox::from_id_salt(ui.id().with("bci_roi"))
                .selected_text(view.roi.label())
                .width(104.0)
                .show_ui(ui, |ui| {
                    for roi in BciChannelRoi::ALL {
                        if ui.selectable_label(view.roi == roi, roi.label())
                            .on_hover_text(roi.tooltip())
                            .clicked()
                        {
                            view.roi = roi;
                        }
                    }
                });

            if view.transfer_target.is_none() {
                theme::bar_divider(ui);
                ui.label(egui::RichText::new("CV").small().color(theme::text_muted()));
                let cur_cv = if view.cv_scheme == CvScheme::Stratified { 0 } else { 1 };
                if let Some(i) = theme::segmented_tips(
                    ui,
                    &[
                        ("Strat", "Stratified shuffled K-fold CV (distributes slow drift evenly)"),
                        ("Block", "Chronological contiguous blocks per class (prevents overlapping-epoch leakage)"),
                    ],
                    cur_cv,
                ) {
                    view.cv_scheme = if i == 0 { CvScheme::Stratified } else { CvScheme::Block };
                }
                ui.add(egui::DragValue::new(&mut view.n_folds).speed(0.1).range(2..=10).suffix("f"))
                    .on_hover_text("Number of cross-validation folds");
            }

            theme::bar_divider(ui);
            if theme::chip_toggle(ui, "Reject BAD_*", view.reject_bad, None)
                .on_hover_text("Exclude task epochs overlapping BAD_* artifact annotations (MNE standard)")
                .clicked()
            {
                view.reject_bad = !view.reject_bad;
            }
        });

        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(theme::space::GAP, theme::space::GAP);
            ui.label(egui::RichText::new("Classes").small().color(theme::text_muted()));
            let mut sorted_sel = view.selected_classes.clone();
            sorted_sel.sort();
            for (ci, (lbl, cnt)) in eligible.iter().enumerate() {
                let on = view.selected_classes.contains(lbl);
                let col_idx = sorted_sel.iter().position(|s| s == lbl).unwrap_or(ci);
                if theme::chip_toggle(ui, &format!("{lbl} ({cnt})"), on, Some(theme::categorical(col_idx))).clicked() {
                    if !on {
                        view.selected_classes.push(lbl.clone());
                        view.selected_classes.sort();
                    } else if view.selected_classes.len() > 2 {
                        view.selected_classes.retain(|x| x != lbl);
                    }
                }
            }
        });
    });

    let nav = view.pending_nav.take();
    let rect = ui.available_rect_before_wrap();

    let Some(data) = doc.bci.value.clone() else {
        let msg = if view.transfer_target.is_some() {
            "Evaluating Cross-Recording Transfer"
        } else {
            "Cross-validating Riemannian BCI"
        };
        return ui::loading::Busy::new(msg).centered_focus(ui, rect);
    };
    if let Some(err) = &data.error {
        return note_focus(ui, rect, err);
    }

    // ── Standard BCI metrics summary card (`chip_kv` pills + fold bars + diagnostics) ─
    let r = &data.report;
    let k_cls = data.class_names.len().max(1);
    let chance = 100.0 / k_cls as f64;
    let row_sums: Vec<usize> = r.confusion.iter().map(|row| row.iter().sum()).collect();
    let min_cls_n = row_sums.iter().copied().min().unwrap_or(0);
    let max_cls_n = row_sums.iter().copied().max().unwrap_or(0);
    let imbalanced = min_cls_n > 0 && max_cls_n as f64 / min_cls_n as f64 >= 1.5;
    let total_n = r.n_trials.max(1);
    let k_ok = (r.accuracy * r.n_trials as f64).round() as usize;
    let p_null = (max_cls_n as f64 / total_n as f64).max(1.0 / k_cls as f64);
    let p_val = crate::bci::binomial_p_value(k_ok, r.n_trials, p_null);
    let (sig_txt, sig_col) = if p_val < 0.001 {
        ("p < 0.001 · sig".to_string(), theme::asr_clean())
    } else if p_val < 0.05 {
        (format!("p = {p_val:.3} · sig"), theme::asr_clean())
    } else {
        (format!("p = {p_val:.2} · n.s."), theme::warn())
    };
    let itr_trial = crate::bci::wolpaw_itr_bits_per_trial(k_cls, r.balanced_accuracy);
    let itr_min = data.median_interval_s.filter(|&dt| dt > 0.05).map(|dt| itr_trial * 60.0 / dt);

    let win_len_s = (view.post_s - view.pre_s).max(0.1);
    let overlapping = data.min_isi_s.is_some_and(|isi| isi + 1e-3 < win_len_s);
    let no_filter = !doc.edits.filters.iter().any(|f| f.enabled);
    let is_transfer = data.transfer_target_name.is_some();
    let mut apply_band: Option<(f64, f64)> = None;

    theme::pane_card(ui, |ui| {
        ui.spacing_mut().item_spacing.y = theme::space::SM;
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(theme::space::GAP, theme::space::GAP);
            if let Some(ref tgt_name) = data.transfer_target_name {
                theme::chip_badge(ui, &format!("Transfer → {tgt_name}"), theme::accent());
            }
            let bal_val = format!("{:.1}%", r.balanced_accuracy * 100.0);
            let acc_val = if !is_transfer && r.fold_accuracies.len() >= 2 {
                format!("{:.1}% ±{:.0}", r.accuracy * 100.0, r.fold_sd * 100.0)
            } else {
                format!("{:.1}%", r.accuracy * 100.0)
            };
            theme::chip_kv(ui, "Balanced", theme::text_muted(), &bal_val, theme::accent())
                .on_hover_text("Macro-averaged per-class recall (primary metric for imbalanced BCI paradigms)");
            theme::chip_kv(ui, "Acc", theme::text_muted(), &acc_val, theme::text_primary())
                .on_hover_text(format!("Overall accuracy (chance: {chance:.1}%)"));
            theme::chip_kv(
                ui,
                "κ",
                theme::text_muted(),
                &format!("{:.2}", r.cohen_kappa),
                if r.cohen_kappa >= 0.4 { theme::accent() } else { theme::text_primary() },
            )
            .on_hover_text("Cohen's kappa (0 = chance, 1 = perfect — canonical BCI Competition metric)");
            if let Some(auc) = r.roc_auc {
                theme::chip_kv(
                    ui,
                    "AUC",
                    theme::text_muted(),
                    &format!("{auc:.2}"),
                    if auc >= 0.70 { theme::accent() } else { theme::text_primary() },
                )
                .on_hover_text("Exact Wilcoxon–Mann–Whitney binary ROC-AUC on out-of-fold probabilities");
            }
            let itr_tip = match itr_min {
                Some(bm) => format!("Wolpaw ITR: {itr_trial:.2} bits/trial · {bm:.1} bits/min (median ISI {:.2} s)", data.median_interval_s.unwrap_or(0.0)),
                None     => format!("Wolpaw ITR: {itr_trial:.2} bits/trial"),
            };
            theme::chip_kv(ui, "ITR", theme::text_muted(), &format!("{itr_trial:.2} b/tr"), theme::text_primary())
                .on_hover_text(itr_tip);
            theme::chip_badge(ui, &sig_txt, sig_col)
                .on_hover_text("Exact one-sided binomial test against max(1/K, majority-class rate)");
            let tr_val = if data.rejected_bad_n > 0 {
                format!("{} (−{} BAD)", data.n_epochs, data.rejected_bad_n)
            } else {
                format!("{}", data.n_epochs)
            };
            theme::chip_kv(ui, "Trials", theme::text_muted(), &tr_val, theme::text_muted());
            theme::chip_kv(ui, "EEG", theme::text_muted(), &format!("{} ch", data.n_channels), theme::text_muted())
                .on_hover_text(format!("Picked channels ({}):\n{}", view.roi.label(), data.ch_names.join(", ")));
        });

        if !is_transfer && r.fold_accuracies.len() >= 2 {
            ui::bci::draw_fold_bars(ui, &r.fold_accuracies, chance);
        }

        // Show ALL applicable preflight diagnostics independently (never swallowed by `else if`).
        if no_filter {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(theme::space::GAP, theme::space::SM);
                ui.label(egui::RichText::new("No filter active:").small().color(theme::warn()));
                if theme::chip_toggle(ui, "Apply MI 8–30 Hz", false, None)
                    .on_hover_text("Apply 8–30 Hz sensorimotor rhythm bandpass + mains notch")
                    .clicked()
                {
                    apply_band = Some((8.0, 30.0));
                }
                if theme::chip_toggle(ui, "Apply P300 0.5–15 Hz", false, None)
                    .on_hover_text("Apply 0.5–15 Hz evoked ERP bandpass + mains notch")
                    .clicked()
                {
                    apply_band = Some((0.5, 15.0));
                }
            });
        }
        if !is_transfer && overlapping && view.cv_scheme == CvScheme::Stratified {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(theme::space::GAP, theme::space::SM);
                ui.label(
                    egui::RichText::new(format!(
                        "Overlapping epochs (min ISI {:.2}s < {:.2}s win) — shuffled CV leaks shared samples:",
                        data.min_isi_s.unwrap_or(0.0), win_len_s
                    ))
                    .small()
                    .color(theme::warn()),
                );
                if theme::chip_toggle(ui, "Switch to Block CV", false, None).clicked() {
                    view.cv_scheme = CvScheme::Block;
                }
            });
        }
        if imbalanced && view.decoder != BciDecoderKind::XdawnRiemann {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(theme::space::GAP, theme::space::SM);
                ui.label(
                    egui::RichText::new(format!(
                        "Skewed classes ({min_cls_n}–{max_cls_n} tr) — watch Balanced Acc & AUC:"
                    ))
                    .small()
                    .color(theme::text_muted()),
                );
                if theme::chip_toggle(ui, "Try xDAWN + RG", false, None).clicked() {
                    view.decoder = BciDecoderKind::XdawnRiemann;
                }
            });
        }
        if min_cls_n < 5 {
            ui.label(
                egui::RichText::new(format!(
                    "Low trial count: only {min_cls_n} trials in smallest class — CV estimates have high variance."
                ))
                .small()
                .color(theme::warn()),
            );
        }
        if !is_transfer && view.align != BciAlignKind::None {
            ui.label(
                egui::RichText::new(
                    "Note: AIRM distance is affine-invariant on a single recording — switch Eval → Transfer to test cross-session EA/RPA."
                )
                .small()
                .color(theme::text_faint()),
            );
        }
    });
    if let Some(band) = apply_band {
        let sfreq = doc.decode_source().map_or(0.0, |s| s.sfreq() as f64);
        if sfreq > 0.0 {
            let mains = doc.info.as_ref().and_then(|i| i.power_line_hz).unwrap_or(mains_hz);
            let specs = crate::dsp::band_preset(band, mains, sfreq);
            doc.commit(|e| e.set_filters(specs));
        }
    }

    // ── Confusion Matrix & optional xDAWN Spatial Patterns (side-by-side when wide) ─
    egui::Frame::none()
        .inner_margin(egui::Margin::symmetric(theme::space::PAD_X, theme::space::XS))
        .show(ui, |ui| {
            let has_xd = data.xdawn_vis.is_some();
            if has_xd && ui.available_width() >= 760.0 {
                ui.columns(2, |cols| {
                    egui::CollapsingHeader::new(egui::RichText::new("Confusion Matrix").small().color(theme::text_muted()))
                        .default_open(true)
                        .show(&mut cols[0], |ui| {
                            ui::bci::draw_confusion_matrix(ui, &data.class_names, &r.confusion);
                        });
                    if let Some(ref vis) = data.xdawn_vis {
                        egui::CollapsingHeader::new(egui::RichText::new("xDAWN Spatial Patterns & Prototypes").small().color(theme::text_muted()))
                            .default_open(true)
                            .show(&mut cols[1], |ui| {
                                ui::bci::draw_xdawn_patterns(ui, vis, doc.electrodes.as_deref());
                            });
                    }
                });
            } else {
                egui::CollapsingHeader::new(egui::RichText::new("Confusion Matrix").small().color(theme::text_muted()))
                    .default_open(true)
                    .show(ui, |ui| {
                        ui::bci::draw_confusion_matrix(ui, &data.class_names, &r.confusion);
                    });
                if let Some(ref vis) = data.xdawn_vis {
                    egui::CollapsingHeader::new(egui::RichText::new("xDAWN Spatial Patterns & Prototypes").small().color(theme::text_muted()))
                        .default_open(true)
                        .show(ui, |ui| {
                            ui::bci::draw_xdawn_patterns(ui, vis, doc.electrodes.as_deref());
                        });
                }
            }
        });

    // Transparent timeline caption explaining in-sample curve vs out-of-fold markers.
    egui::Frame::none()
        .inner_margin(egui::Margin::symmetric(theme::space::PAD_X, 0.0))
        .show(ui, |ui| {
            let cap = if let Some(ref tgt_name) = data.transfer_target_name {
                format!("Transfer probability timeline on {tgt_name} · circles = correct trials, × = errors")
            } else {
                "Sliding curve = in-sample full fit · dots = unbiased out-of-fold CV trials (× = error)".into()
            };
            ui.label(egui::RichText::new(cap).size(theme::text::MICRO).color(theme::text_faint()));
        });

    // ── Sliding-window decoded class probability timeline + OOF markers ──────
    let resp = ui::bci::draw_prob_timeline(
        ui,
        &data.timeline_t,
        &data.class_names,
        &data.timeline_probs,
        &data.event_onsets,
        &data.oof_points,
        is_transfer,
        nav,
    );
    let nav_used = analysis_nav_overlay(
        ui, resp.rect, ui.id().with("bcinav"), &mut view.pending_nav, true);
    resp.clicked() || resp.dragged() || nav_used
}

/// FNV-1a fingerprint of the live signal-processing pipeline & ROI so mid-session
/// changes surface a recalibration warning instead of silently mixing features.
fn live_pipeline_sig(doc: &Document, roi: BciChannelRoi, src_ptr: usize) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mix = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };
    mix(&mut h, doc.edits.ch_kinds_sig());
    mix(&mut h, src_ptr as u64);
    mix(&mut h, roi as u64);
    mix(&mut h, doc.edits.filter_scope as u64);
    mix(&mut h, doc.edits.filters.len() as u64);
    for f in &doc.edits.filters {
        mix(&mut h, f.enabled as u64);
        if let Ok(s) = serde_json::to_string(&f.kind) {
            mix(&mut h, s.bytes().fold(0u64, |a, b| a.wrapping_mul(31).wrapping_add(b as u64)));
        }
    }
    if let Ok(s) = serde_json::to_string(&doc.edits.montage) {
        mix(&mut h, s.bytes().fold(0u64, |a, b| a.wrapping_mul(31).wrapping_add(b as u64)));
    }
    mix(&mut h, doc.edits.interp.as_ref().map_or(0, |i| i.bad.len() as u64));
    mix(&mut h, doc.edits.ica.as_ref().map_or(0, |i| i.rejected.len() as u64));
    h
}

/// Live / Replay online Riemannian BCI Decoder (`Collecting → Decoding Live`),
/// painting exact calibration windows and the live sliding decode bracket directly
/// onto the main EEG plot (`doc.bci_overlays`) so every step is unmistakable.
fn render_bci_decoder_live(ui: &mut egui::Ui, view: &mut BciView, doc: &mut Document, mains_hz: f64) -> bool {
    use crate::bci::{BciAlignKind, BciDecoderKind};
    use crate::linalg::cov_lwf;

    let Some(src) = doc.decode_source() else {
        doc.bci_overlays.clear();
        let r = ui.available_rect_before_wrap();
        return note_focus(ui, r, "Waiting for live stream…");
    };
    let fs  = src.sfreq() as f64;
    let dur = src.duration_s();
    let src_ptr = std::sync::Arc::as_ptr(&src) as *const () as usize;
    let cur_sig = live_pipeline_sig(doc, view.roi, src_ptr);

    // ── Control bar: Decoder · Alignment · Epoch · ROI · Target trials · Manual cues ─
    let mut need_refit = false;
    theme::pane_bar(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(theme::space::MD, theme::space::GAP);
            ui.label(egui::RichText::new("Decoder").small().color(theme::text_muted()));
            let cur_dec = match view.decoder {
                BciDecoderKind::Mdm             => 0,
                BciDecoderKind::TangentSpaceLda => 1,
                BciDecoderKind::XdawnRiemann    => 2,
            };
            if let Some(i) = theme::segmented_tips(
                ui,
                &[
                    ("MDM", "Minimum Distance to Mean on SPD(C)"),
                    ("TSM + LDA", "Tangent Space Mapping + Shrinkage LDA"),
                    ("xDAWN + RG", "xDAWN spatial filters + Riemannian super-trials — unlocks phase-locked P300 / ERP live decoding"),
                ],
                cur_dec,
            ) {
                let next = match i {
                    0 => BciDecoderKind::Mdm,
                    1 => BciDecoderKind::TangentSpaceLda,
                    _ => BciDecoderKind::XdawnRiemann,
                };
                if next != view.decoder {
                    view.decoder = next;
                    need_refit = true;
                }
            }

            theme::bar_divider(ui);
            ui.label(egui::RichText::new("Align").small().color(theme::text_muted()));
            let cur_aln = match view.align {
                BciAlignKind::None              => 0,
                BciAlignKind::Euclidean         => 1,
                BciAlignKind::RiemannProcrustes => 2,
            };
            if let Some(i) = theme::segmented_tips(
                ui,
                &[
                    ("None", "No online alignment"),
                    ("EA", "Causal online Euclidean Alignment: adapts R̄^(−1/2) on each new window"),
                    ("RPA", "Riemannian Procrustes Analysis"),
                ],
                cur_aln,
            ) {
                let next = match i {
                    0 => BciAlignKind::None,
                    1 => BciAlignKind::Euclidean,
                    _ => BciAlignKind::RiemannProcrustes,
                };
                if next != view.align {
                    view.align = next;
                    need_refit = true;
                }
            }
            if view.align == BciAlignKind::Euclidean {
                let is_ema = view.live.ea_ema_alpha.is_some();
                if let Some(i) = theme::segmented_tips(
                    ui,
                    &[
                        ("Exp", "Expanding arithmetic mean R̄_t (equal weight to all past trials)"),
                        ("EMA", "Exponential forgetting (α = 0.10) — tracks long-session drift"),
                    ],
                    if is_ema { 1 } else { 0 },
                ) {
                    let next = if i == 1 { Some(0.10) } else { None };
                    if next != view.live.ea_ema_alpha {
                        view.live.ea_ema_alpha = next;
                        need_refit = true;
                    }
                }
            }

            theme::bar_divider(ui);
            ui.label(egui::RichText::new("Epoch").small().color(theme::text_muted()));
            ui.add(egui::DragValue::new(&mut view.pre_s).speed(0.05).range(-1.0..=2.0).fixed_decimals(2).suffix(" s"));
            ui.label(egui::RichText::new("to").small().color(theme::text_faint()));
            ui.add(egui::DragValue::new(&mut view.post_s).speed(0.05).range(0.1..=6.0).fixed_decimals(2).suffix(" s"));
            if view.post_s < view.pre_s + 0.1 { view.post_s = view.pre_s + 0.1; }

            theme::bar_divider(ui);
            ui.label(egui::RichText::new("ROI").small().color(theme::text_muted()));
            egui::ComboBox::from_id_salt(ui.id().with("bci_live_roi"))
                .selected_text(view.roi.label())
                .width(100.0)
                .show_ui(ui, |ui| {
                    for roi in BciChannelRoi::ALL {
                        if ui.selectable_label(view.roi == roi, roi.label())
                            .on_hover_text(roi.tooltip())
                            .clicked()
                        {
                            view.roi = roi;
                        }
                    }
                });
        });

        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(theme::space::MD, theme::space::GAP);
            ui.checkbox(&mut view.live.auto_fit, "Auto-fit at")
                .on_hover_text("Automatically fit and start decoding once this many calibration windows have been captured");
            ui.add_enabled(
                view.live.auto_fit,
                egui::DragValue::new(&mut view.live.target_trials).speed(0.2).range(4..=100).suffix(" tr"),
            );

            theme::bar_divider(ui);
            if view.live.model.is_some() {
                if ui.button(format!("{}  Recalibrate", icon::ARROW_COUNTER_CLOCKWISE))
                    .on_hover_text("Discard the current model and collect fresh calibration windows from now onward")
                    .clicked()
                {
                    view.live.reset(dur);
                }
                let ev_cur = if view.live.event_locked_only { 1 } else { 0 };
                if let Some(i) = theme::segmented_tips(
                    ui,
                    &[
                        ("Continuous", "Slide decoder every 100 ms across the live stream (Motor Imagery / workload)"),
                        ("Event-locked", "Decode only on incoming event cues (recommended for phase-locked P300 / xDAWN)"),
                    ],
                    ev_cur,
                ) {
                    view.live.event_locked_only = i == 1;
                }
            } else {
                let (btn_ic, btn_lbl) = if view.live.collecting {
                    (icon::PAUSE, "Pause calib")
                } else {
                    (icon::RECORD, "Start calib")
                };
                if ui.add(egui::Button::new(format!("{btn_ic}  {btn_lbl}")).selected(view.live.collecting))
                    .on_hover_text("Capture incoming event windows [onset + pre .. onset + post] into the calibration set")
                    .clicked()
                {
                    view.live.collecting = !view.live.collecting;
                }
                if ui.add_enabled(view.live.can_fit(), egui::Button::new(format!("{}  Fit model", icon::PLAY)))
                    .on_hover_text("Fit immediately on the captured windows and begin live decoding")
                    .clicked()
                {
                    view.live.fit_now(view.decoder, view.align);
                }
                if !view.live.calib_covs.is_empty()
                    && ui.button(icon::TRASH).on_hover_text("Clear captured calibration windows and start fresh from now").clicked()
                {
                    view.live.reset(dur);
                }
            }
        });

        // ── Manual live cue bar (`CONTROL_H` aligned, never mutates `label_colors` while typing) ─
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(theme::space::MD, theme::space::GAP);
            ui.label(egui::RichText::new("Manual cue").small().color(theme::text_muted()))
                .on_hover_text("Drop a live marker right at the current stream head to capture a calibration window or test live decoding");
            ui.add(
                egui::TextEdit::singleline(&mut view.live.cue_a)
                    .vertical_align(egui::Align::Center)
                    .min_size(egui::vec2(0.0, theme::CONTROL_H))
                    .desired_width(72.0),
            );
            let col_a = view.live.existing_color(view.live.cue_a.trim())
                .map(theme::categorical)
                .unwrap_or_else(theme::accent);
            if ui
                .add(
                    egui::Button::new(egui::RichText::new(format!("+ {}", view.live.cue_a)).color(col_a))
                        .min_size(egui::vec2(0.0, theme::CONTROL_H)),
                )
                .on_hover_text("Insert this class marker at the live head right now (undoable)")
                .clicked()
                && !view.live.cue_a.trim().is_empty()
            {
                let lbl = view.live.cue_a.trim().to_string();
                doc.commit(|e| { e.add_annotation(dur, lbl); });
            }
            ui.add(
                egui::TextEdit::singleline(&mut view.live.cue_b)
                    .vertical_align(egui::Align::Center)
                    .min_size(egui::vec2(0.0, theme::CONTROL_H))
                    .desired_width(72.0),
            );
            let col_b = view.live.existing_color(view.live.cue_b.trim())
                .map(theme::categorical)
                .unwrap_or_else(theme::accent);
            if ui
                .add(
                    egui::Button::new(egui::RichText::new(format!("+ {}", view.live.cue_b)).color(col_b))
                        .min_size(egui::vec2(0.0, theme::CONTROL_H)),
                )
                .on_hover_text("Insert this class marker at the live head right now (undoable)")
                .clicked()
                && !view.live.cue_b.trim().is_empty()
            {
                let lbl = view.live.cue_b.trim().to_string();
                doc.commit(|e| { e.add_annotation(dur, lbl); });
            }
        });
    });
    if need_refit && view.live.model.is_some() {
        view.live.fit_now(view.decoder, view.align);
    }

    // Warn cleanly if filters/montage/ROI changed after calibration began.
    if view.live.pipeline_sig.is_some_and(|s| s != cur_sig) {
        theme::pane_card(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    egui::RichText::new(format!(
                        "{} Signal pipeline or ROI changed since calibration — features may be mismatched.",
                        icon::WARNING
                    ))
                    .small()
                    .color(theme::warn()),
                );
                if theme::chip_toggle(ui, "Recalibrate now", false, None).clicked() {
                    view.live.reset(dur);
                }
            });
        });
    }

    // Surface `fit_now` failure clearly if any.
    if let Some(ref err_msg) = view.live.fit_error {
        theme::pane_card(ui, |ui| {
            ui.label(
                egui::RichText::new(format!("{} {err_msg}", icon::WARNING))
                    .small()
                    .color(theme::error()),
            );
        });
    }

    // Helper: pick scalp-EEG channels once using `doc.bci_eligible_channels` + `view.roi`.
    let m_slice = doc.montage.as_deref().map(Vec::as_slice);
    let roi = view.roi;
    let ensure_picked = |picked: &mut Vec<usize>, picked_names: &mut Vec<String>, cache: &PlotCache| {
        if !picked.is_empty() { return; }
        let proj = doc.edits.channel_projection(&cache.channel_names);
        let eligible = doc.bci_eligible_channels(&cache.channel_names, Some(&proj));
        let sel = roi.select_channels(&eligible);
        *picked = sel.iter().map(|(i, _)| *i).collect();
        *picked_names = sel.into_iter().map(|(_, n)| n).collect();
    };

    // Helper: extract uniformly sampled epoch `seg[c][t]` over [t0, t1] from the live stream.
    let extract_seg = |t0: f64, t1: f64, picked: &mut Vec<usize>, picked_names: &mut Vec<String>| -> Option<Vec<Vec<f64>>> {
        if t0 < 0.0 || t1 > dur || t1 <= t0 + 0.05 || fs <= 0.0 { return None; }
        let times = crate::dsp::epoch::grid(0.0, t1 - t0, fs);
        if times.len() < 4 { return None; }
        let wsamp  = ((t1 - t0) * fs).ceil() as usize;
        let target = (wsamp.saturating_mul(8)).max(65_536);
        let cache  = src.decode_view(t0, t1, target, None, m_slice, doc.chain.as_deref(), doc.montage_fast.as_ref());
        ensure_picked(picked, picked_names, &cache);
        if picked.len() < 2 { return None; }
        let seg: Vec<Vec<f64>> = picked.iter()
            .map(|&ci| times.iter().map(|&tr| cache.value_at(ci, t0 + tr).unwrap_or(0.0)).collect())
            .collect();
        Some(seg)
    };

    // ── Ingest any newly completed non-BAD event markers from the live stream ─
    let pre_s = view.pre_s;
    let post_s = view.post_s;
    let win_len = (post_s - pre_s).max(0.25);

    let calib_floor = view.live.calib_start_s;
    let mut filling_now: Vec<(f64, f64, String, f32)> = Vec::new();
    if view.live.model.is_none() && view.live.collecting {
        for a in &doc.edits.annotations {
            if a.text.trim().is_empty() || ui::annotations::is_bad_label(&a.text) { continue; }
            if a.onset_s < calib_floor || view.live.seen_ann_ids.contains(&a.id) { continue; }
            let w0 = (a.onset_s + pre_s).max(0.0);
            let w1 = a.onset_s + post_s;
            if dur >= w0 && dur < w1 {
                let pct = ((dur - w0) / (w1 - w0).max(1e-3)).clamp(0.0, 1.0) as f32;
                filling_now.push((w0, dur, a.text.clone(), pct));
            }
        }
    }

    let completed_anns: Vec<(u64, f64, String)> = doc.edits.annotations.iter()
        .filter(|a| {
            !a.text.trim().is_empty()
                && !ui::annotations::is_bad_label(&a.text)
                && a.onset_s >= calib_floor
                && !view.live.seen_ann_ids.contains(&a.id)
                && dur >= a.onset_s + post_s
        })
        .map(|a| (a.id, a.onset_s, a.text.clone()))
        .collect();

    for (ann_id, onset_s, label) in completed_anns {
        view.live.seen_ann_ids.insert(ann_id);
        let w0 = onset_s + pre_s;
        let w1 = onset_s + post_s;
        if view.live.model.is_none() {
            if !view.live.collecting { continue; }
            let Some(seg) = extract_seg(w0, w1, &mut view.live.picked_ch, &mut view.live.picked_names) else {
                continue;
            };
            let Some(raw_cov) = cov_lwf(&seg) else {
                continue;
            };
            if view.live.pipeline_sig.is_none() {
                view.live.pipeline_sig = Some(cur_sig);
            }
            view.live.color_for(&label);
            view.live.captured_windows.push(super::bci_view::CapturedWindow {
                start_s: w0,
                end_s:   w1,
                label:   label.clone(),
            });
            view.live.calib_covs.push(raw_cov);
            view.live.calib_trials.push(seg);
            view.live.calib_labels.push(label.clone());
            *view.live.calib_counts.entry(label).or_default() += 1;
            if view.live.auto_fit
                && view.live.calib_covs.len() >= view.live.target_trials
                && view.live.can_fit()
            {
                view.live.fit_now(view.decoder, view.align);
            }
        } else if let Ok(true_ci) = view.live.classes.binary_search(&label) {
            let Some(seg) = extract_seg(w0, w1, &mut view.live.picked_ch, &mut view.live.picked_names) else {
                continue;
            };
            let Some(raw_cov) = view.live.featurize_window(&seg) else {
                continue;
            };
            let aligned_cov = if let Some(ea) = &mut view.live.ea {
                let _ = ea.update_cov(&raw_cov);
                ea.align_cov(&raw_cov).unwrap_or(raw_cov)
            } else if let Some(rpa) = &view.live.rpa {
                rpa.transform(&raw_cov).unwrap_or(raw_cov)
            } else {
                raw_cov
            };
            if let Some(probs) = view.live.model.as_ref().and_then(|m| m.predict_proba(&aligned_cov)) {
                let pvec: Vec<f64> = (0..view.live.classes.len())
                    .map(|ci| probs.iter().find(|&&(c, _)| c == ci).map_or(0.0, |&(_, p)| p))
                    .collect();
                let (pred_ci, conf) = pvec.iter().enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map_or((0, 0.0), |(i, &p)| (i, p));
                let ok = pred_ci == true_ci;
                view.live.online_total += 1;
                if ok { view.live.online_correct += 1; }
                if let Some(slot) = view.live.online_per_cls.get_mut(true_ci) {
                    slot.1 += 1;
                    if ok { slot.0 += 1; }
                }
                let pred_lbl = view.live.classes.get(pred_ci).cloned().unwrap_or_default();
                view.live.last_verdict = Some((label.clone(), pred_lbl.clone(), ok));
                view.live.verdict_log.push_front((onset_s, label, pred_lbl, ok, conf));
                while view.live.verdict_log.len() > 8 {
                    view.live.verdict_log.pop_back();
                }
                if view.live.event_locked_only {
                    view.live.latest_probs = pvec.clone();
                    view.live.history.push_back((dur, pvec));
                    let cutoff = dur - 20.0;
                    while view.live.history.front().is_some_and(|&(t, _)| t < cutoff) {
                        view.live.history.pop_front();
                    }
                }
                if let Some(ev_vec) = view.live.recent_events.get_mut(true_ci) {
                    ev_vec.push(onset_s);
                    let cutoff = dur - 25.0;
                    ev_vec.retain(|&t| t >= cutoff);
                }
            }
        }
    }

    // ── Publish exact shaded bands & live bracket onto the main EEG plot ──────
    let mut overlays = Vec::new();
    for cw in &view.live.captured_windows {
        if cw.end_s >= dur - 60.0 {
            let ci = view.live.color_of(&cw.label);
            overlays.push(ui::plot::BciOverlaySpan {
                start_s:     cw.start_s,
                end_s:       cw.end_s,
                class_color: Some(ci),
                label:       format!("CAL · {}", cw.label),
                active:      false,
            });
        }
    }
    for &(w0, w_cur, ref lbl, pct) in &filling_now {
        let ci = view.live.color_for(lbl);
        overlays.push(ui::plot::BciOverlaySpan {
            start_s:     w0,
            end_s:       w_cur,
            class_color: Some(ci),
            label:       format!("CAPTURING · {lbl} {:.0}%", pct * 100.0),
            active:      true,
        });
    }

    let x_hi = dur.max(20.0);
    let x_lo = (x_hi - 20.0).max(0.0);
    let mut plot_calib_spans: Vec<(f64, f64, usize, bool)> = Vec::new();
    for cw in &view.live.captured_windows {
        if cw.end_s >= x_lo {
            plot_calib_spans.push((cw.start_s, cw.end_s, view.live.color_of(&cw.label), false));
        }
    }
    for &(w0, w_cur, ref lbl, _) in &filling_now {
        if w_cur >= x_lo {
            plot_calib_spans.push((w0, w_cur, view.live.color_for(lbl), true));
        }
    }

    // ── Phase 1: Collecting calibration windows ───────────────────────────────
    if view.live.model.is_none() {
        doc.bci_overlays = overlays;
        let collected = view.live.calib_covs.len();
        let target = view.live.target_trials.max(4);
        ui.add_space(theme::space::XS);
        theme::pane_card(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                let (badge, col) = if view.live.collecting {
                    (format!("{}  CALIBRATING", icon::TARGET), theme::warn())
                } else {
                    (format!("{}  CALIBRATION PAUSED", icon::PAUSE_CIRCLE), theme::text_muted())
                };
                ui.label(egui::RichText::new(badge).strong().color(col));
                let since = if view.live.calib_start_s > 0.0 {
                    format!("  ·  since {:.1}s", view.live.calib_start_s)
                } else {
                    String::new()
                };
                ui.label(egui::RichText::new(format!(
                    "{collected} / {target} windows  ·  [{:+.2}..{:+.2} s]{since}",
                    pre_s, post_s
                )).small().monospace().color(theme::text_muted()));
            });

            let slot_captured: Vec<(f64, f64, &str, usize)> = view.live.captured_windows.iter()
                .map(|cw| (cw.start_s, cw.end_s, cw.label.as_str(), view.live.color_of(&cw.label)))
                .collect();
            let slot_filling = filling_now.first()
                .map(|&(_, _, ref lbl, pct)| (pct, view.live.color_of(lbl), lbl.as_str()));
            ui::bci::draw_calib_slots(ui, target, &slot_captured, slot_filling);

            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(theme::space::GAP, theme::space::GAP);
                if view.live.calib_counts.is_empty() && filling_now.is_empty() {
                    ui.label(egui::RichText::new(
                        "Waiting for markers — windows shade onto the EEG trace & timeline below, \
                         or click '+ Rest' / '+ Task' to mark manually.",
                    ).small().color(theme::text_muted()));
                } else {
                    let mut sorted: Vec<(&String, &usize)> = view.live.calib_counts.iter().collect();
                    sorted.sort_by(|a, b| a.0.cmp(b.0));
                    for (k, v) in &sorted {
                        let col = theme::categorical(view.live.color_of(k));
                        let _ = theme::chip_kv(ui, k, col, &v.to_string(), theme::text_primary());
                    }
                    if let Some(&(w0, w_cur, ref lbl, pct)) = filling_now.first() {
                        let col = theme::categorical(view.live.color_of(lbl));
                        ui.label(egui::RichText::new(format!(
                            "·  {} {lbl} [{w0:.1}–{w_cur:.1}s · {:.0}%]",
                            icon::CARET_RIGHT, pct * 100.0
                        )).small().color(col));
                    }
                }
            });
            let no_filter = !doc.edits.filters.iter().any(|f| f.enabled);
            let mut live_apply_band: Option<(f64, f64)> = None;
            if view.live.calib_counts.len() > 4 {
                ui.label(egui::RichText::new(format!(
                    "Note: Saw {} distinct event labels — BCI works best with 2–4 clean class labels.",
                    view.live.calib_counts.len()
                )).small().color(theme::warn()));
            }
            if no_filter {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(theme::space::GAP, theme::space::SM);
                    ui.label(egui::RichText::new(
                        "No filter active (applying resets partial calibration):"
                    ).small().color(theme::warn()));
                    if theme::chip_toggle(ui, "Apply MI 8–30 Hz", false, None).clicked() {
                        live_apply_band = Some((8.0, 30.0));
                    }
                    if theme::chip_toggle(ui, "Apply P300 0.5–15 Hz", false, None).clicked() {
                        live_apply_band = Some((0.5, 15.0));
                    }
                });
            }
            if let Some(band) = live_apply_band {
                if fs > 0.0 {
                    let mains = doc.info.as_ref().and_then(|i| i.power_line_hz).unwrap_or(mains_hz);
                    let specs = crate::dsp::band_preset(band, mains, fs);
                    doc.commit(|e| e.set_filters(specs));
                    if !view.live.calib_covs.is_empty() {
                        view.live.reset(dur);
                    }
                }
            }
        });
        let nav = view.pending_nav.take();
        let resp = ui::bci::draw_live_prob_timeline(
            ui, (x_lo, x_hi), dur, &plot_calib_spans, &[], &[], &[], &[], nav, &mut view.live_follow,
        );
        let nav_used = bci_nav_overlay(
            ui, resp.rect, ui.id().with("bcilivenav_cal"), &mut view.pending_nav, &mut view.live_follow, true,
        );
        return resp.clicked() || resp.dragged() || nav_used;
    }

    // ── Phase 2: Decoding Live (sliding window every 100 ms unless Event-locked) ─
    if !view.live.event_locked_only
        && dur >= win_len
        && (dur - view.live.last_eval_t >= 0.10 || view.live.last_eval_t > dur)
    {
        view.live.last_eval_t = dur;
        if let Some(raw_cov) = extract_seg(dur - win_len, dur, &mut view.live.picked_ch, &mut view.live.picked_names)
            .and_then(|seg| view.live.featurize_window(&seg))
        {
            let aligned = if let Some(ea) = &view.live.ea {
                ea.align_cov(&raw_cov).unwrap_or(raw_cov)
            } else if let Some(rpa) = &view.live.rpa {
                rpa.transform(&raw_cov).unwrap_or(raw_cov)
            } else {
                raw_cov
            };
            if let Some(probs) = view.live.model.as_ref().and_then(|m| m.predict_proba(&aligned)) {
                let pvec: Vec<f64> = (0..view.live.classes.len())
                    .map(|ci| probs.iter().find(|&&(c, _)| c == ci).map_or(0.0, |&(_, p)| p))
                    .collect();
                view.live.latest_probs = pvec.clone();
                view.live.history.push_back((dur, pvec));
                let cutoff = dur - 20.0;
                while view.live.history.front().is_some_and(|&(t, _)| t < cutoff) {
                    view.live.history.pop_front();
                }
            }
        }
    }

    // Paint the live sliding-window decode bracket [dur - win_len .. dur] onto the EEG plot!
    if dur >= win_len {
        let best_lbl = view.live.latest_probs.iter().enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .and_then(|(ci, &p)| view.live.classes.get(ci).map(|n| format!("DECODE · {n} {:.0}%", p * 100.0)))
            .unwrap_or_else(|| format!("DECODE ({win_len:.1} s)"));
        overlays.push(ui::plot::BciOverlaySpan {
            start_s:     (dur - win_len).max(0.0),
            end_s:       dur,
            class_color: None,
            label:       best_lbl,
            active:      true,
        });
    }
    doc.bci_overlays = overlays;

    // ── Status, model quality (δ_R separation) & online hit-rate strip (`chip_kv`) ─
    theme::pane_card(ui, |ui| {
        ui.spacing_mut().item_spacing.y = theme::space::SM;
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(theme::space::GAP, theme::space::GAP);
            // Painted filled dot + DECODING LIVE (no hollow icon::CIRCLE).
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = theme::space::SM;
                let (drect, _) = ui.allocate_exact_size(egui::vec2(10.0, theme::CHIP_H), egui::Sense::hover());
                ui.painter().circle_filled(drect.center(), 4.0, theme::asr_clean());
                ui.label(egui::RichText::new("DECODING LIVE").strong().color(theme::asr_clean()));
            });
            theme::chip_kv(
                ui,
                "Calib",
                theme::text_muted(),
                &format!("{} win · {} ch", view.live.captured_windows.len(), view.live.picked_ch.len()),
                theme::text_primary(),
            )
            .on_hover_text(format!("Picked channels ({}):\n{}", view.roi.label(), view.live.picked_names.join(", ")));
            if let Some(sep) = view.live.class_separation {
                let (qual, qcol) = if sep >= 0.8 {
                    ("strong", theme::asr_clean())
                } else if sep >= 0.3 {
                    ("mod", theme::accent())
                } else {
                    ("low", theme::warn())
                };
                theme::chip_kv(ui, "δ_R", theme::text_muted(), &format!("{sep:.2} ({qual})"), qcol)
                    .on_hover_text("Mean pairwise AIRM geodesic distance between calibrated class Karcher means (higher = better separation)");
            }
            if let Some(ea) = &view.live.ea {
                let mode = if view.live.ea_ema_alpha.is_some() { "EMA" } else { "Exp" };
                theme::chip_kv(ui, "EA", theme::text_muted(), &format!("{mode} · {} tr", ea.count()), theme::text_muted());
            }
            if view.live.online_total > 0 {
                let acc = 100.0 * view.live.online_correct as f64 / view.live.online_total as f64;
                let seen_cls: Vec<(usize, usize)> = view.live.online_per_cls.iter()
                    .copied().filter(|&(_, tot)| tot > 0).collect();
                let bal_opt = if seen_cls.len() >= 2 {
                    let b = seen_cls.iter().map(|&(ok, tot)| ok as f64 / tot as f64).sum::<f64>()
                        / seen_cls.len() as f64;
                    Some(b * 100.0)
                } else {
                    None
                };
                let val_str = match bal_opt {
                    Some(bal) => format!("{acc:.0}% · bal {bal:.0}% ({}/{})", view.live.online_correct, view.live.online_total),
                    None      => format!("{acc:.0}% ({}/{})", view.live.online_correct, view.live.online_total),
                };
                theme::chip_kv(ui, "Online", theme::text_muted(), &val_str, theme::accent());
                if view.live.online_total >= 4 {
                    let k_cls = view.live.classes.len().max(2);
                    let maj = view.live.online_per_cls.iter().map(|&(_, t)| t).max().unwrap_or(0) as f64
                        / view.live.online_total as f64;
                    let p0 = maj.max(1.0 / k_cls as f64);
                    let pval = crate::bci::binomial_p_value(
                        view.live.online_correct, view.live.online_total, p0,
                    );
                    let (st, sc) = if pval < 0.05 {
                        (format!("p={pval:.3} · sig"), theme::asr_clean())
                    } else {
                        (format!("p={pval:.2} · n.s."), theme::warn())
                    };
                    theme::chip_badge(ui, &st, sc);
                }
            }
        });
        if !view.live.verdict_log.is_empty() {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(theme::space::SM, theme::space::SM);
                ui.label(egui::RichText::new("Recent trials").small().color(theme::text_faint()));
                for &(t_s, ref t_lbl, ref p_lbl, ok, conf) in view.live.verdict_log.iter().take(6) {
                    let (mark, col) = if ok { (icon::CHECK, theme::asr_clean()) } else { (icon::X, theme::error()) };
                    theme::chip_badge(ui, &format!("{mark} {p_lbl}"), col)
                        .on_hover_text(format!("t = {t_s:.2} s\nTrue: {t_lbl}\nPred: {p_lbl} ({:.0}%)", conf * 100.0));
                }
            });
        }
        if view.live.min_calib_class > 0 && view.live.min_calib_class < 5 {
            ui.label(egui::RichText::new(format!(
                "Note: Only {} calibration trial(s) in smallest class — collect ≥ 5–10/class for stable live decoding.",
                view.live.min_calib_class
            )).small().color(theme::warn()));
        }
    });

    egui::Frame::none()
        .inner_margin(egui::Margin::symmetric(theme::space::PAD_X, theme::space::XS))
        .show(ui, |ui| {
            ui::bci::draw_live_prob_readout(ui, &view.live.classes, &view.live.latest_probs);
        });

    let times: Vec<f64> = view.live.history.iter().map(|(t, _)| *t).collect();
    let k = view.live.classes.len();
    let probs_per_cls: Vec<Vec<f64>> = (0..k).map(|ci| {
        view.live.history.iter().map(|(_, p)| p.get(ci).copied().unwrap_or(0.0)).collect()
    }).collect();
    let nav = view.pending_nav.take();
    let resp = ui::bci::draw_live_prob_timeline(
        ui, (x_lo, x_hi), dur, &plot_calib_spans,
        &times, &view.live.classes, &probs_per_cls, &view.live.recent_events, nav, &mut view.live_follow,
    );
    let nav_used = bci_nav_overlay(
        ui, resp.rect, ui.id().with("bcilivenav_dec"), &mut view.pending_nav, &mut view.live_follow, true,
    );
    resp.clicked() || resp.dragged() || nav_used
}

/// Render an ICA review pane: a grid of component scalp maps (click to select),
/// the selected component's activation + spectrum, and per-component reject
/// toggles.  Rejecting components commits an `IcaSpec` into the document's edits,
/// which cleans the signal everywhere via the shared channel-remap machinery.
/// Returns whether the body was interacted with (so the tile focuses).
fn render_ica(ui: &mut egui::Ui, view: &mut IcaView, doc: &mut Document) -> bool {
    let rect0 = ui.available_rect_before_wrap();
    // Need a finished decomposition (a spec change kicks off a background rebuild).
    let Some(data) = doc.ica.value.clone() else {
        return ui::loading::Busy::new("Computing ICA").centered_focus(ui, rect0);
    };
    let model = &data.model;
    let n = model.n_components();
    if n == 0 {
        return note_focus(ui, rect0,
            "ICA could not decompose this data (needs at least two channels)");
    }

    // Current rejected set — from the committed spec, but only if it's for *this*
    // decomposition (a stale spec from an earlier fit doesn't apply).
    let mut rejected: Vec<usize> = doc.edits.ica.as_ref()
        .filter(|s| Arc::ptr_eq(&s.model, model))
        .map(|s| s.rejected.clone())
        .unwrap_or_default();

    // Each channel's disc position (measured electrodes, else the 10-20 table),
    // shared across every component map.
    let positions: Vec<Option<[f32; 2]>> = model.names.iter().map(|name| {
        doc.electrodes.as_ref()
            .and_then(|m| m.get(&crate::topo::match_key(name)).copied())
            .or_else(|| crate::topo::lookup(name))
            .map(|e| e.pos2)
    }).collect();
    // Auto-select IC0 (highest scalp variance) once the decomposition lands so
    // the detail charts are immediately populated instead of an empty half-pane.
    if view.selected.is_none() || view.selected.is_some_and(|c| c >= n) {
        view.selected = Some(0);
    }

    let mut interacted = false;
    let mut changed = false;

    let class_color = |cls: crate::ica::classify::IcClass| -> egui::Color32 {
        use crate::ica::classify::IcClass;
        match cls {
            IcClass::Eye | IcClass::Heart => theme::error(),
            IcClass::Muscle | IcClass::Line | IcClass::ChannelNoise => theme::warn(),
            IcClass::Brain => theme::text_faint(),
        }
    };
    let draw_class_badge = |ui: &mut egui::Ui, score: Option<&crate::ica::classify::IcScore>| {
        if let Some(sc) = score {
            if sc.class.is_artifact() {
                let col = class_color(sc.class);
                let resp = egui::Frame::none()
                    .fill(col.gamma_multiply(0.14))
                    .stroke(egui::Stroke::new(theme::BORDER_W, col.gamma_multiply(0.55)))
                    .rounding(theme::RADIUS_SM)
                    .inner_margin(egui::Margin::symmetric(5.0, 1.0))
                    .show(ui, |ui| {
                        ui.label(egui::RichText::new(sc.class.label()).small().strong().color(col));
                    })
                    .response;
                if !sc.reason.is_empty() {
                    let _ = resp.on_hover_text(&sc.reason);
                }
            } else {
                let resp = ui.label(egui::RichText::new("Brain").small().color(theme::text_faint()));
                if !sc.reason.is_empty() {
                    let _ = resp.on_hover_text(&sc.reason);
                }
            }
        }
    };

    // Keyboard review shortcuts when pointer is over the ICA pane and no text field is active.
    if !ui.ctx().wants_keyboard_input() && ui.rect_contains_pointer(rect0) {
        if ui.input(|i| i.key_pressed(egui::Key::ArrowRight)) {
            view.selected = Some(view.selected.map_or(0, |c| (c + 1).min(n - 1)));
            interacted = true;
        } else if ui.input(|i| i.key_pressed(egui::Key::ArrowLeft)) {
            view.selected = Some(view.selected.map_or(0, |c| c.saturating_sub(1)));
            interacted = true;
        } else if ui.input(|i| i.key_pressed(egui::Key::R)) {
            if let Some(c) = view.selected.filter(|&c| c < n) {
                if rejected.contains(&c) { rejected.retain(|&x| x != c); } else { rejected.push(c); }
                changed = true;
                interacted = true;
            }
        }
    }

    // ── Control bar ───────────────────────────────────────────────────────────
    let total_ch = model.cols.len();
    let artifact_indices: Vec<usize> = data.scores.iter().enumerate()
        .filter_map(|(i, s)| s.class.is_artifact().then_some(i))
        .collect();
    let rej_var_pct: f64 = rejected.iter()
        .filter_map(|&c| data.var_explained.get(c))
        .sum::<f64>() * 100.0;

    theme::pane_bar_wrapped(ui, |ui| {
        ui.label(egui::RichText::new("Method").small().color(theme::text_muted()));
        let cur_m = match view.method {
            crate::ica::IcaMethod::FastIca    => 0,
            crate::ica::IcaMethod::ExtInfomax => 1,
        };
        if let Some(i) = theme::segmented(ui, &["FastICA", "Ext. Infomax"], cur_m) {
            view.method = if i == 1 {
                crate::ica::IcaMethod::ExtInfomax
            } else {
                crate::ica::IcaMethod::FastIca
            };
            interacted = true;
        }
        theme::bar_divider(ui);

        if total_ch > 15 {
            ui.label(egui::RichText::new("Components").small().color(theme::text_muted()));
            let effective = view.n_components.filter(|&c| c < total_ch);
            let cur_lbl = match effective {
                Some(c) => format!("{c} / {total_ch}"),
                None    => format!("All ({total_ch})"),
            };
            let mut chosen = effective;
            egui::ComboBox::from_id_salt(ui.id().with("ica_ncomp"))
                .selected_text(cur_lbl)
                .width(88.0)
                .show_ui(ui, |ui| {
                    for &preset in &[15usize, 20, 30, 40] {
                        if preset < total_ch {
                            let lbl = format!("{preset} (PCA)");
                            if ui.selectable_value(&mut chosen, Some(preset), lbl).clicked() {
                                interacted = true;
                            }
                        }
                    }
                    if ui.selectable_value(&mut chosen, None, format!("All ({total_ch})")).clicked() {
                        interacted = true;
                    }
                })
                .response
                .on_hover_text("Number of independent components to extract (top PCA subspace for fast, rank-safe fits)");
            if chosen != effective {
                view.n_components = chosen;
            }
        } else {
            let _ = theme::chip_kv(ui, "Components", theme::text_muted(), &n.to_string(), theme::text_primary());
        }

        if data.pca_rank > 0 && data.pca_rank < total_ch {
            let tag = format!("rank {}/{} · {:.0}% var", data.pca_rank, total_ch, data.pca_var_frac * 100.0);
            ui.label(egui::RichText::new(tag).small().num().color(theme::text_faint()))
                .on_hover_text("Retained PCA subspace rank and fraction of total EEG variance captured");
        } else if n < total_ch && data.pca_var_frac > 0.0 {
            let tag = format!("{:.0}% var", data.pca_var_frac * 100.0);
            ui.label(egui::RichText::new(tag).small().num().color(theme::text_faint()))
                .on_hover_text("Fraction of total EEG variance captured by the retained PCA components");
        }

        if data.hp_applied {
            egui::Frame::none()
                .fill(theme::surface())
                .stroke(egui::Stroke::new(theme::BORDER_W, theme::border()))
                .rounding(theme::RADIUS_SM)
                .inner_margin(egui::Margin::symmetric(5.0, 1.0))
                .show(ui, |ui| {
                    ui.label(egui::RichText::new("1 Hz HP fit").small().color(theme::text_muted()));
                })
                .response
                .on_hover_text("Internal 1.0 Hz zero-phase high-pass applied to the ICA fit copy (Winkler et al. 2015); your filter chain is unchanged");
        }

        let (conv_txt, conv_col) = if data.converged {
            (format!("{} iter", data.n_iter), theme::text_faint())
        } else {
            (format!("max iter ({})", data.n_iter), theme::warn())
        };
        ui.label(egui::RichText::new(conv_txt).small().num().color(conv_col))
            .on_hover_text(format!(
                "{} fitted on {} samples ({})",
                data.method.label(),
                data.n_fit_samples,
                if data.converged { "converged" } else { "reached iteration cap" }
            ));

        theme::bar_divider(ui);
        let rej_col = if rejected.is_empty() { theme::text_primary() } else { theme::error() };
        let rej_lbl = if rejected.is_empty() { theme::text_muted() } else { theme::error() };
        let rej_val = if rejected.is_empty() {
            "0".to_string()
        } else {
            format!("{} ({:.0}%)", rejected.len(), rej_var_pct)
        };
        let _ = theme::chip_kv(ui, "Rejected", rej_lbl, &rej_val, rej_col);

        let n_art = artifact_indices.len();
        if ui.add_enabled(n_art > 0, egui::Button::new(format!("Auto-flag ({n_art})")))
            .on_hover_text("Flag components classified as Eye, Heart, Muscle, Line, or Channel Noise for rejection (review before exporting)")
            .clicked()
        {
            for idx in &artifact_indices {
                if !rejected.contains(idx) {
                    rejected.push(*idx);
                }
            }
            changed = true;
            interacted = true;
        }

        if ui.add_enabled(!rejected.is_empty(), egui::Button::new("Clear all")).clicked() {
            rejected.clear();
            changed = true;
            interacted = true;
        }

        if doc.ica.rx.is_some() {
            theme::bar_divider(ui);
            ui.spinner();
            ui.label(egui::RichText::new("Refitting…").small().color(theme::text_muted()));
        }
    });

    // ── Component grid (scrollable, shrinks cleanly for small channel counts) ──
    const CARD_W: f32 = 120.0;
    const MAP_SZ: f32 = 86.0;
    let avail = ui.available_rect_before_wrap();
    let max_grid_h = (avail.height() * 0.46).max(180.0);
    let inner_w = (avail.width() - theme::space::PAD_X * 2.0).max(CARD_W);
    let cols = ((inner_w / (CARD_W + theme::space::MD)).floor() as usize).max(1);

    egui::Frame::none()
        .inner_margin(egui::Margin::symmetric(theme::space::PAD_X, theme::space::GAP))
        .show(ui, |ui| {
            egui::ScrollArea::vertical()
                .id_salt(ui.id().with("ica_grid_scroll"))
                .max_height(max_grid_h)
                .auto_shrink([false, true])
                .show(ui, |ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(theme::space::MD, theme::space::MD);
                    for chunk in (0..n).collect::<Vec<_>>().chunks(cols) {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing = egui::vec2(theme::space::MD, theme::space::MD);
                            for &c in chunk {
                                let is_sel = view.selected == Some(c);
                                let is_rej = rejected.contains(&c);
                                let pct = data.var_explained.get(c).copied().unwrap_or(0.0) * 100.0;
                                let score = data.scores.get(c);
                                let vals = model.map(c);
                                let markers: Vec<([f32; 2], f32)> = positions.iter().zip(&vals)
                                    .filter_map(|(p, &v)| p.map(|pp| (pp, v as f32)))
                                    .collect();
                                // Per-component symmetric scale computed strictly over positioned
                                // scalp electrodes so unpositioned auxiliary channels never wash
                                // out the scalp topography.
                                let comp_vmax = markers.iter().fold(1e-6f32, |a, &(_, v)| a.max(v.abs()));

                                let fill = if is_rej {
                                    theme::error().gamma_multiply(0.08)
                                } else if is_sel {
                                    theme::accent_weak().gamma_multiply(0.45)
                                } else {
                                    theme::surface()
                                };
                                let stroke = if is_sel {
                                    egui::Stroke::new(2.0, theme::accent())
                                } else if is_rej {
                                    egui::Stroke::new(1.5, theme::error().gamma_multiply(0.75))
                                } else {
                                    egui::Stroke::new(theme::BORDER_W, theme::border())
                                };

                                egui::Frame::none()
                                    .fill(fill)
                                    .stroke(stroke)
                                    .rounding(theme::RADIUS)
                                    .inner_margin(egui::Margin::same(theme::space::GAP))
                                    .show(ui, |ui| {
                                        let card_inner_w = CARD_W - theme::space::GAP * 2.0;
                                        ui.vertical(|ui| {
                                            ui.set_min_width(card_inner_w);
                                            ui.set_max_width(card_inner_w);
                                            ui.spacing_mut().item_spacing.y = theme::space::SM;

                                            // Card header: component id + % scalp variance
                                            ui.allocate_ui_with_layout(
                                                egui::vec2(card_inner_w, 18.0),
                                                egui::Layout::left_to_right(egui::Align::Center),
                                                |ui| {
                                                    ui.label(egui::RichText::new(format!("IC{c}"))
                                                        .small().strong()
                                                        .color(if is_rej { theme::error() } else { theme::text_primary() }));
                                                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                                        let pct_txt = if pct >= 10.0 {
                                                            format!("{pct:.0}%")
                                                        } else {
                                                            format!("{pct:.1}%")
                                                        };
                                                        ui.label(egui::RichText::new(pct_txt)
                                                            .small().num().color(theme::text_faint()));
                                                    });
                                                },
                                            );

                                            // Centered scalp topography thumbnail (click to inspect)
                                            ui.vertical_centered(|ui| {
                                                let (map_rect, resp) = ui.allocate_exact_size(
                                                    egui::vec2(MAP_SZ, MAP_SZ), egui::Sense::click());
                                                let tip = match score {
                                                    Some(sc) if !sc.reason.is_empty() =>
                                                        format!("IC{c} ({pct:.1}% var) · {}: {}", sc.class.label(), sc.reason),
                                                    _ => format!("Inspect IC{c} ({pct:.1}% scalp variance)"),
                                                };
                                                let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand)
                                                    .on_hover_text(tip);
                                                let painter = ui.painter_at(map_rect);
                                                ui::ica::mini_map(&painter, map_rect, &markers, comp_vmax);
                                                if resp.clicked() {
                                                    view.selected = Some(c);
                                                    interacted = true;
                                                }
                                            });

                                            // Consistent-height biophysical category slot
                                            ui.allocate_ui_with_layout(
                                                egui::vec2(card_inner_w, 18.0),
                                                egui::Layout::centered_and_justified(egui::Direction::LeftToRight),
                                                |ui| {
                                                    draw_class_badge(ui, score);
                                                },
                                            );

                                            // Explicit Reject / Rejected toggle chip
                                            ui.vertical_centered(|ui| {
                                                let (lbl, dot) = if is_rej {
                                                    ("Rejected", Some(theme::error()))
                                                } else {
                                                    ("Reject", None)
                                                };
                                                if theme::chip_toggle(ui, lbl, is_rej, dot)
                                                    .on_hover_text(if is_rej {
                                                        "Click to keep this component in the signal (R)"
                                                    } else {
                                                        "Click to reject (remove) this component from the signal (R)"
                                                    })
                                                    .clicked()
                                                {
                                                    if is_rej {
                                                        rejected.retain(|&x| x != c);
                                                    } else {
                                                        rejected.push(c);
                                                    }
                                                    changed = true;
                                                    interacted = true;
                                                }
                                            });
                                        });
                                    });
                            }
                        });
                    }
                });
        });

    // ── Selected-component detail: header bar + enlarged map, activation & PSD ─
    if let Some(c) = view.selected.filter(|&c| c < n) {
        let color = ui::spectrum::curve_color(c);
        let pct = data.var_explained.get(c).copied().unwrap_or(0.0) * 100.0;
        let is_rej = rejected.contains(&c);
        let score = data.scores.get(c);

        // Top hairline divider into detail strip
        let sep_r = ui.available_rect_before_wrap();
        ui.painter().line_segment(
            [egui::pos2(sep_r.left(), sep_r.top()), egui::pos2(sep_r.right(), sep_r.top())],
            egui::Stroke::new(theme::BORDER_W, theme::border()),
        );
        theme::pane_bar_wrapped(ui, |ui| {
            ui.label(egui::RichText::new(format!("IC{c}"))
                .strong().color(if is_rej { theme::error() } else { theme::text_primary() }));
            draw_class_badge(ui, score);
            ui.label(egui::RichText::new(format!("{pct:.1}% scalp var"))
                .small().num().color(theme::text_muted()));
            if let Some(sc) = score.filter(|s| !s.reason.is_empty()) {
                ui.label(egui::RichText::new(format!("· {}", sc.reason))
                    .small().color(theme::text_faint()));
            }
            theme::bar_divider(ui);
            let btn_txt = if is_rej {
                egui::RichText::new(format!("{}  Keep IC{c}", icon::ARROW_COUNTER_CLOCKWISE))
                    .color(theme::accent())
            } else {
                egui::RichText::new(format!("{}  Reject IC{c}", icon::PROHIBIT))
                    .color(theme::error())
            };
            if ui.button(btn_txt)
                .on_hover_text("Toggle whether this component is subtracted from the cleaned EEG (shortcut: R)")
                .clicked()
            {
                if is_rej { rejected.retain(|&x| x != c); } else { rejected.push(c); }
                changed = true;
                interacted = true;
            }
            theme::bar_divider(ui);
            ui.label(egui::RichText::new("PSD").small().color(theme::text_muted()));
            if let Some(i) = theme::segmented(ui, &["0–60 Hz", "Full"], if view.psd_full { 1 } else { 0 }) {
                view.psd_full = i == 1;
                interacted = true;
            }
        });

        let vals = model.map(c);
        let markers: Vec<([f32; 2], f32)> = positions.iter().zip(&vals)
            .filter_map(|(p, &v)| p.map(|pp| (pp, v as f32)))
            .collect();
        let comp_vmax = markers.iter().fold(1e-6f32, |a, &(_, v)| a.max(v.abs()));
        let act = data.activations.get(c).map(Vec::as_slice).unwrap_or(&[]);
        let psd = data.spectra.get(c);
        let fmax = if view.psd_full { None } else { Some(60.0) };

        egui::Frame::none()
            .inner_margin(egui::Margin::symmetric(theme::space::PAD_X, theme::space::SM))
            .show(ui, |ui| {
                let rem = ui.available_rect_before_wrap();
                let body_h = rem.height().max(150.0);
                let show_detail_map = rem.width() >= 540.0 && !markers.is_empty();
                let map_sz = body_h.clamp(120.0, 156.0);
                let gap = theme::space::GAP;
                let charts_w = if show_detail_map {
                    (rem.width() - map_sz - gap).max(200.0)
                } else {
                    rem.width().max(200.0)
                };
                ui.allocate_ui_with_layout(
                    egui::vec2(rem.width(), body_h),
                    egui::Layout::left_to_right(egui::Align::Min),
                    |ui| {
                        ui.spacing_mut().item_spacing.x = gap;
                        if show_detail_map {
                            ui.allocate_ui_with_layout(
                                egui::vec2(map_sz, body_h),
                                egui::Layout::centered_and_justified(egui::Direction::TopDown),
                                |ui| {
                                    let (map_rect, _) = ui.allocate_exact_size(
                                        egui::vec2(map_sz, map_sz), egui::Sense::hover());
                                    let painter = ui.painter_at(map_rect);
                                    ui::ica::detail_map(&painter, map_rect, &markers, comp_vmax);
                                },
                            );
                        }
                        ui.allocate_ui_with_layout(
                            egui::vec2(charts_w, body_h),
                            egui::Layout::top_down(egui::Align::Min),
                            |ui| {
                                ui.set_min_height(body_h);
                                ui.columns(2, |cols| {
                                    let r0 = ui::ica::draw_activation(&mut cols[0], &data.times, act, color);
                                    if r0.clicked() || r0.dragged() { interacted = true; }
                                    if let Some(p) = psd {
                                        let r1 = ui::ica::draw_spectrum(&mut cols[1], &p.freqs, &p.psd, color, fmax);
                                        if r1.clicked() || r1.dragged() { interacted = true; }
                                    }
                                });
                            },
                        );
                    },
                );
            });
    }

    // Commit a rejection change as one undoable edit (embeds this decomposition).
    if changed {
        rejected.sort_unstable();
        rejected.dedup();
        let model = model.clone();
        doc.commit(|e| e.set_ica_reject(model, rejected));
    }

    interacted
}

/// Bridge between the inference pane and its document: gather the context the view needs,
/// render it, poll a running job, and store a finished result on the document so the plot
/// pane can draw it.
#[cfg(feature = "onnx")]
fn render_infer_pane(
    ui:                &mut egui::Ui,
    view:              &mut InferView,
    doc:               &mut Document,
    mains_hz:          f64,
    open_infer_recipe: &mut Option<(DocId, Recipe)>,
) -> bool {
    let egui_ctx = ui.ctx().clone();

    // Handle a toolbar-queued model pick *before* refreshing the contract so a newly chosen
    // model compiles on this very frame without flashing a stale "blocked" state.
    if matches!(view.pending, Some(super::infer_view::PendingInfer::PickModel)) {
        view.pending = None;
        view.pick_model_dialog();
    }

    // Ensure embedded / sidecar annotations are loaded even if no Plot pane is open yet,
    // so "Save beside file (_events.tsv)" always merges existing recording markers.
    if !doc.is_live() && doc.source.is_some() {
        doc.ensure_annotations();
    }

    // Compile the loaded model's contract against this recording *without decoding*, so
    // CONTRACT can state a verdict and RUN can refuse a job that would fail — both before
    // anything runs.  Cached on the view; this is a no-op unless the channel set moved.
    super::infer_view::refresh_contract(view, doc, mains_hz);
    super::infer_view::poll_qc(view, doc, mains_hz, &egui_ctx);

    let dry = doc.dry_channels();
    let plan = view.contract.as_ref().and_then(|c| c.plan());
    let dtype_f16 = view.model.as_ref()
        .is_some_and(|m| m.manifest.input.dtype == crate::infer::Dtype::F16);
    let elem_bytes = if dtype_f16 { 2usize } else { std::mem::size_of::<f32>() };
    // Tensor forecast: `[windows, rows, window_len]`, using saturating arithmetic.
    let forecast = plan.zip(dry.as_ref()).map(|(p, d)| {
        let (n, rows, len) = (p.n_windows(d.n_samples), p.n_rows(), p.window_len());
        let bytes = n.saturating_mul(rows).saturating_mul(len).saturating_mul(elem_bytes);
        (n, rows, len, bytes)
    });

    let file_name = doc.file_name.clone().unwrap_or_else(|| "(unsaved)".into());
    let file_stem = std::path::Path::new(&file_name)
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("recording")
        .to_string();
    let cleaning_busy = doc.asr_rx.is_some();
    let asr_enabled = doc.edits.asr.is_some_and(|a| a.enabled);
    let asr_failed = asr_enabled && !cleaning_busy && doc.asr_clean.is_none() && doc.source.is_some() && !doc.is_live();

    let base_channels = dry.as_ref().map(|d| d.dry_channel_metas()).unwrap_or_default();
    let channel_names: Vec<String> = if !view.effective_channels.is_empty() {
        view.effective_channels.iter().map(|c| c.name.clone()).collect()
    } else {
        dry.as_ref().map(|d| d.names.clone()).unwrap_or_default()
    };

    let ctx = super::infer_view::InferContext {
        file_name,
        file_stem,
        sidecar_path:      doc.path.as_deref().and_then(crate::io::bids::sibling_events_path),
        doc_path:          doc.path.clone(),
        annotations_ready: doc.annotations_done || doc.is_live(),
        can_run:           doc.source.is_some() && !doc.is_live(),
        loading:         doc.loading.is_some(),
        cleaning_busy,
        asr_failed,
        crop_count:      doc.edits.crops.len(),
        hidden_channels: dry.as_ref().map_or(0, |d| d.hidden_count),
        edit_sig:        super::infer_view::effective_edit_sig(
                             doc.infer_edit_sig(), view.active_profile.as_ref(), view.compile_options()),
        dtype_f16,
        baked_applied:   doc.baked_applied.clone(),
        base_channels,
        channel_names,
        duration_s:      doc.source.as_ref().map(|s| s.duration_s()),
        windows:         forecast.map(|(n, ..)| n),
        tensor_bytes:    forecast.map(|(.., b)| b),
        tensor_shape:    forecast.map(|(_, rows, len, _)| (rows, len)),
        annotations:     doc.edits.annotations_io(),
    };

    // A toolbar "Re-run last" action runs now that `contract` is up to date.
    if matches!(view.pending, Some(super::infer_view::PendingInfer::Run)) {
        view.pending = None;
        view.error = None;
        let trust_ok = match &view.model {
            Some(loaded) if loaded.manifest.is_python() => {
                let dir = loaded.path.parent().unwrap_or(std::path::Path::new("."));
                match crate::infer::python_runner::script_trust_info(&loaded.manifest, dir) {
                    Ok((_, _, true)) => true,
                    Ok((path, sha, false)) => {
                        view.pending_python_trust = Some((path, sha));
                        false
                    }
                    Err(e) => {
                        view.error = Some(e);
                        false
                    }
                }
            }
            _ => true,
        };
        if trust_ok {
            start_infer(view, doc, mains_hz, &egui_ctx);
        }
    }

    let resp = ui.interact(ui.max_rect(), ui.id().with("infer"), egui::Sense::click());
    // Target-recording pane bar — flush with the pane edges, matching other analysis panes.
    theme::pane_bar_wrapped(ui, |ui| {
        ui.label(egui::RichText::new(icon::WAVEFORM).size(theme::text::SMALL).color(theme::text_faint()));
        ui.label(egui::RichText::new(&ctx.file_name).size(theme::text::SMALL).color(theme::text_muted()));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.add(egui::Button::new(
                egui::RichText::new(format!("{}  Batch folder / BIDS…", icon::FOLDERS))
                    .size(theme::text::MICRO),
            ))
            .on_hover_text("Run a model across a whole BIDS dataset or plain folder")
            .clicked()
            {
                view.open_batch_infer_request = true;
            }
        });
    });

    let model_before = view.model.as_ref().map(|m| m.path.clone());
    // A comfortable inner margin so the rack breathes instead of jamming the pane edges.
    let run = egui::Frame::none()
        .inner_margin(egui::Margin { left: theme::space::MD, right: theme::space::MD,
                                     top: theme::space::SM, bottom: theme::space::LG })
        .show(ui, |ui| super::infer_view::render_infer(ui, view, &ctx,
                                                       doc.predictions.as_ref(),
                                                       doc.overview.as_deref()))
        .inner;
    let model_after = view.model.as_ref().map(|m| m.path.clone());
    if model_after != model_before || view.contract_sig.is_none() {
        super::infer_view::refresh_contract(view, doc, mains_hz);
        ui.ctx().request_repaint();
    }
    if std::mem::take(&mut view.open_recipe_request) {
        if let (Some(model), Some(super::infer_view::ContractState::Fits(plan))) =
            (view.model.as_ref(), view.contract.as_ref())
        {
            let src_names: Vec<String> = doc.source.as_ref()
                .map(|s| s.channel_names().to_vec())
                .unwrap_or_default();
            let eff_names: Vec<String> = if !view.effective_channels.is_empty() {
                view.effective_channels.iter().map(|c| c.name.clone()).collect()
            } else {
                src_names.clone()
            };
            let recipe = crate::recipe::synthesize_infer_recipe(
                &doc.edits, &src_names, &eff_names, view.active_profile.as_ref(), &model.manifest, plan,
            );
            *open_infer_recipe = Some((doc.id, recipe));
        }
    }

    // Display changes from the RESULT module, applied now that `render_infer`'s borrow of
    // the result has ended.
    if let Some(req) = view.epoch_request.take() {
        if let Some(p) = doc.predictions.as_mut() { p.set_epoch_s(req); }
    }
    if let Some(req) = view.threshold_request.take() {
        if let Some(p) = doc.predictions.as_mut() { p.threshold = req.clamp(0.0, 1.0); }
    }
    if std::mem::take(&mut view.toggle_lane_request) {
        if let Some(p) = doc.predictions.as_mut() { p.lane_visible = !p.lane_visible; }
    }
    if std::mem::take(&mut view.clear_request) {
        doc.predictions = None;
        view.notice = None;
        view.confirm_sidecar_overwrite = false;
        view.scroll_to_result = false;
    }
    // Predictions → annotations as one undoable edit, deduplicating against existing markers.
    if std::mem::take(&mut view.annotate_request) {
        if let Some(p) = doc.predictions.as_ref() {
            let candidates = p.annotation_bouts();
            let incoming: Vec<crate::io::Annotation> = candidates.into_iter()
                .filter(|c| !doc.edits.annotations.iter().any(|e| {
                    (e.onset_s - c.onset_s).abs() < 1e-3
                        && (e.duration_s - c.duration_s).abs() < 1e-3
                        && e.text == c.text
                }))
                .collect();
            let added = incoming.len();
            if added > 0 {
                doc.commit(|e| e.merge_annotations(&incoming));
                view.notice = Some(format!(
                    "Added {added} annotation{} (undoable with Ctrl+Z; use Export -> Save beside file to persist).",
                    if added == 1 { "" } else { "s" },
                ));
            } else {
                view.notice = Some("All bouts are already present as annotations.".into());
            }
        }
    }
    // Save merged recording + model annotations to `<prefix>_events.tsv` beside the recording.
    if std::mem::take(&mut view.save_sidecar_request) {
        if !doc.annotations_done && !doc.is_live() {
            view.error = Some("existing annotations are still loading — try again in a moment".into());
        } else if let (Some(p), Some(dst)) = (
            doc.predictions.as_ref(),
            doc.path.as_deref().and_then(crate::io::bids::sibling_events_path),
        ) {
            let scored = p.annotation_bouts_scored();
            if scored.is_empty() {
                view.notice = Some("No bouts or detected events to save.".into());
            } else {
                let model_name = p.model.clone();
                let existing_anns = doc.edits.annotations_io();
                let json = p.events_provenance(doc.file_name.as_deref(), &existing_anns).to_events_json();
                let incoming: Vec<crate::io::Annotation> = scored.iter()
                    .map(|(a, _)| a.clone())
                    .filter(|c| !doc.edits.annotations.iter().any(|e| {
                        (e.onset_s - c.onset_s).abs() < 1e-3
                            && (e.duration_s - c.duration_s).abs() < 1e-3
                            && e.text == c.text
                    }))
                    .collect();
                if !incoming.is_empty() {
                    doc.commit(|e| e.merge_annotations(&incoming));
                }
                let all_ann = doc.edits.annotations_io();
                let rows: Vec<(crate::io::Annotation, Option<f32>, Option<&str>)> = all_ann.into_iter()
                    .map(|a| {
                        let matched = scored.iter().find(|(b, _)| {
                            (b.onset_s - a.onset_s).abs() < 1e-3
                                && (b.duration_s - a.duration_s).abs() < 1e-3
                                && b.text == a.text
                        });
                        match matched {
                            Some((_, conf)) => (a, Some(*conf), Some(model_name.as_str())),
                            None => (a, None, None),
                        }
                    })
                    .collect();
                let tsv = crate::io::bids::format_events_tsv_with_provenance(&rows);
                match super::infer_view::write_atomic_text(&dst, &tsv) {
                    Ok(()) => {
                        let dst_json = crate::io::bids::companion_events_json_path(&dst);
                        let json_ok = match super::infer_view::write_atomic_text(&dst_json, &json) {
                            Ok(()) => true,
                            Err(e) => {
                                view.error = Some(format!(
                                    "saved TSV, but could not write {}: {e}", dst_json.display()
                                ));
                                false
                            }
                        };
                        if let Some(info) = doc.info.as_mut() {
                            if !info.bids_sidecars.iter().any(|s| s == "_events.tsv") {
                                info.bids_sidecars.push("_events.tsv".into());
                            }
                            if json_ok && !info.bids_sidecars.iter().any(|s| s == "_events.json") {
                                info.bids_sidecars.push("_events.json".into());
                            }
                        }
                        let fname = dst.file_name().and_then(|s| s.to_str()).unwrap_or("_events.tsv");
                        if json_ok {
                            view.error = None;
                        }
                        view.notice = Some(format!(
                            "Saved {} annotation{} to {fname}{} (auto-loads on reopen).",
                            rows.len(),
                            if rows.len() == 1 { "" } else { "s" },
                            if json_ok { " + _events.json" } else { "" },
                        ));
                    }
                    Err(e) => {
                        view.error = Some(format!("could not write {}: {e}", dst.display()));
                    }
                }
            }
        }
    }
    // A click in the result moves every plot view of this document to that moment.
    if let Some(t) = view.seek_request.take() {
        doc.seek_request = Some(t);
        ui.ctx().request_repaint();
    }
    if let Some(finished) = view.poll(ui.ctx()) {
        match finished {
            super::infer_view::InferOutcome::Predictions(dp) => {
                doc.predictions = Some(*dp);
            }
            super::infer_view::InferOutcome::Embeddings(de) => {
                view.embeddings = Some(*de);
                view.last_probe_summary = None;
            }
        }
        view.notice = None;
        view.confirm_sidecar_overwrite = false;
    }
    if let Some(dp) = view.projected_preds_request.take() {
        doc.predictions = Some(*dp);
        ui.ctx().request_repaint();
    }
    if run {
        view.error = None;
        view.notice = None;
        view.confirm_sidecar_overwrite = false;
        view.scroll_to_result = false;
        start_infer(view, doc, mains_hz, &egui_ctx);
    }
    resp.clicked()
}

/// Kick off a run for this document.
#[cfg(feature = "onnx")]
fn start_infer(view: &mut InferView, doc: &Document, mains_hz: f64, egui_ctx: &egui::Context) {
    if view.job.is_some() { return; }
    if doc.is_live() {
        view.error = Some("live streams cannot be scored offline".into());
        return;
    }
    if doc.loading.is_some() {
        view.error = Some("recording is still loading".into());
        return;
    }
    if doc.asr_rx.is_some() {
        view.error = Some("wait for ASR / ZapLine cleaning to finish before scoring".into());
        return;
    }
    if !matches!(view.contract, Some(super::infer_view::ContractState::Fits(_))) {
        view.error = Some("this recording does not satisfy the model's contract".into());
        return;
    }
    let Some(plan) = doc.export_plan() else {
        view.error = Some("this document has no file to score".into());
        return;
    };
    let Some(model) = view.model.clone() else {
        view.error = Some("no model loaded".into());
        return;
    };
    let running_model = model.path.clone();
    let compile_opts = view.compile_options();
    let edit_sig = super::infer_view::effective_edit_sig(
        doc.infer_edit_sig(), view.active_profile.as_ref(), compile_opts);
    let baked_applied = doc.baked_applied.clone();
    let profile = view.active_profile.clone();
    let progress = std::sync::Arc::new(super::infer_view::Progress::default());
    let annotations = doc.edits.annotations_io();
    let rx = super::infer_view::spawn_run(
        plan, model, profile, compile_opts, mains_hz, edit_sig, baked_applied,
        view.python_env_override.clone(), view.session_config, annotations,
        progress.clone(), egui_ctx.clone());
    view.job = Some(super::infer_view::InferJob { rx, progress, running_model });
}

/// Render the Recipe Workbench pane: draw the two-column editor against the shared
/// working `recipe`, apply stage edits in place (capturing an undo snapshot in `recipe_prev`),
/// and bubble meta actions up to `App` via `meta`.
#[allow(clippy::too_many_arguments)]
fn render_recipe(
    ui:                 &mut egui::Ui,
    view:               &mut RecipeView,
    documents:          &[Document],
    recipe:             &mut Recipe,
    app_mains_hz:       f64,
    can_undo:           bool,
    can_redo:           bool,
    dirty:              bool,
    datasets:           &[(usize, String)],
    dataset_powerlines: &[(u32, usize)],
    dataset_sfreqs:     &[(u32, usize)],
    recipe_prev:        &mut Option<Recipe>,
    recipe_wholesale:   &mut bool,
    meta:               &mut Option<(Option<DocId>, RecipeMeta)>,
) -> bool {
    use crate::ui::recipe::{self, RecipeBuffers, RecipeContext};
    view.seed_always(recipe);
    view.seed_filter(recipe);

    let open_docs: Vec<(DocId, String)> = documents.iter()
        .filter(|d| d.source.is_some() && !d.is_live())
        .map(|d| (d.id, d.file_name.clone().unwrap_or_else(|| format!("Doc {}", d.id))))
        .collect();
    let target_doc_ref = view.doc.and_then(|id| documents.iter().find(|d| d.id == id));
    let channel_names: Vec<String> = target_doc_ref
        .and_then(|d| d.source.as_ref().map(|s| s.channel_names().to_vec()))
        .unwrap_or_default();
    let sfreq = target_doc_ref.and_then(|d| d.source.as_ref().map(|s| s.sfreq() as f64));
    let duration_s = target_doc_ref.and_then(|d| d.source.as_ref().map(|s| s.duration_s()));
    let eeg_count = target_doc_ref.map(|d| d.eeg_mask(&channel_names).into_iter().filter(|&b| b).count());
    let csd_positioned = target_doc_ref.map(|d| d.csd_positioned_count());
    let file_line_hz = target_doc_ref.and_then(|d| d.info.as_ref().and_then(|i| i.power_line_hz));

    let busy_status: Option<(String, Option<u32>)> = documents.iter()
        .find(|d| d.loading.is_some() && d.loading_status.is_some())
        .map(|d| (d.loading_label(), None))
        .or_else(|| target_doc_ref.and_then(|d| {
            if d.badchan.rx.is_some() {
                Some(("Detecting bad channels".to_string(), None))
            } else if d.asr_rx.is_some() {
                let pct = d.asr_progress.load(std::sync::atomic::Ordering::Relaxed).min(100);
                let lbl = match (d.asr_for.is_some(), d.zapline_for.is_some()) {
                    (true,  true)  => "Computing ASR + ZapLine",
                    (false, true)  => "Computing ZapLine-plus",
                    _              => "Computing ASR",
                };
                Some((lbl.to_string(), Some(pct)))
            } else if d.ica.rx.is_some() {
                Some(("Fitting Auto-ICA".to_string(), None))
            } else {
                None
            }
        }));

    let ctx_info = RecipeContext {
        target_doc: view.doc,
        open_docs: &open_docs,
        datasets,
        sfreq,
        duration_s,
        channel_names: &channel_names,
        eeg_count,
        csd_positioned,
        file_line_hz,
        mains_hz: app_mains_hz,
        can_undo,
        can_redo,
        dirty,
        busy_status,
        dataset_powerlines,
        dataset_sfreqs,
    };

    let res = recipe::body(ui, recipe, &ctx_info, RecipeBuffers {
        selected_item:      &mut view.selected_item,
        show_methods:       &mut view.show_methods,
        methods_tab:        &mut view.methods_tab,
        name:               &mut view.name,
        description:        &mut view.description,
        author:             &mut view.author,
        notes:              &mut view.notes,
        selected:           &mut view.selected,
        cutoff:             &mut view.cutoff,
        low:                &mut view.low,
        high:               &mut view.high,
        freq:               &mut view.freq,
        q:                  &mut view.q,
        order:              &mut view.order,
        asr_cutoff:         &mut view.asr_cutoff,
        asr_calib_len:      &mut view.asr_calib_len,
        asr_calib_start:    &mut view.asr_calib_start,
        resample_rate:      &mut view.resample_rate,
        csd_lambda_exp:     &mut view.csd_lambda_exp,
        csd_stiffness:      &mut view.csd_stiffness,
        csd_legendre:       &mut view.csd_legendre,
        csd_radius_cm:      &mut view.csd_radius_cm,
        ref_input:          &mut view.ref_input,
        bip_a_input:        &mut view.bip_a_input,
        bip_b_input:        &mut view.bip_b_input,
        ica_k_buf:          &mut view.ica_k_buf,
        zap_k_buf:          &mut view.zap_k_buf,
        retype_pat:         &mut view.retype_pat,
        retype_kind:        &mut view.retype_kind,
        rename_from:        &mut view.rename_from,
        rename_to:          &mut view.rename_to,
        drop_pat:           &mut view.drop_pat,
        vbip_name:          &mut view.vbip_name,
        vbip_pos:           &mut view.vbip_pos,
        vbip_neg:           &mut view.vbip_neg,
        vbip_kind:          &mut view.vbip_kind,
        scale_pat:          &mut view.scale_pat,
        scale_factor:       &mut view.scale_factor,
        bad_flat_uv:        &mut view.bad_flat_uv,
        bad_noisy_z:        &mut view.bad_noisy_z,
        bad_noisy_factor:   &mut view.bad_noisy_factor,
        bad_hf_z:           &mut view.bad_hf_z,
        bad_line_ratio:     &mut view.bad_line_ratio,
        bad_corr_bad_frac:  &mut view.bad_corr_bad_frac,
        ica_max_reject_pct: &mut view.ica_max_reject_pct,
        ic_eog_r:           &mut view.ic_eog_r,
        ic_ecg_r:           &mut view.ic_ecg_r,
        ic_focal_frac:      &mut view.ic_focal_frac,
        ic_line_peak_db:    &mut view.ic_line_peak_db,
        ic_muscle_slope:    &mut view.ic_muscle_slope,
        bode_scope:         &mut view.bode_scope,
        norm_clamp_buf:     &mut view.norm_clamp_buf,
        edge_start:         &mut view.edge_start,
        edge_end:           &mut view.edge_end,
        ev_start:           &mut view.ev_start,
        ev_end:             &mut view.ev_end,
        ev_pad_before:      &mut view.ev_pad_before,
        ev_pad_after:       &mut view.ev_pad_after,
        seg_ptp_uv:         &mut view.seg_ptp_uv,
        seg_flat_uv:        &mut view.seg_flat_uv,
        seg_win_s:          &mut view.seg_win_s,
        seg_pad_s:          &mut view.seg_pad_s,
        seg_min_ch:         &mut view.seg_min_ch,
    });

    let mut interacted = false;
    let mut snapshot = |r: &Recipe| {
        if recipe_prev.is_none() {
            *recipe_prev = Some(r.clone());
        }
    };

    if let Some(id) = res.set_target {
        view.doc = Some(id);
        interacted = true;
    }
    if let Some(preset) = res.load_preset {
        snapshot(recipe);
        *recipe = preset;
        view.selected_item = if recipe.steps.is_empty() {
            crate::recipe::SelectedItem::Input
        } else {
            crate::recipe::SelectedItem::Step(0)
        };
        view.show_methods = false;
        view.invalidate();
        *recipe_wholesale = true;
        interacted = true;
    }
    if res.clear_all {
        snapshot(recipe);
        *recipe = Recipe::default();
        view.selected_item = crate::recipe::SelectedItem::Input;
        view.show_methods = false;
        view.invalidate();
        *recipe_wholesale = true;
        interacted = true;
    }
    if let Some(name) = res.set_name        { snapshot(recipe); recipe.name = name; interacted = true; }
    if let Some(desc) = res.set_description { snapshot(recipe); recipe.description = desc; interacted = true; }
    if let Some(auth) = res.set_author      { snapshot(recipe); recipe.author = auth; interacted = true; }
    if let Some(note) = res.set_notes       { snapshot(recipe); recipe.notes = note; interacted = true; }

    if let Some(kind) = res.add_step {
        snapshot(recipe);
        let new_idx = recipe.add_step(kind);
        view.selected_item = crate::recipe::SelectedItem::Step(new_idx);
        view.show_methods = false;
        view.invalidate_step();
        interacted = true;
    }
    if let Some(idx) = res.remove_step {
        snapshot(recipe);
        recipe.remove_step(idx);
        view.selected_item = if recipe.steps.is_empty() {
            crate::recipe::SelectedItem::Input
        } else {
            crate::recipe::SelectedItem::Step(idx.min(recipe.steps.len() - 1))
        };
        view.invalidate_step();
        interacted = true;
    }
    if let Some(idx) = res.duplicate_step {
        snapshot(recipe);
        if let Some(new_idx) = recipe.duplicate_step(idx) {
            view.selected_item = crate::recipe::SelectedItem::Step(new_idx);
            view.invalidate_step();
        }
        interacted = true;
    }
    if let Some((from, to)) = res.move_step {
        snapshot(recipe);
        let target_idx = if from < recipe.steps.len() {
            (if to > from { to - 1 } else { to }).min(recipe.steps.len() - 1)
        } else {
            from
        };
        recipe.move_step(from, to);
        view.selected_item = crate::recipe::SelectedItem::Step(target_idx);
        view.invalidate_step();
        interacted = true;
    }
    if let Some(idx) = res.toggle_step {
        snapshot(recipe);
        recipe.toggle_step(idx);
        interacted = true;
    }
    if res.sort_canonical {
        snapshot(recipe);
        recipe.sort_canonical();
        view.invalidate_step();
        interacted = true;
    }
    if let Some((idx, kind)) = res.set_step {
        snapshot(recipe);
        if let Some(step) = recipe.steps.get_mut(idx) {
            step.kind = kind;
        }
        interacted = true;
    }
    if let Some(hz) = res.disable_overlap_notches {
        snapshot(recipe);
        recipe.disable_overlapping_notches(hz);
        interacted = true;
    }
    if let Some(i) = res.filter_select {
        view.selected = Some(i);
        interacted = true;
    }
    if let Some((step_idx, f0, q)) = res.filter_add_harmonics {
        snapshot(recipe);
        if let Some(crate::recipe::StepKind::Filters(fs)) = recipe.steps.get_mut(step_idx).map(|s| &mut s.kind) {
            let nyq = sfreq.unwrap_or(512.0) * 0.5;
            let mut k = 2.0;
            while f0 * k < nyq * 0.95 && k <= 5.0 {
                let fh = f0 * k;
                let exists = fs.filters.iter().any(|f| {
                    matches!(f.kind, crate::dsp::FilterKind::Notch { freq_hz, .. } if (freq_hz - fh).abs() < 1.0)
                });
                if !exists {
                    fs.add_filter(crate::dsp::FilterKind::Notch { freq_hz: fh, q });
                }
                k += 1.0;
            }
        }
        interacted = true;
    }
    if let Some(o) = res.set_output { snapshot(recipe); recipe.output = o; interacted = true; }

    // ── Meta actions bubble up (need full `App`) ──────────────────────────────
    if res.undo                           { *meta = Some((view.doc, RecipeMeta::Undo)); interacted = true; }
    if res.redo                           { *meta = Some((view.doc, RecipeMeta::Redo)); interacted = true; }
    if res.extract                        { *meta = Some((view.doc, RecipeMeta::Extract)); interacted = true; }
    if res.apply                          { *meta = Some((view.doc, RecipeMeta::Apply)); interacted = true; }
    if res.bake_to_tab                    { *meta = Some((view.doc, RecipeMeta::BakeToTab)); interacted = true; }
    if res.apply_all                      { *meta = Some((view.doc, RecipeMeta::ApplyAll)); interacted = true; }
    if let Some(di) = res.run_batch       { *meta = Some((view.doc, RecipeMeta::RunBatch(di))); interacted = true; }
    if res.save                           { *meta = Some((view.doc, RecipeMeta::Save)); interacted = true; }
    if res.load                           { *meta = Some((view.doc, RecipeMeta::Load)); interacted = true; }
    if let Some(i) = res.convert_legacy_montage {
        *meta = Some((view.doc, RecipeMeta::ConvertLegacyMontage(i)));
        interacted = true;
    }
    interacted
}

/// Draw a centred fallback message and return whether its area was clicked (so an
/// empty analysis pane can still take focus).
fn note_focus(ui: &mut egui::Ui, rect: egui::Rect, msg: &str) -> bool {
    let resp = ui.interact(rect, ui.id().with("spec_note"), egui::Sense::click());
    note(ui, rect, msg);
    resp.clicked()
}

/// A hair-faint alternating stripe tint for the shaded EEG bands.
fn band_tint(i: usize) -> egui::Color32 {
    let a = if i % 2 == 0 { 15 } else { 7 };
    egui::Color32::from_rgba_unmultiplied(0x5A, 0x60, 0x68, a)
}

/// A centred muted message filling `rect` (analysis-pane fallbacks).
/// A failed load, centred in the pane. Click-to-focus like [`note_focus`], and the plot's
/// wording and colour so the same failure reads the same wherever it is reported.
fn note_error(ui: &mut egui::Ui, rect: egui::Rect, msg: &str) -> bool {
    let resp = ui.interact(rect, ui.id().with("load_error"), egui::Sense::click());
    ui.painter().text(rect.center(), egui::Align2::CENTER_CENTER, format!("Error: {msg}"),
        egui::FontId::proportional(theme::text::CHANNEL), theme::error());
    resp.clicked()
}

fn note(ui: &egui::Ui, rect: egui::Rect, msg: &str) {
    ui.painter().text(rect.center(), egui::Align2::CENTER_CENTER, msg,
        egui::FontId::proportional(theme::text::BODY), theme::text_muted());
}

/// Root-mean-square of a mean-subtracted (AC) trace.  Subtracting the channel
/// mean ensures raw DC offsets (e.g. BioSemi 11–21 mV) never masquerade as
/// scalp EEG amplitude, matching Whole-Recording Welch RMS (Parseval).
fn rms(trace: &[f32]) -> f32 {
    if trace.is_empty() { return 0.0; }
    let inv = 1.0 / trace.len() as f64;
    let mean = trace.iter().map(|&v| v as f64).sum::<f64>() * inv;
    let ms = trace.iter().map(|&v| { let d = v as f64 - mean; d * d }).sum::<f64>() * inv;
    ms.sqrt() as f32
}

/// Whether a cache is min/max-enveloped (zoomed out) rather than at true sample
/// resolution — the envelope emits two equal-time points per bin.
fn enveloped(cache: &PlotCache) -> bool {
    cache.timestamps.len() >= 2 && cache.timestamps[0] == cache.timestamps[1]
}

/// Normalise the pane's viewport, draw it, and apply the resulting commands to
/// the view (viewport) and document (annotation edits).  Returns whether the
/// plot body was interacted with (so the caller can focus this pane).
#[allow(clippy::too_many_arguments)]
fn render_pane(
    ui:            &mut egui::Ui,
    view:          &mut PlotView,
    doc:           &mut Document,
    mode:          crate::ui::PlotMode,
    ann_drag:      &mut Option<crate::ui::AnnDrag>,
    active_label:  &str,
    stamp_dur_s:   f64,
    crop_pending:  &mut Option<f64>,
    stop_live:     &mut Option<DocId>,
    stop_session:  &mut Option<SessionId>,
    record_toggle: &mut Option<SessionId>,
    session_multi: &HashSet<SessionId>,
    session_rec_s: &std::collections::HashMap<SessionId, f64>,
    export_png:    &mut Option<(egui::Rect, String)>,
    export_svg:    &mut Option<(crate::io::svg_export::SvgPlotSpec, String)>,
    hide_overlay:  bool,
    calibrate_asr: &mut Option<DocId>,
    open_bci:      &mut Option<DocId>,
    wgpu:          bool,
    mains_hz:      f64,
) -> bool {
    // ── Live control bar (only while this document is a growing live recording) ─
    let mut live_bar = false;
    if doc.is_live() {
        live_bar = render_live_bar(
            ui, view, doc, stop_live, stop_session, record_toggle,
            session_multi, session_rec_s, calibrate_asr, open_bci, mains_hz,
        );
    } else if view.link_group.is_some() {
        // A finished session's pane (an XDF file's streams): no live controls, but it
        // still shares a clock with its siblings, so it still gets Link.
        live_bar = render_session_bar(ui, view, doc);
    }

    // Pane body rect — anchor for the floating nav overlay (drawn at the end).
    let body = ui.max_rect();

    // ── Normalise viewport from the current cache ─────────────────────────────
    let (dur, row_height_uv, sfreq) = view.cache.as_deref()
        .map(|c| (c.duration_s, c.row_height_uv, c.sfreq))
        .unwrap_or((1.0, 100.0, 1.0));
    let min_view = if sfreq > 0.0 { (20.0 / sfreq as f64).min(dur) } else { dur * 1e-4 };
    view.amplitude  = view.amplitude.clamp(0.005, 1000.0);
    // A following live view drives its own viewport (`PlotView::update_window`): it
    // keeps a constant window width even before the stream has filled it, and in sweep
    // mode its page start deliberately sits past `dur - width`.  Clamping either would
    // fight that (and rescale the trace every frame), so leave both alone.
    let live_follow = view.follow && doc.is_live();
    if !live_follow {
        view.view_width = view.view_width.clamp(min_view, dur);
        view.view_x0    = view.view_x0.clamp(0.0, (dur - view.view_width).max(0.0));
    }
    let uv_per_div = row_height_uv / view.amplitude;
    // The scale-bar caption, in the group's own unit.  A single-group document (every EEG
    // file) prints one line in the corner as before; a *multi-group* document shows each
    // group's scale co-located in the gutter beside its own rows (`vis_scale` below)
    // instead — one stacked corner list overflowed the x-axis once a PSG file had 6+
    // groups, and a scale reads clearest next to the signal it measures.
    let eeg_unit = if doc.is_csd_active() { "µV/m²" } else { "µV" };
    let scale_label = match doc.group_scales.as_slice() {
        [] => crate::signal::format_scale(uv_per_div, eeg_unit),
        // `per_row` is in display space (µV for electrophys); divide back to the group's
        // own unit so a mV / % / °C channel reads a realistic number, not the µV magnitude.
        // A single *unbounded* group (unity gains) simply is the reference scale, so read the
        // current row height rather than `per_row` — that was captured when the gains were
        // derived and went stale as soon as the scale moved (live auto-range, a re-survey).
        [one] => {
            let per_row = if doc.ch_gain.iter().all(|&g| g == 1.0) { row_height_uv } else { one.per_row };
            crate::signal::format_scale(
                per_row / crate::signal::uv_factor(&one.unit) / view.amplitude, &one.unit)
        }
        _ => String::new(),
    };
    let zoomed_in  = view.cache.is_some() && view.view_width < dur * 0.9999;

    // Per-group vertical scales.  Derived once (from the first decode that measured the
    // channel spreads) and then held, like `row_height` — otherwise the gains would flip
    // between decodes that measure and decodes that reuse a fixed scale.  A single-
    // modality document (every file) resolves to all-1.0 gains and is untouched.  A change
    // to the manual kind overrides invalidates the cache so it re-derives with the new
    // groups.
    let sig = doc.edits.ch_kinds_sig();
    if sig != doc.ch_kinds_sig {
        doc.ch_kinds_sig = sig;
        doc.ch_gain.clear();
        doc.group_scales.clear();
        doc.group_ema.clear();
        doc.ch_meta.clear();
    }
    if doc.ch_gain.is_empty() {
        if let Some(c) = view.cache.as_deref() {
            // A file decodes at its surveyed fixed scale, which measures no spreads — use the
            // survey's own per-channel spreads then (`Document::survey_scale`).  Guard on
            // `any(|r| r > 0.0)` as well so an all-zero vector can never flatten group scales.
            let ranges: &[f64] = if c.ch_range.iter().any(|&r| r > 0.0) { &c.ch_range }
                                 else if doc.ch_spread.len() == c.n_channels { &doc.ch_spread }
                                 else { &[] };
            if !ranges.is_empty() {
                let meta = doc.display_meta(&c.channel_names);
                let (gains, scales) =
                    crate::signal::group_gains(&meta, ranges, c.row_height_uv);
                doc.ch_gain      = gains;
                doc.group_scales = scales;
                doc.ch_meta      = meta;
            }
        }
    }

    // ── Live per-group auto-range ─────────────────────────────────────────────
    // Explore autoscales its IMU groups every frame — but from the raw window peak, so
    // it jitters.  We do the same *adaptively* but *smoothly*: each unbounded group's
    // scale eases toward its measured spread (the shared `step_auto_scale`: EMA + round
    // hysteresis), so accel/gyro/mag track real movement without twitching.  Only while
    // the scale is auto (a manual gain freezes it), only with several groups (a plain EEG
    // document keeps its single reference scale), and orientation stays pinned to ±1.
    let group_auto = doc.is_live() && doc.live_scale_auto && doc.group_scales.len() > 1;
    if group_auto {
        if let Some(c) = view.cache.as_deref().filter(|c| !c.ch_range.is_empty()) {
            let dt = ui.input(|i| i.stable_dt) as f64;
            if doc.group_ema.len() != doc.group_scales.len() {
                doc.group_ema = doc.group_scales.iter().map(|s| s.per_row).collect();
            }
            for gi in 0..doc.group_scales.len() {
                let g = &doc.group_scales[gi];
                // Orientation and friends are pinned to their inherent range — leave them.
                let kind = doc.ch_meta.iter().find(|m| m.group == g.group).map(|m| m.kind);
                if kind.is_some_and(|k| k.display_span().is_some()) {
                    continue;
                }
                // This group's current scale estimate — the same median-channel rule as the
                // reference scale (`data::row_height_from_spreads`), so one loud axis or
                // lead can't flatten the rest of its group.
                let spreads: Vec<f64> = doc.ch_meta.iter().enumerate()
                    .filter(|(_, m)| m.group == g.group)
                    .filter_map(|(i, _)| c.ch_range.get(i).copied())
                    .collect();
                let axes = doc.ch_meta.iter().filter(|m| m.group == g.group)
                    .all(|m| crate::signal::axis_index(&m.name).is_some());
                let Some(fresh) = crate::signal::group_scale(&spreads, axes) else { continue };
                let (per_row, ema) = crate::data::step_auto_scale(
                    Some(g.per_row), Some(doc.group_ema[gi]), fresh, dt,
                    // Fast while the stream is still warming up (same rule as the reference
                    // scale in `view.rs`): the group scales are first derived from a fraction
                    // of a second of data, and at the full τ they took ~10 s to catch up.
                    if c.duration_s < 2.0 { 0.3 } else { GROUP_TAU }, GROUP_HYST);
                doc.group_scales[gi].per_row = per_row;
                doc.group_ema[gi] = ema;
            }
            // Recompute each channel's gain from the (now smoothed) group scales.
            let rh = view.cache.as_deref().map(|c| c.row_height_uv).unwrap_or(1.0);
            doc.ch_gain = doc.ch_meta.iter().map(|m| {
                doc.group_scales.iter().find(|s| s.group == m.group)
                    .filter(|s| s.per_row > 0.0)
                    .map_or(1.0, |s| rh / s.per_row)
            }).collect();
        }
    }

    // Apply the document's channel projection (subset / reorder / rename) to the
    // decoded cache: `proj[display_row] = (source_channel, display_name)`.
    let n_vis = view.visible_rows();
    let layout = view.cache.as_deref().map(|c| {
        let proj       = doc.edits.channel_projection(&c.channel_names);
        let n_total    = proj.len();
        let max_scroll = n_total.saturating_sub(n_vis);
        let ch_start   = view.ch_scroll.min(max_scroll);
        let ch_end     = (ch_start + n_vis).min(n_total);
        let row_h      = c.row_height_uv;
        // Display offset for a projected row (top row highest µV).
        let off = |d: usize| (n_total - 1 - d) as f64 * row_h;
        let vis_src:    Vec<usize>  = proj[ch_start..ch_end].iter().map(|(s, _)| *s).collect();
        let vis_offset: Vec<f64>    = (ch_start..ch_end).map(off).collect();
        let vis_names:  Vec<String> = proj[ch_start..ch_end].iter().map(|(_, n)| n.clone()).collect();
        let vis_gain:   Vec<f64>    = vis_src.iter()
            .map(|&s| doc.ch_gain.get(s).copied().unwrap_or(1.0))
            .collect();
        // Group + colour per row.  Only a *multi-group* document gets these: a plain EEG
        // file keeps one trace colour and no group rules, exactly as before.
        let multi = doc.group_scales.len() > 1;
        let (vis_group, vis_color): (Vec<String>, Vec<egui::Color32>) = vis_src.iter()
            .map(|&s| {
                if !multi {
                    return (String::new(), theme::trace());
                }
                let m = doc.ch_meta.get(s);
                let group = m.map(|m| m.group.clone()).unwrap_or_default();
                // Colour by axis, so the three lines of a sensor are distinguishable.
                let color = m
                    .and_then(|m| crate::signal::axis_index(&m.name))
                    .map(|a| [theme::trace_x(), theme::trace_y(), theme::trace_z(), theme::trace_w()][a.min(3)])
                    .unwrap_or(theme::trace());
                (group, color)
            })
            .unzip();
        // Per-group scale caption, placed at each group's first visible row so it sits in
        // the gutter beside the signal it describes (multi-group documents only; a
        // single-group file keeps the one corner label).  Empty on every other row.
        let vis_scale: Vec<String> = if multi {
            vis_group.iter().enumerate().map(|(k, g)| {
                if g.is_empty() || (k > 0 && &vis_group[k - 1] == g) {
                    return String::new();
                }
                doc.group_scales.iter().find(|gs| &gs.group == g)
                    .map(|gs| crate::signal::format_scale(
                        gs.per_row / crate::signal::uv_factor(&gs.unit) / view.amplitude, &gs.unit))
                    .unwrap_or_default()
            }).collect()
        } else {
            Vec::new()
        };
        // Per-row signal-quality dot, live raw views only: combines passive signal quality
        // (flat / saturated / heavy mains hum) with hardware `impedance/<ch>` from `meta/1`
        // when the amplifier publishes it.  Skipped under a montage (the display channels are
        // derived, so a per-electrode verdict no longer lines up with a row).  Healthy channels
        // get `None` (no dot), keeping the gutter quiet.
        let vis_quality: Vec<Option<(egui::Color32, String)>> =
            if doc.is_live() && doc.montage.is_none() && (!doc.live_quality.is_empty() || !doc.live_metadata.is_empty()) {
                use crate::dsp::quality::{impedance_status, QualityStatus};
                vis_src.iter().zip(&vis_names).map(|(&s, name)| {
                    let q = doc.live_quality.get(s).and_then(|o| o.as_ref());
                    let imp = channel_impedance(&doc.live_metadata, name);
                    let q_st = q.map_or(QualityStatus::Good, |q| q.status());
                    let z_st = imp.and_then(|(_, k)| k).map_or(QualityStatus::Good, impedance_status);
                    let worst = match (q_st, z_st) {
                        (QualityStatus::Bad, _) | (_, QualityStatus::Bad) => QualityStatus::Bad,
                        (QualityStatus::Fair, _) | (_, QualityStatus::Fair) => QualityStatus::Fair,
                        _ => QualityStatus::Good,
                    };
                    let col = match worst {
                        QualityStatus::Good => return None,
                        QualityStatus::Fair => theme::warn(),
                        QualityStatus::Bad  => theme::error(),
                    };
                    let mut tip = String::new();
                    if let Some((raw_z, kohm)) = imp {
                        tip.push_str(&format!("{name}: impedance {raw_z}"));
                        if let Some(k) = kohm {
                            let grade = match impedance_status(k) {
                                QualityStatus::Good => "good",
                                QualityStatus::Fair => "elevated",
                                QualityStatus::Bad  => "high",
                            };
                            tip.push_str(&format!(" ({grade})"));
                        }
                        tip.push('\n');
                    }
                    if let Some(q) = q {
                        if let Some((tag, why)) = q.explain() {
                            if tip.is_empty() {
                                tip.push_str(&format!("{name}: {tag}\n{why}\n"));
                            } else {
                                tip.push_str(&format!("Signal: {tag} — {why}\n"));
                            }
                        }
                        tip.push_str(&format!("Measured: {}\n", q.detail()));
                    }
                    tip.push_str("\nAbout the electrode / signal, not the LSL connection.");
                    Some((col, tip))
                }).collect()
            } else if !doc.is_live()
                && !doc.edits.montage.as_ref().is_some_and(|m| m.replaces_channels())
                && doc.edits.interp.as_ref().is_some_and(|s| !s.is_empty())
            {
                let bad_set: std::collections::HashSet<usize> = doc.edits.interp.as_ref()
                    .map(|s| s.bad.iter().copied().collect())
                    .unwrap_or_default();
                let src_names = doc.source.as_ref().map(|s| s.channel_names()).unwrap_or(&[]);
                let eeg_mask = doc.eeg_mask(src_names);
                let any_eeg = eeg_mask.iter().any(|&b| b);
                let pos = crate::interp::positions_for(src_names, doc.electrodes.as_deref());
                let is_elig = |i: usize| !any_eeg || eeg_mask.get(i).copied().unwrap_or(false);
                let n_good_pos = (0..src_names.len())
                    .filter(|&i| !bad_set.contains(&i) && is_elig(i) && pos.get(i).copied().flatten().is_some())
                    .count();
                vis_src.iter().zip(&vis_names).map(|(&s, name)| {
                    if !bad_set.contains(&s) {
                        return None;
                    }
                    let interp_ok = is_elig(s) && pos.get(s).copied().flatten().is_some() && n_good_pos >= 3;
                    if interp_ok {
                        Some((theme::warn(), format!("{name}: reconstructed via spherical-spline interpolation")))
                    } else {
                        Some((theme::error(), format!("{name}: flagged bad (no 3D position — not interpolated)")))
                    }
                }).collect()
            } else {
                Vec::new()
            };
        let y_hi = vis_offset.first().copied().unwrap_or(row_h * 0.6) + row_h * 0.6;
        let y_lo = vis_offset.last().copied().unwrap_or(-row_h * 0.6) - row_h * 0.6;
        ui::ViewLayout { n_total, max_scroll, y_hi, y_lo, vis_src, vis_offset, vis_names, vis_gain, vis_group, vis_color, vis_quality, vis_scale }
    });
    if let Some(ref l) = layout {
        view.ch_scroll = view.ch_scroll.min(l.max_scroll);
    }

    // Crop regions to draw + the selected region's range (for emphasis).
    let crops = doc.edits.crop_ranges();
    let crop_sel = doc.crop_selected
        .and_then(|id| doc.edits.crops.iter().find(|c| c.id == id))
        .map(|c| (c.start_s, c.end_s));

    // ── Draw (borrows scoped so the apply section can mutate freely) ──────────
    let cmd = {
        let markers: Vec<ui::plot::PlotMarker> = doc.edits.annotations.iter()
            .map(|a| ui::plot::PlotMarker {
                id:         a.id,
                onset_s:    a.onset_s,
                duration_s: a.duration_s,
                text:       &a.text,
                selected:   doc.selected == Some(a.id),
            })
            .collect();

        // Model predictions as timeline bars.  `merge_runs` collapses consecutive
        // same-class windows first, so a 10-hour night is a handful of bouts rather than
        // thousands of abutting one-window rectangles.
        //
        // Without the `onnx` feature there are never any, and the lanes stay empty — the plot's
        // drawing code already treats "no predictions" as "no track", so nothing else changes.
        #[cfg(feature = "onnx")]
        let (pred_spans, pred_points, pred_track, pred_thr, pred_label) = {
            let p = doc.predictions.as_ref().filter(|p| p.lane_visible);
            let spans: Vec<ui::plot::PredSpan> = p
                .filter(|p| p.display_curve().is_none())
                .map(|p| p.display_spans().iter().map(|(span, label)| ui::plot::PredSpan {
                    start_s: span.start_s, end_s: span.end_s, class: span.class, label,
                }).collect())
                .unwrap_or_default();
            let (track, points, thr) = match p.and_then(|p| p.display_curve().map(|(c, pts)| (c, pts, p.is_detection().then_some(p.threshold)))) {
                Some((c, pts, thr)) => (Some(c), pts.to_vec(), thr),
                None => (None, Vec::new(), None),
            };
            (spans, points, track, thr, p.map(|p| p.lane_label()).unwrap_or_default())
        };
        #[cfg(not(feature = "onnx"))]
        let (pred_spans, pred_points, pred_track, pred_thr, pred_label): (Vec<ui::plot::PredSpan>, Vec<(f64, f64, f32)>, Option<usize>, Option<f32>, String)
            = Default::default();
        let pred_curve = pred_track.map(|class| ui::plot::PredCurve {
            points: &pred_points, class, threshold: pred_thr,
        });

        let has_asr = doc.asr_for.is_some() || doc.asr_live.is_some();
        let has_zap = doc.zapline_for.is_some();
        let ghost_label = match (has_asr, has_zap) {
            (true, true)  => "ASR + ZapLine",
            (false, true) => "ZapLine cleaned",
            _             => "ASR cleaned",
        };
        let plot_state = view.cache.as_deref().zip(layout.as_ref()).map(|(cache, l)| {
            ui::plot::PlotState {
                cache,
                predictions:      &pred_spans,
                prediction_curve: pred_curve,
                prediction_label: &pred_label,
                ghost:         view.ghost.as_deref(),
                ghost_label,
                // Shade the ASR calibration window: for a live pane the bracket being
                // recorded (or the reference the live model was learned from); for a file
                // the fixed offline calibration slice while the cleaned overlay is active.
                calib_window:  if doc.is_live() {
                    doc.asr_calib_band()
                } else {
                    doc.asr_source.as_ref()
                        .and(doc.edits.asr.filter(|a| a.enabled && a.calib_start_s.is_some()))
                        .map(|a| a.calib_range(dur))
                },
                // A live bracket being recorded right now → draw the band prominently.
                calib_active:  doc.asr_calib_start.is_some(),
                bci_overlays:  &doc.bci_overlays,
                y_hi:          l.y_hi,
                y_lo:          l.y_lo,
                view_x0:       view.view_x0,
                view_width:    view.view_width,
                // Axis labels read on the shared session clock; 0.0 for files / solo streams.
                time_origin:   doc.source.as_ref().map_or(0.0, |s| s.time_origin_s()),
                amplitude:     view.amplitude,
                uv_per_div,
                scale_label:   &scale_label,
                annotations:   &markers,
                mode,
                ann_drag: *ann_drag,
                crops:         &crops,
                crop_sel,
                crop_pending:  *crop_pending,
                vis_src:       &l.vis_src,
                vis_offset:    &l.vis_offset,
                vis_gain:      &l.vis_gain,
                vis_group:     &l.vis_group,
                vis_color:     &l.vis_color,
                vis_names:     &l.vis_names,
                vis_scale:     &l.vis_scale,
                vis_quality:   &l.vis_quality,
                n_total:       l.n_total,
                max_scroll:    l.max_scroll,
                ch_scroll:     view.ch_scroll,
                ch_scroll_f:   view.ch_scroll_f,
                n_visible:     n_vis,
                duration_s:    dur,
                zoomed_in,
                sweep:         live_follow && super::view::LIVE_SWEEP,
                gpu:           wgpu,
                // Phosphor trail only while actively following a live edge; files and
                // paused views draw flat (Off → the shader leaves every trace fully lit).
                phosphor:      if live_follow { view.phosphor } else { crate::ui::trace::Phosphor::Off },
            }
        });

        let load_lbl = doc.loading.is_some().then(|| doc.loading_label());
        let content = if let Some(ref e) = doc.error {
            ui::plot::PlotContent::Error(e.as_str())
        } else if let Some(ref ps) = plot_state {
            ui::plot::PlotContent::Ready(ps)
        } else if doc.is_live() {
            // Connected, but the first samples haven't arrived (or been decoded) yet — a
            // live stream, not an empty app, so show a "waiting" spinner rather than the
            // open-a-file placeholder.
            ui::plot::PlotContent::Idle { busy: Some("Waiting for stream…") }
        } else {
            ui::plot::PlotContent::Idle { busy: load_lbl.as_deref() }
        };
        ui::plot::show_in(ui, content)
    };

    // ── Background processing indicator (ZapLine/ASR, bad-ch detect, Auto-ICA) ─
    // Whole-recording passes run off-thread; surface a non-blocking spinner over the
    // plot while keeping the pre-clean signal interactive.
    let bg_busy: Option<(&str, Option<u32>)> = if doc.asr_rx.is_some() {
        let pct = doc.asr_progress.load(std::sync::atomic::Ordering::Relaxed).min(100);
        let label = match (doc.asr_for.is_some(), doc.zapline_for.is_some()) {
            (true,  true)  => "Computing ASR + ZapLine",
            (false, true)  => "Computing ZapLine-plus",
            _              => "Computing ASR",
        };
        Some((label, Some(pct)))
    } else if doc.badchan.rx.is_some() {
        Some(("Detecting bad channels", None))
    } else if doc.ica.rx.is_some() {
        Some(("Fitting Auto-ICA", None))
    } else {
        None
    };
    if let Some((label, pct)) = bg_busy {
        egui::Area::new(egui::Id::new(("asr_computing", doc.id)))
            .order(egui::Order::Foreground)
            .fixed_pos(egui::pos2(body.center().x - 80.0, body.top() + 12.0))
            .show(ui.ctx(), |ui| {
                egui::Frame::popup(ui.style()).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui::loading::Busy::new(label).with_progress(pct).inline(ui, 16.0, true);
                    });
                });
            });
    }

    // ── Live-ASR loading indicator ────────────────────────────────────────────
    // The live model fits off-thread and the cleaned edge trails by the look-ahead, so the
    // plot rides raw for a moment after "Stop calibration".  Surface a spinner over that gap
    // (the raw trace stays live underneath) so the wait reads as "loading", not stalled.
    if let Some(label) = doc.live_asr_loading_label() {
        egui::Area::new(egui::Id::new(("asr_live_loading", doc.id)))
            .order(egui::Order::Foreground)
            .fixed_pos(egui::pos2(body.center().x - 80.0, body.top() + 12.0))
            .show(ui.ctx(), |ui| {
                egui::Frame::popup(ui.style()).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui::loading::Busy::new(label).inline(ui, 16.0, true);
                    });
                });
            });
    }

    // ── Apply viewport commands to this pane's view ───────────────────────────
    // Latch the hovered time (for a topomap of this file to sample); `None` clears
    // it when the pointer leaves, so the topomap falls back to the view centre.
    view.hover_time = cmd.hover_time;
    // Latch the drawn plot width so the next decode sizes its point budget to it.
    if let Some(px) = cmd.plot_px_w { view.plot_px_w = Some(px); }
    // A manual gain change takes the live scale out of auto-range (it then holds
    // fixed at whatever the user sets); the live bar's Auto toggle re-enables it.
    if let Some(f)  = cmd.amp_multiply { view.amplitude *= f; doc.live_scale_auto = false; }
    // Moving through time (drag / h-scrollbar) leaves follow mode so the user can inspect
    // the past; the live bar's Follow / Live view bring it back.  *Zooming* a following
    // live view does not: it only changes how many seconds are on screen, stepping along
    // the fixed live windows (`view::LIVE_WINDOWS_S`) so it's always one step back to where
    // it was.  (It used to pause the stream and zoom by arbitrary ×0.85 steps, which made
    // getting back to a good live view a hunt.)
    let live_follow = view.follow && doc.is_live();
    if cmd.new_view_x0.is_some() { view.follow = false; }
    if let Some(x0) = cmd.new_view_x0  { view.view_x0 = x0; }
    if let Some((factor, anchor)) = cmd.zoom {
        if live_follow {
            view.live_zoom_scroll(factor);
        } else {
            view.follow = false;
            let ax = view.view_x0 + anchor * view.view_width;
            view.view_width = (view.view_width * factor).clamp(min_view, dur);
            view.view_x0 = ax - anchor * view.view_width;
        }
    }
    if let Some((s, sf)) = cmd.ch_scroll {
        view.ch_scroll = s;
        view.ch_scroll_f = sf;
    }

    // ── Apply on-plot annotation edits to this pane's document ────────────────
    let stamp_lbl = || -> String {
        let t = active_label.trim();
        if t.is_empty() { "marker".to_string() } else { t.to_string() }
    };
    if let Some(end) = cmd.ann_span_commit {
        if let Some(crate::ui::AnnDrag::NewSpan { anchor_s, .. }) = *ann_drag {
            let onset = anchor_s.min(end);
            let d = (end - anchor_s).abs();
            let mut new_id = 0;
            doc.commit(|e| {
                new_id = e.add_annotation_with_duration(onset, d, stamp_lbl());
            });
            doc.selected = Some(new_id);
        }
    }
    if let Some((id, onset, d)) = cmd.ann_move_commit {
        if doc.edits.annotations.iter().any(|a| a.id == id && (a.onset_s != onset || a.duration_s != d)) {
            doc.commit(|e| e.set_span(id, onset, d));
        }
        doc.selected = Some(id);
    }
    if let Some(next_drag) = cmd.ann_drag_set {
        *ann_drag = next_drag;
    }
    if let Some(id) = cmd.ann_select {
        doc.selected = Some(id);
    }
    if let Some(t) = cmd.ann_add_at {
        let mut new_id = 0;
        doc.commit(|e| {
            new_id = e.add_annotation_with_duration(t, stamp_dur_s, stamp_lbl());
        });
        doc.selected = Some(new_id);
    }

    // ── Apply crop drag-selection to this pane's document ─────────────────────
    if let Some(t) = cmd.crop_begin {
        *crop_pending = Some(t);
    }
    if let Some(end) = cmd.crop_commit {
        if let Some(start) = crop_pending.take() {
            let mut new_id = None;
            doc.commit(|e| new_id = e.add_crop(start, end, dur, "crop".to_string()));
            if new_id.is_some() { doc.crop_selected = new_id; }
        }
    }

    // ── Floating nav overlay (zoom / pan / amplitude / channel-scroll) ────────
    // Docked to this pane's own body, acting directly on this view.  Mutations
    // land next frame (the viewport is re-clamped at the top of render_pane),
    // exactly as the mouse gestures above.
    if hide_overlay && view.cache.is_some() {
        paint_phasic_watermark(ui.painter(), body);
    }
    let mut nav_used = false;
    if view.cache.is_some() && !hide_overlay {
        let n_total = layout.as_ref().map_or(0, |l| l.n_total);
        #[cfg(feature = "onnx")]
        let lane_h = match doc.predictions.as_ref().filter(|p| p.lane_visible) {
            Some(p) => ui::plot::prediction_lane_height(
                p.display_curve().is_some_and(|(_, pts)| !pts.is_empty()),
                !p.display_spans().is_empty(),
            ),
            None => 0.0,
        };
        #[cfg(not(feature = "onnx"))]
        let lane_h = 0.0_f32;
        let nav_body = if lane_h > 0.0 {
            egui::Rect::from_min_max(
                body.min,
                egui::pos2(body.right(), (body.bottom() - lane_h - 4.0).max(body.top() + 48.0)),
            )
        } else {
            body
        };
        nav_used = ui::paneoverlay::bar(ui, nav_body, ui.id().with("plotnav"), |ui| {
            let mut hit = false;
            // Fit: a file fits the whole recording; a live stream has no "whole", so the same
            // button is the way back to the default live view (Home does the same).
            let live = doc.is_live();
            let fit_hint = if live { "Live view: follow the live edge at the default window and scale  ·  Home" }
                           else    { "Fit the whole recording" };
            if ui::paneoverlay::tool(ui, icon::ARROWS_OUT, fit_hint).clicked() {
                if live {
                    view.go_live(doc);
                } else {
                    view.view_x0 = 0.0;
                    view.view_width = dur;
                    view.follow = false;
                }
                hit = true;
            }
            // Zoom keeps a following live view following (one live-window step per click);
            // anywhere else it's the usual centre zoom, which leaves follow mode.
            let live_follow = view.follow && live;
            if ui::paneoverlay::tool(ui, icon::MAGNIFYING_GLASS_PLUS, "Zoom in  ·  scroll up").clicked() {
                if live_follow { view.live_zoom_step(-1); } else {
                    zoom_view(view, ZOOM_IN, dur, min_view);
                    view.follow = false;
                }
                hit = true;
            }
            if ui::paneoverlay::tool(ui, icon::MAGNIFYING_GLASS_MINUS, "Zoom out  ·  scroll down").clicked() {
                if live_follow { view.live_zoom_step(1); } else {
                    zoom_view(view, ZOOM_OUT, dur, min_view);
                    view.follow = false;
                }
                hit = true;
            }
            ui::theme::bar_divider(ui);
            if ui::paneoverlay::tool(ui, icon::CARET_LEFT, "Pan left  ·  ← / drag plot").clicked() {
                view.view_x0 -= PAN_STEP * view.view_width;
                view.follow = false;
                hit = true;
            }
            if ui::paneoverlay::tool(ui, icon::CARET_RIGHT, "Pan right  ·  → / drag plot").clicked() {
                view.view_x0 += PAN_STEP * view.view_width;
                view.follow = false;
                hit = true;
            }
            ui::theme::bar_divider(ui);
            // No µV/div readout here — the plot paints its own (export-safe)
            // scale label; the overlay is chrome and wouldn't be in a PNG export.
            // −/+ step the *displayed* µV-per-div along the round 1/2/5 ladder (…50 → 100
            // → 200…) rather than a raw ×1.25, so the scale lands on clean, predictable
            // numbers — the Explore-style preset feel, from our own continuous gain.
            // (Shift-scroll stays a continuous fine-tune.)
            let step_div = |view: &mut PlotView, dir: i32| {
                let div = (row_height_uv / view.amplitude).max(1e-9);
                let new_div = crate::data::round_ladder(div, dir);
                view.amplitude = (row_height_uv / new_div.max(1e-9)).clamp(0.005, 1000.0);
            };
            // Modality-neutral wording — the per-group unit lives in the scale-bar label,
            // and this control scales every group at once (not just a µV EEG plot).
            if ui::paneoverlay::tool(ui, icon::MINUS, "Coarser  (larger scale per division)  ·  Shift+scroll down").clicked() {
                step_div(view, 1);                 // more signal per division
                doc.live_scale_auto = false;
                hit = true;
            }
            if ui::paneoverlay::tool(ui, icon::PLUS, "Finer  (smaller scale per division)  ·  Shift+scroll up").clicked() {
                step_div(view, -1);
                doc.live_scale_auto = false;
                hit = true;
            }
            // Channel density & scrolling (shown whenever > 8 channels exist).
            if n_total > N_VISIBLE {
                ui::theme::bar_divider(ui);
                hit |= channel_density_menu(ui, view, n_total, false);
                let cur_max = n_total.saturating_sub(view.visible_rows());
                if cur_max > 0 {
                    let step = if ui.input(|i| i.modifiers.shift) { view.visible_rows() } else { 1 };
                    if ui::paneoverlay::tool(
                        ui,
                        icon::CARET_UP,
                        "Previous channel (Shift+click: previous page)",
                    ).clicked() {
                        let n = view.ch_scroll.saturating_sub(step);
                        view.ch_scroll = n;
                        view.ch_scroll_f = n as f64;
                        hit = true;
                    }
                    if ui::paneoverlay::tool(
                        ui,
                        icon::CARET_DOWN,
                        "Next channel (Shift+click: next page)",
                    ).clicked() {
                        let n = (view.ch_scroll + step).min(cur_max);
                        view.ch_scroll = n;
                        view.ch_scroll_f = n as f64;
                        hit = true;
                    }
                }
            }
            ui::theme::bar_divider(ui);
            if ui::paneoverlay::tool(ui, "PNG", "Export visible plot as PNG image").clicked() {
                let stem = doc.file_name.as_deref()
                    .and_then(|n| std::path::Path::new(n).file_stem())
                    .and_then(|s| s.to_str())
                    .unwrap_or("phasic")
                    .to_string();
                *export_png = Some((body, stem));
                hit = true;
            }
            if ui::paneoverlay::tool(ui, "SVG", "Export visible plot as vector SVG").clicked() {
                if let Some(cache) = view.cache.as_deref() {
                    let stem = doc.file_name.as_deref()
                        .and_then(|n| std::path::Path::new(n).file_stem())
                        .and_then(|s| s.to_str())
                        .unwrap_or("phasic")
                        .to_string();
                    let title = doc.file_name.clone().unwrap_or_else(|| "Phasic".into());
                    let start = view.ch_scroll.min(cache.n_channels);
                    let end = (start + view.visible_rows()).min(cache.n_channels);
                    let base_row = (row_height_uv / view.amplitude.max(1e-6)).max(1e-6);
                    let channels: Vec<crate::io::svg_export::SvgChannel> = (start..end)
                        .filter_map(|ci| {
                            let mut samples = cache.trace(ci)?.to_vec();
                            let name = cache.channel_names.get(ci)
                                .cloned()
                                .unwrap_or_else(|| format!("Ch{}", ci + 1));
                            let unit = doc.ch_meta.get(ci)
                                .map(|m| m.unit.clone())
                                .unwrap_or_else(|| "µV".into());
                            let gain = doc.ch_gain.get(ci).copied().unwrap_or(1.0).max(1e-6);
                            // Convert both samples and row_height from display space (µV)
                            // into the channel's declared unit (e.g. mV → ÷1000) so scale
                            // bar labels and trace amplitudes stay consistent.
                            let uv_fac = crate::signal::uv_factor(&unit);
                            let row_height = if uv_fac != 1.0 && uv_fac != 0.0 {
                                let inv = 1.0 / uv_fac as f32;
                                for v in &mut samples { *v *= inv; }
                                (base_row / gain) / uv_fac
                            } else {
                                base_row / gain
                            };
                            Some(crate::io::svg_export::SvgChannel {
                                name,
                                unit,
                                samples,
                                row_height,
                            })
                        })
                        .collect();
                    let spec = crate::io::svg_export::SvgPlotSpec {
                        title,
                        x0: view.view_x0,
                        width_s: view.view_width,
                        timestamps: cache.timestamps.clone(),
                        valid: cache.valid.clone(),
                        channels,
                        annotations: doc.edits.annotations_io(),
                    };
                    *export_svg = Some((spec, stem));
                }
                hit = true;
            }
            hit
        });
    }

    cmd.focus_requested || nav_used || live_bar
}

/// Paint a crisp, HiDPI Phasic logo + wordmark badge in the top-right corner of a plot
/// body during PNG screenshot export.
fn paint_phasic_watermark(p: &egui::Painter, body: egui::Rect) {
    let pad = 10.0_f32;
    let icon_sz = 18.0_f32;
    let font_id = egui::FontId::proportional(12.5);
    let text_col = egui::Color32::from_rgba_unmultiplied(235, 242, 246, 230);
    let galley = p.layout_no_wrap("Phasic".to_string(), font_id, text_col);
    let pill_w = 8.0 + icon_sz + 6.0 + galley.size().x + 9.0;
    let pill_h = 26.0_f32;
    let pill = egui::Rect::from_min_size(
        egui::pos2(body.right() - pad - pill_w, body.top() + pad),
        egui::vec2(pill_w, pill_h),
    );
    p.rect(
        pill,
        6.0,
        egui::Color32::from_rgba_unmultiplied(15, 25, 33, 195),
        egui::Stroke::new(1.0, egui::Color32::from_rgba_unmultiplied(63, 209, 176, 90)),
    );

    // Mini Phasic icon mark (scaled from 64×64 brand SVG)
    let icon_min = egui::pos2(pill.left() + 8.0, pill.center().y - icon_sz * 0.5);
    let icon_rect = egui::Rect::from_min_size(icon_min, egui::vec2(icon_sz, icon_sz));
    let s = icon_sz / 64.0;
    let pt = |x: f32, y: f32| egui::pos2(icon_min.x + x * s, icon_min.y + y * s);
    p.rect_filled(icon_rect, 4.0, egui::Color32::from_rgb(0x1B, 0x3A, 0x4B));
    let muted = egui::Stroke::new(3.2 * s, egui::Color32::from_rgb(0x6E, 0x8C, 0x9B));
    p.line_segment([pt(15.0, 20.0), pt(34.0, 20.0)], muted);
    p.line_segment([pt(15.0, 29.0), pt(43.0, 29.0)], muted);
    p.line_segment([pt(15.0, 48.0), pt(29.0, 48.0)], muted);
    let wave = egui::Stroke::new(3.8 * s, egui::Color32::from_rgb(0x3F, 0xD1, 0xB0));
    p.add(egui::Shape::line(
        vec![
            pt(15.0, 39.0),
            pt(25.0, 39.0),
            pt(30.5, 25.0),
            pt(37.0, 37.5),
            pt(43.0, 39.0),
            pt(49.0, 39.0),
        ],
        wave,
    ));

    // Wordmark
    p.galley(
        egui::pos2(icon_rect.right() + 6.0, pill.center().y - galley.size().y * 0.5),
        galley,
        text_col,
    );
}

/// The live-recording control bar: a "● LIVE" indicator with the running sample
/// count / duration, a follow-live-edge toggle (pause to inspect), and a Stop
/// button.  Stopping is deferred to `App` (which finalizes the spool and swaps in
/// the recorded file) via `stop_live`.  Returns whether it was interacted with.
/// A compact horizontal dBFS level meter for a live audio stream: a bar that fills with
/// the current peak (mapped from `METER_FLOOR` dBFS → 0), green→amber near the top, and a
/// held **red clip** flag when a sample reaches full scale.  `peak` is linear (0…~1).
fn audio_level_meter(ui: &mut egui::Ui, peak: f64) {
    use crate::signal::{linear_to_dbfs, CLIP_LEVEL};
    const METER_FLOOR: f64 = -48.0;                 // bottom of the visible range (dBFS)

    let db = linear_to_dbfs(peak);
    let frac = ((db - METER_FLOOR) / -METER_FLOOR).clamp(0.0, 1.0) as f32;
    let clip = peak >= CLIP_LEVEL;

    let (rect, resp) = ui.allocate_exact_size(egui::vec2(64.0, 12.0), egui::Sense::hover());
    let p = ui.painter();
    p.rect_filled(rect, 2.0, theme::scroll_track());
    if frac > 0.0 {
        let fill = egui::Rect::from_min_size(rect.min, egui::vec2(rect.width() * frac, rect.height()));
        // Green through most of the range, amber in the top ~6 dB (frac > ~0.85).
        let col = if clip { theme::error() }
                  else if frac > 0.85 { theme::asr_clean() }
                  else { theme::accent() };
        p.rect_filled(fill, 2.0, col);
    }
    // A persistent clip pip at the right edge.
    if clip {
        let pip = egui::Rect::from_min_size(
            egui::pos2(rect.right() - 4.0, rect.top()), egui::vec2(4.0, rect.height()));
        p.rect_filled(pip, 2.0, theme::error());
    }
    let txt = if peak <= 1e-6 { "−∞ dBFS".to_string() } else { format!("{db:.0} dBFS") };
    resp.on_hover_text(format!("Live audio level — {txt}{}", if clip { "  ·  CLIPPING" } else { "" }));
}

/// **Link** — sync this pane's pan/zoom/sweep with the rest of its session, on the shared
/// session clock.  Shown only for a pane that belongs to a session group; returns whether
/// it was clicked.
///
/// Deliberately not live-specific: a session is a set of streams sharing a clock, and an
/// XDF file's streams are exactly that with the recording already finished.  Both bars call
/// this so the control is identical either way.
fn link_toggle(ui: &mut egui::Ui, view: &mut PlotView) -> bool {
    if view.link_group.is_none() { return false; }
    if ui.selectable_label(view.linked, format!("{}  Link", icon::LINK))
        .on_hover_text("Sync pan/zoom with the other panes of this session")
        .clicked()
    {
        view.linked = !view.linked;
        return true;
    }
    false
}

/// The bar for a **file** pane that belongs to a session — the streams of one XDF.
///
/// Only Link: the live bar's other controls (Stop, throughput, live ASR, trail) are all
/// about a recording still in progress, and none of them mean anything for a finished one.
/// Look up a channel's hardware impedance published via `meta/1` under `impedance/<ch>`
/// (case-insensitive fallback), returning `(raw_value, parsed_kohm)`.
fn channel_impedance<'a>(
    meta: &'a std::collections::BTreeMap<String, crate::data::live::LiveMetadataEntry>,
    ch_name: &str,
) -> Option<(&'a str, Option<f64>)> {
    let exact = format!("impedance/{ch_name}");
    if let Some(entry) = meta.get(&exact) {
        return Some((entry.value.as_str(), crate::dsp::quality::parse_impedance_kohm(&entry.value)));
    }
    for (k, entry) in meta {
        if let Some(rest) = k.strip_prefix("impedance/").or_else(|| k.strip_prefix("Impedance/")) {
            if rest.eq_ignore_ascii_case(ch_name) {
                return Some((entry.value.as_str(), crate::dsp::quality::parse_impedance_kohm(&entry.value)));
            }
        }
    }
    None
}

fn render_session_bar(ui: &mut egui::Ui, view: &mut PlotView, doc: &Document) -> bool {
    let mut hit = false;
    theme::pane_bar_wrapped(ui, |ui| {
        ui.label(egui::RichText::new(format!("{} SESSION", icon::LINK_SIMPLE))
            .color(theme::accent()).strong());
        // Where this stream sits in the session — the reason its pane's time axis doesn't
        // start at zero.  Silent for the stream that anchors it.
        let origin = doc.source.as_ref().map_or(0.0, |s| s.time_origin_s());
        if origin.abs() > 1e-6 {
            ui.label(egui::RichText::new(format!("starts +{origin:.2} s"))
                .small().color(theme::text_muted()))
                .on_hover_text("This stream began later than the session's first sample");
        }
        hit |= link_toggle(ui, view);
    });
    hit
}

/// Shared visible-channel density menu (`8 ch / 16 ch / 32 ch / All (64 ch)`)
/// used by both the floating plot overlay and the live control bar.
fn channel_density_menu(
    ui: &mut egui::Ui,
    view: &mut PlotView,
    n_total: usize,
    with_icon: bool,
) -> bool {
    let mut changed = false;
    let cur_vis = view.visible_rows();
    let shown = cur_vis.min(n_total);
    let lbl = if with_icon {
        format!("{}  {shown} ch", icon::ROWS)
    } else {
        format!("{shown} ch")
    };
    ui.menu_button(lbl, |ui| {
        for &p in &crate::ui::VISIBLE_CH_PRESETS {
            if p < n_total {
                if ui.selectable_label(cur_vis == p, format!("{p} ch")).clicked() {
                    view.set_visible_rows(p, n_total);
                    changed = true;
                    ui.close_menu();
                }
            }
        }
        if n_total <= crate::ui::MAX_VISIBLE_CH {
            if ui.selectable_label(cur_vis >= n_total, format!("All ({n_total} ch)")).clicked() {
                view.set_visible_rows(n_total, n_total);
                changed = true;
                ui.close_menu();
            }
        } else if ui.selectable_label(
            cur_vis == crate::ui::MAX_VISIBLE_CH,
            format!("{} ch (max)", crate::ui::MAX_VISIBLE_CH),
        ).clicked() {
            view.set_visible_rows(crate::ui::MAX_VISIBLE_CH, n_total);
            changed = true;
            ui.close_menu();
        }
    }).response.on_hover_text(
        "Visible channels per page (Alt+scroll or scroll channel labels to pan; PgUp/PgDn to page)",
    );
    changed
}

/// Solid filled status indicator dot (`LIVE`, `REC`), avoiding hollow outline
/// icons that read like unselected radio buttons.
fn status_dot(ui: &mut egui::Ui, color: egui::Color32) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(8.0, theme::CONTROL_H), egui::Sense::hover());
    ui.painter().circle_filled(rect.center(), 3.8, color);
}

/// Compact elapsed time readout for the live bar (`4.2 s` under a minute, `1:05` under an hour,
/// `7:08:55` for multi-hour recordings).
fn format_elapsed(secs: f64) -> String {
    if secs < 60.0 {
        format!("{secs:.1} s")
    } else {
        let total = secs as u64;
        if total >= 3600 {
            format!("{}:{:02}:{:02}", total / 3600, (total % 3600) / 60, total % 60)
        } else {
            format!("{}:{:02}", total / 60, total % 60)
        }
    }
}

/// High-contrast painted seek bar for Live Replay transport (always visible in both
/// Light and Dark themes, replacing `egui::Slider`'s low-contrast rail).
fn replay_seek_bar(ui: &mut egui::Ui, cur_s: f64, tot_s: f64) -> Option<f64> {
    let (rect, resp) = ui.allocate_exact_size(
        egui::vec2(124.0, theme::CONTROL_H),
        egui::Sense::click_and_drag(),
    );
    let resp = resp
        .on_hover_cursor(egui::CursorIcon::PointingHand)
        .on_hover_text("Seek replay position in source recording");

    let pad_x = 6.0;
    let track = egui::Rect::from_center_size(
        rect.center(),
        egui::vec2((rect.width() - pad_x * 2.0).max(12.0), 5.0),
    );
    let frac = if tot_s > 0.0 { (cur_s / tot_s).clamp(0.0, 1.0) as f32 } else { 0.0 };
    let knob_x = egui::lerp(track.left()..=track.right(), frac);

    let p = ui.painter();
    p.rect(track, 2.5, theme::scroll_track(), egui::Stroke::new(1.0, theme::border()));
    if frac > 0.0 {
        let filled = egui::Rect::from_min_max(track.min, egui::pos2(knob_x, track.bottom()));
        p.rect_filled(filled, 2.5, theme::accent());
    }
    let r = if resp.hovered() || resp.dragged() { 6.0 } else { 5.0 };
    p.circle(
        egui::pos2(knob_x, track.center().y),
        r,
        theme::surface(),
        egui::Stroke::new(1.5, theme::accent()),
    );

    if resp.clicked() || resp.dragged() {
        if let Some(pos) = resp.interact_pointer_pos() {
            let f = ((pos.x - track.left()) / track.width()).clamp(0.0, 1.0) as f64;
            return Some(f * tot_s);
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn render_live_bar(ui: &mut egui::Ui, view: &mut PlotView, doc: &mut Document, stop_live: &mut Option<DocId>,
                   stop_session: &mut Option<SessionId>, record_toggle: &mut Option<SessionId>,
                   session_multi: &HashSet<SessionId>,
                   session_rec_s: &std::collections::HashMap<SessionId, f64>,
                   calibrate_asr: &mut Option<DocId>, open_bci: &mut Option<DocId>,
                   mains_hz: f64) -> bool {
    let (n, sfreq, lost) = doc.source.as_ref()
        .map(|s| (s.n_samples(), s.sfreq(), s.lost_samples()))
        .unwrap_or((0, 1.0, 0));
    let secs = if sfreq > 0.0 { n as f64 / sfreq as f64 } else { 0.0 };

    // ── Measured throughput ───────────────────────────────────────────────────
    // The *delivered* rate, not the stream's nominal one: sample the growth of delivered
    // samples (`n_samples - lost_samples`, excluding zero-filled gap filler) against the
    // wall clock and EMA-smooth it (chunks arrive in bursts, so the instantaneous rate is
    // far too noisy to read).  A reading that sags below nominal — or a rising "lost"
    // count — is the clearest sign of a struggling link.
    let delivered = n.saturating_sub(lost);
    let now = ui.input(|i| i.time);
    if let Some((pn, pt)) = doc.live_rate_prev {
        let dt = now - pt;
        if dt >= RATE_SAMPLE_S {
            let inst = (delivered.saturating_sub(pn)) as f64 / dt;
            doc.live_rate = Some(match doc.live_rate {
                Some(r) => r + (inst - r) * (1.0 - (-dt / RATE_TAU_S).exp()),
                None    => inst,
            });
            doc.live_rate_prev = Some((delivered, now));
        }
    } else {
        doc.live_rate_prev = Some((delivered, now));
    }

    let is_replay = doc.replay.is_some();
    let mut hit = false;
    theme::pane_bar_wrapped(ui, |ui| {
        if let Some(ctrl) = doc.replay.clone() {
            // ── Replay transport controls ─────────────────────────────────────
            let paused = ctrl.is_paused();
            ui.label(egui::RichText::new(format!("{} REPLAY", icon::PLAY_CIRCLE))
                .color(theme::accent()).strong());
            let (p_icon, p_tip) = if paused {
                (icon::PLAY, "Resume live replay")
            } else {
                (icon::PAUSE, "Pause live replay")
            };
            if ui.button(p_icon).on_hover_text(p_tip).clicked() {
                ctrl.toggle_pause();
                hit = true;
            }
            // Playback speed picker (0.25× .. 4×).
            let spd = ctrl.speed();
            let spd_lbl = if spd >= 1.0 && (spd - spd.round()).abs() < 0.01 {
                format!("{spd:.0}×")
            } else {
                format!("{spd}×")
            };
            ui.menu_button(spd_lbl, |ui| {
                for &s in &super::replay::REPLAY_SPEEDS {
                    let lbl = if s >= 1.0 { format!("{s:.0}×") } else { format!("{s}×") };
                    if ui.selectable_label((spd - s).abs() < 0.01, lbl).clicked() {
                        ctrl.set_speed(s);
                        hit = true;
                        ui.close_menu();
                    }
                }
            }).response.on_hover_text("Live replay playback speed");
            if ui.selectable_label(ctrl.is_looping(), icon::REPEAT)
                .on_hover_text("Loop recording seamlessly when replay reaches the end")
                .clicked()
            {
                ctrl.toggle_loop();
                hit = true;
            }
            let (cur_s, tot_s) = ctrl.progress_s();
            if let Some(target_s) = replay_seek_bar(ui, cur_s, tot_s) {
                let target_samp = (target_s * ctrl.sfreq as f64).round() as usize;
                ctrl.request_seek(target_samp);
                hit = true;
            }
            let prog_txt = if tot_s >= 60.0 {
                format!("{} / {}", format_elapsed(cur_s), format_elapsed(tot_s))
            } else {
                format!("{cur_s:.1} / {tot_s:.1} s")
            };
            ui.label(egui::RichText::new(prog_txt)
                .small().num().color(theme::text_muted()));
        } else {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                status_dot(ui, theme::error());
                ui.label(egui::RichText::new("LIVE").color(theme::error()).strong());
            });
            ui.label(egui::RichText::new(format_elapsed(secs))
                .small().num().color(theme::text_muted()))
                .on_hover_text(format!("{n} samples received ({sfreq:.0} Hz nominal)"));

            // ── Stream (LSL connection / delivery) ────────────────────────────
            match doc.live_seen {
                Some((sn, _)) if sn == n => {}
                _ => doc.live_seen = Some((n, now)),
            }
            let stalled_s = doc.live_seen.map_or(0.0, |(_, t)| now - t);
            let stalled   = stalled_s > 1.0;
            let rate_off  = secs > 5.0 && doc.live_rate
                .is_some_and(|r| sfreq > 0.0 && (r - sfreq as f64).abs() > sfreq as f64 * 0.1);
            let health = doc.live_health;
            let reconnecting = health.is_some_and(|h| !h.connected);
            let resent = health.and_then(|h| h.resent).unwrap_or(0);
            let (mark, col) = if stalled { (icon::WARNING, theme::error()) }
                              else if reconnecting || rate_off || lost > 0 { (icon::WARNING, theme::warn()) }
                              else { (icon::CHECK, theme::text_muted()) };
            let mut stream_txt = format!("{}  Stream {mark}", icon::PLUGS_CONNECTED);
            if reconnecting {
                stream_txt.push_str(" reconnecting…");
            } else if stalled {
                stream_txt.push_str(&format!(" no data {stalled_s:.0} s"));
            } else if let Some(rate) = doc.live_rate {
                stream_txt.push_str(&format!(" {rate:.0} Hz"));
            }
            if let Some(h) = health {
                stream_txt.push_str(&format!(" · {}", h.transport.short()));
                if h.encrypted { stream_txt.push_str(" · ENC"); }
            }
            if lost > 0 { stream_txt.push_str(&format!(" · {lost} lost")); }
            if resent > 0 { stream_txt.push_str(&format!(" · {resent} recovered")); }
            let mut hover = format!(
                "Stream — the LSL connection: are samples arriving from the device over the \
                 network?\n\n\
                 Arriving at: {}\nNominal rate: {sfreq:.0} Hz\nLost samples: {lost}",
                doc.live_rate.map_or("—".to_string(), |r| format!("{r:.0} Hz")),
            );
            if let Some(h) = health {
                hover.push_str(&format!("\nTransport: {}", h.transport.long()));
                if let Some(lat) = h.latency_s {
                    hover.push_str(&format!("\nArrival latency: {:.1} ms", lat * 1e3));
                }
                if let Some(w) = h.lost_wire {
                    hover.push_str(&format!("\nWire lost (seq/1): {w}"));
                }
                if h.dropped_buf > 0 {
                    hover.push_str(&format!("\nInlet buffer dropped: {}", h.dropped_buf));
                }
                if let Some(r) = h.resent {
                    hover.push_str(&format!("\nRecovered (resume/1): {r}"));
                }
                if h.recoveries > 0 {
                    hover.push_str(&format!("\nReconnects: {}", h.recoveries));
                }
                if h.compressed {
                    match h.compression_ratio {
                        Some(ratio) => hover.push_str(&format!("\nCompression (comp/1): {:.0}% of raw", ratio * 100.0)),
                        None        => hover.push_str("\nCompression (comp/1): active"),
                    }
                }
                if h.encrypted {
                    hover.push_str("\nEncryption (enc/1): active");
                }
                if let Some(drift) = h.clock_drift {
                    hover.push_str(&format!("\nClock drift: {:+.1} ppm", drift * 1e6));
                }
                if let Some(rtt) = h.clock_uncertainty {
                    hover.push_str(&format!("\nClock RTT: {:.2} ms", rtt * 1e3));
                }
                if h.buffer_capacity > 0 {
                    hover.push_str(&format!("\nInlet queue: {} / {} samples", h.buffered, h.buffer_capacity));
                }
                if h.live_metadata {
                    hover.push_str("\nLive metadata (meta/1): active");
                }
            }
            hover.push_str(
                "\n\nSays nothing about signal quality — see Electrodes for that.\n\
                 ⚠ = slower than the nominal rate, dropped samples, reconnecting, or no data for \
                 over a second (device off, out of range, network trouble).",
            );
            ui.label(egui::RichText::new(stream_txt).small().color(col))
                .on_hover_text(hover);
        }

        // ── Electrodes (electrophysiology signal quality + optional meta/1 impedance) ──
        let names = doc.source.as_ref().map(|s| s.channel_names().to_vec()).unwrap_or_default();
        let has_passive = doc.live_quality.iter().any(Option::is_some);
        let has_imp = names.iter().any(|name| channel_impedance(&doc.live_metadata, name).is_some());
        if has_passive || has_imp {
            use crate::dsp::quality::{impedance_status, QualityStatus};
            let mut counts: Vec<(&'static str, usize)> = Vec::new();
            let (mut detail, mut any_bad) = (String::new(), false);
            let mut imp_lines = String::new();
            let mut high_z_count = 0usize;
            for (i, name) in names.iter().enumerate() {
                if let Some((raw_z, kohm)) = channel_impedance(&doc.live_metadata, name) {
                    let z_st = kohm.map_or(QualityStatus::Good, impedance_status);
                    if z_st != QualityStatus::Good {
                        high_z_count += 1;
                        any_bad |= z_st == QualityStatus::Bad;
                    }
                    imp_lines.push_str(&format!("• {name}: {raw_z}\n"));
                }
                let Some(q) = doc.live_quality.get(i).and_then(|o| o.as_ref()) else { continue };
                let Some((tag, why)) = q.explain() else { continue };
                any_bad |= q.status() == QualityStatus::Bad;
                match counts.iter_mut().find(|(t, _)| *t == tag) {
                    Some((_, c)) => *c += 1,
                    None => counts.push((tag, 1)),
                }
                detail.push_str(&format!("• {name}: {tag} ({}) — {why}\n", q.detail()));
            }
            if high_z_count > 0 {
                counts.push(("high Z", high_z_count));
            }
            theme::bar_divider(ui);
            let (txt, col) = if counts.is_empty() {
                (format!("{}  Electrodes {}", icon::WAVE_SINE, icon::CHECK), theme::text_muted())
            } else {
                let parts: Vec<String> = counts.iter().map(|(t, c)| format!("{c} {t}")).collect();
                (format!("{}  Electrodes: {}", icon::WAVE_SINE, parts.join(" · ")),
                 if any_bad { theme::error() } else { theme::warn() })
            };
            let mut hover = if !has_passive {
                "Electrodes — hardware impedance reported via meta/1.".to_string()
            } else if detail.is_empty() {
                "Electrodes — passive signal quality (last 2 s, raw before display filters): \
                 no scalp-EEG channel looks flat, saturated or heavy in 50/60 Hz hum.".to_string()
            } else {
                format!("Electrodes — passive signal quality, per channel (last 2 s, raw — before \
                         display filters).\nThis is about electrode contact and the amplifier, \
                         not the LSL connection.\n\n{}", detail.trim_end())
            };
            if !imp_lines.is_empty() {
                hover.push_str(&format!("\n\nHardware impedance (meta/1):\n{}", imp_lines.trim_end()));
            }
            ui.label(egui::RichText::new(txt).small().color(col)).on_hover_text(hover);
        }

        // ── Live metadata (`meta/1`) ─────────────────────────────────────────────
        if !doc.live_metadata.is_empty() {
            theme::bar_divider(ui);
            let count = doc.live_metadata.len();
            let mut preview = String::from("In-band live metadata (meta/1)\n");
            for (i, (k, entry)) in doc.live_metadata.iter().enumerate() {
                if i >= 8 {
                    preview.push_str(&format!("… and {} more (click to view all)", count - 8));
                    break;
                }
                preview.push_str(&format!("\n{k}: {}", entry.value));
            }
            ui.menu_button(
                egui::RichText::new(format!("{}  Meta ({count})", icon::INFO))
                    .small().color(theme::accent()),
                |ui| {
                    ui.label(egui::RichText::new("Live metadata (meta/1)")
                        .small().strong().color(theme::text_primary()));
                    ui.separator();
                    egui::ScrollArea::vertical()
                        .id_salt(("live_meta_scroll", doc.id))
                        .auto_shrink([false, true])
                        .max_height(260.0)
                        .show(ui, |ui| {
                            egui::Grid::new(("live_meta_grid", doc.id))
                                .num_columns(2)
                                .spacing([12.0, 3.0])
                                .show(ui, |ui| {
                                    for (k, entry) in &doc.live_metadata {
                                        ui.label(egui::RichText::new(k).small().color(theme::text_muted()));
                                        ui.label(egui::RichText::new(&entry.value).small().strong().color(theme::text_primary()));
                                        ui.end_row();
                                    }
                                });
                        });
                },
            ).response.on_hover_text(preview);
        }
        theme::bar_divider(ui);
        if ui.selectable_label(view.follow, format!("{}  Follow", icon::FAST_FORWARD))
            .on_hover_text("Keep the view pinned to the live edge (dragging back in time pauses it; zoom doesn't)")
            .clicked()
        {
            view.follow = !view.follow;
            hit = true;
        }
        // Window width: pick a live window directly (the same rungs scroll-zoom steps along).
        let w_label = if view.view_width >= 1.0 { format!("{:.0} s", view.view_width) }
                      else { format!("{:.2} s", view.view_width) };
        ui.menu_button(format!("{}  {w_label}", icon::ARROWS_HORIZONTAL), |ui| {
            for &w in &super::view::LIVE_WINDOWS_S {
                if ui.selectable_label((view.view_width - w).abs() < 1e-6, format!("{w:.0} s")).clicked() {
                    view.view_width = w;
                    view.zoom_accum = 1.0;
                    hit = true;
                    ui.close_menu();
                }
            }
        }).response.on_hover_text("Seconds of signal on screen  ·  scroll to step");
        // Visible channels per page (live & replay) when stream has > 8 channels.
        let n_total_ch = doc.source.as_ref()
            .map_or(0, |s| doc.edits.channel_projection(s.channel_names()).len());
        if n_total_ch > N_VISIBLE {
            hit |= channel_density_menu(ui, view, n_total_ch, true);
        }
        // One-click EEG filter (0.5–40 Hz + mains notch) — the same preset as the Filters
        // panel, as a toggle.  A raw stream is usually dominated by mains hum and drift;
        // this is what other EEG viewers show by default.  Undoable; display/export only
        // (the XDF recording keeps the raw samples).
        let preset_on = crate::dsp::eeg_preset_mains(&doc.edits.filters, sfreq as f64).is_some();
        let custom = !preset_on && doc.edits.filters.iter().any(|f| f.enabled);
        let f_label = format!("{}  {}", icon::FUNNEL, if custom { "Filter: custom" } else { "Filter" });
        let (lo, hi) = crate::dsp::EEG_PRESET_BAND;
        if ui.selectable_label(preset_on, f_label)
            .on_hover_text(format!("EEG filter: {lo}–{hi} Hz band-pass + {mains_hz:.0} Hz mains notch \
                                    (mains frequency: Filters panel).  Click again to show the raw signal."))
            .clicked()
        {
            let specs = if preset_on { Vec::new() } else { crate::dsp::eeg_preset(mains_hz, sfreq as f64) };
            doc.commit(|e| e.set_filters(specs));
            hit = true;
        }
        // One click back to the default live view — follow, default window, auto scale.
        // Shown only when the view has drifted from default so the bar stays uncluttered.
        let off_default = !view.follow
            || (view.view_width - super::view::LIVE_WINDOW_S).abs() > 1e-6
            || (view.amplitude - 1.0).abs() > 1e-6;
        if off_default {
            let reset = egui::RichText::new(format!("{}  Reset view", icon::ARROW_COUNTER_CLOCKWISE))
                .color(theme::accent());
            if ui.add(egui::Button::new(reset).frame(false))
                .on_hover_text("Back to the default live view: follow the live edge, 6 s window, auto scale  ·  Home")
                .clicked()
            {
                view.go_live(doc);
                hit = true;
            }
        }
        // Phosphor "trail" intensity — how strongly older ink fades toward the live write
        // head (oscilloscope look).  GPU-only polish; takes effect while following.
        ui.menu_button(format!("{}  Trail", icon::WAVE_SINE), |ui| {
            for p in [crate::ui::trace::Phosphor::Off,
                      crate::ui::trace::Phosphor::Subtle,
                      crate::ui::trace::Phosphor::Dramatic] {
                if ui.selectable_label(view.phosphor == p, p.label()).clicked() {
                    view.phosphor = p;
                    hit = true;
                    ui.close_menu();
                }
            }
        }).response.on_hover_text(
            "Phosphor trail — fade older ink toward the live edge, brightest at the write \
             head (oscilloscope look).  GPU only.");
        if view.link_group.is_some_and(|sid| session_multi.contains(&sid)) {
            hit |= link_toggle(ui, view);
        }
        // Vertical scaling: one-click `Fit` snaps cleanly to the current window and holds
        // rock-steady; opt-in `Auto` continuously adapts using spike-resistant log-space EMA.
        if ui.button(format!("{}  Fit", icon::ARROWS_VERTICAL))
            .on_hover_text("Fit the vertical scale to the current window once, then hold it steady")
            .clicked()
        {
            doc.live_scale_auto = false;
            doc.live_scale_fit  = true;
            doc.live_scale_ema  = None;
            doc.row_height      = None;
            doc.group_ema.clear();
            doc.group_scales.clear();
            view.amplitude      = 1.0;
            view.decoded_window = (f64::INFINITY, f64::INFINITY);
            hit = true;
        }
        if ui.selectable_label(doc.live_scale_auto, "Auto")
            .on_hover_text("Continuous auto-scale (on by default): slowly adapts in log space \
                            and ignores brief spikes.  Off: fixed scale — use Fit or −/+ gain.")
            .clicked()
        {
            doc.live_scale_auto = !doc.live_scale_auto;
            if doc.live_scale_auto {
                doc.live_scale_fit = false;
                doc.live_scale_ema = None;
            }
            hit = true;
        }
        // Live ASR — online artifact-subspace cleaning.  Enabling arms it; the trace stays
        // raw until the user calibrates on a calm stretch ("Calibrate now"), then follows
        // the cleaned edge ~1 window behind.  Disabling or changing the cutoff clears it.
        let asr_on = doc.edits.asr.is_some_and(|s| s.enabled);
        if ui.selectable_label(asr_on, format!("{}  ASR", icon::BROOM))
            .on_hover_text("Online artifact-subspace cleaning of the live stream")
            .clicked()
        {
            let mut next = doc.edits.asr.unwrap_or_default();
            next.enabled = !asr_on;
            doc.commit(|e| e.set_asr(next));
            hit = true;
        }
        if asr_on {
            // Cleaning strength: lower cutoff (σ) rejects more, cleans harder.  Changing it
            // re-fits the live model on the same reference window — no re-bracketing.
            let mut cutoff = doc.edits.asr.map_or(20.0, |s| s.cutoff);
            let cr = ui.add(egui::DragValue::new(&mut cutoff).speed(0.1).range(3.0..=50.0).suffix(" σ"))
                .on_hover_text("Burst-rejection cutoff — lower cleans harder (rejects more)");
            if cr.drag_stopped() || (cr.changed() && !cr.dragged()) {
                let mut s = doc.edits.asr.unwrap_or_default();
                s.cutoff = cutoff;
                s.enabled = true;
                doc.commit(|e| e.set_asr(s));
                hit = true;
            }
            // Hot-swap Euclidean ASR ↔ Riemannian rASR live on the same reference window.
            let is_rasr = doc.edits.asr.is_some_and(|s| s.metric == crate::asr::AsrMetric::Riemannian);
            if ui.selectable_label(is_rasr, "rASR")
                .on_hover_text("Toggle Riemannian ASR (Blum et al. 2019) vs standard Euclidean ASR")
                .clicked()
            {
                let mut s = doc.edits.asr.unwrap_or_default();
                s.enabled = true;
                s.metric = if is_rasr {
                    crate::asr::AsrMetric::Euclidean
                } else {
                    crate::asr::AsrMetric::Riemannian
                };
                doc.commit(|e| e.set_asr(s));
                hit = true;
            }
            // One button brackets the clean reference: Calibrate (start) → Stop calibration
            // (fit + clean) → Recalibrate (start a fresh bracket).  The window is shaded on
            // the plot the whole time (see `Document::asr_calib_band`).
            let calibrating = doc.asr_calib_start.is_some();
            let (glyph, label, tip) = if calibrating {
                (icon::STOP, "Stop calibration", "Stop and fit the ASR model on the marked window")
            } else if doc.asr_live.is_some() {
                (icon::TARGET, "Recalibrate", "Discard the current model and mark a fresh clean window")
            } else {
                (icon::TARGET, "Calibrate", "Mark a clean stretch to learn the ASR model from")
            };
            if ui.button(format!("{glyph}  {label}")).on_hover_text(tip).clicked() {
                *calibrate_asr = Some(doc.id);
                hit = true;
            }
            let fs = doc.source.as_ref().map_or(1.0, |s| s.sfreq() as f64).max(1.0);
            let (txt, col) = if calibrating {
                let head  = doc.source.as_ref().map_or(0, |s| s.n_samples());
                let start = doc.asr_calib_start.unwrap_or(head);
                let secs  = head.saturating_sub(start) as f64 / fs;
                let msg = if secs < 15.0 {
                    format!("calibrating… {secs:.0}s (rec ≥15s)")
                } else {
                    format!("calibrating… {secs:.0}s")
                };
                (msg, theme::warn())
            } else if let Some(la) = &doc.asr_live {
                if la.fitting {
                    // The model fit runs off-thread; the cleaned trace is briefly absent.
                    ("fitting model…".to_string(), theme::warn())
                } else {
                    (format!("cleaning · ~{:.1}s behind", la.delay as f64 / fs), theme::text_muted())
                }
            } else {
                ("not calibrated".to_string(), theme::text_faint())
            };
            ui.label(egui::RichText::new(txt).small().num().color(col));
        }
        // Audio monitor — only for a stream that actually carries audio.  A dBFS level
        // meter with clip indication is always shown; the play/volume controls need the
        // `audio` feature (they drive the real cpal output).
        let audio_ch: Vec<usize> = doc.ch_meta.iter().enumerate()
            .filter(|(_, m)| m.kind == crate::signal::ChannelKind::Audio)
            .map(|(i, _)| i).collect();
        if !audio_ch.is_empty() {
            theme::bar_divider(ui);
            // Current peak over the recent window (the enveloped cache already carries
            // per-bin min/max, so the max |sample| across audio channels is the peak).
            let peak = view.cache.as_deref().map_or(0.0, |c| audio_ch.iter()
                .filter_map(|&ci| c.trace(ci))
                .flat_map(|t| t.iter().rev().take(200))          // ~recent points
                .fold(0.0_f64, |m, &v| m.max((v as f64).abs())));
            audio_level_meter(ui, peak);

            if crate::io::audio::AVAILABLE {
                let (icon_txt, tip) = if doc.audio_playing {
                    (icon::PAUSE, "Mute the live audio")
                } else {
                    (icon::PLAY, "Play the live audio through the speakers")
                };
                if ui.selectable_label(doc.audio_playing, icon_txt.to_string())
                    .on_hover_text(tip).clicked()
                {
                    doc.audio_playing = !doc.audio_playing;
                    hit = true;
                }
                if doc.audio_playing
                    && ui.add(egui::Slider::new(&mut doc.audio_volume, 0.0..=1.0)
                        .show_value(false).max_decimals(2))
                        .on_hover_text("Volume").changed()
                {
                    hit = true;
                }
            }
        }

        // ── Record / Stop recording (XDF) ────────────────────────────────────────
        if let Some(sid) = view.link_group {
            theme::bar_divider(ui);
            if let Some(&rec_s) = session_rec_s.get(&sid) {
                let mins = (rec_s as u64) / 60;
                let secs = (rec_s as u64) % 60;
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    status_dot(ui, theme::error());
                    ui.label(egui::RichText::new(format!("REC {mins:02}:{secs:02}"))
                        .small().strong().num().color(theme::error()));
                });
                if ui.button(egui::RichText::new(format!("{}  Stop rec", icon::STOP)).color(theme::error()))
                    .on_hover_text("Stop recording, save the XDF file, and open it (stays connected to live stream)")
                    .clicked()
                {
                    *record_toggle = Some(sid);
                    hit = true;
                }
            } else if theme::chip_toggle(ui, "Record", false, Some(theme::error()))
                .on_hover_text("Start recording this live session to XDF (Save As opens when you stop)")
                .clicked()
            {
                *record_toggle = Some(sid);
                hit = true;
            }
        }

        // One-click BCI Studio launcher on any live or replay stream.
        if doc.ch_meta.iter().any(|m| m.kind == crate::signal::ChannelKind::Eeg) {
            theme::bar_divider(ui);
            if ui.button(egui::RichText::new(format!("{}  BCI", icon::BRAIN)).color(theme::accent()))
                .on_hover_text("Open Live BCI Studio (ecHT Phase Tracker & Online Riemannian Decoder)")
                .clicked()
            {
                *open_bci = Some(doc.id);
                hit = true;
            }
        }

        theme::bar_divider(ui);
        let (stop_icon, stop_lbl, stop_tip) = if is_replay {
            (icon::STOP, "Stop replay", "Stop live replay and close this replay tab")
        } else {
            (icon::PLUGS, "Disconnect", "Disconnect from this live stream (saves any active recording first)")
        };
        if ui.button(egui::RichText::new(format!("{stop_icon}  {stop_lbl}")).color(theme::text_muted()))
            .on_hover_text(stop_tip)
            .clicked()
        {
            *stop_live = Some(doc.id);
            hit = true;
        }
        // "Disconnect session" — end every stream of a multi-stream session at once.
        if let Some(sid) = view.link_group.filter(|s| session_multi.contains(s)) {
            if ui.button(egui::RichText::new(format!("{}  Disconnect all", icon::STOP_CIRCLE)).color(theme::text_muted()))
                .on_hover_text("Disconnect every stream in this live session (saves any active recording first)")
                .clicked()
            {
                *stop_session = Some(sid);
                hit = true;
            }
        }
    });
    hit
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::DocId;

    /// Every pane either reports a failed load or has a stated reason not to.
    ///
    /// The list is the point. A new pane added without a thought about this inherits `true` from
    /// the `matches!`, which is the safe default — but the two exemptions are judgement calls,
    /// and this is what notices if one is extended to a pane that should have reported.
    #[test]
    fn only_the_plot_and_recipe_panes_withhold_a_load_error() {
        let d: DocId = 0;
        #[allow(unused_mut)]
        let mut cases: Vec<(&str, Pane, bool)> = vec![
            // Renders the error itself, inside its own chrome.
            ("Plot", Pane::Plot(PlotView::new(d)), false),
            // Document-independent: it edits the shared recipe and works beside a failed file.
            ("Recipe", Pane::Recipe(RecipeView::new(Some(d))), false),
            ("Topo", Pane::Topo(TopoView::new(d)), true),
            ("Spectrum", Pane::Spectrum(SpectrumView::new(d)), true),
            ("Spectrogram", Pane::Spectrogram(SpectrogramView::new(d)), true),
            ("Erp", Pane::Erp(ErpView::new(d)), true),
            ("Ica", Pane::Ica(IcaView::new(d)), true),
            ("Bci", Pane::Bci(BciView::new(d)), true),
        ];
        #[cfg(feature = "onnx")]
        cases.push((
            "Script",
            Pane::Script(Box::new(crate::app::script_view::ScriptView::new(Some(d)))),
            false,
        ));
        #[cfg(not(feature = "onnx"))]
        cases.push((
            "ScriptPreview",
            Pane::ScriptPreview(Box::new(crate::app::script_preview::ScriptPreviewView::new(Some(d)))),
            false,
        ));
        #[cfg(feature = "onnx")]
        cases.push(("Infer", Pane::Infer(InferView::new(d)), true));
        #[cfg(feature = "onnx")]
        cases.push((
            "ModelLibrary",
            Pane::ModelLibrary(Box::new(crate::app::model_library::ModelLibraryView::new(Some(d)))),
            false,
        ));
        #[cfg(feature = "onnx")]
        cases.push((
            "BatchInfer",
            Pane::BatchInfer(Box::new(crate::app::batch_infer_ui::BatchInferView::new(None, None))),
            false,
        ));
        for (name, pane, want) in &cases {
            assert_eq!(pane.shows_load_error(), *want,
                       "the {name} pane should {} a failed load",
                       if *want { "report" } else { "withhold" });
        }
    }
}
