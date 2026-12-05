//! A Recipe pane: edit a reusable, document-independent pipeline (the app's single
//! working [`crate::recipe::Recipe`]) and extract / apply / save / load it.
//!
//! Unlike the analysis panes it owns no decomposition — it only holds the UI
//! scratch buffers the editor drags against (mirroring `App`'s filter-editor
//! buffers).  The recipe *data* lives on `App` so every recipe pane views the same
//! template; a pane is bound to a `DocId` purely as the extract/apply target.

use eframe::egui;
use crate::recipe::Recipe;
use crate::dsp::FilterKind;

/// A viewport-less pane editing the working recipe, targeting document `doc`.
pub(crate) struct RecipeView {
    /// The document Extract/Apply act on.
    pub(crate) doc:      super::DocId,
    /// Selected filter (its parameter editor is shown), or `None`.
    pub(crate) selected: Option<usize>,
    /// Which filter index the parameter buffers are currently seeded for.
    buf_for:  Option<usize>,
    /// Whether the always-visible buffers (name / ASR / resample) are seeded.
    seeded:   bool,
    // ── Scratch buffers (edited by the view, committed on drag-stop) ───────────
    pub(crate) name:          String,
    pub(crate) cutoff:        f64,
    pub(crate) low:           f64,
    pub(crate) high:          f64,
    pub(crate) freq:          f64,
    pub(crate) q:             f64,
    pub(crate) order:         u32,
    pub(crate) asr_cutoff:    f64,
    pub(crate) asr_calib_len: f64,
    pub(crate) resample_rate: f64,
    // ── Node-canvas state (ephemeral UI; not part of the recipe) ───────────────
    /// Pan offset (screen px) applied to the node canvas.
    pub(crate) pan:      egui::Vec2,
    /// Zoom factor of the node canvas.
    pub(crate) zoom:     f32,
    /// Per-node top-left in canvas space (see `ui::recipe::layout_grid`).
    pub(crate) node_pos: Vec<egui::Pos2>,
    /// Auto-arrange: while true the nodes re-flow into a responsive grid every
    /// frame (adapting to pane width); dragging a node turns it off.
    pub(crate) auto:     bool,
    /// Per-row max heights measured last frame — spaces each auto-grid row tightly.
    pub(crate) row_heights: Vec<f32>,
    /// Whether `node_pos` has been seeded (length-initialised).
    laid_out: bool,
}

impl RecipeView {
    pub(crate) fn new(doc: super::DocId) -> Self {
        Self {
            doc, selected: None, buf_for: None, seeded: false,
            name: String::new(),
            cutoff: 1.0, low: 1.0, high: 40.0, freq: 50.0, q: 30.0, order: 2,
            asr_cutoff: 20.0, asr_calib_len: 30.0, resample_rate: 128.0,
            pan: egui::Vec2::ZERO, zoom: 1.0, node_pos: Vec::new(),
            auto: true, row_heights: Vec::new(), laid_out: false,
        }
    }

    /// Length-initialise `node_pos` the first time so the canvas can index it (the
    /// responsive re-flow in `ui::recipe::body` fills the actual positions).
    pub(crate) fn seed_layout(&mut self) {
        if self.laid_out { return; }
        self.node_pos = crate::ui::recipe::layout_grid(880.0, 110.0).to_vec();
        self.laid_out = true;
    }

    /// Reseed the always-visible buffers (name / ASR / resample) from the recipe
    /// the first time, or after [`invalidate`](Self::invalidate) (extract / load).
    pub(crate) fn seed_always(&mut self, recipe: &Recipe) {
        if self.seeded { return; }
        self.name          = recipe.name.clone();
        self.asr_cutoff    = recipe.asr.cutoff;
        self.asr_calib_len = recipe.asr.calib_len_s;
        self.resample_rate = recipe.preprocess.resample_hz.unwrap_or(128.0) as f64;
        self.seeded = true;
    }

    /// Reseed the filter parameter buffers whenever the selected filter changes.
    pub(crate) fn seed_filter(&mut self, recipe: &Recipe) {
        if self.selected == self.buf_for { return; }
        self.buf_for = self.selected;
        if let Some(kind) = self.selected.and_then(|i| recipe.filters.get(i)).map(|f| f.kind) {
            match kind {
                FilterKind::HighPass { cutoff_hz, order } | FilterKind::LowPass { cutoff_hz, order } => {
                    self.cutoff = cutoff_hz; self.order = order;
                }
                FilterKind::BandPass { low_hz, high_hz, order } => {
                    self.low = low_hz; self.high = high_hz; self.order = order;
                }
                FilterKind::Notch { freq_hz, q } => { self.freq = freq_hz; self.q = q; }
            }
        }
    }

    /// Force a reseed of every buffer (after the recipe is replaced wholesale by an
    /// extract or a load).
    pub(crate) fn invalidate(&mut self) {
        self.seeded = false;
        self.buf_for = None;
    }
}
