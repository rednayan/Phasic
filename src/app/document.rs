use std::sync::Arc;
use crate::data::PlotCache;
use super::edits::Edits;
use super::LoadMsg;

/// One open file: its signal source, shared whole-file overview, metadata, and
/// non-destructive edit overlay.  Viewport state and the per-view detail decode
/// live in `PlotView` (`view.rs`), so several views can target one document.
///
/// The `source` is treated as read-only; editing layers on top of a `Document`
/// (annotations now; channel map / crop / filters later) rather than mutating it.
///
/// Loading, overview building, and annotation parsing live in `loader.rs`
/// (`impl Document`); this file owns the data definition and construction only.
pub(crate) struct Document {
    /// Stable identity — panes reference their document by this id.
    pub(crate) id:            super::DocId,
    /// Whole-file min/max envelope, built in the background after load; used at
    /// full zoom-out and as the on-screen fallback while a window decodes.
    pub(crate) overview:       Option<Arc<PlotCache>>,
    /// In-flight background overview build.
    pub(crate) overview_rx:    Option<std::sync::mpsc::Receiver<PlotCache>>,
    /// Canonical vertical scale (µV per row), fixed by the first decoded window
    /// so baselines don't shift across views/windows of this file.
    pub(crate) row_height:     Option<f64>,
    /// Kept for on-demand window decoding when zoomed in (BDF mmap or CSV RAM).
    pub(crate) source:         Option<Arc<dyn crate::io::SignalSource>>,
    pub(crate) loading:        Option<std::sync::mpsc::Receiver<Result<LoadMsg, String>>>,
    pub(crate) file_name:      Option<String>,
    /// Static file metadata for the info panel; built when the source loads.
    pub(crate) info:           Option<crate::ui::FileInfo>,
    pub(crate) error:          Option<String>,
    /// Non-destructive edit overlay (annotations now; channels/crop/filters later).
    /// Kept onset-sorted; the plot and window read it directly.
    pub(crate) edits:          Edits,
    pub(crate) annotations_rx: Option<std::sync::mpsc::Receiver<Vec<crate::io::Annotation>>>,
    /// Whether the annotation parse has run (so it only runs once).
    pub(crate) annotations_done: bool,
    // ── Edit history ──────────────────────────────────────────────────────────
    /// Snapshots of `edits` before each committed action (most recent last).
    pub(crate) undo:           Vec<Edits>,
    pub(crate) redo:           Vec<Edits>,
    /// True once the document has unsaved edits.
    pub(crate) dirty:          bool,
    /// Currently selected annotation (by stable id), for plot/window editing.
    pub(crate) selected:       Option<u64>,
    /// Currently selected crop region (by stable id).
    pub(crate) crop_selected:  Option<u64>,
    /// Compiled filter cascade derived from `edits.filters`; `None` = no active
    /// filters (decode takes the untouched fast path).  Rebuilt by
    /// `sync_processing` whenever the spec list changes.
    pub(crate) chain:          Option<Arc<crate::dsp::FilterChain>>,
    /// The spec list `chain` was compiled from, for cheap change-detection
    /// (covers commit, undo, and redo uniformly).
    pub(crate) chain_for:      Vec<crate::dsp::FilterSpec>,
    /// Compiled montage (derived channels) from `edits.montage`; `None` = raw
    /// channels.  Rebuilt by `sync_processing` when the spec changes.
    pub(crate) montage:        Option<Arc<Vec<crate::montage::MontageChannel>>>,
    /// The montage spec `montage` was compiled from, for change-detection.
    pub(crate) montage_for:    Option<crate::montage::MontageSpec>,
    /// O(N) common-reference fast-apply plan for Average/Reference montages
    /// (`None` for Bipolar or no montage); decode prefers this over the dense
    /// per-channel terms.  Rebuilt alongside `montage`.
    pub(crate) montage_fast:   Option<crate::montage::CommonRef>,
}

impl Document {
    /// A freshly-opened document awaiting its background load.
    pub(crate) fn loading(
        id:        super::DocId,
        file_name: Option<String>,
        rx:        std::sync::mpsc::Receiver<Result<LoadMsg, String>>,
    ) -> Self {
        Self {
            id,
            overview:       None,
            overview_rx:    None,
            row_height:     None,
            source:         None,
            loading:        Some(rx),
            file_name,
            info:           None,
            error:          None,
            edits:            Edits::default(),
            annotations_rx:   None,
            annotations_done: false,
            undo:             Vec::new(),
            redo:             Vec::new(),
            dirty:            false,
            selected:         None,
            crop_selected:    None,
            chain:            None,
            chain_for:        Vec::new(),
            montage:          None,
            montage_for:      None,
            montage_fast:     None,
        }
    }

    /// Rebuild the compiled filter chain and/or montage when their specs have
    /// changed since last compiled.  Returns `true` when anything was rebuilt so
    /// the caller can invalidate decoded caches (both change the samples).  Cheap
    /// no-op otherwise.  Covers commit, undo, and redo uniformly.  `names` are the
    /// source channel names the montage's indices refer to.
    pub(crate) fn sync_processing(&mut self, sfreq: f32, names: &[String]) -> bool {
        let mut changed = false;
        if self.chain_for != self.edits.filters {
            self.chain_for = self.edits.filters.clone();
            let compiled = crate::dsp::FilterChain::design(&self.edits.filters, sfreq);
            self.chain = if compiled.is_empty() { None } else { Some(Arc::new(compiled)) };
            changed = true;
        }
        if self.montage_for != self.edits.montage {
            self.montage_for = self.edits.montage.clone();
            self.montage = self.edits.montage.as_ref()
                .map(|spec| Arc::new(spec.compile(names)));
            self.montage_fast = self.edits.montage.as_ref()
                .and_then(|spec| spec.common_ref(names.len()));
            changed = true;
        }
        changed
    }

    /// Cap on retained undo snapshots.
    const HISTORY_MAX: usize = 50;

    /// Push the current edit state onto the undo stack (no mutation).  Use at the
    /// *start* of a continuous gesture (e.g. a marker drag) so the whole gesture
    /// is one undo step.
    pub(crate) fn snapshot(&mut self) {
        self.undo.push(self.edits.clone());
        if self.undo.len() > Self::HISTORY_MAX {
            self.undo.remove(0);
        }
        self.redo.clear();
        self.dirty = true;
    }

    /// Mutate the edits without snapshotting — for the in-progress frames of a
    /// gesture whose start already called `snapshot`.
    pub(crate) fn apply_live(&mut self, f: impl FnOnce(&mut Edits)) {
        f(&mut self.edits);
        self.dirty = true;
    }

    /// One discrete, self-contained undoable edit (snapshot + apply).
    pub(crate) fn commit(&mut self, f: impl FnOnce(&mut Edits)) {
        self.snapshot();
        self.apply_live(f);
    }

    pub(crate) fn can_undo(&self) -> bool { !self.undo.is_empty() }
    pub(crate) fn can_redo(&self) -> bool { !self.redo.is_empty() }

    pub(crate) fn undo(&mut self) {
        if let Some(prev) = self.undo.pop() {
            self.redo.push(std::mem::replace(&mut self.edits, prev));
            self.dirty = true;
            self.prune_selection();
        }
    }

    pub(crate) fn redo(&mut self) {
        if let Some(next) = self.redo.pop() {
            self.undo.push(std::mem::replace(&mut self.edits, next));
            self.dirty = true;
            self.prune_selection();
        }
    }

    /// Drop selections that no longer point at an existing annotation / region
    /// (e.g. after undo/redo).
    fn prune_selection(&mut self) {
        if let Some(id) = self.selected {
            if !self.edits.annotations.iter().any(|a| a.id == id) {
                self.selected = None;
            }
        }
        if let Some(id) = self.crop_selected {
            if !self.edits.crops.iter().any(|c| c.id == id) {
                self.crop_selected = None;
            }
        }
    }
}
