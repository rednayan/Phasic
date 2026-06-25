use std::sync::Arc;
use crate::data::PlotCache;
use super::edits::Edits;
use super::LoadMsg;

/// One open file: its signal source, decode pipeline, caches, metadata, and its
/// own view state (zoom / pan / amplitude / channel scroll).  Everything here is
/// per-file, so multiple `Document`s can coexist and the UI just points at one.
///
/// The `source` is treated as read-only; future editing will layer on top of a
/// `Document` (channel map, crop range, annotations) rather than mutate it.
///
/// Loading, decoding, and annotation parsing live in `loader.rs` (`impl
/// Document`); this file owns the data definition and construction only.
pub(crate) struct Document {
    /// Current rendering cache — the overview or an adaptively-decoded window.
    pub(crate) cache:          Option<Arc<PlotCache>>,
    /// Whole-file min/max envelope, built in the background after load; used at
    /// full zoom-out and as the on-screen fallback while a window decodes.
    pub(crate) overview:       Option<Arc<PlotCache>>,
    /// In-flight background overview build.
    pub(crate) overview_rx:    Option<std::sync::mpsc::Receiver<PlotCache>>,
    /// Canonical vertical scale (µV per row), fixed by the first decoded window
    /// so baselines don't shift as windows/overview swap in.
    pub(crate) row_height:     Option<f64>,
    /// Kept for on-demand window decoding when zoomed in (BDF mmap or CSV RAM).
    pub(crate) source:         Option<Arc<dyn crate::io::SignalSource>>,
    /// Time window currently rendered in `cache` (its decoded extent).
    pub(crate) decoded_window: (f64, f64),
    /// In-flight async window decode: (PlotCache, window_start, window_end).
    pub(crate) decode_rx:      Option<std::sync::mpsc::Receiver<(PlotCache, f64, f64)>>,
    /// Window the in-flight decode covers (avoids redundant spawns).
    pub(crate) pending_window: Option<(f64, f64)>,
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
    // ── Per-file view state ───────────────────────────────────────────────────
    pub(crate) ch_scroll:      usize,
    pub(crate) ch_scroll_f:    f64,
    pub(crate) view_x0:        f64,
    pub(crate) view_width:     f64,
    pub(crate) amplitude:      f64,
}

impl Document {
    /// A freshly-opened document awaiting its background load.
    pub(crate) fn loading(
        file_name: Option<String>,
        rx:        std::sync::mpsc::Receiver<Result<LoadMsg, String>>,
    ) -> Self {
        Self {
            cache:          None,
            overview:       None,
            overview_rx:    None,
            row_height:     None,
            source:         None,
            decoded_window: (f64::INFINITY, f64::INFINITY),
            decode_rx:      None,
            pending_window: None,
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
            ch_scroll:      0,
            ch_scroll_f:    0.0,
            view_x0:        0.0,
            view_width:     1.0,
            amplitude:      1.0,
        }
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

    /// Drop the selection if it no longer points at an existing annotation.
    fn prune_selection(&mut self) {
        if let Some(id) = self.selected {
            if !self.edits.annotations.iter().any(|a| a.id == id) {
                self.selected = None;
            }
        }
    }
}
