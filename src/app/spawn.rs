//! Creating, focusing, and removing panes.
//!
//! The tiling itself belongs to `egui_tiles`, and rendering a pane belongs to
//! [`crate::app::panes`]; what lives here is the layer between them — *which* pane exists
//! for which document, and where a new one goes in the tree.
//!
//! Two placement rules, and the distinction matters. A plot pane is inserted as a **tab**
//! of the root container ([`App::insert_pane`]), because the same recording opened twice is
//! two views of one thing. An analysis pane (topomap, spectrum, ERP, ICA, recipe, inference)
//! goes through [`App::open_or_focus_pane`], which **focuses an existing pane** for that
//! document rather than opening a second one — running the same analysis twice on one file
//! is almost always a misclick, not a request for two copies.
//!
//! Session panes are placed differently again (split beside, not stacked); that rule lives
//! with the sessions themselves in [`crate::app::live`].
//!
//! The `App` methods live in an `impl` block here rather than in `app.rs`; `App`'s fields
//! are private to the parent module, which a child module can still see.

use super::{App, BciView, DocId, ErpView, IcaView, Pane, PlotView, RecipeView};
#[cfg(feature = "onnx")]
use super::InferView;
use super::{SpectrogramView, SpectrumScope, SpectrumView, TopoView};
use egui_tiles::Tile;

impl App {
    /// Insert a new plot pane for `doc_id` into the tree and focus it.
    pub(crate) fn add_pane(&mut self, doc_id: DocId) {
        self.insert_pane(Pane::Plot(PlotView::new(doc_id)));
    }

    /// Insert a new plot pane for `doc_id` in a side pane beside any open analysis pane
    /// (`Script`, `ModelLibrary`, `Infer`, `Recipe`, …) so both remain visible together.
    #[cfg(feature = "onnx")]
    pub(crate) fn add_pane_beside_script(&mut self, doc_id: DocId) {
        self.add_pane(doc_id);
    }

    /// Focus the existing pane matching `is_match` for this doc, or dock
    /// `make_pane` cleanly in the right-hand Analysis dock:
    /// - First analysis pane splits 50/50 horizontally beside the Plot pane(s)
    ///   inside a `Tabs` container.
    /// - Subsequent `+ View` analysis panes dock as sibling tabs in that
    ///   existing Analysis container (keeping both Plot and Analysis spacious
    ///   instead of crushing into 3–4 skinny vertical columns).
    fn open_or_focus_pane(&mut self, is_match: impl Fn(&Pane) -> bool, make_pane: impl FnOnce() -> Pane) {
        let existing = self.tree.tiles.iter().find_map(|(id, t)| match t {
            Tile::Pane(p) if is_match(p) => Some(*id),
            _ => None,
        });
        if let Some(tid) = existing {
            self.focused = Some(tid);
            self.tree.make_active(|t, _| t == tid);
            return;
        }
        let pane_id = self.tree.tiles.insert_pane(make_pane());

        // Look for any existing non-Plot analysis pane so we dock beside it as a tab.
        let existing_analysis = self.tree.tiles.iter().find_map(|(id, t)| match t {
            Tile::Pane(p) if !matches!(p, Pane::Plot(_)) && *id != pane_id => Some(*id),
            _ => None,
        });

        let mut docked = false;
        if let Some(anchor_id) = existing_analysis {
            if let Some(parent_id) = self.tree.tiles.parent_of(anchor_id) {
                let parent_is_tabs = matches!(
                    self.tree.tiles.get(parent_id),
                    Some(Tile::Container(egui_tiles::Container::Tabs(_)))
                );
                let parent_is_linear = matches!(
                    self.tree.tiles.get(parent_id),
                    Some(Tile::Container(egui_tiles::Container::Linear(_)))
                );
                if parent_is_tabs {
                    if let Some(Tile::Container(egui_tiles::Container::Tabs(tabs))) =
                        self.tree.tiles.get_mut(parent_id)
                    {
                        tabs.children.push(pane_id);
                        tabs.set_active(pane_id);
                        docked = true;
                    }
                } else if parent_is_linear {
                    let tab_id = self.tree.tiles.insert_tab_tile(vec![anchor_id, pane_id]);
                    if let Some(Tile::Container(egui_tiles::Container::Linear(lin))) =
                        self.tree.tiles.get_mut(parent_id)
                    {
                        if let Some(slot) = lin.children.iter_mut().find(|id| **id == anchor_id) {
                            *slot = tab_id;
                            docked = true;
                        }
                    }
                }
            }
        }

        if !docked {
            let right_tabs = self.tree.tiles.insert_tab_tile(vec![pane_id]);
            match self.tree.root {
                Some(root) => {
                    let new_root = self.tree.tiles.insert_horizontal_tile(vec![root, right_tabs]);
                    self.tree.root = Some(new_root);
                }
                None => {
                    self.tree.root = Some(right_tabs);
                }
            }
        }

        self.tree.make_active(|t, _| t == pane_id);
        self.focused = Some(pane_id);
    }

    pub(crate) fn add_topo_pane(&mut self, doc_id: DocId) {
        self.open_or_focus_pane(|p| matches!(p, Pane::Topo(v) if v.doc == doc_id),
                                || Pane::Topo(TopoView::new(doc_id)));
    }

    /// Open a PSD-spectrum pane for `doc_id` as a split to the *right* of the
    /// current content (not a new tab), focusing an existing one instead of
    /// duplicating.  Mirrors `add_topo_pane`.
    pub(crate) fn add_spectrum_pane(&mut self, doc_id: DocId) {
        // A live recording defaults to the rolling recent-window scope; an ordinary
        // file to the stable whole-recording estimate.
        let live = self.documents.iter().any(|d| d.id == doc_id && d.is_live());
        self.open_or_focus_pane(|p| matches!(p, Pane::Spectrum(v) if v.doc == doc_id),
                                || {
                                    let mut v = SpectrumView::new(doc_id);
                                    if live { v.scope = SpectrumScope::LiveRolling; }
                                    Pane::Spectrum(v)
                                });
    }

    /// Open a spectrogram pane for `doc_id` as a right-split, focusing an existing
    /// one instead of duplicating.  Mirrors `add_spectrum_pane`.
    pub(crate) fn add_spectrogram_pane(&mut self, doc_id: DocId) {
        self.open_or_focus_pane(|p| matches!(p, Pane::Spectrogram(v) if v.doc == doc_id),
                                || Pane::Spectrogram(SpectrogramView::new(doc_id)));
    }

    /// Open an ERP pane for `doc_id` as a right-split, focusing an existing one
    /// instead of duplicating.  Mirrors `add_spectrogram_pane`.
    pub(crate) fn add_erp_pane(&mut self, doc_id: DocId) {
        self.open_or_focus_pane(|p| matches!(p, Pane::Erp(v) if v.doc == doc_id),
                                || Pane::Erp(ErpView::new(doc_id)));
    }

    /// Open an ICA review pane for `doc_id` as a right-split, focusing an existing
    /// one instead of duplicating.  Mirrors `add_erp_pane`.
    pub(crate) fn add_ica_pane(&mut self, doc_id: DocId) {
        self.open_or_focus_pane(|p| matches!(p, Pane::Ica(v) if v.doc == doc_id),
                                || Pane::Ica(IcaView::new(doc_id)));
    }

    /// Open a BCI pane (ecHT Phase Tracker + Riemannian Decoder) for `doc_id` as a
    /// right-split, focusing an existing one instead of duplicating.
    pub(crate) fn add_bci_pane(&mut self, doc_id: DocId) {
        self.open_or_focus_pane(|p| matches!(p, Pane::Bci(v) if v.doc == doc_id),
                                || Pane::Bci(BciView::new(doc_id)));
    }

    /// Open a Recipe Workbench pane (optionally bound to `doc_id`), focusing an existing
    /// Recipe pane instead of duplicating.  Works with zero files open (`doc_id == None`).
    pub(crate) fn add_recipe_pane(&mut self, doc_id: Option<DocId>) {
        let existing = self.tree.tiles.iter().find_map(|(&tid, t)| {
            matches!(t, Tile::Pane(Pane::Recipe(_))).then_some(tid)
        });
        if let Some(tid) = existing {
            if let Some(Tile::Pane(Pane::Recipe(v))) = self.tree.tiles.get_mut(tid) {
                if doc_id.is_some() {
                    v.doc = doc_id;
                }
            }
            self.tree.make_active(|id, _| id == tid);
            self.focused = Some(tid);
            return;
        }
        self.open_or_focus_pane(|p| matches!(p, Pane::Recipe(_)),
                                || Pane::Recipe(RecipeView::new(doc_id)));
    }

    /// The inference pane's view for `doc_id`, if one is open — so a toolbar quick action can
    /// hand it a [`PendingInfer`] to act on next frame.
    #[cfg(feature = "onnx")]
    pub(super) fn infer_view_mut(&mut self, doc_id: DocId) -> Option<&mut InferView> {
        let tid = self.tree.tiles.iter().find_map(|(id, t)| match t {
            Tile::Pane(Pane::Infer(v)) if v.doc == doc_id => Some(*id),
            _ => None,
        })?;
        match self.tree.tiles.get_mut(tid) {
            Some(Tile::Pane(Pane::Infer(v))) => Some(v),
            _ => None,
        }
    }

    /// Open (or focus) the model-inference pane for a document.
    #[cfg(feature = "onnx")]
    pub(crate) fn add_infer_pane(&mut self, doc_id: DocId) {
        self.open_or_focus_pane(|p| matches!(p, Pane::Infer(v) if v.doc == doc_id),
                                || Pane::Infer(InferView::new(doc_id)));
    }

    /// Open (or focus) the document-independent Model Library workspace tab.
    /// Works with zero files open (`doc_id == None`).
    #[cfg(feature = "onnx")]
    pub(crate) fn add_model_library_pane(&mut self, doc_id: Option<DocId>, ctx: &eframe::egui::Context) {
        super::model_library::refresh(ctx);
        ctx.request_repaint();
        let existing = self.tree.tiles.iter().find_map(|(&tid, t)| {
            matches!(t, Tile::Pane(Pane::ModelLibrary(_))).then_some(tid)
        });
        if let Some(tid) = existing {
            if let Some(Tile::Pane(Pane::ModelLibrary(v))) = self.tree.tiles.get_mut(tid) {
                if doc_id.is_some() {
                    v.doc = doc_id;
                }
            }
            self.tree.make_active(|id, _| id == tid);
            self.focused = Some(tid);
            return;
        }
        self.open_or_focus_pane(
            |p| matches!(p, Pane::ModelLibrary(_)),
            || Pane::ModelLibrary(Box::new(super::model_library::ModelLibraryView::new(doc_id))),
        );
    }
    /// Open (or focus) the document-independent Batch Cohort Inference workspace tab.
    #[cfg(feature = "onnx")]
    pub(crate) fn add_batch_infer_pane(
        &mut self,
        initial_model: Option<std::path::PathBuf>,
        initial_root:  Option<std::path::PathBuf>,
    ) {
        let explicit_root = initial_root.clone();
        let fallback_root = self.datasets.first().map(|d| d.root.clone());
        let existing = self.tree.tiles.iter().find_map(|(&tid, t)| {
            matches!(t, Tile::Pane(Pane::BatchInfer(_))).then_some(tid)
        });
        if let Some(tid) = existing {
            if let Some(Tile::Pane(Pane::BatchInfer(v))) = self.tree.tiles.get_mut(tid) {
                v.apply_target(initial_model, explicit_root, fallback_root);
            }
            self.tree.make_active(|id, _| id == tid);
            self.focused = Some(tid);
            return;
        }
        let root = initial_root.or(fallback_root);
        self.open_or_focus_pane(
            |p| matches!(p, Pane::BatchInfer(_)),
            || Pane::BatchInfer(Box::new(super::batch_infer_ui::BatchInferView::new(initial_model, root))),
        );
    }
    /// Open (or focus) the interactive AI Models ready-check preview tab (non-`onnx` build).
    #[cfg(not(feature = "onnx"))]
    pub(crate) fn open_models_preview(&mut self, doc_id: Option<DocId>, bids_idx: Option<usize>) {
        let existing = self.tree.tiles.iter().find_map(|(&tid, t)| {
            matches!(t, Tile::Pane(Pane::ModelsPreview(_))).then_some(tid)
        });
        if let Some(tid) = existing {
            if let Some(Tile::Pane(Pane::ModelsPreview(v))) = self.tree.tiles.get_mut(tid) {
                if doc_id.is_some() {
                    v.doc = doc_id;
                }
                if bids_idx.is_some() {
                    v.bids_idx = bids_idx;
                }
            }
            self.tree.make_active(|id, _| id == tid);
            self.focused = Some(tid);
            return;
        }
        self.open_or_focus_pane(
            |p| matches!(p, Pane::ModelsPreview(_)),
            || Pane::ModelsPreview(Box::new(super::models_preview::ModelsPreviewView::new(doc_id, bids_idx))),
        );
    }

    /// Open (or focus) the interactive Python Scripting preview tab (default non-`onnx` builds).
    #[cfg(not(feature = "onnx"))]
    pub(crate) fn open_script_preview(&mut self, doc_id: Option<DocId>) {
        let existing = self.tree.tiles.iter().find_map(|(&tid, t)| {
            matches!(t, Tile::Pane(Pane::ScriptPreview(_))).then_some(tid)
        });
        if let Some(tid) = existing {
            if let Some(Tile::Pane(Pane::ScriptPreview(v))) = self.tree.tiles.get_mut(tid) {
                if doc_id.is_some() {
                    v.doc = doc_id;
                }
            }
            self.tree.make_active(|id, _| id == tid);
            self.focused = Some(tid);
            return;
        }
        self.open_or_focus_pane(
            |p| matches!(p, Pane::ScriptPreview(_)),
            || Pane::ScriptPreview(Box::new(super::script_preview::ScriptPreviewView::new(doc_id))),
        );
    }

    /// Open (or focus) the document-independent Python Script workspace tab.
    #[cfg(feature = "onnx")]
    pub(crate) fn add_script_pane(&mut self, doc_id: Option<DocId>) {
        let existing = self.tree.tiles.iter().find_map(|(&tid, t)| {
            matches!(t, Tile::Pane(Pane::Script(_))).then_some(tid)
        });
        if let Some(tid) = existing {
            if let Some(Tile::Pane(Pane::Script(v))) = self.tree.tiles.get_mut(tid) {
                if doc_id.is_some() {
                    v.doc = doc_id;
                }
            }
            self.tree.make_active(|id, _| id == tid);
            self.focused = Some(tid);
            return;
        }
        self.open_or_focus_pane(
            |p| matches!(p, Pane::Script(_)),
            || Pane::Script(Box::new(super::script_view::ScriptView::new(doc_id))),
        );
    }

    /// Insert `pane` into the tree and focus it.
    /// Plot panes automatically dock on the left side beside any standalone analysis pane
    /// (`Models`, `Model`, `Script`, `Recipe`, …) or as a sibling tab in the existing Plot dock.
    pub(super) fn insert_pane(&mut self, pane: Pane) {
        if matches!(pane, Pane::Plot(_)) {
            let pane_id = dock_plot_beside_analysis(&mut self.tree, pane);
            self.focused = Some(pane_id);
            return;
        }
        let pane_id = self.tree.tiles.insert_pane(pane);
        match self.tree.root {
            Some(root) => {
                if let Some(Tile::Container(c)) = self.tree.tiles.get_mut(root) {
                    c.add_child(pane_id);
                } else {
                    let new_root = self.tree.tiles.insert_tab_tile(vec![root, pane_id]);
                    self.tree.root = Some(new_root);
                }
            }
            None => {
                let root = self.tree.tiles.insert_tab_tile(vec![pane_id]);
                self.tree.root = Some(root);
            }
        }
        self.tree.make_active(|t, _| t == pane_id);
        self.focused = Some(pane_id);
    }

    /// Remove a pane tile, unlinking it from its parent container.
    pub(super) fn remove_pane(&mut self, tid: egui_tiles::TileId) {
        if let Some(parent) = self.tree.tiles.parent_of(tid) {
            if let Some(Tile::Container(c)) = self.tree.tiles.get_mut(parent) {
                c.retain(|child| child != tid);
            }
        }
        self.tree.tiles.remove(tid);
        if self.tree.root == Some(tid) {
            self.tree.root = None;
        }
    }
}

fn is_analysis_tabs(tree: &egui_tiles::Tree<Pane>, tid: egui_tiles::TileId) -> bool {
    matches!(
        tree.tiles.get(tid),
        Some(Tile::Container(egui_tiles::Container::Tabs(tabs)))
            if tabs.children.iter().any(|&c| matches!(
                tree.tiles.get(c),
                Some(Tile::Pane(p)) if !matches!(p, Pane::Plot(_))
            ))
    )
}

fn dock_plot_beside_analysis(tree: &mut egui_tiles::Tree<Pane>, pane: Pane) -> egui_tiles::TileId {
    let pane_id = tree.tiles.insert_pane(pane);

    let existing_plot = tree.tiles.iter().find_map(|(&id, t)| match t {
        Tile::Pane(Pane::Plot(_)) if id != pane_id => {
            if tree.tiles.parent_of(id).is_some_and(|pid| is_analysis_tabs(tree, pid)) {
                None
            } else {
                Some(id)
            }
        }
        _ => None,
    });

    let mut docked = false;
    if let Some(anchor_id) = existing_plot {
        if let Some(parent_id) = tree.tiles.parent_of(anchor_id) {
            let parent_is_tabs = matches!(
                tree.tiles.get(parent_id),
                Some(Tile::Container(egui_tiles::Container::Tabs(_)))
            );
            let parent_is_linear = matches!(
                tree.tiles.get(parent_id),
                Some(Tile::Container(egui_tiles::Container::Linear(_)))
            );
            if parent_is_tabs {
                if let Some(Tile::Container(egui_tiles::Container::Tabs(tabs))) =
                    tree.tiles.get_mut(parent_id)
                {
                    tabs.children.push(pane_id);
                    tabs.set_active(pane_id);
                    docked = true;
                }
            } else if parent_is_linear {
                let tab_id = tree.tiles.insert_tab_tile(vec![anchor_id, pane_id]);
                if let Some(Tile::Container(egui_tiles::Container::Linear(lin))) =
                    tree.tiles.get_mut(parent_id)
                {
                    if let Some(slot) = lin.children.iter_mut().find(|id| **id == anchor_id) {
                        *slot = tab_id;
                        docked = true;
                    }
                }
            }
        }
    }

    if !docked {
        let plot_tabs = tree.tiles.insert_tab_tile(vec![pane_id]);
        match tree.root {
            Some(root) => {
                let new_root = tree.tiles.insert_horizontal_tile(vec![plot_tabs, root]);
                tree.root = Some(new_root);
            }
            None => {
                tree.root = Some(plot_tabs);
            }
        }
    }

    tree.make_active(|t, _| t == pane_id);
    pane_id
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty_tree() -> egui_tiles::Tree<Pane> {
        egui_tiles::Tree::empty("test_spawn_tree")
    }

    #[cfg(feature = "onnx")]
    #[test]
    fn derived_plot_splits_horizontally_beside_standalone_script() {
        let mut tree = empty_tree();
        let script_id = tree.tiles.insert_pane(Pane::Script(Box::new(
            super::super::script_view::ScriptView::new(None),
        )));
        let script_tabs = tree.tiles.insert_tab_tile(vec![script_id]);
        tree.root = Some(script_tabs);

        let plot_id = dock_plot_beside_analysis(&mut tree, Pane::Plot(PlotView::new(1)));
        let root_id = tree.root.expect("root exists");
        match tree.tiles.get(root_id) {
            Some(Tile::Container(egui_tiles::Container::Linear(lin))) => {
                assert_eq!(lin.dir, egui_tiles::LinearDir::Horizontal);
                assert_eq!(lin.children.len(), 2);
                assert_eq!(lin.children[1], script_tabs);
                match tree.tiles.get(lin.children[0]) {
                    Some(Tile::Container(egui_tiles::Container::Tabs(tabs))) => {
                        assert_eq!(tabs.children, vec![plot_id]);
                        assert_eq!(tabs.active, Some(plot_id));
                    }
                    _ => panic!("expected Plot Tabs on left"),
                }
            }
            _ => panic!("expected Horizontal root"),
        }
        // Script remains active in its own right-hand Tabs container.
        match tree.tiles.get(script_tabs) {
            Some(Tile::Container(egui_tiles::Container::Tabs(tabs))) => {
                assert_eq!(tabs.active, Some(script_id));
            }
            _ => panic!("expected Script Tabs on right"),
        }
    }

    #[cfg(feature = "onnx")]
    #[test]
    fn derived_plot_docks_into_existing_plot_tabs_beside_script() {
        let mut tree = empty_tree();
        let plot1 = tree.tiles.insert_pane(Pane::Plot(PlotView::new(1)));
        let plot_tabs = tree.tiles.insert_tab_tile(vec![plot1]);
        let script_id = tree.tiles.insert_pane(Pane::Script(Box::new(
            super::super::script_view::ScriptView::new(Some(1)),
        )));
        let script_tabs = tree.tiles.insert_tab_tile(vec![script_id]);
        let root = tree.tiles.insert_horizontal_tile(vec![plot_tabs, script_tabs]);
        tree.root = Some(root);

        let plot2 = dock_plot_beside_analysis(&mut tree, Pane::Plot(PlotView::new(2)));

        // Still a 2-column Horizontal split (no 3rd skinny column).
        match tree.tiles.get(root) {
            Some(Tile::Container(egui_tiles::Container::Linear(lin))) => {
                assert_eq!(lin.children, vec![plot_tabs, script_tabs]);
            }
            _ => panic!("expected 2-column Horizontal root"),
        }
        // Both plots live in the left Tabs container with the new derived plot active.
        match tree.tiles.get(plot_tabs) {
            Some(Tile::Container(egui_tiles::Container::Tabs(tabs))) => {
                assert_eq!(tabs.children, vec![plot1, plot2]);
                assert_eq!(tabs.active, Some(plot2));
            }
            _ => panic!("expected Plot Tabs"),
        }
        // Script stays active in the right Tabs container.
        match tree.tiles.get(script_tabs) {
            Some(Tile::Container(egui_tiles::Container::Tabs(tabs))) => {
                assert_eq!(tabs.active, Some(script_id));
            }
            _ => panic!("expected Script Tabs"),
        }
    }

    #[cfg(feature = "onnx")]
    #[test]
    fn opening_recording_from_models_splits_plot_on_left_and_keeps_model_on_right() {
        let mut tree = empty_tree();
        let models_id = tree.tiles.insert_pane(Pane::ModelLibrary(Box::new(
            super::super::model_library::ModelLibraryView::new(None),
        )));
        let models_tabs = tree.tiles.insert_tab_tile(vec![models_id]);
        tree.root = Some(models_tabs);

        let plot_id = dock_plot_beside_analysis(&mut tree, Pane::Plot(PlotView::new(1)));
        let root_id = tree.root.expect("root exists");
        match tree.tiles.get(root_id) {
            Some(Tile::Container(egui_tiles::Container::Linear(lin))) => {
                assert_eq!(lin.dir, egui_tiles::LinearDir::Horizontal);
                assert_eq!(lin.children.len(), 2);
                assert_eq!(lin.children[1], models_tabs);
                match tree.tiles.get(lin.children[0]) {
                    Some(Tile::Container(egui_tiles::Container::Tabs(tabs))) => {
                        assert_eq!(tabs.children, vec![plot_id]);
                        assert_eq!(tabs.active, Some(plot_id));
                    }
                    _ => panic!("expected Plot Tabs on left"),
                }
            }
            _ => panic!("expected Horizontal root"),
        }
        match tree.tiles.get(models_tabs) {
            Some(Tile::Container(egui_tiles::Container::Tabs(tabs))) => {
                assert_eq!(tabs.active, Some(models_id));
            }
            _ => panic!("expected Models Tabs on right"),
        }
    }

    #[test]
    fn opening_recording_into_empty_tree_and_second_recording_stacks_plot_tabs() {
        let mut tree = empty_tree();
        let plot1 = dock_plot_beside_analysis(&mut tree, Pane::Plot(PlotView::new(1)));
        let root1 = tree.root.expect("root exists");
        match tree.tiles.get(root1) {
            Some(Tile::Container(egui_tiles::Container::Tabs(tabs))) => {
                assert_eq!(tabs.children, vec![plot1]);
                assert_eq!(tabs.active, Some(plot1));
            }
            _ => panic!("expected single Tabs root for first recording"),
        }
        let plot2 = dock_plot_beside_analysis(&mut tree, Pane::Plot(PlotView::new(2)));
        assert_eq!(tree.root, Some(root1));
        match tree.tiles.get(root1) {
            Some(Tile::Container(egui_tiles::Container::Tabs(tabs))) => {
                assert_eq!(tabs.children, vec![plot1, plot2]);
                assert_eq!(tabs.active, Some(plot2));
            }
            _ => panic!("expected sibling Plot tab in root Tabs"),
        }
    }
}
