use std::sync::Arc;
use eframe::egui;
use egui_tiles::Tile;
use crate::data::PlotCache;
use crate::ui::side_panel;
use crate::ui::{AppCmd, N_VISIBLE};

mod document;
mod edits;
mod loader;
mod panes;
mod view;

pub(crate) use document::Document;
pub(crate) use view::PlotView;

/// Stable per-file identity; panes reference their document by this.
pub(crate) type DocId = u64;

/// Each rendered view targets ~this many plot points per channel (min/max
/// envelope, so ~half this many time bins).
const TARGET_POINTS: usize = 10_000;
/// Windows whose raw data is at most this many bytes decode synchronously
/// (well under a frame).  Larger windows decode on a background thread while
/// the overview stays on screen.
const SYNC_BYTES: usize = 48 << 20; // 48 MiB

/// Storage key for the persisted recent-files list (newline-separated paths).
const RECENT_KEY: &str = "recent_files";
/// Storage key for the persisted sidebar collapsed state ("1" / "0").
const SIDEBAR_KEY: &str = "sidebar_collapsed";

pub(crate) enum LoadMsg {
    /// An opened signal source (BDF or CSV).  The overview is built afterwards
    /// in the background so the first view paints immediately.
    Loaded(Box<dyn crate::io::SignalSource>),
}

pub struct App {
    /// Open files (data layer), keyed by stable `DocId`.
    pub(crate) documents:   Vec<Document>,
    pub(crate) next_doc_id: DocId,
    /// Tiling layout of plot panes; each pane is a `PlotView` onto a document.
    pub(crate) tree:        egui_tiles::Tree<PlotView>,
    /// The pane the toolbar / windows / keyboard act on (last interacted).
    pub(crate) focused:     Option<egui_tiles::TileId>,
    // ── Global UI state ───────────────────────────────────────────────────────
    pub(crate) show_info:   bool,
    pub(crate) show_annotations: bool,
    /// Whether the left inspector panel is hidden (persisted).
    pub(crate) sidebar_collapsed: bool,
    /// Per-section expand/collapse state of the inspector.
    pub(crate) sections:    side_panel::Sections,
    pub(crate) annotation_edit_mode: bool,
    /// Onset of an in-progress drag-to-create span, if any.
    pub(crate) ann_pending_onset: Option<f64>,
    /// Working buffers for the selected annotation's inline editor.
    pub(crate) ann_buf_id:       Option<u64>,
    pub(crate) ann_onset_buf:    f64,
    pub(crate) ann_label_buf:    String,
    pub(crate) ann_duration_buf: f64,
    /// Recently-opened file paths, newest first (persisted across sessions).
    pub(crate) recent:      Vec<std::path::PathBuf>,
    pub(crate) frame_times: std::collections::VecDeque<f32>,
}

impl Default for App {
    fn default() -> Self {
        Self {
            documents:   Vec::new(),
            next_doc_id: 0,
            tree:        egui_tiles::Tree::empty("plots"),
            focused:     None,
            show_info:   false,
            show_annotations: false,
            sidebar_collapsed: false,
            sections:    side_panel::Sections::default(),
            annotation_edit_mode: false,
            ann_pending_onset: None,
            ann_buf_id:       None,
            ann_onset_buf:    0.0,
            ann_label_buf:    String::new(),
            ann_duration_buf: 0.0,
            recent:      Vec::new(),
            frame_times: std::collections::VecDeque::with_capacity(60),
        }
    }
}

/// Toolbar summary derived from the focused pane.
#[derive(Default)]
struct FocusInfo {
    has_file:            bool,
    annotations_ready:   bool,
    annotations_loading: bool,
    can_undo:            bool,
    can_redo:            bool,
    uv_per_div:          f64,
    cache:               Option<Arc<PlotCache>>,
}

impl eframe::App for App {
    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        storage.set_string(RECENT_KEY, self.recent_blob());
        storage.set_string(SIDEBAR_KEY, if self.sidebar_collapsed { "1" } else { "0" }.to_string());
    }

    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_background(ctx);
        let fps = self.tick_fps(ctx);

        let toolbar_cmd = self.show_toolbar(ctx, fps);
        self.apply_toolbar_cmd(toolbar_cmd);

        if !self.sidebar_collapsed {
            self.show_inspector(ctx);
        }

        self.show_plots(ctx);

        self.handle_dropped_files(ctx);
        draw_drop_hint(ctx);
        self.show_windows(ctx);
        self.handle_keys(ctx);
    }
}

impl App {
    /// Advance background work: documents load / build overviews / parse
    /// annotations; every pane polls its decode; visible panes decode their
    /// detail window.
    fn poll_background(&mut self, ctx: &egui::Context) {
        for doc in &mut self.documents {
            doc.poll_loader(ctx);
            doc.poll_overview(ctx);
            doc.poll_annotations(ctx);
        }
        for tile in self.tree.tiles.tiles_mut() {
            if let Tile::Pane(view) = tile {
                view.poll_window_decode(ctx);
            }
        }
        let visible = self.tree.active_tiles();
        let Self { tree, documents, .. } = self;
        for tid in visible {
            if let Some(Tile::Pane(view)) = tree.tiles.get_mut(tid) {
                let doc_id = view.doc;
                if let Some(doc) = documents.iter_mut().find(|d| d.id == doc_id) {
                    if doc.source.is_some() {
                        view.update_window(doc);
                        doc.ensure_overview();
                        doc.ensure_annotations();
                    }
                }
            }
        }
    }

    fn tick_fps(&mut self, ctx: &egui::Context) -> f32 {
        let dt = ctx.input(|i| i.unstable_dt);
        if self.frame_times.len() == 60 { self.frame_times.pop_front(); }
        self.frame_times.push_back(dt);
        1.0 / (self.frame_times.iter().sum::<f32>()
            / self.frame_times.len().max(1) as f32).max(1e-6)
    }

    // ── Focus accessors ───────────────────────────────────────────────────────
    fn focused_doc_id(&self) -> Option<DocId> {
        match self.tree.tiles.get(self.focused?)? {
            Tile::Pane(v) => Some(v.doc),
            _ => None,
        }
    }
    fn focused_view(&self) -> Option<&PlotView> {
        match self.tree.tiles.get(self.focused?)? {
            Tile::Pane(v) => Some(v),
            _ => None,
        }
    }
    fn focused_doc(&self) -> Option<&Document> {
        let id = self.focused_doc_id()?;
        self.documents.iter().find(|d| d.id == id)
    }
    fn focused_view_mut(&mut self) -> Option<&mut PlotView> {
        match self.tree.tiles.get_mut(self.focused?)? {
            Tile::Pane(v) => Some(v),
            _ => None,
        }
    }
    fn focused_doc_mut(&mut self) -> Option<&mut Document> {
        let id = self.focused_doc_id()?;
        self.documents.iter_mut().find(|d| d.id == id)
    }
    /// Both the focused document and its view, mutably (disjoint fields).
    fn focused_doc_view_mut(&mut self) -> Option<(&mut Document, &mut PlotView)> {
        let tile = self.focused?;
        let Self { tree, documents, .. } = self;
        let view = match tree.tiles.get_mut(tile)? {
            Tile::Pane(v) => v,
            _ => return None,
        };
        let doc_id = view.doc;
        let doc = documents.iter_mut().find(|d| d.id == doc_id)?;
        Some((doc, view))
    }

    // ── Toolbar ───────────────────────────────────────────────────────────────
    fn focus_info(&self) -> FocusInfo {
        let mut fi = FocusInfo::default();
        if let (Some(view), Some(doc)) = (self.focused_view(), self.focused_doc()) {
            let row_h = view.cache.as_deref().map(|c| c.row_height_uv).unwrap_or(100.0);
            fi.uv_per_div = row_h / view.amplitude;
            fi.cache = view.cache.clone();
            fi.has_file = doc.info.is_some();
            fi.annotations_ready = doc.annotations_done && doc.info.is_some();
            fi.annotations_loading = doc.annotations_rx.is_some();
            fi.can_undo = doc.can_undo();
            fi.can_redo = doc.can_redo();
        }
        fi
    }

    fn show_toolbar(&self, ctx: &egui::Context, fps: f32) -> AppCmd {
        let fi = self.focus_info();
        crate::ui::toolbar::show(ctx, &crate::ui::toolbar::ToolbarState {
            has_file:            fi.has_file,
            annotations_ready:   fi.annotations_ready,
            annotations_loading: fi.annotations_loading,
            can_undo:            fi.can_undo,
            can_redo:            fi.can_redo,
            edit_mode:           self.annotation_edit_mode,
            cache:               fi.cache.as_deref(),
            uv_per_div:          fi.uv_per_div,
            fps,
            recent:              &self.recent,
        })
    }

    fn apply_toolbar_cmd(&mut self, cmd: AppCmd) {
        if cmd.open_file { self.open_file(); }
        if let Some(idx) = cmd.open_recent {
            if let Some(path) = self.recent.get(idx).cloned() {
                self.open_paths(vec![path]);
            }
        }
        if cmd.toggle_sidebar { self.sidebar_collapsed = !self.sidebar_collapsed; }
        if cmd.toggle_info { self.show_info = !self.show_info; }
        if cmd.toggle_annotations { self.show_annotations = !self.show_annotations; }
        if cmd.toggle_edit_mode {
            self.annotation_edit_mode = !self.annotation_edit_mode;
            self.ann_pending_onset = None;
        }
        if cmd.undo || cmd.redo { self.ann_buf_id = None; }
        if cmd.undo { if let Some(d) = self.focused_doc_mut() { d.undo(); } }
        if cmd.redo { if let Some(d) = self.focused_doc_mut() { d.redo(); } }

        if let Some(view) = self.focused_view_mut() {
            let (dur, min_view, max_scroll) = view_bounds(view);
            if let Some(f) = cmd.amp_multiply { view.amplitude *= f; }
            if let Some((factor, anchor)) = cmd.zoom {
                let ax = view.view_x0 + anchor * view.view_width;
                view.view_width = (view.view_width * factor).clamp(min_view, dur);
                view.view_x0 = ax - anchor * view.view_width;
            }
            if let Some(frac) = cmd.pan { view.view_x0 += frac * view.view_width; }
            if let Some(step) = cmd.ch_step {
                let new = (view.ch_scroll as i64 + step as i64).clamp(0, max_scroll as i64) as usize;
                view.ch_scroll = new;
                view.ch_scroll_f = new as f64;
            }
            if cmd.fit_time { view.view_x0 = 0.0; view.view_width = dur; }
        }
    }

    // ── Left inspector panel ──────────────────────────────────────────────────
    fn show_inspector(&mut self, ctx: &egui::Context) {
        // Section state is Copy, passed by value so the data borrows below don't
        // conflict with mutating `self.sections`.
        let mut sections = self.sections;

        let active = self.focused_doc_id()
            .and_then(|id| self.documents.iter().position(|d| d.id == id))
            .unwrap_or(usize::MAX);
        let (ch_start, ch_end) = {
            let n = self.focused_view().and_then(|v| v.cache.as_deref())
                .map_or(0, |c| c.n_channels);
            let s = self.focused_view().map_or(0, |v| v.ch_scroll).min(n.saturating_sub(N_VISIBLE));
            (s, (s + N_VISIBLE).min(n))
        };

        let res = {
            let files: Vec<side_panel::FileEntry> = self.documents.iter().map(|d| {
                side_panel::FileEntry {
                    name:    d.file_name.as_deref().unwrap_or("(unnamed)"),
                    loading: d.loading.is_some(),
                    failed:  d.error.is_some(),
                    dirty:   d.dirty,
                }
            }).collect();
            const NO_CHANNELS: &[String] = &[];
            let channels: &[String] = self.focused_view()
                .and_then(|v| v.cache.as_deref())
                .map_or(NO_CHANNELS, |c| c.channel_names.as_slice());
            let data = side_panel::SidePanelData {
                files: &files,
                active_file: active,
                channels,
                ch_visible: ch_start..ch_end,
            };
            side_panel::show(ctx, &data, &mut sections)
        };
        self.sections = sections;

        if let Some(i) = res.file_activate {
            if let Some(id) = self.documents.get(i).map(|d| d.id) {
                self.focus_or_open_doc(id);
            }
        }
        if let Some(i) = res.file_close {
            if let Some(id) = self.documents.get(i).map(|d| d.id) {
                self.close_document(id);
            }
        }
        if let Some(ci) = res.channel_jump {
            if let Some(view) = self.focused_view_mut() {
                let max = view.cache.as_deref().map_or(0, |c| c.n_channels.saturating_sub(N_VISIBLE));
                view.ch_scroll = ci.min(max);
                view.ch_scroll_f = view.ch_scroll as f64;
            }
        }
    }

    // ── Central tiling area ───────────────────────────────────────────────────
    fn show_plots(&mut self, ctx: &egui::Context) {
        if self.tree.is_empty() {
            egui::CentralPanel::default().show(ctx, |ui| {
                ui.centered_and_justified(|ui| {
                    ui.label(
                        egui::RichText::new("Open a .bdf or .csv file to get started.")
                            .size(crate::ui::theme::text::PLACEHOLDER)
                            .color(crate::ui::theme::TEXT_FAINT),
                    );
                });
            });
            return;
        }

        {
            let Self { tree, documents, ann_pending_onset, focused, annotation_edit_mode, .. } = self;
            let edit_mode = *annotation_edit_mode;
            egui::CentralPanel::default().show(ctx, |ui| {
                let mut behavior = panes::PaneBehavior {
                    documents,
                    edit_mode,
                    pending_onset: ann_pending_onset,
                    new_focus: None,
                };
                tree.ui(&mut behavior, ui);
                if let Some(nf) = behavior.new_focus {
                    *focused = Some(nf);
                }
            });
        }
        self.reconcile_focus();
    }

    /// Keep `focused` pointing at a currently-visible pane.
    fn reconcile_focus(&mut self) {
        let visible = self.tree.active_tiles();
        let ok = self.focused.is_some_and(|t| {
            visible.contains(&t) && matches!(self.tree.tiles.get(t), Some(Tile::Pane(_)))
        });
        if !ok {
            self.focused = visible.into_iter()
                .find(|t| matches!(self.tree.tiles.get(*t), Some(Tile::Pane(_))));
        }
    }

    /// Focus an existing pane for `doc_id`, or open a new one if none exists.
    fn focus_or_open_doc(&mut self, doc_id: DocId) {
        let pane = self.tree.tiles.iter().find_map(|(id, tile)| match tile {
            Tile::Pane(v) if v.doc == doc_id => Some(*id),
            _ => None,
        });
        if let Some(tid) = pane {
            self.focused = Some(tid);
            self.tree.make_active(|t, _| t == tid);
        } else {
            self.add_pane(doc_id);
        }
    }

    /// Insert a new pane for `doc_id` into the tree and focus it.
    pub(crate) fn add_pane(&mut self, doc_id: DocId) {
        let pane_id = self.tree.tiles.insert_pane(PlotView::new(doc_id));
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
    fn remove_pane(&mut self, tid: egui_tiles::TileId) {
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

    // ── Floating windows ──────────────────────────────────────────────────────
    fn show_windows(&mut self, ctx: &egui::Context) {
        // File-info window (focused document; channel ranges from its overview,
        // falling back to the focused view's current window).
        let mut open = self.show_info;
        let view_cache = self.focused_view().and_then(|vw| vw.cache.clone());
        if let Some(doc) = self.focused_doc() {
            if let Some(info) = doc.info.as_ref() {
                let cache = doc.overview.as_deref().or(view_cache.as_deref());
                crate::ui::info::show(ctx, &mut open, info, cache);
            }
        }
        self.show_info = open;

        self.show_annotations_window(ctx);
    }

    fn show_annotations_window(&mut self, ctx: &egui::Context) {
        if !self.show_annotations { return; }
        let ready = self.focused_doc().is_some_and(|d| d.annotations_done && d.info.is_some());
        if !ready { return; }

        self.sync_ann_buffers();

        // Snapshot the rows + selection into owned data so the document borrow is
        // released before the editor buffers (other `self` fields) are borrowed.
        let Some((owned, selected)) = self.focused_doc().map(|doc| {
            let owned: Vec<(u64, f64, f64, String)> = doc.edits.annotations.iter()
                .map(|a| (a.id, a.onset_s, a.duration_s, a.text.clone()))
                .collect();
            (owned, doc.selected)
        }) else { return };

        let rows: Vec<crate::ui::annotations::AnnRow> = owned.iter()
            .map(|(id, onset, dur, text)| crate::ui::annotations::AnnRow {
                id: *id, onset_s: *onset, duration_s: *dur, text,
            })
            .collect();

        let mut open = self.show_annotations;
        let res = crate::ui::annotations::show(
            ctx,
            &mut open,
            &rows,
            selected,
            crate::ui::annotations::EditBuffers {
                onset:    &mut self.ann_onset_buf,
                label:    &mut self.ann_label_buf,
                duration: &mut self.ann_duration_buf,
            },
        );
        self.show_annotations = open;
        self.apply_annotation_actions(res);
    }

    /// Reseed the editor buffers whenever the selected annotation changes.
    fn sync_ann_buffers(&mut self) {
        let selected = self.focused_doc().and_then(|d| d.selected);
        if selected == self.ann_buf_id { return; }
        self.ann_buf_id = selected;
        let vals = selected.and_then(|id| self.focused_doc().and_then(|d| {
            d.edits.annotations.iter().find(|a| a.id == id)
                .map(|a| (a.onset_s, a.text.clone(), a.duration_s))
        }));
        if let Some((onset, text, dur)) = vals {
            self.ann_onset_buf    = onset;
            self.ann_label_buf    = text;
            self.ann_duration_buf = dur;
        }
    }

    /// Apply the annotations window's emitted actions to the focused document.
    fn apply_annotation_actions(&mut self, res: crate::ui::annotations::AnnotationsResult) {
        let Some((doc, view)) = self.focused_doc_view_mut() else { return };

        if res.add {
            let onset = view.view_x0;
            let new_id = doc.edits.next_id;
            doc.commit(|e| e.add_annotation(onset, "marker".to_string()));
            doc.selected = Some(new_id);
        }
        if let Some(id) = res.select { doc.selected = Some(id); }
        if let Some((id, onset)) = res.set_onset {
            if doc.edits.annotations.iter().any(|a| a.id == id && a.onset_s != onset) {
                doc.commit(|e| e.set_onset(id, onset));
            }
        }
        if let Some((id, text)) = res.set_text {
            if doc.edits.annotations.iter().any(|a| a.id == id && a.text != text) {
                doc.commit(|e| e.set_text(id, text));
            }
        }
        if let Some((id, dur)) = res.set_duration {
            if doc.edits.annotations.iter().any(|a| a.id == id && a.duration_s != dur) {
                doc.commit(|e| e.set_duration(id, dur));
            }
        }
        if let Some(id) = res.delete {
            doc.commit(|e| e.delete(id));
            if doc.selected == Some(id) { doc.selected = None; }
        }
        if let Some(onset) = res.jump_to {
            view.view_x0 = onset - view.view_width * 0.5;
        }
    }

    fn handle_keys(&mut self, ctx: &egui::Context) {
        if ctx.wants_keyboard_input() { return; }
        let (amp_up, amp_down, delete) = ctx.input(|i| (
            i.key_pressed(egui::Key::Plus) || i.key_pressed(egui::Key::Equals),
            i.key_pressed(egui::Key::Minus),
            i.key_pressed(egui::Key::Delete),
        ));
        let edit_mode = self.annotation_edit_mode;
        if let Some(view) = self.focused_view_mut() {
            if amp_up   { view.amplitude *= 1.25; }
            if amp_down { view.amplitude /= 1.25; }
        }
        if edit_mode && delete {
            if let Some(doc) = self.focused_doc_mut() {
                if let Some(id) = doc.selected {
                    doc.commit(|e| e.delete(id));
                    doc.selected = None;
                }
            }
        }
    }
}

/// (duration, min_view, max_scroll) bounds for a view, from its current cache.
fn view_bounds(view: &PlotView) -> (f64, f64, usize) {
    let (dur, sfreq, n) = view.cache.as_deref()
        .map(|c| (c.duration_s, c.sfreq, c.n_channels))
        .unwrap_or((1.0, 1.0, 0));
    let min_view = if sfreq > 0.0 { (20.0 / sfreq as f64).min(dur) } else { dur * 1e-4 };
    (dur, min_view, n.saturating_sub(N_VISIBLE))
}

/// Dim the window and show a hint while files are dragged over it.
fn draw_drop_hint(ctx: &egui::Context) {
    if ctx.input(|i| i.raw.hovered_files.is_empty()) {
        return;
    }
    let screen = ctx.screen_rect();
    let painter = ctx.layer_painter(egui::LayerId::new(
        egui::Order::Foreground,
        egui::Id::new("drop_hint"),
    ));
    painter.rect_filled(screen, 0.0, egui::Color32::from_black_alpha(150));
    painter.text(
        screen.center(),
        egui::Align2::CENTER_CENTER,
        "Drop .bdf / .csv files to open",
        egui::FontId::proportional(24.0),
        egui::Color32::WHITE,
    );
}
