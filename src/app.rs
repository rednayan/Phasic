use std::sync::Arc;
use eframe::egui;
use crate::data::PlotCache;
use crate::ui::tabs::TabsResult;
use crate::ui::{AppCmd, ViewLayout, N_VISIBLE};

mod document;
mod edits;
mod loader;

pub(crate) use document::Document;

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

#[derive(Default)]
pub struct App {
    /// Open files.  The UI renders `documents[active]`; the others retain their
    /// own state and caches so switching back to them is instant.
    pub(crate) documents:   Vec<Document>,
    pub(crate) active:      usize,
    // ── Global UI state ───────────────────────────────────────────────────────
    /// Whether the file-info window is open (applies to the active document).
    pub(crate) show_info:   bool,
    /// Whether the annotations window is open (applies to the active document).
    pub(crate) show_annotations: bool,
    /// Whether the file sidebar is collapsed to its narrow rail (persisted).
    pub(crate) sidebar_collapsed: bool,
    /// Whether annotation edit mode is active (plot click adds, drag sweeps span).
    pub(crate) annotation_edit_mode: bool,
    /// Onset of an in-progress drag-to-create span, if any.
    pub(crate) ann_pending_onset: Option<f64>,
    /// Working buffers for the selected annotation's inline editor, kept in sync
    /// with the active document's `selected` marker.
    pub(crate) ann_buf_id:       Option<u64>,
    pub(crate) ann_onset_buf:    f64,
    pub(crate) ann_label_buf:    String,
    pub(crate) ann_duration_buf: f64,
    /// Recently-opened file paths, newest first (persisted across sessions).
    pub(crate) recent:      Vec<std::path::PathBuf>,
    pub(crate) frame_times: std::collections::VecDeque<f32>,
}

/// Owned, per-frame snapshot of the active document's view, gathered once so the
/// borrow of the `Document` is released before any panel is shown.
struct FrameView {
    fps:                 f32,
    duration_s:          f64,
    min_view:            f64,
    uv_per_div:          f64,
    zoomed_in:           bool,
    cache:               Option<Arc<PlotCache>>,
    layout:              Option<ViewLayout>,
    view_x0:             f64,
    view_width:          f64,
    amplitude:           f64,
    ch_scroll:           usize,
    ch_scroll_f:         f64,
    error:               Option<String>,
    is_loading:          bool,
    has_file:            bool,
    annotations_ready:   bool,
    annotations_loading: bool,
    can_undo:            bool,
    can_redo:            bool,
}

impl FrameView {
    /// The no-document baseline (overwritten per field once an active document
    /// with a cache is present).
    fn new(fps: f32) -> Self {
        Self {
            fps,
            duration_s:          1.0,
            min_view:            1.0,
            uv_per_div:          0.0,
            zoomed_in:           false,
            cache:               None,
            layout:              None,
            view_x0:             0.0,
            view_width:          1.0,
            amplitude:           1.0,
            ch_scroll:           0,
            ch_scroll_f:         0.0,
            error:               None,
            is_loading:          false,
            has_file:            false,
            annotations_ready:   false,
            annotations_loading: false,
            can_undo:            false,
            can_redo:            false,
        }
    }
}

impl eframe::App for App {
    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        storage.set_string(RECENT_KEY, self.recent_blob());
        storage.set_string(SIDEBAR_KEY, if self.sidebar_collapsed { "1" } else { "0" }.to_string());
    }

    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // Theme is applied once at startup (see `ui::theme::apply`), not per frame.
        self.poll_background(ctx);
        let view = self.frame_view(ctx);
        let (cmds, tabs) = self.show_panels(ctx, &view);
        self.apply_commands(cmds, tabs, &view);
        self.handle_dropped_files(ctx);
        draw_drop_hint(ctx);
        self.show_windows(ctx);
        self.handle_keys(ctx);
    }
}

impl App {
    /// Advance background work: every document keeps loading / overview-building
    /// / annotation-parsing in parallel regardless of focus (so newly-opened
    /// tabs light up as they arrive), while only the active document decodes the
    /// detail window for the current view.
    fn poll_background(&mut self, ctx: &egui::Context) {
        for doc in &mut self.documents {
            doc.poll_loader(ctx);
            doc.poll_window_decode(ctx);
            doc.poll_overview(ctx);
            doc.poll_annotations(ctx);
        }
        if let Some(doc) = self.documents.get_mut(self.active) {
            if let Some(src) = doc.source.as_ref().map(Arc::clone) {
                doc.update_window(&src);
                doc.ensure_overview(&src);
                doc.ensure_annotations(&src);
            }
        }
    }

    /// Update the FPS estimate, normalise the active document's view, and gather
    /// everything the panels need into an owned `FrameView`.
    fn frame_view(&mut self, ctx: &egui::Context) -> FrameView {
        let dt = ctx.input(|i| i.unstable_dt);
        if self.frame_times.len() == 60 { self.frame_times.pop_front(); }
        self.frame_times.push_back(dt);
        let fps = 1.0 / (self.frame_times.iter().sum::<f32>()
            / self.frame_times.len().max(1) as f32).max(1e-6);

        let mut v = FrameView::new(fps);

        if let Some(doc) = self.documents.get_mut(self.active) {
            let (dur, row_height_uv, sfreq) = doc.cache.as_deref()
                .map(|c| (c.duration_s, c.row_height_uv, c.sfreq))
                .unwrap_or((1.0, 100.0, 1.0));
            v.duration_s = dur;
            // Deepest zoom shows ~20 raw samples — an absolute floor, so long
            // files can zoom in as far as short ones.
            v.min_view = if sfreq > 0.0 { (20.0 / sfreq as f64).min(dur) } else { dur * 0.0001 };

            doc.amplitude  = doc.amplitude.clamp(0.005, 1000.0);
            doc.view_width = doc.view_width.clamp(v.min_view, dur);
            doc.view_x0    = doc.view_x0.clamp(0.0, (dur - doc.view_width).max(0.0));

            v.uv_per_div = row_height_uv / doc.amplitude;
            v.zoomed_in  = doc.cache.is_some() && doc.view_width < dur * 0.9999;

            v.layout = doc.cache.as_deref().map(|c| {
                let n_total    = c.n_channels;
                let max_scroll = n_total.saturating_sub(N_VISIBLE);
                let ch_start   = doc.ch_scroll.min(max_scroll);
                let ch_end     = (ch_start + N_VISIBLE).min(n_total);
                let y_hi = c.offsets_uv[ch_start] + c.row_height_uv * 0.6;
                let y_lo = c.offsets_uv[ch_end - 1] - c.row_height_uv * 0.6;
                ViewLayout {
                    n_total, max_scroll, ch_start, ch_end, y_hi, y_lo,
                    label_names:   c.channel_names[ch_start..ch_end].to_vec(),
                    label_offsets: c.offsets_uv[ch_start..ch_end].to_vec(),
                }
            });
            if let Some(ref l) = v.layout {
                doc.ch_scroll = doc.ch_scroll.min(l.max_scroll);
            }

            v.cache       = doc.cache.clone();
            v.view_x0     = doc.view_x0;
            v.view_width  = doc.view_width;
            v.amplitude   = doc.amplitude;
            v.ch_scroll   = doc.ch_scroll;
            v.ch_scroll_f = doc.ch_scroll_f;
            v.error       = doc.error.clone();
            v.is_loading  = doc.loading.is_some();
            v.has_file    = doc.info.is_some();
            v.annotations_ready   = doc.annotations_done && doc.info.is_some();
            v.annotations_loading = doc.annotations_rx.is_some();
            v.can_undo    = doc.can_undo();
            v.can_redo    = doc.can_redo();
        }
        v
    }

    /// Register every panel for the frame and collect the commands they emit.
    /// Read-only over `self` — all mutation happens later in `apply_commands`.
    fn show_panels(&self, ctx: &egui::Context, v: &FrameView) -> ([AppCmd; 4], TabsResult) {
        let toolbar_cmd = crate::ui::toolbar::show(ctx, &crate::ui::toolbar::ToolbarState {
            has_file:            v.has_file,
            annotations_ready:   v.annotations_ready,
            annotations_loading: v.annotations_loading,
            can_undo:            v.can_undo,
            can_redo:            v.can_redo,
            edit_mode:           self.annotation_edit_mode,
            cache:               v.cache.as_deref(),
            uv_per_div:          v.uv_per_div,
            fps:                 v.fps,
            recent:              &self.recent,
        });

        // File tabs, stacked directly under the toolbar (only when files exist).
        let tabs_result = if self.documents.is_empty() {
            TabsResult::default()
        } else {
            let tab_infos: Vec<crate::ui::tabs::TabInfo> = self.documents.iter().map(|d| {
                crate::ui::tabs::TabInfo {
                    name:    d.file_name.as_deref().unwrap_or("(unnamed)"),
                    loading: d.loading.is_some(),
                    failed:  d.error.is_some(),
                    dirty:   d.dirty,
                }
            }).collect();
            crate::ui::tabs::show(ctx, &tab_infos, self.active, self.sidebar_collapsed)
        };

        let ch_scroll_cmd = crate::ui::scrollbars::show_ch(
            ctx,
            v.layout.as_ref().map_or(0, |l| l.n_total),
            v.ch_scroll,
            v.ch_scroll_f,
        );

        // Register the left label panel *before* the horizontal scrollbar so the
        // bottom bar carves its width out of the area to the right of the labels —
        // i.e. it spans only the main plot, not the channel-label side panel.
        crate::ui::labels::show(ctx, v.layout.as_ref());

        let h_cmd = if v.zoomed_in {
            crate::ui::scrollbars::show_h(ctx, v.view_x0, v.view_width, v.duration_s)
        } else {
            AppCmd::default()
        };

        // Markers for the plot (id-carrying, with the selected flag) — built from
        // the active document's editable annotations (already onset-sorted).
        let markers: Vec<crate::ui::plot::PlotMarker> = self.documents.get(self.active)
            .map(|d| d.edits.annotations.iter().map(|a| crate::ui::plot::PlotMarker {
                id:         a.id,
                onset_s:    a.onset_s,
                duration_s: a.duration_s,
                text:       &a.text,
                selected:   d.selected == Some(a.id),
            }).collect())
            .unwrap_or_default();

        let plot_cmd = {
            let plot_state = v.cache.as_deref().zip(v.layout.as_ref()).map(|(cache, l)| {
                crate::ui::plot::PlotState {
                    cache,
                    ch_start:    l.ch_start,
                    ch_end:      l.ch_end,
                    y_hi:        l.y_hi,
                    y_lo:        l.y_lo,
                    view_x0:     v.view_x0,
                    view_width:  v.view_width,
                    amplitude:   v.amplitude,
                    uv_per_div:  v.uv_per_div,
                    annotations:   &markers,
                    edit_mode:     self.annotation_edit_mode,
                    pending_onset: self.ann_pending_onset,
                }
            });
            let content = if let Some(ref e) = v.error {
                crate::ui::plot::PlotContent::Error(e.as_str())
            } else if let Some(ref ps) = plot_state {
                crate::ui::plot::PlotContent::Ready(ps)
            } else {
                crate::ui::plot::PlotContent::Idle { loading: v.is_loading }
            };
            crate::ui::plot::show(ctx, content)
        };

        ([toolbar_cmd, ch_scroll_cmd, h_cmd, plot_cmd], tabs_result)
    }

    /// Apply the collected panel + tab commands to app and active-document state.
    fn apply_commands(&mut self, cmds: [AppCmd; 4], tabs: TabsResult, v: &FrameView) {
        for cmd in cmds {
            if cmd.open_file { self.open_file(); }
            if let Some(idx) = cmd.open_recent {
                if let Some(path) = self.recent.get(idx).cloned() {
                    self.open_paths(vec![path]);
                }
            }
            if cmd.toggle_info { self.show_info = !self.show_info; }
            if cmd.toggle_annotations { self.show_annotations = !self.show_annotations; }
            if cmd.toggle_edit_mode {
                self.annotation_edit_mode = !self.annotation_edit_mode;
                self.ann_pending_onset = None;
            }
            // An undo/redo may revert a label/duration the editor buffers cached
            // without changing the selected id — force a reseed next frame.
            if cmd.undo || cmd.redo { self.ann_buf_id = None; }
            if let Some(doc) = self.documents.get_mut(self.active) {
                if cmd.undo { doc.undo(); }
                if cmd.redo { doc.redo(); }
                if let Some(f)  = cmd.amp_multiply { doc.amplitude *= f; }
                if let Some(x0) = cmd.new_view_x0  { doc.view_x0 = x0; }
                if let Some((factor, anchor_frac)) = cmd.zoom {
                    let anchor_x = doc.view_x0 + anchor_frac * doc.view_width;
                    doc.view_width = (doc.view_width * factor).clamp(v.min_view, v.duration_s);
                    doc.view_x0 = anchor_x - anchor_frac * doc.view_width;
                }
                if let Some((new_scroll, new_scroll_f)) = cmd.ch_scroll {
                    doc.ch_scroll   = new_scroll;
                    doc.ch_scroll_f = new_scroll_f;
                }
                if let Some(frac) = cmd.pan {
                    // Clamped next frame by the view-normalisation step.
                    doc.view_x0 += frac * doc.view_width;
                }
                if let Some(step) = cmd.ch_step {
                    let max = v.layout.as_ref().map_or(0, |l| l.max_scroll) as i64;
                    let new = (doc.ch_scroll as i64 + step as i64).clamp(0, max) as usize;
                    doc.ch_scroll   = new;
                    doc.ch_scroll_f = new as f64;
                }
                if cmd.fit_time {
                    doc.view_x0    = 0.0;
                    doc.view_width = v.duration_s;
                }
            }
            self.apply_plot_annotation_edits(cmd);
        }

        if let Some(i) = tabs.activate {
            self.active = i.min(self.documents.len().saturating_sub(1));
        }
        if let Some(i) = tabs.close {
            self.close_document(i);
        }
        if let Some((from, to)) = tabs.reorder {
            self.move_document(from, to);
        }
        if tabs.toggle_collapse {
            self.sidebar_collapsed = !self.sidebar_collapsed;
        }
    }

    /// Open any `.bdf` / `.csv` files dropped onto the window.
    fn handle_dropped_files(&mut self, ctx: &egui::Context) {
        let dropped: Vec<std::path::PathBuf> = ctx.input(|i| {
            i.raw.dropped_files.iter()
                .filter_map(|f| f.path.clone())
                .filter(|p| matches!(
                    p.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase()).as_deref(),
                    Some("bdf") | Some("csv"),
                ))
                .collect()
        });
        if !dropped.is_empty() {
            self.open_paths(dropped);
        }
    }

    /// Show the floating info / annotations windows for the active document.
    fn show_windows(&mut self, ctx: &egui::Context) {
        // File-info window.
        let mut open = self.show_info;
        if let Some(doc) = self.documents.get(self.active) {
            if let Some(info) = doc.info.as_ref() {
                let cache = doc.overview.as_deref().or(doc.cache.as_deref());
                crate::ui::info::show(ctx, &mut open, info, cache);
            }
        }
        self.show_info = open;

        self.show_annotations_window(ctx);
    }

    /// The annotations window: list + inline editor.  Edits are applied to the
    /// active document as undoable commits.
    fn show_annotations_window(&mut self, ctx: &egui::Context) {
        if !self.show_annotations { return; }
        // Only meaningful once a file's annotation parse has finished.
        let ready = self.documents.get(self.active)
            .is_some_and(|d| d.annotations_done && d.info.is_some());
        if !ready { return; }

        // Keep the inline-editor buffers in sync with the current selection.
        self.sync_ann_buffers();

        let mut open = self.show_annotations;
        let mut res = crate::ui::annotations::AnnotationsResult::default();
        if let Some(doc) = self.documents.get(self.active) {
            let rows: Vec<crate::ui::annotations::AnnRow> = doc.edits.annotations.iter()
                .map(|a| crate::ui::annotations::AnnRow {
                    id:         a.id,
                    onset_s:    a.onset_s,
                    duration_s: a.duration_s,
                    text:       &a.text,
                })
                .collect();
            res = crate::ui::annotations::show(
                ctx,
                &mut open,
                &rows,
                doc.selected,
                crate::ui::annotations::EditBuffers {
                    onset:    &mut self.ann_onset_buf,
                    label:    &mut self.ann_label_buf,
                    duration: &mut self.ann_duration_buf,
                },
            );
        }
        self.show_annotations = open;
        self.apply_annotation_actions(res);
    }

    /// Apply on-plot annotation edits (edit mode): click adds an instant marker
    /// or selects one; drag sweeps a new span (onset…release).  Markers are
    /// never moved by dragging — that's done via the window editor.
    fn apply_plot_annotation_edits(&mut self, cmd: AppCmd) {
        if let Some(onset) = cmd.ann_span_begin {
            self.ann_pending_onset = Some(onset);
        }
        if let Some(end) = cmd.ann_span_commit {
            if let Some(start) = self.ann_pending_onset.take() {
                let onset = start.min(end);
                let dur   = (end - start).abs();
                if let Some(doc) = self.documents.get_mut(self.active) {
                    let new_id = doc.edits.next_id;
                    doc.commit(|e| {
                        e.add_annotation(onset, "marker".to_string());
                        e.set_duration(new_id, dur);
                    });
                    doc.selected = Some(new_id);
                }
            }
        }
        if let Some(id) = cmd.ann_select {
            if let Some(doc) = self.documents.get_mut(self.active) {
                doc.selected = Some(id);
            }
        }
        if let Some(t) = cmd.ann_add_at {
            if let Some(doc) = self.documents.get_mut(self.active) {
                let new_id = doc.edits.next_id;
                doc.commit(|e| e.add_annotation(t, "marker".to_string()));
                doc.selected = Some(new_id);
            }
        }
    }

    /// Reseed the editor buffers whenever the selected annotation changes.
    fn sync_ann_buffers(&mut self) {
        let selected = self.documents.get(self.active).and_then(|d| d.selected);
        if selected == self.ann_buf_id { return; }
        self.ann_buf_id = selected;
        if let (Some(id), Some(doc)) = (selected, self.documents.get(self.active)) {
            if let Some(a) = doc.edits.annotations.iter().find(|a| a.id == id) {
                self.ann_onset_buf    = a.onset_s;
                self.ann_label_buf    = a.text.clone();
                self.ann_duration_buf = a.duration_s;
            }
        }
    }

    /// Apply the annotations window's emitted actions to the active document.
    fn apply_annotation_actions(&mut self, res: crate::ui::annotations::AnnotationsResult) {
        let Some(doc) = self.documents.get_mut(self.active) else { return };

        if res.add {
            // New marker at the start of the visible view (predictable + on
            // screen); select it so onset/label/duration can be set immediately.
            let onset = doc.view_x0;
            let new_id = doc.edits.next_id;
            doc.commit(|e| e.add_annotation(onset, "marker".to_string()));
            doc.selected = Some(new_id);
        }
        if let Some(id) = res.select {
            doc.selected = Some(id);
        }
        if let Some((id, onset)) = res.set_onset {
            if doc.edits.annotations.iter().any(|a| a.id == id && a.onset_s != onset) {
                doc.commit(|e| e.set_onset(id, onset));
            }
        }
        if let Some((id, text)) = res.set_text {
            // Skip no-op commits (focus loss without a change).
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
            // Centre the active view on the annotation (clamped next frame).
            doc.view_x0 = onset - doc.view_width * 0.5;
        }
    }

    /// Keyboard shortcuts (amplitude scale; Delete removes the selected marker
    /// in edit mode).
    fn handle_keys(&mut self, ctx: &egui::Context) {
        // Ignore shortcuts while a text field (e.g. the label editor) has focus.
        if ctx.wants_keyboard_input() {
            return;
        }
        let (amp_up, amp_down, delete) = ctx.input(|i| (
            i.key_pressed(egui::Key::Plus) || i.key_pressed(egui::Key::Equals),
            i.key_pressed(egui::Key::Minus),
            i.key_pressed(egui::Key::Delete),
        ));
        let edit_mode = self.annotation_edit_mode;
        if let Some(doc) = self.documents.get_mut(self.active) {
            if amp_up   { doc.amplitude *= 1.25; }
            if amp_down { doc.amplitude /= 1.25; }
            if edit_mode && delete {
                if let Some(id) = doc.selected {
                    doc.commit(|e| e.delete(id));
                    doc.selected = None;
                }
            }
        }
    }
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
