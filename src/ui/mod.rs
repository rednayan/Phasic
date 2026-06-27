pub mod annotations;
pub mod info;
pub mod plot;
pub mod side_panel;
pub mod theme;
pub mod toolbar;

pub const N_VISIBLE: usize = 8;

/// Static, file-level metadata shown in the info panel.  Built once when a
/// source finishes loading; dynamic facts (channel count, sample rate, ranges)
/// are read from the cache at render time instead.
pub struct FileInfo {
    pub name:       String,
    pub format:     &'static str,
    pub start_time: Option<String>,
    pub size_bytes: u64,
}

/// Computed per-frame layout derived from PlotCache + scroll state.
/// All fields are owned so the borrow of PlotCache is released before
/// any panel is shown.
pub struct ViewLayout {
    pub n_total:       usize,
    pub max_scroll:    usize,
    pub ch_start:      usize,
    pub ch_end:        usize,
    pub y_hi:          f64,
    pub y_lo:          f64,
    pub label_names:   Vec<String>,
    pub label_offsets: Vec<f64>,
}

/// Flat command returned by every panel function.
/// Only the fields relevant to a given panel are populated; the rest default
/// to `None` / `false`.  App::update collects all commands and applies them
/// after all panels have been registered (two-phase: show → mutate).
#[derive(Clone, Copy, Default)]
pub struct AppCmd {
    pub open_file:    bool,
    pub amp_multiply: Option<f64>,
    /// Absolute new value for view_x0 (from drag or h-scrollbar).
    pub new_view_x0:  Option<f64>,
    /// Scroll-zoom: (zoom_factor, mouse_anchor_fraction).
    pub zoom:         Option<(f64, f64)>,
    /// Channel scroll drag result: (new_scroll_index, new_scroll_f).
    pub ch_scroll:    Option<(usize, f64)>,
    /// Relative time pan, as a fraction of the current view width (− left, + right).
    pub pan:          Option<f64>,
    /// Relative channel scroll step (− up, + down), in channels.
    pub ch_step:      Option<i32>,
    /// Reset the time view to the full recording.
    pub fit_time:     bool,
    /// Toggle the file-info panel.
    pub toggle_info:  bool,
    /// Toggle the annotations panel.
    pub toggle_annotations: bool,
    /// Undo / redo the active document's last edit.
    pub undo:         bool,
    pub redo:         bool,
    /// Open a file from the recent-files menu (index into the recent list).
    pub open_recent:  Option<usize>,
    // ── Annotation editing (plot, edit mode) ──────────────────────────────────
    /// Toggle annotation edit mode.
    pub toggle_edit_mode: bool,
    /// Add an instantaneous marker at this onset (click on empty plot).
    pub ann_add_at:   Option<f64>,
    /// Select this marker (click on a marker).
    pub ann_select:   Option<u64>,
    /// Begin a drag-to-create span at this onset (press on empty plot).
    pub ann_span_begin: Option<f64>,
    /// Finish the drag-to-create span at this end time (release).
    pub ann_span_commit: Option<f64>,
    /// The plot body was interacted with this frame (focus this pane).
    pub focus_requested: bool,
    /// Toggle the left inspector panel's visibility.
    pub toggle_sidebar: bool,
}
