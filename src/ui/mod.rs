pub mod annotations;
pub mod badchannels;
pub mod crop;
pub mod filters;
pub mod info;
pub mod montage;
pub mod plot;
pub mod plotnav;
pub mod preprocess;
pub mod side_panel;
pub mod spectrogram;
pub mod spectrum;
pub mod theme;
pub mod toolbar;
pub mod topo3d;
pub mod topomap;
pub mod tools_panel;

pub const N_VISIBLE: usize = 8;

/// What a drag on the plot body does.  Annotate and Crop are mutually exclusive
/// toolbar toggles; Normal pans.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub enum PlotMode {
    #[default]
    Normal,
    Annotate,
    Crop,
}

/// Static, file-level metadata shown in the info panel.  Built once when a
/// source finishes loading; dynamic facts (channel count, sample rate, ranges)
/// are read from the cache at render time instead.
#[derive(Clone)]
pub struct FileInfo {
    pub name:       String,
    pub format:     &'static str,
    pub start_time: Option<String>,
    pub size_bytes: u64,
    /// Power-line frequency from a BIDS `_eeg.json` (Hz), if known.
    pub power_line_hz: Option<f64>,
    /// EEG reference from a BIDS `_eeg.json`, if known.
    pub reference:     Option<String>,
}

/// Per-frame channel layout for one pane, after the channel projection
/// (subset / reorder / rename) is applied.  `vis_*` cover only the on-screen
/// rows; `n_total` is the projected channel count for the scrollbar.
pub struct ViewLayout {
    pub n_total:    usize,
    pub max_scroll: usize,
    pub y_hi:       f64,
    pub y_lo:       f64,
    /// On-screen rows → source channel index (into the cache's channels).
    pub vis_src:    Vec<usize>,
    /// On-screen rows → stacking offset (µV).
    pub vis_offset: Vec<f64>,
    /// On-screen rows → display name.
    pub vis_names:  Vec<String>,
}

/// Flat command returned by every panel function.
/// Only the fields relevant to a given panel are populated; the rest default
/// to `None` / `false`.  App::update collects all commands and applies them
/// after all panels have been registered (two-phase: show → mutate).
#[derive(Clone, Copy, Default)]
pub struct AppCmd {
    pub open_file:    bool,
    /// Open a BIDS dataset folder via the native folder picker.
    pub open_dataset: bool,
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
    /// Time (s) under the pointer while hovering the plot body — drives the
    /// topomap's sample point.  `None` when the plot isn't hovered.
    pub hover_time:   Option<f64>,
    /// Toggle the file-info panel.
    pub toggle_info:  bool,
    /// Toggle the annotations panel.
    pub toggle_annotations: bool,
    /// Toggle the filters panel.
    pub toggle_filters: bool,
    /// Toggle the montage panel.
    pub toggle_montage: bool,
    /// Toggle the bad-channel (detect + interpolate) panel.
    pub toggle_badchannels: bool,
    /// Toggle the preprocess panel.
    pub toggle_preprocess: bool,
    /// Open a scalp-topomap pane for the focused document.
    pub open_topomap: bool,
    /// Open a PSD-spectrum pane for the focused document.
    pub open_spectrum: bool,
    /// Open a spectrogram pane for the focused document.
    pub open_spectrogram: bool,
    /// Zoom / pan / fit the focused analysis pane — spectrum or spectrogram
    /// (toolbar buttons).
    pub analysis_nav: Option<plotnav::Nav>,
    /// Reset the focused topomap's 3D camera to the default view.
    pub topo_reset: bool,
    /// Toggle the focused topomap's 3D auto-rotate.
    pub topo_autorotate: bool,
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
    /// Toggle crop mode.
    pub toggle_crop_mode: bool,
    /// Toggle the crop-regions window.
    pub toggle_crops: bool,
    /// Begin a crop drag-selection at this time (press).
    pub crop_begin:  Option<f64>,
    /// Finish the crop drag-selection at this end time (release).
    pub crop_commit: Option<f64>,
    /// The plot body was interacted with this frame (focus this pane).
    pub focus_requested: bool,
    /// Toggle the left inspector panel's visibility.
    pub toggle_sidebar: bool,
    /// Export the focused document to a new file.
    pub save: bool,
}
