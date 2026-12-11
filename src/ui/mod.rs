pub mod annotations;
pub mod asr;
pub mod badchannels;
pub mod bci;
pub mod chart;
pub mod crop;
pub mod erp;
pub mod filters;
/// Shared wgpu plumbing for the raw-GPU layers (`plot_wgpu`, `topo3d_wgpu`).
pub mod gpu;
pub mod ica;
pub mod info;
pub mod loading;
pub mod montage;
pub mod paneoverlay;
pub mod plot;
// The trace layer's wgpu rendering (see `trace` for the model it draws).
pub mod plot_wgpu;
pub mod plotnav;
pub mod preprocess;
pub mod recipe;
pub mod scalp;
pub mod shortcuts;
pub mod side_panel;
pub mod spectrogram;
pub mod spectrum;
pub mod theme;
pub mod toolbar;
/// Renderer-agnostic geometry model for the GPU trace layer (see `plot_wgpu`).  Lives in
/// `phasic-core` — it is pure geometry, shared with the web renderer — and is re-exported
/// here so `crate::ui::trace::…` keeps resolving.
pub use phasic_core::trace;
pub mod window_icon;
pub mod topo3d;
pub mod topo3d_wgpu;
pub mod topomap;
pub mod tools_panel;
pub mod xdf;

pub const N_VISIBLE: usize = 8;
/// Maximum simultaneous channel rows per plot viewport (prevents unreadable 3 px rows on 256-ch caps).
pub const MAX_VISIBLE_CH: usize = 64;
/// Preset channel-density rungs offered in the plot overlay and live bar.
pub const VISIBLE_CH_PRESETS: [usize; 4] = [8, 16, 32, 64];

/// What a drag on the plot body does.  Annotate and Crop are mutually exclusive
/// toolbar toggles; Normal pans.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub enum PlotMode {
    #[default]
    Normal,
    Annotate,
    Crop,
}

/// Active on-plot drag manipulation of a new or existing annotation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AnnDrag {
    /// Dragging out a new duration span from `anchor_s` (`anchor_px` enforces a ≥ 4 px drag threshold).
    NewSpan { anchor_s: f64, anchor_px: f32 },
    /// Moving an existing annotation keeping its duration fixed (`grab_offset_s = grab_t - orig_onset`).
    Move { id: u64, grab_offset_s: f64, duration_s: f64 },
    /// Resizing the left (onset) edge of a span while keeping `orig_end_s` fixed.
    ResizeStart { id: u64, orig_end_s: f64 },
    /// Resizing the right (end) edge of a span while keeping `orig_onset_s` fixed.
    ResizeEnd { id: u64, orig_onset_s: f64 },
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
    /// Task name from a BIDS `_eeg.json`, if known.
    pub task_name:     Option<String>,
    /// Amplifier / system manufacturer from a BIDS `_eeg.json`, if known.
    pub manufacturer:  Option<String>,
    /// BIDS sidecar tags loaded alongside this recording (e.g. `"_eeg.json"`).
    pub bids_sidecars: Vec<String>,
    /// Non-fatal things the reader had to accept about this file — see
    /// [`phasic_core::io::SignalSource::warnings`]. Copied at load rather than queried through
    /// the source, so the panel does not need one to render.
    pub warnings:      Vec<String>,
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
    /// On-screen rows → stacking offset (in the reference group's unit).
    pub vis_offset: Vec<f64>,
    /// On-screen rows → display name.
    pub vis_names:  Vec<String>,
    /// On-screen rows → display gain, putting each channel group on its own vertical
    /// scale (see `signal::group_gains`).  All 1.0 for a single-modality document.
    pub vis_gain:   Vec<f64>,
    /// On-screen rows → the channel's group ("accel", "gyro", …).  Empty for a
    /// single-modality document, which then draws exactly as it always has.
    pub vis_group:  Vec<String>,
    /// On-screen rows → trace colour.  Per-axis (x/y/z red/green/blue) once a document
    /// holds several groups, so the three axes of a sensor can be told apart; a plain EEG
    /// document keeps one colour throughout.
    pub vis_color:  Vec<eframe::egui::Color32>,
    /// On-screen rows → a signal-quality dot colour, or `None` for a healthy (or unmeasured)
    /// channel.  Populated only for a live raw view; a struggling electrode (flat / railed /
    /// mains-noisy) gets an amber or red dot in the gutter, healthy channels stay unmarked.
    pub vis_quality: Vec<Option<(eframe::egui::Color32, String)>>,
    /// On-screen rows → this group's scale caption ("30 a.u./div"), set only on a group's
    /// first visible row so it's drawn once in the gutter beside its rows.  Empty rows and
    /// single-group documents carry no caption (the corner `scale_label` covers those).
    pub vis_scale:  Vec<String>,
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
    /// Open the LSL live-stream connect browser.
    pub open_lsl:     bool,
    /// Start a Live Replay stream from the focused finite recording.
    pub start_replay: bool,
    pub amp_multiply: Option<f64>,
    /// Absolute new value for view_x0 (from drag or h-scrollbar).
    pub new_view_x0:  Option<f64>,
    /// Scroll-zoom: (zoom_factor, mouse_anchor_fraction).
    pub zoom:         Option<(f64, f64)>,
    /// Channel scroll drag result: (new_scroll_index, new_scroll_f).
    pub ch_scroll:    Option<(usize, f64)>,
    /// Time (s) under the pointer while hovering the plot body — drives the
    /// topomap's sample point.  `None` when the plot isn't hovered.
    pub hover_time:   Option<f64>,
    /// Width (px) of the plot body just drawn.  Reported back so the *next* decode can
    /// size its point budget to the actual viewport rather than a fixed guess — a
    /// min/max envelope is only meaningful down to ~1 bin per pixel column, so decoding
    /// far past that is wasted work at every stage (decimate → upload → rasterise).
    pub plot_px_w:    Option<f32>,
    /// Toggle the file-info panel.
    pub toggle_info:  bool,
    /// Open the channel-types editor (manual kind/unit overrides).
    pub open_channel_types: bool,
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
    /// Open an ERP (event-related potential) pane for the focused document.
    pub open_erp: bool,
    /// Open an ICA (independent component analysis) review pane for the focused
    /// document.
    pub open_ica: bool,
    /// Open a BCI pane (ecHT Phase Tracker + Riemannian MDM/TSM Decoder) for the
    /// focused document.
    pub open_bci: bool,
    /// Open a Recipe pane (edit + apply a reusable pipeline) for the focused
    /// document.
    pub open_recipe: bool,
    /// Open the Python Script workspace tab (`Pane::Script`).
    #[cfg(feature = "onnx")]
    pub open_script: bool,
    /// Open a model-inference pane (score this recording with a model) for the
    /// focused document.
    #[cfg(feature = "onnx")]
    pub open_infer: bool,
    /// Open the "Get models" installer window (toolbar "Get models…").
    #[cfg(feature = "onnx")]
    pub infer_get_models: bool,
    /// Open the inference pane and immediately prompt for a model (toolbar "Load model…").
    #[cfg(feature = "onnx")]
    pub infer_load_model: bool,
    /// Open the inference pane and re-run the loaded model on the focused document
    /// (toolbar "Re-run last").
    #[cfg(feature = "onnx")]
    pub infer_rerun: bool,
    /// Open the Batch Cohort Inference dialog (BIDS dataset or plain folder).
    #[cfg(feature = "onnx")]
    pub infer_batch: bool,
    /// Open the interactive AI Models ready-check preview tab (default non-`onnx` build).
    #[cfg(not(feature = "onnx"))]
    pub open_models_preview: bool,
    /// Open the interactive Python Scripting preview tab (default non-`onnx` build).
    #[cfg(not(feature = "onnx"))]
    pub open_script_preview: bool,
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
    /// Select this marker (click on a marker or top ribbon).
    pub ann_select:   Option<u64>,
    /// Start, update, or clear an on-plot annotation drag (`Some(Some(d))` / `Some(None)`).
    pub ann_drag_set: Option<Option<AnnDrag>>,
    /// Finish a drag-to-create span at this end time (release).
    pub ann_span_commit: Option<f64>,
    /// Commit a direct on-plot move or edge resize: `(id, new_onset_s, new_duration_s)`.
    pub ann_move_commit: Option<(u64, f64, f64)>,
    /// Toggle the keyboard shortcuts cheat-sheet modal.
    pub open_shortcuts: bool,
    /// Open the in-app Updates dialog (check, review release notes, download & install).
    #[cfg(feature = "updater")]
    pub open_updates: bool,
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
    /// Advance the light/dark theme preference (Auto → Light → Dark → Auto).
    pub cycle_theme: bool,
    /// Export the focused document to a new file.
    pub save: bool,
    /// Export every stream of the focused pane's session into one multi-stream XDF.
    pub save_session: bool,
}
