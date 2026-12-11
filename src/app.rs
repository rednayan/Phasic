use crate::ui::side_panel;
use crate::ui::{AppCmd, PlotMode, MAX_VISIBLE_CH};
use eframe::egui;
use egui_tiles::Tile;

mod badchan;
mod batch;
mod batch_ui;
mod bci_view;
pub(crate) mod bg_cache;
mod document;
pub(crate) mod edits;
mod erp_view;
mod ica_view;
mod live;
mod loader;
mod panes;
mod recipe_view;
mod replay;
#[cfg(feature = "onnx")]
mod script_view;
mod spectrogram_view;
#[cfg(feature = "onnx")]
mod batch_infer;
#[cfg(feature = "onnx")]
mod batch_infer_ui;
#[cfg(feature = "onnx")]
mod infer_view;
#[cfg(feature = "onnx")]
pub(crate) mod model_install;
#[cfg(feature = "onnx")]
mod model_library;
mod model_visuals;
#[cfg(not(feature = "onnx"))]
mod models_preview;
#[cfg(not(feature = "onnx"))]
mod script_preview;
mod spectrum_view;
mod spawn;
mod tools;
mod topo_view;
#[cfg(feature = "updater")]
mod update_ui;
mod view;

pub(crate) use badchan::{BadChanData, BadChanKey};
pub(crate) use batch::{Batch, BatchJob, BatchMsg, OutputLayout};
pub(crate) use bci_view::{
    BciChannelRoi, BciData, BciKey, BciRequest, BciTab, BciView, TransferKey, TransferSnapshot,
    XdawnVis,
};
pub(crate) use document::Document;
pub(crate) use erp_view::{ArStats, CompareMode, ErpData, ErpKey, ErpView};
pub(crate) use ica_view::{IcaData, IcaKey, IcaView};
pub(crate) use live::{LiveSession, XdfPick, XdfScan};
#[cfg(feature = "onnx")]
pub(crate) use infer_view::{DocPredictions, InferView, PendingInfer};
pub(crate) use panes::Pane;
pub(crate) use recipe_view::RecipeView;
pub(crate) use spectrogram_view::{SpectrogramData, SpectrogramKey, SpectrogramMethod, SpectrogramView};
pub(crate) use spectrum_view::{SpectrumData, SpectrumKey, SpectrumScope, SpectrumView};
pub(crate) use topo_view::{Band, Dim, ScalarMode, TopoView};
pub(crate) use view::PlotView;

/// Stable per-file identity; panes reference their document by this.
pub(crate) type DocId = u64;

/// Stable per-live-session identity.  A session groups the several LSL streams
/// (EEG + IMU + …) captured together onto one shared session clock; it doubles as
/// the `link_group` id its panes sync through.  See [`crate::data::session_clock`].
pub(crate) type SessionId = u64;

/// Which marker streams a new live session's anchor pulls events from, chosen in the connect
/// browser.  Several may be captured at once — each recorded as its own XDF marker stream and
/// fanned (tagged by source) onto every signal stream's annotations.
#[derive(Clone, PartialEq, Default)]
pub(crate) enum MarkerSel {
    /// Every marker stream found on the network — the default, so an unattended connect still
    /// records all markers (and matches the prior auto behaviour when there's just one).
    #[default]
    All,
    /// Only these marker streams, by [`StreamDesc::key`] (`source_id`, or name if unset); an
    /// empty set records no markers.
    Only(std::collections::HashSet<String>),
}

impl MarkerSel {
    /// Whether the marker stream with `key` is selected, given the full set of `all` marker
    /// keys currently on the network (needed to expand [`MarkerSel::All`]).
    fn contains(&self, key: &str) -> bool {
        match self {
            MarkerSel::All        => true,
            MarkerSel::Only(keys) => keys.contains(key),
        }
    }
    /// Toggle `key` on/off, materialising [`All`](MarkerSel::All) against `all` first so an
    /// unchecked box drops just that one.
    fn toggle(&mut self, key: &str, on: bool, all: &[String]) {
        let mut set: std::collections::HashSet<String> = match self {
            MarkerSel::All        => all.iter().cloned().collect(),
            MarkerSel::Only(keys) => std::mem::take(keys),
        };
        if on { set.insert(key.to_string()); } else { set.remove(key); }
        *self = MarkerSel::Only(set);
    }
}

/// The anchor stream's id inside a session's XDF file.
///
/// Per-file, not global: ids only have to be unique within one recording, and starting each
/// file at 1 keeps them readable.
pub(crate) const ANCHOR_STREAM_ID: crate::io::xdf::header::StreamId = 1;

/// The id of the anchor's **first** marker stream inside a session's XDF file (`ANCHOR + 1`).
/// A session captures one marker stream per selected source, so they take a contiguous run of
/// ids starting here; signal joiners then continue past the last marker id.
pub(crate) const FIRST_MARKER_STREAM_ID: crate::io::xdf::header::StreamId = 2;

/// Each rendered view targets ~this many plot points per channel (min/max
/// envelope, so ~half this many time bins).
const TARGET_POINTS: usize = 10_000;
/// Windows whose raw data is at most this many bytes decode synchronously.
/// Larger windows decode on a background thread while the overview / previous
/// cache stays on screen.
///
/// This trades two things off: a *higher* value keeps more windows sync, so
/// detail is instant and never lags a fast pan — but a decode heavier than a
/// frame hitches the UI.  A *lower* value keeps scrolling at a steady frame
/// rate but lets detail lag/coarsen for a frame while the async decode lands.
/// (At ~2 MiB — roughly one frame of decode — scrolling held 55–60 fps; at the
/// old 48 MiB normal scrolls blocked the render thread at ~45 fps.)  24 MiB
/// leans toward instant detail at the cost of some scroll smoothness.
const SYNC_BYTES: usize = 4 << 20;

/// Storage key for the persisted recent-files list (newline-separated paths).
const RECENT_KEY: &str = "recent_files";
/// Storage key for the persisted sidebar collapsed state ("1" / "0").
const SIDEBAR_KEY: &str = "sidebar_collapsed";
/// Storage key for the persisted theme preference ("auto" / "light" / "dark").
const THEME_KEY: &str = "theme_mode";
/// Storage key for the persisted recent model manifests (newline-separated paths).
///
/// A build without the `onnx` feature neither reads nor writes it, so a user switching between
/// builds keeps their recents rather than having one build clear the other's.
#[cfg(feature = "onnx")]
const MODEL_RECENT_KEY: &str = "recent_models";

pub(crate) enum LoadMsg {
    /// An opened signal source (BDF or XDF).  The overview is built afterwards
    /// in the background so the first view paints immediately.
    Loaded(Box<dyn crate::io::FiniteSource>),
    /// A source that arrives with its markers already resolved, in *its own* local frame.
    ///
    /// Only XDF sends this: its markers live in a separate stream of the file and belong
    /// to the session, so they're read once with the file and fanned out to each stream's
    /// document — there is no per-source `annotations()` to call afterwards, the way BDF
    /// scans its own annotation channel.
    LoadedWithMarkers(Box<dyn crate::io::FiniteSource>, Vec<crate::io::Annotation>),
}

/// How crop regions are written on export.
#[derive(Clone, Copy)]
pub(crate) enum ExportMode {
    /// One file — the whole recording, or all crop regions concatenated.
    Single,
    /// One file per crop region.
    PerRegion,
}

/// Output file format chosen in the pre-export confirmation modal.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExportFormat {
    Bdf,
    Xdf,
    BrainVision,
}

/// State for the pre-export confirmation modal ("Export recording").
pub(crate) struct ExportDialog {
    pub(crate) doc_id: DocId,
    pub(crate) format: ExportFormat,
}

pub struct App {
    /// Open files (data layer), keyed by stable `DocId`.
    pub(crate) documents: Vec<Document>,
    pub(crate) next_doc_id: DocId,
    /// Registered BIDS datasets shown in the left-panel browser (drop a folder).
    pub(crate) datasets: Vec<crate::io::bids::Dataset>,
    /// In-flight background dataset scans (the tree walk + sidecar resolution runs
    /// off-thread so dropping a large dataset doesn't freeze the UI).  `Err` holds
    /// a message for a folder that isn't a BIDS dataset.
    pub(crate) dataset_loading: Vec<std::sync::mpsc::Receiver<Result<crate::io::bids::Dataset, String>>>,
    /// A transient status message shown as a bottom toast for a few seconds
    /// (e.g. "not a BIDS dataset").
    pub(crate) notice: Option<(String, std::time::Instant)>,
    /// Tiling layout of panes; each `Pane` is a signal plot or a topomap onto a
    /// document.
    pub(crate) tree: egui_tiles::Tree<Pane>,
    /// Whether the wgpu render state came up.  The raw-GPU layers keep their resources in
    /// egui-wgpu's own callback-resource map, so nothing is stored here; `false` only means
    /// the plot falls back to its CPU polyline painter rather than going blank.
    pub(crate) wgpu: bool,
    /// The pane the toolbar / windows / keyboard act on (last interacted).
    pub(crate) focused: Option<egui_tiles::TileId>,
    // ── Global UI state ───────────────────────────────────────────────────────
    pub(crate) show_info: bool,
    pub(crate) show_annotations: bool,
    /// Whether the left inspector panel is hidden (persisted).
    pub(crate) sidebar_collapsed: bool,
    /// Light/dark preference (persisted).  Resolved to a concrete ground each
    /// frame by [`sync_theme`](App::sync_theme) — `Auto` follows the OS.
    pub(crate) theme_mode: crate::ui::theme::ThemeMode,
    /// The ground currently pushed into `egui::Style` — so `sync_theme` only
    /// rebuilds the style when the resolved ground actually changes.  Not
    /// persisted (recomputed from `theme_mode` + OS at startup).
    pub(crate) theme_applied: Option<bool>,
    /// Whether the right tools panel is hidden.  Independent of the `show_*`
    /// flags: the user can hide the panel with its ✕ while keeping their
    /// processing steps selected, and any step click re-opens it.
    pub(crate) tools_panel_collapsed: bool,
    /// Per-section expand/collapse state of the left inspector.
    pub(crate) sections: side_panel::Sections,
    /// Per-section fold state of the right tools panel.
    pub(crate) tool_sections: crate::ui::tools_panel::ToolSections,
    /// Channel inline-rename state (display index + buffer + one-shot focus).
    pub(crate) ch_edit_idx: Option<usize>,
    pub(crate) ch_edit_buf: String,
    pub(crate) ch_edit_focus: bool,
    /// Whether the crop-regions window is open.
    pub(crate) show_crops: bool,
    /// Whether the channel-types editor window is open (manual kind/unit overrides for a
    /// stream we couldn't infer).
    pub(crate) show_channel_types: bool,
    /// Open audio-monitor output streams, keyed by the audio document they play.  The UI
    /// sets each document's desired play/volume; `poll_audio` reconciles these players.
    pub(crate) audio_players: std::collections::HashMap<DocId, crate::io::audio::AudioPlayer>,
    /// Crop-region inline-edit buffers (keyed by doc, id & committed values).
    pub(crate) crop_buf_for: Option<(DocId, u64, u64, u64, String)>,
    pub(crate) crop_name_buf: String,
    pub(crate) crop_start_buf: f64,
    pub(crate) crop_end_buf: f64,
    /// Whether the filters panel is shown.
    pub(crate) show_filters: bool,
    /// Whether the montage panel is shown.
    pub(crate) show_montage: bool,
    /// Whether the bad-channel (detect + interpolate) panel is shown.
    pub(crate) show_badchannels: bool,
    /// Whether the preprocess panel is shown.
    pub(crate) show_preprocess: bool,
    /// Whether the ASR cleaning panel is shown.
    pub(crate) show_asr: bool,
    /// Pending ASR cutoff (SD) in the ASR panel's editor.
    pub(crate) asr_cutoff_buf: f64,
    /// Pending ASR calibration-window length (s).
    pub(crate) asr_calib_len_buf: f64,
    /// Pending ASR manual calibration start (s), used when auto-start is off.
    pub(crate) asr_calib_start_buf: f64,
    /// Whether ASR auto-selects the calibration start (20% into the recording).
    pub(crate) asr_calib_auto_buf: bool,
    /// Pending resample rate (Hz) in the preprocess panel's editor.
    pub(crate) preprocess_rate_buf: f64,
    pub(crate) preprocess_buf_for: Option<(DocId, Option<f32>)>,
    /// Filter inline-edit state (which filter + cut-off/order buffers).
    pub(crate) filter_selected: Option<usize>,
    pub(crate) filter_buf_for: Option<(DocId, usize, crate::dsp::FilterKind)>,
    /// Bipolar "add pair" combo selections (source channel indices) & Ref search text.
    pub(crate) montage_pair_a: usize,
    pub(crate) montage_pair_b: usize,
    pub(crate) montage_ref_filter: String,
    /// Bad-channel QC search & "flagged only" filter state.
    pub(crate) badchan_filter: String,
    pub(crate) badchan_flagged_only: bool,
    pub(crate) filter_cutoff_buf: f64,
    pub(crate) filter_low_buf: f64,
    pub(crate) filter_high_buf: f64,
    pub(crate) filter_freq_buf: f64,
    pub(crate) filter_q_buf: f64,
    pub(crate) filter_order_buf: u32,
    /// Mains frequency (50 / 60 Hz) the one-click EEG filter preset notches — set in the
    /// Filters panel, used by it and by the live bar's Filter toggle.
    pub(crate) mains_hz: f64,
    /// What a plot-body drag does (pan / annotate / crop).
    pub(crate) plot_mode: crate::ui::PlotMode,
    /// Active on-plot annotation drag (new span, move, or edge resize), if any.
    pub(crate) ann_drag: Option<crate::ui::AnnDrag>,
    /// Anchor of an in-progress crop drag, if any.
    pub(crate) crop_pending: Option<f64>,
    /// Working buffers for the selected annotation's inline editor (keyed by doc, id & committed values).
    pub(crate) ann_buf_for: Option<(DocId, u64, u64, u64, String)>,
    pub(crate) ann_onset_buf: f64,
    pub(crate) ann_label_buf: String,
    pub(crate) ann_duration_buf: f64,
    /// Active rapid-marking label, preset, stamp duration, auto-advance, search, and per-doc class filter.
    pub(crate) ann_active_label: String,
    pub(crate) ann_preset: crate::ui::annotations::LabelPreset,
    pub(crate) ann_stamp_dur: crate::ui::annotations::StampDur,
    pub(crate) ann_auto_advance: bool,
    pub(crate) ann_search: String,
    pub(crate) ann_class_filter: Option<(DocId, String)>,
    pub(crate) ann_rename_buf: String,
    /// Whether the `?` keyboard shortcuts cheat-sheet modal is open.
    pub(crate) show_shortcuts: bool,
    /// In-app signed live updater state & modal.
    #[cfg(feature = "updater")]
    pub(crate) updater: update_ui::UpdateManager,
    /// Recently-opened file paths, newest first (persisted across sessions).
    pub(crate) recent: Vec<std::path::PathBuf>,
    /// Crop export mode: `true` = one file per region, `false` = concatenate
    /// kept regions into one file.  Chosen in the crop panel's export options.
    pub(crate) export_per_region: bool,
    /// Pre-export summary & format confirmation dialog, when open.
    pub(crate) export_dialog: Option<ExportDialog>,
    /// In-flight export: (document being saved, success notice message, result receiver).
    pub(crate) saving: Option<(Vec<DocId>, String, std::sync::mpsc::Receiver<Result<(), String>>)>,
    /// Last export error, shown until the next save.
    pub(crate) save_error: Option<String>,
    /// The single working processing recipe (a document-independent template
    /// edited in the recipe pane, extracted from / applied to any file).
    pub(crate) recipe: crate::recipe::Recipe,
    pub(crate) recipe_undo: Vec<crate::recipe::Recipe>,
    pub(crate) recipe_redo: Vec<crate::recipe::Recipe>,
    pub(crate) recipe_dirty: bool,
    pub(crate) recipe_path: Option<std::path::PathBuf>,
    /// Deferred async stages of interactive recipe applies (bad-channel detection
    /// before ASR + optional Auto-ICA), merged into the same single undo step.
    pub(crate) pending_recipe_applies: Vec<batch_ui::PendingRecipeApply>,
    /// The batch-run dialog + job, when open (recipe applied across a BIDS dataset).
    pub(crate) batch: Option<Batch>,
    /// In-flight background Save As + move/copy for finalized live XDF recordings, so the
    /// live plot keeps scrolling smoothly while the user picks a file or copies across drives.
    pub(crate) rec_saving:
        Vec<std::sync::mpsc::Receiver<Result<Option<std::path::PathBuf>, String>>>,
    /// Pending clean PNG screenshot of a plot pane: `(plot_body_rect, file_stem, armed)`.
    /// Frame 1 hides the floating overlay; frame 2 triggers `ViewportCommand::Screenshot`.
    pub(crate) plot_screenshot: Option<(egui::Rect, String, bool)>,
    /// In-flight background PNG encode + Save As jobs.
    pub(crate) png_saving:
        Vec<std::sync::mpsc::Receiver<Result<Option<std::path::PathBuf>, String>>>,
    /// Active live-acquisition sessions, keyed by their document id.  Present only
    /// while a stream is recording; removed when it stops (and the doc becomes an
    /// ordinary file).
    pub(crate) live_sessions: Vec<LiveSession>,
    /// Active Live Replay sessions streaming finite recordings into `LiveSource`s.
    pub(crate) replays: Vec<replay::ReplaySession>,
    /// Next session id to hand out.
    pub(crate) next_session_id: SessionId,
    /// The session a new connect joins (additive join), unless `lsl_new_session` is set
    /// or it no longer exists — then a fresh session starts.  `None` before any session.
    pub(crate) active_session: Option<SessionId>,
    /// LSL browser toggle: when set, the next Connect starts a *new* session instead of
    /// joining `active_session`.
    pub(crate) lsl_new_session: bool,
    /// Streams (by `source_id`) checked in the browser for a multi-stream connect.
    pub(crate) lsl_selected: std::collections::HashSet<String>,
    /// Which marker streams the session's anchor pulls events from (chosen in the browser).
    /// The default captures every marker stream found.
    pub(crate) lsl_marker: MarkerSel,
    /// Streams queued to connect one after another (a multi-select batch); the connect
    /// path is one-at-a-time, so they're drained sequentially and join into one session.
    pub(crate) lsl_connect_queue: Vec<crate::io::lsl::StreamDesc>,
    /// Whether the LSL connect browser window is open.
    pub(crate) show_lsl: bool,
    /// The XDF stream picker, when a file has been scanned and is waiting on the user.
    /// An XDF holds several streams, so — like a BIDS dataset — the file names a *set* of
    /// recordings to choose from rather than one to open.
    pub(crate) xdf_pick: Option<XdfPick>,
    /// In-flight background XDF header scans (`open_xdf` → `poll_xdf`).  Header-only, so
    /// fast even on a big file, but still off-thread: it opens and mmaps.
    pub(crate) xdf_scanning: Vec<XdfScan>,
    /// Last stream resolution: the found streams, or an error message.
    pub(crate) lsl_streams: Result<Vec<crate::io::lsl::StreamDesc>, String>,
    /// In-flight background stream scan (resolving blocks ~1 s, so it runs
    /// off-thread and the browser shows a spinner meanwhile).
    /// In-flight connect: opens the inlet (with optional `select/1` projection/decimation)
    /// off-thread so the UI never freezes.  `(display name, select_requested, result channel)`.
    pub(crate) lsl_connecting: Option<(
        String,
        bool,
        std::sync::mpsc::Receiver<Result<(crate::io::lsl::StreamDesc, crate::io::lsl::OpenInlet), String>>,
    )>,
    pub(crate) lsl_resolving:
        Option<std::sync::mpsc::Receiver<Result<Vec<crate::io::lsl::StreamDesc>, String>>>,
    /// Per-stream `select/1` channel/rate selection configured in the Connect browser,
    /// keyed by `StreamDesc::key()`.
    pub(crate) lsl_select: std::collections::HashMap<String, crate::io::lsl::StreamSelect>,
    /// Full stream descriptions (real channel names) fetched on demand when expanding
    /// a stream card's channel/rate picker, keyed by `StreamDesc::key()`.
    pub(crate) lsl_described: std::collections::HashMap<String, crate::io::lsl::StreamDesc>,
    /// In-flight off-thread `describe` for the expanded stream card's channel picker.
    pub(crate) lsl_describing:
        Option<(String, std::sync::mpsc::Receiver<Result<crate::io::lsl::StreamDesc, String>>)>,
    /// Stream key whose `select/1` options drawer is currently expanded in the browser.
    pub(crate) lsl_expanded: Option<String>,
    /// Last connect error, shown inline inside the Connect browser so failures are never silent.
    pub(crate) lsl_connect_error: Option<String>,
    /// Opt-in LSL transport encryption mode (`enc/1`) and optional pre-shared key.
    pub(crate) lsl_enc_mode: crate::io::lsl::EncMode,
    pub(crate) lsl_enc_psk: String,
    /// Last LSL network diagnostics report (`labstream doctor`), when requested from the
    /// Connect browser.
    pub(crate) lsl_doctor: Option<Result<crate::io::lsl::DoctorReport, String>>,
    /// In-flight background LSL diagnostics run.
    pub(crate) lsl_diagnosing:
        Option<std::sync::mpsc::Receiver<Result<crate::io::lsl::DoctorReport, String>>>,
    /// Developer performance overlay (only built with the `dev-profiler` feature).
    #[cfg(feature = "dev-profiler")]
    pub(crate) profiler: crate::profiler::ProfilerHud,
}

impl Default for App {
    fn default() -> Self {
        Self {
            documents: Vec::new(),
            datasets: Vec::new(),
            dataset_loading: Vec::new(),
            notice: None,
            next_doc_id: 0,
            tree: egui_tiles::Tree::empty("plots"),
            wgpu: false, // overwritten in `run()` once eframe reports the live backend
            focused: None,
            show_info: false,
            show_annotations: false,
            sidebar_collapsed: false,
            theme_mode: crate::ui::theme::ThemeMode::default(),
            theme_applied: None,
            tools_panel_collapsed: false,
            sections: side_panel::Sections::default(),
            tool_sections: crate::ui::tools_panel::ToolSections::default(),
            ch_edit_idx: None,
            ch_edit_buf: String::new(),
            ch_edit_focus: false,
            show_crops: false,
            show_channel_types: false,
            audio_players: std::collections::HashMap::new(),
            crop_buf_for: None,
            crop_name_buf: String::new(),
            crop_start_buf: 0.0,
            crop_end_buf: 0.0,
            show_filters: false,
            show_montage: false,
            show_badchannels: false,
            show_preprocess: false,
            show_asr: false,
            asr_cutoff_buf: 20.0,
            asr_calib_len_buf: 30.0,
            asr_calib_start_buf: 0.0,
            asr_calib_auto_buf: true,
            preprocess_rate_buf: 128.0,
            preprocess_buf_for: None,
            montage_pair_a: 0,
            montage_pair_b: 1,
            montage_ref_filter: String::new(),
            badchan_filter: String::new(),
            badchan_flagged_only: false,
            filter_selected: None,
            filter_buf_for: None,
            filter_cutoff_buf: 1.0,
            filter_low_buf: 1.0,
            filter_high_buf: 40.0,
            filter_freq_buf: 50.0,
            filter_q_buf: 30.0,
            filter_order_buf: 2,
            mains_hz: 50.0,
            plot_mode: crate::ui::PlotMode::default(),
            ann_drag: None,
            crop_pending: None,
            ann_buf_for: None,
            ann_onset_buf: 0.0,
            ann_label_buf: String::new(),
            ann_duration_buf: 0.0,
            ann_active_label: "BAD_artifact".to_string(),
            ann_preset: crate::ui::annotations::LabelPreset::default(),
            ann_stamp_dur: crate::ui::annotations::StampDur::default(),
            ann_auto_advance: false,
            ann_search: String::new(),
            ann_class_filter: None,
            ann_rename_buf: String::new(),
            show_shortcuts: false,
            #[cfg(feature = "updater")]
            updater: update_ui::UpdateManager::default(),
            recent: Vec::new(),
            export_per_region: false,
            export_dialog: None,
            saving: None,
            save_error: None,
            recipe: crate::recipe::Recipe::default(),
            recipe_undo: Vec::new(),
            recipe_redo: Vec::new(),
            recipe_dirty: false,
            recipe_path: None,
            pending_recipe_applies: Vec::new(),
            batch: None,
            rec_saving: Vec::new(),
            plot_screenshot: None,
            png_saving: Vec::new(),
            live_sessions: Vec::new(),
            replays: Vec::new(),
            next_session_id: 0,
            active_session: None,
            lsl_new_session: false,
            xdf_pick: None,
            xdf_scanning: Vec::new(),
            lsl_selected: std::collections::HashSet::new(),
            lsl_marker: MarkerSel::default(),
            lsl_connect_queue: Vec::new(),
            show_lsl: false,
            lsl_streams: Ok(Vec::new()),
            lsl_connecting: None,
            lsl_resolving: None,
            lsl_select: std::collections::HashMap::new(),
            lsl_described: std::collections::HashMap::new(),
            lsl_describing: None,
            lsl_expanded: None,
            lsl_connect_error: None,
            lsl_enc_mode: crate::io::lsl::EncMode::Off,
            lsl_enc_psk: String::new(),
            lsl_doctor: None,
            lsl_diagnosing: None,
            #[cfg(feature = "dev-profiler")]
            profiler: crate::profiler::ProfilerHud::default(),
        }
    }
}

/// Write straight RGBA8 pixels to a PNG file.
fn write_png_rgba(path: &std::path::Path, width: u32, height: u32, rgba: &[u8]) -> std::io::Result<()> {
    let file = std::fs::File::create(path)?;
    let w = std::io::BufWriter::new(file);
    let mut enc = png::Encoder::new(w, width, height);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    let mut writer = enc.write_header().map_err(std::io::Error::other)?;
    writer.write_image_data(rgba).map_err(std::io::Error::other)?;
    Ok(())
}

/// Toolbar summary derived from the focused pane.
#[derive(Default)]
struct FocusInfo {
    has_file: bool,
    annotations_ready: bool,
    annotations_loading: bool,
    can_undo: bool,
    can_redo: bool,
    dirty: bool,
    /// Whether the focused recording has a scalp-EEG channel — gates the EEG-specific
    /// analysis panes (topomap / spectrum / ICA).
    eeg: bool,
}

impl App {
    /// Resolve [`theme_mode`](App::theme_mode) to a concrete ground and, if it
    /// changed since last frame (mode switched, or the OS flipped under `Auto`),
    /// rebuild `egui::Style`.  Cheap on the common path — one atomic read and an
    /// `Option<bool>` compare — so it's safe to call every frame.
    fn sync_theme(&mut self, ctx: &egui::Context) {
        let dark = self.theme_mode.is_dark(ctx);
        if self.theme_applied != Some(dark) {
            crate::ui::theme::apply(ctx, dark);
            self.theme_applied = Some(dark);
        }
    }
}

impl eframe::App for App {
    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        storage.set_string(RECENT_KEY, self.recent_blob());
        storage.set_string(
            SIDEBAR_KEY,
            if self.sidebar_collapsed { "1" } else { "0" }.to_string(),
        );
        storage.set_string(THEME_KEY, self.theme_mode.as_key().to_string());
        #[cfg(feature = "onnx")]
        storage.set_string(MODEL_RECENT_KEY, infer_view::recents_blob());
    }

    fn on_exit(&mut self) {
        #[cfg(feature = "updater")]
        self.updater.shutdown();
        #[cfg(feature = "onnx")]
        {
            model_install::shutdown_active_job();
            crate::script::shutdown_active_scripts();
        }
    }

    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.sync_theme(ctx);
        self.poll_background(ctx);

        let toolbar_cmd = self.show_toolbar(ctx);
        self.apply_toolbar_cmd(toolbar_cmd, ctx);

        // Show the inspector only when there is something to inspect (open files
        // or a loaded dataset); it stays hidden on a fresh launch and reveals
        // itself when the first file/folder is opened.
        if !self.sidebar_collapsed && (!self.documents.is_empty() || !self.datasets.is_empty()) {
            self.show_inspector(ctx);
        }

        // Right tools panel (File info / Crop / Annotations) — reserved before the
        // central plot area so the plots reflow alongside it.
        self.show_tools_panel(ctx);

        self.show_plots(ctx);

        self.handle_dropped_files(ctx);
        draw_drop_hint(ctx);
        self.show_notice(ctx);
        self.show_windows(ctx);
        self.handle_keys(ctx);

        // Developer performance overlay — drawn last so it sits on top.
        #[cfg(feature = "dev-profiler")]
        {
            let stats = self.collect_profiler_stats();
            self.profiler.draw(ctx, &stats);
        }
    }
}

impl App {
    /// Advance background work: documents load / build overviews / parse
    /// annotations; every pane polls its decode; visible panes decode their
    /// detail window.
    fn poll_background(&mut self, ctx: &egui::Context) {
        self.poll_save(ctx);
        self.poll_batch(ctx);
        self.poll_datasets(ctx);
        self.poll_xdf(ctx);
        self.poll_live(ctx);
        self.poll_replays(ctx);
        self.poll_rec_save(ctx);
        self.poll_audio();
        self.poll_lsl_resolve(ctx);
        self.poll_lsl_describe(ctx);
        self.poll_lsl_connect(ctx);
        self.poll_lsl_doctor(ctx);
        #[cfg(feature = "updater")]
        {
            self.updater.maybe_auto_check(ctx);
            self.updater.poll(ctx);
        }
        #[cfg(feature = "onnx")]
        for tile in self.tree.tiles.tiles_mut() {
            if let Tile::Pane(Pane::Script(v)) = tile {
                if v.poll_job() {
                    ctx.request_repaint();
                }
            }
            if let Tile::Pane(Pane::BatchInfer(v)) = tile {
                v.poll(ctx);
            }
        }
        // Each open pane declares its background data need (`Pane::data_need`), so
        // this scheduler stays agnostic of pane-internal fields.  Fold the needs into
        // per-doc want-maps: sets for the pane-agnostic caches, last-writer-wins maps
        // for the parameterised ones (spectrogram channel, ERP event/window).
        use crate::app::panes::DataNeed;
        let mut want_spectrum:    std::collections::HashMap<DocId, crate::dsp::SpectrumMethod> = std::collections::HashMap::new();
        let mut want_topo_psd:    std::collections::HashSet<DocId> = std::collections::HashSet::new();
        let mut want_ica:         std::collections::HashMap<DocId, (Option<usize>, crate::ica::IcaMethod)> = std::collections::HashMap::new();
        let mut want_spectrogram: std::collections::HashMap<DocId, (usize, crate::app::SpectrogramMethod, f64)> =
            std::collections::HashMap::new();
        let mut want_erp: std::collections::HashMap<DocId, (String, Option<String>, f64, f64, Option<(f64, f64)>, bool)> =
            std::collections::HashMap::new();
        let mut want_bci: std::collections::HashMap<DocId, BciRequest> =
            std::collections::HashMap::new();
        // Live docs with a Band-mode topomap on screen — their recent-window PSD is refreshed
        // in place (a live band map, distinct from the frozen whole-recording aggregate).
        let mut want_live_band: std::collections::HashSet<DocId> = std::collections::HashSet::new();
        // Live docs with a rolling-spectrum pane on screen — their recent-window spectrum is
        // refreshed in place, per that pane's chosen estimator (Welch / raw magnitude).
        let mut want_live_spectrum: std::collections::HashMap<DocId, crate::dsp::SpectrumMethod> =
            std::collections::HashMap::new();
        for t in self.tree.tiles.tiles() {
            let Tile::Pane(p) = t else { continue };
            if let Some(d) = p.live_band_doc() { want_live_band.insert(d); }
            if let Some((d, m)) = p.live_spectrum_doc() { want_live_spectrum.insert(d, m); }
            match p.data_need() {
                Some(DataNeed::Spectrum(d, method))     => { want_spectrum.insert(d, method); }
                Some(DataNeed::TopoPsd(d))              => { want_topo_psd.insert(d); }
                Some(DataNeed::Ica(d, n_comp, method))  => { want_ica.insert(d, (n_comp, method)); }
                Some(DataNeed::Spectrogram(d, ch, m, w)) => { want_spectrogram.insert(d, (ch, m, w)); }
                Some(DataNeed::Erp(d, e, cmp, pre, post, bl, ar)) => { want_erp.insert(d, (e, cmp, pre, post, bl, ar)); }
                Some(DataNeed::Bci(req)) => {
                    want_bci.insert(req.doc, req);
                }
                None => {}
            }
        }
        // The focused document needs background bad-channel detection while its
        // review panel is open.
        let want_badchan: Option<DocId> =
            if self.show_badchannels { self.focused_doc_id() } else { None };
        let mut pending_applies = std::mem::take(&mut self.pending_recipe_applies);
        let mut recipe_notices: Vec<String> = Vec::new();
        // Build read-only Cross-Recording Transfer snapshots before taking `&mut doc`
        // below so we never double-borrow `self.documents`.
        let mut transfer_snaps: std::collections::HashMap<DocId, TransferSnapshot> =
            std::collections::HashMap::new();
        let mut transfer_pending: std::collections::HashSet<DocId> =
            std::collections::HashSet::new();
        for (src_id, req) in &want_bci {
            if let Some(tgt_id) = req.transfer_target {
                if tgt_id != *src_id {
                    if let Some(tgt_doc) = self.documents.iter_mut().find(|d| d.id == tgt_id) {
                        if !tgt_doc.annotations_done {
                            tgt_doc.ensure_annotations();
                            transfer_pending.insert(*src_id);
                            ctx.request_repaint();
                            continue;
                        }
                        let mut sorted_cls = req.classes.clone();
                        sorted_cls.sort();
                        sorted_cls.dedup();
                        if let Some(snap) = tgt_doc.build_transfer_snapshot(&sorted_cls, req.reject_bad) {
                            transfer_snaps.insert(*src_id, snap);
                        } else {
                            transfer_pending.insert(*src_id);
                            ctx.request_repaint();
                        }
                    }
                }
            }
        }
        // Documents whose active decode source changed this frame (ASR built,
        // rebuilt, or toggled off) — their plot views must re-decode.
        let mut asr_dirty: Vec<DocId> = Vec::new();
        let mut asr_errors: Vec<String> = Vec::new();
        let mut synced_mains: Option<f64> = None;
        for doc in &mut self.documents {
            let was_loading = doc.loading.is_some();
            doc.poll_loader(ctx);
            if was_loading && doc.loading.is_none() {
                if let Some(hz) = doc.info.as_ref().and_then(|i| i.power_line_hz) {
                    if (hz - 50.0).abs() < 1.0 {
                        synced_mains = Some(50.0);
                    } else if (hz - 60.0).abs() < 1.0 {
                        synced_mains = Some(60.0);
                    }
                }
            }
            doc.poll_overview(ctx);
            doc.poll_annotations(ctx);
            doc.poll_spectrum(ctx);
            doc.poll_topo_psd(ctx);
            doc.poll_spectrogram(ctx);
            doc.poll_badchan(ctx);
            doc.poll_erp(ctx);
            doc.poll_ica(ctx);
            doc.poll_bci(ctx);
            // ASR is the working signal (not pane-gated): keep the cleaned buffer in
            // sync every frame, and invalidate on landing / rebuild / toggle-off.
            let mut asr_changed = doc.poll_asr(ctx);
            asr_changed |= doc.ensure_asr(ctx);
            // Live cleaned source is installed lazily (once the worker's first push lands), so
            // the plot keeps moving on raw through the off-thread fit; the install is a source
            // swap and invalidates views like any other.
            asr_changed |= doc.install_live_asr_when_ready(ctx);
            // The live-ASR model fit runs off-thread; a degenerate reference lands here as an
            // error (and tears the cleaned source down → the views must re-decode as raw).
            if let Some(e) = doc.poll_live_asr(ctx) { asr_errors.push(e); asr_changed = true; }
            if asr_changed { asr_dirty.push(doc.id); }
            if let Some(&method) = want_spectrum.get(&doc.id) {
                doc.ensure_spectrum(ctx, method);
            }
            if want_topo_psd.contains(&doc.id) {
                doc.ensure_topo_psd(ctx);
            }
            if let Some(&(ch, method, win_s)) = want_spectrogram.get(&doc.id) {
                doc.ensure_spectrogram(ctx, ch, method, win_s);
            }
            let pending_idx = pending_applies.iter().position(|p| p.doc_id == doc.id);
            let needs_bc = pending_idx.is_some_and(|idx| pending_applies[idx].bad_step.is_some());
            if want_badchan == Some(doc.id) || needs_bc {
                doc.ensure_badchan(ctx, self.mains_hz);
            }
            // Deferred recipe apply: merge detected bad channels + deferred ASR into the
            // same single undo step (`apply_live`), then optionally run Auto-ICA.
            if let Some(idx) = pending_idx {
                let mut remove = false;
                if let Some(bc_step) = pending_applies[idx].bad_step {
                    if let Some(data) = doc.badchan.value.as_ref() {
                        let auto_bad = crate::interp::detect::suggested_bad_with_thresholds(
                            &data.metrics, bc_step.criteria, bc_step.thresholds,
                        );
                        let n_eeg = data.metrics.iter().filter(|m| m.evaluated).count();
                        let cap = ((n_eeg as f64) * bc_step.max_bad_frac).ceil() as usize;
                        let mut merged: Vec<usize> = if bc_step.source == crate::recipe::BadChannelSource::AutoAndBids {
                            doc.edits.interp.as_ref().map(|s| s.bad.clone()).unwrap_or_default()
                        } else {
                            Vec::new()
                        };
                        if n_eeg > 0 && auto_bad.len() > cap {
                            recipe_notices.push(format!(
                                "Recipe: auto bad-ch flagged {}/{n_eeg} EEG (exceeds {:.0}% cap) — skipped auto-handling",
                                auto_bad.len(), bc_step.max_bad_frac * 100.0,
                            ));
                        } else {
                            merged.extend(auto_bad);
                        }
                        merged.sort_unstable();
                        merged.dedup();
                        let deferred_zapline = pending_applies[idx].deferred_zapline.take();
                        let deferred_asr = pending_applies[idx].deferred_asr.take();
                        let names: Vec<String> = doc.source.as_ref()
                            .map(|s| s.channel_names().to_vec())
                            .unwrap_or_default();
                        match pending_applies[idx].bad_action {
                            batch_ui::BadApplyAction::Interpolate => {
                                doc.apply_live(|e| {
                                    if merged.is_empty() { e.interp = None; } else { e.set_bad_channels(merged); }
                                    if let Some(z) = deferred_zapline { e.set_zapline(z); }
                                    if let Some(asr) = deferred_asr { e.set_asr(asr); }
                                });
                            }
                            batch_ui::BadApplyAction::FlagOnly => {
                                let flagged_names: Vec<String> = merged.iter()
                                    .filter_map(|&i| names.get(i).cloned())
                                    .collect();
                                doc.apply_live(|e| {
                                    e.interp = None;
                                    if let Some(z) = deferred_zapline { e.set_zapline(z); }
                                    if let Some(asr) = deferred_asr { e.set_asr(asr); }
                                });
                                if !flagged_names.is_empty() {
                                    recipe_notices.push(format!(
                                        "Bad channels flagged (no interp): {}",
                                        flagged_names.join(", "),
                                    ));
                                }
                            }
                            batch_ui::BadApplyAction::Drop => {
                                let n_drop = merged.len();
                                doc.apply_live(|e| {
                                    e.interp = None;
                                    if !merged.is_empty() && !names.is_empty() {
                                        e.ensure_channels(&names);
                                        if let Some(chs) = &mut e.channels {
                                            for ce in chs.iter_mut() {
                                                if merged.contains(&ce.src) { ce.visible = false; }
                                            }
                                        }
                                    }
                                    if let Some(z) = deferred_zapline { e.set_zapline(z); }
                                    if let Some(asr) = deferred_asr { e.set_asr(asr); }
                                });
                                if n_drop > 0 {
                                    recipe_notices.push(format!("Hidden {n_drop} bad channel(s)"));
                                }
                            }
                        }
                        pending_applies[idx].bad_step = None;
                        if pending_applies[idx].deferred_ica.is_none() {
                            remove = true;
                        }
                    }
                } else if let Some(ica_step) = pending_applies[idx].deferred_ica {
                    if doc.asr_rx.is_some() {
                        // Wait for ZapLine/ASR cleaning to finish before fitting Auto-ICA once.
                        ctx.request_repaint();
                    } else {
                        let mains = pending_applies[idx].mains_hz;
                        doc.ensure_ica(ctx, ica_step.n_components, ica_step.method, mains);
                        if let Some(ica_data) = doc.ica.value.as_ref() {
                            let n_ic = ica_data.scores.len();
                            let max_allowed = ((n_ic as f64) * ica_step.max_reject_frac).floor().max(1.0) as usize;
                            let raw_rejected: Vec<usize> = ica_data.scores.iter().enumerate()
                                .filter(|(_, sc)| ica_step.reject.matches(sc.class))
                                .map(|(i, _)| i)
                                .collect();
                            if n_ic > 0 && raw_rejected.len() > max_allowed {
                                recipe_notices.push(format!(
                                    "Auto-ICA flagged {}/{n_ic} ICs (exceeds {:.0}% safety cap) — skipped auto-rejection",
                                    raw_rejected.len(), ica_step.max_reject_frac * 100.0,
                                ));
                            } else {
                                let model = std::sync::Arc::clone(&ica_data.model);
                                let n_rej = raw_rejected.len();
                                doc.apply_live(|e| {
                                    if raw_rejected.is_empty() {
                                        e.ica = None;
                                    } else {
                                        e.set_ica_reject(model, raw_rejected);
                                    }
                                });
                                recipe_notices.push(format!("Auto-ICA rejected {n_rej} artifact component(s)"));
                            }
                            pending_applies[idx].deferred_ica = None;
                            remove = true;
                        }
                    }
                } else {
                    remove = true;
                }
                if remove {
                    pending_applies.remove(idx);
                }
            }
            if let Some((event, cmp, pre, post, bl, ar)) = want_erp.get(&doc.id) {
                doc.ensure_erp(ctx, event, cmp.as_deref(), *pre, *post, *bl, *ar);
            }
            if let Some(&(n_comp, method)) = want_ica.get(&doc.id) {
                doc.ensure_ica(ctx, n_comp, method, self.mains_hz);
            }
            if let Some(req) = want_bci.get(&doc.id) {
                if !transfer_pending.contains(&doc.id) {
                    let snap = transfer_snaps.remove(&doc.id);
                    doc.ensure_bci(ctx, req, snap);
                }
            }
        }
        // Drop any pending apply whose document was closed.
        pending_applies.retain(|p| self.documents.iter().any(|d| d.id == p.doc_id));
        self.pending_recipe_applies = pending_applies;
        if let Some(msg) = recipe_notices.into_iter().next() {
            self.set_notice(msg);
        }
        if let Some(m) = synced_mains { self.mains_hz = m; }
        // Surface an off-thread live-ASR fit failure (degenerate reference) as a notice.
        if let Some(e) = asr_errors.into_iter().next() {
            self.notice = Some((format!("ASR: {e}"), std::time::Instant::now()));
        }

        // Rebuild filter chains / montages whose specs changed (commit / undo /
        // redo) and invalidate every decoded cache of the affected documents so
        // the next frame re-decodes through the new processing.
        let mut reprocessed: Vec<DocId> = Vec::new();
        for doc in &mut self.documents {
            // Read sfreq + channel names first so the source borrow is released
            // before the &mut self call.
            let Some((sf, names)) = doc
                .source
                .as_ref()
                .map(|s| (s.sfreq(), s.channel_names().to_vec()))
            else {
                continue;
            };
            if doc.sync_processing(sf, &names) {
                doc.overview = None;
                doc.overview_orig = None;
                doc.overview_rx = None;
                if doc.is_live() || doc.row_height.is_none() {
                    doc.row_height = None;
                } else {
                    // A file keeps its current scale while the processing settles, then
                    // re-surveys once (`Document::ensure_row_height`) — a per-change survey
                    // would stutter while a cutoff slider is dragged.
                    doc.rescale_after = Some(ctx.input(|i| i.time) + 0.35);
                    ctx.request_repaint_after(std::time::Duration::from_millis(400));
                }
                reprocessed.push(doc.id);
            }
        }
        // ASR source changes invalidate the same way a reprocess does (their caches
        // were already dropped in `poll_asr`/`ensure_asr`; here we re-decode views).
        reprocessed.extend(asr_dirty);
        if !reprocessed.is_empty() {
            #[cfg(feature = "updater")]
        {
            self.updater.maybe_auto_check(ctx);
            self.updater.poll(ctx);
        }
        for tile in self.tree.tiles.tiles_mut() {
                if let Tile::Pane(Pane::Plot(view)) = tile {
                    if reprocessed.contains(&view.doc) {
                        // Keep the current cache on screen until the re-decode
                        // lands (avoids a blank flash); force a re-decode by
                        // marking the decoded window stale.
                        view.decoded_window = (f64::INFINITY, f64::INFINITY);
                        view.decode_rx = None;
                        view.pending_window = None;
                        // The decode source may have switched (ASR on/off / re-fit): drop the
                        // incremental sweep bins (primary + ghost) so they rebuild from the
                        // new source instead of showing stale raw-vs-cleaned mixed bins.
                        view.scope       = crate::data::SweepScope::new();
                        view.ghost_scope = crate::data::SweepScope::new();
                    }
                }
            }
            ctx.request_repaint();
        }

        {
            // A landed decode reports its row height so we can fix the document's
            // canonical vertical scale the first time — the sync path sets it
            // inline, but an async first paint (cold load) can only do it here.
            let Self {
                tree, documents, ..
            } = self;
            for tile in tree.tiles.tiles_mut() {
                if let Tile::Pane(Pane::Plot(view)) = tile {
                    if let Some(row_h) = view.poll_window_decode(ctx) {
                        if let Some(doc) = documents.iter_mut().find(|d| d.id == view.doc) {
                            doc.row_height.get_or_insert(row_h);
                        }
                    }
                }
            }
        }
        let now = ctx.input(|i| i.time); // monotonic seconds, for the live glide
        let visible = self.tree.active_tiles();
        let Self {
            tree, documents, ..
        } = self;
        for tid in visible {
            if let Some(Tile::Pane(Pane::Plot(view))) = tree.tiles.get_mut(tid) {
                let doc_id = view.doc;
                if let Some(doc) = documents.iter_mut().find(|d| d.id == doc_id) {
                    if doc.source.is_some() {
                        view.update_window(doc, now);
                        // Refresh per-channel live signal quality (throttled internally); a no-op
                        // for a finite file.  Drives the gutter dots + the live-bar quality badge.
                        doc.update_live_quality(now);
                        // Recent-window PSD for a live band-power topomap, only while one is open.
                        if want_live_band.contains(&doc_id) { doc.update_live_psd(now); }
                        // Rolling recent-window spectrum for a live spectrum pane, only while one is open.
                        if let Some(&m) = want_live_spectrum.get(&doc_id) { doc.update_live_spectrum(now, m); }
                        // A live source grows, so it has no whole-file overview and
                        // no source annotations (markers arrive on the edit overlay);
                        // its follow window decodes directly each frame.
                        if !doc.is_live() {
                            // Defer the whole-file overview (a full-file read) until
                            // the first detail window is on screen, so on a large
                            // cold file the overview's big read doesn't starve the
                            // initial visible decode (which is all the user needs to
                            // see the plot).  Small files build eagerly — cheap, and
                            // their initial view may itself be the near-full overview.
                            let small_file = doc
                                .source
                                .as_ref()
                                .is_some_and(|s| s.window_bytes(0.0, s.duration_s()) <= SYNC_BYTES);
                            if small_file || view.cache.is_some() {
                                // Scale first, so the overview decodes at the surveyed scale
                                // rather than deriving (and imposing) its own.
                                doc.ensure_row_height(now);
                                doc.ensure_overview();
                            }
                            doc.ensure_annotations();
                        }
                    }
                }
            }
        }
        // Poll all open inference panes (including unfocused/background tabs) so finished
        // runs land on their document even when the user switched away.
        #[cfg(feature = "onnx")]
        {
            for tile in tree.tiles.tiles_mut() {
                if let Tile::Pane(Pane::Infer(view)) = tile {
                    if let Some(finished) = view.poll(ctx) {
                        match finished {
                            infer_view::InferOutcome::Predictions(dp) => {
                                if let Some(doc) = documents.iter_mut().find(|d| d.id == view.doc) {
                                    doc.predictions = Some(*dp);
                                }
                            }
                            infer_view::InferOutcome::Embeddings(de) => {
                                view.embeddings = Some(*de);
                                view.last_probe_summary = None;
                            }
                        }
                        view.notice = None;
                    }
                }
            }
        }
        // Deliver any pending `seek_request` to ALL plot panes targeting that document
        // (including unfocused tabs) and any linked siblings, then retire the request.
        let mut linked_seeks: Vec<(u64, f64)> = Vec::new();
        for tile in tree.tiles.tiles_mut() {
            if let Tile::Pane(Pane::Plot(view)) = tile {
                if let Some(doc) = documents.iter().find(|d| d.id == view.doc) {
                    if let Some(t) = doc.seek_request {
                        let dur = doc.source.as_ref().map_or(0.0, |s| s.duration_s());
                        let half = view.view_width * 0.5;
                        view.view_x0 = (t - half).clamp(0.0, (dur - view.view_width).max(0.0));
                        view.follow = false;
                        if view.linked {
                            if let Some(grp) = view.link_group {
                                let origin = doc.source.as_ref().map_or(0.0, |s| s.time_origin_s());
                                linked_seeks.push((grp, t + origin));
                            }
                        }
                        ctx.request_repaint();
                    }
                }
            }
        }
        if !linked_seeks.is_empty() {
            for tile in tree.tiles.tiles_mut() {
                if let Tile::Pane(Pane::Plot(view)) = tile {
                    if view.linked {
                        if let Some(grp) = view.link_group {
                            if let Some(&(_, session_t)) = linked_seeks.iter().find(|&&(g, _)| g == grp) {
                                if let Some(doc) = documents.iter().find(|d| d.id == view.doc) {
                                    let origin = doc.source.as_ref().map_or(0.0, |s| s.time_origin_s());
                                    let dur = doc.source.as_ref().map_or(0.0, |s| s.duration_s());
                                    let local_t = session_t - origin;
                                    view.view_x0 = (local_t - view.view_width * 0.5)
                                        .clamp(0.0, (dur - view.view_width).max(0.0));
                                    view.follow = false;
                                }
                            }
                        }
                    }
                }
            }
        }
        for doc in documents.iter_mut() { doc.seek_request = None; }
        self.sync_linked_viewports();
    }

    /// After each view's own `update_window`, lock every **linked** pane in a live
    /// session to its group's leader — the focused pane — so linked panes pan, zoom and
    /// sweep together on the shared session clock.  The leader's local `view_x0` is
    /// converted into each follower's local frame through their session-clock origins
    /// ([`crate::data::session_clock::relink_x0`]), so the same *instant* sits at the left
    /// edge of every pane despite different stream start times.  Panes with Link off (or
    /// whose group has no focused member) keep their own viewport.
    fn sync_linked_viewports(&mut self) {
        // The leader is the focused pane, when it is a linked live view.
        let lead = match self.focused.and_then(|t| self.tree.tiles.get(t)) {
            Some(Tile::Pane(Pane::Plot(v))) if v.linked && v.link_group.is_some() =>
                (v.link_group.unwrap(), v.doc, v.view_x0, v.view_width, v.follow),
            _ => return,
        };
        let (group, lead_doc, lx0, lw, lfollow) = lead;
        let Self { tree, documents, .. } = self;
        let origin = |doc: DocId| documents.iter().find(|d| d.id == doc)
            .and_then(|d| d.source.as_ref()).map_or(0.0, |s| s.time_origin_s());
        let lead_origin = origin(lead_doc);
        for tile in tree.tiles.tiles_mut() {
            if let Tile::Pane(Pane::Plot(v)) = tile {
                if v.doc != lead_doc && v.linked && v.link_group == Some(group) {
                    v.view_x0    = crate::data::session_clock::relink_x0(lx0, lead_origin, origin(v.doc));
                    v.view_width = lw;
                    v.follow     = lfollow;
                }
            }
        }
    }

    // ── Focus accessors ───────────────────────────────────────────────────────
    fn focused_doc_id(&self) -> Option<DocId> {
        match self.tree.tiles.get(self.focused?)? {
            Tile::Pane(p) => p.doc(),
            _ => None,
        }
    }
    /// The focused pane's plot view — `None` when no pane is focused or the
    /// focused pane is a topomap (which has no viewport).
    fn focused_view(&self) -> Option<&PlotView> {
        match self.tree.tiles.get(self.focused?)? {
            Tile::Pane(p) => p.as_plot(),
            _ => None,
        }
    }
    fn focused_doc(&self) -> Option<&Document> {
        let id = self.focused_doc_id()?;
        self.documents.iter().find(|d| d.id == id)
    }
    fn focused_view_mut(&mut self) -> Option<&mut PlotView> {
        match self.tree.tiles.get_mut(self.focused?)? {
            Tile::Pane(p) => p.as_plot_mut(),
            _ => None,
        }
    }
    /// Gather the per-frame metrics for the developer overlay.  Cheap: counts
    /// panes/pending decodes and sums each *distinct* cache's footprint (panes
    /// can share an `Arc<PlotCache>`, so dedupe by pointer to avoid overcounting).
    #[cfg(feature = "dev-profiler")]
    fn collect_profiler_stats(&self) -> crate::profiler::Stats {
        // Scoped to the function: both are used only by this `cfg`'d body, so importing
        // them at module level would warn as unused in every normal build.
        use crate::data::PlotCache;
        use std::sync::Arc;
        let mut n_panes = 0usize;
        let mut n_pending = 0usize;
        let mut seen: Vec<*const PlotCache> = Vec::new();
        let mut cache_bytes = 0usize;
        for tile in self.tree.tiles.tiles() {
            if let Tile::Pane(Pane::Plot(view)) = tile {
                n_panes += 1;
                if view.decode_rx.is_some() {
                    n_pending += 1;
                }
                if let Some(c) = &view.cache {
                    let ptr = Arc::as_ptr(c);
                    if !seen.contains(&ptr) {
                        seen.push(ptr);
                        cache_bytes += crate::profiler::cache_bytes(c);
                    }
                }
            }
        }
        let focus = self.focused_view().map(|v| {
            let (ch, pts) = v
                .cache
                .as_deref()
                .map_or((0, 0), |c| (c.n_channels, c.timestamps.len()));
            let span = match v.decoded_window {
                (ws, we) if ws.is_finite() && we.is_finite() => we - ws,
                _ => 0.0,
            };
            crate::profiler::FocusStats {
                channels: ch,
                points: pts,
                window_span_s: span,
                view_width_s: v.view_width,
            }
        });
        crate::profiler::Stats {
            n_docs: self.documents.len(),
            n_panes,
            n_visible: self.tree.active_tiles().len(),
            n_pending,
            cache_bytes,
            focus,
        }
    }
    fn focused_doc_mut(&mut self) -> Option<&mut Document> {
        let id = self.focused_doc_id()?;
        self.documents.iter_mut().find(|d| d.id == id)
    }
    /// Both the focused document and its view, mutably (disjoint fields).
    fn focused_doc_view_mut(&mut self) -> Option<(&mut Document, &mut PlotView)> {
        let tile = self.focused?;
        let Self {
            tree, documents, ..
        } = self;
        let view = match tree.tiles.get_mut(tile)? {
            Tile::Pane(p) => p.as_plot_mut()?,
            _ => return None,
        };
        let doc_id = view.doc;
        let doc = documents.iter_mut().find(|d| d.id == doc_id)?;
        Some((doc, view))
    }

    // ── Toolbar ───────────────────────────────────────────────────────────────
    fn focus_info(&self) -> FocusInfo {
        let mut fi = FocusInfo::default();
        if let Some(doc) = self.focused_doc() {
            fi.has_file = doc.info.is_some();
            fi.annotations_ready = doc.annotations_done && doc.info.is_some();
            fi.annotations_loading = doc.annotations_rx.is_some();
            fi.can_undo = doc.can_undo();
            fi.can_redo = doc.can_redo();
            fi.dirty = doc.dirty;
            fi.eeg = doc.has_eeg();
        }
        fi
    }

    fn show_toolbar(&self, ctx: &egui::Context) -> AppCmd {
        let fi = self.focus_info();
        // "Re-run last" is offered only when the focused document already has a model loaded
        // on an inference pane and a finite file to score.
        #[cfg(feature = "onnx")]
        let infer_ready = self.focused_doc_id().is_some_and(|id| {
            let scoreable = self.documents.iter().find(|d| d.id == id)
                .is_some_and(|d| d.source.is_some() && !d.is_live());
            scoreable && self.tree.tiles.iter().any(|(_, t)|
                matches!(t, Tile::Pane(Pane::Infer(v))
                    if v.doc == id && v.model.is_some() && v.job.is_none()
                        && matches!(v.contract, Some(infer_view::ContractState::Fits(_)))))
        });
        let can_replay = self.focused_doc()
            .is_some_and(|d| d.source.is_some() && !d.is_live());
        crate::ui::toolbar::show(
            ctx,
            &crate::ui::toolbar::ToolbarState {
                has_file: fi.has_file,
                has_dataset: !self.datasets.is_empty(),
                can_replay,
                annotations_ready: fi.annotations_ready,
                annotations_loading: fi.annotations_loading,
                can_undo: fi.can_undo,
                can_redo: fi.can_redo,
                annotate_mode: self.plot_mode == PlotMode::Annotate,
                crop_mode: self.plot_mode == PlotMode::Crop,
                dirty: fi.dirty,
                saving: self.saving.is_some(),
                in_session: self.focused_multi_session().is_some(),
                session_live: self.focused_multi_session().is_some_and(|sid| self.session_is_live(sid)),
                eeg_present: fi.eeg,
                #[cfg(feature = "onnx")]
                infer_ready,
                recent: &self.recent,
                theme_mode: self.theme_mode,
                #[cfg(feature = "updater")]
                update_available: self.updater.toolbar_available_version(),
                #[cfg(feature = "updater")]
                update_checking: self.updater.is_checking(),
            },
        )
    }

    fn apply_toolbar_cmd(&mut self, cmd: AppCmd, ctx: &egui::Context) {
        if cmd.open_file {
            self.open_file();
        }
        if cmd.open_dataset {
            self.open_dataset_dialog();
        }
        if cmd.open_lsl {
            self.show_lsl = true;
            self.resolve_lsl();     // populate the browser on open
        }
        if cmd.start_replay {
            if let Some(id) = self.focused_doc_id() {
                self.start_replay(id, ctx);
            }
        }
        if let Some(idx) = cmd.open_recent {
            if let Some(path) = self.recent.get(idx).cloned() {
                self.open_paths(vec![path]);
            }
        }
        if cmd.toggle_sidebar {
            self.sidebar_collapsed = !self.sidebar_collapsed;
        }
        if cmd.cycle_theme {
            // `sync_theme` (top of `update`) picks up the change and rebuilds the
            // style; persisted on the next `save`.
            self.theme_mode = self.theme_mode.next();
        }
        if cmd.save {
            self.request_export();
        }
        if cmd.save_session {
            self.do_export_session();
        }
        // Explicitly toggling any right-panel tool reveals the tools panel,
        // promotes the newly opened tool to the top, and collapses all others.
        use crate::ui::tools_panel::ToolId;
        if cmd.toggle_info {
            self.toggle_right_tool(ToolId::Info);
        }
        if cmd.open_channel_types {
            self.show_channel_types = !self.show_channel_types;
        }
        if cmd.toggle_annotations {
            self.toggle_right_tool(ToolId::Annotations);
        }
        if cmd.toggle_crops {
            self.toggle_right_tool(ToolId::Crops);
        }
        if cmd.toggle_filters {
            self.toggle_right_tool(ToolId::Filters);
        }
        if cmd.toggle_montage {
            self.toggle_right_tool(ToolId::Montage);
        }
        if cmd.toggle_badchannels {
            self.toggle_right_tool(ToolId::BadChannels);
        }
        if cmd.toggle_preprocess {
            self.toggle_right_tool(ToolId::Preprocess);
        }
        // The scalp / µV analyses need a scalp-EEG channel; the toolbar disables the
        // menu items without one, and this guard makes the invariant hold for any other
        // trigger too.
        let eeg = self.focused_doc().is_some_and(|d| d.has_eeg());
        if cmd.open_topomap && eeg {
            if let Some(id) = self.focused_doc_id() {
                self.add_topo_pane(id);
            }
        }
        if cmd.open_spectrum && eeg {
            if let Some(id) = self.focused_doc_id() {
                self.add_spectrum_pane(id);
            }
        }
        if cmd.open_spectrogram {
            if let Some(id) = self.focused_doc_id() {
                self.add_spectrogram_pane(id);
            }
        }
        if cmd.open_erp {
            if let Some(id) = self.focused_doc_id() {
                self.add_erp_pane(id);
            }
        }
        if cmd.open_ica && eeg {
            if let Some(id) = self.focused_doc_id() {
                self.add_ica_pane(id);
            }
        }
        if cmd.open_bci && eeg {
            if let Some(id) = self.focused_doc_id() {
                self.add_bci_pane(id);
            }
        }
        if cmd.open_recipe {
            self.add_recipe_pane(self.focused_doc_id());
        }
        #[cfg(feature = "onnx")]
        if cmd.open_script {
            self.add_script_pane(self.focused_doc_id());
        }
        #[cfg(feature = "onnx")]
        if cmd.open_infer {
            if let Some(id) = self.focused_doc_id() {
                self.add_infer_pane(id);
            }
        }
        // Toolbar quick actions: open/focus the pane, then hand it a pending action to run on
        // its next frame — where it has the egui context and the document it needs.
        #[cfg(feature = "onnx")]
        if cmd.infer_get_models {
            self.add_model_library_pane(self.focused_doc_id(), ctx);
        }
        #[cfg(feature = "onnx")]
        if cmd.infer_load_model {
            if let Some(id) = self.focused_doc_id() {
                self.add_infer_pane(id);
                if let Some(v) = self.infer_view_mut(id) { v.pending = Some(PendingInfer::PickModel); }
            }
        }
        #[cfg(feature = "onnx")]
        if cmd.infer_rerun {
            if let Some(id) = self.focused_doc_id() {
                self.add_infer_pane(id);
                if let Some(v) = self.infer_view_mut(id) { v.pending = Some(PendingInfer::Run); }
            }
        }
        #[cfg(feature = "onnx")]
        if cmd.infer_batch {
            let model = self.focused_doc_id()
                .and_then(|id| self.infer_view_mut(id))
                .and_then(|v| v.model.as_ref().map(|m| m.path.clone()));
            self.add_batch_infer_pane(model, None);
        }
        #[cfg(not(feature = "onnx"))]
        if cmd.open_models_preview {
            self.open_models_preview(self.focused_doc_id(), None);
        }
        #[cfg(not(feature = "onnx"))]
        if cmd.open_script_preview {
            self.open_script_preview(self.focused_doc_id());
        }
        if cmd.open_shortcuts {
            self.show_shortcuts = !self.show_shortcuts;
        }
        #[cfg(feature = "updater")]
        if cmd.open_updates {
            self.updater.show_modal = true;
            if matches!(self.updater.status, update_ui::UpdateUiStatus::Idle) {
                self.updater.start_check(ctx, true);
            }
        }
        if cmd.toggle_edit_mode {
            self.plot_mode = if self.plot_mode == PlotMode::Annotate {
                PlotMode::Normal
            } else {
                PlotMode::Annotate
            };
            self.ann_drag = None;
            self.crop_pending = None;
        }
        if cmd.toggle_crop_mode {
            self.plot_mode = if self.plot_mode == PlotMode::Crop {
                PlotMode::Normal
            } else {
                PlotMode::Crop
            };
            self.ann_drag = None;
            self.crop_pending = None;
        }
        if cmd.undo || cmd.redo {
            self.ann_buf_for = None;
            self.crop_buf_for = None;
        }
        if cmd.undo {
            if let Some(d) = self.focused_doc_mut() {
                d.undo();
            }
        }
        if cmd.redo {
            if let Some(d) = self.focused_doc_mut() {
                d.redo();
            }
        }
    }

    /// Open or focus a section in the right tools panel: promotes it to the top,
    /// expands it to full height, and collapses every other section.  Clicking an
    /// already-active top section closes it.
    fn toggle_right_tool(&mut self, id: crate::ui::tools_panel::ToolId) {
        use crate::ui::tools_panel::ToolId;
        let flag = match id {
            ToolId::Info        => &mut self.show_info,
            ToolId::Asr         => &mut self.show_asr,
            ToolId::BadChannels => &mut self.show_badchannels,
            ToolId::Montage     => &mut self.show_montage,
            ToolId::Filters     => &mut self.show_filters,
            ToolId::Preprocess  => &mut self.show_preprocess,
            ToolId::Crops       => &mut self.show_crops,
            ToolId::Annotations => &mut self.show_annotations,
        };
        if self.tools_panel_collapsed {
            self.tools_panel_collapsed = false;
            *flag = true;
            self.tool_sections.promote_and_focus(id);
        } else if *flag && self.tool_sections.is_open(id) {
            *flag = false;
        } else {
            *flag = true;
            self.tool_sections.promote_and_focus(id);
        }
    }

    // ── Left inspector panel ──────────────────────────────────────────────────
    /// Build the Processing-section rows for the focused document: each feature's
    /// applied state and a one-line status summary.  Empty when no file is
    /// focused, which hides the section entirely.
    fn processing_rows(&self) -> Vec<side_panel::ProcessingRow> {
        use egui_phosphor::regular as icon;
        use side_panel::{ProcessingRow, ProcessingTool};
        let Some(doc) = self.focused_doc().filter(|d| d.info.is_some()) else {
            return Vec::new();
        };
        let e = &doc.edits;

        // Filters — the enabled filters' short labels, joined (plus ZapLine-plus if enabled).
        let mut filt: Vec<String> = e.filters.iter().filter(|f| f.enabled)
            .map(|f| filter_label(f.kind)).collect();
        if let Some(z) = e.zapline.filter(|z| z.enabled) {
            filt.push(format!("ZapLine {:.0} Hz", z.line_hz));
        }
        let filters = ProcessingRow {
            tool: ProcessingTool::Filters, icon: icon::WAVE_SINE, name: "Filters",
            active: !filt.is_empty(),
            summary: if filt.is_empty() { "Off".into() } else { filt.join(" · ") },
        };

        // Montage.
        let (m_active, m_sum) = match &e.montage {
            None => (false, "Off".to_string()),
            Some(crate::montage::MontageSpec::Average) => (true, "CAR".into()),
            Some(crate::montage::MontageSpec::Reference { refs }) =>
                (!refs.is_empty(), format!("Re-ref ({})", refs.len())),
            Some(crate::montage::MontageSpec::Bipolar { pairs }) =>
                (!pairs.is_empty(), format!("Bipolar ({})", pairs.len())),
            Some(crate::montage::MontageSpec::Csd { .. }) =>
                (true, "CSD".into()),
        };
        let montage = ProcessingRow {
            tool: ProcessingTool::Montage, icon: icon::ARROWS_MERGE, name: "Montage",
            active: m_active, summary: m_sum,
        };

        // Bad channels (spline interpolation).
        let n_bad = e.interp.as_ref().map_or(0, |s| s.bad.len());
        let badchans = ProcessingRow {
            tool: ProcessingTool::BadChannels, icon: icon::WRENCH, name: "Bad channels",
            active: n_bad > 0,
            summary: if n_bad == 0 { "Off".into() } else { format!("{n_bad} bad") },
        };

        // ASR (artifact subspace reconstruction) — the working-signal cleaner.
        let (asr_on, asr_sum) = match &e.asr {
            Some(s) if s.enabled => {
                let tag = match s.metric {
                    crate::asr::AsrMetric::Euclidean  => "cutoff",
                    crate::asr::AsrMetric::Riemannian => "rASR",
                };
                (true, format!("{tag} {:.0}", s.cutoff))
            }
            _ => (false, "Off".to_string()),
        };
        let asr = ProcessingRow {
            tool: ProcessingTool::Asr, icon: icon::BROOM, name: "ASR clean",
            active: asr_on, summary: asr_sum,
        };

        // Preprocess (detrend / resample / normalize, applied on export).
        let mut pp = Vec::new();
        match e.preprocess.detrend {
            crate::dsp::DetrendMode::Off    => {}
            crate::dsp::DetrendMode::Mean   => pp.push("detrend-mean".to_string()),
            crate::dsp::DetrendMode::Median => pp.push("detrend-median".to_string()),
            crate::dsp::DetrendMode::Linear => pp.push("detrend".to_string()),
        }
        if let Some(hz) = e.preprocess.resample_hz { pp.push(format!("{} Hz", fmt_hz(hz as f64))); }
        match e.preprocess.normalize {
            crate::io::Normalize::Off    => {}
            crate::io::Normalize::Robust => pp.push("robust-norm".to_string()),
            crate::io::Normalize::ZScore => pp.push("z-scored".to_string()),
        }
        let preprocess = ProcessingRow {
            tool: ProcessingTool::Preprocess, icon: icon::SLIDERS, name: "Export prep",
            active: !pp.is_empty(),
            summary: if pp.is_empty() { "Off".into() } else { pp.join(" · ") },
        };

        // Crop regions (kept spans exported).
        let n_crop = e.crops.len();
        let crops = ProcessingRow {
            tool: ProcessingTool::Crops, icon: icon::CROP, name: "Crop regions",
            active: n_crop > 0,
            summary: if n_crop == 0 { "Off".into() }
                     else { format!("{n_crop} region{}", if n_crop == 1 { "" } else { "s" }) },
        };

        // True DSP execution order: raw → ASR → Bad channels → Montage → Filters → Export prep → Crops.
        vec![asr, badchans, montage, filters, preprocess, crops]
    }

    fn show_inspector(&mut self, ctx: &egui::Context) {
        // Section state is Copy, passed by value so the data borrows below don't
        // conflict with mutating `self.sections`.
        let mut sections = self.sections;

        let active = self
            .focused_doc_id()
            .and_then(|id| self.documents.iter().position(|d| d.id == id))
            .unwrap_or(usize::MAX);

        // Source channel names & plot scroll of the focused document (falling
        // back to an open Plot pane of the same doc, or its source channel
        // names, so `CHANNELS` stays populated when an analysis pane is focused).
        let doc_plot_view = self.focused_view().or_else(|| {
            let doc_id = self.focused_doc_id()?;
            self.tree.tiles.tiles().find_map(|t| match t {
                egui_tiles::Tile::Pane(Pane::Plot(v)) if v.doc == doc_id => Some(v),
                _ => None,
            })
        });
        let src_names: Vec<String> = doc_plot_view
            .and_then(|v| v.cache.as_deref())
            .map(|c| c.channel_names.clone())
            .or_else(|| {
                self.focused_doc()
                    .and_then(|d| d.source.as_ref())
                    .map(|s| s.channel_names().to_vec())
            })
            .unwrap_or_default();
        let ch_scroll = doc_plot_view.map_or(0, |v| v.ch_scroll);
        let n_vis = doc_plot_view.map_or(MAX_VISIBLE_CH, |v| v.visible_rows());

        // Build the channel-edit rows (name, visible, on_screen) in display order.
        // `on_screen` marks the visible rows currently scrolled into the plot.
        let chan_rows: Vec<(String, bool, bool)> = self
            .focused_doc()
            .map(|doc| {
                let list: Vec<(String, bool)> = match &doc.edits.channels {
                    Some(c) => c.iter().map(|e| (e.name.clone(), e.visible)).collect(),
                    None => src_names.iter().map(|n| (n.clone(), true)).collect(),
                };
                let mut vis_k = 0usize;
                list.into_iter()
                    .map(|(name, visible)| {
                        let on = visible && vis_k >= ch_scroll && vis_k < ch_scroll + n_vis;
                        if visible {
                            vis_k += 1;
                        }
                        (name, visible, on)
                    })
                    .collect()
            })
            .unwrap_or_default();

        // Owned file rows so no `self` borrow is held during `show`.
        let file_rows: Vec<(String, &'static str, String, bool, bool, bool)> = self
            .documents
            .iter()
            .map(|d| {
                let meta = match &d.source {
                    Some(src) => {
                        let n_ch = src.channel_names().len();
                        let fs = src.sfreq();
                        let fs_str = if (fs - fs.round()).abs() < 0.05 {
                            format!("{:.0} Hz", fs.round())
                        } else {
                            format!("{fs:.1} Hz")
                        };
                        let dur = src.duration_s();
                        let dur_str = if d.is_live() {
                            "Live".to_string()
                        } else if dur >= 3600.0 {
                            let h = (dur / 3600.0).floor() as u64;
                            let m = ((dur % 3600.0) / 60.0).floor() as u64;
                            let s = (dur % 60.0).floor() as u64;
                            format!("{h}:{m:02}:{s:02}")
                        } else if dur >= 60.0 {
                            let m = (dur / 60.0).floor() as u64;
                            let s = (dur % 60.0).floor() as u64;
                            format!("{m}:{s:02}")
                        } else {
                            format!("{dur:.1} s")
                        };
                        let n_ev = d.edits.annotations.len();
                        if n_ev > 0 {
                            let unit = if n_ev == 1 { "event" } else { "events" };
                            format!("{n_ch} ch · {fs_str} · {dur_str} · {n_ev} {unit}")
                        } else {
                            format!("{n_ch} ch · {fs_str} · {dur_str}")
                        }
                    }
                    None => String::new(),
                };
                (
                    d.file_name.clone().unwrap_or_else(|| "(unnamed)".into()),
                    // The source's own answer, not the filename's: a stopped live session is
                    // an XDF called whatever the stream was, and an EDF is read by the BDF
                    // reader but is still an EDF.  Empty until the source lands.
                    d.source.as_ref().map_or("", |s| s.format()),
                    meta,
                    d.loading.is_some(),
                    d.error.is_some(),
                    d.dirty,
                )
            })
            .collect();

        // Dataset browser rows (owned, so no `self` borrow is held during `show`).
        // `(dataset_name, subject_count, subject_meta, [(subject_label, rest_label, ext, supported, open)])`.
        let ds_owned: Vec<(
            String,
            usize,
            std::collections::HashMap<String, String>,
            Vec<(String, String, String, bool, bool)>,
        )> = self
            .datasets
            .iter()
            .map(|ds| {
                let mut subjects = std::collections::HashSet::new();
                let recs: Vec<_> = ds
                    .recordings
                    .iter()
                    .map(|r| {
                        let sub = r.entities.sub.as_deref()
                            .map(|s| format!("sub-{s}"))
                            .unwrap_or_else(|| "(no subject)".into());
                        subjects.insert(sub.clone());
                        let open = self.documents.iter()
                            .any(|d| d.is_whole_file(&r.path));
                        (sub, rest_label(&r.entities), r.ext().to_string(), r.is_supported(), open)
                    })
                    .collect();
                let subject_meta: std::collections::HashMap<String, String> = ds
                    .participants_meta
                    .iter()
                    .filter_map(|(sub, cols)| {
                        let mut pairs: Vec<(&str, &str)> = cols
                            .iter()
                            .filter(|(_, v)| !v.is_empty() && !v.eq_ignore_ascii_case("n/a"))
                            .map(|(k, v)| (k.as_str(), v.as_str()))
                            .collect();
                        pairs.sort_by(|a, b| a.0.cmp(b.0));
                        if pairs.is_empty() {
                            None
                        } else {
                            let summary = pairs
                                .into_iter()
                                .map(|(k, v)| format!("{k}: {v}"))
                                .collect::<Vec<_>>()
                                .join(" · ");
                            Some((sub.clone(), summary))
                        }
                    })
                    .collect();
                (ds.name.clone(), subjects.len(), subject_meta, recs)
            })
            .collect();
        let rec_views: Vec<Vec<side_panel::RecordingRow>> = ds_owned
            .iter()
            .map(|(_, _, _, recs)| {
                recs.iter()
                    .map(|(sub, label, ext, supported, open)| side_panel::RecordingRow {
                        sub,
                        label,
                        ext,
                        supported: *supported,
                        open: *open,
                    })
                    .collect()
            })
            .collect();

        // Processing feature rows (owned; empty when no file is focused).
        let processing = self.processing_rows();

        let res = {
            let files: Vec<side_panel::FileEntry> = file_rows
                .iter()
                .map(|(name, format, meta, loading, failed, dirty)| side_panel::FileEntry {
                    name,
                    format,
                    meta,
                    loading: *loading,
                    failed: *failed,
                    dirty: *dirty,
                })
                .collect();
            let datasets: Vec<side_panel::DatasetView> = ds_owned
                .iter()
                .zip(&rec_views)
                .map(|((name, subject_count, subject_meta, _), rows)| side_panel::DatasetView {
                    name,
                    subject_count: *subject_count,
                    subject_meta,
                    recordings: rows,
                })
                .collect();
            let channels: Vec<side_panel::ChannelRow> = chan_rows
                .iter()
                .map(|(name, visible, on_screen)| side_panel::ChannelRow {
                    name,
                    visible: *visible,
                    on_screen: *on_screen,
                })
                .collect();
            let data = side_panel::SidePanelData {
                files: &files,
                active_file: active,
                channels: &channels,
                channel_edit: self.ch_edit_idx,
                datasets: &datasets,
                processing: &processing,
            };
            let mut bufs = side_panel::PanelBuffers {
                ch_name: &mut self.ch_edit_buf,
                ch_focus: self.ch_edit_focus,
            };
            side_panel::show(ctx, &data, &mut sections, &mut bufs)
        };
        self.sections = sections;
        self.ch_edit_focus = false;

        // ── Processing ────────────────────────────────────────────────────────
        // Clicking any row promotes that tool to the top of the right panel,
        // expands it to full height, and collapses every other section (or
        // closes it if it was already the active expanded tool).
        if let Some(tool) = res.toggle_processing {
            use crate::ui::tools_panel::ToolId;
            use side_panel::ProcessingTool as P;
            let id = match tool {
                P::Filters     => ToolId::Filters,
                P::Montage     => ToolId::Montage,
                P::BadChannels => ToolId::BadChannels,
                P::Asr         => ToolId::Asr,
                P::Preprocess  => ToolId::Preprocess,
                P::Crops       => ToolId::Crops,
            };
            self.toggle_right_tool(id);
        }

        // ── Datasets ──────────────────────────────────────────────────────────
        if let Some((di, ri)) = res.open_recording {
            self.open_recording(di, ri);
        }
        if let Some(di) = res.dataset_close {
            if di < self.datasets.len() {
                self.datasets.remove(di);
            }
        }
        if let Some(di) = res.run_recipe_on {
            self.open_batch_dialog(di);
        }
        #[cfg(feature = "onnx")]
        if let Some(di) = res.batch_infer_on {
            if let Some(ds) = self.datasets.get(di) {
                let root = ds.root.clone();
                let model = self.focused_doc_id()
                    .and_then(|id| self.infer_view_mut(id))
                    .and_then(|v| v.model.as_ref().map(|m| m.path.clone()));
                self.add_batch_infer_pane(model, Some(root));
            }
        }
        #[cfg(not(feature = "onnx"))]
        if let Some(di) = res.batch_preview_on {
            self.open_models_preview(self.focused_doc_id(), Some(di));
        }

        // ── Files ─────────────────────────────────────────────────────────────
        if let Some(i) = res.file_activate {
            if let Some(id) = self.documents.get(i).map(|d| d.id) {
                self.focus_or_open_doc(id);
            }
        }
        if let Some(i) = res.file_new_pane {
            // Force a second view even if one already exists (drag the new tab to
            // split it alongside the original).
            if let Some(id) = self.documents.get(i).map(|d| d.id) {
                self.add_pane(id);
            }
        }
        if let Some(i) = res.file_close {
            if let Some(id) = self.documents.get(i).map(|d| d.id) {
                self.close_document(id);
            }
        }

        // ── Channels (undoable; init the edit list on first change) ───────────
        if let Some(i) = res.channel_toggle {
            if let Some(doc) = self.focused_doc_mut() {
                doc.commit(|e| {
                    e.ensure_channels(&src_names);
                    e.toggle_channel(i);
                });
            }
        }
        if let Some(visible) = res.channel_set_all {
            if let Some(doc) = self.focused_doc_mut() {
                doc.commit(|e| {
                    e.ensure_channels(&src_names);
                    e.set_all_channels_visible(visible);
                });
            }
        }
        if let Some((from, to)) = res.channel_reorder {
            if let Some(doc) = self.focused_doc_mut() {
                doc.commit(|e| {
                    e.ensure_channels(&src_names);
                    e.reorder_channel(from, to);
                });
            }
        }
        if let Some(i) = res.channel_jump {
            // Scroll the plot so this channel (if visible) is at the top.
            let i = i.min(chan_rows.len());
            let visible_total = chan_rows.iter().filter(|r| r.1).count();
            let vis_index = chan_rows[..i].iter().filter(|r| r.1).count();
            if chan_rows.get(i).is_some_and(|r| r.1) {
                let n_vis = self.focused_view().map_or(MAX_VISIBLE_CH, |v| v.visible_rows());
                let max = visible_total.saturating_sub(n_vis);
                if let Some(view) = self.focused_view_mut() {
                    view.ch_scroll = vis_index.min(max);
                    view.ch_scroll_f = view.ch_scroll as f64;
                }
            }
        }
        if let Some(i) = res.channel_begin_rename {
            self.ch_edit_idx = Some(i);
            self.ch_edit_buf = chan_rows.get(i).map(|r| r.0.clone()).unwrap_or_default();
            self.ch_edit_focus = true;
        }
        if let Some((i, name)) = res.channel_commit_rename {
            let changed = chan_rows.get(i).is_some_and(|r| r.0 != name);
            if changed {
                if let Some(doc) = self.focused_doc_mut() {
                    doc.commit(|e| {
                        e.ensure_channels(&src_names);
                        e.set_channel_name(i, name);
                    });
                }
            }
            self.ch_edit_idx = None;
        }
    }

    // ── Central tiling area ───────────────────────────────────────────────────
    fn show_plots(&mut self, ctx: &egui::Context) {
        if self.tree.is_empty() {
            let mut want_open = false;
            let mut want_dataset = false;
            let mut want_lsl = false;
            #[cfg(feature = "onnx")]
            let mut want_script = false;
            #[cfg(not(feature = "onnx"))]
            let mut want_script_preview = false;
            let mut want_models = false;
            let mut want_recent: Option<usize> = None;
            let recent_snapshot: Vec<std::path::PathBuf> = self.recent.iter().take(5).cloned().collect();

            egui::CentralPanel::default().show(ctx, |ui| {
                use crate::ui::theme;
                use egui_phosphor::regular as icon;

                let avail = ui.available_rect_before_wrap();
                let card_w = (avail.width() - 48.0).clamp(320.0, 520.0);
                // Estimate total block height so it sits calmly centered (slightly above
                // geometric center for optical balance on tall displays).
                let recent_h = if recent_snapshot.is_empty() {
                    0.0
                } else {
                    34.0 + recent_snapshot.len() as f32 * 30.0
                };
                let n_cards = 5.0;
                let block_h = 68.0 + n_cards * 64.0 + (n_cards - 1.0) * 10.0 + recent_h;
                let top_y = (avail.top() + (avail.height() - block_h) * 0.44).max(avail.top() + 24.0);
                let left_x = avail.center().x - card_w * 0.5;

                let content_rect = egui::Rect::from_min_size(
                    egui::pos2(left_x, top_y),
                    egui::vec2(card_w, (avail.bottom() - top_y - 16.0).max(200.0)),
                );

                ui.allocate_new_ui(egui::UiBuilder::new().max_rect(content_rect), |ui| {
                    ui.set_width(card_w);

                    // ── Header ────────────────────────────────────────────────
                    ui.horizontal(|ui| {
                        if let Some(tex) = crate::ui::window_icon::brand_mark_texture(ctx, theme::is_dark()) {
                            ui.image((tex.id(), egui::vec2(28.0, 28.0)));
                            ui.add_space(4.0);
                        }
                        ui.label(
                            egui::RichText::new("Phasic")
                                .size(22.0)
                                .strong()
                                .color(theme::text_primary()),
                        );
                        ui.add_space(4.0);
                        theme::chip_badge(ui, concat!("v", env!("CARGO_PKG_VERSION")), theme::text_muted());
                    });
                    ui.add_space(2.0);
                    ui.label(
                        egui::RichText::new("Biosignal & EEG viewer and analysis workbench")
                            .size(13.0)
                            .color(theme::text_muted()),
                    );
                    ui.add_space(18.0);

                    // Helper for a clean, theme-aware clickable action card.
                    let action_card = |ui: &mut egui::Ui,
                                       id_salt: &str,
                                       glyph: &str,
                                       title: &str,
                                       subtitle: &str,
                                       primary: bool,
                                       badge: Option<&str>|
                     -> bool {
                        let (rect, resp) = ui.allocate_exact_size(
                            egui::vec2(card_w, 58.0),
                            egui::Sense::click(),
                        );
                        let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
                        let hovered = resp.hovered();

                        let fill = if hovered {
                            theme::control_hover()
                        } else {
                            theme::panel()
                        };
                        let stroke_col = if hovered {
                            theme::accent()
                        } else if primary {
                            theme::border_strong()
                        } else {
                            theme::border()
                        };

                        let p = ui.painter();
                        p.rect(
                            rect,
                            6.0,
                            fill,
                            egui::Stroke::new(1.0, stroke_col),
                        );

                        // Left icon badge
                        let badge_rect = egui::Rect::from_center_size(
                            egui::pos2(rect.left() + 28.0, rect.center().y),
                            egui::vec2(34.0, 34.0),
                        );
                        let (badge_fill, icon_col) = if primary {
                            (theme::accent(), theme::on_accent())
                        } else {
                            (theme::accent_weak(), theme::accent())
                        };
                        p.rect_filled(badge_rect, 5.0, badge_fill);
                        p.text(
                            badge_rect.center(),
                            egui::Align2::CENTER_CENTER,
                            glyph,
                            egui::FontId::proportional(17.0),
                            icon_col,
                        );

                        // Title + optional PRO feature tag + clipped subtitle
                        let text_x = badge_rect.right() + 14.0;
                        let title_y = rect.center().y - 9.0;
                        let title_galley = p.layout_no_wrap(
                            title.to_owned(),
                            egui::FontId::proportional(13.5),
                            theme::text_primary(),
                        );
                        let title_w = title_galley.size().x;
                        p.galley(
                            egui::pos2(text_x, title_y - title_galley.size().y * 0.5),
                            title_galley,
                            theme::text_primary(),
                        );

                        if let Some(tag) = badge {
                            let tag_galley = p.layout_no_wrap(
                                tag.to_owned(),
                                theme::num_font(9.5),
                                theme::accent(),
                            );
                            let pad = egui::vec2(6.0, 2.0);
                            let tag_size = tag_galley.size() + pad * 2.0;
                            let tag_x = text_x + title_w + 8.0;
                            if tag_x + tag_size.x < rect.right() - 24.0 {
                                let tag_rect = egui::Rect::from_min_size(
                                    egui::pos2(tag_x, title_y - tag_size.y * 0.5),
                                    tag_size,
                                );
                                p.rect(
                                    tag_rect,
                                    3.5,
                                    theme::accent().gamma_multiply(0.14),
                                    egui::Stroke::new(0.9, theme::accent().gamma_multiply(0.45)),
                                );
                                p.galley(tag_rect.min + pad, tag_galley, theme::accent());
                            }
                        }

                        let sub_clip = egui::Rect::from_min_max(
                            egui::pos2(text_x, rect.center().y),
                            egui::pos2((rect.right() - 28.0).max(text_x + 20.0), rect.bottom() - 4.0),
                        );
                        p.with_clip_rect(sub_clip).text(
                            egui::pos2(text_x, rect.center().y + 10.0),
                            egui::Align2::LEFT_CENTER,
                            subtitle,
                            egui::FontId::proportional(11.5),
                            theme::text_muted(),
                        );

                        // Subtle right chevron on hover
                        if hovered {
                            p.text(
                                egui::pos2(rect.right() - 16.0, rect.center().y),
                                egui::Align2::RIGHT_CENTER,
                                icon::CARET_RIGHT,
                                egui::FontId::proportional(13.0),
                                theme::accent(),
                            );
                        }

                        let _ = id_salt;
                        resp.clicked()
                    };

                    if action_card(
                        ui,
                        "welcome_open",
                        icon::FOLDER_OPEN,
                        "Open Recording…",
                        "EDF, BDF, XDF, or BrainVision (.vhdr) — or drag & drop a file anywhere",
                        true,
                        None,
                    ) {
                        want_open = true;
                    }
                    ui.add_space(10.0);

                    if action_card(
                        ui,
                        "welcome_bids",
                        icon::FOLDERS,
                        "Open BIDS Dataset…",
                        "Browse subjects, sessions, and runs from a BIDS folder",
                        false,
                        None,
                    ) {
                        want_dataset = true;
                    }
                    ui.add_space(10.0);

                    if action_card(
                        ui,
                        "welcome_lsl",
                        icon::BROADCAST,
                        "Connect Live Stream (LSL)",
                        "Stream and record real-time EEG or biosignals via Lab Streaming Layer",
                        false,
                        None,
                    ) {
                        want_lsl = true;
                    }
                    #[cfg(feature = "onnx")]
                    {
                        ui.add_space(10.0);
                        if action_card(
                            ui,
                            "welcome_models",
                            icon::CPU,
                            "Manage / Get Models…",
                            "Install, import, or manage local ONNX biosignal models",
                            false,
                            None,
                        ) {
                            want_models = true;
                        }
                    }
                    #[cfg(not(feature = "onnx"))]
                    {
                        ui.add_space(10.0);
                        if action_card(
                            ui,
                            "welcome_models_preview",
                            icon::CPU,
                            "AI Models & Inference",
                            "Check compatibility with BIOT, CBraMod, LaBraM, SleepFM & Universal Brain",
                            false,
                            Some("PRO"),
                        ) {
                            want_models = true;
                        }
                        ui.add_space(10.0);
                        if action_card(
                            ui,
                            "welcome_script_preview",
                            icon::CODE,
                            "Python Scripting Workbench",
                            "Zero-copy Python scripting, custom loaders, and live plot overlays",
                            false,
                            Some("PRO"),
                        ) {
                            want_script_preview = true;
                        }
                    }
                    #[cfg(feature = "onnx")]
                    {
                        ui.add_space(10.0);
                        if action_card(
                            ui,
                            "welcome_script",
                            icon::CODE,
                            "Open Python Script…",
                            "Load, preprocess, annotate, or score signals with an out-of-process Python script",
                            false,
                            None,
                        ) {
                            want_script = true;
                        }
                    }

                    // ── Recent files (shown when history exists) ──────────────
                    if !recent_snapshot.is_empty() {
                        ui.add_space(20.0);
                        ui.label(
                            egui::RichText::new("RECENT")
                                .size(theme::text::SMALL)
                                .color(theme::text_faint()),
                        );
                        ui.add_space(4.0);

                        for (idx, path) in recent_snapshot.iter().enumerate() {
                            let (row_rect, resp) = ui.allocate_exact_size(
                                egui::vec2(card_w, 28.0),
                                egui::Sense::click(),
                            );
                            let resp = resp
                                .on_hover_cursor(egui::CursorIcon::PointingHand)
                                .on_hover_text(path.display().to_string());
                            if resp.hovered() {
                                ui.painter().rect_filled(
                                    row_rect,
                                    4.0,
                                    theme::panel(),
                                );
                            }
                            let fname = path
                                .file_name()
                                .and_then(|n| n.to_str())
                                .unwrap_or("?");
                            let parent = path
                                .parent()
                                .map(|p| p.display().to_string())
                                .unwrap_or_default();
                            let p = ui.painter();
                            let left_galley = p.layout_no_wrap(
                                format!("{}  {fname}", icon::FILE),
                                egui::FontId::proportional(12.5),
                                if resp.hovered() {
                                    theme::accent()
                                } else {
                                    theme::text_primary()
                                },
                            );
                            let left_w = left_galley.size().x;
                            p.galley(
                                egui::pos2(
                                    row_rect.left() + 8.0,
                                    row_rect.center().y - left_galley.size().y * 0.5,
                                ),
                                left_galley,
                                theme::text_primary(),
                            );
                            // Right-aligned parent path clipped cleanly so it never collides.
                            let max_parent_w = (card_w - left_w - 32.0).max(0.0);
                            if !parent.is_empty() && max_parent_w > 40.0 {
                                let clip = egui::Rect::from_min_max(
                                    egui::pos2(row_rect.right() - max_parent_w - 8.0, row_rect.top()),
                                    egui::pos2(row_rect.right() - 8.0, row_rect.bottom()),
                                );
                                p.with_clip_rect(clip).text(
                                    egui::pos2(row_rect.right() - 8.0, row_rect.center().y),
                                    egui::Align2::RIGHT_CENTER,
                                    parent,
                                    egui::FontId::proportional(theme::text::SMALL),
                                    theme::text_faint(),
                                );
                            }
                            if resp.clicked() {
                                want_recent = Some(idx);
                            }
                        }
                    }
                });
            });

            if want_open {
                self.open_file();
            }
            if want_dataset {
                self.open_dataset_dialog();
            }
            if want_lsl {
                self.show_lsl = true;
                self.resolve_lsl();
            }
            #[cfg(feature = "onnx")]
            if want_models {
                self.add_model_library_pane(None, ctx);
            }
            #[cfg(not(feature = "onnx"))]
            if want_models {
                self.open_models_preview(None, None);
            }
            #[cfg(feature = "onnx")]
            if want_script {
                self.add_script_pane(None);
            }
            #[cfg(not(feature = "onnx"))]
            if want_script_preview {
                self.open_script_preview(None);
            }
            if let Some(idx) = want_recent {
                if let Some(path) = self.recent.get(idx).cloned() {
                    self.open_paths(vec![path]);
                }
            }
            return;
        }

        let analysis_inputs = self.build_analysis_inputs();
        let mut recipe_meta: Option<(Option<DocId>, panes::RecipeMeta)> = None;
        let mut recipe_prev: Option<crate::recipe::Recipe> = None;
        let mut recipe_wholesale = false;
        let datasets_info: Vec<(usize, String)> = self.datasets.iter().enumerate()
            .map(|(i, d)| (i, d.name.clone()))
            .collect();
        #[cfg(not(feature = "onnx"))]
        let bids_summaries: Vec<models_preview::BidsSummary> = self.datasets.iter()
            .map(|d| {
                let subjects = d
                    .recordings
                    .iter()
                    .filter_map(|r| r.entities.sub.as_deref())
                    .collect::<std::collections::HashSet<_>>()
                    .len();
                models_preview::BidsSummary {
                    name:       d.name.clone(),
                    subjects,
                    recordings: d.recordings.iter().filter(|r| r.is_supported()).count(),
                }
            })
            .collect();
        let (dataset_powerlines, dataset_sfreqs) = self.batch.as_ref()
            .map(|b| (b.summary.powerlines.clone(), b.summary.sfreqs.clone()))
            .unwrap_or_default();
        let mut stop_req: Option<DocId> = None;
        let mut stop_session_req: Option<SessionId> = None;
        let mut record_toggle_req: Option<SessionId> = None;
        let mut export_png_req: Option<(egui::Rect, String)> = None;
        let mut export_svg_req: Option<(crate::io::svg_export::SvgPlotSpec, String)> = None;
        let mut calibrate_asr_req: Option<DocId> = None;
        let mut open_bci_req: Option<DocId> = None;
        let mut open_annotations_req = false;
        let mut start_replay_req: Option<DocId> = None;
        #[cfg(feature = "onnx")]
        let mut open_model_library_req = false;
        #[cfg(feature = "onnx")]
        let mut use_model_manifest_req: Option<(Option<DocId>, std::path::PathBuf)> = None;
        #[cfg(feature = "onnx")]
        let mut open_infer_recipe_req: Option<(DocId, crate::recipe::Recipe)> = None;
        #[cfg(feature = "onnx")]
        let mut open_batch_infer_req: Option<Option<std::path::PathBuf>> = None;
        #[cfg(feature = "onnx")]
        let mut script_action_req: Option<script_view::ScriptAction> = None;
        let hide_overlay = self.plot_screenshot.is_some();
        // Sessions holding more than one stream — the only ones offered a "Disconnect session".
        let session_multi: std::collections::HashSet<SessionId> = self.live_sessions.iter()
            .filter(|s| s.streams.len() > 1).map(|s| s.id).collect();
        // Active recording durations (seconds) per live session, for the live bar's REC timer.
        let session_rec_s: std::collections::HashMap<SessionId, f64> = self.live_sessions.iter()
            .filter_map(|s| s.rec_started.map(|t| (s.id, t.elapsed().as_secs_f64())))
            .collect();
        let recipe_can_undo = !self.recipe_undo.is_empty();
        let recipe_can_redo = !self.recipe_redo.is_empty();
        let recipe_dirty = self.recipe_dirty;
        {
            let Self {
                tree,
                documents,
                ann_drag,
                ann_active_label,
                ann_stamp_dur,
                crop_pending,
                focused,
                plot_mode,
                recipe,
                wgpu,
                mains_hz,
                ..
            } = self;
            let (mode, wgpu, mains_hz, stamp_dur_s) = (*plot_mode, *wgpu, *mains_hz, ann_stamp_dur.seconds());
            egui::CentralPanel::default().show(ctx, |ui| {
                let mut behavior = panes::PaneBehavior {
                    documents,
                    mode,
                    ann_drag,
                    active_label: ann_active_label.as_str(),
                    stamp_dur_s,
                    crop_pending,
                    analysis: &analysis_inputs,
                    recipe,
                    recipe_meta: &mut recipe_meta,
                    recipe_prev: &mut recipe_prev,
                    recipe_wholesale: &mut recipe_wholesale,
                    recipe_can_undo,
                    recipe_can_redo,
                    recipe_dirty,
                    datasets_info: &datasets_info,
                    dataset_powerlines: &dataset_powerlines,
                    dataset_sfreqs: &dataset_sfreqs,
                    stop_live: &mut stop_req,
                    stop_session: &mut stop_session_req,
                    record_toggle: &mut record_toggle_req,
                    session_multi: &session_multi,
                    session_rec_s: &session_rec_s,
                    export_png: &mut export_png_req,
                    export_svg: &mut export_svg_req,
                    hide_overlay,
                    calibrate_asr: &mut calibrate_asr_req,
                    open_bci: &mut open_bci_req,
                    open_annotations: &mut open_annotations_req,
                    start_replay_doc: &mut start_replay_req,
                    wgpu,
                    mains_hz,
                    #[cfg(feature = "onnx")]
                    open_model_library: &mut open_model_library_req,
                    #[cfg(feature = "onnx")]
                    use_model_manifest: &mut use_model_manifest_req,
                    #[cfg(feature = "onnx")]
                    open_infer_recipe: &mut open_infer_recipe_req,
                    #[cfg(feature = "onnx")]
                    open_batch_infer: &mut open_batch_infer_req,
                    #[cfg(not(feature = "onnx"))]
                    bids_summaries: &bids_summaries,
                    #[cfg(feature = "onnx")]
                    script_action: &mut script_action_req,
                    new_focus: None,
                };
                tree.ui(&mut behavior, ui);
                if let Some(nf) = behavior.new_focus {
                    if *focused != Some(nf) {
                        *behavior.ann_drag = None;
                        *behavior.crop_pending = None;
                    }
                    *focused = Some(nf);
                }
            });
        }
        if let Some(prev) = recipe_prev {
            self.push_recipe_undo(prev);
            if recipe_wholesale {
                self.invalidate_recipe_panes();
            }
        }
        if let Some((doc_id, meta)) = recipe_meta {
            self.handle_recipe_meta(ctx, doc_id, meta);
        }
        #[cfg(feature = "onnx")]
        if open_model_library_req {
            self.add_model_library_pane(self.focused_doc_id(), ctx);
        }
        #[cfg(feature = "onnx")]
        if let Some((pref_doc, manifest_path)) = use_model_manifest_req {
            infer_view::push_recent(&manifest_path);
            let target_doc = pref_doc.or_else(|| self.focused_doc_id()).or_else(|| {
                self.open_file();
                self.focused_doc_id()
            });
            if let Some(id) = target_doc {
                self.add_infer_pane(id);
                if let Some(v) = self.infer_view_mut(id) {
                    infer_view::load_manifest(v, manifest_path);
                }
                ctx.request_repaint();
            }
        }
        #[cfg(feature = "onnx")]
        if let Some((doc_id, recipe)) = open_infer_recipe_req {
            let prev = self.recipe.clone();
            self.push_recipe_undo(prev);
            self.recipe = recipe;
            self.invalidate_recipe_panes();
            self.add_recipe_pane(Some(doc_id));
            ctx.request_repaint();
        }
        #[cfg(feature = "onnx")]
        if let Some(model_path) = open_batch_infer_req {
            self.add_batch_infer_pane(model_path, None);
            ctx.request_repaint();
        }
        #[cfg(feature = "onnx")]
        if let Some(action) = script_action_req {
            match action {
                script_view::ScriptAction::MergeAnnotations { doc_id, anns, replace, label } => {
                    if let Some(doc) = self.documents.iter_mut().find(|d| d.id == doc_id) {
                        let n = anns.len();
                        doc.commit(|e| {
                            if replace {
                                e.replace_annotations(&anns);
                            } else {
                                e.merge_annotations(&anns);
                            }
                        });
                        let verb = if replace { "Replaced with" } else { "Applied" };
                        self.set_notice(format!("{verb} {n} annotation(s) from \"{label}\" (Ctrl+Z to undo)"));
                        ctx.request_repaint();
                    }
                }
                script_view::ScriptAction::OpenDerivedTab {
                    title,
                    data,
                    anns,
                    preds,
                    run_model,
                } => {
                    let meta: Vec<crate::signal::ChannelMeta> = data
                        .channels
                        .iter()
                        .map(|c| {
                            let mut m = crate::signal::ChannelMeta::resolve(
                                &c.name, "", &format!("{:?}", c.kind), &c.unit,
                            );
                            m.kind = c.kind;
                            m
                        })
                        .collect();
                    let baked = crate::io::mem::BakedSource::new(data, anns.clone(), meta);
                    let id = self.next_doc_id;
                    self.next_doc_id += 1;
                    let (tx, rx) = std::sync::mpsc::channel();
                    let _ = tx.send(Ok(LoadMsg::LoadedWithMarkers(Box::new(baked), anns)));
                    let mut new_doc = Document::loading(id, Some(title.clone()), None, rx);
                    new_doc.poll_loader(ctx);
                    if let Some((pred_name, script_path, pred_data, elapsed)) = preds {
                        let n_items = pred_data.len();
                        let presentation = if pred_data.labels.len() == 2 {
                            crate::infer::manifest::Presentation::Detection
                        } else {
                            crate::infer::manifest::Presentation::StateSequence
                        };
                        new_doc.predictions = Some(DocPredictions::new(
                            pred_name,
                            script_path,
                            presentation,
                            new_doc.infer_edit_sig(),
                            pred_data,
                            Vec::new(),
                            elapsed,
                            n_items,
                            None,
                            crate::infer::SignalProvenance::default(),
                            None,
                        ));
                    }
                    self.documents.push(new_doc);
                    self.add_pane_beside_script(id);
                    if let Some(spec) = run_model {
                        if let Some(manifest_path) = resolve_model_spec(&spec) {
                            infer_view::push_recent(&manifest_path);
                            self.add_infer_pane(id);
                            if let Some(v) = self.infer_view_mut(id) {
                                infer_view::load_manifest(v, manifest_path);
                                v.pending = Some(PendingInfer::Run);
                            }
                            let m_name = infer_view::model_display_name_for_spec(&spec)
                                .unwrap_or_else(|| spec.clone());
                            self.set_notice(format!(
                                "Opened \"{title}\" beside script & running {m_name} in Model pane"
                            ));
                        } else {
                            self.set_notice(format!("Opened derived tab \"{title}\" (model \"{spec}\" not found)"));
                        }
                    } else {
                        self.set_notice(format!("Opened derived tab \"{title}\""));
                    }
                    ctx.request_repaint();
                }
                script_view::ScriptAction::ApplyPredictions { doc_id, name, script_path, preds, elapsed } => {
                    if let Some(doc) = self.documents.iter_mut().find(|d| d.id == doc_id) {
                        let n_items = preds.len();
                        let presentation = if preds.labels.len() == 2 {
                            crate::infer::manifest::Presentation::Detection
                        } else {
                            crate::infer::manifest::Presentation::StateSequence
                        };
                        let edit_sig = doc.infer_edit_sig();
                        doc.predictions = Some(DocPredictions::new(
                            name.clone(),
                            script_path,
                            presentation,
                            edit_sig,
                            preds,
                            Vec::new(),
                            elapsed,
                            n_items,
                            None,
                            crate::infer::SignalProvenance::default(),
                            None,
                        ));
                        self.set_notice(format!("Applied {n_items} prediction(s) from \"{name}\""));
                        ctx.request_repaint();
                    }
                }
                script_view::ScriptAction::ClearPredictions { doc_id } => {
                    if let Some(doc) = self.documents.iter_mut().find(|d| d.id == doc_id) {
                        doc.predictions = None;
                        self.set_notice("Cleared prediction lane.".to_string());
                        ctx.request_repaint();
                    }
                }
                script_view::ScriptAction::FlagBadChannels { doc_id, names } => {
                    if let Some(doc) = self.documents.iter_mut().find(|d| d.id == doc_id) {
                        let src_names: Vec<String> = doc
                            .source
                            .as_ref()
                            .map(|s| s.channel_names().to_vec())
                            .unwrap_or_default();
                        let mut matched: Vec<usize> = Vec::new();
                        for want in &names {
                            let w = want.trim();
                            if w.is_empty() {
                                continue;
                            }
                            if let Some(idx) = src_names.iter().position(|n| n.eq_ignore_ascii_case(w)) {
                                if !matched.contains(&idx) {
                                    matched.push(idx);
                                }
                            }
                        }
                        if matched.is_empty() {
                            self.set_notice("No matching channels found to flag as bad.".to_string());
                        } else {
                            let count = matched.len();
                            doc.commit(|e| {
                                let spec = e.interp.get_or_insert_with(|| crate::interp::InterpSpec { bad: Vec::new() });
                                for idx in &matched {
                                    if !spec.bad.contains(idx) {
                                        spec.bad.push(*idx);
                                    }
                                }
                                spec.bad.sort_unstable();
                            });
                            self.set_notice(format!("Flagged {count} bad channel(s) (Ctrl+Z to undo)"));
                            ctx.request_repaint();
                        }
                    }
                }
                script_view::ScriptAction::SeekTo { doc_id, time_s } => {
                    if let Some(doc) = self.documents.iter_mut().find(|d| d.id == doc_id) {
                        doc.seek_request = Some(time_s.max(0.0));
                        ctx.request_repaint();
                    }
                }
                script_view::ScriptAction::RunModel { doc_id, model_spec } => {
                    if let Some(manifest_path) = resolve_model_spec(&model_spec) {
                        infer_view::push_recent(&manifest_path);
                        self.add_infer_pane(doc_id);
                        if let Some(v) = self.infer_view_mut(doc_id) {
                            infer_view::load_manifest(v, manifest_path);
                            v.pending = Some(PendingInfer::Run);
                        }
                        self.set_notice(format!("Running model \"{model_spec}\"…"));
                        ctx.request_repaint();
                    } else {
                        self.set_notice(format!("Model \"{model_spec}\" not found in local library."));
                    }
                }
            }
        }
        if let Some((rect, stem)) = export_png_req {
            self.plot_screenshot = Some((rect, stem, false));
            ctx.request_repaint();
        }
        if let Some((spec, stem)) = export_svg_req {
            if let Some(mut dst) = rfd::FileDialog::new()
                .set_title("Export plot as SVG")
                .set_file_name(format!("{stem}.svg"))
                .add_filter("SVG vector image", &["svg"])
                .save_file()
            {
                if dst.extension().is_none() {
                    dst.set_extension("svg");
                }
                let (tx, rx) = std::sync::mpsc::channel();
                std::thread::spawn(move || {
                    let svg = crate::io::svg_export::render_svg(&spec);
                    let res = match std::fs::write(&dst, svg) {
                        Ok(()) => Ok(Some(dst)),
                        Err(e) => Err(format!("SVG export failed: {e}")),
                    };
                    let _ = tx.send(res);
                });
                self.png_saving.push(rx);
            }
        }
        self.poll_plot_screenshot(ctx);
        if let Some(sid) = record_toggle_req {
            self.toggle_recording(sid);
        }
        if let Some(sid) = stop_session_req {
            self.stop_session(sid);
        }
        if let Some(doc_id) = stop_req {
            if !self.stop_replay(doc_id) {
                self.stop_live(doc_id);
            }
        }
        if let Some(doc_id) = open_bci_req {
            self.add_bci_pane(doc_id);
        }
        if open_annotations_req {
            self.show_annotations = true;
            self.tool_sections.promote_and_focus(crate::ui::tools_panel::ToolId::Annotations);
        }
        if let Some(doc_id) = start_replay_req {
            self.start_replay(doc_id, ctx);
        }
        if let Some(doc_id) = calibrate_asr_req {
            // One button toggles the calibration bracket: start recording the clean
            // reference, or stop it and fit the model + begin cleaning.
            let err = self.documents.iter_mut().find(|d| d.id == doc_id).and_then(|doc| {
                if doc.asr_calib_start.is_some() { doc.stop_live_calibration(ctx).err() }
                else                             { doc.start_live_calibration().err() }
            });
            if let Some(e) = err {
                self.notice = Some((format!("ASR: {e}"), std::time::Instant::now()));
            }
        }
        self.reconcile_focus();
    }

    /// Advance the two-frame clean plot PNG capture and poll background PNG Save As jobs.
    /// Frame 1 hides the floating overlay; frame 2 sends `ViewportCommand::Screenshot`;
    /// when `Event::Screenshot` arrives, crops to the plot rect and writes PNG off-thread.
    fn poll_plot_screenshot(&mut self, ctx: &egui::Context) {
        let shot = ctx.input(|i| {
            i.raw.events.iter().find_map(|e| match e {
                egui::Event::Screenshot { image, .. } => Some(std::sync::Arc::clone(image)),
                _ => None,
            })
        });
        if let Some(image) = shot {
            if let Some((rect, stem, _)) = self.plot_screenshot.take() {
                let ppp = ctx.pixels_per_point();
                let (w_img, h_img) = (image.size[0], image.size[1]);
                let x0 = ((rect.min.x * ppp).round().max(0.0) as usize).min(w_img);
                let y0 = ((rect.min.y * ppp).round().max(0.0) as usize).min(h_img);
                let x1 = ((rect.max.x * ppp).round().max(0.0) as usize).min(w_img);
                let y1 = ((rect.max.y * ppp).round().max(0.0) as usize).min(h_img);
                let cw = x1.saturating_sub(x0);
                let ch = y1.saturating_sub(y0);
                if cw > 0 && ch > 0 {
                    let mut rgba = Vec::with_capacity(cw * ch * 4);
                    for y in y0..y1 {
                        let row = y * w_img;
                        for x in x0..x1 {
                            let c = image.pixels[row + x];
                            rgba.extend_from_slice(&[c.r(), c.g(), c.b(), c.a()]);
                        }
                    }
                    let (tx, rx) = std::sync::mpsc::channel();
                    std::thread::spawn(move || {
                        let chosen = rfd::FileDialog::new()
                            .set_title("Export plot as PNG")
                            .add_filter("PNG image", &["png"])
                            .set_file_name(format!("{stem}_plot.png"))
                            .save_file();
                        let res = match chosen {
                            Some(mut dst) => {
                                if dst.extension().is_none() { dst.set_extension("png"); }
                                match write_png_rgba(&dst, cw as u32, ch as u32, &rgba) {
                                    Ok(()) => Ok(Some(dst)),
                                    Err(e) => Err(format!("PNG export failed: {e}")),
                                }
                            }
                            None => Ok(None),
                        };
                        let _ = tx.send(res);
                    });
                    self.png_saving.push(rx);
                }
            }
        } else if let Some((_, _, armed)) = self.plot_screenshot.as_mut() {
            if !*armed {
                *armed = true;
                ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot);
            }
        }

        let mut i = 0;
        while i < self.png_saving.len() {
            match self.png_saving[i].try_recv() {
                Ok(Ok(Some(dst))) => {
                    self.png_saving.remove(i);
                    let label = dst.file_name().and_then(|n| n.to_str()).unwrap_or("plot.png");
                    self.notice = Some((format!("Saved {label}"), std::time::Instant::now()));
                    ctx.request_repaint();
                }
                Ok(Ok(None)) | Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.png_saving.remove(i);
                }
                Ok(Err(msg)) => {
                    self.png_saving.remove(i);
                    self.notice = Some((msg, std::time::Instant::now()));
                    ctx.request_repaint();
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => { i += 1; }
            }
        }
    }

    /// Keep `focused` pointing at a currently-visible pane.
    fn reconcile_focus(&mut self) {
        let visible = self.tree.active_tiles();
        let ok = self.focused.is_some_and(|t| {
            visible.contains(&t) && matches!(self.tree.tiles.get(t), Some(Tile::Pane(_)))
        });
        if !ok {
            self.focused = visible
                .into_iter()
                .find(|t| matches!(self.tree.tiles.get(*t), Some(Tile::Pane(_))));
        }
    }

    /// Focus an existing pane for `doc_id`, or open a new one if none exists.
    fn focus_or_open_doc(&mut self, doc_id: DocId) {
        // Prefer an existing *plot* pane for this doc (a topomap pane is not what
        // "open / focus this file" means).
        let pane = self.tree.tiles.iter().find_map(|(id, tile)| match tile {
            Tile::Pane(Pane::Plot(v)) if v.doc == doc_id => Some(*id),
            _ => None,
        });
        if let Some(tid) = pane {
            self.focused = Some(tid);
            self.tree.make_active(|t, _| t == tid);
        } else {
            self.add_pane(doc_id);
        }
    }

    /// Gather the per-frame value source for every analysis pane (topomap /
    /// spectrum): for each document shown by one, a plot view of the same document
    /// supplies the cache (best available resolution), sampled at its
    /// hovered/centre time.  Empty when there are no analysis panes.
    fn build_analysis_inputs(&self) -> std::collections::HashMap<DocId, panes::AnalysisInput> {
        let mut out = std::collections::HashMap::new();
        let wanted: std::collections::HashSet<DocId> = self
            .tree
            .tiles
            .tiles()
            .filter_map(|t| match t {
                Tile::Pane(Pane::Topo(v)) => Some(v.doc),
                Tile::Pane(Pane::Spectrum(v)) => Some(v.doc),
                Tile::Pane(Pane::Bci(v)) => Some(v.doc),
                _ => None,
            })
            .collect();
        if wanted.is_empty() {
            return out;
        }
        for tile in self.tree.tiles.tiles() {
            if let Tile::Pane(Pane::Plot(v)) = tile {
                if !wanted.contains(&v.doc) {
                    continue;
                }
                if let Some(cache) = &v.cache {
                    // Sample at the hovered time if the user is scrubbing this
                    // plot, else the view centre.  A hovered view overrides a
                    // previously-recorded (non-hovered) one for the same document.
                    if v.hover_time.is_some() || !out.contains_key(&v.doc) {
                        let t = v
                            .hover_time
                            .unwrap_or(v.view_x0 + v.view_width * 0.5)
                            .clamp(0.0, cache.duration_s);
                        out.insert(
                            v.doc,
                            panes::AnalysisInput {
                                time: t,
                                cache: cache.clone(),
                            },
                        );
                    }
                }
            }
        }
        out
    }

    // ── Floating modal dialogs ────────────────────────────────────────────────
    fn show_windows(&mut self, ctx: &egui::Context) {
        // Export-error notice (centered, dismissible).
        if self.save_error.is_some() {
            let mut open = true;
            egui::Window::new("Export failed")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
                .open(&mut open)
                .show(ctx, |ui| {
                    if let Some(e) = self.save_error.as_deref() {
                        ui.colored_label(crate::ui::theme::error(), e);
                    }
                });
            if !open {
                self.save_error = None;
            }
        }

        // Pre-export summary & format confirmation modal.
        if self.export_dialog.is_some() {
            self.show_export_window(ctx);
        }

        // Keyboard shortcuts reference modal (`?` / `F1`).
        if self.show_shortcuts {
            self.show_shortcuts_window(ctx);
        }

        // In-app signed Updates modal.
        #[cfg(feature = "updater")]
        if self.updater.show_modal {
            let blockers = self.update_session_blockers();
            let act = update_ui::render_modal(ctx, &mut self.updater, &blockers);
            if act == update_ui::UpdateUiAction::QuitAndRelaunch {
                self.updater.shutdown();
                #[cfg(feature = "onnx")]
                {
                    model_install::shutdown_active_job();
                    crate::script::shutdown_active_scripts();
                }
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
        }

        // Batch-run dialog (config → progress).
        if self.batch.is_some() {
            self.show_batch_window(ctx);
        }

        // LSL live-stream connect browser.
        if self.show_lsl {
            self.show_lsl_window(ctx);
        }

        // XDF stream picker: which of a scanned file's streams to open.
        self.show_xdf_window(ctx);

        // Poll background Model Library jobs even when the Models tab is not active.
        #[cfg(feature = "onnx")]
        model_library::poll_background(ctx);

        // Channel-types editor (manual kind/unit overrides).
        if self.show_channel_types {
            self.show_channel_types_window(ctx);
        }
    }

    /// Pre-export confirmation modal: lets the user review active processing stages,
    /// channel count, sample rate, crop mode, and pick an output format before the
    /// OS save dialog opens.
    fn show_export_window(&mut self, ctx: &egui::Context) {
        use crate::ui::theme::{self, UiExt};
        use egui_phosphor::regular as icon;

        let Some(dlg) = self.export_dialog.as_ref() else { return };
        let doc_id = dlg.doc_id;
        let Some(doc) = self.documents.iter().find(|d| d.id == doc_id) else {
            self.export_dialog = None;
            return;
        };
        let Some(src) = doc.source.as_ref() else {
            self.export_dialog = None;
            return;
        };

        // Snapshot metadata so we don't hold a borrow on `self.documents` while mutating.
        let file_name = doc.file_name.clone().unwrap_or_else(|| "Untitled".into());
        let src_fmt = src.format().to_string();
        let src_hz = src.sfreq() as f64;
        let dur_s = src.duration_s();
        let total_ch = src.channel_names().len();
        let disp_ch = doc.display_channel_names().len();
        let pp = doc.edits.preprocess;
        let resample_hz = pp.resample_hz;
        let out_hz = resample_hz.map_or(src_hz, |h| h as f64);
        let fmt_hz = |hz: f64| -> String {
            if (hz - hz.round()).abs() < 1e-3 {
                format!("{:.0} Hz", hz.round())
            } else if (hz * 10.0 - (hz * 10.0).round()).abs() < 1e-3 {
                format!("{hz:.1} Hz")
            } else {
                format!("{hz:.2} Hz")
            }
        };
        let fmt_dur = |s: f64| -> String {
            let s = s.max(0.0);
            if s >= 3600.0 {
                let total = s.floor() as u64;
                format!("{}:{:02}:{:02}", total / 3600, (total % 3600) / 60, total % 60)
            } else if s >= 60.0 {
                let m = (s / 60.0).floor() as u64;
                format!("{m}:{:04.1}", s - (m * 60) as f64)
            } else {
                format!("{s:.2} s")
            }
        };
        let scope_tag = |s: crate::dsp::FilterScope| match s {
            crate::dsp::FilterScope::Eeg  => "EEG",
            crate::dsp::FilterScope::Exg  => "ExG",
            crate::dsp::FilterScope::All  => "All",
            crate::dsp::FilterScope::Eog  => "EOG",
            crate::dsp::FilterScope::Emg  => "EMG",
            crate::dsp::FilterScope::Ecg  => "ECG",
            crate::dsp::FilterScope::Resp => "Resp",
        };
        let detrend_lbl = match pp.detrend {
            crate::dsp::DetrendMode::Off    => None,
            crate::dsp::DetrendMode::Mean   => Some(format!("Mean · {}", scope_tag(pp.detrend_scope))),
            crate::dsp::DetrendMode::Median => Some(format!("Median · {}", scope_tag(pp.detrend_scope))),
            crate::dsp::DetrendMode::Linear => Some(format!("Linear · {}", scope_tag(pp.detrend_scope))),
        };
        let norm_lbl = match pp.normalize {
            crate::io::Normalize::Off => "Off".to_string(),
            mode => {
                let m = match mode {
                    crate::io::Normalize::Robust => "Robust",
                    crate::io::Normalize::ZScore => "Z-score",
                    crate::io::Normalize::Off    => unreachable!(),
                };
                let clamp = match pp.normalize_clamp {
                    Some(c) if c.is_finite() && c > 0.0 => format!("±{c:.0}"),
                    _ => "unclamped".to_string(),
                };
                format!("{m} · {} · {clamp}", scope_tag(pp.normalize_scope))
            }
        };
        let anns_io = doc.edits.annotations_io();
        let n_anns = anns_io.len();
        let n_crops = doc.edits.crops.len();
        let raw_ranges: Vec<(f64, f64)> = doc.edits.crops.iter().map(|c| (c.start_s, c.end_s)).collect();
        let merged_ranges = loader::merge_ranges(raw_ranges.clone());
        let raw_kept_s: f64 = raw_ranges.iter().map(|(s, e)| (e - s).max(0.0)).sum();
        let merged_kept_s: f64 = merged_ranges.iter().map(|(s, e)| (e - s).max(0.0)).sum();
        let surviving_anns = if n_crops > 0 && !self.export_per_region {
            loader::remap_annotations_at_rate(&anns_io, &merged_ranges, Some(out_hz))
        } else {
            anns_io.clone()
        };
        let has_duration_anns = surviving_anns.iter().any(|a| a.duration_s > 0.0);
        let ann_str = if n_crops > 0 && !self.export_per_region {
            format!("{} / {n_anns} events (after crop)", surviving_anns.len())
        } else {
            format!("{n_anns} events")
        };

        let cleaning_busy = doc.asr_rx.is_some();
        let mut stages: Vec<String> = Vec::new();
        if doc.edits.zapline.is_some_and(|s| s.enabled) {
            stages.push(if cleaning_busy { "ZapLine (computing…)".into() } else { "ZapLine".into() });
        }
        if doc.edits.asr.is_some_and(|s| s.enabled) {
            stages.push(if cleaning_busy { "ASR (computing…)".into() } else { "ASR".into() });
        }
        if let Some(interp) = doc.edits.interp.as_ref().filter(|s| !s.is_empty()) {
            stages.push(format!("Bad ch ({})", interp.bad.len()));
        }
        if let Some(m) = doc.edits.montage.as_ref() {
            let m_lbl = match m {
                crate::montage::MontageSpec::Average         => "CAR",
                crate::montage::MontageSpec::Csd { .. }      => "CSD",
                crate::montage::MontageSpec::Reference { .. } => "Reference",
                crate::montage::MontageSpec::Bipolar { .. }  => "Bipolar",
            };
            stages.push(m_lbl.into());
        }
        if pp.detrend.is_on() {
            stages.push("Detrend".into());
        }
        let n_flt = doc.edits.filters.iter().filter(|f| f.enabled).count();
        if n_flt > 0 {
            stages.push(if n_flt == 1 { "1 filter".into() } else { format!("{n_flt} filters") });
        }
        if let Some(ica) = doc.edits.ica.as_ref().filter(|s| !s.is_empty()) {
            let active = doc.source.as_ref().is_some_and(|src| {
                let base = doc.compile_display_base(src.channel_names());
                let disp: Vec<String> = base.iter().map(|c| c.name.clone()).collect();
                ica.is_active_for(&disp)
            });
            if active {
                stages.push(format!("ICA ({} rej)", ica.rejected.len()));
            }
        }
        let pipeline_str = if stages.is_empty() {
            "Raw (no active processing)".to_string()
        } else {
            stages.join(" · ")
        };

        let ch_str = if doc.edits.montage.is_some() {
            format!("{disp_ch} ch (montage)")
        } else if disp_ch < total_ch {
            format!("{disp_ch} / {total_ch} ch (visible)")
        } else {
            format!("{total_ch} ch")
        };
        let rate_str = match resample_hz {
            Some(hz) => format!("{} → {}", fmt_hz(src_hz), fmt_hz(hz as f64)),
            None     => fmt_hz(src_hz),
        };
        let range_str = if n_crops == 0 {
            format!("Whole recording ({})", fmt_dur(dur_s))
        } else {
            let noun = if n_crops == 1 { "region" } else { "regions" };
            let overlap = !self.export_per_region && merged_kept_s + 1e-3 < raw_kept_s;
            let kept = if self.export_per_region { raw_kept_s } else { merged_kept_s };
            if overlap {
                format!("{n_crops} {noun} · keep {} (merged)", fmt_dur(kept))
            } else {
                format!("{n_crops} {noun} · keep {}", fmt_dur(kept))
            }
        };

        let mut open = true;
        let mut proceed = false;
        let mut cancel = ctx.input(|i| i.key_pressed(egui::Key::Escape));
        let mut chosen_fmt = self.export_dialog.as_ref().map_or(ExportFormat::Bdf, |d| d.format);

        egui::Window::new("Export recording")
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
            .open(&mut open)
            .show(ctx, |ui| {
                ui.set_min_width(470.0);
                ui.spacing_mut().item_spacing.y = theme::space::MD;

                // Header: filename + source format badge.
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new(&file_name).strong());
                    theme::chip_badge(ui, &src_fmt, theme::text_muted());
                });

                // Format selector.
                ui.horizontal(|ui| {
                    ui.muted_label("Format");
                    let cur = match chosen_fmt {
                        ExportFormat::Bdf         => 0,
                        ExportFormat::Xdf         => 1,
                        ExportFormat::BrainVision => 2,
                    };
                    if let Some(i) = theme::segmented(ui, &["BDF (24-bit)", "XDF (f32)", "BrainVision"], cur) {
                        chosen_fmt = match i {
                            0 => ExportFormat::Bdf,
                            1 => ExportFormat::Xdf,
                            _ => ExportFormat::BrainVision,
                        };
                    }
                });
                let fmt_note = match chosen_fmt {
                    ExportFormat::Bdf =>
                        "24-bit fixed-point — best compatibility with MNE / EEGLAB (EDF exports as BDF)",
                    ExportFormat::Xdf =>
                        "32-bit float — preserves exact floating-point amplitude and timestamps",
                    ExportFormat::BrainVision =>
                        "3-file set (.vhdr / .vmrk / .eeg) — standard for BrainVision & BIDS",
                };
                ui.label(egui::RichText::new(fmt_note).small().color(theme::text_muted()));

                if chosen_fmt == ExportFormat::Xdf && has_duration_anns {
                    ui.label(
                        egui::RichText::new("Note: XDF marker streams store point onsets only — annotation durations are not written.")
                            .small()
                            .color(theme::warn()),
                    );
                }

                // Summary card.
                theme::card(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = theme::space::SM;
                    let row = |ui: &mut egui::Ui, lbl: &str, val: &str, col: egui::Color32| {
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new(lbl).small().color(theme::text_muted()));
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                ui.label(egui::RichText::new(val).small().color(col));
                            });
                        });
                    };
                    row(ui, "Channels", &ch_str, theme::text_primary());
                    row(ui, "Sample rate", &rate_str,
                        if resample_hz.is_some() { theme::accent_active() } else { theme::text_primary() });
                    if let Some(ref d) = detrend_lbl {
                        row(ui, "Detrend", d, theme::accent_active());
                    }
                    row(ui, "Normalize", &norm_lbl,
                        if pp.normalize.is_on() { theme::accent_active() } else { theme::text_primary() });
                    row(ui, "Annotations", &ann_str, theme::text_primary());
                    row(ui, "Time range", &range_str, theme::text_primary());
                    row(ui, "Pipeline", &pipeline_str,
                        if stages.is_empty() { theme::text_muted() } else { theme::accent_active() });
                });

                if cleaning_busy {
                    ui.label(
                        egui::RichText::new("ASR / ZapLine is still computing — wait for it to finish before exporting.")
                            .small()
                            .color(theme::warn()),
                    );
                }

                // Inline crop output mode switch when crop regions exist.
                if n_crops > 0 {
                    ui.horizontal(|ui| {
                        ui.muted_label("Crop output");
                        let cur = if self.export_per_region { 1 } else { 0 };
                        if let Some(i) = theme::segmented(ui, &["Concatenate", "1 file each"], cur) {
                            self.export_per_region = i == 1;
                        }
                    });
                }

                ui.add_space(theme::space::XS);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = theme::space::MD;
                    ui.add_enabled_ui(!cleaning_busy, |ui| {
                        if ui.primary_button(format!("{}  Export…", icon::EXPORT)).clicked() {
                            proceed = true;
                        }
                    });
                    if ui.button("Cancel").clicked() {
                        cancel = true;
                    }
                });
            });

        if let Some(d) = self.export_dialog.as_mut() {
            d.format = chosen_fmt;
        }
        if !open || cancel {
            self.export_dialog = None;
        } else if proceed {
            self.export_dialog = None;
            let mode = if self.export_per_region && n_crops > 0 {
                ExportMode::PerRegion
            } else {
                ExportMode::Single
            };
            self.do_export(mode, chosen_fmt);
        }
    }

    /// The channel-types editor: assign each source channel a kind (and, if the default is
    /// wrong, a unit) for a stream we couldn't infer.  Edits go through `commit`, so they
    /// undo and are baked into the recorded session.  Operates on the focused document.
    fn show_channel_types_window(&mut self, ctx: &egui::Context) {
        use crate::signal::ChannelKind as K;
        use crate::ui::theme;

        // Snapshot what the focused document currently resolves to, so the borrow of
        // `self` is released before we mutate on a click.
        let Some(doc) = self.focused_doc() else { self.show_channel_types = false; return; };
        let doc_id = doc.id;
        let names: Vec<String> = doc.source.as_ref()
            .map(|s| s.channel_names().to_vec())
            .unwrap_or_default();
        let base: Vec<crate::signal::ChannelMeta> = doc.base_channel_meta(&names);
        let eff = doc.edits.effective_meta(&base);
        // Rows: (src, name, resolved-kind, resolved-unit, is-overridden).
        let rows: Vec<(usize, String, K, String, bool)> = base.iter().enumerate().map(|(i, m)| {
            let ov = doc.edits.channel_kind(i);
            (i, m.name.clone(), eff[i].kind, eff[i].unit.clone(), ov.is_some())
        }).collect();
        let any_overridden = rows.iter().any(|(_, _, _, _, ov)| *ov);

        const KINDS: &[(K, &str)] = &[
            (K::Eeg, "EEG"), (K::Eog, "EOG"), (K::Ecg, "ECG"), (K::Emg, "EMG"),
            (K::Accel, "Accel"), (K::Gyro, "Gyro"), (K::Mag, "Mag"),
            (K::Quat, "Quaternion"), (K::Euler, "Euler"),
            (K::Ppg, "PPG"), (K::Eda, "EDA"), (K::Resp, "Resp"),
            (K::Spo2, "SpO₂"), (K::Position, "Position"), (K::Snore, "Snore"), (K::Temp, "Temp"),
            (K::Misc, "Other"),
        ];
        let kind_name = |k: K| KINDS.iter().find(|(kk, _)| *kk == k).map_or("Other", |(_, n)| *n);
        let modality_strip = {
            let mut parts: Vec<String> = Vec::new();
            for (k, label) in KINDS {
                let n = rows.iter().filter(|(_, _, rk, _, _)| rk == k).count();
                if n > 0 {
                    parts.push(format!("{n} {label}"));
                }
            }
            parts.join(" · ")
        };

        let filter_id = egui::Id::new(("ch_types_filter", doc_id));
        let bulk_id   = egui::Id::new(("ch_types_bulk_kind", doc_id));
        let mut filter: String = ctx.data_mut(|d| d.get_temp(filter_id)).unwrap_or_default();
        let mut bulk_kind: K   = ctx.data_mut(|d| d.get_temp(bulk_id)).unwrap_or(K::Eeg);

        let mut open = true;
        let mut set:        Vec<(usize, K)>      = Vec::new();   // channel → new kind
        let mut bulk_apply: Option<(Vec<usize>, K)> = None;      // batch assign in one undo step
        let mut unit:       Vec<(usize, String)> = Vec::new();   // channel → new unit
        let mut clear:      Vec<usize>           = Vec::new();   // channel → drop override
        let mut clear_all = false;

        egui::Window::new(format!("{}  Channel types", egui_phosphor::regular::SLIDERS_HORIZONTAL))
            .collapsible(false)
            .resizable(true)
            .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
            .default_width(460.0)
            .open(&mut open)
            .show(ctx, |ui| {
                ui.label(egui::RichText::new(
                    "Assign what each channel is.  Leave the unit blank to use the kind's \
                     default; type the real unit (e.g. mg) to record it at full precision.")
                    .small().color(theme::text_muted()));
                if !modality_strip.is_empty() {
                    ui.add_space(4.0);
                    ui.label(egui::RichText::new(&modality_strip).small().color(theme::text_primary()));
                }
                ui.add_space(theme::space::SM);

                // Search filter row.
                ui.horizontal(|ui| {
                    ui.add(
                        egui::TextEdit::singleline(&mut filter)
                            .hint_text("Filter channels…")
                            .desired_width(200.0),
                    );
                    if !filter.is_empty()
                        && ui.add(egui::Button::new(egui_phosphor::regular::X).frame(false))
                            .on_hover_text("Clear filter")
                            .clicked()
                    {
                        filter.clear();
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.add_enabled(any_overridden, egui::Button::new("Reset all")).clicked() {
                            clear_all = true;
                        }
                    });
                });

                let q = filter.trim().to_ascii_lowercase();
                let visible_rows: Vec<&(usize, String, K, String, bool)> = rows
                    .iter()
                    .filter(|(_, name, kind, u, _)| {
                        q.is_empty()
                            || name.to_ascii_lowercase().contains(&q)
                            || kind_name(*kind).to_ascii_lowercase().contains(&q)
                            || u.to_ascii_lowercase().contains(&q)
                    })
                    .collect();

                // Bulk-assign row for currently shown channels.
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new(format!("Set {} shown to:", visible_rows.len()))
                            .small()
                            .color(theme::text_muted()),
                    );
                    egui::ComboBox::from_id_salt(("chkind_bulk", doc_id))
                        .selected_text(kind_name(bulk_kind))
                        .width(100.0)
                        .show_ui(ui, |ui| {
                            for (k, label) in KINDS {
                                ui.selectable_value(&mut bulk_kind, *k, *label);
                            }
                        });
                    if ui.add_enabled(!visible_rows.is_empty(), egui::Button::new("Apply")).clicked() {
                        let srcs = visible_rows.iter().map(|(src, ..)| *src).collect();
                        bulk_apply = Some((srcs, bulk_kind));
                    }
                });
                ui.add_space(theme::space::SM);

                egui::ScrollArea::vertical().max_height(420.0).show(ui, |ui| {
                    egui::Grid::new("ch_types_grid").num_columns(4).spacing([8.0, 4.0])
                        .striped(true).show(ui, |ui| {
                        for (src, name, kind, u, overridden) in &visible_rows {
                            ui.label(egui::RichText::new(name).color(
                                if *overridden { theme::accent() } else { theme::text_primary() }));

                            egui::ComboBox::from_id_salt(("chkind", src))
                                .selected_text(kind_name(*kind))
                                .show_ui(ui, |ui| {
                                    for (k, label) in KINDS {
                                        if ui.selectable_label(kind == k, *label).clicked() {
                                            set.push((*src, *k));
                                        }
                                    }
                                });

                            let mut ubuf = u.clone();
                            if ui.add(egui::TextEdit::singleline(&mut ubuf)
                                .desired_width(60.0).hint_text("unit")).lost_focus()
                                && ubuf != *u {
                                unit.push((*src, ubuf));
                            }

                            if *overridden {
                                if ui.small_button("reset").clicked() { clear.push(*src); }
                            } else {
                                ui.label("");
                            }
                            ui.end_row();
                        }
                    });
                });
            });

        ctx.data_mut(|d| {
            d.insert_temp(filter_id, filter);
            d.insert_temp(bulk_id, bulk_kind);
        });

        // Apply after the UI, so the `self`/doc borrow above is done.
        if let Some(doc) = self.focused_doc_mut() {
            if clear_all {
                doc.commit(|e| {
                    for (src, _, _, _, ov) in &rows {
                        if *ov {
                            e.clear_channel_kind(*src);
                        }
                    }
                });
            }
            if let Some((srcs, k)) = bulk_apply {
                doc.commit(|e| {
                    for src in srcs {
                        let unit = e.channel_kind(src).map(|o| o.unit.clone()).unwrap_or_default();
                        e.set_channel_kind(src, k, unit);
                    }
                });
            }
            for (src, k) in set {
                doc.commit(|e| {
                    // Keep any unit the user already typed when only the kind changes.
                    let unit = e.channel_kind(src).map(|o| o.unit.clone()).unwrap_or_default();
                    e.set_channel_kind(src, k, unit);
                });
            }
            for (src, u) in unit {
                doc.commit(|e| {
                    let kind = e.channel_kind(src).map(|o| o.kind)
                        .unwrap_or_else(|| base.get(src).map(|m| m.kind).unwrap_or(K::Misc));
                    e.set_channel_kind(src, kind, u);
                });
            }
            for src in clear {
                doc.commit(|e| e.clear_channel_kind(src));
            }
        }
        if !open { self.show_channel_types = false; }
    }

    /// Active annotation class filter for the focused document, if any.
    pub(crate) fn active_ann_class_filter(&self) -> Option<&str> {
        let doc_id = self.focused_doc_id()?;
        self.ann_class_filter
            .as_ref()
            .filter(|(id, _)| *id == doc_id)
            .map(|(_, cls)| cls.as_str())
    }

    /// Jump to the previous (`dir < 0`) or next (`dir > 0`) annotation matching
    /// the active class filter and search text, selecting it and centering the view.
    pub(crate) fn jump_annotation(&mut self, dir: i32) {
        let cls_flt = self.active_ann_class_filter().map(|s| s.to_string());
        let search_q = self.ann_search.trim().to_ascii_lowercase();
        let Some((doc, view)) = self.focused_doc_view_mut() else {
            return;
        };
        let matching: Vec<(u64, f64)> = doc
            .edits
            .annotations
            .iter()
            .filter(|a| {
                if let Some(ref flt) = cls_flt {
                    if &a.text != flt { return false; }
                }
                if !search_q.is_empty() && !a.text.to_ascii_lowercase().contains(&search_q) {
                    return false;
                }
                true
            })
            .map(|a| (a.id, a.onset_s))
            .collect();
        if matching.is_empty() {
            return;
        }
        let target = if let Some(cur_idx) = doc.selected.and_then(|sel| matching.iter().position(|(id, _)| *id == sel)) {
            if dir >= 0 {
                matching[(cur_idx + 1) % matching.len()]
            } else {
                matching[(cur_idx + matching.len() - 1) % matching.len()]
            }
        } else {
            let center = view.view_x0 + view.view_width * 0.5;
            if dir >= 0 {
                matching.iter().copied().find(|&(_, t)| t > center + 1e-6).unwrap_or(matching[0])
            } else {
                matching.iter().rev().copied().find(|&(_, t)| t < center - 1e-6).unwrap_or(*matching.last().unwrap())
            }
        };
        doc.selected = Some(target.0);
        view.view_x0 = (target.1 - view.view_width * 0.5).max(0.0);
        view.follow = false;
    }

    /// Collect active session items that should warn or block restarting to apply an update.
    #[cfg(feature = "updater")]
    fn update_session_blockers(&self) -> Vec<update_ui::SessionBlocker> {
        use update_ui::{BlockerKind, SessionBlocker};
        let mut out = Vec::new();
        if self.documents.iter().any(|d| d.is_live()) {
            out.push(SessionBlocker {
                kind:   BlockerKind::Hard,
                reason: "A live LSL stream is currently active.".into(),
            });
        }
        if self.saving.is_some() || !self.rec_saving.is_empty() {
            out.push(SessionBlocker {
                kind:   BlockerKind::Hard,
                reason: "A file export is currently in progress.".into(),
            });
        }
        if self.batch.is_some() {
            out.push(SessionBlocker {
                kind:   BlockerKind::Hard,
                reason: "A batch recipe job is currently running.".into(),
            });
        }
        #[cfg(feature = "onnx")]
        {
            for tile in self.tree.tiles.tiles() {
                if let Tile::Pane(Pane::Script(v)) = tile {
                    if v.active_pct().is_some() {
                        out.push(SessionBlocker {
                            kind:   BlockerKind::Hard,
                            reason: "A Python script is currently running.".into(),
                        });
                        break;
                    }
                }
            }
            if model_install::JOB.lock().ok().is_some_and(|g| g.is_some()) {
                out.push(SessionBlocker {
                    kind:   BlockerKind::Hard,
                    reason: "A model download or conversion is currently in progress.".into(),
                });
            }
            for tile in self.tree.tiles.tiles() {
                if let Tile::Pane(Pane::BatchInfer(v)) = tile {
                    if v.active_pct().is_some() {
                        out.push(SessionBlocker {
                            kind:   BlockerKind::Hard,
                            reason: "A batch cohort inference job is currently running.".into(),
                        });
                        break;
                    }
                }
            }
        }
        let dirty_docs = self.documents.iter().filter(|d| d.dirty).count();
        if dirty_docs > 0 {
            let noun = if dirty_docs == 1 { "recording has" } else { "recordings have" };
            out.push(SessionBlocker {
                kind:   BlockerKind::UnsavedEdits,
                reason: format!("{dirty_docs} open {noun} unsaved edits or annotations."),
            });
        }
        out
    }

    /// Keyboard shortcuts cheat-sheet modal (`?` / `F1`, dismissed on `Escape`).
    fn show_shortcuts_window(&mut self, ctx: &egui::Context) {
        use crate::ui::theme;
        let mac = ctx.os() == egui::os::OperatingSystem::Mac;
        let groups = crate::ui::shortcuts::shortcut_groups(mac);
        let mut open = true;
        if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            open = false;
        }
        let max_h = (ctx.screen_rect().height() - 120.0).max(320.0);
        egui::Window::new("Keyboard shortcuts")
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
            .open(&mut open)
            .show(ctx, |ui| {
                ui.set_min_width(860.0);
                egui::ScrollArea::vertical().max_height(max_h).show(ui, |ui| {
                    let render_group = |ui: &mut egui::Ui, title: &str, rows: &[(String, &str)]| {
                        ui.label(egui::RichText::new(title).strong().small().color(theme::text_muted()));
                        theme::card(ui, |ui| {
                            ui.spacing_mut().item_spacing.y = theme::space::XS;
                            for (keys, desc) in rows {
                                ui.horizontal(|ui| {
                                    ui.label(egui::RichText::new(*desc).small().color(theme::text_primary()));
                                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                        theme::chip_badge(ui, keys, theme::accent_active());
                                    });
                                });
                            }
                        });
                    };
                    let mid = (groups.len() + 1) / 2;
                    ui.columns(2, |cols| {
                        cols[0].spacing_mut().item_spacing.y = theme::space::MD;
                        for (title, rows) in &groups[..mid] {
                            render_group(&mut cols[0], title, rows);
                        }
                        cols[1].spacing_mut().item_spacing.y = theme::space::MD;
                        for (title, rows) in &groups[mid..] {
                            render_group(&mut cols[1], title, rows);
                        }
                    });
                });
            });
        if !open {
            self.show_shortcuts = false;
        }
    }

    fn handle_keys(&mut self, ctx: &egui::Context) {
        // F12 toggles the developer overlay — checked before the text-input
        // guard so it works regardless of focus.
        #[cfg(feature = "dev-profiler")]
        if ctx.input(|i| i.key_pressed(egui::Key::F12)) {
            self.profiler.toggle();
        }
        if ctx.wants_keyboard_input() {
            return;
        }
        // When a modal dialog is open, let it own keyboard input (Escape etc.).
        #[cfg(feature = "updater")]
        if self.updater.show_modal {
            return;
        }
        if self.export_dialog.is_some()
            || self.show_lsl
            || self.batch.is_some()
            || self.show_shortcuts
            || self.show_channel_types
        {
            return;
        }

        // Undo / redo go through the toolbar's command path.  This runs after the panes
        // have drawn, so ask for a frame to show the result.
        use crate::ui::shortcuts::{classify_key, history_from_event, History, KeyAction};
        let mac = ctx.os() == egui::os::OperatingSystem::Mac;
        let history = ctx.input(|i| i.events.iter().find_map(|e| history_from_event(e, mac)));
        if let Some(h) = history {
            self.apply_toolbar_cmd(AppCmd { undo: h == History::Undo, redo: h == History::Redo, ..Default::default() }, ctx);
            ctx.request_repaint();
        }

        let annotate = self.plot_mode == PlotMode::Annotate;
        let actions: Vec<KeyAction> = ctx.input(|i| {
            i.events
                .iter()
                .filter_map(|ev| match ev {
                    egui::Event::Key { key, pressed: true, modifiers, .. } => {
                        classify_key(*key, *modifiers, mac, annotate)
                    }
                    _ => None,
                })
                .collect()
        });
        if actions.is_empty() {
            return;
        }

        let has_plot_focus = self.focused_view().is_some();
        let mut repaint = false;
        for action in actions {
            match action {
                KeyAction::Export => {
                    self.request_export();
                    repaint = true;
                }
                KeyAction::OpenFile => {
                    self.open_file();
                    repaint = true;
                }
                KeyAction::ToggleSidebar => {
                    self.sidebar_collapsed = !self.sidebar_collapsed;
                    repaint = true;
                }
                KeyAction::ToggleShortcuts => {
                    self.show_shortcuts = !self.show_shortcuts;
                    repaint = true;
                }
                KeyAction::Escape => {
                    if self.ann_drag.is_some() || self.crop_pending.is_some() {
                        self.ann_drag = None;
                        self.crop_pending = None;
                        repaint = true;
                    } else if self.plot_mode != PlotMode::Normal {
                        self.plot_mode = PlotMode::Normal;
                        repaint = true;
                    }
                }
                KeyAction::DeleteSelected => {
                    let can_del_ann = self.plot_mode == PlotMode::Annotate || self.show_annotations;
                    let can_del_crop = self.plot_mode == PlotMode::Crop || self.show_crops;
                    if let Some(doc) = self.focused_doc_mut() {
                        if can_del_ann && doc.selected.is_some() {
                            if let Some(id) = doc.selected.take() {
                                doc.commit(|e| e.delete(id));
                                repaint = true;
                            }
                        } else if can_del_crop && doc.crop_selected.is_some() {
                            if let Some(id) = doc.crop_selected.take() {
                                doc.commit(|e| e.delete_crop(id));
                                repaint = true;
                            }
                        }
                    }
                }
                // Plot-scoped navigation & rapid marking (skipped when ICA/Spectrum/Recipe is focused).
                _ if !has_plot_focus => {}
                KeyAction::PanLeft { page } => {
                    if let Some(view) = self.focused_view_mut() {
                        let frac = if page { 1.0 } else { 0.25 };
                        view.view_x0 = (view.view_x0 - view.view_width * frac).max(0.0);
                        view.follow = false;
                        repaint = true;
                    }
                }
                KeyAction::PanRight { page } => {
                    if let Some((doc, view)) = self.focused_doc_view_mut() {
                        let frac = if page { 1.0 } else { 0.25 };
                        let dur = doc.source.as_ref().map_or(0.0, |s| s.duration_s());
                        let max_x0 = (dur - view.view_width).max(0.0);
                        view.view_x0 = (view.view_x0 + view.view_width * frac).min(max_x0);
                        view.follow = false;
                        repaint = true;
                    }
                }
                KeyAction::ChUp { page } => {
                    if let Some(view) = self.focused_view_mut() {
                        let step = if page { view.visible_rows().max(1) } else { 1 };
                        let n = view.ch_scroll.saturating_sub(step);
                        view.ch_scroll = n;
                        view.ch_scroll_f = n as f64;
                        repaint = true;
                    }
                }
                KeyAction::ChDown { page } => {
                    if let Some((doc, view)) = self.focused_doc_view_mut() {
                        let n_total = doc.display_channel_names().len();
                        let max_scroll = n_total.saturating_sub(view.visible_rows());
                        let step = if page { view.visible_rows().max(1) } else { 1 };
                        let n = (view.ch_scroll + step).min(max_scroll);
                        view.ch_scroll = n;
                        view.ch_scroll_f = n as f64;
                        repaint = true;
                    }
                }
                KeyAction::GoStart => {
                    if let Some((doc, view)) = self.focused_doc_view_mut() {
                        if doc.is_live() {
                            view.go_live(doc);
                        } else {
                            view.view_x0 = 0.0;
                            view.follow = false;
                        }
                        repaint = true;
                    }
                }
                KeyAction::GoEnd => {
                    if let Some((doc, view)) = self.focused_doc_view_mut() {
                        if doc.is_live() {
                            view.go_live(doc);
                        } else {
                            let dur = doc.source.as_ref().map_or(0.0, |s| s.duration_s());
                            view.view_x0 = (dur - view.view_width).max(0.0);
                            view.follow = false;
                        }
                        repaint = true;
                    }
                }
                KeyAction::AmpUp => {
                    if let Some(view) = self.focused_view_mut() {
                        view.amplitude = (view.amplitude * 1.25).clamp(0.005, 1000.0);
                        repaint = true;
                    }
                }
                KeyAction::AmpDown => {
                    if let Some(view) = self.focused_view_mut() {
                        view.amplitude = (view.amplitude / 1.25).clamp(0.005, 1000.0);
                        repaint = true;
                    }
                }
                KeyAction::PrevAnnotation => {
                    self.jump_annotation(-1);
                    repaint = true;
                }
                KeyAction::NextAnnotation => {
                    self.jump_annotation(1);
                    repaint = true;
                }
                KeyAction::ToggleAnnotate => {
                    self.apply_toolbar_cmd(AppCmd { toggle_edit_mode: true, ..Default::default() }, ctx);
                    repaint = true;
                }
                KeyAction::ToggleCrop => {
                    self.apply_toolbar_cmd(AppCmd { toggle_crop_mode: true, ..Default::default() }, ctx);
                    repaint = true;
                }
                KeyAction::QuickMark => {
                    let lbl = {
                        let t = self.ann_active_label.trim();
                        if t.is_empty() { "marker".to_string() } else { t.to_string() }
                    };
                    let dur_s = self.ann_stamp_dur.seconds();
                    let auto_adv = self.ann_auto_advance;
                    if let Some((doc, view)) = self.focused_doc_view_mut() {
                        let rec_dur = doc.source.as_ref().map_or(0.0, |s| s.duration_s());
                        let onset = view.hover_time
                            .unwrap_or(view.view_x0 + view.view_width * 0.5)
                            .clamp(0.0, rec_dur.max(0.0));
                        let mut new_id = 0;
                        doc.commit(|e| {
                            new_id = e.add_annotation_with_duration(onset, dur_s, lbl);
                        });
                        doc.selected = Some(new_id);
                        if auto_adv && dur_s > 0.0 {
                            let max_x0 = (rec_dur - view.view_width).max(0.0);
                            view.view_x0 = (view.view_x0 + dur_s).min(max_x0);
                            view.follow = false;
                        }
                        repaint = true;
                    }
                }
                KeyAction::QuickStamp(idx) => {
                    if let Some(&lbl) = self.ann_preset.labels().get(idx) {
                        self.ann_active_label = lbl.to_string();
                        let dur_s = self.ann_stamp_dur.seconds();
                        let auto_adv = self.ann_auto_advance;
                        if let Some((doc, view)) = self.focused_doc_view_mut() {
                            let rec_dur = doc.source.as_ref().map_or(0.0, |s| s.duration_s());
                            let onset = if dur_s > 0.0 {
                                view.view_x0.clamp(0.0, rec_dur.max(0.0))
                            } else {
                                view.hover_time
                                    .unwrap_or(view.view_x0 + view.view_width * 0.5)
                                    .clamp(0.0, rec_dur.max(0.0))
                            };
                            let mut new_id = 0;
                            doc.commit(|e| {
                                new_id = e.add_annotation_with_duration(onset, dur_s, lbl.to_string());
                            });
                            doc.selected = Some(new_id);
                            if auto_adv && dur_s > 0.0 {
                                let max_x0 = (rec_dur - view.view_width).max(0.0);
                                view.view_x0 = (view.view_x0 + dur_s).min(max_x0);
                                view.follow = false;
                            }
                            repaint = true;
                        }
                    }
                }
            }
        }
        if repaint {
            ctx.request_repaint();
        }
    }
}

/// A filter's short status label for the Processing section, e.g. `"HP 1 Hz"`.
fn filter_label(kind: crate::dsp::FilterKind) -> String {
    use crate::dsp::FilterKind::*;
    match kind {
        HighPass { cutoff_hz, .. } => format!("HP {} Hz", fmt_hz(cutoff_hz)),
        LowPass  { cutoff_hz, .. } => format!("LP {} Hz", fmt_hz(cutoff_hz)),
        BandPass { low_hz, high_hz, .. } =>
            format!("BP {}–{} Hz", fmt_hz(low_hz), fmt_hz(high_hz)),
        Notch    { freq_hz, .. } => format!("Notch {} Hz", fmt_hz(freq_hz)),
    }
}

/// Format a frequency without a trailing `.0` for whole numbers.
fn fmt_hz(x: f64) -> String {
    if x.fract().abs() < 1e-9 { format!("{x:.0}") } else { format!("{x:.1}") }
}

/// A recording's non-subject entities as a browser row label, e.g.
/// `ses-1  task-rest  run-2` (the subject is already the group header).  Empty
/// when the recording carries only a subject.
fn rest_label(e: &crate::io::bids::Entities) -> String {
    let mut parts = Vec::new();
    for (k, v) in [("ses", &e.ses), ("task", &e.task), ("acq", &e.acq), ("run", &e.run)] {
        if let Some(val) = v {
            parts.push(format!("{k}-{val}"));
        }
    }
    parts.join("  ")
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
        "Drop a BIDS dataset folder, or .bdf / .edf / .xdf / .vhdr files",
        egui::FontId::proportional(24.0),
        egui::Color32::WHITE,
    );
}

#[cfg(feature = "onnx")]
fn resolve_model_spec(spec: &str) -> Option<std::path::PathBuf> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return None;
    }
    let direct = std::path::PathBuf::from(trimmed);
    if direct.is_file() {
        return Some(direct);
    }
    let direct_manifest = direct.join("manifest.json");
    if direct_manifest.is_file() {
        return Some(direct_manifest);
    }
    if !trimmed.contains('/') && !trimmed.contains('\\') && trimmed != "." && trimmed != ".." {
        if let Some(dir) = crate::paths::user_models_dir() {
            let cand = dir.join(trimmed).join("manifest.json");
            if cand.is_file() {
                return Some(cand);
            }
        }
        let cand = crate::paths::models_dir().join(trimmed).join("manifest.json");
        if cand.is_file() {
            return Some(cand);
        }
    }
    // Fallback: match case-insensitively against discovered model IDs / display names.
    for (spec_id, display_name) in infer_view::available_model_choices() {
        if spec_id.eq_ignore_ascii_case(trimmed) || display_name.eq_ignore_ascii_case(trimmed) {
            let direct = std::path::PathBuf::from(&spec_id);
            if direct.is_file() {
                return Some(direct);
            }
            if let Some(dir) = crate::paths::user_models_dir() {
                let cand = dir.join(&spec_id).join("manifest.json");
                if cand.is_file() {
                    return Some(cand);
                }
            }
            let cand = crate::paths::models_dir().join(&spec_id).join("manifest.json");
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}
