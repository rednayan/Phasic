use crate::data::PlotCache;
use crate::ui::side_panel;
use crate::ui::{AppCmd, PlotMode, N_VISIBLE};
use eframe::egui;
use egui_tiles::Tile;
use std::path::PathBuf;
use std::sync::Arc;

mod badchan;
mod batch;
pub(crate) mod bg_cache;
mod document;
pub(crate) mod edits;
mod erp_view;
mod ica_view;
mod loader;
mod panes;
mod recipe_view;
mod spectrogram_view;
mod infer_view;
mod spectrum_view;
mod topo_view;
mod view;

pub(crate) use badchan::{BadChanData, BadChanKey};
pub(crate) use batch::{Batch, BatchJob, BatchMsg, OutputLayout};
pub(crate) use document::Document;
pub(crate) use erp_view::{ErpData, ErpKey, ErpView};
pub(crate) use ica_view::{IcaData, IcaKey, IcaView};
pub(crate) use infer_view::{DocPredictions, InferView, PendingInfer};
pub(crate) use panes::Pane;
pub(crate) use recipe_view::RecipeView;
pub(crate) use spectrogram_view::{SpectrogramData, SpectrogramKey, SpectrogramView};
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
    /// Shared GL resources for the main plot's GPU trace layer — one glow context,
    /// reused across every plot pane (lazily initialised, CPU fallback on failure).
    pub(crate) plot_gl: crate::ui::plot_gl::GlCell,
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
    /// Crop-region inline-edit buffers (which region + name/start/end + focus).
    pub(crate) crop_buf_id: Option<u64>,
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
    /// Filter inline-edit state (which filter + cut-off/order buffers).
    pub(crate) filter_selected: Option<usize>,
    pub(crate) filter_buf_for: Option<usize>,
    /// Bipolar "add pair" combo selections (source channel indices).
    pub(crate) montage_pair_a: usize,
    pub(crate) montage_pair_b: usize,
    pub(crate) filter_cutoff_buf: f64,
    pub(crate) filter_low_buf: f64,
    pub(crate) filter_high_buf: f64,
    pub(crate) filter_freq_buf: f64,
    pub(crate) filter_q_buf: f64,
    pub(crate) filter_order_buf: u32,
    /// What a plot-body drag does (pan / annotate / crop).
    pub(crate) plot_mode: crate::ui::PlotMode,
    /// Onset of an in-progress drag-to-create span, if any.
    pub(crate) ann_pending_onset: Option<f64>,
    /// Anchor of an in-progress crop drag, if any.
    pub(crate) crop_pending: Option<f64>,
    /// Working buffers for the selected annotation's inline editor.
    pub(crate) ann_buf_id: Option<u64>,
    pub(crate) ann_onset_buf: f64,
    pub(crate) ann_label_buf: String,
    pub(crate) ann_duration_buf: f64,
    /// Recently-opened file paths, newest first (persisted across sessions).
    pub(crate) recent: Vec<std::path::PathBuf>,
    /// Crop export mode: `true` = one file per region, `false` = concatenate
    /// kept regions into one file.  Chosen in the crop panel's export options.
    pub(crate) export_per_region: bool,
    /// In-flight export: (document being saved, result receiver).
    pub(crate) saving: Option<(DocId, std::sync::mpsc::Receiver<Result<(), String>>)>,
    /// Last export error, shown until the next save.
    pub(crate) save_error: Option<String>,
    /// The single working processing recipe (a document-independent template
    /// edited in the recipe pane, extracted from / applied to any file).
    pub(crate) recipe: crate::recipe::Recipe,
    /// A document awaiting auto bad-channel detection to finish so a just-applied
    /// recipe can interpolate the suggested set (the one async apply step).
    pub(crate) pending_badchan_apply: Option<DocId>,
    /// The batch-run dialog + job, when open (recipe applied across a BIDS dataset).
    pub(crate) batch: Option<Batch>,
    /// Active live-acquisition sessions, keyed by their document id.  Present only
    /// while a stream is recording; removed when it stops (and the doc becomes an
    /// ordinary file).
    pub(crate) live_sessions: Vec<LiveSession>,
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
    /// An in-flight connect: `describe` (opening the stream to read its real channel
    /// labels + rate) blocks up to a few seconds, so it runs off-thread.  `(display name,
    /// result channel)`; while set, the browser shows a "Connecting…" spinner.
    pub(crate) lsl_connecting:
        Option<(String, std::sync::mpsc::Receiver<Result<crate::io::lsl::StreamDesc, String>>)>,
    pub(crate) lsl_resolving:
        Option<std::sync::mpsc::Receiver<Result<Vec<crate::io::lsl::StreamDesc>, String>>>,
    /// Developer performance overlay (only built with the `dev-profiler` feature).
    #[cfg(feature = "dev-profiler")]
    pub(crate) profiler: crate::profiler::ProfilerHud,
}

/// One stream within a live session: its document, its worker, and a handle to the
/// shared ring (kept so the app can push the resolved session-clock origin down into
/// it).  `markers` is `Some` only for the session's **anchor** stream — the single
/// stream that resolves the shared `Markers` inlet, so N streams don't each duplicate it.
pub(crate) struct LiveStream {
    pub(crate) doc:     DocId,
    pub(crate) ring:    Arc<std::sync::Mutex<crate::data::live::LiveRing>>,
    pub(crate) markers: Option<std::sync::mpsc::Receiver<(f64, String)>>,
    pub(crate) worker:  crate::io::lsl::WorkerHandle,
    /// Whether this stream's session-clock origin has been resolved into its ring yet.
    pub(crate) origin_set: bool,
}

/// A running live-acquisition session: the several streams captured together, sharing
/// An XDF header scan running off-thread: the file it is scanning, and where its stream
/// list will arrive.
pub(crate) type XdfScan =
    (PathBuf, std::sync::mpsc::Receiver<Result<Vec<crate::io::xdf::header::StreamInfo>, String>>);

/// A scanned XDF file waiting for the user to choose which of its streams to open.
///
/// The file is *not* held open between the scan and the choice: only the headers are kept,
/// and the samples are read afresh once the selection is made.  A header scan is cheap
/// however large the file, so nothing is gained by hanging on to a mapping the user may
/// never act on.
pub(crate) struct XdfPick {
    pub(crate) path:     PathBuf,
    /// Every stream the file declares, in id order — including markers and the ones we
    /// can't open, which are listed (greyed) rather than hidden, so a stream that won't
    /// appear is visibly accounted for.
    pub(crate) streams:  Vec<crate::io::xdf::header::StreamInfo>,
    /// Stream ids checked for opening.
    pub(crate) selected: std::collections::HashSet<crate::io::xdf::header::StreamId>,
}

/// one session clock and one `link_group`.  Built by *additive join* — connecting a
/// stream appends a [`LiveStream`] here rather than starting an independent session.
pub(crate) struct LiveSession {
    pub(crate) id:      SessionId,
    pub(crate) streams: Vec<LiveStream>,
    /// The one file this session records into, shared by every stream's worker.
    ///
    /// A BDF holds one sample rate, so a multi-modal session used to spool one file per
    /// stream and describe their alignment in a JSON sidecar beside them. XDF holds mixed
    /// rates and stamps every sample, so the alignment lives in the data and the sidecar is
    /// gone — `io/session.rs` deleted with it.
    pub(crate) spool:   Arc<std::sync::Mutex<crate::io::xdf::write::XdfSpooler>>,
    /// Next stream id to hand out within [`spool`](Self::spool).
    pub(crate) next_stream_id: crate::io::xdf::header::StreamId,
    /// The session clock's `t = 0` on the shared LSL local clock: the anchor stream's
    /// first-sample timestamp.  `None` until the anchor delivers its first chunk.
    pub(crate) origin_local: Option<f64>,
}

impl LiveSession {
    /// The anchor is the first stream (it owns the marker inlet and defines `t = 0`).
    fn anchor(&self) -> Option<&LiveStream> { self.streams.first() }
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
            plot_gl: crate::ui::plot_gl::new_gl_cell(),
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
            crop_buf_id: None,
            crop_name_buf: String::new(),
            crop_start_buf: 0.0,
            crop_end_buf: 0.0,
            show_filters: false,
            show_montage: false,
            show_badchannels: false,
            show_preprocess: false,
            show_asr: false,
            asr_cutoff_buf: 5.0,
            asr_calib_len_buf: 30.0,
            asr_calib_start_buf: 0.0,
            asr_calib_auto_buf: true,
            preprocess_rate_buf: 128.0,
            montage_pair_a: 0,
            montage_pair_b: 1,
            filter_selected: None,
            filter_buf_for: None,
            filter_cutoff_buf: 1.0,
            filter_low_buf: 1.0,
            filter_high_buf: 40.0,
            filter_freq_buf: 50.0,
            filter_q_buf: 30.0,
            filter_order_buf: 2,
            plot_mode: crate::ui::PlotMode::default(),
            ann_pending_onset: None,
            crop_pending: None,
            ann_buf_id: None,
            ann_onset_buf: 0.0,
            ann_label_buf: String::new(),
            ann_duration_buf: 0.0,
            recent: Vec::new(),
            export_per_region: false,
            saving: None,
            save_error: None,
            recipe: crate::recipe::Recipe::default(),
            pending_badchan_apply: None,
            batch: None,
            live_sessions: Vec::new(),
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
            #[cfg(feature = "dev-profiler")]
            profiler: crate::profiler::ProfilerHud::default(),
        }
    }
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
        storage.set_string(MODEL_RECENT_KEY, infer_view::recents_blob());
    }

    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.sync_theme(ctx);
        self.poll_background(ctx);

        let toolbar_cmd = self.show_toolbar(ctx);
        self.apply_toolbar_cmd(toolbar_cmd);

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
        self.poll_audio();
        self.poll_lsl_resolve(ctx);
        self.poll_lsl_connect(ctx);
        // Each open pane declares its background data need (`Pane::data_need`), so
        // this scheduler stays agnostic of pane-internal fields.  Fold the needs into
        // per-doc want-maps: sets for the pane-agnostic caches, last-writer-wins maps
        // for the parameterised ones (spectrogram channel, ERP event/window).
        use crate::app::panes::DataNeed;
        let mut want_spectrum:    std::collections::HashMap<DocId, crate::dsp::SpectrumMethod> = std::collections::HashMap::new();
        let mut want_ica:         std::collections::HashSet<DocId> = std::collections::HashSet::new();
        let mut want_spectrogram: std::collections::HashMap<DocId, usize> = std::collections::HashMap::new();
        let mut want_erp: std::collections::HashMap<DocId, (String, f64, f64, Option<(f64, f64)>)> =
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
                Some(DataNeed::Spectrum(d, method))  => { want_spectrum.insert(d, method); }
                Some(DataNeed::Ica(d))               => { want_ica.insert(d); }
                Some(DataNeed::Spectrogram(d, ch))   => { want_spectrogram.insert(d, ch); }
                Some(DataNeed::Erp(d, e, pre, post, bl)) => { want_erp.insert(d, (e, pre, post, bl)); }
                None => {}
            }
        }
        // The focused document needs background bad-channel detection while its
        // review panel is open.
        let want_badchan: Option<DocId> =
            if self.show_badchannels { self.focused_doc_id() } else { None };
        // A recipe apply that requested auto bad channels waits here for detection
        // to land, then interpolates the suggested set (the one async apply step).
        let pending_bc = self.pending_badchan_apply;
        let mut clear_pending_bc = false;
        // Documents whose active decode source changed this frame (ASR built,
        // rebuilt, or toggled off) — their plot views must re-decode.
        let mut asr_dirty: Vec<DocId> = Vec::new();
        let mut asr_errors: Vec<String> = Vec::new();
        for doc in &mut self.documents {
            doc.poll_loader(ctx);
            doc.poll_overview(ctx);
            doc.poll_annotations(ctx);
            doc.poll_spectrum(ctx);
            doc.poll_spectrogram(ctx);
            doc.poll_badchan(ctx);
            doc.poll_erp(ctx);
            doc.poll_ica(ctx);
            // ASR is the working signal (not pane-gated): keep the cleaned buffer in
            // sync every frame, and invalidate on landing / rebuild / toggle-off.
            let mut asr_changed = doc.poll_asr(ctx);
            asr_changed |= doc.ensure_asr();
            // Live cleaned source is installed lazily (once the worker's first push lands), so
            // the plot keeps moving on raw through the off-thread fit; the install is a source
            // swap and invalidates views like any other.
            asr_changed |= doc.install_live_asr_when_ready(ctx);
            // The live-ASR model fit runs off-thread; a degenerate reference lands here as an
            // error (and tears the cleaned source down → the views must re-decode as raw).
            if let Some(e) = doc.poll_live_asr(ctx) { asr_errors.push(e); asr_changed = true; }
            if asr_changed { asr_dirty.push(doc.id); }
            if let Some(&method) = want_spectrum.get(&doc.id) {
                doc.ensure_spectrum(method);
            }
            if let Some(&ch) = want_spectrogram.get(&doc.id) {
                doc.ensure_spectrogram(ch);
            }
            if want_badchan == Some(doc.id) || pending_bc == Some(doc.id) {
                doc.ensure_badchan();
            }
            // Deferred recipe apply: once detection for this file's *current*
            // filters has landed (a rebuild clears `badchan` until then), commit the
            // suggested bad-channel set as a second undo step.
            if pending_bc == Some(doc.id) {
                if let Some(bad) = doc.badchan.value.as_ref()
                    .map(|d| crate::interp::detect::suggested_bad(&d.metrics))
                {
                    let cur = doc.edits.interp.as_ref().map(|s| s.bad.clone()).unwrap_or_default();
                    if cur != bad { doc.commit(|e| e.set_bad_channels(bad)); }
                    clear_pending_bc = true;
                }
            }
            if let Some((event, pre, post, bl)) = want_erp.get(&doc.id) {
                doc.ensure_erp(event, *pre, *post, *bl);
            }
            if want_ica.contains(&doc.id) {
                doc.ensure_ica();
            }
        }
        if clear_pending_bc { self.pending_badchan_apply = None; }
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
                doc.row_height = None;
                reprocessed.push(doc.id);
            }
        }
        // ASR source changes invalidate the same way a reprocess does (their caches
        // were already dropped in `poll_asr`/`ensure_asr`; here we re-decode views).
        reprocessed.extend(asr_dirty);
        if !reprocessed.is_empty() {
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
                                doc.ensure_overview();
                            }
                            doc.ensure_annotations();
                        }
                    }
                }
            }
        }
        // Every visible view has now seen any pending seek, so retire it — otherwise it would
        // re-centre each frame and the user could never pan away from it.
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

    // ── Live acquisition (LSL) ────────────────────────────────────────────────

    /// Advance live sessions: drain incoming markers onto each document's edit
    /// overlay and collect finished (stopped + spooled) sessions.  A live document
    /// grows every frame, so keep repainting while any session is active.
    fn poll_live(&mut self, ctx: &egui::Context) {
        if self.live_sessions.is_empty() { return; }
        // Session markers, stamped on the session clock, fanned out to *every* doc in the
        // session: `(session index, onset_session_s, text)`.
        let mut markers:  Vec<(usize, f64, String)> = Vec::new();
        let mut finished: Vec<(DocId, Result<crate::io::xdf::write::SpoolSnapshot, String>)> =
            Vec::new();
        for (si, sess) in self.live_sessions.iter_mut().enumerate() {
            // Resolve the shared session origin once the anchor has delivered data, then
            // push each stream's session-clock offset into its ring (idempotent).
            if sess.origin_local.is_none() {
                sess.origin_local = sess.anchor().and_then(|a| a.ring.lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner).first_local());
            }
            if let Some(origin) = sess.origin_local {
                for st in &mut sess.streams {
                    if st.origin_set { continue; }
                    let first = st.ring.lock().unwrap_or_else(std::sync::PoisonError::into_inner).first_local();
                    if let Some(first) = first {
                        let o = crate::data::session_clock::display_origin(first, origin);
                        st.ring.lock().unwrap_or_else(std::sync::PoisonError::into_inner).set_time_origin(o);
                        st.origin_set = true;
                    }
                }
            }
            // Drain the anchor's markers (the only stream that resolves the inlet); they
            // already arrive stamped on the session clock (see `pump`).
            for st in &sess.streams {
                if let Some(rx) = &st.markers {
                    while let Ok((onset, text)) = rx.try_recv() {
                        markers.push((si, onset, text));
                    }
                }
                match st.worker.done.try_recv() {
                    Ok(res) => finished.push((st.doc, res)),
                    Err(std::sync::mpsc::TryRecvError::Disconnected) =>
                        finished.push((st.doc, Err("LSL worker stopped unexpectedly".into()))),
                    Err(std::sync::mpsc::TryRecvError::Empty) => {}
                }
            }
        }
        // A session marker belongs to every stream in the session — place it at the same
        // absolute instant in each pane by converting the session onset into each doc's
        // local frame (`onset - doc.time_origin_s`).  Appended directly (not via `commit`)
        // so a busy marker stream doesn't flood the undo stack.
        for (si, onset, text) in markers {
            let doc_ids: Vec<DocId> = self.live_sessions[si].streams.iter().map(|st| st.doc).collect();
            for id in doc_ids {
                if let Some(doc) = self.documents.iter_mut().find(|d| d.id == id) {
                    let local = onset - doc.source.as_ref().map_or(0.0, |s| s.time_origin_s());
                    doc.edits.add_annotation(local.max(0.0), text.clone());
                }
            }
        }
        for (id, res) in finished { self.finish_live(id, res); }
        ctx.request_repaint();   // live views advance every frame while streaming
    }

    /// Reconcile the actual audio-output streams with each document's desired monitor
    /// state (`audio_playing` / `audio_volume`, set by the live bar): start a player when
    /// one is newly wanted, drop it (which stops playback) when not, and keep the volume in
    /// sync.  A start that fails clears the flag so the UI reflects reality.
    fn poll_audio(&mut self) {
        use crate::signal::ChannelKind::Audio;
        // Drop any player whose document no longer wants (or no longer exists to want) audio.
        let keep: std::collections::HashSet<DocId> = self.documents.iter()
            .filter(|d| d.audio_playing).map(|d| d.id).collect();
        self.audio_players.retain(|id, _| keep.contains(id));

        for i in 0..self.documents.len() {
            if !self.documents[i].audio_playing {
                continue;
            }
            let id = self.documents[i].id;
            if let Some(p) = self.audio_players.get(&id) {
                p.set_volume(self.documents[i].audio_volume);
                p.set_playing(true);
                continue;
            }
            // Newly wanted → start a player over this document's audio channels.
            let chans: Vec<usize> = self.documents[i].ch_meta.iter().enumerate()
                .filter(|(_, m)| m.kind == Audio).map(|(j, _)| j).collect();
            match (self.documents[i].source.clone(), chans.is_empty()) {
                (Some(src), false) => match crate::io::audio::AudioPlayer::start(src, chans) {
                    Some(p) => { self.audio_players.insert(id, p); }
                    None    => self.documents[i].audio_playing = false,
                },
                _ => self.documents[i].audio_playing = false,
            }
        }
    }

    /// Kick off an off-thread scan for LSL streams (the resolve blocks ~1 s, so it
    /// must not run on the UI thread).  The result lands in `poll_lsl_resolve`; the
    /// browser shows a spinner while `lsl_resolving` is set.
    pub(crate) fn resolve_lsl(&mut self) {
        if self.lsl_resolving.is_some() { return; }   // a scan is already running
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(crate::io::lsl::resolve(1.0).map_err(|e| e.to_string()));
        });
        self.lsl_resolving = Some(rx);
    }

    /// Receive a finished stream scan (if any) and swap it into `lsl_streams`.
    fn poll_lsl_resolve(&mut self, ctx: &egui::Context) {
        let Some(rx) = &self.lsl_resolving else { return };
        match rx.try_recv() {
            Ok(res) => { self.lsl_streams = res; self.lsl_resolving = None; ctx.request_repaint(); }
            Err(std::sync::mpsc::TryRecvError::Empty) => ctx.request_repaint(),
            Err(std::sync::mpsc::TryRecvError::Disconnected) => self.lsl_resolving = None,
        }
    }

    /// Begin connecting to `desc`.  `describe` (opening the stream to read its real
    /// channel labels + rate) can block a few seconds, so it runs off-thread; the browser
    /// shows a "Connecting…" spinner until it lands in `poll_lsl_connect`, which then
    /// finishes the wiring.  This is what gives the Connect button immediate feedback
    /// instead of freezing the UI.
    pub(crate) fn connect_lsl(&mut self, desc: crate::io::lsl::StreamDesc) {
        if !crate::io::lsl::AVAILABLE {
            self.notice = Some(("Built without LSL support — rebuild with --features lsl".into(),
                                std::time::Instant::now()));
            return;
        }
        if self.lsl_connecting.is_some() {
            return;                                       // one connect at a time
        }
        let (tx, rx) = std::sync::mpsc::channel();
        let d = desc.clone();
        std::thread::spawn(move || {
            let _ = tx.send(crate::io::lsl::describe(&d, 5.0).map_err(|e| e.to_string()));
        });
        self.lsl_connecting = Some((desc.name.clone(), rx));
    }

    /// Poll the in-flight connect's `describe`; when it lands, finish the wiring (or
    /// surface the error).
    fn poll_lsl_connect(&mut self, ctx: &egui::Context) {
        let Some((_, rx)) = &self.lsl_connecting else { return };
        match rx.try_recv() {
            Ok(res) => {
                self.lsl_connecting = None;
                match res {
                    Ok(d) if d.is_signal() => self.finish_connect(d),
                    Ok(_)  => self.live_notice("stream has no sample rate (not a signal stream)"),
                    Err(e) => self.live_notice(&format!("LSL: {e}")),
                }
                self.pump_connect_queue();   // start the next stream of a multi-select batch
                ctx.request_repaint();
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => ctx.request_repaint(),
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                self.lsl_connecting = None;
                self.pump_connect_queue();
            }
        }
    }

    /// Start the next queued connect (a multi-select batch), if the connect path is free.
    /// Streams connect one at a time and join into a single session via additive join.
    fn pump_connect_queue(&mut self) {
        if self.lsl_connecting.is_none() && !self.lsl_connect_queue.is_empty() {
            let desc = self.lsl_connect_queue.remove(0);
            self.connect_lsl(desc);
        }
    }

    /// Finish a connect once the stream has been described: build the ring + live source,
    /// declare the stream in its session's spool, spawn the acquisition worker, and open a
    /// following live plot pane.
    fn finish_connect(&mut self, desc: crate::io::lsl::StreamDesc) {
        use crate::data::live::{LiveRing, LiveSource, RING_SECONDS};
        let sfreq = desc.sfreq;
        // Resolve what this stream's channels actually *are* (kind / unit / group) from the
        // metadata it publishes, falling back to its channel names.  Everything downstream
        // — scale bar, export, and the recording's own header — reads this instead of
        // assuming EEG in µV.
        let meta  = desc.channel_meta();
        let ring  = Arc::new(std::sync::Mutex::new(
            LiveRing::new(desc.channel_names.clone(), sfreq, RING_SECONDS)));
        let source: Arc<dyn crate::io::FiniteSource> =
            Arc::new(LiveSource::with_meta(ring.clone(), meta.clone()));

        // Which session does this stream join?  The active one — unless the user asked
        // for a new session, or the active one has since ended.  The session's first
        // stream is its **anchor**: it alone resolves the shared `Markers` inlet (so N
        // streams don't each duplicate it) and its first sample defines session `t = 0`.
        //
        // Decided before anything is written, because it decides *what* is written to: a
        // session is one XDF file, so an anchor creates it and a joiner appends to it.
        let join = (!self.lsl_new_session).then_some(self.active_session).flatten()
            .filter(|sid| self.live_sessions.iter().any(|s| s.id == *sid));

        // Marker sources a *new* session's anchor records: the streams the user selected in the
        // browser (default: all found).  Resolved from the current scan so the worker can
        // re-resolve each by its own id/name on its thread.  Joiners never pull markers.
        let selected_markers: Vec<crate::io::lsl::StreamDesc> = self.lsl_streams.as_ref().ok()
            .map(|v| v.iter()
                .filter(|s| s.is_marker() && self.lsl_marker.contains(s.key()))
                .cloned().collect())
            .unwrap_or_default();

        let (spool, stream_id, marker_streams, new_sid, next_id) = match join {
            Some(sid) => {
                let sess = self.live_sessions.iter_mut().find(|s| s.id == sid).unwrap();
                let stream_id = sess.next_stream_id;
                sess.next_stream_id += 1;
                let spool = Arc::clone(&sess.spool);
                let declared = spool.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
                    .add_stream(stream_id, &desc.name, &desc.stream_type, sfreq as f64, &meta);
                if let Err(e) = declared {
                    self.live_notice(&format!("spool: {e:#}"));
                    return;
                }
                (spool, stream_id, Vec::new(), None, 0)
            }
            None => {
                let sid  = self.next_session_id;
                let path = session_spool_path(sid);
                let mut sp = match crate::io::xdf::write::XdfSpooler::create(&path) {
                    Ok(s)  => s,
                    Err(e) => { self.live_notice(&format!("spool: {e:#}")); return; }
                };
                // Ids are per-file: anchor = 1, one marker stream per selected source at 2…,
                // then signal joiners continue past the last marker id.
                if let Err(e) = sp.add_stream(ANCHOR_STREAM_ID, &desc.name, &desc.stream_type,
                                              sfreq as f64, &meta) {
                    self.live_notice(&format!("spool: {e:#}"));
                    return;
                }
                let mut marker_streams = Vec::new();
                let mut next = FIRST_MARKER_STREAM_ID;
                for md in &selected_markers {
                    if let Err(e) = sp.add_marker_stream(next, &md.name) {
                        self.live_notice(&format!("spool: {e:#}"));
                        return;
                    }
                    marker_streams.push(crate::io::lsl::MarkerStream { spool_id: next, desc: md.clone() });
                    next += 1;
                }
                self.next_session_id += 1;
                (Arc::new(std::sync::Mutex::new(sp)), ANCHOR_STREAM_ID, marker_streams, Some(sid), next)
            }
        };
        let is_anchor = new_sid.is_some();

        let (mtx, mrx) = std::sync::mpsc::channel();
        let worker = match crate::io::lsl::spawn_worker(
            &desc, stream_id, ring.clone(), Arc::clone(&spool), mtx, marker_streams) {
            Ok(w)  => w,
            Err(e) => { self.live_notice(&format!("LSL: {e}")); return; }
        };

        let id = self.next_doc_id;
        self.next_doc_id += 1;
        self.documents.push(Document::live(id, source, desc.name.clone()));
        let stream = LiveStream {
            doc: id, ring: ring.clone(), worker, origin_set: false,
            markers: is_anchor.then_some(mrx),   // only the anchor drains markers
        };
        let link_group = match (join, new_sid) {
            (Some(sid), _) => {
                self.live_sessions.iter_mut().find(|s| s.id == sid).unwrap().streams.push(stream);
                sid
            }
            (None, Some(sid)) => {
                self.live_sessions.push(LiveSession {
                    id: sid, streams: vec![stream], origin_local: None, spool,
                    next_stream_id: next_id,   // past the anchor + its marker streams
                });
                sid
            }
            // Unreachable: `new_sid` is `Some` exactly when `join` is `None`.
            (None, None) => return,
        };
        self.active_session = Some(link_group);
        self.lsl_new_session = false;   // subsequent connects join this session by default
        self.add_live_pane(id, link_group);
        // Keep the browser open (with its "Connecting…" spinner) until a multi-select batch
        // has fully drained; otherwise close it now.
        self.show_lsl = !self.lsl_connect_queue.is_empty();
    }

    /// Insert a following live plot pane for `doc_id`, linked to its session's group, and
    /// focus it.
    fn add_live_pane(&mut self, doc_id: DocId, link_group: SessionId) {
        self.add_session_pane(PlotView::new_live(doc_id, link_group));
    }

    /// Insert a *file* pane belonging to a session (the streams of one XDF), linked to its
    /// group and focused.  Same placement as a live stream's pane — a session's members sit
    /// side by side however they were sourced.
    pub(crate) fn add_linked_pane(&mut self, doc_id: DocId, link_group: SessionId) {
        self.add_session_pane(PlotView::new_linked(doc_id, link_group));
    }

    /// Place a session member's pane: split beside the existing content rather than
    /// stacking as a tab, so the streams sharing a clock are visible together — which is
    /// the entire point of linking them.
    fn add_session_pane(&mut self, view: PlotView) {
        let pane_id = self.tree.tiles.insert_pane(Pane::Plot(view));
        match self.tree.root {
            Some(root) => {
                let new_root = self.tree.tiles.insert_horizontal_tile(vec![root, pane_id]);
                self.tree.root = Some(new_root);
            }
            None => { self.tree.root = Some(self.tree.tiles.insert_tab_tile(vec![pane_id])); }
        }
        self.tree.make_active(|t, _| t == pane_id);
        self.focused = Some(pane_id);
    }

    /// Request a live stream to stop; its worker finalizes the spool and the swap
    /// to an ordinary recording happens in `finish_live` once the file is ready.  Other
    /// streams in the same session keep running.
    pub(crate) fn stop_live(&mut self, doc_id: DocId) {
        if let Some(st) = self.live_sessions.iter().flat_map(|s| &s.streams).find(|st| st.doc == doc_id) {
            st.worker.stop();
        }
    }

    /// Stop every stream in a session at once; each finalizes its spool and swaps to a file
    /// via `finish_live` as it lands.
    pub(crate) fn stop_session(&mut self, id: SessionId) {
        if let Some(sess) = self.live_sessions.iter().find(|s| s.id == id) {
            for st in &sess.streams { st.worker.stop(); }
        }
    }

    /// A live stream finished: reopen its spooled BDF as an ordinary source and
    /// swap it into the document (keeping the edit overlay, including live markers),
    /// so the whole offline suite applies.  The follow mode is turned off.  The stream is
    /// dropped from its session; the session ends (and stops being the join target) once
    /// its last stream finishes.
    fn finish_live(&mut self, id: DocId,
                   res: Result<crate::io::xdf::write::SpoolSnapshot, String>) {
        if let Some(si) = self.live_sessions.iter().position(|s| s.streams.iter().any(|st| st.doc == id)) {
            self.live_sessions[si].streams.retain(|st| st.doc != id);
            if self.live_sessions[si].streams.is_empty() {
                let sid = self.live_sessions.remove(si).id;
                if self.active_session == Some(sid) { self.active_session = None; }
            }
        }
        // Reopen this stream out of the shared session file, as far as it had been written
        // when the stream stopped.  The snapshot's length is what makes that safe while the
        // session's *other* streams keep appending: XDF only ever appends, so the prefix
        // below `len` is final.  See `xdf::read_prefix`.
        //
        // Read the prefix with *every* stream present (`&[]`), not just this one, then keep the
        // stream we stopped.  The session's `t = 0` is computed across all streams — the earliest
        // moment anything was recorded — so a single-stream reopen would anchor it to that
        // stream's own start (or the first marker) instead, shifting a later-starting stream's
        // whole timeline out of alignment with its session partners (visible when linked, and in
        // a session export).  This matches exactly what an opened-from-disk read of the finished
        // file computes; the extra streams are decoded as a cheap index and dropped here.
        let reopened = res.and_then(|snap| {
            crate::io::xdf::read_prefix(&snap.path, snap.len, &[])
                .map_err(|e| format!("reopen recording: {e:#}"))
                .and_then(|f| f.streams.into_iter().find(|s| s.id() == snap.stream_id)
                    .map(|s| (snap.path, s))
                    .ok_or_else(|| format!("stream {} is not in the recording", snap.stream_id)))
        });
        match reopened {
            Ok((path, reader)) => {
                let src: Arc<dyn crate::io::FiniteSource> = Arc::new(reader);
                if let Some(doc) = self.documents.iter_mut().find(|d| d.id == id) {
                    // The markers are already on the edit overlay, put there by `poll_live`
                    // as they arrived — so this must NOT seed annotations from the file, even
                    // though the file now contains them too.  `Document::live` sets
                    // `annotations_done`, which keeps `ensure_annotations` from ever running
                    // here; leave it set.  It looks like it would merely re-add what is
                    // already there, but `Edits::seed_annotations` *replaces* — and
                    // `XdfStream` has no `annotations()` of its own — so running it would
                    // silently wipe every marker of the session that just ended.
                    doc.info = Some(crate::ui::FileInfo {
                        name:          doc.file_name.clone().unwrap_or_default(),
                        format:        src.format(),
                        start_time:    src.start_time(),
                        size_bytes:    src.file_size(),
                        power_line_hz: None,
                        reference:     None,
                    });
                    doc.source        = Some(src);
                    doc.path          = Some(path);
                    doc.overview      = None;   // rebuild against the finite source
                    doc.overview_orig = None;
                    doc.overview_rx   = None;
                    doc.row_height    = None;
                    // Drop live-ASR state: the doc is now a finite recording, so (if ASR
                    // is still enabled) the offline whole-file path takes over cleanly.
                    doc.asr_live      = None;
                    doc.asr_source    = None;
                    doc.asr_for       = None;
                }
                for tile in self.tree.tiles.tiles_mut() {
                    if let Tile::Pane(Pane::Plot(v)) = tile {
                        if v.doc == id { v.follow = false; v.decoded_window = (f64::INFINITY, f64::INFINITY); }
                    }
                }
            }
            Err(e) => {
                if let Some(doc) = self.documents.iter_mut().find(|d| d.id == id) {
                    doc.error = Some(e);
                }
            }
        }
    }

    fn live_notice(&mut self, msg: &str) {
        self.notice = Some((msg.to_string(), std::time::Instant::now()));
    }

    // ── Focus accessors ───────────────────────────────────────────────────────
    fn focused_doc_id(&self) -> Option<DocId> {
        match self.tree.tiles.get(self.focused?)? {
            Tile::Pane(p) => Some(p.doc()),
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
        let infer_ready = self.focused_doc_id().is_some_and(|id| {
            let scoreable = self.documents.iter().find(|d| d.id == id)
                .is_some_and(|d| d.source.is_some() && !d.is_live());
            scoreable && self.tree.tiles.iter().any(|(_, t)|
                matches!(t, Tile::Pane(Pane::Infer(v)) if v.doc == id && v.model.is_some()))
        });
        crate::ui::toolbar::show(
            ctx,
            &crate::ui::toolbar::ToolbarState {
                has_file: fi.has_file,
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
                infer_ready,
                recent: &self.recent,
                theme_mode: self.theme_mode,
            },
        )
    }

    fn apply_toolbar_cmd(&mut self, cmd: AppCmd) {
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
        // Explicitly toggling any section from the toolbar reveals the tools
        // panel if it was hidden by its ✕.
        if cmd.toggle_info || cmd.toggle_annotations || cmd.toggle_crops
            || cmd.toggle_filters || cmd.toggle_montage || cmd.toggle_badchannels
            || cmd.toggle_preprocess
        {
            self.tools_panel_collapsed = false;
        }
        if cmd.toggle_info {
            self.show_info = !self.show_info;
        }
        if cmd.open_channel_types {
            self.show_channel_types = !self.show_channel_types;
        }
        if cmd.toggle_annotations {
            self.show_annotations = !self.show_annotations;
        }
        if cmd.toggle_crops {
            self.show_crops = !self.show_crops;
        }
        if cmd.toggle_filters {
            self.show_filters = !self.show_filters;
        }
        if cmd.toggle_montage {
            self.show_montage = !self.show_montage;
        }
        if cmd.toggle_badchannels {
            self.show_badchannels = !self.show_badchannels;
        }
        if cmd.toggle_preprocess {
            self.show_preprocess = !self.show_preprocess;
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
        if cmd.open_recipe {
            if let Some(id) = self.focused_doc_id() {
                self.add_recipe_pane(id);
            }
        }
        if cmd.open_infer {
            if let Some(id) = self.focused_doc_id() {
                self.add_infer_pane(id);
            }
        }
        // Toolbar quick actions: open/focus the pane, then hand it a pending action to run on
        // its next frame — where it has the egui context and the document it needs.
        if cmd.infer_load_model {
            if let Some(id) = self.focused_doc_id() {
                self.add_infer_pane(id);
                if let Some(v) = self.infer_view_mut(id) { v.pending = Some(PendingInfer::PickModel); }
            }
        }
        if cmd.infer_rerun {
            if let Some(id) = self.focused_doc_id() {
                self.add_infer_pane(id);
                if let Some(v) = self.infer_view_mut(id) { v.pending = Some(PendingInfer::Run); }
            }
        }
        if cmd.toggle_edit_mode {
            self.plot_mode = if self.plot_mode == PlotMode::Annotate {
                PlotMode::Normal
            } else {
                PlotMode::Annotate
            };
            self.ann_pending_onset = None;
            self.crop_pending = None;
        }
        if cmd.toggle_crop_mode {
            self.plot_mode = if self.plot_mode == PlotMode::Crop {
                PlotMode::Normal
            } else {
                PlotMode::Crop
            };
            self.ann_pending_onset = None;
            self.crop_pending = None;
        }
        if cmd.undo || cmd.redo {
            self.ann_buf_id = None;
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

        // Filters — the enabled filters' short labels, joined.
        let filt: Vec<String> = e.filters.iter().filter(|f| f.enabled)
            .map(|f| filter_label(f.kind)).collect();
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
                (true, format!("Re-ref ({})", refs.len())),
            Some(crate::montage::MontageSpec::Bipolar { pairs }) =>
                (true, format!("Bipolar ({})", pairs.len())),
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
            Some(s) if s.enabled => (true, format!("cutoff {:.0}", s.cutoff)),
            _ => (false, "Off".to_string()),
        };
        let asr = ProcessingRow {
            tool: ProcessingTool::Asr, icon: icon::BROOM, name: "ASR clean",
            active: asr_on, summary: asr_sum,
        };

        // Preprocess (resample / normalize, applied on export).
        let mut pp = Vec::new();
        if let Some(hz) = e.preprocess.resample_hz { pp.push(format!("{} Hz", fmt_hz(hz as f64))); }
        match e.preprocess.normalize {
            crate::io::Normalize::Off    => {}
            crate::io::Normalize::Robust => pp.push("robust-norm".to_string()),
            crate::io::Normalize::ZScore => pp.push("z-scored".to_string()),
        }
        let preprocess = ProcessingRow {
            tool: ProcessingTool::Preprocess, icon: icon::SLIDERS, name: "Preprocess",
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

        vec![filters, montage, badchans, asr, preprocess, crops]
    }

    fn show_inspector(&mut self, ctx: &egui::Context) {
        // Section state is Copy, passed by value so the data borrows below don't
        // conflict with mutating `self.sections`.
        let mut sections = self.sections;

        let active = self
            .focused_doc_id()
            .and_then(|id| self.documents.iter().position(|d| d.id == id))
            .unwrap_or(usize::MAX);

        // Source channel names of the focused file (owned, for edit closures).
        let src_names: Vec<String> = self
            .focused_view()
            .and_then(|v| v.cache.as_deref())
            .map(|c| c.channel_names.clone())
            .unwrap_or_default();
        let ch_scroll = self.focused_view().map_or(0, |v| v.ch_scroll);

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
                        let on = visible && vis_k >= ch_scroll && vis_k < ch_scroll + N_VISIBLE;
                        if visible {
                            vis_k += 1;
                        }
                        (name, visible, on)
                    })
                    .collect()
            })
            .unwrap_or_default();

        // Owned file rows so no `self` borrow is held during `show`.
        let file_rows: Vec<(String, &'static str, bool, bool, bool)> = self
            .documents
            .iter()
            .map(|d| {
                (
                    d.file_name.clone().unwrap_or_else(|| "(unnamed)".into()),
                    // The source's own answer, not the filename's: a stopped live session is
                    // an XDF called whatever the stream was, and an EDF is read by the BDF
                    // reader but is still an EDF.  Empty until the source lands.
                    d.source.as_ref().map_or("", |s| s.format()),
                    d.loading.is_some(),
                    d.error.is_some(),
                    d.dirty,
                )
            })
            .collect();

        // Dataset browser rows (owned, so no `self` borrow is held during `show`).
        // `(dataset_name, [(subject_label, rest_label, ext, supported, open)])`.
        let ds_owned: Vec<(String, Vec<(String, String, String, bool, bool)>)> = self
            .datasets
            .iter()
            .map(|ds| {
                let recs = ds
                    .recordings
                    .iter()
                    .map(|r| {
                        let sub = r.entities.sub.as_deref()
                            .map(|s| format!("sub-{s}"))
                            .unwrap_or_else(|| "(no subject)".into());
                        let open = self.documents.iter()
                            .any(|d| d.is_whole_file(&r.path));
                        (sub, rest_label(&r.entities), r.ext().to_string(), r.is_supported(), open)
                    })
                    .collect();
                (ds.name.clone(), recs)
            })
            .collect();
        let rec_views: Vec<Vec<side_panel::RecordingRow>> = ds_owned
            .iter()
            .map(|(_, recs)| {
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
                .map(|(name, format, loading, failed, dirty)| side_panel::FileEntry {
                    name,
                    format,
                    loading: *loading,
                    failed: *failed,
                    dirty: *dirty,
                })
                .collect();
            let datasets: Vec<side_panel::DatasetView> = ds_owned
                .iter()
                .zip(&rec_views)
                .map(|((name, _), rows)| side_panel::DatasetView { name, recordings: rows })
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
        // A row click opens (or closes) that feature's editor dialog.
        if let Some(tool) = res.toggle_processing {
            use side_panel::ProcessingTool as P;
            // If the panel was hidden by its ✕, any step click just re-opens it
            // with the previous selection intact (no toggle on the reveal click).
            if self.tools_panel_collapsed {
                self.tools_panel_collapsed = false;
            } else {
                match tool {
                    P::Filters     => self.show_filters     = !self.show_filters,
                    P::Montage     => self.show_montage     = !self.show_montage,
                    P::BadChannels => self.show_badchannels = !self.show_badchannels,
                    P::Asr         => self.show_asr         = !self.show_asr,
                    P::Preprocess  => self.show_preprocess  = !self.show_preprocess,
                    P::Crops       => self.show_crops       = !self.show_crops,
                }
            }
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
                let max = visible_total.saturating_sub(N_VISIBLE);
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
            egui::CentralPanel::default().show(ctx, |ui| {
                ui.centered_and_justified(|ui| {
                    ui.label(
                        egui::RichText::new("Open a .bdf, .edf, or .xdf file to get started.")
                            .size(crate::ui::theme::text::PLACEHOLDER)
                            .color(crate::ui::theme::text_faint()),
                    );
                });
            });
            return;
        }

        let analysis_inputs = self.build_analysis_inputs();
        let mut recipe_meta: Option<(DocId, panes::RecipeMeta)> = None;
        let mut stop_req: Option<DocId> = None;
        let mut stop_session_req: Option<SessionId> = None;
        let mut calibrate_asr_req: Option<DocId> = None;
        // Sessions holding more than one stream — the only ones offered a "Stop session".
        let session_multi: std::collections::HashSet<SessionId> = self.live_sessions.iter()
            .filter(|s| s.streams.len() > 1).map(|s| s.id).collect();
        {
            let Self {
                tree,
                documents,
                ann_pending_onset,
                crop_pending,
                focused,
                plot_mode,
                recipe,
                plot_gl,
                ..
            } = self;
            let mode = *plot_mode;
            egui::CentralPanel::default().show(ctx, |ui| {
                let mut behavior = panes::PaneBehavior {
                    documents,
                    mode,
                    pending_onset: ann_pending_onset,
                    crop_pending,
                    analysis: &analysis_inputs,
                    recipe,
                    recipe_meta: &mut recipe_meta,
                    stop_live: &mut stop_req,
                    stop_session: &mut stop_session_req,
                    session_multi: &session_multi,
                    calibrate_asr: &mut calibrate_asr_req,
                    plot_gl,
                    new_focus: None,
                };
                tree.ui(&mut behavior, ui);
                if let Some(nf) = behavior.new_focus {
                    *focused = Some(nf);
                }
            });
        }
        if let Some((doc_id, meta)) = recipe_meta {
            self.handle_recipe_meta(doc_id, meta);
        }
        if let Some(sid) = stop_session_req {
            self.stop_session(sid);
        }
        if let Some(doc_id) = stop_req {
            self.stop_live(doc_id);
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

    /// Insert a new plot pane for `doc_id` into the tree and focus it.
    pub(crate) fn add_pane(&mut self, doc_id: DocId) {
        self.insert_pane(Pane::Plot(PlotView::new(doc_id)));
    }

    /// Open a topomap for `doc_id` as a split to the *right* of the current
    /// content (not a new tab), focusing an existing one instead of duplicating.
    /// Focus the existing pane matching `is_match` for this doc, or insert
    /// `make_pane` as a horizontal split to the *right* of the current content (a
    /// fresh tab tree when the workspace is empty).  The shared body every
    /// `add_*_pane` wraps, so "open or focus, never duplicate" lives in one place.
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
        match self.tree.root {
            // Wrap the current root and the new pane in a horizontal split.
            Some(root) => {
                let new_root = self.tree.tiles.insert_horizontal_tile(vec![root, pane_id]);
                self.tree.root = Some(new_root);
            }
            None => {
                let root = self.tree.tiles.insert_tab_tile(vec![pane_id]);
                self.tree.root = Some(root);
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

    /// Open a Recipe pane for `doc_id` as a right-split, focusing an existing one
    /// instead of duplicating.  Mirrors `add_ica_pane`.  The recipe *data* is the
    /// shared `self.recipe`; the pane is bound to `doc_id` only as its Extract /
    /// Apply target.
    pub(crate) fn add_recipe_pane(&mut self, doc_id: DocId) {
        self.open_or_focus_pane(|p| matches!(p, Pane::Recipe(v) if v.doc == doc_id),
                                || Pane::Recipe(RecipeView::new(doc_id)));
    }

    /// Open (or focus) the model-inference pane for a document.
    /// The inference pane's view for `doc_id`, if one is open — so a toolbar quick action can
    /// hand it a [`PendingInfer`] to act on next frame.
    fn infer_view_mut(&mut self, doc_id: DocId) -> Option<&mut InferView> {
        let tid = self.tree.tiles.iter().find_map(|(id, t)| match t {
            Tile::Pane(Pane::Infer(v)) if v.doc == doc_id => Some(*id),
            _ => None,
        })?;
        match self.tree.tiles.get_mut(tid) {
            Some(Tile::Pane(Pane::Infer(v))) => Some(v),
            _ => None,
        }
    }

    pub(crate) fn add_infer_pane(&mut self, doc_id: DocId) {
        self.open_or_focus_pane(|p| matches!(p, Pane::Infer(v) if v.doc == doc_id),
                                || Pane::Infer(InferView::new(doc_id)));
    }

    /// Run a recipe pane's meta action after the tree has rendered (it needs full
    /// `App` access the pane closure can't have): replace the recipe from a file's
    /// edits, apply it to a file, or save / load it to `.json`.
    fn handle_recipe_meta(&mut self, doc_id: DocId, meta: panes::RecipeMeta) {
        use panes::RecipeMeta;
        match meta {
            RecipeMeta::Extract => {
                if let Some(doc) = self.documents.iter().find(|d| d.id == doc_id) {
                    let name = self.recipe.name.clone();
                    self.recipe = crate::recipe::Recipe::from_edits(&doc.edits);
                    self.recipe.name = name;      // an extract keeps the current name
                    self.invalidate_recipe_panes();
                }
            }
            RecipeMeta::Apply => {
                // Clone the recipe so the commit closure doesn't borrow `self`.
                let recipe = self.recipe.clone();
                if let Some(doc) = self.documents.iter_mut().find(|d| d.id == doc_id) {
                    doc.commit(|e| recipe.apply_to(e));
                }
                // Bad channels can't be resolved without the file's data — defer to
                // the background detector (applied in `poll_background`).
                self.pending_badchan_apply = recipe.wants_auto_badchan().then_some(doc_id);
            }
            RecipeMeta::Save => {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("Recipe", &["json"])
                    .set_file_name("recipe.json")
                    .save_file()
                {
                    match serde_json::to_string_pretty(&self.recipe) {
                        Ok(json) => if let Err(e) = std::fs::write(&path, json) {
                            self.save_error = Some(format!("Could not write recipe: {e}"));
                        },
                        Err(e) => self.save_error = Some(format!("Could not serialize recipe: {e}")),
                    }
                }
            }
            RecipeMeta::Load => self.load_recipe_from_file(),
        }
    }

    /// Pick a recipe `.json` and load it as the working recipe (shared by the recipe
    /// pane's Load button and the batch dialog).  Errors surface in `save_error`.
    fn load_recipe_from_file(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("Recipe", &["json"])
            .pick_file()
        {
            match std::fs::read_to_string(&path)
                .map_err(|e| e.to_string())
                .and_then(|s| serde_json::from_str::<crate::recipe::Recipe>(&s).map_err(|e| e.to_string()))
            {
                Ok(r)  => { self.recipe = r; self.invalidate_recipe_panes(); }
                Err(e) => self.save_error = Some(format!("Could not load recipe: {e}")),
            }
        }
    }

    /// Open the batch-run dialog for dataset `di` (config phase; Run spawns the job).
    fn open_batch_dialog(&mut self, di: usize) {
        let Some(ds) = self.datasets.get(di) else { return };
        let (name, root) = (ds.name.clone(), ds.root.clone());
        let pipeline_buf = batch::sanitize(&self.recipe.name);
        self.batch = Some(Batch {
            dataset_idx: di, dataset_name: name, root, pipeline_buf,
            derivatives: true, flat_dir: None, job: None,
        });
    }

    /// Spawn the batch worker for the configured dialog, snapshotting the recipe +
    /// recordings into the thread (both `Clone`/`Send`).
    fn start_batch(&mut self) {
        let (idx, derivatives, flat_dir, pipeline_raw) = match &self.batch {
            Some(b) if b.job.is_none() => (b.dataset_idx, b.derivatives, b.flat_dir.clone(), b.pipeline_buf.clone()),
            _ => return,
        };
        let layout = if derivatives {
            OutputLayout::Derivatives
        } else {
            match flat_dir { Some(d) => OutputLayout::Flat(d), None => return }
        };
        let Some(ds) = self.datasets.get(idx) else { self.batch = None; return };
        let (recordings, root) = (ds.recordings.clone(), ds.root.clone());
        let pipeline = batch::sanitize(&pipeline_raw);
        let recipe = self.recipe.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || batch::run(recipe, recordings, root, layout, pipeline, tx));
        if let Some(b) = self.batch.as_mut() {
            b.job = Some(BatchJob { rx, total: 0, statuses: Vec::new(), done: false });
        }
    }

    /// Drain the batch worker's progress channel into the dialog's job state; toast
    /// a one-line summary once when it finishes.
    fn poll_batch(&mut self, ctx: &egui::Context) {
        let mut just_done = false;
        if let Some(job) = self.batch.as_mut().and_then(|b| b.job.as_mut()) {
            if job.done { return; }
            loop {
                match job.rx.try_recv() {
                    Ok(BatchMsg::Started { total }) => job.total = total,
                    Ok(BatchMsg::File { status }) => job.statuses.push(status),
                    Ok(BatchMsg::Done) => { job.done = true; just_done = true; break; }
                    Err(std::sync::mpsc::TryRecvError::Empty) => break,
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => { job.done = true; just_done = true; break; }
                }
            }
            if !job.done { ctx.request_repaint(); }
        }
        if just_done {
            let summary = self.batch.as_ref().and_then(|b| b.job.as_ref()).map(|job| {
                let ok = job.statuses.iter().filter(|s| s.result.is_ok()).count();
                (ok, job.statuses.len() - ok)
            });
            if let Some((ok, bad)) = summary {
                self.set_notice(format!("Batch: {ok} ok, {bad} failed"));
            }
            ctx.request_repaint();
        }
    }

    /// Force every recipe pane to reseed its edit buffers (after the recipe is
    /// replaced wholesale by an extract or a load).
    fn invalidate_recipe_panes(&mut self) {
        for (_, tile) in self.tree.tiles.iter_mut() {
            if let Tile::Pane(Pane::Recipe(v)) = tile {
                v.invalidate();
            }
        }
    }

    /// Insert `pane` into the tree (as a new tab of the root container, creating
    /// the root if needed) and focus it.
    fn insert_pane(&mut self, pane: Pane) {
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

        // Channel-types editor (manual kind/unit overrides).
        if self.show_channel_types {
            self.show_channel_types_window(ctx);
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
        let base: Vec<crate::signal::ChannelMeta> = doc.source.as_ref()
            .and_then(|s| s.channel_meta().map(<[_]>::to_vec))
            .unwrap_or_else(|| doc.source.as_ref()
                .map(|s| s.channel_names().iter().map(|n| crate::signal::ChannelMeta::eeg(n)).collect())
                .unwrap_or_default());
        // Rows: (src, name, resolved-kind, resolved-unit, is-overridden).
        let rows: Vec<(usize, String, K, String, bool)> = base.iter().enumerate().map(|(i, m)| {
            let ov = doc.edits.channel_kind(i);
            let eff = doc.edits.effective_meta(&base);
            (i, m.name.clone(), eff[i].kind, eff[i].unit.clone(), ov.is_some())
        }).collect();

        const KINDS: &[(K, &str)] = &[
            (K::Eeg, "EEG"), (K::Eog, "EOG"), (K::Ecg, "ECG"), (K::Emg, "EMG"),
            (K::Accel, "Accel"), (K::Gyro, "Gyro"), (K::Mag, "Mag"),
            (K::Quat, "Quaternion"), (K::Euler, "Euler"),
            (K::Ppg, "PPG"), (K::Eda, "EDA"), (K::Resp, "Resp"),
            (K::Spo2, "SpO₂"), (K::Position, "Position"), (K::Snore, "Snore"), (K::Temp, "Temp"),
            (K::Misc, "Other"),
        ];
        let kind_name = |k: K| KINDS.iter().find(|(kk, _)| *kk == k).map_or("Other", |(_, n)| *n);

        let mut open = true;
        let mut set:   Vec<(usize, K)>       = Vec::new();   // channel → new kind
        let mut unit:  Vec<(usize, String)>  = Vec::new();   // channel → new unit
        let mut clear: Vec<usize>            = Vec::new();   // channel → drop override

        egui::Window::new(format!("{}  Channel types", egui_phosphor::regular::SLIDERS_HORIZONTAL))
            .collapsible(false)
            .resizable(true)
            .default_width(360.0)
            .open(&mut open)
            .show(ctx, |ui| {
                ui.label(egui::RichText::new(
                    "Assign what each channel is.  Leave the unit blank to use the kind's \
                     default; type the real unit (e.g. mg) to record it at full precision.")
                    .small().color(theme::text_muted()));
                ui.add_space(theme::space::SM);

                egui::ScrollArea::vertical().max_height(420.0).show(ui, |ui| {
                    egui::Grid::new("ch_types_grid").num_columns(4).spacing([8.0, 4.0])
                        .striped(true).show(ui, |ui| {
                        for (src, name, kind, u, overridden) in &rows {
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

        // Apply after the UI, so the `self`/doc borrow above is done.
        if let Some(doc) = self.focused_doc_mut() {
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

    /// The LSL connect browser: list resolved streams as themed cards (name /
    /// The XDF stream picker, when a scanned file is waiting on a choice.
    ///
    /// The window owns no decision: `ui::xdf::show` reports what was clicked and this
    /// applies it, so the borrow of `self` never overlaps the render closure.
    fn show_xdf_window(&mut self, ctx: &egui::Context) {
        let Some(pick) = self.xdf_pick.as_ref() else { return };
        let file = pick.path.file_name().and_then(|n| n.to_str()).unwrap_or("XDF").to_string();
        let r = crate::ui::xdf::show(ctx, &file, &pick.streams, &pick.selected);

        if !r.open.is_empty() {
            let path = pick.path.clone();
            self.open_xdf_streams(&path, r.open);
            self.xdf_pick = None;      // the choice is made; the picker's work is done
        } else if !r.keep {
            self.xdf_pick = None;
        } else if let Some(p) = self.xdf_pick.as_mut() {
            p.selected = r.picked;
        }
    }

    /// type / rate / channels), with Refresh and a Connect action per signal stream.
    fn show_lsl_window(&mut self, ctx: &egui::Context) {
        use crate::ui::theme;
        use egui_phosphor::regular as icon;
        let mut open = true;
        let mut refresh = false;
        // Selected streams (mirrored so the render closure can toggle without borrowing
        // `self`), and the batch to connect when the footer button is pressed.
        let mut selected = self.lsl_selected.clone();
        let mut marker_pick = self.lsl_marker.clone();
        let mut connect_batch: Vec<crate::io::lsl::StreamDesc> = Vec::new();
        // Additive join: a new connect joins the active session unless the user opts out.
        // Only offered once a session actually exists to join.
        let active = self.active_session.filter(|sid| self.live_sessions.iter().any(|s| s.id == *sid));
        let mut new_session = self.lsl_new_session;

        egui::Window::new(format!("{}  Connect live stream", icon::BROADCAST))
            .collapsible(false)
            .resizable(false)
            .default_width(420.0)
            .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
            .open(&mut open)
            .show(ctx, |ui| {
                ui.spacing_mut().item_spacing.y = theme::space::SM;

                if !crate::io::lsl::AVAILABLE {
                    lsl_unavailable_note(ui);
                    return;
                }

                // ── Header: title + stream count, Refresh on the right ────────────
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new("Live streams")
                        .size(theme::text::HEADING).strong().color(theme::text_primary()));
                    if let Ok(streams) = &self.lsl_streams {
                        if !streams.is_empty() {
                            ui.label(egui::RichText::new(format!("({})", streams.len()))
                                .color(theme::text_faint()));
                        }
                    }
                    let scanning = self.lsl_resolving.is_some();
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if scanning {
                            crate::ui::loading::Busy::new("Scanning").inline(ui, 14.0, true);
                        } else if ui.button(format!("{}  Refresh", icon::ARROWS_CLOCKWISE))
                            .on_hover_text("Re-scan the network for LSL sources")
                            .clicked() { refresh = true; }
                    });
                });
                ui.label(egui::RichText::new("Lab Streaming Layer sources on the network")
                    .small().color(theme::text_muted()));
                ui.add_space(theme::space::XS);
                ui.separator();
                ui.add_space(theme::space::XS);

                // With a session already live, connecting a stream *joins* it (shared
                // session clock + linked panes) unless the user asks for a fresh session.
                if active.is_some() {
                    ui.checkbox(&mut new_session, "Start a new session")
                        .on_hover_text("Off: the next stream joins the current live session — \
                                        shared clock, time-linked panes.\n\
                                        On: it starts a separate session.");
                    ui.add_space(theme::space::XS);
                }

                // ── Body: connecting / scanning / error / empty / list ────────────
                // A connect in progress takes over the body with its own spinner — the
                // immediate feedback the Connect click was missing.
                if let Some((name, _)) = &self.lsl_connecting {
                    let rect = ui.available_rect_before_wrap();
                    let rect = egui::Rect::from_min_size(rect.min, egui::vec2(rect.width(), 96.0));
                    ui.allocate_rect(rect, egui::Sense::hover());
                    crate::ui::loading::Busy::new(&format!("Connecting to {name}…"))
                        .centered(ui, rect);
                    return;
                }
                if self.lsl_resolving.is_some() {
                    // First scan (nothing to show yet) → a centered spinner; a re-scan
                    // over an existing list keeps the list visible under the header spinner.
                    let showing = matches!(&self.lsl_streams, Ok(s) if !s.is_empty());
                    if !showing {
                        let rect = ui.available_rect_before_wrap();
                        let rect = egui::Rect::from_min_size(rect.min, egui::vec2(rect.width(), 96.0));
                        ui.allocate_rect(rect, egui::Sense::hover());
                        crate::ui::loading::Busy::new("Scanning for streams").centered(ui, rect);
                        return;
                    }
                }
                match &self.lsl_streams {
                    Err(e) => lsl_state_note(ui, icon::WARNING_CIRCLE, theme::error(), e),
                    Ok(streams) if streams.is_empty() => lsl_state_note(
                        ui, icon::WIFI_SLASH, theme::text_faint(),
                        "No streams found. Start an LSL source, then Refresh.",
                    ),
                    Ok(streams) => {
                        // The marker stream currently in effect (for the radios' selected
                        // state): every selected marker stream is recorded (default: all).
                        let marker_keys: Vec<String> = streams.iter()
                            .filter(|s| s.is_marker()).map(|s| s.key().to_string()).collect();
                        egui::ScrollArea::vertical().auto_shrink([false, true]).max_height(340.0)
                            .show(ui, |ui| {
                                for s in streams {
                                    if s.is_signal() {
                                        let mut sel = selected.contains(&s.source_id);
                                        lsl_stream_card(ui, s, &mut sel);
                                        if sel { selected.insert(s.source_id.clone()); }
                                        else   { selected.remove(&s.source_id); }
                                    } else {
                                        // Marker stream: a checkbox includes it in the session's
                                        // markers (several may be captured, all on the anchor).
                                        let mut sel = marker_pick.contains(s.key());
                                        if lsl_marker_card(ui, s, &mut sel) {
                                            marker_pick.toggle(s.key(), sel, &marker_keys);
                                        }
                                    }
                                }
                            });
                        // Footer: connect the checked streams together as one session.
                        let picked: Vec<&crate::io::lsl::StreamDesc> = streams.iter()
                            .filter(|s| s.is_signal() && selected.contains(&s.source_id)).collect();
                        ui.add_space(theme::space::XS);
                        ui.separator();
                        ui.add_space(theme::space::XS);
                        ui.horizontal(|ui| {
                            let label = match picked.len() {
                                0 => "Connect".to_string(),
                                1 => "Connect 1 stream".to_string(),
                                n => format!("Connect {n} streams"),
                            };
                            if ui.add_enabled(!picked.is_empty(),
                                egui::Button::new(egui::RichText::new(label).strong())).clicked()
                            {
                                connect_batch = picked.iter().map(|s| (*s).clone()).collect();
                            }
                            if picked.len() > 1 {
                                ui.label(egui::RichText::new("→ one session, shared clock")
                                    .small().color(theme::text_muted()));
                            }
                        });
                    }
                }
            });

        self.lsl_new_session = new_session;
        self.lsl_selected = selected;
        self.lsl_marker = marker_pick;
        if refresh { self.resolve_lsl(); }
        // Queue the batch and kick off the first; the rest join it via additive join.
        if !connect_batch.is_empty() {
            self.lsl_selected.clear();
            self.lsl_connect_queue = connect_batch;
            self.pump_connect_queue();
        }
        if !open { self.show_lsl = false; }
    }

    /// The "Run recipe on dataset" modal: a config phase (pick pipeline name +
    /// output layout, Run) then a running/done phase (progress + per-file status).
    fn show_batch_window(&mut self, ctx: &egui::Context) {
        use crate::ui::theme;
        let ok_color = egui::Color32::from_rgb(70, 170, 100);
        let recipe_name = self.recipe.name.clone();
        let mut open = true;
        let (mut run, mut load, mut pick_folder, mut close) = (false, false, false, false);
        if let Some(batch) = self.batch.as_mut() {
            egui::Window::new("Run recipe on dataset")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
                .open(&mut open)
                .show(ctx, |ui| {
                    ui.set_min_width(380.0);
                    ui.label(egui::RichText::new(&batch.dataset_name).strong());
                    ui.separator();
                    match &batch.job {
                        None => {
                            ui.horizontal(|ui| {
                                ui.label("Recipe:");
                                ui.label(egui::RichText::new(&recipe_name).italics());
                                if ui.button("Load…").on_hover_text("Load a recipe .json to run").clicked() {
                                    load = true;
                                }
                            });
                            ui.horizontal(|ui| {
                                ui.label("Pipeline name:");
                                ui.text_edit_singleline(&mut batch.pipeline_buf);
                            });
                            ui.add_space(theme::space::SM);
                            ui.label("Output");
                            ui.radio_value(&mut batch.derivatives, true, "BIDS derivatives tree");
                            ui.radio_value(&mut batch.derivatives, false, "Flat folder");
                            if !batch.derivatives {
                                ui.horizontal(|ui| {
                                    if ui.button("Choose folder…").clicked() { pick_folder = true; }
                                    let f = batch.flat_dir.as_ref()
                                        .map(|p| p.display().to_string()).unwrap_or_else(|| "(none)".into());
                                    ui.label(egui::RichText::new(f).small().color(theme::text_muted()));
                                });
                            }
                            let pipeline = crate::app::batch::sanitize(&batch.pipeline_buf);
                            let preview = if batch.derivatives {
                                format!("{}/derivatives/{}/sub-*/…", batch.root.display(), pipeline)
                            } else {
                                batch.flat_dir.as_ref().map(|p| p.display().to_string())
                                    .unwrap_or_else(|| "(choose a folder)".into())
                            };
                            ui.add_space(theme::space::XS);
                            ui.label(egui::RichText::new(preview).small().color(theme::text_muted()));
                            ui.add_space(theme::space::MD);
                            ui.horizontal(|ui| {
                                let ready = batch.derivatives || batch.flat_dir.is_some();
                                if ui.add_enabled(ready, egui::Button::new("Run")).clicked() { run = true; }
                                if ui.button("Cancel").clicked() { close = true; }
                            });
                        }
                        Some(job) => {
                            let done = job.statuses.len();
                            ui.add_space(theme::space::XS);
                            ui.label(format!("{done} / {} processed", job.total));
                            let frac = if job.total == 0 { 0.0 } else { done as f32 / job.total as f32 };
                            ui.add(egui::ProgressBar::new(frac).desired_width(360.0));
                            ui.add_space(theme::space::XS);
                            egui::ScrollArea::vertical().max_height(220.0).auto_shrink([false, false]).show(ui, |ui| {
                                for s in &job.statuses {
                                    ui.horizontal(|ui| {
                                        match &s.result {
                                            Ok(_)  => ui.colored_label(ok_color, "✓"),
                                            Err(_) => ui.colored_label(theme::error(), "✗"),
                                        };
                                        ui.label(egui::RichText::new(&s.name).small());
                                    });
                                    if let Err(e) = &s.result {
                                        ui.label(egui::RichText::new(format!("    {e}")).small().color(theme::error()));
                                    }
                                }
                            });
                            ui.add_space(theme::space::SM);
                            if job.done {
                                let ok = job.statuses.iter().filter(|s| s.result.is_ok()).count();
                                let bad = job.statuses.len() - ok;
                                ui.label(egui::RichText::new(format!("Done — {ok} ok, {bad} failed.")).strong());
                                if ui.button("Close").clicked() { close = true; }
                            } else {
                                ui.label(egui::RichText::new("Processing…").color(theme::text_muted()));
                            }
                        }
                    }
                });
        }
        if !open { close = true; }
        if load { self.load_recipe_from_file(); }
        if pick_folder {
            if let Some(dir) = rfd::FileDialog::new().set_title("Batch output folder").pick_folder() {
                if let Some(b) = self.batch.as_mut() { b.flat_dir = Some(dir); }
            }
        }
        if run {
            self.start_batch();
        } else if close {
            self.batch = None;
        }
    }

    // ── Right tools panel (File info / Crop / Annotations) ────────────────────
    /// Render the right tools panel with whichever tool sections the toolbar has
    /// turned on.  Snapshots all needed data into owned locals first, so the
    /// document borrows are released before the editor buffers (other `self`
    /// fields) are borrowed mutably for the panel call.
    fn show_tools_panel(&mut self, ctx: &egui::Context) {
        let has_file = self.focused_doc().is_some_and(|d| d.info.is_some());
        let ann_ready = self
            .focused_doc()
            .is_some_and(|d| d.annotations_done && d.info.is_some());

        let show_info = self.show_info && has_file;
        let show_crops = self.show_crops && has_file;
        let show_filters = self.show_filters && has_file;
        let show_montage = self.show_montage && has_file;
        let show_badchannels = self.show_badchannels && has_file;
        let show_asr = self.show_asr && has_file;
        let show_preprocess = self.show_preprocess && has_file;
        let show_ann = self.show_annotations && ann_ready;
        if !(show_info || show_crops || show_filters || show_montage || show_badchannels || show_asr || show_preprocess || show_ann)
        {
            return;
        }
        // Hidden by its ✕: keep the `show_*` selections but don't render the
        // panel.  A processing-step click in the left inspector re-opens it.
        if self.tools_panel_collapsed {
            return;
        }

        // Reseed editor buffers when the selection changed (no-ops otherwise).
        if show_crops {
            self.sync_crop_buffers();
        }
        if show_filters {
            self.sync_filter_buffers();
        }
        if show_ann {
            self.sync_ann_buffers();
        }

        // ── Owned snapshots (release &self borrows) ───────────────────────────
        let info: Option<crate::ui::FileInfo> = self.focused_doc().and_then(|d| d.info.clone());
        let info_cache: Option<Arc<PlotCache>> = {
            let view_cache = self.focused_view().and_then(|v| v.cache.clone());
            self.focused_doc()
                .and_then(|d| d.overview.clone())
                .or(view_cache)
        };
        // Prefer the focused plot view's cache, but fall back to the focused
        // document's overview / source: a viewport-less pane (ICA, ASR, spectrum…)
        // has no view cache, and a 0-length `duration` would invert the tools
        // panel's duration-bounded ranges (e.g. ASR's `calib_len.clamp(5.0, dur)`).
        let duration = self
            .focused_view()
            .and_then(|v| v.cache.as_deref())
            .map(|c| c.duration_s)
            .or_else(|| self.focused_doc().and_then(|d| {
                d.overview.as_ref().map(|c| c.duration_s)
                    .or_else(|| d.source.as_ref().map(|s| s.duration_s()))
            }))
            .unwrap_or(0.0);

        let (crop_owned, crop_selected) = self
            .focused_doc()
            .map(|doc| {
                let rows: Vec<(u64, f64, f64, String)> = doc
                    .edits
                    .crops
                    .iter()
                    .map(|c| (c.id, c.start_s, c.end_s, c.name.clone()))
                    .collect();
                (rows, doc.crop_selected)
            })
            .unwrap_or_default();

        let (ann_owned, ann_selected) = self
            .focused_doc()
            .map(|doc| {
                let rows: Vec<(u64, f64, f64, String)> = doc
                    .edits
                    .annotations
                    .iter()
                    .map(|a| (a.id, a.onset_s, a.duration_s, a.text.clone()))
                    .collect();
                (rows, doc.selected)
            })
            .unwrap_or_default();

        let filter_rows: Vec<crate::ui::filters::FilterRow> = self
            .focused_doc()
            .map(|d| {
                d.edits
                    .filters
                    .iter()
                    .map(|f| crate::ui::filters::FilterRow {
                        enabled: f.enabled,
                        kind: f.kind,
                    })
                    .collect()
            })
            .unwrap_or_default();
        let filter_selected = self.filter_selected.filter(|&i| i < filter_rows.len());
        let filter_nyquist = self
            .focused_doc()
            .and_then(|d| d.source.as_ref().map(|s| s.sfreq() as f64 * 0.5))
            .unwrap_or(0.0);

        // Montage snapshot: the active spec + the *source* channel names its
        // references index into (not the cache's, which may be montage names).
        let montage_spec: Option<crate::montage::MontageSpec> =
            self.focused_doc().and_then(|d| d.edits.montage.clone());
        let montage_names: Vec<String> = self
            .focused_doc()
            .and_then(|d| d.source.as_ref().map(|s| s.channel_names().to_vec()))
            .unwrap_or_default();

        // Bad-channel snapshot: the cached detection metrics (Arc-cloned so it
        // outlives the render borrow) + the source indices currently flagged bad.
        let badchan_data: Option<Arc<BadChanData>> =
            self.focused_doc().and_then(|d| d.badchan.value.clone());
        let bad_channels: Vec<usize> = self
            .focused_doc()
            .and_then(|d| d.edits.interp.as_ref().map(|s| s.bad.clone()))
            .unwrap_or_default();

        // ASR snapshot: committed spec + whether a clean buffer is ready / building.
        let asr_spec = self.focused_doc().map(|d| d.edits.asr.unwrap_or_default()).unwrap_or_default();
        let (asr_computing, asr_active) = self
            .focused_doc()
            .map(|d| (d.asr_rx.is_some(), d.asr_source.is_some()))
            .unwrap_or((false, false));

        // Preprocess snapshot: the source rate + the committed resample/normalize.
        let (pp_source_hz, pp_resample, pp_normalize) = self
            .focused_doc()
            .map(|d| {
                let hz = d.source.as_ref().map_or(0.0, |s| s.sfreq() as f64);
                (
                    hz,
                    d.edits.preprocess.resample_hz,
                    d.edits.preprocess.normalize,
                )
            })
            .unwrap_or((0.0, None, crate::io::Normalize::Off));

        let crop_rows: Vec<crate::ui::crop::CropRow> = crop_owned
            .iter()
            .map(|(id, s, e, name)| crate::ui::crop::CropRow {
                id: *id,
                start_s: *s,
                end_s: *e,
                name,
            })
            .collect();
        let ann_rows: Vec<crate::ui::annotations::AnnRow> = ann_owned
            .iter()
            .map(|(id, onset, dur, text)| crate::ui::annotations::AnnRow {
                id: *id,
                onset_s: *onset,
                duration_s: *dur,
                text,
            })
            .collect();

        // ── Render (borrow only the buffer fields + fold state) ───────────────
        let per_region = self.export_per_region;
        let res = {
            let Self {
                tool_sections,
                crop_name_buf,
                crop_start_buf,
                crop_end_buf,
                filter_cutoff_buf,
                filter_low_buf,
                filter_high_buf,
                filter_freq_buf,
                filter_q_buf,
                filter_order_buf,
                montage_pair_a,
                montage_pair_b,
                asr_cutoff_buf,
                asr_calib_len_buf,
                asr_calib_start_buf,
                asr_calib_auto_buf,
                preprocess_rate_buf,
                ann_onset_buf,
                ann_label_buf,
                ann_duration_buf,
                ..
            } = self;
            crate::ui::tools_panel::show(
                ctx,
                crate::ui::tools_panel::PanelInput {
                    show_info,
                    info: info.as_ref(),
                    info_cache: info_cache.as_deref(),
                    show_crops,
                    crop_rows: &crop_rows,
                    crop_selected,
                    crop_per_region: per_region,
                    duration,
                    show_filters,
                    filter_rows: &filter_rows,
                    filter_selected,
                    filter_nyquist,
                    show_montage,
                    montage: crate::ui::montage::MontageView {
                        spec: montage_spec.as_ref(),
                        channel_names: &montage_names,
                    },
                    show_badchannels,
                    badchannels: crate::ui::badchannels::BadChannelsView {
                        metrics: badchan_data.as_deref().map(|d| d.metrics.as_slice()),
                        bad: &bad_channels,
                        channel_names: &montage_names,
                    },
                    show_asr,
                    asr: crate::ui::asr::AsrView {
                        enabled:       asr_spec.enabled,
                        cutoff:        asr_spec.cutoff,
                        calib_len_s:   asr_spec.calib_len_s,
                        calib_start_s: asr_spec.calib_start_s,
                        duration_s:    duration,
                        computing:     asr_computing,
                        active:        asr_active,
                    },
                    show_preprocess,
                    preprocess: crate::ui::preprocess::PreprocessView {
                        source_hz: pp_source_hz,
                        resample_hz: pp_resample,
                        normalize: pp_normalize,
                    },
                    show_annotations: show_ann,
                    ann_rows: &ann_rows,
                    ann_selected,
                },
                tool_sections,
                crate::ui::tools_panel::Buffers {
                    crop: crate::ui::crop::CropBuffers {
                        name: crop_name_buf,
                        start: crop_start_buf,
                        end: crop_end_buf,
                    },
                    filter: crate::ui::filters::FilterBuffers {
                        cutoff: filter_cutoff_buf,
                        low: filter_low_buf,
                        high: filter_high_buf,
                        freq: filter_freq_buf,
                        q: filter_q_buf,
                        order: filter_order_buf,
                    },
                    montage: crate::ui::montage::MontageBuffers {
                        pair_a: montage_pair_a,
                        pair_b: montage_pair_b,
                    },
                    asr: crate::ui::asr::AsrBuffers {
                        cutoff:      asr_cutoff_buf,
                        calib_len:   asr_calib_len_buf,
                        calib_start: asr_calib_start_buf,
                        calib_auto:  asr_calib_auto_buf,
                    },
                    preprocess: crate::ui::preprocess::PreprocessBuffers {
                        rate: preprocess_rate_buf,
                    },
                    ann: crate::ui::annotations::EditBuffers {
                        onset: ann_onset_buf,
                        label: ann_label_buf,
                        duration: ann_duration_buf,
                    },
                },
            )
        };

        // ── Apply emitted actions (default results are no-ops) ────────────────
        self.apply_crop_actions(res.crop, duration);
        self.apply_filter_actions(res.filter);
        self.apply_montage_actions(res.montage);
        self.apply_badchannels_actions(res.badchannels);
        self.apply_asr_actions(res.asr);
        self.apply_preprocess_actions(res.preprocess);
        self.apply_annotation_actions(res.ann);
        if res.close_panel {
            self.tools_panel_collapsed = true;
        }
    }

    /// Apply the preprocess section's actions to the focused document (undoable).
    /// These only affect the exported file, so no re-decode is triggered.
    fn apply_preprocess_actions(&mut self, res: crate::ui::preprocess::PreprocessResult) {
        let Some(doc) = self.focused_doc_mut() else {
            return;
        };
        if let Some(hz) = res.set_resample {
            if doc.edits.preprocess.resample_hz != hz {
                doc.commit(|e| e.set_resample(hz));
            }
        }
        if let Some(on) = res.set_normalize {
            if doc.edits.preprocess.normalize != on {
                doc.commit(|e| e.set_normalize(on));
            }
        }
    }

    /// Apply the montage section's change to the focused document (undoable).  The
    /// committed `edits.montage` change is picked up by `sync_processing` next
    /// frame, which re-decodes through the new montage.
    fn apply_montage_actions(&mut self, res: crate::ui::montage::MontageResult) {
        if let Some(new) = res.set {
            if let Some(doc) = self.focused_doc_mut() {
                if doc.edits.montage != new {
                    doc.commit(|e| e.montage = new);
                }
            }
        }
    }

    /// Apply the bad-channel section's chosen set to the focused document
    /// (undoable).  The committed `edits.interp` change is folded into the decode
    /// plan by `sync_processing` next frame (spline-interpolating the flagged
    /// channels).  Commits only on a real change so it doesn't spam undo history.
    fn apply_badchannels_actions(&mut self, res: crate::ui::badchannels::BadChannelsResult) {
        let Some(mut bad) = res.set else { return };
        bad.sort_unstable();
        bad.dedup();
        if let Some(doc) = self.focused_doc_mut() {
            let cur = doc.edits.interp.as_ref().map(|s| s.bad.clone()).unwrap_or_default();
            if cur != bad {
                doc.commit(|e| e.set_bad_channels(bad));
            }
        }
    }

    /// Apply the ASR section's actions (enable + cutoff) to the focused document as
    /// an undoable commit; the background pass then (re)builds off the new spec.
    fn apply_asr_actions(&mut self, res: crate::ui::asr::AsrResult) {
        let Some(s) = res.set else { return };
        let next = crate::app::edits::AsrSpec {
            enabled:       s.enabled,
            cutoff:        s.cutoff,
            calib_len_s:   s.calib_len_s,
            calib_start_s: s.calib_start_s,
        };
        if let Some(doc) = self.focused_doc_mut() {
            if doc.edits.asr != Some(next) {
                doc.commit(|e| e.set_asr(next));
            }
        }
    }

    /// Reseed the crop editor buffers when the selected region changes.
    fn sync_crop_buffers(&mut self) {
        let selected = self.focused_doc().and_then(|d| d.crop_selected);
        if selected == self.crop_buf_id {
            return;
        }
        self.crop_buf_id = selected;
        let vals = selected.and_then(|id| {
            self.focused_doc().and_then(|d| {
                d.edits
                    .crops
                    .iter()
                    .find(|c| c.id == id)
                    .map(|c| (c.start_s, c.end_s, c.name.clone()))
            })
        });
        if let Some((s, e, name)) = vals {
            self.crop_start_buf = s;
            self.crop_end_buf = e;
            self.crop_name_buf = name;
        }
    }

    /// Apply the crop window's actions to the focused document (all undoable).
    fn apply_crop_actions(&mut self, res: crate::ui::crop::CropResult, duration: f64) {
        // Export-mode preference is app state, not a document edit.
        if let Some(pr) = res.set_per_region {
            self.export_per_region = pr;
        }
        let Some((doc, view)) = self.focused_doc_view_mut() else {
            return;
        };
        if res.add {
            // New region spanning the current view.
            let (a, b) = (view.view_x0, view.view_x0 + view.view_width);
            let mut new_id = None;
            doc.commit(|e| new_id = e.add_crop(a, b, duration, "crop".to_string()));
            if new_id.is_some() {
                doc.crop_selected = new_id;
            }
        }
        if let Some(id) = res.select {
            doc.crop_selected = Some(id);
        }
        if let Some((id, s)) = res.set_start {
            if doc.edits.crops.iter().any(|c| c.id == id && c.start_s != s) {
                doc.commit(|e| e.set_crop_start(id, s, duration));
            }
        }
        if let Some((id, e2)) = res.set_end {
            if doc.edits.crops.iter().any(|c| c.id == id && c.end_s != e2) {
                doc.commit(|e| e.set_crop_end(id, e2, duration));
            }
        }
        if let Some((id, name)) = res.set_name {
            if doc.edits.crops.iter().any(|c| c.id == id && c.name != name) {
                doc.commit(|e| e.set_crop_name(id, name));
            }
        }
        if let Some(id) = res.delete {
            doc.commit(|e| e.delete_crop(id));
            if doc.crop_selected == Some(id) {
                doc.crop_selected = None;
            }
        }
        if let Some(start) = res.jump_to {
            view.view_x0 = start - view.view_width * 0.5;
        }
    }

    /// Reseed the filter editor buffers when the selected filter changes.
    fn sync_filter_buffers(&mut self) {
        if self.filter_selected == self.filter_buf_for {
            return;
        }
        self.filter_buf_for = self.filter_selected;
        let kind = self.filter_selected.and_then(|i| {
            self.focused_doc()
                .and_then(|d| d.edits.filters.get(i).map(|f| f.kind))
        });
        match kind {
            Some(crate::dsp::FilterKind::HighPass { cutoff_hz, order })
            | Some(crate::dsp::FilterKind::LowPass { cutoff_hz, order }) => {
                self.filter_cutoff_buf = cutoff_hz;
                self.filter_order_buf = order;
            }
            Some(crate::dsp::FilterKind::BandPass {
                low_hz,
                high_hz,
                order,
            }) => {
                self.filter_low_buf = low_hz;
                self.filter_high_buf = high_hz;
                self.filter_order_buf = order;
            }
            Some(crate::dsp::FilterKind::Notch { freq_hz, q }) => {
                self.filter_freq_buf = freq_hz;
                self.filter_q_buf = q;
            }
            None => {}
        }
    }

    /// Apply the filters section's actions to the focused document (all undoable).
    /// Each commit changes `edits.filters`, which `poll_background` detects next
    /// frame to rebuild the chain and re-decode.
    fn apply_filter_actions(&mut self, res: crate::ui::filters::FiltersResult) {
        if let Some(i) = res.select {
            self.filter_selected = Some(i);
        }

        let Some(doc) = self.focused_doc_mut() else {
            return;
        };
        let mut new_sel: Option<Option<usize>> = None;

        if let Some(kind) = res.add {
            doc.commit(|e| e.add_filter(kind));
            new_sel = Some(Some(doc.edits.filters.len().saturating_sub(1)));
        }
        if let Some(i) = res.toggle {
            doc.commit(|e| e.toggle_filter(i));
        }
        if let Some((i, kind)) = res.set_kind {
            if doc.edits.filters.get(i).is_some_and(|f| f.kind != kind) {
                doc.commit(|e| e.set_filter_kind(i, kind));
            }
        }
        if let Some(i) = res.delete {
            doc.commit(|e| e.delete_filter(i));
            new_sel = Some(None);
        }
        if let Some(ns) = new_sel {
            self.filter_selected = ns;
        }
    }

    /// Reseed the editor buffers whenever the selected annotation changes.
    fn sync_ann_buffers(&mut self) {
        let selected = self.focused_doc().and_then(|d| d.selected);
        if selected == self.ann_buf_id {
            return;
        }
        self.ann_buf_id = selected;
        let vals = selected.and_then(|id| {
            self.focused_doc().and_then(|d| {
                d.edits
                    .annotations
                    .iter()
                    .find(|a| a.id == id)
                    .map(|a| (a.onset_s, a.text.clone(), a.duration_s))
            })
        });
        if let Some((onset, text, dur)) = vals {
            self.ann_onset_buf = onset;
            self.ann_label_buf = text;
            self.ann_duration_buf = dur;
        }
    }

    /// Apply the annotations window's emitted actions to the focused document.
    fn apply_annotation_actions(&mut self, res: crate::ui::annotations::AnnotationsResult) {
        let Some((doc, view)) = self.focused_doc_view_mut() else {
            return;
        };

        if res.add {
            let onset = view.view_x0;
            let new_id = doc.edits.next_id;
            doc.commit(|e| e.add_annotation(onset, "marker".to_string()));
            doc.selected = Some(new_id);
        }
        if let Some(id) = res.select {
            doc.selected = Some(id);
        }
        if let Some((id, onset)) = res.set_onset {
            if doc
                .edits
                .annotations
                .iter()
                .any(|a| a.id == id && a.onset_s != onset)
            {
                doc.commit(|e| e.set_onset(id, onset));
            }
        }
        if let Some((id, text)) = res.set_text {
            if doc
                .edits
                .annotations
                .iter()
                .any(|a| a.id == id && a.text != text)
            {
                doc.commit(|e| e.set_text(id, text));
            }
        }
        if let Some((id, dur)) = res.set_duration {
            if doc
                .edits
                .annotations
                .iter()
                .any(|a| a.id == id && a.duration_s != dur)
            {
                doc.commit(|e| e.set_duration(id, dur));
            }
        }
        if let Some(id) = res.delete {
            doc.commit(|e| e.delete(id));
            if doc.selected == Some(id) {
                doc.selected = None;
            }
        }
        if let Some(onset) = res.jump_to {
            view.view_x0 = onset - view.view_width * 0.5;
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
        let (amp_up, amp_down, delete, save) = ctx.input(|i| {
            (
                i.key_pressed(egui::Key::Plus) || i.key_pressed(egui::Key::Equals),
                i.key_pressed(egui::Key::Minus),
                i.key_pressed(egui::Key::Delete),
                i.modifiers.command && i.key_pressed(egui::Key::S),
            )
        });
        if save {
            self.request_export();
        }
        let annotate = self.plot_mode == PlotMode::Annotate;
        if let Some(view) = self.focused_view_mut() {
            if amp_up {
                view.amplitude *= 1.25;
            }
            if amp_down {
                view.amplitude /= 1.25;
            }
        }
        if annotate && delete {
            if let Some(doc) = self.focused_doc_mut() {
                if let Some(id) = doc.selected {
                    doc.commit(|e| e.delete(id));
                    doc.selected = None;
                }
            }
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

/// Dim the window and show a hint while files are dragged over it.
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

/// One resolved LSL stream, drawn as a themed card: name + metadata on the left, and on
/// the right a **select** checkbox (continuous streams — several can be picked and
/// connected together as one session) or a faint "markers" tag (irregular streams, which
/// are co-resolved automatically).  `selected` is toggled in place.
fn lsl_stream_card(ui: &mut egui::Ui, s: &crate::io::lsl::StreamDesc, selected: &mut bool) {
    use crate::ui::theme;
    egui::Frame::none()
        .fill(theme::surface())
        .stroke(egui::Stroke::new(theme::BORDER_W, theme::border()))
        .rounding(theme::RADIUS)
        .inner_margin(egui::Margin::symmetric(theme::space::MD, theme::space::MD - 1.0))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 1.0;
                    ui.label(egui::RichText::new(&s.name)
                        .size(theme::text::BODY).strong().color(theme::text_primary()));
                    let meta = if s.sfreq > 0.0 {
                        format!("{}  ·  {:.0} Hz  ·  {} ch", s.stream_type, s.sfreq, s.n_channels())
                    } else {
                        format!("{}  ·  irregular", s.stream_type)
                    };
                    ui.label(egui::RichText::new(meta).small().color(theme::text_muted()));
                });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    // Only continuous (rate-bearing) streams can be ingested as a signal.
                    if s.is_signal() {
                        ui.checkbox(selected, "")
                            .on_hover_text("Select to record — check several to capture them as one session");
                    } else {
                        ui.label(egui::RichText::new("markers").small().color(theme::text_faint()));
                    }
                });
            });
        });
    ui.add_space(theme::space::SM);
}

/// A marker-stream row in the connect browser: like [`lsl_stream_card`], with a checkbox that
/// includes this marker stream in the session (several may be captured at once).  Mutates
/// `selected` and returns whether it changed.
fn lsl_marker_card(ui: &mut egui::Ui, s: &crate::io::lsl::StreamDesc, selected: &mut bool) -> bool {
    use crate::ui::theme;
    let mut changed = false;
    egui::Frame::none()
        .fill(theme::surface())
        .stroke(egui::Stroke::new(theme::BORDER_W, theme::border()))
        .rounding(theme::RADIUS)
        .inner_margin(egui::Margin::symmetric(theme::space::MD, theme::space::MD - 1.0))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 1.0;
                    ui.label(egui::RichText::new(&s.name)
                        .size(theme::text::BODY).strong().color(theme::text_primary()));
                    ui.label(egui::RichText::new(format!("{}  ·  markers", s.stream_type))
                        .small().color(theme::text_muted()));
                });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    changed = ui.checkbox(selected, "")
                        .on_hover_text("Record this stream's markers with the session").changed();
                });
            });
        });
    ui.add_space(theme::space::SM);
    changed
}

/// A centered icon + message for the browser's empty / error states.
fn lsl_state_note(ui: &mut egui::Ui, glyph: &str, color: egui::Color32, msg: &str) {
    use crate::ui::theme;
    ui.add_space(theme::space::LG);
    ui.vertical_centered(|ui| {
        ui.label(egui::RichText::new(glyph).size(28.0).color(color.gamma_multiply(0.8)));
        ui.add_space(theme::space::SM);
        ui.label(egui::RichText::new(msg).color(theme::text_muted()));
    });
    ui.add_space(theme::space::LG);
}

/// The "built without LSL support" explanation shown when the feature is off.
fn lsl_unavailable_note(ui: &mut egui::Ui) {
    use crate::ui::theme;
    use egui_phosphor::regular as icon;
    ui.add_space(theme::space::SM);
    ui.horizontal(|ui| {
        ui.label(egui::RichText::new(icon::WARNING).size(18.0).color(theme::warn()));
        ui.label(egui::RichText::new("Built without live-streaming support")
            .strong().color(theme::text_primary()));
    });
    ui.add_space(theme::space::XS);
    ui.label(egui::RichText::new(
        "Rebuild with `cargo run --features lsl` to resolve and stream live Lab Streaming \
         Layer sources (needs CMake + a C++ toolchain).")
        .small().color(theme::text_muted()));
}

/// Path a live session records to: a uniquely-named `.xdf` in the OS temp dir.
///
/// One path per **session**, not per stream — every stream of the session writes into this
/// one file. That is what retired the JSON manifest sidecar: a BDF holds a single sample
/// rate, so mixed-rate streams had to go in separate files and be described by a sidecar,
/// whereas XDF holds them together and stamps every sample, putting the alignment in the
/// data. The session becomes an ordinary recording there; the user can Save it elsewhere.
fn session_spool_path(id: SessionId) -> std::path::PathBuf {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    std::env::temp_dir().join(format!("gsig_live_{id}_{stamp}.xdf"))
}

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
        "Drop a BIDS dataset folder, or .bdf / .edf / .xdf files",
        egui::FontId::proportional(24.0),
        egui::Color32::WHITE,
    );
}
