use std::path::{Path, PathBuf};
use std::sync::Arc;
use eframe::egui;
use crate::io::Annotation;
use super::{Document, LoadMsg};

/// Most-recent-files list cap.
const RECENT_MAX: usize = 10;

/// Remap annotations onto a concatenation of `regions` (each `(start, end)`):
/// onset becomes the summed length of prior regions plus its offset within its
/// region; annotations in no region are dropped.  Empty `regions` = unchanged.
fn remap_annotations(anns: &[Annotation], regions: &[(f64, f64)]) -> Vec<Annotation> {
    if regions.is_empty() {
        return anns.to_vec();
    }
    anns.iter().filter_map(|a| {
        let mut base = 0.0;
        for &(s, e) in regions {
            if a.onset_s >= s && a.onset_s <= e {
                return Some(Annotation {
                    onset_s:    base + (a.onset_s - s),
                    duration_s: a.duration_s.min(e - a.onset_s).max(0.0),
                    text:       a.text.clone(),
                });
            }
            base += e - s;
        }
        None
    }).collect()
}

/// Merge overlapping or touching `(start, end)` ranges into disjoint ones, in
/// time order.  Used for concatenate-export so the stitched file matches the
/// plot (which already merges) and shared samples aren't written twice.
fn merge_ranges(mut r: Vec<(f64, f64)>) -> Vec<(f64, f64)> {
    r.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut out: Vec<(f64, f64)> = Vec::with_capacity(r.len());
    for (s, e) in r {
        match out.last_mut() {
            Some(last) if s <= last.1 => { if e > last.1 { last.1 = e; } }
            _ => out.push((s, e)),
        }
    }
    out
}

/// `<dir>/<stem>_NN_<region>.<ext>` for a per-region export.  The 1-based index
/// `NN` guarantees a distinct file per region even when names repeat (e.g. the
/// default "crop"); the region name is sanitised to a safe filename fragment.
fn region_path(template: &Path, index: usize, region: &str) -> PathBuf {
    let dir  = template.parent().unwrap_or(Path::new("."));
    let stem = template.file_stem().and_then(|s| s.to_str()).unwrap_or("export");
    let ext  = template.extension().and_then(|e| e.to_str()).unwrap_or("bdf");
    let safe: String = region.chars()
        .map(|c| if c.is_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        .collect();
    let safe = if safe.trim_matches('_').is_empty() { "region".to_string() } else { safe };
    dir.join(format!("{stem}_{index:02}_{safe}.{ext}"))
}

impl super::App {
    /// Open one or more files via the native dialog.
    pub(crate) fn open_file(&mut self) {
        let Some(paths) = rfd::FileDialog::new()
            .set_title("Open biosignal files")
            .add_filter("Biosignal files", &["bdf", "edf", "xdf", "vhdr"])
            .add_filter("All files", &["*"])
            .pick_files()
        else {
            return;
        };
        self.open_paths(paths);
    }

    /// Append each path as a new document loaded on its own background thread,
    /// open a pane for it, and focus the first newly-opened file.
    pub(crate) fn open_paths(&mut self, paths: Vec<PathBuf>) {
        if paths.is_empty() {
            return;
        }
        let mut first_focus = None;
        for path in paths {
            // An XDF holds *several* streams, so it can't become one Document — it opens
            // through the picker instead, which then joins the chosen streams as a session.
            if path.extension().and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("xdf"))
            {
                self.open_xdf(&path);
                continue;
            }
            self.add_recent(&path);
            let file_name = path.file_name().and_then(|n| n.to_str()).map(|s| s.to_string());
            let doc_path = path.clone();
            let (tx, rx) = std::sync::mpsc::channel::<Result<LoadMsg, String>>();
            std::thread::spawn(move || {
                // Open/parse the source; the overview is built in the background
                // afterwards so the first window can paint immediately (BDF opens
                // in ~ms — it only reads the header and mmaps the rest).
                type Src = Box<dyn crate::io::FiniteSource>;
                let ext = path.extension().and_then(|e| e.to_str())
                    .map(|e| e.to_ascii_lowercase());
                let result: Result<Src, String> = match ext.as_deref() {
                    // BDF and EDF share one reader (they differ only in sample width).
                    Some("bdf") | Some("edf") => crate::io::bdf::BdfReader::open(&path)
                        .map(|r| Box::new(r) as Src)
                        .map_err(|e| e.to_string()),
                    Some("vhdr") => crate::io::brainvision::BrainVisionReader::open(&path)
                        .map(|r| Box::new(r) as Src)
                        .map_err(|e| format!("{e:#}")),
                    _ => Err("Unsupported file type. Please choose a .bdf, .edf, .xdf or .vhdr file.".to_string()),
                };
                let _ = tx.send(result.map(LoadMsg::Loaded));
            });
            let id = self.next_doc_id;
            self.next_doc_id += 1;
            let mut doc = Document::loading(id, file_name, Some(doc_path.clone()), rx);
            // Automatically discover sibling BIDS sidecars (`_events.tsv`, `_channels.tsv`, …)
            // even when opened directly via "Open File…" rather than "Open dataset".
            doc.pending_sidecars = crate::io::bids::discover_sibling_sidecars(&doc_path);
            self.documents.push(doc);
            self.add_pane(id); // creates + focuses a pane
            first_focus.get_or_insert(self.focused);
        }
        self.focused = first_focus.flatten();
        self.show_info = false;
        self.sidebar_collapsed = false; // reveal the inspector so loading is visible
    }

    /// Handle files/folders dropped onto the window: a directory (or a dropped
    /// `dataset_description.json`) opens as a BIDS dataset in the browser; loose
    /// `.bdf`/`.edf` files open directly.
    pub(crate) fn handle_dropped_files(&mut self, ctx: &egui::Context) {
        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw.dropped_files.iter().filter_map(|f| f.path.clone()).collect()
        });
        let mut files = Vec::new();
        for p in dropped {
            if p.is_dir() {
                self.open_dataset(&p);
                continue;
            }
            match p.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase()).as_deref() {
                // `.xdf` rides along: `open_paths` splits it off to the stream picker.
                Some("bdf") | Some("edf") | Some("xdf") | Some("vhdr") => files.push(p),
                // Any file inside a BIDS tree (notably a dropped description) → dataset.
                _ if p.file_name().and_then(|n| n.to_str()) == Some("dataset_description.json") => {
                    self.open_dataset(&p);
                }
                _ => {}
            }
        }
        if !files.is_empty() {
            self.open_paths(files);
        }
    }

    /// Open a BIDS dataset folder via the native folder picker.
    pub(crate) fn open_dataset_dialog(&mut self) {
        if let Some(dir) = rfd::FileDialog::new().set_title("Open a BIDS dataset folder").pick_folder() {
            self.open_dataset(&dir);
        }
    }

    /// Detect and register the BIDS dataset containing `path`, off-thread (a large
    /// dataset walks many directories + resolves sidecars, which would otherwise
    /// hitch the UI).  The result is picked up by `poll_datasets`; a folder that
    /// isn't a BIDS dataset yields a toast rather than silently doing nothing.
    pub(crate) fn open_dataset(&mut self, path: &Path) {
        let path = path.to_path_buf();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let result = crate::io::bids::detect(&path).ok_or_else(|| {
                format!("Not a BIDS dataset (no dataset_description.json): {}",
                    path.file_name().and_then(|n| n.to_str()).unwrap_or("folder"))
            });
            let _ = tx.send(result);
        });
        self.dataset_loading.push(rx);
        self.set_notice("Scanning dataset…".to_string());
    }

    /// Receive finished background dataset scans: register successes (deduped,
    /// revealing the browser) and surface a folder-isn't-BIDS message as a toast.
    pub(crate) fn poll_datasets(&mut self, ctx: &egui::Context) {
        let mut i = 0;
        while i < self.dataset_loading.len() {
            match self.dataset_loading[i].try_recv() {
                Ok(Ok(ds)) => {
                    self.dataset_loading.remove(i);
                    self.notice = None;
                    if !self.datasets.iter().any(|d| d.root == ds.root) {
                        self.datasets.push(ds);
                    }
                    self.sections.datasets = true;
                    self.sidebar_collapsed = false; // reveal the browser
                    self.show_info = false;
                    ctx.request_repaint();
                }
                Ok(Err(msg)) => {
                    self.dataset_loading.remove(i);
                    self.set_notice(msg);
                    ctx.request_repaint();
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {
                    i += 1;
                    ctx.request_repaint();
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.dataset_loading.remove(i);
                }
            }
        }
    }

    // ── XDF: one file, several streams, one session ───────────────────────────

    /// Scan an XDF file's stream headers off-thread; `poll_xdf` opens the picker with the
    /// result.
    ///
    /// Mirrors `open_dataset`: an XDF is a *container*, so — like a BIDS folder — the path
    /// names a set of recordings to choose among, not one to open.  The scan skips every
    /// sample payload by its length prefix, so this stays fast on a multi-gigabyte file.
    pub(crate) fn open_xdf(&mut self, path: &Path) {
        self.add_recent(path);
        let p = path.to_path_buf();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(crate::io::xdf::scan(&p).map_err(|e| format!("{e:#}")));
        });
        self.xdf_scanning.push((path.to_path_buf(), rx));
        self.set_notice("Scanning XDF…".to_string());
    }

    /// Receive finished XDF header scans and open the picker (or toast the failure).
    pub(crate) fn poll_xdf(&mut self, ctx: &egui::Context) {
        let mut i = 0;
        while i < self.xdf_scanning.len() {
            match self.xdf_scanning[i].1.try_recv() {
                Ok(Ok(streams)) => {
                    let (path, _) = self.xdf_scanning.remove(i);
                    self.notice = None;
                    // Pre-check every openable stream: the common intent for a session
                    // recording is "show me all of it", and unticking is cheaper than
                    // hunting for the ones that matter.
                    let selected = streams.iter().filter(|s| s.is_signal()).map(|s| s.id).collect();
                    self.xdf_pick = Some(super::XdfPick { path, streams, selected });
                    self.show_info = false;
                    ctx.request_repaint();
                }
                Ok(Err(msg)) => {
                    self.xdf_scanning.remove(i);
                    self.set_notice(msg);
                    ctx.request_repaint();
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => { i += 1; ctx.request_repaint(); }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => { self.xdf_scanning.remove(i); }
            }
        }
    }

    /// Open `wanted` streams of an XDF file as one linked session.
    ///
    /// The file is parsed **once**, on one thread that then fans each stream's source out
    /// to its own Document's channel — so `LoadMsg`/`poll_loader` need no notion of a
    /// multi-stream load, and each Document lands exactly as a BDF would.
    ///
    /// The streams share a fresh `link_group` drawn from the *same* counter live sessions
    /// use, so their panes sync on the session clock through the existing
    /// `sync_linked_viewports` — which never asks whether a source is live.
    pub(crate) fn open_xdf_streams(&mut self, path: &Path, wanted: Vec<crate::io::xdf::header::StreamId>) {
        if wanted.is_empty() { return; }
        let stem = path.file_stem().and_then(|n| n.to_str()).unwrap_or("XDF").to_string();
        let names: Vec<String> = {
            let by_id = self.xdf_pick.as_ref().map(|p| p.streams.clone()).unwrap_or_default();
            wanted.iter().map(|id| by_id.iter().find(|s| s.id == *id)
                .map(|s| s.name.clone())
                .unwrap_or_else(|| format!("Stream {id}")))
                .collect()
        };

        // One session for the whole file, from the shared counter — a file session and a
        // live session must never collide on a link_group.
        let sid = self.next_session_id;
        self.next_session_id += 1;

        let mut txs = Vec::with_capacity(wanted.len());
        let mut first_focus = None;
        for (k, id) in wanted.iter().enumerate() {
            let (tx, rx) = std::sync::mpsc::channel::<Result<LoadMsg, String>>();
            txs.push((*id, tx));
            let doc_id = self.next_doc_id;
            self.next_doc_id += 1;
            // "file.xdf › EEG" — the file alone would repeat across every pane of the
            // session and name none of them.
            let label = format!("{stem} › {}", names[k]);
            let mut doc = Document::loading(doc_id, Some(label), Some(path.to_path_buf()), rx);
            // Several Documents now share one path, so the path alone no longer identifies
            // a document; the stream id is what disambiguates them.
            doc.stream_index = Some(*id as usize);
            self.documents.push(doc);
            self.add_linked_pane(doc_id, sid);
            first_focus.get_or_insert(self.focused);
        }

        let p = path.to_path_buf();
        let ids: Vec<_> = wanted.clone();
        std::thread::spawn(move || {
            match crate::io::xdf::read(&p, &ids) {
                Ok(f) => {
                    // Markers belong to the session, not to any one stream, so every
                    // document gets them — each converted into its own local frame by its
                    // stream's session origin.  Mirrors the live anchor-marker fan-out.
                    let markers = f.markers;
                    let mut by_id: std::collections::HashMap<_, _> =
                        f.streams.into_iter().map(|s| (s.id(), s)).collect();
                    for (id, tx) in txs {
                        let msg = match by_id.remove(&id) {
                            Some(s) => {
                                let origin = crate::io::SignalSource::time_origin_s(&s);
                                let local: Vec<_> = markers.iter().cloned()
                                    .map(|mut a| { a.onset_s -= origin; a })
                                    .collect();
                                Ok(LoadMsg::LoadedWithMarkers(Box::new(s), local))
                            }
                            None => Err(format!("stream {id} is not in this file")),
                        };
                        let _ = tx.send(msg);
                    }
                }
                Err(e) => {
                    // One parse, so one failure — every waiting document hears it.
                    for (_, tx) in txs { let _ = tx.send(Err(format!("{e:#}"))); }
                }
            }
        });

        self.focused = first_focus.flatten();
        self.show_info = false;
        self.sidebar_collapsed = false;
    }

    /// Set the transient bottom toast message.
    pub(crate) fn set_notice(&mut self, msg: String) {
        self.notice = Some((msg, std::time::Instant::now()));
    }

    /// Draw the transient toast (auto-dismisses after a few seconds).
    pub(crate) fn show_notice(&mut self, ctx: &egui::Context) {
        // Keep "Scanning…" up while a scan is still in flight; otherwise expire
        // after a few seconds.
        let scanning = !self.dataset_loading.is_empty();
        let expired = self.notice.as_ref()
            .is_some_and(|(_, t)| !scanning && t.elapsed().as_secs_f32() > 5.0);
        if expired {
            self.notice = None;
            return;
        }
        let Some((msg, _)) = self.notice.clone() else { return };
        egui::Area::new(egui::Id::new("dataset_notice"))
            .anchor(egui::Align2::CENTER_TOP, egui::vec2(0.0, 48.0))
            .order(egui::Order::Foreground)
            .interactable(false)
            .show(ctx, |ui| {
                egui::Frame::popup(ui.style()).show(ui, |ui| {
                    ui.label(msg);
                });
            });
        ctx.request_repaint(); // animate toward expiry
    }

    /// Open a recording from a registered dataset as a document (focusing it if
    /// already open).  Unsupported formats are ignored (the browser disables them).
    pub(crate) fn open_recording(&mut self, dataset: usize, recording: usize) {
        let Some((path, supported, sidecars)) = self.datasets.get(dataset)
            .and_then(|d| d.recordings.get(recording))
            .map(|r| (r.path.clone(), r.is_supported(), r.load_sidecars()))
        else {
            return;
        };
        if !supported {
            return;
        }
        if let Some(id) = self.documents.iter()
            .find(|d| d.is_whole_file(&path))
            .map(|d| d.id)
        {
            self.focus_or_open_doc(id);
            return;
        }
        self.open_paths(vec![path.clone()]);
        // Attach the parsed sidecars to the just-created document; they apply once
        // its source finishes loading (see `apply_sidecars`).
        if let Some(doc) = self.documents.iter_mut().find(|d| d.is_whole_file(&path)) {
            doc.pending_sidecars = Some(sidecars);
        }
    }

    /// Load persisted UI state (recent files + sidebar) at startup.
    pub(crate) fn load_persisted(&mut self, storage: &dyn eframe::Storage) {
        if let Some(saved) = storage.get_string(super::RECENT_KEY) {
            // Re-anchored on the current app root: a recording that lives inside the project
            // was written as `@root/…` and follows the project when it moves.
            self.recent = saved
                .lines()
                .filter(|l| !l.is_empty())
                .map(crate::paths::resolve)
                .take(RECENT_MAX)
                .collect();
        }
        if let Some(v) = storage.get_string(super::SIDEBAR_KEY) {
            self.sidebar_collapsed = v == "1";
        }
        if let Some(v) = storage.get_string(super::THEME_KEY) {
            self.theme_mode = crate::ui::theme::ThemeMode::from_key(&v);
        }
        #[cfg(feature = "onnx")]
        if let Some(v) = storage.get_string(super::MODEL_RECENT_KEY) {
            super::infer_view::load_recents(&v);
        }
    }

    /// Serialise the recent-files list for persistence.
    pub(crate) fn recent_blob(&self) -> String {
        self.recent
            .iter()
            .map(|p| crate::paths::portable(p))
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Promote `path` to the front of the recent list (deduped, capped).
    fn add_recent(&mut self, path: &Path) {
        self.recent.retain(|p| p != path);
        self.recent.insert(0, path.to_path_buf());
        self.recent.truncate(RECENT_MAX);
    }

    /// Open the pre-export confirmation modal for the focused document so the user
    /// can review active stages, channel/rate/crop summary, and choose a format.
    pub(crate) fn request_export(&mut self) {
        if self.saving.is_some() { return; }
        let Some(doc) = self.focused_doc() else { return };
        let Some(src) = doc.source.as_ref() else { return };
        let format = match src.format() {
            "XDF" | "LIVE" => super::ExportFormat::Xdf,
            "BrainVision"  => super::ExportFormat::BrainVision,
            _              => super::ExportFormat::Bdf,
        };
        self.export_dialog = Some(super::ExportDialog { doc_id: doc.id, format });
    }

    /// Run the export in `format`.  Reads full-res signal + edits off-thread and
    /// writes one file (`Single`: full, or all crop regions concatenated) or one
    /// file per crop region (`PerRegion`).
    pub(crate) fn do_export(&mut self, mode: super::ExportMode, format: super::ExportFormat) {
        if self.saving.is_some() { return; }
        let Some(doc) = self.focused_doc() else { return };
        let Some(plan) = doc.export_plan() else { return };
        let source = plan.source.clone();
        let id = doc.id;
        let (fmt_label, ext) = match format {
            super::ExportFormat::Xdf         => ("XDF", "xdf"),
            super::ExportFormat::BrainVision => ("BrainVision", "vhdr"),
            super::ExportFormat::Bdf         => ("BDF", "bdf"),
        };
        let others: Vec<(&str, &str)> = [("XDF", "xdf"), ("BDF", "bdf"), ("BrainVision", "vhdr")]
            .into_iter().filter(|(_, e)| *e != ext).collect();
        // Propose the source's name with the chosen export extension (EDF exports as BDF).
        let default_name = doc.file_name.as_deref()
            .map(|n| {
                let stem = Path::new(n).file_stem().and_then(|s| s.to_str()).unwrap_or(n);
                format!("{stem}.{ext}")
            })
            .unwrap_or_else(|| format!("export.{ext}"));
        let annotations = doc.edits.annotations_io();
        // Crop regions with names (for per-region filenames).
        let regions: Vec<(f64, f64, String)> = doc.edits.crops.iter()
            .map(|c| (c.start_s, c.end_s, c.name.clone())).collect();
        // The effective processing plan (ASR → interp/montage/ICA → filter → resample/
        // normalize → projection), compiled once and shared with session export.
        let super::document::ExportPlan {
            asr_clean, interp, montage, is_csd, proj, filters, filter_scope, resample_hz, normalize, ..
        } = plan;
        let preprocess = (resample_hz, normalize);

        let mut dialog = rfd::FileDialog::new()
            .set_title("Export to a new file")
            .set_file_name(&default_name)
            .add_filter(fmt_label, &[ext]);
        for (label, e) in &others {
            dialog = dialog.add_filter(*label, &[*e]);
        }
        let Some(path) = dialog.save_file() else {
            return;
        };

        let ok_msg = match mode {
            super::ExportMode::PerRegion if !regions.is_empty() =>
                format!("Exported {} region files", regions.len()),
            _ => {
                let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("file");
                format!("Exported {fname}")
            }
        };

        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            // The whole-signal bake (ASR → interp → montage → filter → resample →
            // normalize → projection) is the shared core in `io::bake`, so the batch
            // runner produces byte-identical output.  The crop/mode tail stays here.
            let data = match crate::io::bake::bake(
                &*source,
                asr_clean.as_ref().map(|c| c.channels.as_slice()),
                interp.as_deref(),
                montage.as_deref(),
                is_csd,
                &filters,
                filter_scope,
                preprocess.0,
                preprocess.1,
                proj.as_deref(),
            ) {
                Ok(d) => d,
                Err(e) => { let _ = tx.send(Err(e.to_string())); return; }
            };

            let res: Result<(), String> = match mode {
                super::ExportMode::Single => {
                    // Merge overlapping/touching regions so the concatenation has
                    // no duplicated samples and matches the plot.
                    let ranges = merge_ranges(regions.iter().map(|(s, e, _)| (*s, *e)).collect());
                    let out = if ranges.is_empty() { data } else { data.with_regions(&ranges) };
                    let anns = remap_annotations(&annotations, &ranges);
                    crate::io::writer::write(&path, &out, &anns).map_err(|e| e.to_string())
                }
                super::ExportMode::PerRegion => {
                    let mut result = Ok(());
                    for (i, (s, e, name)) in regions.iter().enumerate() {
                        let one = [(*s, *e)];
                        let out = data.with_regions(&one);
                        let anns = remap_annotations(&annotations, &one);
                        let p = region_path(&path, i + 1, name);
                        if let Err(err) = crate::io::writer::write(&p, &out, &anns) {
                            result = Err(format!("{}: {err}", p.display()));
                            break;
                        }
                    }
                    result
                }
            };
            let _ = tx.send(res);
        });
        self.save_error = None;
        self.saving = Some((id, ok_msg, rx));
    }

    /// Unique documents making up the session `sid` (its `link_group`), in pane order.  A
    /// session's membership lives on the panes, not the documents, so this reads the tree —
    /// covering a live session, a stopped one, and an opened multi-stream XDF alike.
    pub(crate) fn session_doc_ids(&self, sid: super::SessionId) -> Vec<super::DocId> {
        let mut ids = Vec::new();
        for (_, tile) in self.tree.tiles.iter() {
            if let egui_tiles::Tile::Pane(p) = tile {
                if let Some(v) = p.as_plot() {
                    if v.link_group == Some(sid) && !ids.contains(&v.doc) { ids.push(v.doc); }
                }
            }
        }
        ids
    }

    /// The focused pane's session id, if it belongs to a **multi-stream** (≥2 document)
    /// session.  A lone stream is a plain single-file export, so it gets no "Export session".
    pub(crate) fn focused_multi_session(&self) -> Option<super::SessionId> {
        let sid = self.focused_view().and_then(|v| v.link_group)?;
        (self.session_doc_ids(sid).len() >= 2).then_some(sid)
    }

    /// Whether session `sid` still has a live (growing) stream — session export must wait for
    /// Stop (baking a growing source is racy, live-ASR cleaning isn't in the offline bake, and
    /// the recording already exists on disk).  Drives the control's disabled state so the button
    /// is *visible* during recording with a reason, rather than mysteriously absent.
    pub(crate) fn session_is_live(&self, sid: super::SessionId) -> bool {
        self.session_doc_ids(sid).iter().any(|id|
            self.documents.iter().find(|d| d.id == *id).is_some_and(Document::is_live))
    }

    /// Export every stream of the focused pane's session into ONE multi-stream XDF: each
    /// stream's edits baked (via the shared [`Document::export_plan`]) and its samples placed on
    /// the shared session clock (`time_origin_s`), so the file keeps the cross-stream alignment
    /// the panes show — what the single-stream [`do_export`](Self::do_export) can't express.
    ///
    /// Crop is deliberately not applied: per-stream crops can't share one timeline, so the
    /// aligned whole streams are written (use single-stream export for cropped output).  Live
    /// sessions are gated out by [`focused_session_exportable`](Self::focused_session_exportable).
    pub(crate) fn do_export_session(&mut self) {
        if self.saving.is_some() { return; }
        let Some(sid) = self.focused_view().and_then(|v| v.link_group) else { return };
        let doc_ids = self.session_doc_ids(sid);
        if doc_ids.len() < 2 { return; }

        // One bake job per stream.
        let mut jobs: Vec<(super::document::ExportPlan, f64, String)> = Vec::new();
        let mut lead_id: Option<super::DocId> = None;
        for id in &doc_ids {
            let Some(doc) = self.documents.iter().find(|d| d.id == *id) else { continue };
            if doc.is_live() {
                self.save_error = Some("stop the session before exporting it".into());
                return;
            }
            let Some(plan) = doc.export_plan() else { continue };
            let origin = plan.source.time_origin_s();
            let name = doc.file_name.clone().unwrap_or_else(|| format!("stream {id}"));
            jobs.push((plan, origin, name));
            lead_id.get_or_insert(*id);
        }
        let Some(lead_id) = lead_id else { return };

        // Markers are session-global — the anchor's marker stream is fanned identically onto
        // *every* stream's overlay — so take them from ONE stream, not all.  Unioning across
        // streams duplicated each marker per stream; and because a stopped session reopens each
        // stream in isolation (its origin reset independently), a marker's stored local time no
        // longer reconstructs to one shared onset, so the duplicates landed at mismatched times
        // rather than collapsing.  The session **anchor** (t = 0) is the canonical source: it's
        // origin 0 in every reopen, so its stored onsets are already the true session onsets —
        // and being origin 0 it is the stream whose markers sit at the *largest* onsets, which
        // picks it out even when other streams' reopened origins collapse to 0 too.
        let annotations: Vec<Annotation> = doc_ids.iter()
            .filter_map(|id| self.documents.iter().find(|d| d.id == *id))
            .map(|d| d.edits.annotations_io())
            .filter(|anns| !anns.is_empty())
            .max_by(|a, b| {
                let key = |v: &[Annotation]| v.iter().map(|x| x.onset_s).fold(f64::NEG_INFINITY, f64::max);
                key(a).total_cmp(&key(b))
            })
            .unwrap_or_default();

        // XDF only: a session is multi-stream (and usually multi-rate), which BDF can't hold.
        let default_name = self.documents.iter().find(|d| d.id == lead_id)
            .and_then(|d| d.file_name.as_deref())
            .map(|n| {
                let stem = Path::new(n).file_stem().and_then(|s| s.to_str()).unwrap_or(n);
                format!("{stem}-session.xdf")
            })
            .unwrap_or_else(|| "session.xdf".into());
        let Some(path) = rfd::FileDialog::new()
            .set_title("Export session to a new file")
            .set_file_name(&default_name)
            .add_filter("XDF", &["xdf"])
            .save_file()
        else {
            return;
        };

        let ok_msg = format!(
            "Exported {}",
            path.file_name().and_then(|s| s.to_str()).unwrap_or("session.xdf")
        );
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            // Bake each stream off-thread (same core as single export), then write them all into
            // one file on their session-clock timestamps.
            let streams: Result<Vec<crate::io::writer::SessionStream>, String> = jobs.into_iter()
                .map(|(plan, origin_s, name)| {
                    let data = crate::io::bake::bake(
                        &*plan.source,
                        plan.asr_clean.as_ref().map(|c| c.channels.as_slice()),
                        plan.interp.as_deref(),
                        plan.montage.as_deref(),
                        plan.is_csd,
                        &plan.filters,
                        plan.filter_scope,
                        plan.resample_hz,
                        plan.normalize,
                        plan.proj.as_deref(),
                    ).map_err(|e| e.to_string())?;
                    Ok(crate::io::writer::SessionStream { data, origin_s, name })
                })
                .collect();
            let res = streams.and_then(|streams| {
                crate::io::writer::write_session(&path, &streams, &annotations)
                    .map_err(|e| e.to_string())
            });
            let _ = tx.send(res);
        });
        self.save_error = None;
        self.saving = Some((lead_id, ok_msg, rx));
    }

    /// Poll the in-flight export; on success, clear the document's dirty flag and
    /// surface a confirmation toast.
    pub(crate) fn poll_save(&mut self, ctx: &eframe::egui::Context) {
        let Some((id, ok_msg, rx)) = self.saving.as_ref() else { return };
        match rx.try_recv() {
            Ok(result) => {
                let id = *id;
                let ok_msg = ok_msg.clone();
                match result {
                    Ok(()) => {
                        if let Some(d) = self.documents.iter_mut().find(|d| d.id == id) {
                            d.dirty = false;
                        }
                        self.notice = Some((ok_msg, std::time::Instant::now()));
                    }
                    Err(e) => self.save_error = Some(e),
                }
                self.saving = None;
                ctx.request_repaint();
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => ctx.request_repaint(),
            Err(std::sync::mpsc::TryRecvError::Disconnected) => { self.saving = None; }
        }
    }

    /// Close a file: remove the document and every pane showing it.
    pub(crate) fn close_document(&mut self, id: super::DocId) {
        let panes: Vec<egui_tiles::TileId> = self.tree.tiles.iter()
            .filter_map(|(tid, tile)| match tile {
                egui_tiles::Tile::Pane(v) if v.doc() == id => Some(*tid),
                _ => None,
            })
            .collect();
        for tid in panes {
            self.remove_pane(tid);
        }
        self.documents.retain(|d| d.id != id);
        self.reconcile_focus();
    }

}

/// Survey windows used to estimate a file's vertical scale, and each one's length (s).
const SURVEY_WINDOWS: usize = 8;
const SURVEY_WIN_S:   f64   = 6.0;   // = the default view width (`view::DEFAULT_VIEW_S`)

impl Document {
    /// Estimate a **finite** document's canonical vertical scale from the whole recording,
    /// not from whichever window happens to decode first.
    ///
    /// The old rule froze the scale from the first decoded window (the first ~9 s): a
    /// movement artifact or electrode settling at the start of a file left every later trace
    /// flat for good, and a quiet start left them overlapping.  Instead this decodes
    /// `SURVEY_WINDOWS` short windows spread evenly across the file (through the current
    /// filter / montage, so it matches what's drawn), takes each channel's **median** spread
    /// across them — one bad window can't move it — and turns those into a row height with
    /// the same median-channel rule as everywhere else (`data::row_height_from_spreads`).
    /// Returns `(row_height, per-channel spread)`; `None` for a live / empty / all-flat source.
    pub(crate) fn survey_scale(&self) -> Option<(f64, Vec<f64>)> {
        if self.is_live() { return None; }
        let src = self.decode_source()?;
        let dur = src.duration_s();
        if dur <= 0.0 { return None; }
        let win     = SURVEY_WIN_S.min(dur);
        let montage = self.montage.as_deref().map(Vec::as_slice);
        let fast    = self.montage_fast.as_ref();
        // Enough points that each window decodes (nearly) raw — an envelope's min/max pairs
        // read wider than the trace they summarise.
        let target  = ((win * src.sfreq() as f64) as usize * 2).clamp(512, 8192);
        let mut per_ch: Vec<Vec<f64>> = Vec::new();
        for k in 0..SURVEY_WINDOWS {
            let t0 = (dur - win) * (k as f64 + 0.5) / SURVEY_WINDOWS as f64;
            let c  = src.decode_view(t0, t0 + win, target, None, montage, self.chain.as_deref(), fast);
            if per_ch.len() < c.ch_range.len() { per_ch.resize(c.ch_range.len(), Vec::new()); }
            for (i, &r) in c.ch_range.iter().enumerate() {
                if r.is_finite() { per_ch[i].push(r); }
            }
        }
        let spread: Vec<f64> = per_ch.into_iter().map(|mut v| {
            if v.is_empty() { return 0.0; }
            v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            v[v.len() / 2]
        }).collect();
        let rh = crate::data::row_height_from_spreads(&spread)?;
        Some((rh, spread))
    }

    /// Fix a finite document's scale from [`survey_scale`](Self::survey_scale) if it has
    /// none yet, or once a debounced processing change (`rescale_after`) has settled at
    /// `now`.  Bumps `scale_gen` (so views re-decode) and drops the overview when the scale
    /// actually changes.  A no-op for a live source (it auto-ranges instead).
    pub(crate) fn ensure_row_height(&mut self, now: f64) {
        if self.is_live() { return; }
        let due = self.rescale_after.is_some_and(|t| now >= t);
        if self.row_height.is_some() && !due { return; }
        self.rescale_after = None;
        let Some((rh, spread)) = self.survey_scale() else { return };
        self.ch_spread = spread;
        if due {
            // Even if the global median `rh` rounds to the same value, individual
            // modality groups (e.g. ECG or Resp when switching FilterScope) may have
            // shifted — always re-derive per-group scales on a debounced re-survey.
            self.ch_gain.clear();
            self.group_scales.clear();
            self.group_ema.clear();
        }
        if self.row_height != Some(rh) {
            let had = self.row_height.replace(rh).is_some();
            self.scale_gen += 1;
            // Per-group gains are `row_height / group scale`, fixed when derived — re-derive
            // them against the new reference (the pane does so when they're empty).
            self.ch_gain.clear();
            self.group_scales.clear();
            self.group_ema.clear();
            if had {
                // The overview was decoded at the old scale — rebuild it at the new one.
                self.overview      = None;
                self.overview_orig = None;
                self.overview_rx   = None;
            }
        }
    }

    /// Kick off the whole-file overview build once the first window has fixed
    /// the canonical scale.  Runs once per file, on a background thread.
    pub(crate) fn ensure_overview(&mut self) {
        if self.overview.is_some() || self.overview_rx.is_some() { return; }
        let Some(src) = self.decode_source() else { return };
        // Reuse the canonical scale once a window has set it; otherwise let the
        // build derive its own (and adopt it in `poll_overview`).  Deriving here
        // lets the overview bootstrap even when `row_height` was just cleared by
        // a filter change at full zoom-out.
        let row_h = self.row_height;
        let dur = src.duration_s();
        let chain = self.chain.clone();
        let montage = self.montage.clone();
        let fast = self.montage_fast.clone();
        // While ASR is active `src` is the cleaned source; also decode the original
        // (ASR-off) source so the full-zoom view can draw the dimmed ghost under it.
        let orig = self.asr_source.is_some().then(|| self.source.clone()).flatten();
        let (tx, rx) = std::sync::mpsc::channel();
        self.overview_rx = Some(rx);
        std::thread::spawn(move || {
            let m = montage.as_deref().map(Vec::as_slice);
            let cache = src.decode_view(0.0, dur, super::TARGET_POINTS, row_h, m, chain.as_deref(), fast.as_ref());
            let ghost = orig.map(|o| o.decode_view(
                0.0, dur, super::TARGET_POINTS, Some(cache.row_height_uv), m, chain.as_deref(), fast.as_ref()));
            let _ = tx.send((cache, ghost));
        });
    }

    /// Display channel names in the order the analysis background uses them
    /// (montage names with a montage, else the visible-channel projection, else
    /// all source channels).  A spectrogram pane's channel index refers to this
    /// list.
    pub(crate) fn display_channel_names(&self) -> Vec<String> {
        let src = self.source.as_ref().map(|s| s.channel_names().to_vec()).unwrap_or_default();
        if let Some(m) = &self.edits.montage {
            m.compile(&src).into_iter().map(|c| c.name).collect()
        } else if let Some(chs) = &self.edits.channels {
            chs.iter().filter(|e| e.visible).map(|e| e.name.clone()).collect()
        } else {
            src
        }
    }

    /// The processing signature that determines the whole-recording PSD (filters,
    /// montage, and — when no montage — the visible-channel projection), matching
    /// the export pipeline so the spectrum reflects what the plot shows.
    fn spectrum_key(&self, method: crate::dsp::SpectrumMethod) -> super::SpectrumKey {
        let montage = self.edits.montage.clone();
        let interp = self.edits.interp.clone().filter(|s| !s.is_empty());
        let ica = self.edits.ica.clone().filter(|s| !s.is_empty());
        // A montage — or active ICA cleaning — owns the channel set (the decode
        // plan folds the projection in), so the hide/reorder/rename projection is
        // skipped then and the builders index all decoded channels (mirrors
        // `do_export` + `channel_projection`).
        let proj = (!self.edits.montage_owns_channels())
            .then(|| self.edits.visible_projection(usize::MAX))
            .flatten();
        super::SpectrumKey {
            filters:      self.edits.filters.clone(),
            filter_scope: self.edits.filter_scope,
            montage, interp, ica, proj, method,
        }
    }

    /// Ensure a fresh whole-recording PSD is built (or building) for the current
    /// processing.  Cheap no-op when the cached spectrum already matches; otherwise
    /// spawns a background build.  A PSD is an *average over segments*, so rather
    /// than decode the whole file it samples up to `SPEC_BUDGET_S` seconds of data
    /// as `decode_view` windows spread across the recording (the entire file when
    /// it's short enough), applies the same montage + filter as the plot, Welch-
    /// estimates each window, and averages — bounding cost regardless of file
    /// length.  Called only for documents shown by a whole-recording spectrum pane.
    pub(crate) fn ensure_spectrum(&mut self, method: crate::dsp::SpectrumMethod) {
        let Some(src) = self.decode_source() else { return };
        let key = self.spectrum_key(method);
        // Already have — or are already building — the right one.
        if self.spectrum.is_current(&key) { return; }

        // Compile the montage ∘ interp plan / filter fresh from the specs (don't
        // depend on the document's cached chain/montage, which sync one frame later).
        let names = src.channel_names().to_vec();
        let (montage, fast) = self.compile_channel_plan(&names);
        let filter_mask = self.filter_mask(&names, montage.as_deref());
        let super::SpectrumKey { filters, proj, .. } = key.clone();
        let sfreq = src.sfreq();
        let dur   = src.duration_s();

        let (tx, rx) = std::sync::mpsc::channel();
        self.spectrum.begin(key, rx);
        std::thread::spawn(move || {
            use rayon::prelude::*;

            /// Total seconds of signal analyzed (spread across the file); more
            /// than enough Welch segments for a smooth estimate.
            const SPEC_BUDGET_S: f64 = 200.0;
            /// Length of each spread window when the file exceeds the budget.
            const SPEC_WINDOW_S: f64 = 25.0;

            /// Length of the single raw-FFT window: one centred stretch, long enough
            /// for a fine (sharp) frequency grid but bounded so the lone FFT stays cheap.
            const RAW_WINDOW_S: f64 = 30.0;

            // Welch and Multitaper average many spread windows on a shared (capped) grid;
            // Raw takes a single centred window and FFTs the whole thing, no averaging.
            let raw = method == crate::dsp::SpectrumMethod::Raw;
            let (windows, nperseg) = if raw {
                let wlen = dur.min(RAW_WINDOW_S);
                let t0   = ((dur - wlen) / 2.0).max(0.0);
                (vec![(t0, t0 + wlen)], 0)
            } else {
                let windows   = crate::dsp::spread_windows(dur, SPEC_BUDGET_S, SPEC_WINDOW_S);
                // Fix nperseg once (from the nominal window length) so every window's
                // PSD shares a frequency grid and they can be averaged bin-for-bin.
                let nominal_s = if dur <= SPEC_BUDGET_S { dur } else { SPEC_WINDOW_S };
                (windows, crate::dsp::default_nperseg((nominal_s * sfreq as f64) as usize))
            };
            // Precompute DPSS tapers once for the fixed segment length so every
            // channel and window shares them without redundant eigensolves.
            let mt_tapers = (method == crate::dsp::SpectrumMethod::Multitaper && nperseg >= 8)
                .then(|| crate::dsp::DpssTapers::new(
                    nperseg,
                    crate::dsp::DEFAULT_NW.min(nperseg as f64 * 0.45),
                    None,
                ))
                .flatten();
            let chain     = crate::dsp::FilterChain::design(&filters, sfreq).with_mask(filter_mask);
            let m_slice   = montage.as_deref();

            // Accumulate per-channel PSD sums across windows, then average.
            let mut names_out: Vec<String> = Vec::new();
            let mut sums:  Vec<Vec<f64>>   = Vec::new();
            let mut freqs: Vec<f64>        = Vec::new();
            let mut n_win = 0usize;

            // Welch/Multitaper need a valid segment length; Raw only needs ≥ 2 samples per window.
            if raw || nperseg > 0 {
                for (t0, t1) in windows {
                    let wsamp = ((t1 - t0) * sfreq as f64).ceil() as usize;
                    if wsamp < if raw { 2 } else { nperseg } { continue; }
                    // Force a raw (non-enveloped) decode: bins ≥ raw samples.
                    let target = wsamp * 2 + 16;
                    let cache = src.decode_view(
                        t0, t1, target, None, m_slice, Some(&chain), fast.as_ref());

                    // Display channels: the projection (no montage) or every decoded
                    // (montage-derived) channel.
                    let display: Vec<(usize, String)> = match &proj {
                        Some(p) => p.clone(),
                        None => cache.channel_names.iter().enumerate()
                            .map(|(i, n)| (i, n.clone())).collect(),
                    };
                    let fs = sfreq as f64;
                    let win: Vec<(String, crate::dsp::Psd)> = display.par_iter().map(|(ci, name)| {
                        let empty = crate::dsp::Psd { freqs: Vec::new(), psd: Vec::new() };
                        let psd = cache.trace(*ci).map(|t| {
                            let sig = crate::data::stats::to_f64(t);
                            match method {
                                crate::dsp::SpectrumMethod::Raw =>
                                    crate::dsp::magnitude_spectrum(&sig, fs),
                                crate::dsp::SpectrumMethod::Welch =>
                                    crate::dsp::welch(&sig, fs, nperseg, nperseg / 2),
                                crate::dsp::SpectrumMethod::Multitaper =>
                                    mt_tapers.as_ref().map(|tp| tp.psd_segmented(
                                        &sig, fs, nperseg / 2, crate::dsp::MultitaperWeighting::Adaptive,
                                    )).unwrap_or(crate::dsp::Psd { freqs: Vec::new(), psd: Vec::new() }),
                            }
                        }).unwrap_or(empty);
                        (name.clone(), psd)
                    }).collect();

                    if names_out.is_empty() {
                        for (name, psd) in &win {
                            names_out.push(name.clone());
                            sums.push(psd.psd.clone());
                        }
                        if let Some((_, p)) = win.first() { freqs = p.freqs.clone(); }
                    } else {
                        for (acc, (_, psd)) in sums.iter_mut().zip(win.iter()) {
                            if acc.len() == psd.psd.len() {
                                for (a, b) in acc.iter_mut().zip(psd.psd.iter()) { *a += b; }
                            }
                        }
                    }
                    n_win += 1;
                }
            }

            let inv = 1.0 / n_win.max(1) as f64;
            let channels: Vec<(String, crate::dsp::Psd)> = names_out.into_iter().zip(sums)
                .map(|(name, sum)| {
                    let psd = sum.into_iter().map(|v| v * inv).collect();
                    (name, crate::dsp::Psd { freqs: freqs.clone(), psd })
                })
                .collect();
            let _ = tx.send(super::SpectrumData { channels });
        });
    }

    /// Receive a finished whole-recording PSD build.
    pub(crate) fn poll_spectrum(&mut self, ctx: &egui::Context) {
        if self.spectrum.poll() { ctx.request_repaint(); }
    }

    /// Ensure fresh bad-channel detection metrics are built (or building) for the
    /// current filter chain.  Detection runs on the *source* channels (raw +
    /// filters, no montage/interpolation) since badness is per physical electrode.
    /// Like the spectrum, it samples a bounded stretch of the recording rather
    /// than the whole file.  Called only while the bad-channel review UI is open.
    pub(crate) fn ensure_badchan(&mut self, ctx: &egui::Context, fallback_mains_hz: f64) {
        let Some(src) = self.source.clone() else { return };
        let line_hz = self.info.as_ref().and_then(|i| i.power_line_hz)
            .unwrap_or(fallback_mains_hz);
        let key = super::BadChanKey {
            filters:      self.edits.filters.clone(),
            filter_scope: self.edits.filter_scope,
            ch_kinds_sig: self.edits.ch_kinds_sig(),
            line_hz_bits: line_hz.to_bits(),
        };
        if self.badchan.is_current(&key) { return; }

        let names       = src.channel_names().to_vec();
        let filter_mask = self.filter_mask(&names, None);
        let eeg_mask    = self.eeg_mask(&names);
        let positions   = crate::interp::positions_for(&names, self.electrodes.as_deref());
        let filters     = key.filters.clone();
        let sfreq       = src.sfreq();
        let ctx         = ctx.clone();

        let (tx, rx) = std::sync::mpsc::channel();
        self.badchan.begin(key, rx);
        std::thread::spawn(move || {
            /// Total seconds of signal analyzed for detection (spread across file).
            const BUDGET_S: f64 = 60.0;
            /// Length of each spread window when the file exceeds the budget.
            const WINDOW_S: f64 = 20.0;

            let chain = crate::dsp::FilterChain::design(&filters, sfreq).with_mask(filter_mask);
            let (data, window_lens) = crate::interp::detect::sample_filtered_windows(
                &*src, &chain, BUDGET_S, WINDOW_S,
            );
            let metrics = crate::interp::detect::detect(&crate::interp::detect::DetectInput {
                names:       &names,
                data:        &data,
                fs:          sfreq as f64,
                positions:   &positions,
                line_hz,
                eligible:    Some(&eeg_mask),
                window_lens: &window_lens,
            });
            let _ = tx.send(super::BadChanData { metrics });
            ctx.request_repaint();
        });
    }

    /// Receive a finished bad-channel detection pass.
    pub(crate) fn poll_badchan(&mut self, ctx: &egui::Context) {
        if self.badchan.poll() { ctx.request_repaint(); }
    }

    /// Ensure a fresh spectrogram grid is built (or building) for `channel` under
    /// the current processing.  Cheap no-op when the cache already matches.  The
    /// build samples `SPECTRO_COLS` short windows uniformly across the recording,
    /// Welch-estimates each into one column, and stacks them — bounded cost
    /// regardless of file length, and uniform in time so it renders as an image.
    /// `channel` indexes the *displayed* channels (projection / montage order).
    pub(crate) fn ensure_spectrogram(&mut self, channel: usize, method: super::SpectrogramMethod) {
        let Some(src) = self.decode_source() else { return };
        // The spectrogram tracks its own estimator (`method`), separate from the spectrum pane's.
        let super::SpectrumKey { filters, filter_scope, montage, interp, ica, proj, method: _ } =
            self.spectrum_key(crate::dsp::SpectrumMethod::Welch);
        let key = super::SpectrogramKey { channel, method, filters, filter_scope, montage, interp, ica, proj };
        if self.spectrogram.is_current(&key) { return; }

        let names = src.channel_names().to_vec();
        let (montage_c, fast) = self.compile_channel_plan(&names);
        let filter_mask = self.filter_mask(&names, montage_c.as_deref());
        let super::SpectrogramKey { channel, method, filters, proj, .. } = key.clone();
        let sfreq = src.sfreq();
        let dur   = src.duration_s();

        let (tx, rx) = std::sync::mpsc::channel();
        self.spectrogram.begin(key, rx);
        std::thread::spawn(move || {
            /// Number of time columns (image width); each is one short window's PSD.
            const SPECTRO_COLS: usize = 500;
            /// Nominal per-column window length (s) → sets the frequency resolution.
            const WIN_S: f64 = 2.0;

            let fs      = sfreq as f64;
            let chain   = crate::dsp::FilterChain::design(&filters, sfreq).with_mask(filter_mask);
            let m_slice = montage_c.as_deref();
            let win_s   = WIN_S.min(dur);
            let nperseg = crate::dsp::default_nperseg((win_s * fs) as usize);

            // Precompute DPSS tapers + FFT plan once for the fixed column window when
            // running Multitaper (Prerau et al. 2017: NW = 3.0 → 5 Slepian tapers).
            let mt_win_len = ((win_s * fs).floor() as usize).min(2048);
            let mt_plan = (method == super::SpectrogramMethod::Multitaper && mt_win_len >= 16)
                .then(|| {
                    let nw = crate::dsp::DEFAULT_SPECTRO_NW.min(mt_win_len as f64 * 0.45);
                    let tapers = crate::dsp::DpssTapers::new(mt_win_len, nw, None)?;
                    let mut planner = rustfft::FftPlanner::<f64>::new();
                    let fft = planner.plan_fft_forward(mt_win_len);
                    let scratch = crate::dsp::MultitaperScratch::new(mt_win_len, tapers.n_tapers());
                    Some((tapers, fft, scratch))
                })
                .flatten();

            // Resolve the display channel to the decoded-trace index.  With a
            // montage (proj is None) or no projection, the display index is the
            // trace index; with a projection it maps through `proj`.
            let trace_idx = match &proj {
                Some(p) => p.get(channel).map(|(s, _)| *s),
                None => Some(channel),
            };
            let _ = &names;

            let mut cols:  Vec<Vec<f64>> = Vec::with_capacity(SPECTRO_COLS);
            let mut freqs: Vec<f64> = Vec::new();

            let ready = match method {
                super::SpectrogramMethod::Welch      => nperseg > 0 && dur > 0.0,
                super::SpectrogramMethod::Multitaper => mt_plan.is_some() && dur > 0.0,
                super::SpectrogramMethod::Superlet   => fs > 4.0 && dur > 0.25,
            };

            // Superlet frequency grid: 1.0 Hz up to min(100 Hz, 0.45*fs) in 0.5 Hz steps
            // (matches the spectrogram fmax presets while staying fast per column).
            let slt_freqs: Vec<f64> = if method == super::SpectrogramMethod::Superlet && ready {
                let f_hi = (fs * 0.45).min(100.0);
                let n_f = ((f_hi - 1.0) / 0.5).floor().max(1.0) as usize + 1;
                (0..n_f).map(|k| 1.0 + k as f64 * 0.5).collect()
            } else {
                Vec::new()
            };
            let slt_cfg = crate::dsp::SuperletConfig::default();

            if ready {
                let mut mt_plan = mt_plan;
                if let Some((ref tapers, _, _)) = mt_plan {
                    freqs = tapers.freqs(fs);
                } else if method == super::SpectrogramMethod::Superlet {
                    freqs = slt_freqs.clone();
                }
                for i in 0..SPECTRO_COLS {
                    // Uniform column centre; clamp the window inside the recording.
                    let col_win = if method == super::SpectrogramMethod::Superlet {
                        4.0f64.min(dur)
                    } else {
                        win_s
                    };
                    let col_half = col_win * 0.5;
                    let c  = dur * (i as f64 + 0.5) / SPECTRO_COLS as f64;
                    let t0 = (c - col_half).clamp(0.0, (dur - col_win).max(0.0));
                    let t1 = (t0 + col_win + 2.0 / fs.max(1.0)).min(dur);
                    // Raw (non-enveloped) decode of this short window.
                    let wsamp = ((t1 - t0) * fs).ceil() as usize;
                    let target = wsamp * 2 + 16;
                    let cache = src.decode_view(
                        t0, t1, target, None, m_slice, Some(&chain), fast.as_ref());
                    let col = match method {
                        super::SpectrogramMethod::Welch => {
                            let psd = trace_idx.and_then(|ti| cache.trace(ti))
                                .filter(|t| t.len() >= nperseg)
                                .map(|t| crate::dsp::welch(&crate::data::stats::to_f64(t),
                                                           fs, nperseg, nperseg / 2))
                                .unwrap_or(crate::dsp::Psd { freqs: Vec::new(), psd: Vec::new() });
                            if freqs.is_empty() && !psd.freqs.is_empty() {
                                freqs = psd.freqs;
                            }
                            psd.psd
                        }
                        super::SpectrogramMethod::Multitaper => {
                            if let Some((ref tapers, ref fft, ref mut scratch)) = mt_plan {
                                trace_idx.and_then(|ti| cache.trace(ti))
                                    .filter(|t| t.len() >= tapers.len)
                                    .map(|t| {
                                        let sig = crate::data::stats::to_f64(t);
                                        tapers.psd_segment(
                                            &sig[..tapers.len],
                                            fs,
                                            crate::dsp::MultitaperWeighting::Adaptive,
                                            &**fft,
                                            scratch,
                                        )
                                    })
                                    .unwrap_or_default()
                            } else {
                                Vec::new()
                            }
                        }
                        super::SpectrogramMethod::Superlet => {
                            trace_idx.and_then(|ti| cache.trace(ti))
                                .filter(|t| t.len() >= 16)
                                .map(|t| {
                                    let sig = crate::data::stats::to_f64(t);
                                    let rel = ((c - t0) / (t1 - t0).max(1e-9)).clamp(0.0, 1.0);
                                    let center = ((rel * (sig.len() - 1) as f64).round() as usize)
                                        .min(sig.len() - 1);
                                    crate::dsp::superlet_column(&sig, center, fs, &slt_freqs, &slt_cfg)
                                })
                                .unwrap_or_default()
                        }
                    };
                    cols.push(col);
                }
            }

            // Flatten to a row-major grid, zero-filling any short/failed column so
            // every row has the same width.
            let n_freq = freqs.len();
            let n_time = if n_freq == 0 { 0 } else { cols.len() };
            let mut power = vec![0.0f32; n_time * n_freq];
            for (t, col) in cols.iter().enumerate().take(n_time) {
                for f in 0..n_freq {
                    power[t * n_freq + f] = col.get(f).copied().unwrap_or(0.0) as f32;
                }
            }
            let _ = tx.send(super::SpectrogramData {
                freqs, power, n_time, n_freq, channel, method, duration_s: dur,
            });
        });
    }

    /// Receive a finished spectrogram build.
    pub(crate) fn poll_spectrogram(&mut self, ctx: &egui::Context) {
        if self.spectrogram.poll() { ctx.request_repaint(); }
    }

    /// Ensure a fresh ERP is built (or building) for `event` under the current
    /// processing + epoch window.  Cheap no-op when the cache already matches.
    /// Slices a peri-event window `[onset+pre, onset+post]` out of the recording
    /// for every matching event onset (skipping any that fall outside the file),
    /// samples each onto the shared grid, and hands them to `dsp::epoch::average`
    /// for baseline correction + averaging.  Unlike the spectrum/spectrogram this
    /// depends on the events, so its key includes the matching onsets — editing
    /// an annotation rebuilds it.
    pub(crate) fn ensure_erp(
        &mut self,
        event:      &str,
        pre_s:      f64,
        post_s:     f64,
        baseline:   Option<(f64, f64)>,
        autoreject: bool,
    ) {
        let Some(src) = self.decode_source() else { return };
        // The spectrogram is always Welch-based, so the key's method is irrelevant here.
        let super::SpectrumKey { filters, filter_scope, montage, interp, ica, proj, method: _ } =
            self.spectrum_key(crate::dsp::SpectrumMethod::Welch);
        // Onsets of every event whose label matches (annotations are the source
        // of truth, so edits flow through the key).
        let onsets: Vec<f64> = self.edits.annotations.iter()
            .filter(|a| a.text == event)
            .map(|a| a.onset_s)
            .collect();
        let key = super::ErpKey {
            event: event.to_string(), onsets, pre_s, post_s, baseline, autoreject,
            filters, filter_scope, montage, interp, ica, proj,
        };
        if self.erp.is_current(&key) { return; }

        let names = src.channel_names().to_vec();
        let (montage_c, fast) = self.compile_channel_plan(&names);
        let filter_mask = self.filter_mask(&names, montage_c.as_deref());
        let electrodes = self.electrodes.clone();
        let super::ErpKey { event, onsets, pre_s, post_s, baseline, autoreject, filters, proj, .. } = key.clone();
        let sfreq = src.sfreq();
        let dur   = src.duration_s();

        let (tx, rx) = std::sync::mpsc::channel();
        self.erp.begin(key, rx);
        std::thread::spawn(move || {
            use crate::dsp::{autoreject as ar, epoch};
            use rayon::prelude::*;

            let chain   = crate::dsp::FilterChain::design(&filters, sfreq).with_mask(filter_mask);
            let m_slice = montage_c.as_deref();
            let times   = epoch::grid(pre_s, post_s, sfreq as f64);
            let bl_idx  = baseline.map(|(lo, hi)| epoch::baseline_indices(&times, lo, hi));

            let mut in_bounds: Vec<f64> = Vec::with_capacity(onsets.len());
            let mut n_dropped = 0usize;
            for &onset in &onsets {
                let (t0, t1) = (onset + pre_s, onset + post_s);
                if t0 < 0.0 || t1 > dur {
                    n_dropped += 1; // window runs off the start/end of the file
                } else {
                    in_bounds.push(onset);
                }
            }

            // Fast path: when epochs overlap or pack densely inside a moderate
            // continuous span (e.g. 100 P300 stimuli in 31 s at 2048 Hz),
            // decode `[t_min, t_max]` ONCE at full native sample rate and slice
            // all epochs out of memory in parallel (avoiding 100× redundant
            // EDF/filter passes and per-epoch filter edge transients).
            let (mut epochs, disp_names): (Vec<Vec<Vec<f64>>>, Vec<String>) = if in_bounds.is_empty() {
                (Vec::new(), Vec::new())
            } else {
                let t_min = in_bounds.iter().fold(f64::INFINITY, |a, &o| a.min(o + pre_s));
                let t_max = in_bounds.iter().fold(f64::NEG_INFINITY, |a, &o| a.max(o + post_s));
                let span_s = (t_max - t_min).max(0.0);
                let total_epoch_s = in_bounds.len() as f64 * (post_s - pre_s).max(0.0);
                let span_samples = span_s * sfreq as f64;

                // Precompute nearest-neighbour indices into `cache.timestamps`
                // ONCE per epoch (a monotonic O(M) scan shared across all
                // channels instead of repeating O(log N) binary searches per
                // channel × sample).
                let slice_epoch = |cache: &crate::data::PlotCache, display: &[(usize, String)], onset: f64| -> Vec<Vec<f64>> {
                    let ts = &cache.timestamps;
                    if ts.is_empty() {
                        return vec![vec![0.0; times.len()]; display.len()];
                    }
                    let last = ts.len() - 1;
                    let mut pos = ts.partition_point(|&x| x < onset + times[0]).min(last);
                    let idxs: Vec<usize> = times.iter().map(|&tr| {
                        let t = onset + tr;
                        while pos < last && ts[pos] < t {
                            pos += 1;
                        }
                        if pos == 0 {
                            0
                        } else if (ts[pos] - t).abs() < (t - ts[pos - 1]).abs() {
                            pos
                        } else {
                            pos - 1
                        }
                    }).collect();
                    display.iter().map(|&(ci, _)| {
                        match cache.trace(ci) {
                            Some(tr) => idxs.iter().map(|&i| tr.get(i).copied().unwrap_or(0.0) as f64).collect(),
                            None => vec![0.0; times.len()],
                        }
                    }).collect()
                };

                if span_s <= total_epoch_s * 1.25 && span_samples <= 300_000.0 {
                    let target = ((span_samples.ceil() as usize).saturating_mul(4)).max(65_536);
                    let cache = src.decode_view(
                        t_min, t_max, target, None, m_slice, Some(&chain), fast.as_ref());
                    let display: Vec<(usize, String)> = match &proj {
                        Some(p) => p.clone(),
                        None => cache.channel_names.iter().enumerate()
                            .map(|(i, n)| (i, n.clone())).collect(),
                    };
                    let dnames: Vec<String> = display.iter().map(|(_, n)| n.clone()).collect();
                    let eps: Vec<Vec<Vec<f64>>> = in_bounds.par_iter()
                        .map(|&onset| slice_epoch(&cache, &display, onset))
                        .collect();
                    (eps, dnames)
                } else {
                    // Sparse epochs across a long recording: decode each epoch
                    // at true native sample rate in parallel across cores.
                    let wsamp = ((post_s - pre_s) * sfreq as f64).ceil() as usize;
                    let target = (wsamp.saturating_mul(8)).max(65_536);
                    let decoded: Vec<(Vec<String>, Vec<Vec<f64>>)> = in_bounds.par_iter().map(|&onset| {
                        let (t0, t1) = (onset + pre_s, onset + post_s);
                        let cache = src.decode_view(
                            t0, t1, target, None, m_slice, Some(&chain), fast.as_ref());
                        let display: Vec<(usize, String)> = match &proj {
                            Some(p) => p.clone(),
                            None => cache.channel_names.iter().enumerate()
                                .map(|(i, n)| (i, n.clone())).collect(),
                        };
                        let dnames: Vec<String> = display.iter().map(|(_, n)| n.clone()).collect();
                        let ep = slice_epoch(&cache, &display, onset);
                        (dnames, ep)
                    }).collect();
                    let dnames = decoded.first().map(|(n, _)| n.clone()).unwrap_or_default();
                    let eps = decoded.into_iter().map(|(_, ep)| ep).collect();
                    (eps, dnames)
                }
            };

            // Optional Autoreject (Jas et al. 2017): cross-validated per-channel
            // thresholds + local spherical-spline repair + consensus epoch drop.
            let (n_repaired, n_ar_dropped) = if autoreject && epochs.len() >= 4 && !disp_names.is_empty() {
                let positions = crate::interp::positions_for(&disp_names, electrodes.as_deref());
                let res = ar::autoreject(&epochs, &positions, &ar::AutorejectConfig::default());
                let rep = res.repaired_epochs;
                let drp = res.dropped_indices.len();
                epochs = res.epochs;
                (rep, drp)
            } else {
                (0, 0)
            };

            let erp = epoch::average(times, &disp_names, &epochs, bl_idx);
            let _ = tx.send(super::ErpData {
                erp, event, n_dropped, n_repaired, n_ar_dropped, autoreject,
            });
        });
    }

    /// Receive a finished ERP build.
    pub(crate) fn poll_erp(&mut self, ctx: &egui::Context) {
        if self.erp.poll() { ctx.request_repaint(); }
    }

    /// Ensure a fresh Riemannian BCI cross-validation + probability timeline is
    /// built (or building) for the chosen event classes and decoder settings.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ensure_bci(
        &mut self,
        ctx:     &egui::Context,
        classes: &[String],
        decoder: crate::bci::BciDecoderKind,
        align:   crate::bci::BciAlignKind,
        pre_s:   f64,
        post_s:  f64,
        n_folds: usize,
    ) {
        if self.is_live() { return; }
        let Some(src) = self.decode_source() else { return };
        if classes.len() < 2 || post_s <= pre_s + 0.05 { return; }

        let mut sorted_classes = classes.to_vec();
        sorted_classes.sort();
        sorted_classes.dedup();
        if sorted_classes.len() < 2 { return; }

        let super::SpectrumKey { filters, filter_scope, montage, interp, ica, proj, method: _ } =
            self.spectrum_key(crate::dsp::SpectrumMethod::Welch);
        let events: Vec<(usize, f64)> = self.edits.annotations.iter()
            .filter_map(|a| {
                sorted_classes.binary_search(&a.text).ok().map(|ci| (ci, a.onset_s))
            })
            .collect();
        if events.len() < 4 { return; }

        let key = super::BciKey {
            classes: sorted_classes, events, decoder, align, pre_s, post_s, n_folds,
            filters, filter_scope, montage, interp, ica, proj,
        };
        if self.bci.is_current(&key) { return; }

        let names = src.channel_names().to_vec();
        let (montage_c, fast) = self.compile_channel_plan(&names);
        let filter_mask = self.filter_mask(&names, montage_c.as_deref());
        let super::BciKey { classes, events, decoder, align, pre_s, post_s, n_folds, filters, proj, .. } = key.clone();
        let sfreq = src.sfreq();
        let dur   = src.duration_s();

        let (tx, rx) = std::sync::mpsc::channel();
        self.bci.begin(key, rx);
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            use rayon::prelude::*;
            use crate::bci::{
                cross_validate, BciAlignKind, BciDecoder, BciDecoderKind, CvReport,
                EuclideanAligner, RiemannProcrustes, Xdawn, DEFAULT_XDAWN_FILTERS,
            };
            use crate::dsp::epoch;
            use crate::linalg::cov_lwf;

            let fail = |msg: &str| {
                let empty_report = CvReport {
                    classes: Vec::new(),
                    accuracy: 0.0,
                    balanced_accuracy: 0.0,
                    confusion: Vec::new(),
                    fold_accuracies: Vec::new(),
                    n_trials: 0,
                };
                let _ = tx.send(super::BciData {
                    class_names: Vec::new(),
                    report: empty_report,
                    timeline_t: Vec::new(),
                    timeline_probs: Vec::new(),
                    event_onsets: Vec::new(),
                    n_channels: 0,
                    n_epochs: 0,
                    error: Some(msg.to_string()),
                });
                ctx.request_repaint();
            };

            let fs      = sfreq as f64;
            let chain   = crate::dsp::FilterChain::design(&filters, sfreq).with_mask(filter_mask);
            let m_slice = montage_c.as_deref();
            let times   = epoch::grid(pre_s, post_s, fs);
            if times.len() < 8 {
                fail("Epoch window is too short for the current sample rate");
                return;
            }

            // Pick up to 32 evenly-spaced scalp-EEG channels once from a cache header.
            let pick_channels = |cache: &crate::data::PlotCache| -> Vec<usize> {
                let display: Vec<(usize, String)> = match &proj {
                    Some(p) => p.clone(),
                    None => cache.channel_names.iter().enumerate()
                        .map(|(i, n)| (i, n.clone())).collect(),
                };
                let eeg_disp: Vec<usize> = display.iter()
                    .filter(|(_, n)| {
                        crate::signal::ChannelMeta::resolve_file(n, "uV").kind
                            == crate::signal::ChannelKind::Eeg
                    })
                    .map(|(i, _)| *i)
                    .collect();
                let pool = if eeg_disp.len() >= 2 { eeg_disp } else {
                    display.iter().map(|(i, _)| *i).collect()
                };
                // Cap to 20 evenly-spaced scalp-EEG channels (~full 10-20 coverage) so
                // SPD eigendecompositions stay fast and well-conditioned on 30–100 trials.
                const MAX_CH: usize = 20;
                if pool.len() <= MAX_CH {
                    pool
                } else {
                    (0..MAX_CH).map(|k| pool[k * pool.len() / MAX_CH]).collect()
                }
            };

            // Monotonic O(M) timestamp index lookup shared across all channels of a window.
            let slice_from_cache = |cache: &crate::data::PlotCache, picked: &[usize], base_t: f64, grid: &[f64]| -> Vec<Vec<f64>> {
                let ts = &cache.timestamps;
                let n_ts = ts.len();
                let mut idxs = Vec::with_capacity(grid.len());
                if n_ts > 0 {
                    let mut p = ts.partition_point(|&x| x < base_t + grid[0]);
                    for &tr in grid {
                        let qt = base_t + tr;
                        while p < n_ts && ts[p] < qt { p += 1; }
                        let idx = if p == 0 {
                            0
                        } else if p >= n_ts {
                            n_ts - 1
                        } else if (ts[p] - qt).abs() < (qt - ts[p - 1]).abs() {
                            p
                        } else {
                            p - 1
                        };
                        idxs.push(idx);
                    }
                }
                picked.iter().map(|&ch_i| {
                    let Some(tr) = cache.trace(ch_i) else { return vec![0.0; grid.len()]; };
                    idxs.iter().map(|&ix| tr.get(ix).map_or(0.0, |&v| v as f64)).collect()
                }).collect()
            };

            // Single continuous true-raw decode for typical recordings (≤ 400k samples/ch),
            // eliminating ~190 repeated EDF/BDF window reads across epochs + sliding timeline.
            let total_samples = (dur * fs).ceil() as usize;
            let full_cache = (total_samples > 0 && total_samples <= 400_000).then(|| {
                let target = (total_samples.saturating_mul(8)).max(65_536);
                src.decode_view(0.0, dur, target, None, m_slice, Some(&chain), fast.as_ref())
            });

            let valid_events: Vec<(usize, f64)> = events.iter().copied()
                .filter(|&(_, onset)| onset + pre_s >= 0.0 && onset + post_s <= dur)
                .collect();
            if valid_events.len() < 4 {
                fail("Fewer than 4 in-bounds trials for the selected classes and epoch window");
                return;
            }

            let picked_idx: Vec<usize> = if let Some(fc) = &full_cache {
                pick_channels(fc)
            } else {
                let (_, o0) = valid_events[0];
                let wsamp = ((post_s - pre_s) * fs).ceil() as usize;
                let target = (wsamp.saturating_mul(8)).max(65_536);
                let probe = src.decode_view(
                    o0 + pre_s, o0 + post_s, target, None, m_slice, Some(&chain), fast.as_ref());
                pick_channels(&probe)
            };
            if picked_idx.len() < 2 {
                fail("Need at least 2 EEG channels to compute SPD covariances");
                return;
            }

            let trials: Vec<Vec<Vec<f64>>> = if let Some(fc) = &full_cache {
                valid_events.par_iter()
                    .map(|&(_, onset)| slice_from_cache(fc, &picked_idx, onset, &times))
                    .collect()
            } else {
                let wsamp = ((post_s - pre_s) * fs).ceil() as usize;
                let target = (wsamp.saturating_mul(8)).max(65_536);
                valid_events.par_iter().map(|&(_, onset)| {
                    let cache = src.decode_view(
                        onset + pre_s, onset + post_s, target, None, m_slice, Some(&chain), fast.as_ref());
                    slice_from_cache(&cache, &picked_idx, onset, &times)
                }).collect()
            };
            let labels: Vec<usize> = valid_events.iter().map(|&(ci, _)| ci).collect();
            let mut event_onsets = vec![Vec::<f64>::new(); classes.len()];
            for &(ci, onset) in &valid_events {
                event_onsets[ci].push(onset);
            }

            let Some(report) = cross_validate(&trials, &labels, decoder, align, n_folds) else {
                fail("Could not cross-validate — ensure ≥ 2 in-bounds trials per class with non-flat signal");
                return;
            };

            // Fit final decoder + alignment on all trials to score a sliding-window
            // posterior probability timeline over the recording.
            let xdawn_opt = if decoder == BciDecoderKind::XdawnRiemann {
                let Some(xd) = Xdawn::fit(&trials, &labels, DEFAULT_XDAWN_FILTERS) else {
                    fail("xDAWN spatial filter fit failed on the selected trials");
                    return;
                };
                Some(xd)
            } else {
                None
            };
            let raw_covs: Option<Vec<_>> = if let Some(xd) = &xdawn_opt {
                let mut cls_counts = vec![0usize; classes.len()];
                for &y in &labels { cls_counts[y] += 1; }
                trials.par_iter().zip(&labels)
                    .map(|(tr, &y)| xd.super_trial_cov_loo(tr, y, cls_counts[y]))
                    .collect()
            } else {
                trials.par_iter().map(|tr| cov_lwf(tr)).collect()
            };
            let Some(raw_covs) = raw_covs else {
                fail("Covariance estimation failed (degenerate or flat epochs)");
                return;
            };
            let cov_dim = raw_covs[0].rows;
            let (fit_covs, ea_opt, rpa_opt) = match align {
                BciAlignKind::None => (raw_covs, None, None),
                BciAlignKind::Euclidean => {
                    let mut ea = EuclideanAligner::new(cov_dim, None);
                    for c in &raw_covs {
                        if ea.update_cov(c).is_none() {
                            fail("Euclidean alignment failed on covariance set");
                            return;
                        }
                    }
                    let aligned: Option<Vec<_>> = raw_covs.par_iter().map(|c| ea.align_cov(c)).collect();
                    let Some(aligned) = aligned else {
                        fail("Euclidean alignment transform failed");
                        return;
                    };
                    (aligned, Some(ea), None)
                }
                BciAlignKind::RiemannProcrustes => {
                    let Some(rpa) = RiemannProcrustes::fit(&raw_covs, true) else {
                        fail("Riemannian Procrustes alignment failed");
                        return;
                    };
                    let aligned: Option<Vec<_>> = raw_covs.par_iter().map(|c| rpa.transform(c)).collect();
                    let Some(aligned) = aligned else {
                        fail("Riemannian Procrustes transform failed");
                        return;
                    };
                    (aligned, None, Some(rpa))
                }
            };
            let Some(model) = BciDecoder::fit(decoder, &fit_covs, &labels) else {
                fail("Riemannian decoder fit failed on the selected trials");
                return;
            };

            const TIMELINE_STEPS: usize = 120;
            let win_len_s = (post_s - pre_s).max(0.2);
            let win_grid = epoch::grid(0.0, win_len_s, fs);
            let mut timeline_t = Vec::with_capacity(TIMELINE_STEPS);
            let mut timeline_probs = vec![Vec::<f64>::with_capacity(TIMELINE_STEPS); classes.len()];
            if dur > win_len_s {
                let wsamp = (win_len_s * fs).ceil() as usize;
                let target = (wsamp.saturating_mul(8)).max(65_536);
                let step_rows: Vec<Option<(f64, Vec<f64>)>> = (0..TIMELINE_STEPS).into_par_iter().map(|step| {
                    let t0 = (dur - win_len_s) * (step as f64) / ((TIMELINE_STEPS - 1) as f64);
                    let t1 = t0 + win_len_s;
                    let seg: Vec<Vec<f64>> = if let Some(fc) = &full_cache {
                        slice_from_cache(fc, &picked_idx, t0, &win_grid)
                    } else {
                        let cache = src.decode_view(
                            t0, t1, target, None, m_slice, Some(&chain), fast.as_ref());
                        slice_from_cache(&cache, &picked_idx, t0, &win_grid)
                    };
                    let mut cov = if let Some(xd) = &xdawn_opt {
                        xd.super_trial_cov(&seg)?
                    } else {
                        cov_lwf(&seg)?
                    };
                    if let Some(ea) = &ea_opt {
                        cov = ea.align_cov(&cov)?;
                    } else if let Some(rpa) = &rpa_opt {
                        cov = rpa.transform(&cov)?;
                    }
                    let probs = model.predict_proba(&cov)?;
                    let row: Vec<f64> = (0..classes.len())
                        .map(|ci| probs.iter().find(|&&(c, _)| c == ci).map_or(0.0, |&(_, p)| p))
                        .collect();
                    Some((t0 + 0.5 * win_len_s, row))
                }).collect();
                for entry in step_rows.into_iter().flatten() {
                    timeline_t.push(entry.0);
                    for (ci, p_vec) in timeline_probs.iter_mut().enumerate() {
                        p_vec.push(entry.1[ci]);
                    }
                }
            }

            let _ = tx.send(super::BciData {
                class_names: classes,
                report,
                timeline_t,
                timeline_probs,
                event_onsets,
                n_channels: picked_idx.len(),
                n_epochs: trials.len(),
                error: None,
            });
            ctx.request_repaint();
        });
    }

    /// Receive a finished BCI cross-validation + timeline build.
    pub(crate) fn poll_bci(&mut self, ctx: &egui::Context) {
        if self.bci.poll() { ctx.request_repaint(); }
    }

    /// The processing + fit signature that determines the ICA decomposition.
    /// Reuses the same filter / montage / interp / projection as the spectrum, plus
    /// the FastICA parameters (so it rebuilds when the processed data or the fit
    /// settings change, but *not* when the rejected set changes — that needs no
    /// refit).
    fn ica_key(&self, n_components: Option<usize>) -> super::IcaKey {
        // The fit runs on the display base (montage ∘ interp ∘ projection), so the
        // key captures that projection directly — independent of `edits.ica`, so
        // rejecting components reuses the same decomposition (no refit).  Mirrors
        // `compile_display_base`'s channel selection.
        let montage = self.edits.montage.clone();
        let interp  = self.edits.interp.clone().filter(|s| !s.is_empty());
        let proj = if montage.is_some() {
            None
        } else {
            self.edits.channels.as_ref().map(|c| {
                c.iter().filter(|e| e.visible).map(|e| (e.src, e.name.clone())).collect()
            })
        };
        super::IcaKey {
            filters:      self.edits.filters.clone(),
            filter_scope: self.edits.filter_scope,
            montage, interp, proj, n_components,
            max_iter: crate::ica::fastica::IcaOpts::default().max_iter,
            seed:     crate::ica::fastica::IcaOpts::default().seed,
        }
    }

    /// Ensure a fresh ICA decomposition is built (or building) for the current
    /// processing.  Cheap no-op when the cached fit already matches; otherwise
    /// spawns a background FastICA on a bounded sample of the display channels
    /// (same windowed sampling as `ensure_spectrum` — decode several spread
    /// windows and concatenate them along time), then precomputes per-component
    /// activation previews and spectra so the pane is pure-draw.  Called only
    /// while an ICA review pane is open for this document.
    pub(crate) fn ensure_ica(&mut self, ctx: &egui::Context, n_components: Option<usize>) {
        let Some(src) = self.decode_source() else { return };
        // Base display plan (montage ∘ interp ∘ projection) — the full display channel
        // set; compiled fresh from the specs, WITHOUT ICA cleaning.
        let names = src.channel_names().to_vec();
        let base = self.compile_display_base(&names);
        // Scope the decomposition to electrophysiology (Phase 3): fit only the EEG/EOG/
        // ECG/EMG display channels; SpO2 / respiration / position pass through cleaning.
        // For an all-electrophys document this is every channel (unchanged behaviour).
        let cols = self.ica_fit_cols(&base, &names);
        // Normalize the requested cap against actual fitted channel count so e.g.
        // `Some(20)` on an 8-ch recording maps cleanly to `None` (all 8 channels).
        let cap = n_components.filter(|&c| c < cols.len()).map(|c| c.max(2));
        let key = self.ica_key(cap);
        if self.ica.is_current(&key) { return; }

        let disp_names: Vec<String> = base.iter().map(|c| c.name.clone()).collect();
        let filter_mask = self.filter_mask(&names, Some(base.as_slice()));
        let filters = key.filters.clone();
        let sfreq = src.sfreq();
        let dur   = src.duration_s();
        let mut opts = crate::ica::fastica::IcaOpts::default();
        opts.n_components = cap;
        // High-dimensional fits (> 12 components) use interactive convergence
        // settings so 20–64 component decompositions stay responsive.
        if cap.unwrap_or(cols.len()) > 12 {
            opts.max_iter = 60;
            opts.tol = 1e-3;
        }

        let (tx, rx) = std::sync::mpsc::channel();
        self.ica.begin(key, rx);
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            /// Total seconds of signal fed to the fit (spread across the file).
            const ICA_BUDGET_S: f64 = 60.0;
            /// Length of each spread window.
            const ICA_WINDOW_S: f64 = 20.0;
            /// Contiguous window (from the start) used for the activation preview.
            const PREVIEW_S: f64 = 20.0;
            /// Upper bound on time samples fed to FastICA so high-rate / multi-channel
            /// recordings stay responsive without losing temporal spread.
            const MAX_FIT_SAMPLES: usize = 4_000;

            use rayon::prelude::*;
            let n = base.len();                 // full display width
            let chain   = crate::dsp::FilterChain::design(&filters, sfreq).with_mask(filter_mask);
            let m_slice = Some(base.as_slice());

            let decode_window = |t0: f64, t1: f64| -> Vec<Vec<f64>> {
                let wsamp  = ((t1 - t0) * sfreq as f64).ceil() as usize;
                let target = (wsamp.saturating_mul(8)).max(65_536); // true raw (non-enveloped)
                let cache  = src.decode_view(t0, t1, target, None, m_slice, Some(&chain), None);
                (0..n).map(|ci| cache.trace(ci).map(crate::data::stats::to_f64)
                                .unwrap_or_default()).collect()
            };
            // Subset a full-width decode to the fitted (electrophys) channels.
            let pick = |full: &[Vec<f64>]| -> Vec<Vec<f64>> {
                cols.iter().map(|&c| full.get(c).cloned().unwrap_or_default()).collect()
            };
            let k = cols.len();                 // fitted (electrophys) channels
            let fit_names: Vec<String> = cols.iter().map(|&c| disp_names[c].clone()).collect();

            // Fit matrix X (k × T): concatenate evenly-spread windows along time, keeping
            // only the electrophys rows, then uniformly subsample if over the fit budget.
            let windows = crate::dsp::spread_windows(dur, ICA_BUDGET_S, ICA_WINDOW_S);
            let mut x: Vec<Vec<f64>> = vec![Vec::new(); k];
            for (t0, t1) in windows {
                let w = pick(&decode_window(t0, t1));
                for (ci, col) in w.into_iter().enumerate() {
                    if let Some(row) = x.get_mut(ci) { row.extend(col); }
                }
            }
            let raw_t = x.first().map_or(0, Vec::len);
            if raw_t > MAX_FIT_SAMPLES {
                let idx: Vec<usize> = (0..MAX_FIT_SAMPLES)
                    .map(|i| i * raw_t / MAX_FIT_SAMPLES)
                    .collect();
                for row in &mut x {
                    *row = idx.iter().map(|&j| row[j]).collect();
                }
            }

            // Fit; on failure (too few channels / rank-deficient) send an empty
            // model so the pane can report it instead of spinning.
            let empty = super::IcaData {
                model: std::sync::Arc::new(crate::ica::IcaModel {
                    unmixing: Vec::new(), mixing: Vec::new(), mean: Vec::new(),
                    names: Vec::new(), display: Vec::new(), cols: Vec::new(),
                }),
                times: Vec::new(), activations: Vec::new(), spectra: Vec::new(), var_explained: Vec::new(),
            };
            let Some(f) = crate::ica::fastica::fit(&x, opts) else {
                let _ = tx.send(empty);
                ctx.request_repaint();
                return;
            };
            let m = f.unmixing.len();

            // Order components descending by scalp variance explained (‖A[:,i]‖²),
            // matching EEGLAB / MNE so dominant artifact & brain components appear first.
            let raw_energy: Vec<f64> = (0..m).map(|i| {
                (0..k).map(|ch| f.mixing[ch][i].powi(2)).sum()
            }).collect();
            let mut order: Vec<usize> = (0..m).collect();
            order.sort_by(|&a, &b| raw_energy[b].total_cmp(&raw_energy[a]));

            let unmixing: Vec<Vec<f64>> = order.iter().map(|&i| f.unmixing[i].clone()).collect();
            let mixing: Vec<Vec<f64>> = (0..k).map(|ch| {
                order.iter().map(|&i| f.mixing[ch][i]).collect()
            }).collect();
            let total: f64 = raw_energy.iter().sum::<f64>().max(1e-12);
            let var_explained: Vec<f64> = order.iter().map(|&i| raw_energy[i] / total).collect();

            let model = std::sync::Arc::new(crate::ica::IcaModel {
                unmixing, mixing, mean: f.mean,
                names: fit_names, display: disp_names, cols: cols.clone(),
            });

            // Contiguous preview window → per-component activation (U·preview) and
            // its Welch PSD (computed in parallel across components).
            let preview = pick(&decode_window(0.0, PREVIEW_S.min(dur)));
            let tp = preview.first().map_or(0, |r| r.len());
            let times: Vec<f64> = (0..tp).map(|s| s as f64 / sfreq as f64).collect();
            let nperseg = crate::dsp::default_nperseg(tp);
            let activations: Vec<Vec<f64>> = (0..m).into_par_iter().map(|i| {
                let u = &model.unmixing[i];
                (0..tp).map(|t| (0..k).map(|j| u[j] * preview[j][t]).sum()).collect()
            }).collect();
            let spectra: Vec<crate::dsp::Psd> = activations.par_iter().map(|a| {
                if nperseg > 0 { crate::dsp::welch(a, sfreq as f64, nperseg, nperseg / 2) }
                else { crate::dsp::Psd { freqs: Vec::new(), psd: Vec::new() } }
            }).collect();

            let _ = tx.send(super::IcaData { model, times, activations, spectra, var_explained });
            ctx.request_repaint();
        });
    }

    /// Receive a finished ICA decomposition.
    pub(crate) fn poll_ica(&mut self, ctx: &egui::Context) {
        if self.ica.poll() { ctx.request_repaint(); }
    }

    /// Ensure the materialized cleaned signal (ASR and/or ZapLine-plus) is built
    /// (or building) whenever either is enabled.  Both sit below montage/interp/filter
    /// and clean the original source's scalp-EEG channels, materializing a cleaned
    /// buffer served as `asr_source` so every view/analysis/export sees cleaned data.
    /// Returns `true` when the active source changed so the caller refreshes plot views.
    pub(crate) fn ensure_asr(&mut self) -> bool {
        // A live stream is unbounded, so it can't be materialized whole — it runs the
        // online ASR finalizer instead (ZapLine-plus applies to finite recordings).
        if self.is_live() { return self.ensure_live_asr(); }
        let Some(src) = self.source.clone() else { return false };
        let want_asr = self.edits.asr.filter(|s| !s.is_empty());
        let want_zap = self.edits.zapline.filter(|s| !s.is_empty());
        let want_any = want_asr.is_some() || want_zap.is_some();
        let kinds_sig = self.edits.ch_kinds_sig();
        let building = self.asr_rx.is_some();
        // Nothing to do: the current buffer/job already matches, or both are off.
        if self.asr_for == want_asr
            && self.zapline_for == want_zap
            && (!want_any || self.clean_kinds_for == kinds_sig)
            && (self.asr_clean.is_some() || building || !want_any)
        {
            return false;
        }

        // Spec changed: revert to the original source and, if enabled, (re)build.
        // Dropping `asr_rx` supersedes any in-flight job (result-discard, like ICA).
        self.asr_for         = want_asr;
        self.zapline_for     = want_zap;
        self.clean_kinds_for = kinds_sig;
        self.asr_clean       = None;
        self.asr_source      = None;
        self.zapline_report  = None;
        self.asr_rx          = None;
        self.invalidate_asr_dependents();

        if want_any {
            let sfreq = src.sfreq();
            let dur   = src.duration_s();
            // Scope both ASR and ZapLine-plus to scalp EEG: a mixed PSG file's
            // ECG/SpO2/resp channels must not enter the spatial covariance nor be altered.
            let eeg = self.eeg_channel_indices(src.channel_names());
            self.asr_progress.store(0, std::sync::atomic::Ordering::Relaxed);
            let progress = self.asr_progress.clone();
            let (tx, rx) = std::sync::mpsc::channel();
            self.asr_rx = Some(rx);
            std::thread::spawn(move || {
                let fs = sfreq as f64;
                let names = src.channel_names().to_vec();
                let total = src.n_samples();
                let mut channels = if let Some(spec) = want_asr {
                    let (cal_start, cal_end) = spec.calib_range(dur);
                    let a = ((cal_start * fs) as usize).min(total);
                    let b = ((cal_end   * fs) as usize).clamp(a, total);
                    crate::app::batch::asr_clean_scoped(
                        &src, &eeg, (a, b), fs, spec.cutoff, spec.metric,
                        crate::asr::AsrParams::default(), Some(&progress),
                    )
                } else {
                    progress.store(20, std::sync::atomic::Ordering::Relaxed);
                    src.read_raw(0, total)
                };
                let report = if let Some(z) = want_zap {
                    // When ASR ran first, keep progress monotonic at 90..=100%; when ZapLine
                    // runs standalone, stream live per-chunk progress (10..=98% → 100%).
                    let zap_prog = if want_asr.is_some() {
                        progress.store(90, std::sync::atomic::Ordering::Relaxed);
                        None
                    } else {
                        Some(&*progress)
                    };
                    let rep = crate::app::batch::zapline_clean_scoped(&mut channels, &eeg, fs, z, zap_prog);
                    progress.store(100, std::sync::atomic::Ordering::Relaxed);
                    rep
                } else {
                    None
                };
                let _ = tx.send((
                    std::sync::Arc::new(crate::asr::AsrClean {
                        channels, names, sfreq, duration_s: dur,
                    }),
                    report,
                ));
            });
        }
        true
    }

    /// Begin bracketing a live-ASR calibration window: the user clicked "Calibrate", and
    /// from now until "Stop calibration" the raw stream is marked (shaded) as the clean
    /// reference the model will be learned from.  Any current cleaning is paused (the trace
    /// returns to raw) so the reference is genuine raw signal.  Returns an error for the
    /// notice if ASR isn't enabled on a live pane.
    pub(crate) fn start_live_calibration(&mut self) -> Result<(), String> {
        if self.edits.asr.filter(|s| !s.is_empty()).is_none() {
            return Err("enable ASR first".into());
        }
        let Some(src) = self.source.as_ref() else { return Err("no live source".into()) };
        if src.sfreq() <= 0.0 { return Err("live source has no sample rate".into()); }
        self.asr_calib_start = Some(src.n_samples());   // bracket starts at the current head
        self.asr_live        = None;                    // pause any prior cleaning → raw
        self.asr_source      = None;
        self.invalidate_asr_dependents();
        Ok(())
    }

    /// End the calibration bracket: fit the ASR model on the recorded `[start, head]` window
    /// and start cleaning forward from the live edge — both on a background worker.  Driven by
    /// "Stop calibration".  Returns the *synchronous* errors only (not calibrating / disabled
    /// / too short); a degenerate reference is caught by the off-thread fit and surfaced later
    /// through [`poll_live_asr`](Self::poll_live_asr).
    ///
    /// The fit is deliberately **not** run here: a 256-channel `calibrate` is O(n³)+ and doing
    /// it on the render thread is what froze the UI the instant the button was clicked.  We
    /// install the cleaned source optimistically (its un-written slots read invalid, so the
    /// cleaned trace is simply absent until the fit lands) and let the worker take over.  `ctx`
    /// lets the worker wake the UI when the fit lands and as cleaned samples arrive.
    pub(crate) fn stop_live_calibration(&mut self, ctx: &egui::Context) -> Result<(), String> {
        let Some(start) = self.asr_calib_start else { return Ok(()) };  // not calibrating
        let Some(spec)  = self.edits.asr.filter(|s| !s.is_empty()) else {
            self.asr_calib_start = None;
            return Err("ASR was disabled".into());
        };
        let Some(src) = self.source.clone() else { return Err("no live source".into()) };
        let fs    = src.sfreq() as f64;
        let total = src.n_samples();
        if total.saturating_sub(start) < fs as usize {   // need ≳ 1 s of reference
            return Err("calibration too short — hold it for at least a second".into());
        }
        // Scope the cleaning to scalp EEG, exactly as the file path has since
        // preprocessing-plan Phase 3.  A burst covariance fitted over an ECG's QRS spikes or a
        // bounded SpO2 trace is not a model of *brain* artifact: the non-EEG rows dominate the
        // variance and ASR then rejects on them.  The worker cleans these rows only and
        // scatters them back over an untouched raw read, so a mixed LSL session behaves like
        // the mixed-file path (`batch::asr_clean_scoped`) rather than folding everything in.
        let eeg = self.eeg_channel_indices(src.channel_names());
        if eeg.is_empty() {
            return Err("no scalp-EEG channels to clean — set channel types first".into());
        }

        // Cleaned samples grow into their own ring, index-aligned with the raw ring (skip
        // the un-cleaned prefix) so the raw ghost overlay lines up; wrapped as a normal
        // LiveSource so the whole live decode/sweep path serves cleaned data unchanged.
        let names = src.channel_names().to_vec();
        let meta  = src.channel_meta().map(<[_]>::to_vec).unwrap_or_default();
        let mut ring = crate::data::live::LiveRing::new(names, src.sfreq(), crate::data::live::RING_SECONDS);
        ring.skip_to(total);
        let clean = Arc::new(std::sync::Mutex::new(ring));

        // Fit + clean on the worker: it reads the reference window `[start, total]` itself,
        // calibrates off-thread, reports the outcome on `out_tx`, then finalizes forward.
        let (cmd_tx, cmd_rx) = std::sync::mpsc::channel();
        let (out_tx, out_rx) = std::sync::mpsc::channel();
        spawn_live_asr(src, clean.clone(), (start, total), fs, spec.cutoff, spec.metric, eeg, cmd_rx, out_tx, ctx.clone());

        // Held pending (not installed as `asr_source`) until the worker's first cleaned push,
        // so the live view keeps decoding raw — and moving — through the off-thread fit
        // instead of freezing on the not-yet-growing cleaned length.  `install_live_asr_when_
        // ready` swaps it in once samples exist.
        let pending: Arc<dyn crate::io::FiniteSource> =
            Arc::new(crate::data::live::LiveSource::with_meta(clean, meta));
        self.asr_source      = None;
        self.asr_live        = Some(super::document::LiveAsr {
            for_spec: spec, calib: (start, total),
            delay:   crate::asr::live_delay(fs, crate::asr::AsrParams::default()),
            for_kinds: self.edits.ch_kinds_sig(),
            fitting: true, cmd: cmd_tx, outcome: out_rx, pending_source: Some(pending) });
        self.asr_calib_start = None;
        self.invalidate_asr_dependents();
        Ok(())
    }

    /// Per-frame live-ASR step (the `is_live` branch of `ensure_asr`): steer the background
    /// worker.  Tear it down when ASR is switched off or re-fit it when a model-affecting
    /// param (`cutoff`) changes — recalibration is otherwise manual.  Steady-state cleaning
    /// is entirely the worker's job (it fills the cleaned ring off-thread), so this does *no*
    /// per-frame signal work.  Returns `true` only when the active decode source changed.
    fn ensure_live_asr(&mut self) -> bool {
        let want = self.edits.asr.filter(|s| !s.is_empty());
        // ASR switched off: drop the handle (its `cmd` sender falls with it → the worker
        // sees a disconnect and exits) plus any in-progress calibration bracket.
        if want.is_none() {
            if self.asr_live.is_some() || self.asr_calib_start.is_some() {
                self.asr_live        = None;
                self.asr_source      = None;
                self.asr_calib_start = None;
                self.invalidate_asr_dependents();
                return true;
            }
            return false;
        }
        let spec = want.unwrap();   // enabled
        // Channel kinds changed while cleaning → the scalp-EEG subset the model was fitted over
        // may no longer be the same set, and its dimension is baked into the fit, so unlike a
        // cutoff tweak this cannot be hot-swapped.  Drop to raw and let the user re-bracket.
        if self.asr_live.as_ref().is_some_and(|la| la.for_kinds != self.edits.ch_kinds_sig()) {
            self.asr_live   = None;
            self.asr_source = None;
            self.invalidate_asr_dependents();
            return true;
        }
        // Cutoff or covariance metric changed while cleaning → re-fit on the *same*
        // reference window (cheap) so the cleaning updates without re-bracketing.
        if self.asr_live.as_ref().is_some_and(|la| la.for_spec.cutoff != spec.cutoff || la.for_spec.metric != spec.metric) {
            if !self.refit_live_asr(spec) {
                self.asr_live   = None;
                self.asr_source = None;
                self.invalidate_asr_dependents();
            }
            return true;
        }
        // Steady state: nothing to do here — the worker is already cleaning off-thread and
        // waking the UI (via its `ctx`) as samples land.  The decode source is unchanged.
        false
    }

    /// Re-fit the live ASR model on its existing reference window with the current spec's
    /// cutoff — a cleaning-strength tweak shouldn't force re-bracketing a clean window.  Just
    /// hands the new cutoff to the worker (via [`AsrCmd::Refit`]); the worker re-reads its own
    /// reference window and recalibrates **off-thread**, then swaps the model in at its exact
    /// cursor, so cleaning continues seamlessly (already-emitted samples keep the prior cutoff,
    /// new ones use the new model).  The refit's own success/failure lands on `outcome`.
    /// Returns `false` only if the worker is already gone (→ the caller falls back to raw).
    fn refit_live_asr(&mut self, spec: super::edits::AsrSpec) -> bool {
        let Some(la) = self.asr_live.as_mut() else { return false };
        if la.cmd.send(super::document::AsrCmd::Refit(spec.cutoff, spec.metric)).is_err() {
            return false;   // worker gone
        }
        la.for_spec = spec;
        la.fitting  = true;
        self.invalidate_asr_dependents();
        true
    }

    /// Install the pending cleaned source once the live-ASR worker has actually produced its
    /// first cleaned samples (see [`LiveAsr::pending_source`]).  Until then the live view keeps
    /// decoding raw and moving, so finishing calibration no longer freezes the plot for the
    /// off-thread fit's duration.  Returns `true` on the frame it installs, so the caller
    /// invalidates the decoded views (the raw→cleaned swap, handled like any source change).
    pub(crate) fn install_live_asr_when_ready(&mut self, ctx: &egui::Context) -> bool {
        // Ready ⇔ a pending source exists and has grown past its skip-to seed (`calib.1`), i.e.
        // the worker pushed at least one cleaned sample.
        let ready = self.asr_live.as_ref().is_some_and(|la| {
            la.pending_source.as_ref().is_some_and(|p| p.n_samples() > la.calib.1)
        });
        if !ready {
            // Keep the frame loop alive while a fit is pending so we notice the first push.
            if self.asr_live.as_ref().is_some_and(|la| la.pending_source.is_some()) {
                ctx.request_repaint();
            }
            return false;
        }
        self.asr_source = self.asr_live.as_mut().and_then(|la| la.pending_source.take());
        self.invalidate_asr_dependents();
        ctx.request_repaint();
        true
    }

    /// Drain the live-ASR worker's fit outcome (initial calibration or a re-fit).  On success
    /// it just clears the "fitting" state; on a degenerate reference it tears the handle down
    /// (dropping `cmd` stops the worker) and reverts to the raw source, returning the message
    /// for the caller to surface as a notice.  Returns `None` when there's nothing to report.
    pub(crate) fn poll_live_asr(&mut self, ctx: &egui::Context) -> Option<String> {
        let outcome = self.asr_live.as_ref()?.outcome.try_recv();
        match outcome {
            Ok(Ok(())) => {
                if let Some(la) = self.asr_live.as_mut() { la.fitting = false; }
                ctx.request_repaint();
                None
            }
            Ok(Err(e)) => {
                self.asr_live   = None;   // drops `cmd` → the worker exits
                self.asr_source = None;
                self.invalidate_asr_dependents();
                ctx.request_repaint();
                Some(e)
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => None,
            // Worker vanished without a word (it only drops `out_tx` after sending) — should
            // not happen, but fall back to raw quietly rather than wedge on a dead handle.
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                self.asr_live   = None;
                self.asr_source = None;
                self.invalidate_asr_dependents();
                None
            }
        }
    }

    /// Receive a finished ASR / ZapLine pass: wrap it as the in-memory decode source
    /// and drop every cache decoded through `decode_source` so they rebuild on cleaned
    /// data.  Returns `true` on a landed buffer so the caller can refresh plot views.
    pub(crate) fn poll_asr(&mut self, ctx: &egui::Context) -> bool {
        let Some(rx) = self.asr_rx.as_ref() else { return false };
        match rx.try_recv() {
            Ok((clean, report)) => {
                self.asr_source     = Some(Arc::new(crate::io::mem::MemSource::new(clean.clone())));
                self.asr_clean      = Some(clean);
                self.zapline_report = report;
                self.asr_rx         = None;
                self.invalidate_asr_dependents();
                ctx.request_repaint();
                true
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => { ctx.request_repaint(); false }
            Err(std::sync::mpsc::TryRecvError::Disconnected) => { self.asr_rx = None; false }
        }
    }

    /// Drop every derived cache decoded through `decode_source` so it rebuilds
    /// against the current (ASR or original) source.  Bad-channel detection is
    /// intentionally excluded — it always runs on the original electrodes.
    fn invalidate_asr_dependents(&mut self) {
        self.overview      = None;
        self.overview_orig = None;
        self.overview_rx   = None;
        self.row_height    = None;
        // An ASR source swap (raw→cleaned, teardown, or a cutoff re-fit) is a *step* change in
        // amplitude — ASR removes bursts, so the cleaned trace is much smaller.  The live
        // auto-range EMA (`SCALE_TAU` ≈ 4 s) is built to smooth continuous drift, not a discrete
        // source change, so leaving it would drag the old (raw-artifact-sized) scale for many
        // seconds — and with `row_height` cleared to `None`, `step_auto_scale` would even
        // re-commit a round level from that stale EMA first.  Reset it so the first frame on the
        // new source snaps straight to its own amplitude (fresh EMA ⇒ correct round scale).
        self.live_scale_ema = None;
        self.spectrum.invalidate();
        self.spectrogram.invalidate();
        self.erp.invalidate();
        self.ica.invalidate();
        self.bci.invalidate();
    }

    /// Parse the file's annotations once, off-thread (BDF scans the whole
    /// annotation channel; XDF has none of its own).
    pub(crate) fn ensure_annotations(&mut self) {
        if self.annotations_done || self.annotations_rx.is_some() { return; }
        let Some(src) = self.source.clone() else { return };
        let (tx, rx) = std::sync::mpsc::channel();
        self.annotations_rx = Some(rx);
        std::thread::spawn(move || {
            let _ = tx.send(src.annotations());
        });
    }

    /// Receive the finished annotation parse.
    pub(crate) fn poll_annotations(&mut self, ctx: &egui::Context) {
        let Some(rx) = self.annotations_rx.as_ref() else { return };
        match rx.try_recv() {
            Ok(anns) => {
                // Seed the editable overlay from the parsed source set (once).
                self.edits.seed_annotations(&anns);
                self.annotations_rx   = None;
                self.annotations_done = true;
                ctx.request_repaint();
            }
            // Keep the frame loop alive so we poll again once the parse lands.
            Err(std::sync::mpsc::TryRecvError::Empty) => ctx.request_repaint(),
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                self.annotations_rx   = None;
                self.annotations_done = true;
            }
        }
    }

    /// Receive the finished background overview.
    pub(crate) fn poll_overview(&mut self, ctx: &egui::Context) {
        let Some(rx) = self.overview_rx.as_ref() else { return };
        match rx.try_recv() {
            Ok((cache, ghost)) => {
                // Adopt the overview's scale as canonical if no window has set
                // one yet (e.g. right after a filter change at full zoom-out).
                self.row_height.get_or_insert(cache.row_height_uv);
                self.overview      = Some(Arc::new(cache));
                self.overview_orig = ghost.map(Arc::new);
                self.overview_rx   = None;
                ctx.request_repaint();
            }
            // Keep polling until the background overview build lands.
            Err(std::sync::mpsc::TryRecvError::Empty) => ctx.request_repaint(),
            Err(std::sync::mpsc::TryRecvError::Disconnected) => self.overview_rx = None,
        }
    }

    /// Receive the finished source load and prime the decode pipeline.
    pub(crate) fn poll_loader(&mut self, ctx: &egui::Context) {
        let load_result = self.loading.as_ref().map(|rx| rx.try_recv());
        match load_result {
            Some(Ok(Ok(LoadMsg::Loaded(source)))) => self.finish_load(source, None, ctx),
            // XDF resolves its markers with the file, so they arrive here rather than
            // through the background `annotations()` pass every other format needs.
            Some(Ok(Ok(LoadMsg::LoadedWithMarkers(source, markers)))) =>
                self.finish_load(source, Some(markers), ctx),
            Some(Ok(Err(e))) => {
                self.error   = Some(e);
                self.loading = None;
            }
            Some(Err(std::sync::mpsc::TryRecvError::Disconnected)) => {
                self.loading = None;
            }
            Some(Err(std::sync::mpsc::TryRecvError::Empty)) => {
                ctx.request_repaint();
            }
            None => {}
        }
    }

    /// Adopt a freshly-opened source: build the info panel's metadata, install it, and
    /// prime the decode pipeline.
    ///
    /// `markers`, when given, are the source's annotations already resolved in *this
    /// document's* local frame — the XDF path, where markers come from a sibling stream of
    /// the same file rather than from this source.  Seeding them here also marks the
    /// annotation pass done, so `ensure_annotations` won't later run a redundant (and, for
    /// XDF, empty) background scan over the source.
    fn finish_load(&mut self, source: Box<dyn crate::io::FiniteSource>,
                   markers: Option<Vec<Annotation>>, ctx: &egui::Context) {
        // The view's first `update_window` decodes the first window this same frame and
        // fits its width; `ensure_overview` then kicks off the background overview build.
        self.info = Some(crate::ui::FileInfo {
            name:       self.file_name.clone().unwrap_or_default(),
            format:     source.format(),
            start_time: source.start_time(),
            size_bytes: source.file_size(),
            power_line_hz: None,
            reference:     None,
            task_name:     None,
            manufacturer:  None,
            bids_sidecars: Vec::new(),
            warnings:      source.warnings().to_vec(),
        });
        self.source = Some(Arc::from(source));
        if let Some(anns) = markers {
            self.edits.seed_annotations(&anns);
            self.annotations_done = true;
        }
        // Layer on any BIDS sidecars now that channel names are available.
        if let Some(sc) = self.pending_sidecars.take() {
            self.apply_sidecars(sc);
        }
        self.loading = None;
        ctx.request_repaint();
    }
}

/// Background live-ASR worker: owns the online finalizer and runs it off the render thread.
///
/// Reads the raw `src` and pushes cleaned samples into `clean` — both shared with the UI,
/// which only ever *displays* the ring, so a 256-channel O(n³) window reconstruction can no
/// longer stall a frame (the freeze this whole change fixes).  Gated on
/// `head − finalized ≥ delay + hop` so each `advance` finalises ≈ a hop of output instead of
/// a frame's handful: the fixed look-back reprocessing is then amortised over a hop —
/// roughly an order of magnitude fewer eigendecompositions per second — which is what lets
/// the worker keep pace in real time.  The cadence is coarser (the cleaned edge steps ~hop
/// at a time; the raw ghost still flows smoothly beneath it) but stays bit-identical to the
/// offline kernel: `advance` is untouched, and `asr::live_finalizer_hop_batched_matches_batch`
/// pins exactly this gating cadence to `process`.
///
/// The **fit** runs here too: a 256-channel `calibrate` is O(n³)+, so doing it on the render
/// thread (as "Stop calibration" used to) is what froze the UI.  The worker reads its own
/// reference window `calib = [a, b)`, calibrates, and reports the result on `outcome`
/// (`Ok(())` once cleaning can begin, `Err` for a degenerate reference — the caller then
/// tears the handle down).  A [`AsrCmd::Refit`] recalibrates the same window at a new cutoff,
/// again off-thread, and swaps the model in at the thread's exact cursor.
///
/// Lifetime: loops until `cmd` disconnects — i.e. the [`super::document::LiveAsr`] handle
/// (and with it the `cmd` sender) was dropped on disable / stop / fit-failure — then exits.
/// Detached: a stray final `advance` at teardown only touches Arc-kept buffers, so there is
/// nothing to join.
///
/// Cleaning is **scoped to the scalp-EEG source rows** `eeg` (chosen by the caller), mirroring
/// the file path's `batch::asr_clean_scoped`: the fit and every `advance` read see those rows
/// only, and the cleaned result is scattered back over an untouched raw read of the same span
/// so the ring keeps every channel in source order. A pure-EEG stream (`eeg == all`) skips both
/// the gather and the scatter and is byte-for-byte the path this had before.
#[allow(clippy::too_many_arguments)]
fn spawn_live_asr(
    src:     Arc<dyn crate::io::FiniteSource>,
    clean:   Arc<std::sync::Mutex<crate::data::live::LiveRing>>,
    calib:   (usize, usize),
    fs:      f64,
    cutoff:  f64,
    metric:  crate::asr::AsrMetric,
    eeg:     Vec<usize>,
    cmd:     std::sync::mpsc::Receiver<super::document::AsrCmd>,
    outcome: std::sync::mpsc::Sender<Result<(), String>>,
    ctx:     egui::Context,
) {
    use std::sync::mpsc::TryRecvError;
    // Poll granularity while the gate is closed; also the smallest interval between cleaned-edge
    // updates.  Small so the write-head glides rather than stepping (see the gate below).
    const IDLE: std::time::Duration = std::time::Duration::from_millis(8);
    let params = crate::asr::AsrParams::default();
    // Finalize once ~15 ms of new output has settled, not a whole hop (~0.25 s).  The
    // reconstruction is grid-aligned and deterministic, so the *output* is bit-identical to any
    // chunking (proved by `asr::tests::live_finalizer_matches_batch`); the hop-sized gate only
    // controlled how far the cleaned write-head jumped each update — a hop made the sweep leap
    // ~0.25 s at a time.  A small step keeps it smooth; each call still reprocesses the fixed
    // look-back (~delay/hop window recons), so this trades a little worker CPU — off the render
    // thread, and the profile shows ample headroom — for a gliding edge.
    let step = ((fs * 0.015) as usize).max(1);
    // A pure-EEG stream needs neither the gather nor the scatter, so the common case keeps the
    // exact allocations it had before this scoping existed.
    let all_eeg = eeg.len() == src.channel_names().len();
    std::thread::spawn(move || {
        // Fit on the reference window `[a, b)` — the O(n³)+ work, off the render thread.
        // Only the `eeg` rows reach `calibrate`, so the burst covariance is a model of brain
        // artifact rather than of whichever channel happens to have the largest swing.
        let fit = |cutoff: f64, metric: crate::asr::AsrMetric| -> Option<crate::asr::AsrState> {
            let (a, b) = calib;
            let all = src.read_raw(a, b);
            let cal: Vec<Vec<f64>> = eeg.iter()
                .map(|&c| all[c].iter().map(|&v| v as f64).collect())
                .collect();
            crate::asr::calibrate_with_metric(&cal, fs, cutoff, metric)
        };
        let mut proc = match fit(cutoff, metric) {
            Some(state) => {
                let _ = outcome.send(Ok(()));
                ctx.request_repaint();
                crate::asr::AsrLive::new(state, fs, params, calib.1)
            }
            None => {
                let _ = outcome.send(Err(
                    "calibration failed — the reference window is too flat".into()));
                ctx.request_repaint();
                return;
            }
        };
        loop {
            // Steering first: a re-fit recalibrates (off-thread) and swaps the model in at
            // this thread's exact cursor; a disconnect means the handle is gone → exit.
            match cmd.try_recv() {
                Ok(super::document::AsrCmd::Refit(c, m)) => match fit(c, m) {
                    Some(state) => { proc.refit(state); let _ = outcome.send(Ok(())); ctx.request_repaint(); }
                    None => {
                        let _ = outcome.send(Err(
                            "re-fit failed — the reference window aged out".into()));
                        ctx.request_repaint();
                        return;
                    }
                },
                Err(TryRecvError::Disconnected) => return,
                Err(TryRecvError::Empty)        => {}
            }
            // Wait until a small step of new output can be finalised (see `step` above); this
            // paces the cleaned write-head to glide instead of leaping a hop at a time.
            let head = src.n_samples();
            if head.saturating_sub(proc.finalized()) < proc.delay() + step {
                std::thread::sleep(IDLE);
                continue;
            }
            #[cfg(feature = "dev-profiler")]
            let adv_t0 = std::time::Instant::now();
            let prev    = proc.finalized();
            let cleaned = proc.advance(head, |i0, i1| {
                let all = src.read_raw(i0, i1);
                if all_eeg { all } else { eeg.iter().map(|&c| all[c].clone()).collect() }
            });
            if cleaned.first().is_some_and(|r| !r.is_empty()) {
                #[cfg(feature = "dev-profiler")]
                {
                    use std::sync::atomic::Ordering::Relaxed;
                    crate::profiler::ASR_PUSHES.fetch_add(1, Relaxed);
                    crate::profiler::ASR_PUSH_SAMPLES.fetch_add(cleaned[0].len() as u64, Relaxed);
                    crate::profiler::ASR_ADVANCE_NS.fetch_add(adv_t0.elapsed().as_nanos() as u64, Relaxed);
                }
                // Scatter the cleaned EEG rows back over the raw span they cover, so the ring
                // receives every channel in source order and the non-EEG rows arrive exactly as
                // captured.  `LiveRing::read` always returns the full requested span (zero-filled
                // where it has aged out), so the row lengths line up by construction.
                let chunk = if all_eeg { cleaned } else {
                    let mut full = src.read_raw(prev, prev + cleaned[0].len());
                    crate::asr::scatter_cleaned(&mut full, &eeg, &cleaned);
                    full
                };
                clean.lock().unwrap_or_else(std::sync::PoisonError::into_inner).push(&chunk);
                ctx.request_repaint();      // wake the UI to draw the newly-cleaned edge
            } else {
                // Gate was open but nothing came back — the raw window aged out of the ring
                // (the worker fell behind its retained history).  Back off rather than spin.
                std::thread::sleep(IDLE);
            }
        }
    });
}
