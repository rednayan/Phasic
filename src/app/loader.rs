use std::path::{Path, PathBuf};
use std::sync::Arc;
use eframe::egui;
use crate::io::Annotation;
use super::{Document, LoadMsg};

/// Most-recent-files list cap.
const RECENT_MAX: usize = 10;

/// Remap annotations onto a concatenation of `regions` (each `(start, end)`),
/// snapping region endpoints to integer sample boundaries at `sfreq` (when
/// provided) so remapped timestamps stay aligned with
/// [`crate::io::ExportData::with_regions`].  Spanning duration annotations are
/// clipped to every intersecting region; annotations outside all regions are
/// dropped.  Empty `regions` = unchanged.
pub(crate) fn remap_annotations_at_rate(
    anns:    &[Annotation],
    regions: &[(f64, f64)],
    sfreq:   Option<f64>,
) -> Vec<Annotation> {
    if regions.is_empty() {
        return anns.to_vec();
    }
    let snapped: Vec<(f64, f64)> = regions
        .iter()
        .map(|&(s, e)| {
            if let Some(sf) = sfreq.filter(|&f| f.is_finite() && f > 0.0) {
                let i0 = (s * sf).round();
                let i1 = (e * sf).round().max(i0);
                (i0 / sf, i1 / sf)
            } else {
                (s, e.max(s))
            }
        })
        .collect();

    let mut out = Vec::new();
    for a in anns {
        let mut base = 0.0;
        let mut point_emitted = false;
        for &(rs, re) in &snapped {
            if re <= rs {
                continue;
            }
            if a.duration_s > 0.0 {
                let a_end = a.onset_s + a.duration_s;
                let ov_s = a.onset_s.max(rs);
                let ov_e = a_end.min(re);
                if ov_e > ov_s {
                    out.push(Annotation {
                        onset_s:    base + (ov_s - rs),
                        duration_s: ov_e - ov_s,
                        text:       a.text.clone(),
                    });
                }
            } else if !point_emitted && a.onset_s >= rs && a.onset_s <= re {
                out.push(Annotation {
                    onset_s:    base + (a.onset_s - rs),
                    duration_s: 0.0,
                    text:       a.text.clone(),
                });
                point_emitted = true;
            }
            base += re - rs;
        }
    }
    out.sort_by(|a, b| a.onset_s.total_cmp(&b.onset_s));
    out
}

/// Merge overlapping or touching `(start, end)` ranges into disjoint ones, in
/// time order.  Used for concatenate-export so the stitched file matches the
/// plot (which already merges) and shared samples aren't written twice.
pub(crate) fn merge_ranges(mut r: Vec<(f64, f64)>) -> Vec<(f64, f64)> {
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
            asr_clean, interp, montage, is_csd, proj, filters, filter_scope, preprocess, kind_overrides, ..
        } = plan;

        let mut dialog = rfd::FileDialog::new()
            .set_title("Export to a new file")
            .set_file_name(&default_name)
            .add_filter(fmt_label, &[ext]);
        for (label, e) in &others {
            dialog = dialog.add_filter(*label, &[*e]);
        }
        let Some(mut path) = dialog.save_file() else {
            return;
        };
        if path.extension().is_none() {
            path.set_extension(ext);
        }
        // Guard against `PerRegion` when there are no crop regions (would otherwise
        // loop 0 times and silently write nothing while reporting success).
        let mode = if matches!(mode, super::ExportMode::PerRegion) && !regions.is_empty() {
            super::ExportMode::PerRegion
        } else {
            super::ExportMode::Single
        };

        let ok_msg = match mode {
            super::ExportMode::PerRegion =>
                format!("Exported {} region files", regions.len()),
            super::ExportMode::Single => {
                let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("file");
                format!("Exported {fname}")
            }
        };

        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            // The whole-signal bake (ASR → interp → montage → filter → resample →
            // normalize → projection) is the shared core in `io::bake`, so the batch
            // runner produces byte-identical output.  The crop/mode tail stays here.
            let data = match crate::io::bake::bake_with_options(
                &*source,
                &crate::io::bake::BakeOptions {
                    asr_channels:    asr_clean.as_ref().map(|c| c.channels.as_slice()),
                    interp:          interp.as_deref(),
                    montage:         montage.as_deref(),
                    is_csd,
                    detrend:         preprocess.detrend,
                    detrend_scope:   preprocess.detrend_scope,
                    filters:         &filters,
                    filter_scope,
                    resample_hz:     preprocess.resample_hz,
                    normalize:       preprocess.normalize,
                    normalize_scope: preprocess.normalize_scope,
                    normalize_clamp: preprocess.normalize_clamp,
                    proj:            proj.as_deref(),
                    kind_overrides:  Some(&kind_overrides),
                    ..Default::default()
                },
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
                    let anns = remap_annotations_at_rate(&annotations, &ranges, Some(out.sfreq as f64));
                    crate::io::writer::write(&path, &out, &anns).map_err(|e| e.to_string())
                }
                super::ExportMode::PerRegion => {
                    let mut result = Ok(());
                    for (i, (s, e, name)) in regions.iter().enumerate() {
                        let one = [(*s, *e)];
                        let out = data.with_regions(&one);
                        if out.n_samples == 0 {
                            result = Err(format!("Region '{}' is empty (0 samples)", name));
                            break;
                        }
                        let anns = remap_annotations_at_rate(&annotations, &one, Some(out.sfreq as f64));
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
        self.saving = Some((vec![id], ok_msg, rx));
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
        let mut exported_ids: Vec<super::DocId> = Vec::new();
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
            exported_ids.push(*id);
        }
        let Some(&lead_id) = exported_ids.first() else { return };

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
        let Some(mut path) = rfd::FileDialog::new()
            .set_title("Export session to a new file")
            .set_file_name(&default_name)
            .add_filter("XDF", &["xdf"])
            .save_file()
        else {
            return;
        };
        if path.extension().is_none() {
            path.set_extension("xdf");
        }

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
                    let data = crate::io::bake::bake_with_options(
                        &*plan.source,
                        &crate::io::bake::BakeOptions {
                            asr_channels:    plan.asr_clean.as_ref().map(|c| c.channels.as_slice()),
                            interp:          plan.interp.as_deref(),
                            montage:         plan.montage.as_deref(),
                            is_csd:          plan.is_csd,
                            detrend:         plan.preprocess.detrend,
                            detrend_scope:   plan.preprocess.detrend_scope,
                            filters:         &plan.filters,
                            filter_scope:    plan.filter_scope,
                            resample_hz:     plan.preprocess.resample_hz,
                            normalize:       plan.preprocess.normalize,
                            normalize_scope: plan.preprocess.normalize_scope,
                            normalize_clamp: plan.preprocess.normalize_clamp,
                            proj:            plan.proj.as_deref(),
                            kind_overrides:  Some(&plan.kind_overrides),
                            ..Default::default()
                        },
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
        self.saving = Some((exported_ids, ok_msg, rx));
    }

    /// Poll the in-flight export; on success, clear the dirty flag on every exported
    /// document and surface a confirmation toast.
    pub(crate) fn poll_save(&mut self, ctx: &eframe::egui::Context) {
        let Some((ids, ok_msg, rx)) = self.saving.as_ref() else { return };
        match rx.try_recv() {
            Ok(result) => {
                let ids = ids.clone();
                let ok_msg = ok_msg.clone();
                match result {
                    Ok(()) => {
                        for id in ids {
                            if let Some(d) = self.documents.iter_mut().find(|d| d.id == id) {
                                d.dirty = false;
                            }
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

    /// Close a file: remove the document and every pane showing it (except the
    /// document-independent Recipe Workbench, which retargets to another open file).
    pub(crate) fn close_document(&mut self, id: super::DocId) {
        let panes: Vec<egui_tiles::TileId> = self.tree.tiles.iter()
            .filter_map(|(tid, tile)| match tile {
                egui_tiles::Tile::Pane(super::Pane::Recipe(_)) => None,
                #[cfg(feature = "onnx")]
                egui_tiles::Tile::Pane(super::Pane::Script(_)) => None,
                #[cfg(feature = "onnx")]
                egui_tiles::Tile::Pane(super::Pane::ModelLibrary(_)) => None,
                #[cfg(feature = "onnx")]
                egui_tiles::Tile::Pane(super::Pane::BatchInfer(_)) => None,
                #[cfg(not(feature = "onnx"))]
                egui_tiles::Tile::Pane(super::Pane::ModelsPreview(_) | super::Pane::ScriptPreview(_)) => None,
                egui_tiles::Tile::Pane(v) if v.doc() == Some(id) => Some(*tid),
                _ => None,
            })
            .collect();
        for tid in panes {
            self.remove_pane(tid);
        }
        self.documents.retain(|d| d.id != id);
        let fallback_doc = self.documents.first().map(|d| d.id);
        for (_, tile) in self.tree.tiles.iter_mut() {
            match tile {
                egui_tiles::Tile::Pane(super::Pane::Recipe(v)) => {
                    if v.doc == Some(id) {
                        v.doc = fallback_doc;
                    }
                }
                #[cfg(feature = "onnx")]
                egui_tiles::Tile::Pane(super::Pane::Script(v)) => {
                    if v.doc == Some(id) {
                        v.doc = fallback_doc;
                    }
                }
                #[cfg(feature = "onnx")]
                egui_tiles::Tile::Pane(super::Pane::ModelLibrary(v)) => {
                    if v.doc == Some(id) {
                        v.doc = fallback_doc;
                    }
                }
                #[cfg(not(feature = "onnx"))]
                egui_tiles::Tile::Pane(super::Pane::ModelsPreview(v)) => {
                    if v.doc == Some(id) {
                        v.doc = fallback_doc;
                    }
                }
                #[cfg(not(feature = "onnx"))]
                egui_tiles::Tile::Pane(super::Pane::ScriptPreview(v)) => {
                    if v.doc == Some(id) {
                        v.doc = fallback_doc;
                    }
                }
                _ => {}
            }
        }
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
    pub(crate) fn spectrum_key(&self, method: crate::dsp::SpectrumMethod) -> super::SpectrumKey {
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
            montage, interp, ica, proj,
            ch_kinds_sig: self.edits.ch_kinds_sig(),
            method,
        }
    }

    /// Spawn a background whole-recording PSD worker (shared by `ensure_spectrum`
    /// and `ensure_topo_psd`).
    fn spawn_psd_worker(
        &self,
        ctx:    &egui::Context,
        src:    Arc<dyn crate::io::FiniteSource>,
        key:    &super::SpectrumKey,
        cancel: Arc<std::sync::atomic::AtomicBool>,
    ) -> std::sync::mpsc::Receiver<super::SpectrumData> {
        let names = src.channel_names().to_vec();
        let (montage, fast) = self.compile_channel_plan(&names);
        let filter_mask = self.filter_mask(&names, montage.as_deref());
        let super::SpectrumKey { filters, proj, method, .. } = key.clone();
        let sfreq = src.sfreq();
        let dur   = src.duration_s();
        let ctx   = ctx.clone();

        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            use std::sync::atomic::Ordering;
            use rayon::prelude::*;

            /// Guaranteed raw (non-enveloped) decode target (`bins = 2^27`, never overflows).
            const RAW_DECODE_TARGET: usize = 1 << 28;
            /// Total seconds of signal analyzed (spread across the file).
            const SPEC_BUDGET_S: f64 = 200.0;
            /// Length of each spread window when the file exceeds the budget.
            const SPEC_WINDOW_S: f64 = 25.0;
            /// Length of the single raw-FFT window.
            const RAW_WINDOW_S: f64 = 30.0;

            let fs = sfreq as f64;
            let raw = method == crate::dsp::SpectrumMethod::Raw;
            let (windows, nperseg) = if raw {
                let wlen = dur.min(RAW_WINDOW_S);
                let t0   = ((dur - wlen) / 2.0).max(0.0);
                (vec![(t0, t0 + wlen)], 0)
            } else {
                let windows   = crate::dsp::spread_windows(dur, SPEC_BUDGET_S, SPEC_WINDOW_S);
                let nominal_s = if dur <= SPEC_BUDGET_S { dur } else { SPEC_WINDOW_S };
                (windows, crate::dsp::default_nperseg_for_fs((nominal_s * fs) as usize, fs, 4.0))
            };
            let mt_tapers = (method == crate::dsp::SpectrumMethod::Multitaper && nperseg >= 8)
                .then(|| crate::dsp::DpssTapers::new(
                    nperseg,
                    crate::dsp::DEFAULT_NW.min(nperseg as f64 * 0.45),
                    None,
                ))
                .flatten();
            let chain   = crate::dsp::FilterChain::design(&filters, sfreq).with_mask(filter_mask);
            let m_slice = montage.as_deref();

            let mut names_out: Vec<String> = Vec::new();
            let mut sums:  Vec<Vec<f64>>   = Vec::new();
            let mut freqs: Vec<f64>        = Vec::new();
            let mut n_win = 0usize;

            if raw || nperseg > 0 {
                for (t0, t1) in windows {
                    if cancel.load(Ordering::Relaxed) { return; }
                    let wsamp = ((t1 - t0) * fs).ceil() as usize;
                    if wsamp < if raw { 2 } else { nperseg } { continue; }
                    let cache = src.decode_view(
                        t0, t1, RAW_DECODE_TARGET, None, m_slice, Some(&chain), fast.as_ref());
                    if cancel.load(Ordering::Relaxed) { return; }

                    let display: Vec<(usize, String)> = match &proj {
                        Some(p) => p.clone(),
                        None => cache.channel_names.iter().enumerate()
                            .map(|(i, n)| (i, n.clone())).collect(),
                    };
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
            if cancel.load(Ordering::Relaxed) { return; }

            let inv = 1.0 / n_win.max(1) as f64;
            let channels: Vec<(String, crate::dsp::Psd)> = names_out.into_iter().zip(sums)
                .map(|(name, sum)| {
                    let psd = sum.into_iter().map(|v| v * inv).collect();
                    (name, crate::dsp::Psd { freqs: freqs.clone(), psd })
                })
                .collect();
            let _ = tx.send(super::SpectrumData { method, channels });
            ctx.request_repaint();
        });
        rx
    }

    /// Ensure a fresh whole-recording PSD is built (or building) for the current
    /// processing.  Cheap no-op when the cached spectrum already matches; otherwise
    /// cancels any in-flight build and spawns a background worker.
    pub(crate) fn ensure_spectrum(&mut self, ctx: &egui::Context, method: crate::dsp::SpectrumMethod) {
        let Some(src) = self.decode_source() else { return };
        let key = self.spectrum_key(method);
        if self.spectrum.is_current(&key) { return; }
        if let Some(prev) = self.spectrum_cancel.take() {
            prev.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
        self.spectrum_cancel = Some(cancel.clone());
        let rx = self.spawn_psd_worker(ctx, src, &key, cancel);
        self.spectrum.begin(key, rx);
    }

    /// Receive a finished whole-recording PSD build.
    pub(crate) fn poll_spectrum(&mut self, ctx: &egui::Context) {
        if self.spectrum.poll() { ctx.request_repaint(); }
    }

    /// Ensure a dedicated whole-recording Welch PSD is built for Band/RMS topomaps
    /// (isolated from `doc.spectrum` so a Spectrum pane in `Raw FFT` / `Multitaper`
    /// never collides with a Band/RMS Topomap).
    pub(crate) fn ensure_topo_psd(&mut self, ctx: &egui::Context) {
        let Some(src) = self.decode_source() else { return };
        let key = self.spectrum_key(crate::dsp::SpectrumMethod::Welch);
        if self.topo_psd.is_current(&key) { return; }
        if let Some(prev) = self.topo_psd_cancel.take() {
            prev.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
        self.topo_psd_cancel = Some(cancel.clone());
        let rx = self.spawn_psd_worker(ctx, src, &key, cancel);
        self.topo_psd.begin(key, rx);
    }

    /// Receive a finished Topomap Welch PSD build.
    pub(crate) fn poll_topo_psd(&mut self, ctx: &egui::Context) {
        if self.topo_psd.poll() { ctx.request_repaint(); }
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
    /// the current processing.  Uses guaranteed non-enveloped raw decodes, single-pass
    /// decoding for recordings `≤ 300 s`, precomputed DPSS / Superlet kernels,
    /// `rayon` column parallelism, and cooperative cancellation.
    pub(crate) fn ensure_spectrogram(
        &mut self,
        ctx:     &egui::Context,
        channel: usize,
        method:  super::SpectrogramMethod,
        win_s:   f64,
    ) {
        let Some(src) = self.decode_source() else { return };
        let super::SpectrumKey { filters, filter_scope, montage, interp, ica, proj, ch_kinds_sig, method: _ } =
            self.spectrum_key(crate::dsp::SpectrumMethod::Welch);
        let win_ms = (win_s * 1000.0).round().max(250.0) as u32;
        let key = super::SpectrogramKey {
            channel, method, win_ms, filters, filter_scope, montage, interp, ica, proj, ch_kinds_sig,
        };
        if self.spectrogram.is_current(&key) { return; }

        if let Some(prev) = self.spectrogram_cancel.take() {
            prev.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
        self.spectrogram_cancel = Some(cancel.clone());

        let names = src.channel_names().to_vec();
        let (montage_c, fast) = self.compile_channel_plan(&names);
        let filter_mask = self.filter_mask(&names, montage_c.as_deref());
        let super::SpectrogramKey { channel, method, filters, proj, .. } = key.clone();
        let sfreq = src.sfreq();
        let dur   = src.duration_s();
        let ctx   = ctx.clone();

        let (tx, rx) = std::sync::mpsc::channel();
        self.spectrogram.begin(key, rx);
        std::thread::spawn(move || {
            use std::sync::atomic::Ordering;
            use rayon::prelude::*;

            const RAW_DECODE_TARGET: usize = 1 << 28;
            const SPECTRO_COLS: usize = 500;
            const SINGLE_DECODE_MAX_S: f64 = 300.0;

            let fs      = sfreq as f64;
            let chain   = crate::dsp::FilterChain::design(&filters, sfreq).with_mask(filter_mask);
            let m_slice = montage_c.as_deref();
            let win_eff = win_s.clamp(0.5, 8.0).min(dur.max(0.1));
            let nperseg = crate::dsp::default_nperseg_for_fs((win_eff * fs).round() as usize, fs, win_eff);

            let mt_win_len = ((win_eff * fs).round() as usize).clamp(16, 8192);
            let mt_plan = (method == super::SpectrogramMethod::Multitaper && mt_win_len >= 16 && (dur * fs) as usize >= mt_win_len)
                .then(|| {
                    let nw = crate::dsp::DEFAULT_SPECTRO_NW.min(mt_win_len as f64 * 0.45);
                    let tapers = crate::dsp::DpssTapers::new(mt_win_len, nw, None)?;
                    let mut planner = rustfft::FftPlanner::<f64>::new();
                    let fft = planner.plan_fft_forward(mt_win_len);
                    Some((tapers, fft))
                })
                .flatten();

            let trace_idx = match &proj {
                Some(p) => p.get(channel).map(|(s, _)| *s),
                None => Some(channel),
            };
            let _ = &names;

            let ready = match method {
                super::SpectrogramMethod::Welch      => nperseg > 0 && dur > 0.0,
                super::SpectrogramMethod::Multitaper => mt_plan.is_some() && dur > 0.0,
                super::SpectrogramMethod::Superlet   => fs > 4.0 && dur > 0.25,
            };

            let slt_freqs: Vec<f64> = if method == super::SpectrogramMethod::Superlet && ready {
                let f_hi = (fs * 0.45).min(100.0);
                let n_f = ((f_hi - 1.0) / 0.5).floor().max(1.0) as usize + 1;
                (0..n_f).map(|k| 1.0 + k as f64 * 0.5).collect()
            } else {
                Vec::new()
            };
            let slt_bank = (method == super::SpectrogramMethod::Superlet && !slt_freqs.is_empty())
                .then(|| crate::dsp::SuperletBank::new(fs, &slt_freqs, &crate::dsp::SuperletConfig::default()));

            let freqs: Vec<f64> = if !ready {
                Vec::new()
            } else if let Some((ref tapers, _)) = mt_plan {
                tapers.freqs(fs)
            } else if method == super::SpectrogramMethod::Superlet {
                slt_freqs
            } else {
                let n_bins = nperseg / 2 + 1;
                (0..n_bins).map(|k| k as f64 * fs / nperseg as f64).collect()
            };

            let mut cols: Vec<Vec<f64>> = Vec::new();
            if ready && trace_idx.is_some() {
                let ti = trace_idx.unwrap();
                let col_win = if method == super::SpectrogramMethod::Superlet {
                    4.0f64.min(dur)
                } else {
                    win_eff
                };

                let compute_col = |sig: &[f64], center_idx: usize, scratch: &mut Option<crate::dsp::MultitaperScratch>| -> Vec<f64> {
                    match method {
                        super::SpectrogramMethod::Welch => {
                            if sig.len() < nperseg { return Vec::new(); }
                            let wlen = ((win_eff * fs).round() as usize).max(nperseg).min(sig.len());
                            let half = wlen / 2;
                            let s0 = center_idx.saturating_sub(half).min(sig.len() - wlen);
                            crate::dsp::welch(&sig[s0..s0 + wlen], fs, nperseg, nperseg / 2).psd
                        }
                        super::SpectrogramMethod::Multitaper => {
                            let Some((ref tapers, ref fft)) = mt_plan else { return Vec::new() };
                            if sig.len() < tapers.len { return Vec::new(); }
                            let half = tapers.len / 2;
                            let s0 = center_idx.saturating_sub(half).min(sig.len() - tapers.len);
                            let sc = scratch.get_or_insert_with(|| {
                                crate::dsp::MultitaperScratch::new(tapers.len, tapers.n_tapers())
                            });
                            tapers.psd_segment(
                                &sig[s0..s0 + tapers.len],
                                fs,
                                crate::dsp::MultitaperWeighting::Adaptive,
                                &**fft,
                                sc,
                            )
                        }
                        super::SpectrogramMethod::Superlet => {
                            let Some(ref bank) = slt_bank else { return Vec::new() };
                            if sig.len() < 16 { return Vec::new(); }
                            let half = ((col_win * 0.5 * fs).ceil() as usize).max(8);
                            let s0 = center_idx.saturating_sub(half);
                            let s1 = (center_idx + half + 1).min(sig.len());
                            bank.column(&sig[s0..s1], center_idx - s0)
                        }
                    }
                };

                if dur <= SINGLE_DECODE_MAX_S {
                    if cancel.load(Ordering::Relaxed) { return; }
                    let cache = src.decode_view(
                        0.0, dur, RAW_DECODE_TARGET, None, m_slice, Some(&chain), fast.as_ref());
                    if cancel.load(Ordering::Relaxed) { return; }
                    let full_sig: Vec<f64> = cache.trace(ti)
                        .map(crate::data::stats::to_f64)
                        .unwrap_or_default();
                    let ts = &cache.timestamps;
                    if !full_sig.is_empty() && !ts.is_empty() {
                        cols = (0..SPECTRO_COLS).into_par_iter().map_init(
                            || None::<crate::dsp::MultitaperScratch>,
                            |scratch, i| {
                                if cancel.load(Ordering::Relaxed) { return Vec::new(); }
                                let c = dur * (i as f64 + 0.5) / SPECTRO_COLS as f64;
                                let idx = ts.partition_point(|&t| t < c).min(full_sig.len() - 1);
                                compute_col(&full_sig, idx, scratch)
                            },
                        ).collect();
                    }
                } else {
                    let col_half = col_win * 0.5;
                    cols = (0..SPECTRO_COLS).into_par_iter().map_init(
                        || None::<crate::dsp::MultitaperScratch>,
                        |scratch, i| {
                            if cancel.load(Ordering::Relaxed) { return Vec::new(); }
                            let c  = dur * (i as f64 + 0.5) / SPECTRO_COLS as f64;
                            let t0 = (c - col_half).clamp(0.0, (dur - col_win).max(0.0));
                            let t1 = (t0 + col_win + 2.0 / fs.max(1.0)).min(dur);
                            let cache = src.decode_view(
                                t0, t1, RAW_DECODE_TARGET, None, m_slice, Some(&chain), fast.as_ref());
                            let Some(tr) = cache.trace(ti) else { return Vec::new() };
                            let sig = crate::data::stats::to_f64(tr);
                            let idx = cache.timestamps.partition_point(|&t| t < c)
                                .min(sig.len().saturating_sub(1));
                            compute_col(&sig, idx, scratch)
                        },
                    ).collect();
                }
            }
            if cancel.load(Ordering::Relaxed) { return; }

            let n_freq = freqs.len();
            let n_time = if n_freq == 0 { 0 } else { cols.len() };
            let mut power = vec![0.0f32; n_time * n_freq];
            for (t, col) in cols.iter().enumerate().take(n_time) {
                for f in 0..n_freq {
                    power[t * n_freq + f] = col.get(f).copied().unwrap_or(0.0) as f32;
                }
            }
            let _ = tx.send(super::SpectrogramData {
                freqs, power, n_time, n_freq, channel, method, win_s: win_eff, duration_s: dur,
            });
            ctx.request_repaint();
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
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ensure_erp(
        &mut self,
        ctx:           &egui::Context,
        event:         &str,
        compare_event: Option<&str>,
        pre_s:         f64,
        post_s:        f64,
        baseline:      Option<(f64, f64)>,
        autoreject:    bool,
    ) {
        let Some(src) = self.decode_source() else { return };
        let super::SpectrumKey { filters, filter_scope, montage, interp, ica, proj, ch_kinds_sig, method: _ } =
            self.spectrum_key(crate::dsp::SpectrumMethod::Welch);
        // Onsets of every event whose label matches (annotations are the source
        // of truth, so edits flow through the key).
        let onsets: Vec<f64> = self.edits.annotations.iter()
            .filter(|a| a.text == event)
            .map(|a| a.onset_s)
            .collect();
        let compare_owned = compare_event.filter(|&c| c != event).map(str::to_string);
        let onsets_b: Vec<f64> = match compare_owned.as_deref() {
            Some(ev_b) => self.edits.annotations.iter()
                .filter(|a| a.text == ev_b)
                .map(|a| a.onset_s)
                .collect(),
            None => Vec::new(),
        };
        let key = super::ErpKey {
            event: event.to_string(), onsets,
            compare_event: compare_owned, onsets_b,
            pre_s, post_s, baseline, autoreject,
            filters, filter_scope, montage, interp, ica, proj, ch_kinds_sig,
        };
        if self.erp.is_current(&key) { return; }

        if let Some(prev) = self.erp_cancel.take() {
            prev.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
        self.erp_cancel = Some(Arc::clone(&cancel));
        let ctx = ctx.clone();

        let names = src.channel_names().to_vec();
        let (montage_c, fast) = self.compile_channel_plan(&names);
        let filter_mask = self.filter_mask(&names, montage_c.as_deref());
        let eeg_mask = self.display_eeg_mask();
        let electrodes = self.electrodes.clone();
        let super::ErpKey {
            event, onsets, compare_event, onsets_b,
            pre_s, post_s, baseline, autoreject, filters, proj, ..
        } = key.clone();
        let sfreq = src.sfreq();
        let dur   = src.duration_s();

        let (tx, rx) = std::sync::mpsc::channel();
        self.erp.begin(key, rx);
        std::thread::spawn(move || {
            use std::sync::atomic::Ordering;
            use crate::dsp::{autoreject as ar, epoch};
            use rayon::prelude::*;

            let is_cancelled = || cancel.load(Ordering::Relaxed);
            let chain   = crate::dsp::FilterChain::design(&filters, sfreq).with_mask(filter_mask);
            let m_slice = montage_c.as_deref();
            let times   = epoch::grid(pre_s, post_s, sfreq as f64);
            let bl_idx  = baseline.map(|(lo, hi)| epoch::baseline_indices(&times, lo, hi));

            // Precompute nearest-neighbour indices into `cache.timestamps`
            // ONCE per epoch (a monotonic O(M) scan shared across all channels).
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

            let build_cond = |cond_onsets: &[f64]|
                -> Option<(epoch::Erp, usize, usize, usize, Option<super::ArStats>)>
            {
                if is_cancelled() { return None; }
                let mut in_bounds: Vec<f64> = Vec::with_capacity(cond_onsets.len());
                let mut n_dropped = 0usize;
                for &onset in cond_onsets {
                    let (t0, t1) = (onset + pre_s, onset + post_s);
                    if t0 < 0.0 || t1 > dur {
                        n_dropped += 1;
                    } else {
                        in_bounds.push(onset);
                    }
                }

                // Fast path: decode `[t_min, t_max]` ONCE at native sample rate whenever
                // the total span is modest (≤ 300k samples, e.g. 125 s @ 160 Hz) or
                // densely packed, avoiding redundant file reads and ensuring continuous
                // filter state across all epochs.
                let (mut epochs, disp_names): (Vec<Vec<Vec<f64>>>, Vec<String>) = if in_bounds.is_empty() {
                    (Vec::new(), Vec::new())
                } else {
                    let t_min = in_bounds.iter().fold(f64::INFINITY, |a, &o| a.min(o + pre_s));
                    let t_max = in_bounds.iter().fold(f64::NEG_INFINITY, |a, &o| a.max(o + post_s));
                    let span_s = (t_max - t_min).max(0.0);
                    let total_epoch_s = in_bounds.len() as f64 * (post_s - pre_s).max(0.0);
                    let span_samples = span_s * sfreq as f64;

                    if span_samples <= 300_000.0
                        || (span_s <= total_epoch_s * 1.25 && span_samples <= 1_500_000.0)
                    {
                        let cache = src.decode_view(
                            t_min, t_max, 1 << 28, None, m_slice, Some(&chain), fast.as_ref());
                        if is_cancelled() { return None; }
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
                        let decoded: Vec<Option<(Vec<String>, Vec<Vec<f64>>)>> = in_bounds.par_iter().map(|&onset| {
                            if is_cancelled() { return None; }
                            let (t0, t1) = (onset + pre_s, onset + post_s);
                            let cache = src.decode_view(
                                t0, t1, 1 << 28, None, m_slice, Some(&chain), fast.as_ref());
                            let display: Vec<(usize, String)> = match &proj {
                                Some(p) => p.clone(),
                                None => cache.channel_names.iter().enumerate()
                                    .map(|(i, n)| (i, n.clone())).collect(),
                            };
                            let dnames: Vec<String> = display.iter().map(|(_, n)| n.clone()).collect();
                            let ep = slice_epoch(&cache, &display, onset);
                            Some((dnames, ep))
                        }).collect();
                        if is_cancelled() { return None; }
                        let decoded: Vec<(Vec<String>, Vec<Vec<f64>>)> = decoded.into_iter().flatten().collect();
                        let dnames = decoded.first().map(|(n, _)| n.clone()).unwrap_or_default();
                        let eps = decoded.into_iter().map(|(_, ep)| ep).collect();
                        (eps, dnames)
                    }
                };

                if is_cancelled() { return None; }

                // Apply baseline correction BEFORE Autoreject (Jas et al. 2017 / MNE
                // canonical pipeline) so CV losses and Perrin spline repair are never
                // corrupted by trial-to-trial drift or channel DC offsets.
                if let Some(bl) = bl_idx {
                    epoch::apply_baseline(&mut epochs, bl);
                }

                // Optional Autoreject (Jas et al. 2017) scoped strictly to scalp EEG
                // channels (MNE `picks='eeg'`), keeping non-EEG channels untouched on
                // surviving epochs.
                let (n_repaired, n_ar_dropped, ar_stats) = if autoreject && !disp_names.is_empty() {
                    if epochs.len() < 4 {
                        (0, 0, Some(super::ArStats {
                            rho: 0,
                            kappa: 1.0,
                            repaired_channels: 0,
                            median_tau_uv: None,
                            skipped_too_few: true,
                        }))
                    } else {
                        let eeg_cols: Vec<usize> = (0..disp_names.len())
                            .filter(|&i| eeg_mask.get(i).copied().unwrap_or(false))
                            .collect();
                        let ar_cols: Vec<usize> = if eeg_cols.len() >= 2 {
                            eeg_cols
                        } else {
                            (0..disp_names.len()).collect()
                        };
                        let ar_names: Vec<String> = ar_cols.iter()
                            .map(|&i| disp_names[i].clone())
                            .collect();
                        let epochs_ar: Vec<Vec<Vec<f64>>> = epochs.iter()
                            .map(|ep| ar_cols.iter().map(|&c| ep[c].clone()).collect())
                            .collect();
                        let positions_ar = crate::interp::positions_for(&ar_names, electrodes.as_deref());
                        let res = ar::autoreject_cancellable(
                            &epochs_ar,
                            &positions_ar,
                            &ar::AutorejectConfig::default(),
                            Some(&cancel),
                        )?;
                        let mut kept_full = Vec::with_capacity(res.kept_indices.len());
                        for (out_i, &orig_e) in res.kept_indices.iter().enumerate() {
                            let mut ep = epochs[orig_e].clone();
                            for (k, &col) in ar_cols.iter().enumerate() {
                                ep[col] = res.epochs[out_i][k].clone();
                            }
                            kept_full.push(ep);
                        }
                        let mut finite_taus: Vec<f64> = res.thresholds.iter().copied()
                            .filter(|t| t.is_finite())
                            .collect();
                        finite_taus.sort_by(|a, b| a.total_cmp(b));
                        let median_tau_uv = if finite_taus.is_empty() {
                            None
                        } else {
                            let m = finite_taus.len();
                            Some(if m % 2 == 1 {
                                finite_taus[m / 2]
                            } else {
                                0.5 * (finite_taus[m / 2 - 1] + finite_taus[m / 2])
                            })
                        };
                        let stats = super::ArStats {
                            rho:               res.rho,
                            kappa:             res.kappa,
                            repaired_channels: res.repaired_channels,
                            median_tau_uv,
                            skipped_too_few:   false,
                        };
                        let rep = res.repaired_epochs;
                        let drp = res.dropped_indices.len();
                        epochs = kept_full;
                        (rep, drp, Some(stats))
                    }
                } else {
                    (0, 0, None)
                };

                if is_cancelled() { return None; }
                // Baseline was already applied above; average with `None`.
                let erp = epoch::average(times.clone(), &disp_names, &epochs, None);
                Some((erp, n_dropped, n_repaired, n_ar_dropped, ar_stats))
            };

            let Some((erp, n_dropped, n_repaired, n_ar_dropped, ar_stats)) = build_cond(&onsets) else {
                return;
            };
            let (erp_b, n_dropped_b, n_repaired_b, n_ar_dropped_b, ar_stats_b) = if compare_event.is_some() {
                let Some((eb, db, rb, ab, sb)) = build_cond(&onsets_b) else {
                    return;
                };
                (Some(eb), db, rb, ab, sb)
            } else {
                (None, 0, 0, 0, None)
            };

            if !is_cancelled() {
                let _ = tx.send(super::ErpData {
                    erp, event, pre_s, post_s, baseline,
                    n_dropped, n_repaired, n_ar_dropped, ar_stats, autoreject,
                    compare_event, erp_b, n_dropped_b, n_repaired_b, n_ar_dropped_b, ar_stats_b,
                });
                ctx.request_repaint();
            }
        });
    }

    /// Receive a finished ERP build.
    pub(crate) fn poll_erp(&mut self, ctx: &egui::Context) {
        if self.erp.poll() { ctx.request_repaint(); }
    }

    /// Ensure a fresh Riemannian BCI cross-validation + probability timeline is
    /// Ensure the Riemannian BCI CV (or Cross-Recording Transfer) + timeline cache
    /// is built (or building) for the chosen event classes and decoder settings.
    pub(crate) fn ensure_bci(
        &mut self,
        ctx:      &egui::Context,
        req:      &super::BciRequest,
        transfer: Option<super::TransferSnapshot>,
    ) {
        if self.is_live() { return; }
        let Some(src) = self.decode_source() else { return };
        if req.classes.len() < 2 || req.post_s <= req.pre_s + 0.05 { return; }

        let mut sorted_classes = req.classes.clone();
        sorted_classes.sort();
        sorted_classes.dedup();
        if sorted_classes.len() < 2 { return; }

        let super::SpectrumKey { filters, filter_scope, montage, interp, ica, proj, ch_kinds_sig, method: _ } =
            self.spectrum_key(crate::dsp::SpectrumMethod::Welch);
        let events: Vec<(usize, f64)> = self.edits.annotations.iter()
            .filter_map(|a| {
                sorted_classes.binary_search(&a.text).ok().map(|ci| (ci, a.onset_s))
            })
            .collect();
        if events.len() < 4 { return; }

        let bad_spans: Vec<(f64, f64)> = if req.reject_bad {
            self.edits.annotations.iter()
                .filter(|a| crate::ui::annotations::is_bad_label(&a.text))
                .map(|a| (a.onset_s, a.onset_s + a.duration_s.max(0.0)))
                .collect()
        } else {
            Vec::new()
        };
        let bad_bits: Vec<(u64, u64)> = bad_spans.iter().map(|&(a, b)| (a.to_bits(), b.to_bits())).collect();
        let src_ptr = Arc::as_ptr(&src) as *const () as usize;

        let key = super::BciKey {
            classes: sorted_classes,
            events,
            decoder: req.decoder,
            align: req.align,
            pre_s: req.pre_s,
            post_s: req.post_s,
            n_folds: req.n_folds,
            roi: req.roi,
            cv_scheme: req.cv_scheme,
            reject_bad: req.reject_bad,
            bad_spans: bad_bits,
            filters,
            filter_scope,
            montage,
            interp,
            ica,
            proj,
            ch_kinds_sig,
            src_ptr,
            transfer: transfer.as_ref().map(|t| t.key.clone()),
        };
        if self.bci.is_current(&key) { return; }

        if let Some(prev) = self.bci_cancel.take() {
            prev.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
        self.bci_cancel = Some(Arc::clone(&cancel));

        let names = src.channel_names().to_vec();
        let (montage_c, fast) = self.compile_channel_plan(&names);
        let filter_mask = self.filter_mask(&names, montage_c.as_deref());
        let disp_names: Vec<String> = match montage_c.as_deref() {
            Some(m) => m.iter().map(|c| c.name.clone()).collect(),
            None    => names,
        };
        let eligible_channels = self.bci_eligible_channels(&disp_names, key.proj.as_deref());
        let super::BciKey {
            classes, events, decoder, align, pre_s, post_s, n_folds, roi, cv_scheme, reject_bad, filters, ..
        } = key.clone();
        let sfreq = src.sfreq();
        let dur   = src.duration_s();

        let (tx, rx) = std::sync::mpsc::channel();
        self.bci.begin(key, rx);
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            use std::sync::atomic::Ordering;
            use rayon::prelude::*;
            use crate::bci::{
                cross_validate_with, evaluate_transfer, BciAlignKind, BciDecoder, BciDecoderKind,
                CvReport, EuclideanAligner, RiemannProcrustes, Xdawn, DEFAULT_XDAWN_FILTERS,
            };
            use crate::dsp::epoch;
            use crate::linalg::cov_lwf;

            let fail = |msg: &str| {
                if cancel.load(Ordering::Relaxed) { return; }
                let empty_report = CvReport {
                    classes: Vec::new(),
                    accuracy: 0.0,
                    balanced_accuracy: 0.0,
                    cohen_kappa: 0.0,
                    fold_sd: 0.0,
                    roc_auc: None,
                    oof_probs: Vec::new(),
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
                    oof_points: Vec::new(),
                    n_channels: 0,
                    ch_names: Vec::new(),
                    n_epochs: 0,
                    min_isi_s: None,
                    median_interval_s: None,
                    rejected_bad_n: 0,
                    xdawn_vis: None,
                    transfer_target_name: None,
                    error: Some(msg.to_string()),
                });
                ctx.request_repaint();
            };

            let overlaps_bad = |w0: f64, w1: f64, spans: &[(f64, f64)]| -> bool {
                spans.iter().any(|&(b0, b1)| {
                    if b1 <= b0 {
                        b0 >= w0 && b0 <= w1
                    } else {
                        w0 < b1 && b0 < w1
                    }
                })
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

            let build_xdawn_vis = |xd: &Xdawn, cls_names: &[String], ch_names: &[String], times_s: &[f64]| -> super::XdawnVis {
                let patterns: Vec<Vec<Vec<f32>>> = xd.patterns.iter().map(|pat| {
                    (0..xd.n_filters).map(|f| {
                        (0..xd.n_channels).map(|c| pat.get(c, f) as f32).collect()
                    }).collect()
                }).collect();
                let prototypes: Vec<Vec<Vec<f64>>> = xd.prototypes.iter().map(|proto| {
                    (0..xd.n_filters).map(|f| {
                        (0..xd.n_times).map(|t| proto.get(f, t)).collect()
                    }).collect()
                }).collect();
                super::XdawnVis {
                    class_names: cls_names.to_vec(),
                    ch_names: ch_names.to_vec(),
                    times_s: times_s.to_vec(),
                    patterns,
                    prototypes,
                }
            };

            let fs_src = sfreq as f64;
            let fs_common = match &transfer {
                Some(tgt) => fs_src.min(tgt.sfreq as f64),
                None      => fs_src,
            };
            let times = epoch::grid(pre_s, post_s, fs_common);
            if times.len() < 8 {
                fail("Epoch window is too short for the current sample rate");
                return;
            }

            let src_selected = roi.select_channels(&eligible_channels);
            if src_selected.len() < 2 {
                fail("Need at least 2 eligible scalp-EEG channels to compute SPD covariances");
                return;
            }

            let chain = crate::dsp::FilterChain::design(&filters, sfreq).with_mask(filter_mask);
            let m_slice = montage_c.as_deref();

            // Collect chronologically sorted in-bounds source events, optionally rejecting BAD_*.
            let mut in_bounds_src: Vec<(usize, f64)> = events.iter().copied()
                .filter(|&(_, onset)| onset + pre_s >= 0.0 && onset + post_s <= dur)
                .collect();
            in_bounds_src.sort_by(|a, b| a.1.total_cmp(&b.1));
            let mut valid_events = Vec::with_capacity(in_bounds_src.len());
            let mut rejected_bad_n = 0usize;
            for (ci, onset) in in_bounds_src {
                if reject_bad && overlaps_bad(onset + pre_s, onset + post_s, &bad_spans) {
                    rejected_bad_n += 1;
                } else {
                    valid_events.push((ci, onset));
                }
            }
            if valid_events.len() < 4 {
                if rejected_bad_n > 0 {
                    fail("Fewer than 4 clean trials remain after rejecting BAD_* epochs");
                } else {
                    fail("Fewer than 4 in-bounds trials for the selected classes and epoch window");
                }
                return;
            }

            // Compute inter-trial intervals for overlapping-epoch detection & Wolpaw ITR/min.
            let compute_intervals = |evs: &[(usize, f64)]| -> (Option<f64>, Option<f64>) {
                if evs.len() < 2 { return (None, None); }
                let mut gaps: Vec<f64> = evs.windows(2)
                    .map(|w| (w[1].1 - w[0].1).max(0.0))
                    .filter(|&g| g > 1e-6)
                    .collect();
                if gaps.is_empty() { return (None, None); }
                gaps.sort_by(f64::total_cmp);
                let min_g = gaps[0];
                let med_g = gaps[gaps.len() / 2];
                (Some(min_g), Some(med_g))
            };

            if let Some(tgt) = transfer {
                // ── Cross-Recording Transfer (`Train on source → Test on target`) ──
                let mut src_idx = Vec::new();
                let mut tgt_idx = Vec::new();
                let mut shared_names = Vec::new();
                let mut used_tgt = std::collections::HashSet::new();
                for (si, sname) in &src_selected {
                    let sk = crate::topo::match_key(sname);
                    if let Some(&(ti, _)) = tgt.eligible_channels.iter()
                        .find(|(ti, tn)| !used_tgt.contains(ti) && crate::topo::match_key(tn) == sk)
                    {
                        used_tgt.insert(ti);
                        src_idx.push(*si);
                        tgt_idx.push(ti);
                        shared_names.push(sname.clone());
                    }
                }
                if shared_names.len() < 2 {
                    fail("Fewer than 2 shared scalp-EEG channel names between source and target recordings");
                    return;
                }

                let mut tgt_in_bounds: Vec<(usize, f64)> = tgt.key.events.iter().copied()
                    .filter(|&(_, onset)| onset + pre_s >= 0.0 && onset + post_s <= tgt.dur)
                    .collect();
                tgt_in_bounds.sort_by(|a, b| a.1.total_cmp(&b.1));
                let mut tgt_valid = Vec::with_capacity(tgt_in_bounds.len());
                for (ci, onset) in tgt_in_bounds {
                    if reject_bad && overlaps_bad(onset + pre_s, onset + post_s, &tgt.bad_spans) {
                        rejected_bad_n += 1;
                    } else {
                        tgt_valid.push((ci, onset));
                    }
                }

                // Keep only classes present in both source (≥ 2 trials) and target (≥ 1 trial).
                let mut active_old_cls: Vec<usize> = Vec::new();
                for ci in 0..classes.len() {
                    let n_s = valid_events.iter().filter(|&&(c, _)| c == ci).count();
                    let n_t = tgt_valid.iter().filter(|&&(c, _)| c == ci).count();
                    if n_s >= 2 && n_t >= 1 {
                        active_old_cls.push(ci);
                    }
                }
                if active_old_cls.len() < 2 {
                    fail("Need at least 2 shared event classes (≥ 2 source trials, ≥ 1 target trial each)");
                    return;
                }
                let shared_classes: Vec<String> = active_old_cls.iter().map(|&ci| classes[ci].clone()).collect();
                let remap_ev = |evs: &[(usize, f64)]| -> Vec<(usize, f64)> {
                    evs.iter().filter_map(|&(ci, t)| {
                        active_old_cls.iter().position(|&old| old == ci).map(|ni| (ni, t))
                    }).collect()
                };
                let src_evs = remap_ev(&valid_events);
                let tgt_evs = remap_ev(&tgt_valid);

                let (min_isi_s, median_interval_s) = compute_intervals(&tgt_evs);
                if cancel.load(Ordering::Relaxed) { return; }

                // Decode source trials.
                let src_total = (dur * fs_src).ceil() as usize;
                let src_full = (src_total > 0 && src_total <= 400_000).then(|| {
                    let target = (src_total.saturating_mul(8)).max(65_536);
                    src.decode_view(0.0, dur, target, None, m_slice, Some(&chain), fast.as_ref())
                });
                let src_trials: Vec<Vec<Vec<f64>>> = if let Some(fc) = &src_full {
                    src_evs.par_iter().map(|&(_, o)| slice_from_cache(fc, &src_idx, o, &times)).collect()
                } else {
                    let wsamp = ((post_s - pre_s) * fs_src).ceil() as usize;
                    let target = (wsamp.saturating_mul(8)).max(65_536);
                    src_evs.par_iter().map(|&(_, o)| {
                        let c = src.decode_view(o + pre_s, o + post_s, target, None, m_slice, Some(&chain), fast.as_ref());
                        slice_from_cache(&c, &src_idx, o, &times)
                    }).collect()
                };
                let src_labels: Vec<usize> = src_evs.iter().map(|&(ci, _)| ci).collect();

                if cancel.load(Ordering::Relaxed) { return; }

                // Decode target trials.
                let fs_tgt = tgt.sfreq as f64;
                let tgt_chain = crate::dsp::FilterChain::design(&tgt.filters, tgt.sfreq).with_mask(tgt.filter_mask);
                let tgt_m = tgt.montage_c.as_deref();
                let tgt_total = (tgt.dur * fs_tgt).ceil() as usize;
                let tgt_full = (tgt_total > 0 && tgt_total <= 400_000).then(|| {
                    let target = (tgt_total.saturating_mul(8)).max(65_536);
                    tgt.src.decode_view(0.0, tgt.dur, target, None, tgt_m, Some(&tgt_chain), tgt.fast.as_ref())
                });
                let tgt_trials: Vec<Vec<Vec<f64>>> = if let Some(fc) = &tgt_full {
                    tgt_evs.par_iter().map(|&(_, o)| slice_from_cache(fc, &tgt_idx, o, &times)).collect()
                } else {
                    let wsamp = ((post_s - pre_s) * fs_tgt).ceil() as usize;
                    let target = (wsamp.saturating_mul(8)).max(65_536);
                    tgt_evs.par_iter().map(|&(_, o)| {
                        let c = tgt.src.decode_view(o + pre_s, o + post_s, target, None, tgt_m, Some(&tgt_chain), tgt.fast.as_ref());
                        slice_from_cache(&c, &tgt_idx, o, &times)
                    }).collect()
                };
                let tgt_labels: Vec<usize> = tgt_evs.iter().map(|&(ci, _)| ci).collect();
                if cancel.load(Ordering::Relaxed) { return; }

                let Some(report) = evaluate_transfer(&src_trials, &src_labels, &tgt_trials, &tgt_labels, decoder, align) else {
                    fail("Cross-recording transfer fit failed on the shared channels & classes");
                    return;
                };

                let mut event_onsets = vec![Vec::<f64>::new(); shared_classes.len()];
                for &(ci, onset) in &tgt_evs {
                    event_onsets[ci].push(onset);
                }
                let oof_points: Vec<(f64, usize, usize, f64)> = report.oof_probs.iter().filter_map(|(i, pvec)| {
                    let &(true_ci, onset) = tgt_evs.get(*i)?;
                    let pred_ci = pvec.iter().enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .map_or(true_ci, |(ci, _)| ci);
                    let p_true = pvec.get(true_ci).copied().unwrap_or(0.0);
                    Some((onset, true_ci, pred_ci, p_true))
                }).collect();

                // Fit source model + unsupervised target aligner for target sliding timeline + xDAWN vis.
                let (xdawn_opt, ea_tgt_raw, model_opt, ea_tgt_cov, rpa_tgt_cov) = if decoder == BciDecoderKind::XdawnRiemann {
                    let (src_ep, tgt_ep, ea_t_raw) = if align == BciAlignKind::Euclidean {
                        let Some(ea_s) = EuclideanAligner::fit(&src_trials, true) else { fail("Source EA fit failed"); return; };
                        let Some(ea_t) = EuclideanAligner::fit(&tgt_trials, true) else { fail("Target EA fit failed"); return; };
                        let Some(s) = src_trials.iter().map(|tr| ea_s.align_trial(tr)).collect::<Option<Vec<_>>>() else { fail("Source EA align failed"); return; };
                        let Some(t) = tgt_trials.iter().map(|tr| ea_t.align_trial(tr)).collect::<Option<Vec<_>>>() else { fail("Target EA align failed"); return; };
                        (s, t, Some(ea_t))
                    } else {
                        (src_trials.clone(), tgt_trials.clone(), None)
                    };
                    let Some(xd) = Xdawn::fit(&src_ep, &src_labels, DEFAULT_XDAWN_FILTERS) else { fail("xDAWN fit failed"); return; };
                    let mut sc = vec![0usize; shared_classes.len()];
                    for &y in &src_labels { sc[y] += 1; }
                    let Some(src_c) = src_ep.par_iter().zip(&src_labels).map(|(tr, &y)| xd.super_trial_cov_loo(tr, y, sc[y])).collect::<Option<Vec<_>>>() else { fail("xDAWN cov failed"); return; };
                    let Some(tgt_c) = tgt_ep.par_iter().map(|tr| xd.super_trial_cov(tr)).collect::<Option<Vec<_>>>() else { fail("Target xDAWN cov failed"); return; };
                    let (fit_c, rpa_t) = if align == BciAlignKind::RiemannProcrustes {
                        let Some(rpa_s) = RiemannProcrustes::fit(&src_c, true) else { fail("Source RPA failed"); return; };
                        let Some(rpa_t) = RiemannProcrustes::fit(&tgt_c, true) else { fail("Target RPA failed"); return; };
                        let Some(sa) = src_c.par_iter().map(|c| rpa_s.transform(c)).collect::<Option<Vec<_>>>() else { fail("Source RPA transform failed"); return; };
                        (sa, Some(rpa_t))
                    } else {
                        (src_c, None)
                    };
                    let m = BciDecoder::fit(decoder, &fit_c, &src_labels);
                    (Some(xd), ea_t_raw, m, None, rpa_t)
                } else {
                    let Some(src_c) = src_trials.par_iter().map(|tr| cov_lwf(tr)).collect::<Option<Vec<_>>>() else { fail("Source covariance failed"); return; };
                    let Some(tgt_c) = tgt_trials.par_iter().map(|tr| cov_lwf(tr)).collect::<Option<Vec<_>>>() else { fail("Target covariance failed"); return; };
                    let (fit_c, ea_t, rpa_t) = match align {
                        BciAlignKind::None => (src_c, None, None),
                        BciAlignKind::Euclidean => {
                            let mut ea_s = EuclideanAligner::new(src_c[0].rows, None);
                            for c in &src_c { if ea_s.update_cov(c).is_none() { fail("Source EA failed"); return; } }
                            let mut ea_t = EuclideanAligner::new(tgt_c[0].rows, None);
                            for c in &tgt_c { if ea_t.update_cov(c).is_none() { fail("Target EA failed"); return; } }
                            let Some(sa) = src_c.par_iter().map(|c| ea_s.align_cov(c)).collect::<Option<Vec<_>>>() else { fail("Source EA align failed"); return; };
                            (sa, Some(ea_t), None)
                        }
                        BciAlignKind::RiemannProcrustes => {
                            let Some(rpa_s) = RiemannProcrustes::fit(&src_c, true) else { fail("Source RPA failed"); return; };
                            let Some(rpa_t) = RiemannProcrustes::fit(&tgt_c, true) else { fail("Target RPA failed"); return; };
                            let Some(sa) = src_c.par_iter().map(|c| rpa_s.transform(c)).collect::<Option<Vec<_>>>() else { fail("Source RPA transform failed"); return; };
                            (sa, None, Some(rpa_t))
                        }
                    };
                    let m = BciDecoder::fit(decoder, &fit_c, &src_labels);
                    (None, None, m, ea_t, rpa_t)
                };
                let Some(model) = model_opt else { fail("Transfer model fit failed"); return; };
                let xdawn_vis = xdawn_opt.as_ref().map(|xd| build_xdawn_vis(xd, &shared_classes, &shared_names, &times));

                const TIMELINE_STEPS: usize = 120;
                let win_len_s = (post_s - pre_s).max(0.2);
                let win_grid = epoch::grid(0.0, win_len_s, fs_common);
                let mut timeline_t = Vec::with_capacity(TIMELINE_STEPS);
                let mut timeline_probs = vec![Vec::<f64>::with_capacity(TIMELINE_STEPS); shared_classes.len()];
                if tgt.dur > win_len_s && !cancel.load(Ordering::Relaxed) {
                    let wsamp = (win_len_s * fs_tgt).ceil() as usize;
                    let target = (wsamp.saturating_mul(8)).max(65_536);
                    let step_rows: Vec<Option<(f64, Vec<f64>)>> = (0..TIMELINE_STEPS).into_par_iter().map(|step| {
                        if cancel.load(Ordering::Relaxed) { return None; }
                        let t0 = (tgt.dur - win_len_s) * (step as f64) / ((TIMELINE_STEPS - 1) as f64);
                        let t1 = t0 + win_len_s;
                        let mut seg = if let Some(fc) = &tgt_full {
                            slice_from_cache(fc, &tgt_idx, t0, &win_grid)
                        } else {
                            let c = tgt.src.decode_view(t0, t1, target, None, tgt_m, Some(&tgt_chain), tgt.fast.as_ref());
                            slice_from_cache(&c, &tgt_idx, t0, &win_grid)
                        };
                        if let Some(ea_raw) = &ea_tgt_raw {
                            seg = ea_raw.align_trial(&seg)?;
                        }
                        let mut cov = if let Some(xd) = &xdawn_opt {
                            xd.super_trial_cov(&seg)?
                        } else {
                            cov_lwf(&seg)?
                        };
                        if let Some(ea) = &ea_tgt_cov {
                            cov = ea.align_cov(&cov)?;
                        } else if let Some(rpa) = &rpa_tgt_cov {
                            cov = rpa.transform(&cov)?;
                        }
                        let probs = model.predict_proba(&cov)?;
                        let row: Vec<f64> = (0..shared_classes.len())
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
                if cancel.load(Ordering::Relaxed) { return; }

                let _ = tx.send(super::BciData {
                    class_names: shared_classes,
                    report,
                    timeline_t,
                    timeline_probs,
                    event_onsets,
                    oof_points,
                    n_channels: shared_names.len(),
                    ch_names: shared_names,
                    n_epochs: tgt_trials.len(),
                    min_isi_s,
                    median_interval_s,
                    rejected_bad_n,
                    xdawn_vis,
                    transfer_target_name: Some(tgt.name),
                    error: None,
                });
                ctx.request_repaint();
                return;
            }

            // ── Single-Recording Stratified / Block K-fold CV ─────────────────
            let (min_isi_s, median_interval_s) = compute_intervals(&valid_events);
            let picked_idx: Vec<usize> = src_selected.iter().map(|(i, _)| *i).collect();
            let picked_names: Vec<String> = src_selected.iter().map(|(_, n)| n.clone()).collect();

            let total_samples = (dur * fs_src).ceil() as usize;
            let full_cache = (total_samples > 0 && total_samples <= 400_000).then(|| {
                let target = (total_samples.saturating_mul(8)).max(65_536);
                src.decode_view(0.0, dur, target, None, m_slice, Some(&chain), fast.as_ref())
            });
            if cancel.load(Ordering::Relaxed) { return; }

            let trials: Vec<Vec<Vec<f64>>> = if let Some(fc) = &full_cache {
                valid_events.par_iter()
                    .map(|&(_, onset)| slice_from_cache(fc, &picked_idx, onset, &times))
                    .collect()
            } else {
                let wsamp = ((post_s - pre_s) * fs_src).ceil() as usize;
                let target = (wsamp.saturating_mul(8)).max(65_536);
                valid_events.par_iter().map(|&(_, onset)| {
                    let cache = src.decode_view(
                        onset + pre_s, onset + post_s, target, None, m_slice, Some(&chain), fast.as_ref());
                    slice_from_cache(&cache, &picked_idx, onset, &times)
                }).collect()
            };
            if cancel.load(Ordering::Relaxed) { return; }

            let labels: Vec<usize> = valid_events.iter().map(|&(ci, _)| ci).collect();
            let mut event_onsets = vec![Vec::<f64>::new(); classes.len()];
            for &(ci, onset) in &valid_events {
                event_onsets[ci].push(onset);
            }

            let Some(report) = cross_validate_with(&trials, &labels, decoder, align, n_folds, cv_scheme, Some(&cancel)) else {
                fail("Could not cross-validate — ensure ≥ 2 in-bounds trials per class with non-flat signal");
                return;
            };
            if cancel.load(Ordering::Relaxed) { return; }

            let oof_points: Vec<(f64, usize, usize, f64)> = report.oof_probs.iter().filter_map(|(i, pvec)| {
                let &(true_ci, onset) = valid_events.get(*i)?;
                let pred_ci = pvec.iter().enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map_or(true_ci, |(ci, _)| ci);
                let p_true = pvec.get(true_ci).copied().unwrap_or(0.0);
                Some((onset, true_ci, pred_ci, p_true))
            }).collect();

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
            let xdawn_vis = xdawn_opt.as_ref().map(|xd| build_xdawn_vis(xd, &classes, &picked_names, &times));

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
            let win_grid = epoch::grid(0.0, win_len_s, fs_src);
            let mut timeline_t = Vec::with_capacity(TIMELINE_STEPS);
            let mut timeline_probs = vec![Vec::<f64>::with_capacity(TIMELINE_STEPS); classes.len()];
            if dur > win_len_s && !cancel.load(Ordering::Relaxed) {
                let wsamp = (win_len_s * fs_src).ceil() as usize;
                let target = (wsamp.saturating_mul(8)).max(65_536);
                let step_rows: Vec<Option<(f64, Vec<f64>)>> = (0..TIMELINE_STEPS).into_par_iter().map(|step| {
                    if cancel.load(Ordering::Relaxed) { return None; }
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
            if cancel.load(Ordering::Relaxed) { return; }

            let _ = tx.send(super::BciData {
                class_names: classes,
                report,
                timeline_t,
                timeline_probs,
                event_onsets,
                oof_points,
                n_channels: picked_idx.len(),
                ch_names: picked_names,
                n_epochs: trials.len(),
                min_isi_s,
                median_interval_s,
                rejected_bad_n,
                xdawn_vis,
                transfer_target_name: None,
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
    /// the solver parameters (so it rebuilds when the processed data or the fit
    /// settings change, but *not* when the rejected set changes — that needs no
    /// refit).
    fn ica_key(
        &self,
        n_components: Option<usize>,
        method:       crate::ica::IcaMethod,
        mains_hz:     f64,
    ) -> super::IcaKey {
        // The fit runs on the display base (montage ∘ interp ∘ projection), so the
        // key captures that projection directly — independent of `edits.ica`, so
        // rejecting components reuses the same decomposition (no refit).  Mirrors
        // `compile_display_base`'s channel selection (keeping projection whenever
        // the montage does not replace channels, e.g. CAR / Reference / CSD).
        let montage = self.edits.montage.clone();
        let interp  = self.edits.interp.clone().filter(|s| !s.is_empty());
        let proj = if montage.as_ref().is_some_and(|m| m.replaces_channels()) {
            None
        } else {
            self.edits.channels.as_ref().map(|c| {
                c.iter().filter(|e| e.visible).map(|e| (e.src, e.name.clone())).collect()
            })
        };
        let defaults = crate::ica::fastica::IcaOpts::default();
        super::IcaKey {
            filters:      self.edits.filters.clone(),
            filter_scope: self.edits.filter_scope,
            montage, interp, proj, n_components, method,
            ch_kinds_sig: self.edits.ch_kinds_sig(),
            mains_hz_x10: (mains_hz * 10.0).round().max(0.0) as u32,
            max_iter:     defaults.max_iter,
            seed:         defaults.seed,
        }
    }

    /// Ensure a fresh ICA decomposition is built (or building) for the current
    /// processing.  Cheap no-op when the cached fit already matches; otherwise
    /// cancels any in-flight fit and spawns a background solver (FastICA or
    /// Extended Infomax) on a bounded spread sample of the scalp-EEG channels,
    /// applying a canonical internal 1.0 Hz high-pass to the fit copy (Winkler
    /// et al. 2015) whenever the active filter chain lacks one.  Precomputes
    /// centered activation previews, multi-window Welch spectra, and biophysical
    /// artifact scores so the pane is pure-draw.
    pub(crate) fn ensure_ica(
        &mut self,
        ctx:          &egui::Context,
        n_components: Option<usize>,
        method:       crate::ica::IcaMethod,
        mains_hz:     f64,
    ) {
        let Some(src) = self.decode_source() else { return };
        // Base display plan (montage ∘ interp ∘ projection) — the full display channel
        // set; compiled fresh from the specs, WITHOUT ICA cleaning.
        let names = src.channel_names().to_vec();
        let base = self.compile_display_base(&names);
        // Scope the decomposition to scalp EEG channels (fallback to all electrophys
        // only when <2 EEG channels exist).  External EOG/ECG stay out of the mixing
        // matrix and are used as reference channels for artifact classification.
        let cols = self.ica_fit_cols(&base, &names);
        let (aux_eog, aux_ecg) = self.ica_aux_ref_cols(&base, &names);
        // Normalize the requested cap against actual fitted channel count so e.g.
        // `Some(20)` on an 8-ch recording maps cleanly to `None` (all 8 channels).
        let cap = n_components.filter(|&c| c < cols.len()).map(|c| c.max(2));
        let key = self.ica_key(cap, method, mains_hz);
        if self.ica.is_current(&key) { return; }

        // Cooperatively cancel any previous in-flight ICA worker before spawning.
        if let Some(prev) = self.ica_cancel.take() {
            prev.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
        self.ica_cancel = Some(cancel.clone());

        let disp_names: Vec<String> = base.iter().map(|c| c.name.clone()).collect();
        let fit_positions: Vec<Option<[f32; 2]>> = cols.iter().map(|&c| {
            let name = &disp_names[c];
            self.electrodes.as_ref()
                .and_then(|m| m.get(&crate::topo::match_key(name)).copied())
                .or_else(|| crate::topo::lookup(name))
                .map(|e| e.pos2)
        }).collect();
        let filter_mask = self.filter_mask(&names, Some(base.as_slice()));
        let filters = key.filters.clone();
        // Canonical Winkler et al. (2015) / MNE / EEGLAB practice: ICA requires ≥1 Hz
        // high-pass stationarity.  Apply an internal 1.0 Hz zero-phase HP to the fit
        // copy (never mutating the user's filter chain) unless an enabled ≥0.8 Hz HP
        // or BP is already active.
        let has_hp = filters.iter().any(|f| f.enabled && match f.kind {
            crate::dsp::FilterKind::HighPass { cutoff_hz, .. } => cutoff_hz >= 0.8,
            crate::dsp::FilterKind::BandPass { low_hz, .. }    => low_hz >= 0.8,
            _ => false,
        });
        let need_hp = !has_hp;

        let sfreq = src.sfreq();
        let dur   = src.duration_s();
        let mut opts = crate::ica::fastica::IcaOpts::default();
        opts.n_components = cap;
        opts.method = method;

        let (tx, rx) = std::sync::mpsc::channel();
        self.ica.begin(key, rx);
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            use std::sync::atomic::Ordering;
            use rayon::prelude::*;

            /// Total seconds of signal fed to the fit (spread across the file).
            const ICA_BUDGET_S: f64 = 90.0;
            /// Length of each spread window.
            const ICA_WINDOW_S: f64 = 30.0;
            /// Contiguous window (from the start) used for the activation preview.
            const PREVIEW_S: f64 = 20.0;
            /// Upper bound on time samples fed to the ICA solver (canonical statistical
            /// density: ≥20×m² even for 32-ch EEG, while keeping fits responsive).
            const MAX_FIT_SAMPLES: usize = 24_000;

            let n = base.len();                 // full display width
            let chain   = crate::dsp::FilterChain::design(&filters, sfreq).with_mask(filter_mask);
            let hp_chain = need_hp.then(|| {
                crate::dsp::FilterChain::design(
                    &[crate::dsp::FilterSpec::new(
                        crate::dsp::FilterKind::HighPass { cutoff_hz: 1.0, order: 4 },
                    )],
                    sfreq,
                )
            });
            let m_slice = Some(base.as_slice());

            let decode_window = |t0: f64, t1: f64| -> Vec<Vec<f64>> {
                let cache = src.decode_view(t0, t1, 1 << 28, None, m_slice, Some(&chain), None);
                (0..n).map(|ci| cache.trace(ci).map(crate::data::stats::to_f64)
                                .unwrap_or_default()).collect()
            };
            let pick_cols = |full: &[Vec<f64>], idxs: &[usize]| -> Vec<Vec<f64>> {
                idxs.iter().map(|&c| full.get(c).cloned().unwrap_or_default()).collect()
            };
            let apply_hp = |rows: &mut [Vec<f64>]| {
                if let Some(hp) = hp_chain.as_ref() {
                    rows.par_iter_mut().for_each(|r| hp.apply_zero_phase_even(r));
                }
            };

            let k = cols.len();                 // fitted scalp-EEG channels
            let fit_names: Vec<String> = cols.iter().map(|&c| disp_names[c].clone()).collect();

            // Fit matrix X (k × T): decode evenly-spread windows, high-pass each window
            // independently (no seam step transients!), keep window slices for averaged
            // Welch PSDs, and concatenate for the solver.
            let windows = crate::dsp::spread_windows(dur, ICA_BUDGET_S, ICA_WINDOW_S);
            let mut fit_windows_x: Vec<Vec<Vec<f64>>> = Vec::with_capacity(windows.len());
            let mut x_concat: Vec<Vec<f64>> = vec![Vec::new(); k];
            for (t0, t1) in windows {
                if cancel.load(Ordering::Relaxed) { return; }
                let mut w = pick_cols(&decode_window(t0, t1), &cols);
                apply_hp(&mut w);
                for (ci, col) in w.iter().enumerate() {
                    if let Some(row) = x_concat.get_mut(ci) { row.extend_from_slice(col); }
                }
                fit_windows_x.push(w);
            }
            if cancel.load(Ordering::Relaxed) { return; }

            let raw_t = x_concat.first().map_or(0, Vec::len);
            let x_fit: Vec<Vec<f64>> = if raw_t > MAX_FIT_SAMPLES {
                let idx: Vec<usize> = (0..MAX_FIT_SAMPLES)
                    .map(|i| i * raw_t / MAX_FIT_SAMPLES)
                    .collect();
                x_concat.iter().map(|row| idx.iter().map(|&j| row[j]).collect()).collect()
            } else {
                x_concat
            };
            let n_fit_samples = x_fit.first().map_or(0, Vec::len);

            // Fit; on failure (too few channels / rank-deficient) send an empty
            // model so the pane can report it instead of spinning.
            let empty = super::IcaData {
                model: std::sync::Arc::new(crate::ica::IcaModel {
                    unmixing: Vec::new(), mixing: Vec::new(), mean: Vec::new(),
                    names: Vec::new(), display: Vec::new(), cols: Vec::new(),
                }),
                times: Vec::new(), activations: Vec::new(), spectra: Vec::new(),
                var_explained: Vec::new(), scores: Vec::new(),
                method, hp_applied: need_hp, converged: false, n_iter: 0,
                pca_rank: 0, pca_var_frac: 0.0, n_fit_samples,
            };
            let Some(f) = crate::ica::fastica::fit_with_cancel(&x_fit, opts, Some(&cancel)) else {
                if cancel.load(Ordering::Relaxed) { return; }
                let _ = tx.send(empty);
                ctx.request_repaint();
                return;
            };
            if cancel.load(Ordering::Relaxed) { return; }
            let m = f.unmixing.len();

            // Order components descending by scalp variance explained (‖A[:,i]‖²),
            // normalized by true total EEG variance (not just the retained PCA subspace).
            let raw_energy: Vec<f64> = (0..m).map(|i| {
                (0..k).map(|ch| f.mixing[ch][i].powi(2)).sum()
            }).collect();
            let mut order: Vec<usize> = (0..m).collect();
            order.sort_by(|&a, &b| raw_energy[b].total_cmp(&raw_energy[a]));

            let unmixing: Vec<Vec<f64>> = order.iter().map(|&i| f.unmixing[i].clone()).collect();
            let mixing: Vec<Vec<f64>> = (0..k).map(|ch| {
                order.iter().map(|&i| f.mixing[ch][i]).collect()
            }).collect();
            let denom = f.total_var.max(raw_energy.iter().sum::<f64>()).max(1e-12);
            let var_explained: Vec<f64> = order.iter().map(|&i| raw_energy[i] / denom).collect();

            let model = std::sync::Arc::new(crate::ica::IcaModel {
                unmixing, mixing, mean: f.mean,
                names: fit_names, display: disp_names, cols: cols.clone(),
            });

            // Contiguous preview window → centered per-component activations U·(x − μ)
            // and external EOG/ECG reference traces (same 1 Hz HP if applied to fit).
            let full_prev = decode_window(0.0, PREVIEW_S.min(dur));
            let mut preview = pick_cols(&full_prev, &cols);
            apply_hp(&mut preview);
            let mut eog_refs = pick_cols(&full_prev, &aux_eog);
            apply_hp(&mut eog_refs);
            let mut ecg_refs = pick_cols(&full_prev, &aux_ecg);
            apply_hp(&mut ecg_refs);

            let tp = preview.first().map_or(0, Vec::len);
            let times: Vec<f64> = (0..tp).map(|s| s as f64 / sfreq as f64).collect();
            let activations: Vec<Vec<f64>> = (0..m).into_par_iter().map(|i| {
                let u = &model.unmixing[i];
                (0..tp).map(|t| {
                    (0..k).map(|j| u[j] * (preview[j][t] - model.mean[j])).sum()
                }).collect()
            }).collect();

            // Multi-window averaged Welch PSD across all decoded fit windows so spectra
            // reflect the full fit budget with low variance.
            let win_min_len = fit_windows_x.iter()
                .filter_map(|w| w.first().map(Vec::len))
                .min()
                .unwrap_or(0);
            let nperseg = crate::dsp::default_nperseg(win_min_len);
            let spectra: Vec<crate::dsp::Psd> = (0..m).into_par_iter().map(|i| {
                if nperseg > 0 && !fit_windows_x.is_empty() {
                    let u = &model.unmixing[i];
                    let mut avg_psd: Vec<f64> = Vec::new();
                    let mut freqs: Vec<f64> = Vec::new();
                    let mut count = 0usize;
                    for w in &fit_windows_x {
                        let tw = w.first().map_or(0, Vec::len);
                        if tw < nperseg { continue; }
                        let act_w: Vec<f64> = (0..tw).map(|t| {
                            (0..k).map(|j| u[j] * (w[j][t] - model.mean[j])).sum()
                        }).collect();
                        let p = crate::dsp::welch(&act_w, sfreq as f64, nperseg, nperseg / 2);
                        if count == 0 {
                            freqs = p.freqs;
                            avg_psd = p.psd;
                        } else if p.psd.len() == avg_psd.len() {
                            for (a, b) in avg_psd.iter_mut().zip(&p.psd) { *a += *b; }
                        }
                        count += 1;
                    }
                    if count > 0 {
                        let inv = 1.0 / count as f64;
                        for v in &mut avg_psd { *v *= inv; }
                        return crate::dsp::Psd { freqs, psd: avg_psd };
                    }
                }
                let np = crate::dsp::default_nperseg(tp);
                if np > 0 { crate::dsp::welch(&activations[i], sfreq as f64, np, np / 2) }
                else { crate::dsp::Psd { freqs: Vec::new(), psd: Vec::new() } }
            }).collect();

            let scores = crate::ica::classify::classify_components(
                &model, &activations, &spectra, &fit_positions, &eog_refs, &ecg_refs, mains_hz,
            );
            if cancel.load(Ordering::Relaxed) { return; }

            let _ = tx.send(super::IcaData {
                model,
                times,
                activations,
                spectra,
                var_explained,
                scores,
                method,
                hp_applied: need_hp,
                converged: f.converged,
                n_iter: f.n_iter,
                pca_rank: f.pca_rank,
                pca_var_frac: f.pca_var_frac,
                n_fit_samples,
            });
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
    pub(crate) fn ensure_asr(&mut self, ctx: &egui::Context) -> bool {
        // A live stream is unbounded, so it can't be materialized whole — it runs the
        // online ASR finalizer instead (ZapLine-plus applies to finite recordings).
        if self.is_live() { return self.ensure_live_asr(); }
        let Some(src) = self.source.clone() else { return false };
        let want_asr = self.edits.asr.filter(|s| !s.is_empty());
        let want_zap = self.edits.zapline.filter(|s| !s.is_empty());
        let want_any = want_asr.is_some() || want_zap.is_some();
        let kinds_sig = self.edits.ch_kinds_sig();
        let mut bad_sig: Vec<usize> = self.edits.interp.as_ref()
            .map(|s| s.bad.clone()).unwrap_or_default();
        bad_sig.sort_unstable();
        bad_sig.dedup();
        let building = self.asr_rx.is_some();
        // Nothing to do: the current buffer/job already matches, or both are off.
        if self.asr_for == want_asr
            && self.zapline_for == want_zap
            && (!want_any || (self.clean_kinds_for == kinds_sig && self.clean_bad_for == bad_sig))
            && (self.asr_clean.is_some() || self.asr_report.is_some() || building || !want_any)
        {
            return false;
        }

        // Spec changed: cancel any in-flight worker cooperatively, revert to original,
        // and rebuild if either ASR or ZapLine is enabled.
        if let Some(c) = self.asr_cancel.take() {
            c.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        self.asr_for         = want_asr;
        self.zapline_for     = want_zap;
        self.clean_kinds_for = kinds_sig;
        self.clean_bad_for   = bad_sig.clone();
        self.asr_clean       = None;
        self.asr_source      = None;
        self.asr_report      = None;
        self.zapline_report  = None;
        self.asr_rx          = None;
        self.invalidate_asr_dependents();

        if want_any {
            let sfreq = src.sfreq();
            let dur   = src.duration_s();
            // Scope both ZapLine-plus and ASR to good scalp-EEG channels only:
            // exclude non-EEG modalities AND flagged bad channels (which are
            // spline-interpolated downstream from the cleaned good channels).
            let all_eeg = self.eeg_channel_indices(src.channel_names());
            let good_eeg: Vec<usize> = all_eeg.iter().copied()
                .filter(|i| !bad_sig.contains(i))
                .collect();
            let n_excluded_bad = all_eeg.len().saturating_sub(good_eeg.len());
            let n_excluded_other = src.channel_names().len().saturating_sub(all_eeg.len());

            self.asr_progress.store(0, std::sync::atomic::Ordering::Relaxed);
            let progress = self.asr_progress.clone();
            let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
            self.asr_cancel = Some(cancel.clone());
            let (tx, rx) = std::sync::mpsc::channel();
            self.asr_rx = Some(rx);
            let ctx_bg = ctx.clone();

            std::thread::spawn(move || {
                use std::sync::atomic::Ordering;
                let fs = sfreq as f64;
                let names = src.channel_names().to_vec();
                let total = src.n_samples();
                let wake = || ctx_bg.request_repaint();

                let calib_mode = |spec: super::edits::AsrSpec| -> crate::app::batch::AsrCalibMode {
                    if spec.calib_start_s.is_some() {
                        let (cal_start, cal_end) = spec.calib_range(dur);
                        let a = ((cal_start * fs) as usize).min(total);
                        let b = ((cal_end   * fs) as usize).clamp(a, total);
                        crate::app::batch::AsrCalibMode::Manual { start: a, end: b }
                    } else {
                        crate::app::batch::AsrCalibMode::AutoClean
                    }
                };

                // Order (Klug & Kloosterman 2022): ZapLine-plus BEFORE ASR when both are
                // enabled, so stationary mains harmonics do not pollute ASR covariances.
                let (channels, asr_report, zap_report) = match (want_zap, want_asr) {
                    (Some(z), Some(spec)) => {
                        let mut ch = src.read_raw(0, total);
                        if cancel.load(Ordering::Relaxed) { return; }
                        progress.store(5, Ordering::Relaxed);
                        wake();
                        let zrep = crate::app::batch::zapline_clean_scoped(&mut ch, &good_eeg, fs, z, None);
                        if cancel.load(Ordering::Relaxed) { return; }
                        progress.store(30, Ordering::Relaxed);
                        wake();
                        let Some((cleaned, arep)) = crate::app::batch::asr_clean_in_memory(
                            ch, &good_eeg, n_excluded_bad, n_excluded_other,
                            calib_mode(spec), fs, spec.cutoff, spec.metric,
                            crate::asr::AsrParams::default(),
                            Some(&progress), (30, 100), Some(&cancel), Some(&wake),
                        ) else { return; };
                        (cleaned, Some(arep), zrep)
                    }
                    (Some(z), None) => {
                        let mut ch = src.read_raw(0, total);
                        if cancel.load(Ordering::Relaxed) { return; }
                        let zrep = crate::app::batch::zapline_clean_scoped(&mut ch, &good_eeg, fs, z, Some(&progress));
                        if cancel.load(Ordering::Relaxed) { return; }
                        progress.store(100, Ordering::Relaxed);
                        (ch, None, zrep)
                    }
                    (None, Some(spec)) => {
                        let Some((cleaned, arep)) = crate::app::batch::asr_clean_scoped(
                            &src, &good_eeg, n_excluded_bad, n_excluded_other,
                            calib_mode(spec), fs, spec.cutoff, spec.metric,
                            crate::asr::AsrParams::default(),
                            Some(&progress), (0, 100), Some(&cancel), Some(&wake),
                        ) else { return; };
                        (cleaned, Some(arep), None)
                    }
                    (None, None) => return,
                };

                if cancel.load(Ordering::Relaxed) { return; }
                progress.store(100, Ordering::Relaxed);
                let _ = tx.send((
                    std::sync::Arc::new(crate::asr::AsrClean {
                        channels, names, sfreq, duration_s: dur,
                    }),
                    asr_report,
                    zap_report,
                ));
                ctx_bg.request_repaint();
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
        let bad: &[usize] = self.edits.interp.as_ref().map(|s| s.bad.as_slice()).unwrap_or(&[]);
        let eeg: Vec<usize> = self.eeg_channel_indices(src.channel_names())
            .into_iter().filter(|i| !bad.contains(i)).collect();
        if eeg.len() < 2 {
            return Err("need at least 2 good scalp-EEG channels to clean".into());
        }
        let n_eeg = eeg.len();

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
            delay:   crate::asr::live_delay_for(fs, crate::asr::AsrParams::default(), n_eeg),
            for_kinds: self.edits.ch_kinds_sig(),
            for_bad:   bad.to_vec(),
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
        // Channel kinds or bad-channel exclusions changed while cleaning → the scalp-EEG subset
        // the model was fitted over may no longer be the same set, and its dimension is baked
        // into the fit, so unlike a cutoff tweak this cannot be hot-swapped.  Drop to raw and
        // let the user re-bracket.
        let cur_bad: &[usize] = self.edits.interp.as_ref().map(|s| s.bad.as_slice()).unwrap_or(&[]);
        if self.asr_live.as_ref().is_some_and(|la| {
            la.for_kinds != self.edits.ch_kinds_sig() || la.for_bad.as_slice() != cur_bad
        }) {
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
            Ok((clean, asr_report, zap_report)) => {
                // Only install the cleaned overlay if ZapLine ran OR ASR actually
                // calibrated — never paint a bogus "ASR cleaned" overlay on failed calibration.
                let has_clean = zap_report.is_some()
                    || asr_report.as_ref().is_some_and(|r| r.calibrated);
                if has_clean {
                    self.asr_source = Some(Arc::new(crate::io::mem::MemSource::new(clean.clone())));
                    self.asr_clean  = Some(clean);
                } else {
                    self.asr_source = None;
                    self.asr_clean  = None;
                }
                self.asr_report     = asr_report;
                self.zapline_report = zap_report;
                self.asr_rx         = None;
                self.asr_cancel     = None;
                self.invalidate_asr_dependents();
                ctx.request_repaint();
                true
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {
                ctx.request_repaint_after(std::time::Duration::from_millis(80));
                false
            }
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                self.asr_rx     = None;
                self.asr_cancel = None;
                false
            }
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
        if let Some(c) = self.spectrum_cancel.take() {
            c.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        self.spectrum.invalidate();
        if let Some(c) = self.topo_psd_cancel.take() {
            c.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        self.topo_psd.invalidate();
        if let Some(c) = self.spectrogram_cancel.take() {
            c.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        self.spectrogram.invalidate();
        if let Some(c) = self.erp_cancel.take() {
            c.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        self.erp.invalidate();
        if let Some(c) = self.ica_cancel.take() {
            c.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        self.ica.invalidate();
        if let Some(c) = self.bci_cancel.take() {
            c.store(true, std::sync::atomic::Ordering::Relaxed);
        }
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
                self.error          = Some(e);
                self.loading        = None;
                self.loading_status = None;
            }
            Some(Err(std::sync::mpsc::TryRecvError::Disconnected)) => {
                self.loading        = None;
                self.loading_status = None;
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
        self.loading        = None;
        self.loading_status = None;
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
        // Snapshot the reference window `[a, b)` once into an owned buffer (capped to the
        // trailing 120 s) so subsequent `AsrCmd::Refit` cutoff / metric hot-swaps never fail
        // after the 300 s `LiveRing` rolls over.  Only the `eeg` rows reach `calibrate`, so
        // the burst covariance models brain artifact rather than non-EEG channels.
        let max_cal = (120.0 * fs).round().max(fs) as usize;
        let cal_a = calib.1.saturating_sub(max_cal).max(calib.0);
        let all_cal = src.read_raw(cal_a, calib.1);
        let cal_buf: Vec<Vec<f64>> = eeg.iter()
            .map(|&c| all_cal[c].iter().map(|&v| v as f64).collect())
            .collect();
        let fit = |cutoff: f64, metric: crate::asr::AsrMetric| -> Option<crate::asr::AsrState> {
            crate::asr::calibrate_with_metric(&cal_buf, fs, cutoff, metric)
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
                            "re-fit failed — the reference window is too flat".into()));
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

#[cfg(test)]
mod crop_remap_tests {
    use super::*;

    #[test]
    fn remap_annotations_clips_spanning_duration_across_single_and_multi_regions() {
        let anns = vec![
            Annotation { onset_s: 10.0, duration_s: 30.0, text: "Sleep stage N2".into() },
            Annotation { onset_s: 25.0, duration_s: 0.0,  text: "Spindle".into() },
            Annotation { onset_s: 55.0, duration_s: 0.0,  text: "Outside".into() },
        ];
        // Two disjoint regions: [20, 30] and [35, 50] both intersect [10, 40].
        let remapped = remap_annotations_at_rate(&anns, &[(20.0, 30.0), (35.0, 50.0)], Some(200.0));
        assert_eq!(remapped.len(), 3, "expected 2 clipped stage slices + 1 spindle: {remapped:?}");
        assert_eq!(remapped[0].text, "Sleep stage N2");
        assert!((remapped[0].onset_s - 0.0).abs() < 1e-9);
        assert!((remapped[0].duration_s - 10.0).abs() < 1e-9);
        assert_eq!(remapped[1].text, "Spindle");
        assert!((remapped[1].onset_s - 5.0).abs() < 1e-9);
        assert_eq!(remapped[2].text, "Sleep stage N2");
        assert!((remapped[2].onset_s - 10.0).abs() < 1e-9);
        assert!((remapped[2].duration_s - 5.0).abs() < 1e-9);
    }
}
