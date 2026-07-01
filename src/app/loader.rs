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
            .set_title("Open EEG files")
            .add_filter("EEG files", &["bdf", "csv"])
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
            self.add_recent(&path);
            let file_name = path.file_name().and_then(|n| n.to_str()).map(|s| s.to_string());
            let (tx, rx) = std::sync::mpsc::channel::<Result<LoadMsg, String>>();
            std::thread::spawn(move || {
                // Open/parse the source; the overview is built in the background
                // afterwards so the first window can paint immediately (BDF opens
                // in ~ms; CSV must finish its parallel parse first).
                type Src = Box<dyn crate::io::SignalSource>;
                let result: Result<Src, String> = match path.extension().and_then(|e| e.to_str()) {
                    Some("bdf") => crate::io::bdf::BdfReader::open(&path)
                        .map(|r| Box::new(r) as Src)
                        .map_err(|e| e.to_string()),
                    Some("csv") => crate::io::csv::read_csv(&path)
                        .map(|d| Box::new(d) as Src)
                        .map_err(|e| e.to_string()),
                    _ => Err("Unsupported file type. Please choose a .bdf or .csv file.".to_string()),
                };
                let _ = tx.send(result.map(LoadMsg::Loaded));
            });
            let id = self.next_doc_id;
            self.next_doc_id += 1;
            self.documents.push(Document::loading(id, file_name, rx));
            self.add_pane(id); // creates + focuses a pane
            first_focus.get_or_insert(self.focused);
        }
        self.focused = first_focus.flatten();
        self.show_info = false;
    }

    /// Open any `.bdf` / `.csv` files dropped onto the window.
    pub(crate) fn handle_dropped_files(&mut self, ctx: &egui::Context) {
        let dropped: Vec<PathBuf> = ctx.input(|i| {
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

    /// Load persisted UI state (recent files + sidebar) at startup.
    pub(crate) fn load_persisted(&mut self, storage: &dyn eframe::Storage) {
        if let Some(saved) = storage.get_string(super::RECENT_KEY) {
            self.recent = saved
                .lines()
                .filter(|l| !l.is_empty())
                .map(PathBuf::from)
                .take(RECENT_MAX)
                .collect();
        }
        if let Some(v) = storage.get_string(super::SIDEBAR_KEY) {
            self.sidebar_collapsed = v == "1";
        }
    }

    /// Serialise the recent-files list for persistence.
    pub(crate) fn recent_blob(&self) -> String {
        self.recent
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Promote `path` to the front of the recent list (deduped, capped).
    fn add_recent(&mut self, path: &Path) {
        self.recent.retain(|p| p != path);
        self.recent.insert(0, path.to_path_buf());
        self.recent.truncate(RECENT_MAX);
    }

    /// Begin an export of the focused document.  The mode follows the crop
    /// panel's export option (`export_per_region`); with no crop regions both
    /// modes collapse to a single full-file export.
    pub(crate) fn request_export(&mut self) {
        if self.saving.is_some() { return; }
        let mode = if self.export_per_region {
            super::ExportMode::PerRegion
        } else {
            super::ExportMode::Single
        };
        self.do_export(mode);
    }

    /// Run the export (format defaults to the source format).  Reads full-res
    /// signal + edits off-thread and writes one file (`Single`: full, or all crop
    /// regions concatenated) or one file per crop region (`PerRegion`).
    pub(crate) fn do_export(&mut self, mode: super::ExportMode) {
        if self.saving.is_some() { return; }
        let Some(doc) = self.focused_doc() else { return };
        let Some(source) = doc.source.clone() else { return };
        let id = doc.id;
        let ext = if source.format() == "BDF" { "bdf" } else { "csv" };
        let default_name = doc.file_name.clone().unwrap_or_else(|| format!("export.{ext}"));
        let annotations = doc.edits.annotations_io();
        let filters = doc.edits.filters.clone();
        let preprocess = doc.edits.preprocess;
        // Compile the montage now (needs the source channel names); when active it
        // owns the channel set, so the hide/reorder/rename projection is skipped.
        let montage = doc.edits.montage.as_ref()
            .map(|spec| spec.compile(source.channel_names()));
        let proj: Option<Vec<(usize, String)>> = if montage.is_some() {
            None
        } else {
            doc.edits.channels.as_ref().map(|c|
                c.iter().filter(|e| e.visible).map(|e| (e.src, e.name.clone())).collect())
        };
        // Crop regions with names (for per-region filenames).
        let regions: Vec<(f64, f64, String)> = doc.edits.crops.iter()
            .map(|c| (c.start_s, c.end_s, c.name.clone())).collect();

        let Some(path) = rfd::FileDialog::new()
            .set_title("Export to a new file")
            .set_file_name(&default_name)
            .add_filter(source.format(), &[ext])
            .save_file()
        else {
            return;
        };

        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let mut data = source.export();
            // Re-derive channels (montage) first, then filter — both before any
            // crop/projection so processing never crosses a crop seam and matches
            // the on-screen (zero-phase) view.  Montage and filter commute, so the
            // order between them is immaterial; montage first is cheaper.
            if let Some(m) = &montage { data.apply_montage(m); }
            let chain = crate::dsp::FilterChain::design(&filters, source.sfreq());
            data.apply_filter(&chain);
            // Preprocessing on the full signal (before crop/projection so it never
            // crosses a seam): resample first — its anti-alias low-pass composes
            // with the filter above — then robust-normalize, matching the DANCE
            // minimal protocol.
            if let Some(hz) = preprocess.resample_hz { data.resample(hz); }
            if preprocess.normalize { data.normalize_robust(16.0); }
            if let Some(p) = proj { data = data.project_channels(&p); }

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
        self.saving = Some((id, rx));
    }

    /// Poll the in-flight export; on success, clear the document's dirty flag.
    pub(crate) fn poll_save(&mut self, ctx: &eframe::egui::Context) {
        let Some((id, rx)) = self.saving.as_ref() else { return };
        match rx.try_recv() {
            Ok(result) => {
                let id = *id;
                match result {
                    Ok(()) => {
                        if let Some(d) = self.documents.iter_mut().find(|d| d.id == id) {
                            d.dirty = false;
                        }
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

impl Document {
    /// Kick off the whole-file overview build once the first window has fixed
    /// the canonical scale.  Runs once per file, on a background thread.
    pub(crate) fn ensure_overview(&mut self) {
        if self.overview.is_some() || self.overview_rx.is_some() { return; }
        let Some(src) = self.source.clone() else { return };
        // Reuse the canonical scale once a window has set it; otherwise let the
        // build derive its own (and adopt it in `poll_overview`).  Deriving here
        // lets the overview bootstrap even when `row_height` was just cleared by
        // a filter change at full zoom-out.
        let row_h = self.row_height;
        let dur = src.duration_s();
        let chain = self.chain.clone();
        let montage = self.montage.clone();
        let fast = self.montage_fast.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        self.overview_rx = Some(rx);
        std::thread::spawn(move || {
            let m = montage.as_deref().map(Vec::as_slice);
            let cache = src.decode_view(0.0, dur, super::TARGET_POINTS, row_h, m, chain.as_deref(), fast.as_ref());
            let _ = tx.send(cache);
        });
    }

    /// Parse the file's annotations once, off-thread (BDF scans the whole
    /// annotation channel; CSV returns its already-parsed markers).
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
            Ok(cache) => {
                // Adopt the overview's scale as canonical if no window has set
                // one yet (e.g. right after a filter change at full zoom-out).
                self.row_height.get_or_insert(cache.row_height_uv);
                self.overview    = Some(Arc::new(cache));
                self.overview_rx = None;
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
            Some(Ok(Ok(LoadMsg::Loaded(source)))) => {
                // The view's first `update_window` decodes the first window this
                // same frame and fits its width; `ensure_overview` then kicks off
                // the background overview build.
                self.info = Some(crate::ui::FileInfo {
                    name:       self.file_name.clone().unwrap_or_default(),
                    format:     source.format(),
                    start_time: source.start_time(),
                    size_bytes: source.file_size(),
                });
                self.source  = Some(Arc::from(source));
                self.loading = None;
                ctx.request_repaint();
            }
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
}
