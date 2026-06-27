use std::path::{Path, PathBuf};
use std::sync::Arc;
use eframe::egui;
use super::{Document, LoadMsg};

/// Most-recent-files list cap.
const RECENT_MAX: usize = 10;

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

    /// Close a file: remove the document and every pane showing it.
    pub(crate) fn close_document(&mut self, id: super::DocId) {
        let panes: Vec<egui_tiles::TileId> = self.tree.tiles.iter()
            .filter_map(|(tid, tile)| match tile {
                egui_tiles::Tile::Pane(v) if v.doc == id => Some(*tid),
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
        let Some(row_h) = self.row_height else { return }; // wait for first window
        let Some(src) = self.source.clone() else { return };
        let dur = src.duration_s();
        let (tx, rx) = std::sync::mpsc::channel();
        self.overview_rx = Some(rx);
        std::thread::spawn(move || {
            let cache = src.decode_view(0.0, dur, super::TARGET_POINTS, Some(row_h));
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
