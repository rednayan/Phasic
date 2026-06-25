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
    /// record it in the recent list, and focus the first newly-opened file.
    pub(crate) fn open_paths(&mut self, paths: Vec<PathBuf>) {
        if paths.is_empty() {
            return;
        }
        let first_new = self.documents.len();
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
            self.documents.push(Document::loading(file_name, rx));
        }

        self.active    = first_new;
        self.show_info = false;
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

    /// Close document `i`, keeping `active` pointing at a sensible neighbour.
    pub(crate) fn close_document(&mut self, i: usize) {
        if i >= self.documents.len() {
            return;
        }
        self.documents.remove(i);
        if self.active > i {
            self.active -= 1;
        } else if self.active >= self.documents.len() {
            self.active = self.documents.len().saturating_sub(1);
        }
    }

    /// Move document `from` to insertion index `to` (in the pre-move list),
    /// keeping `active` on the same file.
    pub(crate) fn move_document(&mut self, from: usize, to: usize) {
        let len = self.documents.len();
        if from >= len {
            return;
        }
        let insert = (if to > from { to - 1 } else { to }).min(len - 1);
        if insert == from {
            return;
        }
        let was_active = self.active;
        let doc = self.documents.remove(from);
        self.documents.insert(insert, doc);

        // Re-point `active` at the document it referred to before the move.
        self.active = if was_active == from {
            insert
        } else {
            let mut p = if was_active > from { was_active - 1 } else { was_active };
            if p >= insert { p += 1; }
            p
        };
    }
}

impl Document {
    /// Receive a finished background window decode and swap it in.
    pub(crate) fn poll_window_decode(&mut self, ctx: &egui::Context) {
        let Some(rx) = self.decode_rx.as_ref() else { return };
        match rx.try_recv() {
            Ok((cache, ws, we)) => {
                self.cache          = Some(Arc::new(cache));
                self.decoded_window = (ws, we);
                self.decode_rx      = None;
                self.pending_window = None;
                ctx.request_repaint();
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => ctx.request_repaint(),
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                self.decode_rx      = None;
                self.pending_window = None;
            }
        }
    }

    /// Ensure `cache` holds a window appropriate for the current view, decoding
    /// (sync or async) when the existing one no longer covers it densely enough.
    pub(crate) fn update_window(&mut self, src: &Arc<dyn crate::io::SignalSource>) {
        let dur = src.duration_s();
        if dur <= 0.0 { return; }

        // Match the clamping that view normalization applies later this frame.
        let view_w   = self.view_width.clamp(dur * 1e-4, dur);
        let view_x0  = self.view_x0.clamp(0.0, (dur - view_w).max(0.0));
        let view_end = (view_x0 + view_w).min(dur);

        // A window is adequate when it spatially covers the view AND is still
        // fine-grained enough — re-decode once the user zooms in past ~2.5×.
        let adequate = |(ws, we): (f64, f64)| -> bool {
            ws.is_finite()
                && view_x0 >= ws
                && view_end <= we
                && view_w >= (we - ws) * 0.4
        };

        if adequate(self.decoded_window) { return; }
        if self.pending_window.is_some_and(adequate) { return; }

        // Decode the view plus a 50% margin each side (so small pans are free).
        let margin = view_w * 0.5;
        let ws = (view_x0  - margin).max(0.0);
        let we = (view_end + margin).min(dur);

        // Near-full view: the overview already has the right resolution.  If it
        // isn't built yet, keep whatever is on screen — it will arrive shortly.
        if we - ws >= dur * 0.98 {
            if let Some(ov) = self.overview.clone() {
                self.cache          = Some(ov);
                self.decoded_window = (0.0, dur);
                self.decode_rx      = None;
                self.pending_window = None;
            }
            return;
        }

        // Canonical vertical scale: fixed by the first decoded window (or the
        // overview if it landed first) so baselines never shift between windows.
        let row_h = self.row_height.or_else(|| self.overview.as_deref().map(|o| o.row_height_uv));

        if src.window_bytes(ws, we) <= super::SYNC_BYTES {
            let cache = src.decode_view(ws, we, super::TARGET_POINTS, row_h);
            self.row_height.get_or_insert(cache.row_height_uv);
            self.cache          = Some(Arc::new(cache));
            self.decoded_window = (ws, we);
            self.decode_rx      = None;
            self.pending_window = None;
        } else {
            // While the overview is still building, don't launch a competing
            // near-full decode — just wait for it.  It covers wide views and
            // lands within ~2 s; spawning here would only slow it down.
            if self.overview_rx.is_some() { return; }

            // Keep the overview (if any) on screen while the larger window decodes.
            if let Some(ov) = self.overview.clone() {
                self.cache          = Some(ov);
                self.decoded_window = (0.0, dur);
            }
            let src = Arc::clone(src);
            let (tx, rx) = std::sync::mpsc::channel();
            self.decode_rx      = Some(rx); // drops old rx → cancels stale decode
            self.pending_window = Some((ws, we));
            std::thread::spawn(move || {
                let cache = src.decode_view(ws, we, super::TARGET_POINTS, row_h);
                let _ = tx.send((cache, ws, we));
            });
        }
    }

    /// Kick off the whole-file overview build once the first window has fixed
    /// the canonical scale.  Runs once per file, on a background thread.
    pub(crate) fn ensure_overview(&mut self, src: &Arc<dyn crate::io::SignalSource>) {
        if self.overview.is_some() || self.overview_rx.is_some() { return; }
        let Some(row_h) = self.row_height else { return }; // wait for first window
        let src = Arc::clone(src);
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
    pub(crate) fn ensure_annotations(&mut self, src: &Arc<dyn crate::io::SignalSource>) {
        if self.annotations_done || self.annotations_rx.is_some() { return; }
        let src = Arc::clone(src);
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
                // Cache stays None — update_window decodes the first window
                // synchronously this same frame, then ensure_overview kicks off
                // the background overview build.
                self.info = Some(crate::ui::FileInfo {
                    name:       self.file_name.clone().unwrap_or_default(),
                    format:     source.format(),
                    start_time: source.start_time(),
                    size_bytes: source.file_size(),
                });
                self.view_width     = source.duration_s().min(30.0);
                self.source         = Some(Arc::from(source));
                self.decoded_window = (f64::INFINITY, f64::INFINITY);
                self.loading        = None;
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
