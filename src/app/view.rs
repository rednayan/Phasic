use std::sync::Arc;
use eframe::egui;
use crate::data::PlotCache;
use super::Document;

/// A finished background window decode: the cleaned cache, an optional dimmed
/// "original" (ASR-off) ghost cache for the same window, and the window `(start,
/// end)` it covers.
type WindowDecode = (PlotCache, Option<PlotCache>, f64, f64);

/// A viewport onto a `Document`: its own zoom / pan / amplitude / channel scroll
/// plus the detail-window decode pipeline that feeds it.  Multiple `PlotView`s
/// can target the same document at different viewports (each decodes its own
/// window); document-level data (source, overview, row scale, edits) is shared.
pub(crate) struct PlotView {
    /// The document this view renders.
    pub(crate) doc:            super::DocId,
    /// Cache currently drawn — an adaptively-decoded window or the shared overview.
    pub(crate) cache:          Option<Arc<PlotCache>>,
    /// Dimmed "original" (ASR-off) cache for the same window, drawn under `cache`
    /// when ASR cleaning is active; `None` when ASR is inactive or at full zoom-out
    /// (no separate original overview exists).  Same window/montage/scale as `cache`.
    pub(crate) ghost:          Option<Arc<PlotCache>>,
    /// Time window currently rendered in `cache` (its decoded extent).
    pub(crate) decoded_window: (f64, f64),
    /// In-flight async window decode.
    pub(crate) decode_rx:      Option<std::sync::mpsc::Receiver<WindowDecode>>,
    /// Window the in-flight decode covers (avoids redundant spawns).
    pub(crate) pending_window: Option<(f64, f64)>,
    /// Whether the initial view width has been fitted to the file duration.
    pub(crate) initialized:    bool,
    // ── Viewport ──────────────────────────────────────────────────────────────
    pub(crate) ch_scroll:      usize,
    pub(crate) ch_scroll_f:    f64,
    pub(crate) view_x0:        f64,
    pub(crate) view_width:     f64,
    pub(crate) amplitude:      f64,
    /// Time (s) last under the pointer while hovering this plot, or `None` when
    /// not hovered.  A topomap of the same document samples at this time.
    pub(crate) hover_time:     Option<f64>,
}

impl PlotView {
    /// A fresh viewport onto `doc`, fitted to the file on first decode.
    pub(crate) fn new(doc: super::DocId) -> Self {
        Self {
            doc,
            cache:          None,
            ghost:          None,
            decoded_window: (f64::INFINITY, f64::INFINITY),
            decode_rx:      None,
            pending_window: None,
            initialized:    false,
            ch_scroll:      0,
            ch_scroll_f:    0.0,
            view_x0:        0.0,
            view_width:     1.0,
            amplitude:      1.0,
            hover_time:     None,
        }
    }
}

impl PlotView {
    /// Receive a finished background window decode and swap it in.  Returns the
    /// landed cache's row height (if one arrived) so the caller can fix the
    /// document's canonical vertical scale — needed when the *first* decode is
    /// async (the sync path sets it inline; an async first paint can't).
    pub(crate) fn poll_window_decode(&mut self, ctx: &egui::Context) -> Option<f64> {
        let rx = self.decode_rx.as_ref()?;
        match rx.try_recv() {
            Ok((cache, ghost, ws, we)) => {
                let row_h = cache.row_height_uv;
                self.cache          = Some(Arc::new(cache));
                self.ghost          = ghost.map(Arc::new);
                self.decoded_window = (ws, we);
                self.decode_rx      = None;
                self.pending_window = None;
                ctx.request_repaint();
                Some(row_h)
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => { ctx.request_repaint(); None }
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                self.decode_rx      = None;
                self.pending_window = None;
                None
            }
        }
    }

    /// Ensure `cache` holds a window appropriate for this view's viewport,
    /// decoding (sync or async) when the existing one no longer covers it
    /// densely enough.  Shared document state (overview, canonical row scale) is
    /// read/updated through `doc`.
    pub(crate) fn update_window(&mut self, doc: &mut Document) {
        let Some(src) = doc.decode_source() else { return };
        let dur = src.duration_s();
        if dur <= 0.0 { return; }

        // On first sight of the loaded file, fit the view to a default window.
        if !self.initialized {
            self.view_width = dur.min(30.0);
            self.initialized = true;
        }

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
            if let Some(ov) = doc.overview.clone() {
                self.cache          = Some(ov);
                // Dimmed original overview under the cleaned one while ASR is active.
                self.ghost          = doc.overview_orig.clone();
                self.decoded_window = (0.0, dur);
                self.decode_rx      = None;
                self.pending_window = None;
            }
            return;
        }

        // Canonical vertical scale: fixed by the first decoded window (or the
        // overview if it landed first) so baselines never shift between windows.
        let row_h = doc.row_height.or_else(|| doc.overview.as_deref().map(|o| o.row_height_uv));

        let small = src.window_bytes(ws, we) <= super::SYNC_BYTES;

        // Decode synchronously on first paint (nothing on screen yet — the user
        // is waiting for the plot, so block briefly and show it instantly) or
        // when the window is small (a sub-frame decode).  Only larger windows
        // while a cache is already up go async, keeping scrolling smooth.
        //
        // The trade: a *cold* first open of a big file blocks the render thread
        // on first-touch page faults (can be seconds) instead of showing a live
        // "Loading…".  That's accepted here in favour of instant paint on the
        // common warm path; the once-per-file cold case is disk-bound anyway.
        if small || self.cache.is_none() {
            let montage = doc.montage.as_deref().map(Vec::as_slice);
            let fast = doc.montage_fast.as_ref();
            let cache = src.decode_view(ws, we, super::TARGET_POINTS, row_h, montage, doc.chain.as_deref(), fast);
            let rh = cache.row_height_uv;
            doc.row_height.get_or_insert(rh);
            // Original (ASR-off) ghost for the same window/montage/scale, decoded
            // from the file source only while ASR cleaning is active.
            self.ghost = doc.asr_source.is_some().then(|| {
                doc.source.as_ref().map(|orig| Arc::new(orig.decode_view(
                    ws, we, super::TARGET_POINTS, Some(rh), montage, doc.chain.as_deref(), fast)))
            }).flatten();
            self.cache          = Some(Arc::new(cache));
            self.decoded_window = (ws, we);
            self.decode_rx      = None;
            self.pending_window = None;
            return;
        }

        // Async decode (a larger window while a cache is already on screen).
        // A near-full window can defer to the overview while it builds — it
        // covers wide views and lands soon, so don't spawn a competing decode.
        if doc.overview_rx.is_some() { return; }

        // Keep the overview (if any) on screen while the window decodes.
        if let Some(ov) = doc.overview.clone() {
            self.cache          = Some(ov);
            self.ghost          = doc.overview_orig.clone(); // matches the overview window
            self.decoded_window = (0.0, dur);
        }
        let (tx, rx) = std::sync::mpsc::channel();
        self.decode_rx      = Some(rx); // drops old rx → cancels stale decode
        self.pending_window = Some((ws, we));
        let chain = doc.chain.clone();
        let montage = doc.montage.clone();
        let fast = doc.montage_fast.clone();
        // Decode the original too (for the dimmed ghost) only while ASR is active.
        let orig = doc.asr_source.is_some().then(|| doc.source.clone()).flatten();
        std::thread::spawn(move || {
            let m = montage.as_deref().map(Vec::as_slice);
            let cache = src.decode_view(ws, we, super::TARGET_POINTS, row_h, m, chain.as_deref(), fast.as_ref());
            let ghost = orig.map(|o| o.decode_view(
                ws, we, super::TARGET_POINTS, Some(cache.row_height_uv), m, chain.as_deref(), fast.as_ref()));
            let _ = tx.send((cache, ghost, ws, we));
        });
    }
}
