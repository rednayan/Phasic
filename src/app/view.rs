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
    /// "Follow live edge": each frame the window is pinned so its right edge sits
    /// at the (growing) write head of a live source.  Any manual time navigation
    /// clears it (pause-to-inspect); the live control bar toggles it back on.
    /// Always `false` for a finite file.
    pub(crate) follow:         bool,
    /// Smoothed display right-edge time (s) while following; `None` when not
    /// following, re-synced to the write head on the first follow frame, so the view
    /// glides at real time instead of snapping to the bursty write head.
    pub(crate) follow_head:    Option<f64>,
    /// egui time (s) of the previous `update_window`, for the per-frame `dt` shared by
    /// the follow glide and the live-scale EMA.
    pub(crate) prev_t:         Option<f64>,
    /// Width (px) of this view's plot body, as last drawn — the decode's point budget is
    /// sized to it.  `None` before the first paint (the decode then falls back to
    /// `TARGET_POINTS`).
    pub(crate) plot_px_w:      Option<f32>,
    /// Incremental envelope for a following live view: a ring of globally-aligned bins
    /// so each frame only envelopes the samples that just arrived, instead of redoing the
    /// whole window (see [`crate::data::SweepScope`]).  Used only on the raw live path;
    /// a montage/filter decode still goes through `decode_view` each frame.
    pub(crate) scope:          crate::data::SweepScope,
    /// Second incremental scope for the raw "ghost" under the cleaned trace while live ASR
    /// is active — capped to the cleaned length so it overlays the cleaned scope exactly.
    /// Unused (idle) when ASR is off.
    pub(crate) ghost_scope:    crate::data::SweepScope,
    // ── Viewport ──────────────────────────────────────────────────────────────
    pub(crate) ch_scroll:      usize,
    pub(crate) ch_scroll_f:    f64,
    pub(crate) n_visible:      usize,
    pub(crate) view_x0:        f64,
    pub(crate) view_width:     f64,
    pub(crate) amplitude:      f64,
    /// Time (s) last under the pointer while hovering this plot, or `None` when
    /// not hovered.  A topomap of the same document samples at this time.
    pub(crate) hover_time:     Option<f64>,
    /// The live **session** (link group) this pane belongs to, or `None` for a file /
    /// solo view.  Panes sharing a group can sync their viewport on the session clock.
    pub(crate) link_group:     Option<super::SessionId>,
    /// Per-view **Link** toggle: when set (and `link_group` is `Some`), this pane's
    /// pan / zoom / sweep follow the group's focused pane.  Defaults on for a session's
    /// panes so joined streams line up immediately; the live bar can turn it off.
    pub(crate) linked:         bool,
    /// Phosphor-trail intensity for this pane's live-following paint (oscilloscope look).
    /// Applied only while following a live source; the live bar's "Trail" menu sets it.
    pub(crate) phosphor:       crate::ui::trace::Phosphor,
    /// The document `scale_gen` this view last decoded at; a mismatch forces one re-decode
    /// so the view picks up a re-surveyed scale (see `Document::ensure_row_height`).
    pub(crate) scale_gen_seen: u64,
    /// Scroll-zoom accumulated on a following live view since its last window step — the
    /// live window moves along [`LIVE_WINDOWS_S`] one rung at a time, so small wheel/touchpad
    /// deltas build up here until they amount to one step (see [`live_zoom_scroll`](Self::live_zoom_scroll)).
    pub(crate) zoom_accum:     f64,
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
            follow:         false,
            follow_head:    None,
            prev_t:         None,
            plot_px_w:      None,
            scope:          crate::data::SweepScope::new(),
            ghost_scope:    crate::data::SweepScope::new(),
            ch_scroll:      0,
            ch_scroll_f:    0.0,
            n_visible:      crate::ui::MAX_VISIBLE_CH,
            view_x0:        0.0,
            view_width:     1.0,
            amplitude:      1.0,
            hover_time:     None,
            link_group:     None,
            linked:         false,
            phosphor:       crate::ui::trace::Phosphor::default(),
            scale_gen_seen: 0,
            zoom_accum:     1.0,
        }
    }

    /// Effective rows shown per page (clamped to `1..=MAX_VISIBLE_CH`).
    pub(crate) fn visible_rows(&self) -> usize {
        self.n_visible.clamp(1, crate::ui::MAX_VISIBLE_CH)
    }

    /// Change visible row count and clamp `ch_scroll` to the new bounds.
    pub(crate) fn set_visible_rows(&mut self, rows: usize, n_total: usize) {
        self.n_visible = rows.clamp(1, crate::ui::MAX_VISIBLE_CH);
        let max_scroll = n_total.saturating_sub(self.n_visible);
        self.ch_scroll = self.ch_scroll.min(max_scroll);
        self.ch_scroll_f = self.ch_scroll as f64;
    }

    /// A viewport for a live source in session `link_group`: starts in follow mode with a
    /// fixed live window, already "fitted" (the source grows, so there is nothing to fit
    /// to), and linked to its session by default.
    pub(crate) fn new_live(doc: super::DocId, link_group: super::SessionId) -> Self {
        Self { follow: true, initialized: true, view_width: LIVE_WINDOW_S, amplitude: LIVE_AMPLITUDE,
               link_group: Some(link_group), linked: true, ..Self::new(doc) }
    }

    /// A live following viewport for a **Live Replay** session (unlinked to any
    /// multi-stream LSL session).
    pub(crate) fn new_replay(doc: super::DocId) -> Self {
        Self { follow: true, initialized: true, view_width: LIVE_WINDOW_S, amplitude: LIVE_AMPLITUDE,
               ..Self::new(doc) }
    }

    /// A viewport for a *file* that belongs to a session — the streams of one XDF, which
    /// share a clock exactly as connected LSL streams do.
    ///
    /// [`new_live`](Self::new_live) minus the liveness: a file doesn't grow, so it neither
    /// follows nor skips fitting.  Session membership is a property of the *view*, not of
    /// the source, which is what lets file-backed panes sync through the same path.
    pub(crate) fn new_linked(doc: super::DocId, link_group: super::SessionId) -> Self {
        Self { link_group: Some(link_group), linked: true, ..Self::new(doc) }
    }
}

/// Default time window (s) a file opens at — the initial horizontal zoom, capped at
/// the file's own duration.  Smaller = more zoomed in (fewer seconds on screen, more
/// detail); larger = more of the recording at once.  Adjust here.
pub(crate) const DEFAULT_VIEW_S: f64 = 6.0;

/// Default width (s) of the live follow window — how much recent signal is shown
/// while streaming.  Widen this to slow the apparent scroll (more seconds on screen
/// → features cross more slowly); narrow it to see finer detail.
pub(crate) const LIVE_WINDOW_S: f64 = 6.0;

/// The live window widths (s) a following live view zooms between — one rung per zoom
/// step, so zooming in and back out returns to exactly where it was, the read-out stays a
/// round number, and the window can't run off to a fraction of a second or past the ring
/// buffer (`data::live::RING_SECONDS`).  Contains [`LIVE_WINDOW_S`], the default.
pub(crate) const LIVE_WINDOWS_S: [f64; 12] = [1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 15.0, 20.0, 30.0, 45.0, 60.0];

/// Accumulated scroll-zoom factor that counts as one live window step (≈ two wheel ticks
/// of the plot's ×0.85 scroll-zoom).
const LIVE_ZOOM_STEP: f64 = 1.35;

/// Live animation mode: `true` = sweep (oscilloscope — a fixed window whose write
/// head wraps, overwriting the oldest ink), `false` = scroll (the window slides so the
/// newest sample stays at the right edge).  Sweep only moves the newest ink, so packet
/// jitter can't judder the whole trace; scroll reads more like a paper chart.
pub(crate) const LIVE_SWEEP: bool = true;

/// Default vertical gain for a live view.  `1.0`, like a file: the auto-range already
/// sizes traces to their rows (`data::ROW_HEADROOM`).  It used to be 1.3 to make live
/// traces read larger, which also turned every round scale into an odd label (50 µV rows
/// printed as "38 µV/div") and pushed busy streams into overlapping their neighbours.
const LIVE_AMPLITUDE: f64 = 1.0;

/// Time constant (s) of the live auto-range: the amplitude estimate is EMA-smoothed
/// with this τ so the scale reacts slowly and steadily rather than tracking every
/// noisy window.  Larger = calmer/slower to adapt.
const SCALE_TAU: f64 = 4.0;

/// While a live stream holds less than [`SCALE_WARMUP_S`] of data the auto-range uses this
/// much shorter time constant: the first estimates come from a fraction of a second of
/// signal, and with the full τ the scale then crept for ~10 s and stepped visibly once it
/// had real data.  Converging during the first couple of seconds hides that settling.
const SCALE_TAU_WARMUP: f64 = 0.3;
const SCALE_WARMUP_S:   f64 = 2.0;

/// Hysteresis band for the opt-in continuous live auto-range: wide enough (`×1.55`) that
/// normal waxing/waning never causes twitchy stepping, while sustained amplitude changes
/// still adapt cleanly.
pub(crate) const SCALE_HYST: f64 = 1.55;

/// How far (s) the smoothed display edge trails the live write head — the playback
/// buffer.  Samples up to the write head are already decoded, so the edge glides
/// through this cushion at a steady rate; it must exceed the LSL chunk period or the
/// edge runs dry between chunks and advances in visible steps.  Larger = smoother
/// under bursty input but more display latency.
const FOLLOW_LATENCY_S: f64 = 0.5;

/// Time constant (s) of the follow glide's exponential ease toward the target edge.
/// Chasing a steadily-advancing target with this ease gives a constant scroll
/// velocity; a chunk arrival is absorbed over roughly this long instead of snapping.
const FOLLOW_TAU: f64 = 0.25;

/// Envelope points decoded per horizontal pixel.  The envelope emits a min/max *pair*
/// per bin, so 2 points/px = one bin per pixel column — exactly the resolution the
/// screen can show.  Decoding finer is invisible but costs at every stage (decimate →
/// upload → rasterise); coarser starts dropping real excursions.
const POINTS_PER_PX: f64 = 2.0;

/// Floor on the budget, so a sliver-width or not-yet-painted pane still decodes
/// something sane.
const MIN_TARGET_POINTS: usize = 512;

impl PlotView {
    /// Index of the [`LIVE_WINDOWS_S`] rung nearest (in log space) to the current width.
    fn live_rung(&self) -> usize {
        let w = self.view_width.max(1e-6).ln();
        (0..LIVE_WINDOWS_S.len())
            .min_by(|&a, &b| (LIVE_WINDOWS_S[a].ln() - w).abs()
                .partial_cmp(&(LIVE_WINDOWS_S[b].ln() - w).abs()).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap_or(0)
    }

    /// Step a live view's window one rung along [`LIVE_WINDOWS_S`]: `dir > 0` widens (zoom
    /// out), `dir < 0` narrows (zoom in).  Follow is left as it is — zooming a following
    /// view changes how many seconds are on screen, it doesn't stop it following.
    pub(crate) fn live_zoom_step(&mut self, dir: i32) {
        let i = self.live_rung() as i32 + dir.signum();
        self.view_width = LIVE_WINDOWS_S[i.clamp(0, LIVE_WINDOWS_S.len() as i32 - 1) as usize];
        self.zoom_accum = 1.0;
    }

    /// Feed one scroll-zoom `factor` (< 1 = zoom in) to a following live view.  Deltas
    /// accumulate until they amount to one window step, so a smooth touchpad scroll and a
    /// notched wheel both land on the same rungs.
    pub(crate) fn live_zoom_scroll(&mut self, factor: f64) {
        self.zoom_accum *= factor;
        if self.zoom_accum >= LIVE_ZOOM_STEP {
            self.live_zoom_step(1);
        } else if self.zoom_accum <= 1.0 / LIVE_ZOOM_STEP {
            self.live_zoom_step(-1);
        }
    }

    /// Back to the default live view in one go: following the live edge at the default
    /// window ([`LIVE_WINDOW_S`]), default gain, and the vertical scale back on auto-range
    /// (re-fitted from scratch).  The way out after any amount of zooming / panning / manual
    /// gain while inspecting a stream.
    pub(crate) fn go_live(&mut self, doc: &mut Document) {
        self.follow      = true;
        self.view_width  = LIVE_WINDOW_S;
        self.amplitude   = LIVE_AMPLITUDE;
        self.zoom_accum  = 1.0;
        self.follow_head = None;
        doc.live_scale_fit = true;
        doc.live_scale_ema = None;
        doc.row_height     = None;
    }

    /// Points to decode for this view: sized to the plot's actual pixel width (see
    /// [`POINTS_PER_PX`]), capped by the global `TARGET_POINTS` ceiling and floored so a
    /// tiny or unpainted pane still gets a usable trace.
    fn target_points(&self) -> usize {
        match self.plot_px_w {
            Some(px) if px >= 1.0 => ((px as f64 * POINTS_PER_PX) as usize)
                .clamp(MIN_TARGET_POINTS, super::TARGET_POINTS),
            _ => super::TARGET_POINTS,
        }
    }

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
    pub(crate) fn update_window(&mut self, doc: &mut Document, now: f64) {
        let Some(src) = doc.decode_source() else { return };
        let live = doc.is_live();
        let dur = src.duration_s();
        if dur <= 0.0 { return; }

        // Per-frame wall-clock delta, shared by the follow glide and the scale EMA.
        let dt = self.prev_t.map_or(0.0, |p| (now - p).clamp(0.0, 0.25));
        self.prev_t = Some(now);

        // Live auto-range time constant: fast while the stream is still warming up.
        let scale_tau = if dur < SCALE_WARMUP_S { SCALE_TAU_WARMUP } else { SCALE_TAU };

        // A file's scale comes from a survey of the whole recording (once, and again after a
        // processing change settles); when it changes, re-decode this view at the new scale.
        if !live { doc.ensure_row_height(now); }
        if self.scale_gen_seen != doc.scale_gen {
            self.scale_gen_seen = doc.scale_gen;
            self.decoded_window = (f64::INFINITY, f64::INFINITY);
            self.pending_window = None;
            self.decode_rx      = None;
        }

        // On first sight of the loaded file, fit the view to the default window.
        if !self.initialized {
            self.view_width = dur.min(DEFAULT_VIEW_S);
            self.initialized = true;
        }

        // Somebody asked every view of this document to show a particular moment — clicking
        // an epoch in the inference result.  Centre on it, keeping the current zoom, and stop
        // following: this is a pause-to-inspect gesture like any other manual navigation.
        //
        // Peeked rather than taken: several views share the document and each needs to see
        // it.  `App` clears it once they all have.
        if let Some(t) = doc.seek_request {
            self.view_x0 = (t - self.view_width * 0.5).clamp(0.0, (dur - self.view_width).max(0.0));
            self.follow  = false;
        }

        // Follow the live write head — but glide there smoothly.  LSL delivers
        // samples in irregular bursts; snapping the right edge straight to `dur`
        // each frame makes the trace jump in those bursts.  Instead we hold the
        // window at its intended width (the render clamp would otherwise ratchet it
        // down to an early, tiny `dur` and never let it grow back — the scroll then
        // looks too fast) and advance a display head at wall-clock time, kept within
        // a small latency band behind the write head so it never shows the future.
        if self.follow {
            // Follow only re-pins the window to the live edge — it must **keep** the
            // user's current zoom (`view_width`).  `LIVE_WINDOW_S` is the *initial* width
            // (set once in `new_live`), not a per-frame reset; forcing it here is what
            // used to throw away a zoom whenever Follow was toggled back on.  The render
            // clamp is skipped for a following live view (see `render_pane`), so nothing
            // else touches the width — just floor it so it can't go degenerate.
            let min_view = if src.sfreq() > 0.0 { 20.0 / src.sfreq() as f64 } else { 1e-3 };
            self.view_width = self.view_width.max(min_view);
            let w = self.view_width;

            if LIVE_SWEEP {
                // ── Sweep (oscilloscope) mode ────────────────────────────────────
                // The window is a fixed *page* `[p, p+w)`; the write head advances across
                // it and wraps back to the left, overwriting the oldest ink.  Nothing but
                // the newest ink moves, so bursty chunk arrival can't judder the whole
                // trace.  `ui::plot` draws the stale right-hand region from the previous
                // page (see `PlotState::sweep`).
                self.view_x0    = (dur / w).floor() * w;
                self.follow_head = None;
            } else {
                // ── Scroll mode ──────────────────────────────────────────────────
                // Ease the display edge toward a fixed lag behind the write head: chasing
                // a steadily-advancing target with exponential smoothing gives a constant
                // scroll velocity, so bursty LSL chunks become continuous motion instead
                // of freeze-then-snap.  Never pass `dur` (would show the future as zeros).
                let target = (dur - FOLLOW_LATENCY_S).max(0.0);
                let head = match self.follow_head {
                    Some(h) => (h + (target - h) * (1.0 - (-dt / FOLLOW_TAU).exp())).min(dur),
                    None    => target,
                };
                self.follow_head = Some(head);
                self.view_x0 = (head - w).max(0.0);
            }
        } else {
            self.follow_head = None;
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

        // A following live view must re-decode every frame: its length grows, so a
        // cached window's leading edge goes stale at once (the edge would freeze,
        // then jump on the next re-decode).  The window is small (≤ ring depth), so
        // a per-frame sync decode is cheap.  Any other view keeps the cache while it
        // still covers the viewport.
        let force = self.follow && live;
        if !force && adequate(self.decoded_window) { return; }
        if !force && self.pending_window.is_some_and(adequate) { return; }

        // Decode the view plus a margin each side (so small pans are free).  A
        // *following* live view instead decodes from its (lagged) left edge to the
        // true write head `dur`: the display window ends a little behind `dur`, so
        // decoding to `dur` fills the right edge with real samples rather than
        // stopping a bin short (the envelope points sit at bin centres).  Other
        // views take the symmetric margin.
        let (ws, we) = if self.follow && live {
            // Sweep: the trailing `W` seconds — that one span holds both the new ink
            // (`[page, dur]`) and the previous page's stale ink (`[dur-W, page)`),
            // which `ui::plot` redraws shifted a page right.  Scroll: from the
            // (lagged) left edge to the true write head, so the right edge fills with
            // real samples instead of stopping a bin short.
            let ws = if LIVE_SWEEP { dur - self.view_width } else { view_x0 };
            (ws.max(0.0), dur)
        } else {
            let margin = if live { 0.0 } else { view_w * 0.5 };
            ((view_x0 - margin).max(0.0), (view_end + margin).min(dur))
        };

        // Near-full view: the overview already has the right resolution.  If it
        // isn't built yet, keep whatever is on screen — it will arrive shortly.
        // A live source has no whole-file overview (it grows, so one would freeze),
        // so it always decodes its window directly instead of deferring.
        if !live && we - ws >= dur * 0.98 {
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

        // Point budget, sized to this pane's actual width (bound before the branches so
        // the async decode's thread captures it by value).
        let target = self.target_points();

        // ── Incremental live envelope ─────────────────────────────────────────────
        // A following live view re-decodes every frame, and re-enveloping the whole
        // window each time scales with `window × sfreq × channels` — the dominant cost at
        // high rates / channel counts.  The samples don't change, though: only a few new
        // ones arrive.  So bin on the *absolute* sample index (bins are then permanent)
        // and envelope only the newly-completed bins; materializing the cache from that
        // ring is an O(points) copy.  Restricted to the raw path — a filter carries state
        // across samples, so an incremental filter needs the causal streaming path (next
        // phase); a montage/filter decode falls back to the per-frame `decode_view` below,
        // which is correct, just not incremental.
        // The cleaned ASR output is *also* append-only — the online finalizer never
        // rewrites a sample it has emitted — so it envelopes incrementally just like the raw
        // ring.  A **filter** now stays on the incremental path too: `SweepScope` runs each new
        // bin's samples through a persistent per-channel causal (forward-only) state — an online
        // filter, distinct from the file path's zero-phase filtfilt.  Only a **montage** (which
        // reshapes the channel set) still forces the per-frame `decode_view` below.  When the
        // decode source switches (ASR on/off, cutoff re-fit) or the filter changes, the scope is
        // reset in `app.rs`'s reprocess pass, so it never mixes raw and cleaned/old-filter bins.
        let incremental = doc.montage.is_none();
        let live_filter = doc.chain.as_deref();
        if live && self.follow && incremental {
            if self.scope.update(src.as_ref(), self.view_width, target, live_filter) {
                // Live vertical scale: continuous opt-in Auto, one-shot Fit / initial
                // warmup settle, or rock-steady fixed hold.
                let live_auto = doc.live_scale_auto;
                let fitting   = doc.live_scale_fit;
                let need_fresh = live_auto || fitting || doc.row_height.is_none();
                let mut cache = self.scope.materialize(
                    src.channel_names(), dur, if need_fresh { None } else { doc.row_height });
                let rh = if live_auto {
                    let (rh, ema) = crate::data::step_auto_scale(
                        doc.row_height, doc.live_scale_ema, cache.row_height_uv, dt, scale_tau, SCALE_HYST);
                    doc.live_scale_ema = Some(ema);
                    rh
                } else if fitting {
                    if dur < SCALE_WARMUP_S {
                        // Converge smoothly during initial connect warmup.
                        let (rh, ema) = crate::data::step_auto_scale(
                            doc.row_height, doc.live_scale_ema, cache.row_height_uv, dt, SCALE_TAU_WARMUP, 1.15);
                        doc.live_scale_ema = Some(ema);
                        rh
                    } else {
                        // Warmup done (or user clicked Fit): snap cleanly once and hold.
                        doc.live_scale_fit = false;
                        doc.live_scale_ema = Some(cache.row_height_uv);
                        cache.row_height_uv
                    }
                } else {
                    *doc.row_height.get_or_insert(cache.row_height_uv)
                };
                cache.row_height_uv = rh;
                doc.row_height      = Some(rh);

                self.cache = Some(Arc::new(cache));
                // Dimmed raw ghost under the cleaned trace while live ASR is active: a second
                // incremental scope over the raw source, capped to the cleaned length
                // (`src.n_samples()`) so both scopes bin the same range and overlay exactly.
                // Same `rh`, so raw and cleaned share the vertical scale.  Incremental like
                // the primary — only the newly-arrived bins are enveloped each frame.
                self.ghost = None;
                if doc.asr_source.is_some() {
                    if let Some(raw) = doc.source.clone() {
                        // Same filter as the primary, so raw-vs-cleaned are compared on equal
                        // footing (its own state — a separate scope — so they don't share it).
                        self.ghost_scope.update_to(raw.as_ref(), self.view_width, target, src.n_samples(), live_filter);
                        self.ghost = Some(Arc::new(
                            self.ghost_scope.materialize(raw.channel_names(), dur, Some(rh))));
                    }
                }
                self.decoded_window = (ws, we);
                self.decode_rx      = None;
                self.pending_window = None;
            }
            return;
        }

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
            // Live vertical scale has two modes (see `Document::live_scale_auto`):
            //  • auto — decode with a fresh per-window estimate (`None`), EMA-smooth
            //    it, and step the committed round µV/div only when the smoothed value
            //    drifts past the hysteresis band.  Slow + steady, yet self-adjusts to
            //    real amplitude changes without per-frame twitching.
            //  • manual — hold the frozen scale (`doc.row_height`); the −/+ gain is the
            //    only thing that changes it.
            // A finite file always keeps its canonical fixed scale.
            let live_auto = live && doc.live_scale_auto;
            let fitting   = live && doc.live_scale_fit;
            let decode_rh = if live && (live_auto || fitting || doc.row_height.is_none()) {
                None
            } else if live {
                doc.row_height
            } else {
                row_h
            };
            // Times only the *synchronous* decode — the one that lands on the render
            // thread.  The async branch below hands the same work to a worker, where it
            // costs latency rather than frame time, so counting it here would misattribute.
            #[cfg(feature = "dev-profiler")]
            let dec_t0 = std::time::Instant::now();
            let mut cache = src.decode_view(ws, we, target, decode_rh, montage, doc.chain.as_deref(), fast);
            #[cfg(feature = "dev-profiler")]
            crate::profiler::DECODE_NS.fetch_add(
                dec_t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            let rh = if live_auto {
                let (committed, ema) = crate::data::step_auto_scale(
                    doc.row_height, doc.live_scale_ema, cache.row_height_uv, dt, scale_tau, SCALE_HYST);
                doc.live_scale_ema = Some(ema);
                cache.row_height_uv = committed;
                doc.row_height = Some(committed);
                committed
            } else if fitting {
                let rh = if dur < SCALE_WARMUP_S {
                    let (committed, ema) = crate::data::step_auto_scale(
                        doc.row_height, doc.live_scale_ema, cache.row_height_uv, dt, SCALE_TAU_WARMUP, 1.15);
                    doc.live_scale_ema = Some(ema);
                    committed
                } else {
                    doc.live_scale_fit = false;
                    doc.live_scale_ema = Some(cache.row_height_uv);
                    cache.row_height_uv
                };
                cache.row_height_uv = rh;
                doc.row_height = Some(rh);
                rh
            } else if live {
                // Fixed: hold the frozen scale (the decode already used it).
                let rh = *doc.row_height.get_or_insert(cache.row_height_uv);
                cache.row_height_uv = rh;
                rh
            } else {
                let rh = cache.row_height_uv;
                doc.row_height.get_or_insert(rh);
                rh
            };
            // Original (ASR-off) ghost for the same window/montage/scale, decoded
            // from the file source only while ASR cleaning is active.
            self.ghost = doc.asr_source.is_some().then(|| {
                doc.source.as_ref().map(|orig| Arc::new(orig.decode_view(
                    ws, we, target, Some(rh), montage, doc.chain.as_deref(), fast)))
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
            let cache = src.decode_view(ws, we, target, row_h, m, chain.as_deref(), fast.as_ref());
            let ghost = orig.map(|o| o.decode_view(
                ws, we, target, Some(cache.row_height_uv), m, chain.as_deref(), fast.as_ref()));
            let _ = tx.send((cache, ghost, ws, we));
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_visible_rows_clamps_density_and_scroll() {
        let mut v = PlotView::new(0);
        assert_eq!(v.visible_rows(), crate::ui::MAX_VISIBLE_CH);
        v.set_visible_rows(8, 64);
        assert_eq!(v.visible_rows(), 8);
        v.ch_scroll = 40;
        v.ch_scroll_f = 40.0;

        // Switching 8 -> 32 on a 64-ch file clamps scroll to 64 - 32 = 32.
        v.set_visible_rows(32, 64);
        assert_eq!(v.visible_rows(), 32);
        assert_eq!(v.ch_scroll, 32);
        assert_eq!(v.ch_scroll_f, 32.0);

        // Switching to All (64) clamps scroll to 0; exceeding MAX_VISIBLE_CH clamps to 64.
        v.set_visible_rows(128, 64);
        assert_eq!(v.visible_rows(), crate::ui::MAX_VISIBLE_CH);
        assert_eq!(v.ch_scroll, 0);
        assert_eq!(v.ch_scroll_f, 0.0);

        // Zero clamps to 1.
        v.set_visible_rows(0, 64);
        assert_eq!(v.visible_rows(), 1);
    }
}
