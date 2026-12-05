//! Live acquisition: LSL session lifecycle, audio monitoring, and the two windows that
//! drive them.
//!
//! Everything here answers one question — *what is a live session and how does it start,
//! run, and end* — which is why it sits apart from the rest of the shell. A session is the
//! several LSL streams captured together onto one clock, spooling into **one** XDF file
//! ([`session_spool_path`]), and it grows by **additive join**: connecting a stream appends
//! to the active session rather than starting a rival one. Its first stream is the *anchor*
//! — it alone resolves the shared marker inlet, and its first sample defines `t = 0`.
//!
//! The lifecycle runs: [`App::resolve_lsl`] (scan, off-thread) → [`App::connect_lsl`]
//! (describe, off-thread) → [`App::finish_connect`] (ring + spool + worker + pane) →
//! [`App::poll_live`] (markers, session origin, completion) → [`App::finish_live`] (reopen
//! the spooled prefix as an ordinary recording). Every blocking step is off-thread on
//! purpose: `resolve` and `describe` each take seconds, and running either on the render
//! thread froze the UI.
//!
//! The `App` methods live in an `impl` block here rather than in `app.rs`; `App`'s fields
//! are private to the parent module, which a child module can still see.

use super::{App, Document, DocId, Pane, PlotView, SessionId};
use super::{ANCHOR_STREAM_ID, FIRST_MARKER_STREAM_ID};
use eframe::egui;
use egui_tiles::Tile;
use std::path::PathBuf;
use std::sync::Arc;

/// One stream within a live session: its document, its worker, and a handle to the
/// shared ring (kept so the app can push the resolved session-clock origin down into
/// it).  `markers` is `Some` only for the session's **anchor** stream — the single
/// stream that resolves the shared `Markers` inlet, so N streams don't each duplicate it.
pub(crate) struct LiveStream {
    pub(crate) doc:       DocId,
    pub(crate) stream_id: crate::io::xdf::header::StreamId,
    pub(crate) desc:      crate::io::lsl::StreamDesc,
    pub(crate) ring:      Arc<std::sync::Mutex<crate::data::live::LiveRing>>,
    pub(crate) markers:   Option<std::sync::mpsc::Receiver<(f64, String)>>,
    pub(crate) worker:    crate::io::lsl::WorkerHandle,
    /// Whether this stream's session-clock origin has been resolved into its ring yet.
    pub(crate) origin_set: bool,
}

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

/// A running live-acquisition session: the several streams captured together, sharing
/// one session clock and one `link_group`.  Built by *additive join* — connecting a
/// stream appends a [`LiveStream`] here rather than starting an independent session.
pub(crate) struct LiveSession {
    pub(crate) id:      SessionId,
    pub(crate) streams: Vec<LiveStream>,
    /// Optional XDF spooler shared by every stream's worker: `None` while monitoring,
    /// `Some(spooler)` while an explicit recording is active (writing to a temp `.xdf`
    /// until the user clicks Stop recording and saves it via Save As).
    pub(crate) spool:   crate::io::lsl::LiveSpool,
    /// Marker streams captured by the session's anchor (declared into the spooler whenever
    /// a recording starts).
    pub(crate) marker_streams: Vec<crate::io::lsl::MarkerStream>,
    /// When the current recording started, or `None` while monitoring only.
    pub(crate) rec_started: Option<std::time::Instant>,
    /// Next stream id to hand out within [`spool`](Self::spool).
    pub(crate) next_stream_id: crate::io::xdf::header::StreamId,
    /// The session clock's `t = 0` on the shared LSL local clock: the anchor stream's
    /// first-sample timestamp.  `None` until the anchor delivers its first chunk.
    pub(crate) origin_local: Option<f64>,
    /// Per-document local duration (`s`) at the moment `start_recording` was pressed,
    /// used to filter manual annotations created during the active recording window.
    pub(crate) rec_start_local_s: std::collections::HashMap<DocId, f64>,
    /// `(doc_id, ann_id)` pairs that already existed before `start_recording`, so they
    /// are excluded when spooling manual annotations on `stop_recording`.
    pub(crate) rec_pre_ann_ids: std::collections::HashSet<(DocId, u64)>,
    /// `(doc_id, ann_id)` pairs delivered by network LSL marker streams during the active
    /// recording (already spooled by the LSL worker on their own marker stream IDs).
    pub(crate) rec_net_ann_ids: std::collections::HashSet<(DocId, u64)>,
}

impl LiveSession {
    /// The anchor is the first stream (it owns the marker inlet and defines `t = 0`).
    fn anchor(&self) -> Option<&LiveStream> { self.streams.first() }
}

impl App {
    /// Advance live sessions: drain incoming markers onto each document's edit
    /// overlay and collect finished (stopped + spooled) sessions.  A live document
    /// grows every frame, so keep repainting while any session is active.
    pub(super) fn poll_live(&mut self, ctx: &egui::Context) {
        if self.live_sessions.is_empty() { return; }
        // Session markers, stamped on the session clock, fanned out to *every* doc in the
        // session: `(session index, onset_session_s, text)`.
        let mut markers:  Vec<(usize, f64, String)> = Vec::new();
        let mut healths:  Vec<(DocId, crate::data::live::LinkHealth)> = Vec::new();
        let mut metas:    Vec<(DocId, u64, std::collections::BTreeMap<String, crate::data::live::LiveMetadataEntry>)> = Vec::new();
        let mut finished: Vec<(DocId, Result<(), String>)> = Vec::new();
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
                {
                    let r = st.ring.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    if let Some(h) = r.health() {
                        healths.push((st.doc, h));
                    }
                    let ver = r.metadata_version();
                    let cur_ver = self.documents.iter().find(|d| d.id == st.doc)
                        .map_or(0, |d| d.live_metadata_ver);
                    if ver != cur_ver {
                        metas.push((st.doc, ver, r.metadata().clone()));
                    }
                }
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
            let is_rec = self.live_sessions[si].rec_started.is_some();
            for id in doc_ids {
                if let Some(doc) = self.documents.iter_mut().find(|d| d.id == id) {
                    let local = onset - doc.source.as_ref().map_or(0.0, |s| s.time_origin_s());
                    let ann_id = doc.edits.next_id;
                    doc.edits.add_annotation(local.max(0.0), text.clone());
                    if is_rec {
                        self.live_sessions[si].rec_net_ann_ids.insert((id, ann_id));
                    }
                }
            }
        }
        for (id, h) in healths {
            if let Some(doc) = self.documents.iter_mut().find(|d| d.id == id) {
                doc.live_health = Some(h);
            }
        }
        for (id, ver, m) in metas {
            if let Some(doc) = self.documents.iter_mut().find(|d| d.id == id) {
                doc.live_metadata = m;
                doc.live_metadata_ver = ver;
            }
        }
        for (id, res) in finished { self.finish_live(id, res); }
        ctx.request_repaint();   // live views advance every frame while streaming
    }

    /// Reconcile the actual audio-output streams with each document's desired monitor
    /// state (`audio_playing` / `audio_volume`, set by the live bar): start a player when
    /// one is newly wanted, drop it (which stops playback) when not, and keep the volume in
    /// sync.  A start that fails clears the flag so the UI reflects reality.
    pub(super) fn poll_audio(&mut self) {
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
    pub(super) fn poll_lsl_resolve(&mut self, ctx: &egui::Context) {
        let Some(rx) = &self.lsl_resolving else { return };
        match rx.try_recv() {
            Ok(mut res) => {
                if let Ok(streams) = &mut res {
                    // Deterministic order: signals before markers, then case-insensitive name.
                    streams.sort_by(|a, b| {
                        (!a.is_signal()).cmp(&(!b.is_signal()))
                            .then_with(|| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()))
                            .then_with(|| a.key().cmp(b.key()))
                    });
                    let connected: std::collections::HashSet<String> = self.live_sessions.iter()
                        .flat_map(|s| &s.streams)
                        .map(|st| st.desc.key().to_string())
                        .collect();
                    let available_signals: Vec<String> = streams.iter()
                        .filter(|s| s.is_signal() && !connected.contains(s.key()))
                        .map(|s| s.key().to_string())
                        .collect();
                    self.lsl_selected.retain(|k| available_signals.iter().any(|a| a == k));
                    if self.lsl_selected.is_empty() && available_signals.len() == 1 {
                        self.lsl_selected.insert(available_signals[0].clone());
                    }
                }
                self.lsl_streams = res;
                self.lsl_resolving = None;
                ctx.request_repaint();
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => ctx.request_repaint(),
            Err(std::sync::mpsc::TryRecvError::Disconnected) => self.lsl_resolving = None,
        }
    }

    /// Run `labstream doctor` network diagnostics off-thread (multicast, broadcast,
    /// interfaces, and visible streams).
    pub(crate) fn diagnose_lsl(&mut self) {
        if self.lsl_diagnosing.is_some() { return; }
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(crate::io::lsl::diagnose(&[], 1.2).map_err(|e| e.to_string()));
        });
        self.lsl_diagnosing = Some(rx);
    }

    /// Receive a finished LSL diagnostics report (if any).
    pub(super) fn poll_lsl_doctor(&mut self, ctx: &egui::Context) {
        let Some(rx) = &self.lsl_diagnosing else { return };
        match rx.try_recv() {
            Ok(res) => { self.lsl_doctor = Some(res); self.lsl_diagnosing = None; ctx.request_repaint(); }
            Err(std::sync::mpsc::TryRecvError::Empty) => ctx.request_repaint(),
            Err(std::sync::mpsc::TryRecvError::Disconnected) => self.lsl_diagnosing = None,
        }
    }

    /// Fetch a stream's full channel list off-thread when the user expands its `select/1`
    /// channel/rate options in the Connect browser.
    pub(crate) fn describe_lsl_stream(&mut self, desc: crate::io::lsl::StreamDesc) {
        let key = desc.key().to_string();
        if self.lsl_described.contains_key(&key) { return; }
        if self.lsl_describing.as_ref().is_some_and(|(k, _)| k == &key) { return; }
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(crate::io::lsl::describe(&desc, 3.0).map_err(|e| e.to_string()));
        });
        self.lsl_describing = Some((key, rx));
    }

    /// Receive a finished on-demand channel description for the Connect browser.
    pub(super) fn poll_lsl_describe(&mut self, ctx: &egui::Context) {
        let Some((key, rx)) = &self.lsl_describing else { return };
        match rx.try_recv() {
            Ok(Ok(full)) => {
                let k = key.clone();
                self.lsl_described.insert(k, full);
                self.lsl_describing = None;
                ctx.request_repaint();
            }
            Ok(Err(_)) | Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                self.lsl_describing = None;
                ctx.request_repaint();
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => ctx.request_repaint(),
        }
    }

    /// Begin connecting to `desc`.  Opens the inlet off-thread (with any configured
    /// `select/1` channel/rate selection) so the UI never freezes; the negotiated
    /// `StreamDesc` and ready `OpenInlet` land in `poll_lsl_connect`.
    pub(crate) fn connect_lsl(&mut self, desc: crate::io::lsl::StreamDesc) {
        if !crate::io::lsl::AVAILABLE {
            self.notice = Some(("Built without LSL support — rebuild with --features lsl".into(),
                                std::time::Instant::now()));
            return;
        }
        if self.lsl_connecting.is_some() {
            return;                                       // one connect at a time
        }
        let sel = self.lsl_select.get(desc.key()).cloned().unwrap_or_default();
        let select_requested = sel.is_active();
        let (tx, rx) = std::sync::mpsc::channel();
        let d = desc.clone();
        self.lsl_connect_error = None;
        std::thread::spawn(move || {
            let _ = tx.send(crate::io::lsl::open(&d, &sel, 5.0).map_err(|e| format!("{e:#}")));
        });
        self.lsl_connecting = Some((desc.name.clone(), select_requested, rx));
    }

    /// Poll the in-flight connect's `open`; when it lands, finish the wiring (or
    /// surface the error).
    pub(super) fn poll_lsl_connect(&mut self, ctx: &egui::Context) {
        let Some((name, select_requested, rx)) = &self.lsl_connecting else { return };
        match rx.try_recv() {
            Ok(res) => {
                let name = name.clone();
                let select_requested = *select_requested;
                self.lsl_connecting = None;
                match res {
                    Ok((d, opened)) if d.is_signal() => {
                        if select_requested && !opened.select_accepted {
                            self.live_notice(&format!(
                                "'{name}' does not support select/1 — connected at full rate & channels"
                            ));
                        }
                        self.finish_connect(d, opened);
                    }
                    Ok(_) => {
                        let msg = format!("'{name}' has no sample rate (not a signal stream)");
                        self.lsl_connect_error = Some(msg.clone());
                        self.live_notice(&msg);
                    }
                    Err(e) => {
                        let msg = format!("Connect '{name}' failed: {e}");
                        self.lsl_connect_error = Some(msg.clone());
                        self.live_notice(&msg);
                    }
                }
                self.pump_connect_queue();   // start the next stream of a multi-select batch
                ctx.request_repaint();
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => ctx.request_repaint(),
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                self.lsl_connecting = None;
                self.lsl_connect_error = Some("LSL connect thread exited unexpectedly".into());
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

    /// Finish a connect once the stream has been opened: build the ring + live source,
    /// declare the stream in its session's spool, spawn the acquisition worker, and open a
    /// following live plot pane.
    fn finish_connect(&mut self, desc: crate::io::lsl::StreamDesc, opened: crate::io::lsl::OpenInlet) {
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
                // If this session is already recording, declare the newly joined stream
                // into the active spooler immediately so it records alongside its partners.
                if let Some(ref mut sp) = *spool.lock().unwrap_or_else(std::sync::PoisonError::into_inner) {
                    if let Err(e) = sp.add_stream(stream_id, &desc.name, &desc.stream_type, sfreq as f64, &meta) {
                        self.live_notice(&format!("spool: {e:#}"));
                        return;
                    }
                }
                (spool, stream_id, Vec::new(), None, 0)
            }
            None => {
                let sid = self.next_session_id;
                let mut marker_streams = Vec::new();
                let mut next = FIRST_MARKER_STREAM_ID;
                for md in &selected_markers {
                    marker_streams.push(crate::io::lsl::MarkerStream { spool_id: next, desc: md.clone() });
                    next += 1;
                }
                self.next_session_id += 1;
                // Monitoring by default: spool starts `None` until the user clicks Record.
                (Arc::new(std::sync::Mutex::new(None)), ANCHOR_STREAM_ID, marker_streams, Some(sid), next)
            }
        };
        let is_anchor = new_sid.is_some();
        let sess_markers = marker_streams.clone();

        let (mtx, mrx) = std::sync::mpsc::channel();
        let worker = match crate::io::lsl::spawn_worker(
            &desc, opened, stream_id, ring.clone(), Arc::clone(&spool), mtx, marker_streams) {
            Ok(w)  => w,
            Err(e) => { self.live_notice(&format!("LSL: {e}")); return; }
        };

        let id = self.next_doc_id;
        self.next_doc_id += 1;
        let mut doc = Document::live(id, source, desc.name.clone());
        doc.ch_meta = meta.clone();
        // Start any stream carrying scalp-EEG channels with the standard viewing filters on
        // (0.5–40 Hz + mains notch) — a raw stream is usually dominated by mains hum and
        // drift, and that's what other EEG viewers show first.  Safe on mixed EEG+EXG/IMU
        // headsets because `FilterScope::Eeg` (the default) filters only scalp-EEG rows and
        // leaves auxiliary channels untouched.  The starting state, not an edit — the live
        // bar's Filter toggle (undoable) switches it off.  Display/export only: the XDF spool
        // records the raw samples regardless.
        if sfreq > 0.0 && meta.iter().any(|m| m.kind == crate::signal::ChannelKind::Eeg) {
            doc.edits.filters = crate::dsp::eeg_preset(self.mains_hz, sfreq as f64);
        }
        self.documents.push(doc);
        let stream = LiveStream {
            doc: id, stream_id, desc, ring: ring.clone(), worker, origin_set: false,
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
                    marker_streams: sess_markers,
                    rec_started: None,
                    next_stream_id: next_id,   // past the anchor + its marker streams
                    rec_start_local_s: std::collections::HashMap::new(),
                    rec_pre_ann_ids:   std::collections::HashSet::new(),
                    rec_net_ann_ids:   std::collections::HashSet::new(),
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

    /// Toggle explicit XDF recording for a live session: starts spooling to a temp `.xdf`
    /// when idle, or finalizes + opens the Save As dialog (and auto-opens on Save) when active.
    pub(crate) fn toggle_recording(&mut self, sid: SessionId) {
        let is_rec = self.live_sessions.iter()
            .find(|s| s.id == sid)
            .is_some_and(|s| s.rec_started.is_some());
        if is_rec {
            self.stop_recording(sid);
        } else {
            self.start_recording(sid);
        }
    }

    /// Start recording all connected streams and selected markers of `sid` to a temp `.xdf`.
    pub(crate) fn start_recording(&mut self, sid: SessionId) {
        let Some(doc_ids): Option<Vec<DocId>> = self.live_sessions.iter()
            .find(|s| s.id == sid && s.rec_started.is_none())
            .map(|s| s.streams.iter().map(|st| st.doc).collect())
        else {
            return;
        };
        let mut start_local_s = std::collections::HashMap::new();
        let mut pre_ann_ids = std::collections::HashSet::new();
        for &doc_id in &doc_ids {
            if let Some(doc) = self.documents.iter().find(|d| d.id == doc_id) {
                start_local_s.insert(doc_id, doc.source.as_ref().map_or(0.0, |s| s.duration_s()));
                for a in &doc.edits.annotations {
                    pre_ann_ids.insert((doc_id, a.id));
                }
            }
        }
        let Some(sess) = self.live_sessions.iter_mut().find(|s| s.id == sid) else { return };
        if sess.rec_started.is_some() { return; }
        let path = session_spool_path(sid);
        let mut sp = match crate::io::xdf::write::XdfSpooler::create(&path) {
            Ok(s)  => s,
            Err(e) => { self.live_notice(&format!("record: {e:#}")); return; }
        };
        for st in &sess.streams {
            let meta = st.desc.channel_meta();
            if let Err(e) = sp.add_stream(
                st.stream_id, &st.desc.name, &st.desc.stream_type, st.desc.sfreq as f64, &meta,
            ) {
                self.live_notice(&format!("record: {e:#}"));
                let _ = std::fs::remove_file(&path);
                return;
            }
        }
        for ms in &sess.marker_streams {
            if let Err(e) = sp.add_marker_stream(ms.spool_id, &ms.desc.name) {
                self.live_notice(&format!("record: {e:#}"));
                let _ = std::fs::remove_file(&path);
                return;
            }
        }
        *sess.spool.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(sp);
        sess.rec_started = Some(std::time::Instant::now());
        sess.rec_start_local_s = start_local_s;
        sess.rec_pre_ann_ids = pre_ann_ids;
        sess.rec_net_ann_ids.clear();
        self.live_notice("Recording started");
    }

    /// Finalize the active temp `.xdf` recording for `sid`, prompt with Save As, and
    /// automatically open the saved file.  Leaves the live session connected and monitoring.
    pub(crate) fn stop_recording(&mut self, sid: SessionId) {
        let Some(sess) = self.live_sessions.iter_mut().find(|s| s.id == sid) else { return };
        let Some(mut sp) = sess.spool.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
        else {
            sess.rec_started = None;
            sess.rec_start_local_s.clear();
            sess.rec_pre_ann_ids.clear();
            sess.rec_net_ann_ids.clear();
            return;
        };
        sess.rec_started = None;
        let origin = sess.origin_local;
        let rec_start = std::mem::take(&mut sess.rec_start_local_s);
        let pre_ids = std::mem::take(&mut sess.rec_pre_ann_ids);
        let net_ids = std::mem::take(&mut sess.rec_net_ann_ids);
        let stream_docs: Vec<DocId> = sess.streams.iter().map(|st| st.doc).collect();

        // Spool any manual annotations created during the recording window into a dedicated
        // `PhasicMarkers` XDF marker stream aligned to the session's LSL local clock.
        let mut manual_markers: Vec<(f64, String)> = Vec::new();
        if let Some(origin_local) = origin {
            for doc_id in stream_docs {
                if let Some(doc) = self.documents.iter().find(|d| d.id == doc_id) {
                    let start_s = rec_start.get(&doc_id).copied().unwrap_or(0.0);
                    let t_orig = doc.source.as_ref().map_or(0.0, |s| s.time_origin_s());
                    for a in &doc.edits.annotations {
                        if !pre_ids.contains(&(doc_id, a.id))
                            && !net_ids.contains(&(doc_id, a.id))
                            && a.onset_s >= start_s
                        {
                            manual_markers.push((origin_local + t_orig + a.onset_s, a.text.clone()));
                        }
                    }
                }
            }
            manual_markers.sort_by(|a, b| a.0.total_cmp(&b.0));
        }
        if !manual_markers.is_empty() {
            let manual_id = sess.next_stream_id;
            sess.next_stream_id += 1;
            if let Err(e) = sp.add_marker_stream(manual_id, "PhasicMarkers") {
                self.live_notice(&format!("record markers: {e:#}"));
            } else {
                for (ts, text) in &manual_markers {
                    let _ = sp.push_marker(manual_id, *ts, text);
                }
            }
        }
        let temp_path = sp.path().to_path_buf();
        if let Err(e) = sp.finish_all() {
            self.live_notice(&format!("finalize recording: {e:#}"));
        }
        drop(sp); // close file handle before rename/copy
        self.prompt_save_recording(temp_path);
    }

    /// Prompt the user to save a finalized temp `.xdf` recording off-thread so the live plot
    /// keeps scrolling while the Save As dialog is open and while copying across drives.
    /// Moves/copies to the chosen destination and automatically opens it, or deletes the temp
    /// file on cancel.
    fn prompt_save_recording(&mut self, temp_path: PathBuf) {
        let default_name = temp_path.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("recording.xdf")
            .replace("phasic_live_", "recording_");
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let chosen = rfd::FileDialog::new()
                .set_title("Save XDF recording")
                .add_filter("XDF recording", &["xdf"])
                .set_file_name(&default_name)
                .save_file();
            let res = match chosen {
                Some(mut dst) => {
                    if dst.extension().is_none() {
                        dst.set_extension("xdf");
                    }
                    match move_file(&temp_path, &dst) {
                        Ok(()) => Ok(Some(dst)),
                        Err(e) => Err(format!(
                            "Could not save recording ({e}) — temp file kept at {}",
                            temp_path.display()
                        )),
                    }
                }
                None => {
                    let _ = std::fs::remove_file(&temp_path);
                    Ok(None)
                }
            };
            let _ = tx.send(res);
        });
        self.rec_saving.push(rx);
    }

    /// Poll finished off-thread live-recording Save As jobs; auto-opens saved `.xdf` files.
    pub(super) fn poll_rec_save(&mut self, ctx: &egui::Context) {
        let mut i = 0;
        while i < self.rec_saving.len() {
            match self.rec_saving[i].try_recv() {
                Ok(Ok(Some(dst))) => {
                    self.rec_saving.remove(i);
                    let label = dst.file_name().and_then(|n| n.to_str()).unwrap_or("recording.xdf");
                    self.live_notice(&format!("Saved {label}"));
                    self.open_xdf(&dst);
                    ctx.request_repaint();
                }
                Ok(Ok(None)) => {
                    self.rec_saving.remove(i);
                    self.live_notice("Recording discarded");
                    ctx.request_repaint();
                }
                Ok(Err(msg)) => {
                    self.rec_saving.remove(i);
                    self.live_notice(&msg);
                    ctx.request_repaint();
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.rec_saving.remove(i);
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {
                    i += 1;
                }
            }
        }
    }

    /// Request a live stream to disconnect; if its session is recording, finalize and
    /// prompt Save As so partial data is never lost.
    pub(crate) fn stop_live(&mut self, doc_id: DocId) {
        if let Some(sid) = self.live_sessions.iter()
            .find(|s| s.streams.iter().any(|st| st.doc == doc_id))
            .map(|s| s.id)
        {
            if self.live_sessions.iter().any(|s| s.id == sid && s.rec_started.is_some()) {
                self.stop_recording(sid);
            }
        }
        if let Some(st) = self.live_sessions.iter().flat_map(|s| &s.streams).find(|st| st.doc == doc_id) {
            st.worker.stop();
        }
    }

    /// Disconnect every stream in a session at once (saving any active recording first).
    pub(crate) fn stop_session(&mut self, id: SessionId) {
        if self.live_sessions.iter().any(|s| s.id == id && s.rec_started.is_some()) {
            self.stop_recording(id);
        }
        if let Some(sess) = self.live_sessions.iter().find(|s| s.id == id) {
            for st in &sess.streams { st.worker.stop(); }
        }
    }

    /// A live stream finished (user disconnected or the LSL source ended/errored).
    /// If a recording was still active (e.g. unexpected drop mid-recording), finalize and
    /// open the Save As dialog so the partial recording is preserved.
    fn finish_live(&mut self, id: DocId, res: Result<(), String>) {
        let mut save_sid: Option<SessionId> = None;
        if let Some(si) = self.live_sessions.iter().position(|s| s.streams.iter().any(|st| st.doc == id)) {
            if self.live_sessions[si].rec_started.is_some() {
                save_sid = Some(self.live_sessions[si].id);
            }
        }
        if let Some(sid) = save_sid {
            self.stop_recording(sid);
        }
        if let Some(si) = self.live_sessions.iter().position(|s| s.streams.iter().any(|st| st.doc == id)) {
            self.live_sessions[si].streams.retain(|st| st.doc != id);
            if self.live_sessions[si].streams.is_empty() {
                let sid = self.live_sessions.remove(si).id;
                if self.active_session == Some(sid) { self.active_session = None; }
            }
        }
        if let Some(doc) = self.documents.iter_mut().find(|d| d.id == id) {
            doc.live_active   = false;
            doc.asr_live      = None;
            doc.asr_source    = None;
            doc.asr_for       = None;
            doc.live_health   = None;
            doc.live_metadata.clear();
            doc.live_metadata_ver = 0;
            if let Err(e) = res {
                doc.error = Some(e);
            }
        }
        for tile in self.tree.tiles.tiles_mut() {
            if let Tile::Pane(Pane::Plot(v)) = tile {
                if v.doc == id {
                    v.follow = false;
                    v.decoded_window = (f64::INFINITY, f64::INFINITY);
                }
            }
        }
    }

    fn live_notice(&mut self, msg: &str) {
        self.notice = Some((msg.to_string(), std::time::Instant::now()));
    }

    /// The XDF stream picker, when a scanned file is waiting on a choice.
    ///
    /// The window owns no decision: `ui::xdf::show` reports what was clicked and this
    /// applies it, so the borrow of `self` never overlaps the render closure.
    pub(super) fn show_xdf_window(&mut self, ctx: &egui::Context) {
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

    /// The LSL connect browser: list resolved streams as themed cards (name /
    /// type / rate / channels), with Refresh and a Connect action per signal stream.
    pub(super) fn show_lsl_window(&mut self, ctx: &egui::Context) {
        use crate::ui::theme::{self, UiExt};
        use egui_phosphor::regular as icon;
        let mut open = true;
        let mut refresh = false;
        let mut diagnose = false;
        let mut clear_doctor = false;
        // Selected streams (mirrored so the render closure can toggle without borrowing
        // `self`), and the batch to connect when the footer button is pressed.
        let mut selected = self.lsl_selected.clone();
        let mut marker_pick = self.lsl_marker.clone();
        let mut stream_selects = self.lsl_select.clone();
        let mut expanded = self.lsl_expanded.clone();
        let mut describe_req: Option<crate::io::lsl::StreamDesc> = None;
        let mut connect_batch: Vec<crate::io::lsl::StreamDesc> = Vec::new();
        let mut launch_replay: Option<DocId> = None;
        let connected_keys: std::collections::HashSet<String> = self.live_sessions.iter()
            .flat_map(|s| &s.streams)
            .map(|st| st.desc.key().to_string())
            .collect();
        let replay_candidate: Option<(DocId, String)> = self.focused_doc()
            .filter(|d| d.source.is_some() && !d.is_live())
            .map(|d| (d.id, d.file_name.clone().unwrap_or_else(|| "recording".into())));
        // Additive join: a new connect joins the active session unless the user opts out.
        // Only offered once a session actually exists to join.
        let active = self.active_session.filter(|sid| self.live_sessions.iter().any(|s| s.id == *sid));
        let mut new_session = self.lsl_new_session;
        let mut enc_mode = self.lsl_enc_mode;
        let mut enc_psk  = self.lsl_enc_psk.clone();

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
                    let diagnosing = self.lsl_diagnosing.is_some();
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if scanning {
                            crate::ui::loading::Busy::new("Scanning").inline(ui, 14.0, true);
                        } else if ui.button(format!("{}  Refresh", icon::ARROWS_CLOCKWISE))
                            .on_hover_text("Re-scan the network for LSL sources")
                            .clicked() { refresh = true; }
                        if diagnosing {
                            crate::ui::loading::Busy::new("Diagnosing").inline(ui, 14.0, true);
                        } else if ui.button(format!("{}  Diagnose", icon::PULSE))
                            .on_hover_text("Run LSL network diagnostics (interfaces, multicast, fallback discovery)")
                            .clicked() { diagnose = true; }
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
                if let Some((name, _, _)) = &self.lsl_connecting {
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
                    Ok(streams) if streams.is_empty() => {
                        lsl_state_note(
                            ui, icon::WIFI_SLASH, theme::text_faint(),
                            "No streams found. Start an LSL source, then Refresh — or run Diagnose.",
                        );
                        ui.vertical_centered(|ui| {
                            if let Some((doc_id, ref fname)) = replay_candidate {
                                ui.label(egui::RichText::new(
                                    "No headset connected? Test live mode with your open file:",
                                ).small().color(theme::text_muted()));
                                ui.add_space(theme::space::XS);
                                if ui.button(format!("{}  Replay {}", icon::PLAY, fname))
                                    .on_hover_text("Stream this recording causally in Live Replay mode")
                                    .clicked()
                                {
                                    launch_replay = Some(doc_id);
                                }
                            } else {
                                ui.label(egui::RichText::new(
                                    "Tip: open any recording and click Replay in the toolbar to test live mode without hardware.",
                                ).small().color(theme::text_faint()));
                            }
                        });
                        ui.add_space(theme::space::SM);
                        lsl_security_disclosure(ui, &mut enc_mode, &mut enc_psk);
                    }
                    Ok(streams) => {
                        let marker_keys: Vec<String> = streams.iter()
                            .filter(|s| s.is_marker()).map(|s| s.key().to_string()).collect();
                        let signals: Vec<&crate::io::lsl::StreamDesc> = streams.iter()
                            .filter(|s| s.is_signal()).collect();
                        let markers: Vec<&crate::io::lsl::StreamDesc> = streams.iter()
                            .filter(|s| s.is_marker()).collect();

                        egui::ScrollArea::vertical().auto_shrink([false, true]).max_height(340.0)
                            .show(ui, |ui| {
                                if !signals.is_empty() {
                                    ui.label(egui::RichText::new("SIGNAL STREAMS")
                                        .size(theme::text::MICRO).strong().color(theme::text_faint()));
                                    ui.add_space(theme::space::XS);
                                    for s in &signals {
                                        let key = s.key().to_string();
                                        let is_connected = connected_keys.contains(&key);
                                        let mut sel = !is_connected && selected.contains(&key);
                                        let is_expanded = !is_connected && expanded.as_deref() == Some(key.as_str());
                                        let cfg = stream_selects.entry(key.clone()).or_default();
                                        let full_desc = self.lsl_described.get(&key);
                                        let loading_ch = self.lsl_describing.as_ref()
                                            .is_some_and(|(k, _)| k == &key);
                                        let toggled = lsl_stream_card(
                                            ui, s, full_desc, loading_ch, is_connected,
                                            &mut sel, cfg, is_expanded,
                                        );
                                        if toggled && !is_connected {
                                            if is_expanded {
                                                expanded = None;
                                            } else {
                                                expanded = Some(key.clone());
                                                if full_desc.is_none() {
                                                    describe_req = Some((*s).clone());
                                                }
                                            }
                                        }
                                        if !cfg.is_active() {
                                            stream_selects.remove(&key);
                                        }
                                        if sel && !is_connected { selected.insert(key); }
                                        else                    { selected.remove(&key); }
                                    }
                                }
                                if !markers.is_empty() {
                                    if !signals.is_empty() {
                                        ui.add_space(theme::space::XS);
                                    }
                                    ui.label(egui::RichText::new("MARKER STREAMS · attached automatically")
                                        .size(theme::text::MICRO).strong().color(theme::text_faint()));
                                    ui.add_space(theme::space::XS);
                                    for s in &markers {
                                        let mut sel = marker_pick.contains(s.key());
                                        if lsl_marker_card(ui, s, &mut sel) {
                                            marker_pick.toggle(s.key(), sel, &marker_keys);
                                        }
                                    }
                                }
                            });

                        lsl_security_disclosure(ui, &mut enc_mode, &mut enc_psk);

                        // Footer: connect the checked streams together as one session.
                        let picked: Vec<&crate::io::lsl::StreamDesc> = streams.iter()
                            .filter(|s| s.is_signal() && !connected_keys.contains(s.key()) && selected.contains(s.key()))
                            .collect();
                        ui.add_space(theme::space::XS);
                        ui.separator();
                        ui.add_space(theme::space::XS);
                        ui.horizontal(|ui| {
                            let label = match picked.len() {
                                0 => "Connect".to_string(),
                                1 => "Connect 1 stream".to_string(),
                                n => format!("Connect {n} streams"),
                            };
                            if ui.add_enabled_ui(!picked.is_empty(), |ui| ui.primary_button(label))
                                .inner.clicked()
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

                if let Some(err) = &self.lsl_connect_error {
                    ui.add_space(theme::space::XS);
                    ui.horizontal_wrapped(|ui| {
                        ui.label(egui::RichText::new(icon::WARNING_CIRCLE).small().color(theme::error()));
                        ui.label(egui::RichText::new(err).small().color(theme::error()));
                    });
                }

                // ── Network diagnostics report (`labstream doctor`) ───────────────
                if let Some(doc_res) = &self.lsl_doctor {
                    ui.add_space(theme::space::SM);
                    ui.separator();
                    ui.add_space(theme::space::XS);
                    if lsl_doctor_panel(ui, doc_res) {
                        clear_doctor = true;
                    }
                }
            });

        self.lsl_new_session = new_session;
        if enc_mode != self.lsl_enc_mode || enc_psk != self.lsl_enc_psk {
            self.lsl_enc_mode = enc_mode;
            self.lsl_enc_psk = enc_psk;
            crate::io::lsl::set_encryption(self.lsl_enc_mode, &self.lsl_enc_psk);
        }
        self.lsl_selected = selected;
        self.lsl_marker = marker_pick;
        self.lsl_select = stream_selects;
        self.lsl_expanded = expanded;
        if let Some(d) = describe_req { self.describe_lsl_stream(d); }
        if refresh {
            self.lsl_described.clear();
            self.lsl_connect_error = None;
            self.resolve_lsl();
        }
        if diagnose { self.diagnose_lsl(); }
        if clear_doctor { self.lsl_doctor = None; }
        // Queue the batch and kick off the first; the rest join it via additive join.
        if !connect_batch.is_empty() {
            self.lsl_selected.clear();
            self.lsl_connect_queue = connect_batch;
            self.pump_connect_queue();
        }
        if !ctx.wants_keyboard_input() && ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            open = false;
        }
        if !open {
            self.show_lsl = false;
            self.lsl_connect_error = None;
        }
        if let Some(doc_id) = launch_replay {
            self.show_lsl = false;
            self.lsl_connect_error = None;
            self.start_replay(doc_id, ctx);
        }
    }
}

/// Collapsible `enc/1` transport encryption controls — tucked out of the way by
/// default so students connecting local LSL sources aren't confronted with protocol
/// options upfront.
fn lsl_security_disclosure(
    ui: &mut egui::Ui,
    enc_mode: &mut crate::io::lsl::EncMode,
    enc_psk: &mut String,
) {
    use crate::io::lsl::EncMode;
    use crate::ui::theme;
    let title = match *enc_mode {
        EncMode::Off           => egui::RichText::new("Security (enc/1)").small().color(theme::text_muted()),
        EncMode::Opportunistic => egui::RichText::new("Security · Encryption: Prefer").small().color(theme::accent()),
        EncMode::Required      => egui::RichText::new("Security · Encryption: Require").small().color(theme::accent()),
    };
    egui::CollapsingHeader::new(title)
        .id_salt("lsl_security_hdr")
        .default_open(*enc_mode != EncMode::Off)
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Encryption:").small().color(theme::text_muted()));
                let cur = match *enc_mode {
                    EncMode::Off           => 0,
                    EncMode::Opportunistic => 1,
                    EncMode::Required      => 2,
                };
                if let Some(idx) = theme::segmented_tips(
                    ui,
                    &[
                        ("Off", "Plain LSL transport (default)"),
                        ("Prefer", "Encrypt with labstream peers that enable enc/1; fall back to plain LSL otherwise"),
                        ("Require", "Require enc/1 encryption and refuse unencrypted peers"),
                    ],
                    cur,
                ) {
                    *enc_mode = match idx {
                        1 => EncMode::Opportunistic,
                        2 => EncMode::Required,
                        _ => EncMode::Off,
                    };
                }
            });
            if *enc_mode != EncMode::Off {
                ui.add_space(theme::space::XS);
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new("Pre-shared key:").small().color(theme::text_muted()));
                    ui.add(egui::TextEdit::singleline(enc_psk)
                        .password(true)
                        .hint_text("optional PSK")
                        .desired_width(180.0));
                });
            }
        });
}

/// Format an LSL nominal or decimated sample rate cleanly without rounding sub-1 Hz or
/// fractional rates (e.g. `256 Hz`, `204.8 Hz`, `0.50 Hz`).
fn fmt_hz(hz: f32) -> String {
    if hz >= 1.0 && (hz - hz.round()).abs() < 0.05 {
        format!("{hz:.0} Hz")
    } else if hz >= 10.0 {
        format!("{hz:.1} Hz")
    } else {
        format!("{hz:.2} Hz")
    }
}

/// One resolved LSL stream, drawn as a themed card: name + metadata on the left, and on
/// the right a `select/1` options toggle (rate decimation + channel subset) and a
/// **select** checkbox (or a `Connected` badge if already streaming).  Returns `true` if
/// the options toggle was clicked.
#[allow(clippy::too_many_arguments)]
fn lsl_stream_card(
    ui: &mut egui::Ui,
    s: &crate::io::lsl::StreamDesc,
    full_desc: Option<&crate::io::lsl::StreamDesc>,
    loading_channels: bool,
    is_connected: bool,
    selected: &mut bool,
    select: &mut crate::io::lsl::StreamSelect,
    expanded: bool,
) -> bool {
    use crate::ui::theme;
    use egui_phosphor::regular as icon;
    let mut toggle_expand = false;
    let active = select.is_active();
    let border_col = if is_connected {
        theme::accent().gamma_multiply(0.6)
    } else if *selected || expanded {
        theme::accent()
    } else {
        theme::border()
    };
    egui::Frame::none()
        .fill(theme::surface())
        .stroke(egui::Stroke::new(theme::BORDER_W, border_col))
        .rounding(theme::RADIUS)
        .inner_margin(egui::Margin::symmetric(theme::space::MD, theme::space::MD - 1.0))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                let info_resp = ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 1.0;
                    ui.label(egui::RichText::new(&s.name)
                        .size(theme::text::BODY).strong().color(theme::text_primary()));
                    let mut meta = if s.sfreq > 0.0 {
                        format!("{}  ·  {}  ·  {} ch", s.stream_type, fmt_hz(s.sfreq), s.n_channels())
                    } else {
                        format!("{}  ·  irregular", s.stream_type)
                    };
                    if active && !is_connected {
                        let eff_hz = s.sfreq / select.factor() as f32;
                        let ch_n = if select.channels.is_empty() { s.n_channels() } else { select.channels.len() };
                        meta.push_str(&format!("  →  {} · {ch_n} ch", fmt_hz(eff_hz)));
                    }
                    if !s.source_id.is_empty() {
                        let short: String = if s.source_id.chars().count() > 16 {
                            format!("{}…", s.source_id.chars().take(15).collect::<String>())
                        } else {
                            s.source_id.clone()
                        };
                        meta.push_str(&format!("  ·  {short}"));
                    }
                    let meta_lbl = ui.label(egui::RichText::new(meta).small()
                        .color(if active && !is_connected { theme::accent() } else { theme::text_muted() }));
                    if !s.source_id.is_empty() {
                        meta_lbl.on_hover_text(format!("Source ID: {}", s.source_id));
                    }
                }).response;
                if s.is_signal() && !is_connected {
                    let hit = ui.interact(
                        info_resp.rect,
                        ui.id().with(("lsl_sig_hit", s.key())),
                        egui::Sense::click(),
                    ).on_hover_cursor(egui::CursorIcon::PointingHand);
                    if hit.clicked() {
                        *selected = !*selected;
                    }
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if is_connected {
                        theme::chip_badge(ui, "Connected", theme::accent())
                            .on_hover_text("Already streaming in an active live session");
                    } else if s.is_signal() {
                        ui.checkbox(selected, "")
                            .on_hover_text("Select to stream — check several to capture them as one session");
                        let btn_text = egui::RichText::new(icon::SLIDERS_HORIZONTAL)
                            .color(if active || expanded { theme::accent() } else { theme::text_muted() });
                        if ui.add(egui::Button::new(btn_text).frame(false))
                            .on_hover_text("Channel & rate selection (select/1)")
                            .clicked()
                        {
                            toggle_expand = true;
                        }
                    } else {
                        ui.label(egui::RichText::new("markers").small().color(theme::text_faint()));
                    }
                });
            });

            if expanded && s.is_signal() {
                ui.add_space(theme::space::XS);
                ui.separator();
                ui.add_space(theme::space::XS);

                // ── Rate decimation (select/1) ───────────────────────────────
                ui.horizontal_wrapped(|ui| {
                    ui.label(egui::RichText::new("Rate:").small().color(theme::text_muted()));
                    let cur = select.factor();
                    for factor in [1u32, 2, 4, 8, 16] {
                        let eff = s.sfreq / factor as f32;
                        if factor > 1 && eff < 1.0 { break; }
                        let label = if factor == 1 {
                            format!("Native ({:.0} Hz)", s.sfreq)
                        } else {
                            format!("÷{factor} ({eff:.0} Hz)")
                        };
                        if ui.selectable_label(cur == factor, egui::RichText::new(label).small()).clicked() {
                            select.decimate = factor;
                        }
                    }
                });

                // ── Channel subset (select/1) ────────────────────────────────
                ui.add_space(theme::space::XS);
                let labels: &[String] = full_desc
                    .map(|d| d.channel_names.as_slice())
                    .unwrap_or(&s.channel_names);
                let n_ch = labels.len();
                ui.horizontal(|ui| {
                    let count_txt = if select.channels.is_empty() {
                        format!("Channels: all ({n_ch})")
                    } else {
                        format!("Channels: {} / {n_ch}", select.channels.len())
                    };
                    ui.label(egui::RichText::new(count_txt).small().color(theme::text_muted()));
                    if loading_channels {
                        crate::ui::loading::Busy::new("Loading names").inline(ui, 12.0, true);
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("All").clicked() {
                            select.channels.clear();
                        }
                        if n_ch > 16 && ui.small_button("First 16").clicked() {
                            select.channels = (0..16).collect();
                        }
                        if n_ch > 8 && ui.small_button("First 8").clicked() {
                            select.channels = (0..8).collect();
                        }
                    });
                });
                ui.add_space(2.0);
                egui::ScrollArea::vertical()
                    .id_salt(("lsl_ch_pick", s.key()))
                    .auto_shrink([false, true])
                    .max_height(96.0)
                    .show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = egui::vec2(4.0, 3.0);
                            for (idx, name) in labels.iter().enumerate() {
                                let picked = select.channels.is_empty()
                                    || select.channels.binary_search(&idx).is_ok();
                                if ui.selectable_label(picked, egui::RichText::new(name).small()).clicked() {
                                    if select.channels.is_empty() {
                                        if n_ch > 1 {
                                            select.channels = (0..n_ch).filter(|&i| i != idx).collect();
                                        }
                                    } else if let Ok(pos) = select.channels.binary_search(&idx) {
                                        if select.channels.len() > 1 {
                                            select.channels.remove(pos);
                                        }
                                    } else {
                                        select.channels.push(idx);
                                        select.channels.sort_unstable();
                                        if select.channels.len() == n_ch {
                                            select.channels.clear();
                                        }
                                    }
                                }
                            }
                        });
                    });
                ui.add_space(2.0);
                ui.label(egui::RichText::new(
                    "Uses labstream select/1 (FIR decimation + channel projection on the sender). \
                     Plain liblsl outlets ignore this and send the full stream."
                ).small().color(theme::text_faint()));
            }
        });
    ui.add_space(theme::space::SM);
    toggle_expand
}

/// A marker-stream row in the connect browser: like [`lsl_stream_card`], with a checkbox that
/// includes this marker stream in the session (several may be captured at once).  Mutates
/// `selected` and returns whether it changed.
fn lsl_marker_card(ui: &mut egui::Ui, s: &crate::io::lsl::StreamDesc, selected: &mut bool) -> bool {
    use crate::ui::theme;
    let mut changed = false;
    let sub = if s.stream_type.is_empty() || s.stream_type.eq_ignore_ascii_case("markers") {
        "Event markers".to_string()
    } else {
        format!("{}  ·  event markers", s.stream_type)
    };
    egui::Frame::none()
        .fill(theme::surface())
        .stroke(egui::Stroke::new(theme::BORDER_W, theme::border()))
        .rounding(theme::RADIUS)
        .inner_margin(egui::Margin::symmetric(theme::space::MD, theme::space::MD - 1.0))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                let info_resp = ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 1.0;
                    ui.label(egui::RichText::new(&s.name)
                        .size(theme::text::BODY).strong().color(theme::text_primary()));
                    ui.label(egui::RichText::new(&sub)
                        .small().color(theme::text_muted()));
                }).response;
                let hit = ui.interact(
                    info_resp.rect,
                    ui.id().with(("lsl_mrk_hit", s.key())),
                    egui::Sense::click(),
                ).on_hover_cursor(egui::CursorIcon::PointingHand);
                if hit.clicked() {
                    *selected = !*selected;
                    changed = true;
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    changed |= ui.checkbox(selected, "")
                        .on_hover_text("Record this stream's markers with the session").changed();
                });
            });
        });
    ui.add_space(theme::space::SM);
    changed
}

/// Render the inline `labstream doctor` diagnostics report in the Connect browser.
/// Returns `true` when the user clicks Dismiss.
fn lsl_doctor_panel(
    ui: &mut egui::Ui,
    report: &Result<crate::io::lsl::DoctorReport, String>,
) -> bool {
    use crate::io::lsl::DoctorStatus;
    use crate::ui::theme;
    use egui_phosphor::regular as icon;
    let mut dismiss = false;
    egui::Frame::none()
        .fill(theme::surface())
        .stroke(egui::Stroke::new(theme::BORDER_W, theme::border()))
        .rounding(theme::RADIUS)
        .inner_margin(egui::Margin::symmetric(theme::space::MD, theme::space::SM))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new(format!("{}  Network diagnostics", icon::PULSE))
                    .small().strong().color(theme::text_primary()));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button("Dismiss").clicked() { dismiss = true; }
                });
            });
            match report {
                Err(e) => {
                    ui.label(egui::RichText::new(e).small().color(theme::error()));
                }
                Ok(rep) => {
                    let meta = format!(
                        "session: {}  ·  fallback: {}  ·  features: {{{}}}  ·  {} stream(s)",
                        if rep.session_id.is_empty() { "default" } else { &rep.session_id },
                        rep.fallback_discovery,
                        rep.features.join(", "),
                        rep.streams_found,
                    );
                    ui.label(egui::RichText::new(meta).small().color(theme::text_muted()));
                    ui.add_space(theme::space::XS);
                    egui::ScrollArea::vertical().id_salt("lsl_doctor_scroll")
                        .auto_shrink([false, true]).max_height(180.0)
                        .show(ui, |ui| {
                            for c in &rep.checks {
                                let (glyph, col) = match c.status {
                                    DoctorStatus::Ok   => (icon::CHECK_CIRCLE, theme::text_muted()),
                                    DoctorStatus::Warn => (icon::WARNING, theme::warn()),
                                    DoctorStatus::Fail => (icon::WARNING_CIRCLE, theme::error()),
                                };
                                ui.horizontal_wrapped(|ui| {
                                    ui.label(egui::RichText::new(glyph).small().color(col));
                                    ui.label(egui::RichText::new(&c.name).small().strong().color(theme::text_primary()));
                                    ui.label(egui::RichText::new(&c.summary).small().color(col));
                                });
                                if let Some(cause) = &c.cause {
                                    ui.label(egui::RichText::new(format!("    Cause: {cause}"))
                                        .small().color(theme::text_muted()));
                                }
                                if let Some(fix) = &c.fix {
                                    ui.label(egui::RichText::new(format!("    Fix: {fix}"))
                                        .small().color(theme::accent()));
                                }
                            }
                        });
                }
            }
        });
    dismiss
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
         Layer sources.")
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
    std::env::temp_dir().join(format!("phasic_live_{id}_{stamp}.xdf"))
}

/// Move `src` to `dst`, falling back to copy + delete when crossing filesystems
/// (e.g. `/tmp` on tmpfs to `$HOME` on ext4).
fn move_file(src: &std::path::Path, dst: &std::path::Path) -> std::io::Result<()> {
    match std::fs::rename(src, dst) {
        Ok(()) => Ok(()),
        Err(_) => {
            std::fs::copy(src, dst)?;
            let _ = std::fs::remove_file(src);
            Ok(())
        }
    }
}
