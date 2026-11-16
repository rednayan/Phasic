//! Lab Streaming Layer (LSL) ingest — real-time acquisition of an EEG stream (and
//! an optional marker stream) into the live ring buffer + disk spool.
//!
//! Everything the app calls is defined here with a feature-independent signature:
//! [`StreamDesc`] (a resolved stream's metadata), [`resolve`]/[`describe`] (browse),
//! and [`spawn_worker`] (start pumping).  Only the bodies that touch the network are
//! behind `#[cfg(feature = "lsl")]`; without the feature they return a clear "built
//! without LSL support" error, and [`AVAILABLE`] is `false`.  Callers guard on
//! `AVAILABLE` before constructing a session, so the ring / source / spooler code
//! stays reachable-and-compiled (and unit-tested) with no native toolchain.
//!
//! The transport is `labstream-net` — a pure-Rust LSL core, an ordinary cargo dependency
//! with no C library to link or locate.  All inlet work happens on one worker thread
//! anyway, because pumping blocks: it re-resolves the stream, opens the inlet, and
//! loops draining samples, handing them to the shared [`LiveRing`] + [`XdfSpooler`]
//! and markers over an mpsc channel.  A [`WorkerHandle`] carries the stop flag and a
//! completion channel that delivers a [`SpoolSnapshot`] of the session file.
//!
//! Every stream of a session writes into **one** XDF file, so the workers share a spooler
//! behind a mutex rather than each owning a private one.

use std::sync::atomic::AtomicBool;
use std::sync::mpsc::Receiver;
use std::sync::Arc;
use anyhow::Result;
use crate::io::xdf::write::SpoolSnapshot;

/// `true` when built with the `lsl` feature (the LSL transport compiled in).  Callers check this
/// before offering / starting a live session.
pub const AVAILABLE: bool = cfg!(feature = "lsl");

/// Metadata for a resolved LSL stream, shown in the connect browser.  Owned and
/// feature-independent (it borrows no transport type) so it can cross threads freely
/// and exists in a build without the `lsl` feature.
#[derive(Clone, Debug)]
pub struct StreamDesc {
    pub name:          String,
    pub stream_type:   String,     // "EEG", "Markers", …
    pub source_id:     String,     // stable id used to re-resolve at connect
    pub sfreq:         f32,        // nominal rate; 0.0 for irregular (markers)
    pub channel_names: Vec<String>,
    /// Per-channel `(type, unit)` as *declared* in the stream's XML — either may be empty,
    /// which is the common case.  Kept raw here and resolved into semantics by
    /// [`StreamDesc::channel_meta`], so the discovery rules live in one place
    /// (`crate::signal`) rather than being spread across the LSL layer.
    pub channel_decl:  Vec<(String, String)>,
}

impl StreamDesc {
    pub fn n_channels(&self) -> usize { self.channel_names.len() }
    /// A continuous (rate-bearing) signal stream we can ingest.
    pub fn is_signal(&self) -> bool { self.sfreq > 0.0 && !self.channel_names.is_empty() }
    /// A candidate **marker** stream: irregular / string-valued (i.e. not an ingestible
    /// signal).  These are the streams the anchor can pull marker events from.
    pub fn is_marker(&self) -> bool { !self.is_signal() }
    /// A stable key identifying this stream for selection/re-resolve: the `source_id` when
    /// the producer sets one (the robust case), else the stream name.
    pub fn key(&self) -> &str {
        if self.source_id.is_empty() { &self.name } else { &self.source_id }
    }

    /// Resolve this stream's channels into semantics (kind / unit / group), from whatever
    /// it declared — falling back to the channel names when it declared nothing, which
    /// many devices do.  This is what stops an accelerometer being treated as microvolts.
    pub fn channel_meta(&self) -> Vec<crate::signal::ChannelMeta> {
        self.channel_names.iter().enumerate().map(|(i, name)| {
            let (ty, unit) = self.channel_decl.get(i)
                .map(|(t, u)| (t.as_str(), u.as_str()))
                .unwrap_or(("", ""));
            crate::signal::ChannelMeta::resolve(name, &self.stream_type, ty, unit)
        }).collect()
    }
}

/// A marker stream the session **anchor** records: which network stream to pull events from
/// (`desc`) and the spool stream id to write them to (`spool_id`).  A session captures one of
/// these per selected marker source — each recorded as its own XDF marker stream, and all
/// fanned (tagged by source) onto every signal stream's annotations.  Markers are session-wide
/// (LSL's usual model), so they're pulled once, on the anchor.
#[derive(Clone)]
pub struct MarkerStream {
    pub spool_id: crate::io::xdf::header::StreamId,
    pub desc:     StreamDesc,
}

/// A running acquisition worker: set [`stop`](Self::stop) to end it, then poll
/// [`done`](Self::done) for its snapshot of the session file (or an error string).
pub struct WorkerHandle {
    stop: Arc<AtomicBool>,
    pub done: Receiver<std::result::Result<SpoolSnapshot, String>>,
}

impl WorkerHandle {
    /// Signal the worker to stop; it finalizes the spool and reports on `done`.
    pub fn stop(&self) { self.stop.store(true, std::sync::atomic::Ordering::Relaxed); }
}

// ── With the `lsl` feature: the pure-Rust `labstream` API ─────────────────────────────
#[cfg(feature = "lsl")]
mod backend {
    use super::*;
    use std::sync::atomic::Ordering;
    use std::sync::mpsc::{self, Sender};
    use std::sync::Mutex;
    use std::time::Duration;
    use anyhow::{anyhow, Context};
    use labstream::{Buffer, Chunk, Inlet, Post, Query, StreamInfo};
    use crate::data::live::LiveRing;
    use crate::io::xdf::header::StreamId;
    use crate::io::xdf::write::XdfSpooler;

    /// A wait in seconds as a `Duration`; a negative wait is no wait.
    fn secs(s: f64) -> Duration { Duration::from_secs_f64(s.max(0.0)) }

    fn desc_from_info(info: &StreamInfo) -> StreamDesc {
        let n = info.channel_count();
        StreamDesc {
            name:          info.name().to_string(),
            stream_type:   info.stream_type().to_string(),
            source_id:     info.source_id().to_string(),
            sfreq:         info.rate() as f32,
            channel_names: (0..n).map(|i| format!("Ch{}", i + 1)).collect(),
            // Placeholders until `describe` reads the stream's real description tree.
            channel_decl:  vec![(String::new(), String::new()); n],
        }
    }

    /// Re-resolve a single stream by its `source_id` (or name) to a fresh `StreamInfo`.
    fn resolve_one(desc: &StreamDesc, wait_s: f64) -> Result<StreamInfo> {
        // `Query` escapes the value, so a stream whose name carries an apostrophe still
        // resolves instead of building a predicate that fails to parse.
        let query = if !desc.source_id.is_empty() {
            Query::source_id(&desc.source_id)
        } else {
            Query::name(&desc.name)
        };
        // `resolve_first` stops at the first answer: this asks for a *named* stream, so
        // there is no reason to burn the whole window.
        labstream::resolve_first(&query, secs(wait_s)).context("resolve failed")?
            .ok_or_else(|| anyhow!("stream '{}' no longer available", desc.name))
    }

    pub fn resolve(wait_s: f64) -> Result<Vec<StreamDesc>> {
        // "Every stream" is a query on the session, which is how liblsl's own resolve-all
        // is defined — not a wildcard.  `resolve_all` waits the whole window: the browser
        // wants everything that answers, and stopping at a count would cut off a slow host.
        let infos = labstream::resolve_all(&Query::session(), secs(wait_s))
            .context("resolve failed")?;
        Ok(infos.iter().map(desc_from_info).collect())
    }

    /// Fill in the stream's real channel labels + exact rate.  The description tree is not
    /// in a discovery answer — it travels on the data port — but `fetch` opens its own
    /// short-lived connection for it, so this never opens a feed.
    pub fn describe(desc: &StreamDesc, wait_s: f64) -> Result<StreamDesc> {
        let full = resolve_one(desc, wait_s)?
            .fetch(secs(wait_s)).context("read stream info")?;
        // `channels()` reads <label>, falls back to <name> (explorepy and others write
        // that), and pads to the channel count — the walk this module used to carry.
        let channels = full.channels();
        Ok(StreamDesc {
            channel_names: channels.iter().map(|c| c.label.clone()).collect(),
            channel_decl:  channels.iter().map(|c| (c.kind.clone(), c.unit.clone())).collect(),
            sfreq:         full.rate() as f32,
            ..desc.clone()
        })
    }

    pub fn spawn_worker(
        desc:           &StreamDesc,
        stream_id:      StreamId,
        ring:           Arc<Mutex<LiveRing>>,
        spool:          Arc<Mutex<XdfSpooler>>,
        markers:        Sender<(f64, String)>,
        marker_streams: Vec<super::MarkerStream>,
    ) -> Result<WorkerHandle> {
        let stop = Arc::new(AtomicBool::new(false));
        let (done_tx, done_rx) = mpsc::channel();
        let desc = desc.clone();
        let stop_w = stop.clone();
        // The marker spool ids to close alongside this stream when it stops.
        let marker_ids: Vec<StreamId> = marker_streams.iter().map(|m| m.spool_id).collect();
        std::thread::Builder::new().name("lsl-worker".into()).spawn(move || {
            let res = pump(&desc, stream_id, &ring, &spool, &markers, &marker_streams, &stop_w);
            // Close this stream either way: an errored worker has still recorded whatever it
            // got, and a footer is what lets the rest of the session read it back.  Unlike the
            // BDF spool there is nothing to patch, so nothing is lost by stopping early.
            let done = finish(&spool, stream_id, &marker_ids).map_err(|e| e.to_string());
            let done = match res {
                Ok(())  => done,
                // The worker's own failure is the more useful thing to report; the close
                // still happened above.
                Err(e)  => Err(e.to_string()),
            };
            let _ = done_tx.send(done);
        }).context("spawning lsl worker")?;
        Ok(WorkerHandle { stop, done: done_rx })
    }

    /// Close this worker's stream (and, for the anchor, the marker streams that die with it)
    /// and snapshot the file.
    fn finish(spool: &Arc<Mutex<XdfSpooler>>, stream_id: StreamId, marker_ids: &[StreamId])
        -> anyhow::Result<crate::io::xdf::write::SpoolSnapshot>
    {
        let mut g = spool.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        // Only the anchor pulls markers, so when it stops no more can arrive: its marker
        // streams end with it.
        for &m in marker_ids { let _ = g.finish_stream(m); }
        let len = g.finish_stream(stream_id)?;
        Ok(crate::io::xdf::write::SpoolSnapshot { path: g.path().to_path_buf(), stream_id, len })
    }

    /// At most this many samples in one drain, so a pass can't allocate without bound when
    /// the app falls behind a fast stream.  Whatever is left stays queued for the next one.
    const CHUNK_MAX: usize = 8192;

    /// Longest one signal pull waits for a first sample.  Data ends the wait at once, so this
    /// only matters for a quiet stream: it bounds how late `stop` is seen and how late a
    /// marker is picked up (≤ 20 ms, against ~16 ms for one UI frame).
    const PULL_WAIT: Duration = Duration::from_millis(20);

    /// The acquisition loop: open the signal inlet, pull chunks until `stop`, pushing
    /// samples to the ring + spool.  Only the session **anchor** carries `marker_streams` (the
    /// marker sources the user picked), so N signal streams don't each pull markers; the anchor
    /// stamps every marker onset on the session clock and sends them out.
    fn pump(
        desc:           &StreamDesc,
        stream_id:      StreamId,
        ring:           &Arc<Mutex<LiveRing>>,
        spool:          &Arc<Mutex<XdfSpooler>>,
        markers:        &Sender<(f64, String)>,
        marker_streams: &[super::MarkerStream],
        stop:           &Arc<AtomicBool>,
    ) -> Result<()> {
        let n_ch  = desc.n_channels();
        let sfreq = desc.sfreq.max(1e-6);
        let info  = resolve_one(desc, 5.0)?;
        // Clock sync already maps this inlet's timestamps onto the local clock (it adds the
        // measured offset), so every stream's `ts` share one timebase directly — the basis
        // of the session clock (see `crate::data::session_clock`).  We therefore take signal
        // stamps as-is; no manual correction (adding it again would double-count).
        // `Post::ALL` is exactly clock sync + dejitter + monotonize.
        let mut inlet = Inlet::builder(&info)
            .buffer(Buffer::Seconds(8.0))       // named unit: 8 s of slack, converted by rate
            .postprocess(Post::ALL)
            .open(secs(5.0))
            .context("open inlet")?;
        // One buffer for the whole session: `pull_chunk` fills it in place, so the loop
        // below allocates nothing per pass.
        let mut chunk = Chunk::<f32>::new(n_ch, CHUNK_MAX);
        let mut chans: Vec<Vec<f32>> = vec![Vec::with_capacity(CHUNK_MAX); n_ch];
        // Per-channel factor into display space (V → µV etc., `signal::uv_factor`), applied to
        // the *ring* copy only: the plot, scale and label then agree with a BDF/XDF of the same
        // data, while the XDF spool below keeps the stream's own declared units untouched.
        let to_display: Vec<f32> = desc.channel_meta().iter()
            .map(|m| crate::signal::uv_factor(&m.unit) as f32).collect();
        let needs_scale = to_display.iter().any(|&k| k != 1.0);
        let mut scaled: Vec<Vec<f32>> = if needs_scale { vec![Vec::with_capacity(CHUNK_MAX); n_ch] } else { Vec::new() };

        // One inlet per selected marker stream (irregular, string-valued) — only the anchor
        // carries any, so a multi-stream session pulls markers once.  Each is resolved by the
        // chosen stream's own id/name (so with several marker sources on the network the
        // recording captures exactly the ones the user picked) and records to its own XDF
        // marker stream (`spool_id`), tagged by source name when fanned to annotations.
        //
        // The marker inlet has no post-processing, so its stamps are in *its* clock; they are
        // mapped onto the local (session) clock with the inlet's measured offset.  The first
        // measurement is kept for the whole session — the offset keeps updating in the
        // background, but the recording wants one stable mapping.  That first measurement
        // takes a clock burst (~0.4 s with labstream 0.1.2), so it is *not* waited for here:
        // markers that arrive before it are held in `pending` and stamped once it lands.  Past
        // `deadline` (5 s, liblsl's own `time_correction` wait) the source is taken as
        // unmeasurable and maps with 0 — the old behaviour, now the exception rather than the
        // rule (a 200 ms wait here used to give 0 almost every time).
        struct MarkerIn {
            inlet:      Inlet,
            correction: Option<f64>,
            deadline:   std::time::Instant,
            pending:    Vec<(f64, String)>,
            spool_id:   StreamId,
            tag:        String,
        }
        const MARKER_OFFSET_WAIT: Duration = Duration::from_secs(5);
        let mut marker_ins: Vec<MarkerIn> = marker_streams.iter().filter_map(|ms| {
            let info  = resolve_one(&ms.desc, 0.5).ok()?;
            // Irregular, so this buffer is a plain sample count — `Buffer` says so in the
            // call rather than leaving the unit to the stream's rate.
            let inlet = Inlet::builder(&info)
                .buffer(Buffer::Samples(360))
                .open(secs(0.5))
                .ok()?;
            let correction = inlet.time_correction();
            Some(MarkerIn {
                inlet, correction,
                deadline: std::time::Instant::now() + MARKER_OFFSET_WAIT,
                pending:  Vec::new(),
                spool_id: ms.spool_id,
                tag:      ms.desc.name.clone(),
            })
        }).collect();
        let tag_markers = marker_ins.len() > 1;   // disambiguate only when several sources

        // Timestamp of the last sample stored, for dropped-sample detection.
        let mut last_ts: Option<f64> = None;

        while !stop.load(Ordering::Relaxed) {
            // Wait for data rather than poll for it: the pull returns as soon as the first
            // sample is queued (it never waits for the buffer to fill), and takes everything
            // queued by then.  The timeout only bounds how long a quiet stream holds the loop,
            // so `stop` and the marker inlets below are still served every `PULL_WAIT`.
            chunk.clear();
            inlet.pull_chunk(&mut chunk, PULL_WAIT).context("pull")?;
            let ts = chunk.timestamps();
            if chunk.is_empty() {
                // A source that ended for good, rather than one that is merely quiet: the
                // reader stopped *and* the queue drained.  An inlet opened with recovery
                // reconnects on its own, so reaching here means the stream is really gone.
                if inlet.is_finished() {
                    return Err(anyhow!("stream '{}' ended", desc.name));
                }
            } else {
                // Anchor this stream on the session clock the first time real data lands:
                // sample 0's (already ClockSync'd) local timestamp.  Set-once
                // (`set_first_local` ignores later calls), so the origin can't drift.
                if let Some(&first) = ts.first() {
                    ring.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
                        .set_first_local(first);
                }
                // ── Dropped samples ────────────────────────────────────────────────
                // The ring's only clock is the sample index (`time = index / sfreq`), so
                // samples lost in transit (device hiccup, network stall, an inlet buffer
                // overflow) must not be silently skipped: the samples after them would
                // slide earlier and every later timestamp — and marker — would be wrong.
                // LSL stamps each sample, so compare the chunk's first stamp against the
                // one we expect and reserve the missing indices as flagged filler.  The
                // plot then breaks its trace over them instead of drawing a straight line
                // across data that was never measured.
                if let (Some(prev), Some(&first)) = (last_ts, ts.first()) {
                    let missing = ((first - prev) * sfreq as f64).round() as i64 - 1;
                    // Ignore sub-sample jitter (≤ 0); cap absurd gaps at the ring depth —
                    // a longer stall has nothing recoverable to show anyway, and we must
                    // not try to allocate hours of filler.
                    if missing > 0 {
                        let cap = (crate::data::live::RING_SECONDS * sfreq as f64) as i64;
                        let n = missing.min(cap) as usize;
                        if missing > cap {
                            eprintln!("[lsl] stream stalled ~{:.1}s; {} samples lost",
                                (first - prev), missing);
                        }
                        ring.lock().unwrap_or_else(std::sync::PoisonError::into_inner).push_gap(n);
                        // Keep the spool's timeline true as well, so the recording doesn't
                        // compress the gap away.
                        //
                        // Written as zero-filled samples at the instants they *would* have
                        // arrived, rather than simply omitted. XDF could express the gap
                        // honestly as a hole in the timestamps, but a reader derives time from
                        // the sample index: a gap under the dejitter break threshold (~2 s at
                        // 250 Hz) would be absorbed by the fit and silently drag every later
                        // sample earlier. Filler keeps `index == time`, which is the invariant
                        // that actually matters. It is what the BDF spool did too.
                        let fill_ts: Vec<f64> =
                            (1..=n).map(|k| prev + k as f64 / sfreq as f64).collect();
                        let _ = spool.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
                            .push(stream_id, &vec![vec![0.0; n]; n_ch], &fill_ts);
                    }
                }
                last_ts = ts.last().copied();

                // Channel-major for the ring / spool.  `Chunk` stores sample-major and
                // hands out a channel directly, so the hand-written transpose is gone.
                // These buffers outlive the pass, so each one starts over: extending
                // them would re-send every earlier sample of the session on every tick.
                for (c, out) in chans.iter_mut().enumerate() {
                    out.clear();
                    out.extend(chunk.channel(c));
                }
                if needs_scale {
                    for ((dst, src), &k) in scaled.iter_mut().zip(&chans).zip(&to_display) {
                        dst.clear();
                        dst.extend(src.iter().map(|&v| v * k));
                    }
                    ring.lock().unwrap_or_else(std::sync::PoisonError::into_inner).push(&scaled);
                } else {
                    ring.lock().unwrap_or_else(std::sync::PoisonError::into_inner).push(&chans);
                }
                // `ts` is already ClockSync-corrected (see the postprocessing above), which is
                // exactly why the file carries no ClockOffset chunks — a reader applying them
                // would correct these a second time.  See `io/xdf/write.rs`.
                let _ = spool.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(stream_id, &chans, ts);
            }

            // Markers: stamp on the session clock.  The anchor's first sample is session
            // `t = 0`, so a marker's session onset is its (corrected) timestamp minus the
            // anchor's `first_local`.  Falls back to the write head until the first sample
            // has anchored the clock.  Poll every marker inlet, draining each tick's burst.
            for mi in marker_ins.iter_mut() {
                // `Duration::ZERO` is a non-blocking pull: `None` means nothing waiting, so
                // this drains the tick's burst and moves on.  `pull_text` renders a numeric
                // marker as its number — hardware trigger boxes publish integer streams —
                // rather than dropping it.
                while let Some((at, values)) = mi.inlet.pull_text(Duration::ZERO).ok().flatten() {
                    let text = values.first().map(|t| t.trim()).unwrap_or_default().to_string();
                    if text.is_empty() { continue }
                    mi.pending.push((at, text));
                }
                // Fix the session's offset for this source the first time one is measured
                // (see `MarkerIn`); until then its markers wait in `pending`.
                if mi.correction.is_none() {
                    mi.correction = mi.inlet.time_correction();
                    if mi.correction.is_none() && std::time::Instant::now() >= mi.deadline {
                        eprintln!("[lsl] marker stream '{}': no clock offset after {}s; \
                                   its markers use the source clock", mi.tag,
                                   MARKER_OFFSET_WAIT.as_secs());
                        mi.correction = Some(0.0);
                    }
                }
                let Some(correction) = mi.correction else { continue };
                for (at, text) in mi.pending.drain(..) {
                    let stamped = at + correction;
                    let r = ring.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    let onset = match r.first_local() {
                        Some(first) => stamped - first,
                        None        => r.total() as f64 / sfreq as f64,
                    };
                    drop(r);
                    // Into the file on the same clock as the samples (this source's own marker
                    // stream), so the recording is self-contained and preserves provenance.
                    let _ = spool.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
                        .push_marker(mi.spool_id, stamped, &text);
                    // Fan to the annotation overlay; tag with the source when several marker
                    // streams share the timeline so they stay distinguishable.
                    let text = if tag_markers { format!("[{}] {}", mi.tag, text) } else { text };
                    let _ = markers.send((onset.max(0.0), text));
                }
            }
        }
        Ok(())
    }
}

// ── Public API (dispatches to the backend or a stub) ───────────────────────────

/// Resolve visible LSL streams (core metadata only; labels are filled in by
/// [`describe`] at connect time).
pub fn resolve(wait_s: f64) -> Result<Vec<StreamDesc>> {
    #[cfg(feature = "lsl")] { backend::resolve(wait_s) }
    #[cfg(not(feature = "lsl"))] { let _ = wait_s; Err(unavailable()) }
}

/// Fill in a stream's real channel labels + exact rate by opening it briefly.
pub fn describe(desc: &StreamDesc, wait_s: f64) -> Result<StreamDesc> {
    #[cfg(feature = "lsl")] { backend::describe(desc, wait_s) }
    #[cfg(not(feature = "lsl"))] { let _ = (desc, wait_s); Err(unavailable()) }
}

/// Start pumping `desc` into `ring` + the session's shared `spool` (as stream `stream_id`),
/// sending markers `(onset_s, text)` over `markers`.
///
/// `marker_streams` is non-empty only for a session's **anchor** stream — the one that owns the
/// file's marker streams and stamps onsets on the session clock.  Each entry pulls one marker
/// source (the user's picks in the connect browser) into its own XDF marker stream; an empty
/// list records no markers.  Returns a handle to stop it and collect a [`SpoolSnapshot`].
#[cfg(feature = "lsl")]
pub fn spawn_worker(
    desc:           &StreamDesc,
    stream_id:      crate::io::xdf::header::StreamId,
    ring:           Arc<std::sync::Mutex<crate::data::live::LiveRing>>,
    spool:          Arc<std::sync::Mutex<crate::io::xdf::write::XdfSpooler>>,
    markers:        std::sync::mpsc::Sender<(f64, String)>,
    marker_streams: Vec<MarkerStream>,
) -> Result<WorkerHandle> {
    backend::spawn_worker(desc, stream_id, ring, spool, markers, marker_streams)
}

#[cfg(not(feature = "lsl"))]
pub fn spawn_worker(
    _desc:           &StreamDesc,
    _stream_id:      crate::io::xdf::header::StreamId,
    _ring:           Arc<std::sync::Mutex<crate::data::live::LiveRing>>,
    _spool:          Arc<std::sync::Mutex<crate::io::xdf::write::XdfSpooler>>,
    _markers:        std::sync::mpsc::Sender<(f64, String)>,
    _marker_streams: Vec<MarkerStream>,
) -> Result<WorkerHandle> {
    Err(unavailable())
}

#[cfg(not(feature = "lsl"))]
fn unavailable() -> anyhow::Error {
    anyhow::anyhow!("built without LSL support — rebuild with `--features lsl`")
}
