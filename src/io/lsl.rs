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

// ── With the `lsl` feature: the pure-Rust `labstream-net` core ───────────────────────
#[cfg(feature = "lsl")]
mod backend {
    use super::*;
    use std::sync::atomic::Ordering;
    use std::sync::mpsc::{self, Sender};
    use std::sync::Mutex;
    use std::time::Duration;
    use anyhow::{anyhow, Context};
    use labstream_net::{Inlet, StreamInfo};
    use labstream_wire::{Sample, Value};
    use crate::data::live::LiveRing;
    use crate::io::xdf::header::StreamId;
    use crate::io::xdf::write::XdfSpooler;

    /// A wait in seconds as a `Duration`; a negative wait is no wait.
    fn secs(s: f64) -> Duration { Duration::from_secs_f64(s.max(0.0)) }

    /// Walk the stream's `<channels>` description for each channel's label, and — the part
    /// that makes a modality self-describing — its declared `type` and `unit`.  Any of the
    /// three may be absent; a device that publishes nothing still yields usable names, and
    /// the kind is then inferred from those (see `crate::signal`).
    fn channel_decls(desc: &labstream_net::desc::Node, n: usize) -> (Vec<String>, Vec<(String, String)>) {
        let (mut names, mut decls) = (Vec::with_capacity(n), Vec::with_capacity(n));
        let channels = desc.child("channels").map(|c| c.children.as_slice()).unwrap_or(&[]);
        for ch in channels.iter().filter(|c| c.name == "channel").take(n) {
            // LSL's convention is <label>, but a great many producers write <name> instead
            // (explorepy among them) — reading only <label> silently drops every channel
            // name and leaves us with "Ch1…ChN", which then defeats name-based inference.
            // Accept either.
            let mut label = ch.child_value_of("label").trim();
            if label.is_empty() { label = ch.child_value_of("name").trim(); }
            names.push(if label.is_empty() { format!("Ch{}", names.len() + 1) } else { label.to_string() });
            decls.push((ch.child_value_of("type").to_string(), ch.child_value_of("unit").to_string()));
        }
        while names.len() < n {
            names.push(format!("Ch{}", names.len() + 1));
            decls.push((String::new(), String::new()));
        }
        (names, decls)
    }

    fn desc_from_info(info: &StreamInfo) -> StreamDesc {
        let n = info.channel_count as usize;
        StreamDesc {
            name:          info.name.clone(),
            stream_type:   info.stream_type.clone(),
            source_id:     info.source_id.clone(),
            sfreq:         info.nominal_srate as f32,
            channel_names: (0..n).map(|i| format!("Ch{}", i + 1)).collect(),
            // Placeholders until `describe` reads the stream's real description tree.
            channel_decl:  vec![(String::new(), String::new()); n],
        }
    }

    /// Re-resolve a single stream by its `source_id` (or name) to a fresh `StreamInfo`.
    fn resolve_one(desc: &StreamDesc, wait_s: f64) -> Result<StreamInfo> {
        let pred = if !desc.source_id.is_empty() {
            format!("source_id='{}'", desc.source_id)
        } else {
            format!("name='{}'", desc.name)
        };
        // One hit is enough here: this asks for a *named* stream, so the first answer
        // ends the wait instead of burning the whole window.
        let hits = labstream_net::resolve(&pred, 1, secs(wait_s)).context("resolve failed")?;
        hits.into_iter().next().ok_or_else(|| anyhow!("stream '{}' no longer available", desc.name))
    }

    pub fn resolve(wait_s: f64) -> Result<Vec<StreamDesc>> {
        // "Every stream" is a query on the session, which is how liblsl's own resolve-all
        // is defined — not a wildcard.  `usize::MAX` means *never stop early*: the browser
        // wants everything that answers inside the window, and any finite minimum would
        // return as soon as that many replied.
        let query = format!("session_id='{}'", labstream_net::config::get().session_id);
        let infos = labstream_net::resolve(&query, usize::MAX, secs(wait_s)).context("resolve failed")?;
        Ok(infos.iter().map(desc_from_info).collect())
    }

    /// Fill in the stream's real channel labels + exact rate.  The description tree is not
    /// in a discovery answer — it travels on the data port — but reading it is its own
    /// short-lived connection, so this never opens a feed.
    pub fn describe(desc: &StreamDesc, wait_s: f64) -> Result<StreamDesc> {
        let info = resolve_one(desc, wait_s)?;
        let full = labstream_net::read_fullinfo(&info, secs(wait_s)).context("read stream info")?;
        let n = full.channel_count as usize;
        let (channel_names, channel_decl) = channel_decls(&full.desc, n);
        Ok(StreamDesc {
            channel_names,
            channel_decl,
            sfreq: full.nominal_srate as f32,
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

    /// Take everything the inlet has buffered right now, sample-major, as
    /// `(samples, timestamps)`.
    ///
    /// `labstream-net` hands out one sample at a time; liblsl had `pull_chunk`.  Draining what is
    /// already queued is the same thing — a `Duration::ZERO` pull never blocks, and the
    /// post-processing stages run per sample inside `pull` either way — and it keeps the
    /// caller's chunk-at-a-time shape, which is what the gap detection below reasons about.
    fn pull_chunk(inlet: &mut Inlet, n_ch: usize) -> Result<(Vec<Vec<f32>>, Vec<f64>)> {
        let take = inlet.samples_available().min(CHUNK_MAX);
        let (mut samples, mut ts) = (Vec::with_capacity(take), Vec::with_capacity(take));
        for _ in 0..take {
            let Some(s) = inlet.pull(Duration::ZERO).context("pull")? else { break };
            let mut row = Vec::with_capacity(n_ch);
            row.extend(s.values.iter().take(n_ch).map(value_f32));
            row.resize(n_ch, 0.0);          // a short sample pads, as the transpose used to
            samples.push(row);
            ts.push(s.timestamp);
        }
        Ok((samples, ts))
    }

    /// One channel value as the plot's `f32`.  A signal stream carries floats or integers;
    /// a string value has no numeric reading and lands as 0.0.
    fn value_f32(v: &Value) -> f32 {
        match *v {
            Value::F32(x) => x,
            Value::F64(x) => x as f32,
            Value::I8(x)  => x as f32,
            Value::I16(x) => x as f32,
            Value::I32(x) => x as f32,
            Value::I64(x) => x as f32,
            Value::Str(_) => 0.0,
        }
    }

    /// A marker sample's text, or `None` when it carries nothing worth showing.
    ///
    /// Most marker streams are string-valued, but integer trigger streams are common enough
    /// (hardware trigger boxes publish them), so a numeric marker is rendered as its number
    /// rather than dropped.
    fn marker_text(s: &Sample) -> Option<String> {
        let text = match s.values.first()? {
            Value::Str(b) => String::from_utf8_lossy(b).trim().to_string(),
            v             => value_f32(v).to_string(),
        };
        (!text.is_empty()).then_some(text)
    }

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
        // liblsl sizes an inlet's buffer in *seconds* for a rate-bearing stream; `labstream-net`
        // sizes it in samples, so convert with the nominal rate — the same 8 s of slack.
        let buffered = ((8.0 * sfreq as f64).ceil() as i64).clamp(1, 1 << 22) as i32;
        let mut inlet = Inlet::open_recovering(&info, secs(5.0), buffered)
            .context("open inlet")?;
        // Clock sync already maps this inlet's timestamps onto the local clock (it adds the
        // measured offset), so every stream's `ts` share one timebase directly — the basis
        // of the session clock (see `crate::data::session_clock`).  We therefore take signal
        // stamps as-is; no manual correction (adding it again would double-count).
        // `set_postprocessing_all` is exactly clock sync + dejitter + monotonize.
        inlet.set_postprocessing_all();

        // One inlet per selected marker stream (irregular, string-valued) — only the anchor
        // carries any, so a multi-stream session pulls markers once.  Each is resolved by the
        // chosen stream's own id/name (so with several marker sources on the network the
        // recording captures exactly the ones the user picked) and records to its own XDF
        // marker stream (`spool_id`), tagged by source name when fanned to annotations.
        struct MarkerIn { inlet: Inlet, correction: f64, spool_id: StreamId, tag: String }
        let mut marker_ins: Vec<MarkerIn> = marker_streams.iter().filter_map(|ms| {
            let info  = resolve_one(&ms.desc, 0.5).ok()?;
            // Irregular, so this buffer is a plain sample count either way.
            let inlet = Inlet::open_recovering(&info, secs(0.5), 360).ok()?;
            // The marker inlet has no post-processing, so its stamps are in *its* clock; map
            // them onto the local (session) clock explicitly.  Measured once here, as before
            // — the offset keeps updating in the background but the recording wants one
            // stable mapping for the session.
            let correction = inlet.wait_for_time_correction(Duration::from_millis(200)).unwrap_or(0.0);
            Some(MarkerIn { inlet, correction, spool_id: ms.spool_id, tag: ms.desc.name.clone() })
        }).collect();
        let tag_markers = marker_ins.len() > 1;   // disambiguate only when several sources

        // Timestamp of the last sample stored, for dropped-sample detection.
        let mut last_ts: Option<f64> = None;

        while !stop.load(Ordering::Relaxed) {
            // Signal chunk: (samples, timestamps); samples[i] is one sample's channels.
            let (samples, ts) = pull_chunk(&mut inlet, n_ch)?;
            if samples.is_empty() {
                // A source that ended for good, rather than one that is merely quiet: the
                // reader stopped *and* the queue drained.  An inlet opened with recovery
                // reconnects on its own, so reaching here means the stream is really gone.
                if inlet.is_finished() {
                    return Err(anyhow!("stream '{}' ended", desc.name));
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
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

                // Transpose sample-major → channel-major for the ring / spool.
                let mut chans = vec![Vec::with_capacity(samples.len()); n_ch];
                for s in &samples {
                    for (ch, out) in chans.iter_mut().enumerate() {
                        out.push(s.get(ch).copied().unwrap_or(0.0));
                    }
                }
                ring.lock().unwrap_or_else(std::sync::PoisonError::into_inner).push(&chans);
                // `ts` is already ClockSync-corrected (see the postprocessing above), which is
                // exactly why the file carries no ClockOffset chunks — a reader applying them
                // would correct these a second time.  See `io/xdf/write.rs`.
                let _ = spool.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(stream_id, &chans, &ts);
            }

            // Markers: stamp on the session clock.  The anchor's first sample is session
            // `t = 0`, so a marker's session onset is its (corrected) timestamp minus the
            // anchor's `first_local`.  Falls back to the write head until the first sample
            // has anchored the clock.  Poll every marker inlet, draining each tick's burst.
            for mi in marker_ins.iter_mut() {
                // `Duration::ZERO` is a non-blocking pull: `None` means nothing waiting, so
                // this drains the tick's burst and moves on.
                while let Some(sample) = mi.inlet.pull(Duration::ZERO).ok().flatten() {
                    let Some(text) = marker_text(&sample) else { continue };
                    let stamped = sample.timestamp + mi.correction;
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
