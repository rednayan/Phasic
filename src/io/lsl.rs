//! Lab Streaming Layer (LSL) ingest — real-time acquisition of an EEG stream (and
//! an optional marker stream) into the live ring buffer + disk spool.
//!
//! Everything the app calls is defined here with a feature-independent signature:
//! [`StreamDesc`] (a resolved stream's metadata), [`resolve`]/[`describe`] (browse),
//! and [`spawn_worker`] (start pumping).  Only the bodies that touch `liblsl` are
//! behind `#[cfg(feature = "lsl")]`; without the feature they return a clear "built
//! without LSL support" error, and [`AVAILABLE`] is `false`.  Callers guard on
//! `AVAILABLE` before constructing a session, so the ring / source / spooler code
//! stays reachable-and-compiled (and unit-tested) with no native toolchain.
//!
//! `liblsl`'s `StreamInlet` is `!Send`, so *all* inlet work happens on one worker
//! thread: it re-resolves the stream, opens the inlet, and loops pulling chunks,
//! handing samples to the shared [`LiveRing`] + [`XdfSpooler`] and markers over an
//! mpsc channel.  A [`WorkerHandle`] carries the stop flag and a completion channel
//! that delivers a [`SpoolSnapshot`] of the session file.
//!
//! Every stream of a session writes into **one** XDF file, so the workers share a spooler
//! behind a mutex rather than each owning a private one.

use std::sync::atomic::AtomicBool;
use std::sync::mpsc::Receiver;
use std::sync::Arc;
use anyhow::Result;
use crate::io::xdf::write::SpoolSnapshot;

/// `true` when built with the `lsl` feature (liblsl linked in).  Callers check this
/// before offering / starting a live session.
pub const AVAILABLE: bool = cfg!(feature = "lsl");

/// Metadata for a resolved LSL stream, shown in the connect browser.  Owned (no
/// borrow of the `!Send` `StreamInfo`) so it can cross threads freely.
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

// ── With the `lsl` feature: real liblsl FFI ────────────────────────────────────
#[cfg(feature = "lsl")]
mod backend {
    use super::*;
    use std::sync::atomic::Ordering;
    use std::sync::mpsc::{self, Sender};
    use std::sync::Mutex;
    use anyhow::{anyhow, Context};
    use lsl::{Pullable, StreamInlet, StreamInfo};
    use crate::data::live::LiveRing;
    use crate::io::xdf::header::StreamId;
    use crate::io::xdf::write::XdfSpooler;

    /// Extract channel labels from a full `StreamInfo`'s XML description, falling
    /// back to `Ch1..ChN` when the stream omits them.
    /// Walk the stream's `<channels>` XML for each channel's label, and — the part that
    /// makes a modality self-describing — its declared `type` and `unit`.  Any of the
    /// three may be absent; a device that publishes nothing still yields usable names, and
    /// the kind is then inferred from those (see `crate::signal`).
    fn channel_decls(info: &mut StreamInfo, n: usize) -> (Vec<String>, Vec<(String, String)>) {
        let (mut names, mut decls) = (Vec::with_capacity(n), Vec::with_capacity(n));
        let mut ch = info.desc().child("channels").child("channel");
        while !ch.empty() && names.len() < n {
            // LSL's convention is <label>, but a great many producers write <name> instead
            // (explorepy among them) — reading only <label> silently drops every channel
            // name and leaves us with "Ch1…ChN", which then defeats name-based inference.
            // Accept either.
            let mut label = ch.child_value_named("label");
            if label.trim().is_empty() {
                label = ch.child_value_named("name");
            }
            let label = label.trim().to_string();
            names.push(if label.is_empty() { format!("Ch{}", names.len() + 1) } else { label });
            decls.push((ch.child_value_named("type"), ch.child_value_named("unit")));
            ch = ch.next_sibling_named("channel");
        }
        while names.len() < n {
            names.push(format!("Ch{}", names.len() + 1));
            decls.push((String::new(), String::new()));
        }
        (names, decls)
    }

    fn desc_from_info(info: &StreamInfo) -> StreamDesc {
        let n = info.channel_count().max(0) as usize;
        StreamDesc {
            name:          info.stream_name(),
            stream_type:   info.stream_type(),
            source_id:     info.source_id(),
            sfreq:         info.nominal_srate() as f32,
            channel_names: (0..n).map(|i| format!("Ch{}", i + 1)).collect(),
            // Placeholders until `describe` opens the stream and reads its real XML.
            channel_decl:  vec![(String::new(), String::new()); n],
        }
    }

    /// Re-resolve a single stream by its `source_id` (or name) to a fresh
    /// `StreamInfo` on the current thread.
    fn resolve_one(desc: &StreamDesc, wait_s: f64) -> Result<StreamInfo> {
        let pred = if !desc.source_id.is_empty() {
            format!("source_id='{}'", desc.source_id)
        } else {
            format!("name='{}'", desc.name)
        };
        let hits = lsl::resolve_bypred(&pred, 1, wait_s).map_err(|e| anyhow!("resolve failed: {e}"))?;
        hits.into_iter().next().ok_or_else(|| anyhow!("stream '{}' no longer available", desc.name))
    }

    pub fn resolve(wait_s: f64) -> Result<Vec<StreamDesc>> {
        let infos = lsl::resolve_streams(wait_s).map_err(|e| anyhow!("resolve failed: {e}"))?;
        Ok(infos.iter().map(desc_from_info).collect())
    }

    /// Open the stream briefly to read its full info (real channel labels + exact
    /// rate), then close.
    pub fn describe(desc: &StreamDesc, wait_s: f64) -> Result<StreamDesc> {
        let info  = resolve_one(desc, wait_s)?;
        let inlet = StreamInlet::new(&info, 1, 0, true).map_err(|e| anyhow!("open inlet: {e}"))?;
        let mut full = inlet.info(wait_s).map_err(|e| anyhow!("read stream info: {e}"))?;
        let n = full.channel_count().max(0) as usize;
        let (channel_names, channel_decl) = channel_decls(&mut full, n);
        Ok(StreamDesc {
            channel_names,
            channel_decl,
            sfreq: full.nominal_srate() as f32,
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
        let inlet = StreamInlet::new(&info, 8, 0, true).map_err(|e| anyhow!("open inlet: {e}"))?;
        // `ClockSync` already maps this inlet's timestamps onto the local clock (it is
        // "equivalent to adding time_correction() to the timestamps"), so every stream's
        // `ts` share one timebase directly — the basis of the session clock (see
        // `crate::data::session_clock`).  We therefore take signal stamps as-is; no manual
        // correction (adding it again would double-count).
        let _ = inlet.set_postprocessing(&[lsl::ProcessingOption::ClockSync,
                                           lsl::ProcessingOption::Dejitter,
                                           lsl::ProcessingOption::Monotonize]);

        // One inlet per selected marker stream (irregular, string-valued) — only the anchor
        // carries any, so a multi-stream session pulls markers once.  Each is resolved by the
        // chosen stream's own id/name (so with several marker sources on the network the
        // recording captures exactly the ones the user picked) and records to its own XDF
        // marker stream (`spool_id`), tagged by source name when fanned to annotations.
        struct MarkerIn { inlet: StreamInlet, correction: f64, spool_id: StreamId, tag: String }
        let marker_ins: Vec<MarkerIn> = marker_streams.iter().filter_map(|ms| {
            let info  = resolve_one(&ms.desc, 0.5).ok()?;
            let inlet = StreamInlet::new(&info, 360, 0, true).ok()?;
            // The marker inlet has no post-processing, so its stamps are in *its* clock; map
            // them onto the local (session) clock explicitly.
            let correction = inlet.time_correction(0.2).unwrap_or(0.0);
            Some(MarkerIn { inlet, correction, spool_id: ms.spool_id, tag: ms.desc.name.clone() })
        }).collect();
        let tag_markers = marker_ins.len() > 1;   // disambiguate only when several sources

        // Timestamp of the last sample stored, for dropped-sample detection.
        let mut last_ts: Option<f64> = None;

        while !stop.load(Ordering::Relaxed) {
            // Signal chunk: (samples, timestamps); samples[i] is one sample's channels.
            let (samples, ts): (Vec<Vec<f32>>, Vec<f64>) =
                inlet.pull_chunk().map_err(|e| anyhow!("pull: {e}"))?;
            if samples.is_empty() {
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
            for mi in &marker_ins {
                loop {
                    let Ok((sample, t)) = Pullable::<String>::pull_sample(&mi.inlet, 0.0) else { break };
                    // An empty pull is LSL's "no marker waiting" — stop draining this inlet.
                    let Some(text) = sample.into_iter().next().filter(|s| !s.is_empty()) else { break };
                    let stamped = t + mi.correction;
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
    anyhow::anyhow!("built without LSL support — rebuild with `--features lsl` (needs CMake + a C++ toolchain)")
}
