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
use std::sync::{Arc, Mutex};
use anyhow::Result;

/// Shared optional XDF spooler for a live session: `None` while monitoring, `Some(spooler)`
/// while an explicit recording is active.  Toggled by the UI without reconnecting workers.
pub type LiveSpool = Arc<Mutex<Option<crate::io::xdf::write::XdfSpooler>>>;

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

/// Optional `select/1` channel subset and integer decimation factor requested at
/// connect time.  A `labstream` outlet projects the channels and applies a low-pass
/// FIR decimator before sending; a plain `liblsl` outlet ignores the offer and delivers
/// the full stream.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StreamSelect {
    /// 0-based channel indices to request.  Empty means "all channels".
    pub channels: Vec<usize>,
    /// Integer decimation factor (`0` or `1` = native rate, `2` = half rate, …).
    pub decimate: u32,
}

impl StreamSelect {
    /// `true` when either a channel subset or decimation > 1 is requested.
    pub fn is_active(&self) -> bool {
        !self.channels.is_empty() || self.decimate > 1
    }

    /// Effective integer decimation factor (always ≥ 1).
    pub fn factor(&self) -> u32 {
        self.decimate.max(1)
    }
}

/// Process-wide opt-in transport encryption mode (`enc/1`, X25519 + ChaCha20-Poly1305).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EncMode {
    /// Disabled (plain LSL / labstream defaults).
    #[default]
    Off,
    /// Encrypt with `labstream` peers that also enable `enc/1`; fall back to plain LSL otherwise.
    Opportunistic,
    /// Require `enc/1` and refuse unencrypted peers.
    Required,
}

/// Apply the process-wide `enc/1` transport encryption policy for subsequent LSL connections.
pub fn set_encryption(mode: EncMode, psk: &str) {
    #[cfg(feature = "lsl")]
    {
        use labstream::enc::{self, EncryptionPolicy};
        let key = (!psk.trim().is_empty()).then(|| psk.trim().to_string());
        let policy = match mode {
            EncMode::Off           => EncryptionPolicy::off(),
            EncMode::Opportunistic => EncryptionPolicy::opportunistic(key),
            EncMode::Required      => EncryptionPolicy::required(key),
        };
        enc::set_runtime_policy(Some(policy));
    }
    #[cfg(not(feature = "lsl"))]
    { let _ = (mode, psk); }
}

/// An opened LSL signal inlet ready to hand to [`spawn_worker`].  Feature-independent
/// wrapper so `App` can carry it across threads without `#[cfg(feature = "lsl")]`
/// spreading into the UI layer.
pub struct OpenInlet {
    #[cfg(feature = "lsl")]
    inlet: labstream::Inlet,
    /// `true` when the outlet accepted a requested `select/1` projection/decimation.
    pub select_accepted: bool,
}

/// Outcome of one LSL network diagnostic check (feature-independent mirror of
/// `labstream::doctor::Status`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DoctorStatus {
    Ok,
    Warn,
    Fail,
}

/// One diagnostic check from [`diagnose`].
#[derive(Clone, Debug)]
pub struct DoctorCheck {
    pub name:    String,
    pub status:  DoctorStatus,
    pub summary: String,
    pub cause:   Option<String>,
    pub fix:     Option<String>,
}

/// Structured LSL network diagnostic report from [`diagnose`].
#[derive(Clone, Debug)]
pub struct DoctorReport {
    pub session_id:         String,
    pub features:           Vec<String>,
    pub fallback_discovery: String,
    pub streams_found:      usize,
    pub checks:             Vec<DoctorCheck>,
}

impl DoctorReport {
    pub fn has_failures(&self) -> bool {
        self.checks.iter().any(|c| c.status == DoctorStatus::Fail)
    }
}

/// A running acquisition worker: set [`stop`](Self::stop) to end it, then poll
/// [`done`](Self::done) for completion (or an error string).
pub struct WorkerHandle {
    stop: Arc<AtomicBool>,
    pub done: Receiver<std::result::Result<(), String>>,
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
    use labstream::{Buffer, Chunk, Inlet, InletHealth, Post, Query, StreamInfo};
    use crate::data::live::{LinkHealth, LiveMetadataEntry, LiveRing, TransportKind};
    use crate::io::xdf::header::StreamId;

    fn to_link_health(h: InletHealth, live_metadata: bool) -> LinkHealth {
        let transport = if h.on_shm {
            TransportKind::Shm
        } else if h.on_udp {
            TransportKind::Udp
        } else {
            TransportKind::Tcp
        };
        LinkHealth {
            transport,
            connected:         h.connected,
            latency_s:         h.latency,
            lost_wire:         h.lost,
            dropped_buf:       h.dropped,
            resent:            h.resent,
            recoveries:        h.recoveries,
            compressed:        h.compressed,
            compression_ratio: h.compression_ratio,
            encrypted:         h.encrypted,
            clock_drift:       h.clock_drift,
            clock_uncertainty: h.clock_uncertainty,
            buffered:          h.buffered,
            buffer_capacity:   h.buffer_capacity,
            live_metadata,
        }
    }

    pub fn diagnose(peers: &[String], timeout_s: f64) -> Result<DoctorReport> {
        let opts = labstream::doctor::Options {
            peers:   peers.to_vec(),
            timeout: secs(timeout_s),
        };
        let rep = labstream::doctor::diagnose(&opts);
        let checks = rep.checks.into_iter().map(|c| DoctorCheck {
            name:    c.name,
            status:  match c.status {
                labstream::doctor::Status::Ok   => DoctorStatus::Ok,
                labstream::doctor::Status::Warn => DoctorStatus::Warn,
                labstream::doctor::Status::Fail => DoctorStatus::Fail,
            },
            summary: c.summary,
            cause:   c.cause,
            fix:     c.fix,
        }).collect();
        Ok(DoctorReport {
            session_id:         rep.session_id,
            features:           rep.features,
            fallback_discovery: rep.fallback_discovery.as_str().to_string(),
            streams_found:      rep.streams.len(),
            checks,
        })
    }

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
        Ok(desc_from_full(desc, &full))
    }

    fn desc_from_full(base: &StreamDesc, full: &StreamInfo) -> StreamDesc {
        // `channels()` reads <label>, falls back to <name> (explorepy and others write
        // that), and pads to the channel count — the walk this module used to carry.
        let channels = full.channels();
        StreamDesc {
            channel_names: channels.iter().map(|c| c.label.clone()).collect(),
            channel_decl:  channels.iter().map(|c| (c.kind.clone(), c.unit.clone())).collect(),
            sfreq:         full.rate() as f32,
            ..base.clone()
        }
    }

    /// Resolve, fetch full XML, and open a signal inlet with optional `select/1` channel
    /// projection and decimation.  Returns the **negotiated** [`StreamDesc`] (with the
    /// projected channels and decimated rate when the outlet accepted `select/1`, or the
    /// full stream if a `liblsl` outlet ignored it) alongside the ready [`OpenInlet`].
    pub fn open(desc: &StreamDesc, select: &StreamSelect, wait_s: f64)
        -> Result<(StreamDesc, OpenInlet)>
    {
        let resolved = resolve_one(desc, wait_s)?;
        // Fetch `<desc><channels>` for real channel labels/units/types.  Keep `resolved`
        // for `Inlet::builder` below: `LSL:fullinfo` XML omits the client-observed peer
        // IP (`v4address`/`v6address`), so opening from `full` would lose remote/IPv6
        // endpoints and fall back to `127.0.0.1`.
        let full = resolved.fetch(secs(wait_s)).context("read stream info")?;
        // Clock sync already maps this inlet's timestamps onto the local clock (it adds the
        // measured offset), so every stream's `ts` share one timebase directly — the basis
        // of the session clock (see `crate::data::session_clock`).  We therefore take signal
        // stamps as-is; no manual correction (adding it again would double-count).
        // `Post::ALL` is clock sync + dejitter + monotonize; `Post::DRIFT` adds Huber-weighted
        // linear drift estimation (removing the 2 s burst step), and `Post::DEVICE_DELAY`
        // subtracts `<desc><synchronization><offset_mean>` when the source declares one.
        let mut b = Inlet::builder(&resolved)
            .buffer(Buffer::Seconds(8.0))
            .postprocess(Post::ALL | Post::DRIFT | Post::DEVICE_DELAY);
        if !select.channels.is_empty() {
            b = b.channels(select.channels.iter().copied());
        }
        if select.factor() > 1 {
            b = b.decimate(select.factor());
        }
        let inlet = b.open(secs(wait_s)).context("open inlet")?;
        let active_sel = inlet.selection();
        let select_accepted = active_sel.is_some();
        let all_channels = full.channels();
        let kept: Vec<_> = match active_sel.as_ref().filter(|s| !s.channels.is_empty()) {
            Some(sel) => sel.channels.iter()
                .filter_map(|&idx| all_channels.get(idx as usize).cloned())
                .collect(),
            None => all_channels,
        };
        let negotiated = StreamDesc {
            channel_names: kept.iter().map(|c| c.label.clone()).collect(),
            channel_decl:  kept.iter().map(|c| (c.kind.clone(), c.unit.clone())).collect(),
            sfreq:         inlet.info().rate() as f32,
            ..desc.clone()
        };
        Ok((negotiated, OpenInlet { inlet, select_accepted }))
    }

    pub fn spawn_worker(
        desc:           &StreamDesc,
        opened:         OpenInlet,
        stream_id:      StreamId,
        ring:           Arc<Mutex<LiveRing>>,
        spool:          LiveSpool,
        markers:        Sender<(f64, String)>,
        marker_streams: Vec<super::MarkerStream>,
    ) -> Result<WorkerHandle> {
        let stop = Arc::new(AtomicBool::new(false));
        let (done_tx, done_rx) = mpsc::channel();
        let desc = desc.clone();
        let stop_w = stop.clone();
        // The marker spool ids to close alongside this stream if a recording is active when
        // it stops.
        let marker_ids: Vec<StreamId> = marker_streams.iter().map(|m| m.spool_id).collect();
        std::thread::Builder::new().name("lsl-worker".into()).spawn(move || {
            let res = pump(&desc, opened.inlet, stream_id, &ring, &spool, &markers, &marker_streams, &stop_w);
            // If a recording is active when this worker exits, flush its stream footer so
            // partial data is intact before the session opens the Save As dialog.
            if let Some(ref mut g) = *spool.lock().unwrap_or_else(std::sync::PoisonError::into_inner) {
                for &m in &marker_ids { let _ = g.finish_stream(m); }
                let _ = g.finish_stream(stream_id);
            }
            let _ = done_tx.send(res.map_err(|e| e.to_string()));
        }).context("spawning lsl worker")?;
        Ok(WorkerHandle { stop, done: done_rx })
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
        mut inlet:      Inlet,
        stream_id:      StreamId,
        ring:           &Arc<Mutex<LiveRing>>,
        spool:          &LiveSpool,
        markers:        &Sender<(f64, String)>,
        marker_streams: &[super::MarkerStream],
        stop:           &Arc<AtomicBool>,
    ) -> Result<()> {
        let n_ch  = desc.n_channels();
        let sfreq = desc.sfreq.max(1e-6);
        // Publish an initial health snapshot immediately so the live bar shows transport/state
        // even before the first chunk lands.
        ring.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
            .set_health(to_link_health(inlet.health(), inlet.has_live_metadata()));
        let mut last_health_at = std::time::Instant::now();
        const HEALTH_QUIET_INTERVAL: Duration = Duration::from_millis(250);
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
        // takes a clock burst (~40 ms on loopback with labstream 0.2), so it is *not* waited
        // for here: markers that arrive before it are held in `pending` and stamped once it
        // lands.  Past `deadline` (5 s, liblsl's own `time_correction` wait) the source is
        // taken as unmeasurable and maps with 0.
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
                if last_health_at.elapsed() >= HEALTH_QUIET_INTERVAL {
                    ring.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
                        .set_health(to_link_health(inlet.health(), inlet.has_live_metadata()));
                    last_health_at = std::time::Instant::now();
                }
            } else {
                let health = inlet.health();
                let gaps = inlet.take_gaps();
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
                //
                // When `seq/1` is negotiated (`health.lost.is_some()`), `inlet.take_gaps()`
                // gives exact counts for both wire/outlet loss and local buffer drops.
                // For plain `liblsl` peers without `seq/1`, fall back to comparing the
                // chunk's first timestamp against the previous sample's timestamp.
                let missing: i64 = if health.lost.is_some() {
                    gaps.iter().map(|g| g.count as i64).sum()
                } else if let (Some(prev), Some(&first)) = (last_ts, ts.first()) {
                    ((first - prev) * sfreq as f64).round() as i64 - 1
                } else {
                    0
                };
                if missing > 0 {
                    let cap = (crate::data::live::RING_SECONDS * sfreq as f64) as i64;
                    let n = missing.min(cap) as usize;
                    let prev = last_ts
                        .or_else(|| gaps.first().map(|g| g.start))
                        .unwrap_or_else(|| ts[0] - (missing + 1) as f64 / sfreq as f64);
                    if missing > cap {
                        eprintln!("[lsl] stream stalled ~{:.1}s; {} samples lost",
                            ts[0] - prev, missing);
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
                    if let Some(ref mut g) = *spool.lock().unwrap_or_else(std::sync::PoisonError::into_inner) {
                        let _ = g.push(stream_id, &vec![vec![0.0; n]; n_ch], &fill_ts);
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
                {
                    let mut r = ring.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    if needs_scale {
                        for ((dst, src), &k) in scaled.iter_mut().zip(&chans).zip(&to_display) {
                            dst.clear();
                            dst.extend(src.iter().map(|&v| v * k));
                        }
                        r.push(&scaled);
                    } else {
                        r.push(&chans);
                    }
                    r.set_health(to_link_health(health, inlet.has_live_metadata()));
                }
                last_health_at = std::time::Instant::now();
                // `ts` is already ClockSync-corrected (see the postprocessing above), which is
                // exactly why the file carries no ClockOffset chunks — a reader applying them
                // would correct these a second time.  See `io/xdf/write.rs`.
                if let Some(ref mut g) = *spool.lock().unwrap_or_else(std::sync::PoisonError::into_inner) {
                    let _ = g.push(stream_id, &chans, ts);
                }
            }

            // In-band live metadata (`meta/1`): drain any updates on every tick (even when
            // the stream is momentarily quiet) so impedance / battery / gain changes land
            // in the live UI promptly.
            if inlet.has_live_metadata() {
                let updates = inlet.pull_metadata();
                if !updates.is_empty() {
                    ring.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
                        .apply_metadata(updates.into_iter().map(|u| LiveMetadataEntry {
                            key:       u.key,
                            value:     u.value,
                            seq:       u.seq,
                            timestamp: u.timestamp,
                        }));
                }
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
                let Some(fallback) = mi.correction else { continue };
                for (at, text) in mi.pending.drain(..) {
                    // Use the drift-smoothed offset at the marker's own remote timestamp when
                    // available, falling back to the initial offset (or 0.0 past deadline).
                    let corr = mi.inlet.smooth_time_correction(at).unwrap_or(fallback);
                    let stamped = at + corr;
                    let r = ring.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    let onset = match r.first_local() {
                        Some(first) => stamped - first,
                        None        => r.total() as f64 / sfreq as f64,
                    };
                    drop(r);
                    // Into the file on the same clock as the samples (this source's own marker
                    // stream), when a recording is active.
                    if let Some(ref mut g) = *spool.lock().unwrap_or_else(std::sync::PoisonError::into_inner) {
                        let _ = g.push_marker(mi.spool_id, stamped, &text);
                    }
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

/// Resolve and open a signal inlet with optional `select/1` channel/rate selection,
/// returning the negotiated [`StreamDesc`] and ready [`OpenInlet`].
pub fn open(desc: &StreamDesc, select: &StreamSelect, wait_s: f64)
    -> Result<(StreamDesc, OpenInlet)>
{
    #[cfg(feature = "lsl")] { backend::open(desc, select, wait_s) }
    #[cfg(not(feature = "lsl"))] { let _ = (desc, select, wait_s); Err(unavailable()) }
}

/// Run LSL network diagnostics (`labstream doctor`): checks interfaces, multicast,
/// broadcast/fallback discovery, and visible streams.
pub fn diagnose(peers: &[String], timeout_s: f64) -> Result<DoctorReport> {
    #[cfg(feature = "lsl")] { backend::diagnose(peers, timeout_s) }
    #[cfg(not(feature = "lsl"))] { let _ = (peers, timeout_s); Err(unavailable()) }
}

/// Start pumping `desc` (from `opened`) into `ring` + the session's shared `spool` (as stream
/// `stream_id`), sending markers `(onset_s, text)` over `markers`.
///
/// `marker_streams` is non-empty only for a session's **anchor** stream — the one that owns the
/// file's marker streams and stamps onsets on the session clock.  Each entry pulls one marker
/// source (the user's picks in the connect browser) into its own XDF marker stream; an empty
/// list records no markers.  Returns a handle to stop it and collect a [`SpoolSnapshot`].
#[cfg(feature = "lsl")]
pub fn spawn_worker(
    desc:           &StreamDesc,
    opened:         OpenInlet,
    stream_id:      crate::io::xdf::header::StreamId,
    ring:           Arc<std::sync::Mutex<crate::data::live::LiveRing>>,
    spool:          LiveSpool,
    markers:        std::sync::mpsc::Sender<(f64, String)>,
    marker_streams: Vec<MarkerStream>,
) -> Result<WorkerHandle> {
    backend::spawn_worker(desc, opened, stream_id, ring, spool, markers, marker_streams)
}

#[cfg(not(feature = "lsl"))]
pub fn spawn_worker(
    _desc:           &StreamDesc,
    _opened:         OpenInlet,
    _stream_id:      crate::io::xdf::header::StreamId,
    _ring:           Arc<std::sync::Mutex<crate::data::live::LiveRing>>,
    _spool:          LiveSpool,
    _markers:        std::sync::mpsc::Sender<(f64, String)>,
    _marker_streams: Vec<MarkerStream>,
) -> Result<WorkerHandle> {
    Err(unavailable())
}

#[cfg(not(feature = "lsl"))]
fn unavailable() -> anyhow::Error {
    anyhow::anyhow!("built without LSL support — rebuild with `--features lsl`")
}
