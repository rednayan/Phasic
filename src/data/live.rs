//! Live streaming source: a bounded ring buffer of the most recent samples plus a
//! [`LiveSource`] that decodes over it.
//!
//! A live/LSL stream is append-only and unbounded, so unlike a file it keeps only
//! the last [`RING_SECONDS`] of samples in RAM (the full recording spools to disk
//! via [`crate::io::xdf::write`]).  The ring is shared `Arc<Mutex<LiveRing>>`: the LSL
//! worker thread `push`es new chunks while the UI thread reads a window through
//! `LiveSource::read_raw`.  Absolute sample indices grow forever (`n_samples`
//! keeps climbing); indices that have aged out of the ring read back as `0.0`, so
//! scrolling past the retained window degrades to a flat line rather than an error.
//!
//! `LiveSource` implements both [`SignalSource`] (the decode path renders it like
//! any file — montage/filter/envelope all work) and [`FiniteSource`] (a best-effort
//! export of the retained window) so it slots straight into `Document.source`
//! without changing the app's decode plumbing.  On stop, the spooled BDF is
//! reopened as a normal `BdfReader` and swapped in, and the session becomes an
//! ordinary recording.

use std::sync::{Arc, Mutex, PoisonError};
use rayon::prelude::*;
use crate::data::PlotCache;

/// Default live ring-buffer depth: seconds of scrollback kept in RAM while
/// streaming.  The full recording still spools to disk; this only bounds how far
/// back the live view can scroll.  ~300 s at 512 Hz × 32 ch ≈ 20 MB.  Tunable.
pub const RING_SECONDS: f64 = 300.0;

/// Active transport path carrying a live LSL stream.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TransportKind {
    #[default]
    Tcp,
    Udp,
    Shm,
}

impl TransportKind {
    pub fn short(self) -> &'static str {
        match self {
            TransportKind::Tcp => "TCP",
            TransportKind::Udp => "UDP",
            TransportKind::Shm => "SHM",
        }
    }

    pub fn long(self) -> &'static str {
        match self {
            TransportKind::Tcp => "TCP (standard LSL)",
            TransportKind::Udp => "UDP datagrams (dgram/1)",
            TransportKind::Shm => "Shared memory (shm/1)",
        }
    }
}

/// Snapshot of the LSL transport health for a live stream (mapped from
/// `labstream::InletHealth`).  Feature-independent so the ring, live bar, and
/// unit tests compile without `--features lsl`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LinkHealth {
    pub transport:         TransportKind,
    pub connected:         bool,
    pub latency_s:         Option<f64>,
    pub lost_wire:         Option<u64>,
    pub dropped_buf:       u64,
    pub resent:            Option<u64>,
    pub recoveries:        u64,
    pub compressed:        bool,
    pub compression_ratio: Option<f64>,
    pub encrypted:         bool,
    pub clock_drift:       Option<f64>,
    pub clock_uncertainty: Option<f64>,
    pub buffered:          usize,
    pub buffer_capacity:   usize,
    pub live_metadata:     bool,
}

/// One in-band live metadata entry (`meta/1`), e.g. `impedance/Fp1 = 4.2 kOhm` or
/// `battery = 87%`.  Feature-independent so `LiveRing`, `Document`, and the live bar
/// compile without `--features lsl`.
#[derive(Clone, Debug, PartialEq)]
pub struct LiveMetadataEntry {
    pub key:       String,
    pub value:     String,
    pub seq:       u64,
    pub timestamp: f64,
}

/// A bounded, per-channel ring of the most recent samples.  Sample indices are
/// *absolute* (count from the first sample ever pushed); the ring retains only the
/// last `cap` of them.
///
/// **Padded (double-width) ring.**  Each channel's storage is `2 * cap` long and every
/// sample is written *twice* — at `slot` and at `slot + cap`.  That costs 2× the memory
/// and 2× the write, and buys the thing this workload actually cares about: any
/// retained window is **physically contiguous**, so a read is a plain sub-slice — no
/// rollover branch, no split-and-stitch, no per-element bounds work.  Writes are
/// `sfreq`-rate; reads are the whole window at frame rate and feed straight into a GPU
/// upload, so making reads free is the right trade.
pub struct LiveRing {
    names:   Vec<String>,
    sfreq:   f32,
    cap:     usize,          // max retained samples per channel
    chans:   Vec<Vec<f32>>,  // one padded buffer per channel, each exactly 2 * cap
    /// Per-sample validity, mirroring `chans` (also padded): `false` for filler standing
    /// in for samples the stream never delivered (see [`LiveRing::push_gap`]).
    valid:   Vec<bool>,
    total:   usize,          // samples ever pushed (grows unbounded)
    dropped: usize,          // samples evicted off the front (= total - retained)
    /// Samples the stream never delivered, reserved as filler (see [`Self::push_gap`]).
    /// Cumulative over the session — a health metric, surfaced on the live bar.
    lost:    usize,
    /// LSL-corrected timestamp (local clock, s) of sample 0, set once by the worker on
    /// the first chunk.  `None` until then.  The session's shared clock is anchored on
    /// one stream's `first_local`; every stream's [`time_origin`](Self::time_origin) is
    /// derived from these (see [`crate::data::session_clock`]).
    first_local:  Option<f64>,
    /// Offset (s) of this stream's sample 0 on the session clock — `first_local` minus
    /// the session origin.  `0.0` for the anchor (and for any solo stream); set once by
    /// the app when the session origin is known.
    time_origin:  f64,
    /// Latest LSL transport health snapshot pushed by the worker, if any.
    health:       Option<LinkHealth>,
    /// Latest in-band live metadata (`meta/1`) per key, pushed by the worker.
    metadata:     std::collections::BTreeMap<String, LiveMetadataEntry>,
    /// Monotonic counter bumped whenever `metadata` changes so the UI only clones on updates.
    metadata_ver: u64,
}

impl LiveRing {
    /// A ring sized to hold `seconds` of `sfreq`-Hz data for every named channel.
    pub fn new(names: Vec<String>, sfreq: f32, seconds: f64) -> Self {
        let cap   = (sfreq as f64 * seconds).ceil().max(1.0) as usize;
        let chans = names.iter().map(|_| vec![0.0; cap * 2]).collect();
        let valid = vec![false; cap * 2];
        Self { names, sfreq, cap, chans, valid, total: 0, dropped: 0, lost: 0,
               first_local: None, time_origin: 0.0, health: None,
               metadata: std::collections::BTreeMap::new(), metadata_ver: 0 }
    }

    pub fn channel_names(&self) -> &[String] { &self.names }
    pub fn sfreq(&self) -> f32 { self.sfreq }
    /// Total samples per channel captured so far (the growing length).
    pub fn total(&self) -> usize { self.total }
    /// Samples lost in transit over the session (reserved as flagged filler).
    pub fn lost(&self) -> usize { self.lost }

    /// Advance the write head to absolute index `target` **without writing** — the skipped
    /// indices read back as invalid `0.0` (they miss the retained `window`).  Used to seed a
    /// derived ring (e.g. live-ASR cleaned output) so its absolute sample indices stay
    /// aligned with the raw ring it mirrors, without materialising the skipped prefix.
    pub fn skip_to(&mut self, target: usize) {
        if target > self.total {
            self.total   = target;
            self.dropped = self.total.saturating_sub(self.cap);
        }
    }

    /// LSL-corrected timestamp of sample 0, once the worker has seen the first chunk.
    pub fn first_local(&self) -> Option<f64> { self.first_local }
    /// Record sample 0's session-clock timestamp; the worker calls this exactly once.
    /// Ignored if already set, so a re-entrant call can't move the origin.
    pub fn set_first_local(&mut self, t: f64) { self.first_local.get_or_insert(t); }
    /// This stream's offset on the session clock (s); `0.0` until resolved.
    pub fn time_origin(&self) -> f64 { self.time_origin }
    /// Set this stream's session-clock offset; the app calls this once the origin is known.
    pub fn set_time_origin(&mut self, o: f64) { self.time_origin = o; }
    /// Latest LSL transport health snapshot from the acquisition worker.
    pub fn health(&self) -> Option<LinkHealth> { self.health }
    /// Update the LSL transport health snapshot (called by the worker).
    pub fn set_health(&mut self, h: LinkHealth) { self.health = Some(h); }
    /// Merge new in-band live metadata updates (`meta/1`), bumping `metadata_ver`.
    pub fn apply_metadata(&mut self, updates: impl IntoIterator<Item = LiveMetadataEntry>) {
        let mut changed = false;
        for u in updates {
            self.metadata.insert(u.key.clone(), u);
            changed = true;
        }
        if changed {
            self.metadata_ver = self.metadata_ver.wrapping_add(1);
        }
    }
    /// Monotonic version of [`metadata`](Self::metadata); changes only when an update lands.
    pub fn metadata_version(&self) -> u64 { self.metadata_ver }
    /// Latest in-band live metadata value for each key (`meta/1`).
    pub fn metadata(&self) -> &std::collections::BTreeMap<String, LiveMetadataEntry> { &self.metadata }

    /// Write `n` samples at absolute index `total..total + n`, taking each channel's
    /// values from `f` (and validity from `ok`), then advance the head.  The dual write
    /// (`slot` and `slot + cap`) is what keeps every window contiguous.
    fn write(&mut self, n: usize, ok: bool, mut f: impl FnMut(usize, usize) -> f32) {
        let (cap, base) = (self.cap, self.total);
        for (ch, buf) in self.chans.iter_mut().enumerate() {
            for k in 0..n {
                let slot = (base + k) % cap;
                let v = f(ch, k);
                buf[slot] = v;
                buf[slot + cap] = v;
            }
        }
        for k in 0..n {
            let slot = (base + k) % cap;
            self.valid[slot] = ok;
            self.valid[slot + cap] = ok;
        }
        self.total  += n;
        self.dropped = self.total.saturating_sub(cap);
    }

    /// Append a chunk: `chunk[ch]` are the new samples for channel `ch` (all
    /// channels the same length).  Samples beyond `cap` fall off the front.  A
    /// channel missing from `chunk` is padded with zeros so all channels stay aligned.
    pub fn push(&mut self, chunk: &[Vec<f32>]) {
        let n = chunk.first().map_or(0, Vec::len);
        if n == 0 { return; }
        // One `push` == one delivered chunk, so this is where the *transport's* cadence is
        // observable — distinct from the sample rate, and the thing the live sweep's
        // motion is actually quantised to.  See `profiler::LIVE_CHUNKS`.
        #[cfg(feature = "dev-profiler")]
        {
            use std::sync::atomic::Ordering::Relaxed;
            crate::profiler::LIVE_CHUNKS.fetch_add(1, Relaxed);
            crate::profiler::LIVE_CHUNK_SAMPLES.fetch_add(n as u64, Relaxed);
        }
        self.write(n, true, |ch, k| chunk.get(ch).and_then(|c| c.get(k)).copied().unwrap_or(0.0));
    }

    /// Append `n` *filler* samples standing in for data the stream never delivered.
    ///
    /// This is what keeps the timeline honest.  Sample index is the only clock the ring
    /// has (`time = index / sfreq`), so if a dropout's samples were simply omitted, the
    /// samples after it would slide earlier and every later timestamp — and marker —
    /// would be wrong.  Reserving the gap's indices keeps everything after it at its
    /// true time; the filler is flagged invalid so the plot breaks its trace over it
    /// rather than drawing a line that was never measured.
    pub fn push_gap(&mut self, n: usize) {
        if n == 0 { return; }
        self.write(n, false, |_, _| 0.0);
        self.lost += n;
    }

    /// Where the absolute range `[i0, i1)` lives in the padded buffers, if it is wholly
    /// retained: a contiguous `start..end` slice.  `None` when any of it has aged out or
    /// lies past the write head — the caller then falls back to a filled read.
    fn window(&self, i0: usize, i1: usize) -> Option<(usize, usize)> {
        if i1 > self.total || i0 < self.dropped || i0 > i1 {
            return None;
        }
        // The oldest retained sample sits at `dropped % cap`; padding guarantees the
        // whole retained span reads forward from there without wrapping.
        let start = self.dropped % self.cap + (i0 - self.dropped);
        Some((start, start + (i1 - i0)))
    }

    /// Validity of the absolute half-open sample range `[i0, i1)`.  Indices outside the
    /// retained ring (aged out, or past the write head) report `false` — they carry no
    /// real signal either.
    pub fn read_valid(&self, i0: usize, i1: usize) -> Vec<bool> {
        let i1 = i1.max(i0);
        match self.window(i0, i1) {
            Some((a, b)) => self.valid[a..b].to_vec(),   // contiguous: a plain copy
            None => (i0..i1).map(|k| {
                self.window(k, k + 1).is_some_and(|(a, _)| self.valid[a])
            }).collect(),
        }
    }

    /// Read the absolute half-open sample range `[i0, i1)` for every channel.
    /// Indices that have aged out of the ring, or that lie past the write head,
    /// read back as `0.0` (a flat line) rather than failing.
    pub fn read(&self, i0: usize, i1: usize) -> Vec<Vec<f32>> {
        let i1 = i1.max(i0);
        match self.window(i0, i1) {
            // The common case — the whole window is retained, so each channel is one
            // contiguous slice.  This is the padding's payoff.
            Some((a, b)) => self.chans.iter().map(|buf| buf[a..b].to_vec()).collect(),
            // Straddles the retained span (e.g. a view scrolled past the ring's depth):
            // fill per sample, zero outside.
            None => self.chans.iter().map(|buf| {
                (i0..i1).map(|k| self.window(k, k + 1).map_or(0.0, |(a, _)| buf[a])).collect()
            }).collect(),
        }
    }
}

/// Lock a `Mutex` tolerating poisoning — a panicked worker thread must not wedge
/// the UI (mirrors the app's poison-tolerant lock convention).
fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A [`SignalSource`]/[`FiniteSource`] view over a shared [`LiveRing`].  Channel
/// names and rate are fixed at connect time (cached here so `channel_names` can
/// return a borrow); the length and samples come from the ring each call.
pub struct LiveSource {
    ring:  Arc<Mutex<LiveRing>>,
    names: Vec<String>,
    sfreq: f32,
    /// Per-channel semantics resolved from the stream's LSL metadata — so an
    /// accelerometer is plotted, scaled and recorded as an accelerometer rather than as
    /// microvolts.  Empty ⇒ plain EEG (the `channel_meta` trait default).
    meta:  Vec<crate::signal::ChannelMeta>,
}

impl LiveSource {
    pub fn new(ring: Arc<Mutex<LiveRing>>) -> Self {
        Self::with_meta(ring, Vec::new())
    }

    /// A live source carrying the stream's resolved channel semantics.
    pub fn with_meta(ring: Arc<Mutex<LiveRing>>, meta: Vec<crate::signal::ChannelMeta>) -> Self {
        let (names, sfreq) = { let r = lock(&ring); (r.names.clone(), r.sfreq) };
        Self { ring, names, sfreq, meta }
    }

    fn total(&self) -> usize { lock(&self.ring).total() }

    /// Samples lost in transit over the session — surfaced on the live bar as a link
    /// health metric.
    pub fn lost(&self) -> usize { lock(&self.ring).lost() }
}

impl crate::io::SignalSource for LiveSource {
    fn duration_s(&self)      -> f64          { self.total() as f64 / self.sfreq as f64 }
    fn sfreq(&self)           -> f32          { self.sfreq }
    fn channel_names(&self)   -> &[String]    { &self.names }
    fn format(&self)          -> &'static str { "LIVE" }
    fn start_time(&self)      -> Option<String> { None }
    fn n_samples(&self)       -> usize        { self.total() }

    fn window_bytes(&self, t_start: f64, t_end: f64) -> usize {
        let (i0, i1) = crate::io::sample_range(self.sfreq, self.total(), t_start, t_end);
        (i1 - i0) * self.names.len() * 4
    }

    fn read_raw(&self, i0: usize, i1: usize) -> Vec<Vec<f32>> {
        lock(&self.ring).read(i0, i1)
    }

    /// Report the filler inserted for dropped samples, so the plot can break its trace
    /// over them.  `None` when the window is entirely real — the overwhelmingly common
    /// case, and it lets every downstream step skip the gap handling outright.
    fn sample_valid(&self, i0: usize, i1: usize) -> Option<Vec<bool>> {
        let v = lock(&self.ring).read_valid(i0, i1);
        v.iter().any(|&ok| !ok).then_some(v)
    }

    fn lost_samples(&self) -> usize { self.lost() }

    fn channel_meta(&self) -> Option<&[crate::signal::ChannelMeta]> {
        (!self.meta.is_empty()).then_some(&self.meta)
    }

    /// This stream's offset on the shared session clock, as resolved into the ring by
    /// the app.  `0.0` for the anchor / a solo stream (the whole non-live world).
    fn time_origin_s(&self) -> f64 { lock(&self.ring).time_origin() }

    /// Untouched fast path: snapshot the window under the lock, then envelope it
    /// off-lock (parallel across channels) so the worker keeps filling the ring.
    fn decode_view_fast(&self, t_start: f64, t_end: f64, target_points: usize,
                        fixed_row_height: Option<f64>) -> PlotCache {
        let total = self.total();
        let dur   = total as f64 / self.sfreq as f64;
        let (i0, i1) = crate::io::sample_range(self.sfreq, total, t_start, t_end);
        let n_raw = i1 - i0;
        if n_raw == 0 {
            let rh = fixed_row_height.unwrap_or(100.0);
            return crate::data::empty_cache(&self.names, self.sfreq, dur, rh);
        }

        let raw         = self.read_raw(i0, i1);       // brief lock, then off-lock
        let bins        = (target_points / 2).max(1);
        let raw_per_bin = n_raw.div_ceil(bins);        // ≥ 1
        let envelope    = raw_per_bin >= 2;
        let inv_sf      = 1.0 / self.sfreq as f64;

        let traces_uv: Vec<Vec<f32>> = raw.par_iter().map(|src| {
            if envelope {
                let mut out = Vec::with_capacity(n_raw.div_ceil(raw_per_bin) * 2);
                let mut s = 0;
                while s < n_raw {
                    let e = (s + raw_per_bin).min(n_raw);
                    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
                    let (mut lo_at, mut hi_at) = (0usize, 0usize);
                    for (k, &v) in src[s..e].iter().enumerate() {
                        if v < lo { lo = v; lo_at = k; }
                        if v > hi { hi = v; hi_at = k; }
                    }
                    let (a, b) = crate::data::in_time_order(lo, lo_at, hi, hi_at);
                    out.push(a);
                    out.push(b);
                    s = e;
                }
                out
            } else {
                src.to_vec()
            }
        }).collect();

        let t_base     = i0 as f64 * inv_sf;
        let timestamps = crate::io::view_timestamps(t_base, inv_sf, n_raw, raw_per_bin, envelope);
        let n_points = crate::data::view_n_points(n_raw, raw_per_bin, envelope);
        let mut samples = vec![0.0f32; self.names.len() * n_points];
        for (ch, trace) in traces_uv.iter().enumerate() {
            let dst = &mut samples[ch * n_points..(ch + 1) * n_points];
            let n = trace.len().min(n_points);
            dst[..n].copy_from_slice(&trace[..n]);
        }
        let mut cache = crate::data::assemble_cache(
            &self.names, timestamps, samples, n_points, self.sfreq, dur, fixed_row_height);
        // Mark the dropped-sample gaps (empty = all valid), so the plot breaks its trace
        // over the filler instead of drawing a line that was never measured.
        if let Some(v) = crate::io::SignalSource::sample_valid(self, i0, i1) {
            cache.valid = crate::io::view_valid(&v, raw_per_bin, envelope);
        }
        cache
    }
}

impl crate::io::FiniteSource for LiveSource {
    fn file_size(&self) -> u64 { 0 }

    fn export_offset_s(&self) -> f64 {
        let r = lock(&self.ring);
        if r.sfreq > 0.0 { r.dropped as f64 / r.sfreq as f64 } else { 0.0 }
    }

    fn export_n_samples(&self) -> usize {
        let r = lock(&self.ring);
        r.total.saturating_sub(r.dropped)
    }

    /// Best-effort export of the samples still retained in the ring (aged-out
    /// samples are gone from RAM — the complete recording lives in the disk spool,
    /// which is reopened as a `BdfReader` on stop).
    fn export(&self) -> crate::io::ExportData {
        let r        = lock(&self.ring);
        let (i0, i1) = (r.dropped, r.total);
        // Via `read`, not the raw buffers: those are *padded* (every sample stored
        // twice), so iterating them directly would export each sample double.
        let samples  = r.read(i0, i1);
        let channels = samples.into_iter().enumerate().zip(r.names.iter())
            .map(|((ch, mut samples), name)| {
                // The ring holds display space (µV for a voltage channel — `io::lsl` scales on
                // ingest); export in the channel's declared unit, so the stamp and the numbers
                // agree.
                let k = self.meta.get(ch).map_or(1.0, |m| crate::signal::uv_factor(&m.unit)) as f32;
                if k != 1.0 { for v in samples.iter_mut() { *v /= k; } }
                crate::io::ExportChannel {
                    name:    name.clone(),
                    kind:    self.meta.get(ch).map(|m| m.kind).unwrap_or_default(),
                    // The channel's real unit, not a blanket "uV" — an accelerometer must
                    // not be exported claiming microvolts.
                    unit:    self.meta.get(ch)
                        .map(|m| m.unit.clone())
                        .unwrap_or_else(|| "uV".to_string()),
                    samples,
                    bdf:     None,
                }
            }).collect();
        crate::io::ExportData {
            channels,
            sfreq:              r.sfreq,
            samples_per_record: 0,
            record_duration_s:  0.0,
            start:              None,
            n_samples:          i1 - i0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::SignalSource;

    fn ring(seconds: f64) -> LiveRing {
        LiveRing::new(vec!["a".into(), "b".into()], 10.0, seconds)
    }

    #[test]
    fn push_then_read_returns_samples() {
        let mut r = ring(10.0);
        r.push(&[vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]);
        assert_eq!(r.total(), 3);
        let got = r.read(0, 3);
        assert_eq!(got, vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]);
    }

    #[test]
    fn reading_past_the_write_head_is_zero_filled() {
        let mut r = ring(10.0);
        r.push(&[vec![1.0, 2.0], vec![3.0, 4.0]]);
        // [0,4): last two indices are in the future ⇒ 0.0.
        assert_eq!(r.read(0, 4), vec![vec![1.0, 2.0, 0.0, 0.0], vec![3.0, 4.0, 0.0, 0.0]]);
    }

    #[test]
    fn eviction_keeps_the_recent_window_and_ages_out_the_old() {
        // cap = ceil(10 Hz * 0.5 s) = 5 samples/channel.
        let mut r = LiveRing::new(vec!["a".into()], 10.0, 0.5);
        for i in 0..8 { r.push(&[vec![i as f32]]); }  // push 0..8
        assert_eq!(r.total(), 8);
        // Oldest 3 (indices 0,1,2) evicted; recent window [3,8) retained verbatim.
        assert_eq!(r.read(3, 8), vec![vec![3.0, 4.0, 5.0, 6.0, 7.0]]);
        // Aged-out absolute indices read back as 0.0.
        assert_eq!(r.read(0, 3), vec![vec![0.0, 0.0, 0.0]]);
    }

    /// A dropout reserves its sample indices, so everything after it keeps its true
    /// time — the whole point of `push_gap`.  The filler reads back flagged invalid.
    #[test]
    fn push_gap_preserves_the_timeline_and_flags_the_filler() {
        let mut r = ring(10.0);                       // 10 Hz
        r.push(&[vec![1.0, 2.0], vec![1.0, 2.0]]);    // samples 0,1
        r.push_gap(3);                                // samples 2,3,4 lost in transit
        r.push(&[vec![9.0], vec![9.0]]);              // sample 5

        // The post-gap sample sits at index 5 — i.e. t = 0.5 s, its true time — rather
        // than sliding down to index 2 (t = 0.2 s) as it would if the gap were skipped.
        assert_eq!(r.total(), 6);
        assert_eq!(r.read(0, 6)[0], vec![1.0, 2.0, 0.0, 0.0, 0.0, 9.0]);
        // Only the gap's samples are invalid.
        assert_eq!(r.read_valid(0, 6), vec![true, true, false, false, false, true]);
    }

    /// A zero-length gap is a no-op (sub-sample jitter must not disturb the ring).
    #[test]
    fn push_gap_of_zero_is_a_noop() {
        let mut r = ring(10.0);
        r.push(&[vec![1.0], vec![1.0]]);
        r.push_gap(0);
        assert_eq!(r.total(), 1);
        assert_eq!(r.read_valid(0, 1), vec![true]);
    }

    /// Validity ages out with the samples: indices outside the retained ring carry no
    /// real signal, so they report invalid rather than panicking on a stale index.
    #[test]
    fn validity_outside_the_ring_reads_invalid() {
        let mut r = LiveRing::new(vec!["a".into()], 10.0, 0.5); // cap = 5
        for i in 0..8 { r.push(&[vec![i as f32]]); }            // 0..8, oldest 3 evicted
        assert_eq!(r.read_valid(3, 8), vec![true; 5]);          // retained → real
        assert_eq!(r.read_valid(0, 3), vec![false; 3]);         // aged out
        assert_eq!(r.read_valid(8, 10), vec![false; 2]);        // past the write head
    }

    /// The padding's core promise: a window that straddles the ring's physical wrap is
    /// still one contiguous slice, and reads back in the right order.  Walk the head all
    /// the way around several times and check the retained window every step.
    #[test]
    fn windows_stay_contiguous_across_the_wrap() {
        const CAP: usize = 5; // ceil(10 Hz * 0.5 s)
        let mut r = LiveRing::new(vec!["a".into()], 10.0, 0.5);
        for i in 0..37usize {
            r.push(&[vec![i as f32]]);
            // The whole retained window — which wraps at every multiple of CAP — must
            // read back as the last `min(i+1, CAP)` samples, in order.
            let lo = (i + 1).saturating_sub(CAP);
            let want: Vec<f32> = (lo..=i).map(|k| k as f32).collect();
            assert_eq!(r.read(lo, i + 1)[0], want, "wrapped window wrong at head {i}");
            assert_eq!(r.read_valid(lo, i + 1), vec![true; want.len()]);
        }
    }

    /// A window straddling the retained edge (partly aged out) still reads, zero-filled
    /// on the missing side rather than panicking on an unretained index.
    #[test]
    fn window_straddling_the_retained_edge_is_zero_filled() {
        let mut r = LiveRing::new(vec!["a".into()], 10.0, 0.5); // cap = 5
        for i in 1..=7 { r.push(&[vec![i as f32]]); }           // samples 0..7 → 0,1 evicted
        // [0, 4) spans two evicted indices and two retained ones.
        assert_eq!(r.read(0, 4)[0], vec![0.0, 0.0, 3.0, 4.0]);
        assert_eq!(r.read_valid(0, 4), vec![false, false, true, true]);
    }

    /// Export yields the retained samples *once* each.  The buffers are padded (every
    /// sample stored twice), so an export that read them raw would silently double every
    /// channel — guard that.
    #[test]
    fn export_yields_each_retained_sample_once() {
        use crate::io::FiniteSource;
        let ring = Arc::new(Mutex::new(LiveRing::new(vec!["a".into()], 10.0, 0.5))); // cap 5
        let src  = LiveSource::new(ring.clone());
        for i in 1..=7 { lock(&ring).push(&[vec![i as f32]]); }   // 1..7; oldest 2 evicted

        let data = src.export();
        assert_eq!(data.n_samples, 5, "retained count");
        assert_eq!(data.channels.len(), 1);
        assert_eq!(data.channels[0].samples, vec![3.0, 4.0, 5.0, 6.0, 7.0]);
    }

    #[test]
    fn missing_channel_in_chunk_is_zero_padded() {
        let mut r = ring(10.0);
        r.push(&[vec![1.0, 2.0]]);           // only channel 0 supplied
        assert_eq!(r.read(0, 2), vec![vec![1.0, 2.0], vec![0.0, 0.0]]);
    }

    #[test]
    fn live_source_grows_and_decodes() {
        let ring = Arc::new(Mutex::new(ring(10.0)));
        let src  = LiveSource::new(ring.clone());
        assert_eq!(src.n_samples(), 0);
        assert_eq!(src.channel_names(), &["a".to_string(), "b".to_string()]);

        lock(&ring).push(&[vec![1.0; 20], vec![2.0; 20]]);
        assert_eq!(src.n_samples(), 20);
        assert_eq!(src.duration_s(), 2.0);           // 20 samples / 10 Hz

        // read_raw over an absolute window.
        let raw = src.read_raw(0, 5);
        assert_eq!(raw, vec![vec![1.0; 5], vec![2.0; 5]]);

        // decode_view_fast produces a cache spanning the current length.
        let cache = src.decode_view_fast(0.0, 2.0, 100, None);
        assert_eq!(cache.n_channels, 2);
        assert!(!cache.timestamps.is_empty());
    }
}
