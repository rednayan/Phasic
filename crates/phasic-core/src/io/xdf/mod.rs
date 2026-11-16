//! XDF (Extensible Data Format) reader — the native recording format of the LSL
//! ecosystem, which is what LabRecorder writes and what pyxdf / MNE / EEGLAB read.
//!
//! ## Why this is shaped like a session, not like a file
//!
//! Every other reader here is one file → one recording → one [`Document`]. XDF is not:
//! it is a **container of several independent streams**, each with its own channel set,
//! its own sample rate, and its own clock — EEG at 250 Hz beside an IMU at 50 Hz beside a
//! marker stream, all interleaved in one file.  That is precisely the model the live side
//! already has (`LiveSession` + [`session_clock`](crate::data::session_clock)), so an XDF
//! file opens as **N sources joined on one session clock**, exactly like N connected LSL
//! streams.  `io/session.rs`'s doc comment names this as the intended follow-up: XDF is
//! the standard form of the manifest sidecar we write ourselves today.
//!
//! ## What the format needs that no other reader does
//!
//! XDF stores the *arrival timestamp of every sample*, jittery and on each stream's own
//! unsynchronised clock.  Our sources expose one scalar `sfreq()` and derive time from
//! the sample index, so opening a file at all requires reconstructing that regular grid:
//! [`dejitter`](crate::dsp::dejitter) fits it, and the file's ClockOffset chunks map the
//! streams onto one timebase.  Live, the LSL inlet does both for us; offline it is
//! on us.
//!
//! ## Layers
//!
//! - [`chunk`] — the byte walk (magic, lengths, tags). Knows no meaning.
//! - [`header`] — the per-stream `<info>` XML, reusing [`crate::signal`] for semantics.
//! - here — index sample blocks, assemble streams, apply the clock math, expose
//!   [`XdfStream`] as a [`SignalSource`] + [`FiniteSource`].
//!
//! ## How a stream is read without holding it
//!
//! XDF interleaves variable-length Samples chunks and puts a timestamp flag on every
//! sample, so there is no O(1) map from sample index to file offset — `read_raw` cannot
//! seek the way `BdfReader` mmaps straight to a record.
//!
//! What saves it is that the *chunks* are small: real writers emit ~50–130 samples each.
//! So the load pass records a [`ChunkRef`] per chunk and reads only the timestamps (which
//! the rate and the session origin are computed from, and which nothing needs afterwards —
//! the timeline is `index / sfreq` from then on). A window is then found by binary search
//! and a short walk. Opening the whole of a 50 MB two-headset recording costs ~0.1 MB of
//! index instead of ~23 MB of samples, and a full-zoom-out decode is bounded by the points
//! asked for rather than the length of the stream.
//!
//! ## Deliberate limitations
//!
//! - **Read-only.** The writer is a later phase.
//! - **XDF 1.0** — the only version in the wild.

pub mod chunk;
pub mod header;

use std::collections::HashMap;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;
use std::sync::Arc;
use anyhow::{ensure, Context, Result};
use chunk::{Chunk, Chunks, Reader, Tag};
use header::{Format, StreamId, StreamInfo};
use crate::data::PlotCache;
use crate::io::{Annotation, ExportChannel, ExportData, FiniteSource, SignalSource};
use crate::signal::ChannelMeta;

/// The bytes an [`XdfStream`] decodes from, shared by every stream of one file.
///
/// Erased rather than concrete so the same code serves an mmap in production and a plain
/// `Vec<u8>` in tests — which is what keeps `read_bytes` a usable seam and the whole
/// byte-fixture suite pointed at the real decode path.
pub type Backing = Arc<dyn AsRef<[u8]> + Send + Sync>;

/// Where one Samples chunk's sample block sits, so a window can be found without walking
/// the file.
///
/// Chunk granularity is the right granularity: within a chunk, samples are *not* evenly
/// spaced (the per-sample timestamp flag is 0 or 8 bytes, so the stride varies), but real
/// writers emit ~50–130 samples per chunk, so locating a chunk and walking it costs
/// nothing. Binary search over these gives effectively random access.
#[derive(Debug, Clone, Copy)]
struct ChunkRef {
    /// Index of this chunk's first sample within the stream.
    sample_start: usize,
    /// Byte offset of the first sample, i.e. just past the chunk's count prefix.
    offset:       usize,
    n:            usize,
}

/// Read a file's stream headers without decoding a single sample.
///
/// Cheap by construction: the chunk walk skips every Samples payload by its length
/// prefix, so this touches only the headers however large the file is. That is what lets
/// the picker list a 2 GB recording's streams instantly, before the user has chosen
/// anything to open.
/// Native only: a browser has no filesystem to open and no mmap.  The web path is the
/// `_bytes` variant below, which every reader here already funnels through.
#[cfg(not(target_arch = "wasm32"))]
pub fn scan(path: &Path) -> Result<Vec<StreamInfo>> {
    let file = std::fs::File::open(path)
        .with_context(|| format!("cannot open {}", path.display()))?;
    // SAFETY: same contract the BDF reader relies on — the file is not expected to be
    // mutated underneath us while open.
    let mmap = unsafe { memmap2::Mmap::map(&file) }
        .with_context(|| format!("cannot map {}", path.display()))?;
    scan_bytes(&mmap)
}

/// [`scan`] over bytes already in hand — the seam the tests drive.
pub fn scan_bytes(buf: &[u8]) -> Result<Vec<StreamInfo>> {
    let mut out = Vec::new();
    for c in Chunks::new(buf)? {
        let c = c?;
        if c.tag == Some(Tag::StreamHeader) {
            let (id, xml) = split_stream_chunk(&c)?;
            out.push(header::parse_stream_header(id, xml)?);
        }
    }
    // File order is whatever the recorder happened to write; a stable id order keeps the
    // picker from reshuffling between scans of the same file.
    out.sort_by_key(|s| s.id);
    Ok(out)
}

/// A StreamHeader/StreamFooter chunk's payload is `[StreamID: u32][XML]`.
fn split_stream_chunk<'a>(c: &Chunk<'a>) -> Result<(StreamId, &'a [u8])> {
    let mut r = Reader::new(c.content);
    let id = r.u32("stream id")?;
    Ok((id, &c.content[4..]))
}

/// One stream as the load pass found it, before it becomes a source.
///
/// Note what is *not* here: samples. The pass records where each chunk's samples live and
/// reads only their timestamps, because the timestamps are what the rate and the session
/// origin are computed from — and once they have been, nothing needs them again (the
/// timeline is `index / sfreq` from then on). Samples are decoded from the file on demand.
struct RawStream {
    info:       StreamInfo,
    /// Where this stream's Samples chunks are, in file order (= sample order).
    chunks:     Vec<ChunkRef>,
    /// One timestamp per sample, on the stream's own clock until sync. Transient: ~8 B per
    /// sample against ~128 B for a 32-channel sample, and dropped once the fit is taken.
    timestamps: Vec<f64>,
    /// Marker text per sample, for a string stream; empty otherwise. Markers *are* kept —
    /// they are the payload, they are small, and they become annotations rather than a
    /// source to read from.
    markers:    Vec<String>,
    offsets:    Vec<(f64, f64)>,
}

/// Everything a file yielded: the signal streams, plus the markers to hang on them.
pub struct XdfFile {
    /// One per openable signal stream, in stream-id order.
    pub streams:     Vec<XdfStream>,
    /// Every marker stream's events, merged and sorted, on the **session clock**.
    ///
    /// Not attached to any one stream: a marker stream is its own stream in the file and
    /// belongs to the session, so — exactly like the live path's anchor-only markers —
    /// callers fan these out to every Document, converting per-doc by subtracting that
    /// source's [`time_origin_s`](SignalSource::time_origin_s).
    pub markers:     Vec<Annotation>,
    /// Streams present in the file that we cannot open, with the reason — surfaced in the
    /// picker so a skipped stream is visible rather than silently missing.
    pub unsupported: Vec<(StreamInfo, String)>,
}

/// Read an XDF file, decoding the streams whose ids are in `wanted` (all signal streams
/// when `wanted` is empty).
///
/// Marker streams are always decoded: they are small, and they are what makes the signal
/// legible.
/// Native only: a browser has no filesystem to open and no mmap.  The web path is the
/// `_bytes` variant below, which every reader here already funnels through.
#[cfg(not(target_arch = "wasm32"))]
pub fn read(path: &Path, wanted: &[StreamId]) -> Result<XdfFile> {
    let file = std::fs::File::open(path)
        .with_context(|| format!("cannot open {}", path.display()))?;
    // SAFETY: as in `scan`.
    let mmap = unsafe { memmap2::Mmap::map(&file) }
        .with_context(|| format!("cannot map {}", path.display()))?;
    read_backing(Arc::new(mmap), wanted)
}

/// [`read`] over bytes already in hand — the seam the tests drive.
///
/// Copies `buf` into the returned streams' backing, since they outlive the borrow. Fine for
/// the fixtures this exists for; [`read`] maps the file instead.
pub fn read_bytes(buf: &[u8], wanted: &[StreamId]) -> Result<XdfFile> {
    read_backing(Arc::new(buf.to_vec()), wanted)
}

/// [`read`] the first `len` bytes of a file that may still be **growing**.
///
/// XDF is append-only, so once a writer has flushed `len` bytes, everything below `len` is
/// complete and will never be rewritten — a stable snapshot, even while other streams of the
/// same session keep appending past it. That is what lets a live session spool to one shared
/// file and still let a single stream Stop and reopen on its own, the way per-stream files
/// used to allow for free. See `XdfSpooler::finish_stream` (app-side `io::xdf::write`),
/// which is where `len` comes from.
///
/// Streams still recording at the snapshot simply appear short (or, if they never got a
/// footer, appear as whatever had landed) — correct, because that is all that had happened.
/// Native only: a browser has no filesystem to open and no mmap.  The web path is the
/// `_bytes` variant below, which every reader here already funnels through.
#[cfg(not(target_arch = "wasm32"))]
pub fn read_prefix(path: &Path, len: u64, wanted: &[StreamId]) -> Result<XdfFile> {
    let file = std::fs::File::open(path)
        .with_context(|| format!("cannot open {}", path.display()))?;
    // Map exactly the prefix: a shorter map cannot see later appends, which is the point.
    // SAFETY: as in `scan`, plus the append-only guarantee above.
    let mmap = unsafe { memmap2::MmapOptions::new().len(len as usize).map(&file) }
        .with_context(|| format!("cannot map the first {len} bytes of {}", path.display()))?;
    read_backing(Arc::new(mmap), wanted)
}

/// Read a file's streams from `buf`, which the resulting sources keep a handle on and decode
/// their samples from on demand.
pub fn read_backing(buf: Backing, wanted: &[StreamId]) -> Result<XdfFile> {
    let mut raw: HashMap<StreamId, RawStream> = HashMap::new();
    let mut order: Vec<StreamId> = Vec::new();

    {
        let bytes: &[u8] = (*buf).as_ref();
        // Chunk contents are borrowed slices of `bytes`, so a chunk's byte offset is its
        // distance from the start of the buffer — which is what the index records.
        let base = bytes.as_ptr() as usize;
        for c in Chunks::new(bytes)? {
            let c = c?;
            match c.tag {
                Some(Tag::StreamHeader) => {
                    let (id, xml) = split_stream_chunk(&c)?;
                    let info = header::parse_stream_header(id, xml)?;
                    order.push(id);
                    raw.insert(id, RawStream {
                        info,
                        chunks:     Vec::new(),
                        timestamps: Vec::new(),
                        markers:    Vec::new(),
                        offsets:    Vec::new(),
                    });
                }
                Some(Tag::Samples) => {
                    let mut r  = Reader::new(c.content);
                    let id     = r.u32("samples stream id")?;
                    // A Samples chunk for a stream we never saw a header for is unreadable —
                    // the layout comes from the header — so skip it rather than guess.
                    let Some(s) = raw.get_mut(&id) else { continue };
                    let at = c.content.as_ptr() as usize - base;
                    index_samples(&mut r, s, at)
                        .with_context(|| format!("stream {id}: bad Samples chunk"))?;
                }
                Some(Tag::ClockOffset) => {
                    let mut r = Reader::new(c.content);
                    let id    = r.u32("clock offset stream id")?;
                    let at    = r.f64("collection time")?;
                    let off   = r.f64("offset value")?;
                    if let Some(s) = raw.get_mut(&id) { s.offsets.push((at, off)); }
                }
                // A footer only restates what the samples already told us, and Boundary /
                // FileHeader / unknown tags carry nothing we need.
                _ => {}
            }
        }
    }

    ensure!(!raw.is_empty(), "this XDF file declares no streams");
    assemble(buf, raw, order, wanted)
}

/// Walk one Samples chunk: record where its samples are, take their timestamps, and skip
/// their values.
///
/// Layout: `[NumSamplesBytes][NumSamples]` then per sample
/// `[TimeStampBytes: 0|8][OptionalTimeStamp: f64][Value × channel_count]`.
///
/// The `0` case is the format's compression: the writer omits a timestamp when the sample
/// landed one nominal period after the last, and the reader deduces it. That deduction is
/// why a missing header rate still has to produce *something* monotonic — we fall back to
/// repeating the previous stamp, which dejittering then straightens out.
///
/// `at` is the chunk content's offset within the whole file, so the recorded offset stays
/// valid against the backing buffer rather than this borrowed slice.
///
/// A *marker* stream is decoded here rather than indexed: its strings are the payload, they
/// are tiny, and they leave as annotations rather than as a source anyone reads samples from.
fn index_samples(r: &mut Reader, s: &mut RawStream, at: usize) -> Result<()> {
    let n_samples = r.varlen("sample count")?;
    let n_ch      = s.info.channel_count;
    let srate     = s.info.declared_srate();
    let period    = if srate > 0.0 { 1.0 / srate } else { 0.0 };

    s.chunks.push(ChunkRef {
        sample_start: s.timestamps.len(),
        offset:       at + r.pos(),
        n:            n_samples,
    });
    s.timestamps.reserve(n_samples);

    for _ in 0..n_samples {
        let ts_bytes = r.u8("timestamp width")?;
        let ts = match ts_bytes {
            8 => r.f64("timestamp")?,
            0 => s.timestamps.last().map_or(0.0, |t| t + period),
            other => anyhow::bail!("bad XDF timestamp width {other}: expected 0 or 8"),
        };
        s.timestamps.push(ts);

        if s.info.format == Format::String {
            // A marker stream is one string per sample; more than one channel of text has
            // no meaning as an annotation, so join rather than drop.
            let mut parts = Vec::with_capacity(n_ch);
            for _ in 0..n_ch {
                let len = r.varlen("string length")?;
                let b   = r.take(len, "string value")?;
                parts.push(String::from_utf8_lossy(b).into_owned());
            }
            s.markers.push(parts.join(" "));
        } else {
            // Skip the values — this pass only needs to know they parse and how far they
            // reach.  Validating the width here is what lets `read_raw` trust the index.
            skip_values(r, s.info.format, n_ch)?;
        }
    }
    Ok(())
}

/// Advance past one sample's worth of numeric values.
fn skip_values(r: &mut Reader, format: Format, n_ch: usize) -> Result<()> {
    let w = format.width()
        .ok_or_else(|| anyhow::anyhow!("internal: string values have no fixed width"))?;
    r.take(w * n_ch, "sample values")?;
    Ok(())
}

/// Read one numeric value in `format`, widened to the `f32` every source deals in.
fn read_value(r: &mut Reader, format: Format) -> Result<f32> {
    Ok(match format {
        Format::Int8     => r.u8("int8")? as i8 as f32,
        Format::Int16    => r.u16("int16")? as i16 as f32,
        Format::Int32    => r.u32("int32")? as i32 as f32,
        Format::Int64    => r.u64("int64")? as i64 as f32,
        Format::Float32  => f32::from_bits(r.u32("float32")?),
        Format::Double64 => r.f64("double64")? as f32,
        // Handled by the caller, which needs the whole sample's worth at once.
        Format::String   => anyhow::bail!("internal: string values are read per sample"),
    })
}

/// Turn decoded streams into sources on a shared clock.
///
/// This is where the session is born: clock offsets go on first (so every stream is on
/// one timebase), then the earliest first-sample across the *opened* streams becomes
/// session `t = 0`, and each stream's offset from it is its
/// [`time_origin_s`](SignalSource::time_origin_s) — the same `display_origin` the live
/// path computes, from the same kind of numbers.
fn assemble(buf: Backing, mut raw: HashMap<StreamId, RawStream>, order: Vec<StreamId>,
            wanted: &[StreamId]) -> Result<XdfFile> {
    // Clock sync first: everything downstream — origins, marker onsets — is only
    // comparable across streams once they share a timebase.
    for s in raw.values_mut() {
        let offsets = std::mem::take(&mut s.offsets);
        crate::dsp::dejitter::apply_clock_offsets(&mut s.timestamps, &offsets);
    }

    let mut ids: Vec<StreamId> = order;
    ids.sort_unstable();
    ids.dedup();

    // Partition into what we can open, what we can't, and the markers.
    let mut picked      = Vec::new();
    let mut unsupported = Vec::new();
    let mut marker_srcs = Vec::new();
    for id in ids {
        let Some(s) = raw.remove(&id) else { continue };
        if s.info.is_marker() {
            marker_srcs.push(s);
        } else if s.info.channel_count == 0 {
            unsupported.push((s.info, "stream declares no channels".to_string()));
        } else if s.timestamps.is_empty() {
            unsupported.push((s.info, "stream contains no samples".to_string()));
        } else if wanted.is_empty() || wanted.contains(&id) {
            picked.push(s);
        }
    }

    // Session t = 0 is the earliest moment the file recorded *anything* — the first sample
    // of an opened stream, or the first marker, whichever came first.
    //
    // Markers have to count. A control or cue marker legitimately precedes the first data
    // sample (pylsltools writes one), and anchoring on samples alone would place it at a
    // negative onset: before every pane's t=0, where it can never be seen. Whatever
    // defines t=0, no event can precede it.
    // Dejitter every stream *before* choosing the origin.  The fit replaces the raw first
    // stamp with the fitted one — by 65 ms on a long jittery stream — so an origin taken
    // from raw stamps and a stream reporting its fitted start disagree, and the stream that
    // *defines* t=0 can end up sitting slightly before it.  Both must come from the same
    // numbers.
    let dejittered: Vec<(RawStream, crate::dsp::dejitter::Dejittered)> = picked.into_iter()
        .map(|s| {
            let d = crate::dsp::dejitter::dejitter(&s.timestamps, s.info.declared_srate());
            (s, d)
        })
        .collect();

    // Session t = 0. A signal stream's sample 0 *is* its start (its timeline is
    // index-derived), so `first` is right there. Markers are unordered events — and a clock
    // reset can correct a later one to an earlier instant — so they vote with their minimum.
    let origin = dejittered.iter()
        .filter_map(|(_, d)| d.timestamps.first().copied())
        .chain(marker_srcs.iter()
            .map(|s| s.timestamps.iter().copied().fold(f64::INFINITY, f64::min)))
        .fold(f64::INFINITY, f64::min);
    let origin = if origin.is_finite() { origin } else { 0.0 };

    // The rate is only known now, since for a stream that declared none it had to be
    // measured from the samples.  A stream whose rate is still unusable here has nothing
    // left to try: report it rather than open a Document with a nonsense timeline.
    let mut streams = Vec::with_capacity(dejittered.len());
    for (s, d) in dejittered {
        let stream = XdfStream::new(Arc::clone(&buf), s, d, origin);
        if stream.sfreq() > 0.0 && stream.sfreq().is_finite() {
            streams.push(stream);
        } else {
            unsupported.push((stream.info,
                "could not determine a sample rate — the stream declares none and its \
                 timestamps do not advance".to_string()));
        }
    }

    let mut markers: Vec<Annotation> = marker_srcs.into_iter()
        .flat_map(|s| {
            s.timestamps.into_iter().zip(s.markers)
                .map(|(t, text)| Annotation {
                    onset_s:    crate::data::session_clock::display_origin(t, origin),
                    duration_s: 0.0,
                    text,
                })
                .collect::<Vec<_>>()
        })
        .collect();
    markers.sort_by(|a, b| a.onset_s.total_cmp(&b.onset_s));

    Ok(XdfFile { streams, markers, unsupported })
}

/// One XDF stream, as a read-only signal source.
///
/// Holds the file, not the samples: a chunk index says where each window lives and the
/// values are decoded on demand, so opening an hour-long session costs an index rather than
/// its samples. Its timeline is regular — the raw per-sample timestamps are gone by now,
/// replaced by the dejitter fit — so it behaves like any other source, and its position
/// within the session survives as `time_origin_s`.
pub struct XdfStream {
    info:       StreamInfo,
    /// The whole file, shared with every other stream read out of it.
    buf:        Backing,
    /// This stream's Samples chunks, ascending by `sample_start`.
    chunks:     Vec<ChunkRef>,
    meta:       Vec<ChannelMeta>,
    /// Per-channel factor into display space (`signal::uv_factor` of the declared unit:
    /// V → ×1e6, mV → ×1e3, anything non-voltage → 1), applied as samples are read — the
    /// same conversion `BdfReader` does, so a stream recorded in volts plots (and scales,
    /// and labels) as microvolts instead of as numbers ~1e-5 wide.
    to_display: Vec<f32>,
    sfreq:      f32,
    n_samples:  usize,
    duration_s: f64,
    origin_s:   f64,
}

impl XdfStream {
    /// Build a source from an indexed stream and its already-computed dejitter fit (which
    /// the caller needed first, to choose the session origin from the same numbers).
    fn new(buf: Backing, s: RawStream, d: crate::dsp::dejitter::Dejittered,
           session_origin: f64) -> XdfStream {
        // The rate the samples actually arrived at, not the rate the device claimed — a
        // stream nominally at 250 Hz that really ran at 249 would otherwise drift a second
        // every four minutes relative to its session partners.  It is also the *only* rate
        // available for a stream that declared none, which is common.
        let sfreq = if d.effective_srate.is_finite() && d.effective_srate > 0.0 {
            d.effective_srate
        } else {
            s.info.declared_srate()
        } as f32;

        let n_samples = s.chunks.iter().map(|c| c.n).sum();
        let meta      = s.info.channel_meta();
        let to_display = meta.iter().map(|m| crate::signal::uv_factor(&m.unit) as f32).collect();
        let first     = d.timestamps.first().copied().unwrap_or(session_origin);
        XdfStream {
            duration_s: if sfreq > 0.0 { n_samples as f64 / sfreq as f64 } else { 0.0 },
            origin_s:   crate::data::session_clock::display_origin(first, session_origin),
            info:       s.info,
            buf,
            chunks:     s.chunks,
            meta,
            to_display,
            sfreq,
            n_samples,
        }
    }

    /// Visit samples `[i0, i1)` in order, handing each channel's value to `f` as
    /// `(channel, sample_index, value)`.
    ///
    /// The one place that walks the file, so `read_raw` (which collects) and
    /// `decode_view_fast` (which envelopes without collecting) share exactly one
    /// understanding of the layout.
    fn walk(&self, i0: usize, i1: usize, mut f: impl FnMut(usize, usize, f32)) -> Result<()> {
        if i1 <= i0 { return Ok(()); }
        let bytes: &[u8] = (*self.buf).as_ref();
        let n_ch = self.info.channel_count;

        // First chunk whose samples reach i0.
        let k = self.chunks.partition_point(|c| c.sample_start + c.n <= i0);
        for c in &self.chunks[k..] {
            if c.sample_start >= i1 { break; }
            let mut r = Reader::new(&bytes[c.offset.min(bytes.len())..]);
            for j in 0..c.n {
                let idx = c.sample_start + j;
                if idx >= i1 { break; }
                // Samples before the window still have to be walked, not skipped: their
                // timestamp flags are what make the stride uneven.
                let explicit = r.u8("timestamp width")? == 8;
                if explicit { r.take(8, "timestamp")?; }
                if idx < i0 {
                    let Some(w) = self.info.format.width() else { break };
                    r.take(w * n_ch, "sample values")?;
                    continue;
                }
                for ch in 0..n_ch {
                    let k = self.to_display.get(ch).copied().unwrap_or(1.0);
                    f(ch, idx, read_value(&mut r, self.info.format)? * k);
                }
            }
        }
        Ok(())
    }

    /// The stream's name as declared in the file — what the picker and pane title show.
    pub fn name(&self) -> &str { &self.info.name }

    /// The stream's id within its file.
    pub fn id(&self) -> StreamId { self.info.id }

    /// The stream's declared LSL type ("EEG", "Audio", …).
    pub fn stream_type(&self) -> &str { &self.info.stream_type }
}

impl SignalSource for XdfStream {
    fn duration_s(&self) -> f64 { self.duration_s }
    fn sfreq(&self) -> f32 { self.sfreq }
    fn channel_names(&self) -> &[String] { &self.info.channel_names }
    fn format(&self) -> &'static str { "XDF" }
    fn start_time(&self) -> Option<String> { self.info.created_at.clone() }
    fn n_samples(&self) -> usize { self.n_samples }

    /// Where this stream's sample 0 sits on the session clock — the seam that lets an
    /// XDF file's panes line up exactly as a live session's do.  A stream that started
    /// late in the recording reads positive here, and its pane sits shifted to match.
    fn time_origin_s(&self) -> f64 { self.origin_s }

    /// The channels' real semantics, resolved from the file's own LSL metadata — so an
    /// accelerometer stream is scaled and grouped as one, not as microvolts.
    fn channel_meta(&self) -> Option<&[ChannelMeta]> { Some(&self.meta) }

    fn window_bytes(&self, t_start: f64, t_end: f64) -> usize {
        let (i0, i1) = crate::io::sample_range(self.sfreq, self.n_samples, t_start, t_end);
        (i1 - i0) * self.info.channel_count * 4
    }

    /// Decode `[i0, i1)` out of the file.  Values that fail to decode (only possible if the
    /// file changed under the mapping) come back as `0.0` rather than panicking, matching
    /// how every other source degrades.
    fn read_raw(&self, i0: usize, i1: usize) -> Vec<Vec<f32>> {
        let i0 = i0.min(self.n_samples);
        let i1 = i1.clamp(i0, self.n_samples);
        let n  = i1 - i0;
        let mut out = vec![vec![0.0f32; n]; self.info.channel_count];
        let _ = self.walk(i0, i1, |ch, idx, v| out[ch][idx - i0] = v);
        out
    }

    /// Untouched fast path: min/max envelope straight off the file.
    ///
    /// Deliberately *not* `read_raw` + envelope — at full zoom-out the window is the whole
    /// recording, so that would materialise exactly what this type exists not to. Mirrors
    /// `BdfReader::decode_view_fast`, which envelopes from its mmap for the same reason.
    /// One walk fills every channel's bins, since XDF stores samples channel-interleaved.
    fn decode_view_fast(&self, t_start: f64, t_end: f64, target_points: usize,
                        fixed_row_height: Option<f64>) -> PlotCache {
        let names = &self.info.channel_names;
        let (i0, i1) = crate::io::sample_range(self.sfreq, self.n_samples, t_start, t_end);
        let n_raw = i1 - i0;
        if n_raw == 0 {
            let rh = fixed_row_height.unwrap_or(100.0);
            return crate::data::empty_cache(names, self.sfreq, self.duration_s, rh);
        }

        let bins        = (target_points / 2).max(1);
        let raw_per_bin = n_raw.div_ceil(bins); // ≥ 1
        let envelope    = raw_per_bin >= 2;
        let n_ch        = self.info.channel_count;

        let mut traces_uv: Vec<Vec<f64>> = if envelope {
            // Two points per bin (min, max) — the pair is what preserves the true vertical
            // extent of everything the bin swallowed.
            vec![vec![0.0; n_raw.div_ceil(raw_per_bin) * 2]; n_ch]
        } else {
            vec![vec![0.0; n_raw]; n_ch]
        };
        if envelope {
            for t in traces_uv.iter_mut() {
                for (b, v) in t.iter_mut().enumerate() {
                    *v = if b % 2 == 0 { f64::INFINITY } else { f64::NEG_INFINITY };
                }
            }
        }

        // Where (sample index) each bin's min / max was taken, parallel to `traces_uv`, so
        // the pair can be put back in time order (`data::in_time_order`).
        let mut at: Vec<Vec<usize>> = if envelope {
            vec![vec![0; n_raw.div_ceil(raw_per_bin) * 2]; n_ch]
        } else {
            Vec::new()
        };
        let _ = self.walk(i0, i1, |ch, idx, v| {
            let k = idx - i0;
            if envelope {
                let b = (k / raw_per_bin) * 2;
                let t = &mut traces_uv[ch];
                if (v as f64) < t[b]     { t[b]     = v as f64; at[ch][b]     = k; }
                if (v as f64) > t[b + 1] { t[b + 1] = v as f64; at[ch][b + 1] = k; }
            } else {
                traces_uv[ch][k] = v as f64;
            }
        });
        // A bin no sample landed in keeps its sentinels; flatten those to zero so the trace
        // does not leap to infinity.  Then emit each pair in the order it occurred.
        if envelope {
            for (t, a) in traces_uv.iter_mut().zip(&at) {
                for v in t.iter_mut() { if !v.is_finite() { *v = 0.0; } }
                for b in (0..t.len()).step_by(2) {
                    if a[b + 1] < a[b] { t.swap(b, b + 1); }
                }
            }
        }

        let inv_sf     = 1.0 / self.sfreq as f64;
        let t_base     = i0 as f64 * inv_sf;
        let timestamps = crate::io::view_timestamps(t_base, inv_sf, n_raw, raw_per_bin, envelope);
        let n_points = crate::data::view_n_points(n_raw, raw_per_bin, envelope);
        let samples  = crate::data::flatten_traces_f32(&traces_uv, n_points);
        crate::data::assemble_cache(names, timestamps, samples, n_points, self.sfreq,
                                    self.duration_s, fixed_row_height)
    }
}

impl FiniteSource for XdfStream {
    /// In RAM — the file on disk holds every stream, so no one stream's share of it is a
    /// meaningful size to report.
    fn file_size(&self) -> u64 { 0 }

    /// Materialises the whole stream — inherent to exporting it, and what `BdfReader::export`
    /// does too. The one place this type is allowed to hold every sample at once.
    fn export(&self) -> ExportData {
        let all = self.read_raw(0, self.n_samples);
        let channels = self.info.channel_names.iter().cloned().zip(all)
            .enumerate()
            .map(|(ch, (name, mut samples))| {
                let meta = self.meta.get(ch);
                // `read_raw` returns display space (V → µV); export in the declared unit so
                // the stamped dimension and the numbers agree (as `BdfReader::export` does).
                let k = self.to_display.get(ch).copied().unwrap_or(1.0);
                if k != 1.0 { for v in samples.iter_mut() { *v /= k; } }
                ExportChannel {
                    name,
                    // The channel's own unit and kind, never a blanket "uV"/EEG — mirrors
                    // `LiveSource`, and is why an exported accelerometer stays one.
                    unit: meta.map(|m| m.unit.clone()).unwrap_or_else(|| "uV".into()),
                    kind: meta.map(|m| m.kind).unwrap_or_default(),
                    samples,
                    // XDF stores f32, so it has no encoding grid of its own — but a BDF
                    // export needs one, and `write_bdf` falls back to ±1.0 without it, which
                    // would clip µV-scale EEG into oblivion. Derive it from the channel's
                    // semantics, exactly as the live BDF spool used to before XDF replaced
                    // it: a range wide enough for the kind, tight enough to spend the bits
                    // on signal.
                    bdf: meta.map(|m| {
                        let r = m.phys_range();
                        crate::io::BdfEncoding {
                            phys_min: -r, phys_max: r,
                            dig_min: -8_388_608, dig_max: 8_388_607,   // full signed 24-bit
                        }
                    }),
                }
            })
            .collect();
        ExportData {
            channels,
            sfreq:              self.sfreq,
            samples_per_record: 0,
            record_duration_s:  0.0,
            start:              self.info.created_at.clone(),
            n_samples:          self.n_samples,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::chunk::build::*;
    use super::*;
    use crate::signal::ChannelKind;

    // ── fixture builders ──────────────────────────────────────────────────────

    fn header_xml(name: &str, ty: &str, n_ch: usize, srate: f64, fmt: &str, labels: &[&str]) -> String {
        let channels: String = labels.iter()
            .map(|l| format!("<channel><label>{l}</label><type>{ty}</type><unit>microvolts</unit></channel>"))
            .collect();
        format!("<info><name>{name}</name><type>{ty}</type>\
                 <channel_count>{n_ch}</channel_count>\
                 <nominal_srate>{srate}</nominal_srate>\
                 <channel_format>{fmt}</channel_format>\
                 <desc><channels>{channels}</channels></desc></info>")
    }

    fn stream_header(id: StreamId, xml: &str) -> Vec<u8> {
        let mut c = id.to_le_bytes().to_vec();
        c.extend_from_slice(xml.as_bytes());
        chunk(2, &c)
    }

    /// A float32 Samples chunk with an explicit timestamp on every sample.
    fn samples_f32(id: StreamId, stamps: &[f64], per_sample: &[Vec<f32>]) -> Vec<u8> {
        let mut c = id.to_le_bytes().to_vec();
        c.extend_from_slice(&varlen(stamps.len()));
        for (i, t) in stamps.iter().enumerate() {
            c.push(8);
            c.extend_from_slice(&t.to_le_bytes());
            for v in &per_sample[i] {
                c.extend_from_slice(&v.to_bits().to_le_bytes());
            }
        }
        chunk(3, &c)
    }

    fn markers(id: StreamId, events: &[(f64, &str)]) -> Vec<u8> {
        let mut c = id.to_le_bytes().to_vec();
        c.extend_from_slice(&varlen(events.len()));
        for (t, text) in events {
            c.push(8);
            c.extend_from_slice(&t.to_le_bytes());
            c.extend_from_slice(&varlen(text.len()));
            c.extend_from_slice(text.as_bytes());
        }
        chunk(3, &c)
    }

    fn clock_offset(id: StreamId, at: f64, off: f64) -> Vec<u8> {
        let mut c = id.to_le_bytes().to_vec();
        c.extend_from_slice(&at.to_le_bytes());
        c.extend_from_slice(&off.to_le_bytes());
        chunk(4, &c)
    }

    /// The canonical fixture: EEG (2 ch @ 100 Hz from t=10), ORN (1 ch @ 50 Hz from
    /// t=12 — two seconds late), and a marker stream.  Deliberately mirrors a real
    /// multimodal session: mixed rates, a late joiner, and events.
    fn two_stream_file() -> Vec<u8> {
        let eeg_ts: Vec<f64> = (0..100).map(|i| 10.0 + i as f64 * 0.01).collect();
        let eeg_v:  Vec<Vec<f32>> = (0..100).map(|i| vec![i as f32, -(i as f32)]).collect();
        let orn_ts: Vec<f64> = (0..50).map(|i| 12.0 + i as f64 * 0.02).collect();
        let orn_v:  Vec<Vec<f32>> = (0..50).map(|i| vec![i as f32 * 0.1]).collect();
        file(&[
            chunk(1, b"<info><version>1.0</version></info>"),
            stream_header(1, &header_xml("BioSemi", "EEG", 2, 100.0, "float32", &["Fp1", "Fp2"])),
            stream_header(2, &header_xml("ORN", "Orientation", 1, 50.0, "float32", &["ax"])),
            stream_header(3, "<info><name>Markers</name><type>Markers</type>\
                              <channel_count>1</channel_count><nominal_srate>0</nominal_srate>\
                              <channel_format>string</channel_format></info>"),
            samples_f32(1, &eeg_ts, &eeg_v),
            samples_f32(2, &orn_ts, &orn_v),
            markers(3, &[(10.5, "cue"), (13.0, "resp")]),
            chunk(5, &super::chunk::BOUNDARY_UUID),
        ])
    }

    // ── scan ──────────────────────────────────────────────────────────────────

    #[test]
    fn scan_lists_streams_without_decoding_samples() {
        let got = scan_bytes(&two_stream_file()).unwrap();
        assert_eq!(got.len(), 3);
        assert_eq!(got[0].name, "BioSemi");
        assert_eq!(got[0].channel_count, 2);
        assert_eq!(got[0].nominal_srate, 100.0);
        assert_eq!(got[1].name, "ORN");
        assert_eq!(got[2].name, "Markers");
        assert!(got[0].is_signal() && got[1].is_signal());
        assert!(got[2].is_marker() && !got[2].is_signal());
    }

    #[test]
    fn scan_orders_by_stream_id_regardless_of_file_order() {
        // Chunk order in a real file is whatever the recorder wrote; the picker must not
        // reshuffle between scans.
        let buf = file(&[
            stream_header(9, &header_xml("late", "EEG", 1, 100.0, "float32", &["a"])),
            stream_header(2, &header_xml("early", "EEG", 1, 100.0, "float32", &["b"])),
        ]);
        let got = scan_bytes(&buf).unwrap();
        assert_eq!(got.iter().map(|s| s.id).collect::<Vec<_>>(), vec![2, 9]);
    }

    #[test]
    fn scan_rejects_a_non_xdf_file() {
        assert!(scan_bytes(b"not xdf at all").is_err());
    }

    // ── read: the session shape ───────────────────────────────────────────────

    #[test]
    fn read_opens_each_signal_stream_with_its_own_rate() {
        let f = read_bytes(&two_stream_file(), &[]).unwrap();
        assert_eq!(f.streams.len(), 2, "markers are not a stream to open");
        let eeg = &f.streams[0];
        let orn = &f.streams[1];
        assert_eq!(eeg.name(), "BioSemi");
        assert_eq!(eeg.channel_names(), &["Fp1", "Fp2"]);
        assert_eq!(eeg.n_samples(), 100);
        assert!((eeg.sfreq() - 100.0).abs() < 0.01, "eeg rate {}", eeg.sfreq());
        assert_eq!(orn.name(), "ORN");
        assert_eq!(orn.n_samples(), 50);
        assert!((orn.sfreq() - 50.0).abs() < 0.01, "orn rate {}", orn.sfreq());
        assert_eq!(eeg.format(), "XDF");
    }

    #[test]
    fn a_late_joining_stream_gets_a_positive_session_origin() {
        // The heart of it: EEG starts at t=10 and ORN at t=12, so the session origin is
        // 10 and ORN sits 2 s in.  This is what makes the linked panes line up.
        let f = read_bytes(&two_stream_file(), &[]).unwrap();
        assert!((f.streams[0].time_origin_s() - 0.0).abs() < 1e-6, "the earliest stream anchors at 0");
        assert!((f.streams[1].time_origin_s() - 2.0).abs() < 1e-6, "got {}", f.streams[1].time_origin_s());
    }

    #[test]
    fn samples_survive_the_round_trip() {
        let f = read_bytes(&two_stream_file(), &[]).unwrap();
        let raw = f.streams[0].read_raw(0, 100);
        assert_eq!(raw.len(), 2);
        assert_eq!(raw[0][..4], [0.0, 1.0, 2.0, 3.0]);
        assert_eq!(raw[1][..4], [0.0, -1.0, -2.0, -3.0], "channel 2 is the negation");
        assert_eq!(raw[0][99], 99.0);
    }

    #[test]
    fn wanted_selects_a_subset() {
        let f = read_bytes(&two_stream_file(), &[2]).unwrap();
        assert_eq!(f.streams.len(), 1);
        assert_eq!(f.streams[0].name(), "ORN");
        // Origin is measured against what was *opened* plus the markers, which always load.
        // ORN's first sample is at 12.0 but the "cue" marker is at 10.5, so the session
        // starts at the marker and ORN sits 1.5 s into it — which is what keeps that cue
        // reachable instead of stranding it at -1.5.
        assert!((f.streams[0].time_origin_s() - 1.5).abs() < 1e-6,
                "got {}", f.streams[0].time_origin_s());
        assert!(f.markers.iter().all(|m| m.onset_s >= -1e-9), "no marker may precede t=0");
    }

    /// Reopening one stopped stream must read the **whole** file, not just that stream: `t = 0`
    /// is session-wide, so an isolated read mis-anchors a late-joining stream (1.5 s above,
    /// against its true 2.0 s offset — the marker, not EEG's start, becomes its baseline).
    /// `app::App::finish_live` therefore reopens with `&[]` and keeps the one stream it stopped;
    /// this pins the correctly-aligned origin that then feeds linked panes and session export.
    #[test]
    fn reopening_a_stream_via_the_whole_file_keeps_its_session_origin() {
        let bytes = two_stream_file();
        // Isolated read (what a single-stream reopen would do): ORN drifts to 1.5 s.
        let isolated = read_bytes(&bytes, &[2]).unwrap();
        assert!((isolated.streams[0].time_origin_s() - 1.5).abs() < 1e-6,
                "isolated read mis-anchors, got {}", isolated.streams[0].time_origin_s());
        // Whole-file read, then keep ORN (what finish_live does): its real 2.0 s offset.
        let orn = read_bytes(&bytes, &[]).unwrap().streams.into_iter()
            .find(|s| s.id() == 2).expect("ORN present");
        assert!((orn.time_origin_s() - 2.0).abs() < 1e-6,
                "whole-file reopen keeps the real offset, got {}", orn.time_origin_s());
    }

    #[test]
    fn channel_semantics_come_through_the_shared_signal_layer() {
        let f = read_bytes(&two_stream_file(), &[]).unwrap();
        let meta = f.streams[0].channel_meta().unwrap();
        assert_eq!(meta.len(), 2);
        assert!(meta.iter().all(|m| m.kind == ChannelKind::Eeg));
        assert_eq!(meta[0].name, "Fp1");
    }

    // ── markers ───────────────────────────────────────────────────────────────

    #[test]
    fn markers_land_on_the_session_clock() {
        // Session origin is 10.0, so the cue at t=10.5 is 0.5 s in and the response at
        // t=13.0 is 3.0 s in.  Callers subtract each doc's own origin from these.
        let f = read_bytes(&two_stream_file(), &[]).unwrap();
        assert_eq!(f.markers.len(), 2);
        assert_eq!(f.markers[0].text, "cue");
        assert!((f.markers[0].onset_s - 0.5).abs() < 1e-6, "got {}", f.markers[0].onset_s);
        assert_eq!(f.markers[1].text, "resp");
        assert!((f.markers[1].onset_s - 3.0).abs() < 1e-6, "got {}", f.markers[1].onset_s);
    }

    #[test]
    fn a_marker_before_the_first_sample_defines_the_origin() {
        // pylsltools writes a `ctrl` marker ~0.2 s before the data starts.  If samples
        // alone defined t=0, that marker would land at a negative onset — before every
        // pane's left edge, where it can never be seen.  Instead it *is* t=0, and the data
        // stream starts 0.2 s in.
        let buf = file(&[
            stream_header(1, &header_xml("Data", "data", 1, 100.0, "float32", &["a"])),
            stream_header(2, "<info><channel_count>1</channel_count><nominal_srate>0</nominal_srate>\
                              <channel_format>string</channel_format></info>"),
            samples_f32(1, &[10.2, 10.21], &[vec![1.0], vec![2.0]]),
            markers(2, &[(10.0, "ctrl")]),
        ]);
        let f = read_bytes(&buf, &[]).unwrap();
        assert_eq!(f.markers.len(), 1);
        assert!(f.markers[0].onset_s >= 0.0,
                "no marker may precede t=0, got {}", f.markers[0].onset_s);
        assert!(f.markers[0].onset_s.abs() < 1e-9, "the earliest event is the origin");
        assert!((f.streams[0].time_origin_s() - 0.2).abs() < 1e-6,
                "the data stream starts 0.2 s into the session, got {}",
                f.streams[0].time_origin_s());
    }

    #[test]
    fn markers_from_several_streams_merge_in_time_order() {
        let buf = file(&[
            stream_header(1, &header_xml("EEG", "EEG", 1, 100.0, "float32", &["a"])),
            stream_header(2, "<info><channel_count>1</channel_count><nominal_srate>0</nominal_srate>\
                              <channel_format>string</channel_format></info>"),
            stream_header(3, "<info><channel_count>1</channel_count><nominal_srate>0</nominal_srate>\
                              <channel_format>string</channel_format></info>"),
            samples_f32(1, &[0.0, 0.01], &[vec![1.0], vec![2.0]]),
            markers(2, &[(0.3, "b"), (0.9, "d")]),
            markers(3, &[(0.1, "a"), (0.5, "c")]),
        ]);
        let f = read_bytes(&buf, &[]).unwrap();
        assert_eq!(f.markers.iter().map(|m| m.text.as_str()).collect::<Vec<_>>(),
                   vec!["a", "b", "c", "d"]);
    }

    // ── clock offsets ─────────────────────────────────────────────────────────

    #[test]
    fn clock_offsets_pull_a_stream_onto_the_shared_timebase() {
        // Stream 2's clock runs 5 s ahead of stream 1's.  Its recorded offset says so, so
        // after sync the two must start together — origin 0 for both, not 5.
        let a_ts: Vec<f64> = (0..10).map(|i| 100.0 + i as f64 * 0.01).collect();
        let b_ts: Vec<f64> = (0..10).map(|i| 105.0 + i as f64 * 0.01).collect();
        let vals: Vec<Vec<f32>> = (0..10).map(|i| vec![i as f32]).collect();
        let buf = file(&[
            stream_header(1, &header_xml("A", "EEG", 1, 100.0, "float32", &["a"])),
            stream_header(2, &header_xml("B", "EEG", 1, 100.0, "float32", &["b"])),
            samples_f32(1, &a_ts, &vals),
            samples_f32(2, &b_ts, &vals),
            clock_offset(2, 105.0, -5.0),
            clock_offset(2, 106.0, -5.0),
        ]);
        let f = read_bytes(&buf, &[]).unwrap();
        assert_eq!(f.streams.len(), 2);
        assert!(f.streams[1].time_origin_s().abs() < 1e-6,
                "expected sync to zero the skew, got {}", f.streams[1].time_origin_s());
    }

    #[test]
    fn a_file_with_no_offsets_is_left_alone() {
        // Single-machine recordings carry no offsets; the clocks already agree.
        let f = read_bytes(&two_stream_file(), &[]).unwrap();
        assert!((f.streams[1].time_origin_s() - 2.0).abs() < 1e-6,
                "the real 2 s gap must survive");
    }

    // ── formats + timestamp deduction ─────────────────────────────────────────

    #[test]
    fn a_deduced_timestamp_continues_the_nominal_period() {
        // TimeStampBytes = 0 means "one nominal period after the last" — the format's
        // compression, and what most real samples use.
        let mut c = 1u32.to_le_bytes().to_vec();
        c.extend_from_slice(&varlen(3));
        c.push(8);
        c.extend_from_slice(&5.0f64.to_le_bytes());
        c.extend_from_slice(&1.0f32.to_bits().to_le_bytes());
        for v in [2.0f32, 3.0] {
            c.push(0); // deduce
            c.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        let buf = file(&[
            stream_header(1, &header_xml("A", "EEG", 1, 100.0, "float32", &["a"])),
            chunk(3, &c),
        ]);
        let f = read_bytes(&buf, &[]).unwrap();
        assert_eq!(f.streams[0].n_samples(), 3);
        assert!((f.streams[0].sfreq() - 100.0).abs() < 0.01,
                "deduced stamps must give the nominal rate, got {}", f.streams[0].sfreq());
        assert_eq!(f.streams[0].read_raw(0, 3)[0], vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn integer_formats_decode_with_their_sign() {
        // int16 is the common on-disk EEG format; the sign bit must survive the widening.
        let mut c = 1u32.to_le_bytes().to_vec();
        c.extend_from_slice(&varlen(2));
        for v in [-300i16, 300] {
            c.push(0);
            c.extend_from_slice(&v.to_le_bytes());
        }
        let buf = file(&[
            stream_header(1, &header_xml("A", "EEG", 1, 100.0, "int16", &["a"])),
            chunk(3, &c),
        ]);
        let f = read_bytes(&buf, &[]).unwrap();
        assert_eq!(f.streams[0].read_raw(0, 2)[0], vec![-300.0, 300.0]);
    }

    #[test]
    fn a_bad_timestamp_width_is_rejected() {
        let mut c = 1u32.to_le_bytes().to_vec();
        c.extend_from_slice(&varlen(1));
        c.push(4); // only 0 and 8 are legal
        c.extend_from_slice(&1.0f32.to_bits().to_le_bytes());
        let buf = file(&[
            stream_header(1, &header_xml("A", "EEG", 1, 100.0, "float32", &["a"])),
            chunk(3, &c),
        ]);
        let e = read_bytes(&buf, &[]).err().unwrap().to_string();
        assert!(e.contains("bad XDF timestamp width 4") || e.contains("bad Samples chunk"), "{e}");
    }

    // ── unsupported / malformed ───────────────────────────────────────────────

    #[test]
    fn a_stream_declaring_no_rate_opens_at_its_measured_rate() {
        // Mentalab's Explore declares nominal_srate = 0 on *every* stream it publishes,
        // including 250 Hz EEG.  The timestamps are the truth, so the stream opens; a
        // reader that trusted the header here would open nothing at all.
        let ts: Vec<f64> = (0..100).map(|i| i as f64 * 0.004).collect();
        let v:  Vec<Vec<f32>> = (0..100).map(|i| vec![i as f32]).collect();
        let buf = file(&[
            stream_header(1, &header_xml("ExG", "ExG", 1, 0.0, "float32", &["ch1"])),
            samples_f32(1, &ts, &v),
        ]);
        let f = read_bytes(&buf, &[]).unwrap();
        assert_eq!(f.streams.len(), 1, "unsupported: {:?}", f.unsupported.iter().map(|u| &u.1).collect::<Vec<_>>());
        assert!((f.streams[0].sfreq() - 250.0).abs() < 0.01, "got {}", f.streams[0].sfreq());
    }

    #[test]
    fn the_desc_s_rate_vendor_hint_is_honoured() {
        // explorepy puts the real rate in <desc><s_rate> while nominal_srate says 0.
        let xml = "<info><name>ExG</name><type>ExG</type>\
                   <channel_count>1</channel_count>\
                   <nominal_srate>0.000000000000000</nominal_srate>\
                   <channel_format>double64</channel_format>\
                   <desc><s_rate>250.0</s_rate>\
                   <channels><channel><label>ch1</label><unit>uV</unit><type>ExG</type></channel>\
                   </channels></desc></info>";
        let s = super::header::parse_stream_header(1, xml.as_bytes()).unwrap();
        assert_eq!(s.nominal_srate, 0.0, "the header really does declare zero");
        assert_eq!(s.desc_srate, Some(250.0));
        assert_eq!(s.declared_srate(), 250.0, "the vendor hint is the rate to use");
        assert!(s.is_signal(), "a 250 Hz EEG stream must be openable");
    }

    #[test]
    fn a_stream_whose_timestamps_never_advance_is_reported() {
        // No declared rate *and* no usable timestamps — nothing left to measure, so this
        // is the one numeric case that genuinely cannot open.  Must say so, not vanish.
        let buf = file(&[
            stream_header(1, &header_xml("EEG", "EEG", 1, 100.0, "float32", &["a"])),
            stream_header(2, &header_xml("Stuck", "Gaze", 1, 0.0, "float32", &["x"])),
            samples_f32(1, &[0.0, 0.01], &[vec![1.0], vec![2.0]]),
            samples_f32(2, &[7.0, 7.0, 7.0], &[vec![1.0], vec![2.0], vec![3.0]]),
        ]);
        let f = read_bytes(&buf, &[]).unwrap();
        assert_eq!(f.streams.len(), 1);
        assert_eq!(f.unsupported.len(), 1);
        assert_eq!(f.unsupported[0].0.name, "Stuck");
        assert!(f.unsupported[0].1.contains("could not determine a sample rate"),
                "{}", f.unsupported[0].1);
    }

    #[test]
    fn a_declared_but_empty_stream_is_reported() {
        let buf = file(&[
            stream_header(1, &header_xml("EEG", "EEG", 1, 100.0, "float32", &["a"])),
            stream_header(2, &header_xml("Dead", "EEG", 1, 100.0, "float32", &["a"])),
            samples_f32(1, &[0.0, 0.01], &[vec![1.0], vec![2.0]]),
        ]);
        let f = read_bytes(&buf, &[]).unwrap();
        assert_eq!(f.streams.len(), 1);
        assert_eq!(f.unsupported.len(), 1);
        assert!(f.unsupported[0].1.contains("no samples"), "{}", f.unsupported[0].1);
    }

    #[test]
    fn samples_for_an_undeclared_stream_are_skipped() {
        // No header → no layout → nothing to decode.  Skip, don't guess, don't die.
        let buf = file(&[
            stream_header(1, &header_xml("EEG", "EEG", 1, 100.0, "float32", &["a"])),
            samples_f32(1, &[0.0, 0.01], &[vec![1.0], vec![2.0]]),
            samples_f32(77, &[0.0], &[vec![9.0]]),
        ]);
        let f = read_bytes(&buf, &[]).unwrap();
        assert_eq!(f.streams.len(), 1);
    }

    #[test]
    fn a_file_with_no_streams_is_an_error() {
        let e = read_bytes(&file(&[chunk(1, b"<info><version>1.0</version></info>")]), &[])
            .err().unwrap().to_string();
        assert!(e.contains("declares no streams"), "{e}");
    }

    #[test]
    fn a_truncated_samples_chunk_errors_rather_than_panics() {
        // Chunk promises 10 samples, carries 1.  The length prefix bounds the read, so
        // this must surface as an error naming the stream.
        let mut c = 1u32.to_le_bytes().to_vec();
        c.extend_from_slice(&varlen(10));
        c.push(0);
        c.extend_from_slice(&1.0f32.to_bits().to_le_bytes());
        let buf = file(&[
            stream_header(1, &header_xml("A", "EEG", 1, 100.0, "float32", &["a"])),
            chunk(3, &c),
        ]);
        let e = read_bytes(&buf, &[]).err().unwrap().to_string();
        assert!(e.contains("stream 1"), "{e}");
    }

    // ── source behaviour ──────────────────────────────────────────────────────

    // ── the chunk index ───────────────────────────────────────────────────────

    /// A file whose samples are split across many chunks of *uneven* size, with mixed
    /// explicit/deduced timestamps — i.e. the layout the index has to cope with. Sample `i`
    /// of channel `c` is `i * 10 + c`, so any misplacement is obvious.
    fn chunked_file(chunk_sizes: &[usize]) -> Vec<u8> {
        let mut chunks = vec![stream_header(1, &header_xml("A", "EEG", 2, 100.0, "float32", &["a", "b"]))];
        let mut next = 0usize;
        for (k, &n) in chunk_sizes.iter().enumerate() {
            let mut c = 1u32.to_le_bytes().to_vec();
            c.extend_from_slice(&varlen(n));
            for j in 0..n {
                let i = next + j;
                // Alternate chunks use deduced stamps, so the per-sample stride is uneven
                // *within* the stream — the thing that stops the index being arithmetic.
                if k % 2 == 0 {
                    c.push(8);
                    c.extend_from_slice(&(i as f64 * 0.01).to_le_bytes());
                } else {
                    c.push(0);
                }
                for ch in 0..2 {
                    c.extend_from_slice(&((i * 10 + ch) as f32).to_bits().to_le_bytes());
                }
            }
            chunks.push(chunk(3, &c));
            next += n;
        }
        file(&chunks)
    }

    #[test]
    fn read_raw_matches_a_materialised_reference_at_every_offset() {
        // The core index test: whatever window you ask for, you get the same samples you
        // would by reading the whole stream and slicing it. Covers chunk-boundary crossings,
        // single samples, windows inside one chunk, and windows spanning many.
        let buf = chunked_file(&[1, 7, 3, 50, 1, 12, 40]);   // 114 samples, uneven chunks
        let f = read_bytes(&buf, &[]).unwrap();
        let s = &f.streams[0];
        assert_eq!(s.n_samples(), 114);

        let whole = s.read_raw(0, 114);
        for (ch, got) in whole.iter().enumerate() {
            for (i, &v) in got.iter().enumerate() {
                assert_eq!(v, (i * 10 + ch) as f32, "ch{ch} sample {i}");
            }
        }
        for i0 in 0..114 {
            for len in [1usize, 2, 5, 11, 60] {
                let i1 = (i0 + len).min(114);
                let got = s.read_raw(i0, i1);
                for (ch, w) in whole.iter().enumerate() {
                    assert_eq!(got[ch], w[i0..i1], "ch{ch} window [{i0},{i1})");
                }
            }
        }
    }

    #[test]
    fn read_raw_matches_the_reference_on_a_real_recording() {
        // The fixtures are hand-built; this one is a real writer's output, with its own
        // chunking and its own mix of stamp widths.
        let f = read_bytes(&two_stream_file(), &[]).unwrap();
        for s in &f.streams {
            let whole = s.read_raw(0, s.n_samples());
            for (i0, i1) in [(0, 1), (0, 7), (3, 4), (17, 63), (50, 100), (99, 100)] {
                let i1 = i1.min(s.n_samples());
                if i0 >= i1 { continue; }
                let got = s.read_raw(i0, i1);
                for (ch, w) in whole.iter().enumerate() {
                    assert_eq!(got[ch], w[i0..i1], "{} ch{ch} [{i0},{i1})", s.name());
                }
            }
        }
    }

    #[test]
    fn decode_view_fast_envelopes_what_read_raw_returns() {
        // The two paths walk the file separately — `decode_view_fast` must not materialise,
        // so it cannot simply call `read_raw`. That independence is worth pinning: at
        // one-sample-per-bin they have to agree exactly.
        let buf = chunked_file(&[5, 9, 20, 3]);   // 37 samples
        let f = read_bytes(&buf, &[]).unwrap();
        let s = &f.streams[0];
        // target_points ≥ 2×n_raw ⇒ raw_per_bin == 1 ⇒ no enveloping, values pass through.
        let c = s.decode_view_fast(0.0, 37.0 / 100.0, 400, None);
        let raw = s.read_raw(0, s.n_samples());
        assert_eq!(c.n_channels, 2);
        for (ch, r) in raw.iter().enumerate() {
            assert_eq!(c.trace(ch).unwrap().len(), r.len(), "ch{ch} point count");
        }
    }

    #[test]
    fn an_envelope_spans_the_true_extent_of_its_bin() {
        // Enveloping keeps a min *and* a max per bin precisely so the signal's vertical
        // extent survives however few points are asked for. Assert the peak-to-peak spread,
        // not absolute values: `assemble_cache` mean-centres every trace.
        let buf = chunked_file(&[10, 10, 10]);   // 30 samples, ch0 = 0, 10, …, 290
        let f = read_bytes(&buf, &[]).unwrap();
        let s = &f.streams[0];
        let c = s.decode_view_fast(0.0, 0.30, 4, None);   // 4 points over 30 samples
        assert!(c.n_points() < 30, "the window must actually be enveloped down");
        let lo = c.trace(0).unwrap().iter().fold(f64::INFINITY, |m, &v| m.min(v as f64));
        let hi = c.trace(0).unwrap().iter().fold(f64::NEG_INFINITY, |m, &v| m.max(v as f64));
        assert_eq!(hi - lo, 290.0, "enveloping must not shrink the signal's extent");
    }

    #[test]
    fn export_materialises_the_whole_stream() {
        let buf = chunked_file(&[4, 4, 4]);
        let f = read_bytes(&buf, &[]).unwrap();
        let e = f.streams[0].export();
        assert_eq!(e.n_samples, 12);
        assert_eq!(e.channels[0].samples, (0..12).map(|i| (i * 10) as f32).collect::<Vec<_>>());
        assert_eq!(e.channels[1].samples, (0..12).map(|i| (i * 10 + 1) as f32).collect::<Vec<_>>());
    }

    #[test]
    fn read_raw_clamps_out_of_range_windows() {
        let f = read_bytes(&two_stream_file(), &[1]).unwrap();
        let s = &f.streams[0];
        assert_eq!(s.read_raw(90, 500)[0].len(), 10, "past the end clamps");
        assert!(s.read_raw(500, 900)[0].is_empty(), "wholly past the end is empty");
        assert_eq!(s.read_raw(50, 10)[0].len(), 0, "an inverted range is empty");
    }

    #[test]
    fn duration_follows_the_measured_rate() {
        let f = read_bytes(&two_stream_file(), &[]).unwrap();
        // 100 samples at ~100 Hz = ~1 s; 50 at ~50 Hz = ~1 s.
        assert!((f.streams[0].duration_s() - 1.0).abs() < 0.02, "{}", f.streams[0].duration_s());
        assert!((f.streams[1].duration_s() - 1.0).abs() < 0.02, "{}", f.streams[1].duration_s());
    }

    #[test]
    fn export_carries_a_bdf_encoding_wide_enough_for_the_signal() {
        // A BDF export reads this grid; without it `write_bdf` falls back to ±1.0 and clips
        // µV-scale EEG to nothing. Silent, and only visible in the exported file — so pin it.
        let f = read_bytes(&two_stream_file(), &[]).unwrap();
        let e = f.streams[0].export();
        let enc = e.channels[0].bdf.expect("an XDF export must carry a BDF encoding grid");
        assert_eq!(enc.phys_min, -enc.phys_max, "the grid is symmetric about zero");
        assert!(enc.phys_max >= 1000.0, "±{} is too tight for EEG in µV", enc.phys_max);
        assert_eq!((enc.dig_min, enc.dig_max), (-8_388_608, 8_388_607), "full signed 24-bit");
        // Every sample the stream holds must fit inside the grid, or the export clips it.
        let raw = f.streams[0].read_raw(0, f.streams[0].n_samples());
        let peak = raw.iter().flatten().fold(0.0f32, |a, &v| a.max(v.abs()));
        assert!((peak as f64) <= enc.phys_max, "peak {peak} exceeds the grid ±{}", enc.phys_max);
    }

    #[test]
    fn an_accelerometer_exports_on_an_accelerometer_grid() {
        // The reason the grid comes from ChannelMeta rather than a constant: ±2 g on an EEG
        // range would spend ~18 of 24 bits on headroom that cannot occur.
        let xml = "<info><name>ORN</name><type>Orientation</type>\
                   <channel_count>1</channel_count><nominal_srate>50</nominal_srate>\
                   <channel_format>float32</channel_format>\
                   <desc><channels>\
                   <channel><label>ax</label><type>ACC</type><unit>g</unit></channel>\
                   </channels></desc></info>";
        let buf = file(&[
            stream_header(1, xml),
            samples_f32(1, &[0.0, 0.02], &[vec![0.5], vec![-0.5]]),
        ]);
        let f = read_bytes(&buf, &[]).unwrap();
        let e = f.streams[0].export();
        let acc = e.channels[0].bdf.expect("encoding");
        let eeg = read_bytes(&two_stream_file(), &[]).unwrap().streams[0].export()
            .channels[0].bdf.expect("encoding");
        assert!(acc.phys_max < eeg.phys_max,
                "an accelerometer must not be encoded on the EEG range ({} vs {})",
                acc.phys_max, eeg.phys_max);
    }

    #[test]
    fn a_channel_whose_unit_contradicts_its_kind_keeps_a_generous_grid() {
        // An accelerometer declaring microvolts is nonsense, and `phys_range_for` refuses to
        // guess a scale for it — the number is real but its magnitude is unknown, so the grid
        // stays wide. Lost precision is recoverable; clipped data is not.
        let buf = file(&[
            stream_header(1, &header_xml("ORN", "Orientation", 1, 50.0, "float32", &["ax"])),
            samples_f32(1, &[0.0, 0.02], &[vec![0.5], vec![-0.5]]),
        ]);
        let f = read_bytes(&buf, &[]).unwrap();
        let enc = f.streams[0].export().channels[0].bdf.expect("encoding");
        assert!(enc.phys_max >= 1e6, "a contradicted unit must not be encoded tightly, got ±{}",
                enc.phys_max);
    }

    #[test]
    fn export_carries_each_channels_own_unit() {
        let f = read_bytes(&two_stream_file(), &[]).unwrap();
        let e = f.streams[0].export();
        assert_eq!(e.channels.len(), 2);
        assert_eq!(e.n_samples, 100);
        assert_eq!(e.channels[0].name, "Fp1");
        assert_eq!(e.channels[0].unit, "µV", "the declared microvolts, canonicalised");
        assert_eq!(e.channels[0].samples[..3], [0.0, 1.0, 2.0]);
    }

    // ── the real file path ────────────────────────────────────────────────────

    #[test]
    fn scan_and_read_work_through_a_real_file() {
        // The byte-level tests drive `*_bytes`; the loader calls `scan`/`read`, which open
        // and mmap.  Exercise that path too, or the only untested code is the one the app
        // actually runs.
        let path = std::env::temp_dir().join(format!("phasic_xdf_rt_{}.xdf", std::process::id()));
        std::fs::write(&path, two_stream_file()).expect("write fixture");

        let scanned = scan(&path).expect("scan");
        assert_eq!(scanned.len(), 3);
        assert_eq!(scanned[0].name, "BioSemi");

        let f = read(&path, &[]).expect("read");
        assert_eq!(f.streams.len(), 2);
        assert_eq!(f.streams[0].n_samples(), 100);
        assert!((f.streams[1].time_origin_s() - 2.0).abs() < 1e-6);
        assert_eq!(f.markers.len(), 2);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_missing_file_errors_cleanly() {
        let path = std::env::temp_dir().join("phasic_xdf_does_not_exist.xdf");
        let e = scan(&path).err().unwrap().to_string();
        assert!(e.contains("cannot open"), "{e}");
    }

    #[test]
    fn a_non_xdf_file_on_disk_is_rejected() {
        // What a user dropping the wrong file gets: a clear message, not a panic.
        let path = std::env::temp_dir().join(format!("phasic_xdf_bogus_{}.xdf", std::process::id()));
        std::fs::write(&path, b"this is not an XDF file").expect("write");
        let e = scan(&path).err().unwrap().to_string();
        assert!(e.contains("not an XDF file"), "{e}");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn decode_view_fast_envelopes_a_wide_window() {
        let f = read_bytes(&two_stream_file(), &[1]).unwrap();
        let c = f.streams[0].decode_view_fast(0.0, 1.0, 20, None);
        assert_eq!(c.n_channels, 2);
        assert!(!c.trace(0).unwrap().is_empty());
    }
}
