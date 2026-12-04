use std::io::Read;
use anyhow::{bail, Context, Result};
use crate::data::PlotCache;

// ── native-only: opening a path, and mapping it ──────────────────────────────────────
#[cfg(not(target_arch = "wasm32"))]
use std::{path::Path, io::BufReader, fs::File};
#[cfg(not(target_arch = "wasm32"))]
use memmap2::Mmap;

// `std::time::Instant::now()` **panics** on `wasm32-unknown-unknown` — there is no clock.  It
// compiles fine, so nothing warns; it dies at run time, and it sits in the decode hot path.
// A zero-duration stand-in keeps the timing lines compiling without a clock, and the decode
// log they feed is a native dev aid anyway.
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;
#[cfg(target_arch = "wasm32")]
struct Instant;
#[cfg(target_arch = "wasm32")]
impl Instant {
    fn now() -> Self { Instant }
    fn elapsed(&self) -> std::time::Duration { std::time::Duration::ZERO }
}

pub(crate) fn read_i24_le(b: &[u8]) -> i32 {
    let v = (b[0] as u32) | ((b[1] as u32) << 8) | ((b[2] as u32) << 16);
    if v & 0x80_0000 != 0 { (v | 0xFF00_0000) as i32 } else { v as i32 }
}

/// Signed 16-bit little-endian sample — the EDF analogue of `read_i24_le`.
#[inline(always)]
pub(crate) fn read_i16_le(b: &[u8]) -> i32 {
    i16::from_le_bytes([b[0], b[1]]) as i32
}

/// Read one signed sample of the given byte width (3 = BDF i24, 2 = EDF i16).
/// `bps` is constant for the whole decode, so the branch is perfectly predicted
/// and both arms inline — no measurable cost over the specialised readers.
#[inline(always)]
pub(crate) fn read_sample(b: &[u8], bps: usize) -> i32 {
    if bps == 3 { read_i24_le(b) } else { read_i16_le(b) }
}

/// One raw digital sample for a channel at *master-grid* index `j`, upsampling a
/// lower-rate channel to the master grid by linear interpolation.
///
/// A channel already at the master rate (`nsr == n_master`) reads sample `j`
/// verbatim (the common case — no interpolation). A lower-rate channel maps `j`
/// to the fractional native position `j·nsr/n_master` and interpolates between the
/// two bracketing native samples *within this record* — only ever upsampling, so
/// no aliasing is introduced. `base` is the channel's sample offset within the
/// record; the returned value is still in raw digital units (apply gain/offset
/// after). The trailing master samples clamp to the record's last native sample
/// rather than reading across the record boundary.
#[inline]
fn interp_raw(rec: &[u8], base: usize, nsr: usize, n_master: usize, bps: usize, j: usize) -> f64 {
    if nsr == n_master {
        let b = (base + j) * bps;
        return read_sample(&rec[b..b + bps], bps) as f64;
    }
    let p    = j as f64 * nsr as f64 / n_master as f64;
    let p0   = p.floor() as usize;
    let p1   = (p0 + 1).min(nsr - 1);
    let frac = p - p0 as f64;
    let b0 = (base + p0) * bps;
    let b1 = (base + p1) * bps;
    let a = read_sample(&rec[b0..b0 + bps], bps) as f64;
    let z = read_sample(&rec[b1..b1 + bps], bps) as f64;
    a + (z - a) * frac
}

/// Convert a bin's raw integer min/max to µV and push them in ascending order
/// (gain may be negative, which swaps which raw extreme is the larger µV value).
#[inline]
/// Push one envelope bin's two extremes, converted to µV, **in the order they occurred**
/// (`hi_first` = the raw max came before the raw min) — see `data::in_time_order` for why.
/// Time order also covers a negative gain, where the raw max is the µV minimum.
fn push_minmax(out: &mut Vec<f64>, raw_lo: i32, raw_hi: i32, hi_first: bool, gs: f64, os: f64) {
    let a = raw_lo as f64 * gs + os;
    let z = raw_hi as f64 * gs + os;
    if hi_first { out.push(z); out.push(a); } else { out.push(a); out.push(z); }
}

fn ascii_str(bytes: &[u8]) -> &str {
    std::str::from_utf8(bytes).unwrap_or("").trim()
}

/// Dev-log tag for the detected format (3 bytes/sample = BDF, else EDF).
fn fmt_tag(bps: usize) -> &'static str { if bps == 2 { "EDF" } else { "BDF" } }

fn parse_f64(bytes: &[u8])   -> f64   { ascii_str(bytes).parse().unwrap_or(0.0) }
fn parse_usize(bytes: &[u8]) -> usize { ascii_str(bytes).parse().unwrap_or(0) }

// BDF+/EDF+ annotation (TAL) control bytes.
const TAL_END:   u8 = 0x00; // ends one time-stamped annotation list
const TAL_FIELD: u8 = 0x14; // separates onset/duration from texts, and texts
const TAL_DUR:   u8 = 0x15; // separates onset from duration

fn parse_ascii_num(b: &[u8]) -> Option<f64> {
    std::str::from_utf8(b).ok()?.trim().parse().ok()
}

/// Parse the TALs in one record's annotation byte slice, appending any
/// non-empty annotations.  Each TAL is `onset[\x15 duration]\x14 text\x14…\x00`;
/// the per-record timekeeping TAL has empty text and is naturally skipped.
fn parse_tals(block: &[u8], out: &mut Vec<crate::io::Annotation>) {
    for tal in block.split(|&b| b == TAL_END) {
        if tal.is_empty() { continue; }
        let mut fields = tal.split(|&b| b == TAL_FIELD);
        let Some(head) = fields.next() else { continue };

        let mut head_parts = head.split(|&b| b == TAL_DUR);
        let Some(onset) = head_parts.next().and_then(parse_ascii_num) else { continue };
        let duration = head_parts.next().and_then(parse_ascii_num).unwrap_or(0.0);

        for text in fields {
            if let Ok(s) = std::str::from_utf8(text) {
                let s = s.trim();
                if !s.is_empty() {
                    out.push(crate::io::Annotation {
                        onset_s:    onset,
                        duration_s: duration,
                        text:       s.to_string(),
                    });
                }
            }
        }
    }
}


pub(crate) struct BdfMeta {
    pub(crate) channel_names: Vec<String>,
    pub(crate) keep:          Vec<usize>,
    pub(crate) gains:         Vec<f64>,
    pub(crate) phys_offsets:  Vec<f64>,
    pub(crate) scales:        Vec<f64>,
    pub(crate) sample_starts: Vec<usize>,
    pub(crate) n_ch:          usize,
    /// Master-grid samples/record — the highest native rate among kept channels.
    /// Every kept channel is presented on this uniform grid, so the single-rate
    /// `SignalSource`/`PlotCache` contract holds even for heterogeneous PSG files.
    pub(crate) n_per:         usize,
    /// Native samples/record for each *kept* channel (in `keep` order). Equals
    /// `n_per` for a uniform file; lower for a channel upsampled to the master grid.
    pub(crate) src_nsr:       Vec<usize>,
    /// True when every kept channel is already at the master rate — lets the hot
    /// decode paths skip the interpolating branch entirely (the common EEG case).
    pub(crate) uniform_rate:  bool,
    pub(crate) rec_bytes:     usize,
    /// Bytes per sample: 3 for BDF (i24), 2 for EDF (i16).  The two formats share
    /// this reader — the header layout is identical ASCII; only the sample width
    /// and the 8-byte version field differ.
    pub(crate) bps:           usize,
    pub(crate) sfreq:         f32,
    pub(crate) header_bytes:  usize,
    pub(crate) start:         Option<String>,
    /// Byte range (start, len) of the annotation channel within each record,
    /// if the file has one (BDF+).
    /// Non-fatal things the header forced on the reader — see [`crate::io::SignalSource::warnings`].
    pub(crate) warnings:      Vec<String>,
    /// Byte slice (start, length) within each record for **every** annotation channel.
    ///
    /// EDF+ permits more than one, and real files use the extra channels when a record's TALs
    /// do not fit in one. Reading only the first silently dropped everything in the others —
    /// they are excluded from the signal set, so their contents were never seen at all.
    pub(crate) annos:         Vec<(usize, usize)>,
    // ── Original header fields (per signal, indexed 0..ns), kept for export ───
    pub(crate) dims:          Vec<String>,
    pub(crate) phys_min:      Vec<f64>,
    pub(crate) phys_max:      Vec<f64>,
    pub(crate) dig_min:       Vec<f64>,
    pub(crate) dig_max:       Vec<f64>,
    pub(crate) rec_dur:       f64,
}

/// Build a readable start timestamp from the BDF main-header `startdate`
/// ("dd.mm.yy") and `starttime` ("hh.mm.ss") fields.  Returns None when the
/// fields are blank or non-numeric.
fn parse_start(date: &str, time: &str) -> Option<String> {
    let d: Vec<&str> = date.trim().split('.').collect();
    let t: Vec<&str> = time.trim().split('.').collect();
    if d.len() != 3 || t.len() != 3 { return None; }
    let dd: u32 = d[0].trim().parse().ok()?;
    let mm: u32 = d[1].trim().parse().ok()?;
    let yy: u32 = d[2].trim().parse().ok()?;
    let hh: u32 = t[0].trim().parse().ok()?;
    let mi: u32 = t[1].trim().parse().ok()?;
    let ss: u32 = t[2].trim().parse().ok()?;
    if dd == 0 || mm == 0 { return None; }
    // EDF/BDF two-digit-year clipping convention.
    let year = if yy >= 85 { 1900 + yy } else { 2000 + yy };
    Some(format!("{year:04}-{mm:02}-{dd:02} {hh:02}:{mi:02}:{ss:02}"))
}

fn parse_header(file: &mut impl Read) -> Result<BdfMeta> {
    let mut main = [0u8; 256];
    file.read_exact(&mut main).context("reading BDF main header")?;

    // BDF's version field starts with the 0xFF byte then "BIOSEMI"; EDF's is the
    // ASCII digit '0' padded with spaces.  This is the sole byte-level difference
    // that decides the sample width (i24 vs i16).
    let bps = if main[0] == 0xFF { 3 } else { 2 };

    let ns      = parse_usize(&main[252..256]);
    let rec_dur = parse_f64(&main[244..252]);
    let start   = parse_start(ascii_str(&main[168..176]), ascii_str(&main[176..184]));

    if ns == 0 { bail!("BDF header reports 0 signals"); }

    // The EDF+/BDF+ reserved field declares whether the records are contiguous
    // ("EDF+C") or discontinuous ("EDF+D").  Everything below — and every consumer of
    // `n_records` — assumes record `i` starts at `i * rec_dur`, which is simply untrue
    // for a `+D` file: its records carry their own start times in the annotation
    // channel and may sit anywhere on the timeline.  Decoding one as if it were
    // contiguous does not fail, it produces a plausible-looking timeline that is
    // silently wrong wherever a gap falls, and every downstream analysis inherits the
    // error.  Refuse it rather than quietly misplace the data.
    let reserved = ascii_str(&main[192..236]);
    if reserved.starts_with("EDF+D") || reserved.starts_with("BDF+D") {
        bail!("discontinuous recordings ({reserved}) are not supported: their data records \
               carry individual start times, and reading one as contiguous would place \
               samples at the wrong times.  Convert it to a continuous file first.");
    }

    let mut shdr = vec![0u8; 256 * ns];
    file.read_exact(&mut shdr).context("reading BDF signal headers")?;

    let off_label = 0;
    let off_dim   = off_label + 96 * ns;
    let off_pmin  = off_dim   +  8 * ns;
    let off_pmax  = off_pmin  +  8 * ns;
    let off_dmin  = off_pmax  +  8 * ns;
    let off_dmax  = off_dmin  +  8 * ns;
    let off_nsr   = off_dmax  + 88 * ns;

    let mut labels = Vec::with_capacity(ns);
    let mut dims   = Vec::with_capacity(ns);
    let mut pmin   = Vec::with_capacity(ns);
    let mut pmax   = Vec::with_capacity(ns);
    let mut dmin   = Vec::with_capacity(ns);
    let mut dmax   = Vec::with_capacity(ns);
    let mut nsr    = Vec::with_capacity(ns);

    for i in 0..ns {
        labels.push(ascii_str(&shdr[off_label+16*i .. off_label+16*(i+1)]).to_string());
        dims  .push(ascii_str(&shdr[off_dim  + 8*i .. off_dim  + 8*(i+1)]).to_string());
        pmin  .push(parse_f64(&shdr[off_pmin + 8*i .. off_pmin + 8*(i+1)]));
        pmax  .push(parse_f64(&shdr[off_pmax + 8*i .. off_pmax + 8*(i+1)]));
        dmin  .push(parse_f64(&shdr[off_dmin + 8*i .. off_dmin + 8*(i+1)]));
        dmax  .push(parse_f64(&shdr[off_dmax + 8*i .. off_dmax + 8*(i+1)]));
        nsr   .push(parse_usize(&shdr[off_nsr+ 8*i .. off_nsr + 8*(i+1)]));
    }

    let keep: Vec<usize> = (0..ns)
        .filter(|&i| !labels[i].contains("Annotations") && labels[i] != "TimeStamp")
        .collect();

    // A recording is first-class regardless of modality (it need not be EEG): reject
    // only when there is no *signal* channel at all — i.e. the file is nothing but
    // annotation / timestamp channels.
    if keep.is_empty() { bail!("no signal channels found in BDF/EDF (only annotation/timestamp channels present)"); }

    // Heterogeneous per-signal rates are legal EDF (real PSG files mix them: EEG
    // 256 Hz, respiration ~32, SpO2 1). Rather than reject them, present a uniform
    // MASTER grid = the highest kept rate; lower-rate channels are upsampled on
    // decode (interpolation only — no downsampling, so no aliasing). Native rates
    // are retained per kept channel (`src_nsr`) for display / round-trip.
    let n_per = keep.iter().map(|&i| nsr[i]).max().unwrap(); // keep non-empty (checked)
    let src_nsr: Vec<usize> = keep.iter().map(|&i| nsr[i]).collect();
    let uniform_rate = src_nsr.iter().all(|&n| n == n_per);

    let rec_samples: usize = nsr.iter().sum();
    let rec_bytes = rec_samples * bps;

    // A degenerate digital span (dmax == dmin, a malformed header) would otherwise
    // yield a ~1e30 gain and decode to ±inf; treat such a channel as flat (gain 0).
    //
    // The threshold is a whole unit rather than exact equality, because a span of, say, 0..0.5
    // is just as unusable and just as clearly malformed — but that also means a channel can be
    // neutralised without its header looking obviously broken. Flat is the right *value*; the
    // problem is that it is indistinguishable from a channel that genuinely recorded nothing,
    // so which channels this happened to is reported (`BdfMeta::warnings`).
    let mut degenerate: Vec<usize> = Vec::new();
    let gains: Vec<f64> = (0..ns)
        .map(|i| {
            let dspan = dmax[i] - dmin[i];
            if dspan.abs() < 1.0 {
                if keep.contains(&i) { degenerate.push(i); }
                0.0
            } else {
                (pmax[i] - pmin[i]) / dspan
            }
        })
        .collect();

    let warnings: Vec<String> = if degenerate.is_empty() {
        Vec::new()
    } else {
        let names: Vec<&str> = degenerate.iter()
            .map(|&i| if labels[i].is_empty() { "(unnamed)" } else { labels[i].as_str() })
            .collect();
        vec![format!(
            "{} channel{} declare a degenerate digital range in the header and decode flat: {}",
            names.len(), if names.len() == 1 { "" } else { "s" }, names.join(", "),
        )]
    };
    let phys_offsets: Vec<f64> = (0..ns)
        .map(|i| pmin[i] - dmin[i] * gains[i])
        .collect();
    // Physical → display-space factor per signal: voltages unify to µV, other modalities
    // (a.u. / % / °C / g …) keep their own units.  See `signal::uv_factor`.
    let scales: Vec<f64> = (0..ns).map(|i| crate::signal::uv_factor(&dims[i])).collect();

    let mut sample_starts = vec![0usize; ns];
    for i in 1..ns { sample_starts[i] = sample_starts[i-1] + nsr[i-1]; }

    let sfreq = if rec_dur > 0.0 { (n_per as f64 / rec_dur) as f32 } else { 0.0 };
    // A non-positive/non-finite rate would make `1/sfreq` (sample times, duration)
    // infinite and silently poison every downstream decode — reject the file loudly.
    if !(sfreq.is_finite() && sfreq > 0.0) {
        bail!("BDF/EDF header yields no positive sample rate (record duration {rec_dur} s, {n_per} samples/record)");
    }
    let channel_names: Vec<String> = keep.iter().map(|&i| labels[i].clone()).collect();
    let n_ch = keep.len();
    let header_bytes = 256 * (1 + ns);

    // BDF+ annotation channels (label contains "Annotations") — their byte slices within each
    // record hold the TALs. All of them: see `BdfMeta::annos`.
    let annos: Vec<(usize, usize)> = (0..ns)
        .filter(|&i| labels[i].contains("Annotations"))
        .map(|i| (sample_starts[i] * bps, nsr[i] * bps))
        .collect();

    Ok(BdfMeta { channel_names, keep, gains, phys_offsets, scales,
                 sample_starts, n_ch, n_per, src_nsr, uniform_rate, rec_bytes, bps, sfreq,
                 header_bytes, start, annos, warnings,
                 dims, phys_min: pmin, phys_max: pmax, dig_min: dmin, dig_max: dmax, rec_dur })
}

/// The reader's byte backing, erased over *how* the bytes were obtained.
///
/// A file on disk is mapped, as before.  An owned buffer covers the cases mmap cannot: a
/// disk-free test, and — once this file moves to `phasic-core` (web-plan Phase 2) — a buffer
/// handed in from the browser, where mmap does not exist at all.
///
/// Every existing `self.mmap[a..b]` slice keeps working through `Deref`, and the match costs
/// nothing in the decode loops: each takes a single `&self.mmap[..]` binding up front rather
/// than indexing per sample.
pub enum Bytes {
    #[cfg(not(target_arch = "wasm32"))]
    Mapped(Mmap),
    Owned(Vec<u8>),
}

impl std::ops::Deref for Bytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            Bytes::Mapped(m) => m,
            Bytes::Owned(v)  => v,
        }
    }
}

/// A BDF *or EDF* recording that decodes data on demand for a given time window.  The two
/// formats share this reader: their headers are byte-identical ASCII and differ only in
/// sample width (i24 vs i16, `meta.bps`) and the version field.  `Bytes` is Send + Sync
/// either way; BdfMeta fields are all Send — so BdfReader is Send.
pub struct BdfReader {
    pub(crate) mmap: Bytes,
    pub(crate) meta: BdfMeta,
    /// Per-kept-channel semantics inferred from the channel name + declared unit, so a
    /// PSG file's SpO2 / airflow / ECG channels are typed correctly instead of every
    /// channel defaulting to EEG.  Serves `SignalSource::channel_meta`.
    pub(crate) ch_meta: Vec<crate::signal::ChannelMeta>,
    pub n_records: usize,
    pub duration_s: f64,
    pub file_size: u64,
}

impl BdfReader {
    /// Open a file by path.  Native only — a browser has no filesystem to walk and no mmap;
    /// the web path is [`from_bytes`](Self::from_bytes), which every other constructor and the
    /// whole decode path already go through.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).context("opening BDF file")?;
        Self::from_file(file)
    }

    /// Open an already-open file, mapping it exactly as [`open`](Self::open) does.  For hosts
    /// that hand over a file rather than a path — Android's document picker gives a descriptor
    /// whose path, where there is one, the app is not permitted to reopen.  Reads from the
    /// start of the file whatever the descriptor's current offset.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_file(mut file: File) -> Result<Self> {
        use std::io::Seek;
        let t0 = Instant::now();

        file.rewind().context("seeking to the start of the BDF file")?;
        let file_bytes = file.metadata().map(|m| m.len()).unwrap_or(0);

        let mut reader = BufReader::with_capacity(1 << 20, file);
        let meta = parse_header(&mut reader)?;
        let file = reader.into_inner();

        let mmap = unsafe { Mmap::map(&file).context("mmapping BDF file")? };
        // The overview reads the whole file front-to-back; hint the kernel to
        // read ahead aggressively.  Best-effort — ignore if unsupported.
        // (Measured: on a cold large file the initial detail decode is bound by
        // first-touch page-fault latency, not readahead — a 190 KB read alone
        // took ~3 s while a 1 GB sequential scan took ~0.7 s — so this hint does
        // not affect first-paint time either way.)
        #[cfg(unix)]
        let _ = mmap.advise(memmap2::Advice::Sequential);

        let out = Self::finish(Bytes::Mapped(mmap), meta, file_bytes)?;

        eprintln!("[{}] opened {:.1}s ({} ch × {} records) in {:.0} ms",
            fmt_tag(out.meta.bps), out.duration_s, out.meta.n_ch, out.n_records,
            t0.elapsed().as_secs_f64() * 1000.0);

        Ok(out)
    }

    /// Open from an owned buffer, with no filesystem involved.  The header parses from a
    /// `Cursor` exactly as it does from a `BufReader<File>` — `parse_header` is generic over
    /// `Read` — so the two constructors share everything after it.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        let file_bytes = bytes.len() as u64;
        let meta = parse_header(&mut std::io::Cursor::new(&bytes[..]))?;
        Self::finish(Bytes::Owned(bytes), meta, file_bytes)
    }

    /// The shared tail of both constructors: derive record count, duration and per-channel
    /// semantics from an already-parsed header.
    fn finish(mmap: Bytes, meta: BdfMeta, file_bytes: u64) -> Result<Self> {
        let data_bytes = file_bytes.saturating_sub(meta.header_bytes as u64) as usize;
        let n_records  = data_bytes / meta.rec_bytes;
        if n_records == 0 { bail!("no data records found in BDF"); }

        // Compute file duration from number of records and samples-per-record.
        let duration_s = n_records as f64 * meta.n_per as f64 / meta.sfreq as f64;

        // Infer each kept channel's kind/unit from its name + declared dimension.
        // `channel_names` is keep-filtered (`ch`-indexed); `dims` is source-indexed.
        let ch_meta: Vec<crate::signal::ChannelMeta> = meta.channel_names.iter().enumerate()
            .map(|(ch, name)| crate::signal::ChannelMeta::resolve_file(name, &meta.dims[meta.keep[ch]]))
            .collect();

        Ok(Self { mmap, meta, ch_meta, n_records, duration_s, file_size: file_bytes })
    }

    /// Estimated number of data bytes the records overlapping [t_start, t_end]
    /// occupy — used by the caller to decide sync vs async decode.
    pub fn window_bytes(&self, t_start: f64, t_end: f64) -> usize {
        let (rec_start, rec_end) = self.record_range(t_start, t_end);
        (rec_end - rec_start) * self.meta.rec_bytes
    }

    /// Records overlapping [t_start, t_end], clamped to the valid range.
    fn record_range(&self, t_start: f64, t_end: f64) -> (usize, usize) {
        let m = &self.meta;
        let rec_start = ((t_start * m.sfreq as f64 / m.n_per as f64).floor() as usize)
            .min(self.n_records);
        let rec_end = (((t_end * m.sfreq as f64 / m.n_per as f64).ceil() as usize) + 1)
            .min(self.n_records)
            .max(rec_start);
        (rec_start, rec_end)
    }

    /// Untouched fast path (no montage / no filter): decode the records
    /// overlapping [t_start, t_end] into render-ready traces, downsampled to
    /// ~`target_points` per channel.
    ///
    /// When the window holds more raw samples than `target_points`, each output
    /// bin keeps BOTH the min and the max sample (a min/max envelope) so the
    /// trace preserves its true vertical extent instead of thinning out.  When
    /// it holds fewer, every raw sample is kept (true detail).  The min/max is
    /// tracked in raw integer space (no per-sample float) — this fused decode is
    /// why BDF keeps its own fast path rather than routing through `read_raw`.
    ///
    /// Reads only the window's bytes from the mmap and decodes channels in
    /// parallel.  `fixed_row_height` reuses the overview's vertical scale so the
    /// baseline spacing stays constant across pans/zooms; pass `None` (overview
    /// build) to derive it from the data.
    fn decode_view_fast(
        &self,
        t_start: f64,
        t_end: f64,
        target_points: usize,
        fixed_row_height: Option<f64>,
    ) -> PlotCache {
        use rayon::prelude::*;
        let t0   = Instant::now();
        let meta = &self.meta;

        let (rec_start, rec_end) = self.record_range(t_start, t_end);
        let n_recs = rec_end - rec_start;
        let n_raw  = n_recs * meta.n_per;

        if n_raw == 0 {
            let rh = fixed_row_height.unwrap_or(100.0);
            return crate::data::empty_cache(&meta.channel_names, meta.sfreq, self.duration_s, rh);
        }

        let bins        = (target_points / 2).max(1);
        let raw_per_bin = (n_raw + bins - 1) / bins; // ≥ 1
        let envelope    = raw_per_bin >= 2;

        let data_start = meta.header_bytes + rec_start * meta.rec_bytes;
        let data_end   = meta.header_bytes + rec_end   * meta.rec_bytes;
        let data       = &self.mmap[data_start..data_end];

        let t_base = rec_start as f64 * meta.n_per as f64 / meta.sfreq as f64;
        let inv_sf = 1.0 / meta.sfreq as f64;
        let n_ch   = meta.n_ch;
        let bps    = meta.bps;

        // Per-channel physical-unit scale/offset (µV).
        let gs: Vec<f64> = meta.keep.iter().map(|&si| meta.gains[si] * meta.scales[si]).collect();
        let os: Vec<f64> = meta.keep.iter().map(|&si| meta.phys_offsets[si] * meta.scales[si]).collect();

        let traces_uv: Vec<Vec<f64>> = if !meta.uniform_rate {
            // ── Heterogeneous rates: upsample low-rate channels to the master ──
            //
            // The interleaved i32 fast path assumes every channel has `n_per`
            // samples per record; here they differ, so decode channel-parallel via
            // `interp_raw` (exact — no interpolation — for channels already at the
            // master rate). Isolated to this rare PSG case so the common EEG path
            // above stays untouched. Min/max is tracked in µV space (values already
            // carry gain/offset, so lo ≤ hi holds even for a negative gain).
            let n_per_m = meta.n_per;
            meta.keep.par_iter().enumerate().map(|(ch, &si)| {
                let base   = meta.sample_starts[si];
                let nsr    = meta.src_nsr[ch];
                let (g, o) = (gs[ch], os[ch]);
                let rec_at = |r: usize| &data[r * meta.rec_bytes .. (r + 1) * meta.rec_bytes];
                if envelope {
                    let mut out = Vec::with_capacity((n_raw / raw_per_bin + 1) * 2);
                    let (mut lo, mut hi, mut cnt) = (f64::INFINITY, f64::NEG_INFINITY, 0usize);
                    let (mut lo_at, mut hi_at) = (0usize, 0usize);
                    for gj in 0..n_raw {
                        let v = interp_raw(rec_at(gj / n_per_m), base, nsr, n_per_m, bps, gj % n_per_m) * g + o;
                        if v < lo { lo = v; lo_at = cnt; }
                        if v > hi { hi = v; hi_at = cnt; }
                        cnt += 1;
                        if cnt == raw_per_bin {
                            let (a, b) = crate::data::in_time_order(lo, lo_at, hi, hi_at);
                            out.push(a); out.push(b);
                            lo = f64::INFINITY; hi = f64::NEG_INFINITY; cnt = 0;
                        }
                    }
                    if cnt > 0 {
                        let (a, b) = crate::data::in_time_order(lo, lo_at, hi, hi_at);
                        out.push(a); out.push(b);
                    }
                    out
                } else {
                    (0..n_raw)
                        .map(|gj| interp_raw(rec_at(gj / n_per_m), base, nsr, n_per_m, bps, gj % n_per_m) * g + o)
                        .collect()
                }
            }).collect()
        } else if envelope {
            // ── Envelope decode, parallel across CONTIGUOUS record ranges ─────
            //
            // Each thread owns a whole number of output bins (so no bin straddles
            // a thread boundary) which maps to a contiguous record range it reads
            // strictly front-to-back — maximising kernel readahead and cache
            // locality.  Min/max is tracked in raw integer space and converted to
            // µV only at the ~2 surviving samples per bin (no per-sample float).
            let bins_total = (n_raw + raw_per_bin - 1) / raw_per_bin;
            let n_threads  = rayon::current_num_threads().max(1);
            let bins_per   = (bins_total + n_threads - 1) / n_threads;

            let parts: Vec<Vec<Vec<f64>>> = (0..n_threads).into_par_iter().map(|t| {
                let b0 = t * bins_per;
                let b1 = ((t + 1) * bins_per).min(bins_total);
                if b0 >= b1 {
                    return (0..n_ch).map(|_| Vec::new()).collect();
                }
                let s0   = b0 * raw_per_bin;             // first sample (window-relative)
                let s1   = (b1 * raw_per_bin).min(n_raw); // exclusive
                let rec0 = s0 / meta.n_per;
                let rec1 = (s1 + meta.n_per - 1) / meta.n_per;
                let nb   = b1 - b0;

                let mut out: Vec<Vec<f64>> = (0..n_ch).map(|_| Vec::with_capacity(nb * 2)).collect();
                let mut lo  = vec![i32::MAX; n_ch];
                let mut hi  = vec![i32::MIN; n_ch];
                let mut cnt = vec![0usize;  n_ch];
                // Position (within the current bin) of the running min / max, for time order.
                let mut lo_at = vec![0usize; n_ch];
                let mut hi_at = vec![0usize; n_ch];

                for r in rec0..rec1 {
                    let rec     = &data[r * meta.rec_bytes .. (r + 1) * meta.rec_bytes];
                    let j_start = if r == rec0     { s0 - rec0 * meta.n_per } else { 0 };
                    let j_end   = if r == rec1 - 1 { s1 - r * meta.n_per }    else { meta.n_per };
                    for (ch, &si) in meta.keep.iter().enumerate() {
                        let base = meta.sample_starts[si];
                        let (mut clo, mut chi, mut ccnt) = (lo[ch], hi[ch], cnt[ch]);
                        let (mut clo_at, mut chi_at) = (lo_at[ch], hi_at[ch]);
                        for j in j_start..j_end {
                            let b   = (base + j) * bps;
                            let raw = read_sample(&rec[b..b + bps], bps);
                            if raw < clo { clo = raw; clo_at = ccnt; }
                            if raw > chi { chi = raw; chi_at = ccnt; }
                            ccnt += 1;
                            if ccnt == raw_per_bin {
                                push_minmax(&mut out[ch], clo, chi, chi_at < clo_at, gs[ch], os[ch]);
                                clo = i32::MAX; chi = i32::MIN; ccnt = 0;
                            }
                        }
                        lo[ch] = clo; hi[ch] = chi; cnt[ch] = ccnt;
                        lo_at[ch] = clo_at; hi_at[ch] = chi_at;
                    }
                }
                // Trailing partial bin (only ever the final thread's final bin).
                for ch in 0..n_ch {
                    if cnt[ch] > 0 {
                        push_minmax(&mut out[ch], lo[ch], hi[ch], hi_at[ch] < lo_at[ch], gs[ch], os[ch]);
                    }
                }
                out
            }).collect();

            // Concatenate per-thread partials in bin order.
            let mut traces: Vec<Vec<f64>> = (0..n_ch)
                .map(|_| Vec::with_capacity(bins_total * 2))
                .collect();
            for part in parts {
                for (ch, p) in part.into_iter().enumerate() {
                    traces[ch].extend(p);
                }
            }
            traces
        } else {
            // ── Raw detail (small window) — channel-parallel ─────────────────
            meta.keep.par_iter().enumerate().map(|(ch, &si)| {
                let base = meta.sample_starts[si];
                let mut out = Vec::with_capacity(n_raw);
                for rec_i in 0..n_recs {
                    let rec = &data[rec_i * meta.rec_bytes .. (rec_i + 1) * meta.rec_bytes];
                    for j in 0..meta.n_per {
                        let b = (base + j) * bps;
                        out.push(read_sample(&rec[b..b + bps], bps) as f64 * gs[ch] + os[ch]);
                    }
                }
                out
            }).collect()
        };

        let timestamps = crate::io::view_timestamps(t_base, inv_sf, n_raw, raw_per_bin, envelope);

        eprintln!("[{}] view [{:.1}s, {:.1}s]: {} recs, {} pts/ch ({}) in {:.0}ms",
            fmt_tag(meta.bps), t_start, t_end, n_recs, timestamps.len(),
            if envelope { "envelope" } else { "raw" },
            t0.elapsed().as_secs_f64() * 1000.0);

        let n_points = crate::data::view_n_points(n_raw, raw_per_bin, envelope);
        let samples  = crate::data::flatten_traces_f32(&traces_uv, n_points);
        crate::data::assemble_cache(
            &meta.channel_names, timestamps, samples, n_points,
            meta.sfreq, self.duration_s, fixed_row_height,
        )
    }

}

impl BdfReader {
    /// Parse all annotations from the BDF+ annotation channel by scanning each
    /// record's annotation byte slice for TALs (time-stamped annotation lists).
    ///
    /// The annotation channel is interleaved per-record, so this strides the
    /// whole file — it's bandwidth-bound, so the scan is split across threads
    /// (each owns a contiguous record range), mirroring `decode_view`.
    fn parse_annotations(&self) -> Vec<crate::io::Annotation> {
        use rayon::prelude::*;
        if self.meta.annos.is_empty() { return Vec::new() }

        let hb   = self.meta.header_bytes;
        let rb   = self.meta.rec_bytes;
        let n    = self.n_records;
        let mmap: &[u8] = &self.mmap;

        let n_threads = rayon::current_num_threads().max(1);
        let per       = (n + n_threads - 1) / n_threads;

        // Per-thread contiguous record ranges; results stay in record (time)
        // order because `collect` preserves iteration order.
        let parts: Vec<Vec<crate::io::Annotation>> = (0..n_threads)
            .into_par_iter()
            .map(|t| {
                let r0 = t * per;
                let r1 = ((t + 1) * per).min(n);
                let mut out = Vec::new();
                for r in r0..r1 {
                    // A record's TALs may be spread over several annotation channels; each is a
                    // separate slice of the same record, so all of them are scanned before
                    // moving on. `all` is sorted by onset below, which is what puts them in
                    // order relative to each other.
                    for &(bstart, blen) in &self.meta.annos {
                        let base = hb + r * rb + bstart;
                        if base + blen > mmap.len() { break; }
                        parse_tals(&mmap[base..base + blen], &mut out);
                    }
                }
                out
            })
            .collect();

        let mut all: Vec<crate::io::Annotation> = parts.into_iter().flatten().collect();
        all.sort_by(|a, b| a.onset_s.partial_cmp(&b.onset_s).unwrap_or(std::cmp::Ordering::Equal));
        all
    }

    /// Read every kept channel at full resolution into physical units, with the
    /// original BDF digital encoding preserved so a re-encode round-trips
    /// faithfully.  Channels are decoded in parallel.
    fn export_data(&self) -> crate::io::ExportData {
        use rayon::prelude::*;
        let m = &self.meta;
        let n_samples = self.n_records * m.n_per;

        let bps = m.bps;
        let channels: Vec<crate::io::ExportChannel> = m.keep.par_iter().enumerate().map(|(ch, &si)| {
            let base   = m.sample_starts[si];
            let gain   = m.gains[si];
            let offset = m.phys_offsets[si];
            let nsr    = m.src_nsr[ch];
            // Upsampled channels export on the master grid (a valid uniform-rate EDF);
            // native-rate-preserving round-trip is a follow-up (see preprocessing-plan).
            let mut samples = Vec::with_capacity(n_samples);
            let bytes: &[u8] = &self.mmap;
            for r in 0..self.n_records {
                let rec = &bytes[m.header_bytes + r * m.rec_bytes ..];
                for j in 0..m.n_per {
                    let dig = interp_raw(rec, base, nsr, m.n_per, bps, j);
                    samples.push((dig * gain + offset) as f32);
                }
            }
            crate::io::ExportChannel {
                name: m.channel_names[ch].clone(),
                unit: m.dims[si].clone(),
                // BDF has no notion of a channel kind, so this is the best available answer:
                // what the name and the declared dimension imply (same rule as the loaded
                // document's `channel_meta`, so display and export agree).
                kind: self.ch_meta[ch].kind,
                samples,
                bdf: Some(crate::io::BdfEncoding {
                    phys_min: m.phys_min[si],
                    phys_max: m.phys_max[si],
                    dig_min:  m.dig_min[si] as i32,
                    dig_max:  m.dig_max[si] as i32,
                }),
            }
        }).collect();

        crate::io::ExportData {
            channels,
            sfreq: m.sfreq,
            samples_per_record: m.n_per,
            record_duration_s: m.rec_dur,
            start: m.start.clone(),
            n_samples,
        }
    }
}

impl crate::io::SignalSource for BdfReader {
    fn duration_s(&self) -> f64 { self.duration_s }
    fn sfreq(&self) -> f32 { self.meta.sfreq }
    fn channel_names(&self) -> &[String] { &self.meta.channel_names }
    fn channel_meta(&self) -> Option<&[crate::signal::ChannelMeta]> { Some(&self.ch_meta) }
    fn format(&self) -> &'static str { if self.meta.bps == 2 { "EDF" } else { "BDF" } }
    fn start_time(&self) -> Option<String> { self.meta.start.clone() }
    fn annotations(&self) -> Vec<crate::io::Annotation> { self.parse_annotations() }
    fn warnings(&self) -> &[String] { &self.meta.warnings }

    fn n_samples(&self) -> usize { self.n_records * self.meta.n_per }

    fn read_raw(&self, i0: usize, i1: usize) -> Vec<Vec<f32>> {
        use rayon::prelude::*;
        let m = &self.meta;
        let total = self.n_records * m.n_per;
        let i0 = i0.min(total);
        let i1 = i1.clamp(i0, total);
        if i1 == i0 { return m.keep.iter().map(|_| Vec::new()).collect(); }
        // Only the records spanning [i0, i1); slice to the exact range afterwards.
        let rec0 = i0 / m.n_per;
        let rec1 = i1.div_ceil(m.n_per).min(self.n_records);
        let bps = m.bps;
        m.keep.par_iter().enumerate().map(|(ch, &si)| {
            let base   = m.sample_starts[si];
            // Apply physical → display-space unit scale (mV → ×1000, V → ×1e6, non-voltage → ×1),
            // matching `decode_view_fast`, `BrainVision`, `XDF`, and `LSL`.
            let gain   = m.gains[si] * m.scales[si];
            let offset = m.phys_offsets[si] * m.scales[si];
            let nsr    = m.src_nsr[ch];
            let mut out = Vec::with_capacity((rec1 - rec0) * m.n_per);
            let bytes: &[u8] = &self.mmap;
            for r in rec0..rec1 {
                let rec = &bytes[m.header_bytes + r * m.rec_bytes ..];
                for j in 0..m.n_per {
                    let dig = interp_raw(rec, base, nsr, m.n_per, bps, j);
                    out.push((dig * gain + offset) as f32);
                }
            }
            out[(i0 - rec0 * m.n_per)..(i1 - rec0 * m.n_per)].to_vec()
        }).collect()
    }
    fn window_bytes(&self, t_start: f64, t_end: f64) -> usize {
        BdfReader::window_bytes(self, t_start, t_end)
    }
    fn decode_view_fast(&self, t_start: f64, t_end: f64, target_points: usize,
                        fixed_row_height: Option<f64>) -> PlotCache {
        BdfReader::decode_view_fast(self, t_start, t_end, target_points, fixed_row_height)
    }
}

impl crate::io::FiniteSource for BdfReader {
    fn file_size(&self) -> u64 { self.file_size }
    fn export(&self) -> crate::io::ExportData { self.export_data() }
}

#[cfg(test)]
mod edf_tests {
    use super::*;
    use std::io::Cursor;

    /// Append `s` as a fixed-`width` ASCII field, space-padded (EDF/BDF headers
    /// are left-justified, space-filled).
    fn field(buf: &mut Vec<u8>, s: &str, width: usize) {
        let b = s.as_bytes();
        let n = b.len().min(width);
        buf.extend_from_slice(&b[..n]);
        buf.extend(std::iter::repeat(b' ').take(width - n));
    }

    /// A minimal 2-channel, 1-record EDF (2 samples/record/channel).  Physical
    /// range ±1000 µV over the full i16 digital range, so digital 0 ≈ 0 µV,
    /// +32767 ≈ +1000 µV, −32768 ≈ −1000 µV.  ch0 "Fp1" = [0, 32767];
    /// ch1 "Fp2" = [−32768, 0].
    fn tiny_edf() -> Vec<u8> {
        let ns = 2usize;
        let mut buf = Vec::new();
        // ── main header (256 B) ──
        field(&mut buf, "0", 8);              // version — first byte '0' ⇒ EDF (i16)
        field(&mut buf, "patient", 80);
        field(&mut buf, "recording", 80);
        field(&mut buf, "01.01.20", 8);       // startdate dd.mm.yy
        field(&mut buf, "12.00.00", 8);       // starttime hh.mm.ss
        field(&mut buf, &format!("{}", 256 * (ns + 1)), 8);
        field(&mut buf, "EDF+C", 44);         // reserved
        field(&mut buf, "1", 8);              // number of data records
        field(&mut buf, "1", 8);              // record duration (s)
        field(&mut buf, &format!("{ns}"), 4); // number of signals
        assert_eq!(buf.len(), 256);
        // ── signal headers (256·ns), one block per field ──
        field(&mut buf, "Fp1", 16); field(&mut buf, "Fp2", 16);      // labels
        for _ in 0..ns { field(&mut buf, "", 80); }                  // transducer
        field(&mut buf, "uV", 8);   field(&mut buf, "uV", 8);        // physical dim
        field(&mut buf, "-1000", 8); field(&mut buf, "-1000", 8);    // physical min
        field(&mut buf, "1000", 8);  field(&mut buf, "1000", 8);     // physical max
        field(&mut buf, "-32768", 8); field(&mut buf, "-32768", 8);  // digital min
        field(&mut buf, "32767", 8);  field(&mut buf, "32767", 8);   // digital max
        for _ in 0..ns { field(&mut buf, "", 80); }                  // prefiltering
        field(&mut buf, "2", 8); field(&mut buf, "2", 8);            // samples/record
        for _ in 0..ns { field(&mut buf, "", 32); }                  // reserved
        assert_eq!(buf.len(), 256 * (ns + 1));
        // ── one data record: all of ch0's samples, then ch1's (i16 LE) ──
        for v in [0i16, 32767]  { buf.extend_from_slice(&v.to_le_bytes()); }
        for v in [-32768i16, 0] { buf.extend_from_slice(&v.to_le_bytes()); }
        buf
    }

    /// The version byte selects the i16 sample width and the ASCII header parses
    /// identically to BDF.
    #[test]
    fn edf_header_detects_i16_and_channels() {
        let bytes = tiny_edf();
        let meta = parse_header(&mut Cursor::new(&bytes)).expect("parse EDF header");
        assert_eq!(meta.bps, 2, "EDF is 16-bit");
        assert_eq!(meta.channel_names, vec!["Fp1".to_string(), "Fp2".to_string()]);
        assert_eq!(meta.n_ch, 2);
        assert_eq!(meta.sfreq, 2.0, "2 samples / 1 s record");
        assert!(meta.annos.is_empty(), "a plain EDF declares no annotation channel");
    }

    /// A minimal EDF+ file: one data channel "Fp1" (2 samples/record) plus an
    /// "EDF Annotations" channel (16 samples/record) carrying the timekeeping TAL
    /// and one event `+0.5\x15 0.2\x14 event`.  Proves the EDF+ annotation path.
    fn tiny_edf_plus() -> Vec<u8> {
        let ns = 2usize; // Fp1 + EDF Annotations
        let mut buf = Vec::new();
        // ── main header ──
        field(&mut buf, "0", 8);
        field(&mut buf, "patient", 80);
        field(&mut buf, "recording", 80);
        field(&mut buf, "01.01.20", 8);
        field(&mut buf, "12.00.00", 8);
        field(&mut buf, &format!("{}", 256 * (ns + 1)), 8);
        field(&mut buf, "EDF+C", 44);
        field(&mut buf, "1", 8);
        field(&mut buf, "1", 8);
        field(&mut buf, &format!("{ns}"), 4);
        // ── signal headers ──
        field(&mut buf, "Fp1", 16); field(&mut buf, "EDF Annotations", 16); // labels
        for _ in 0..ns { field(&mut buf, "", 80); }                          // transducer
        field(&mut buf, "uV", 8);   field(&mut buf, "", 8);                  // dim
        field(&mut buf, "-1000", 8); field(&mut buf, "-1", 8);              // pmin
        field(&mut buf, "1000", 8);  field(&mut buf, "1", 8);              // pmax
        field(&mut buf, "-32768", 8); field(&mut buf, "-32768", 8);        // dmin
        field(&mut buf, "32767", 8);  field(&mut buf, "32767", 8);         // dmax
        for _ in 0..ns { field(&mut buf, "", 80); }                        // prefilter
        field(&mut buf, "2", 8); field(&mut buf, "16", 8);                // samples/record
        for _ in 0..ns { field(&mut buf, "", 32); }                       // reserved
        // ── one data record: Fp1 (2×i16) then the annotation region (16×i16) ──
        for v in [0i16, 100] { buf.extend_from_slice(&v.to_le_bytes()); }
        let mut tal: Vec<u8> = Vec::new();
        tal.extend_from_slice(b"+0");   tal.push(0x14); tal.push(0x14); tal.push(0x00); // timekeeping
        tal.extend_from_slice(b"+0.5"); tal.push(0x15);
        tal.extend_from_slice(b"0.2");  tal.push(0x14);
        tal.extend_from_slice(b"event"); tal.push(0x14); tal.push(0x00);
        tal.resize(32, 0x00); // 16 samples × 2 bytes, zero-padded
        buf.extend_from_slice(&tal);
        buf
    }

    /// EDF+ annotations parse through the shared TAL scanner (the annotation
    /// channel is excluded from the signal set and its byte range honours i16
    /// sample width).
    #[test]
    fn edf_plus_reads_annotations() {
        use crate::io::SignalSource;
        let path = std::env::temp_dir().join(format!("phasic_edfplus_test_{}.edf", std::process::id()));
        std::fs::write(&path, tiny_edf_plus()).unwrap();
        let reader = BdfReader::open(&path).expect("open EDF+");
        let anns = SignalSource::annotations(&reader);
        let names = SignalSource::channel_names(&reader);
        let _ = std::fs::remove_file(&path);

        assert_eq!(names, &["Fp1".to_string()], "annotation channel excluded from signals");
        assert_eq!(anns.len(), 1, "one non-timekeeping annotation");
        assert!((anns[0].onset_s - 0.5).abs() < 1e-9, "onset = {}", anns[0].onset_s);
        assert!((anns[0].duration_s - 0.2).abs() < 1e-9, "duration = {}", anns[0].duration_s);
        assert_eq!(anns[0].text, "event");
    }

    /// A full open + decode reconstructs the physical µV values, and the source
    /// reports itself as EDF.
    #[test]
    fn edf_decode_round_trips_physical_uv() {
        use crate::io::SignalSource;
        let path = std::env::temp_dir().join(format!("phasic_edf_test_{}.edf", std::process::id()));
        std::fs::write(&path, tiny_edf()).unwrap();
        let reader = BdfReader::open(&path).expect("open EDF");
        assert_eq!(SignalSource::format(&reader), "EDF");

        let cache = reader.decode_view(0.0, 1.0, 10_000, None, None, None, None);
        let _ = std::fs::remove_file(&path);

        // `traces` are mean-subtracted (see cache.rs), so assert on the absolute
        // per-channel min/max µV the cache preserves.  ch0 spans 0…+1000,
        // ch1 spans −1000…0 (digital 0 maps to ~0 µV given the symmetric encoding).
        assert!((cache.data_min_uv[0] - 0.0).abs()    < 0.1, "ch0 min = {}", cache.data_min_uv[0]);
        assert!((cache.data_max_uv[0] - 1000.0).abs() < 0.1, "ch0 max = {}", cache.data_max_uv[0]);
        assert!((cache.data_min_uv[1] + 1000.0).abs() < 0.1, "ch1 min = {}", cache.data_min_uv[1]);
        assert!((cache.data_max_uv[1] - 0.0).abs()    < 0.1, "ch1 max = {}", cache.data_max_uv[1]);
    }

    /// The owned-buffer constructor is indistinguishable from the mmap one.  Both are built
    /// from the same bytes and must agree on header, geometry and decoded samples — that
    /// equivalence is the whole contract of the `Bytes` backing, and it is what lets this
    /// reader work in a browser (web-plan Phase 2), where mmap does not exist.
    #[test]
    fn from_bytes_matches_open_and_needs_no_disk() {
        use crate::io::SignalSource;
        let bytes = tiny_edf();

        let from_mem = BdfReader::from_bytes(bytes.clone()).expect("open EDF from memory");

        let path = std::env::temp_dir().join(format!("phasic_frombytes_test_{}.edf", std::process::id()));
        std::fs::write(&path, &bytes).unwrap();
        let from_file = BdfReader::open(&path).expect("open EDF from disk");

        assert_eq!(SignalSource::format(&from_mem),        SignalSource::format(&from_file));
        assert_eq!(from_mem.meta.channel_names,            from_file.meta.channel_names);
        assert_eq!(from_mem.meta.bps,                      from_file.meta.bps);
        assert_eq!(from_mem.n_records,                     from_file.n_records);
        assert_eq!(from_mem.file_size,                     from_file.file_size);
        assert_eq!(from_mem.duration_s,                    from_file.duration_s);
        assert_eq!(&*from_mem.mmap,                        &*from_file.mmap, "backing bytes differ");

        // The decoded samples must match too — not just the header.
        let n = SignalSource::n_samples(&from_mem);
        assert_eq!(from_mem.read_raw(0, n), from_file.read_raw(0, n), "decoded samples differ");

        let _ = std::fs::remove_file(&path);
    }

    /// A handed-over file opens the same as a path, even when its read offset has already
    /// moved — a descriptor from another owner (Android's document picker) can arrive anywhere.
    #[test]
    fn from_file_ignores_the_current_offset() {
        use crate::io::SignalSource;
        use std::io::Read;
        let bytes = tiny_edf();
        let path = std::env::temp_dir().join(format!("phasic_fromfile_test_{}.edf", std::process::id()));
        std::fs::write(&path, &bytes).unwrap();

        let by_path = BdfReader::open(&path).expect("open by path");
        let mut file = File::open(&path).unwrap();
        file.read_exact(&mut [0u8; 100]).unwrap();
        let by_file = BdfReader::from_file(file).expect("open a moved file");

        assert_eq!(by_path.meta.channel_names, by_file.meta.channel_names);
        assert_eq!(by_path.n_records,          by_file.n_records);
        let n = SignalSource::n_samples(&by_path);
        assert_eq!(by_path.read_raw(0, n), by_file.read_raw(0, n), "decoded samples differ");

        drop((by_path, by_file));
        let _ = std::fs::remove_file(&path);
    }

    /// `read_raw` returns exactly `export`'s samples for the requested range — the
    /// invariant the streamed ASR path relies on.
    #[test]
    fn read_raw_matches_export() {
        use crate::io::{FiniteSource, SignalSource};
        let path = std::env::temp_dir().join(format!("phasic_readraw_test_{}.edf", std::process::id()));
        std::fs::write(&path, tiny_edf()).unwrap();
        let reader = BdfReader::open(&path).expect("open EDF");
        let export = reader.export();
        let total = SignalSource::n_samples(&reader);
        assert_eq!(total, export.n_samples);

        // Whole range matches export verbatim.
        let whole = reader.read_raw(0, total);
        for (ch, exp) in export.channels.iter().enumerate() {
            assert_eq!(whole[ch], exp.samples, "ch{ch} full range");
        }
        // A sub-range matches the corresponding export slice.
        let sub = reader.read_raw(1, total);
        for (ch, exp) in export.channels.iter().enumerate() {
            assert_eq!(sub[ch], exp.samples[1..total], "ch{ch} sub-range");
        }
        let _ = std::fs::remove_file(&path);
    }

    /// Overwrite an 8-char header field in place (space-padded).
    fn set8(buf: &mut [u8], off: usize, s: &str) {
        let mut f = [b' '; 8];
        let b = s.as_bytes();
        let n = b.len().min(8);
        f[..n].copy_from_slice(&b[..n]);
        buf[off..off + 8].copy_from_slice(&f);
    }

    /// Overwrite the 44-byte reserved field (bytes 192..236) that carries "EDF+C"/"EDF+D".
    fn set_reserved(buf: &mut [u8], s: &str) {
        let mut f = [b' '; 44];
        let b = s.as_bytes();
        let n = b.len().min(44);
        f[..n].copy_from_slice(&b[..n]);
        buf[192..236].copy_from_slice(&f);
    }

    /// A discontinuous (`EDF+D`/`BDF+D`) file must be refused, not read as contiguous.
    ///
    /// Its records carry individual start times; laying them out at `i * rec_dur` yields a
    /// timeline that looks entirely plausible and is wrong wherever a gap falls.  A wrong
    /// answer nobody can see is worse than a refusal, so this is a hard gate.
    #[test]
    fn rejects_discontinuous_recordings() {
        for tag in ["EDF+D", "BDF+D"] {
            let mut bytes = tiny_edf();
            set_reserved(&mut bytes, tag);
            let path = std::env::temp_dir()
                .join(format!("phasic_disc_{tag}_{}.edf", std::process::id()));
            std::fs::write(&path, &bytes).unwrap();
            let r = BdfReader::open(&path);
            let _ = std::fs::remove_file(&path);
            let e = r.err().unwrap_or_else(|| panic!("{tag} must be rejected"));
            assert!(format!("{e:#}").contains("discontinuous"), "{e:#}");
        }
    }

    /// The gate must not catch ordinary files: "EDF+C" and a blank reserved field both load.
    #[test]
    fn contiguous_and_unmarked_files_still_load() {
        for tag in ["EDF+C", ""] {
            let mut bytes = tiny_edf();
            set_reserved(&mut bytes, tag);
            let path = std::env::temp_dir()
                .join(format!("phasic_cont_{}_{}.edf", tag.len(), std::process::id()));
            std::fs::write(&path, &bytes).unwrap();
            let r = BdfReader::open(&path);
            let _ = std::fs::remove_file(&path);
            assert!(r.is_ok(), "reserved {tag:?} must still load: {:#}", r.err().unwrap());
        }
    }

    /// An EDF+ file with **two** annotation channels, the second holding the earlier event.
    ///
    /// EDF+ permits more than one annotation channel, and a file uses the extra ones when a
    /// record's TALs do not fit in one. Reading only the first dropped the rest silently — they
    /// are excluded from the signal set, so nothing downstream could notice. Putting the earlier
    /// onset in the *second* channel also pins the ordering: annotations come back in time order
    /// across channels, not channel order.
    fn tiny_edf_two_anno() -> Vec<u8> {
        let ns = 3usize; // Fp1 + two annotation channels
        let mut buf = Vec::new();
        field(&mut buf, "0", 8);
        field(&mut buf, "patient", 80);
        field(&mut buf, "recording", 80);
        field(&mut buf, "01.01.20", 8);
        field(&mut buf, "12.00.00", 8);
        field(&mut buf, &format!("{}", 256 * (ns + 1)), 8);
        field(&mut buf, "EDF+C", 44);
        field(&mut buf, "1", 8);
        field(&mut buf, "1", 8);
        field(&mut buf, &format!("{ns}"), 4);
        // Both extra channels carry the spec's label, which is what the reader matches on.
        field(&mut buf, "Fp1", 16);
        field(&mut buf, "EDF Annotations", 16);
        field(&mut buf, "EDF Annotations", 16);
        for _ in 0..ns { field(&mut buf, "", 80); }
        field(&mut buf, "uV", 8);    field(&mut buf, "", 8);      field(&mut buf, "", 8);
        field(&mut buf, "-1000", 8); field(&mut buf, "-1", 8);    field(&mut buf, "-1", 8);
        field(&mut buf, "1000", 8);  field(&mut buf, "1", 8);     field(&mut buf, "1", 8);
        field(&mut buf, "-32768", 8); field(&mut buf, "-32768", 8); field(&mut buf, "-32768", 8);
        field(&mut buf, "32767", 8);  field(&mut buf, "32767", 8);  field(&mut buf, "32767", 8);
        for _ in 0..ns { field(&mut buf, "", 80); }
        field(&mut buf, "2", 8); field(&mut buf, "16", 8); field(&mut buf, "16", 8);
        for _ in 0..ns { field(&mut buf, "", 32); }

        // One record: Fp1, then each annotation region in turn.
        for v in [0i16, 100] { buf.extend_from_slice(&v.to_le_bytes()); }

        let mut a1: Vec<u8> = Vec::new();
        a1.extend_from_slice(b"+0"); a1.push(0x14); a1.push(0x14); a1.push(0x00); // timekeeping
        a1.extend_from_slice(b"+0.5"); a1.push(0x14);
        a1.extend_from_slice(b"later"); a1.push(0x14); a1.push(0x00);
        a1.resize(32, 0x00);
        buf.extend_from_slice(&a1);

        let mut a2: Vec<u8> = Vec::new();
        a2.extend_from_slice(b"+0.2"); a2.push(0x14);
        a2.extend_from_slice(b"earlier"); a2.push(0x14); a2.push(0x00);
        a2.resize(32, 0x00);
        buf.extend_from_slice(&a2);
        buf
    }

    #[test]
    fn every_annotation_channel_is_read_and_merged_in_time_order() {
        use crate::io::SignalSource;
        let path = std::env::temp_dir().join(format!("phasic_two_anno_{}.edf", std::process::id()));
        std::fs::write(&path, tiny_edf_two_anno()).unwrap();
        let reader = BdfReader::open(&path).unwrap();
        let anns = SignalSource::annotations(&reader);
        let _ = std::fs::remove_file(&path);

        let texts: Vec<&str> = anns.iter().map(|a| a.text.as_str()).collect();
        assert_eq!(texts, ["earlier", "later"],
                   "both annotation channels are read, sorted by onset across them: {texts:?}");
        assert!((anns[0].onset_s - 0.2).abs() < 1e-9, "{:?}", anns[0].onset_s);
        assert!((anns[1].onset_s - 0.5).abs() < 1e-9, "{:?}", anns[1].onset_s);
    }

    /// A header whose record duration is 0 gives no positive sample rate and must be
    /// rejected at load (else `1/sfreq` = ∞ poisons every sample time downstream).
    #[test]
    fn rejects_zero_record_duration() {
        let mut bytes = tiny_edf();
        set8(&mut bytes, 244, "0"); // main-header record-duration field (bytes 244..252)
        let path = std::env::temp_dir().join(format!("phasic_edf_zerodur_{}.edf", std::process::id()));
        std::fs::write(&path, &bytes).unwrap();
        let r = BdfReader::open(&path);
        let _ = std::fs::remove_file(&path);
        assert!(r.is_err(), "zero record duration must be rejected");
    }

    /// A channel with a degenerate digital span (dig_min == dig_max) must decode to a
    /// finite (flat) trace, not ±inf from a ~1e30 gain.
    #[test]
    fn degenerate_digital_span_is_reported_not_just_survived() {
        use crate::io::SignalSource;
        let ns = 2usize;
        let dmin0 = 256 + (16 + 80 + 8 + 8 + 8) * ns;
        let dmax0 = dmin0 + 8 * ns;
        let mut bytes = tiny_edf();
        // Not `dmin == dmax`: a sub-unit span is equally unusable and looks less obviously
        // broken, which is the case most worth reporting.
        set8(&mut bytes, dmin0, "5");
        set8(&mut bytes, dmax0, "5.4");
        let path = std::env::temp_dir().join(format!("phasic_edf_degen_warn_{}.edf", std::process::id()));
        std::fs::write(&path, &bytes).unwrap();
        let reader = BdfReader::open(&path).expect("a degenerate span is not fatal");
        let warnings = SignalSource::warnings(&reader).to_vec();
        let _ = std::fs::remove_file(&path);

        assert_eq!(warnings.len(), 1, "one warning for the one affected channel: {warnings:?}");
        assert!(warnings[0].contains("Fp1"), "names the channel: {}", warnings[0]);
        assert!(warnings[0].contains("flat"), "says what happened to it: {}", warnings[0]);
    }

    /// A well-formed file reports nothing — a warning list that is never empty is ignored.
    #[test]
    fn an_ordinary_file_has_no_warnings() {
        use crate::io::SignalSource;
        let path = std::env::temp_dir().join(format!("phasic_edf_clean_{}.edf", std::process::id()));
        std::fs::write(&path, tiny_edf()).unwrap();
        let reader = BdfReader::open(&path).unwrap();
        let warnings = SignalSource::warnings(&reader).to_vec();
        let _ = std::fs::remove_file(&path);
        assert!(warnings.is_empty(), "{warnings:?}");
    }

    #[test]
    fn degenerate_digital_span_decodes_finite() {
        use crate::io::SignalSource;
        let ns = 2usize;
        let dmin0 = 256 + (16 + 80 + 8 + 8 + 8) * ns; // start of digital-min block, ch0
        let dmax0 = dmin0 + 8 * ns;                    // start of digital-max block, ch0
        let mut bytes = tiny_edf();
        set8(&mut bytes, dmin0, "5");
        set8(&mut bytes, dmax0, "5"); // dig_min == dig_max on ch0
        let path = std::env::temp_dir().join(format!("phasic_edf_degen_{}.edf", std::process::id()));
        std::fs::write(&path, &bytes).unwrap();
        let reader = BdfReader::open(&path).expect("degenerate span still opens");
        let cache = reader.decode_view(0.0, 1.0, 10_000, None, None, None, None);
        let _ = std::fs::remove_file(&path);
        assert!(cache.data_min_uv.iter().all(|v| v.is_finite()), "no ±inf from degenerate gain");
        assert!(cache.data_max_uv.iter().all(|v| v.is_finite()));
    }

    /// A 2-channel EDF with **heterogeneous** rates in a 1 s record: "Fast" at
    /// 4 samples/record, "Slow" at 2 samples/record. Both span ±1000 µV over the
    /// full i16 range. Fast = [−32768, 0, 0, 32767] (−1000, 0, 0, +1000 µV);
    /// Slow = [−32768, 32767] (−1000 µV, +1000 µV) — a linear ramp when upsampled.
    fn tiny_edf_hetero() -> Vec<u8> {
        let ns = 2usize;
        let mut buf = Vec::new();
        // ── main header ──
        field(&mut buf, "0", 8);
        field(&mut buf, "patient", 80);
        field(&mut buf, "recording", 80);
        field(&mut buf, "01.01.20", 8);
        field(&mut buf, "12.00.00", 8);
        field(&mut buf, &format!("{}", 256 * (ns + 1)), 8);
        field(&mut buf, "EDF+C", 44);
        field(&mut buf, "1", 8);              // 1 data record
        field(&mut buf, "1", 8);              // 1 s record duration
        field(&mut buf, &format!("{ns}"), 4);
        // ── signal headers ──
        field(&mut buf, "Fast", 16); field(&mut buf, "Slow", 16);    // labels
        for _ in 0..ns { field(&mut buf, "", 80); }                  // transducer
        field(&mut buf, "uV", 8);   field(&mut buf, "uV", 8);        // dim
        field(&mut buf, "-1000", 8); field(&mut buf, "-1000", 8);    // pmin
        field(&mut buf, "1000", 8);  field(&mut buf, "1000", 8);     // pmax
        field(&mut buf, "-32768", 8); field(&mut buf, "-32768", 8);  // dmin
        field(&mut buf, "32767", 8);  field(&mut buf, "32767", 8);   // dmax
        for _ in 0..ns { field(&mut buf, "", 80); }                  // prefilter
        field(&mut buf, "4", 8); field(&mut buf, "2", 8);            // samples/record — DIFFER
        for _ in 0..ns { field(&mut buf, "", 32); }                  // reserved
        // ── one data record: Fast (4×i16) then Slow (2×i16) ──
        for v in [-32768i16, 0, 0, 32767] { buf.extend_from_slice(&v.to_le_bytes()); }
        for v in [-32768i16, 32767]       { buf.extend_from_slice(&v.to_le_bytes()); }
        buf
    }

    /// Heterogeneous rates load (no bail) and present a uniform master grid = the
    /// highest rate; the header exposes the master rate and the per-channel natives.
    #[test]
    fn hetero_rates_present_master_grid() {
        let bytes = tiny_edf_hetero();
        let meta = parse_header(&mut Cursor::new(&bytes)).expect("hetero rates must parse, not bail");
        assert_eq!(meta.n_per, 4, "master grid = highest kept rate");
        assert_eq!(meta.sfreq, 4.0, "4 master samples / 1 s record");
        assert_eq!(meta.src_nsr, vec![4, 2], "native samples/record retained per kept channel");
        assert!(!meta.uniform_rate, "file is heterogeneous");
    }

    /// The low-rate channel is linearly upsampled onto the master grid: `read_raw`
    /// returns master-length traces for every channel, and the upsampled channel
    /// interpolates between its native samples.
    #[test]
    fn hetero_read_raw_upsamples_low_rate_channel() {
        use crate::io::SignalSource;
        let path = std::env::temp_dir().join(format!("phasic_edf_hetero_{}.edf", std::process::id()));
        std::fs::write(&path, tiny_edf_hetero()).unwrap();
        let reader = BdfReader::open(&path).expect("open hetero EDF");
        let total  = SignalSource::n_samples(&reader);
        let raw    = reader.read_raw(0, total);
        let _ = std::fs::remove_file(&path);

        assert_eq!(total, 4, "master grid: 1 record × 4 samples");
        assert_eq!(raw.len(), 2, "two channels");
        assert_eq!(raw[0].len(), 4, "Fast channel at master rate");
        assert_eq!(raw[1].len(), 4, "Slow channel upsampled to master rate");

        // Fast = native [−1000, 0, 0, +1000] µV (physical unit is µV here).
        let fast = &raw[0];
        assert!((fast[0] + 1000.0).abs() < 1.0, "fast[0] = {}", fast[0]);
        assert!((fast[3] - 1000.0).abs() < 1.0, "fast[3] = {}", fast[3]);

        // Slow native [−1000, +1000] upsampled to 4 pts: master j→native j·2/4, so
        // j=0→−1000 (idx0), j=1→0 (½ between −1000 and +1000), j=2→+1000 (idx1),
        // j=3→+1000 (p=1.5 clamps to the record's last native sample).
        let slow = &raw[1];
        assert!((slow[0] + 1000.0).abs() < 1.0, "slow[0] = {}", slow[0]);
        assert!( slow[1].abs()          < 1.0, "slow[1] (midpoint) = {}", slow[1]);
        assert!((slow[2] - 1000.0).abs() < 1.0, "slow[2] = {}", slow[2]);
        assert!((slow[3] - 1000.0).abs() < 1.0, "slow[3] (clamped) = {}", slow[3]);
    }

    /// The display decode path (`decode_view` → `decode_view_fast`) handles the
    /// heterogeneous branch: both channels resolve to finite µV with the correct
    /// per-channel extents (Fast and Slow both span ±1000 µV).
    #[test]
    fn hetero_decode_view_extents_are_correct() {
        use crate::io::SignalSource;
        let path = std::env::temp_dir().join(format!("phasic_edf_hdec_{}.edf", std::process::id()));
        std::fs::write(&path, tiny_edf_hetero()).unwrap();
        let reader = BdfReader::open(&path).expect("open hetero EDF");
        let cache = reader.decode_view(0.0, 1.0, 10_000, None, None, None, None);
        let _ = std::fs::remove_file(&path);

        assert!(cache.data_min_uv.iter().all(|v| v.is_finite()));
        assert!(cache.data_max_uv.iter().all(|v| v.is_finite()));
        for ch in 0..2 {
            assert!((cache.data_min_uv[ch] + 1000.0).abs() < 1.0, "ch{ch} min = {}", cache.data_min_uv[ch]);
            assert!((cache.data_max_uv[ch] - 1000.0).abs() < 1.0, "ch{ch} max = {}", cache.data_max_uv[ch]);
        }
    }

    /// A 2-channel EDF whose channels are a named SpO2 (dim "%") and a bare EEG
    /// electrode "C4" (dim "uV"), 1 sample/record each.
    fn tiny_edf_named(n0: &str, d0: &str, n1: &str, d1: &str) -> Vec<u8> {
        let ns = 2usize;
        let mut buf = Vec::new();
        field(&mut buf, "0", 8);
        field(&mut buf, "patient", 80);
        field(&mut buf, "recording", 80);
        field(&mut buf, "01.01.20", 8);
        field(&mut buf, "12.00.00", 8);
        field(&mut buf, &format!("{}", 256 * (ns + 1)), 8);
        field(&mut buf, "EDF+C", 44);
        field(&mut buf, "1", 8);
        field(&mut buf, "1", 8);
        field(&mut buf, &format!("{ns}"), 4);
        field(&mut buf, n0, 16); field(&mut buf, n1, 16);           // labels
        for _ in 0..ns { field(&mut buf, "", 80); }                 // transducer
        field(&mut buf, d0, 8);  field(&mut buf, d1, 8);            // physical dim
        field(&mut buf, "0", 8);     field(&mut buf, "-1000", 8);   // pmin
        field(&mut buf, "100", 8);   field(&mut buf, "1000", 8);    // pmax
        field(&mut buf, "0", 8);     field(&mut buf, "-32768", 8);  // dmin
        field(&mut buf, "32767", 8); field(&mut buf, "32767", 8);   // dmax
        for _ in 0..ns { field(&mut buf, "", 80); }                 // prefilter
        field(&mut buf, "1", 8); field(&mut buf, "1", 8);           // samples/record
        for _ in 0..ns { field(&mut buf, "", 32); }                 // reserved
        for v in [16000i16] { buf.extend_from_slice(&v.to_le_bytes()); }  // ch0
        for v in [0i16]     { buf.extend_from_slice(&v.to_le_bytes()); }  // ch1
        buf
    }

    /// A file's channels are typed from their names/units at load: a "SpO2" channel is
    /// `Spo2`, and a bare "C4" electrode in µV falls back to `Eeg` (not `Misc`), so the
    /// inferred meta reaches the app through `channel_meta`.
    #[test]
    fn channel_meta_infers_kinds_at_load() {
        use crate::io::SignalSource;
        use crate::signal::ChannelKind;
        let path = std::env::temp_dir().join(format!("phasic_edf_named_{}.edf", std::process::id()));
        std::fs::write(&path, tiny_edf_named("SpO2", "%", "C4", "uV")).unwrap();
        let reader = BdfReader::open(&path).expect("open named EDF");
        let meta = SignalSource::channel_meta(&reader).expect("BDF now reports channel_meta");
        let _ = std::fs::remove_file(&path);

        assert_eq!(meta.len(), 2);
        assert_eq!(meta[0].kind, ChannelKind::Spo2, "named SpO2 channel");
        assert_eq!(meta[0].unit, "%");
        assert_eq!(meta[1].kind, ChannelKind::Eeg, "bare µV electrode ⇒ EEG");
        assert!(meta[1].kind.is_electrophys());
    }

    /// A homogeneous file still reports `uniform_rate` — the flag that keeps the hot
    /// decode path on its micro-optimized branch.
    #[test]
    fn uniform_file_flags_uniform_rate() {
        let meta = parse_header(&mut Cursor::new(&tiny_edf())).expect("parse uniform EDF");
        assert!(meta.uniform_rate, "equal rates ⇒ uniform");
        assert_eq!(meta.src_nsr, vec![2, 2]);
    }

    /// `read_raw` must apply the same `mV`/`V` → `µV` display-space scale as
    /// `decode_view_fast` so channels recorded in millivolts (e.g. clinical PSG ECG)
    /// do not drop 1,000× when filters, montages, or analyses run.
    #[test]
    fn read_raw_scales_millivolts_to_microvolts_matching_fast_decode() {
        use crate::io::SignalSource;
        let ns = 2usize;
        let mut buf = Vec::new();
        field(&mut buf, "0", 8);
        field(&mut buf, "patient", 80);
        field(&mut buf, "recording", 80);
        field(&mut buf, "01.01.20", 8);
        field(&mut buf, "12.00.00", 8);
        field(&mut buf, &format!("{}", 256 * (ns + 1)), 8);
        field(&mut buf, "EDF+C", 44);
        field(&mut buf, "1", 8);
        field(&mut buf, "1", 8);
        field(&mut buf, &format!("{ns}"), 4);
        field(&mut buf, "Fp1", 16); field(&mut buf, "ECG", 16);
        for _ in 0..ns { field(&mut buf, "", 80); }
        field(&mut buf, "uV", 8);    field(&mut buf, "mV", 8);
        field(&mut buf, "-1000", 8); field(&mut buf, "-1", 8);
        field(&mut buf, "1000", 8);  field(&mut buf, "1", 8);
        field(&mut buf, "-32768", 8); field(&mut buf, "-32768", 8);
        field(&mut buf, "32767", 8);  field(&mut buf, "32767", 8);
        for _ in 0..ns { field(&mut buf, "", 80); }
        field(&mut buf, "2", 8); field(&mut buf, "2", 8);
        for _ in 0..ns { field(&mut buf, "", 32); }
        for v in [0i16, 32767] { buf.extend_from_slice(&v.to_le_bytes()); } // Fp1: 0, +1000 uV
        for v in [0i16, 32767] { buf.extend_from_slice(&v.to_le_bytes()); } // ECG: 0, +1 mV = +1000 uV

        let reader = BdfReader::from_bytes(buf).expect("open mV EDF");
        let raw = reader.read_raw(0, 2);
        let fast = reader.decode_view_fast(0.0, 1.0, 10_000, None);
        assert!((raw[0][1] - 1000.0).abs() < 0.2, "uV ch1: {}", raw[0][1]);
        assert!((raw[1][1] - 1000.0).abs() < 0.2, "mV ECG must decode to ~1000 uV, got {}", raw[1][1]);
        assert!((raw[1][1] as f64 - fast.data_max_uv[1]).abs() < 1e-2,
                "read_raw ({}) must match decode_view_fast ({})", raw[1][1], fast.data_max_uv[1]);
    }
}
