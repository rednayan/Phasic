//! The `SignalSource` contract and the shared decode path behind it.
//!
//! One trait every reader implements (BDF/EDF, XDF, in-RAM, live), plus the format-independent
//! processed decode — montage, zero-phase filter, min/max envelope — so only the *fast* path is
//! per-format.
//!
//! Split out of `io/mod.rs` at web-plan Phase 1.1 — `phasic-core` content.  What stays behind is
//! the export path (`ExportData` and friends), which is app-shaped and reaches into `infer`.

use crate::data::PlotCache;

/// A timestamped marker/event read from the file (e.g. the BDF annotation channel or
/// an XDF marker stream).  Onsets are seconds from the recording start, i.e.
/// directly on the plot's time axis.
#[derive(Clone, Debug)]
pub struct Annotation {
    pub onset_s:    f64,
    pub duration_s: f64,
    pub text:       String,
}

/// A decoded-on-demand signal source — the **streaming-capable core**: sample rate,
/// channels, and windowed sample access (`read_raw` + `decode_view`).  A live/LSL
/// source (append-only, unbounded, only the recent window readable) implements just
/// this; whole-recording capabilities that assume a finite, fully-materialised
/// recording live on `FiniteSource` (app-side).  The app renders every view through
/// `decode_view`, so files and (future) live streams share the same decode path.
pub trait SignalSource: Send + Sync {
    fn duration_s(&self) -> f64;

    /// Sample rate in Hz — needed to compile a `FilterChain` for this source.
    fn sfreq(&self) -> f32;

    /// The kept channels' display names, in source order — the basis a montage's
    /// channel indices refer to.
    fn channel_names(&self) -> &[String];

    /// Human-readable file format ("BDF", "XDF", …).
    fn format(&self) -> &'static str;

    /// Recording start timestamp, if the format records one (BDF header).
    fn start_time(&self) -> Option<String>;

    /// Timestamped markers in the file, sorted by onset.  May be expensive
    /// (BDF scans the whole annotation channel), so callers run it off-thread.
    /// Default: none.
    fn annotations(&self) -> Vec<Annotation> {
        Vec::new()
    }

    /// Total number of samples per channel.  For a live source this is the count
    /// Things the reader had to accept about this recording that the user should know.
    ///
    /// Not errors — the file opened and is usable. These are the cases where a header said
    /// something unusable and the reader substituted a safe default, which is exactly the class
    /// of problem that is invisible afterwards: the result looks like ordinary data. A channel
    /// neutralised because its declared digital range was degenerate decodes flat, and nothing
    /// downstream can tell that apart from a channel that genuinely recorded nothing.
    ///
    /// Computed once when the source is opened, so this is cheap to call every frame.
    fn warnings(&self) -> &[String] {
        &[]
    }

    /// captured *so far* (it grows); every decode re-queries it, so the trait needs
    /// no notion of a fixed length.
    fn n_samples(&self) -> usize;

    /// Read kept-channel full-resolution samples for the half-open sample range
    /// `[i0, i1)`, in the source's native physical unit (matching [`export`]).  One
    /// `Vec` per kept channel, in source order.  Lets ASR stream over a big file in
    /// chunks instead of materializing the whole recording.
    fn read_raw(&self, i0: usize, i1: usize) -> Vec<Vec<f32>>;

    /// Per-sample validity over `[i0, i1)`, or `None` when every sample is real — which
    /// is the case for any file (its samples are contiguous by construction), so the
    /// default suffices for all of them.  Only a live stream overrides it, to report the
    /// filler it inserted for samples that were dropped in transit; the plot breaks its
    /// trace across those rather than drawing data that was never measured.
    fn sample_valid(&self, _i0: usize, _i1: usize) -> Option<Vec<bool>> {
        None
    }

    /// Samples lost in transit over the session — a live-link health metric, surfaced
    /// on the live bar.  Always 0 for a file (nothing can be missing from one).
    fn lost_samples(&self) -> usize {
        0
    }

    /// Per-channel semantics (kind / unit / group), or `None` when every channel is plain
    /// EEG in µV — which is every file recording, so they need no changes.  A live stream
    /// resolves this from the LSL metadata it publishes, so an accelerometer is labelled,
    /// scaled and recorded as an accelerometer rather than as microvolts.
    fn channel_meta(&self) -> Option<&[crate::signal::ChannelMeta]> {
        None
    }

    /// Offset (s) of this source's sample 0 on the shared **session clock** — how far
    /// its timeline sits after session `t = 0`.  Non-zero only for a live stream that
    /// joined a multi-stream session behind the anchor; every file (and a solo stream)
    /// reads `0.0`, so the axis renders local time exactly as before.  See
    /// [`crate::data::session_clock`].
    fn time_origin_s(&self) -> f64 {
        0.0
    }

    /// Approximate number of bytes a window touches — used to choose a
    /// synchronous vs background decode.
    fn window_bytes(&self, t_start: f64, t_end: f64) -> usize;

    /// Untouched fast path: decode the window with no montage and no filter, using
    /// the format's most direct route (BDF decodes integer envelopes straight from
    /// the mmap, XDF walks its chunk index, ASR slices RAM).  `montage`/`filter`
    /// decodes go through the shared [`decode_processed`] path instead.
    fn decode_view_fast(
        &self,
        t_start: f64,
        t_end: f64,
        target_points: usize,
        fixed_row_height: Option<f64>,
    ) -> PlotCache;

    /// Decode the window [t_start, t_end] to ~`target_points` points per channel.
    /// Larger windows use a min/max envelope (two points per bin, preserving the
    /// true vertical extent); windows with fewer raw samples keep them all.
    /// `fixed_row_height` reuses an established vertical scale; `None` derives it.
    /// `montage`, when present, re-derives the channels (linear combination of
    /// source channels) and `filter`, when present and non-empty, is applied
    /// (zero-phase) to the resulting channels before enveloping.  When both are
    /// `None` the untouched [`decode_view_fast`](Self::decode_view_fast) path runs.
    /// `fast`, when present, is the common-reference plan for an Average/Reference
    /// `montage` and is used to derive the channels in O(N) instead of the dense
    /// per-channel terms.
    ///
    /// The processed (montage/filter) path is format-independent — it reads raw
    /// samples through [`read_raw`](Self::read_raw) — so it lives once in
    /// [`decode_processed`]; only the fast path is per-format.
    #[allow(clippy::too_many_arguments)]
    fn decode_view(
        &self,
        t_start: f64,
        t_end: f64,
        target_points: usize,
        fixed_row_height: Option<f64>,
        montage: Option<&[crate::montage::MontageChannel]>,
        filter: Option<&crate::dsp::FilterChain>,
        fast: Option<&crate::montage::CommonRef>,
    ) -> PlotCache {
        let filter = filter.filter(|f| !f.is_empty());
        if montage.is_some() || filter.is_some() {
            decode_processed(self, t_start, t_end, target_points, fixed_row_height, montage, filter, fast)
        } else {
            self.decode_view_fast(t_start, t_end, target_points, fixed_row_height)
        }
    }
}

/// Sample indices overlapping `[t_start, t_end]`, clamped to `[0, n_samples]`.
/// The uniform-rate mapping shared by every source (the fast paths inline their
/// own record-aligned variants where the storage needs it).
pub fn sample_range(sfreq: f32, n_samples: usize, t_start: f64, t_end: f64) -> (usize, usize) {
    let sf = sfreq as f64;
    let i0 = ((t_start * sf).floor() as usize).min(n_samples);
    let i1 = (((t_end * sf).ceil() as usize) + 1).min(n_samples).max(i0);
    (i0, i1)
}

/// Shared untouched fast path for a source whose samples are **already in RAM**, one
/// contiguous `Vec<f32>` per channel: min/max envelope straight out of the slices, in
/// parallel across channels (each is independent).
///
/// The mmap-backed readers can't use this — BDF decodes integers record-aligned — but
/// every in-RAM source has the identical job, so ASR
/// ([`mem::MemSource`]) and XDF ([`xdf::XdfStream`]) share it here rather than each
/// carrying a copy that could drift.
#[allow(clippy::too_many_arguments)]
pub fn decode_ram_fast(
    names:            &[String],
    channels:         &[Vec<f32>],
    sfreq:            f32,
    duration_s:       f64,
    n_samples:        usize,
    t_start:          f64,
    t_end:            f64,
    target_points:    usize,
    fixed_row_height: Option<f64>,
) -> PlotCache {
    use rayon::prelude::*;
    let (i0, i1) = sample_range(sfreq, n_samples, t_start, t_end);
    let n_raw    = i1 - i0;
    if n_raw == 0 {
        let rh = fixed_row_height.unwrap_or(100.0);
        return crate::data::empty_cache(names, sfreq, duration_s, rh);
    }

    let bins        = (target_points / 2).max(1);
    let raw_per_bin = n_raw.div_ceil(bins); // ≥ 1
    let envelope    = raw_per_bin >= 2;
    let inv_sf      = 1.0 / sfreq as f64;

    // One flat buffer, filled in parallel over its own per-channel chunks.  The samples are
    // already f32 (`read_raw`'s type), so this path copies them at their native width —
    // there is nothing to convert.
    debug_assert_eq!(names.len(), channels.len(),
                     "one name per channel buffer — the flat cache indexes by name count");
    let n_points    = crate::data::view_n_points(n_raw, raw_per_bin, envelope);
    let mut samples = vec![0.0f32; names.len() * n_points];
    samples.par_chunks_mut(n_points.max(1)).zip(channels.par_iter()).for_each(|(dst, src)| {
        // A channel shorter than the window is clamped rather than indexed past its end:
        // an XDF stream's channels are all the same length by construction, but nothing
        // in the type says so.  Its chunk's tail then stays zero (the buffer starts zeroed),
        // which keeps every chunk the same stride.
        let hi = i1.min(src.len());
        let lo = i0.min(hi);
        if envelope {
            let mut s = lo;
            let mut o = 0;
            while s < hi && o + 1 < dst.len() {
                let e = (s + raw_per_bin).min(hi);
                let (mut mn, mut mx) = (f32::INFINITY, f32::NEG_INFINITY);
                let (mut mn_at, mut mx_at) = (0usize, 0usize);
                for (k, &v) in src[s..e].iter().enumerate() {
                    if v < mn { mn = v; mn_at = k; }
                    if v > mx { mx = v; mx_at = k; }
                }
                if !mn.is_finite() { mn = 0.0; mx = 0.0; }
                let (a, b) = crate::data::in_time_order(mn, mn_at, mx, mx_at);
                dst[o]     = a;
                dst[o + 1] = b;
                o += 2;
                s  = e;
            }
        } else {
            let n = (hi - lo).min(dst.len());
            dst[..n].copy_from_slice(&src[lo..lo + n]);
        }
    });

    let t_base     = i0 as f64 * inv_sf;
    let timestamps = view_timestamps(t_base, inv_sf, n_raw, raw_per_bin, envelope);
    crate::data::assemble_cache(
        names, timestamps, samples, n_points, sfreq, duration_s, fixed_row_height)
}

/// Shared processed decode: gather full-resolution µV for the window plus a filter
/// warm-up margin each side (via [`SignalSource::read_raw`]), apply the montage
/// and/or zero-phase filter, then envelope.  Format-independent — the only
/// per-format input is `read_raw` — so BDF/XDF/ASR all funnel through here instead
/// of each carrying its own copy.  `?Sized` so it also accepts `&dyn SignalSource`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_processed<S: SignalSource + ?Sized>(
    src:              &S,
    t_start:          f64,
    t_end:            f64,
    target_points:    usize,
    fixed_row_height: Option<f64>,
    montage:          Option<&[crate::montage::MontageChannel]>,
    filter:           Option<&crate::dsp::FilterChain>,
    fast:             Option<&crate::montage::CommonRef>,
) -> PlotCache {
    use rayon::prelude::*;
    let names      = src.channel_names();
    let sfreq      = src.sfreq();
    let duration_s = src.duration_s();
    let n          = src.n_samples();

    let (i0, i1) = sample_range(sfreq, n, t_start, t_end);
    if i1 == i0 {
        let rh = fixed_row_height.unwrap_or(100.0);
        return crate::data::empty_cache(names, sfreq, duration_s, rh);
    }

    // Montage is memoryless, so only the filter needs the warm-up margin.
    let warmup = filter.map_or(0, |f| f.warmup_samples());
    let ext0   = i0.saturating_sub(warmup);
    let ext1   = (i1 + warmup).min(n);

    // Full-resolution µV per source channel over the extended window.
    let raw: Vec<Vec<f64>> = src.read_raw(ext0, ext1).into_iter()
        .map(|c| c.into_iter().map(|v| v as f64).collect())
        .collect();

    // Apply the montage (re-derive channels) before filtering.
    let (buffers, names): (Vec<Vec<f64>>, Vec<String>) = match montage {
        Some(m) => {
            let derived = match fast {
                // O(N) shared-reference path for Average/Reference.
                Some(plan) => crate::montage::apply_common(plan, &raw),
                // Generic dense per-channel terms (Bipolar/arbitrary).
                None => {
                    let ext_len = raw.first().map_or(0, |c| c.len());
                    m.par_iter().map(|ch| {
                        let mut out = vec![0.0; ext_len];
                        crate::montage::apply_channel(ch, &raw, &mut out);
                        out
                    }).collect()
                }
            };
            (derived, m.iter().map(|c| c.name.clone()).collect())
        }
        None => (raw, names.to_vec()),
    };

    let head   = i0 - ext0;
    let tail   = ext1 - i1;
    let inv_sf = 1.0 / sfreq as f64;
    let t_base = i0 as f64 * inv_sf;

    // Validity of the visible window only (the filter margins are context, not drawn).
    let valid = src.sample_valid(i0, i1);
    crate::data::processed_cache(
        &names, buffers, head, tail, filter,
        target_points, t_base, inv_sf, sfreq, duration_s, fixed_row_height,
        valid.as_deref(),
    )
}

#[cfg(test)]
mod decode_tests {
    use super::*;
    use crate::data::{assemble_cache, empty_cache};
    use crate::dsp::{FilterChain, FilterKind, FilterSpec};
    use crate::montage::MontageSpec;

    /// A minimal in-RAM `SignalSource` (columns = channels) that exercises the
    /// shared `decode_processed`/`decode_view` path independently of any file
    /// format — every format reaches the same code through `read_raw`.
    struct MockSource {
        names:    Vec<String>,
        channels: Vec<Vec<f32>>, // [ch][sample]
        sfreq:    f32,
    }

    impl MockSource {
        fn n(&self) -> usize { self.channels.first().map_or(0, |c| c.len()) }
    }

    impl SignalSource for MockSource {
        fn duration_s(&self) -> f64 { self.n() as f64 / self.sfreq as f64 }
        fn sfreq(&self) -> f32 { self.sfreq }
        fn channel_names(&self) -> &[String] { &self.names }
        fn format(&self) -> &'static str { "MOCK" }
        fn start_time(&self) -> Option<String> { None }
        fn n_samples(&self) -> usize { self.n() }

        fn read_raw(&self, i0: usize, i1: usize) -> Vec<Vec<f32>> {
            let n = self.n();
            let i0 = i0.min(n);
            let i1 = i1.clamp(i0, n);
            self.channels.iter().map(|c| c[i0..i1].to_vec()).collect()
        }
        fn window_bytes(&self, _t0: f64, _t1: f64) -> usize { 0 }

        fn decode_view_fast(&self, t_start: f64, t_end: f64, _target_points: usize,
                            fixed_row_height: Option<f64>) -> PlotCache {
            let (i0, i1) = sample_range(self.sfreq, self.n(), t_start, t_end);
            if i1 == i0 {
                return empty_cache(&self.names, self.sfreq, self.duration_s(), fixed_row_height.unwrap_or(100.0));
            }
            let inv_sf   = 1.0 / self.sfreq as f64;
            let n_points = i1 - i0;
            let mut samples = Vec::with_capacity(self.names.len() * n_points);
            for c in &self.channels {
                samples.extend_from_slice(&c[i0..i1]);
            }
            let ts = view_timestamps(i0 as f64 * inv_sf, inv_sf, n_points, 1, false);
            assemble_cache(&self.names, ts, samples, n_points, self.sfreq, self.duration_s(),
                           fixed_row_height)
        }
    }

    fn names(n: &[&str]) -> Vec<String> { n.iter().map(|s| s.to_string()).collect() }

    /// A CAR (Average) montage through the shared processed path re-derives each
    /// channel as `x − mean`: constants 1/2/3 (mean 2) become −1/0/+1.
    #[test]
    fn processed_average_montage_is_car() {
        let src = MockSource {
            names:    names(&["a", "b", "c"]),
            channels: vec![vec![1.0; 8], vec![2.0; 8], vec![3.0; 8]],
            sfreq:    100.0,
        };
        let m = MontageSpec::Average.compile(&src.names);
        let cache = src.decode_view(0.0, 0.08, 10_000, None, Some(&m), None, None);
        assert_eq!(cache.n_channels, 3);
        // The plotted traces are baseline-centred, but `data_{min,max}_uv` keep the
        // true µV, so assert the CAR values there (constant ⇒ min == max).
        for (ch, want) in [(-1.0), 0.0, 1.0].into_iter().enumerate() {
            assert!((cache.data_min_uv[ch] - want).abs() < 1e-6, "ch{ch} min: {}", cache.data_min_uv[ch]);
            assert!((cache.data_max_uv[ch] - want).abs() < 1e-6, "ch{ch} max: {}", cache.data_max_uv[ch]);
        }
    }

    /// A zero-width window (past the end of the recording) returns a valid empty
    /// cache that keeps the channel layout — even on the montage path.
    #[test]
    fn processed_empty_window_keeps_layout() {
        let src = MockSource {
            names:    names(&["a", "b", "c"]),
            channels: vec![vec![0.0; 8], vec![0.0; 8], vec![0.0; 8]],
            sfreq:    100.0,
        };
        let m = MontageSpec::Average.compile(&src.names);
        let cache = src.decode_view(100.0, 100.0, 10_000, None, Some(&m), None, None);
        assert_eq!(cache.n_channels, 3);
        assert!(cache.traces().all(|t| t.is_empty()));
        assert!(cache.timestamps.is_empty());
    }

    /// The filter warm-up margin is read then trimmed: a filtered sub-window of a
    /// longer recording returns exactly the visible samples, not the extended
    /// (warm-up-padded) span.
    #[test]
    fn processed_filter_trims_warmup() {
        let n = 1000; // 10 s at 100 Hz
        let ramp: Vec<f32> = (0..n).map(|i| (i % 13) as f32).collect();
        let src = MockSource {
            names:    names(&["a", "b"]),
            channels: vec![ramp.clone(), ramp],
            sfreq:    100.0,
        };
        let chain = FilterChain::design(
            &[FilterSpec::new(FilterKind::HighPass { cutoff_hz: 1.0, order: 4 })],
            100.0,
        );
        assert!(chain.warmup_samples() > 0, "test needs a real warm-up margin");
        // Visible window [4 s, 6 s]: sample_range → floor(400)..=ceil(600)+1 = 201 samples.
        let (i0, i1) = sample_range(100.0, n, 4.0, 6.0);
        let cache = src.decode_view(4.0, 6.0, 10_000, None, Some(&MontageSpec::Average.compile(&src.names)),
                                    Some(&chain), None);
        assert_eq!(cache.timestamps.len(), i1 - i0, "warm-up margin leaked into the output");
        assert!(cache.traces().all(|t| t.len() == i1 - i0));
    }
}

/// Timestamps matching an envelope/raw decode produced with `raw_per_bin`.
/// Envelope emits two equal-time points (min then max) per bin at the bin
/// centre; raw emits one point per sample.
pub fn view_timestamps(
    t_base: f64,
    inv_sf: f64,
    n_raw: usize,
    raw_per_bin: usize,
    envelope: bool,
) -> Vec<f64> {
    if envelope {
        let n_full = n_raw / raw_per_bin;
        let rem    = n_raw - n_full * raw_per_bin;
        let mut ts = Vec::with_capacity((n_full + (rem > 0) as usize) * 2);
        for b in 0..n_full {
            let c = t_base + (b as f64 * raw_per_bin as f64
                + (raw_per_bin as f64 - 1.0) * 0.5) * inv_sf;
            ts.push(c); ts.push(c);
        }
        if rem > 0 {
            let c = t_base + (n_full as f64 * raw_per_bin as f64
                + (rem as f64 - 1.0) * 0.5) * inv_sf;
            ts.push(c); ts.push(c);
        }
        ts
    } else {
        (0..n_raw).map(|i| t_base + i as f64 * inv_sf).collect()
    }
}

#[cfg(test)]
mod valid_tests {
    use super::*;

    /// An envelope point summarises a whole bin, so a single dropped sample invalidates
    /// the min/max pair it contributed to — and the output lines up with
    /// `view_timestamps` (two points per bin).
    #[test]
    fn one_dropped_sample_taints_its_bin() {
        // 6 samples, 2 per bin → 3 bins.  The drop sits in the middle bin.
        let raw = [true, true, true, false, true, true];
        assert_eq!(view_valid(&raw, 2, true), vec![true, true, false, false, true, true]);
        // Same shape as the timestamps for that decode.
        assert_eq!(view_valid(&raw, 2, true).len(), view_timestamps(0.0, 1.0, 6, 2, true).len());
    }

    /// A ragged final bin (fewer than `raw_per_bin` samples) still reduces.
    #[test]
    fn ragged_final_bin_reduces() {
        let raw = [true, true, false];                       // bins: [t,t] and [f]
        assert_eq!(view_valid(&raw, 2, true), vec![true, true, false, false]);
    }

    /// The raw (non-envelope) path is a straight pass-through, one point per sample.
    #[test]
    fn raw_path_passes_validity_through() {
        let raw = [true, false, true];
        assert_eq!(view_valid(&raw, 1, false), vec![true, false, true]);
    }
}

/// Reduce raw per-sample validity to the per-point validity of an envelope/raw decode
/// produced with `raw_per_bin` — the exact shape [`view_timestamps`] emits, so the two
/// line up index-for-index.
///
/// A bin is invalid if *any* raw sample in it is: an envelope point summarises the whole
/// bin, so one dropped sample taints the min/max pair it contributed to.  Erring toward
/// invalid is the safe direction — it breaks the trace over a partly-real bin rather
/// than drawing a min/max that a dropout helped produce.
pub fn view_valid(raw: &[bool], raw_per_bin: usize, envelope: bool) -> Vec<bool> {
    if !envelope {
        return raw.to_vec();
    }
    let step = raw_per_bin.max(1);
    let mut out = Vec::with_capacity(raw.len().div_ceil(step) * 2);
    let mut s = 0;
    while s < raw.len() {
        let e = (s + step).min(raw.len());
        let ok = raw[s..e].iter().all(|&v| v);
        out.push(ok); out.push(ok);  // min + max point of this bin
        s = e;
    }
    out
}

/// A [`SignalSource`] that is a **finite, fully-materialised recording** — a file on
/// disk or a completed in-RAM buffer — and so can be exported whole and report a
/// backing size.  A live/streaming source deliberately does *not* implement this
/// until it has spooled to disk; that split is what lets the decode path stay generic
/// over the streaming core while export/save require a finished recording.
pub trait FiniteSource: SignalSource {
    /// Read the whole signal at full resolution for export.  Expensive (loads every
    /// sample), so callers run it off the UI thread.
    fn export(&self) -> ExportData;

    /// Size of the backing file in bytes (0 for an in-RAM source).
    fn file_size(&self) -> u64;

    /// Recording timestamp (s) of sample 0 returned by [`export`](Self::export).
    /// Zero for files; non-zero for a live ring buffer whose oldest samples have aged out.
    fn export_offset_s(&self) -> f64 { 0.0 }

    /// Number of samples [`export`](Self::export) would return right now.
    /// Equal to [`SignalSource::n_samples`] for files; bounded by ring capacity for live sources.
    fn export_n_samples(&self) -> usize { self.n_samples() }
}

/// Per-channel signal data for export, in the source's native physical unit.
pub struct ExportChannel {
    pub name:    String,
    /// Physical dimension as written ("uV", "V", …).  Empty when the source declares none.
    pub unit:    String,
    /// What the channel *is*.  Carried because a writer has to record it and cannot recover
    /// it: "Fp1" and "µV" do not, between them, say EEG — [`ChannelKind::infer`] needs a type
    /// hint, and this is where the source's own answer survives the trip.  BDF projects it
    /// into [`bdf`](Self::bdf)'s range; XDF writes it as the channel's `<type>`.
    pub kind:    crate::signal::ChannelKind,
    /// Full-resolution samples in `unit`.
    pub samples: Vec<f32>,
    /// BDF digital-encoding parameters, for a faithful header on BDF re-encode.
    /// `None` for sources that carry no BDF encoding (XDF, live).
    pub bdf:     Option<BdfEncoding>,
}

/// The digital↔physical mapping a BDF channel was stored with.  Re-encoding to
/// the same grid keeps the round-trip within ~1 LSB (≈ nV at 24-bit).
#[derive(Clone, Copy)]
pub struct BdfEncoding {
    pub phys_min: f64,
    pub phys_max: f64,
    pub dig_min:  i32,
    pub dig_max:  i32,
}

/// A whole document's signal + timing, gathered at full resolution for writing.
/// Editing layers (channel set, crop, annotations) are applied on top before the
/// writer serialises it; see `writer`.
pub struct ExportData {
    pub channels:           Vec<ExportChannel>,
    pub sfreq:              f32,
    /// BDF samples-per-record (record granularity); 0/none for sources without records.
    pub samples_per_record: usize,
    pub record_duration_s:  f64,
    /// Recording start as "YYYY-MM-DD HH:MM:SS", if known.
    pub start:              Option<String>,
    /// Samples per channel.
    pub n_samples:          usize,
}

/// The model-input normalization mode.  The enum and its arithmetic live in the pure
/// [`crate::dsp::normalize`] layer, because `infer::tensorize` needs exactly the same
/// transform under exactly the same name and must not depend on `io`; re-exported here
/// so every existing `io::Normalize` path keeps resolving.
pub use crate::dsp::Normalize;

/// Choose a clean BDF `(samples_per_record, record_duration_s)` pair near ~1 s
/// whose ratio equals `sfreq` without 8-char header truncation drift.
pub fn bdf_record_geometry(sfreq: f64) -> (usize, f64) {
    if !(sfreq.is_finite() && sfreq > 0.0) {
        return (1, 1.0);
    }
    let rounded = sfreq.round();
    if (sfreq - rounded).abs() < 1e-6 && rounded >= 1.0 && rounded <= 1e7 {
        return (rounded as usize, 1.0);
    }
    for d in [1usize, 2, 4, 5, 8, 10, 20] {
        let n = (sfreq * d as f64).round();
        if n >= 1.0 && n <= 1_000_000.0 && (sfreq * d as f64 - n).abs() < 1e-6 {
            return (n as usize, d as f64);
        }
    }
    let n_per = sfreq.round().max(1.0) as usize;
    (n_per, n_per as f64 / sfreq)
}

impl ExportData {
    /// Apply a channel projection `(source_index, display_name)` — selecting,
    /// reordering, and renaming channels — by moving channels into the new order
    /// (no sample copies).  Each source index is used at most once.
    pub fn project_channels(mut self, proj: &[(usize, String)]) -> Self {
        let mut slots: Vec<Option<ExportChannel>> =
            self.channels.into_iter().map(Some).collect();
        let mut out = Vec::with_capacity(proj.len());
        for (src, name) in proj {
            if let Some(mut ch) = slots.get_mut(*src).and_then(Option::take) {
                ch.name = name.clone();
                out.push(ch);
            }
        }
        self.channels = out;
        self
    }

    /// A copy keeping only `regions` (each `(start_s, end_s)`), concatenated in
    /// the given order on every channel.  Borrows `self` so the full-resolution
    /// data can be reused to produce several different crops (e.g. one per
    /// region).  Returns a clone of `self` when `regions` is empty.
    pub fn with_regions(&self, regions: &[(f64, f64)]) -> ExportData {
        if regions.is_empty() {
            return self.clone_meta(self.channels.iter().map(|c| c.samples.clone()).collect(),
                                   self.n_samples);
        }
        let sf = self.sfreq as f64;
        let spans: Vec<(usize, usize)> = regions.iter().map(|&(s, e)| {
            let i0 = ((s * sf).round() as usize).min(self.n_samples);
            let i1 = ((e * sf).round() as usize).clamp(i0, self.n_samples);
            (i0, i1)
        }).collect();
        let total: usize = spans.iter().map(|(a, b)| b - a).sum();
        let channels: Vec<Vec<f32>> = self.channels.iter().map(|ch| {
            let mut out = Vec::with_capacity(total);
            for &(a, b) in &spans {
                if let Some(seg) = ch.samples.get(a..b) { out.extend_from_slice(seg); }
            }
            out
        }).collect();
        self.clone_meta(channels, total)
    }

    /// Re-derive the channels from a compiled montage (each output is a weighted
    /// sum of source channels).  Replaces `self.channels` with the derived set,
    /// in montage order with montage names.  For BDF sources each derived channel
    /// gets a fresh digital encoding sized to bound its value range (so the
    /// re-quantised samples never clip); unencoded sources stay that way.
    pub fn apply_montage(&mut self, channels: &[crate::montage::MontageChannel]) {
        let n = self.n_samples;
        let derived: Vec<ExportChannel> = channels.iter().map(|mc| {
            let mut acc = vec![0.0f64; n];
            for &(si, w) in &mc.terms {
                if let Some(src) = self.channels.get(si) {
                    for (a, &x) in acc.iter_mut().zip(src.samples.iter()) {
                        *a += w * x as f64;
                    }
                }
            }
            let samples: Vec<f32> = acc.into_iter().map(|v| v as f32).collect();
            // Inherit physical unit and modality from the dominant source term (first term
            // wins ties, so bipolar `a - b` inherits `a`) so pass-through non-EEG channels
            // (SaO2 %, ECG mV, Status) keep their own semantics rather than channel 0's.
            let dom = mc.terms.iter()
                .fold(None::<(usize, f64)>, |best, &(si, w)| match best {
                    Some((_, bw)) if w.abs() <= bw.abs() => best,
                    _ => Some((si, w)),
                })
                .and_then(|(si, _)| self.channels.get(si))
                .or_else(|| self.channels.first());
            let unit = dom.map(|c| c.unit.clone()).unwrap_or_default();
            let kind = dom.map(|c| c.kind).unwrap_or_default();
            ExportChannel {
                name: mc.name.clone(),
                unit,
                kind,
                samples,
                bdf:  montage_encoding(mc, &self.channels),
            }
        }).collect();
        self.channels = derived;
    }

    /// Stamp `"uV/m2"` (ASCII-safe for BDF/EDF 8-byte dimension fields) on channels
    /// actually transformed by spherical-spline CSD (`mc.terms.len() >= 4`), leaving
    /// pass-through non-EEG or unpositioned channels in their native physical units.
    pub fn stamp_csd_units(&mut self, montage: &[crate::montage::MontageChannel]) {
        for (ch, mc) in self.channels.iter_mut().zip(montage) {
            if mc.terms.len() >= 4 {
                ch.unit = "uV/m2".to_string();
            }
        }
    }

    /// Zero-phase filter every channel in place over the full signal.  Run
    /// before cropping so filtering never crosses a crop seam.  No-op for an
    /// empty chain.
    pub fn apply_filter(&mut self, chain: &crate::dsp::FilterChain) {
        use rayon::prelude::*;
        if chain.is_empty() {
            return;
        }
        self.channels.par_iter_mut().enumerate().for_each(|(idx, ch)| {
            if !chain.should_filter(idx) {
                return;
            }
            let mut buf: Vec<f64> = ch.samples.iter().map(|&v| v as f64).collect();
            chain.apply_zero_phase_ch(idx, &mut buf);
            for (dst, v) in ch.samples.iter_mut().zip(buf) {
                *dst = v as f32;
            }
            // Filtering can overshoot original physical bounds and should upgrade
            // 16-bit EDF sources to full 24-bit on BDF export.
            ch.bdf = None;
        });
    }

    /// Per-channel DC offset / linear detrending over the full signal, optionally
    /// restricted by `mask` (`None` = every channel).
    pub fn detrend(&mut self, mode: crate::dsp::DetrendMode, mask: Option<&[bool]>) {
        use rayon::prelude::*;
        if !mode.is_on() {
            return;
        }
        self.channels.par_iter_mut().enumerate().for_each(|(idx, ch)| {
            if mask.is_some_and(|m| !m.get(idx).copied().unwrap_or(true)) {
                return;
            }
            crate::dsp::detrend::apply(&mut ch.samples, mode);
            // Reclaim dynamic range after removing large DC offsets.
            ch.bdf = None;
        });
    }

    /// Multiply each channel `i` by `scales[i]` (polarity flip or unit scaling),
    /// rescaling any BDF digital encoding bounds so re-quantising never clips.
    pub fn scale_channels(&mut self, scales: &[f64]) {
        for (ch, &factor) in self.channels.iter_mut().zip(scales) {
            if !factor.is_finite() || (factor - 1.0).abs() <= 1e-12 {
                continue;
            }
            let f32_fac = factor as f32;
            for v in &mut ch.samples {
                *v *= f32_fac;
            }
            if let Some(b) = &mut ch.bdf {
                let p0 = b.phys_min * factor;
                let p1 = b.phys_max * factor;
                b.phys_min = p0.min(p1);
                b.phys_max = p0.max(p1);
            }
        }
    }

    /// Resample every channel to `fs_out` Hz (polyphase FIR, zero-phase — see
    /// `dsp::resample`), updating the sample rate, sample count, and — for BDF —
    /// the samples-per-record so each record keeps its original wall-clock
    /// duration.  No-op when `fs_out` already matches (or either rate is
    /// non-positive).  Run *before* cropping so resampling never crosses a crop
    /// seam, and after any filter so the anti-alias low-pass composes correctly.
    pub fn resample(&mut self, fs_out: f32) {
        use rayon::prelude::*;
        let fs_in = self.sfreq as f64;
        let fs_out64 = fs_out as f64;
        if fs_out <= 0.0 || fs_in <= 0.0 || (fs_in - fs_out64).abs() < 1e-6 {
            return;
        }
        // Demean in f64 before zero-padded polyphase FIR resampling and restore the
        // mean afterward so large raw DC offsets (~50 mV BioSemi) do not cause
        // boundary-ringing transients.
        self.channels.par_iter_mut().for_each(|ch| {
            if ch.samples.is_empty() {
                return;
            }
            let mut sum = 0.0_f64;
            let mut count = 0usize;
            for &v in &ch.samples {
                if v.is_finite() {
                    sum += v as f64;
                    count += 1;
                }
            }
            let mean = if count > 0 { sum / count as f64 } else { 0.0 };
            let x: Vec<f64> = ch.samples.iter().map(|&v| v as f64 - mean).collect();
            let y = crate::dsp::resample(&x, fs_in, fs_out64);
            ch.samples = y.into_iter().map(|v| (v + mean) as f32).collect();
            ch.bdf = None;
        });
        // Keep the source BDF record duration only when `rec_dur * fs_out` is an
        // exact integer; otherwise choose an exact ~1 s geometry so BDF export
        // never introduces silent sample-rate drift (e.g. 0.125 s × 250 Hz = 31.25).
        let rec_dur = if self.record_duration_s > 0.0 {
            self.record_duration_s
        } else if self.samples_per_record > 0 {
            self.samples_per_record as f64 / fs_in
        } else {
            0.0
        };
        let exact_per = rec_dur * fs_out64;
        if rec_dur > 0.0
            && exact_per >= 1.0
            && (exact_per - exact_per.round()).abs() < 1e-6
        {
            self.record_duration_s = rec_dur;
            self.samples_per_record = exact_per.round() as usize;
        } else {
            let (n_per, dur) = bdf_record_geometry(fs_out64);
            self.samples_per_record = n_per;
            self.record_duration_s = dur;
        }
        self.sfreq = fs_out;
        self.n_samples = self.channels.first().map_or(0, |c| c.samples.len());
    }

    /// Robust per-channel normalisation — [`dsp::normalize::robust`](crate::dsp::normalize::robust)
    /// over every channel, plus the metadata half only an export cares about.
    pub fn normalize_robust(&mut self, clamp: f32) {
        self.normalize_masked(Normalize::Robust, Some(clamp), None);
    }

    /// Per-channel z-score normalisation — [`dsp::normalize::zscore`](crate::dsp::normalize::zscore)
    /// over every channel, plus the export metadata rewrite.
    pub fn normalize_zscore(&mut self, clamp: f32) {
        self.normalize_masked(Normalize::ZScore, Some(clamp), None);
    }

    /// Run per-channel normalisation on unmasked channels in parallel, optionally
    /// clamping to `[-c, c]` (when `clamp` is `Some(c)` with `c > 0`) and re-stamping
    /// unit/BDF encoding only on normalised channels so auxiliary/trigger channels stay intact.
    pub fn normalize_masked(&mut self, mode: Normalize, clamp: Option<f32>, mask: Option<&[bool]>) {
        use rayon::prelude::*;
        let f: fn(&mut [f32], f32) = match mode {
            Normalize::Off    => return,
            Normalize::Robust => crate::dsp::normalize::robust,
            Normalize::ZScore => crate::dsp::normalize::zscore,
        };
        let clamp_arg = clamp.filter(|c| c.is_finite() && *c > 0.0).unwrap_or(f32::INFINITY);
        self.channels.par_iter_mut().enumerate().for_each(|(idx, ch)| {
            if ch.samples.is_empty() || mask.is_some_and(|m| !m.get(idx).copied().unwrap_or(true)) {
                return;
            }
            f(&mut ch.samples, clamp_arg);
            let bound = if clamp_arg.is_finite() {
                clamp_arg as f64
            } else {
                ch.samples.iter()
                    .filter(|v| v.is_finite())
                    .fold(0.0_f64, |m, &v| m.max((v as f64).abs()))
                    .max(1.0)
            };
            ch.unit = String::new();
            // Always use the full 24-bit signed digital range so normalized 16-bit
            // EDF channels don't throw away 8 bits of resolution in BDF exports.
            ch.bdf = Some(BdfEncoding {
                phys_min: -bound, phys_max: bound, dig_min: -8_388_608, dig_max: 8_388_607,
            });
        });
    }

    /// Apply the selected [`Normalize`] mode to every channel (a no-op for [`Normalize::Off`]).
    pub fn normalize(&mut self, mode: Normalize, clamp: f32) {
        self.normalize_masked(mode, Some(clamp), None);
    }

    /// Rebuild an `ExportData` with new per-channel samples but this one's
    /// channel metadata and timing.
    fn clone_meta(&self, samples: Vec<Vec<f32>>, n_samples: usize) -> ExportData {
        let channels = self.channels.iter().zip(samples)
            .map(|(c, s)| ExportChannel {
                name: c.name.clone(), unit: c.unit.clone(), kind: c.kind, samples: s, bdf: c.bdf,
            })
            .collect();
        ExportData {
            channels,
            sfreq: self.sfreq,
            samples_per_record: self.samples_per_record,
            record_duration_s: self.record_duration_s,
            start: self.start.clone(),
            n_samples,
        }
    }
}

/// A safe digital encoding for a montage-derived BDF channel.  The derived value
/// is `Σ wⱼ·sourceⱼ`, so `|derived| ≤ Σ |wⱼ|·max(|phys_min|,|phys_max|)` of its
/// source channels — use that symmetric bound so re-quantising never clips.
/// Returns `None` if any referenced source channel lacks a BDF encoding (XDF, live) or
/// the channel is flat (no terms), in which case the writer's default applies.
fn montage_encoding(
    mc:     &crate::montage::MontageChannel,
    source: &[ExportChannel],
) -> Option<BdfEncoding> {
    let mut bound = 0.0_f64;
    let mut dig: Option<(i32, i32)> = None;
    for &(si, w) in &mc.terms {
        let b = source.get(si)?.bdf?;
        bound += w.abs() * b.phys_min.abs().max(b.phys_max.abs());
        dig.get_or_insert((b.dig_min, b.dig_max));
    }
    let (mut dig_min, mut dig_max) = dig?;
    let is_passthrough = mc.terms.len() == 1 && (mc.terms[0].1 - 1.0).abs() <= 1e-12;
    if !is_passthrough {
        // Derived/re-referenced channels upgrade to full 24-bit digital resolution.
        dig_min = -8_388_608;
        dig_max =  8_388_607;
    }
    let bound = if bound > 0.0 { bound } else { 1.0 };
    Some(BdfEncoding { phys_min: -bound, phys_max: bound, dig_min, dig_max })
}

#[cfg(test)]
mod export_filter_tests {
    use super::*;
    use crate::dsp::{FilterChain, FilterKind, FilterSpec};

    fn data_with(samples: Vec<f32>) -> ExportData {
        let n = samples.len();
        ExportData {
            channels: vec![ExportChannel {
                name: "ch".into(), unit: "uV".into(), kind: Default::default(), samples, bdf: None,
            }],
            sfreq: 256.0,
            samples_per_record: 0,
            record_duration_s: 0.0,
            start: None,
            n_samples: n,
        }
    }

    /// `apply_filter` zero-phase-filters every channel: a DC signal collapses to
    /// ~0 in the interior after a high-pass.
    #[test]
    fn apply_filter_high_pass_removes_dc() {
        let chain = FilterChain::design(
            &[FilterSpec::new(FilterKind::HighPass { cutoff_hz: 1.0, order: 4 })],
            256.0,
        );
        let n = 4096;
        let mut data = data_with(vec![7.0; n]);
        data.apply_filter(&chain);
        assert!(data.channels[0].samples[n / 2].abs() < 0.05,
            "interior DC not removed: {}", data.channels[0].samples[n / 2]);
    }

    /// An empty chain leaves the samples untouched.
    #[test]
    fn apply_filter_empty_is_noop() {
        let chain = FilterChain::design(&[], 256.0);
        let mut data = data_with(vec![7.0; 256]);
        data.apply_filter(&chain);
        assert!(data.channels[0].samples.iter().all(|&v| v == 7.0));
    }

    fn export_channel(name: &str, samples: Vec<f32>, bdf: Option<BdfEncoding>) -> ExportChannel {
        ExportChannel { name: name.into(), unit: "uV".into(), kind: Default::default(), samples, bdf }
    }

    /// **The rule `Document::dry_channels` mirrors.**  A montage names its own channels and
    /// gives each one the *dominant source term's* kind (first term wins ties, so `a-b`
    /// inherits `a`'s kind and `b-a` inherits `b`'s kind).
    #[test]
    fn montage_names_its_channels_and_inherits_dominant_term_kind() {
        use crate::montage::MontageChannel;
        let mut data = ExportData {
            channels: vec![
                ExportChannel { name: "a".into(), unit: "uV".into(),
                                kind: crate::signal::ChannelKind::Ecg,
                                samples: vec![1.0, 1.0], bdf: None },
                export_channel("b", vec![2.0, 2.0], None),
            ],
            sfreq: 256.0, samples_per_record: 0, record_duration_s: 0.0,
            start: None, n_samples: 2,
        };
        data.apply_montage(&[
            MontageChannel { name: "a-b".into(), terms: vec![(0, 1.0), (1, -1.0)] },
            MontageChannel { name: "b-a".into(), terms: vec![(1, 1.0), (0, -1.0)] },
        ]);

        assert_eq!(data.channels.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(),
                   vec!["a-b", "b-a"], "names come from the montage plan");
        assert_eq!(data.channels[0].kind, crate::signal::ChannelKind::Ecg,
                   "a-b inherits dominant/first term a's kind");
        assert_eq!(data.channels[1].kind, crate::signal::ChannelKind::Eeg,
                   "b-a inherits dominant/first term b's kind");
        assert_eq!(data.n_samples, 2, "a montage is channel-only; the length is untouched");
    }

    /// `apply_montage` re-derives channels in the export pipeline (CAR: each
    /// channel minus the mean of all), matching the decode path.
    #[test]
    fn apply_montage_average_in_export() {
        use crate::montage::MontageSpec;
        let mut data = ExportData {
            channels: vec![
                export_channel("a", vec![1.0, 1.0], None),
                export_channel("b", vec![2.0, 2.0], None),
                export_channel("c", vec![3.0, 3.0], None),
            ],
            sfreq: 256.0, samples_per_record: 0, record_duration_s: 0.0,
            start: None, n_samples: 2,
        };
        let m = MontageSpec::Average.compile(&["a".into(), "b".into(), "c".into()]);
        data.apply_montage(&m);

        assert_eq!(data.channels.len(), 3);
        // mean = 2 ⇒ derived −1, 0, +1.
        assert!((data.channels[0].samples[0] - (-1.0)).abs() < 1e-6);
        assert!((data.channels[1].samples[0] - 0.0).abs()    < 1e-6);
        assert!((data.channels[2].samples[0] - 1.0).abs()    < 1e-6);
    }

    #[test]
    fn apply_montage_preserves_multimodal_units_and_kinds() {
        use crate::montage::MontageSpec;
        use crate::signal::ChannelKind;
        let mut data = ExportData {
            channels: vec![
                ExportChannel { name: "F3".into(),   unit: "uV".into(), kind: ChannelKind::Eeg,  samples: vec![10.0, 20.0], bdf: None },
                ExportChannel { name: "C3".into(),   unit: "uV".into(), kind: ChannelKind::Eeg,  samples: vec![30.0, 40.0], bdf: None },
                ExportChannel { name: "SaO2".into(), unit: "%".into(),  kind: ChannelKind::Spo2, samples: vec![98.0, 97.0], bdf: None },
                ExportChannel { name: "ECG".into(),  unit: "mV".into(), kind: ChannelKind::Ecg,  samples: vec![ 1.2,  1.5], bdf: None },
            ],
            sfreq: 200.0, samples_per_record: 0, record_duration_s: 0.0, start: None, n_samples: 2,
        };
        let nm: Vec<String> = data.channels.iter().map(|c| c.name.clone()).collect();
        let elig = [true, true, false, false];
        let m = MontageSpec::Average.compile_refs(&nm, Some(&elig));
        data.apply_montage(&m);

        assert_eq!(data.channels[0].unit, "uV");
        assert_eq!(data.channels[0].kind, ChannelKind::Eeg);
        assert_eq!(data.channels[2].unit, "%");
        assert_eq!(data.channels[2].kind, ChannelKind::Spo2);
        assert_eq!(data.channels[2].samples, vec![98.0, 97.0]);
        assert_eq!(data.channels[3].unit, "mV");
        assert_eq!(data.channels[3].kind, ChannelKind::Ecg);
        assert_eq!(data.channels[3].samples, vec![1.2, 1.5]);
    }

    /// `resample` updates the rate, sample count, and BDF record granularity,
    /// keeping each record's wall-clock duration constant.
    #[test]
    fn resample_updates_rate_and_record_metadata() {
        // 256 Hz, 1 s records (256 samples/record), 4 records = 1024 samples.
        let mut data = ExportData {
            channels: vec![export_channel("a", (0..1024).map(|i| (i % 7) as f32).collect(), None)],
            sfreq: 256.0, samples_per_record: 256, record_duration_s: 1.0,
            start: None, n_samples: 1024,
        };
        data.resample(128.0);
        assert_eq!(data.sfreq, 128.0);
        assert_eq!(data.n_samples, 512, "ceil(1024·1/2)");
        assert_eq!(data.channels[0].samples.len(), 512);
        // 1 s records now hold 128 samples; record duration is unchanged.
        assert_eq!(data.samples_per_record, 128);
        assert!((data.record_duration_s - 1.0).abs() < 1e-9);
    }

    /// `resample` to the same rate is a no-op.
    #[test]
    fn resample_same_rate_is_noop() {
        let mut data = data_with(vec![1.0, 2.0, 3.0, 4.0]);
        data.resample(256.0);
        assert_eq!(data.channels[0].samples, vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(data.n_samples, 4);
    }

    /// `normalize_robust` centres each channel on its median and scales by its
    /// IQR: a 0..=100 ramp (median 50, IQR 50) maps 50→0, 100→1, 0→−1.
    #[test]
    fn normalize_robust_centres_and_scales() {
        let ramp: Vec<f32> = (0..=100).map(|i| i as f32).collect();
        let mut data = data_with(ramp);
        data.normalize_robust(16.0);
        let s = &data.channels[0].samples;
        assert!(s[50].abs() < 1e-4, "median should map to 0: {}", s[50]);
        assert!((s[100] - 1.0).abs() < 1e-4, "Q3 edge: {}", s[100]);
        assert!((s[0] + 1.0).abs() < 1e-4, "Q1 edge: {}", s[0]);
    }

    /// `normalize_robust` clamps values beyond `±clamp` after scaling.
    #[test]
    fn normalize_robust_clamps_outliers() {
        // A tight cluster (median 0, IQR 1) plus a huge outlier that must clamp.
        let mut samples: Vec<f32> = (-2..=2).map(|i| i as f32).collect();
        samples.push(10_000.0);
        let mut data = data_with(samples);
        data.normalize_robust(16.0);
        let max = data.channels[0].samples.iter().cloned().fold(0.0f32, f32::max);
        assert!(max <= 16.0 + 1e-6, "outlier not clamped: {max}");
        assert!((max - 16.0).abs() < 1e-6, "outlier should hit the clamp: {max}");
    }

    /// `normalize_zscore` centres each channel on its mean and scales by its
    /// standard deviation: after the transform the samples have ~0 mean and ~1 std.
    #[test]
    fn normalize_zscore_standardises_channel() {
        // A ramp 0..100: mean 50; population std = sqrt(mean((i−50)²)).
        let ramp: Vec<f32> = (0..=100).map(|i| i as f32).collect();
        let mut data = data_with(ramp);
        data.normalize_zscore(16.0);
        let s = &data.channels[0].samples;
        let n = s.len() as f64;
        let mean = s.iter().map(|&v| v as f64).sum::<f64>() / n;
        let std  = (s.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n).sqrt();
        assert!(mean.abs() < 1e-4, "z-scored mean should be ~0: {mean}");
        assert!((std - 1.0).abs() < 1e-4, "z-scored std should be ~1: {std}");
        // The unit is cleared (unitless model input).
        assert_eq!(data.channels[0].unit, "");
    }

    /// A flat (zero-variance) channel z-scores to all-zeros rather than dividing by
    /// zero — the zero-variance-safety guarantee.
    #[test]
    fn normalize_zscore_flat_channel_is_safe() {
        let mut data = data_with(vec![7.0; 32]);
        data.normalize_zscore(16.0);
        assert!(data.channels[0].samples.iter().all(|&v| v.abs() < 1e-6),
                "flat channel must centre to 0, not divide by ~0");
    }

    /// `normalize_zscore` clamps standardised outliers to `±clamp`.
    #[test]
    fn normalize_zscore_clamps_outliers() {
        let mut samples: Vec<f32> = (-2..=2).map(|i| i as f32).collect();
        samples.push(10_000.0);
        let mut data = data_with(samples);
        data.normalize_zscore(16.0);
        let max = data.channels[0].samples.iter().cloned().fold(0.0f32, f32::max);
        assert!(max <= 16.0 + 1e-6, "outlier not clamped: {max}");
    }

    /// The mode dispatcher routes to each transform (and `Off` is a no-op).
    #[test]
    fn normalize_mode_dispatch() {
        let ramp: Vec<f32> = (0..=100).map(|i| i as f32).collect();
        let mut off = data_with(ramp.clone());
        off.normalize(Normalize::Off, 16.0);
        assert_eq!(off.channels[0].samples, ramp, "Off leaves samples untouched");

        let mut z = data_with(ramp.clone());
        z.normalize(Normalize::ZScore, 16.0);
        let mut z_direct = data_with(ramp);
        z_direct.normalize_zscore(16.0);
        assert_eq!(z.channels[0].samples, z_direct.channels[0].samples);
    }

    /// The legacy boolean a v1 recipe stored still deserialises (`true` → Robust,
    /// `false` → Off), while the modern string form round-trips.
    #[test]
    fn normalize_deserialises_from_legacy_bool_and_string() {
        assert_eq!(serde_json::from_str::<Normalize>("true").unwrap(),  Normalize::Robust);
        assert_eq!(serde_json::from_str::<Normalize>("false").unwrap(), Normalize::Off);
        assert_eq!(serde_json::from_str::<Normalize>("\"ZScore\"").unwrap(), Normalize::ZScore);
        // Round-trip through the modern (string) form.
        let json = serde_json::to_string(&Normalize::ZScore).unwrap();
        assert_eq!(serde_json::from_str::<Normalize>(&json).unwrap(), Normalize::ZScore);
    }

    /// A montage-derived BDF channel gets an encoding wide enough that its values
    /// never clip on re-quantisation (bound = Σ|w|·source amplitude).
    #[test]
    fn montage_encoding_bounds_difference() {
        use crate::montage::MontageSpec;
        let enc = BdfEncoding { phys_min: -100.0, phys_max: 100.0, dig_min: -8_388_608, dig_max: 8_388_607 };
        let mut data = ExportData {
            channels: vec![
                export_channel("a", vec![100.0], Some(enc)),
                export_channel("b", vec![-100.0], Some(enc)),
            ],
            sfreq: 256.0, samples_per_record: 0, record_duration_s: 0.0,
            start: None, n_samples: 1,
        };
        // Bipolar a−b = 200 (exceeds a single channel's ±100 range).
        let m = MontageSpec::Bipolar { pairs: vec![(0, 1)] }.compile(&["a".into(), "b".into()]);
        data.apply_montage(&m);

        let b = data.channels[0].bdf.expect("derived channel should carry an encoding");
        // bound = |1|·100 + |−1|·100 = 200 ⇒ encoding spans ±200, covering a−b = 200.
        assert!(b.phys_max >= 200.0 - 1e-9, "phys_max {} should cover 200", b.phys_max);
        assert!(b.phys_min <= -200.0 + 1e-9);
        assert!((data.channels[0].samples[0] - 200.0).abs() < 1e-4);
    }

    #[test]
    fn normalize_masked_unclamped_and_detrend_masked_respect_mask() {
        let mut eeg: Vec<f32> = (0..100).map(|i| 500.0 + i as f32).collect();
        eeg[99] = 50_000.0; // extreme spike (> 16 sigma when unclamped? actually z~9.9, let's push higher)
        let mut trig = vec![1024.0_f32; 100];
        trig[10] = 2048.0;
        let mut data = ExportData {
            channels: vec![
                export_channel("Fp1", eeg, None),
                export_channel("Status", trig.clone(), None),
            ],
            sfreq: 100.0, samples_per_record: 0, record_duration_s: 0.0,
            start: None, n_samples: 100,
        };
        data.detrend(crate::dsp::DetrendMode::Mean, Some(&[true, false]));
        assert_eq!(data.channels[1].samples, trig, "masked detrend must leave Status untouched");

        // Unclamped robust scaling: huge spike > 16 stays unclipped when clamp == None.
        data.normalize_masked(Normalize::Robust, None, Some(&[true, false]));
        assert_eq!(data.channels[1].samples, trig, "masked normalize must leave Status untouched");
        assert!(data.channels[0].samples[99] > 100.0, "unclamped robust must preserve spike > 16");
        assert!(data.channels[0].bdf.unwrap().phys_max >= data.channels[0].samples[99] as f64 - 1.0);
    }

    #[test]
    fn resample_preserves_large_dc_without_edge_ringing_and_exact_record_rate() {
        // Real BioSemi / EDF edge case: +50,000 µV DC offset and 0.125 s records (2048 Hz)
        // resampled to 250 Hz (0.125 * 250 = 31.25 is non-integer!).
        let n = 2048;
        let mut data = ExportData {
            channels: vec![ExportChannel {
                name: "Fp1".into(),
                unit: "uV".into(),
                kind: crate::signal::ChannelKind::Eeg,
                samples: vec![50_000.0_f32; n],
                bdf: Some(BdfEncoding {
                    phys_min: -262_144.0,
                    phys_max: 262_143.0,
                    dig_min: -8_388_608,
                    dig_max: 8_388_607,
                }),
            }],
            sfreq: 2048.0,
            samples_per_record: 256,
            record_duration_s: 0.125,
            start: None,
            n_samples: n,
        };
        data.resample(250.0);
        // Must switch to exact 250/1.0 geometry instead of rounding 31.25 → 31 (248 Hz drift).
        assert_eq!(data.samples_per_record, 250);
        assert!((data.record_duration_s - 1.0).abs() < 1e-9);
        assert!(data.channels[0].bdf.is_none());
        // Edge samples must stay flat at +50,000 µV (no zero-pad ringing transient).
        for &v in &data.channels[0].samples {
            assert!((v - 50_000.0).abs() < 1.0, "DC edge ringing detected: {v}");
        }
    }

    #[test]
    fn bdf_record_geometry_is_exact_for_integer_and_fractional_rates() {
        assert_eq!(bdf_record_geometry(256.0), (256, 1.0));
        assert_eq!(bdf_record_geometry(128.5), (257, 2.0));
        assert_eq!(bdf_record_geometry(250.25), (1001, 4.0));
        let (n, d) = bdf_record_geometry(128.333);
        assert_eq!(n, 128);
        assert!(((n as f64 / d) - 128.333).abs() < 1e-6);
    }
}
