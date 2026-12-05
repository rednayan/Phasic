//! Incremental envelope for the live sweep view — the "ring VBO" of the GPU plot plan, but
//! sited where the cost actually is.
//!
//! The ordinary decode re-reads and re-envelopes the *whole* visible window every frame.
//! For a file that is fine (it only happens on a pan/zoom), but a following live view
//! re-decodes every frame, and the work scales with `window × sfreq × channels`: at
//! 8 kHz × 64 ch over a 6 s window that is ~3 M samples enveloped per frame, 60 times a
//! second.  The samples themselves, though, do not change — only a few new ones arrive.
//!
//! The blocker to reusing the previous frame's work was that the decoder bins *relative
//! to the window start*, which slides every frame, so every bin boundary moves and no
//! point is stable.  This module bins on the **absolute sample index** instead — bin `b`
//! is always samples `[b·R, (b+1)·R)` — which makes a bin, once computed, permanent.
//! Each frame then only envelopes the handful of samples that actually arrived, and the
//! page is a ring of the last `P` bins (slot = `b % P`), exactly like a scope's trace
//! memory.  Materializing a `PlotCache` from that ring is an O(points) copy (~3 k), not
//! an O(window·sfreq) reduction (~3 M).
//!
//! A **filter** rides this incremental path too: each new bin's samples run through a
//! persistent per-channel [`FilterState`] (an online, forward-only causal filter — distinct
//! from the file path's zero-phase filtfilt) before the min/max, so a filtered live view stays
//! incremental and seam-free.  Only a **montage** (which reshapes the channel set) still falls
//! back to the ordinary per-frame decode.

use rayon::prelude::*;
use crate::io::SignalSource;
use crate::dsp::{FilterChain, FilterState};
use super::PlotCache;

/// A ring of globally-aligned envelope bins covering the live page.
pub struct SweepScope {
    /// Raw samples per bin (`R`).  Fixed while the config holds; a change rebuilds.
    r:        usize,
    /// Bins per page (`P`) — the ring's length.
    p:        usize,
    n_ch:     usize,
    sfreq:    f32,
    window_s: f64,
    /// Absolute index of the next bin to compute; every bin below it is already in the
    /// ring (or has aged out of it).
    next_bin: usize,
    /// Per-bin min / max, indexed `[ch * p + slot]`.
    lo:       Vec<f32>,
    hi:       Vec<f32>,
    /// Per-bin validity (a bin with any dropped sample is invalid), indexed by slot.
    valid:    Vec<bool>,
    /// Per-channel **causal** filter state, when a filter is active on the live view.  The state
    /// advances with the absolute sample index as bins complete, so the incremental envelope
    /// serves *filtered* samples seamlessly — an online (forward-only) filter, distinct from the
    /// zero-phase filtfilt the file/decode path uses.  Empty when no filter is active; rebuilt
    /// on any geometry change (which restarts the transient at the page's left edge).
    states:     Vec<FilterState>,
    /// Per-channel last valid sample value carried into the causal filter so zero-filled
    /// dropped-sample gaps hold the prior level instead of slamming a high-pass/band-pass
    /// filter with a full DC-offset step.
    last_valid: Vec<f64>,
}

impl SweepScope {
    pub fn new() -> Self {
        Self { r: 0, p: 0, n_ch: 0, sfreq: 0.0, window_s: 0.0, next_bin: 0,
               lo: Vec::new(), hi: Vec::new(), valid: Vec::new(), states: Vec::new(),
               last_valid: Vec::new() }
    }

    /// Bin width and page length for a window/point budget.  `R` is chosen so a page of
    /// `window_s` fills the point budget; `P` is how many such bins span the page.
    fn geometry(sfreq: f32, window_s: f64, target_points: usize) -> (usize, usize) {
        let win_samples = (window_s * sfreq as f64).ceil().max(1.0) as usize;
        let bins        = (target_points / 2).max(1);
        let r           = win_samples.div_ceil(bins).max(1);
        let p           = win_samples.div_ceil(r).max(1);
        (r, p)
    }

    /// Bring the ring up to date with `src`, computing only the bins that have newly
    /// completed.  A change of geometry (window, rate, channel count, or the point
    /// budget after a resize) invalidates every bin, so the ring is rebuilt from the
    /// source's retained history.
    ///
    /// Returns `false` when there is nothing to show yet (no complete bin).
    pub fn update<S: SignalSource + ?Sized>(
        &mut self,
        src:           &S,
        window_s:      f64,
        target_points: usize,
        filter:        Option<&FilterChain>,
    ) -> bool {
        self.update_to(src, window_s, target_points, src.n_samples(), filter)
    }

    /// Like [`update`](Self::update) but envelopes only up to absolute sample `n_samples`
    /// (≤ the source's own length) rather than the whole source.  Lets a raw "ghost" scope
    /// track the *cleaned* edge exactly — capped to the cleaned length, both scopes bin the
    /// same range, so their pages share bins/timestamps and overlay pixel-for-pixel despite
    /// the cleaned trace lagging the raw head by the ASR delay.
    pub fn update_to<S: SignalSource + ?Sized>(
        &mut self,
        src:           &S,
        window_s:      f64,
        target_points: usize,
        n_samples:     usize,
        filter:        Option<&FilterChain>,
    ) -> bool {
        let sfreq = src.sfreq();
        let n_ch  = src.channel_names().len();
        if sfreq <= 0.0 || n_ch == 0 {
            return false;
        }
        let (r, p) = Self::geometry(sfreq, window_s, target_points);

        // Geometry change → every bin boundary moved; start over.  `next_bin` rewinds to
        // the oldest bin still on the page so the rebuild refills it from the ring.
        let stale = r != self.r || p != self.p || n_ch != self.n_ch
                 || sfreq != self.sfreq || window_s != self.window_s;
        if stale {
            self.r = r; self.p = p; self.n_ch = n_ch;
            self.sfreq = sfreq; self.window_s = window_s;
            self.lo    = vec![0.0; n_ch * p];
            self.hi    = vec![0.0; n_ch * p];
            self.valid = vec![false; p];
            let complete = n_samples / r;
            self.next_bin = complete.saturating_sub(p);
            // Fresh per-channel filter state for the rebuilt page (transient restarts here).
            self.states = match filter {
                Some(c) => (0..n_ch).map(|_| c.stream_state()).collect(),
                None    => Vec::new(),
            };
            self.last_valid = vec![f64::NAN; n_ch];
        }
        // A filter toggled on without a geometry change still needs states to exist.
        if filter.is_some() && self.states.len() != n_ch {
            self.states = (0..n_ch).map(|_| filter.unwrap().stream_state()).collect();
            self.last_valid = vec![f64::NAN; n_ch];
        }

        // Only *complete* bins are committed: a partial trailing bin would have to be
        // recomputed as it fills, which is exactly the redundant work being avoided.  The
        // head therefore lags by < R samples — sub-pixel, since R is chosen as ~1 bin per
        // pixel column.
        let complete = n_samples / r;
        // Never compute more than a page's worth (a long stall must not replay history).
        let first = self.next_bin.max(complete.saturating_sub(p));
        if complete <= first {
            return self.next_bin > 0;
        }

        #[cfg(feature = "dev-profiler")]
        let scope_t0 = std::time::Instant::now();

        // One read for the whole new span (the padded ring makes this a contiguous copy),
        // then reduce it bin by bin.
        let (i0, i1) = (first * r, complete * r);
        let mut raw = src.read_raw(i0, i1);
        let valid   = src.sample_valid(i0, i1);

        // Online causal filter: push each channel's newly-read samples through its persistent
        // state before enveloping.  The span `[i0, i1)` is contiguous and never re-read (bins are
        // computed once, forward), so the state advances exactly with the absolute sample index —
        // seamless block-to-block (proved by `dsp::tests::streaming_filter_carries_state`).  Only
        // the raw path is filtered here; a montage still routes through the per-frame decode.
        if let Some(chain) = filter {
            if self.last_valid.len() != n_ch {
                self.last_valid = vec![f64::NAN; n_ch];
            }
            let valid_slice = valid.as_deref();
            raw.par_iter_mut()
                .zip(self.states.par_iter_mut())
                .zip(self.last_valid.par_iter_mut())
                .enumerate()
                .for_each(|(ch, ((row, st), last_v))| {
                    if !chain.should_filter(ch) {
                        return;
                    }
                    let mut buf: Vec<f64> = row.iter().map(|&v| v as f64).collect();
                    if let Some(v) = valid_slice {
                        let mut hold = *last_v;
                        if !hold.is_finite() {
                            hold = buf.iter().enumerate()
                                .find(|&(k, &x)| v.get(k).copied().unwrap_or(true) && x.is_finite())
                                .map(|(_, &x)| x)
                                .unwrap_or(0.0);
                        }
                        for (k, sample) in buf.iter_mut().enumerate() {
                            if v.get(k).copied().unwrap_or(true) && sample.is_finite() {
                                hold = *sample;
                            } else {
                                *sample = hold;
                            }
                        }
                        *last_v = hold;
                    } else if let Some(&tail) = buf.last().filter(|x| x.is_finite()) {
                        *last_v = tail;
                    }
                    st.process(chain, &mut buf);
                    for (dst, &v) in row.iter_mut().zip(&buf) { *dst = v as f32; }
                });
        }

        for b in first..complete {
            let slot = b % p;
            let off  = (b - first) * r;
            for ch in 0..n_ch {
                let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
                let (mut lo_at, mut hi_at) = (0usize, 0usize);
                if let Some(src_ch) = raw.get(ch) {
                    for (k, &v) in src_ch[off..(off + r).min(src_ch.len())].iter().enumerate() {
                        if v < lo { lo = v; lo_at = k; }
                        if v > hi { hi = v; hi_at = k; }
                    }
                }
                if !lo.is_finite() { lo = 0.0; hi = 0.0; }
                // Stored in the order the extremes occurred (`lo` slot = first, `hi` = second),
                // so the materialized polyline follows the waveform — see `data::in_time_order`.
                let (a, b) = crate::data::in_time_order(lo, lo_at, hi, hi_at);
                self.lo[ch * p + slot] = a;
                self.hi[ch * p + slot] = b;
            }
            // A bin is valid only if every raw sample in it is (one dropped sample taints
            // the min/max it helped produce — the same rule as `io::view_valid`).
            self.valid[slot] = valid.as_ref()
                .is_none_or(|v| v[off..(off + r).min(v.len())].iter().all(|&ok| ok));
        }
        self.next_bin = complete;
        #[cfg(feature = "dev-profiler")]
        crate::profiler::SCOPE_NS.fetch_add(
            scope_t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        self.next_bin > 0
    }

    /// Materialize the page as an ordinary `PlotCache` — ascending in time, min/max pair
    /// per bin, exactly the shape the normal decode produces, so `ui::plot` and every
    /// analysis consumer stay unchanged.  An O(points) copy of the already-computed bins,
    /// not a reduction over the raw window.
    ///
    /// This was long commented as "the cheap part".  It is not: at 256 ch it measured
    /// **4.4 ms/frame** — the largest single cost in the live frame, and ~150× the
    /// incremental `update` above it (0.03 ms).  `update` is cheap; everything below it
    /// still touches the whole page every frame.  Do not trust that intuition here
    /// without a number — see the gather loop's comment for what the 4.4 ms actually was.
    pub fn materialize(
        &self,
        names:            &[String],
        duration_s:       f64,
        fixed_row_height: Option<f64>,
    ) -> PlotCache {
        #[cfg(feature = "dev-profiler")]
        let mat_t0 = std::time::Instant::now();

        let (r, p) = (self.r, self.p);
        let count  = self.next_bin.min(p);              // bins actually on the page
        let first  = self.next_bin - count;             // oldest bin still held
        let inv_sf = 1.0 / self.sfreq as f64;

        let mut timestamps = Vec::with_capacity(count * 2);
        let mut valid      = Vec::with_capacity(count * 2);
        let mut any_gap    = false;
        for j in 0..count {
            let b    = first + j;
            let slot = b % p;
            // Bin centre, matching `io::view_timestamps`.
            let t = (b * r) as f64 * inv_sf + (r as f64 - 1.0) * 0.5 * inv_sf;
            timestamps.push(t); timestamps.push(t);     // the min point and the max point
            let ok = self.valid[slot];
            any_gap |= !ok;
            valid.push(ok); valid.push(ok);
        }

        // Straight from the ring into the cache's flat buffer: same width (both f32), same
        // channel-major layout, one allocation for the lot.  This runs every frame while
        // following a live stream, so it is deliberately a copy and nothing else.
        //
        // Two things this loop must not do, both measured at 256 ch (see below).  The slot
        // walk is `(first + j) % p`, but `p` is not a constant, so that is a *hardware
        // integer divide per point* — and it does not depend on `ch`, so it was also being
        // recomputed identically for every channel.  The ring wraps at most once across the
        // page, so walking it with an increment-and-wrap costs a predictable branch instead.
        // And the channels are independent, so the gather goes wide over the flat buffer's
        // own chunks — the same shape `assemble_cache` already uses.
        let n_points = count * 2;
        let mut samples = vec![0.0f32; self.n_ch * n_points];
        // `max(1)`: `par_chunks_mut(0)` panics, and a zero-width page legitimately has
        // `n_points == 0` — the buffer is then empty, so this yields no chunks either way.
        samples.par_chunks_mut(n_points.max(1)).enumerate().for_each(|(ch, dst)| {
            let mut slot = first % p;
            for j in 0..count {
                dst[j * 2]     = self.lo[ch * p + slot];
                dst[j * 2 + 1] = self.hi[ch * p + slot];
                slot += 1;
                if slot == p { slot = 0; }
            }
        });

        let mut cache = super::assemble_cache(
            names, timestamps, samples, n_points, self.sfreq, duration_s, fixed_row_height);
        // Empty = all valid; only pay for the flags when something actually dropped.
        if any_gap {
            cache.valid = valid;
        }
        #[cfg(feature = "dev-profiler")]
        crate::profiler::MATERIALIZE_NS.fetch_add(
            mat_t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        cache
    }
}

impl Default for SweepScope {
    fn default() -> Self { Self::new() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::live::{LiveRing, LiveSource};
    use std::sync::{Arc, Mutex};

    /// A source of `n` ramp samples at 10 Hz, one channel.
    fn source(n: usize) -> (LiveSource, Arc<Mutex<LiveRing>>) {
        let ring = Arc::new(Mutex::new(LiveRing::new(vec!["a".into()], 10.0, 100.0)));
        let src  = LiveSource::new(ring.clone());
        push(&ring, 0, n);
        (src, ring)
    }
    fn push(ring: &Arc<Mutex<LiveRing>>, from: usize, n: usize) {
        let chunk: Vec<f32> = (from..from + n).map(|i| i as f32).collect();
        ring.lock().unwrap().push(&[chunk]);
    }

    /// A live filter is threaded through the incremental envelope: a high-pass removes the DC
    /// level as bins complete, so a constant input envelopes to ~0 once settled — where the
    /// unfiltered scope holds the constant.  Confirms the causal `FilterState` runs on the
    /// newly-read samples before the min/max (and is bin-anchored like the rest of the scope).
    #[test]
    fn causal_filter_removes_dc_on_the_live_scope() {
        use crate::dsp::{FilterChain, FilterKind, FilterSpec};
        // 200 samples of constant 100 at 100 Hz → window 2 s, budget 40 → R = 10, P = 20 bins.
        let ring = Arc::new(Mutex::new(LiveRing::new(vec!["a".into()], 100.0, 100.0)));
        let src  = LiveSource::new(ring.clone());
        ring.lock().unwrap().push(&[vec![100.0f32; 200]]);
        let hp = FilterChain::design(
            &[FilterSpec { kind: FilterKind::HighPass { cutoff_hz: 1.0, order: 4 }, enabled: true }], 100.0);

        let mut raw = SweepScope::new();
        raw.update(&src, 2.0, 40, None);
        assert!((raw.hi[19] - 100.0).abs() < 1e-3 && (raw.lo[19] - 100.0).abs() < 1e-3,
                "unfiltered scope keeps the DC level, got [{},{}]", raw.lo[19], raw.hi[19]);

        let mut filt = SweepScope::new();
        filt.update(&src, 2.0, 40, Some(&hp));
        // The last bin (samples 190..200) is well past the high-pass settle → ~0.
        assert!(filt.hi[19].abs() < 1.0 && filt.lo[19].abs() < 1.0,
                "high-passed scope removes DC, got [{},{}]", filt.lo[19], filt.hi[19]);
        // The stream's starting level is not a step: the state is primed at steady state for
        // the first sample, so even the first bin is ~0 (no DC-offset transient on connect).
        assert!(filt.hi[0].abs() < 1.0 && filt.lo[0].abs() < 1.0,
                "primed filter: no start-up transient, got [{},{}]", filt.lo[0], filt.hi[0]);

        // ...and it is a real filter, not a zeroing bug: a genuine mid-stream step (100 → 300)
        // still comes through as a transient in the bin right after it.
        let ring = Arc::new(Mutex::new(LiveRing::new(vec!["a".into()], 100.0, 100.0)));
        let src  = LiveSource::new(ring.clone());
        ring.lock().unwrap().push(&[vec![100.0f32; 100]]);
        ring.lock().unwrap().push(&[vec![300.0f32; 100]]);
        let mut step = SweepScope::new();
        step.update(&src, 2.0, 40, Some(&hp));
        // The slots hold the bin's two extremes in *time order* (`data::in_time_order`), not
        // min/max — the step's peak comes first — so test the larger of the pair.
        let peak = step.lo[10].max(step.hi[10]);
        assert!(peak > 50.0, "the step's transient survives, got {peak}");
    }

    /// Bins are anchored to the absolute sample index, so a bin's value never changes
    /// once computed — that permanence is what makes the incremental update sound.
    ///
    /// Asserted on the ring itself, not on the materialized cache: `assemble_cache`
    /// mean-subtracts, and the window's mean moves as new bins arrive, so the *cache*
    /// legitimately shifts even though the bins behind it do not.  (Exactly as it does
    /// for a file's normal decode.)
    #[test]
    fn bins_are_globally_aligned_and_stable() {
        let (src, ring) = source(40);          // 40 samples, values 0..40
        let mut sc = SweepScope::new();
        // 10 s window at 10 Hz = 100 samples; budget 20 points → 10 bins → R = 10.
        assert!(sc.update(&src, 10.0, 20, None));
        assert_eq!((sc.r, sc.p), (10, 10));
        assert_eq!(sc.next_bin, 4);                       // 4 complete bins so far

        // Bin 0 = samples 0..10 → min 0, max 9;  bin 3 = samples 30..40 → 30, 39.
        assert_eq!((sc.lo[0], sc.hi[0]), (0.0, 9.0));
        assert_eq!((sc.lo[3], sc.hi[3]), (30.0, 39.0));
        let before: Vec<f32> = sc.lo[..4].iter().chain(sc.hi[..4].iter()).copied().collect();

        // More samples arrive: the already-computed bins keep their exact values, and
        // only the new ones are added.
        push(&ring, 40, 20);
        assert!(sc.update(&src, 10.0, 20, None));
        assert_eq!(sc.next_bin, 6);
        let after: Vec<f32> = sc.lo[..4].iter().chain(sc.hi[..4].iter()).copied().collect();
        assert_eq!(before, after, "an already-computed bin must never change");
        assert_eq!((sc.lo[5], sc.hi[5]), (50.0, 59.0));   // the newly-completed bin

        // And the materialized cache carries all 6 bins (min/max pair each).
        let c = sc.materialize(&["a".into()], 6.0, Some(100.0));
        assert_eq!(c.timestamps.len(), 6 * 2);
    }

    /// Only the newly-completed bins are computed; a partial trailing bin waits.
    #[test]
    fn partial_trailing_bin_is_not_committed() {
        let (src, ring) = source(25);          // R = 10 → 2 complete bins, 5 samples over
        let mut sc = SweepScope::new();
        sc.update(&src, 10.0, 20, None);
        assert_eq!(sc.next_bin, 2);

        push(&ring, 25, 4);                    // 29 samples → still only 2 complete bins
        sc.update(&src, 10.0, 20, None);
        assert_eq!(sc.next_bin, 2, "a partial bin must not be committed");

        push(&ring, 29, 1);                    // 30 → the third bin completes
        sc.update(&src, 10.0, 20, None);
        assert_eq!(sc.next_bin, 3);
    }

    /// The page is a ring: it holds the last `P` bins, dropping the oldest.
    #[test]
    fn page_holds_only_the_last_p_bins() {
        let (src, _r) = source(250);           // 25 bins of 10, page holds 10
        let mut sc = SweepScope::new();
        sc.update(&src, 10.0, 20, None);
        assert_eq!((sc.p, sc.next_bin), (10, 25));

        let c = sc.materialize(&["a".into()], 25.0, Some(100.0));
        assert_eq!(c.timestamps.len(), 10 * 2, "page = P bins");
        // Oldest retained bin is 15 (samples 150..160) → its centre is t = 15.45 s.
        let t0 = 150.0 / 10.0 + (10.0 - 1.0) * 0.5 / 10.0;
        assert!((c.timestamps[0] - t0).abs() < 1e-9, "oldest bin at {}", c.timestamps[0]);
    }

    /// A geometry change (here: the point budget, i.e. a pane resize) rebuilds the ring
    /// rather than mixing bins of two different widths.
    #[test]
    fn geometry_change_rebuilds() {
        let (src, _r) = source(100);
        let mut sc = SweepScope::new();
        sc.update(&src, 10.0, 20, None);             // R = 10
        assert_eq!(sc.r, 10);

        sc.update(&src, 10.0, 100, None);            // budget 100 → 50 bins → R = 2
        assert_eq!(sc.r, 2);
        let c = sc.materialize(&["a".into()], 10.0, Some(100.0));
        // 100 samples / R=2 = 50 bins, and the page holds P = 50 → all of them.
        assert_eq!(c.timestamps.len(), 50 * 2);
    }

    /// A dropped-sample gap taints the bins it falls in, and only those.
    #[test]
    fn dropped_samples_invalidate_their_bins() {
        let ring = Arc::new(Mutex::new(LiveRing::new(vec!["a".into()], 10.0, 100.0)));
        let src  = LiveSource::new(ring.clone());
        push(&ring, 0, 10);                    // bin 0: all real
        ring.lock().unwrap().push_gap(10);     // bin 1: entirely filler
        push(&ring, 20, 10);                   // bin 2: all real

        let mut sc = SweepScope::new();
        sc.update(&src, 10.0, 20, None);             // R = 10
        let c = sc.materialize(&["a".into()], 3.0, Some(100.0));
        // Two points per bin; bin 1's pair is invalid, its neighbours are fine.
        assert_eq!(c.valid, vec![true, true, false, false, true, true]);
    }

    /// Zero-filled dropped-sample gaps must hold the last valid sample before entering the
    /// causal IIR filter so a large DC offset (e.g. +15 mV BioSemi) does not slam the
    /// band-pass filter and ring across subsequent valid bins, while the gap bin itself
    /// remains marked invalid so the plot still breaks the trace.
    #[test]
    fn causal_filter_does_not_ring_across_packet_gap_under_dc_offset() {
        use std::f64::consts::PI;
        use crate::dsp::{FilterChain, FilterKind, FilterSpec};

        let fs = 250.0f32;
        let ring = Arc::new(Mutex::new(LiveRing::new(vec!["a".into()], fs, 20.0)));
        let src  = LiveSource::new(ring.clone());
        let bp = FilterChain::design(
            &[FilterSpec {
                kind: FilterKind::BandPass { low_hz: 0.5, high_hz: 40.0, order: 4 },
                enabled: true,
            }],
            fs,
        );

        let chunk1: Vec<f32> = (0..500)
            .map(|i| (15_000.0 + 15.0 * (2.0 * PI * 10.0 * i as f64 / fs as f64).sin()) as f32)
            .collect();
        ring.lock().unwrap().push(&[chunk1]);

        let mut sc = SweepScope::new();
        assert!(sc.update(&src, 4.0, 200, Some(&bp)));

        // 20 ms packet drop (5 zero-filled samples) followed by another 2 s of valid data.
        ring.lock().unwrap().push_gap(5);
        let chunk2: Vec<f32> = (505..1005)
            .map(|i| (15_000.0 + 15.0 * (2.0 * PI * 10.0 * i as f64 / fs as f64).sin()) as f32)
            .collect();
        ring.lock().unwrap().push(&[chunk2]);
        assert!(sc.update(&src, 4.0, 200, Some(&bp)));

        let c = sc.materialize(&["a".into()], 1005.0 / fs as f64, Some(100.0));
        assert!(!c.valid.is_empty(), "gap must produce validity flags");
        let last_invalid = c.valid.iter().rposition(|&ok| !ok)
            .expect("gap bin must be marked invalid");
        let trace = c.trace(0).expect("channel 0 trace");
        let max_after_gap = trace[last_invalid + 1..]
            .iter()
            .fold(0.0f32, |m, &v| m.max(v.abs()));
        assert!(
            max_after_gap < 100.0,
            "post-gap causal filter should not ring under +15 mV DC offset, got peak {max_after_gap} uV",
        );
    }
}
