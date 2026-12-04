use rayon::prelude::*;
use super::stats;

/// A window of decoded signal, ready to render.
///
/// **Samples are `f32`, deliberately.**  Every source hands them over as `f32` already —
/// `io::SignalSource::read_raw` returns `Vec<Vec<f32>>`, and even a `double64` XDF stream is
/// narrowed at the read boundary (`io::xdf`) — so the `f64` this once held was a widening of
/// data that was never wider: sixteen invented zero bits, moved six times per frame on the
/// live path.  A BDF sample is a 24-bit integer and `f32`'s mantissa is exactly 24 bits, so
/// nothing is lost that the ADC ever measured.
///
/// Two rules keep that sound; both are load-bearing, and neither is optional:
/// * **`timestamps` stay `f64`** — absolute LSL time is ~1e9, where an `f32` ulp is ~64 s.
///   (`ui::plot` rebases to an epoch before narrowing for the GPU, which is why *it* can.)
/// * **Reductions accumulate in `f64`** — via [`super::stats`], never `sum::<f32>()`.
pub struct PlotCache {
    pub timestamps: Vec<f64>,
    /// Per-point validity, parallel to `timestamps`.  A point is invalid where the
    /// source had no real samples — a live stream that dropped data (see
    /// `LiveRing::push_gap`).  **Empty means "all valid"**, which is the case for every
    /// file source, so nothing else has to care.
    ///
    /// The plot breaks its trace across invalid points rather than drawing a line over
    /// them: the filler samples are not signal, and interpolating across a dropout
    /// would present fabricated data as real.
    pub valid: Vec<bool>,
    /// Per-channel robust spread (p2→p98, in the channel's own unit) over this window.
    /// Empty when the decode reused a fixed row height (the spread is only measured when
    /// deriving one).  This is what lets a *group* of channels — the three axes of an
    /// accelerometer, say — be given one shared vertical scale, so their axes stay
    /// comparable instead of each auto-fitting to its own range.
    pub ch_range: Vec<f64>,
    /// Every channel's points in one flat, channel-major buffer: channel `c` owns
    /// `samples[c * n_points ..][.. n_points]`.  Mean-subtracted µV — NO stacking offset
    /// applied (the plot computes per-display-row offsets after projection).
    ///
    /// Flat rather than `Vec<Vec<_>>` because this is rebuilt every frame on the live path:
    /// a per-channel `Vec` meant an allocation per channel per frame (~300/frame at 64 ch)
    /// and scattered the points the vertex build then walks linearly.  One buffer, one
    /// allocation, contiguous — and it is already the layout a mapped GPU buffer wants.
    ///
    /// Private, with `n_points`, so `samples.len() == n_points * n_channels` cannot be
    /// broken from outside; read via [`trace`](Self::trace) / [`traces`](Self::traces).
    samples: Vec<f32>,
    n_points: usize,
    pub channel_names: Vec<String>,
    pub row_height_uv: f64,
    pub n_channels: usize,
    pub sfreq: f32,
    pub duration_s: f64,
    /// Per-channel absolute min/max in µV over this cache's window (pre
    /// mean-subtraction).  Read from the whole-file overview for the file-info
    /// channel-range table.
    pub data_min_uv: Vec<f64>,
    pub data_max_uv: Vec<f64>,
}

impl PlotCache {
    /// Points per channel.
    pub fn n_points(&self) -> usize { self.n_points }

    /// Channel `ch`'s points (mean-subtracted µV), or `None` if `ch` is out of range.
    pub fn trace(&self, ch: usize) -> Option<&[f32]> {
        if ch >= self.n_channels {
            return None;
        }
        if self.n_points == 0 {
            return Some(&[]);
        }
        self.samples.get(ch * self.n_points..(ch + 1) * self.n_points)
    }

    /// Every channel's points, in channel order.
    pub fn traces(&self) -> impl ExactSizeIterator<Item = &[f32]> + '_ {
        // Not `chunks_exact`: that panics on a zero chunk size, and an empty cache
        // (zero-width window) legitimately has `n_points == 0`.
        (0..self.n_channels).map(move |c| self.trace(c).unwrap_or(&[]))
    }

    /// Sample channel `ch`'s (mean-subtracted µV) value at time `t`, taking the
    /// nearest decoded point.  `None` when the channel is out of range or the
    /// cache is empty.  Used by the topomap to read one value per channel at the
    /// cursor time.
    ///
    /// Returns `f64` though storage is `f32`: widening one scalar is free, and every
    /// caller feeds it straight into f64 analysis.
    pub fn value_at(&self, ch: usize, t: f64) -> Option<f64> {
        let trace = self.trace(ch)?;
        if trace.is_empty() || self.timestamps.is_empty() {
            return None;
        }
        let ts = &self.timestamps;
        // First index whose timestamp is ≥ t, then pick the closer neighbour.
        let i = ts.partition_point(|&x| x < t);
        let idx = if i == 0 {
            0
        } else if i >= ts.len() {
            ts.len() - 1
        } else if (ts[i] - t).abs() < (t - ts[i - 1]).abs() {
            i
        } else {
            i - 1
        };
        trace.get(idx).map(|&v| v as f64)
    }
}

/// Build a render-ready cache from an already-downsampled flat sample buffer (channel-major,
/// `channel_names.len() * n_points`, in µV, not yet mean-subtracted).  Mean-subtracts each
/// channel **in place** and derives the vertical row scale from p2/p98 ranges — unless
/// `fixed_row_height` is given, which keeps the scale constant across windows so baselines
/// don't shift.
///
/// Takes the buffer by value and hands it straight to the cache: on the live path this runs
/// every frame, so it allocates nothing per channel — the mean subtraction rewrites the
/// samples where they lie rather than collecting a second copy.
pub fn assemble_cache(
    channel_names: &[String],
    timestamps: Vec<f64>,
    mut samples: Vec<f32>,
    n_points: usize,
    sfreq: f32,
    duration_s: f64,
    fixed_row_height: Option<f64>,
) -> PlotCache {
    let n_ch = channel_names.len();
    debug_assert_eq!(samples.len(), n_ch * n_points,
                     "flat sample buffer must be exactly n_channels * n_points");
    if n_ch == 0 || n_points == 0 {
        // A zero-width window: keep the channel layout, draw nothing.  Guarded here because
        // `par_chunks_mut(0)` panics, and because an empty cache has no scale to derive.
        return empty_cache(channel_names, sfreq, duration_s, fixed_row_height.unwrap_or(100.0));
    }
    let need_range = fixed_row_height.is_none();
    #[cfg(feature = "dev-profiler")]
    let asm_t0 = std::time::Instant::now();

    // One pass per channel, in parallel over the flat buffer's own chunks: stats first
    // (they need the raw values), then the mean subtraction rewrites that same chunk.
    //
    // `map_with` carries the quickselect scratch **per rayon worker**, so it is allocated
    // once per thread and reused across every channel that thread handles — not once per
    // channel.  On the live path that is the difference between n_channels allocations a
    // frame and a handful for the whole run.
    let prepared: Vec<(f64, f64, f64)> = samples.par_chunks_mut(n_points)
        .map_with(Vec::<f32>::new(), |scratch, trace| {
        let mean = stats::mean(trace);
        let (min_uv, max_uv) = stats::min_max(trace);
        let range = if need_range {
            // Quickselect reorders, and the trace's order is the plotted time axis — so it
            // works on the scratch copy, never the trace itself.
            stats::spread_p2_p98(trace, scratch)
        } else {
            0.0
        };
        for v in trace.iter_mut() {
            // Subtract in f64: `mean` can be large next to the residual, and doing this
            // narrow would cancel the signal away.  The result is small, so it lands in
            // f32 at full precision.
            *v = (*v as f64 - mean) as f32;
        }
        (range, min_uv, max_uv)
    }).collect();

    let mut ranges = Vec::with_capacity(n_ch);
    let mut data_min_uv = Vec::with_capacity(n_ch);
    let mut data_max_uv = Vec::with_capacity(n_ch);
    for (r, mn, mx) in prepared {
        ranges.push(r);
        data_min_uv.push(mn);
        data_max_uv.push(mx);
    }

    // Median-channel spread × headroom on the fine ladder (see `row_height_from_spreads`);
    // an all-flat window falls back to the historical 100 µV.
    let row_height_uv = fixed_row_height.unwrap_or_else(|| {
        super::row_height_from_spreads(&ranges).unwrap_or(100.0)
    });
    #[cfg(feature = "dev-profiler")]
    crate::profiler::ASSEMBLE_NS.fetch_add(
        asm_t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    PlotCache {
        timestamps,
        // Empty = all valid.  Only a live source with dropouts fills this in (it sets
        // the field after assembly); every file source is contiguous by construction.
        valid: Vec::new(),
        // Empty when `fixed_row_height` was supplied (no spreads measured), so callers
        // fall back to `Document::ch_spread` instead of treating all-zeros as real spreads.
        ch_range: if need_range { ranges } else { Vec::new() },
        samples,
        n_points,
        channel_names: channel_names.to_vec(),
        row_height_uv,
        n_channels: n_ch,
        sfreq,
        duration_s,
        data_min_uv,
        data_max_uv,
    }
}

/// A valid-but-empty cache (zero-width window): keeps the channel layout so the
/// UI stays stable, draws nothing.
pub fn empty_cache(
    channel_names: &[String],
    sfreq: f32,
    duration_s: f64,
    row_height_uv: f64,
) -> PlotCache {
    let n_ch = channel_names.len();
    PlotCache {
        timestamps: Vec::new(),
        valid: Vec::new(),
        ch_range: Vec::new(),
        samples: Vec::new(),
        n_points: 0,
        channel_names: channel_names.to_vec(),
        row_height_uv,
        n_channels: n_ch,
        sfreq,
        duration_s,
        data_min_uv: vec![0.0; n_ch],
        data_max_uv: vec![0.0; n_ch],
    }
}

#[cfg(test)]
mod value_at_tests {
    use super::*;

    fn cache(ts: Vec<f64>, trace: Vec<f32>) -> PlotCache {
        PlotCache {
            timestamps: ts, valid: Vec::new(), ch_range: Vec::new(),
            n_points: trace.len(), samples: trace,
            channel_names: vec!["c".into()], row_height_uv: 1.0, n_channels: 1,
            sfreq: 1.0, duration_s: 1.0,
            data_min_uv: vec![0.0], data_max_uv: vec![0.0],
        }
    }

    #[test]
    fn nearest_point_is_selected() {
        let c = cache(vec![0.0, 1.0, 2.0, 3.0], vec![10.0, 20.0, 30.0, 40.0]);
        assert_eq!(c.value_at(0, 1.1), Some(20.0)); // closest to t=1
        assert_eq!(c.value_at(0, 1.6), Some(30.0)); // closest to t=2
        assert_eq!(c.value_at(0, -5.0), Some(10.0)); // clamps to first
        assert_eq!(c.value_at(0, 99.0), Some(40.0)); // clamps to last
    }

    #[test]
    fn empty_or_missing_is_none() {
        assert_eq!(cache(vec![], vec![]).value_at(0, 0.0), None);
        assert_eq!(cache(vec![0.0], vec![1.0]).value_at(5, 0.0), None);
    }

    // ── the flat layout's own invariants ──────────────────────────────────────

    fn three_channels() -> PlotCache {
        // 3 channels × 4 points, values chosen so a channel's identity is obvious.
        assemble_cache(
            &["a".into(), "b".into(), "c".into()],
            vec![0.0, 1.0, 2.0, 3.0],
            vec![10.0, 10.0, 10.0, 10.0,   // a — flat, mean 10
                 0.0, 20.0, 0.0, 20.0,     // b — mean 10
                 -5.0, -5.0, 5.0, 5.0],    // c — mean 0
            4,
            1.0, 4.0, Some(100.0),
        )
    }

    #[test]
    fn trace_slices_the_right_channel() {
        let c = three_channels();
        assert_eq!(c.n_channels, 3);
        assert_eq!(c.n_points(), 4);
        // Mean-subtracted: each channel's own mean is removed, not a global one.
        assert_eq!(c.trace(0).unwrap(), &[0.0, 0.0, 0.0, 0.0]);
        assert_eq!(c.trace(1).unwrap(), &[-10.0, 10.0, -10.0, 10.0]);
        assert_eq!(c.trace(2).unwrap(), &[-5.0, -5.0, 5.0, 5.0]);
    }

    #[test]
    fn trace_out_of_range_is_none() {
        assert!(three_channels().trace(3).is_none());
    }

    #[test]
    fn traces_iterates_every_channel_in_order() {
        let c = three_channels();
        let got: Vec<&[f32]> = c.traces().collect();
        assert_eq!(got.len(), 3);
        assert_eq!(got[1], &[-10.0, 10.0, -10.0, 10.0]);
    }

    #[test]
    fn data_min_max_are_pre_mean_subtraction() {
        // The file-info range table reports what was measured, not what is plotted.
        let c = three_channels();
        assert_eq!(c.data_min_uv[1], 0.0);
        assert_eq!(c.data_max_uv[1], 20.0);
    }

    #[test]
    fn zero_points_degrades_to_an_empty_cache() {
        // `par_chunks_mut(0)` would panic; a zero-width window must still keep its layout.
        let c = assemble_cache(&["a".into(), "b".into()], Vec::new(), Vec::new(), 0, 1.0, 0.0, None);
        assert_eq!(c.n_channels, 2);
        assert_eq!(c.n_points(), 0);
        assert_eq!(c.trace(0).unwrap(), &[] as &[f32]);
        assert_eq!(c.traces().count(), 2);
    }

    #[test]
    fn fixed_row_height_leaves_ch_range_empty() {
        let names = vec!["EEG".into(), "SaO2".into()];
        let ts = vec![0.0, 0.25, 0.5, 0.75];
        let samples = vec![-20.0, 20.0, -10.0, 10.0, 95.0, 98.0, 96.0, 99.0];
        let fixed = assemble_cache(&names, ts.clone(), samples.clone(), 4, 4.0, 1.0, Some(100.0));
        assert!(fixed.ch_range.is_empty(), "fixed-scale decode must not emit all-zero ch_range");

        let auto = assemble_cache(&names, ts, samples, 4, 4.0, 1.0, None);
        assert_eq!(auto.ch_range.len(), 2);
        assert!(auto.ch_range[0] > 0.0 && auto.ch_range[1] > 0.0);
    }
}
