use rayon::prelude::*;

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
    /// traces[channel][point], mean-subtracted µV — NO stacking offset applied
    /// (the plot computes per-display-row stacking offsets after projection).
    pub traces: Vec<Vec<f64>>,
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
    /// Sample channel `ch`'s (mean-subtracted µV) value at time `t`, taking the
    /// nearest decoded point.  `None` when the channel is out of range or the
    /// cache is empty.  Used by the topomap to read one value per channel at the
    /// cursor time.
    pub fn value_at(&self, ch: usize, t: f64) -> Option<f64> {
        let trace = self.traces.get(ch)?;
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
        trace.get(idx).copied()
    }
}

/// Build a render-ready cache from already-downsampled per-channel traces (in
/// µV, not yet mean-subtracted).  Mean-subtracts each trace and derives the
/// vertical row scale from p2/p98 ranges — unless `fixed_row_height` is given,
/// which keeps the scale constant across windows so baselines don't shift.
pub fn assemble_cache(
    channel_names: &[String],
    timestamps: Vec<f64>,
    traces_uv: Vec<Vec<f64>>,
    sfreq: f32,
    duration_s: f64,
    fixed_row_height: Option<f64>,
) -> PlotCache {
    let n_ch = traces_uv.len();
    let need_range = fixed_row_height.is_none();

    let prepared: Vec<(Vec<f64>, f64, f64, f64)> = traces_uv.into_par_iter().map(|trace_uv| {
        let mean = trace_uv.iter().sum::<f64>() / trace_uv.len().max(1) as f64;
        let (mut min_uv, mut max_uv) = (f64::INFINITY, f64::NEG_INFINITY);
        for &v in &trace_uv {
            if v < min_uv { min_uv = v; }
            if v > max_uv { max_uv = v; }
        }
        if trace_uv.is_empty() { min_uv = 0.0; max_uv = 0.0; }
        let range = if need_range && !trace_uv.is_empty() {
            // p2/p98 spread.  Only two order statistics are needed, so quickselect
            // (O(n)) each rather than a full sort (O(n log n)) — the dominant cost
            // of cache assembly.  A scratch copy is still required: the trace's own
            // order is the plotted time axis and must not be disturbed.
            let cmp = |a: &f64, b: &f64| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal);
            let mut s = trace_uv.clone();
            let m    = s.len();
            let lo_i = (m as f64 * 0.02) as usize;
            let hi_i = ((m as f64 * 0.98) as usize).min(m - 1);
            // Select p2; everything ≥ it lands in the upper partition `hi_side`,
            // where p98 (hi_i > lo_i) then lives at offset hi_i - lo_i - 1.
            let (_, &mut lo, hi_side) = s.select_nth_unstable_by(lo_i, cmp);
            let hi = if hi_i > lo_i {
                *hi_side.select_nth_unstable_by(hi_i - lo_i - 1, cmp).1
            } else {
                lo
            };
            (hi - lo).abs()
        } else {
            0.0
        };
        let trace = trace_uv.into_iter().map(|v| v - mean).collect();
        (trace, range, min_uv, max_uv)
    }).collect();

    let mut traces = Vec::with_capacity(n_ch);
    let mut ranges = Vec::with_capacity(n_ch);
    let mut data_min_uv = Vec::with_capacity(n_ch);
    let mut data_max_uv = Vec::with_capacity(n_ch);
    for (t, r, mn, mx) in prepared {
        traces.push(t);
        ranges.push(r);
        data_min_uv.push(mn);
        data_max_uv.push(mx);
    }

    let row_height_uv = fixed_row_height.unwrap_or_else(|| {
        let mut sr = ranges.clone();
        sr.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let p90  = ((n_ch as f64 * 0.9) as usize).min(n_ch.saturating_sub(1));
        let base = sr.get(p90).map_or(10.0, |&r| (r * 1.25).max(10.0));
        super::pick_round_scale(base)
    });
    PlotCache {
        timestamps,
        // Empty = all valid.  Only a live source with dropouts fills this in (it sets
        // the field after assembly); every file source is contiguous by construction.
        valid: Vec::new(),
        ch_range: ranges,
        traces,
        channel_names: channel_names.to_vec(),
        row_height_uv,
        n_channels: n_ch,
        sfreq,
        duration_s,
        data_min_uv,
        data_max_uv,
    }
}

#[cfg(test)]
mod value_at_tests {
    use super::*;

    fn cache(ts: Vec<f64>, trace: Vec<f64>) -> PlotCache {
        PlotCache {
            timestamps: ts, valid: Vec::new(), ch_range: Vec::new(), traces: vec![trace.clone()],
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
        traces: (0..n_ch).map(|_| Vec::new()).collect(),
        channel_names: channel_names.to_vec(),
        row_height_uv,
        n_channels: n_ch,
        sfreq,
        duration_s,
        data_min_uv: vec![0.0; n_ch],
        data_max_uv: vec![0.0; n_ch],
    }
}
