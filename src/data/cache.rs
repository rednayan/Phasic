use rayon::prelude::*;

pub struct PlotCache {
    pub timestamps: Vec<f64>,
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
        let mut sr = ranges;
        sr.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let p90  = ((n_ch as f64 * 0.9) as usize).min(n_ch.saturating_sub(1));
        let base = sr.get(p90).map_or(10.0, |&r| (r * 1.25).max(10.0));
        super::pick_round_scale(base)
    });
    PlotCache {
        timestamps,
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
