use crate::data::PlotCache;

pub mod bdf;
pub mod csv;

/// A timestamped marker/event read from the file (BDF annotation channel or a
/// CSV `Marker.csv` sibling).  Onsets are seconds from the recording start, i.e.
/// directly on the plot's time axis.
#[derive(Clone)]
pub struct Annotation {
    pub onset_s:    f64,
    pub duration_s: f64,
    pub text:       String,
}

/// A decoded-on-demand signal source — a memory-mapped BDF file or in-RAM CSV.
/// The app renders every view through `decode_view`, so both formats share the
/// same overview + detail + async-decode behaviour.
pub trait SignalSource: Send + Sync {
    fn duration_s(&self) -> f64;

    /// Human-readable file format ("BDF", "CSV").
    fn format(&self) -> &'static str;

    /// Recording start timestamp, if the format records one (BDF header).
    fn start_time(&self) -> Option<String>;

    /// Size of the backing file in bytes.
    fn file_size(&self) -> u64;

    /// Timestamped markers in the file, sorted by onset.  May be expensive
    /// (BDF scans the whole annotation channel), so callers run it off-thread.
    /// Default: none.
    fn annotations(&self) -> Vec<Annotation> {
        Vec::new()
    }

    /// Approximate number of bytes a window touches — used to choose a
    /// synchronous vs background decode.
    fn window_bytes(&self, t_start: f64, t_end: f64) -> usize;

    /// Decode the window [t_start, t_end] to ~`target_points` points per channel.
    /// Larger windows use a min/max envelope (two points per bin, preserving the
    /// true vertical extent); windows with fewer raw samples keep them all.
    /// `fixed_row_height` reuses an established vertical scale; `None` derives it.
    fn decode_view(
        &self,
        t_start: f64,
        t_end: f64,
        target_points: usize,
        fixed_row_height: Option<f64>,
    ) -> PlotCache;
}

/// Timestamps matching an envelope/raw decode produced with `raw_per_bin`.
/// Envelope emits two equal-time points (min then max) per bin at the bin
/// centre; raw emits one point per sample.
pub(crate) fn view_timestamps(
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
