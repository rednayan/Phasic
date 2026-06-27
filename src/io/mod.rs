use crate::data::PlotCache;

pub mod bdf;
pub mod csv;
pub mod writer;

/// Per-channel signal data for export, in the source's native physical unit.
pub struct ExportChannel {
    pub name:    String,
    /// Physical dimension as written ("uV", "V", …).  Empty for unitless CSV.
    pub unit:    String,
    /// Full-resolution samples in `unit`.
    pub samples: Vec<f32>,
    /// BDF digital-encoding parameters, for a faithful header on BDF re-encode.
    /// `None` for CSV sources.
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
    /// BDF samples-per-record (record granularity); 0/none for CSV.
    pub samples_per_record: usize,
    pub record_duration_s:  f64,
    /// Recording start as "YYYY-MM-DD HH:MM:SS", if known.
    pub start:              Option<String>,
    /// Samples per channel.
    pub n_samples:          usize,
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

    /// Rebuild an `ExportData` with new per-channel samples but this one's
    /// channel metadata and timing.
    fn clone_meta(&self, samples: Vec<Vec<f32>>, n_samples: usize) -> ExportData {
        let channels = self.channels.iter().zip(samples)
            .map(|(c, s)| ExportChannel {
                name: c.name.clone(), unit: c.unit.clone(), samples: s, bdf: c.bdf,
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

    /// Read the whole signal at full resolution for export.  Expensive (loads
    /// every sample), so callers run it off the UI thread.
    fn export(&self) -> ExportData;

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
