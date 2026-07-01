use crate::data::PlotCache;

pub mod bdf;
#[cfg(feature = "dev-profiler")]
pub mod corpus;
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

    /// Re-derive the channels from a compiled montage (each output is a weighted
    /// sum of source channels).  Replaces `self.channels` with the derived set,
    /// in montage order with montage names.  For BDF sources each derived channel
    /// gets a fresh digital encoding sized to bound its value range (so the
    /// re-quantised samples never clip); CSV channels stay unitless/unencoded.
    pub fn apply_montage(&mut self, channels: &[crate::montage::MontageChannel]) {
        let n = self.n_samples;
        let unit = self.channels.first().map(|c| c.unit.clone()).unwrap_or_default();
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
            ExportChannel {
                name: mc.name.clone(),
                unit: unit.clone(),
                samples,
                bdf:  montage_encoding(mc, &self.channels),
            }
        }).collect();
        self.channels = derived;
    }

    /// Zero-phase filter every channel in place over the full signal.  Run
    /// before cropping so filtering never crosses a crop seam.  No-op for an
    /// empty chain.
    pub fn apply_filter(&mut self, chain: &crate::dsp::FilterChain) {
        use rayon::prelude::*;
        if chain.is_empty() {
            return;
        }
        self.channels.par_iter_mut().for_each(|ch| {
            let mut buf: Vec<f64> = ch.samples.iter().map(|&v| v as f64).collect();
            chain.apply_zero_phase(&mut buf);
            for (dst, v) in ch.samples.iter_mut().zip(buf) {
                *dst = v as f32;
            }
        });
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

/// A safe digital encoding for a montage-derived BDF channel.  The derived value
/// is `Σ wⱼ·sourceⱼ`, so `|derived| ≤ Σ |wⱼ|·max(|phys_min|,|phys_max|)` of its
/// source channels — use that symmetric bound so re-quantising never clips.
/// Returns `None` if any referenced source channel lacks a BDF encoding (CSV) or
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
    let (dig_min, dig_max) = dig?;
    let bound = if bound > 0.0 { bound } else { 1.0 };
    Some(BdfEncoding { phys_min: -bound, phys_max: bound, dig_min, dig_max })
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

    /// Sample rate in Hz — needed to compile a `FilterChain` for this source.
    fn sfreq(&self) -> f32;

    /// The kept channels' display names, in source order — the basis a montage's
    /// channel indices refer to.
    fn channel_names(&self) -> &[String];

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
    /// `montage`, when present, re-derives the channels (linear combination of
    /// source channels) and `filter`, when present and non-empty, is applied
    /// (zero-phase) to the resulting channels before enveloping.  When both are
    /// `None` the untouched fast path runs.  `fast`, when present, is the
    /// common-reference plan for an Average/Reference `montage` and is used to
    /// derive the channels in O(N) instead of the dense per-channel terms.
    fn decode_view(
        &self,
        t_start: f64,
        t_end: f64,
        target_points: usize,
        fixed_row_height: Option<f64>,
        montage: Option<&[crate::montage::MontageChannel]>,
        filter: Option<&crate::dsp::FilterChain>,
        fast: Option<&crate::montage::CommonRef>,
    ) -> PlotCache;
}

#[cfg(test)]
mod export_filter_tests {
    use super::*;
    use crate::dsp::{FilterChain, FilterKind, FilterSpec};

    fn data_with(samples: Vec<f32>) -> ExportData {
        let n = samples.len();
        ExportData {
            channels: vec![ExportChannel {
                name: "ch".into(), unit: "uV".into(), samples, bdf: None,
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
            &[FilterSpec { kind: FilterKind::HighPass { cutoff_hz: 1.0, order: 4 }, enabled: true }],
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
        ExportChannel { name: name.into(), unit: "uV".into(), samples, bdf }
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
