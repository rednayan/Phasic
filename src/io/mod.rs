use crate::data::PlotCache;

pub mod bdf;
pub mod bids;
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
        self.channels.par_iter_mut().for_each(|ch| {
            let x: Vec<f64> = ch.samples.iter().map(|&v| v as f64).collect();
            let y = crate::dsp::resample(&x, fs_in, fs_out64);
            ch.samples = y.into_iter().map(|v| v as f32).collect();
        });
        // Preserve each record's duration by rescaling the per-record sample
        // count to the new rate (BDF only; CSV carries no record granularity).
        let rec_dur = if self.record_duration_s > 0.0 {
            self.record_duration_s
        } else if self.samples_per_record > 0 {
            self.samples_per_record as f64 / fs_in
        } else {
            0.0
        };
        if rec_dur > 0.0 {
            self.record_duration_s = rec_dur;
            self.samples_per_record = (rec_dur * fs_out64).round().max(1.0) as usize;
        }
        self.sfreq = fs_out;
        self.n_samples = self.channels.first().map_or(0, |c| c.samples.len());
    }

    /// Robust per-channel normalisation (scikit-learn's `RobustScaler`): subtract
    /// the channel median and divide by its inter-quartile range (Q3−Q1), then
    /// clamp to `[-clamp, clamp]`.  This is a *model-input* transform — it discards
    /// physical units, so it is deliberately not part of the file-export pipeline.
    /// Matches the DANCE preprocessing (`clamp = 16`).  A flat channel (IQR ≈ 0) is
    /// only centred, not scaled, to avoid dividing by zero.
    pub fn normalize_robust(&mut self, clamp: f32) {
        use rayon::prelude::*;
        self.channels.par_iter_mut().for_each(|ch| {
            if ch.samples.is_empty() {
                return;
            }
            let mut sorted = ch.samples.clone();
            sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let median = percentile(&sorted, 0.5);
            let iqr = percentile(&sorted, 0.75) - percentile(&sorted, 0.25);
            let scale = if iqr.abs() > 1e-12 { iqr } else { 1.0 };
            for v in ch.samples.iter_mut() {
                *v = ((*v - median) / scale).clamp(-clamp, clamp);
            }
            // The channel is now unitless in [−clamp, clamp]: clear the physical
            // unit and give it a matching BDF encoding so a re-encode neither
            // clips nor wastes resolution.  Reuse the source digital range.
            let (dmin, dmax) = ch.bdf.map_or((-8_388_608, 8_388_607), |b| (b.dig_min, b.dig_max));
            ch.unit = String::new();
            ch.bdf = Some(BdfEncoding {
                phys_min: -(clamp as f64), phys_max: clamp as f64, dig_min: dmin, dig_max: dmax,
            });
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

/// Linear-interpolated percentile of an ascending-sorted slice (numpy's default
/// method, which scikit-learn's `RobustScaler` uses), `q ∈ [0, 1]`.
fn percentile(sorted: &[f32], q: f64) -> f32 {
    match sorted.len() {
        0 => 0.0,
        1 => sorted[0],
        n => {
            let pos = q * (n - 1) as f64;
            let lo = pos.floor() as usize;
            let hi = pos.ceil() as usize;
            sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo as f64) as f32
        }
    }
}

/// A timestamped marker/event read from the file (BDF annotation channel or a
/// CSV `Marker.csv` sibling).  Onsets are seconds from the recording start, i.e.
/// directly on the plot's time axis.
#[derive(Clone, Debug)]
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
