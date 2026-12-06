//! In-memory signal source over ASR-cleaned samples.
//!
//! ASR (unlike montage/interp/ICA) is time-varying, so it cannot compile to a
//! static channel plan; instead its cleaned full-rate output is materialized once
//! in the background and wrapped here as a read-only [`SignalSource`].  Every
//! decode consumer then reads cleaned samples through the same `decode_view` path,
//! so montage / interp / filter / projection / enveloping all run on cleaned data
//! for free.  Slices an in-RAM `Vec<Vec<f32>>` rather than decoding a mmap.

use std::sync::Arc;
use crate::asr::AsrClean;
use crate::data::PlotCache;

/// A read-only signal source backed by ASR-cleaned samples held in RAM.  The
/// channel names/rate match the original source's kept channels, so a montage /
/// interp / channel-projection built against that source still resolves.
pub struct MemSource {
    data: Arc<AsrClean>,
}

impl MemSource {
    pub fn new(data: Arc<AsrClean>) -> Self {
        Self { data }
    }

    fn n_samples(&self) -> usize {
        self.data.channels.first().map_or(0, |c| c.len())
    }

}

impl crate::io::SignalSource for MemSource {
    fn duration_s(&self) -> f64 { self.data.duration_s }
    fn sfreq(&self) -> f32 { self.data.sfreq }
    fn channel_names(&self) -> &[String] { &self.data.names }
    fn format(&self) -> &'static str { "ASR" }
    fn start_time(&self) -> Option<String> { None }

    fn window_bytes(&self, t_start: f64, t_end: f64) -> usize {
        let (i0, i1) = crate::io::sample_range(self.data.sfreq, self.n_samples(), t_start, t_end);
        (i1 - i0) * self.data.names.len() * 4
    }

    fn n_samples(&self) -> usize { MemSource::n_samples(self) }

    fn read_raw(&self, i0: usize, i1: usize) -> Vec<Vec<f32>> {
        let t = MemSource::n_samples(self);
        let i0 = i0.min(t);
        let i1 = i1.clamp(i0, t);
        self.data.channels.iter().map(|c| c[i0..i1].to_vec()).collect()
    }

    /// Untouched fast path (no montage / no filter): the shared in-RAM envelope decode
    /// — identical work to any other RAM-backed source, so it lives in `io::mod`.
    fn decode_view_fast(&self, t_start: f64, t_end: f64, target_points: usize,
                        fixed_row_height: Option<f64>) -> PlotCache {
        crate::io::decode_ram_fast(
            &self.data.names, &self.data.channels, self.data.sfreq, self.data.duration_s,
            self.n_samples(), t_start, t_end, target_points, fixed_row_height,
        )
    }
}

impl crate::io::FiniteSource for MemSource {
    fn file_size(&self) -> u64 { 0 }

    /// Full-resolution cleaned samples (unitless/unencoded — the export pipeline
    /// bakes ASR into the *original* source instead, so this is only a fallback).
    fn export(&self) -> crate::io::ExportData {
        let channels = self.data.names.iter().cloned().zip(self.data.channels.iter())
            .map(|(name, samples)| crate::io::ExportChannel {
                kind: crate::signal::ChannelMeta::resolve(&name, "", "", "").kind,
                name,
                unit: "uV".to_string(),
                samples: samples.clone(),
                bdf: None,
            })
            .collect();
        crate::io::ExportData {
            channels,
            sfreq: self.data.sfreq,
            samples_per_record: 0,
            record_duration_s: 0.0,
            start: None,
            n_samples: self.n_samples(),
        }
    }
}

/// A rich in-memory signal source wrapping a baked `ExportData` alongside its
/// resolved `ChannelMeta` and `Annotation`s.  Preserves per-channel modalities,
/// physical units (`uV`, `uV/m2`, `%`, dimensionless), `BdfEncoding`, and
/// annotations for both multi-pass sequential `AutoIca` and `Bake to tab`.
pub struct BakedSource {
    names:              Vec<String>,
    samples:            Vec<Vec<f32>>,
    units:              Vec<String>,
    kinds:              Vec<crate::signal::ChannelKind>,
    bdfs:               Vec<Option<crate::io::BdfEncoding>>,
    meta:               Vec<crate::signal::ChannelMeta>,
    anns:               Vec<crate::io::Annotation>,
    sfreq:              f32,
    samples_per_record: usize,
    record_duration_s:  f64,
    start:              Option<String>,
    n_samples:          usize,
    duration_s:         f64,
}

impl BakedSource {
    pub fn new(
        data: crate::io::ExportData,
        anns: Vec<crate::io::Annotation>,
        meta: Vec<crate::signal::ChannelMeta>,
    ) -> Self {
        let n_samples = data.n_samples;
        let sfreq = data.sfreq;
        let duration_s = if sfreq > 0.0 { n_samples as f64 / sfreq as f64 } else { 0.0 };
        let mut names   = Vec::with_capacity(data.channels.len());
        let mut samples = Vec::with_capacity(data.channels.len());
        let mut units   = Vec::with_capacity(data.channels.len());
        let mut kinds   = Vec::with_capacity(data.channels.len());
        let mut bdfs    = Vec::with_capacity(data.channels.len());
        for ch in data.channels {
            names.push(ch.name);
            samples.push(ch.samples);
            units.push(ch.unit);
            kinds.push(ch.kind);
            bdfs.push(ch.bdf);
        }
        Self {
            names,
            samples,
            units,
            kinds,
            bdfs,
            meta,
            anns,
            sfreq,
            samples_per_record: data.samples_per_record,
            record_duration_s:  data.record_duration_s,
            start:              data.start,
            n_samples,
            duration_s,
        }
    }
}

impl crate::io::SignalSource for BakedSource {
    fn duration_s(&self) -> f64 { self.duration_s }
    fn sfreq(&self) -> f32 { self.sfreq }
    fn channel_names(&self) -> &[String] { &self.names }
    fn format(&self) -> &'static str { "BAKED" }
    fn start_time(&self) -> Option<String> { self.start.clone() }
    fn annotations(&self) -> Vec<crate::io::Annotation> { self.anns.clone() }
    fn channel_meta(&self) -> Option<&[crate::signal::ChannelMeta]> {
        if self.meta.len() == self.names.len() && !self.meta.is_empty() {
            Some(&self.meta)
        } else {
            None
        }
    }

    fn window_bytes(&self, t_start: f64, t_end: f64) -> usize {
        let (i0, i1) = crate::io::sample_range(self.sfreq, self.n_samples, t_start, t_end);
        (i1 - i0) * self.names.len() * 4
    }

    fn n_samples(&self) -> usize { self.n_samples }

    fn read_raw(&self, i0: usize, i1: usize) -> Vec<Vec<f32>> {
        let i0 = i0.min(self.n_samples);
        let i1 = i1.clamp(i0, self.n_samples);
        self.samples.iter().map(|c| c[i0..i1].to_vec()).collect()
    }

    fn decode_view_fast(
        &self,
        t_start: f64,
        t_end: f64,
        target_points: usize,
        fixed_row_height: Option<f64>,
    ) -> PlotCache {
        crate::io::decode_ram_fast(
            &self.names, &self.samples, self.sfreq, self.duration_s,
            self.n_samples, t_start, t_end, target_points, fixed_row_height,
        )
    }
}

impl crate::io::FiniteSource for BakedSource {
    fn file_size(&self) -> u64 {
        (self.n_samples * self.samples.len() * std::mem::size_of::<f32>()) as u64
    }

    fn export(&self) -> crate::io::ExportData {
        let channels = (0..self.names.len()).map(|i| crate::io::ExportChannel {
            name:    self.names[i].clone(),
            unit:    self.units[i].clone(),
            kind:    self.kinds[i],
            samples: self.samples[i].clone(),
            bdf:     self.bdfs[i],
        }).collect();
        crate::io::ExportData {
            channels,
            sfreq:              self.sfreq,
            samples_per_record: self.samples_per_record,
            record_duration_s:  self.record_duration_s,
            start:              self.start.clone(),
            n_samples:          self.n_samples,
        }
    }
}
