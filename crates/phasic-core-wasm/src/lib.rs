//! `wasm-bindgen` surface over [`phasic_core`] — the only thing the web viewer links.
//!
//! Deliberately a separate crate from `phasic-core`: the desktop app depends on the core, and
//! it has no business pulling `wasm-bindgen` into its dependency tree to do so.
//!
//! # What this exposes, and what it does not
//!
//! The six verbs the web scope covers (see `docs/roadmap/web-plan.md`): open a BDF/EDF
//! recording from bytes, read its metadata, decode a window with an optional filter chain and
//! montage, take the trace geometry for a channel, and compute a Welch PSD.  Nothing about
//! rendering, files, or the DOM — TS owns all of that.
//!
//! # Two deliberate API choices
//!
//! **Specs cross the boundary as JSON.**  `FilterSpec` and `MontageSpec` already derive serde
//! in the core, so re-declaring parallel `#[wasm_bindgen]` types would be a second definition
//! of the same thing — exactly what this whole architecture exists to avoid.
//!
//! **Sample data is returned owned, not as a view.**  A `Float32Array` view into wasm linear
//! memory is zero-copy but **detaches whenever wasm memory grows** — measured during the
//! Phase 0a spike: one decode grew the heap 5.8 → 8.3 MB and invalidated a view held across
//! it.  Returning `Vec<f32>` costs one copy (~0.5 MB for a full window) and cannot be held
//! wrong.  If a profile ever shows that copy mattering, the fix is an explicit
//! re-acquire-per-call accessor, not a silently fragile default.

use phasic_core::dsp::{FilterChain, FilterSpec};
use phasic_core::io::{bdf::BdfReader, SignalSource};
use phasic_core::montage::MontageSpec;
use wasm_bindgen::prelude::*;

/// Route Rust panics to the browser console with a real message and stack.
#[wasm_bindgen(start)]
pub fn start() {
    #[cfg(feature = "console_error_panic_hook")]
    console_error_panic_hook::set_once();
}

/// An open BDF/EDF recording, decoding windows on demand.
#[wasm_bindgen]
pub struct Recording {
    reader: BdfReader,
}

#[wasm_bindgen]
impl Recording {
    /// Open from the bytes of a BDF or EDF file — the same reader the desktop app uses,
    /// reading through the `Bytes` backing rather than an mmap.
    #[wasm_bindgen(constructor)]
    pub fn new(bytes: Vec<u8>) -> Result<Recording, JsError> {
        let reader = BdfReader::from_bytes(bytes).map_err(|e| JsError::new(&e.to_string()))?;
        Ok(Recording { reader })
    }

    #[wasm_bindgen(getter)]
    pub fn duration_s(&self) -> f64 { self.reader.duration_s() }

    #[wasm_bindgen(getter)]
    pub fn sfreq(&self) -> f32 { self.reader.sfreq() }

    #[wasm_bindgen(getter)]
    pub fn n_channels(&self) -> usize { self.reader.channel_names().len() }

    #[wasm_bindgen(getter)]
    pub fn format(&self) -> String { self.reader.format().to_string() }

    #[wasm_bindgen(getter)]
    pub fn channel_names(&self) -> Vec<String> { self.reader.channel_names().to_vec() }

    /// Decode `[t0, t1]` to about `target_points` points per channel.
    ///
    /// `filters_json` is a JSON array of `FilterSpec` (`[]` for none) and `montage_json` a
    /// `MontageSpec` (`null` for the recorded channels).  Both are the *same* serde
    /// representations the desktop app persists, so a recipe saved there is readable here.
    pub fn decode(
        &self,
        t0:            f64,
        t1:            f64,
        target_points: usize,
        filters_json:  &str,
        montage_json:  &str,
    ) -> Result<TraceView, JsError> {
        let specs: Vec<FilterSpec> = serde_json::from_str(filters_json)
            .map_err(|e| JsError::new(&format!("filters: {e}")))?;
        let montage: Option<MontageSpec> = serde_json::from_str(montage_json)
            .map_err(|e| JsError::new(&format!("montage: {e}")))?;

        let chain = FilterChain::design(&specs, self.reader.sfreq());
        let compiled = montage.map(|m| m.compile(self.reader.channel_names()));

        let cache = self.reader.decode_view(
            t0, t1, target_points, None,
            compiled.as_deref(),
            if chain.is_empty() { None } else { Some(&chain) },
            None,
        );
        Ok(TraceView { cache })
    }

    /// Welch PSD of one channel over `[t0, t1]`, at full resolution.
    pub fn psd(&self, ch: usize, t0: f64, t1: f64) -> Result<Spectrum, JsError> {
        let n = self.reader.n_samples();
        let (i0, i1) = phasic_core::io::sample_range(self.reader.sfreq(), n, t0, t1);
        let raw = self.reader.read_raw(i0, i1);
        let sig = raw.get(ch).ok_or_else(|| JsError::new("channel out of range"))?;
        let sig: Vec<f64> = sig.iter().map(|&v| v as f64).collect();
        let nperseg = phasic_core::dsp::default_nperseg(sig.len());
        let p = phasic_core::dsp::welch(&sig, self.reader.sfreq() as f64, nperseg, nperseg / 2);
        Ok(Spectrum { freqs: p.freqs, psd: p.psd })
    }
}

/// One decoded window: the same `PlotCache` the desktop plot draws from.
#[wasm_bindgen]
pub struct TraceView {
    cache: phasic_core::data::PlotCache,
}

#[wasm_bindgen]
impl TraceView {
    #[wasm_bindgen(getter)]
    pub fn n_points(&self) -> usize { self.cache.n_points() }

    #[wasm_bindgen(getter)]
    pub fn n_channels(&self) -> usize { self.cache.n_channels }

    #[wasm_bindgen(getter)]
    pub fn row_height_uv(&self) -> f64 { self.cache.row_height_uv }

    #[wasm_bindgen(getter)]
    pub fn channel_names(&self) -> Vec<String> { self.cache.channel_names.clone() }

    /// Sample values for one channel, in µV.
    pub fn samples(&self, ch: usize) -> Vec<f32> {
        self.cache.trace(ch).map(|s| s.to_vec()).unwrap_or_default()
    }

    /// Interleaved `[t, v]` pairs for one channel — the exact vertex layout
    /// `phasic_core::trace` defines (`VERT_STRIDE = 2`), ready to upload as a vertex buffer.
    /// `t` is relative to the window's first sample, matching the desktop renderer's epoch.
    pub fn vertices(&self, ch: usize) -> Vec<f32> {
        let Some(tr) = self.cache.trace(ch) else { return Vec::new() };
        let epoch = self.cache.timestamps.first().copied().unwrap_or(0.0);
        let mut out = Vec::with_capacity(tr.len() * 2);
        for (i, v) in tr.iter().enumerate() {
            out.push((self.cache.timestamps.get(i).copied().unwrap_or(0.0) - epoch) as f32);
            out.push(*v);
        }
        out
    }

    /// Absolute window timestamps, in seconds.
    pub fn timestamps(&self) -> Vec<f64> { self.cache.timestamps.clone() }

    /// Per-channel µV extent over this window, as `[min, max]` pairs.
    pub fn extent(&self, ch: usize) -> Vec<f64> {
        match (self.cache.data_min_uv.get(ch), self.cache.data_max_uv.get(ch)) {
            (Some(&lo), Some(&hi)) => vec![lo, hi],
            _ => Vec::new(),
        }
    }
}

/// A Welch power spectral density.
#[wasm_bindgen]
pub struct Spectrum {
    freqs: Vec<f64>,
    psd:   Vec<f64>,
}

#[wasm_bindgen]
impl Spectrum {
    #[wasm_bindgen(getter)]
    pub fn freqs(&self) -> Vec<f64> { self.freqs.clone() }

    #[wasm_bindgen(getter)]
    pub fn psd(&self) -> Vec<f64> { self.psd.clone() }
}
