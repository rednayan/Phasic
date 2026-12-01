//! `wasm-bindgen` surface over [`phasic_core`] — the only thing the web viewer links.
//!
//! Deliberately a separate crate from `phasic-core`: the desktop app depends on the core, and
//! it has no business pulling `wasm-bindgen` into its dependency tree to do so.
//!
//! # What this exposes, and what it does not
//!
//! The six verbs the web scope covers (see `docs/roadmap/web-plan.md`): open a recording from
//! bytes, read its metadata, decode a window with an optional filter chain and montage, take
//! the trace geometry for a channel, and compute a Welch PSD.  Nothing about rendering, files,
//! or the DOM — TS owns all of that.
//!
//! Two entry points, because the formats differ in shape: [`Recording`] for BDF/EDF (one
//! recording, N channels) and [`XdfSession`] for XDF (**many streams**, heterogeneous rates,
//! one session clock, plus markers).  Both decode through the same shared bodies below, so
//! neither can drift from the other or from the desktop app.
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
        decode_source(&self.reader, t0, t1, target_points, filters_json, montage_json)
    }

    /// Welch PSD of one channel over `[t0, t1]`, at full resolution.
    pub fn psd(&self, ch: usize, t0: f64, t1: f64) -> Result<Spectrum, JsError> {
        psd_source(&self.reader, ch, t0, t1)
    }
}

// ── shared bodies ───────────────────────────────────────────────────────────────────
//
// Written against `dyn SignalSource` so a BDF/EDF recording and an XDF stream go through
// one implementation.  Two copies of "compile the specs, decode, wrap" is exactly the kind
// of duplication that lets two paths drift into disagreeing about a recording.

fn decode_source(
    src:           &dyn SignalSource,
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

    let chain = FilterChain::design(&specs, src.sfreq());
    let compiled = montage.map(|m| m.compile(src.channel_names()));

    let cache = src.decode_view(
        t0, t1, target_points, None,
        compiled.as_deref(),
        if chain.is_empty() { None } else { Some(&chain) },
        None,
    );
    Ok(TraceView { cache })
}

fn psd_source(src: &dyn SignalSource, ch: usize, t0: f64, t1: f64) -> Result<Spectrum, JsError> {
    let n = src.n_samples();
    let (i0, i1) = phasic_core::io::sample_range(src.sfreq(), n, t0, t1);
    let raw = src.read_raw(i0, i1);
    let sig = raw.get(ch).ok_or_else(|| JsError::new("channel out of range"))?;
    let sig: Vec<f64> = sig.iter().map(|&v| v as f64).collect();
    let nperseg = phasic_core::dsp::default_nperseg(sig.len());
    let p = phasic_core::dsp::welch(&sig, src.sfreq() as f64, nperseg, nperseg / 2);
    Ok(Spectrum { freqs: p.freqs, psd: p.psd })
}

/// An open XDF recording — **many** streams on one session clock.
///
/// XDF is why the core was extracted whole rather than split into a minimal kernel: there is
/// no maintained TypeScript XDF reader, and writing the first one would have meant clock
/// resets, clock-offset chunks, dejittering and heterogeneous rates all over again. This is
/// the same reader the desktop app uses, against the same conformance fixtures.
#[wasm_bindgen]
pub struct XdfSession {
    file: phasic_core::io::xdf::XdfFile,
}

#[wasm_bindgen]
impl XdfSession {
    /// Open from bytes, decoding every signal stream. Marker streams are always decoded —
    /// they are small, and they are what makes the signal legible.
    #[wasm_bindgen(constructor)]
    pub fn new(bytes: Vec<u8>) -> Result<XdfSession, JsError> {
        let file = phasic_core::io::xdf::read_bytes(&bytes, &[])
            .map_err(|e| JsError::new(&e.to_string()))?;
        Ok(XdfSession { file })
    }

    #[wasm_bindgen(getter)]
    pub fn n_streams(&self) -> usize { self.file.streams.len() }

    /// Per-stream metadata as JSON, in stream-id order.
    #[wasm_bindgen(getter)]
    pub fn streams_json(&self) -> String {
        let v: Vec<_> = self.file.streams.iter().enumerate().map(|(i, s)| serde_json::json!({
            "index":         i,
            "id":            s.id(),
            "name":          s.name(),
            "type":          s.stream_type(),
            "sfreq":         s.sfreq(),
            "n_channels":    s.channel_names().len(),
            "duration_s":    s.duration_s(),
            "time_origin_s": s.time_origin_s(),
            "channel_names": s.channel_names(),
        })).collect();
        serde_json::to_string(&v).unwrap_or_else(|_| "[]".into())
    }

    /// Every marker stream's events, merged and sorted, **on the session clock** — so a
    /// consumer subtracts a stream's `time_origin_s` to place them against that stream.
    #[wasm_bindgen(getter)]
    pub fn markers_json(&self) -> String {
        let v: Vec<_> = self.file.markers.iter().map(|m| serde_json::json!({
            "onset_s": m.onset_s, "duration_s": m.duration_s, "text": m.text,
        })).collect();
        serde_json::to_string(&v).unwrap_or_else(|_| "[]".into())
    }

    /// Streams present in the file that could not be opened, with the reason. Exposed so a
    /// picker can *show* a skipped stream rather than silently omitting it.
    #[wasm_bindgen(getter)]
    pub fn unsupported_json(&self) -> String {
        let v: Vec<_> = self.file.unsupported.iter().map(|(info, why)| serde_json::json!({
            "id": info.id, "name": info.name, "type": info.stream_type, "reason": why,
        })).collect();
        serde_json::to_string(&v).unwrap_or_else(|_| "[]".into())
    }

    pub fn decode(
        &self,
        stream:        usize,
        t0:            f64,
        t1:            f64,
        target_points: usize,
        filters_json:  &str,
        montage_json:  &str,
    ) -> Result<TraceView, JsError> {
        let s = self.file.streams.get(stream).ok_or_else(|| JsError::new("stream out of range"))?;
        decode_source(s, t0, t1, target_points, filters_json, montage_json)
    }

    pub fn psd(&self, stream: usize, ch: usize, t0: f64, t1: f64) -> Result<Spectrum, JsError> {
        let s = self.file.streams.get(stream).ok_or_else(|| JsError::new("stream out of range"))?;
        psd_source(s, ch, t0, t1)
    }
}

/// Peek at an XDF file's streams without decoding any samples — what a picker needs.
#[wasm_bindgen]
pub fn xdf_scan(bytes: &[u8]) -> Result<String, JsError> {
    let infos = phasic_core::io::xdf::scan_bytes(bytes).map_err(|e| JsError::new(&e.to_string()))?;
    let v: Vec<_> = infos.iter().map(|s| serde_json::json!({
        "id": s.id, "name": s.name, "type": s.stream_type,
        "n_channels": s.channel_count, "nominal_srate": s.nominal_srate,
    })).collect();
    serde_json::to_string(&v).map_err(|e| JsError::new(&e.to_string()))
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

/// Causal streaming IIR filter + spike-resistant log-space auto-scaler for live LSL panes.
///
/// Shares the exact `FilterChain`, `FilterState` (with steady-state DC priming),
/// `spread_p2_p98`, `row_height_from_spreads`, and `step_auto_scale` that Phasic Desktop uses.
#[wasm_bindgen]
pub struct LiveProcessor {
    sfreq:     f32,
    channels:  usize,
    chain:     FilterChain,
    states:    Vec<phasic_core::dsp::FilterState>,
    committed: Option<f64>,
    ema:       Option<f64>,
    scratch:   Vec<f32>,
    ch_buf:    Vec<f64>,
}

#[wasm_bindgen]
impl LiveProcessor {
    /// Create a live processor for `channels` channels at `sfreq` Hz with a JSON array of
    /// `FilterSpec` (`[]` for raw / unfiltered).
    #[wasm_bindgen(constructor)]
    pub fn new(channels: usize, sfreq: f32, filters_json: &str) -> Result<LiveProcessor, JsError> {
        let specs: Vec<FilterSpec> = serde_json::from_str(filters_json)
            .map_err(|e| JsError::new(&format!("filters: {e}")))?;
        let fs = if sfreq.is_finite() && sfreq > 0.0 { sfreq } else { 250.0 };
        let chain = FilterChain::design(&specs, fs);
        let states = (0..channels).map(|_| chain.stream_state()).collect();
        Ok(LiveProcessor {
            sfreq: fs,
            channels,
            chain,
            states,
            committed: None,
            ema: None,
            scratch: Vec::new(),
            ch_buf: Vec::new(),
        })
    }

    /// Replace the active filter chain (resets filter states and auto-scale memory).
    pub fn set_filters(&mut self, filters_json: &str) -> Result<(), JsError> {
        let specs: Vec<FilterSpec> = serde_json::from_str(filters_json)
            .map_err(|e| JsError::new(&format!("filters: {e}")))?;
        self.chain = FilterChain::design(&specs, self.sfreq);
        self.states = (0..self.channels).map(|_| self.chain.stream_state()).collect();
        self.committed = None;
        self.ema = None;
        Ok(())
    }

    /// Filter an interleaved block (`n_samples * channels`) in-order through the causal IIR
    /// cascade, returning the filtered interleaved `f32` block.
    pub fn process_interleaved(&mut self, samples: &[f32]) -> Vec<f32> {
        if self.channels == 0 || samples.is_empty() || self.chain.is_empty() {
            return samples.to_vec();
        }
        let n_samples = samples.len() / self.channels;
        if n_samples == 0 {
            return Vec::new();
        }
        let mut out = vec![0.0f32; n_samples * self.channels];
        self.ch_buf.resize(n_samples, 0.0);
        for c in 0..self.channels {
            for s in 0..n_samples {
                let v = samples[s * self.channels + c];
                self.ch_buf[s] = if v.is_finite() { v as f64 } else { 0.0 };
            }
            self.states[c].process(&self.chain, &mut self.ch_buf[..n_samples]);
            for s in 0..n_samples {
                out[s * self.channels + c] = self.ch_buf[s] as f32;
            }
        }
        out
    }

    /// Update the spike-resistant log-space auto-scaler from a flat `[ch0..., ch1...]` buffer
    /// of `n_vis` visible channels (each of length `len_per_ch`) and return the committed
    /// round-ladder row height.
    pub fn step_scale(&mut self, flat_vis: &[f32], n_vis: usize, dt: f64) -> f64 {
        if n_vis == 0 || flat_vis.is_empty() {
            return self.committed.unwrap_or(100.0);
        }
        let len = flat_vis.len() / n_vis;
        if len < 4 {
            return self.committed.unwrap_or(100.0);
        }
        let mut spreads = Vec::with_capacity(n_vis);
        for c in 0..n_vis {
            let slice = &flat_vis[c * len..(c + 1) * len];
            spreads.push(phasic_core::data::stats::spread_p2_p98(slice, &mut self.scratch));
        }
        let Some(fresh) = phasic_core::data::row_height_from_spreads(&spreads) else {
            return self.committed.unwrap_or(100.0);
        };
        let (committed, ema) = phasic_core::data::step_auto_scale(
            self.committed,
            self.ema,
            fresh,
            dt.clamp(0.01, 2.0),
            2.5,
            1.35,
        );
        self.committed = Some(committed);
        self.ema = Some(ema);
        committed
    }

    /// Clear auto-scale memory (e.g. when switching channels or pressing Auto).
    pub fn reset_scale(&mut self) {
        self.committed = None;
        self.ema = None;
    }
}
