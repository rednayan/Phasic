//! Filter specs, biquad sections, and the compiled cascade.
//!
//! No UI/IO dependencies — plain data + math, unit-tested in isolation.  A `FilterSpec` is the
//! serialisable, undoable edit that lives in `Edits`; a `FilterChain` is the compiled cascade
//! derived from a spec list + sample rate, cached on a `Document`.
//!
//! Adding a new filter type is a two-line change: one `FilterKind` variant and one arm in
//! `FilterChain::design`.  Everything downstream (apply / warmup / decode / UI) is
//! type-agnostic.
//!
//! Split out of `dsp/mod.rs` at web-plan Phase 1.1 — `phasic-core` content.

use std::f64::consts::PI;

/// One filter's type and its parameters.  `order` is the Butterworth order
/// (rounded up to the next even number, min 2) realised as a cascade of
/// second-order sections.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum FilterKind {
    /// Removes frequencies below `cutoff_hz` (DC / baseline drift).
    HighPass { cutoff_hz: f64, order: u32 },
    /// Removes frequencies above `cutoff_hz` (high-frequency noise).
    LowPass  { cutoff_hz: f64, order: u32 },
    /// Keeps the band between `low_hz` and `high_hz` (high-pass then low-pass).
    BandPass { low_hz: f64, high_hz: f64, order: u32 },
    /// Removes a narrow band around `freq_hz` (e.g. 50/60 Hz line noise); `q`
    /// sets the notch width (higher = narrower).
    Notch    { freq_hz: f64, q: f64 },
}

/// A single filter in the chain: its kind, enable flag, and optional per-filter
/// modality scope (`None` inherits the chain's global `FilterScope`).
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct FilterSpec {
    pub kind:    FilterKind,
    pub enabled: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope:   Option<FilterScope>,
}

impl FilterSpec {
    pub fn new(kind: FilterKind) -> Self {
        Self { kind, enabled: true, scope: None }
    }

    pub fn with_scope(kind: FilterKind, scope: FilterScope) -> Self {
        Self { kind, enabled: true, scope: Some(scope) }
    }
}

/// Which channel modalities a [`FilterChain`] or [`FilterSpec`] applies to when mixed
/// modalities are present (e.g. clinical PSG with EEG + EOG + EMG + ECG + Resp + SpO₂,
/// or BIDS BioSemi with EEG + Status trigger).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default, serde::Serialize, serde::Deserialize)]
pub enum FilterScope {
    /// Scalp EEG channels only — matches MNE-Python's `raw.filter(picks="data")`.
    /// When used as a global chain scope, falls back to all channels if none are EEG.
    #[default]
    Eeg,
    /// Electrical biopotentials (`EEG`, `EOG`, `EMG`, `ECG`) — protects `Resp`, `SpO₂`,
    /// IMU, and `Misc`/trigger channels. Falls back to all channels when global and none match.
    Exg,
    /// Every channel in the recording.
    All,
    /// Electrooculography channels only (strict — never falls back to EEG when absent).
    Eog,
    /// Electromyography channels only (strict — never falls back to EEG when absent).
    Emg,
    /// Electrocardiography channels only (strict — never falls back to EEG when absent).
    Ecg,
    /// Respiration channels only (strict — never falls back to EEG when absent).
    Resp,
}

impl FilterScope {
    pub fn label(self) -> &'static str {
        match self {
            Self::Eeg  => "EEG",
            Self::Exg  => "ExG",
            Self::All  => "All",
            Self::Eog  => "EOG",
            Self::Emg  => "EMG",
            Self::Ecg  => "ECG",
            Self::Resp => "Resp",
        }
    }

    #[inline]
    fn matches_kind(self, k: crate::signal::ChannelKind) -> bool {
        use crate::signal::ChannelKind as K;
        match self {
            Self::Eeg  => k == K::Eeg,
            Self::Exg  => matches!(k, K::Eeg | K::Eog | K::Emg | K::Ecg),
            Self::All  => true,
            Self::Eog  => k == K::Eog,
            Self::Emg  => k == K::Emg,
            Self::Ecg  => k == K::Ecg,
            Self::Resp => k == K::Resp,
        }
    }

    /// Build a per-channel filter mask from channel kinds.  For global `Eeg`/`Exg`
    /// scopes, falls back to all-`true` when zero channels match (e.g. a pure IMU stream).
    /// Specific auxiliary scopes (`Eog`/`Emg`/`Ecg`/`Resp`) are always strict.
    pub fn mask_kinds<I>(self, kinds: I) -> Vec<bool>
    where
        I: IntoIterator<Item = crate::signal::ChannelKind>,
    {
        let ks: Vec<_> = kinds.into_iter().collect();
        if self == Self::All || ks.is_empty() {
            return vec![true; ks.len()];
        }
        let m: Vec<bool> = ks.iter().map(|&k| self.matches_kind(k)).collect();
        if matches!(self, Self::Eeg | Self::Exg) && !m.iter().any(|&b| b) {
            vec![true; ks.len()]
        } else {
            m
        }
    }

    /// Strict per-channel mask (no fallback when zero channels match).  Used for
    /// per-filter modality overrides so a PSG `EMG 10–70 Hz` filter never spills onto
    /// scalp EEG when a recording has no EMG channels.
    pub fn mask_kinds_strict<I>(self, kinds: I) -> Vec<bool>
    where
        I: IntoIterator<Item = crate::signal::ChannelKind>,
    {
        let ks: Vec<_> = kinds.into_iter().collect();
        if self == Self::All || ks.is_empty() {
            return vec![true; ks.len()];
        }
        ks.iter().map(|&k| self.matches_kind(k)).collect()
    }
}

/// Normalised second-order-section coefficients (`a0` divided out).  Immutable —
/// the per-pass runtime state lives separately in `BiquadState` so a chain can be
/// shared (`Arc`) and applied from several threads without interior mutability.
#[derive(Clone, Copy)]
struct BiquadCoeffs {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
}

/// Direct-Form-II-transposed state for one section.  `f64` throughout for
/// numerical stability even when I/O is `f32`.
#[derive(Clone, Copy, Default)]
struct BiquadState {
    s1: f64,
    s2: f64,
}

impl BiquadState {
    /// The state a section settles into after a long constant input `x` — so starting from
    /// it, a constant input produces its steady output from the first sample (no transient).
    /// DF2T fixed point: `y = g·x` with `g = Σb / (1 + a1 + a2)`, then
    /// `s2 = b2·x − a2·y`, `s1 = b1·x − a1·y + s2`.
    fn steady(c: &BiquadCoeffs, x: f64) -> Self {
        let den = 1.0 + c.a1 + c.a2;
        if !x.is_finite() || den.abs() < 1e-12 {
            return Self::default();
        }
        let y  = x * (c.b0 + c.b1 + c.b2) / den;
        let s2 = c.b2 * x - c.a2 * y;
        let s1 = c.b1 * x - c.a1 * y + s2;
        BiquadState { s1, s2 }
    }

    /// Process one sample through `c` (DF2T), advancing the state.
    #[inline]
    fn step(&mut self, c: &BiquadCoeffs, x: f64) -> f64 {
        let y = c.b0 * x + self.s1;
        self.s1 = c.b1 * x - c.a1 * y + self.s2;
        self.s2 = c.b2 * x - c.a2 * y;
        y
    }
}

/// A compiled cascade of biquad sections plus the sample rate it was designed
/// for and an estimated settling margin.  Built once from `&[FilterSpec]`, then
/// applied to per-channel sample buffers during decode and export.
pub struct FilterChain {
    sections: Vec<BiquadCoeffs>,
    /// Estimated samples needed for the filter to settle (the read-margin to
    /// discard each side of a display window).
    warmup:   usize,
    /// Optional per-channel filter mask (`true` = filter this channel, `false` =
    /// pass through untouched). `None` = filter every channel.
    mask:     Option<Vec<bool>>,
    /// Optional per-channel compiled cascades used when individual `FilterSpec`s carry
    /// distinct modality `scope`s (e.g. clinical PSG: EEG 0.3–35 Hz, EMG 10–70 Hz).
    per_ch:   Option<Vec<Vec<BiquadCoeffs>>>,
}

fn run_sections(sections: &[BiquadCoeffs], buf: &mut [f64]) {
    for c in sections {
        let Some(&x0) = buf.first() else { return };
        let mut st = BiquadState::steady(c, x0);
        for x in buf.iter_mut() {
            *x = st.step(c, *x);
        }
    }
}

fn apply_zero_phase_sections(sections: &[BiquadCoeffs], warmup: usize, buf: &mut [f64]) {
    if sections.is_empty() || buf.is_empty() {
        return;
    }
    let n = buf.len();
    let pad = warmup.min(n - 1);
    if pad == 0 {
        run_sections(sections, buf);
        buf.reverse();
        run_sections(sections, buf);
        buf.reverse();
        return;
    }
    let (first, last) = (buf[0], buf[n - 1]);
    let mut ext = Vec::with_capacity(n + 2 * pad);
    ext.extend((1..=pad).rev().map(|k| 2.0 * first - buf[k]));
    ext.extend_from_slice(buf);
    ext.extend((1..=pad).map(|k| 2.0 * last - buf[n - 1 - k]));
    run_sections(sections, &mut ext);
    ext.reverse();
    run_sections(sections, &mut ext);
    ext.reverse();
    buf.copy_from_slice(&ext[pad..pad + n]);
}

fn compile_spec_sections(spec: &FilterSpec, fs: f64, out: &mut Vec<BiquadCoeffs>) {
    match spec.kind {
        FilterKind::HighPass { cutoff_hz, order } => {
            butterworth(Pass::High, cutoff_hz, order, fs, out);
        }
        FilterKind::LowPass { cutoff_hz, order } => {
            butterworth(Pass::Low, cutoff_hz, order, fs, out);
        }
        FilterKind::BandPass { low_hz, high_hz, order } => {
            butterworth_bandpass(low_hz, high_hz, order, fs, out);
        }
        FilterKind::Notch { freq_hz, q } => {
            out.push(notch_section(freq_hz, q, fs));
        }
    }
}

impl FilterChain {
    /// Compile the enabled specs into a biquad cascade for `sfreq`.  Disabled
    /// specs are skipped; an all-disabled/empty list yields an empty (identity)
    /// chain.
    pub fn design(specs: &[FilterSpec], sfreq: f32) -> FilterChain {
        let fs = sfreq as f64;
        let mut sections = Vec::new();
        for spec in specs {
            if !spec.enabled {
                continue;
            }
            compile_spec_sections(spec, fs, &mut sections);
        }
        let warmup = compute_warmup_from_sections(&sections, fs);
        FilterChain { sections, warmup, mask: None, per_ch: None }
    }

    /// Compile `specs` with per-filter modality scoping against `kinds`.
    /// Falls back to the single-cascade fast path when no enabled spec overrides `scope`.
    pub fn design_for_kinds(
        specs:         &[FilterSpec],
        default_scope: FilterScope,
        kinds:         &[crate::signal::ChannelKind],
        sfreq:         f32,
    ) -> FilterChain {
        let has_override = specs.iter().any(|s| s.enabled && s.scope.is_some());
        if !has_override || kinds.is_empty() {
            let mask = default_scope.mask_kinds(kinds.iter().copied());
            return Self::design(specs, sfreq).with_mask(mask);
        }
        let fs = sfreq as f64;
        let default_mask = default_scope.mask_kinds(kinds.iter().copied());
        let mut per_ch: Vec<Vec<BiquadCoeffs>> = vec![Vec::new(); kinds.len()];
        let mut all_sections = Vec::new();

        for spec in specs {
            if !spec.enabled {
                continue;
            }
            let mut spec_secs = Vec::new();
            compile_spec_sections(spec, fs, &mut spec_secs);
            if spec_secs.is_empty() {
                continue;
            }
            let ch_mask = match spec.scope {
                Some(sc) => sc.mask_kinds_strict(kinds.iter().copied()),
                None     => default_mask.clone(),
            };
            let mut any_hit = false;
            for (ch, &hit) in ch_mask.iter().enumerate() {
                if hit {
                    per_ch[ch].extend_from_slice(&spec_secs);
                    any_hit = true;
                }
            }
            if any_hit {
                all_sections.extend_from_slice(&spec_secs);
            }
        }
        let warmup = per_ch.iter()
            .map(|s| compute_warmup_from_sections(s, fs))
            .max()
            .unwrap_or(0);
        let mask: Vec<bool> = per_ch.iter().map(|s| !s.is_empty()).collect();
        let mask_opt = if mask.iter().all(|&b| b) { None } else { Some(mask) };
        FilterChain {
            sections: all_sections,
            warmup,
            mask: mask_opt,
            per_ch: Some(per_ch),
        }
    }

    /// Zero-phase perceptual spectral shaping cascade for ASR detection
    /// (Mullen et al. 2015; Kothe & Jung 2016; EEGLAB `asr_calibrate`).
    ///
    /// Designed so that applying [`apply_zero_phase`](Self::apply_zero_phase)
    /// produces squared magnitude `|H(f)|²` matching Kothe's EEG weighting:
    /// - `< 2 Hz` (EOG blinks / drift): boosted `~2.5–3×`
    /// - `3–13 Hz` (theta / alpha brain rhythms): attenuated `~0.39–0.51×`
    /// - `16–40 Hz` (beta): `~0.75–1.1×`
    /// - `> 50 Hz` (EMG muscle): boosted `~1.8–3×`
    ///
    /// Built from unconditionally stable RBJ second-order biquads (poles strictly
    /// inside the unit circle at every sample rate `128–2048+ Hz`).
    pub fn asr_shaping(sfreq: f32) -> FilterChain {
        let fs = sfreq as f64;
        if !fs.is_finite() || fs <= 0.0 {
            return FilterChain { sections: Vec::new(), warmup: 0, mask: None, per_ch: None };
        }
        let nyq = 0.5 * fs;
        let mut sections = Vec::with_capacity(3);
        if nyq > 2.2 {
            sections.push(rbj_lowshelf(1.8, 4.8, 0.9, fs));
        }
        if nyq > 8.5 {
            sections.push(rbj_peaking(7.2, -5.0, 0.65, fs));
        }
        if nyq > 58.0 {
            sections.push(rbj_highshelf(52.0, 4.8, 0.9, fs));
        }
        let warmup = compute_warmup_from_sections(&sections, fs);
        FilterChain { sections, warmup, mask: None, per_ch: None }
    }

    /// Attach a per-channel filter mask (`true` = filter, `false` = passthrough).
    /// Drops the mask when every channel is enabled so the common path stays free.
    pub fn with_mask(mut self, mask: Vec<bool>) -> Self {
        self.mask = if mask.iter().all(|&b| b) { None } else { Some(mask) };
        self
    }

    /// Whether channel `ch` should be filtered by this chain.
    #[inline]
    pub fn should_filter(&self, ch: usize) -> bool {
        self.mask.as_ref().is_none_or(|m| m.get(ch).copied().unwrap_or(true))
    }

    /// Number of compiled second-order (biquad) sections in this cascade.
    pub fn section_count(&self) -> usize {
        self.sections.len()
    }

    /// True when the chain has no sections (no enabled filters) or masks out every
    /// channel — callers use the untouched fast path in that case.
    pub fn is_empty(&self) -> bool {
        self.sections.is_empty() || self.mask.as_ref().is_some_and(|m| m.iter().all(|&b| !b))
    }

    /// Samples to read (and then discard) on each side of a display window so the
    /// filter has settled by the time the visible region begins.
    pub fn warmup_samples(&self) -> usize {
        self.warmup
    }

    /// Apply the cascade forward through `buf` (mutating in place), each section's state
    /// started at **steady state for its first input sample** (scipy's `lfilter_zi`), so a
    /// DC level already present at the start doesn't ring as if it were a step from zero.
    fn run(&self, buf: &mut [f64]) {
        run_sections(&self.sections, buf);
    }

    /// Zero-phase filtering (filtfilt) for channel `ch`, honoring per-filter modality
    /// scopes when compiled via [`design_for_kinds`](Self::design_for_kinds).
    pub fn apply_zero_phase_ch(&self, ch: usize, buf: &mut [f64]) {
        if let Some(per) = &self.per_ch {
            if let Some(secs) = per.get(ch) {
                apply_zero_phase_sections(secs, self.warmup, buf);
            }
            return;
        }
        if self.should_filter(ch) {
            self.apply_zero_phase(buf);
        }
    }

    /// Zero-phase filtering (filtfilt): forward then reverse pass, cancelling
    /// phase distortion at the cost of squaring the magnitude response (so the
    /// effective order is doubled — expected for a viewer).  No-op when empty.
    pub fn apply_zero_phase(&self, buf: &mut [f64]) {
        apply_zero_phase_sections(&self.sections, self.warmup, buf);
    }

    /// Zero-phase filtering with **even (symmetric) mirror reflection** at both edges
    /// (`buf[k]` / `buf[n - 1 - k]`).  Unlike odd reflection (`2*end - buf`), even
    /// reflection preserves the exact signal mean/DC across the boundary even when the
    /// recording ends mid-oscillation — avoiding artificial low-frequency boundary steps
    /// that would otherwise be amplified by ASR's `< 2 Hz` perceptual shaping low-shelf.
    pub fn apply_zero_phase_even(&self, buf: &mut [f64]) {
        if self.sections.is_empty() || buf.is_empty() {
            return;
        }
        let n   = buf.len();
        let pad = self.warmup.min(n - 1);
        if pad == 0 {
            self.run(buf);
            buf.reverse();
            self.run(buf);
            buf.reverse();
            return;
        }
        let mut ext = Vec::with_capacity(n + 2 * pad);
        ext.extend((1..=pad).rev().map(|k| buf[k]));
        ext.extend_from_slice(buf);
        ext.extend((1..=pad).map(|k| buf[n - 1 - k]));
        self.run(&mut ext);
        ext.reverse();
        self.run(&mut ext);
        ext.reverse();
        buf.copy_from_slice(&ext[pad..pad + n]);
    }

    /// A fresh streaming state for this chain (every section zeroed) — see [`FilterState`].
    /// Keep one per channel and feed it successive blocks as they arrive.
    pub fn stream_state(&self) -> FilterState {
        FilterState { sections: vec![BiquadState::default(); self.sections.len()], primed: false }
    }

    /// Evaluate the exact complex causal frequency response `H(e^{j 2π f / fs})`
    /// of this biquad cascade at frequency `freq_hz` (may be positive or negative).
    /// Returns `(re, im)`.
    pub fn frequency_response(&self, freq_hz: f64, fs: f64) -> (f64, f64) {
        if self.sections.is_empty() || fs <= 0.0 {
            return (1.0, 0.0);
        }
        let w = 2.0 * std::f64::consts::PI * freq_hz / fs;
        // z^{-1} = cos(w) - j sin(w), z^{-2} = cos(2w) - j sin(2w).
        let (s1, c1) = w.sin_cos();
        let (s2, c2) = (2.0 * w).sin_cos();
        let (mut hr, mut hi) = (1.0f64, 0.0f64);
        for c in &self.sections {
            let nr = c.b0 + c.b1 * c1 + c.b2 * c2;
            let ni = -c.b1 * s1 - c.b2 * s2;
            let dr = 1.0 + c.a1 * c1 + c.a2 * c2;
            let di = -c.a1 * s1 - c.a2 * s2;
            let d2 = (dr * dr + di * di).max(1e-30);
            let sr = (nr * dr + ni * di) / d2;
            let si = (ni * dr - nr * di) / d2;
            let next_r = hr * sr - hi * si;
            let next_i = hr * si + hi * sr;
            hr = next_r;
            hi = next_i;
        }
        (hr, hi)
    }
}

/// Persistent per-section state for **streaming (causal, forward-only)** filtering — the
/// stateful companion to the stateless [`FilterChain`].
///
/// [`apply_zero_phase`](FilterChain::apply_zero_phase) is a whole-buffer filtfilt: it looks both
/// forward and backward to cancel phase, which is only possible with the entire signal in hand —
/// right for a file, impossible for a stream that has no future yet.  `FilterState` instead
/// carries `s1/s2` across calls, so a **live** stream can be filtered block by block as samples
/// arrive.  It is a single forward pass: causal (introduces the usual phase lag, never touches a
/// future sample) rather than zero-phase.  The coefficients stay in the shared, immutable chain;
/// only this state advances.
pub struct FilterState {
    sections: Vec<BiquadState>,
    /// Whether the states have been seeded from the stream's first sample yet.
    primed:   bool,
}

impl FilterState {
    /// Filter `buf` in place through `chain`, forward-only, carrying state across calls so that
    /// splitting a signal into blocks yields exactly the same result as filtering it whole.
    ///
    /// Applied section-by-section over the whole block (each section's persistent state advances
    /// across it) — identical to a per-sample cascade because the sections are linear and in
    /// series, but cache-friendlier.  A `chain` whose section count no longer matches (its specs
    /// changed) resets the state to fit, re-priming on the next sample.  Empty chain = no-op.
    ///
    /// The very first block **primes** each section at steady state for its first input sample
    /// (as if that level had always been there).  A live amplifier commonly sits at a DC offset
    /// of tens of mV; started from zero, a high-pass turned that offset into a decaying
    /// transient thousands of µV tall that dominated the live auto-scale for ~30 s.
    pub fn process(&mut self, chain: &FilterChain, buf: &mut [f64]) {
        if chain.sections.len() != self.sections.len() {
            self.sections = vec![BiquadState::default(); chain.sections.len()];
            self.primed   = false;
        }
        let prime = !self.primed && !buf.is_empty();
        if prime { self.primed = true; }
        for (c, st) in chain.sections.iter().zip(self.sections.iter_mut()) {
            if prime { *st = BiquadState::steady(c, buf[0]); }
            for x in buf.iter_mut() {
                *x = st.step(c, *x);
            }
        }
    }
}

/// Low- vs high-pass selector for the shared Butterworth designer.
#[derive(Clone, Copy)]
enum Pass { Low, High }

/// Append the second-order sections of a Butterworth low/high-pass at `cutoff`
/// (Hz) to `out`.  `order` is rounded up to the next even number (min 2); each
/// section is an RBJ-cookbook biquad whose Q places the Butterworth poles.  Low-
/// and high-pass share the denominator (poles); only the numerator (zeros) differ.
fn butterworth(pass: Pass, cutoff: f64, order: u32, fs: f64, out: &mut Vec<BiquadCoeffs>) {
    let nyq = fs * 0.5;
    let f0 = cutoff.clamp(1e-4, nyq * 0.999);
    // Even order, at least 2.
    let order = (order.max(2) + 1) & !1;
    let n_sections = order / 2;

    let w0 = 2.0 * PI * f0 / fs;
    let (sin_w0, cos_w0) = w0.sin_cos();

    for k in 0..n_sections {
        // Butterworth section Q: poles equally spaced on the unit circle.
        let theta = PI * (2 * k + 1) as f64 / (2.0 * order as f64);
        let q = 1.0 / (2.0 * theta.cos());
        let alpha = sin_w0 / (2.0 * q);

        let (b0, b1, b2) = match pass {
            Pass::High => ((1.0 + cos_w0) / 2.0, -(1.0 + cos_w0), (1.0 + cos_w0) / 2.0),
            Pass::Low  => ((1.0 - cos_w0) / 2.0,   1.0 - cos_w0,  (1.0 - cos_w0) / 2.0),
        };
        let a0 = 1.0 + alpha;
        let a1 = -2.0 * cos_w0;
        let a2 = 1.0 - alpha;

        out.push(BiquadCoeffs {
            b0: b0 / a0,
            b1: b1 / a0,
            b2: b2 / a0,
            a1: a1 / a0,
            a2: a2 / a0,
        });
    }
}

/// Complex division `(ar + j·ai) / (br + j·bi)`.
#[inline]
fn cdiv((ar, ai): (f64, f64), (br, bi): (f64, f64)) -> (f64, f64) {
    let d = (br * br + bi * bi).max(1e-30);
    ((ar * br + ai * bi) / d, (ai * br - ar * bi) / d)
}

/// Principal complex square root of `re + j·im`.
#[inline]
fn csqrt(re: f64, im: f64) -> (f64, f64) {
    let r = re.hypot(im);
    let x = ((r + re).max(0.0) * 0.5).sqrt();
    let y = ((r - re).max(0.0) * 0.5).sqrt().copysign(im);
    (x, y)
}

/// Append the second-order sections of an exact bilinear-transformed Butterworth
/// band-pass between `low_hz` and `high_hz` (matching `scipy.signal.butter(order,
/// [low, high], btype="bandpass", output="sos")`).  Produces `order` biquad sections
/// (`2 * order` poles), preserving unity passband gain even on narrow physiological
/// bands (e.g. 8–12 Hz alpha or 12–15 Hz sleep spindles).
fn butterworth_bandpass(low_hz: f64, high_hz: f64, order: u32, fs: f64, out: &mut Vec<BiquadCoeffs>) {
    let nyq  = fs * 0.5;
    let f_lo = low_hz.clamp(1e-4, nyq * 0.998);
    let f_hi = high_hz.clamp(f_lo + 1e-4, nyq * 0.999);
    let order = (order.max(2) + 1) & !1;

    // Pre-warp band edges (SciPy fs=2 bilinear convention).
    let w1    = 2.0 * (PI * f_lo / fs).tan();
    let w2    = 2.0 * (PI * f_hi / fs).tan();
    let bw    = w2 - w1;
    let w0_sq = w1 * w2;

    // Map each analog low-pass Butterworth pole p_k through LP → BP and bilinear z = (2+s)/(2-s).
    let mut z_poles: Vec<(f64, f64)> = Vec::with_capacity((2 * order) as usize);
    for k in 0..order {
        let ang = PI * (2 * k + order + 1) as f64 / (2.0 * order as f64);
        let p = (ang.cos(), ang.sin());
        let half = (p.0 * bw * 0.5, p.1 * bw * 0.5);
        let disc = csqrt(half.0 * half.0 - half.1 * half.1 - w0_sq, 2.0 * half.0 * half.1);
        for s in [(half.0 + disc.0, half.1 + disc.1), (half.0 - disc.0, half.1 - disc.1)] {
            z_poles.push(cdiv((2.0 + s.0, s.1), (2.0 - s.0, -s.1)));
        }
    }

    // Pair conjugate poles (descending radius, outer poles first) and any real poles.
    let mut pos: Vec<(f64, f64)> = z_poles.iter().copied().filter(|&(_, im)| im > 1e-12).collect();
    pos.sort_by(|a, b| {
        let ra = a.0.hypot(a.1);
        let rb = b.0.hypot(b.1);
        rb.total_cmp(&ra).then_with(|| b.1.total_cmp(&a.1))
    });
    let mut reals: Vec<f64> = z_poles.iter().filter(|&&(_, im)| im.abs() <= 1e-12).map(|&(re, _)| re).collect();
    reals.sort_by(|a, b| a.total_cmp(b));

    let mut local: Vec<BiquadCoeffs> = Vec::with_capacity(order as usize);
    for (re, im) in pos {
        local.push(BiquadCoeffs { b0: 1.0, b1: 0.0, b2: -1.0, a1: -2.0 * re, a2: re * re + im * im });
    }
    for pair in reals.chunks_exact(2) {
        let (r1, r2) = (pair[0], pair[1]);
        local.push(BiquadCoeffs { b0: 1.0, b1: 0.0, b2: -1.0, a1: -(r1 + r2), a2: r1 * r2 });
    }
    if local.is_empty() {
        return;
    }

    // Normalise cascade gain to 1.0 at the warped geometric centre frequency and
    // distribute the factor evenly across sections for optimal internal scaling.
    let f_mid = (fs / PI) * (w0_sq.sqrt() * 0.5).atan();
    let w = 2.0 * PI * f_mid / fs;
    let (s1, c1) = w.sin_cos();
    let (s2, c2) = (2.0 * w).sin_cos();
    let (mut hr, mut hi) = (1.0f64, 0.0f64);
    for c in &local {
        let nr = c.b0 + c.b1 * c1 + c.b2 * c2;
        let ni = -c.b1 * s1 - c.b2 * s2;
        let dr = 1.0 + c.a1 * c1 + c.a2 * c2;
        let di = -c.a1 * s1 - c.a2 * s2;
        let (sr, si) = cdiv((nr, ni), (dr, di));
        (hr, hi) = (hr * sr - hi * si, hr * si + hi * sr);
    }
    let g_total = hr.hypot(hi).max(1e-30);
    let per_sec = g_total.powf(-1.0 / local.len() as f64);
    for c in &mut local {
        c.b0 *= per_sec;
        c.b1 *= per_sec;
        c.b2 *= per_sec;
    }
    out.extend(local);
}

/// An exact digital IIR notch (band-stop) biquad at `freq` (Hz) with quality
/// factor `q` (higher = narrower notch), bit-exact with `scipy.signal.iirnotch`
/// (exact `-3 dB` single-pass bandwidth `freq / q`).
fn notch_section(freq: f64, q: f64, fs: f64) -> BiquadCoeffs {
    let nyq = fs * 0.5;
    let f0  = freq.clamp(1e-4, nyq * 0.999);
    let q   = q.max(0.1);

    let w0     = f0 / nyq;                       // normalised [0, 1]
    let bw     = (w0 / q) * PI;
    let beta   = (bw * 0.5).tan();               // half-power (-3 dB) gb = 1/sqrt(2)
    let gain   = 1.0 / (1.0 + beta);
    let cos_w0 = (w0 * PI).cos();

    BiquadCoeffs {
        b0: gain,
        b1: -2.0 * gain * cos_w0,
        b2: gain,
        a1: -2.0 * gain * cos_w0,
        a2: 2.0 * gain - 1.0,
    }
}

/// Exact impulse-response settling margin (samples) derived from the compiled
/// sections' maximum pole radius `r_max`: solves `r_max^n <= 1e-4` (-80 dB decay).
/// Automatically accounts for Butterworth order, pole Q, and notch Q.  Capped at
/// 30 s so extreme 0.01 Hz cut-offs stay interactive while ERP 0.1 Hz filters get
/// full settling.
fn compute_warmup_from_sections(sections: &[BiquadCoeffs], fs: f64) -> usize {
    if sections.is_empty() || fs <= 0.0 {
        return 0;
    }
    let target_ln = (1e-4_f64).ln();
    let mut max_n = 0usize;
    for c in sections {
        let disc = c.a1 * c.a1 - 4.0 * c.a2;
        let r = if disc < 0.0 {
            c.a2.max(0.0).sqrt()
        } else {
            let sd = disc.sqrt();
            ((-c.a1 + sd) * 0.5).abs().max(((-c.a1 - sd) * 0.5).abs())
        };
        if r > 1e-6 && r < 1.0 - 1e-12 {
            let n = (target_ln / r.ln()).ceil() as usize;
            max_n = max_n.max(n);
        }
    }
    max_n.min((fs * 30.0) as usize)
}

/// Pass band (Hz) of the one-click EEG display preset — the common clinical/viewer default:
/// drift and DC below 0.5 Hz and muscle / high-frequency noise above 40 Hz removed.
pub const EEG_PRESET_BAND: (f64, f64) = (0.5, 40.0);

/// Build a band-pass + optional mains-notch preset for any `(low_hz, high_hz)` paradigm
/// band (e.g. EEG `0.5–40 Hz`, Motor Imagery `8–30 Hz`, P300 `0.5–15 Hz`), clamped safely
/// below Nyquist.
pub fn band_preset(band: (f64, f64), mains_hz: f64, sfreq: f64) -> Vec<FilterSpec> {
    let nyq  = sfreq * 0.5;
    let high = band.1.min(nyq * 0.8);
    let low  = band.0.min((high * 0.5).max(0.05));
    let mut v = vec![FilterSpec {
        kind: FilterKind::BandPass { low_hz: low, high_hz: high, order: 2 },
        enabled: true,
        scope: None,
    }];
    if mains_hz > 0.0 && mains_hz < nyq * 0.95 {
        // Q 10 rather than the manual notch's 30: everything above the upper pass edge is
        // already attenuated, so the wider notch costs nothing and rings in ~3× faster.
        v.push(FilterSpec { kind: FilterKind::Notch { freq_hz: mains_hz, q: 10.0 }, enabled: true, scope: None });
    }
    v
}

/// The mains frequency (50 / 60) if `specs` is exactly [`band_preset`] for `(band, sfreq)`.
pub fn band_preset_mains(specs: &[FilterSpec], band: (f64, f64), sfreq: f64) -> Option<f64> {
    [50.0, 60.0].into_iter().find(|&m| specs == band_preset(band, m, sfreq).as_slice())
}

/// The one-click **EEG preset** for `sfreq`: a 0.5–40 Hz band-pass (Butterworth, order 2 →
/// effectively 4 zero-phase on a file) plus a notch at the mains frequency `mains_hz`
/// (50 or 60 Hz).  What most EEG viewers show by default; without it a raw stream is
/// dominated by mains hum and drift.
pub fn eeg_preset(mains_hz: f64, sfreq: f64) -> Vec<FilterSpec> {
    band_preset(EEG_PRESET_BAND, mains_hz, sfreq)
}

/// The mains frequency (50 / 60) if `specs` is exactly the [`eeg_preset`] for `sfreq`, so a
/// UI can show the preset as on (and offer to switch it off).  `None` for anything else —
/// including the preset after the user has edited it.
pub fn eeg_preset_mains(specs: &[FilterSpec], sfreq: f64) -> Option<f64> {
    band_preset_mains(specs, EEG_PRESET_BAND, sfreq)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eeg_preset_band_plus_notch_and_round_trips() {
        let p = eeg_preset(50.0, 250.0);
        assert_eq!(p.len(), 2);
        assert!(matches!(p[0].kind, FilterKind::BandPass { low_hz, high_hz, .. } if low_hz == 0.5 && high_hz == 40.0));
        assert!(matches!(p[1].kind, FilterKind::Notch { freq_hz, .. } if freq_hz == 50.0));
        assert_eq!(eeg_preset_mains(&p, 250.0), Some(50.0));
        assert_eq!(eeg_preset_mains(&eeg_preset(60.0, 250.0), 250.0), Some(60.0));
        // Edited → no longer "the preset".
        let mut q = p.clone();
        q[1].enabled = false;
        assert_eq!(eeg_preset_mains(&q, 250.0), None);
        assert_eq!(eeg_preset_mains(&[], 250.0), None);
    }

    #[test]
    fn eeg_preset_respects_low_sample_rates() {
        // 64 Hz: Nyquist 32 → band capped at 25.6 Hz, mains notch dropped (can't exist).
        let p = eeg_preset(50.0, 64.0);
        assert_eq!(p.len(), 1);
        assert!(matches!(p[0].kind, FilterKind::BandPass { high_hz, .. } if (high_hz - 25.6).abs() < 1e-9));
    }

    fn hp(cutoff_hz: f64, order: u32) -> FilterSpec {
        FilterSpec::new(FilterKind::HighPass { cutoff_hz, order })
    }

    #[test]
    fn empty_chain_is_identity() {
        let chain = FilterChain::design(&[], 256.0);
        assert!(chain.is_empty());
        assert_eq!(chain.warmup_samples(), 0);

        let mut buf: Vec<f64> = (0..100).map(|i| i as f64).collect();
        let orig = buf.clone();
        chain.apply_zero_phase(&mut buf);
        assert_eq!(buf, orig, "empty chain must leave the buffer untouched");
    }

    /// The load-bearing streaming invariant: filtering a signal in irregular blocks through one
    /// persistent `FilterState` must be *bit-identical* to filtering it whole — that equivalence
    /// is what lets a live stream be filtered as chunks arrive without seams.
    #[test]
    fn streaming_filter_carries_state_across_blocks() {
        use std::f64::consts::PI;
        let fs = 250.0;
        let chain = FilterChain::design(
            &[FilterSpec::new(FilterKind::HighPass { cutoff_hz: 1.0, order: 4 })], fs as f32);
        // DC offset + a 10 Hz tone, so both a slow section and a fast one are exercised.
        let sig: Vec<f64> = (0..1000).map(|i| 5.0 + (2.0 * PI * 10.0 * i as f64 / fs).sin()).collect();

        let mut whole = sig.clone();
        chain.stream_state().process(&chain, &mut whole);

        let mut blk = sig.clone();
        let mut st = chain.stream_state();
        let mut i = 0;
        for &n in &[1usize, 7, 100, 33, 259, 500, 100] {
            let e = (i + n).min(blk.len());
            st.process(&chain, &mut blk[i..e]);
            i = e;
        }
        if i < blk.len() { st.process(&chain, &mut blk[i..]); }

        for (a, b) in whole.iter().zip(&blk) {
            assert!((a - b).abs() < 1e-12, "block-wise streaming must equal one-shot: {a} vs {b}");
        }
    }

    /// Streaming is a *causal* forward pass, distinct from zero-phase filtfilt: it passes DC,
    /// settles to the step, and — unlike filtfilt — output before the step stays exactly zero
    /// (it can't smear a future sample backward).
    #[test]
    fn streaming_is_causal_and_distinct_from_zero_phase() {
        let fs = 250.0;
        let chain = FilterChain::design(
            &[FilterSpec::new(FilterKind::LowPass { cutoff_hz: 20.0, order: 4 })], fs as f32);
        let step: Vec<f64> = (0..500).map(|i| if i < 5 { 0.0 } else { 1.0 }).collect();

        let mut causal = step.clone();
        chain.stream_state().process(&chain, &mut causal);
        assert!(causal[3].abs() < 1e-12, "causal: output before the step is zero, got {}", causal[3]);
        assert!((causal[499] - 1.0).abs() < 1e-3, "low-pass passes DC, settles to 1.0, got {}", causal[499]);

        let mut zero = step.clone();
        chain.apply_zero_phase(&mut zero);
        assert!(zero[3].abs() > 1e-6,
                "zero-phase smears the step backward (acausal) — the two paths are genuinely distinct, got {}", zero[3]);
    }

    #[test]
    fn disabled_spec_is_identity() {
        let spec = FilterSpec { kind: FilterKind::HighPass { cutoff_hz: 1.0, order: 2 }, enabled: false, scope: None };
        let chain = FilterChain::design(&[spec], 256.0);
        assert!(chain.is_empty());
    }

    #[test]
    fn high_pass_removes_dc() {
        let fs = 256.0;
        let chain = FilterChain::design(&[hp(1.0, 4)], fs as f32);
        assert!(!chain.is_empty());

        let mut buf = vec![5.0f64; 4096];
        chain.apply_zero_phase(&mut buf);

        // Interior (away from edge transients) must settle to ~0.
        let mid = buf[2048];
        assert!(mid.abs() < 1e-3, "DC not removed: mid = {mid}");
    }

    #[test]
    fn high_pass_preserves_passband() {
        let fs = 256.0;
        let f_sig = 40.0; // well above the 1 Hz cutoff
        let chain = FilterChain::design(&[hp(1.0, 4)], fs as f32);

        let n = 4096;
        let mut buf: Vec<f64> =
            (0..n).map(|i| (2.0 * PI * f_sig * i as f64 / fs).sin()).collect();
        chain.apply_zero_phase(&mut buf);

        // Peak amplitude in the interior should stay ≈ 1 (passband gain ~1).
        let peak = buf[1024..3072].iter().fold(0.0f64, |m, &v| m.max(v.abs()));
        assert!((peak - 1.0).abs() < 0.05, "passband amplitude off: peak = {peak}");
    }

    #[test]
    fn zero_phase_is_symmetric() {
        // A symmetric input must yield a symmetric output (no time lag) — the
        // defining property of zero-phase filtering.
        let fs = 256.0;
        let chain = FilterChain::design(&[hp(2.0, 2)], fs as f32);

        let n = 2048;
        let c = (n - 1) as f64 / 2.0;
        let mut buf: Vec<f64> =
            (0..n).map(|i| (-((i as f64 - c) / 50.0).powi(2)).exp()).collect();
        chain.apply_zero_phase(&mut buf);

        for i in 0..n / 2 {
            let a = buf[i];
            let b = buf[n - 1 - i];
            assert!((a - b).abs() < 1e-9, "asymmetry at {i}: {a} vs {b}");
        }
    }

    #[test]
    fn warmup_grows_as_cutoff_drops() {
        let fs = 256.0;
        let low = FilterChain::design(&[hp(0.5, 2)], fs as f32).warmup_samples();
        let high = FilterChain::design(&[hp(5.0, 2)], fs as f32).warmup_samples();
        assert!(low > high, "lower cutoff should need a longer warmup: {low} vs {high}");
        assert!(high > 0);
    }

    fn spec(kind: FilterKind) -> FilterSpec { FilterSpec::new(kind) }

    #[test]
    fn design_for_kinds_applies_distinct_psg_bands_and_strict_aux() {
        use crate::signal::ChannelKind as K;
        let fs = 200.0_f64;
        // EEG: 0.5–35 Hz; EMG: 10–70 Hz; Resp: absent on this test so strict aux must not touch EEG.
        let specs = [
            FilterSpec::with_scope(FilterKind::LowPass  { cutoff_hz: 20.0, order: 4 }, FilterScope::Eeg),
            FilterSpec::with_scope(FilterKind::HighPass { cutoff_hz: 25.0, order: 4 }, FilterScope::Emg),
            FilterSpec::with_scope(FilterKind::LowPass  { cutoff_hz:  2.0, order: 4 }, FilterScope::Resp),
        ];
        let kinds = [K::Eeg, K::Emg];
        let chain = FilterChain::design_for_kinds(&specs, FilterScope::Eeg, &kinds, fs as f32);

        // 5 Hz tone: passes EEG LP(20), attenuated by EMG HP(25); Resp LP(2) must NOT affect EEG!
        let n = 4096;
        let tone = |f: f64| -> Vec<f64> {
            (0..n).map(|i| (2.0 * PI * f * i as f64 / fs).sin()).collect()
        };
        let mut eeg_5 = tone(5.0);
        let mut emg_5 = tone(5.0);
        let mut eeg_40 = tone(40.0);
        let mut emg_40 = tone(40.0);
        chain.apply_zero_phase_ch(0, &mut eeg_5);
        chain.apply_zero_phase_ch(1, &mut emg_5);
        chain.apply_zero_phase_ch(0, &mut eeg_40);
        chain.apply_zero_phase_ch(1, &mut emg_40);

        let amp = |b: &[f64]| b[1024..3072].iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
        assert!(amp(&eeg_5) > 0.95, "EEG 5 Hz should pass: {}", amp(&eeg_5));
        assert!(amp(&emg_5) < 0.05, "EMG 5 Hz should be rejected: {}", amp(&emg_5));
        assert!(amp(&eeg_40) < 0.05, "EEG 40 Hz should be rejected: {}", amp(&eeg_40));
        assert!(amp(&emg_40) > 0.90, "EMG 40 Hz should pass: {}", amp(&emg_40));
    }

    /// Amplitude of `freq` (Hz) at the interior of a filtered sine — a crude
    /// magnitude-response probe.
    fn response(chain: &FilterChain, freq: f64, fs: f64) -> f64 {
        let n = 8192;
        let mut buf: Vec<f64> =
            (0..n).map(|i| (2.0 * PI * freq * i as f64 / fs).sin()).collect();
        chain.apply_zero_phase(&mut buf);
        buf[n / 4..3 * n / 4].iter().fold(0.0f64, |m, &v| m.max(v.abs()))
    }

    #[test]
    fn low_pass_passes_low_blocks_high() {
        let fs = 256.0;
        let chain = FilterChain::design(
            &[spec(FilterKind::LowPass { cutoff_hz: 20.0, order: 4 })], fs as f32);
        assert!(response(&chain, 2.0, fs) > 0.95, "low freq should pass");
        assert!(response(&chain, 80.0, fs) < 0.05, "high freq should be blocked");
    }

    #[test]
    fn band_pass_passes_mid_blocks_edges() {
        let fs = 256.0;
        let chain = FilterChain::design(
            &[spec(FilterKind::BandPass { low_hz: 5.0, high_hz: 40.0, order: 4 })], fs as f32);
        assert!(response(&chain, 20.0, fs) > 0.9,  "in-band should pass");
        assert!(response(&chain, 0.5, fs)  < 0.2,  "below band should be attenuated");
        assert!(response(&chain, 100.0, fs) < 0.1, "above band should be attenuated");
    }

    #[test]
    fn notch_rejects_target_passes_others() {
        let fs = 512.0;
        let chain = FilterChain::design(
            &[spec(FilterKind::Notch { freq_hz: 50.0, q: 30.0 })], fs as f32);
        assert!(response(&chain, 50.0, fs) < 0.2,  "target freq should be notched");
        assert!(response(&chain, 10.0, fs) > 0.9,  "far-below freq should pass");
        assert!(response(&chain, 120.0, fs) > 0.9, "far-above freq should pass");
    }

    #[test]
    fn notch_warmup_grows_with_q() {
        let fs = 256.0;
        let lo_q = FilterChain::design(
            &[spec(FilterKind::Notch { freq_hz: 50.0, q: 5.0 })], fs as f32).warmup_samples();
        let hi_q = FilterChain::design(
            &[spec(FilterKind::Notch { freq_hz: 50.0, q: 50.0 })], fs as f32).warmup_samples();
        assert!(hi_q > lo_q, "higher Q rings longer: {hi_q} vs {lo_q}");
    }

    /// Exact bilinear Butterworth bandpass maintains 0 dB center gain and -6.02 dB
    /// zero-phase edges even on narrow physiological bands (alpha, sleep spindles),
    /// matching `scipy.signal.butter(order, [lo, hi], 'bandpass', output='sos')`.
    #[test]
    fn bandpass_matches_scipy_butter_narrow_and_wide() {
        let fs = 512.0;
        for (lo, hi, order) in [(8.0, 12.0, 2), (8.0, 12.0, 4), (12.0, 15.0, 4), (0.5, 40.0, 2)] {
            let chain = FilterChain::design(
                &[spec(FilterKind::BandPass { low_hz: lo, high_hz: hi, order })], fs as f32);
            let w1 = 2.0 * (PI * lo / fs).tan();
            let w2 = 2.0 * (PI * hi / fs).tan();
            let f_mid = (fs / PI) * ((w1 * w2).sqrt() * 0.5).atan();
            let mag2 = |f: f64| {
                let (re, im) = chain.frequency_response(f, fs);
                re * re + im * im
            };
            assert!((mag2(f_mid) - 1.0).abs() < 1e-6, "BP {lo}-{hi} ord {order} mid gain = {}", mag2(f_mid));
            assert!((mag2(lo) - 0.5).abs() < 1e-4, "BP {lo}-{hi} ord {order} lo gain = {}", mag2(lo));
            assert!((mag2(hi) - 0.5).abs() < 1e-4, "BP {lo}-{hi} ord {order} hi gain = {}", mag2(hi));
        }
    }

    /// Exact Orfanidis / `scipy.signal.iirnotch` conformance: deep null at `f0`,
    /// bit-exact coefficients, and `-3 dB` single-pass bandwidth `f0 / q`.
    #[test]
    fn notch_matches_scipy_iirnotch_exact() {
        let fs = 512.0;
        let chain = FilterChain::design(
            &[spec(FilterKind::Notch { freq_hz: 50.0, q: 30.0 })], fs as f32);
        let c = chain.sections[0];
        // Exact scipy.signal.iirnotch(50.0, 30.0, fs=512.0) analytical values.
        let w0 = 50.0 / 256.0;
        let beta = ((w0 / 30.0) * PI * 0.5).tan();
        let gain = 1.0 / (1.0 + beta);
        let cos_w0 = (w0 * PI).cos();
        assert!((c.b0 - gain).abs() < 1e-15);
        assert!((c.b1 + 2.0 * gain * cos_w0).abs() < 1e-15);
        assert!((c.a2 - (2.0 * gain - 1.0)).abs() < 1e-15);

        let (re0, im0) = chain.frequency_response(50.0, fs);
        assert!(re0.hypot(im0) < 1e-12, "null at 50 Hz: {}", re0.hypot(im0));
        let half_bw = 50.0 / (2.0 * 30.0);
        let (re_lo, im_lo) = chain.frequency_response(50.0 - half_bw, fs);
        let (re_hi, im_hi) = chain.frequency_response(50.0 + half_bw, fs);
        let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
        assert!((re_lo.hypot(im_lo) - inv_sqrt2).abs() < 5e-3, "lower -3 dB: {}", re_lo.hypot(im_lo));
        assert!((re_hi.hypot(im_hi) - inv_sqrt2).abs() < 5e-3, "upper -3 dB: {}", re_hi.hypot(im_hi));
    }

    /// Pole-radius warmup accounts for Butterworth order / pole Q (bounded at 30 s).
    #[test]
    fn warmup_scales_with_filter_order_and_pole_q() {
        let fs = 512.0;
        let w2 = FilterChain::design(&[hp(0.5, 2)], fs as f32).warmup_samples();
        let w4 = FilterChain::design(&[hp(0.5, 4)], fs as f32).warmup_samples();
        let w8 = FilterChain::design(&[hp(0.5, 8)], fs as f32).warmup_samples();
        assert!(w4 > w2, "ord 4 rings longer than ord 2: {w4} vs {w2}");
        assert!(w8 > w4, "ord 8 rings longer than ord 4: {w8} vs {w4}");
        let w_erp = FilterChain::design(&[hp(0.1, 4)], fs as f32).warmup_samples();
        assert!(w_erp >= (fs * 20.0) as usize && w_erp <= (fs * 30.0) as usize,
                "ERP 0.1 Hz ord 4 warmup should use >20s (capped 30s), got {w_erp}");
    }

    #[test]
    fn filter_scope_masks_modalities_and_falls_back_when_no_eeg() {
        use crate::signal::ChannelKind as K;
        let psg = [K::Eeg, K::Eog, K::Emg, K::Resp, K::Spo2, K::Ecg, K::Misc];
        assert_eq!(FilterScope::Eeg.mask_kinds(psg), vec![true, false, false, false, false, false, false]);
        assert_eq!(FilterScope::Exg.mask_kinds(psg), vec![true, true, true, false, false, true, false]);
        assert_eq!(FilterScope::All.mask_kinds(psg), vec![true; 7]);
        // Pure IMU stream (0 EEG, 0 ExG) gracefully falls back to filtering all channels.
        let imu = [K::Accel, K::Gyro, K::Mag];
        assert_eq!(FilterScope::Eeg.mask_kinds(imu), vec![true, true, true]);
        assert_eq!(FilterScope::Exg.mask_kinds(imu), vec![true, true, true]);
    }

    #[test]
    fn asr_shaping_matches_kothe_envelope_across_rates() {
        for fs in [128.0_f64, 160.0, 200.0, 256.0, 512.0, 2048.0] {
            let chain = FilterChain::asr_shaping(fs as f32);
            assert!(!chain.is_empty(), "empty shaping chain at {fs} Hz");
            // Jury stability condition for every second-order section: |a2| < 1 and |a1| < 1 + a2.
            for (k, c) in chain.sections.iter().enumerate() {
                assert!(c.a2.abs() < 1.0 && c.a1.abs() < 1.0 + c.a2,
                        "unstable biquad {k} at {fs} Hz: a1={}, a2={}", c.a1, c.a2);
            }
            let mag2 = |f: f64| {
                let (re, im) = chain.frequency_response(f, fs);
                re * re + im * im
            };
            assert!(mag2(0.5) > 2.2, "fs={fs}: <1 Hz boost too weak: {}", mag2(0.5));
            assert!(mag2(9.0) < 0.50, "fs={fs}: alpha protection too weak: {}", mag2(9.0));
            if fs >= 160.0 {
                assert!(mag2(70.0) > 1.8, "fs={fs}: >60 Hz EMG boost too weak: {}", mag2(70.0));
            }
        }
    }
}

/// RBJ Audio EQ Cookbook low-shelf biquad (`gain_db` per single pass).
fn rbj_lowshelf(f0: f64, gain_db: f64, slope: f64, fs: f64) -> BiquadCoeffs {
    let a = 10.0_f64.powf(gain_db / 40.0);
    let w0 = 2.0 * PI * f0 / fs;
    let (sw, cw) = w0.sin_cos();
    let alpha = 0.5 * sw * ((a + 1.0 / a) * (1.0 / slope - 1.0) + 2.0).max(0.0).sqrt();
    let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
    let b0 = a * ((a + 1.0) - (a - 1.0) * cw + two_sqrt_a_alpha);
    let b1 = 2.0 * a * ((a - 1.0) - (a + 1.0) * cw);
    let b2 = a * ((a + 1.0) - (a - 1.0) * cw - two_sqrt_a_alpha);
    let a0 = (a + 1.0) + (a - 1.0) * cw + two_sqrt_a_alpha;
    let a1 = -2.0 * ((a - 1.0) + (a + 1.0) * cw);
    let a2 = (a + 1.0) + (a - 1.0) * cw - two_sqrt_a_alpha;
    BiquadCoeffs { b0: b0 / a0, b1: b1 / a0, b2: b2 / a0, a1: a1 / a0, a2: a2 / a0 }
}

/// RBJ Audio EQ Cookbook high-shelf biquad (`gain_db` per single pass).
fn rbj_highshelf(f0: f64, gain_db: f64, slope: f64, fs: f64) -> BiquadCoeffs {
    let a = 10.0_f64.powf(gain_db / 40.0);
    let w0 = 2.0 * PI * f0 / fs;
    let (sw, cw) = w0.sin_cos();
    let alpha = 0.5 * sw * ((a + 1.0 / a) * (1.0 / slope - 1.0) + 2.0).max(0.0).sqrt();
    let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
    let b0 = a * ((a + 1.0) + (a - 1.0) * cw + two_sqrt_a_alpha);
    let b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cw);
    let b2 = a * ((a + 1.0) + (a - 1.0) * cw - two_sqrt_a_alpha);
    let a0 = (a + 1.0) - (a - 1.0) * cw + two_sqrt_a_alpha;
    let a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cw);
    let a2 = (a + 1.0) - (a - 1.0) * cw - two_sqrt_a_alpha;
    BiquadCoeffs { b0: b0 / a0, b1: b1 / a0, b2: b2 / a0, a1: a1 / a0, a2: a2 / a0 }
}

/// RBJ Audio EQ Cookbook peaking EQ biquad (`gain_db` per single pass).
fn rbj_peaking(f0: f64, gain_db: f64, q: f64, fs: f64) -> BiquadCoeffs {
    let a = 10.0_f64.powf(gain_db / 40.0);
    let w0 = 2.0 * PI * f0 / fs;
    let (sw, cw) = w0.sin_cos();
    let alpha = sw / (2.0 * q);
    let b0 = 1.0 + alpha * a;
    let b1 = -2.0 * cw;
    let b2 = 1.0 - alpha * a;
    let a0 = 1.0 + alpha / a;
    let a1 = -2.0 * cw;
    let a2 = 1.0 - alpha / a;
    BiquadCoeffs { b0: b0 / a0, b1: b1 / a0, b2: b2 / a0, a1: a1 / a0, a2: a2 / a0 }
}
