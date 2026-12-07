use std::path::PathBuf;
use std::sync::Arc;
use crate::data::PlotCache;
use super::edits::Edits;
use super::LoadMsg;

/// One open file: its signal source, shared whole-file overview, metadata, and
/// non-destructive edit overlay.  Viewport state and the per-view detail decode
/// live in `PlotView` (`view.rs`), so several views can target one document.
///
/// The `source` is treated as read-only; editing layers on top of a `Document`
/// (annotations now; channel map / crop / filters later) rather than mutating it.
///
/// Loading, overview building, and annotation parsing live in `loader.rs`
/// (`impl Document`); this file owns the data definition and construction only.
pub(crate) struct Document {
    /// Stable identity — panes reference their document by this id.
    pub(crate) id:            super::DocId,
    /// Whole-file min/max envelope, built in the background after load; used at
    /// full zoom-out and as the on-screen fallback while a window decodes.
    pub(crate) overview:       Option<Arc<PlotCache>>,
    /// Original-signal (ASR-off) whole-file overview, built alongside `overview`
    /// only while ASR cleaning is active; drawn dimmed under the cleaned overview
    /// at full zoom-out.  `None` when ASR is off.
    pub(crate) overview_orig:  Option<Arc<PlotCache>>,
    /// In-flight background overview build: (cleaned overview, optional original
    /// overview for the ASR ghost).
    pub(crate) overview_rx:    Option<std::sync::mpsc::Receiver<(PlotCache, Option<PlotCache>)>>,
    /// Canonical vertical scale (per row), fixed by the first decoded window so baselines
    /// don't shift across views/windows of this file.  In the *reference group's* unit —
    /// for a single-modality document (every file) that is simply µV.
    pub(crate) row_height:     Option<f64>,
    /// Per-channel robust spread (p2→p98, median across the survey windows) measured by
    /// [`survey_scale`](Self::survey_scale).  Window decodes at a fixed scale don't measure
    /// spreads, so this is what per-group gains fall back on for a file.
    pub(crate) ch_spread:      Vec<f64>,
    /// A processing change (filter / montage) on a *finite* document asks for a re-survey of
    /// the scale at this egui time — debounced, so dragging a cutoff slider doesn't re-survey
    /// every frame; the previous scale is held meanwhile.  `None` = nothing pending.
    pub(crate) rescale_after:  Option<f64>,
    /// Bumped whenever `row_height` is replaced on a file, so each view re-decodes once at
    /// the new scale (views compare it to their own `scale_gen_seen`).
    pub(crate) scale_gen:      u64,
    /// Per-channel display gain putting each channel *group* on its own vertical scale, so
    /// an accelerometer and a gyroscope in one stream are both readable instead of the
    /// smaller being a flat line.  Empty ⇒ all 1.0 (a single-modality document, i.e. every
    /// file — completely unaffected).  Derived once, then held, like `row_height`.
    pub(crate) ch_gain:        Vec<f64>,
    /// What one row *means* for each group, in that group's own unit — the scale read-out.
    pub(crate) group_scales:   Vec<crate::signal::GroupScale>,
    /// Per-group EMA of the measured spread, parallel to `group_scales` — the smoothing
    /// state that lets each unbounded group (accel / gyro / mag) auto-range *smoothly*
    /// while live, instead of freezing at its first window or jittering per frame.
    pub(crate) group_ema:      Vec<f64>,
    /// Resolved per-channel semantics (kind / unit / group), cached from the source so the
    /// plot can colour and label by group without re-resolving each frame.  Empty for a
    /// plain-EEG document.
    /// Baseline per-source-channel semantics resolved from BIDS `_channels.tsv`
    /// (layered between the raw file header and manual `edits.ch_kinds` overrides).
    pub(crate) bids_ch_meta:   Vec<crate::signal::ChannelMeta>,
    pub(crate) ch_meta:        Vec<crate::signal::ChannelMeta>,
    /// Signature of the manual channel-kind overrides the cached `ch_meta` / `ch_gain` were
    /// built with; when it no longer matches `edits.ch_kinds_sig()`, they re-derive.
    pub(crate) ch_kinds_sig:   u64,
    /// Live vertical-scale mode: `true` = slow auto-range (the scale eases to fit the
    /// streaming signal and steps only when it crosses a round µV/div level);
    /// `false` = manual (frozen scale, adjusted only via the −/+ gain).  Ignored for
    /// finite files (always a fixed scale).  Any gain change flips this to manual;
    /// the live bar's Auto toggle turns it back on.
    /// Model predictions over this recording, drawn as a track under the traces.  A
    /// *derived result* like `overview`, not an edit — it is produced by running a model,
    /// not authored by the user, so it lives here rather than in `Edits`.
    #[cfg(feature = "onnx")]
    pub(crate) predictions: Option<super::DocPredictions>,
    /// Model-front-end preprocessing already baked into `source` when this tab was created
    /// by "Bake to tab" (e.g. already resampled or normalized), so `dry_channels()` and
    /// inference runs never double-resample or double-normalize a baked tab.
    #[cfg(feature = "onnx")]
    pub(crate) baked_applied: Option<crate::infer::tensorize::Applied>,
    /// A moment some pane asked every view of this document to show — set by clicking an
    /// epoch in the inference result, consumed by each `PlotView` on its next update.
    ///
    /// On the document rather than on one view because several plot panes can target the
    /// same recording, and "show me that" means all of them.
    pub(crate) seek_request: Option<f64>,
    /// `true` while this document is actively receiving samples from an LSL worker;
    /// cleared on Disconnect so the retained RAM window stays inspectable as a frozen view.
    pub(crate) live_active:     bool,
    /// Continuous live auto-scale (`true` by default — log-space, spike-clamped EMA with
    /// wide hysteresis; toggle off or use `Fit` / `−/+` gain to lock a fixed scale).
    pub(crate) live_scale_auto: bool,
    /// One-shot fit pending: `true` during the initial ~2 s connect warmup or right after
    /// clicking `Fit` on the live bar.  Cleared automatically once the scale settles/snaps.
    pub(crate) live_scale_fit:  bool,
    /// Smoothed (EMA) amplitude estimate driving the live auto-range; `None` until the
    /// first live window, and reset when Auto is (re)enabled so it re-fits.
    pub(crate) live_scale_ema:  Option<f64>,
    /// Measured live throughput (samples/s), EMA-smoothed — the *actual* delivered rate,
    /// as opposed to the stream's nominal `sfreq`.  Divergence between the two is the
    /// clearest sign of a struggling link (as is a rising `lost_samples`).  `None` until
    /// two frames have been seen.
    pub(crate) live_rate:       Option<f64>,
    /// `(n_samples, egui time)` at the previous rate sample, for the delta.
    pub(crate) live_rate_prev:  Option<(usize, f64)>,
    /// `(sample count, egui time)` when the live sample count last grew — how long the
    /// stream has gone without delivering anything (the live bar's "no data" warning).
    pub(crate) live_seen:       Option<(usize, f64)>,
    /// Latest LSL transport health snapshot copied from the stream's `LiveRing` in
    /// `poll_live` (transport path, latency, lost/resent counts, drift, encryption).
    pub(crate) live_health:     Option<crate::data::live::LinkHealth>,
    /// Latest in-band live metadata (`meta/1`) per key, synced from `LiveRing` when
    /// `live_metadata_ver` advances.
    pub(crate) live_metadata:     std::collections::BTreeMap<String, crate::data::live::LiveMetadataEntry>,
    pub(crate) live_metadata_ver: u64,
    /// Per-**source**-channel live signal quality (flat / railed / heavy mains hum) for
    /// electrophysiology channels only (`None` for non-electrophys channels like Audio/IMU),
    /// recomputed on a throttle from the recent raw window.  Empty until first measured or
    /// when a stream has no electrophysiology channels; source order.
    pub(crate) live_quality:    Vec<Option<crate::dsp::quality::Quality>>,
    /// Wall-clock (egui time) of the last `live_quality` refresh, for the throttle.
    pub(crate) live_quality_t:  Option<f64>,
    /// Per-**source**-channel Welch PSD over the recent live window, recomputed on a throttle —
    /// feeds a live band-power topomap (it picks the band cheaply off these).  Empty until a
    /// live topomap in Band mode requests it; source order (a raw-electrode spectrum).
    pub(crate) live_psd:        Vec<crate::dsp::Psd>,
    /// Wall-clock of the last `live_psd` refresh, for the throttle.
    pub(crate) live_psd_t:      Option<f64>,
    /// The rolling recent-window spectrum for a live spectrum pane: one estimate per **displayed**
    /// channel (projection / montage order, with names), decoded through the current processing so
    /// it mirrors the plot.  Empty until a live `LiveRolling` spectrum pane requests it.
    pub(crate) live_spectrum:   Vec<(String, crate::dsp::Psd)>,
    /// Wall-clock of the last `live_spectrum` refresh, for the throttle.
    pub(crate) live_spectrum_t: Option<f64>,
    /// The estimator `live_spectrum` was built with; a change forces an immediate rebuild (past
    /// the throttle) so toggling Welch/Raw is responsive.
    pub(crate) live_spectrum_method: crate::dsp::SpectrumMethod,
    /// Desired audio-monitor state for a live audio stream — the UI toggles these; the app
    /// reconciles the actual `cpal` player to match (`App::poll_audio`).  Ignored for a
    /// document with no audio channels.
    pub(crate) audio_playing:   bool,
    pub(crate) audio_volume:    f32,
    /// Kept for on-demand window decoding when zoomed in (BDF/XDF mmap or live RAM).
    pub(crate) source:         Option<Arc<dyn crate::io::FiniteSource>>,
    pub(crate) loading:        Option<std::sync::mpsc::Receiver<Result<LoadMsg, String>>>,
    /// Optional live status text while `loading` is active (e.g. `"Baking 2/8 · ZapLine-plus"`).
    pub(crate) loading_status: Option<Arc<std::sync::Mutex<String>>>,
    pub(crate) file_name:      Option<String>,
    /// Full path the document was loaded from (used to detect an already-open
    /// recording and to associate BIDS sidecars).  `None` for docs not backed by
    /// a path.
    pub(crate) path:           Option<PathBuf>,
    /// Which stream of a multi-stream container this document is, when `path` alone does
    /// not identify it.  `None` for every one-recording-per-file format.
    ///
    /// An XDF opens as several documents off the *same* path, so path-keyed identity
    /// ("is this file already open?") has to compare this too or the first stream would
    /// shadow all the others.
    pub(crate) stream_index:   Option<usize>,
    /// Static file metadata for the info panel; built when the source loads.
    pub(crate) info:           Option<crate::ui::FileInfo>,
    pub(crate) error:          Option<String>,
    /// Non-destructive edit overlay (annotations now; channels/crop/filters later).
    /// Kept onset-sorted; the plot and window read it directly.
    pub(crate) edits:          Edits,
    pub(crate) annotations_rx: Option<std::sync::mpsc::Receiver<Vec<crate::io::Annotation>>>,
    /// Whether the annotation parse has run (so it only runs once).
    pub(crate) annotations_done: bool,
    // ── Edit history ──────────────────────────────────────────────────────────
    /// Snapshots of `edits` before each committed action (most recent last).
    pub(crate) undo:           Vec<Edits>,
    pub(crate) redo:           Vec<Edits>,
    /// True once the document has unsaved edits.
    pub(crate) dirty:          bool,
    /// Currently selected annotation (by stable id), for plot/window editing.
    pub(crate) selected:       Option<u64>,
    /// Currently selected crop region (by stable id).
    pub(crate) crop_selected:  Option<u64>,
    /// Compiled filter cascade derived from `edits.filters`; `None` = no active
    /// filters (decode takes the untouched fast path).  Rebuilt by
    /// `sync_processing` whenever the spec list changes.
    pub(crate) chain:          Option<Arc<crate::dsp::FilterChain>>,
    /// The spec list `chain` was compiled from, for cheap change-detection
    /// (covers commit, undo, and redo uniformly).
    pub(crate) chain_for:      Vec<crate::dsp::FilterSpec>,
    /// The modality scope `chain` was compiled with.
    pub(crate) chain_scope:    crate::dsp::FilterScope,
    /// `edits.ch_kinds_sig()` when `chain` was compiled (retyping a channel
    /// updates which rows are filtered under `Eeg` / `Exg` scope).
    pub(crate) chain_ch_sig:   u64,
    /// Compiled montage (derived channels) from `edits.montage`; `None` = raw
    /// channels.  Rebuilt by `sync_processing` when the spec changes.
    pub(crate) montage:        Option<Arc<Vec<crate::montage::MontageChannel>>>,
    /// The montage spec `montage` was compiled from, for change-detection.
    pub(crate) montage_for:    Option<crate::montage::MontageSpec>,
    /// O(N) common-reference fast-apply plan for Average/Reference montages
    /// (`None` for Bipolar, no montage, or when interpolation is active — the
    /// composed plan is no longer a simple common reference); decode prefers this
    /// over the dense per-channel terms.  Rebuilt alongside `montage`.
    pub(crate) montage_fast:   Option<crate::montage::CommonRef>,
    /// The interpolation spec the compiled `montage` plan was built with, for
    /// change-detection (interp is composed into `montage` as `montage ∘ interp`).
    pub(crate) interp_for:     Option<crate::interp::InterpSpec>,
    /// The ICA-rejection spec the compiled `montage` plan was built with, for
    /// change-detection (ICA cleaning is composed as the outermost channel op,
    /// `ica ∘ (montage ∘ interp)`).
    pub(crate) ica_for:        Option<crate::ica::IcaSpec>,
    /// Channel-kind override signature the compiled `montage` plan was built with
    /// (CAR/Ref/CSD scoping depends on which channels are typed as scalp EEG).
    pub(crate) montage_ch_sig: u64,
    /// Measured electrode positions from a BIDS `electrodes.tsv`, keyed by
    /// `topo::match_key`; when present the topomap prefers these over the
    /// idealised 10-20 table.  `None` for non-BIDS files or datasets without
    /// electrode coordinates.
    pub(crate) electrodes:     Option<Arc<std::collections::HashMap<String, crate::topo::Electrode>>>,
    /// Parsed BIDS sidecars awaiting application, set when opening a recording and
    /// consumed once the source finishes loading (channel names arrive then).
    pub(crate) pending_sidecars: Option<crate::io::bids::Sidecars>,
    /// BIDS `_eeg.json` `SoftwareFilters` summary, `EEGReference` kind, and `_channels.tsv` bad names.
    #[cfg_attr(not(feature = "onnx"), allow(dead_code))]
    pub(crate) bids_filters:      crate::io::bids::SoftwareFilterSummary,
    #[cfg_attr(not(feature = "onnx"), allow(dead_code))]
    pub(crate) bids_reference:    crate::profile::ReferenceKind,
    #[cfg_attr(not(feature = "onnx"), allow(dead_code))]
    pub(crate) bids_bad_channels: Vec<String>,
    /// Cached whole-recording PSD (per displayed channel), built in the background
    /// for spectrum panes in "Whole recording" scope.  `None` until first built or
    /// while a rebuild is in flight.
    pub(crate) spectrum:    super::bg_cache::BgCache<super::SpectrumKey, super::SpectrumData>,
    pub(crate) spectrum_cancel: Option<Arc<std::sync::atomic::AtomicBool>>,
    /// Dedicated whole-recording Welch PSD cache for Band/RMS topomaps so a
    /// Spectrum pane in `Raw FFT` or `Multitaper` mode never collides with Topomap.
    pub(crate) topo_psd:    super::bg_cache::BgCache<super::SpectrumKey, super::SpectrumData>,
    pub(crate) topo_psd_cancel: Option<Arc<std::sync::atomic::AtomicBool>>,
    /// Cached single-channel spectrogram grid, built in the background for a
    /// spectrogram pane.  The key includes the selected channel.
    pub(crate) spectrogram: super::bg_cache::BgCache<super::SpectrogramKey, super::SpectrogramData>,
    pub(crate) spectrogram_cancel: Option<Arc<std::sync::atomic::AtomicBool>>,
    /// Cached bad-channel detection metrics (per source channel), built in the
    /// background for the bad-channel review UI.  Keyed on the filter chain.
    pub(crate) badchan:     super::bg_cache::BgCache<super::BadChanKey, super::BadChanData>,
    /// Cached event-related potential (averaged over epochs of one event type),
    /// built in the background for an ERP pane.  Keyed on event + window + processing.
    pub(crate) erp:         super::bg_cache::BgCache<super::ErpKey, super::ErpData>,
    /// Cooperative cancel token for the in-flight ERP / Autoreject worker thread.
    pub(crate) erp_cancel:  Option<Arc<std::sync::atomic::AtomicBool>>,
    /// Cached ICA decomposition (unmixing/mixing + per-component maps, activation
    /// previews, and spectra), built in the background for an ICA review pane.  Keyed
    /// on processing + fit parameters — *not* the rejected set (rejection needs no refit).
    pub(crate) ica:         super::bg_cache::BgCache<super::IcaKey, super::IcaData>,
    /// Cooperative cancel token for the in-flight ICA worker thread.
    pub(crate) ica_cancel:  Option<Arc<std::sync::atomic::AtomicBool>>,
    /// Cached Riemannian BCI cross-validation + decoded class probability timeline,
    /// built in the background for a BCI pane in Decoder mode.
    pub(crate) bci:         super::bg_cache::BgCache<super::BciKey, super::BciData>,
    /// Cooperative cancel token for the in-flight BCI CV / transfer worker thread.
    pub(crate) bci_cancel:  Option<Arc<std::sync::atomic::AtomicBool>>,
    /// Materialized ASR-cleaned signal (whole recording), built in the background
    /// when `edits.asr` is enabled.  `None` until built, while rebuilding, or when
    /// ASR is off.
    pub(crate) asr_clean:  Option<Arc<crate::asr::AsrClean>>,
    /// The cleaned buffer wrapped as a read-only in-memory `SignalSource`, served
    /// to every decode consumer in place of `source` while ASR is active.
    pub(crate) asr_source: Option<Arc<dyn crate::io::FiniteSource>>,
    /// The ASR spec `asr_clean` was built for (change-detection); a mismatch
    /// triggers a rebuild.  Handled by `ensure_asr`, kept out of `sync_processing`
    /// so a montage/filter tweak doesn't re-run whole-file ASR.
    pub(crate) asr_for:    Option<super::edits::AsrSpec>,
    /// The ZapLine-plus spec `asr_clean` was built for (materialized right after ASR).
    pub(crate) zapline_for: Option<super::edits::ZapLineSpec>,
    /// Channel-kind signature when the materialized clean pass ran (re-runs if EEG set changes).
    pub(crate) clean_kinds_for: u64,
    /// Flagged bad-channel indices when the materialized clean pass ran (excluded from ASR/ZapLine).
    pub(crate) clean_bad_for: Vec<usize>,
    /// Diagnostic report from the most recent ASR pass (channel counts, % modified, % var retained).
    pub(crate) asr_report: Option<crate::asr::AsrReport>,
    /// Diagnostic report from the most recent ZapLine-plus pass (components removed, chunks).
    pub(crate) zapline_report: Option<crate::dsp::ZapLineReport>,
    /// In-flight background ASR + ZapLine pass.
    pub(crate) asr_rx:     Option<std::sync::mpsc::Receiver<(Arc<crate::asr::AsrClean>, Option<crate::asr::AsrReport>, Option<crate::dsp::ZapLineReport>)>>,
    /// Cooperative cancel token for the in-flight ASR + ZapLine worker thread.
    pub(crate) asr_cancel: Option<Arc<std::sync::atomic::AtomicBool>>,
    /// Progress (0–100) of the in-flight ASR pass, updated from the worker thread.
    pub(crate) asr_progress: Arc<std::sync::atomic::AtomicU32>,
    /// Online ASR state for a **live** stream (whole-recording ASR can't apply to an
    /// unbounded stream).  `Some` only after the user finishes calibrating a live pane; the
    /// cleaned samples grow into `clean` and are served as `asr_source`.
    pub(crate) asr_live:   Option<LiveAsr>,
    /// Raw sample index where an **in-progress** live calibration started, i.e. the user
    /// clicked "Calibrate" and is bracketing a clean stretch (`Stop calibration` ends it).
    /// `Some` ⇒ calibration is being recorded now; the plot shades `[start, head]`.
    pub(crate) asr_calib_start: Option<usize>,
    /// Shared control block when this live document is backed by a **Live Replay**
    /// feeder (rather than a real LSL inlet).  `None` for ordinary files and LSL.
    pub(crate) replay:          Option<Arc<super::replay::ReplayControl>>,
    /// Live BCI calibration windows & sliding decode bracket painted onto the main
    /// EEG plot by `ui::plot`.  Updated by the BCI pane each frame when active.
    pub(crate) bci_overlays:    Vec<crate::ui::plot::BciOverlaySpan>,
}

/// The channel set, rate and length a model would be handed, derived from the edit chain
/// without decoding a sample.  Produced by [`Document::dry_channels`].
///
/// Holds owned names so it can outlive the borrow of the document — the inference pane caches
/// one and recompiles against it whenever the edit chain changes.
#[cfg(feature = "onnx")]
pub(crate) struct DryChannels {
    pub(crate) names:           Vec<String>,
    pub(crate) kinds:           Vec<crate::signal::ChannelKind>,
    pub(crate) units:           Vec<String>,
    pub(crate) unit_declared:   Vec<bool>,
    pub(crate) positions:       Vec<Option<[f32; 3]>>,
    pub(crate) source_indices:  Vec<Option<usize>>,
    pub(crate) sfreq:           f32,
    pub(crate) n_samples:       usize,
    /// What the edit chain will already have applied — the tensorizer must not redo it.
    pub(crate) normalize:       crate::io::Normalize,
    pub(crate) normalize_scope: crate::dsp::FilterScope,
    pub(crate) normalize_clamp: Option<f32>,
    pub(crate) resampled:       bool,
    pub(crate) resample_method: Option<crate::dsp::ResampleMethod>,
    /// Number of source channels hidden by the channel-visibility projection (and therefore
    /// excluded from the baked tensor).
    pub(crate) hidden_count:    usize,
    /// Spatial reference implied by the document's active montage or baked tab provenance.
    pub(crate) reference:       crate::profile::ReferenceKind,
    /// Full signal provenance (filters, notches, mains, ASR/ICA, bad/interpolated channels).
    pub(crate) provenance:      crate::infer::SignalProvenance,
}

#[cfg(feature = "onnx")]
impl DryChannels {
    /// Build owned per-channel metadata for [`crate::profile::apply_dry`].
    pub(crate) fn dry_channel_metas(&self) -> Vec<crate::profile::DryChannelMeta> {
        (0..self.names.len()).map(|i| crate::profile::DryChannelMeta {
            name:          self.names[i].clone(),
            kind:          self.kinds[i],
            unit:          self.units.get(i).cloned().unwrap_or_default(),
            unit_declared: self.unit_declared.get(i).copied().unwrap_or(false),
            pos:           self.positions.get(i).copied().flatten(),
            scale:         1.0,
            source_idx:    self.source_indices.get(i).copied().flatten(),
        }).collect()
    }

    /// What the edit chain has already done to these samples, for the contract's benefit.
    pub(crate) fn applied(&self) -> crate::infer::SignalProvenance {
        let mut p = self.provenance.clone();
        p.resampled       = self.resampled;
        p.resample_method = self.resample_method;
        p.normalize       = self.normalize;
        p.normalize_scope = self.normalize_scope;
        p.normalize_clamp = self.normalize_clamp;
        p.reference       = self.reference;
        p
    }

    /// A cheap signature of everything a contract compiles against, so the inference pane can
    /// re-derive this each frame (it is inexpensive) while recompiling the contract only when
    /// something actually moved (it is not — a group may carry hundreds of channel aliases).
    pub(crate) fn sig(&self) -> u64 {
        let mut h = 0xcbf29ce484222325u64;                    // FNV-1a, as `ch_kinds_sig`
        let mut eat = |bytes: &[u8]| {
            for b in bytes { h = (h ^ *b as u64).wrapping_mul(0x100000001b3); }
        };
        for (i, (n, k)) in self.names.iter().zip(&self.kinds).enumerate() {
            eat(n.as_bytes());
            eat(&[*k as u8, 0xff]);
            if let Some(u) = self.units.get(i) { eat(u.as_bytes()); }
            eat(&[u8::from(self.unit_declared.get(i).copied().unwrap_or(false))]);
            if let Some(Some(p)) = self.positions.get(i) {
                for &v in p { if v.is_finite() { eat(&v.to_bits().to_le_bytes()); } }
            }
        }
        eat(&self.sfreq.to_le_bytes());
        eat(&self.n_samples.to_le_bytes());
        eat(&[
            self.normalize as u8,
            self.normalize_scope as u8,
            self.resampled as u8,
            self.resample_method.map_or(255u8, |m| m as u8),
            self.reference as u8,
        ]);
        eat(&self.normalize_clamp.unwrap_or(-1.0).to_bits().to_le_bytes());
        eat(&self.hidden_count.to_le_bytes());
        eat(&self.provenance.bandpass_hz.0.unwrap_or(-1.0).to_bits().to_le_bytes());
        eat(&self.provenance.bandpass_hz.1.unwrap_or(-1.0).to_bits().to_le_bytes());
        for &f in &self.provenance.notches_hz {
            eat(&f.to_bits().to_le_bytes());
        }
        eat(&self.provenance.mains_hz.unwrap_or(-1.0).to_bits().to_le_bytes());
        eat(&[u8::from(self.provenance.asr_applied), u8::from(self.provenance.ica_applied)]);
        for s in &self.provenance.bad_channels { eat(s.as_bytes()); eat(&[0xfe]); }
        for s in &self.provenance.interpolated_channels { eat(s.as_bytes()); eat(&[0xfd]); }
        h
    }
}

/// The compiled processing plan for baking a document's signal on export — everything but the
/// per-region crop, which the caller applies afterward.  Produced by [`Document::export_plan`]
/// and consumed by [`crate::io::bake::bake`]; shared by single-file and session export so both
/// paths bake identically.
pub(crate) struct ExportPlan {
    pub(crate) source:      Arc<dyn crate::io::FiniteSource>,
    pub(crate) asr_clean:   Option<Arc<crate::asr::AsrClean>>,
    pub(crate) interp:      Option<Vec<crate::montage::MontageChannel>>,
    pub(crate) montage:     Option<Vec<crate::montage::MontageChannel>>,
    pub(crate) is_csd:      bool,
    pub(crate) proj:        Option<Vec<(usize, String)>>,
    pub(crate) filters:        Vec<crate::dsp::FilterSpec>,
    pub(crate) filter_scope:   crate::dsp::FilterScope,
    pub(crate) preprocess:     crate::app::edits::Preprocess,
    pub(crate) kind_overrides: Vec<crate::signal::ChannelKind>,
    #[cfg_attr(not(feature = "onnx"), allow(dead_code))]
    pub(crate) electrodes:     Option<Arc<std::collections::HashMap<String, crate::topo::Electrode>>>,
    #[cfg_attr(not(feature = "onnx"), allow(dead_code))]
    pub(crate) reference:      crate::profile::ReferenceKind,
    #[cfg(feature = "onnx")]
    pub(crate) provenance:     crate::infer::SignalProvenance,
}

/// Map a document's [`MontageSpec`] to the [`crate::profile::ReferenceKind`] it produces.
pub(crate) fn reference_from_montage(spec: &crate::montage::MontageSpec) -> crate::profile::ReferenceKind {
    use crate::montage::MontageSpec;
    use crate::profile::ReferenceKind;
    match spec {
        MontageSpec::Csd { .. }                     => ReferenceKind::Csd,
        MontageSpec::Average                        => ReferenceKind::CommonAverage,
        MontageSpec::Reference { refs } if !refs.is_empty()   => ReferenceKind::Monopolar,
        MontageSpec::Bipolar { pairs } if !pairs.is_empty()   => ReferenceKind::Bipolar,
        MontageSpec::Reference { .. } | MontageSpec::Bipolar { .. } => ReferenceKind::Unknown,
    }
}

impl ExportPlan {
    /// True when `preprocess.resample_hz` will actually resample `source` (positive target
    /// rate distinct from `source.sfreq()`).
    #[cfg(feature = "onnx")]
    pub(crate) fn actually_resampled(&self) -> bool {
        self.preprocess.resample_hz.is_some_and(|hz| {
            hz.is_finite() && hz > 0.0 && (hz as f64 - self.source.sfreq() as f64).abs() >= 1e-6
        })
    }
}

/// Live-ASR working state — a **handle** to a background worker.  The online finalizer runs
/// off the render thread (a 256-channel window reconstruction is O(n³) and would freeze the
/// UI if run per frame), reading the raw ring and pushing cleaned samples into the shared
/// `clean` ring served as `asr_source`; this struct is what the main thread keeps to steer it.
///
/// Holds the spec it was calibrated under (a `cutoff`/`enabled` change re-fits or tears it
/// down), the raw index window `[a, b)` the model was learned from (shaded on the plot), the
/// fixed look-ahead `delay` (for the "~Xs behind" readout, since `proc` now lives in the
/// worker), whether the model fit is still running (`fitting` — the fit itself is off-thread,
/// so this drives a "fitting model…" state while the cleaned trace is briefly absent), the
/// command channel (**dropping `cmd` signals the worker to stop**), and the `outcome` channel
/// the worker reports fit success/failure on (a degenerate reference tears the handle down).
pub(crate) struct LiveAsr {
    pub(crate) for_spec: super::edits::AsrSpec,
    pub(crate) calib:    (usize, usize),
    pub(crate) delay:    usize,
    pub(crate) fitting:  bool,
    /// `edits.ch_kinds_sig()` when the worker was spawned.  Cleaning is scoped to the scalp-EEG
    /// rows, so the channel *kinds* pick the model's channel set — retyping a channel mid-session
    /// changes that set, and the fitted model's dimension no longer matches.  A cutoff change can
    /// be hot-swapped via [`AsrCmd::Refit`]; this cannot, so a mismatch tears the worker down and
    /// asks for a fresh bracket.
    pub(crate) for_kinds: u64,
    /// Bad-channel indices excluded from the scalp-EEG subset when the worker was spawned;
    /// toggling bad/interpolated channels changes the fitted channel set just like retyping.
    pub(crate) for_bad:  Vec<usize>,
    pub(crate) cmd:      std::sync::mpsc::Sender<AsrCmd>,
    pub(crate) outcome:  std::sync::mpsc::Receiver<Result<(), String>>,
    /// The cleaned source, held here until the worker's first push rather than installed as
    /// `asr_source` immediately.  The off-thread fit takes seconds during which the cleaned
    /// ring can't grow, so installing eagerly would freeze the sweep head (it follows the
    /// cleaned length) for the whole fit.  Kept pending, the live view decodes raw and keeps
    /// moving until real cleaned samples exist; [`install_live_asr_when_ready`] then swaps it
    /// in as one clean raw→cleaned transition.  `None` once installed (or during a re-fit,
    /// which keeps the already-flowing cleaned source).
    pub(crate) pending_source: Option<Arc<dyn crate::io::FiniteSource>>,
}

/// A steering message to the live-ASR worker.  The only non-terminal command is a re-fit —
/// the worker re-reads its own reference window and recalibrates **off the render thread**
/// (a 256-channel `calibrate` is O(n³)+ and would freeze the UI on the spot), then swaps the
/// model in via [`crate::asr::AsrLive::refit`], keeping its exact cursor.  Stopping is
/// signalled by dropping the [`LiveAsr::cmd`] sender, which the worker sees as a disconnect.
pub(crate) enum AsrCmd {
    /// Re-fit on the same reference window at a new cutoff + covariance metric.
    Refit(f64, crate::asr::AsrMetric),
}

impl Document {
    /// A freshly-opened document awaiting its background load.
    pub(crate) fn loading(
        id:        super::DocId,
        file_name: Option<String>,
        path:      Option<PathBuf>,
        rx:        std::sync::mpsc::Receiver<Result<LoadMsg, String>>,
    ) -> Self {
        Self {
            id,
            overview:       None,
            overview_orig:  None,
            overview_rx:    None,
            row_height:     None,
            ch_spread:      Vec::new(),
            rescale_after:  None,
            scale_gen:      0,
            ch_gain:        Vec::new(),
            group_scales:   Vec::new(),
            group_ema:      Vec::new(),
            bids_ch_meta:   Vec::new(),
            ch_meta:        Vec::new(),
            ch_kinds_sig:   0,
            #[cfg(feature = "onnx")]
            predictions: None,
            #[cfg(feature = "onnx")]
            baked_applied: None,
            seek_request: None,
            live_active:     false,
            live_scale_auto: true,
            live_scale_fit:  false,
            live_scale_ema:  None,
            live_rate:       None,
            live_rate_prev:  None,
            live_seen:       None,
            live_health:     None,
            live_metadata:     std::collections::BTreeMap::new(),
            live_metadata_ver: 0,
            live_quality:    Vec::new(),
            live_quality_t:  None,
            live_psd:        Vec::new(),
            live_psd_t:      None,
            live_spectrum:   Vec::new(),
            live_spectrum_t: None,
            live_spectrum_method: crate::dsp::SpectrumMethod::Welch,
            audio_playing:   false,
            audio_volume:    0.7,
            source:         None,
            loading:        Some(rx),
            loading_status: None,
            file_name,
            path,
            stream_index:   None,
            info:           None,
            error:          None,
            edits:            Edits::default(),
            annotations_rx:   None,
            annotations_done: false,
            undo:             Vec::new(),
            redo:             Vec::new(),
            dirty:            false,
            selected:         None,
            crop_selected:    None,
            chain:            None,
            chain_for:        Vec::new(),
            chain_scope:      crate::dsp::FilterScope::default(),
            chain_ch_sig:     0,
            montage:          None,
            montage_for:      None,
            montage_fast:     None,
            interp_for:       None,
            ica_for:          None,
            montage_ch_sig:   0,
            electrodes:       None,
            pending_sidecars: None,
            bids_filters:     Default::default(),
            bids_reference:   crate::profile::ReferenceKind::Unknown,
            bids_bad_channels: Vec::new(),
            spectrum:         Default::default(),
            spectrum_cancel:  None,
            topo_psd:         Default::default(),
            topo_psd_cancel:  None,
            spectrogram:      Default::default(),
            spectrogram_cancel: None,
            badchan:          Default::default(),
            erp:              Default::default(),
            erp_cancel:       None,
            ica:              Default::default(),
            ica_cancel:       None,
            bci:              Default::default(),
            bci_cancel:       None,
            asr_clean:        None,
            asr_source:       None,
            asr_for:          None,
            zapline_for:      None,
            clean_kinds_for:  0,
            clean_bad_for:    Vec::new(),
            asr_report:       None,
            zapline_report:   None,
            asr_rx:           None,
            asr_cancel:       None,
            asr_progress:     Arc::new(std::sync::atomic::AtomicU32::new(0)),
            asr_live:         None,
            asr_calib_start:  None,
            replay:           None,
            bci_overlays:     Vec::new(),
        }
    }

    /// A live-recording document: already backed by a growing [`LiveSource`], with
    /// no background load and no source annotations (markers arrive live and are
    /// pushed onto the edit overlay).  On stop the spooled BDF is reopened and
    /// swapped into `source`, turning this into an ordinary recording.
    pub(crate) fn live(
        id:     super::DocId,
        source: Arc<dyn crate::io::FiniteSource>,
        name:   String,
    ) -> Self {
        let (_tx, rx) = std::sync::mpsc::channel();   // never used; live has no loader
        let info = crate::ui::FileInfo {
            name:          name.clone(),
            format:        source.format(),
            start_time:    source.start_time(),
            size_bytes:    0,
            power_line_hz: None,
            reference:     None,
            task_name:     None,
            manufacturer:  None,
            bids_sidecars: Vec::new(),
            warnings:      source.warnings().to_vec(),
        };
        Self {
            source:           Some(source),
            loading:          None,
            loading_status:   None,
            info:             Some(info),
            annotations_done: true,        // markers come from the live stream, not a scan
            live_active:      true,
            live_scale_auto:  true,
            ..Self::loading(id, Some(name), None, rx)
        }
    }

    /// Current human-readable status while `loading` is active (falls back to `"Loading"`).
    pub(crate) fn loading_label(&self) -> String {
        self.loading_status.as_ref()
            .and_then(|m| m.lock().ok().map(|s| s.clone()))
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "Loading".to_string())
    }

    /// Whether this document is a live, still-growing recording (backed by a
    /// `LiveSource`).  Distinguishes the in-progress live session from the ordinary
    /// file it becomes once stopped/disconnected.
    pub(crate) fn is_live(&self) -> bool {
        self.live_active && self.source.as_ref().is_some_and(|s| s.format() == "LIVE")
    }

    /// While a live-ASR model is loading — from "Stop calibration" until the cleaned trace
    /// actually arrives — the label for a plot loading indicator; `None` once cleaning is live.
    /// Spans exactly [`LiveAsr::pending_source`] being held (the off-thread fit, then the
    /// look-ahead warmup before the first cleaned push), so the overlay covers the whole gap
    /// the raw-fallback view is bridging.
    pub(crate) fn live_asr_loading_label(&self) -> Option<&'static str> {
        let la = self.asr_live.as_ref()?;
        la.pending_source.as_ref()?;   // installed ⇒ cleaned plot has arrived
        Some(if la.fitting { "Fitting ASR model…" } else { "Starting ASR…" })
    }

    /// Refresh per-channel live signal quality from the recent raw window, on a throttle so it
    /// costs a short read + a cheap reduction a couple of times a second, not every frame.  Runs
    /// only for a live document and always on the **raw** source (quality is an electrode
    /// property, below any montage/filter — the same reason bad-channel detection uses raw).
    /// `now` is the egui wall-clock.
    pub(crate) fn update_live_quality(&mut self, now: f64) {
        use rayon::prelude::*;
        const WINDOW_S:   f64 = 2.0;    // enough to resolve a 50 Hz line and average out bursts
        const INTERVAL_S: f64 = 0.4;    // refresh cadence — quality changes slowly
        if !self.is_live() { return; }
        if self.live_quality_t.is_some_and(|t| now - t < INTERVAL_S) { return; }
        let Some(src) = self.source.clone() else { return };
        // Gate passive EEG-µV quality metrics to scalp-EEG channels only so ECG, EMG, EOG,
        // Audio, Orientation, IMU, and other modalities never get judged by EEG µV thresholds.
        let is_eeg: Vec<bool> = if !self.ch_meta.is_empty() {
            self.ch_meta.iter().map(|m| m.kind == crate::signal::ChannelKind::Eeg).collect()
        } else if let Some(meta) = src.channel_meta() {
            meta.iter().map(|m| m.kind == crate::signal::ChannelKind::Eeg).collect()
        } else {
            Vec::new()
        };
        if !is_eeg.iter().any(|&e| e) {
            self.live_quality.clear();
            self.live_quality_t = Some(now);
            return;
        }
        let fs = src.sfreq() as f64;
        if fs <= 0.0 { return; }
        let n = src.n_samples();
        let w = ((WINDOW_S * fs) as usize).max(1);
        if n < (fs as usize).max(1) { return; }   // need ≳ 1 s before a verdict is meaningful
        let i0    = n.saturating_sub(w);
        let raw   = src.read_raw(i0, n);           // per source channel, f32
        let valid = src.sample_valid(i0, n);
        let fresh: Vec<Option<crate::dsp::quality::Quality>> = raw.par_iter().enumerate().map(|(i, ch)| {
            if !is_eeg.get(i).copied().unwrap_or(false) {
                return None;
            }
            let buf: Vec<f64> = ch.iter().map(|&v| v as f64).collect();
            crate::dsp::quality::channel_quality_valid(&buf, valid.as_deref(), fs)
        }).collect();
        // Smooth metrics across updates so channels sitting near a threshold don't flicker
        // every 0.4 s, while real disconnects still cross within ~1 s.  A transient window
        // with >50% packet loss (`cur == None`) preserves the previous EEG verdict rather
        // than wiping electrode status mid-drop.
        const SMOOTH_ALPHA: f64 = 0.35;
        if self.live_quality.len() == fresh.len() {
            for (i, (prev, cur)) in self.live_quality.iter_mut().zip(fresh).enumerate() {
                if !is_eeg.get(i).copied().unwrap_or(false) {
                    *prev = None;
                } else {
                    *prev = match (*prev, cur) {
                        (Some(p), Some(c)) => Some(crate::dsp::quality::Quality::smooth(p, c, SMOOTH_ALPHA)),
                        (Some(p), None)    => Some(p),
                        (None, c)          => c,
                    };
                }
            }
        } else {
            self.live_quality = fresh;
        }
        self.live_quality_t = Some(now);
    }

    /// Refresh the recent-window per-channel PSD for a live band-power topomap, on a throttle.
    /// A ~4 s window gives enough frequency resolution for the low bands; decoded through the
    /// active live processing (`decode_source()` + channel-preserving montage/interp + filter)
    /// so the live band map reflects Live ASR, CAR/CSD, bad-channel interpolation, and filters.
    /// Called only while a live Band-mode topomap is on screen (`app.rs` gates it).
    pub(crate) fn update_live_psd(&mut self, now: f64) {
        const WINDOW_S:   f64 = 4.0;
        const INTERVAL_S: f64 = 0.5;
        if !self.is_live() { return; }
        if self.live_psd_t.is_some_and(|t| now - t < INTERVAL_S) { return; }
        let Some(src) = self.decode_source() else { return };
        let fs = src.sfreq() as f64;
        if fs <= 0.0 { return; }
        let dur   = src.duration_s();
        let t0    = (dur - WINDOW_S).max(0.0);
        let wsamp = ((dur - t0) * fs) as usize;
        if wsamp < (fs as usize).max(8) { return; }    // too short for a spectrum yet
        let keep_ch = !self.edits.montage.as_ref().is_some_and(|m| m.replaces_channels());
        let montage = if keep_ch { self.montage.as_deref().map(Vec::as_slice) } else { None };
        let fast    = if keep_ch { self.montage_fast.as_ref() } else { None };
        let cache   = src.decode_view(t0, dur, 1usize << 28, None, montage, self.chain.as_deref(), fast);
        let raw: Vec<Vec<f64>> = (0..cache.n_channels)
            .map(|ci| cache.trace(ci).map(crate::data::stats::to_f64).unwrap_or_default())
            .collect();
        self.live_psd   = crate::dsp::spectrum::psd_set(&raw, fs);
        self.live_psd_t = Some(now);
    }

    /// Refresh the rolling recent-window spectrum for a live spectrum pane, on a throttle.
    /// Decodes the recent window through the **current processing** (Live ASR + montage + filter,
    /// projected to the displayed channels) so the spectrum mirrors the plot — you can watch a
    /// notch filter or Live ASR clean the spectrum live.  Honors the pane's
    /// [`SpectrumMethod`](crate::dsp::SpectrumMethod); switching it rebuilds immediately (past
    /// the throttle).  Called only while a live spectrum pane in `LiveRolling` scope is on
    /// screen (`app.rs` gates it).
    pub(crate) fn update_live_spectrum(&mut self, now: f64, method: crate::dsp::SpectrumMethod) {
        use rayon::prelude::*;
        const WINDOW_S:   f64 = 4.0;    // enough resolution for the low EEG bands
        const INTERVAL_S: f64 = 0.2;    // ~5 Hz refresh — live but cheap (bounded window)
        if !self.is_live() { return; }
        // Throttle, but rebuild at once when the estimator changed so the toggle feels instant.
        if self.live_spectrum_method == method
            && self.live_spectrum_t.is_some_and(|t| now - t < INTERVAL_S) { return; }
        let Some(src) = self.decode_source() else { return };
        let fs = src.sfreq() as f64;
        if fs <= 0.0 { return; }
        let dur   = src.duration_s();
        let t0    = (dur - WINDOW_S).max(0.0);
        let wsamp = ((dur - t0) * fs) as usize;
        if wsamp < 8 { return; }                       // too short for a spectrum yet
        // Force a raw (non-enveloped) decode of the recent window: bins ≥ raw samples.
        let target = 1usize << 28;
        let cache  = src.decode_view(t0, dur, target, None,
            self.montage.as_deref().map(Vec::as_slice), self.chain.as_deref(), self.montage_fast.as_ref());

        let raw     = method == crate::dsp::SpectrumMethod::Raw;
        let nperseg = crate::dsp::default_nperseg_for_fs(cache.n_points(), fs, 4.0);
        if !raw && nperseg == 0 { return; }            // window shorter than a Welch/MT segment
        let mt_tapers = (method == crate::dsp::SpectrumMethod::Multitaper && nperseg >= 8)
            .then(|| crate::dsp::DpssTapers::new(
                nperseg,
                crate::dsp::DEFAULT_NW.min(nperseg as f64 * 0.45),
                None,
            ))
            .flatten();
        // Displayed (visible / renamed) channels, mirroring the plot; one spectrum each.
        let proj = self.edits.channel_projection(&cache.channel_names);
        self.live_spectrum = proj.par_iter().map(|(ci, name)| {
            let psd = cache.trace(*ci).map(|t| {
                let sig = crate::data::stats::to_f64(t);
                match method {
                    crate::dsp::SpectrumMethod::Raw =>
                        crate::dsp::magnitude_spectrum(&sig, fs),
                    crate::dsp::SpectrumMethod::Welch =>
                        crate::dsp::welch(&sig, fs, nperseg, nperseg / 2),
                    crate::dsp::SpectrumMethod::Multitaper =>
                        mt_tapers.as_ref().map(|tp| tp.psd_segmented(
                            &sig, fs, nperseg / 2, crate::dsp::MultitaperWeighting::Adaptive,
                        )).unwrap_or(crate::dsp::Psd { freqs: Vec::new(), psd: Vec::new() }),
                }
            }).unwrap_or(crate::dsp::Psd { freqs: Vec::new(), psd: Vec::new() });
            (name.clone(), psd)
        }).collect();
        self.live_spectrum_t      = Some(now);
        self.live_spectrum_method = method;
    }

    /// Is this document *the whole file* at `path`?
    ///
    /// The question every "already open — focus it instead" check is really asking, and
    /// the reason it can't just compare paths: one stream of a container shares its file's
    /// path with all the others, so a plain path match would answer yes for a document
    /// that holds only a fraction of the recording.
    pub(crate) fn is_whole_file(&self, path: &std::path::Path) -> bool {
        self.stream_index.is_none() && self.path.as_deref() == Some(path)
    }

    /// The source every decode consumer should read from: the ASR-cleaned in-memory
    /// source when ASR is active, else the original file source.  Keeps the ASR
    /// substitution in one place (raw → ASR sits *below* montage/filter/ICA).
    pub(crate) fn decode_source(&self) -> Option<Arc<dyn crate::io::FiniteSource>> {
        self.asr_source.clone().or_else(|| self.source.clone())
    }

    /// The effective processing plan for baking this document's signal on export — ASR →
    /// interp/montage/ICA → filter → resample/normalize → projection, compiled against the
    /// source.  Shared by single-file [`do_export`](Self::do_export) and session export so both
    /// bake byte-identically.  `None` when the document has no source yet.  Crop is **not** part
    /// of the plan: it is a per-region tail the caller applies via [`crate::io::ExportData::with_regions`]
    /// (and session export skips it, as per-stream crops can't share one timeline).
    pub(crate) fn export_plan(&self) -> Option<ExportPlan> {
        let source = self.source.clone()?;
        let asr_clean = self.asr_clean.clone();
        // With ICA cleaning active it owns the display channel set: fold the whole
        // `ica ∘ montage ∘ interp ∘ projection` into one composite plan (identical to the decode
        // path's `compile_channel_plan`) applied as the montage.  Otherwise the usual
        // montage + interp + projection.
        let (montage, interp, proj) = if let Some(ica) = self.edits.ica.as_ref().filter(|s| !s.is_empty()) {
            let base = self.compile_display_base(source.channel_names());
            let disp: Vec<String> = base.iter().map(|c| c.name.clone()).collect();
            if ica.is_active_for(&disp) {
                let ica_plan = ica.compile(&disp);
                let composite = crate::interp::compose(&ica_plan, &base);
                (Some(composite), None::<Vec<crate::montage::MontageChannel>>, None::<Vec<(usize, String)>>)
            } else {
                let montage = self.edits.montage.as_ref()
                    .map(|spec| self.compile_montage_spec(spec, source.channel_names()));
                let eeg_mask = self.eeg_mask(source.channel_names());
                let interp = self.edits.interp.as_ref().filter(|s| !s.is_empty()).map(|spec| {
                    let positions = crate::interp::positions_for(source.channel_names(), self.electrodes.as_deref());
                    spec.compile_scoped(source.channel_names(), &positions, Some(&eeg_mask))
                });
                let proj = if self.edits.montage.as_ref().is_some_and(|m| m.replaces_channels()) {
                    None
                } else {
                    self.edits.visible_projection(usize::MAX)
                };
                (montage, interp, proj)
            }
        } else {
            // Montage: when active it owns the channel set, so the hide/reorder/rename
            // projection is skipped.  Scalp-only CAR / CSD (Phase 3) matches the decode path.
            let montage = self.edits.montage.as_ref()
                .map(|spec| self.compile_montage_spec(spec, source.channel_names()));
            // Bad-channel interpolation, a full N-channel plan applied before the montage
            // (raw → interpolate → montage); channel-preserving and scoped to scalp EEG.
            let eeg_mask = self.eeg_mask(source.channel_names());
            let interp = self.edits.interp.as_ref().filter(|s| !s.is_empty()).map(|spec| {
                let positions = crate::interp::positions_for(source.channel_names(), self.electrodes.as_deref());
                spec.compile_scoped(source.channel_names(), &positions, Some(&eeg_mask))
            });
            let proj = if self.edits.montage.as_ref().is_some_and(|m| m.replaces_channels()) {
                None
            } else {
                self.edits.visible_projection(usize::MAX)
            };
            (montage, interp, proj)
        };
        let kind_overrides: Vec<crate::signal::ChannelKind> = self
            .source_meta(source.channel_names())
            .into_iter()
            .map(|m| m.kind)
            .collect();
        let edit_ref = self.edits.montage.as_ref()
            .map(reference_from_montage)
            .filter(|r| *r != crate::profile::ReferenceKind::Unknown);
        #[cfg(feature = "onnx")]
        let reference = edit_ref
            .or_else(|| self.baked_applied.as_ref().map(|a| a.reference).filter(|r| *r != crate::profile::ReferenceKind::Unknown))
            .unwrap_or(self.bids_reference);
        #[cfg(not(feature = "onnx"))]
        let reference = edit_ref.unwrap_or(self.bids_reference);
        #[cfg(feature = "onnx")]
        let provenance = {
            let mut p = self.baked_applied.clone().unwrap_or_default();
            p.reference = reference;
            p.merge_bids_filters(&self.bids_filters);
            p.merge_filter_specs(&self.edits.filters);
            if let Some(z) = self.edits.zapline.filter(|z| z.enabled) {
                p.add_notch(z.line_hz);
            }
            if let Some(hz) = self.info.as_ref().and_then(|i| i.power_line_hz) {
                p.mains_hz = Some(hz);
            }
            p.asr_applied |= self.asr_clean.is_some() && self.edits.asr.is_some_and(|a| a.enabled);
            p.ica_applied |= self.edits.ica.as_ref().is_some_and(|s| !s.is_empty());
            let src_names = source.channel_names();
            let pos = crate::interp::positions_for(src_names, self.electrodes.as_deref());
            let mut interp_set: std::collections::HashSet<String> = std::collections::HashSet::new();
            if let Some(interp_spec) = &self.edits.interp {
                for &bi in &interp_spec.bad {
                    if let Some(nm) = src_names.get(bi) {
                        if pos.get(bi).and_then(|x| *x).is_some() {
                            if !p.interpolated_channels.contains(nm) {
                                p.interpolated_channels.push(nm.clone());
                            }
                            interp_set.insert(nm.clone());
                        } else if !p.bad_channels.contains(nm) {
                            p.bad_channels.push(nm.clone());
                        }
                    }
                }
            }
            for nm in &self.bids_bad_channels {
                if !interp_set.contains(nm) && !p.interpolated_channels.contains(nm)
                    && !p.bad_channels.contains(nm)
                {
                    p.bad_channels.push(nm.clone());
                }
            }
            p
        };
        Some(ExportPlan {
            source, asr_clean, interp, montage,
            is_csd:       self.is_csd_active(),
            proj,
            filters:      self.edits.filters.clone(),
            filter_scope: self.edits.filter_scope,
            preprocess:   self.edits.preprocess,
            kind_overrides,
            electrodes:   self.electrodes.clone(),
            reference,
            #[cfg(feature = "onnx")]
            provenance,
        })
    }

    /// The channel set a model would see, **without decoding anything**.
    ///
    /// Returns `None` while the document has no source or is actively streaming live.
    #[cfg(feature = "onnx")]
    pub(crate) fn dry_channels(&self) -> Option<DryChannels> {
        if self.is_live() {
            return None;
        }
        let plan   = self.export_plan()?;
        let source = &plan.source;
        let src_names = source.channel_names();
        let src_meta  = self.source_meta(src_names);
        let kind_of = |i: usize| plan.kind_overrides.get(i).copied().unwrap_or_default();
        let unit_of = |i: usize| src_meta.get(i).map(|m| (m.unit.clone(), m.unit_declared))
            .unwrap_or_else(|| (String::new(), false));

        // A montage owns the channel set; otherwise the hide/reorder/rename projection does;
        // otherwise the channels are the source's own.  Same precedence as `bake`.
        let mut hidden_count = 0usize;
        let (names, kinds, units, unit_declared, source_indices) = if let Some(m) = plan.montage.as_ref() {
            let mut m_kinds = Vec::with_capacity(m.len());
            let mut m_units = Vec::with_capacity(m.len());
            let mut m_decl  = Vec::with_capacity(m.len());
            for mc in m {
                let dom = mc.terms.iter()
                    .fold(None::<(usize, f64)>, |best, &(si, w)| match best {
                        Some((_, bw)) if w.abs() <= bw.abs() => best,
                        _ => Some((si, w)),
                    })
                    .map(|(si, _)| si)
                    .unwrap_or(0);
                m_kinds.push(kind_of(dom));
                let (u, d) = unit_of(dom);
                m_units.push(u);
                m_decl.push(d);
            }
            if let Some(p) = plan.proj.as_ref() {
                hidden_count = m.len().saturating_sub(p.len());
                (p.iter().map(|(_, n)| n.clone()).collect(),
                 p.iter().map(|&(i, _)| m_kinds.get(i).copied().unwrap_or_default()).collect(),
                 p.iter().map(|&(i, _)| m_units.get(i).cloned().unwrap_or_default()).collect(),
                 p.iter().map(|&(i, _)| m_decl.get(i).copied().unwrap_or(false)).collect(),
                 vec![None; p.len()])
            } else {
                (m.iter().map(|c| c.name.clone()).collect::<Vec<_>>(),
                 m_kinds, m_units, m_decl, vec![None; m.len()])
            }
        } else if let Some(p) = plan.proj.as_ref() {
            hidden_count = src_names.len().saturating_sub(p.len());
            let mut u_vec = Vec::with_capacity(p.len());
            let mut d_vec = Vec::with_capacity(p.len());
            for &(i, _) in p {
                let (u, d) = unit_of(i);
                u_vec.push(u);
                d_vec.push(d);
            }
            (p.iter().map(|(_, n)| n.clone()).collect(),
             p.iter().map(|(i, _)| kind_of(*i)).collect(),
             u_vec, d_vec,
             p.iter().map(|&(i, _)| Some(i)).collect())
        } else {
            let mut u_vec = Vec::with_capacity(src_names.len());
            let mut d_vec = Vec::with_capacity(src_names.len());
            for i in 0..src_names.len() {
                let (u, d) = unit_of(i);
                u_vec.push(u);
                d_vec.push(d);
            }
            (src_names.to_vec(),
             (0..src_names.len()).map(&kind_of).collect(),
             u_vec, d_vec,
             (0..src_names.len()).map(Some).collect())
        };
        let positions = crate::interp::positions_for(&names, self.electrodes.as_deref());

        // Rate and length after the preprocess stage, which is the last thing `bake` does
        // that a contract can observe.
        let src_n = source.export_n_samples();
        let resampled_now = plan.actually_resampled();
        let (sfreq, n_samples) = if resampled_now {
            let hz = plan.preprocess.resample_hz.unwrap();
            (hz, crate::dsp::resampled_len_with(
                src_n, source.sfreq() as f64, hz as f64,
                crate::dsp::ResampleMethod::default()))
        } else {
            (source.sfreq(), src_n)
        };

        let baked = self.baked_applied.clone().unwrap_or_default();
        let resampled = resampled_now || baked.resampled;
        let resample_method = if resampled_now {
            Some(crate::dsp::ResampleMethod::default())
        } else {
            baked.resample_method
        };
        let (normalize, normalize_scope, normalize_clamp) = if plan.preprocess.normalize.is_on() {
            (plan.preprocess.normalize, plan.preprocess.normalize_scope, plan.preprocess.normalize_clamp)
        } else {
            (baked.normalize, baked.normalize_scope, baked.normalize_clamp)
        };

        Some(DryChannels {
            names, kinds, units, unit_declared, positions, source_indices,
            sfreq, n_samples,
            normalize, normalize_scope, normalize_clamp,
            resampled, resample_method, hidden_count,
            reference: plan.reference,
            provenance: plan.provenance,
        })
    }

    /// Stable hash of every document edit that affects what a model receives on Run
    /// (channel set, filters, montage, interp, ICA, ASR, ZapLine, preprocess).
    /// Stored on [`DocPredictions`](super::DocPredictions) so the inference pane can flag
    /// results as stale whenever the user changes processing after scoring.
    #[cfg(feature = "onnx")]
    pub(crate) fn infer_edit_sig(&self) -> u64 {
        let mut h = self.dry_channels().map_or(0xcbf29ce484222325u64, |d| d.sig());
        let mut eat = |bytes: &[u8]| {
            for b in bytes { h = (h ^ *b as u64).wrapping_mul(0x100000001b3); }
        };
        eat(&self.edits.ch_kinds_sig().to_le_bytes());
        eat(&[self.edits.filter_scope as u8]);
        if let Ok(v) = serde_json::to_vec(&self.edits.filters) { eat(&v); }
        if let Ok(v) = serde_json::to_vec(&self.edits.montage) { eat(&v); }
        if let Some(interp) = self.edits.interp.as_ref() {
            eat(&interp.bad.len().to_le_bytes());
            for &b in &interp.bad {
                eat(&b.to_le_bytes());
            }
        }
        if let Some(ica) = self.edits.ica.as_ref() {
            eat(&(Arc::as_ptr(&ica.model) as usize).to_le_bytes());
            for &c in &ica.rejected {
                eat(&c.to_le_bytes());
            }
        }
        eat(&self.asr_clean.as_ref().map_or(0usize, |a| Arc::as_ptr(a) as usize).to_le_bytes());
        if let Ok(v) = serde_json::to_vec(&self.edits.asr)     { eat(&v); }
        if let Ok(v) = serde_json::to_vec(&self.edits.zapline) { eat(&v); }
        eat(&[self.edits.preprocess.detrend as u8, self.edits.preprocess.detrend_scope as u8]);
        h
    }

    /// The live-ASR calibration window to shade on the plot, in local seconds
    /// (`index / sfreq`): the **growing** `[start, head]` while a calibration is being
    /// recorded, or the fixed reference window the active live model was learned from.
    /// `None` when no live calibration is in progress or active.
    pub(crate) fn asr_calib_band(&self) -> Option<(f64, f64)> {
        let fs = self.source.as_ref().map(|s| s.sfreq() as f64).filter(|&f| f > 0.0)?;
        if let Some(start) = self.asr_calib_start {
            let head = self.source.as_ref().map_or(start, |s| s.n_samples());
            return Some((start as f64 / fs, head as f64 / fs));
        }
        self.asr_live.as_ref().map(|la| (la.calib.0 as f64 / fs, la.calib.1 as f64 / fs))
    }

    /// Apply parsed BIDS sidecars once the source has loaded (its channel names
    /// are needed to seed the channel projection).  Layers metadata as the
    /// document's *baseline* — not an undoable edit, and it does not mark the
    /// document dirty (opening a recording should read as unmodified).
    pub(crate) fn apply_sidecars(&mut self, sc: crate::io::bids::Sidecars) {
        let names: Vec<String> = self.source.as_ref()
            .map(|s| s.channel_names().to_vec())
            .unwrap_or_default();
        // channels.tsv → authoritative display names, channel semantics (`type`/`units`),
        // non-EEG default visibility, and `status = bad` baseline bad-channel flags.
        if !sc.channels.is_empty() {
            self.edits.seed_channels(&names, &sc.channels);

            let base: Vec<crate::signal::ChannelMeta> = self.source.as_ref()
                .and_then(|s| s.channel_meta().map(<[_]>::to_vec))
                .unwrap_or_else(|| names.iter().map(|n| crate::signal::ChannelMeta::eeg(n)).collect());
            let (bids_meta, bad_indices) = crate::io::bids::resolve_channel_meta(&names, &base, &sc.channels);
            self.bids_ch_meta = bids_meta;
            self.bids_bad_channels = bad_indices.iter()
                .filter_map(|&bi| names.get(bi).cloned())
                .collect();
            if !bad_indices.is_empty() && self.edits.interp.is_none() {
                self.edits.interp = Some(crate::interp::InterpSpec { bad: bad_indices });
            }
            // Clear cached display semantics so BIDS types/units take effect immediately.
            self.ch_meta.clear();
            self.ch_gain.clear();
            self.group_scales.clear();
            self.group_ema.clear();
        }
        // events.tsv → annotations, replacing the embedded channel scan.
        if let Some(events) = sc.events {
            self.edits.seed_annotations(&events);
            self.annotations_done = true;
        }
        // electrodes.tsv → measured positions for the topomap.
        if !sc.electrodes.is_empty() {
            self.electrodes = Some(Arc::new(crate::topo::place_measured(&sc.electrodes)));
        }
        // _eeg.json → info-panel provenance fields + filter/reference provenance.
        self.bids_filters = sc.eeg.software_filters.clone();
        if let Some(ref r) = sc.eeg.eeg_reference {
            self.bids_reference = crate::io::bids::infer_reference_kind(r);
        }
        if let Some(info) = self.info.as_mut() {
            info.power_line_hz = sc.eeg.power_line_frequency;
            info.reference     = sc.eeg.eeg_reference.clone();
            info.task_name     = sc.eeg.task_name.clone();
            info.manufacturer  = sc.eeg.manufacturer.clone();
            info.bids_sidecars = sc.loaded_files;
        }
    }

    /// Rebuild the compiled filter chain and/or montage when their specs have
    /// changed since last compiled.  Returns `true` when anything was rebuilt so
    /// the caller can invalidate decoded caches (both change the samples).  Cheap
    /// no-op otherwise.  Covers commit, undo, and redo uniformly.  `names` are the
    /// source channel names the montage's indices refer to.
    /// Per-channel filter mask for `edits.filter_scope` against `source_names`,
    /// mapped through any active compiled `montage` plan (a derived channel is
    /// filtered if any of its source terms matches the scope).
    pub(crate) fn filter_mask(
        &self,
        source_names: &[String],
        montage:      Option<&[crate::montage::MontageChannel]>,
    ) -> Vec<bool> {
        let meta = self.source_meta(source_names);
        let src_mask = self.edits.filter_scope.mask_kinds(meta.iter().map(|m| m.kind));
        match montage {
            Some(plan) => {
                let m: Vec<bool> = plan.iter()
                    .map(|mc| mc.terms.iter().any(|&(idx, _)| src_mask.get(idx).copied().unwrap_or(true)))
                    .collect();
                if m.iter().any(|&b| b) { m } else { vec![true; plan.len()] }
            }
            None => src_mask,
        }
    }

    pub(crate) fn sync_processing(&mut self, sfreq: f32, names: &[String]) -> bool {
        let mut changed = false;
        let mut montage_changed = false;
        let ch_sig = self.edits.ch_kinds_sig();
        // The compiled `montage` plan folds in the montage spec, the bad-channel
        // interpolation spec, and the ICA-rejection spec as `ica ∘ montage ∘
        // interp` (raw → interpolate → montage → clean), so a change to *any* of
        // them — or to manual channel-kind overrides — rebuilds it.  Compile montage
        // first so the filter mask below aligns with the derived channel layout.
        if self.montage_for != self.edits.montage
            || self.interp_for != self.edits.interp
            || self.ica_for != self.edits.ica
            || self.montage_ch_sig != ch_sig
        {
            let csd_toggled = self.montage_for.as_ref().is_some_and(|m| m.is_csd())
                != self.edits.montage.as_ref().is_some_and(|m| m.is_csd());
            let replaces_changed = self.montage_for.as_ref().is_some_and(|m| m.replaces_channels())
                != self.edits.montage.as_ref().is_some_and(|m| m.replaces_channels())
                || (self.edits.montage.as_ref().is_some_and(|m| m.replaces_channels())
                    && self.montage_for != self.edits.montage);
            let kinds_while_montage = self.montage_ch_sig != ch_sig && self.edits.montage.is_some();
            self.montage_for    = self.edits.montage.clone();
            self.interp_for     = self.edits.interp.clone();
            self.ica_for        = self.edits.ica.clone();
            self.montage_ch_sig = ch_sig;
            let (plan, fast) = self.compile_channel_plan(names);
            self.montage = plan.map(Arc::new);
            self.montage_fast = fast;
            // Toggling CSD (units µV ↔ µV/m² and ~100× amplitude), switching Bipolar
            // channel layouts, or retyping channels under an active montage invalidates
            // cached display gains/scales so the next frame surveys fresh spreads.
            if csd_toggled || replaces_changed || kinds_while_montage {
                self.row_height = None;
                self.ch_spread.clear();
                self.ch_gain.clear();
                self.group_scales.clear();
                self.group_ema.clear();
                self.ch_meta.clear();
            }
            montage_changed = true;
            changed = true;
        }
        if montage_changed
            || self.chain_for != self.edits.filters
            || self.chain_scope != self.edits.filter_scope
            || self.chain_ch_sig != ch_sig
        {
            self.chain_for    = self.edits.filters.clone();
            self.chain_scope  = self.edits.filter_scope;
            self.chain_ch_sig = ch_sig;
            let disp_names: Vec<String> = self.montage.as_deref()
                .map(|m| m.iter().map(|c| c.name.clone()).collect())
                .unwrap_or_else(|| names.to_vec());
            let disp_kinds: Vec<crate::signal::ChannelKind> = self
                .display_meta(&disp_names)
                .into_iter()
                .map(|m| m.kind)
                .collect();
            let compiled = crate::dsp::FilterChain::design_for_kinds(
                &self.edits.filters, self.edits.filter_scope, &disp_kinds, sfreq,
            );
            self.chain = if compiled.is_empty() { None } else { Some(Arc::new(compiled)) };
            changed = true;
        }
        changed
    }

    /// Compile the combined channel-derivation plan `montage ∘ interp` (raw →
    /// spline-interpolate bad channels → montage) and its O(N) common-reference
    /// fast path, from the current edit specs and electrode geometry.  Returns
    /// `(None, None)` when neither op is active (decode's untouched fast path).
    /// Shared by `sync_processing` (the plot) and the background spectrum /
    /// spectrogram builders so every view derives channels identically.
    /// Effective per-source-channel semantics — the **original** source's inferred meta
    /// (Phase 2) with manual kind overrides layered on, in source-channel order.  The
    /// reliable basis for modality-scoping: the decode source may be an ASR `MemSource`
    /// that reports no `channel_meta`, but every op is channel-preserving, so
    /// source-order kinds still line up with a montage's source indices.
    /// Baseline per-source-channel semantics (BIDS `_channels.tsv` when present,
    /// else raw source header inference) before manual `edits.ch_kinds` overrides.
    pub(crate) fn base_channel_meta(&self, names: &[String]) -> Vec<crate::signal::ChannelMeta> {
        if self.bids_ch_meta.len() == names.len() && !names.is_empty() {
            return self.bids_ch_meta.clone();
        }
        self.source.as_ref()
            .and_then(|s| s.channel_meta().map(<[_]>::to_vec))
            .unwrap_or_else(|| names.iter().map(|n| crate::signal::ChannelMeta::eeg(n)).collect())
    }

    pub(crate) fn source_meta(&self, names: &[String]) -> Vec<crate::signal::ChannelMeta> {
        let base = self.base_channel_meta(names);
        self.edits.effective_meta(&base)
    }

    /// Pure scalp-EEG mask from `source_meta` (includes bad EEG channels so they remain
    /// valid spline-interpolation targets while non-EEG channels stay excluded).
    pub(crate) fn eeg_mask(&self, names: &[String]) -> Vec<bool> {
        self.source_meta(names).iter()
            .map(|m| m.kind == crate::signal::ChannelKind::Eeg)
            .collect()
    }

    /// Which source channels may form a Common Average Reference / EEG re-reference —
    /// scalp EEG only, excluding any bad EEG channel that could not be spline-interpolated
    /// (no 3D position or < 3 good positioned neighbors), so un-repaired noise never
    /// pollutes the reference.
    pub(crate) fn car_ref_mask(&self, names: &[String]) -> Vec<bool> {
        let meta = self.source_meta(names);
        let bad: &[usize] = self.edits.interp.as_ref().map(|s| s.bad.as_slice()).unwrap_or(&[]);
        let pos = crate::interp::positions_for(names, self.electrodes.as_deref());
        crate::io::bids::car_ref_mask(&meta, bad, &pos)
    }

    /// Per-source-channel mask of channels actually transformed by CSD (`true` iff CSD
    /// is selected, channel is eligible scalp EEG with a 3D position, and ≥ 4 such
    /// channels exist; otherwise all `false`).
    pub(crate) fn csd_active_mask(&self, names: &[String]) -> Vec<bool> {
        if !self.edits.montage.as_ref().is_some_and(|m| m.is_csd()) {
            return vec![false; names.len()];
        }
        let eeg = self.car_ref_mask(names);
        let pos = crate::interp::positions_for(names, self.electrodes.as_deref());
        let mask: Vec<bool> = eeg.into_iter().zip(pos)
            .map(|(ok, p)| ok && p.is_some())
            .collect();
        if mask.iter().filter(|&&b| b).count() >= 4 {
            mask
        } else {
            vec![false; names.len()]
        }
    }

    /// True when Current Source Density (Surface Laplacian) is active AND has ≥ 4
    /// positioned scalp EEG channels so the transform is actually applied (not identity).
    pub(crate) fn is_csd_active(&self) -> bool {
        self.edits.montage.as_ref().is_some_and(|m| m.is_csd())
            && self.csd_positioned_count() >= 4
    }

    /// Per-displayed-channel semantics matching `cache_names` (post-montage).
    /// Handles both channel-replacing Bipolar derivations (inheriting dominant source
    /// term semantics) and multimodal CSD (putting only actually CSD-transformed scalp
    /// EEG channels into a dedicated `"csd"` / `"µV/m²"` display group while leaving
    /// unpositioned EXG, EOG, EMG, ECG, and Resp in their native `µV`/`mV` scales).
    pub(crate) fn display_meta(&self, cache_names: &[String]) -> Vec<crate::signal::ChannelMeta> {
        let src_names: Vec<String> = self.source.as_ref()
            .map(|s| s.channel_names().to_vec())
            .unwrap_or_else(|| cache_names.to_vec());
        let src_meta = self.source_meta(&src_names);
        if self.edits.montage.as_ref().is_some_and(|m| m.replaces_channels()) {
            if let Some(plan) = self.montage.as_deref() {
                if plan.len() == cache_names.len() {
                    return plan.iter().map(|mc| {
                        let mut m = mc.terms.iter()
                            .fold(None::<(usize, f64)>, |best, &(si, w)| match best {
                                Some((_, bw)) if w.abs() <= bw.abs() => best,
                                _ => Some((si, w)),
                            })
                            .and_then(|(si, _)| src_meta.get(si).cloned())
                            .unwrap_or_else(|| crate::signal::ChannelMeta::eeg(&mc.name));
                        m.name = mc.name.clone();
                        m
                    }).collect();
                }
            }
            return cache_names.iter().map(|n| crate::signal::ChannelMeta::eeg(n)).collect();
        }
        let mut meta = if src_meta.len() == cache_names.len() {
            src_meta
        } else {
            cache_names.iter().map(|n| crate::signal::ChannelMeta::eeg(n)).collect()
        };
        if self.is_csd_active() {
            let csd_mask = self.csd_active_mask(&src_names);
            for (i, m) in meta.iter_mut().enumerate() {
                if csd_mask.get(i).copied().unwrap_or(false) {
                    m.unit  = "µV/m²".to_string();
                    m.group = "csd".to_string();
                }
            }
        }
        meta
    }

    /// Number of scalp EEG channels with resolved 3D coordinates (CSD needs ≥ 4).
    pub(crate) fn csd_positioned_count(&self) -> usize {
        let Some(src) = self.source.as_ref() else { return 0 };
        let names = src.channel_names();
        let eeg = self.car_ref_mask(names);
        let pos = crate::interp::positions_for(names, self.electrodes.as_deref());
        eeg.into_iter().zip(pos).filter(|(ok, p)| *ok && p.is_some()).count()
    }

    /// Compile a [`MontageSpec`] with both scalp-EEG eligibility and 3D electrode
    /// positions so CAR and CSD stay modality-scoped and consistent across decode,
    /// ICA base, and export.
    fn compile_montage_spec(
        &self,
        spec:  &crate::montage::MontageSpec,
        names: &[String],
    ) -> Vec<crate::montage::MontageChannel> {
        let car = self.car_ref_mask(names);
        let positions = spec.is_csd()
            .then(|| crate::interp::positions_for(names, self.electrodes.as_deref()));
        spec.compile_full(names, Some(&car), positions.as_deref())
    }

    /// Whether the recording contains a **scalp EEG** channel — the gate for offering
    /// the EEG-specific analyses (topomap / µV PSD / ICA).  These are scalp tools, so an
    /// ECG lead alone (electrophys, but not EEG) must *not* enable them; a pure
    /// ECG + respiration + SpO2 + position PSG file has no EEG and so offers none.  Reads
    /// the original source's typed meta (Phase 2) with manual overrides, so it is correct
    /// even before the plot cache has warmed.
    pub(crate) fn has_eeg(&self) -> bool {
        let Some(src) = self.source.as_ref() else { return false };
        self.source_meta(src.channel_names()).iter()
            .any(|m| m.kind == crate::signal::ChannelKind::Eeg)
    }

    /// Source-channel indices that are scalp EEG.  Scopes ASR (whose burst-covariance
    /// would be corrupted by an ECG's QRS spikes) to brain channels; non-EEG channels
    /// pass through the cleaning untouched.  Empty ⇒ nothing to clean.
    pub(crate) fn eeg_channel_indices(&self, names: &[String]) -> Vec<usize> {
        self.source_meta(names).iter().enumerate()
            .filter(|(_, m)| m.kind == crate::signal::ChannelKind::Eeg)
            .map(|(i, _)| i)
            .collect()
    }

    /// Eligible display channels `(display_idx, name)` for BCI covariance estimation:
    /// honors `doc.ch_meta` / BIDS `_channels.tsv` / user `Channel types` overrides via
    /// [`display_meta`](Self::display_meta), excludes un-interpolated bad channels, and
    /// scopes strictly to scalp `ChannelKind::Eeg` (falling back to all non-bad channels
    /// only if fewer than 2 EEG channels exist).
    pub(crate) fn bci_eligible_channels(
        &self,
        cache_names: &[String],
        proj:        Option<&[(usize, String)]>,
    ) -> Vec<(usize, String)> {
        let meta = self.display_meta(cache_names);
        let mut uninterp_bad: std::collections::HashSet<usize> = std::collections::HashSet::new();
        let replaces = self.edits.montage.as_ref().is_some_and(|m| m.replaces_channels());
        if !replaces {
            if let Some(interp) = &self.edits.interp {
                if !interp.bad.is_empty() {
                    let src_names: Vec<String> = self.source.as_ref()
                        .map(|s| s.channel_names().to_vec())
                        .unwrap_or_else(|| cache_names.to_vec());
                    let positions = crate::interp::positions_for(&src_names, self.electrodes.as_deref());
                    let bad_set: std::collections::HashSet<usize> = interp.bad.iter().copied().collect();
                    let good_pos = (0..src_names.len())
                        .filter(|&i| {
                            !bad_set.contains(&i)
                                && meta.get(i).is_some_and(|m| m.kind == crate::signal::ChannelKind::Eeg)
                                && positions.get(i).is_some_and(Option::is_some)
                        })
                        .count();
                    for &bi in &interp.bad {
                        let can_interp = good_pos >= 3
                            && meta.get(bi).is_some_and(|m| m.kind == crate::signal::ChannelKind::Eeg)
                            && positions.get(bi).is_some_and(Option::is_some);
                        if !can_interp {
                            uninterp_bad.insert(bi);
                        }
                    }
                }
            }
        }

        let display: Vec<(usize, String)> = match proj {
            Some(p) => p.to_vec(),
            None    => cache_names.iter().enumerate().map(|(i, n)| (i, n.clone())).collect(),
        };
        let non_bad: Vec<(usize, String)> = display
            .into_iter()
            .filter(|(idx, _)| !uninterp_bad.contains(idx))
            .collect();
        let eeg: Vec<(usize, String)> = non_bad
            .iter()
            .filter(|(idx, _)| {
                meta.get(*idx)
                    .is_some_and(|m| m.kind == crate::signal::ChannelKind::Eeg)
            })
            .cloned()
            .collect();
        if eeg.len() >= 2 { eeg } else { non_bad }
    }

    /// Build a read-only snapshot of this document as the **target** of a
    /// Cross-Recording Transfer BCI evaluation (`Train on source → Test on target`).
    pub(crate) fn build_transfer_snapshot(
        &self,
        sorted_classes: &[String],
        reject_bad:     bool,
    ) -> Option<super::TransferSnapshot> {
        if self.is_live() { return None; }
        let src = self.decode_source()?;
        let src_names = src.channel_names().to_vec();
        let (montage_c, fast) = self.compile_channel_plan(&src_names);
        let filter_mask = self.filter_mask(&src_names, montage_c.as_deref());
        let super::SpectrumKey { filters, filter_scope, montage, interp, ica, proj, ch_kinds_sig, method: _ } =
            self.spectrum_key(crate::dsp::SpectrumMethod::Welch);
        let events: Vec<(usize, f64)> = self.edits.annotations.iter()
            .filter_map(|a| {
                sorted_classes.binary_search(&a.text).ok().map(|ci| (ci, a.onset_s))
            })
            .collect();
        let bad_spans: Vec<(f64, f64)> = if reject_bad {
            self.edits.annotations.iter()
                .filter(|a| crate::ui::annotations::is_bad_label(&a.text))
                .map(|a| (a.onset_s, a.onset_s + a.duration_s.max(0.0)))
                .collect()
        } else {
            Vec::new()
        };
        let bad_bits: Vec<(u64, u64)> = bad_spans.iter().map(|&(a, b)| (a.to_bits(), b.to_bits())).collect();
        let disp_names: Vec<String> = match montage_c.as_deref() {
            Some(m) => m.iter().map(|c| c.name.clone()).collect(),
            None    => src_names,
        };
        let eligible_channels = self.bci_eligible_channels(&disp_names, proj.as_deref());
        let src_ptr = Arc::as_ptr(&src) as *const () as usize;
        let key = super::TransferKey {
            doc_id: self.id,
            events,
            bad_spans: bad_bits,
            ch_kinds_sig,
            filters: filters.clone(),
            filter_scope,
            montage,
            interp,
            ica,
            proj,
            src_ptr,
        };
        Some(super::TransferSnapshot {
            name: self.file_name.clone().unwrap_or_else(|| format!("Doc {}", self.id)),
            key,
            sfreq: src.sfreq(),
            dur: src.duration_s(),
            src,
            montage_c,
            fast,
            filter_mask,
            filters,
            eligible_channels,
            bad_spans,
        })
    }

    /// Per-display-channel mask of whether each displayed channel is scalp EEG
    /// (by its dominant source term).  Used to scope Spectrum / `1/f Fit` and
    /// Topomap displays on mixed-modality recordings (PSG / BioSemi EXG).
    pub(crate) fn display_eeg_mask(&self) -> Vec<bool> {
        let Some(src) = self.source.as_ref() else { return Vec::new() };
        let names = src.channel_names();
        let meta = self.source_meta(names);
        let base = self.compile_display_base(names);
        base.iter().map(|mc| {
            mc.terms.iter()
                .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap_or(std::cmp::Ordering::Equal))
                .and_then(|&(s, _)| meta.get(s))
                .is_some_and(|m| m.kind == crate::signal::ChannelKind::Eeg)
        }).collect()
    }

    /// Which of the `base` display channels ICA should decompose — strictly scalp
    /// `ChannelKind::Eeg` channels (MNE/EEGLAB canonical scoping), so external EOG,
    /// ECG, EMG, SpO2, and respiration channels are never mixed into scalp components
    /// (EOG/ECG are used as external reference channels for artifact classification
    /// instead).  Falls back to all `is_electrophys()` channels only if the recording
    /// has fewer than 2 scalp EEG channels.
    pub(crate) fn ica_fit_cols(
        &self,
        base:  &[crate::montage::MontageChannel],
        names: &[String],
    ) -> Vec<usize> {
        let meta = self.source_meta(names);
        let dominant_kind = |mc: &crate::montage::MontageChannel| -> Option<crate::signal::ChannelKind> {
            mc.terms.iter()
                .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap_or(std::cmp::Ordering::Equal))
                .and_then(|&(src, _)| meta.get(src).map(|m| m.kind))
        };
        let eeg_cols: Vec<usize> = base.iter().enumerate()
            .filter_map(|(i, mc)| (dominant_kind(mc) == Some(crate::signal::ChannelKind::Eeg)).then_some(i))
            .collect();
        if eeg_cols.len() >= 2 {
            return eeg_cols;
        }
        base.iter().enumerate()
            .filter_map(|(i, mc)| dominant_kind(mc).is_some_and(|k| k.is_electrophys()).then_some(i))
            .collect()
    }

    /// Display-channel indices of external EOG and ECG reference channels (used by
    /// canonical biophysical IC artifact classification without entering the mixing
    /// matrix).
    pub(crate) fn ica_aux_ref_cols(
        &self,
        base:  &[crate::montage::MontageChannel],
        names: &[String],
    ) -> (Vec<usize>, Vec<usize>) {
        let meta = self.source_meta(names);
        let mut eog = Vec::new();
        let mut ecg = Vec::new();
        for (i, mc) in base.iter().enumerate() {
            let kind = mc.terms.iter()
                .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap_or(std::cmp::Ordering::Equal))
                .and_then(|&(src, _)| meta.get(src).map(|m| m.kind));
            match kind {
                Some(crate::signal::ChannelKind::Eog) => eog.push(i),
                Some(crate::signal::ChannelKind::Ecg) => ecg.push(i),
                _ => {}
            }
        }
        (eog, ecg)
    }

    pub(crate) fn compile_channel_plan(
        &self,
        names: &[String],
    ) -> (Option<Vec<crate::montage::MontageChannel>>, Option<crate::montage::CommonRef>) {
        let eeg_mask = self.eeg_mask(names);
        let interp_plan = self.edits.interp.as_ref().filter(|s| !s.is_empty()).map(|spec| {
            let positions = crate::interp::positions_for(names, self.electrodes.as_deref());
            spec.compile_scoped(names, &positions, Some(&eeg_mask))
        });
        let interp_active = interp_plan.is_some();
        let car = self.car_ref_mask(names);
        let montage_plan = self.edits.montage.as_ref().map(|spec| self.compile_montage_spec(spec, names));

        let plan = match (montage_plan, interp_plan.as_ref()) {
            (Some(m), Some(i)) => Some(crate::interp::compose(&m, i)),
            (Some(m), None)    => Some(m),
            (None, Some(i))    => Some(i.clone()),
            (None, None)       => None,
        };

        // ICA rejection is the outermost channel op: it owns the display channel
        // set (like a montage) and back-projects the rejected components out,
        // `ica ∘ (montage ∘ interp)`.  Compose it over the display-channel base so
        // decode/export emit cleaned channels directly.
        if let Some(ica) = self.edits.ica.as_ref().filter(|s| !s.is_empty()) {
            let base = self.compile_display_base(names);
            let disp_names: Vec<String> = base.iter().map(|c| c.name.clone()).collect();
            if ica.is_active_for(&disp_names) {
                let ica_plan = ica.compile(&disp_names);
                return (Some(crate::interp::compose(&ica_plan, &base)), None);
            }
        }

        // The O(N) common-reference fast path is only valid for a bare
        // Average/Reference montage; composing with interp breaks it.
        let fast = (!interp_active)
            .then(|| self.edits.montage.as_ref().and_then(|spec| spec.common_ref_refs(names.len(), Some(&car))))
            .flatten();
        (plan, fast)
    }

    /// The display-channel derivation plan **without** ICA cleaning: `montage ∘
    /// interp` when a montage is active (it owns the channel set), otherwise the
    /// channel projection (hide/reorder/rename) laid over the interpolated source
    /// channels.  This is the exact channel set an ICA fit runs on and that ICA
    /// rejection composes over, so the background fit (`ensure_ica`) and the
    /// compiled cleaning plan derive channels identically.
    pub(crate) fn compile_display_base(&self, names: &[String]) -> Vec<crate::montage::MontageChannel> {
        use crate::montage::MontageChannel;
        let eeg_mask = self.eeg_mask(names);
        let interp_plan = self.edits.interp.as_ref().filter(|s| !s.is_empty()).map(|spec| {
            let positions = crate::interp::positions_for(names, self.electrodes.as_deref());
            spec.compile_scoped(names, &positions, Some(&eeg_mask))
        });
        match &self.edits.montage {
            Some(spec) => {
                let m = self.compile_montage_spec(spec, names);
                let base = match &interp_plan {
                    Some(i) => crate::interp::compose(&m, i),
                    None    => m,
                };
                if !spec.replaces_channels() {
                    if let Some(proj) = self.edits.visible_projection(names.len()) {
                        let proj_plan: Vec<MontageChannel> = proj.into_iter()
                            .map(|(src, name)| MontageChannel { name, terms: vec![(src, 1.0)] })
                            .collect();
                        return crate::interp::compose(&proj_plan, &base);
                    }
                }
                base
            }
            None => {
                // Projection (visible channels in display order), as identity terms
                // over the source channels — the montage/ICA-owns-channels case is
                // handled by the caller, so here we take the base projection directly.
                let proj: Vec<(usize, String)> = self.edits.visible_projection(names.len())
                    .unwrap_or_else(|| names.iter().enumerate().map(|(i, n)| (i, n.clone())).collect());
                let proj_plan: Vec<MontageChannel> = proj.into_iter()
                    .map(|(src, name)| MontageChannel { name, terms: vec![(src, 1.0)] })
                    .collect();
                match &interp_plan {
                    Some(i) => crate::interp::compose(&proj_plan, i),
                    None    => proj_plan,
                }
            }
        }
    }

    /// Cap on retained undo snapshots.
    const HISTORY_MAX: usize = 50;

    /// Push the current edit state onto the undo stack (no mutation).  Use at the
    /// *start* of a continuous gesture (e.g. a marker drag) so the whole gesture
    /// is one undo step.
    pub(crate) fn snapshot(&mut self) {
        self.undo.push(self.edits.clone());
        if self.undo.len() > Self::HISTORY_MAX {
            self.undo.remove(0);
        }
        self.redo.clear();
        self.dirty = true;
    }

    /// Mutate the edits without snapshotting — for the in-progress frames of a
    /// gesture whose start already called `snapshot`.
    pub(crate) fn apply_live(&mut self, f: impl FnOnce(&mut Edits)) {
        f(&mut self.edits);
        self.dirty = true;
    }

    /// One discrete, self-contained undoable edit (snapshot + apply).
    pub(crate) fn commit(&mut self, f: impl FnOnce(&mut Edits)) {
        self.snapshot();
        self.apply_live(f);
    }

    pub(crate) fn can_undo(&self) -> bool { !self.undo.is_empty() }
    pub(crate) fn can_redo(&self) -> bool { !self.redo.is_empty() }

    pub(crate) fn undo(&mut self) {
        if let Some(prev) = self.undo.pop() {
            self.redo.push(std::mem::replace(&mut self.edits, prev));
            self.dirty = true;
            self.prune_selection();
        }
    }

    pub(crate) fn redo(&mut self) {
        if let Some(next) = self.redo.pop() {
            self.undo.push(std::mem::replace(&mut self.edits, next));
            self.dirty = true;
            self.prune_selection();
        }
    }

    /// Drop selections that no longer point at an existing annotation / region
    /// (e.g. after undo/redo).
    fn prune_selection(&mut self) {
        if let Some(id) = self.selected {
            if !self.edits.annotations.iter().any(|a| a.id == id) {
                self.selected = None;
            }
        }
        if let Some(id) = self.crop_selected {
            if !self.edits.crops.iter().any(|c| c.id == id) {
                self.crop_selected = None;
            }
        }
    }
}
