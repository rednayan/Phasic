# Phasic — verified capability baseline

Snapshot: 2026-11-11, `main` @ `a603cc7`. Local code + docs only. Each row's evidence is tagged
**[code]** (confirmed by grep/read in `src/` or `crates/`); individual details that come only
from the manual/roadmap are marked **[doc-only]** inline. Roadmap plans have drifted from the
code; code wins.

Feature gating matters for any comparison: a **default build** (`default = []`, `Cargo.toml`)
has **no LSL, no audio, no ONNX inference**. Those need `--features lsl`, `audio`, `onnx`.

---

## Dimension table

| # | Dimension | Rating | Evidence | Detail |
|---|---|---|---|---|
| D1 | Formats in | partial | [code] `src/app/loader.rs:67,105,138` | Reads **BDF, EDF (EDF+C; EDF+D/BDF+D refused with an error, `crates/phasic-core/src/io/bdf.rs:217`), XDF**. No BrainVision `.vhdr`, EEGLAB `.set`, FIF, CSV reader (CSV reader removed; `io/csv.rs` gone — finding #26). BIDS enumerates `.vhdr`/`.set` but marks them unsupported (`src/io/bids/mod.rs:16,20`) |
| D1 | Formats out | partial | [code] `src/io/writer.rs:12-16` | Writes **BDF and XDF only** ("use .bdf or .xdf"). **EDF write: no** (opening .edf and saving yields BDF). Multi-stream session XDF (`writer.rs:114`). Only CSV written is model-prediction epochs (`src/app/infer_view.rs:1277`). Recipe JSON save/load (`src/app/batch_ui.rs:48,68`) |
| D2 | Navigation & large-file perf | supported | [code] mmap `crates/phasic-core/src/io/bdf.rs:9`, XDF mmap `crates/phasic-core/src/io/xdf/mod.rs:101,177`; async decode `src/app/view.rs:356,448`; wgpu traces `src/ui/plot_wgpu.rs:407-515` (egui_wgpu `CallbackTrait`) | Min/max overview cache + off-thread decode of large windows; GPU trace rendering (wgpu only, glow removed); `egui_tiles` multi-pane, several plot panes per document each with own viewport (`docs/manual/panes/plot.md`). Criterion benches `benches/kernels.rs`; dev-profiler HUD (F12) |
| D3 | Annotation/event editing | supported | [code] `src/app/edits.rs:184-208`, `src/ui/annotations.rs:1-4` | Add/select/delete, set onset/label/duration, span annotations by drag in Annotate mode, list window with jump-to-onset; all undoable. Reads EDF+ TAL (all annotation channels merged), XDF markers, BIDS `events.tsv`. Written only into exported BDF/XDF; no standalone events.tsv/CSV export |
| D4 | Preprocessing | supported | [code] `crates/phasic-core/src/dsp/filter.rs:19-28,134`; `crates/phasic-core/src/montage/mod.rs:17-25`; `src/ui/montage.rs:161-167`; `dsp/resample.rs:1-15`; `dsp/normalize.rs:24-30` | Filters: Butterworth HP/LP/BP (SOS cascade, even order) + biquad notch, zero-phase filtfilt offline (`filter.rs:134`), causal forward-only on live (`src/app/view.rs:366-372`). Montages: CAR, re-reference to chosen channels, bipolar pairs + 10-20 double-banana preset. Resample: polyphase Kaiser FIR mirroring `scipy.resample_poly`. Normalize: Off / z-score / robust = (x−median)/IQR, clamped, sklearn RobustScaler / DANCE (`normalize.rs:27,54-56`). Resample + normalize apply **at export** (`docs/manual/editing/index.md`). No Laplacian/CSD, no detrend op |
| D5 | Artifact handling | partial | [code] `src/interp/detect.rs:1-20`, `src/interp/spline.rs`; `src/ica/fastica.rs:6-8,118`; `src/asr/mod.rs:1-25`; manual `processing/ica.md:62` | Bad-chan detect: 4 criteria (flat, noisy via MAD, line-noise ratio, neighbour-uncorrelated) → user override → spherical-spline interp. **ICA: symmetric FastICA (tanh), PCA whitening; NO automatic IC classification** (no ICLabel; manual reject; recipe excludes ICA "until an auto-classifier exists", `src/recipe/mod.rs:9-11`). **ASR: yes** (Mullen 2015 / clean_rawdata style, DC-preserving; scoped to **scalp EEG only** in code, `src/app/document.rs:758-763` — roadmap README's "electrophys" is stale; live ASR via `doc.asr_live`, `src/app/live.rs:481-485`) |
| D6 | Spectral / TF | partial | [code] `crates/phasic-core/src/dsp/spectrum.rs:16-95` (Welch Hann + raw FFT, `band_power` :54); `src/app/spectrogram_view.rs:1-9` (STFT); `src/app/topo_view.rs:15-26` (band-power topomap) | Welch PSD, single-FFT spectrum, band power, STFT spectrogram (one channel), band-power/RMS/instant scalp maps; live spectrum and live band-power topomap (`src/app/panes.rs:434,572`). **No wavelets / Morlet / multitaper** (grep empty) |
| D7 | ERP / epoching | partial | [code] `src/dsp/epoch.rs:1-11`; `src/app/erp_view.rs:84-86` | Event-locked averaging, baseline correction, SEM, GFP toggle, ICA-aware rebuild. **Epoch window (−0.2…+0.8 s) and baseline (−0.2…0) are hard-coded — nothing writes them** (finding #34, grep for writers empty). No epoch rejection, no condition contrasts/difference waves |
| D8 | Source loc / connectivity / stats | no | [code] grep for coherence/PLV/granger/beamform/dipole/LORETA/t-test/permutation → no hits | None of the three |
| D9 | Sleep / PSG scoring | partial (model-only, feature-gated) | [code] `src/infer/sleep.rs:1-25`; `src/ui/plot.rs:20` (hypnogram bars); `models/sleepfm/manifest.json` | SleepFM ONNX staging (Wake/N1/N2/N3/REM, 5 s preds majority-voted to 30 s epochs), hypnogram lane, sleep-architecture summary (TST, efficiency, onset & REM latency, WASO). Deliberately no cycle detection / arousal indices / norms. **No manual epoch scoring UI** (grep empty). PSG channel kinds (SpO2, Resp, Position, Snore, Temp) first-class. Requires `onnx` + separately obtained model |
| D10 | Live / LSL | supported (feature-gated `lsl`) | [code] `src/io/lsl.rs:1-12`; `Cargo.toml` `lsl = ["dep:labstream"]`; `src/app/live.rs`, `src/data/live.rs` | Pure-Rust LSL inlet (`labstream`, no liblsl), multi-stream sessions on one clock, additive join, per-stream native rate, record to XDF (`XdfSpooler`), live causal filters (`view.rs:366-372`), montage, ASR, spectrum, band topomap (`panes.rs:434,572`), signal-quality dots, follow/sweep/phosphor, Link pan/zoom across session panes, audio monitoring (`audio` feature, cpal). **Ingest only — no outlet** (grep `outlet` empty) |
| D11 | ML inference | supported (feature-gated `onnx`) | [code] `src/infer/{manifest,tensorize,runner,onnx,predict,graphs,sleep}.rs`; `src/app/infer_view.rs:2343,2386`; `models/*/manifest.json` | ONNX Runtime via `ort` 2.0-rc12 (Linux `load-dynamic`), JSON manifest contract (input rate/window, channel groups dynamic or fixed, multi-stage graphs, output classes, licence). Model zoo: **SleepFM** (CC BY-NC 4.0) and **BIOT CHB-MIT seizure** (MIT + ODC-By). Prediction lanes + probability lane on plot, CSV export. Licence flagged in UI (`infer_view.rs:1972` `licence_is_restrictive`). Models gitignored (`.gitignore:11`) → not shipped. Offline only (live inference dropped) |
| D12 | Batch / recipes / repro / scripting / undo | partial | [code] `src/recipe/mod.rs:1-15`; `src/app/batch.rs:25-29,76,355`; `src/app/document.rs:865`; `src/ui/shortcuts.rs:19-21` | Recipes = portable intents (filters, montage, ASR, preprocess, "auto-detect bad chans"; ICA excluded) saved as JSON; batch over a BIDS dataset in parallel → BIDS derivatives tree or flat folder, `recipe.json` + `dataset_description.json` provenance. Batch input: BDF/EDF only (`batch.rs:128-130`, XDF not). Undo/redo 50 steps, whole-edit-layer snapshots, **Ctrl+Z/Ctrl+Y/Ctrl+Shift+Z shipped** (commit a603cc7). **No scripting API, no plugins** (explicit non-goal). **Edits are not persisted per document** — no project/session file; only export bakes them (serde writes only recipe/manifest; eframe storage holds only recent files, sidebar state, theme, recent models — `src/app.rs:423-430`) |
| D13 | BIDS | partial | [code] `src/io/bids/mod.rs`, `sidecar.rs`; `docs/roadmap/bids-plan.md` | Folder/`dataset_description.json` drop, off-thread scan, subject/session tree browser, inheritance-principle sidecar resolution, channels/events/electrodes/coordsystem/_eeg.json enrichment (non-undoable baseline), BIDS-derivatives output from batch. EDF/BDF recordings only; `.tsv.gz` not read; channels.tsv matched by row order; depth ≤ 6 |
| D14 | Export & figures | partial | [code] `src/io/writer.rs`; `src/ui/plot.rs:992` (comment "future PNG export") | Signal export BDF/XDF with full edit chain baked, crop-concatenated; session XDF; prediction CSV. **Desktop PNG/SVG figure export: no** (planned only, `docs/roadmap/plot-image-export.md`). **No reports.** (The separate `phasic-web` viewer does have PNG export via `canvas.toBlob`, web-plan Phase 3) |
| D15 | Platform / licence / web | partial | [code] `Cargo.toml` (no `license` field); no `LICENSE`/`README` at repo root; no `.github/`; `crates/phasic-core-wasm/src/lib.rs` | Linux only verified (X11/Wayland, Vulkan GPU); Windows/macOS unbuilt (finding #20). **No licence file** (finding #21). No CI (#19). Web: `phasic-core` compiles to wasm32 (BDF/EDF/XDF read, decode, PSD, trace geometry exposed via bindgen: `Recording`, `XdfSession`, `TraceView`, `Spectrum`); sibling repo `../phasic-web` (Astro + Svelte 5, WebGPU + WebGL2) ships 6 verbs: open, traces, scroll/zoom, filter preset, montage, PSD (+PNG). Web Phase 4 (XDF in core/wasm) gate passed 2026-08-07 per `web-plan.md:680` (README row still says "Next: Phase 4" — stale) |
| D16 | UX | partial | [code] `src/ui/shortcuts.rs`, `src/app.rs:1648-1668`; `src/ui/theme.rs:3-4,218,288`; `src/ui/plot.rs:641`; `crates/phasic-core/src/signal.rs:29-65`; `src/app/view.rs:66-72` | 7 key bindings only (undo/redo, ±amplitude, Delete annotation, Ctrl+S export, F12). Theming: Bench (light) / Console (dark) / Auto-follow-OS, persisted. Scale bar in group unit; per-group scales for mixed modalities. **Measurement cursors: no** — hover time readout only. **Video sync: no** (grep empty). Multi-file: many documents tiled side by side; **no overlay/diff compare**; Link sync only for live-session panes. Channel kinds: EEG, EOG, ECG, EMG, Accel, Gyro, Mag, Quat, Euler, Audio, PPG, EDA, Resp, SpO2, Position, Snore, Temp, Misc — inferred + manual override UI. Channel rename (double-click), reorder (drag), show/hide. 2D + 3D (wgpu head mesh) topomaps. No right-click menus in plot |

---

## Distinctive strengths (unusual for the category) — with evidence

1. **[code]** **Native Rust + raw wgpu trace renderer inside egui's pass**, per-pane GPU resources keyed by
   `egui::Id` — `src/ui/plot_wgpu.rs:407-515`, `src/ui/gpu.rs`; same WGSL compiled verbatim for
   the browser (web-plan Phase 0). 3D scalp head also wgpu (`src/ui/topo3d_wgpu.rs`).
2. **[code]** **mmap + async off-thread decode + min/max overview** for multi-hour HD files without loading
   into RAM — `io/bdf.rs:9`, `io/xdf/mod.rs:177`, `app/view.rs:448`, `data/cache.rs`.
3. **[code]** **Non-destructive, serializable `*Spec` edit model** — every edit (annotations, channel map,
   crop, filter, montage, interp, ICA reject, ASR, preprocess) is an undoable spec over a
   read-only source; fixed application order raw→ASR→interp→montage→filters→ICA→resample→
   normalize→selection, identical for display and export — `src/app/edits.rs`,
   `docs/manual/editing/index.md`. ICA/interp/montage all compile to one linear channel-remap path
   (`src/ica/mod.rs:13-20`).
4. **[code]** **Modality-agnostic channel kinds** (18 kinds incl. IMU quaternions/Euler, SpO2, snore,
   audio) with per-kind units/scales and **spatial ops self-scoping** to electrophys/scalp EEG —
   `crates/phasic-core/src/signal.rs:29-75`; heterogeneous per-channel sample rates.
5. **[code]** **Pure-Rust LSL** (no liblsl/C++), multi-stream session clock, XDF recording, with XDF reader
   + dejitter in-core — `src/io/lsl.rs`, `crates/phasic-core/src/dsp/dejitter.rs`.
6. **External-oracle conformance + parity tests**: [code] 16 XDF conformance tests against the
   xdf-modules example files pyxdf uses (`tests/xdf_conformance.rs`, `tests/data/xdf/`).
   [code, comment only — not a parity test] resampler designed to mirror `scipy.resample_poly`
   constants (`dsp/resample.rs:6-15`). [doc-only] model parity vs upstream
   (`docs/manual/correctness/index.md`); artifacts `models/*/_validate/{reference.npz,
   recording.hdf5, rust.csv}` exist locally but `models/` is gitignored, so they are **not in
   the repo**. [doc-only] native-vs-wasm bit-identical decode (web-plan Phases 2/4).
7. **Shared wasm core** — [code] `phasic-core` (10.1k lines) with a wasm-bindgen crate; [doc-only]
   ~200 KB brotli incl. XDF, bit-identical to native — `crates/phasic-core-wasm/src/lib.rs`.
8. **[code]** **Manifest-driven ONNX model contract** with licence surfaced in UI, multimodal grouped
   inputs, refusal rather than padding when a contract can't be met — `src/infer/manifest.rs`,
   `docs/manual/panes/inference.md:35-46`.
9. **[code]** **Recipes store intent not fitted artifacts**, BIDS-derivatives batch output with provenance
   — `src/recipe/mod.rs:5-11`, `src/app/batch.rs:351-355`.
10. **[code]** **ASR in a viewer** (rare outside EEGLAB), including online/live ASR.

---

## Open gaps — `docs/roadmap/manual-findings.md` (re-checked against code)

Correctness:
- **#6 S2** BDF/EDF export loses native per-channel rates (written at master rate, slow channels interpolated).
- **#7 S2** Ragged channels silently truncated on export — still present `src/io/writer.rs:67,152`.
- **#8 S2** ASR length mismatch silently passes raw channel — still present `src/io/bake.rs:20,44`.
- **#9 S3** XDF clock fit uses plain least squares (pyxdf uses robust regression).
- **#10 S3** XDF version header never checked.

Capability gaps:
- **#11 S2** BIDS lists `.vhdr`/`.set` but cannot open them.
- **#12 S2** EDF is read-only.
- **#13 S3** BDF write drops subject metadata (`"X"`, confirmed `writer.rs:282-283`).
- **#14 S3** Header numbers truncated to 8 chars.
- **#15 S3** Writer fallback range would clip µV data.
- **#16 S3** BIDS sidecar limits (no `.tsv.gz`, channels.tsv by row order, depth ≤ 6).
- **#17 S3** XDF writer validates less than reader.

Project / release:
- **#19 S2** No CI (confirmed: no `.github/`).
- **#20 S2** Windows/macOS never built.
- **#21 S2** No LICENSE, README or third-party notices (~570 deps incl. MPL-2.0 resvg/usvg) — confirmed.
- **#22 S2** SleepFM CC BY-NC 4.0 — **partly stale**: finding says `non_commercial()` unused; code now has `licence_is_restrictive()` used at `src/app/infer_view.rs:1972`, and `models/` is gitignored. Distribution/fetch-on-demand question remains.
- **#23 S3** Home-dir paths in release binary. **#24 S3** stale branches. **#25 S3** `target/` disk usage.

Interface:
- **#29 S2** No undo shortcut — **STALE: fixed in code** (`src/ui/shortcuts.rs:19-21`, commit `a603cc7`; manual `interface/shortcuts.md` already lists it).
- **#30 S2** Topomap/Spectrum "No decoded data yet — open this file in a plot pane" with no button — still present `src/app/panes.rs:481,631`.
- **#31 S3** Pane focus semantics inconsistent.
- **#32 S3** ICA (and 2D topomap) lack nav overlay — `analysis_nav_overlay` called only 3× (`panes.rs:701,775,887`).
- **#33 S2** EEG gating incoherent: Spectrum/Topomap/ICA gated on `eeg_present`, Spectrogram not (`src/ui/toolbar.rs:195-230`); topomap/ICA really need positions; ICA fits all electrophys.
- **#34 S3** ERP epoch/baseline windows have no UI (confirmed).
- **#35 S3** Drifted copy (`.edf` missing in one empty state; 3D topo colour-bar comment; scroll-to-resize comment; "Processing ▾" comment).
- **#36 S3** Dead `AppCmd::toggle_*` paths; `StageStatus::Error` never produced.
- **#37 S3** Same frequency-range label, different semantics (Spectrum seeds fit vs Spectrogram clips).
- **#38 S3** Asymmetric tools-panel reopen.
- **#39 S3** Export-session needs a focused plot pane.
- Unverified: spectrogram/ICA/whole-spectrum may spin forever when `decode_source()` is `None`; spectrogram on live doc may not track growth; Recipe Nyquist fallback 256 Hz.
- Hardening Phase 3 item 4: Recipe in-pane node edits not undoable (only Apply is).

Stale docs:
- **#26** Roadmap plans reference code that no longer exists (e.g. `io/csv.rs`); a sweep of all plans vs code is recommended and not done. Also roadmap README row for web-plan says "Next: Phase 4" though `web-plan.md:680` records it passed.

Fixed (excluded): #1, #2, #3, #4, #5, #28, #40, #41.

### Unshipped — `docs/roadmap/plot-image-export.md`
- **Desktop PNG/image export of a plot pane: planned, not built** (only the scale-bar glyph and the painter-vs-overlay layout rule are done). Suggested follow-up: title/metadata strip (filename, montage, filters) baked into image. No SVG/vector export planned.

### Unshipped — `docs/roadmap/bids-plan.md`
- Phase 6 **BrainVision/EEGLAB readers — dropped by user decision** (2026-07-05); recordings enumerate greyed.
- Notch from `PowerLineFrequency` shown, not auto-applied.
- Electrodes assume RAS axes, centroid-centred — may mis-orient other coord systems (coordsystem parsed but not used to transform).
- (EDF+D and multi-annotation-channel gaps listed there are now fixed/refused per findings #2/#5.)

Other noted roadmap deferrals: absolute-baseline SpO2 display (deferred-cleanup #2); per-modality normalization (deferred-cleanup #3, unscheduled).

---

## Deliberate non-goals (stated)

From `docs/manual/about.md` and `docs/roadmap/README.md`:
- **Not a clinical device** — not certified/cleared for diagnosis or treatment.
- **Not a scripting library** — no programmatic API; defer to MNE-Python, interoperate via formats.
- **Not closed-loop BCI** — LSL outlet and closed-loop control (bci-realtime Phases 3–5) dropped 2026-07-27; live *ingest* stays.
- **No live inference** — model-inference Slice E dropped 2026-07-27.
- **Not a model training environment** — models are data loaded via manifest; training lives in other repos.
- Sleep layer intentionally omits cycle detection, arousal indices, population norms (`src/infer/sleep.rs:15-19`).
- Web viewer scope cut to six verbs: no topomap, ICA, ASR, inference, recipes, BIDS, LSL, XDF writing, annotation editing, crop, interp (`web-plan.md:117-130`).
- BrainVision/EEGLAB readers dropped (bids-plan).

---

## Size

- Rust: **~36.3k lines in `src/`** + **~10.1k in `crates/`** (phasic-core + wasm) + ~1.5k in `tests/`,
  `benches/`, `examples/` ≈ **48k total** (`wc -l`, incl. comments).
- Tests: **604 `#[test]` attributes** (grep count, not run). By area: phasic-core 266, infer 100
  (compile only with `--features onnx`), ui 59, io 37, app 22, topo 18, data 17, dsp 17,
  tests/xdf_conformance 16, interp 15, asr 13, ica 10, paths 7, recipe 6, lsl_smoke 1.
  Manual-findings #28 log reported "584 tests green" (2026-09-21).
- 60 commits on `main`; pre-1.0 (`version = "0.1.0"`), MSRV 1.88 (core 1.82).
