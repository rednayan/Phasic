# Changelog

All notable changes to Phasic will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.0] - 2026-12-06

### Added

- **Recipe v4 MNE-style ordered pipeline workbench & `Bake to tab`:** Replaced the fixed-slot canvas with a two-column ordered workbench supporting 14 step kinds (`Channel setup`, `Detect bad channels`, `Interpolate bad channels`, `Drop bad channels`, `ZapLine-plus`, `ASR`, `Montage`, `Auto-ICA`, `Detrend`, `Filters`, `Resample`, `Bad segments`, `Normalize`, `Trim`), arbitrary ordering & multi-instance steps (e.g. `CAR → Auto-ICA → Interpolate → CSD`), 8 built-in presets, order-aware preflight validation, copyable publication `Methods / JSON` drawer, automatic v1–v3 JSON migration, and background **`Bake to tab`** opening an in-memory `BAKED` tab via the shared sequential `execute_pipeline` engine.
- **BIDS Derivatives 1.8+ batch runner & BrainVision batch support:** Overhauled the `Run recipe on dataset` modal with `AutoFromBids` mains detection, dataset heterogeneity warnings, Task/Session subset filters, `BDF | BrainVision | XDF` outputs, `Skip | Overwrite`, bounded worker concurrency with cooperative cancel/ETA/retry, provenance outputs (`dataset_description.json`, `recipe.json`, `methods.txt`, `batch_qc.tsv`), optional BIDS companion sidecars (`_eeg.json`, `_channels.tsv`, `_events.tsv`), and BrainVision (`.vhdr`) reading across BIDS browsing and batch runs.
- **Real-time BCI Studio deep-dive & Live Replay:** Added causal **Phase Tracker (`ecHT`)** (`safe_hop_for_band` alias-free hop, occipital `Oz/O1/O2` priority, `? Guide` concept card, filter-conflict warning, `±0.45 s` hysteresis scrubbing, `Follow` toggle), **Riemannian Decoder** (`MDM`, `TSM + Shrinkage LDA`, `xDAWN + RG` with smooth `Tps2D` Haufe scalp pattern topomaps & evoked prototypes, `Strat | Block` CV, `BciChannelRoi` scalp-EEG scoping, `Reject BAD_*`, Cohen's `κ`, exact binary `AUC`, Wolpaw `ITR`, fold bars, OOF trial markers, one-time MI/P300 auto-seeding + 1-click presets, and unsupervised **Cross-Recording Transfer** with separate source/target `EA`/`RPA`), **Live Replay** of offline files, and live calibration/decoding (`Exp | EMA`, `Continuous | Event-locked`, `verdict_log`, pipeline staleness guard, and `Follow` toggle in mode bar + chart overlay).
- **Extended Infomax ICA & biophysical IC artifact classifier:** Added canonical **Extended Infomax** alongside **FastICA** (`Method` toggle), PCA subspace capping (`15 / 20 / 30 / 40 / All`), automatic internal `1 Hz` zero-phase HP fit copy, biophysical artifact classification (`Eye`, `Heart`, `Muscle`, `Line`, `Noise`, `Brain`) with one-click **`Auto-flag (N)`**, 3-part detail strip (64×64 smooth `Tps2D` map, centered activation, Welch PSD `0–60 Hz | Full`), and `←/→/R` review shortcuts.
- **Smooth `Tps2D` & 3D Perrin topomaps, Inferno spectrograms, and ERP `A − B` + latency topomap:** Upgraded 2D topomaps to smooth concentric polar **Thin-Plate Spline (`Tps2D`)** with sub-equatorial skirt geometry & contours and 3D heads to 50-term **Perrin spherical splines** with right-edge colorbar; added `µV RMS | dB µV² | Rel %`, `Instant` `Detrend` + high-DC warning, and `Labels` toggle; upgraded spectrograms to **Inferno** colormap with 2nd–98th percentile scaling, `Win` (`1 / 2 / 4 s`), and live power hover; added `Freq: Lin | Log` & `EEG only` to Spectrum; upgraded **ERP** with `vs` (`Overlay | A − B`), live **Latency Scalp Topomap** (`Shift+click` pin), `−Up` polarity, `±SEM` bands, and baseline-before-Autoreject.
- **Expert Annotations drawer, direct on-plot editing & unified Keyboard shortcuts:** Overhauled the Annotations panel (`+ Add`, `◀`/`▶` filtered jump, `⋯` TSV/CSV import, BIDS `_events.tsv` export, bulk class rename/delete, `EEG QC` / `Clinical` / `Sleep AASM` quick-label presets with `1–9` chips & `Auto` page advance, search, class filters, virtualized table); added direct on-plot move/resize handles, middle-drag / `Shift`+drag panning in edit modes, `Normal`-mode top-ribbon selection & hover tooltips, semantic red `BAD` / `BAD_*` shading, and a two-column **Keyboard shortcuts** modal (`?` / `F1`).
- **Configurable plot channel density (up to 64 ch) & UI layout system:** Opened all plots showing up to 64 channels with `8 / 16 / 32 / All` density presets, adaptive dense-row typography/strokes, `Alt+scroll` & `PageUp`/`PageDown` paging, and standardized `docs/design/ui-layout-rules.md` + `src/ui/theme.rs` primitives.
- **Export prep Detrend, modality scoping, & 30-check conformance suite:** Added export-time **Detrend** (`Off | Mean | Median | Linear`), modality `Scope` switches across Filters (`EEG | ExG | All`), Detrend, and Normalization (plus optional `Clamp`), live Bode magnitude plot + `+ Harmonics` in Filters, `10-20 Transverse` bipolar & 50-term `CSD`, PREP `HF noise` bad-channel QC, and a 30-check real-human EEG conformance suite against MNE/SciPy/pyRiemann/specparam.

### Changed

- **DSP accuracy & scoping:** Upgraded Band-Pass to exact bilinear Butterworth SOS and Notch to exact Orfanidis formula; upgraded **ZapLine-plus** with rank-truncating PCA-whitened DSS, pre-clean log-PSD gate, spectral verification, and before/after dB diagnostics (running before ASR); upgraded **ASR / rASR** to `20.0 σ` default with Kothe perceptual spectral shaping, 13-beta `fit_eeg_distribution`, EEGLAB `clean_windows` auto-calibration, and rank-safe `pinv`; scoped ICA strictly to scalp EEG (with external EOG/ECG as classification references); scoped bad-channel spline interpolation (`compile_scoped`, 50 Legendre terms), passive live electrode QC (Hann-windowed Goertzel), CAR, and Autoreject to scalp EEG; switched XDF clock-offset fitting to **Huber IRLS**.
- **Inspector, Tools panel & LSL UX:** Reordered Processing into true DSP execution order with MRU tools-panel sections, natural numeric BIDS subject sorting & search, grouped LSL Signal/Marker browser with `Escape` dismissal and collapsible `Security (enc/1)`, `REPLAY` transport bar with `H:MM:SS` formatting, and late-declared `PhasicMarkers` stream for live manual annotations on XDF stop.
- **Interactive Export & Pre-export modal:** Added centered **Export recording** confirmation dialog (`BDF | XDF | BrainVision`, `Concatenate | 1 file each`, `Escape` dismissal, XDF duration warning, in-flight ASR/ZapLine guard), `f64` demeaned polyphase resampling, full 24-bit BDF scaling with exact ~1 s record geometry & unlimited-width TAL timestamps, BrainVision non-EEG & `uV/m2` preservation, and publication SVG export with `H:MM:SS` ticks and per-modality scale bars.

### Fixed

- **Analysis raw decoding & cache isolation:** Eliminated silent min/max `(envelope)` decimation across Spectrum, Spectrogram, ERP, ICA, Bad-channel QC, and BCI decoders; decoupled `doc.topo_psd` from `doc.spectrum`; fixed `rms()` DC mean subtraction; wired cooperative cancellation tokens across heavy background workers.
- **Live gap ringing, trailing-dot 10–20 labels & ONNX bake parity:** Held `last_valid` across dropped-packet gaps in causal live sweeps (eliminating DC-step ringing); normalized trailing-dot BCI2000 10–20 labels (`Oz..`, `Cz..`, `Fc5.`); fixed `infer_view` (`--features onnx`) to use `bake_with_options` with full `ExportPlan` fields; included Detrend in the right-panel `Export prep` status LED.

## [0.1.4] - 2026-12-02

### Added

- Exported `LiveProcessor` in `phasic-core-wasm` for streaming IIR filtering and auto-scaling in the web viewer.

### Changed

- Linked `phasicapp.com` and prebuilt releases in `README.md`.

### Fixed

- Built Linux release artifacts on `ubuntu-22.04` with `xz` `.deb` compression for broader distro compatibility.

## [0.1.3] - 2026-11-30

### Added

- **Linux `.deb` & `.AppImage` packages:** Debian/Ubuntu `.deb` package (`phasic-linux-x86_64.deb`) and portable universal AppImage (`phasic-linux-x86_64.AppImage`) with XDG `.desktop` launcher entry, scalable SVG + 256px PNG app icons, and `.bdf`/`.edf`/`.xdf`/`.vhdr` MIME associations.

## [0.1.2] - 2026-11-30

### Added

- **Windows `.msi` & macOS `.app`/`.dmg` installers:** Native WiX v5 `.msi` installer (Start Menu shortcut, `.bdf`/`.edf`/`.xdf`/`.vhdr` file associations, clean major upgrades) and macOS `Phasic.app` + compressed `.dmg` bundle built automatically in GitHub Releases alongside portable archives.
- **BrainVision writer (`.vhdr`/`.eeg`/`.vmrk`):** Lossless `IEEE_FLOAT_32` multiplexed binary export with UTF-8 header, `.vmrk` marker & start-time preservation, and Save As dialog integration.
- **Vector SVG plot export:** Publication-grade light-background `<svg>` export of the visible waveform window (channel labels, processed traces, dropout gaps, time axis, scale bar, annotations, and Phasic branding) right beside Export PNG.
- **Welcome screen & branding:** Clickable `Open a .bdf, .edf, .xdf, or .vhdr file | LSL visualizer` empty screen, Phasic logo/wordmark branding on exported PNG & SVG figures, and branded workspace screenshots in the README and manual.

### Fixed

- **Maximized startup on Windows:** Disabled `eframe` `persist_window` override and explicitly sent `ViewportCommand::Maximized(true)` at startup so the app reliably opens maximized like a normal desktop app.

## [0.1.1] - 2026-11-30

### Added

- **BrainVision reader (`.vhdr`/`.eeg`/`.vmrk`):** Memory-mapped `BINARY` reader supporting `MULTIPLEXED` and `VECTORIZED` orientations, `INT_16` / `UINT_16` / `IEEE_FLOAT_32`, `.vmrk` markers & recording start time, and full BIDS dataset support.
- **PNG plot image export:** Clean export button on the plot overlay that hides floating chrome, captures the GPU-rendered plot (traces, axis, labels, annotations, and scale bar), and saves a compressed PNG off-thread.
- **Opt-in LSL transport encryption (`enc/1`):** Off / Prefer / Require selector + optional pre-shared key (X25519 + ChaCha20-Poly1305) in the LSL Connect browser.
- **Windows & desktop polish:** Release builds hide the Windows console window (`windows_subsystem = "windows"`), embed a multi-size Explorer `.ico` + Win32 file metadata (`build.rs`), and open maximized by default.

### Fixed

- **XDF clock sync:** Switched XDF clock-offset fitting to Huber IRLS robust regression so isolated bad clock probes cannot tilt a stream's clock fit.
- **Export & ASR safety:** Refuses ragged-length channel exports instead of silently truncating, and returns an error on ASR channel/length mismatches instead of silently leaving raw samples uncleaned.

## [0.1.0] - 2026-11-30

Initial public release of Phasic.

### Added

- **Multimodal file workspace:** Native BDF/BDF+, EDF/EDF+, and XDF 1.0 readers & writers, BIDS dataset browser, multi-pane tiled layout with time-linked sessions, annotations, crop/export, and reusable batch recipes.
- **GPU waveform renderer:** `wgpu` trace pipeline with min/max envelope decimation, phosphor trail mode, per-modality channel semantics, and log-space spike-resistant auto-scaling with one-click **Fit**.
- **Analysis & cleaning:** Montages (CAR, bipolar, reference, 10–20), IIR filters & mains notch, Welch PSD spectrum, spectrogram, 2D & 3D scalp topomaps, ERP averaging, FastICA, bad-channel interpolation, and offline/live ASR.
- **Live LSL ingest (enabled by default):** Pure-Rust `labstream 0.2.0` stack (`SHM` / `UDP` / `TCP`, `resume/1` dropout recovery, `comp/1` compression, `select/1` channel & rate selection, `meta/1` live metadata & hardware impedance, and `doctor` network diagnostics), optional live audio monitoring (`--features audio`), modality-gated passive signal quality, and explicit **Record / Stop** XDF recording with off-thread Save As and auto-open.
- **Optional ONNX model inference (`--features onnx`):** Prediction lanes, SleepFM & CHB-MIT support, and a licence-clean on-device "Get models" installer with release-bundle verification (`scripts/check_release.sh`).
- **Shared core & WebAssembly (`phasic-core`, `phasic-core-wasm`):** Extracted pure signal/format core compiling to `wasm32-unknown-unknown`.
- **Licensing & release automation:** Apache-2.0 `LICENSE`, `NOTICE`, and GitHub Actions CI + cross-platform release workflows.

[Unreleased]: https://github.com/rednayan/Phasic/compare/v0.1.3...HEAD
[0.1.3]: https://github.com/rednayan/Phasic/compare/v0.1.2...v0.1.3
[0.1.2]: https://github.com/rednayan/Phasic/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/rednayan/Phasic/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/rednayan/Phasic/releases/tag/v0.1.0
