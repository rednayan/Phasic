# Changelog

All notable changes to Phasic will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **Configurable plot channel density (all channels by default):** Every plot view (offline files, live LSL streams, Live Replay, and XDF sessions) now opens showing all available channels up to `64`, with an `8 / 16 / 32 / All` (`64 ch` max) density picker in both the floating plot overlay and the live control bar, adaptive compact row typography/separators/GPU trace stroke width, click-to-jump vertical scrollbar, `Alt+scroll` / gutter wheel scrolling, `PageUp`/`PageDown` paging, and `Shift+click` full-page stepping.
- **Pre-export confirmation modal & batch polish:** Clicking **Export** now opens a centered **Export recording** dialog with a `BDF (24-bit) | XDF (f32) | BrainVision` selector, framed pipeline summary card, inline `Concatenate | 1 file each` crop switch, and completion toast; **Export prep** and **Crop regions** include direct **Export…** actions and upsampling warnings.
- **Recipe presets & clean routing:** Added four 1-click recipe templates (**Standard EEG**, **Motor Imagery**, **P300 ERP**, **Clean & Export**), **Clear all stages**, an `Active N/6` pill, numbered stage headers, per-row card heights, and gutter-routed wrap wires.
- **ICA PCA subspace & component selector:** Added PCA subspace capping (`15 / 20 / 30 / 40 / All`, defaulting to `20 (PCA)` on `> 15` ch recordings), variance-sorted component cards with `IC0` auto-selected, and a `0–60 Hz | Full` PSD toggle.
- **Multi-channel ERP & `±SEM` bands:** Upgraded the ERP pane with a multi-channel selector, clickable scrollable right-hand legend, shaded `±SEM` confidence bands, `Epochs` summary pill, and parallel single-span raw epoch slicing.
- **Real-time BCI Studio & Live Replay:** Added causal **Phase Tracker (ecHT)** with polar phase dial + trigger gating, **Riemannian Decoder** (`MDM`, `TSM + Shrinkage LDA`, `xDAWN + RG`, `EA` / `RPA`), **Live Replay** of offline files with a high-contrast seek bar, 1-click MI/P300 filter preset tips, and a 30-check real-human EEG conformance suite against MNE/SciPy/pyRiemann/specparam.
- **Permanent UI layout & spacing system:** Standardized `docs/design/ui-layout-rules.md` and `src/ui/theme.rs` primitives (`pane_bar`, `bar_divider`, `segmented`, `pane_card`, `card`, `chip_toggle`, `chip_kv`, `chip_badge`, `drawer_body`) and bumped global typography across panes and drawers.

### Changed

- **LSL Connect Browser & Live Bar:** Grouped streams deterministically into **Signal streams** (auto-selecting a sole signal stream) and **Marker streams**, added **Connected** badges to active streams, tucked `enc/1` behind a collapsible **Security (enc/1)** disclosure, added a **Replay** shortcut in the empty state, labeled the toolbar **Replay** button, replaced hollow `○` live/record icons with filled red status dots, hid `Link` on single-stream sessions, and showed **Reset view** only when drifted.
- **Inspector & Processing order:** Reordered Processing stages into true DSP execution order (**ASR clean → Bad channels → Montage → Filters → Export prep → Crop regions**), added channel & event search filters, and kept the **Channels** list visible when analysis panes are focused.

### Fixed

- **Analysis raw decoding:** Fixed hidden min/max `(envelope)` decimation in ERP, ICA, and BCI analysis decoders by sizing raw decode budgets properly; accelerated Riemannian `karcher_mean` and `cross_validate` with single-eigensolve + `rayon` parallelism.
- **First-sweep X-axis ticks & toast placement:** Suppressed negative (`-3`, `-2`, `-1`) tick labels ahead of the write head on the initial oscilloscope sweep, and anchored transient notices near top-center below the toolbar so they never overlap the floating `PNG SVG` bar.
- **Trailing-dot 10–20 labels & tofu glyphs:** Normalized BCI2000/PhysioNet trailing-dot labels (`Fc5.`/`Cz..`/`Oz..`) for CSD/interpolation/topomap/BCI, and replaced raw Unicode geometric symbols with Phosphor icons or vector shapes.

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
