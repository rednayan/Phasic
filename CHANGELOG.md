# Changelog

All notable changes to Phasic will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.5] - 2026-12-11

### Added

- **Interactive Script Workbench Preview & `PRO` badges (standard Phasic):** Full-height split-pane IDE preview (`src/app/script_preview.rs`) running Phasic's real zero-phase `FilterChain` + CAR preprocessing and sliding-window RMS burst detection on the open recording (`mne_preprocess.py`, `burst_detector.py`), interactive 2D PCA / UMAP latent-space clustering & 128-D embedding fingerprint (`universal_brain_latent.py`), custom loader and warm worker previews, plus inline `PRO` badges on the welcome screen.
- **MNE-Python & Meta Universal Brain script templates (Phasic Pro):** Added `mne_preprocess.py` (PEP 723 MNE-Python bandpass, notch, CAR, outlier bad-channel detection, derived `BAKED` tab, and optional model hand-off) and `universal_brain_latent.py` (Meta Universal Brain 128-D embeddings → 2D PCA + K-Means latent state clustering and timeline overlay).
- **One-click managed `uv` installer across Linux, macOS, and Windows (Phasic Pro):** Added pinned SHA-256-verified `uv 0.9.21` `.zip` archives on Windows alongside Linux/macOS `.tar.gz`, pure-Rust CRC-32-verified ZIP extraction, self-contained `<user_dir>/tools/` `UV_CACHE_DIR` / `UV_PYTHON_INSTALL_DIR` / `UV_PYTHON_DOWNLOADS=automatic` defaults (zero pre-installed Python needed), and **`Install uv`** / **`Install uv & Run`** controls in the Script pane.
- **Live `uv` environment-preparation progress:** Parses `uv` `stderr` phase lines (`Reading inline script metadata`, `Downloading`, `Resolved`, `Prepared`, `Installed`) into an animated spinner, live status bar, and first-run cache hint so large package downloads (`mne`, `scipy`, `torch`) show active progress instead of appearing stalled.

### Changed

- **Updated reference manual & `README.md`:** Documented one-click managed `uv` installation across all desktop OSes, the new MNE-Python and Universal Brain templates, `<user_dir>/tools/` layout, `UV_*` defaults, and standard-build interactive previews.

## [0.3.4] - 2026-12-10

### Added

- **Painted scientific output graphics in Phasic Pro Model Library (`--features onnx`):** Shared miniature scientific previews (`src/app/model_visuals.rs`) across both editions so every Phasic Pro gallery card and Detail inspector renders theme-aware output graphics (BIOT seizure curve, CBraMod 200-D fingerprint heatmap, LaBraM 10-20 scalp & tokens, Universal Brain 3D dome & 128-D barcode, SleepFM 5-stage hypnogram, plus category fallback visuals for custom/imported models) with accent hover borders.
- **Phasic Pro packaging & access-key live updates:** Bundled ONNX Runtime across Linux (`.deb`, `.AppImage`, `.tar.gz`), macOS (`.dmg`, `.app`), and Windows (`.msi`, `.zip`) with in-app access-key authentication (`update-token` mode `0600` / `PHASIC_AI_ACCESS_KEY`) against signed `phasicapp.com` update manifests.

### Changed

- **Python Scripting workbench (`Script` pane) moved to Phasic Pro (`--features onnx`):** Gated `crate::script`, `Pane::Script`, the welcome screen **Open Python Script…** card, and toolbar **Script** buttons behind `--features onnx` so standard Phasic stays a focused pure-Rust biosignal viewer/editor while Phasic Pro bundles ONNX inference and Python scripting together.
- **Standardized `Phasic` / `Phasic Pro` naming & updater documentation:** Unified user-facing edition naming across the app UI and reference manual, and added complete end-user and maintainer guides for live updates and Ed25519 release signing.

## [0.3.3] - 2026-12-10

### Fixed

- **Windows in-app update auto-restart (MSI & Portable):** Replaced the direct `msiexec.exe` launch and immediate portable spawn in `src/update/install.rs` with a hidden, detached post-exit PowerShell helper (`CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP`, env-var driven) that waits for the exiting `phasic.exe` PID to close, runs `msiexec.exe /i "<msi>" /qb /norestart` (or cleans up `phasic.exe.old` on Portable installs), and relaunches Phasic unelevated once the upgrade succeeds.

## [0.3.2] - 2026-12-10

### Changed

- **Welcome screen version badge:** Added a subtle `vX.Y.Z` chip beside the Phasic wordmark on the welcome screen so the active installed version is visible at a glance after an in-app update.

### Fixed

- **Linux AppImage `.DirIcon` format:** Package a PNG `.DirIcon` instead of SVG in `scripts/package_linux_appimage.sh` to satisfy `appimagetool` icon validation cleanly.

## [0.3.1] - 2026-12-10

### Added

- **Signed in-app live updater (`updater` feature, enabled by default):** Added a pure-Rust Ed25519 + SHA-256 verified update engine (`src/update/`) checking GitHub Releases (`Standard` channel) or `phasicapp.com` (`AI Build` channel) with 24-hour background throttling, a subtle toolbar update pill (`vX.Y.Z`), a centered **Phasic Updates** modal with release notes, download progress, daily auto-check toggle (`PHASIC_NO_UPDATE_CHECK=1`), session safety guards (blocks restart during active LSL recordings, exports, scripts, or batch jobs; warns on unsaved edits), native per-OS update application (Windows MSI & portable `.zip`, macOS `Phasic.app` bundle, Linux AppImage / portable `.tar.gz`, verified `.deb` handoff), and CI manifest signing (`scripts/sign_update.py`).

### Changed

- **Redesigned `AI Models` preview pane (default non-`onnx` builds):** Replaced the narrow single-column list with a full-width, Bench/Console theme-aware visual gallery and Master–Detail inspector featuring painted scientific output previews (BIOT seizure curve, CBraMod 200-D fingerprint, LaBraM 10-10 scalp + tokens, Universal Brain 3D dome + 128-D barcode, SleepFM 5-stage hypnogram), interactive search/category filters, and live recording compatibility readouts.

### Fixed

- **Windows flashing console windows in Script pane & background tools:** Applied Win32 `CREATE_NO_WINDOW` (`0x0800_0000`) via a shared `hide_console_window` helper across all background `uv.exe`, `python.exe`, `taskkill.exe`, and `cmd.exe` invocations so GUI release builds no longer flash terminal windows when opening the `Script` tab, running scripts, cancelling jobs, or running local model conversions.

## [0.3.0] - 2026-12-09

### Added

- **Interactive AI Models Ready-Check preview pane (`Pane::ModelsPreview`, default builds):** Added a zero-decode compatibility preview pane in non-`onnx` builds inspecting the active recording or BIDS cohort against Phasic's curated model catalog (BIOT, CBraMod, LaBraM, Universal Brain `xtiny`, SleepFM), wired to the welcome screen, toolbar, BIDS context menu, and `Script` pane hand-off, with links to `https://phasicapp.com/download` and free Apache-2.0 self-build instructions.
- **Direct SHA-256 ONNX installer & Hugging Face catalog (`--features onnx`):** Added `InstallKind::DirectOnnx` and remote `catalog.json` v1 (`DEFAULT_CATALOG_URL` pointing to `phasicapp/catalog` on Hugging Face Hub, overridable via `PHASIC_CATALOG_URL` or custom catalog sources) with resumable HTTP Range downloads, strict byte-size and SHA-256 verification, automatic background catalog refresh with offline cache fallback, fuzzy search in the Model Library, and `scripts/publish_hf_model.py` (enforcing permissive-licence publishing).
- **Python Scripting Workbench (`Pane::Script`) & local Python model backend:** Added out-of-process zero-copy memory-mapped Python scripting (`phasic-script/v1`) with bundled zero-dependency `phasic.py` + auto-generated `phasic.pyi` type stubs, `uv run` (PEP 723) / venv / conda discovery, declarative `# phasic:param` UI controls (`float`, `int`, `bool`, `str`, `choice`, `channel`, and live `model` dropdown), Ruff format/lint & Pyright diagnostics, external editor live-reload, 8 starter templates (including `load_and_infer.py`), side-by-side derived `BAKED` tabs, collapsible Output panel, and `ModelBackend::Python` (`phasic.serve` warm batch workers, SHA-256 `Trust & Run` consent, `OutputKind::Embedding` + real 3D coordinates + channel kinds).
- **Hardware acceleration (CoreML / DirectML / CUDA) & `F16` (`--features onnx`):** Added persisted **Device** (`Auto` / `CPU` / `GPU`) and **Threads** selectors in both the Inference pane and Batch Inference pane, automatic CPU fallback with an amber advisory banner, and native `Dtype::F16` tensor & graph support.
- **Foundation embeddings, Few-Shot Probes & Universal Brain (`--features onnx`):** Added `OutputKind::Embedding` support across ONNX and Python backends (`src/infer/embedding.rs`), `InputRole::Coords` (`UnitSphere` / `Meters` / `Millimeters`), `InputRole::VocabIds`, `InputRole::ChannelKind`, `Segmentation::Triggered` event-locked epochs, interactive **`FEATURE FINGERPRINT`** heatmap, pure-Rust **`Cosine prototype`** & **`Ridge linear`** few-shot probes with LOO accuracy and 1-click plot projection, SHA-256 verified `.f32` + `.json` matrix export/caching, verified ONNX exporters (`export_cbramod.py`, `export_labram.py`, `export_robustsleepnet.py`, `export_universal_brain.py` + lockfile), and built-in CC BY-NC 4.0 `LocalConvert` recipe for Meta **Universal Brain (`xtiny`)** (with `HF_HOME` scoped inside `<user_dir>/tools` for **Free conversion tools**).
- **Dataset Profiles & inline Contract Fix-It (`--features onnx`):** Added declarative `DatasetProfile` v1 (`src/profile/`) separating dataset identity (`retype → scale → derive_bipolar → rename → drop`, `reference`, `cap_template`, `mains_hz`) from recipes and model manifests; 6 built-in presets (`Generic 10-20 (monopolar)`, `Sleep-EDF (PhysioNet)`, `CHB-MIT Scalp EEG (PhysioNet)`, `Muse 4-ch headband`, `BioSemi ActiveTwo 32-ch`, `OpenBCI Cyton/Daisy (template)`); per-user profiles (`<user_dir>/profiles/`); auto-discovered folder-local `phasic-profile.json`; and an inline **Fix channels…** drawer inside the `CONTRACT` module.
- **Model Library workspace tab (`Pane::ModelLibrary`, `--features onnx`):** Replaced the `Get models` modal with a document-independent Master–Detail **`Models`** workspace tab (plus a welcome-screen **Manage / Get Models…** card) featuring search, scope (`All` / `Ready` / `Available`), task category, modality, licence (`All licences` / `Commercial OK` / `Non-commercial`), live compatibility filtering against the open recording, tab install progress (`Models · N%`), **Import converted folder…**, **Save converter…**, and **Free conversion tools**.
- **Smart Fit contract adaptation (`--features onnx`):** Added `ModelReference` (`Any` | `Monopolar` | `Average` | `Bipolar`) with automatic `A − B` bipolar derivation and CAR (verified `< 1e-5` parity on BIOT); Perrin spherical-spline synthesis of missing electrodes (`≥ 4` positioned same-reference EEG donors, default 25% safety cap, monopolar synthesis before bipolar subtraction, automatic on `OnMissing::Interpolate`, inline opt-in / cap-override on `OnMissing::Error`); and `groups[].optional` + `min_groups` dynamic modality masking (SleepFM runs on EEG-only / partial PSG with verified `staging.onnx` mask invariance).
- **`SignalProvenance`, model prep contract, Signal QC & Recipe synthesis (`--features onnx`):** Expanded `Applied` → `SignalProvenance` merging BIDS `_eeg.json` `SoftwareFilters` & `EEGReference`, `_channels.tsv` bad channels, `Edits`, `DatasetProfile`, and baked-tab provenance to prevent double-filtering/resampling/normalization; added additive v2 manifest `input.prep` (`bandpass_hz`, `filter_order`, `notch` `AutoMains`/`Fixed`, `notch_q`, `unit` auto-scaling, `filter_scope`, `window_norm` including `QuantileAbs` & `MinMax`) and `input.qc_guidance`; added a background **Signal QC** probe (`8 × 4 s` sampled windows checking NaN/Inf, flatlines, rail clipping, V/mV/µV amplitude plausibility with 1-click `Scale ×N` profile fix, 50/60 Hz mains peaks, and Nyquist upsampling loss); and added 1-click undoable **Open as Recipe / Preview** (`synthesize_infer_recipe`).
- **Post-run trust checks, annotation agreement & companion `*_events.json` (`--features onnx`):** Added `TrustSummary` readouts in `RESULT` (`BAD_*` merged-interval overlap %, mean confidence, normalized Shannon entropy, single-class/≥98% collapse & high-entropy warnings); collapsible **Compare with annotations** (`StateSequence`: accuracy, Cohen's κ, macro & per-class recall with Sleep-EDF `N4 → N3`; `Detection`: live ROC-AUC, precision, recall, `TP/FP/FN/TN` at active threshold + `Auto`/label selector); and automatic atomic companion **`*_events.json`** BIDS sidecars (standard column descriptors + nested `"PhasicProvenance"`) on every single-file save/export and batch run.
- **Streaming window batches & native Batch Cohort Inference pane (`Pane::BatchInfer`, `--features onnx`):** Added `PreparedSignal`, `TensorPlan::prepare`, `window_range_opt`, and `Pipeline::run_streaming` keeping per-batch tensor memory proportional to batch size (zero heap allocation for padded rows); promoted **Batch Cohort Inference** to a first-class document-independent **`Batch`** workspace pane (`Batch · N%` live tab progress, opened from the BIDS sidebar CPU icon/context menu, empty-state toolbar `Batch score…`, Model Library cards, or Infer pane bar) with recursive BIDS & plain-folder discovery (`.edf`, `.bdf`, `.vhdr`, `.xdf`), zero-decode **Preflight Readiness Matrix** (`Ready` / `Adapted` / `Blocked`), single `Pipeline` / warm `phasic.serve` reuse across the cohort, BIDS `derivatives/<pipeline>/` vs non-destructive plain-folder output directory (or optional **Write beside source files** merging existing events), `batch_inference_qc.tsv`, skip-and-continue failure policy, and **Retry failed (N)**.
- **Model-annotation BIDS `_events.tsv` export & CSV re-import (`--features onnx`):** Replaced the single CSV button in the Inference pane `RESULT` bar with an **Export** menu offering one-click **Save beside file (`_events.tsv`)** (merges existing embedded/manual recording annotations with deduplicated model bouts in one undoable edit and atomically writes `<prefix>_events.tsv` with `onset`, `duration`, `trial_type`, `confidence`, and `source_model` provenance columns for auto-load on reopen without modifying the raw file, with inline two-step overwrite confirmation), standalone **BIDS `_events.tsv`…**, and **Epochs CSV… / Events CSV…** (RFC-4180). Upgraded `parse_events_file` to support RFC-4180 quoted CSV fields and re-import Model-pane CSVs (`start_s`, `end_s`, `duration_s`, `class`), and added `sibling_events_path` stripping `_eeg`/`_ieeg`/`_meg` suffixes.
- **Detection triage & plot lane polish (`--features onnx`):** Added `theme::tick_slider` threshold control, hover crosshair readout, clean categorical detection bout labels + peak confidence, duration-weighted bout confidence in sequence mode, single-undo deduplicated **Add as annotations**, **Hide lane / Show lane** & **Clear** controls, thresholded `PredCurve` plot lane with peak highlighting and per-pixel-column max aggregation, and synthetic v2 ONNX runner integration tests.
- **CI & release guards:** Added `--features audio,onnx` compilation checks and `--features onnx` library/conformance test runs to `.github/workflows/ci.yml`; expanded `scripts/check_release.sh` to guard against symlinks, bundled model manifests, weights, Python scripts, and EDF files.

### Changed

- **Inference pane UX & model manifests (`--features onnx`):** Auto-scrolls the Inference pane to the top of `RESULT` when a run finishes; promoted **Get models…** from a modal window to the document-independent `Models` workspace tab; updated `BIOT` (`"reference": "Bipolar"`) and `SleepFM` (`RESP`/`EKG`/`EMG` marked `optional: true`, `min_groups: 1`).
- **Inference pane & `Get models` installer UX (`--features onnx`):** Unified `icon::CPU` across toolbar, tab, and `MODEL` header; flattened `Run model ▾` split button and added **Get models…** to both the toolbar dropdown and loaded model card; moved target-file header into `theme::pane_bar_wrapped`; upgraded model rows and **Get models** modal to `theme::card` / `theme::chip_badge` / `ui.primary_button` with inline `Remove`/overwrite confirmations, two-step `Escape` dismissal, and shortcut guard; added edit-chain & model staleness gating, crop/hidden-channel/ASR advisories, background tab polling with progress title (`Model · N%`), and cross-pane seek delivery across all plot tiles and linked siblings.
- **Contract compilation, normalization & channel matching:** Extended `Applied` metadata (`resample_method`, `normalize_scope`, `normalize_clamp`) and populated `Document::baked_applied` on `Bake to tab`; added EDF+ modality prefix stripping (`EEG FP1-F7` → `FP1-F7`), legacy 10–20 aliases (`T3–T6 ↔ T7–P8`), two-pass exact-over-token reservation, parallel `rayon` tensorization with `Polyphase`-only `f64` DC-demean/restore, and `Sleep stage 1..4` / 6-stage R&K role support.
- **Installer security, runtime loading & scripts:** Hardened `runtime/fetch.sh` (HTTPS-only, pinned `linux-x64-1.24.3` SHA-256, strict arch/musl checks), model path discovery (`paths::climb` bounds, `resolve` validation), and `model_install` (HTTPS-only, download size caps, stall/total deadlines, streaming tar + SHA-256 verification, symlink/ancestor recursion rejection, background `tools_size`/`free_tools`/`import_folder`, direct POSIX process-group kill & Windows `taskkill`, `App::on_exit` shutdown hook, and `PYTHONUTF8=1`). Made invalid explicit `ORT_DYLIB_PATH` fail loudly and replaced `std::env::set_var` with `ort::init_from(path)?.commit()`. Synced `examples/sleepfm_run.rs` and `scripts/validate_*.py` with `--features onnx` and `bake_with_options`.

### Fixed

- **Inference plotting, UI layout & numerical safety (`--features onnx`):** Fixed curve-only detection plot lanes collapsing to zero height when argmax bars were empty; fixed horizontal overflow on long licence/error strings in `infer_view` callouts and trust rows; fixed `model_row` label click swallowing; lifted the floating plot navigation bar cleanly above active prediction lanes and added a live `Order::Tooltip` numeric readout chip (`P(Class) = …`) on hover; clarified routine ephemeral auto-prep vs lossy adaptations (`ready · N auto-prep` + `Auto-upsample on run` info note); fixed side-by-side Script pane toolbar overflow; enforced fail-fast rejection of unknown explicit graph outputs and path traversal in `resolve_graph_path`; added `NaN`/`Inf`-safe `softmax`/`argmax`/`aggregate`, checked windowing arithmetic, non-finite resample identity guard, byte-safe UTF-8 `"eeg "` strip, real `bind_sequence` masks for padded groups/`pad_last` tails, and `InferJob`/`BatchInferView` cancellation on pane drop / between graphs.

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

[Unreleased]: https://github.com/rednayan/Phasic/compare/v0.3.5...HEAD
[0.3.5]: https://github.com/rednayan/Phasic/compare/v0.3.4...v0.3.5
[0.3.4]: https://github.com/rednayan/Phasic/compare/v0.3.3...v0.3.4
[0.3.3]: https://github.com/rednayan/Phasic/compare/v0.3.2...v0.3.3
[0.3.2]: https://github.com/rednayan/Phasic/compare/v0.3.1...v0.3.2
[0.3.1]: https://github.com/rednayan/Phasic/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/rednayan/Phasic/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/rednayan/Phasic/compare/v0.1.3...v0.2.0
[0.1.3]: https://github.com/rednayan/Phasic/compare/v0.1.2...v0.1.3
[0.1.2]: https://github.com/rednayan/Phasic/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/rednayan/Phasic/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/rednayan/Phasic/releases/tag/v0.1.0
