# Phasic

A fast, GPU-accelerated desktop viewer, editor, and live acquisition workspace for multimodal biosignals (EEG, EOG, ECG, EMG, IMU, audio, and markers) built in Rust.

**[Website & Web Viewer](https://phasicapp.com)** · **[Manual](https://phasicapp.com/manual/)** · **[Live LSL Viewer](https://phasicapp.com/labstream/live)** · **[Releases](https://github.com/rednayan/Phasic/releases)**

![Phasic workspace](docs/manual/assets/screenshots/hero-console.webp)

## Highlights

- **Formats:** Native read & lossless write for **BDF/BDF+**, **EDF/EDF+** (read), **XDF 1.0** (multi-stream sessions on a shared clock), and **BrainVision** (`.vhdr`/`.eeg`/`.vmrk`), plus **BIDS** dataset browsing and **BIDS Derivatives 1.8+** batch export.
- **GPU waveform rendering & rapid marking:** Hardware-accelerated `wgpu` trace renderer opening all available channels (up to 64 simultaneously, with `8 / 16 / 32 / 64 ch` presets and adaptive dense-row typography/stroke scaling), smooth pan/zoom, linked multi-stream panes, phosphor trail mode, spike-resistant log-space auto-scaling, **PNG & vector SVG** plot export, an expert **Annotations** drawer with direct on-plot move/resize & `BAD_*` shading, and a unified **Keyboard shortcuts** modal (`?` / `F1`).
- **Signal processing & analysis:** Modality-scoped IIR filters (bilinear Butterworth, Orfanidis notch, live Bode plot) & **ZapLine-plus**, re-referencing & montages (CAR, custom Ref, 10–20 Double-Banana/Transverse bipolar, 50-term spherical-spline **CSD**), PREP **Bad-channel QC** & spline interpolation, offline & live **ASR / rASR** (`20 σ` Kothe shaping), **FastICA & Extended Infomax** with biophysical artifact classification, **Welch / Multitaper / Raw FFT** PSD with **1/f specparam**, **Inferno** **Superlet** & Multitaper spectrograms, smooth **2D `Tps2D` & 3D Perrin** scalp topomaps, multi-channel **ERP** (`A − B` difference, **Autoreject**, `±SEM`, live latency topomap), and **Recipe v4** ordered multi-instance pipelines with **Bake to tab** & BIDS batch execution.
- **Live LSL streaming & BCI Studio (built-in):** Pure-Rust Lab Streaming Layer ingest via [`labstream`](https://crates.io/crates/labstream) (`SHM` / `UDP` / `TCP`, dropout recovery, `select/1` channel & rate selection, `meta/1` live metadata & hardware impedance, optional `enc/1` transport encryption, and `doctor` diagnostics), **Live Replay** of offline recordings, explicit **Record / Stop** XDF capture (with `PhasicMarkers`), and real-time **BCI Studio** (causal `ecHT` Phase Tracker + Riemannian Decoder with `MDM`, `TSM+LDA`, `xDAWN+RG` pattern topomaps, `Strat`/`Block` CV, Cross-Recording Transfer `EA`/`RPA`, and live `Follow`).
- **Python Scripting Workbench (`Script` pane, Phasic Pro / `--features onnx`):** Out-of-process zero-copy memory-mapped Python scripting (`phasic-script/v1`) with bundled `phasic.py` + PEP 484 `phasic.pyi` IDE stubs, one-click managed `uv` installation (PEP 723 auto-deps & standalone Python across Linux/macOS/Windows with zero pre-installed Python needed) plus venv / conda environments, built-in **MNE-Python** preprocessing and **Meta Universal Brain** 128-D latent-space templates, declarative `# phasic:param` UI controls (including live channel and model pickers), Ruff/Pyright diagnostics, external editor live-sync, and one-click annotations, plot prediction lanes, and side-by-side derived `BAKED` tabs.
- **Optional model inference (`--features onnx`):** Run pretrained ONNX biosignal models via the **Model Library (`Models` tab)** with direct SHA-256 ONNX downloads (`BIOT`, `CBraMod`, `LaBraM` from `phasicapp` on Hugging Face Hub), built-in CC BY-NC 4.0 `LocalConvert` recipes (`SleepFM`, Meta **Universal Brain `xtiny`**), and local Python model prototyping (`ModelBackend::Python`). Includes **GPU acceleration** (CoreML / DirectML / CUDA) + **`F16`**, **Foundation Embeddings** (`OutputKind::Embedding`, interactive `FEATURE FINGERPRINT` heatmap, pure-Rust **Cosine/Ridge Few-Shot Probes**, `.f32/.json` export), **Dataset Profiles** & **Smart Fit**, **Signal QC** & ephemeral auto-prep, post-run trust cues & annotation agreement, companion BIDS `_events.tsv` + `_events.json` sidecars, and the native **`Batch`** cohort inference pane.
- **Signed in-app live updates (built-in):** Pure-Rust Ed25519 + SHA-256 verified [in-app updates](docs/manual/installation/updates.md) across Windows, macOS, and Linux with throttled daily checks, session safety guards, and opt-out / offline (`--no-default-features`) support. Maintainer signing & release runbook: [Releasing & Signing](docs/manual/installation/releasing.md).

## Screenshots

| Waveform viewer | Live LSL streaming |
| :---: | :---: |
| ![Waveform plot](docs/manual/assets/screenshots/plot-console.webp) | ![Live LSL streaming](docs/manual/assets/screenshots/lsl-console.webp) |

| 2D & 3D scalp topomap | FastICA & BIDS workspace |
| :---: | :---: |
| ![Scalp topomap](docs/manual/assets/screenshots/topo-console.webp) | ![ICA review](docs/manual/assets/screenshots/ica-console.webp) |

## Quick start

**Download a prebuilt release** for Linux, macOS, or Windows from [GitHub Releases](https://github.com/rednayan/Phasic/releases), or try the [in-browser viewer](https://phasicapp.com/viewer) with zero installation (nothing is uploaded).

### Build from source

Requires Rust **1.88+**.

```sh
# Build & run (includes pure-Rust LSL live streaming and signed in-app updater by default)
cargo run --release

# Offline file viewer only (omits LSL and updater; zero network sockets)
cargo run --release --no-default-features

# Enable live audio monitoring (links system audio lib: ALSA / CoreAudio / WASAPI)
cargo run --release --features audio

# Enable ONNX model inference (on Linux, run `./runtime/fetch.sh` once first)
cargo run --release --features onnx
```

## Testing

```sh
cargo test --workspace            # core + app + LSL smoke tests
cargo test --features onnx        # include ONNX inference test suite
```

## License

Phasic is licensed under the **Apache License, Version 2.0** — see [LICENSE](LICENSE) and [NOTICE](NOTICE).

Prebuilt signed desktop releases and optional Pro bundles (with pre-bundled inference runtime and support) may be distributed separately under commercial terms while keeping the open-source core under Apache-2.0.
