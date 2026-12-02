# Phasic

A fast, GPU-accelerated desktop viewer, editor, and live acquisition workspace for multimodal biosignals (EEG, EOG, ECG, EMG, IMU, audio, and markers) built in Rust.

**[Website & Web Viewer](https://phasicapp.com)** · **[Manual](https://phasicapp.com/manual/)** · **[Live LSL Viewer](https://phasicapp.com/labstream/live)** · **[Releases](https://github.com/rednayan/Phasic/releases)**

![Phasic workspace](docs/manual/assets/screenshots/hero-console.webp)

## Highlights

- **Formats:** Native read & lossless write for **BDF/BDF+**, **EDF/EDF+** (read), **XDF 1.0** (multi-stream sessions on a shared clock), and **BrainVision** (`.vhdr`/`.eeg`/`.vmrk`), plus **BIDS** dataset browsing.
- **GPU waveform rendering:** Hardware-accelerated `wgpu` trace renderer with smooth pan/zoom, linked multi-stream panes, phosphor trail mode, spike-resistant log-space auto-scaling, and **PNG & vector SVG** plot export.
- **Signal processing & analysis:** Re-referencing & montages (CAR, bipolar, 10–20 presets), causal/zero-phase IIR filters & mains notch, Welch PSD spectrum, spectrogram, 2D & 3D scalp topomaps, ERP averaging, FastICA, bad-channel detection & spherical spline interpolation, offline & live ASR, and reusable batch recipes.
- **Live LSL streaming (built-in):** Pure-Rust Lab Streaming Layer ingest via [`labstream`](https://crates.io/crates/labstream) (`SHM` / `UDP` / `TCP`, dropout recovery, `select/1` channel & rate selection, `meta/1` live metadata & hardware impedance, optional `enc/1` transport encryption, and built-in `doctor` network diagnostics), with explicit **Record / Stop** XDF capture.
- **Optional model inference (`--features onnx`):** Run pretrained ONNX biosignal models with a licence-clean on-device model installer ("Get models") — no restricted model weights are ever bundled.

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
# Build & run (includes pure-Rust LSL live streaming by default)
cargo run --release

# Offline file viewer only (no network sockets)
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
