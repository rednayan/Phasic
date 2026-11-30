# Changelog

All notable changes to Phasic will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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

[Unreleased]: https://github.com/rednayan/Phasic/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/rednayan/Phasic/releases/tag/v0.1.0
