---
title: Phasic
description: GPU-accelerated multimodal biosignal viewer, editor, and live LSL acquisition workspace in Rust.
---

# Phasic

**A fast, GPU-accelerated desktop viewer, editor, and live LSL acquisition workspace for multimodal biosignals — built in Rust.**

[Download v0.1.1](https://github.com/rednayan/Phasic/releases/latest){ .md-button .md-button--primary }
[Installation Guide](installation/index.md){ .md-button }
[GitHub Repository](https://github.com/rednayan/Phasic){ .md-button }

![Phasic workspace](assets/screenshots/hero-console.webp)

---

## Highlights

- **Native multimodal formats:** Read & lossless write for **BDF/BDF+**, **EDF/EDF+**, and **XDF 1.0** (multi-stream sessions on a shared clock), native read support for **BrainVision** (`.vhdr`/`.eeg`/`.vmrk`), plus **BIDS** dataset browsing.
- **GPU waveform rendering:** Hardware-accelerated `wgpu` trace pipeline with min/max envelope decimation, phosphor trail mode, time-linked multi-stream panes, spike-resistant log-space auto-scaling, and clean overlay-free **PNG plot export**.
- **Signal processing & analysis:** Montages (CAR, bipolar, reference, 10–20), IIR filters & mains notch, Welch PSD spectrum, spectrogram, 2D & 3D scalp topomaps, ERP averaging, FastICA, bad-channel detection & spherical spline interpolation, offline & live ASR, and reusable batch recipes.
- **Built-in pure-Rust LSL live streaming:** Powered by [`labstream`](https://rednayan.github.io/labstream/) (`SHM` / `UDP` / `TCP`, `resume/1` dropout recovery, `select/1` channel & rate selection, `meta/1` live metadata & hardware impedance, optional `enc/1` transport encryption, and `doctor` network diagnostics), with explicit **Record / Stop** XDF capture.
- **Optional ONNX model inference (`--features onnx`):** Run pretrained biosignal models with a licence-clean on-device "Get models" installer.

---

## Reference manual contents

| Chapter | Covers |
|---------|--------|
| [About](about.md) | What Phasic is, what it is not, and design principles |
| [Installation](installation/index.md) | Prebuilt downloads, building from source, [feature flags](installation/feature-flags.md), ONNX runtime, sample data |
| [Interface](interface/index.md) | Layout, toolbar, inspector, tools panel, shortcuts, theming |
| [Panes](panes/index.md) | Plot, Topomap, Spectrum, Spectrogram, ERP, ICA, Recipe, Inference |
| [Data & formats](formats/index.md) | BDF/EDF, XDF 1.0, BIDS datasets, lossless export |
| [Editing](editing/index.md) | Non-destructive edits, annotations, channel map, crop, undo |
| [Processing](processing/index.md) | Filters, montages, bad channels, ASR, FastICA, resampling |
| [Models & inference](models/index.md) | ONNX inference contract, model zoo, manifest format, adding a model |
| [Live & streaming](live/index.md) | LSL ingest, multi-stream sessions, audio monitoring, XDF recording |
| [Batch & recipes](batch/index.md) | Recipe definition, batch runner, BIDS traversal |
| [Correctness](correctness/index.md) | Conformance oracles, parity fixtures, round-trip guarantees |
| [Appendices](appendices/troubleshooting.md) | Troubleshooting, environment variables, glossary |
