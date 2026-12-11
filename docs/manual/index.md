---
title: Phasic
description: GPU-accelerated multimodal biosignal viewer, editor, and live LSL acquisition workspace in Rust.
---

# Phasic

**A fast, GPU-accelerated desktop viewer, editor, and live LSL acquisition workspace for multimodal biosignals — built in Rust.**

[Download v0.3.4](https://github.com/rednayan/Phasic/releases/latest){ .md-button .md-button--primary }
[Installation Guide](installation/index.md){ .md-button }
[GitHub Repository](https://github.com/rednayan/Phasic){ .md-button }

![Phasic workspace](assets/screenshots/hero-console.webp)

---

## Highlights

- **Native multimodal formats:** Read & lossless write for **BDF/BDF+**, **EDF/EDF+** (read), **XDF 1.0** (multi-stream sessions on a shared clock), and **BrainVision** (`.vhdr`/`.eeg`/`.vmrk`), plus **BIDS** dataset browsing and **BIDS Derivatives 1.8+** batch export.
- **GPU waveform rendering:** Hardware-accelerated `wgpu` trace pipeline opening up to 64 channels simultaneously, phosphor trail mode, time-linked multi-stream panes, spike-resistant log-space auto-scaling, **PNG & vector SVG** plot export, direct on-plot annotation editing, and unified keyboard shortcuts (`?` / `F1`).
- **Signal processing & analysis:** Modality-scoped IIR filters & **ZapLine-plus**, montages (CAR, custom Ref, bipolar, 50-term spherical-spline **CSD**), PREP bad-channel QC & spline interpolation, offline & live **ASR / rASR**, **FastICA & Extended Infomax** with biophysical IC classification, Welch/Multitaper/Raw FFT spectra with **1/f specparam**, **Inferno** **Superlet** & Multitaper spectrograms, smooth **2D `Tps2D` & 3D Perrin** scalp topomaps, multi-channel **ERP** (`A − B`, **Autoreject**, live latency topomap), and **Recipe v4** ordered multi-instance pipelines with **Bake to tab**.
- **Built-in pure-Rust LSL live streaming & BCI Studio:** Powered by [`labstream`](https://rednayan.github.io/labstream/) (`SHM` / `UDP` / `TCP`, `resume/1`, `select/1`, `meta/1`, optional `enc/1`, `doctor`), **Live Replay** of offline recordings, explicit **Record / Stop** XDF capture, and real-time **BCI Studio** (causal `ecHT` Phase Tracker + Riemannian Decoder with `MDM`, `TSM+LDA`, `xDAWN+RG`, `Block` CV, Cross-Recording Transfer `EA`/`RPA`, and live `Follow`).
- **Python Scripting Workbench (`Script` pane, Phasic Pro / `--features onnx`):** Out-of-process zero-copy memory-mapped Python scripting (`phasic-script/v1`) with bundled `phasic.py` + auto-generated `phasic.pyi` IDE stubs, one-click managed `uv` installation (PEP 723 auto-deps & standalone Python across Linux/macOS/Windows with zero pre-installed Python needed) plus venv / conda support, built-in **MNE-Python** preprocessing and **Meta Universal Brain** 128-D latent-space templates, declarative `# phasic:param` UI controls (including live channel and model pickers), Ruff/Pyright diagnostics, external editor sync, and one-click plot overlays, annotations, and side-by-side derived `BAKED` tabs.
- **Optional ONNX model inference (`--features onnx`):** Run pretrained biosignal models via the **Model Library (`Models` tab)** with direct SHA-256 ONNX downloads (`BIOT`, `CBraMod`, `LaBraM` from `phasicapp` on Hugging Face Hub), built-in CC BY-NC 4.0 `LocalConvert` recipes (`SleepFM`, Meta **Universal Brain `xtiny`**), and local Python model prototyping (`ModelBackend::Python`). Includes **GPU acceleration** (CoreML / DirectML / CUDA) + **`F16`**, **Foundation Embeddings** (`OutputKind::Embedding`, interactive `FEATURE FINGERPRINT` heatmap, pure-Rust **Cosine/Ridge Few-Shot Probes**, `.f32/.json` export), **Dataset Profiles** & **Smart Fit**, **Signal QC** & ephemeral auto-prep, post-run trust cues & annotation agreement, companion BIDS `_events.tsv` + `_events.json` sidecars, and the native **`Batch`** cohort inference pane.
- **Signed in-app live updates (built-in):** Ed25519 + SHA-256 verified [Updates](installation/updates.md) with throttled daily checks, session safety guards, and native per-OS installers/relaunch (opt out via UI, `PHASIC_NO_UPDATE_CHECK=1`, or `--no-default-features`).

---

## Reference manual contents

| Chapter | Covers |
|---------|--------|
| [About](about.md) | What Phasic is, what it is not, and design principles |
| [Installation](installation/index.md) | Prebuilt downloads, building from source, [feature flags](installation/feature-flags.md), ONNX runtime, sample data |
| [Interface](interface/index.md) | Layout, toolbar, inspector, tools panel, shortcuts, theming |
| [Panes](panes/index.md) | Plot, Topomap, Spectrum, Spectrogram, ERP, ICA, BCI, Recipe, Script, Inference, Model Library, Batch |
| [Data & formats](formats/index.md) | BDF/EDF, XDF 1.0, BrainVision, BIDS datasets, lossless export |
| [Editing](editing/index.md) | Non-destructive edits, annotations, channel map, crop, undo |
| [Processing](processing/index.md) | Filters & ZapLine-plus, montages & CSD, bad channels, ASR, ICA (FastICA & Infomax), detrend & resampling |
| [Models & inference](models/index.md) | ONNX inference contract, model zoo, manifest format, adding a model |
| [Live & streaming](live/index.md) | LSL ingest, multi-stream sessions, audio monitoring, XDF recording |
| [Batch & recipes](batch/index.md) | Recipe definition, batch runner, BIDS traversal |
| [Correctness](correctness/index.md) | Conformance oracles, parity fixtures, round-trip guarantees |
| [Appendices](appendices/troubleshooting.md) | Troubleshooting, environment variables, glossary |
