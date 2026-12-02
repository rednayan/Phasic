---
title: Conformance validation
description: Automated real-human EEG conformance scorecard comparing Phasic against MNE-Python, SciPy, pyRiemann, and specparam.
---

# Scientific Conformance Validation

Phasic's pure-Rust DSP, spatial, spectral, artifact-cleaning, and BCI algorithms are
verified end-to-end on **real human PhysioNet EEG recordings** against canonical reference
libraries (**MNE-Python**, **SciPy**, **pyRiemann**, and **specparam**).

## Reproducing this scorecard

```sh
python3 scripts/fetch_validation_data.py   # downloads ~30 MB of SHA-256-verified PhysioNet EDF+ files
uv run scripts/validate_neuro_suite.py     # runs Rust bench_neuro + Python MNE/pyRiemann/specparam oracles
```

## Scorecard (30/30 PASS)

| Pillar | Phasic Feature | Real Dataset | Reference Oracle | Phasic | Reference / Target | Notes | Status |
|---|---|---|---|---|---|---|---|
| Filters | Band-pass (1–40 Hz zero-phase) | `eegmmidb R02 Oz` | scipy.signal.sosfiltfilt | `r = 1.000000` | `r ≥ 0.999` | max diff 7.78e-02 µV | **PASS** |
| Filters | Notch (60 Hz Q=30 zero-phase) | `eegmmidb R02 Oz` | scipy.signal.iirnotch | `r = 0.999993` | `r ≥ 0.999` | max diff 6.91e-01 µV | **PASS** |
| Filters | Polyphase Resample (2048→256 Hz) | `erpbci s03 Oz` | scipy.signal.resample_poly | `r = 1.000000` | `r ≥ 0.999` | len 1280 vs 1280 | **PASS** |
| Spatial | Common Average Reference (CAR) | `eegmmidb R02 (64ch)` | MNE average reference | `err 2.84e-14 µV` | `< 1e-3 µV` | r = 1.000000 | **PASS** |
| Spatial | CSD Surface Laplacian (Perrin) | `eegmmidb R02 (64ch)` | MNE compute_current_source_density | `r = 1.000000` | `r ≥ 0.999` | ref-inv 8.4e-11 | **PASS** |
| Spatial | Bad-Ch Spherical-Spline Interp | `eegmmidb R02 (Cz)` | MNE interpolate_bads() | `r = 1.00000` | `r ≥ 0.98` | vs true Cz r=0.989 | **PASS** |
| Spectral | Welch PSD (2 s Hann, 50% ovlp) | `eegmmidb R02 Oz` | scipy.signal.welch | `MAE 0.004 dB` | `< 0.20 dB` | log-PSD r = 1.000000 | **PASS** |
| Spectral | Multitaper DPSS (NW=3 adaptive) | `eegmmidb R02 Oz` | MNE psd_array_multitaper | `10.25 Hz (r=1.0000)` | `10.25 Hz` | Δf +0.00 Hz | **PASS** |
| Spectral | FOOOF / specparam (1/f + α peak) | `eegmmidb R02 Oz` | specparam.SpectralModel | `α=9.99Hz χ=1.82` | `α=10.02Hz χ=1.72` | R² 0.992 vs 0.988 | **PASS** |
| Spectral | Adaptive Superlets (ASLT TFR) | `eegmmidb R02 Oz 10s` | MNE tfr_array_morlet (8–12 Hz) | `env r = 0.9987` | `r ≥ 0.90` | 8–12 Hz α envelope | **PASS** |
| Cleaning | ZapLine-plus (DSS 60 Hz) | `eegmmidb R02 (16ch)` | de Cheveigné/Klug criteria | `-25.6 dB` | `≥ 20 dB drop` | α shift 0.052 dB | **PASS** |
| Cleaning | FastICA (real eye-blink removal) | `erpbci s03 (16ch)` | sklearn / MNE FastICA | `|r|=0.949, -90%` | `|r|=0.948, -90%` | Δvar +0.1% | **PASS** |
| Cleaning | ASR (Euclidean) & rASR (Riemann) | `erpbci s03 (16ch)` | Burst drop & clean pass | `E:100% R:100%` | `≥50% drop, r≥0.98` | clean r E:1.000 R:1.000 | **PASS** |
| Epochs | ERP + GFP + Autoreject Repair | `erpbci s03 rc02 Pz` | MNE ERP + pop repair | `ERP r=1.00000` | `r≥0.999, RMSE↓` | GFP r=1.0000, AR 12.9×↓ | **PASS** |
| BCI Phase | ecHT Causal Phase & Envelope | `eegmmidb R02 Oz α` | scipy.signal.hilbert | `PLV=0.871, r=0.999` | `PLV≥0.80, r≥0.85` | mean Δφ 17.2° | **PASS** |
| BCI MI | Riemannian MDM (Rest vs MI) | `eegmmidb R04+R08` | pyRiemann MDM | `73.3%` | `80.0%` | Δ -6.7% | **PASS** |
| BCI MI | TSM + Shrinkage LDA (Rest/MI) | `eegmmidb R04+R08` | pyRiemann TS+LDA | `80.0%` | `86.7%` | Δ -6.7% | **PASS** |
| BCI MI | TSM + Shrinkage LDA (Left/Right) | `eegmmidb R04+R08` | pyRiemann TS+LDA | `73.2%` | `72.8%` | Δ +0.4% | **PASS** |
| BCI P300 | xDAWN + RG (3-run P300 Oddball) | `erpbci s03 rc02-04` | pyRiemann XdawnCov+TS+LDA | `58.3%` | `58.8%` | Δ -0.5% | **PASS** |
| I/O | EDF Raw Read Parity (64ch µV) | `eegmmidb R02 Oz` | MNE read_raw_edf | `err 2.84e-14 µV` | `< 1e-3 µV` | n=9760 vs 9760 | **PASS** |
| I/O | BDF Export → MNE Re-Read RT | `8ch × 10s + markers` | MNE read_raw_bdf | `r = 1.000000` | `r≥0.9999, 2 anns` | max Δ 0.000 µV | **PASS** |
| I/O | BrainVision Export → MNE RT | `8ch × 10s + markers` | MNE read_raw_brainvision | `r = 1.000000` | `r≥0.9999, 2 anns` | max Δ 1.421e-14 µV | **PASS** |
| I/O | XDF 1.0 Multi-Stream & Markers | `xdf-multistream.xdf` | pyxdf.load_xdf | `r = 1.000000` | `r≥0.9999, Δt<10ms` | Δx 0.0e+00, Δt 0.00ms | **PASS** |
| Streaming | Causal Chunked Filter (20ms) | `eegmmidb R02 Oz` | scipy.signal.sosfilt | `r = 1.000000` | `r≥0.9999, Δ<1e-10` | chunk Δ 0.0e+00 | **PASS** |
| Streaming | Streaming rASR vs Batch rASR | `erpbci s03 (16ch)` | Phasic batch rASR parity | `r = 1.000000` | `r ≥ 0.995` | chunked vs whole-file | **PASS** |
| Preproc | Z-Score Normalization | `eegmmidb R02 Oz` | scipy.stats.zscore | `err 2.35e-07` | `< 1e-4 (f32)` | r = 1.000000 | **PASS** |
| Preproc | Robust IQR Normalization | `eegmmidb R02 Oz` | sklearn RobustScaler | `err 1.07e-07` | `< 1e-3 (f32)` | r = 1.000000 | **PASS** |
| Preproc | Bad-Channel Auto-Detection | `eegmmidb R02 +3 bad` | Flat/Rail/60Hz fault suite | `3/3 caught` | `3/3 caught, ≤6 tot` | total flagged = 3 | **PASS** |
| Transfer | Cross-Subject EA (S001→S002) | `eegmmidb S001→S002` | pyRiemann EA + TS+LDA | `61.7%` | `63.3%` | raw 66.7%, Δ-1.7% | **PASS** |
| Transfer | Cross-Subject RPA (S001→S002) | `eegmmidb S001→S002` | pyRiemann RPA + TS+LDA | `63.3%` | `65.0%` | raw 66.7%, Δ-1.7% | **PASS** |

## Datasets

- **PhysioNet `eegmmidb` (`S001R02`, `S001R04`, `S001R08`, `S002R04`, `S002R08`):** 64-channel 160 Hz human EEG — eyes-closed resting alpha, within-subject motor imagery, and cross-subject transfer (`S001 → S002`) (Schalk et al., *IEEE TBME* 2004; DOI `10.13026/C28G6P`).
- **PhysioNet `erpbci` (`s03/rc02`, `rc03`, `rc04`):** 64-channel 2048 Hz human P300 speller EEG with native EDF+ stimulus markers and frontal eye blinks (Citi, Poli & Cinel, *IEEE TNSRE* 2010; DOI `10.13026/C2101S`).
- **Multi-Stream XDF 1.0 (`xdf-multistream.xdf`):** deterministic multi-rate EEG + IMU + string-marker XDF 1.0 recording verified against `pyxdf`.
