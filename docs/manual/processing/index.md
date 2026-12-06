---
title: Processing
description: The operations applied over a recording, the order they run in, and which channels each one touches.
---

# Processing

Processing operations are [edits](../editing/) — reversible descriptions applied over an
untouched source, not changes to your data.

## Order

Operations in interactive viewing/export run in a fixed order regardless of the order you
added them:

```
raw → ZapLine-plus → ASR → interpolation → montage → ICA → detrend (export) → filters → resample (export) → normalize (export) → channel selection
```

*(For arbitrary custom or multi-instance ordering — such as `CAR → Auto-ICA → Interpolate →
CSD` — use [Recipe v4](../panes/recipe.md) with **`Bake to tab`** or the [BIDS batch
runner](../batch/).)*

## Which channels each operation touches

Phasic treats no modality as privileged, so operations that only make sense for particular
signals scope themselves rather than assuming the whole recording is EEG. This is the single
most important thing to understand about processing here.

| Operation | Applies to |
|---|---|
| [ZapLine-plus](filters.md#zapline-plus-spatial-spectral-line-noise-removal) | **Good scalp EEG only** (`≥ 3` ch, offline; flagged bad channels excluded) |
| [ASR](asr.md) | **Good scalp EEG only** (flagged bad channels excluded) |
| [Bad-channel interpolation](bad-channels.md) | **Positioned scalp EEG only** (`compile_scoped` excludes non-EEG like `M1/M2` or retyped EOG/ECG) |
| [Montage / re-reference](montages.md) | **Scalp EEG** for CAR, Ref subtraction (may pick non-EEG ref sources), and CSD (`≥ 4` positioned); arbitrary channels for Bipolar |
| [ICA](ica.md) | **Scalp EEG only** (falls back to ExG only when `< 2` EEG; external EOG/ECG serve as classification references) |
| [Detrend](resampling.md) | Modality-scoped (`EEG` *(default)* \| `ExG` \| `All`, export-time, before filters) |
| [Filters](filters.md) | Modality-scoped (`EEG` *(default)* \| `ExG` \| `All`; auto-fallback to `All` when no EEG; Recipes add per-filter `EOG/EMG/ECG/Resp`) |
| [Resampling](resampling.md) | **All channel kinds** |
| [Normalization](resampling.md#normalization) | Modality-scoped (`ExG` *(default)* \| `EEG` \| `All`, protecting triggers; optional clamp, default `±16`) |

The distinction between *electrophysiological* and *scalp EEG* is deliberate and matters.

**Electrophysiological** covers EEG, EOG, EMG and ECG — anything measuring bioelectric
potential.

**Scalp EEG** is narrower. A recording containing an ECG lead but no EEG is
electrophysiological, yet has no scalp topography, so the scalp tools stay unavailable. A
polysomnography file of ECG, respiration, SpO2 and body position offers none of them — and
that is correct, not a failure to detect anything.

ASR is scoped tightest of all, to scalp EEG alone, because an ECG channel's QRS complexes
would corrupt the burst covariance it learns from. Non-EEG channels pass through untouched
rather than being cleaned badly.

## Gating of the EEG-specific analyses

The topomap, spectrum, ICA, and BCI panes are offered only when the recording contains at
least one **scalp EEG** channel. The check reads the recording's typed channel metadata
directly, so it is correct as soon as the file opens rather than waiting for any analysis to
warm up.

## Pages

- [Filters & ZapLine-plus](filters.md) — high-pass, low-pass, band-pass, notch, and ZapLine-plus
- [Montages](montages.md) — average reference, custom reference, bipolar derivations, and CSD
- [Bad channels](bad-channels.md) — PREP detection and spherical-spline interpolation
- [ASR](asr.md) — artifact subspace reconstruction (Euclidean & `rASR`)
- [ICA](ica.md) — FastICA & Extended Infomax with biophysical artifact classification
- [Detrend, resampling & normalization](resampling.md)
