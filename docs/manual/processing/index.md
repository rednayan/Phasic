---
title: Processing
description: The operations applied over a recording, the order they run in, and which channels each one touches.
---

# Processing

Processing operations are [edits](../editing/) — reversible descriptions applied over an
untouched source, not changes to your data.

## Order

Operations are applied in a fixed order regardless of the order you added them:

```
raw → ASR → interpolation → montage → filters → ICA → resample → normalize → channel selection
```

## Which channels each operation touches

Phasic treats no modality as privileged, so operations that only make sense for particular
signals scope themselves rather than assuming the whole recording is EEG. This is the single
most important thing to understand about processing here.

| Operation | Applies to |
|---|---|
| [Filters](filters.md) | **All channel kinds** |
| [Resampling](resampling.md) | **All channel kinds** |
| [Normalization](resampling.md#normalization) | **All channel kinds** |
| [Montage / re-reference](montages.md) | Electrophysiological channels; average reference restricts to scalp-eligible channels |
| [Bad-channel interpolation](bad-channels.md) | Channels with scalp positions |
| [ICA](ica.md) | Electrophysiological channels |
| [ASR](asr.md) | **Scalp EEG only** |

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

The topomap, microvolt PSD and ICA are offered only when the recording contains at least one
**scalp EEG** channel. The check reads the recording's typed channel metadata directly, so it
is correct as soon as the file opens rather than waiting for any analysis to warm up.

## Pages

- [Filters](filters.md) — high-pass, low-pass, band-pass, notch
- [Montages](montages.md) — average reference, custom reference, bipolar derivations
- [Bad channels](bad-channels.md) — detection and spherical-spline interpolation
- [ASR](asr.md) — artifact subspace reconstruction
- [ICA](ica.md) — independent component analysis and artifact rejection
- [Resampling and normalization](resampling.md)
