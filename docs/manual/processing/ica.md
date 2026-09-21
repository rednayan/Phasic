---
title: ICA
description: Independent component analysis and artifact rejection.
---

# ICA — Independent Component Analysis

```
Pane:       ICA
Panel:      Tools ▸ ICA
Requires:   (no feature flag)
Applies to: electrophysiological channels
```

ICA separates the recording into components that are statistically independent of one
another. Artifacts with a consistent spatial signature — eye blinks, cardiac activity,
single-electrode noise — tend to concentrate into a few components, which can then be removed
while everything else is kept.

Phasic uses **FastICA**.

## Fitting and rejecting

ICA is a two-step operation:

**Fitting** computes the decomposition. This is the expensive step and runs in the background.

**Rejection** selects which components to remove. This is the part stored as an edit, so
changing your mind about a component is instant — the decomposition is not recomputed.

The cleaned signal is the original with the rejected components' contributions subtracted.

## Scope

ICA decomposes **electrophysiological** channels — EEG, EOG, EMG and ECG. This is broader
than [ASR](asr.md), which is restricted to scalp EEG.

Including EOG and ECG is deliberate and useful: those channels give ICA a clear view of
blink and cardiac activity, which makes the corresponding artifact components easier to
identify and separate.

Non-electrophysiological channels — respiration, SpO2, accelerometer, temperature — are not
decomposed.

A channel derived by a montage counts as electrophysiological when the channel it mostly
comes from is.

## Like a montage, it owns the channel set

ICA cleaning is fitted on, and composed over, the displayed channels, so while it is active it
determines the displayed channel set — as a montage does.

It is nonetheless channel-preserving in effect: cleaning changes samples, not which channels
exist.

## Things to know

**ICA needs enough data.** The decomposition estimates a full channel-by-channel mixing
matrix; a short recording or one with few channels gives an unstable result.

**Component identification is yours.** Phasic shows each component's scalp map and time
course. It does not automatically classify components as artifacts — that judgement stays
with you.

**Rejecting components removes real signal too.** A component is rarely purely artifact. Every
rejection is a trade, and rejecting many components can flatten the recording considerably.
