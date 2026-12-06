---
title: ICA
description: Independent component analysis and artifact rejection.
---

# ICA — Independent Component Analysis

```
Opened by:  + View ▸ ICA (pane only)
Requires:   a scalp-EEG channel; no feature flag
Applies to: scalp EEG channels (external EOG/ECG serve as classification references)
```

ICA separates the recording into components that are statistically independent of one
another. Artifacts with a consistent spatial signature — eye blinks, cardiac activity,
single-electrode noise, muscle bursts — tend to concentrate into a few components, which can
then be removed while everything else is kept.

Phasic supports both **FastICA** *(default)* and **Extended Infomax** (Lee, Girolami &
Sejnowski, 1999) via the **`Method`** toggle, with canonical rank-truncating PCA whitening
(`d > 1e-7 · d_max`), optional PCA subspace capping (`15 / 20 / 30 / 40 / All`, defaulting to
`20 (PCA)` on `> 15` ch), an automatic internal **`1 Hz` zero-phase HP** fit copy (Winkler et
al., 2015) when active filters lack `≥ 0.8 Hz` HP/BP, and a `90 s` (`30 s` windows, `24,000`
samples) fit budget.

## Fitting, classification, and rejecting

ICA is a two-step operation:

**Fitting** computes the decomposition in the background (with cooperative cancellation),
sorts components descending by scalp variance explained (`IC0` auto-selected), orients maps
positive-peak, and runs a canonical **biophysical artifact classifier** tagging every
component as **`Eye`**, **`Heart`**, **`Muscle`**, **`Line`**, **`Noise`**, or **`Brain`**
(hover for quantitative rationale).

**Rejection** selects which components to remove — either individually (click or press `←`/`→`
and `R` over the ICA pane) or via one-click **`Auto-flag (N)`**. Rejection is stored as an
undoable edit separately from the fit, so changing your mind is instant.

The cleaned signal is the original with the rejected components' contributions subtracted.

## Scope

ICA decomposes **scalp EEG (`ChannelKind::Eeg`)** channels strictly (falling back to all
electrophysiological channels only when `< 2` scalp EEG channels exist).

External **EOG and ECG** channels stay outside the mixing matrix and are passed to the
biophysical classifier as auxiliary reference channels (e.g. `EOG |r|`), while respiration,
SpO₂, accelerometer, and temperature channels pass through untouched.

## Like a montage, it owns the channel set

ICA cleaning is fitted on, and composed over, the displayed channels (`IcaSpec::is_active_for`
gates it cleanly if the display channel set later changes), so while active it preserves the
same channel layout while cleaning sample values.

## Things to know

**ICA needs enough data.** The decomposition estimates a full channel-by-channel mixing
matrix; a short recording or one with few channels gives an unstable result.

**You stay in control of rejection.** **`Auto-flag (N)`** gives a fast starting point based on
spatial topography, spectral slope, kurtosis, and EOG/ECG correlation, and the 3-part detail
strip (64×64 smooth `Tps2D` map, centered activation, and Welch PSD `0–60 Hz | Full`) lets
you inspect and override any component before keeping or rejecting it.

**Rejecting components removes real signal too.** A component is rarely purely artifact. Every
rejection is a trade, and rejecting many components can flatten the recording considerably.
