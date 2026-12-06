---
title: Detrend, resampling and normalization
description: Export-time detrending, rational polyphase resampling, and scoped per-channel normalization.
---

# Detrend, resampling and normalization

```
Panel:      Tools ▸ Export prep
Requires:   (no feature flag)
Applies to: Detrend (EEG default | ExG | All); Resample (all channels); Normalize (ExG default | EEG | All)
```

These three stages prepare a recording for downstream analysis, archiving, or model inference
at export time: **Detrend** runs **before IIR filters**, while **Resampling** and
**Normalization** run **after** montage and filters.

## Detrend

Removes baseline DC offset or slow linear drift in `f64` before IIR filtering: **`Off`**
*(default)*, **`Mean`**, **`Median`**, or **`Linear`**, scoped by **`Scope`** (**`EEG`**
*(default)* | `ExG` | `All`).

## Resampling

Changes the sample rate of the recording (presets **`128 | 200 | 250 | 256 | 500 Hz`**, or
any rate in `1..=100,000 Hz`).

Phasic demeans each channel in `f64` (eliminating BioSemi-style DC edge ringing) and uses
**rational polyphase resampling** with a Kaiser-windowed sinc filter, mirroring
`scipy.signal.resample_poly`. Fractional `rec_dur × fs_out` rates use exact ~1 s BDF record
geometry, and processed/derived channels upgrade to full 24-bit BDF digital range.

The target rate is reduced to an integer ratio, the signal is upsampled by the numerator,
low-pass filtered to prevent aliasing, then decimated by the denominator.

**Downsampling is band-limited.** The low-pass stage removes content above the new Nyquist
frequency before decimation, so no aliasing is introduced. Content above that frequency is
gone — resampling is not reversible. If you pick a target rate above the recording's source
rate, **Export prep** shows an upsampling reminder noting that upsampling does not add
high-frequency detail.

**Resampling applies to every channel.** On a heterogeneous recording, remember that
[BDF and EDF](../formats/bdf-edf.md#heterogeneous-sample-rates) have already placed every
channel on a common master grid before this point.

## Normalization

Rescales each channel's amplitude. Used primarily to meet the input expectations of a model,
which typically expects standardised values rather than microvolts.

| Mode | Definition | Notes |
|---|---|---|
| **Off** | No change | The default |
| **Z-score** | `(x − mean) / standard deviation` | Per channel (`f64`, `NaN`/`Inf`-safe; safe on zero variance) |
| **Robust** | `(x − median) / IQR` | Per channel (`f64`, `NaN`/`Inf`-safe; equivalent to scikit-learn's `RobustScaler`) |

Normalization includes a **`Scope`** switch (**`ExG`** *(default, protecting `Status`/trigger
channels)* | `EEG` | `All`) and a selectable **`Clamp`** limit (**`Off` | `±5` | `±10` |
`±16`** *(default)* **| `±20`**).

**Choose robust when artifacts are present.** A single large transient inflates the standard
deviation and shrinks everything else; the median and interquartile range are barely affected
by it.

**Choose z-score when a model requires it.** Model contracts generally name the normalization
they were trained with, and matching it matters more than which is theoretically better —
feeding a model a differently-scaled input is a silent accuracy loss rather than an error.

When clamping is enabled (`±16` by default), extreme outliers cannot produce unbounded
normalized values; set **`Clamp`** to **`Off`** if you need strictly unclamped z-scores.

**Normalization destroys physical units.** A normalised channel is no longer in microvolts or
any other unit; the values are dimensionless. This is why it is applied at export rather than
to the display, where the amplitude scale needs to stay meaningful. Use the **Export…** button
at the bottom of **Export prep** to review the full pipeline summary and save.
