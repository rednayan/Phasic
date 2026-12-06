---
title: Filters & ZapLine-plus
description: The filter chain, zero-phase vs. causal filtering, and ZapLine-plus spatial-spectral line-noise removal.
---

# Filters

```
Panel:      Tools ▸ Filters
Requires:   (no feature flag)
Applies to: modality-scoped (`EEG` default | `ExG` | `All`; auto-falls back to `All` when no EEG exists)
```

Filters are applied as an **ordered chain**. Each entry can be enabled or disabled
individually without losing its parameters, so you can compare with and without a stage
rather than deleting and retyping it. The drawer provides 1-click presets (**`EEG 0.5–40`**,
**`ERP 0.1–30`**, **`MI 8–30`**, **`P300 0.5–15`**) paired with a **`50 Hz | 60 Hz`** mains
toggle (auto-synced from BIDS `PowerLineFrequency`), logarithmic frequency/Q sliders, a
**`+ Harmonics`** button in the Notch editor (`2f₀, 3f₀, … < 0.95·Nyquist`), and a live
**Bode magnitude response plot** (`dB` vs log `Hz`, `-6 dB` zero-phase / `-3 dB` causal line,
with hover readout).

An empty chain is not merely a no-op — it takes an untouched fast path, so an unfiltered
recording costs nothing to display.

## Kinds

| Kind | Parameters | Removes |
|---|---|---|
| **High-pass** | cutoff, order (`2, 4, 6, 8`) | Frequencies below the cutoff — drift and DC offset |
| **Low-pass** | cutoff, order (`2, 4, 6, 8`) | Frequencies above the cutoff — high-frequency noise |
| **Band-pass** | low, high, order (`2, 4, 6, 8`) | Exact bilinear-transformed Butterworth band-pass SOS (matching `scipy.signal.butter`) |
| **Notch** | frequency, Q | Exact Orfanidis / `scipy.signal.iirnotch` narrow band around 50/60 Hz mains (+ `+ Harmonics`) |

Zero-phase offline filtering uses exact pole-radius `-80 dB` settling warmup (capped at
`30 s`) so edge transients stay suppressed.

## Zero-phase on a file, causal on a live stream

This distinction matters if you compare a live view against the same data after recording.

**Offline recordings are filtered zero-phase.** The filter runs forward and then backward
over the signal, so the phase shifts of the two passes cancel exactly and no feature is moved
in time. A spike stays where it happened.

This is only possible with the whole signal available, because the backward pass reads
samples that, live, have not arrived yet.

**Live streams are filtered causally** — a single forward pass, which introduces the phase
delay inherent to the filter. The same coefficients are used; only the number of passes
differs.

A consequence worth remembering: a feature's apparent timing can differ slightly between the
live view and the recorded file. The recorded file is the more accurate of the two.

## Filters and other operations

Filters run **after** interpolation, montage, ICA, and export-time **Detrend**, so they act
on derived channels rather than raw ones. Filtering a bipolar derivation filters the
difference signal. **ZapLine-plus** runs earlier in the chain — below interpolation/montage
and **before ASR** when both are enabled (excluding flagged bad channels).

They run **before** resampling and normalization, both of which happen at export.

On mixed-modality recordings, a **`Scope`** switch (`EEG` *(default)* | `ExG` | `All`)
leaves non-EEG channels such as Resp, SpO₂, ECG, IMU, and triggers untouched unless you
widen it. ([Recipes](../panes/recipe.md) also support per-filter `EOG | EMG | ECG | Resp`
scopes.)

## ZapLine-plus (spatial-spectral line-noise removal)

A conventional **Notch** filter removes 50 or 60 Hz mains interference by carving a hole out
of the power spectrum on each channel independently. That removes genuine neural gamma
activity at the line frequency and can introduce ringing around sharp transients.

**ZapLine-plus** (`Tools ▸ Filters ▸ ZapLine-plus`) removes power-line artifacts without a
spectral notch by exploiting both **frequency** and **spatial** structure across scalp EEG
channels:

1. **Spectral split:** A two-pass fractional-period comb filter separates the multichannel
   recording into a smooth spectral component `X_s` (free of the line frequency and its
   harmonics) and a line-frequency residual `X_n = X − X_s`.
2. **Spatial separation (PCA-whitened DSS):** Rank-truncating PCA whitening (`λ > 1e-10 ·
   λ_max`) followed by Denoising Source Separation finds spatial components carrying
   disproportionately high energy in `X_n` relative to `X`, gated by a pre-clean log-PSD
   presence check, fine-peak tracking (`±0.4 Hz`), and spectral verification (`> 2.5 dB`
   step-up / `< −1.5 dB` step-back). Only the narrow spatial subspace carrying line
   interference is projected out of `X_n`, preserving neural 50/60 Hz gamma activity.
3. **Adaptive chunking & diagnostics:** Toggle **`Adaptive`** (`30 s` cosine-crossfaded
   chunks) and **`Remove`** (`Auto (spectral)` | `1` / `2` / `3` / `4` / `6 comp`). The card
   reports before/after dB attenuation (`{hz} Hz: {before} → {after} dB ({delta} dB) · {max}
   comp · {chunks}` or *"No X Hz line peak detected — signal unchanged"*), surfaces a 1-click
   **`Switch to {alt} Hz`** warning if the opposite mains peak is stronger, and warns if an
   IIR **Notch** overlaps ZapLine with a 1-click **`Disable notch`** action.

### Scope and offline-only note

- **Scoped to good scalp EEG** (`≥ 3` scalp-EEG channels; flagged bad channels and non-EEG
  channels pass through untouched).
- **Offline only:** ZapLine-plus runs in offline plots, analysis panes, exports, batch jobs,
  and recipes. Because its two-pass comb split and adaptive chunking require future samples,
  it is omitted on live LSL streams and [Live Replay](../live/index.md#live-replay) — add a
  causal **Notch** filter stage when cleaning live data.

## References

- **ZapLine:** de Cheveigné, A. (2020). ZapLine: A simple and effective method to remove power line artifacts. *NeuroImage*, 207, 116356.
- **ZapLine-plus:** Klug, M., & Kloosterman, N. A. (2022). Zapline-plus: A Zapline extension for automatic and adaptive removal of frequency-specific noise artifacts in M/EEG. *Human Brain Mapping*, 43(9), 2743–2758.
