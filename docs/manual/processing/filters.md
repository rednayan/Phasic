---
title: Filters & ZapLine-plus
description: The filter chain, zero-phase vs. causal filtering, and ZapLine-plus spatial-spectral line-noise removal.
---

# Filters

```
Panel:      Tools ▸ Filters
Requires:   (no feature flag)
Applies to: all channel kinds
```

Filters are applied as an **ordered chain**. Each entry can be enabled or disabled
individually without losing its parameters, so you can compare with and without a stage
rather than deleting and retyping it.

An empty chain is not merely a no-op — it takes an untouched fast path, so an unfiltered
recording costs nothing to display.

## Kinds

| Kind | Parameters | Removes |
|---|---|---|
| **High-pass** | cutoff, order | Frequencies below the cutoff — drift and DC offset |
| **Low-pass** | cutoff, order | Frequencies above the cutoff — high-frequency noise |
| **Band-pass** | low, high, order | Everything outside the band. Applied as a high-pass then a low-pass |
| **Notch** | frequency, Q | A narrow band around the frequency — typically 50 or 60 Hz line noise. Higher Q is a narrower notch |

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

Filters run **after** the montage, so they act on derived channels rather than raw ones.
Filtering a bipolar derivation filters the difference signal.

They run **before** resampling and normalization, both of which happen at export.

Filters apply to every channel kind. A low-pass over a recording containing SpO2 filters the
SpO2 channel too — which is usually what you want, but is worth knowing when a chain was
designed with EEG in mind.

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
2. **Spatial separation (DSS):** Generalized eigenvalue decomposition (Denoising Source
   Separation) finds spatial components that carry disproportionately high energy in `X_n`
   relative to `X`. Only the narrow spatial subspace carrying line interference is projected
   out of `X_n`, and the cleaned residual is added back to `X_s`. Brain activity at 50/60 Hz
   whose scalp topography differs from the line noise is preserved.
3. **Adaptive chunking:** Mains coupling often drifts over long recordings as posture or
   electrode impedance changes. ZapLine-plus automatically partitions the recording into
   quasi-stationary chunks (crossfaded smoothly with cosine tapers), detects exact line peaks
   and harmonics, and chooses how many spatial components to remove per chunk.

### Scope and offline-only note

- **Scoped to scalp EEG** and requires at least **3 scalp-EEG channels** (spatial separation
  is meaningless on a single channel). Non-EEG channels pass through untouched.
- **Offline only:** ZapLine-plus runs in offline plots, analysis panes, exports, batch jobs,
  and recipes. Because its two-pass comb split and adaptive chunking require future samples,
  it is omitted on live LSL streams and [Live Replay](../live/index.md#live-replay) — add a
  causal **Notch** filter stage when cleaning live data.

## References

- **ZapLine:** de Cheveigné, A. (2020). ZapLine: A simple and effective method to remove power line artifacts. *NeuroImage*, 207, 116356.
- **ZapLine-plus:** Klug, M., & Kloosterman, N. A. (2022). Zapline-plus: A Zapline extension for automatic and adaptive removal of frequency-specific noise artifacts in M/EEG. *Human Brain Mapping*, 43(9), 2743–2758.
