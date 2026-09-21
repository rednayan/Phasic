---
title: Filters
description: The filter chain — kinds, parameters, and the difference between offline and live filtering.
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
