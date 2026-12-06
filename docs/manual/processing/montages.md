---
title: Montages and re-referencing
description: Average reference, custom reference, bipolar derivations, and Current Source Density (CSD).
---

# Montages and re-referencing

```
Panel:      Tools ▸ Montage
Requires:   (no feature flag)
Applies to: scalp EEG (CAR, Ref subtraction, CSD); arbitrary channels for Bipolar
```

A montage changes what each displayed channel *is* by recombining the recorded ones. EEG is
recorded against some reference, and which reference you use changes what the signal looks
like; re-referencing lets you choose after the fact.

**Channel-replacing montages** (non-empty **Bipolar**) own the displayed channel set,
determining which channels exist, their order, and their names. Channel-preserving montages
(**CAR**, **Ref**, **CSD**, and empty **Bipolar**) keep a 1-to-1 channel layout so your
`CHANNELS` hide/reorder/rename selections (such as hiding `Status`) still apply on top.

## Kinds

### Average reference

Subtracts the mean of the good scalp-EEG channels from each scalp-EEG channel — the common
average reference (CAR). Un-interpolatable flagged bad channels are excluded from the
average, and the drawer displays a summary card (`Common average across N scalp EEG channels`).

**The average is taken over scalp-eligible EEG channels only**, not over everything present.
In a recording combining EEG with ECG, EOG and respiration, the reference is the mean of the
EEG channels; the others neither contribute to it nor are re-referenced by it.

This is what makes CAR meaningful on a mixed recording. Averaging an ECG lead into an EEG
reference would inject cardiac activity into every EEG channel.

### Custom reference

Re-references **scalp EEG** channels to the mean of one or more channels you nominate — a
single mastoid, a linked-mastoid pair, or any other set (non-EEG channels pass through
untouched, while mastoids/EXG channels remain selectable as reference sources). Quick chips
offer **`M1 + M2`**, **`A1 + A2`**, **`Cz`**, **`Clear`**, and a **`Filter channels…`**
search box.

A channel referenced to itself becomes exactly flat, which is correct rather than a bug: its
own signal minus itself is zero. The channel is kept in the display so the montage's channel
count stays predictable.

Nominating no channels is the identity — nothing changes.

### Bipolar derivations

Each output channel is the difference between two recorded channels, as a chain of
derivations along the scalp. Common in clinical review, where a bipolar montage localises
activity by showing where a phase reversal occurs. An empty bipolar list passes through raw;
the picker deduplicates pairs, offers **`Clear all`**, and includes two clinical presets —
**`10-20 Double-banana`** and **`10-20 Transverse`** (ACNS 14-pair coronal chain) — with
clinical label normalization (`EEG Fp1-REF`, `F3-M2`, trailing `.` stripped, rejecting
already-bipolar labels like `FP1-F7`).

### Current Source Density (CSD / Surface Laplacian)

Transforms scalp potentials into **surface Laplacian** estimates (units: `µV/m²`)
using Perrin's spherical-spline method.

Because scalp EEG is blurred by volume conduction through the skull, a focal cortical dipole
spreads across many neighboring electrodes, and every electrode depends on the recording
reference. Taking the second spatial derivative over the scalp sphere:

- **Eliminates reference dependence** — the output is identical regardless of whether the
  recording originally used Cz, mastoids, or average reference.
- **Acts as a spatial high-pass filter** — broad, deeply conducted activity (and distant
  common noise) is attenuated while shallow, focal cortical sources stand out sharply.

Phasic computes the spherical-spline interpolation matrices `G` and `H` (**`Stiffness m`**
default `4`, range `2..=5`; **50 Legendre terms**; **`Smoothing λ²`** default `1e-5`, range
`1e-6..=1e-2`; **`Head radius`** default `9.5 cm`, range `5.0..=15.0 cm`; plus **`Reset
defaults`**) from the recording's 3D electrode positions on the scalp sphere and applies the
resulting linear spatial matrix at every time sample.

- **Scoped to scalp EEG:** requires at least **4 positioned scalp-EEG channels** (resolved
  from BIDS `electrodes.tsv` via a closed-form 4×4 linear least-squares sphere fit, or from
  the built-in 95-entry symmetric spherical **10–10** table). Non-EEG channels pass through
  untouched, while transformed scalp EEG isolates into its own `µV/m²` display group
  (promoting `≥ 1000` to `mV/m²/div`, stamped `uV/m2` on export). The drawer displays
  `{pos}/{total} EEG positioned → µV/m²` and warns when `< 19` electrodes are positioned.
- **Causal and zero-latency:** because CSD is a purely spatial linear transform, it runs
  identically on offline files, exports, live LSL streams, and [Live Replay](../live/index.md#live-replay).

## How a montage is resolved

A montage is stored as *intent* — "average reference", "referenced to these channels" — and
compiled against the recording's actual channels when it is applied. Consequences:

- **An out-of-range channel is ignored** rather than failing the montage
- **Repeated weights for the same source channel are merged**, and weights that come out at
  (or near) zero are dropped
- The same montage applies to a different recording with different channels, resolving
  against whatever is there

## Order

The montage runs **after** bad-channel interpolation and **before** filters.

Interpolation first means a montage references repaired channels rather than broken ones —
a bad channel included in an average reference would otherwise contaminate every channel.

Filters afterwards means filtering acts on the derived signal.

## References

- **Spherical-spline Surface Laplacian (CSD):** Perrin, F., Pernier, J., Bertrand, O., & Echallier, J. F. (1989). Spherical splines for scalp potential and current density mapping. *Electroencephalography and Clinical Neurophysiology*, 72(2), 184–187.
- **Corrigenda:** Perrin, F., Pernier, J., Bertrand, O., & Echallier, J. F. (1990). Corrigenda EEG 02274. *Electroencephalography and Clinical Neurophysiology*, 76(6), 565.
- **CSD Toolbox & Practical Reference:** Kayser, J., & Tenke, C. E. (2006). Principal components analysis of Laplacian waveforms as a generic method for identifying ERP generator patterns: I. Evaluation with auditory oddball tasks. *Clinical Neurophysiology*, 117(2), 348–368.
