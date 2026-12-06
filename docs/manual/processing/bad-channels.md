---
title: Bad channels
description: Detecting unusable channels and reconstructing them from their neighbours.
---

# Bad channels

```
Panel:      Tools ▸ Bad channels
Requires:   (no feature flag)
Applies to: scalp EEG channels (spline basis restricted to positioned scalp EEG, ≥ 3 good channels)
```

A channel may be unusable — a disconnected electrode, one with failing contact, one saturated
by an artifact. Phasic can flag these (and auto-seed baseline bad channels from BIDS
`_channels.tsv` `status = bad`) and reconstruct them from the surrounding electrodes.

**Interpolation is transparent to the channel set.** The channel count, order and names are
unchanged; only the samples of the flagged channels differ. Flagged bad channels are also
excluded from **ZapLine-plus** and **ASR** (and unpositioned bad channels are excluded from
**CAR**).

## Detection

Detection runs on true-raw sampled windows with internal `1 Hz` zero-phase HP detrending
using PREP-style robust statistics (Bigdely-Shamlo et al., 2015) over **scalp EEG** only:

| Criterion | Meaning (default threshold) |
|---|---|
| **Flat** | Spread far below the array median (`σ < 0.01 µV` or `< 5%` median) — dead, railed, or disconnected |
| **Noisy** | High-amplitude outlier (`> 5×` median or robust deviation `z > 5.0` with `2.5×` floor) |
| **Line noise** | Per-window Welch `±1 Hz` mains power fraction `> 40%` |
| **HF noise** | High-frequency (`≥ 45 Hz` excl. mains vs `1–45 Hz`) noise ratio & z-score |
| **Uncorrelated** | 1-s windowed max `|r| < 0.4` with 4 nearest neighbors in `> 40%` of windows |

The drawer shows a summary card (`N EEG · S suggested · I interpolated`), **`Auto-detect`**,
**`Clear`**, **`Flagged only`** chip, **`Filter channels…`** search, per-row hover tooltips
(`σ`, `z-dev`, `line %`, `HF`, `1s neighbor r`), **`interp` / `no pos`** badges, and a
separated **`Non-EEG (excluded from auto-QC)`** list. On the main plot gutter, interpolated
channels display an **amber** dot and flagged un-interpolated channels display a **red** dot.
([Recipes](../panes/recipe.md) support tunable thresholds and `Interpolate | Flag only | Drop`
modes.)

## Interpolation

A flagged channel is replaced by a **spherical-spline interpolation** of the good positioned
scalp-EEG channels (`m = 4`, **50 Legendre terms**, ridge `1e-5`, matching MNE `_calc_g`;
Perrin et al., 1989). `compile_scoped` ensures positioned non-EEG electrodes (`M1/M2/A1/A2` or
retyped EOG/ECG) never enter the scalp-EEG spline basis.

The interpolated value is a smooth function over the sphere fitted to the good electrodes.
Because the fit is linear in the data, it reduces to a fixed weighted sum of the good
channels, which is why interpolation composes with montages rather than fighting them.

## Requirements and limits

**Interpolation needs electrode positions.** A channel whose name matches no known position,
and which has no position from a BIDS `electrodes.tsv` sidecar, cannot be interpolated —
there is no geometry to interpolate from.

**Interpolation invents nothing.** A reconstructed channel contains a smooth estimate from
its neighbours, not recovered data. If an electrode recorded nothing useful, its
interpolation carries no information that was not already in the surrounding channels. Treat
a reconstructed channel as what it is: a plausible fill, not a measurement.

**Interpolating many neighbouring channels degrades quickly.** With a whole region flagged,
there are no nearby good electrodes for the fit to use.
