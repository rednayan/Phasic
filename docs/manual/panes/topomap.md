---
title: Topomap pane
description: One value per channel, mapped onto the scalp in 2D or 3D.
---

# Topomap pane

```
Tab:        Topomap (or Topomap · <stem> when multiple recordings are open)
Opened by:  + View ▸ Topomap
Requires:   a scalp-EEG channel; no feature flag
Applies to: channels with scalp positions
```

Shows one number per channel — a voltage, an AC RMS amplitude, or a band power — as a smooth
field across the scalp, so spatial structure is visible at a glance.

**The 3D head is the default view** (interpolated with a **Perrin spherical spline**, `m = 4`,
50 Legendre terms, with smooth cranial scalp masking); the **2D disc** uses a smooth
concentric polar **Thin-Plate Spline (`Tps2D`)** mesh with EEGLAB/MNE **skirt geometry** for
sub-equatorial electrodes, 5 contour lines, and the **Inferno** sequential colormap.

## Controls

| Control | Options |
|---|---|
| **Show** | `Instant µV` (signed, diverging colours), `RMS` (mean-subtracted AC RMS), `Band power` |
| **Band** | δ 1–4, θ 4–8, α 8–13, β 13–30, γ 30–45 Hz. Band mode only |
| **Scale** | `µV RMS` *(default)*, `dB µV²`, `Rel %` (`100 · P_band / P_{1–45 Hz}`; CSD shows `µV/m²`). Band mode only |
| **Scope** | Whole recording / Current view. RMS and Band only |
| **Detrend** | `Instant µV` mode only (off by default): subtracts per-channel window mean to remove raw DC offsets; an amber banner warns when DC exceeds `1 mV` |
| **Labels** | Show or hide electrode labels on 2D & 3D (auto-on for `≤ 32` ch, auto-off for `> 32` ch; hovered/selected electrode is always labelled) |
| **2D / 3D** | Switch between 2D scalp disc and 3D head |

`Instant µV` displays the current sample timestamp (`t = X.XX s · hover plot to scrub` or
`· live`). Both 2D and 3D support **live hover readouts**; click an electrode to pin/select
it, or click empty space to clear.

### Navigation

**The 3D view** has an overlay with **Auto-rotate** and **Recenter**. Drag to orbit, scroll
to zoom.

**The 2D view has no overlay at all** — no fit, no zoom. Clicking selects an electrode and
nothing else.

## What it needs

**Scalp positions.** Each channel is resolved against the dataset's measured electrode
positions — from a BIDS `electrodes.tsv` (fitted with a closed-form 4×4 linear least-squares
sphere fit) — falling back to Phasic's symmetric spherical **10–10** standard table (95
entries including `T3/T4/T5/T6` aliases, `Nz`, and sub-equatorial `Iz/T9/T10/P9/P10/M1/M2/A1/A2`).
Channels that resolve to neither are counted and reported beneath the 2D map as *N channel(s)
without a standard position*.

If none resolve, the map is empty and says so.

**Band and RMS in whole-recording scope** use a dedicated background **Welch PSD** cache
(`doc.topo_psd`) computed from a bounded sample spread across the recording, decoupled from
the [Spectrum pane](spectrum.md) so switching the Spectrum pane to `Raw FFT` or `Multitaper`
never collides with or rebuilds the Topomap.

**`Instant µV`, and any Current-view scope, need a plot pane open** for the same recording.
See [the shared cache dependency](index.md#some-panes-need-a-plot-pane-open).

## States

| Message | Meaning |
|---|---|
| *Topomap is unavailable for a bipolar montage* | A bipolar channel is a difference between two points — an edge, not a location, so it cannot be placed on a scalp |
| *Measuring live band power…* | Live recording, waiting for the first spectral estimate |
| *Computing whole-recording map…* | Background PSD in progress |
| *No decoded data yet — open this file in a plot pane* | No plot pane for this recording |
| *Zoom in on the plot to compute band power* | The plot is zoomed out far enough that its cache holds an envelope, not true samples |
| *No channels with standard 10-20 positions* | Nothing could be placed |

## Differences between 2D and 3D

Both 2D and 3D views draw a matching vertical colour bar with adaptive ticks and support live
hover + click readouts. Remaining differences:

- **The 2D view reports unplaced channels; the 3D view does not**
- The 2D view has no navigation overlay; the 3D view has **Auto-rotate** and **Recenter**
- The 2D view overlays 5 iso-contour lines and sub-equatorial skirt geometry
