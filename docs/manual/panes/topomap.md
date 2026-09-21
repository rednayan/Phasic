---
title: Topomap pane
description: One value per channel, mapped onto the scalp in 2D or 3D.
---

# Topomap pane

```
Tab:        ◐ file name
Opened by:  + View ▸ Topomap
Requires:   a scalp-EEG channel; no feature flag
Applies to: channels with scalp positions
```

Shows one number per channel — a voltage, an RMS amplitude, a band power — as a field across
the scalp, so spatial structure is visible at a glance.

**The 3D head is the default view**; a 2D disc is available.

## Controls

| Control | Options |
|---|---|
| **Show** | `Instant µV` (signed, diverging colours), `RMS`, `Band power` |
| **Band** | δ 1–4, θ 4–8, α 8–13, β 13–30, γ 30–45 Hz. Band mode only |
| **Scope** | Whole recording / Current view. RMS and Band only |
| **2D / 3D** | |

`Instant µV` has no scope control because an instantaneous voltage is always a snapshot at
the cursor.

Click an electrode to select it and read its value; click empty space to clear.

### Navigation

**The 3D view** has an overlay with **Auto-rotate** and **Recenter**. Drag to orbit, scroll
to zoom.

**The 2D view has no overlay at all** — no fit, no zoom. Clicking selects an electrode and
nothing else.

## What it needs

**Scalp positions.** Each channel is resolved against the dataset's measured electrode
positions — from a BIDS `electrodes.tsv` — falling back to the idealised 10-20 layout.
Channels that resolve to neither are counted and reported beneath the map as *N channel(s)
without a standard position*.

If none resolve, the map is empty and says so.

**Band and RMS in whole-recording scope** use a background Welch PSD, computed from a
bounded sample spread across the recording rather than by decoding all of it. This is the
same computation the [Spectrum pane](spectrum.md) uses, so the two always agree.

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

Worth knowing, since the toggle is not purely cosmetic:

- **The 2D view draws a colour bar; the 3D view does not**
- **The 2D view reports unplaced channels; the 3D view does not**
- The 2D view has no navigation overlay; the 3D view has auto-rotate and recenter

For reading values quantitatively, the 2D view carries more information.
