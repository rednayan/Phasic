---
title: Plot pane
description: The signal itself — traces, navigation, annotations and the live control bar.
---

# Plot pane

```
Tab:        the file name (* when edited)
Opened by:  opening a recording, or Files ▸ open in a new pane
Requires:   (no feature flag)
Applies to: all channel kinds
```

The base view, and the only one that is never gated on the recording's content. It shows the
signal as stacked traces with a channel gutter, a time axis and scrollbars.

A recording can have **several plot panes**, each with its own viewport — useful for watching
two parts of a long recording at once. Use **open in a new pane** in the inspector's Files
list; clicking a file normally focuses the existing pane instead.

## What is drawn

Beyond the traces themselves:

- **Annotations** as markers and spans (with `BAD` / `BAD_*` spans shaded in semantic red across the trace area)
- **Crop regions**
- **The ASR calibration band** (labelled **`ASR REF`** for manual reference windows)
- **Live BCI overlay bands** (`CAPTURING · <class>`, `CAL · <class>`, `DECODE · <class> <pct>%`) while the live Riemannian Decoder is active
- **Model predictions** as class bars or a thresholded probability lane highlighting above-threshold peaks (toggled from the Inference pane's **Hide lane / Show lane** button)
- **A ghost trace** showing the signal before processing
- **A scale bar** captioned in the group's own unit (including `µV/m²` / `mV/m²` under CSD)
- **Per-group scale captions** for mixed-modality recordings, beside their own rows
- **Bad-channel gutter dots** on offline non-bipolar views (amber = spline-interpolated, red = flagged un-interpolated) and **per-channel signal-quality dots** on live views

For a recording combining modalities, each group is drawn on its own scale with its own unit
and its own trace colouring, rather than forcing everything onto one amplitude axis.

## Navigation

Every plot opens showing **all available channels up to 64** simultaneously (adapting label
size, dividers, and trace stroke thickness for dense 32–64 channel views).

The floating overlay appears **only once data has been decoded**:

| Button | Action |
|---|---|
| **Fit** | Show the whole recording |
| **Zoom in / out** | Time axis, around the centre |
| **Pan left / right** | By a quarter of the visible window |
| **− / +** | Step the displayed scale along a 1/2/5 ladder |
| **`{N} ch`** | Choose visible channels per page (`8 / 16 / 32 / All`, capped at 64; shown when `> 8` ch) |
| **Channel up / down (`^` / `v`)** | Step by 1 channel (`Shift + click` for a full page); hidden when all channels fit |
| **PNG / SVG** | Export the current plot view as raster PNG or vector SVG |

Mouse & keyboard: drag to pan, scroll to zoom at the cursor, **Shift + scroll** for amplitude,
**Alt + scroll** (or scroll over the channel labels / scrollbar) to pan channels, click the
right scrollbar track to jump, and use **`← / →`** (`Shift` for full page), **`↑ / ↓`** /
**`PageUp` / `PageDown`**, **`Home` / `End`**, **`+ / −`**, **`[ / ]`** (prev/next
annotation), **`A` / `C` / `M` / `1–9`**, **`Delete` / `Backspace`**, **`Esc`**, and **`?` /
`F1`** (shortcuts cheat-sheet). See [Keyboard shortcuts](../interface/shortcuts.md).

**Panning pauses live-follow**, while **zooming keeps `Follow` active** and steps cleanly
along the discrete live window widths (`1`–`60 s`, default `6 s`). The scale buttons turn off
automatic scaling.

## Editing modes

The mode is **global** — it applies to every plot pane at once. In **Annotate** and **Crop**
modes, **middle-drag** or **`Shift` + primary-drag** pans the plot without leaving edit mode.

| Mode | Drag | Click |
|---|---|---|
| **Normal** | Pan | Click an annotation in the top ribbon to select it (hover shows tooltip chips for narrow/dense labels) |
| **Annotate** | Create a span (`≥ 4 px`), move an existing marker/span, or drag start/end handles to resize with live duration preview | Select a nearby marker, or add one |
| **Crop** | Select a region to keep | — |

Press **`Delete`** or **`Backspace`** to remove the selected annotation (in Annotate mode or
with the Annotations panel open) or selected crop region (in Crop mode or with Crop regions
open).

## Live recordings

A live LSL stream or [Live Replay](../live/#live-replay) gets a control bar above the plot
(Replay swaps `● LIVE` + `Stream` + `Disconnect` for **`REPLAY`**, Play/Pause, speed
`0.25×`–`4×`, Loop, seek bar, `cur / total`, and **`Stop replay`**):

| Control | Purpose |
|---|---|
| **● LIVE** | Solid red live indicator and elapsed duration (`H:MM:SS` for `≥ 1 hr`; total sample count on hover) |
| **Stream** | Measured delivered (`n − lost`) rate, transport (`SHM` / `UDP` / `TCP`), `ENC` badge, `{N} recovered`, and link health (**warned** if rate drifts > 10% or samples drop) |
| **Electrodes** | Passive signal quality scoped to **scalp EEG** (Hann-windowed Goertzel excluding packet gaps; per-channel reasons and `meta/1` impedance on hover) |
| **Meta (N)** | Shown when in-band `meta/1` live metadata is present |
| **Follow** | Pin to the live edge. Panning pauses it; zooming keeps it active |
| **`↔ {W} s`** | Live time window width (`1, 2, 3, 4, 6, 8, 10, 15, 20, 30, 45, 60 s`, default `6 s`) |
| **`☰ {N} ch`** | Visible channels per page (`8 / 16 / 32 / All` up to 64; shown when `> 8` ch) |
| **Filter** | One-click causal EEG viewing filter (`0.5–40 Hz` + mains notch); raw samples are still recorded to XDF |
| **Reset view** | Shown only when drifted from default live follow/window/scale |
| **Trail** | Phosphor persistence — off, subtle or dramatic |
| **Link** | Synchronise pan and zoom with other panes of a multi-stream session (hidden on single-stream sessions) |
| **Fit / Auto** | One-shot vertical fit or spike-resistant continuous auto-scale |
| **ASR** | Toggle online artifact cleaning (`20.0 σ` default, `3.0–50.0 σ`), Euclidean / `rASR` switch, and calibrate/recalibrate (`(rec ≥15s)`, caches trailing `≤ 120 s` across ring rollover) |
| **Audio** | Level meter with clip indicator, play/mute, volume — **only in `audio` builds** |
| **Record / Stop rec** | Start or finalize an explicit XDF recording (spools manual annotations into a late-declared `PhasicMarkers` stream on stop) |
| **BCI** | Open or focus the split [BCI pane](bci.md) |
| **Disconnect** | Disconnect this stream (**Disconnect all** appears for multi-stream sessions) |

Measured throughput is worth watching: a rate drifting from nominal usually means the source
is struggling, and the reddening is the earliest warning you get.

A finished session's panes show a simpler bar with a **SESSION** badge, the stream's offset
on the shared clock, and **Link**.

## States

| Shown | When |
|---|---|
| `Error: …` | The recording failed to load |
| The plot | Data decoded |
| *Waiting for stream…* | Live, nothing received yet |
| *Loading* | A load is in flight |
| *Open a .bdf, .edf, .xdf, or .vhdr file to get started.* | Idle |

Non-blocking background progress popups can appear over a plot while computing **ASR /
ZapLine-plus** (with `%`), **live-ASR model fitting**, **bad-channel detection**, or
**Auto-ICA**. **The trace stays interactive underneath.**
