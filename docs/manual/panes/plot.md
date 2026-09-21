---
title: Plot pane
description: The signal itself — traces, navigation, annotations and the live control bar.
---

# Plot pane

```
Tab:        the file name (● when edited)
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

- **Annotations** as markers and spans
- **Crop regions**
- **The ASR calibration band**
- **Model predictions** as bars, with a probability lane for detector models
- **A ghost trace** showing the signal before processing
- **A scale bar** captioned in the group's own unit
- **Per-group scale captions** for mixed-modality recordings, beside their own rows
- **Per-channel signal-quality dots** on live views

For a recording combining modalities, each group is drawn on its own scale with its own unit
and its own trace colouring, rather than forcing everything onto one amplitude axis.

## Navigation

The floating overlay appears **only once data has been decoded**:

| Button | Action |
|---|---|
| **Fit** | Show the whole recording |
| **Zoom in / out** | Time axis, around the centre |
| **Pan left / right** | By a quarter of the visible window |
| **− / +** | Step the displayed scale along a 1/2/5 ladder |
| **Channel up / down** | Only when channels overflow the pane |

Mouse: drag to pan, scroll to zoom at the cursor, **Shift + scroll** for amplitude.

**Any manual navigation turns live-follow off.** The scale buttons also turn off automatic
scaling.

## Editing modes

The mode is **global** — it applies to every plot pane at once.

| Mode | Drag | Click |
|---|---|---|
| **Normal** | Pan | — |
| **Annotate** | Create a span | Select a nearby marker, or add one |
| **Crop** | Select a region to keep | — |

In Annotate mode, `Delete` removes the selected annotation.

## Live recordings

A live recording gets a control bar above the plot:

| Control | Purpose |
|---|---|
| **● LIVE** | Running sample count and duration |
| **Throughput** | Measured rate, **reddened when it drifts more than 10% from nominal** |
| **Lost samples** | Hidden when zero |
| **Signal quality** | `· N poor`, with per-channel reasons on hover |
| **Follow** | Pin to the live edge. Any pan or zoom pauses it |
| **Trail** | Phosphor persistence — off, subtle or dramatic |
| **Link** | Synchronise pan and zoom with the session's other panes |
| **Auto scale** | |
| **ASR** | Toggle, with a σ cutoff and calibrate/recalibrate |
| **Audio** | Level meter with clip indicator, play/mute, volume — **only in `audio` builds** |
| **Stop** | Stop this stream. **Stop session** appears for multi-stream sessions |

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
| *Open a .bdf or .xdf file to get started.* | Idle |

Two progress popups can appear over a live plot without blocking it — ASR computation with a
real percentage, and live-ASR model fitting. **The trace stays interactive underneath both.**
