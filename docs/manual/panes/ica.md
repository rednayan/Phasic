---
title: ICA pane
description: Independent components, their scalp maps, and artifact rejection.
---

# ICA pane

```
Tab:        ICA (or ICA · <stem> when multiple recordings are open)
Opened by:  + View ▸ ICA
Requires:   a scalp-EEG channel; no feature flag
Applies to: scalp EEG channels (external EOG/ECG serve as artifact classification references)
```

Shows the recording decomposed into independent components — a grid of scalp maps with
biophysical artifact classification pills — and lets you reject the ones that are artifacts.

Components are sorted descending by scalp variance explained, and **IC0** is selected
automatically on open so its **3-part detail strip** (enlarged `64×64` scalp map with ears +
nose, centered **Activation** time course, and multi-window **Welch PSD**) populates
immediately.

## Controls

| Control | Action |
|---|---|
| **Method** | Switch between **`FastICA`** *(default)* and **`Ext. Infomax`** (Lee et al. 1999) |
| **Components** | PCA subspace cap (`15 / 20 / 30 / 40 / All`, defaulting to `20 (PCA)` on `> 15`-ch recordings; static chip on `≤ 15` ch) |
| Header badges | Shows PCA rank & `% var`, **`1 Hz HP fit`** (when active filters lack `≥ 0.8 Hz` HP/BP), convergence (`N iter` / `max iter`), and inline **`Refitting…`** spinner |
| **Rejected** pill, **Auto-flag (N)** & **Clear all** | Shows rejected count + `%` scalp variance; **Auto-flag** marks all classified artifact components (`Eye`, `Heart`, `Muscle`, `Line`, `Noise`); **Clear all** unrejects everything |
| Component card | Click to select; displays variance `%` and biophysical category pill (**`Eye`**, **`Heart`**, **`Muscle`**, **`Line`**, **`Noise`**, **`Brain`**) with rationale tooltip |
| **Reject / Keep IC{c}** | Toggle rejection from the card or detail header |
| **PSD `0–60 Hz \| Full`** | Switch the component spectrum between the `0–60 Hz` EEG band and full Nyquist |

With the pointer over the ICA pane, press **`←` / `→`** to step through components and **`R`**
to toggle reject/keep.

Rejected components are tinted; the selected one is highlighted with an accent frame.

**Rejection is a single undoable edit.** Rejecting a component cleans the signal everywhere
at once — plot, spectrum, export — and undo restores it.

Because rejection is stored separately from the decomposition, **changing your mind is
instant**. The fit is not recomputed.

## Navigation

**This pane has no navigation buttons**, unlike the Spectrum, Spectrogram and ERP panes.

The two detail charts still respond to the usual mouse gestures — drag to pan, scroll to
zoom, double-click to reset — the button cluster is simply absent. The component grid is a
plain scrolling list.

## How the decomposition is computed

**FastICA** or **Extended Infomax** (`max_iter = 200`, `tol = 1e-4`), fitted in the background
with canonical rank-truncating PCA whitening (`d > 1e-7 · d_max`) and positive-peak map
orientation over up to **`90 s`** of spread **`30 s`** windows (up to **`24,000`** samples;
`20 s` centered activation preview and multi-window averaged Welch PSDs). Whenever active
filters lack `≥ 0.8 Hz` high-pass/band-pass filtering, an internal `1.0 Hz` zero-phase
Butterworth high-pass filter (Winkler et al. 2015) is applied to the fit copy without altering
your filter chain.

**The fit is scoped strictly to scalp EEG (`ChannelKind::Eeg`)** (falling back to all
electrophysiological channels only when `< 2` scalp EEG channels exist). External **EOG and
ECG** channels stay out of the mixing matrix and are passed to the biophysical classifier as
reference channels (e.g. `EOG |r| = 0.77`), while respiration, SpO₂, and motion channels pass
through untouched.

## States

| Message | Meaning |
|---|---|
| *Computing ICA…* | The fit is running |
| *ICA could not decompose this data (needs at least two channels)* | Too few channels |

**A component whose channels have no scalp positions draws as an empty circle with no
explanation** — quieter than the [Topomap](topomap.md), which states the problem. When
positioned and unpositioned channels are mixed, map color limits scale strictly across
positioned scalp markers so valid topographies stay crisp.

## Gating

The pane requires a scalp EEG channel to open and fits scalp EEG channels directly, while
scalp maps require 3D electrode positions (from standard 10–10 names or `electrodes.tsv`). An
EEG recording with non-standard channel names can therefore open the pane and show empty maps.
