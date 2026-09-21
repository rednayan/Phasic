---
title: ICA pane
description: Independent components, their scalp maps, and artifact rejection.
---

# ICA pane

```
Tab:        ⧉ file name
Opened by:  + View ▸ ICA
Requires:   a scalp-EEG channel; no feature flag
Applies to: electrophysiological channels
```

Shows the recording decomposed into independent components — a grid of scalp maps — and lets
you reject the ones that are artifacts.

Selecting a component shows its **time course and spectrum** side by side, headed with the
percentage of scalp variance it accounts for.

## Controls

| Control | Action |
|---|---|
| Component map | Click to select |
| **✕** on a component | Reject it — remove it from the signal |
| **Clear** | Unreject everything. Disabled when nothing is rejected |

Rejected components are tinted; the selected one is ringed.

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

FastICA, fitted in the background on a **bounded sample** — a few windows spread across the
recording rather than the whole file. Activation previews and per-component spectra are
computed at the same time, so the pane itself only draws.

**The fit is scoped to electrophysiological channels** — EEG, EOG, EMG and ECG. Respiration,
SpO2, position and motion channels are excluded from the decomposition and pass through
cleaning untouched.

Including EOG and ECG is deliberate: they give the decomposition a clear view of blink and
cardiac activity, which makes those components easier to identify.

## States

| Message | Meaning |
|---|---|
| *Computing ICA…* | The fit is running |
| *ICA could not decompose this data (needs at least two channels)* | Too few channels |
| *Select a component to see its time course and spectrum* | Nothing selected |

**A component whose channels have no scalp positions draws as an empty circle with no
explanation** — quieter than the [Topomap](topomap.md), which states the problem. An empty
grid of circles usually means missing positions rather than a failed decomposition.

## Gating

The pane requires the recording to contain a scalp EEG channel to open — but it fits
*electrophysiological* channels, a wider set, and its maps need *scalp positions*, a narrower
condition. These three notions do not coincide, which is why an EEG recording with
non-standard channel names can open the pane and then show empty maps.
