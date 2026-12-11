---
title: Panes
description: The twelve pane types, how they are opened and arranged, and what each one needs before it can show anything.
---

# Panes

The central area is a tiling workspace. Each tile is a **pane**, and every pane except
**Recipe**, **Script**, **Model Library** (`Models`), and **Batch Inference** (`Batch`)
targets one open recording (those four also work standalone with zero files open, and
**Recipe** can retarget via its `Target` picker).

Several panes can target the same recording — two plot views of one file scroll
independently — and panes for different recordings can sit side by side.

| Pane | Shows | Needs scalp EEG |
|------|-------|-----------------|
| [Plot](plot.md) | The signal itself | no |
| [Topomap](topomap.md) | One value per channel, mapped onto the scalp | **yes** |
| [Spectrum](spectrum.md) | Power spectral density | **yes** |
| [Spectrogram](spectrogram.md) | Time × frequency power for one channel | no |
| [ERP](erp.md) | Averaged response time-locked to an event | no |
| [ICA](ica.md) | Independent components and artifact rejection | **yes** |
| [BCI](bci.md) | Causal phase tracking (ecHT) & Riemannian BCI decoding | **yes** |
| [Recipe](recipe.md) | Ordered multi-step processing pipeline workbench (Recipe v4) | no |
| [Script](script.md) | Out-of-process Python scripting workbench (`phasic.py` / `uv run`) in builds with `onnx` (Phasic Pro); interactive DSP & latent-space preview in standard builds | no |
| [Inference](inference.md) | Model predictions & foundation embeddings — only in a build with the `onnx` feature | no |
| [Model Library](../models/zoo.md#obtaining-models) | Master–Detail model catalog, compatibility filter, and installer — only with `onnx` | no |
| [Batch Inference](../batch/index.md#batch-cohort-inference) | Cohort preflight & BIDS/folder scoring workspace — only with `onnx` | no |

Analysis pane tabs show a Phosphor icon plus the pane name (`Topomap`, `Spectrum`,
`Spectrogram`, `ERP`, `ICA`, `BCI`, `Recipe`, `Script`, `Model`, `Models`, `Batch`),
appending `· <stem>` when more than one recording is open (`Models` shows `Models · N%` while
an install runs, and `Batch` shows `Batch · N%` while scoring a cohort). A plot tab shows the
filename, with a leading `* ` when the document has unsaved edits.

## Opening and placement

Plot panes open when you open a recording. Analysis panes open from **+ View** in the
toolbar; the inference pane has its own **Run model** button, present only in a build with
the [`onnx` feature](../installation/feature-flags.md).

Placement differs by kind, deliberately:

**A plot pane is added as a new tab**, because opening the same recording twice means you
want two views of it.

**An analysis pane focuses an existing one** of the same type for the same document rather
than opening a second, and otherwise splits in to the right. Choosing **+ View ▸ Spectrum**
twice gives you one spectrum pane, focused — not two.

Every pane can be closed individually. Closing a recording's last pane only hides it; the
document stays open and remains in the side panel.

**Panes act on the focused document.** The **+ View** menu applies to whichever document has
focus and is disabled when nothing is open (when a **BIDS dataset** is open with no files
loaded, a standalone **Recipe** button appears directly on the toolbar).

## Some panes need a plot pane open

Two panes read their data from a plot pane's decoded view rather than decoding for
themselves, and say so when none is available:

```
No decoded data yet — open this file in a plot pane
```

| Pane | When it needs a plot pane |
|---|---|
| **Topomap** | Always for `Instant µV`; for RMS and Band only in `Current view` scope |
| **Spectrum** | Only in `Current view` scope |

Whole-recording and live scopes read the document's own caches and are unaffected. No other
pane has this dependency.

**These panes follow the plot's pan and zoom automatically.** Moving or hovering the plot
updates the topomap's sample time (shown inline as `t = X.XX s · hover plot to scrub`), the
BCI Phase Tracker's cursor window (`Cursor X.XX s · hover plot to scrub`, with a `Follow`
toggle), and the current-view spectrum's window.

There is a second form of the same dependency. When the plot is zoomed far out, its cache
holds a min/max envelope rather than true samples, which cannot support these analyses:

```
Zoom in on the plot to compute band power
Zoom in on the plot to compute the spectrum
```

## Waiting and empty states

Analyses that compute in the background show a centred spinner with a label — *Computing
ERP…*, *Computing whole-recording spectrum…* Panes that cannot show anything yet show a
single line of muted text explaining why, without a spinner.

## Known inconsistencies

These are real differences between panes rather than documentation gaps, recorded here so
they are not mistaken for faults in your recording.

**Which panes require scalp EEG is not consistent.** Topomap, Spectrum, ICA, and BCI are
gated on the recording containing a scalp EEG channel; Spectrogram, ERP, Plot, Recipe and
Inference are not. The Spectrum and Spectrogram panes run the same estimator, so on an
ECG-only recording you can open a spectrogram but not a spectrum.

**The gate is not quite the condition the panes need.** Topomap and ICA are gated on a
channel being typed as EEG, but what they actually require is *scalp positions*. An EEG
recording with non-standard channel names passes the gate and then reports that it has no
positioned channels.

**Navigation controls differ between panes.** Spectrum, Spectrogram, ERP, and BCI carry a
floating cluster of fit, zoom, and pan buttons (BCI Phase Tracker and Live Decoder also
include a **`Follow`** button). The ICA pane has **none**, although its charts respond to the
same mouse gestures. The 2D topomap has no overlay; the 3D view has its own.

**The frequency-range control means different things.** In the Spectrum pane it sets the
initial fit and you can zoom beyond it. In the Spectrogram pane it clips the data.

**Spectrum and ERP share the same interactive legend.** Clicking any channel row in the
scrollable right-hand legend (or a curve on the plot) isolates/toggles that channel into the
comparison set; clicking **`All`** or empty plot space restores all channels.
