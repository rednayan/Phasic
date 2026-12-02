---
title: Panes
description: The nine pane types, how they are opened and arranged, and what each one needs before it can show anything.
---

# Panes

The central area is a tiling workspace. Each tile is a **pane**, and every pane targets
exactly one open recording.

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
| [Recipe](recipe.md) | The processing pipeline as a node graph | no |
| [Inference](inference.md) | Model predictions — only in a build with the `onnx` feature | no |

Pane tabs are prefixed by type — `◐` topomap, `∿` spectrum, `▦` spectrogram, `⎍` ERP,
`⧉` ICA, `◎` BCI, `⚗` recipe, `◈` inference — so a recording's analysis tabs stay distinguishable
from its plot tab. A plot tab shows the bare filename, with a leading `●` when the document
has unsaved edits.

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
focus, and the whole menu is unavailable when nothing is open.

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

**These panes also follow the plot's pan and zoom silently.** Moving or hovering the plot
changes the topomap's sample time and the current-view spectrum's window — with nothing in
the analysis pane indicating that it is being driven from elsewhere.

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

**Which panes require scalp EEG is not consistent.** Topomap, Spectrum and ICA are gated on
the recording containing a scalp EEG channel; Spectrogram, ERP, Plot, Recipe and Inference
are not. The Spectrum and Spectrogram panes run the same estimator, so on an ECG-only
recording you can open a spectrogram but not a spectrum.

**The gate is not quite the condition the panes need.** Topomap and ICA are gated on a
channel being typed as EEG, but what they actually require is *scalp positions*. An EEG
recording with non-standard channel names passes the gate and then reports that it has no
positioned channels.

**Navigation controls differ between panes.** Spectrum, Spectrogram and ERP carry the same
floating cluster of fit, zoom and pan buttons. The ICA pane has **none**, although its charts
respond to the same mouse gestures. The 2D topomap has no overlay; the 3D view has its own.

**The frequency-range control means different things.** In the Spectrum pane it sets the
initial fit and you can zoom beyond it. In the Spectrogram pane it clips the data.

**Legends behave differently.** The spectrum legend is clickable to hide a series; the ERP
legend is deliberately inert, so it cannot compete with clicking a trace to select a channel.
