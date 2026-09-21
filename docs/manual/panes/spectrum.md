---
title: Spectrum pane
description: Power spectral density, one curve per channel.
---

# Spectrum pane

```
Tab:        ∿ file name
Opened by:  + View ▸ Spectrum
Requires:   a scalp-EEG channel; no feature flag
Applies to: all displayed channels
```

Shows how power is distributed across frequency — one curve per displayed channel, with a
clickable legend and optional band shading.

**Click a legend entry to hide that series.** With many channels this is the main way to read
the plot.

## Controls

| Control | Options |
|---|---|
| **Scope** | `Whole recording` / `Current view` — or `Live (recent)` / `Whole recording` for a live recording |
| **Method** | `Welch` (averaged, smoother) or `Raw` (single window) |
| **Power** | dB or linear |
| **Bands** | Shade δ/θ/α/β/γ behind the curves |
| **Frequency range** | 0–30, 0–45, 0–60, 0–100 Hz |

The frequency range **seeds the initial fit only** — you can zoom beyond it. (The
[Spectrogram](spectrogram.md) uses the same control to *clip* its data, which is a real
difference between the two panes.)

Navigation: fit, zoom and pan buttons in the overlay; drag, scroll and double-click on the
plot.

## Scope

**Whole recording** computes a Welch PSD in the background from a bounded sample spread
across the recording — up to a few minutes of signal — rather than decoding everything. This
makes it fast on a multi-hour file and independent of where the plot is looking.

**Current view** analyses exactly what the plot shows, and therefore **needs a plot pane
open**. It also follows that plot's pan and zoom.

**Live (recent)** shows a rolling estimate over recent data.

## States

| Message | Meaning |
|---|---|
| *Computing whole-recording spectrum…* | Background PSD in progress |
| *Recording too short for a spectrum* | Not enough data for the estimator |
| *No decoded data yet — open this file in a plot pane* | Current-view scope with no plot pane |
| *Zoom in on the plot to compute the spectrum* | The plot's cache is an envelope, not samples |
| *Window too short for a spectrum — zoom in a little* | The visible window has too few samples |
| *Not a live recording — pick another scope* | Live scope on a file |

## Things to know

**Changing Method recomputes from scratch.** The cached estimate is keyed on the estimator
along with filters, montage, interpolation and ICA — so switching between Welch and Raw
triggers a full rebuild. Changing annotations, crops or the viewport does not.

**The pane requires scalp EEG to open**, even though a PSD is meaningful for any channel. The
[Spectrogram](spectrogram.md), which runs the same estimator, has no such requirement — so on
a recording without EEG you can open a spectrogram but not a spectrum.
