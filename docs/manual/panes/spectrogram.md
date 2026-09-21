---
title: Spectrogram pane
description: Time against frequency for one channel, as a heat map.
---

# Spectrogram pane

```
Tab:        ▦ file name
Opened by:  + View ▸ Spectrogram
Requires:   (no feature flag, no EEG requirement)
Applies to: any single channel, of any kind
```

Shows how one channel's spectrum changes over time — frequency on one axis, time on the
other, power as colour. The view for spotting when something started, stopped or shifted.

**One channel at a time**, chosen from the control bar.

## Controls

| Control | Options |
|---|---|
| **Channel** | Any displayed channel, in projection or montage order |
| **Power** | dB or linear |
| **Frequency range** | 0–30, 0–45, 0–60, 0–100 Hz |

**The frequency range clips the data here**, unlike the [Spectrum pane](spectrum.md) where
the same control only seeds the initial fit. Narrowing it here changes what is computed into
the image, not just the visible bounds.

Navigation: fit, zoom and pan in the overlay; drag, scroll and double-click on the plot.

## How it is computed

The grid is **500 time columns regardless of recording length**, each a short Welch window.
A one-minute recording and a ten-hour recording both produce 500 columns — so the time
resolution of the image depends on how long the recording is.

For fine temporal detail in a long recording, narrow the plot's range rather than expecting
the spectrogram to resolve it.

Computation runs in the background and is keyed on the channel, so **switching channel
recomputes** and briefly returns to the busy state.

## Not gated on EEG

Any channel of any kind can be spectrogrammed — respiration, accelerometer, audio. This is
correct, and worth contrasting with the [Spectrum pane](spectrum.md), which requires the
recording to contain scalp EEG despite computing the same quantity.

## States

| Message | Meaning |
|---|---|
| *Computing spectrogram…* | In progress, or the channel changed |
| *Recording too short for a spectrogram* | Not enough data for a usable grid |
| *Preparing spectrogram…* | The image is being built, briefly |
