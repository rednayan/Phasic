---
title: Spectrogram pane
description: Time against frequency for one channel (Welch STFT, Multitaper DPSS, or Adaptive Superlets).
---

# Spectrogram pane

```
Tab:        Spectrogram (or Spectrogram · <stem> when multiple recordings are open)
Opened by:  + View ▸ Spectrogram
Requires:   (no feature flag, no EEG requirement)
Applies to: any single channel, of any kind
```

Shows how one channel's spectrum changes over time — frequency on one axis, time on the
other, power mapped through the perceptually uniform **Inferno** colormap with robust
**2nd–98th percentile** contrast scaling (`60 dB` dynamic cap in dB mode) and live hover
readout (`t s · f Hz / power`). The view for spotting when something started, stopped or
shifted.

**One channel at a time**, chosen from the control bar.

## Controls

| Control | Options |
|---|---|
| **Channel** | Any displayed channel, in projection or montage order |
| **Method** | `Multitaper` *(default, DPSS)*, `Superlet` (Adaptive Fractional Superlets), or `Welch STFT` |
| **Win** | Column window length (`1 s`, `2 s` *(default)*, `4 s`; shown for `Welch STFT` and `Multitaper`, hidden for `Superlet`) |
| **Power** | `dB` *(default)* or `Linear` (`µV²/Hz` for Welch/Multitaper; `µV²` for Superlet, or `µV/m²` squared under CSD) |
| **Frequency range** | `0–30`, `0–45` *(default)*, `0–60`, `0–100 Hz` |

**The frequency range clips the data here**, unlike the [Spectrum pane](spectrum.md) where
the same control only seeds the initial fit. Y-axis bounds use exact half-bin padding
`[f_lo, f_hi]` and never stretch past Nyquist.

Navigation: fit, zoom and pan in the overlay; drag, scroll and double-click on the plot.

## How it is computed

The grid is **500 centered time columns regardless of recording length**, computed in
parallel with single-pass raw decoding for recordings `≤ 300 s`. A one-minute recording and a
ten-hour recording both produce 500 columns — so the time resolution of the image depends on
how long the recording is.

Three time–frequency estimators are available:

- **Welch:** each column is a short Hann-windowed Welch PSD. Fast and well suited to long
  recordings and broad spectral trends.
- **Multitaper:** applies orthogonal DPSS (Slepian) tapers within each column window, reducing
  spectral leakage and smoothing background variance — ideal for sleep spectrograms (spindles,
  slow waves, alpha transitions).
- **Superlet (Adaptive Fractional Superlets):** combines a bank of DC-corrected Morlet
  wavelets with progressively increasing cycle counts (`c₁, 2c₁, …, o·c₁`) by
  taking their **geometric mean**, with the superlet order `o(f)` adapting across frequency.
  Short wavelets keep sharp temporal localization while long wavelets keep sharp frequency
  localization; multiplying their responses suppresses side-lobes in both axes simultaneously,
  resolving brief oscillations (sleep spindles, beta bursts, ripples, gamma packets) far more
  crisply than a single wavelet or STFT window.

For fine temporal detail in a long recording, narrow the plot's range rather than expecting
the spectrogram to resolve it.

Computation runs in the background and is keyed on the channel, method, `Win` length,
filters, `filter_scope`, channel kinds, montage, interpolation, and ICA, so **switching
channel, method, or window length recomputes** and briefly returns to the busy state.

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

## References

- **Multitaper Spectrograms:** Prerau, M. J., Brown, R. E., Bianchi, M. T., Ellenbogen, J. M., & Purdon, P. L. (2017). Sleep neurophysiological dynamics through the lens of multitaper spectral analysis. *Physiology*, 32(1), 60–92.
- **Adaptive Fractional Superlets:** Moca, V. V., Bârzan, H., Nagy-Dăbâcan, A., & Mureșan, R. C. (2021). Time-frequency super-resolution with superlets. *Nature Communications*, 12, 337.
