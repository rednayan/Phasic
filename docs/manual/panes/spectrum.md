---
title: Spectrum pane
description: Power spectral density (Welch, Multitaper DPSS, Raw) and FOOOF / specparam 1/f spectral parameterization.
---

# Spectrum pane

```
Tab:        Spectrum (or Spectrum · <stem> when multiple recordings are open)
Opened by:  + View ▸ Spectrum
Requires:   a scalp-EEG channel; no feature flag
Applies to: scalp EEG by default on mixed-modality files (switchable to All channels)
```

Shows how power is distributed across frequency — one curve per displayed channel, with an
interactive scrollable right-hand legend and optional band shading.

**Click a legend entry (or curve) to isolate/focus that channel** into the comparison set;
click more rows to compare them side by side, click a selected row again to remove it, or
click **`All`** (or empty plot space) to restore all channels.

## Controls

| Control | Options |
|---|---|
| **Scope** | `Whole recording` / `Current view` — or `Live (recent)` / `Whole recording` for a live recording |
| **Channels** | `EEG only` / `All channels` on mixed-modality recordings (or `All`), plus per-channel checkboxes |
| **Method** | `Welch PSD` (averaged Hann windows), `Multitaper` (DPSS / Slepian tapers), or `Raw FFT` (single-window magnitude spectrum) |
| **Power** | `dB` *(default)* or `Linear` |
| **Freq** | `Lin` *(default)* or `Log` (starts at `0.5 Hz` so `1/f` background reads as a straight line) |
| **Bands** | Shade δ/θ/α/β/γ behind the curves |
| **1/f Fit** | Toggle FOOOF / `specparam` aperiodic + Gaussian peak decomposition (`Fixed` or `Knee` mode; disabled on `Raw FFT`) |
| **Legend** | Show or hide the scrollable right-hand channel key (on by default) |
| **Frequency range** | `0–30`, `0–45` *(default)*, `0–60`, `0–100 Hz` |

The frequency range **seeds the initial fit only** — you can zoom beyond it. (The
[Spectrogram](spectrogram.md) uses the same control to *clip* its data, which is a real
difference between the two panes.)

Navigation: fit, zoom and pan buttons in the overlay; drag, scroll and double-click on the
plot.

## Scope

**Whole recording** computes the selected estimator in the background from a bounded sample
spread across the recording — up to **`200 s`** (`25 s` windows) for Welch/Multitaper with a
sample-rate-aware `4 s` target segment (`Δf ≈ 0.20–0.31 Hz`), or a centered **`30 s`** window
for `Raw FFT` — making it fast on multi-hour files and independent of where the plot is looking.

**Current view** analyses exactly what the plot shows, and therefore **needs a plot pane
open**. It also follows that plot's pan and zoom.

**Live (recent)** shows a rolling estimate over recent data.

## Estimators

- **Welch** splits the signal into overlapping Hann-windowed segments and averages their
  periodograms. Fast, smooth, and the default for quick inspection.
- **Multitaper (DPSS)** multiplies the signal by a set of `K = ⌊2NW⌋ − 1`
  orthogonal **Discrete Prolate Spheroidal Sequences** (Slepian tapers) that maximally
  concentrate spectral energy inside the frequency half-bandwidth `NW`, then combines the
  tapered spectra with Thomson adaptive weighting. Compared to Welch, multitaper achieves
  substantially lower variance and dramatically reduced broadband spectral leakage on short
  EEG segments (e.g., sleep staging epochs or narrowband bursts).
- **Raw FFT** computes a single Hann-windowed FFT **magnitude spectrum** (`µV`, or `µV/m²`
  under CSD, plotted as `20·log₁₀` in dB) with maximum frequency resolution and no averaging.

## 1/f Fit (FOOOF / `specparam`)

Neural power spectra combine a broadband **aperiodic (`1/f`-like) background** with
narrowband **periodic oscillations** (such as alpha, beta, or spindle peaks). Conventional
band-power measures conflate the two: a flatter `1/f` slope can look like increased gamma
power even when no oscillation changed.

Enabling **1/f Fit** decomposes the active log-power spectrum into:

```
log₁₀ P(f) = L(f) + Σ G_n(f)
```

where:

- **Aperiodic component `L(f)`:**
  - `Fixed` mode: `L(f) = b − χ · log₁₀(f)` (offset `b`, exponent `χ`)
  - `Knee` mode: `L(f) = b − log₁₀(k + f^χ)` (adds a low-frequency bend / knee `k`)
- **Periodic peaks `G_n(f)`:** iteratively detected Gaussian bumps above the aperiodic
  residual, parameterized by center frequency (Hz), peak height (log power), and bandwidth
  (Hz), then jointly refined with bounded Levenberg–Marquardt optimization.

The pane lets you choose the fit target (`Auto · Mean (EEG · N)`, `Mean (all)`, or any single
channel), overlays both the fitted aperiodic curve and the full model, and summarizes
**offset**, **exponent** (and knee), detected peak pills (`cf Hz` / `+dB`, with **`Bandwidth
(2σ)`** and **`FWHM`** on hover), and goodness-of-fit (`R²` and `MAE`). `1/f Fit` requires
`Welch PSD` or `Multitaper` (it is disabled on `Raw FFT`).

## States

| Message | Meaning |
|---|---|
| *Computing whole-recording spectrum…* | Background PSD in progress |
| *Waiting for live data…* | Live rolling scope before the first live spectrum arrives |
| *Recording too short for a spectrum* | Not enough data for the estimator |
| *No decoded data yet — open this file in a plot pane* | Current-view scope with no plot pane |
| *Zoom in on the plot to compute the spectrum* | The plot's cache is an envelope, not samples |
| *Window too short for a spectrum — zoom in a little* | The visible window has too few samples |
| *Not a live recording — pick another scope* | Live scope on a file |

## Things to know

**Changing Method recomputes from scratch.** The cached estimate is keyed on the estimator
along with filters, `filter_scope`, channel-kind overrides, montage, interpolation and ICA —
so switching between Welch, Multitaper, and Raw FFT triggers a full rebuild. Changing
annotations, crops or the viewport does not.

**The pane requires scalp EEG to open**, even though a PSD is meaningful for any channel. The
[Spectrogram](spectrogram.md), which runs the same estimator, has no such requirement — so on
a recording without EEG you can open a spectrogram but not a spectrum.

## References

- **Welch PSD:** Welch, P. D. (1967). The use of fast Fourier transform for the estimation of power spectra: A method based on time averaging over short, modified periodograms. *IEEE Transactions on Audio and Electroacoustics*, 15(2), 70–73.
- **Multitaper (DPSS):** Thomson, D. J. (1982). Spectrum estimation and harmonic analysis. *Proceedings of the IEEE*, 70(9), 1055–1096.
- **Multitaper in EEG / Sleep:** Prerau, M. J., Brown, R. E., Bianchi, M. T., Ellenbogen, J. M., & Purdon, P. L. (2017). Sleep neurophysiological dynamics through the lens of multitaper spectral analysis. *Physiology*, 32(1), 60–92.
- **FOOOF / `specparam`:** Donoghue, T., Haller, M., Peterson, E. J., Varma, P., Sebastian, P., Gao, R., Noto, T., Lara, A. H., Wallis, J. D., Knight, R. T., Shestyuk, A., & Voytek, B. (2020). Parameterizing neural power spectra into periodic and aperiodic components. *Nature Neuroscience*, 23(12), 1655–1665.
