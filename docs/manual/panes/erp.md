---
title: ERP pane
description: Averaged response time-locked to an event, with editable epoch/baseline windows and Autoreject cleaning.
---

# ERP pane

```
Tab:        ERP (or ERP · <stem> when multiple recordings are open)
Opened by:  + View ▸ ERP
Requires:   the recording must contain annotations; no feature flag
Applies to: scalp EEG by default on mixed-modality files (toggle EEG off for all displayed channels)
```

Averages the signal around every occurrence of a chosen event, so that activity
time-locked to the event survives and unrelated activity averages away.

The result is drawn as a butterfly plot on a **`Latency (ms)`** axis (with an explicit `0 µV`
horizontal reference line and dashed `t = 0` onset marker), optionally paired with a live
**Latency Scalp Topomap**.

## Controls

| Control | Options |
|---|---|
| **Event** | Each distinct annotation label, with its count, most frequent first |
| **vs** & **`Overlay \| A − B`** | Optional comparison event (when `≥ 2` labels exist): **`A − B`** *(default)* plots the difference wave with combined `±SEM = √(SEM_A² + SEM_B²)`; **`Overlay`** draws condition A solid and B dashed |
| **Channels** | `All`, or pick one or more channels (also toggleable from the scrollable right-hand legend) |
| **EEG** | Shown on mixed-modality files (on by default); scopes butterfly, GFP, and topomap to scalp EEG |
| **Window** | Editable pre-stimulus (`pre`: `−2.00..=0.00 s`, default `−0.2 s`) and post-stimulus (`post`: `0.05..=5.00 s`, default `+0.8 s`) bounds |
| **Baseline** | Toggle baseline subtraction on/off and adjust the baseline interval (default `−0.2 s` to `0.0 s`); applied **before** Autoreject |
| **Autoreject** | Automatically repair bad single-trial scalp-EEG channels and reject corrupted epochs |
| **±SEM** | Overlay shaded `±1` standard-error confidence bands (on by default; drawn when 1–6 channels are selected) |
| **GFP** | Overlay Global Field Power — the spatial spread across channels |
| **Topomap** | Toggle the live right-hand **Latency Scalp Topomap** (on by default; hidden under bipolar montages; smooth `Tps2D` disc + 5 contours + colorbar; tracks post-stimulus GFP peak, live hover, or **`Shift + click`** to pin with **`Unpin`**) |
| **−Up** | Plot negative voltages upward while keeping **GFP** oriented upward (off by default) |
| **Legend** | Show or hide the scrollable right-hand channel key (with an `All` chip) |

The most frequent event label is selected automatically when the pane opens.

Clicking a trace in the plot or a channel row in the right-hand legend toggles/isolates it so
you can compare specific electrodes without cluttering a 64-channel butterfly plot.

## Epoch count

An **Epochs** pill in the control bar reports how many trials entered the average, with suffixes
when epochs are excluded or repaired (full breakdown on hover):

- `vs M` — included trial count of the comparison event when `vs` is active.
- `M OOB` — occurrences that fell too close to the start or end of the recording to yield
  a full epoch.
- `R rep · K rej` (when **Autoreject** is enabled) — how many epochs had one or more
  corrupted channels locally interpolated, and how many were dropped; hover the pill for
  `ρ*`, `κ*`, `median τ`, and total `ch·ep repaired` (shows an amber **`AR needs ≥4 epochs`**
  badge if fewer than 4 epochs are available).

**Check this number.** An average over very few epochs is noise, and the count is the only
indication.

## Epoch and baseline windows

By default, each epoch runs from **−0.2 s to +0.8 s** around the event, with mean baseline
subtraction over **−0.2 s to 0.0 s**. Both the epoch bounds (`pre` / `post`) and the baseline
window (plus a toggle to disable baseline correction altogether) can be edited directly in the
pane's control bar; changing them automatically recomputes the ERP.

## Autoreject (automated epoch repair and rejection)

A single noisy trial — an eye blink or electrode pop on one channel — can distort an entire
ERP average, yet throwing away every trial with a single bad channel wastes most of a short
recording.

When **Autoreject** is enabled, Phasic applies baseline correction first and then runs the
cross-validated data-driven algorithm of Jas et al. (2017) strictly on **scalp EEG** channels
(with per-channel static DC centering so `Baseline = Off` stays invariant, an empirical
quantile Stage 1 threshold grid, and `κ` candidates including `0.0`; skipped if `< 4` epochs):

1. **Per-channel thresholds (`τ_c`):** For each channel independently, `K`-fold
   cross-validation searches candidate peak-to-peak amplitude thresholds and picks the `τ_c`
   whose retained training-fold mean best matches the robust **median** of the held-out
   validation epochs (measured by Frobenius norm).
2. **Global `(ρ, κ)` grid search:** A second `K`-fold cross-validation chooses:
   - `ρ` — the maximum number of bad channels on a single trial that will be repaired by
     **Perrin spherical-spline interpolation** from the clean channels on that trial.
   - `κ` — the consensus fraction of bad channels above which the entire trial is
     rejected rather than interpolated.
3. **Apply:** Trials with `≤ ρ` bad channels are repaired in place; trials with more than
   `κ · C` bad channels are dropped; clean trials pass through unchanged.

Because Autoreject relies on spatial interpolation across neighboring scalp sensors, channel
repair requires positioned scalp-EEG channels; without positions it falls back to per-channel
consensus rejection.

## What it needs

An event to average on — so the recording must carry annotations, from its own annotation
channel or a BIDS `events.tsv` sidecar.

Editing an annotation correctly invalidates the average and recomputes, because the cached
result is keyed on the event's onsets as well as its label.

## States

| Message | Meaning |
|---|---|
| *No events in this file to average* | No annotations. The control bar is not shown either |
| *Computing ERP…* / *Running Autoreject + ERP…* | In progress, or the event / settings changed |
| *No "<label>" epochs fit the recording* | Every occurrence was too close to an edge |

## Not gated on EEG

ERP works on any channel kind. Averaging time-locked responses is not specific to brain
signal.

## References

- **Autoreject:** Jas, M., Engemann, D. A., Bekhti, Y., Raimondo, F., & Gramfort, A. (2017). Autoreject: Automated artifact rejection for MEG and EEG data. *NeuroImage*, 159, 417–429.
- **Spherical-spline Interpolation:** Perrin, F., Pernier, J., Bertrand, O., & Echallier, J. F. (1989). Spherical splines for scalp potential and current density mapping. *Electroencephalography and Clinical Neurophysiology*, 72(2), 184–187.
