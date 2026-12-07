---
title: Export
description: What saving produces, the order processing is applied in, and what each format preserves.
---

# Export

```
Writes:     .bdf (BDF+C, 24-bit), .xdf (float32), and .vhdr (BrainVision IEEE_FLOAT_32 + .eeg + .vmrk)
Requires:   (no feature flag)
Applies to: all channel kinds
```

Exporting writes the recording **as you have it configured** — every edit applied — rather
than a copy of the source file. Interactive export uses the fixed-order `bake_with_options`
pipeline, while [Recipe v4](../panes/recipe.md) **`Bake to tab`** and the [BIDS batch
runner](../batch/) share the sequential multi-instance `execute_pipeline` engine.

## Export confirmation dialog

Clicking **Export** in the toolbar (or **Export…** inside **Export prep** / **Crop regions**)
opens the **Export recording** dialog (`Escape`-dismissible) before the OS save dialog appears
(missing file extensions are auto-appended):

- **Format selector:** `BDF (24-bit) | XDF (f32) | BrainVision` with a short compatibility
  note and an amber warning if duration annotations exist when exporting to XDF (XDF stores
  point onsets only).
- **Pipeline summary card:** Lists output channel count, sample rate (`source → target` when
  resampling), **Detrend** mode/scope, **Normalization** mode/scope/clamp, post-crop
  annotation count, `H:MM:SS` time range, and active processing stages.
- **Crop output switch:** When crop regions exist, choose **Concatenate** (merging
  overlapping/touching regions and clipping/sample-aligning spanning duration annotations) or
  **1 file each** directly inside the dialog.
- **In-flight guard:** Disables **Export…** while background ASR or ZapLine-plus is still
  computing.

## Processing order

Interactive export applies edits whole-signal in a fixed order matching the plot:

1. **ZapLine-plus** — spatial-spectral line-noise removal (good scalp EEG)
2. **ASR** — replaces the raw signal on good scalp EEG where enabled
3. **Bad-channel interpolation** — spherical-spline reconstruction (positioned scalp EEG)
4. **Montage** — CAR, custom Ref, Bipolar, or CSD
5. **ICA** — composed with interpolation/montage when active
6. **Detrend** — `Mean` / `Median` / `Linear` (modality-scoped)
7. **Filters** — modality-scoped zero-phase IIR chain
8. **Resampling** — DC-demeaned rational polyphase FIR
9. **Normalization** — modality-scoped Robust / Z-score with optional clamp
10. **Channel selection**

Everything runs on the whole signal **before any crop is applied**, so processing never
crosses a crop boundary and the exported result matches the zero-phase view on screen.

Only **channel-replacing montages (non-empty Bipolar)** and active **ICA** skip channel
selection; channel-preserving montages (`CAR`, `Ref`, `CSD`) keep your hide/reorder/rename
selections applied on top.

ASR is applied only when its output channel count and sample lengths match the source; any
mismatch refuses the export with an explicit error rather than silently writing mixed raw and
cleaned channels.

## Choosing a format

| | BDF | XDF | BrainVision (`.vhdr`) |
|---|---|---|---|
| Numeric fidelity | quantised to a 24-bit grid | **stored verbatim as 32-bit float** | **stored verbatim as 32-bit float** |
| Per-channel sample rates | flattened to one rate | **preserved per stream** | single recording rate |
| Stream metadata | lost | preserved | channel names, units & start time |
| Annotations | written to the annotation channel | written as a marker stream (point onsets only; durations dropped) | written to companion `.vmrk` |
| Read by other tools | very widely | LSL ecosystem tools | very widely (MNE, EEGLAB, FieldTrip, BIDS) |

BDF export converts ASR/ZapLine display `µV` back to native physical units (`mV`/`V`) and
upgrades processed/derived channels to full 24-bit digital range. BrainVision preserves
non-EEG modalities, `uV/m2` under CSD, `"n/a"` dimensionless units, and reads Windows-1252 /
Latin-1 headers cleanly.

**For a recording that came from XDF or a live session, export to XDF.** BDF quantises onto a
digital grid sized to an estimated physical range, and discards the stream metadata that came
with a live recording.

**For a recording destined for tools that expect EDF-family files, export to BDF**, accepting
the quantisation.

Remember that **EDF cannot be written** — a recording opened from `.edf` must be saved as BDF,
XDF, or BrainVision.

## Session export

A multi-stream session exports to a single XDF file in which each stream keeps its own rate
and channel set, and samples are placed at **absolute session time**. Relative offsets
between streams therefore survive the round trip: a stream that started two seconds after
another still starts two seconds later when the file is reopened, and the unsaved (`dirty`)
indicator clears on all exported session documents.

## Things to know

**Ragged channels are refused.** When channels have different sample lengths, export fails
with an explicit error rather than silently truncating to the shortest channel.

**Empty exports are refused** — `nothing to write (no channels)`, `nothing to write (0
samples)` for BDF, or `nothing to write (no streams)` for a session.

**BDF export loses per-channel native rates.** As described under
[BDF and EDF](bdf-edf.md#heterogeneous-sample-rates), a heterogeneous recording is written at
the master rate with slower channels interpolated.

**Channel semantics are carried, not re-inferred.** The kind and unit assigned to a channel
travel with the export rather than being guessed again at write time, so a channel you
retyped stays that type when the file is reopened.

## Prediction export

The inference pane's **Export** menu writes predictions without altering the raw recording:

- **Save beside file (`_events.tsv`)** — merges existing recording/manual annotations with
  deduplicated model bouts and atomically writes a BIDS-compliant `<prefix>_events.tsv`
  sidecar (`onset`, `duration`, `trial_type`, `confidence`, `source_model`) plus a companion
  **`<prefix>_events.json`** BIDS sidecar (column descriptors + `"PhasicProvenance"`) beside
  the recording so Phasic auto-loads them on reopen. Prompts before overwriting an existing
  sidecar.
- **BIDS `_events.tsv`…** — writes model bouts with `confidence` and `source_model`
  provenance columns to a chosen `.tsv` file, alongside its companion **`_events.json`**
  provenance sidecar.
- **Epochs CSV…** (`start_s,end_s,class,p_<label>,…`) and **Events CSV…**
  (`start_s,end_s,duration_s,class,peak_p,threshold`) — RFC-4180 CSV tables at the displayed
  grain or threshold. Both CSV formats can be re-imported into any recording as annotations
  via the **Annotations** panel (`⋯ ▸ Import`).

For multi-file cohorts, [Batch cohort inference](../batch/#batch-cohort-inference) writes the
same `<prefix>_events.tsv` + `<prefix>_events.json` pairs into BIDS `derivatives/<pipeline>/`,
a user-picked output directory, or beside source files, together with a cohort
`batch_inference_qc.tsv`.

## Plot figure export (PNG & SVG)

Use the plot pane's overlay bar to export the current waveform view as a figure:

- **PNG** — hides the floating overlay buttons for the capture frame, crops to the
  active plot area (including channel labels, scale bar, and time axis), and writes a
  compressed PNG off-thread via Save As.
- **SVG** — opens a save dialog on the UI thread, renders visible channels, processed traces,
  `H:MM:SS` time ticks, per-modality physical scale bars (consistent across `µV`/`mV`/`V`),
  and shaded duration annotations as a clean light-background vector `<svg>` suitable for
  publications and slides, and confirms with a toast.
