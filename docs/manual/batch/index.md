---
title: Batch and recipes
description: Defining a processing pipeline once and running it across a whole dataset.
---

# Batch and recipes

```
Recipe pane:  + View ▸ Recipe, or standalone Recipe toolbar button (when a BIDS dataset is open)
Batch run:    Run BIDS… in Recipe pane, dataset header flask icon, or right-click dataset ▸ Run recipe on dataset…
Requires:     (no feature flag)
Applies to:   all channel kinds (per-step modality scoping supported)
```

A **recipe** is a processing pipeline saved independently of any recording. Define it once,
then apply it to one recording interactively or to every recording in a
[BIDS dataset](../formats/bids.md) at once.

## A recipe stores intent, never results

This is the idea the whole feature rests on.

A recipe records **what to do** — "band-pass 1–40 Hz", "average reference", "detect bad
channels automatically" — and never **what that produced** on some particular file.

The distinction matters most for the steps that must be fitted per recording:

**Bad channels are stored as the intent "auto-detect"**, not as a list of channel indices. A
channel that is bad in one recording is fine in another, and replaying indices would flag
healthy electrodes and miss faulty ones.

**ASR is stored as its parameters**, and the covariance model is re-learnt from each
recording. A model calibrated on one subject describes that subject's clean data, not
anyone else's.

**Auto-ICA is fitted fresh per recording.** Recipes support an **`Auto-ICA`** step (FastICA
or Extended Infomax with an internal `1 Hz` HP fit copy and canonical biophysical artifact
classification for `Eye`, `Heart`, `Muscle`, `Line`, and `Noise` plus a `max_reject_frac`
safety cap), re-decomposed and classified independently on every recording.

## Building a recipe

Use the [Recipe pane](../panes/recipe.md) to build an ordered multi-instance pipeline (**Recipe
v4**, 14 step kinds, 8 built-in presets), or click **`Extract`** to capture the processing you
have already set up on a recording.

Extracting is usually the easiest path: get one recording right interactively — or test a
multi-pass pipeline with **`Bake to tab`** — then run it across the dataset.

Recipes save and load as **v4 JSON** (with automatic migration of v1–v3 recipes), portable
name-based montages, and **`AutoFromBids`** mains detection from each recording's `_eeg.json`
`PowerLineFrequency`.

## Running across a dataset

Click **`Run BIDS…`** in the Recipe pane, click the flask icon on a dataset header, or
right-click a dataset in the inspector and choose **Run recipe on dataset…**

The **`Run recipe on dataset`** modal (`Escape`-dismissible) lets you review recipe step
chips, switch **`Presets`** / **`Edit…`** / **`Load…`**, inspect dataset heterogeneity &
preflight warnings (such as mixed `50 Hz / 60 Hz` mains), filter the recording subset
(`All` / `None` / `Select…` plus **Task** and **Session** chips), and configure:

- **Pipeline name** and **Output** layout (**`BIDS derivatives`** writing
  `derivatives/<pipeline>/sub-*/[ses-*/]eeg/*_desc-<pipeline>_eeg.<ext>`, or **`Flat folder`**)
- **Format:** **`BDF`** *(default)*, **`BrainVision`**, or **`XDF`**
- **Existing:** **`Skip`** *(default)* or **`Overwrite`**
- **Workers:** **`Auto`** (1 worker for heavy spatial steps like ZapLine/ASR/ICA, else ≤2),
  `1`, `2`, or `4`, with cooperative **Cancel run**, elapsed/ETA readout, result filters
  (`All` | `Warnings` | `Failed`), **`Retry failed (N)`**, **`Open folder`**, **`Copy QC
  path`**, and an empty-recipe guard (`Copy raw (N)`).

For every recording, the headless batch runner executes the exact sequential `execute_pipeline`
engine shared with **`Bake to tab`**, re-fitting per-file steps (bad channels, ZapLine-plus,
ASR, Auto-ICA) against each recording independently. Every run writes provenance files
(**`dataset_description.json`**, **`recipe.json`**, **`methods.txt`**, and **`batch_qc.tsv`**)
and optionally writes BIDS Derivatives 1.8+ companion sidecars (**`_eeg.json`**,
**`_channels.tsv`**, **`_events.tsv`**).

## What is processed

All formats Phasic reads in BIDS trees — **EDF, BDF, and BrainVision (`.vhdr`)**. Only EEGLAB
(`.set`) recordings are skipped. See [BIDS](../formats/bids.md#what-can-be-opened).

## Things to know

**Check the recipe on one recording first.** Use **`Bake to tab`** (or **`Apply`**) on a
single file before batch running across an entire dataset.

**Configurable bad-channel handling.** Recipes let you choose **`Interpolate bad channels`**
(keeping identical channel sets across subjects), **`Drop bad channels`** (varying channel
sets), or flag-only detection without removal.

**Applying a recipe interactively is a single undoable edit.** Deferred background stages
(bad-channel detection, ZapLine-plus, ASR, Auto-ICA) merge into that same undo step when they
complete.

---

## Batch cohort inference

```
Tab:        Batch (shows Batch · N% while scoring)
Opened by:  BIDS sidebar CPU icon / context menu, empty-state toolbar Batch score…, Model Library Batch…, Inference pane Batch folder / BIDS…, or toolbar Run model ▾ ▸ Batch folder / BIDS…
Requires:   `onnx` feature (off by default) + the ONNX runtime
Applies to: BIDS datasets and plain folders (.edf, .bdf, .vhdr, .xdf)
```

Batch cohort inference runs in its own document-independent **`Batch`** workspace pane (so
you can keep browsing recordings or dock it side by side while a cohort scores). Score a
whole **BIDS dataset** (detected when `dataset_description.json` sits in the selected root)
or a **plain folder** (recursively scanning `.edf`, `.bdf`, `.vhdr`, and `.xdf` up to depth
6, skipping hidden directories and symlinks) with any installed ONNX or local Python model.

### Zero-decode Preflight Readiness Matrix

As soon as you choose a folder and model, Phasic scans headers **without decoding samples**
and classifies every file into a filterable matrix (`All` / `Ready` / `Adapted` / `Blocked`):

- **Ready** — exact contract fit with no adaptations required.
- **Adapted** — fits via Smart Fit (auto-bipolar, CAR, resampling, optional groups, spline
  synthesis, or an active `DatasetProfile`). For `.xdf` files (whose header skips sample
  payloads), channel contracts are checked up front while duration and undeclared sample
  rates are flagged to be verified on read.
- **Blocked** — cannot satisfy the contract (missing required channels, unsupported format,
  or conflicting provenance), with the exact reason shown inline.

Choose a **`DatasetProfile`** across the cohort (**`Auto (folder phasic-profile.json)`** by
default, `None`, built-in presets, saved user profiles, or a custom JSON), toggle spline
interpolation / cap override, set the detection threshold (for `Detection` models), and
select which runnable files to score.

### Output layouts, provenance & failure policy

| Input type | Default output layout |
|---|---|
| **BIDS root** | `<root>/derivatives/<pipeline>/sub-*/[ses-*/]eeg/<prefix>_events.{tsv,json}` + derivative `dataset_description.json` + `<root>/derivatives/<pipeline>/batch_inference_qc.tsv` |
| **Plain folder** | User-picked **output directory** mirroring relative subfolders (`<out>/<rel_dir>/<stem>_events.{tsv,json}` + `<out>/batch_inference_qc.tsv`, non-destructive to raw files). An optional **Write beside source files** toggle writes `<prefix>_events.{tsv,json}` beside each recording instead (merging and deduplicating existing annotations so pre-existing markers are never lost) |

The ONNX `Pipeline` (using your chosen **Device** `Auto`/`CPU`/`GPU` and **Threads**) is
loaded **once** and reused across all recordings with **streaming window batches**
(`PreparedSignal` + `Pipeline::run_streaming`). Local Python models with
`"persistent": true` keep a single warm `phasic.serve` worker alive across the entire cohort
so PyTorch and model weights load only once. Closing the `Batch` tab mid-run cleanly cancels
the worker. Every scored recording writes both `<prefix>_events.tsv` and a valid BIDS
companion **`<prefix>_events.json`** containing standard column descriptors plus
`"PhasicProvenance"` (model, profile, `SignalProvenance`, adaptations, windows, elapsed time,
and `TrustSummary`).

Blocked and failed files are **skipped rather than aborting the cohort**, recorded with their
status and error reason in **`batch_inference_qc.tsv`**, and can be re-run individually via
**Retry failed (N)** (which updates the retried rows in place while preserving previously
scored rows in `batch_inference_qc.tsv`).
