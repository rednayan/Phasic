---
title: Inference pane
description: Loading a model, checking it against the recording, running it, and reading the result.
---

# Inference pane

```
Tab:        Model (shows Model · N% while scoring)
Opened by:  the Run model button
Requires:   `onnx` feature (off by default) + the ONNX runtime
Applies to: whatever the model's contract requires
```

Runs a pretrained model over the recording and shows its predictions. The pane header shows
the target recording name alongside a **Batch folder / BIDS…** button for scoring whole
datasets (see [Batch cohort inference](../batch/#batch-cohort-inference)). Below it sit four
stacked modules, each with a status light: **Model**, **Contract**, **Run**, **Result**.

## Model

With nothing loaded, offers recently used models, any installed via the **Model Library**
(`Models` tab), any found in the project's model directory, and **Load from file…**. Once
loaded, **Get models…** (opens or focuses the `Models` workspace tab), **Switch**, and
**Change…** stay available in the `MODEL` card header (and **Get models…** is also in the
toolbar **Run model ▾** menu and on the welcome screen). The card shows the model's name, its
task, and its provenance — including its **licence**, which for some models is a real
constraint. See [the model zoo](../models/zoo.md).

## Contract

**This is the module worth reading before you run anything.**

It reports a verdict, not a specification: the model's channel, reference, unit, filter, and
rate requirements are compiled against *this* recording **without decoding it**, so a
mismatch is stated before any work begins. Advisories also call out crop regions (inference
scores the full recording), hidden channels excluded by visibility filters, and incomplete
ASR passes.

- **Fits** — what will be fed to the model (`Units`, `Prep`, `Window`, resampling, scaling,
  and any **Smart Fit** adaptations such as auto-bipolar `A − B`, auto-CAR, omitted optional
  groups, or spherical-spline electrode synthesis)
- **Failed** — what the recording lacks, by name, with inline fix actions where applicable
- **No finite recording** — a live stream has no fixed channel set to compile against

### Dataset Profile & inline Fix-It

A **Profile** bar at the top of `CONTRACT` lets you apply an **ephemeral**
[`DatasetProfile`](../models/#three-layer-separation) (never mutating the Plot or ICA views)
to normalize headset/dataset quirks: auto-discovered folder-local `phasic-profile.json`, 6
built-in presets (`Generic 10-20`, `Sleep-EDF`, `CHB-MIT`, `Muse 4-ch`, `BioSemi 32-ch`,
`OpenBCI`), or saved user profiles (`<user_dir>/profiles/`).

Click **Fix channels…** to open the inline Fix-It drawer (channel rename, type override,
scaling, virtual bipolar pairs, drops, plus recording reference / cap template / mains Hz)
and save it either as a reusable user profile or as a folder-local `phasic-profile.json`.

### Smart Fit & spline synthesis

When a manifest declares `input.reference` (`Bipolar`, `Average`, or `Monopolar`), Phasic
automatically derives bipolar `A − B` pairs or CAR from monopolar/CAR channels and flags the
adaptation in amber. When a fixed-montage model is missing positioned EEG electrodes (with at
least 4 same-reference donors), Perrin spherical-spline synthesis runs automatically for
`on_missing: Interpolate` or via an inline **Spline interpolate** button for
`on_missing: Error`, guarded by a default **25% safety cap** (with an explicit override
toggle when exceeded).

### Ephemeral prep, `SignalProvenance` & Signal QC

When a manifest declares `input.prep` (bandpass, notch, voltage unit, per-window
normalization), Phasic runs it ephemerally in memory and checks `SignalProvenance` (merged
from BIDS `_eeg.json` `SoftwareFilters`/`EEGReference`/`PowerLineFrequency`, `_channels.tsv`
bad channels, active `Edits`, `DatasetProfile`, and `Bake to tab` provenance) so curated
recordings are not silently double-filtered, double-resampled, or double-normalized.
Non-fatal provenance mismatches surface as amber advisories; genuinely contradictory chains
(double resample to a different rate, conflicting normalization, CSD/bipolar mismatch) fail
loudly.

A lightweight background **Signal QC** probe samples `8 × 4 s` windows without decoding the
whole file, flagging NaN/Inf bursts, flatlines, rail clipping, V/mV/µV amplitude plausibility
(with a 1-click **`Scale ×N`** profile fix), 50/60 Hz mains peaks, and Nyquist upsampling
loss. Click **Open as Recipe / Preview** to synthesize an undoable **Recipe v4** reproducing
the exact ephemeral prep in the [Recipe pane](recipe.md).

A contract that cannot be satisfied is refused rather than silently zero-padded. See
[Models](../models/#a-model-that-cannot-be-satisfied-is-refused) for why this matters.

## Run

Before running, shows a **forecast of the input tensor** — how many windows, how many rows,
how long each window, and the total size — computed from the compiled plan. During execution,
window batches are **streamed** directly from prepared channels (`PreparedSignal` +
`Pipeline::run_streaming`) so peak RAM stays proportional to the batch size rather than the
whole recording, and padded rows allocate zero memory.

**Run** is disabled with a stated reason when it cannot proceed — no model, a failed
contract, a live recording, an in-flight load/ASR pass, an unsupported `F16` manifest, or a
build without ONNX support.

While running, a phase track shows **read · prepare · load · score**, with a **Cancel** button
that stops at the next batch or graph boundary. Closing the pane mid-run also cancels the
worker. Only the scoring phase reports a true percentage; the others shimmer, because their
duration is not knowable in advance.

The whole run happens on a background thread (and finishes even if you switch tabs). When
predictions land, the pane **automatically scrolls to the top of `RESULT`**.

## Result

Presentation depends on what the model predicts (from `output.presentation` or the binary
detector heuristic).

**State sequences** — sleep staging — are drawn as a hypnogram with a probability ribbon
beneath and all six sleep-architecture metrics. Where the model predicts more finely than the
clinical epoch, a segmented control switches between the model's native resolution and 30-second
clinical epochs.

**Detections** — seizure detection — are drawn with a **threshold slider** driving an event
list, hover crosshair readout, and a matching thresholded probability lane under the EEG plot.
For an uncalibrated detector, moving this slider is how you read the result at all; see
[the zoo](../models/zoo.md) on why the raw class output can mislead.

### Post-run trust cues & annotation comparison

Beneath the prediction plot, a compact **Trust** line reports mean confidence, mean
normalized Shannon entropy, and **`BAD_*` artifact overlap %** against existing annotations.
Amber warnings appear when `BAD_*` overlap is `≥ 5%`, when a `StateSequence` collapses to a
single class (or `≥ 98%` of scored duration), or when probabilities are near-uniform
(normalized entropy `≥ 0.90`).

When the recording carries annotations, a collapsible **Compare with annotations** section
computes live agreement with zero setup:

- **State sequences:** matched epoch count, **Accuracy**, **Cohen's κ**, **Macro recall**,
  and per-class recall (mapping AASM/R&K/Sleep-EDF stage aliases, including `N4 → N3`).
- **Detections:** **ROC-AUC**, **Precision**, **Recall**, and `TP / FP / FN / TN` at the
  active threshold (updating live as you drag the slider), with an `Auto` + per-label
  reference picker.

| Action | Effect |
|---|---|
| **Export ▸ Save beside file (`_events.tsv`)** | Merge model bouts with existing recording annotations and atomically write `<prefix>_events.tsv` (`onset`, `duration`, `trial_type`, `confidence`, `source_model`) plus a companion **`<prefix>_events.json`** BIDS provenance sidecar (`PhasicProvenance`) beside the file — auto-loaded on reopen without modifying the raw recording. Prompts before overwriting an existing sidecar |
| **Export ▸ BIDS `_events.tsv`…** | Save model bouts to a chosen `.tsv` file with `confidence` and `source_model` columns, plus a companion **`_events.json`** provenance sidecar |
| **Export ▸ Epochs CSV… / Events CSV…** | Write what is on screen as RFC-4180 CSV (can be re-imported via the **Annotations** panel) |
| **Add as annotations** | Turn each bout or detected event into an editable, single-undo annotation (deduplicated) in the open session |
| **Jump to first REM** | Seek to the first REM epoch at the displayed grain |
| **Hide lane / Show lane** | Toggle the prediction lane under the EEG plot |
| **Clear** | Remove these predictions from the recording |

**Clicking any prediction seeks every plot view of that recording** (including background tabs
and linked siblings) to that moment — the main way to move from a result to the signal behind
it.

If the displayed result came from a different model than the one now loaded, or if processing
edits changed since the run, the pane flags it as stale.

## Without the ONNX feature

**The pane does not exist.** A default build has no Inference pane, no **Run model** button in
the toolbar, and no prediction lanes on the plot. Build with the feature to get them:

```sh
cargo run --features onnx
```

A build *with* the feature but **without the runtime library** is a different case: the pane is
present, and loading a model reports that the runtime is missing — see
[the ONNX runtime](../installation/onnx-runtime.md).
