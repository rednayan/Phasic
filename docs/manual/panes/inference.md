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

Runs a pretrained model over the recording and shows its predictions. The pane is four
stacked modules, each with a status light: **Model**, **Contract**, **Run**, **Result**.

## Model

With nothing loaded, offers recently used models, any installed via **Get models…**, any found
in the project's model directory, and **Load from file…**. Once loaded, **Get models…**,
**Switch**, and **Change…** stay available in the `MODEL` card header (and **Get models…** is
also in the toolbar **Run model ▾** menu). The card shows the model's name, its task, and its
provenance — including its **licence**, which for some models is a real constraint. See
[the model zoo](../models/zoo.md).

## Contract

**This is the module worth reading before you run anything.**

It reports a verdict, not a specification: the model's channel and rate requirements are
compiled against *this* recording **without decoding it**, so a mismatch is stated before any
work begins. Advisories also call out crop regions (inference scores the full recording),
hidden channels excluded by visibility filters, and incomplete ASR passes.

- **Fits** — what will be fed to the model (including per-channel scaling and resampling)
- **Failed** — what the recording lacks, by name
- **No finite recording** — a live stream has no fixed channel set to compile against

A contract that cannot be satisfied is refused rather than padded. See
[Models](../models/#a-model-that-cannot-be-satisfied-is-refused) for why this matters.

## Run

Before running, shows a **forecast of the input tensor** — how many windows, how many rows,
how long each window, and the total size — computed from the compiled plan. Worth a glance on
a long recording.

**Run** is disabled with a stated reason when it cannot proceed — no model, a failed
contract, a live recording, an in-flight load/ASR pass, an unsupported `F16` manifest, or a
build without ONNX support.

While running, a phase track shows **read · prepare · load · score**, with a **Cancel** button
that stops at the next batch or graph boundary. Closing the pane mid-run also cancels the
worker. Only the scoring phase reports a true percentage; the others shimmer, because their
duration is not knowable in advance.

The whole run happens on a background thread (and finishes even if you switch tabs). The
interface stays responsive.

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

| Action | Effect |
|---|---|
| **Export ▸ Save beside file (`_events.tsv`)** | Merge model bouts with existing recording annotations and write a BIDS-compliant `<prefix>_events.tsv` sidecar (`onset`, `duration`, `trial_type`, `confidence`, `source_model`) beside the file — auto-loaded on reopen without modifying the raw recording. Prompts before overwriting an existing sidecar |
| **Export ▸ BIDS `_events.tsv`…** | Save model bouts to a chosen `.tsv` file with `confidence` and `source_model` provenance columns |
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
