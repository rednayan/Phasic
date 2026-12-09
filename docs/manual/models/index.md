---
title: Models and inference
description: Running pretrained models over a recording — how a model is described, and what running one produces.
---

# Models and inference

```
Pane:       Inference
Requires:   `onnx` feature (off by default) + the ONNX runtime
Applies to: whatever channels the model's contract requires
```

Phasic can score a recording with a pretrained model and show the predictions alongside the
signal — sleep stages across a night, seizure probability over a long EEG, or continuous
foundation embeddings with in-app few-shot probes.

## A model is data, not code

Phasic contains no model weights. Its primary path — **Direct ONNX** — has **no dependency on
PyTorch, CUDA, or Python** (with optional GPU acceleration via CUDA, CoreML, or DirectML and
native `F32`/`F16` support). For rapid research prototyping, Phasic also supports an
out-of-process **local Python model backend (`ModelBackend::Python`)** that reuses the exact
same contract, 3D electrode coordinates, and embedding/prediction UI.

A model is an ordinary directory that Phasic reads at run time:

```
models/<name>/
  manifest.json      the contract — the only file Phasic parses
  <graph>.onnx       one or more ONNX graphs the manifest names
  _validate/         optional parity fixtures
```

The **manifest** is the whole interface. It states what the model expects — sample rate,
window length, which channels in which order — and what it emits. Phasic reads it, maps your
recording onto those requirements, runs the graph, and decodes the output.

A model that fits the existing contract needs **no changes to Phasic at all**.

## Three-layer separation

Phasic keeps three concerns cleanly apart so datasets, cleaning pipelines, and models stay
independently reusable:

```text
Raw file(s) ──► DatasetProfile ──► Recipe / Cleaning ──► ModelManifest (ONNX)
                (what it is)       (how to clean it)     (what the model wants)
```

- **`DatasetProfile`** — declarative, model-agnostic description of a headset or dataset's
  quirks (channel renames, types, scaling, virtual bipolar derivations, drops, reference,
  cap template, mains Hz). Saved per user or beside a folder as `phasic-profile.json`.
- **`Recipe v4` / Cleaning** — optional persistent cleaning (`ASR`, `Auto-ICA`, `ZapLine`,
  filters, detrend) tracked in `SignalProvenance`.
- **`ModelManifest`** — what the model expects (`reference`, `prep`, `sfreq_hz`, `window_s`,
  `groups`, `stages`, `output`).

By default, model preparation runs **ephemerally in memory** without mutating the waveform
plot, with a 1-click **Open as Recipe / Preview** button to inspect the exact prepared signal
in the [Recipe pane](../panes/recipe.md).

## What happens when you run one

1. **The contract is compiled against your recording (zero-decode).** Phasic resolves channel
   groups, applies **Smart Fit** where declared (auto-bipolar `A − B`, auto-CAR, optional
   dynamic groups, or spherical-spline electrode synthesis within a 25% safety cap), and
   checks `SignalProvenance` against BIDS sidecars and active edits to skip redundant steps.
2. **A fast Signal QC probe samples `8 × 4 s` windows** in the background (flatlines,
   clipping, NaN/Inf, V/mV/µV amplitude plausibility, mains peaks, Nyquist loss).
3. **Channels are prepared ephemerally** (unit conversion, optional bandpass/notch, resampling,
   normalization) into a compact `PreparedSignal`.
4. **Window batches are streamed** through the ONNX pipeline on a background thread so peak
   memory scales with batch size rather than the full recording.
5. **Outputs are decoded** into predictions with post-run trust cues (`BAD_*` overlap,
   entropy, collapse checks), optional 1-click annotation agreement, and companion
   `_events.tsv` + `_events.json` provenance export.

The exact same flow scales to whole BIDS datasets and plain folders via
[Batch cohort inference](../batch/#batch-cohort-inference).

## A model that cannot be satisfied is refused

If the recording lacks what the contract requires, Phasic says so **by name** rather than
running anyway.

This is the most important behaviour in this chapter. A sleep-staging model needs brain
signal; given a polysomnography recording with no EEG, the honest answer is a refusal naming
the missing group. The alternative — padding the absent channels with zeros and scoring
anyway — produces confident predictions from a tensor that is largely silence, and nothing
about the result would look wrong.

Where a model tolerates absent channels, the contract says so explicitly, and padded rows are
flagged so the model knows they are not signal.

## Channel matching

Models differ in how strictly they need channels identified, and the contract distinguishes
these cases:

| Selection | Meaning |
|---|---|
| **By kind** | "Two EOG channels, any two." Correct when montages vary between sites |
| **By name** | "Exactly C3, C4, O1, O2, in that order." Required for models trained on a fixed electrode layout |
| **Name then kind** | Named channels first, remaining rows filled by kind |
| **Alias set** | A membership test against a table of known labels, taken in recording order |

Name matching is **normalised**, so a channel labelled `EEG C3-M2` satisfies a contract
asking for `C3`. Real recordings decorate their labels with the reference, and requiring an
exact string match would reject files that are perfectly valid.

Selecting by name matters more than it might appear: for a model trained on a fixed layout,
feeding O1 into C3's row is silent nonsense that no amount of kind-matching would catch.

## Licensing

**Models carry their own licenses, which are not Phasic's.** Some are restricted — a
non-commercial license is a constraint you are obliged to know about, so the manifest records
it and Phasic surfaces it rather than leaving it in a repository you never read.

See [the model zoo](zoo.md) for the terms of each model.

This is also why Phasic does not bundle models: permissive models (`MIT`, `Apache-2.0`,
`BSD-3-Clause`) are downloaded directly as SHA-256 verified ONNX bundles from the online
catalog (`phasicapp` on Hugging Face Hub — zero Python), while non-commercial models
(`CC BY-NC 4.0`, such as SleepFM and Universal Brain) ship only as built-in `LocalConvert`
recipes that download from the authors and convert to ONNX on your own computer after you
accept their licence ([Obtaining models](zoo.md#obtaining-models)).

## Pages

- [The model zoo](zoo.md) — the shipped models, their licenses and citations
- [Manifest reference](manifest.md) — every field of the contract
- [Adding a model](adding-a-model.md) — the integration path
