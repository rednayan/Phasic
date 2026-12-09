---
title: Adding a model
description: The path from an upstream checkpoint to a model Phasic can run.
---

# Adding a model

Adding a model is a **repeatable path**, not an integration project. Each model is integrated
in isolation, depends on no previous model's setup, and at most *extends* the shared contract
rather than working around it.

A model that fits the existing contract needs **no changes to Phasic**.

Phasic supports two integration paths depending on your goal:

- **Path A — Native ONNX (`"backend": "Onnx"`, recommended for distribution):** zero Python at
  runtime, fast cold start, GPU acceleration (CUDA / CoreML / DirectML), `F32` or `F16`, and
  1-click install from a `catalog.json` (permissive models) or built-in `LocalConvert` recipe
  (CC BY-NC models). See existing exporters in `scripts/export_cbramod.py`,
  `scripts/export_labram.py`, `scripts/export_universal_brain.py`, and
  `scripts/publish_hf_model.py`.
- **Path B — Local Python model (`ModelBackend::Python`, fastest for prototyping):** drop a
  `manifest.json` + `predict.py` folder onto disk and import it via **Models ▸ Import folder…**.
  Phasic runs the exact same `PreparedSignal` contract, passes real channel kinds and 3D
  electrode coordinates (`rec.channels[i]["pos"]`), supports warm persistent workers
  (`phasic.serve`), and decodes both predictions (`rec.set_predictions`) and foundation
  embeddings (`rec.set_embeddings`).

## Path A: Native ONNX (the shape of the work)

### 0. Training happens elsewhere

Producing the weights belongs in a separate repository, outside Phasic. It needs PyTorch and
the upstream project's own model code — neither of which Phasic has or wants.

This boundary is the point. Phasic consumes a directory; how that directory was produced is
not its concern.

### 1. Export to ONNX

An export script loads the upstream code and checkpoint, wraps the model for shape-agnostic
ONNX export, and writes `models/<name>/`.

The exported graph is a black box to Phasic, so **only preprocessing Phasic's contract cannot
express needs to be baked into the graph** — custom spectral transforms, learnable tokenizers,
or model-specific reshaping. Standard front-end steps (`input.reference` for CAR/bipolar
derivation, `input.prep` for bandpass, notch, voltage unit conversion, and per-window
normalization, `input.qc_guidance`, `groups[].optional`, and `min_groups`) can be declared
directly in `manifest.json`.

Export with **dynamic axes** for batch, window count, and — for a set-based model — channel
count. A graph with a frozen batch size cannot be run in batches.

**Self-verification is mandatory.** After exporting, run every graph under ONNX Runtime on a
reference recording and compare elementwise against PyTorch. A mismatch fails the export. The
manifest is only trustworthy because this check passed, and the result is recorded in the
manifest so the interface can show it.

### 2. Write the manifest

Describe the contract: rate, window geometry, channel groups, output. See the
[manifest reference](manifest.md).

Derive the values from the upstream **data preparation** step, not just the training loader.
Data prep defines the resampling, montage and normalization that constitute the parity
target — get these from the code that produced the training tensors.

Record `_license` and `_source`. A restrictive licence is something users are obliged to
know, and it travels with the model only if you write it here.

### 3. Check it fits

If the model needs something the contract cannot express, **extend a pure layer once, with
tests** — never special-case the runtime for one model. An extension made properly is
reusable by every later model; a special case is a debt paid by the next person.

### 4. Drop it in

Place `models/<name>/` where Phasic can find it. It loads with no rebuild.

### 5. Validate

A validation script runs the PyTorch reference **and** Phasic's pipeline on a real annotated
recording, and keeps two questions apart:

**Port parity** — do the two pipelines agree? They should agree almost exactly. Any gap is a
bug in the port.

**Model quality** — how good is the model against ground truth? A separate question, with a
metric appropriate to the task.

Conflating these makes a poor result uninterpretable: you cannot tell a faithful port of a
mediocre model from a broken port of a good one. See [Correctness](../correctness/) for how
the shipped models are validated.

### 6. Benchmark

Confirm CPU throughput is acceptable for the recording lengths you care about.

## Checklist

- [ ] External repository produces the final checkpoint
- [ ] Upstream **data-prep** read, and the parity target understood
- [ ] Export script: shape-agnostic, preprocessing baked in, **self-verified against PyTorch**
- [ ] `manifest.json` written, with `_license` and `_source`
- [ ] Contract fits — or one pure layer extended, with tests
- [ ] Model directory loads with no Rust change
- [ ] Validation script proves port parity; quality reported separately
- [ ] Benchmark confirms throughput

## Practical notes

**Opset versions matter.** A spectrogram tokenizer using `torch.stft` needs opset 17 or
newer. Some models require a newer PyTorch than upstream pins, because older exporters lack
symbolic functions for operations on the attention path.

**Unknown `_`-prefixed manifest keys are ignored**, so an exporter may record whatever
provenance it likes without breaking compatibility.

## Path B: Prototyping with a local Python model

To test a PyTorch model inside Phasic before writing an ONNX exporter, create a folder with
`manifest.json` and `predict.py`:

```json
{
  "version": 2,
  "name": "My PyTorch Prototype",
  "backend": { "Python": { "script": "predict.py", "python": "uv", "persistent": true } },
  "input": { "sfreq_hz": 200.0, "window_s": 4.0, "hop_s": 4.0, "pad_last": false, "normalize": "ZScore", "clamp": 16.0, "dtype": "F32" },
  "groups": [{ "name": "eeg", "count": null, "select": { "Kinds": { "kinds": ["Eeg"] } }, "on_missing": "Error", "input_name": "", "optional": false }],
  "output": { "kind": "Embedding", "dim": 128, "labels": [] }
}
```

In `predict.py`, wrap your handler with `phasic.serve(predict_one)` (supports PEP 723
`# /// script` dependencies when `"python": "uv"`), slice windows using `rec.model["starts"]`
and `rec.model["window_len"]`, read optional unit-sphere 3D electrode coordinates from
`rec.channels[i].get("pos")` (multiply by `0.085` for meters), and emit either
`rec.set_predictions(...)` or `rec.set_embeddings(...)`. Load the folder via **Load from
file…** or **Models ▸ Import folder…** — Phasic will prompt once to trust the script's
SHA-256 before running it.
