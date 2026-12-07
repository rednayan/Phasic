# Model integration — the standard path

How to add a pretrained model to the app so it can score a recording and draw predictions.
The goal is a **repeatable path**: any model is integrated **in isolation**, with no dependency
on any previous integration's setup, and each new model at most *extends* the shared contract
(never hacks around it).

## Core principle: a model is **data**, not code

The app never depends on PyTorch, CUDA, or an upstream model's Python. A model ships as an
ordinary directory the app loads at runtime:

```
models/<name>/
  manifest.json      # the contract (see §3) — the only thing the app parses
  <graph>.onnx       # one or more ONNX graphs the manifest names
  _validate/         # optional: parity fixtures / expected outputs
```

A model that fits the existing `ModelManifest` needs **zero Rust changes**. If it needs a
capability the schema/pipeline lacks, that is a **pure-layer or schema extension, added once,
with tests, reusable by every later model** — see §5.

---

## 0. Prerequisite: a separate finetuning repo (external to this one)

**The first step for most models is to spin up a training/finetuning repo *outside* Phasic**
that produces the final weights. This is deliberate, and it mirrors the boundary the export
scripts already draw ("it needs PyTorch and the upstream repo's own model code, neither of
which the app should ever depend on").

Why external:

- **Dependency hygiene.** Training pulls torch/CUDA, the upstream model repo, dataset tooling,
  experiment tracking — none of which belong in a Rust desktop app's tree or git history.
- **Iteration.** Finetuning is experimental (sweeps, many runs). That churn must not touch the
  app repo.
- **Provenance.** The finetuning repo *is* the reproducible origin of the weights.

**What lives where:**

| Concern | Where | Notes |
|---|---|---|
| Upstream model code + checkpoint | external repo | vendored or a git submodule |
| Dataset prep (EDF→tensors, montage, resample) | external repo | this defines the parity target |
| **Finetuning → final checkpoint** | external repo | GPU, sweeps, configs |
| **Export → `models/<name>/` (onnx + manifest)** | **external repo** | needs upstream class + checkpoint; emits the shippable bundle |
| Runtime (load + score) | Phasic | consumes only `models/<name>/` |
| Port-parity check (`validate_<name>.py`) | Phasic `scripts/` | drives the *Rust* build; may import the reference via the external repo |

**Recommendation: one "model-zoo" training repo with a subdir per model**, not one repo per
model — so the shared export/manifest-writing/verification tooling is written once and reused.
The training side gets its own "standard path" the same way the app does.

**The artifact contract (the only thing that crosses the boundary):** a `models/<name>/`
directory containing a valid `manifest.json` and the `.onnx` graphs it references, having
passed the export self-verification (§2). Drop it into Phasic; nothing else transfers.

---

## 1. The three scripts

Each model gets three self-contained `uv` scripts (PEP 723 header, pinned deps, CPU torch):

| Script | Home | Job |
|---|---|---|
| `export_<name>.py` | external repo | Load upstream code + checkpoint → wrap for shape-agnostic ONNX (dynamic batch/window/channel axes) → **bake model-specific preprocessing & output-shaping into the graph** → export → **self-verify elementwise vs PyTorch on a reference recording** → write `manifest.json`. A mismatch fails the script. |
| `validate_<name>.py` | Phasic `scripts/` | Run the PyTorch reference **and** the Rust pipeline on a **real annotated recording**. Assert track/label **parity** (port faithfulness — should be ~exact; any gap is a port bug). *Separately*, report accuracy vs ground truth (model quality). Keep the two questions apart. |
| `benchmark_<name>.py` | either | Throughput / latency on CPU. |

The existing `scripts/export_sleepfm.py`, `validate_sleepfm.py`, `benchmark_sleepfm.py` are the
reference implementations of this shape.

---

## 2. Export: what the graph must carry

The exported `.onnx` is a black box to the app, so **anything the app's pipeline can't express
must be baked into the graph**:

- **Shape-agnostic tracing.** Export with dynamic axes for batch, window count, and (if the
  model is set-based) channel count. Watch for opset gaps: SleepFM needed a newer torch than
  upstream pins because the old exporter had no symbolic function for an op on the attention
  path (`aten::unflatten`). Spectrogram tokenizers using `torch.stft` need **opset ≥ 17**.
- **Self-verification is mandatory.** After export, run every graph under onnxruntime on a
  reference recording and compare elementwise against PyTorch. The manifest is only trustworthy
  because this passed.
- **Provenance** rides along as a `_license` key in the manifest (unknown `_`-prefixed keys are
  ignored by the parser).

---

## 3. The manifest — schema cheat-sheet

`ModelManifest` (see `src/infer/manifest.rs`) is the whole contract. Fields that carry weight:

### `input`
- `sfreq_hz` — rate the model was trained at; the recording is resampled to it.
- `window_s`, `hop_s` — **seconds** (not samples). `hop == window` = non-overlapping epochs.
- `pad_last` — emit a final zero-padded partial window vs drop the remainder.
- `patch` — optional ViT-style sub-window patching of the time axis (only if the *graph*
  expects a patched shape).
- `resample` — `Polyphase` (default, better) or `Linear`. State it **only to match a specific
  training pipeline** (SleepFM uses `Linear` for reference parity). Verify what the reference
  data-prep used — mismatched resampling is a silent parity bug.
- `normalize` (`Off` / `ZScore` / `Robust`) + `clamp` (`Some(σ)` or **`null` = no clamp**).
  Applied **after** resampling, **globally per channel over the whole recording** — see the
  normalization rule in §4.
- `dtype` — `F32` / `F16` (`F16` is currently rejected at load time).
- `input_name` — ONNX input name; empty = the graph's first input.
- `reference` — expected EEG spatial reference (`Any` default, `Monopolar`, `Average`, `Bipolar`); `Average` auto-derives CAR and `Bipolar` auto-derives `A − B` from monopolar/CAR EEG.
- `prep` — optional declarative signal preparation (`bandpass_hz`, `filter_order`, `notch` `AutoMains`/`Fixed`, `notch_q`, `unit`, `filter_scope`, `window_norm`: `ZScore` / `Robust` / `QuantileAbs` / `MinMax`), executed ephemerally while honouring `SignalProvenance`.
- `qc_guidance` — optional advisory flags (`warn_if_asr_applied`, `warn_if_ica_applied`, `repair_bad_channels`, `max_interpolated_frac`).

### `groups` (tensor row order)
One modality slot each. A channel is claimed by the **first** matching group. Top-level
`min_groups` (default `1`) sets the minimum number of non-empty groups when dynamic groups
are optional.
- `count` — fixed row count, or **`null` = dynamic** (take every matching channel, pad nothing
  — the honest description of a set-based encoder).
- `select` — how channels are picked:
  - `Kinds { kinds }` — any channel of these kinds, in recording order ("2 EOG, don't care
    which").
  - `Names { names }` — **exactly** these, in this order. Required for fixed-layout models
    (montage-specific). Matching is name-normalized (`"EEG C3-M2"` satisfies `"C3"`).
  - `NamesThenKinds` — named first (positional), rest filled by kind.
  - `AnyOf { names, kinds }` — `names` is an **alias set** (membership test), not a layout;
    remaining rows filled by kind.
- `on_missing` — `Pad` (zero-fill + mask flags it), `Interpolate` (Perrin spherical-spline
  synthesis from `≥ 4` positioned same-reference EEG donors, default 25% safety cap), `Error`
  (refuse by default, with inline UI opt-in spline toggle).
- `input_name` — if set on **every** group, the graph takes **one tensor per group**
  (multimodal); all-or-nothing.
- `optional` — when `true` on a dynamic group (`count: null`), matching zero channels omits
  the group, skips its encoder, and masks its embedding slot in `Sequence` stages.

### `stages` (pipeline)
Empty = **v1**: one graph over the whole tensor. Otherwise a list of graphs, each consuming the
last. The distinction is about **batching** and is load-bearing:
- `Windows { graph }` — one call per batch of windows (windows are independent → batch freely).
- `PerGroup { graph, single_channel? }` — same graph run per group; `single_channel` is a
  second export for one-channel groups whose code path genuinely differs (not an optimization).
- `Sequence { graph }` — **one call over the whole recording**; a temporal model that must see
  all of it at once. Never batched — batching truncates its context and silently corrupts the
  result.

Each `GraphRef` names its `.onnx` (relative to the manifest), its `inputs` (`Data` or `Mask`
with `padding_is_true` + dtype `F32`/`Bool`), and its `output`.

### `output`
- `kind` — `Logits` (softmaxed), `Probs` (as-is), `Regression`, `Embedding`.
- `dim` — class count / embedding width.
- `labels` — index-aligned class names (drives the legend + track colours).
- `span_s` — **seconds per output row.** `null` = one row per window. `Some(s)` for a model
  predicting **finer than it reads** (SleepFM reads 300 s, emits a class every 5 s). Getting
  this wrong stretches the whole track.

---

## 4. Generalizable rules (patterns for every model)

1. **Standard per-window normalization, bandpass, notch, and voltage scaling → declare in `input.prep`** (e.g. `window_norm: QuantileAbs { q: 0.95, eps: 1e-8 }`, `bandpass_hz`, `notch`, `unit`). Only genuinely custom or non-standard schemes need to be baked into the ONNX graph with `normalize: "Off"`.
2. **Binary / sigmoid heads → export as 2-column logits** (e.g. `[0, z]`), so the app's
   softmax-decode + `labels` work unchanged. A single-logit output does not decode as
   classification.
3. **Fixed-montage models → declare `input.reference`** (`"Bipolar"`, `"Average"`, or `"Monopolar"`). The compiler matches native bipolar directly and auto-derives bipolar `A − B` pairs or CAR from monopolar/CAR recordings (with optional Perrin spherical-spline synthesis of missing electrodes before subtraction).
4. **Self-verify at export; parity-check on a real recording.** No exceptions.
5. **License provenance in `_license`.**

---

## 5. Extension points (when the contract isn't enough)

Add the capability **once, in the correct pure layer, with tests** — then every future model
reuses it. Already shipped in Inference v2: `input.reference` (auto-bipolar/CAR), Perrin
spherical-spline `on_missing: Interpolate`, `groups[].optional` + `min_groups`, `input.prep`
(bandpass, notch, unit conversion, per-window `window_norm`), `input.qc_guidance`, and
streaming `PreparedSignal` / `Pipeline::run_streaming`. Remaining candidates for future models:

- **Geometry / vocab / event-locked inputs** (`InputRole::{Coords, VocabIds, ChannelKind}` and
  `Triggered` epoch segmentation) for next-gen coordinate-aware or ERP/MI foundation models.
- **`Dtype::F16` + hardware execution providers** (CUDA / CoreML / DirectML with CPU fallback).
- **A `Sigmoid`/binary `OutputKind`** — alternative to the 2-logit export wrapper.

Never special-case a model in the runtime. If it doesn't fit, extend the contract.

---

## 6. Worked example — BIOT: abnormal-EEG detection (TUAB)

Repo: <https://github.com/ycq091044/BIOT> — *Biosignal Transformer* (NeurIPS 2023), **MIT**.
A good second model because it exercises the extension mechanism.

**Verified from the repo** (`utils.py`, `run_binary_supervised.py`, README):

| Fact | Value |
|---|---|
| License | **MIT** (code + SSL weights). TUAB data has its own TUH terms. |
| Rate | **200 Hz** |
| Channels | **16 bipolar, TUH `01_tcp_ar`**: `FP1-F7, F7-T7, T7-P7, P7-O1, FP2-F8, F8-T8, T8-P8, P8-O2, FP1-F3, F3-C3, C3-P3, P3-O1, FP2-F4, F4-C4, C4-P4, P4-O2` |
| Window | **10 s = 2000 samples**, non-overlapping |
| Normalize | per-channel, **per-window** `X / (quantile₀.₉₅(|X|, axis=time) + 1e-8)` |
| Input | `(B, 16, 2000)` float32 |
| Output | **single logit** `(B, 1)`, `BCEWithLogits` → P(abnormal) |
| Ready checkpoint? | **No TUAB classifier shipped** — only SSL encoders (`EEG-PREST-16-channels.ckpt`, …); the script *finetunes* a head. |

### Draft manifest

Single graph — BIOT's encoder + head fuse into one `classifier.onnx`, so `stages: []`.

```jsonc
{
  "version": 2,
  "name": "BIOT — abnormal EEG (TUAB)",
  "input": {
    "sfreq_hz": 200, "window_s": 10, "hop_s": 10, "pad_last": false, "patch": null,
    "resample": "Polyphase",      // vs their per-window scipy FFT prep: measured, §6b — keep
    "normalize": "Off",           // per-window p95 norm is baked into classifier.onnx
    "clamp": null, "dtype": "F32", "input_name": "x"
  },
  "groups": [
    { "name": "eeg16", "count": 16, "on_missing": "Error", "input_name": "",
      "select": { "Names": { "names": [
        "FP1-F7","F7-T7","T7-P7","P7-O1","FP2-F8","F8-T8","T8-P8","P8-O2",
        "FP1-F3","F3-C3","C3-P3","P3-O1","FP2-F4","F4-C4","C4-P4","P4-O2" ] } } }
  ],
  "stages": [],
  "output": {
    "kind": "Logits", "dim": 2, "labels": ["normal","abnormal"],
    "output_name": "logits", "span_s": null   // one prediction / 10 s → abnormality track over time
  },
  "_license": "MIT (code+weights). TUAB data has its own TUH terms.",
  "_notes": "requires TCP-AR bipolar montage; per-window p95 norm baked in graph"
}
```

`span_s: null` + 10 s windows gives a **time-resolved abnormality track** in the timeline hero
(where does it look abnormal), not just one label — a strong demo.

### What `export_biot.py` must do

1. **Fuse encoder + head → one `classifier.onnx`** (single forward — simpler than SleepFM's
   3-graph split).
2. **Bake the per-window normalization into the graph** (`x = x / (p95(|x|, dim=time) + 1e-8)`
   as the first op); set `normalize: "Off"`. *Gotcha:* if `torch.quantile` won't export,
   implement p95 via `sort`/`topk`.
3. **Wrap the single logit → 2 columns** so `dim: 2` + `labels` decode cleanly.
4. **Export gotcha:** BIOT's tokenizer is spectrogram-based — verify whether it calls
   `torch.stft` (needs opset ≥ 17), the BIOT analogue of SleepFM's `aten::unflatten` snag.

### The two real frictions

- **⚠️ No ready classifier → finetune first (Step 0).** BIOT ships the SSL *encoder*;
  `run_binary_supervised.py` loads it and trains a TUAB head (BCE) but doesn't cleanly export
  the result. So the external repo must **finetune on TUAB** (public data) → then export.
  *(Or find a community-released finetuned checkpoint to skip training — worth a search.)*
- **⚠️ Fixed bipolar montage.** The contract selects channels but can't derive bipolar pairs.
  The reference montage + resample happen in BIOT's offline **EDF→pickle prep** (read that, not
  just the loader — it defines the parity target). Interim: user applies the TCP-AR preset
  before running. Proper: add the `montage` contract extension (§5).

### Validation plan

`validate_biot.py` in Phasic `scripts/`: run the PyTorch reference and the Rust pipeline on the
same annotated TUAB record; assert per-window logit/label parity (port faithfulness), and
separately report abnormal/normal accuracy vs the record's label (model quality).

---

## 6b. Shipped: BIOT — seizure detection (CHB-MIT)

TUAB is gated behind a signed data-use agreement, so the **first BIOT model actually shipped is
CHB-MIT seizure detection** — one-click open on PhysioNet, and its EDFs carry the 16 bipolar
channels *natively*, so the §6 montage friction disappears entirely (the manifest selects them
by name; no preset, no `montage` extension needed). Same architecture, window and rate as the
TUAB draft above. `models/chbmit/` + `scripts/validate_chbmit.py`.

### Two contract questions this answered

**1. Resample parity — measured, no longer assumed.** §6 left a `// VERIFY` on `Polyphase`.
Now quantified on a real annotated hour (`chb01_03.edf`, seizure 2996–3036 s), by running
*three* pipelines instead of two so a nonzero result names its own cause:

| | isolates | result |
|---|---|---|
| torch + reference prep **vs** onnx + reference prep | the exported graph | **6.3e-08** |
| onnx + reference prep **vs** the Rust pipeline | the resample choice | **2.6e-02** max, 1.9e-04 mean |
| torch **vs** Rust (end to end) | what a user gets | 2.6e-02 |

So the graph is exact and *all* of the difference is preprocessing: upstream FFT-resamples each
10 s window independently (an artifact of storing one pickle per window), while the manifest
polyphase-resamples the whole recording and then windows it. **Verdict: accept it.** The gap
moves AUROC by 2 of 1775 ranking pairs (0.9825 → 0.9814), and continuous polyphase is the
*cleaner* operation — per-block FFT resampling introduces an edge artifact at every window
boundary. Adding an "FFT, per-window" `Resample` variant would grow the contract for nothing.

**Generalizable:** a parity harness should decompose into graph-vs-preprocessing. One combined
number tells you something is wrong but never which half, and the two have opposite verdicts —
a graph gap is always a bug, a prep gap is usually a documented choice.

### The real gap this exposed: argmax is wrong for a detector

The head is trained with BCE on ~1% positives, so it is **well-ranked but badly calibrated**:
on the validation record the seizure windows rank 1st, 2nd, 3rd, 6th and 36th of 360 (AUROC
0.98 in-sample) while `P(seizure)` peaks at **0.14** — never crossing 0.5. `Logits` decode →
`argmax` → `merge_runs` therefore collapses the hour into a single `non_seizure` bar. The
pipeline is perfect and the output is useless.

Two consequences for the contract, both beyond one model:

- **A detector's output is a score, not a class.** `Predictions` already carries `probs`; the
  *track* must be able to draw them as a continuous curve. Rendering a 1%-prevalence binary
  model as argmax segments discards the only thing it computed well.
- **Class agreement is a degenerate parity metric.** Both sides call every window
  `non_seizure`, so an argmax diff reports a triumphant 100% while the probabilities underneath
  are free to disagree by any amount. `validate_chbmit.py` compares probabilities for exactly
  this reason — worth copying for any imbalanced binary model.

---

## 7. Per-model checklist

- [ ] **Step 0:** external finetuning repo (subdir in the model-zoo) → final checkpoint.
- [ ] Read the upstream **data-prep** step — it defines resample, montage, normalization
      (the parity target), not just the training loader.
- [ ] `export_<name>.py`: shape-agnostic export, bake non-expressible preprocessing + output
      shaping into the graph, **self-verify vs PyTorch**, emit `models/<name>/`.
- [ ] Author `manifest.json` per §3; add a `_license` note.
- [ ] Does it fit the contract? If not, extend a **pure layer once, with tests** (§5) — never
      special-case the runtime.
- [ ] Drop `models/<name>/` into Phasic; it loads with no Rust change (or the one extension).
- [ ] `validate_<name>.py`: prove port parity on a real recording; report model quality
      separately.
- [ ] `benchmark_<name>.py`: confirm CPU throughput.
