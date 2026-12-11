---
title: The model zoo
description: The models Phasic can run, what each requires, and the licence and citation each carries.
---

# The model zoo

Models are not part of Phasic and are **not included in the application**. Each is obtained
separately — usually with **Get models** (below) — and each carries its own licence.

**Read the licence before using a model.** Phasic can run a model; it cannot grant you the
right to use it for your purpose. A non-commercial licence means exactly that, whatever you
are using Phasic itself for.

Phasic reads the licence from each manifest and shows it in the inference pane, so the terms
travel with the model rather than living only in a repository you cloned once.

---

## Direct download models (permissive — zero Python)

These models carry permissive licences and are installed directly as SHA-256 verified ONNX
bundles from the online **`phasicapp` Hugging Face catalog** — no Python or conversion step
required.

### BIOT — seizure detection (CHB-MIT)

```
Task:      Seizure detection
Classes:   non_seizure, seizure
Input:     200 Hz, 10 s windows, non-overlapping, Bipolar reference
Groups:    eeg16 — exactly 16 EEG bipolar channels (TCP AR)
Graphs:    1 stage (16 MB ONNX)
Licence:   BIOT code + SSL encoder: MIT
           CHB-MIT data: Open Data Commons Attribution License v1.0
Source:    https://github.com/ycq091044/BIOT
           https://physionet.org/content/chbmit/1.0.0/
```

A single-stage classifier over a fixed 16-channel TCP AR bipolar montage
(`input.reference: "Bipolar"`). Recordings that already contain native bipolar pairs match
directly; **monopolar or CAR recordings automatically derive the 16 `A − B` bipolar pairs**
via Smart Fit (verified `< 1e-5` logit parity against native bipolar inputs).

#### Required citation

The training data is open but **attribution-licensed**. Work using this model should cite:

- Shoeb (2009) — the CHB-MIT scalp EEG database
- Goldberger et al. (2000) — PhysioNet

#### On interpreting the output

**This model is badly calibrated and you should not read its class output directly.** It was
trained on roughly 1.1% positives and labels effectively every window `non_seizure`.

Use the **probabilities**, not the class. Quality is properly measured by AUROC — a ranking
metric — because accuracy at 1% prevalence is satisfied by always answering "no" (when
reference seizure annotations are present, open **Compare with annotations** in the `RESULT`
card to read live ROC-AUC, precision, and recall at the active threshold). The published
cross-patient result for this model on CHB-MIT is around 0.7 AUROC, which is what to expect.

This is a property of the model, not of Phasic's port; the port is verified separately. See
[Correctness](../correctness/).

---

### CBraMod — EEG foundation encoder

```
Task:      Foundation embeddings (arbitrary scalp EEG montage)
Output:    200-D embedding vector per 4 s window (1 s patches)
Input:     200 Hz, 4 s windows, 0.3–75 Hz bandpass, AutoMains notch, µV
Groups:    eeg — dynamic (any number of EEG channels)
Graphs:    1 stage (20 MB ONNX)
Licence:   MIT / BSD-3-Clause (Braindecode port)
Source:    https://github.com/wjq-learning/CBraMod
           https://huggingface.co/braindecode/cbramod-pretrained
```

A criss-cross attention EEG foundation encoder with asymmetric conditional positional
encoding. Accepts any scalp EEG channel count without requiring 3D coordinates or a fixed
montage, and emits 200-D window embeddings usable with Phasic's built-in **Few-Shot Probes**
(`Cosine prototype` / `Ridge linear`) and `.f32/.json` matrix export.

---

### LaBraM — EEG foundation encoder

```
Task:      Foundation embeddings (10-20 / 10-10 scalp EEG)
Output:    200-D embedding vector per 4 s window (1 s patches)
Input:     200 Hz, 4 s windows, 0.1–75 Hz bandpass, AutoMains notch, µV
Groups:    eeg — dynamic EEG channels mapped via 10-20/10-10 vocabulary IDs
Graphs:    1 stage (23 MB ONNX)
Licence:   MIT
Source:    https://github.com/935963004/LaBraM
           https://huggingface.co/braindecode/labram-pretrained
```

Large Brain Model EEG foundation encoder using `InputRole::VocabIds` to pass canonical
10-20 / 10-10 channel identity tokens alongside the signal. Emits 200-D embeddings per 4 s
window for in-app few-shot probing or downstream export.

---

## Built-in local-convert models (CC BY-NC 4.0 — non-commercial research only)

Because **CC BY-NC 4.0** prohibits commercial redistribution, Phasic never ships or hosts
these weights or ONNX graphs. Instead, Phasic ships pinned local-convert recipes that
download directly from the authors and convert to ONNX on your own computer after you accept
their licence.

### SleepFM — clinical sleep staging

```
Task:      Sleep staging
Classes:   Wake, N1, N2, N3, REM
Input:     128 Hz, 300 s windows, non-overlapping
Groups:    BAS (brain, required), RESP / EKG / EMG (optional, min_groups: 1) — all dynamically sized
Graphs:    2 stages (41 MB ONNX)
Licence:   CC BY-NC 4.0 — NON-COMMERCIAL USE ONLY
Source:    https://github.com/zou-group/sleepfm-clinical
```

A multimodal foundation model: it encodes brain, respiratory, cardiac and muscle channels as
separate modality inputs before a sequence staging head. `BAS` (brain) is required, while
`RESP`, `EKG`, and `EMG` are marked **`optional: true`** (`min_groups: 1`), so **EEG-only or
partial PSG recordings run cleanly** — empty optional groups skip the encoder and are masked
out in `staging.onnx` (verified mask-invariant).

Each group is **dynamically sized** — it takes whatever matching channels the recording has
and sizes itself to them, rather than padding to a fixed width. This is the honest
description of an encoder whose channel axis is genuinely variable.

Five-minute windows mean a short recording may produce no predictions at all.

#### Licence constraint

**CC BY-NC 4.0 prohibits commercial use.** This covers using the model in the course of
commercial activity, not only selling it. If your use is commercial in any sense, this model
is not available to you regardless of what you paid for anything else.

Phasic detects the non-commercial marker in the manifest and flags it in the interface.

#### On accuracy

Expect agreement with human scoring in the **70–80%** range. That is not a shortfall: human
inter-scorer agreement on sleep staging is itself only around 82%. Agreement near 100% would
indicate the evaluation labels had leaked into the input, not that the model is excellent.

---

### Universal Brain (`xtiny`) — EEG foundation encoder

```
Task:      Foundation embeddings (arbitrary EEG montage with 3D coordinates)
Output:    128-D embedding vector per 8 s window (4 s hop, 0.5 s CNN patches)
Input:     200 Hz, 0.1–75 Hz bandpass, 50/60 Hz notch, Robust norm (±20), µV
Groups:    eeg — dynamic (any number of EEG channels, automatic 3D coords in meters)
Graphs:    1 stage (7 MB ONNX, 1.82M EEG parameters)
Licence:   Code: MIT · Pretrained weights: CC BY-NC 4.0 — NON-COMMERCIAL USE ONLY
Source:    https://github.com/facebookresearch/universal-brain
           https://huggingface.co/facebook/universal-brain-xtiny
```

Meta's Universal Brain EEG encoder, exported as a compact 7 MB ONNX graph taking both signal
(`x: [B, C, 1600]`) and per-channel 3D electrode coordinates (`InputRole::Coords { frame: "Meters" }`,
automatically populated from Phasic's 10-20 / 10-10 electrode registry, with `[0, 0, 0]` mapped
to the model's learned unknown-position embedding). Emits 128-D embeddings per 8 s window for
Phasic's built-in **Few-Shot Probes** and `.f32/.json` export.

Conversion verifies both the pinned GitHub repository `LICENSE` and the pinned Hugging Face
`model.safetensors` SHA-256 before exporting and checking PyTorch-vs-ONNX parity across 8-,
19-, and 64-channel inputs (`max_abs_err ≤ 1e-4`).

---

## Obtaining models

```
Tab:        Models (Model Library workspace tab; shows Models · N% while installing)
Opened by:  Welcome screen Manage / Get Models…, toolbar Run model ▾ ▸ Get models…, or Inference ▸ MODEL ▸ Get models…
Requires:   onnx
Network:    GitHub (the model's authors), the uv release, the Python package index
```

The **Model Library (`Models` tab)** is a document-independent workspace tab designed to
scale across many models. It automatically refreshes the online `phasicapp` catalog when
opened (falling back smoothly to your local cache when offline, with a manual **Check
updates** button and custom catalog URL support via **Catalog ▾**). Browse installed and
available models with fuzzy search across names, tasks, licences, and categories, scope
(**All** / **Ready** / **Available**), task category, modality, licence (**All licences** /
**Commercial OK** / **Non-commercial**), and live **Fits file** filtering against the open
recording.

Select a model to inspect its contract, licence, and citation, then click **Install**. A model
whose licence forbids commercial use cannot be installed until you tick *"I will use this
model only for non-commercial purposes"*. Once installed, click **Use now** to load it into
the Inference pane (side-docked beside your recording) or **Batch…** to score a folder/BIDS
dataset.

Phasic supports two installation routes depending on a model's licence:

1. **Direct ONNX download** *(permissive licences — BIOT, CBraMod, LaBraM)*: downloads the
   pinned `manifest.json`, `.onnx` graph(s), and `LICENSE` directly over HTTPS with resumable
   HTTP Range support and strict byte-size + SHA-256 verification. **Never invokes Python or
   `uv`.**
2. **Local convert** *(CC BY-NC 4.0 licences — SleepFM, Universal Brain)*: Phasic ships only
   a pinned recipe (upstream commit, SHA-256 of pinned files, and a locked `uv` converter
   script) and runs the conversion on your own computer:

| Step | What happens |
|------|--------------|
| Getting conversion tools | Uses `uv` from `<user_dir>/tools/uv/` or `PATH` (0.9.21 or newer, the version the converter is tested with); otherwise downloads the pinned `uv` archive (`.tar.gz` on Linux/macOS, `.zip` on Windows) and verifies its SHA-256 hash |
| Downloading from the authors | Fetches the authors' source archive at the pinned commit (and pinned Hugging Face weights when applicable) |
| Verifying files | Unpacks **only** the pinned files and checks each against its hash. A mismatch stops the install; nothing unverified is ever run |
| Converting and checking accuracy | Runs the converter in an isolated Python environment (`UV_CACHE_DIR` and `HF_HOME` scoped inside `<user_dir>/tools`). It exports ONNX and compares every graph against the original PyTorch model; a mismatch is not installed |
| Installing | Records the licence, attribution, source commit, install time and the time you accepted the licence in the manifest, puts the authors' `LICENSE` beside it, and moves the model into place in one step |

Installed models live in your user data directory (`~/.local/share/phasic/models` on Linux,
`~/Library/Application Support/Phasic/models` on macOS, `%APPDATA%\Phasic\data\models` on
Windows) and appear in the Inference pane's **MODELS** list. When a model is loaded, the line
under its name says where that copy came from.

For **Local convert** recipes, the first install downloads Python, PyTorch, and upstream
checkpoints into `<user_dir>/tools` (~1.4 GB for SleepFM, ~2.4 GB for Universal Brain). Later
installs reuse them. **Free conversion tools** in the **Models** tab deletes those temporary
caches (`uv` + `HF_HOME`); installed ONNX models stay.

Other routes, from the same tab:

- **Import converted folder…** — install a model directory (one with a `manifest.json`)
  converted on another machine. For offline computers.
- **Save converter…** — save the conversion script and copy the terminal commands to the
  clipboard, to run the conversion yourself. Run by hand, the hash checks are yours to do.

`PHASIC_USER_DIR` overrides the user data directory (see
[Environment variables](../appendices/environment.md)).

Models can still be exported by hand with the scripts in `scripts/` and placed in the
project's `models/`. The list tags these **dev copy**; a model opened with **Load from file…**
is tagged **from file**. When the same model exists in several places it is listed once, and
the installed copy is the one that runs.

Because models are data, a model directory can be copied between machines and will work
wherever Phasic can find it. See [File layout](../installation/file-layout.md).
