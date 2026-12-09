---
title: Manifest reference
description: Every field of the model contract.
---

# Manifest reference

`manifest.json` is the only file Phasic parses when loading a model. It describes what the
model expects and what it emits.

## Top level

| Field | Meaning |
|---|---|
| `version` | Contract version (`2` for current manifests) |
| `name` | Human-readable name, shown in the interface and in errors |
| `backend` | Execution backend: `"Onnx"` *(default)* or `{"Python": {"script": "predict.py", "python": "uv" \| null, "persistent": true}}` for local out-of-process Python models |
| `input` | Sample rate, window geometry, segmentation, resampling, spatial reference, optional prep & QC guidance |
| `groups` | Channel groups, **in tensor row order** |
| `min_groups` | Optional minimum number of non-empty groups required when dynamic groups are marked `optional: true` (default `1`) |
| `stages` | Graphs to run in sequence. Omitted means a single graph over the whole tensor |
| `output` | What the model emits and how to read it |
| `_license` | Licence text, shown to the user |
| `_source` | Where the model came from — URL or citation |
| `_verified` | Free-form verification record (parity vs reference implementation) |

Underscore-prefixed fields describe the *model* rather than the contract, and nothing in the
compilation reads them. They are parsed rather than ignored because two are load-bearing for
the user: a restrictive licence is a constraint they must know about, and a parity
measurement is the only evidence the interface can offer that a graph still computes what its
author trained.

## `input`

| Field | Meaning |
|---|---|
| `sfreq_hz` | The rate the model was trained at. The recording is resampled to it |
| `window_s` | Window length **in seconds** |
| `hop_s` | Stride between window starts. Equal to `window_s` for non-overlapping epochs |
| `pad_last` | Emit a final zero-padded partial window instead of dropping the remainder |
| `patch` | Optional sub-window patching of the time axis |
| `resample` | Which resampler to use (`Polyphase` default, or `Linear`) |
| `normalize` | Per-channel normalization (`Off`, `ZScore`, or `Robust`), applied after resampling |
| `clamp` | Optional symmetric clamp bound (`null` = unclamped) |
| `dtype` | Tensor element type (`F32` or `F16`) |
| `input_name` | ONNX graph input name for the whole tensor (empty = graph's first input) |
| `reference` | Expected EEG spatial reference (`Any` default, `Monopolar`, `Average`, or `Bipolar`). `Average` auto-derives CAR and `Bipolar` auto-derives `A − B` pairs from monopolar/CAR EEG |
| `prep` | Optional declarative signal preparation (`PrepSpec`), applied ephemerally at inference time while honouring `SignalProvenance` |
| `qc_guidance` | Optional trust/QC advisory flags (`QcGuidance`) |
| `segmentation` | Windowing strategy: `"Sliding"` *(default)* or `{"Triggered": {"labels": [...], "tmin_s": -0.2, "tmax_s": 0.8, "baseline_s": [-0.2, 0.0]}}` for annotation-locked epochs |

### `input.prep` *(optional, additive in v2)*

| Field | Meaning |
|---|---|
| `bandpass_hz` | Required `[low_hz, high_hz]` pair (`null` leaves a side unconstrained). Skipped when `SignalProvenance` already covers the band |
| `filter_order` | Butterworth filter order (default `4`) |
| `notch` | Line-noise notch: `{"AutoMains": {"harmonics": false}}` (uses BIDS `PowerLineFrequency` → profile → app mains) or `{"Fixed": [50.0, …]}` |
| `notch_q` | Notch quality factor `Q` (default `30.0`) |
| `unit` | Expected EEG voltage unit (`"uV"`, `"mV"`, `"V"`). Auto-scaled when the recording declares a compatible voltage unit |
| `filter_scope` | Modality scope for ephemeral filtering (`Eeg` default, `Electrophys`, or `All`) |
| `window_norm` | Optional per-window, per-channel normalization applied over `0..valid_len`: `ZScore { clamp }`, `Robust { clamp }`, `QuantileAbs { q, eps }`, or `MinMax { low, high }` |

### `input.qc_guidance` *(optional, additive in v2)*

| Field | Meaning |
|---|---|
| `warn_if_asr_applied` | Surface an amber advisory if ASR cleaning was already applied |
| `warn_if_ica_applied` | Surface an amber advisory if ICA component removal was already applied |
| `repair_bad_channels` | Surface an amber advisory if flagged bad channels remain un-interpolated |
| `max_interpolated_frac` | Override the default `0.25` (25%) spline-interpolation safety cap for this model |

Window length is given in **seconds rather than samples** deliberately. A model card states
"30 s epochs", and a sample count silently means something different the moment `sfreq_hz`
changes.

The resampler is worth stating only when reproducing a specific training pipeline; otherwise
the default is the better choice.

## `groups`

Groups are listed **in tensor row order**. A channel is claimed by the **first** group that
matches it, so ordering also resolves overlap — put a specific group before a catch-all.

| Field | Meaning |
|---|---|
| `name` | Stable identifier, used in errors and row-range reporting |
| `count` | How many rows this group occupies. **Authoritative** — even when fewer channels are selected, the rest are filled per `on_missing` |
| `select` | Which channels satisfy this group |
| `on_missing` | What to do when the recording cannot fill it |
| `input_name` | The ONNX input this group feeds on its own, for multimodal models |
| `optional` | When `true` on a dynamic group (`count: null`), matching zero channels omits the group, skips its encoder stage, and masks its embedding slot rather than failing the contract (default `false`) |

**`count: null` means dynamic** — take every matching channel and size the group to them,
padding nothing. This is the honest description of a set-based encoder whose channel axis is
genuinely variable. Declaring a fixed width there would pad rows the model must then be told
to ignore, and any slip in the mask turns that padding into signal.

### `select`

| Variant | Behaviour |
|---|---|
| `Kinds` | Any channel of these kinds, in recording order |
| `Names` | Exactly these channels, in exactly this order |
| `NamesThenKinds` | Named channels positionally first, remaining rows filled by kind |
| `AnyOf` | Set-membership against an alias table, taken in recording order, then kinds |

The distinction between the last two matters. `NamesThenKinds` is **positional** — a row
layout. `AnyOf` is **set membership** — an alias table of every label anyone has
ever used for a given channel. Feeding a large alias list to the positional variant would
define a row layout hundreds of entries long.

Name matching is normalised, stripping EDF+ modality prefixes (`EEG FP1-F7` → `FP1-F7`) and
mapping legacy 10–20 aliases (`T3/T4/T5/T6` ↔ `T7/T8/P7/P8`), so `EEG C3-M2` satisfies `C3`.

### `on_missing`

| Value | Behaviour |
|---|---|
| `Pad` | Zero-fill the empty rows and flag them in the channel mask so the model knows they are not signal |
| `Interpolate` | Synthesise absent named EEG electrodes via Perrin spherical-spline interpolation (`≥ 4` positioned same-reference donors, default 25% safety cap; synthesises missing monopolar poles before bipolar subtraction) |
| `Error` | Refuse by default; if missing electrodes are positioned EEG with `≥ 4` donors, the Inference pane and Batch modal offer an explicit opt-in spline toggle (and a separate cap-override toggle when `> 25%`) |

Spherical-spline synthesis never runs silently past its safety cap (25%, or
`qc_guidance.max_interpolated_frac`), and refuses unpositioned channels or mixed references
rather than fabricating plausible-looking signal.

## `stages`

Each stage names a graph (`Windows`, `PerGroup`, or `Sequence`) and its explicit input
bindings, run in order with each consuming what the last produced. An **empty `stages` list
means a single graph** over the whole tensor, described by the legacy top-level fields; that
case is synthesised into one stage internally so every consumer sees the same shape.

Each graph input declares a `role` (`InputRole`):

| Role | Tensor fed by Phasic |
|---|---|
| `"Data"` | Prepared signal tensor (`[N, C, …]`) or previous stage output |
| `{"Mask": {"padding_is_true": bool}}` | Per-row channel validity mask |
| `{"Coords": {"frame": "UnitSphere" \| "Meters" \| "Millimeters", "bipolar": "Midpoint" \| "Anode", "unbatched": bool}}` | Per-channel 3D RAS electrode coordinates (`[N, C, 3]` or `[C, 3]`, `[0, 0, 0]` when unplaced; `Meters` scales unit sphere by `0.085 m`) |
| `{"VocabIds": {"vocab": [...], "unknown_id": i64, "unbatched": bool}}` | Integer channel vocabulary IDs (e.g., LaBraM 10-20/10-10 positional tokens) |
| `{"ChannelKind": {"map": [...], "default_id": i64, "unbatched": bool}}` | Integer modality IDs mapped from each channel's `ChannelKind` |

## `output`

| Field | Meaning |
|---|---|
| `kind` | `Logits`, `Probs`, `Regression` or `Embedding` |
| `dim` | Class count (or embedding width; `0` = infer from output shape) |
| `labels` | Class labels, in output order (empty `[]` for `Embedding`) |
| `output_name` | Which graph output to read (empty = first output) |
| `span_s` | Optional seconds per output row when finer than `window_s` (e.g. `5.0` for SleepFM) |
| `presentation` | Optional `"StateSequence"` or `"Detection"` override |

`Logits` are unnormalised and have softmax applied when read. `Probs` are already normalised.
`Embedding` extracts `[N, D]` feature vectors (mean-pooling token axes when `span_s` is
omitted) and unlocks Phasic's `EMBEDDINGS` heatmap, pure-Rust Few-Shot Probes, and
`.f32/.json` export.

Getting `kind` wrong is a silent error: applying softmax to values that are already
probabilities produces a flatter but still plausible distribution.
