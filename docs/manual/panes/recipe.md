---
title: Recipe pane
description: Ordered multi-instance processing pipeline workbench (Recipe v4) for interactive apply, Bake to tab, and BIDS batch runs.
---

# Recipe pane

```
Tab:        Recipe (or Recipe · <stem> when multiple recordings are open)
Opened by:  + View ▸ Recipe, standalone Recipe toolbar button (with a BIDS dataset open), Edit… in the Batch modal, or Open as Recipe / Preview in the Inference pane (`onnx`)
Requires:   (no feature flag, works with zero files open)
Applies to: all channel kinds (per-step modality scoping supported)
```

The Recipe pane is an MNE-style **two-column Ordered Pipeline Workbench** (**Recipe v4**): a
drag-to-reorder execution spine on the left (`Raw input` → ordered step cards → `Output`) and
a spacious **Stage Inspector** on the right (stacking vertically below `680 px` width).

Unlike a fixed-slot pipeline, a v4 recipe is an arbitrary ordered list of steps and allows
**multiple instances** of any step (for example `CAR → Auto-ICA → Interpolate → CSD`, or
split `High-Pass → CAR → CSD → Low-Pass`). A recipe is what the [batch runner](../batch/)
applies across a whole dataset and what **`Bake to tab`** executes sequentially on one file.

## One shared recipe

**Every recipe pane edits the same application recipe.** It works even with **no recordings
open** (for standalone BIDS batch workflows), and its **`Target`** picker lets you switch
which open recording **`Extract`**, **`Apply`**, and **`Bake to tab`** act on.

## Header controls

| Control | Action |
|---|---|
| **Recipe** name & dirty dot | Name the recipe (amber dot marks unsaved edits) |
| **Steps** chip | Count of active/total steps in the pipeline |
| **Undo / Redo** | Recipe-local undo/redo stack for pipeline edits |
| **Target** | Pick which open recording `Extract`, `Apply`, and `Bake to tab` target |
| **Warning badge** | Clickable count of order-aware **Preflight Validation** advisories |
| **Presets** | Load one of 8 built-in templates (see below) |
| **`+ Step`** | Append any of the 14 step kinds (grouped by category) |
| **Sort** | Appears when steps are out of canonical order; sorts into canonical rank |
| **Extract** | Populate the recipe from the target recording's current processing |
| **Apply** | Commit live-compatible steps to the target recording as one undoable edit (primary fill when live-compatible) |
| **Bake to tab** | Run `execute_pipeline` sequentially in the background and open an in-memory `BAKED` tab (primary fill when custom-ordered or multi-pass) |
| **Apply all (N)** | Apply the recipe across all open finite recordings (`≥ 2` open) |
| **Run BIDS…** | Open the [BIDS Batch Runner](../batch/) (when a BIDS dataset is open) |
| **Save… / Load…** | Save or load v4 JSON recipes (v1–v3 recipes migrate automatically on load) |
| **Methods / JSON** | Collapsible drawer with a copyable publication **Methods paragraph** or raw **Recipe JSON** |
| **Reset** | Undoable clear-all back to an empty pipeline |

### Built-in presets

1. **Standard EEG (0.5–40 Hz + CAR)**
2. **Resting-State Clean (ZapLine + ASR + CAR)**
3. **Resting-State ICA → CSD (Multi-pass)**
4. **Cognitive ERP — Luck 2014 (0.1–30 Hz + M1/M2)**
5. **Motor Imagery BCI (CAR + 8–30 Hz)**
6. **Clinical 10-20 (Double-Banana + 0.5–70 Hz)**
7. **Clinical PSG — AASM (Multimodal)**
8. **ML / Foundation Model Prep (256 Hz + Robust)**

## Pipeline steps (14 step kinds)

Drag any spine card by its handle to reorder, toggle its bypass checkbox, or click `×` to
remove it; the inspector header also provides `↑ ↓ Duplicate ×` controls.

- **Channel setup** — glob-based retype, virtual bipolar auxiliary derivations, drop, rename,
  and polarity/gain scaling.
- **Detect bad channels** — PREP/BIDS criteria, `max_bad_frac` cap, and collapsible thresholds.
- **Interpolate bad channels** / **Drop bad channels** — explicit placement (e.g. post-ICA
  interpolation).
- **ZapLine-plus** — `AutoFromBids | Fixed` mains frequency, adaptive `30 s` chunking, and
  component removal cap.
- **ASR cleaning** — Euclidean or `rASR`, cutoff (default `20.0 σ`), and auto/manual reference.
- **Montage** — portable name-based CAR, custom Ref (with `drop_refs` and `fallback_car`),
  Bipolar (`10-20 Double-banana` / `10-20 Transverse`), or 50-term spherical-spline CSD.
- **Auto-ICA** — FastICA / Ext. Infomax with internal `1 Hz` HP fit copy, biophysical class
  rejection (`Eye`, `Heart`, `Muscle`, `Line`, `Noise`), `max_reject_frac` cap, and tunable
  thresholds.
- **Detrend** — `Off | Mean | Median | Linear` with modality scope.
- **Filters** — live Bode magnitude curve, per-filter modality scope (`EEG`, `EOG`, `EMG`,
  `ECG`, `Resp`, `ExG`, `All`), `notch_auto_mains`, and `+ Harmonics`.
- **Resample** — DC-demeaned polyphase FIR (`128 / 200 / 250 / 256 / 500 Hz` presets; can be
  placed early or late).
- **Bad segments** — DC-invariant `BAD_amp` / `BAD_flat` detection (annotate or excise).
- **Normalize** — Robust or Z-score with modality scope and optional clamp (`Off`, `±5`..`±20`).
- **Trim** — portable `Edge` or `EventWindow` trimming.

## Applying vs. Baking to tab

**Apply** commits live-compatible steps directly onto the target recording's non-destructive
edit chain. Any deferred background steps (**Detect bad channels**, **ZapLine-plus**, **ASR**,
**Auto-ICA**) merge into that **same single undo step** once finished.

**Bake to tab** runs the exact sequential `execute_pipeline` engine used by BIDS batch on a
background thread (showing live `"Baking k/N · <Step>…"` progress) and opens the result as a
new in-memory **`BAKED`** tab preserving channel modalities, physical units (`uV`, `uV/m2`),
electrodes, and remapped annotations.

## Things to know

**Order-aware preflight validation** flags non-canonical or risky combinations (such as
µV-dependent steps after `Normalize`, spatial steps after `CSD`/`Bipolar`, filtering after
`Trim`, or Nyquist violations tracked dynamically across `Resample`).

**Filter bounds** accept `0.01..=2000.0 Hz`; when no target recording is bound, the Bode
preview and `+ Harmonics` helper fall back to **`512 Hz`**.
