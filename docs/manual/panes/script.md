---
title: Script pane
description: Running out-of-process Python scripts over open recordings, building derived tabs, and prototyping custom analyses.
---

# Script pane

```
Tab:        Script
Opened by:  + View ▸ Script, or the standalone Script toolbar button
Requires:   --features onnx (included in Phasic Pro)
Applies to: the focused recording, or standalone (custom file loaders)
```

The **Script pane** runs out-of-process Python scripts directly against the focused recording
(or standalone, with no file open, to load custom formats such as `.mat`, `.fif`, `.set`, or
`.npy` and open them as a Phasic tab).

Because every script runs in a separate Python subprocess, Phasic itself stays a pure-Rust
binary with no embedded interpreter, and you can use any scientific Python stack (`numpy`,
`scipy`, `mne`, `scikit-learn`, `torch`, …).

## How scripts talk to Phasic (`phasic-script/v1`)

1. Phasic writes the recording's active channels to a temporary row-major little-endian
   `float32` file and passes a JSON request via `PHASIC_REQUEST`.
2. Phasic automatically injects a bundled, zero-dependency **`phasic.py`** helper onto
   `PYTHONPATH` and writes a matching PEP 484 **`phasic.pyi`** type stub into your scripts
   folder (`<user_dir>/scripts/`) so external editors (VS Code / Pylance, Pyright, Cursor,
   Neovim, PyCharm) get full autocomplete and type checking.
3. Inside Python, `rec.numpy()` opens a read-only zero-copy `numpy.memmap` of shape
   `(n_channels, n_samples)`, or `rec.channel(i)` reads one channel with stdlib only.

```python
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26"]
# ///
# phasic:param thresh float 3.5 min=1.0 max=10.0 label="Z-score threshold"

import numpy as np
import phasic

with phasic.open() as rec:
    x = rec.numpy()
    z = np.abs((x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 1e-6))
    rec.add_metric("Peak Z", f"{z.max():.2f}")
    rec.set_summary(f"Scanned {rec.n_channels} channels ({rec.n_samples / rec.sfreq:.1f} s).")
```

## Python environments & inline dependencies

Use the environment picker in the Script toolbar to select how scripts execute:

- **`uv run (PEP 723)`** *(default when `uv` is installed)* — reads `# /// script` headers
  and resolves isolated dependencies automatically per script without touching your system
  Python.
- **Venv / Conda / System Python** — auto-discovers active `VIRTUAL_ENV` and `CONDA_PREFIX`
  interpreters, or lets you browse to any Python executable.

## Formatting, diagnostics & external editors

- **Format & lint:** If `ruff` is available on `PATH`, the Script pane offers one-click
  formatting and inline lint diagnostics.
- **Type checking:** If `pyright` or `basedpyright` is available on `PATH`, inline type
  diagnostics run against the auto-generated `phasic.pyi` stub.
- **External editor:** Click **Open in editor** to edit the script in VS Code, Cursor, or
  your system editor; Phasic watches the file and reloads edits live.
- **Collapsible output:** Click **Hide output** to collapse the bottom Output drawer into a
  slim status bar for a full-height editing view.

## Declarative UI controls (`# phasic:param`)

Comment directives at the top of a script automatically render interactive controls above the
editor, whose values are passed in `rec.params`:

| Kind | Example | UI control |
|---|---|---|
| `float` / `int` | `# phasic:param hp float 1.0 min=0.1 max=40.0 label="High-pass (Hz)"` | Numeric drag / slider |
| `bool` | `# phasic:param notch bool true label="Apply notch"` | Checkbox |
| `str` | `# phasic:param path str "" label="Input file"` | Text input |
| `choice` | `# phasic:param band choice alpha options=delta,theta,alpha,beta` | Dropdown |
| `channel` | `# phasic:param ch channel "" label="Channel"` | Live channel picker |
| `model` | `# phasic:param run_model model "" label="Run model"` | Live dropdown of installed Phasic models *(with `onnx`)* |

## Outputs & plot integration

Scripts emit structured outputs through the `Recording` context manager. Every output shows a
preview in the Output drawer with one-click apply actions and persistent **`✓ Applied`** /
**`✓ Shown on plot`** badges:

| Method | Effect in Phasic |
|---|---|
| `rec.set_summary(text)` | Summary line shown at the top of the Output drawer |
| `rec.add_metric(name, value, channel=None)` | Key–value metrics table |
| `rec.add_annotation(onset_s, duration_s, text)` | One-click **Apply to recording** (single undoable edit, `merge` or `replace`) |
| `rec.set_predictions(labels, values=..., kind=...)` | Projects a probability / score lane onto the EEG plot with a live hover numeric readout chip (`P(Class) = …`), **`Jump to peak`**, and **`Clear lane`** |
| `rec.set_embeddings(values, name=...)` | Emits `[N, D]` window embeddings for local Python foundation models |
| `rec.set_derived(data, sfreq_hz, channels=..., title=...)` | Opens a new in-memory **`BAKED`** signal tab **side by side** with the script so code and waveform stay visible together |
| `rec.flag_bad_channels(names)` | Suggests bad channels for spline interpolation |
| `rec.seek(time_s)` | Offers a one-click jump to a timestamp on the waveform plot |
| `rec.run_model(model_id_or_path)` | Offers an explicit one-click hand-off to run a Phasic model on the open recording or derived tab *(with `onnx`)* |
| `rec.progress(frac, msg)` / `rec.log(msg)` | Streams live progress and console logs to the UI |

## Starter templates

Open **File ▸ Templates** to start from built-in examples covering stdlib-only QC, band-power
and artifact flagging, SciPy/MNE filtering into a derived tab, event-locked epoch summaries,
and **`load_and_infer.py`** (loading an arbitrary custom file into a side-by-side derived tab
and handing it straight to a Phasic ONNX model).
