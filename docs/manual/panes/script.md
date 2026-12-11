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
`.npy` and open them as a Phasic tab). In standard **Phasic** builds without `--features onnx`,
opening **Script** shows the interactive [Script Workbench Preview](#standard-build-preview-without---features-onnx).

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

- **`uv run (PEP 723)`** *(recommended — zero manual Python setup)* — reads `# /// script`
  headers and resolves isolated dependencies automatically per script without touching your
  system Python.
  - **One-click managed `uv` install:** If `uv` is not found on `PATH` or in
    `<user_dir>/tools/uv/`, the Script pane shows an **`Install uv`** button in the toolbar
    and an **`Install uv` / `Install uv & Run`** prompt banner. Clicking it explicitly
    downloads a pinned, SHA-256-verified `uv` binary (~15 MB) into `<user_dir>/tools/uv/` on
    **Linux, macOS, and Windows** (no network download happens until you click Install).
  - **Automatic standalone Python & caching:** When launching `uv run`, Phasic defaults
    `UV_CACHE_DIR` (`<user_dir>/tools/uv-cache`), `UV_PYTHON_INSTALL_DIR`
    (`<user_dir>/tools/python`), and `UV_PYTHON_DOWNLOADS=automatic` unless already set in
    your environment. On a machine with no Python installed at all, `uv` downloads a standalone
    Python interpreter and any declared `# /// script` packages (`mne`, `numpy`,
    `scikit-learn`, `torch`, …) automatically on first run.
  - **Shared with Model Library:** `<user_dir>/tools/` is shared with the Model Library's
    converter, so `uv` is fetched at most once and the entire cache can be reclaimed via
    **Free conversion tools**.
  - **Offline & custom-import notes:** The first run that fetches `uv`, standalone Python, or
    new packages requires internet access once; subsequent runs reuse the local cache offline.
    Custom scripts importing third-party packages under `uv run` must declare them in a
    `# /// script` `dependencies = [...]` block (or use an existing venv/conda environment).
- **Venv / Conda / System Python** — auto-discovers active `VIRTUAL_ENV` and `CONDA_PREFIX`
  interpreters, or lets you browse to any Python executable and verify it with **Test**.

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

Open **File ▸ Templates** to start from built-in examples:

- **`mne_preprocess.py`** *(PEP 723: `mne`, `numpy`)* — runs MNE-Python zero-phase bandpass,
  notch (`50` / `60` / `Off`), average reference (CAR), and outlier bad-channel detection,
  opens a side-by-side **`BAKED`** derived tab, and optionally hands off to an ONNX model.
- **`universal_brain_latent.py`** *(PEP 723: `numpy`, `scikit-learn`)* — triggers or loads
  Meta Universal Brain 128-D window embeddings, projects them into 2D PCA latent space, runs
  K-Means (`k = 2..5`) with silhouette scoring, and paints soft state probabilities onto
  Phasic's timeline.
- **`burst_detector.py`** *(stdlib)* — sliding-window RMS burst detector emitting undoable
  annotations and a seek target.
- **`bandpass_copy.py`** *(stdlib)* — filters traces and opens a side-by-side derived
  **`BAKED`** tab.
- **`spectral_qc.py`** *(stdlib)* — per-channel QC metrics and bad-channel flagging.
- **`load_and_infer.py`** *(standalone)* — loads arbitrary custom formats (`.mat`, `.fif`,
  `.set`, `.npy`, `.h5`) into a side-by-side derived tab and hands off directly to a Phasic
  ONNX model.
- **`predict.py`** *(persistent worker)* — template for local Python models (`phasic.serve`)
  that keep weights warm in one Python PID across runs.

## Standard-build preview (without `--features onnx`)

Standard **Phasic** builds contain zero Python execution or ONNX runtime code. Opening
**Script** (from the welcome screen's `PRO`-badged **Python Scripting Workbench** button, the
standalone **Script** toolbar button, or **+ View ▸ Script**) opens an interactive **Script
Workbench Preview** with read-only syntax-highlighted scripts and live `# phasic:param`
controls:

- **`mne_preprocess.py`** runs Phasic's real zero-phase `FilterChain` + CAR on the currently
  open recording (or a labeled Sample EEG when no file is open) and displays side-by-side
  **RAW INPUT → PREPROCESSED** waveforms with live RMS before/after metrics.
- **`universal_brain_latent.py`** runs live 2D K-Means (`k = 2..5`) and Euclidean silhouette
  scoring over example 2D PCA / UMAP projections alongside a 128-D embedding fingerprint and
  state timeline, showing the window count for the open recording.
- **`burst_detector.py`** runs real sliding-window RMS burst detection on channel 0 of the
  open recording.
