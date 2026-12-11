---
title: Toolbar
description: Every toolbar control, and when each is available.
---

# Toolbar

The toolbar is Phasic's only global command surface. Most of it acts on the **focused**
document, and much of it is hidden entirely until a recording has finished loading.

## Left group

| Control | Action |
|---|---|
| **Inspector toggle** (`Ctrl/⌘+B`) | Show or hide the left panel |
| **Open File…** (`Ctrl/⌘+O`) | Open a `.bdf`, `.edf`, `.xdf` or `.vhdr` (BrainVision) recording |
| **BIDS** | Open a BIDS dataset folder |
| **Recipe** | Standalone button shown when a BIDS dataset is open with **no files loaded** |
| **Script** | Standalone button (with no files loaded) to open the [Script pane](../panes/script.md) in builds with `onnx` (Phasic Pro), or the interactive **Script Workbench Preview** in standard builds |
| **Models** / **Batch score…** | Standalone buttons (with no files loaded, `--features onnx`) to open the **Model Library** or **Batch Inference** pane. In standard builds without `onnx`, **AI Models** opens the interactive model compatibility preview |
| **Recent files** | Reopen a recent recording. **Shown only once something has been opened before** |
| **LSL** | Browse for and connect a live LSL stream |
| **Replay** | Stream the focused offline file through the live engine and open BCI Studio (disabled on live streams) |
| **File information** | Show the file's details in the tools panel |
| **Channel types** | Label a stream's channels — accelerometer, gyroscope, EEG and so on |

**Replay**, **File information**, and **Channel types** appear once a recording is loaded.

## Right group

| Control | Action | Available when |
|---|---|---|
| **Annotations** (`[ / ]`, `M`) | Show the expert Annotations drawer | Annotations have finished parsing |
| **Annotate mode** (`A`) | Click or drag on the plot to create, move, or resize markers | Annotations ready |
| **Crop mode** (`C`) | Drag on the plot to select a region to keep | A file is open |
| **Run model** | Open the inference pane (in builds with `onnx`: *Load model…*, *Get models…*, *Re-run last*, *Batch folder / BIDS…*, *Open panel*). In default builds without `onnx`, opens the interactive **AI Models** live compatibility preview tab | A file is open |
| **+ View** | Open an analysis pane | A file is open |
| **Undo** / **Redo** (`Ctrl/⌘+Z`, `Ctrl/⌘+Shift+Z`) | Step through the edit history | There is something to undo or redo |
| **Export** (`Ctrl/⌘+S`) | Open the Export recording confirmation dialog and save with edits applied | A file is open |
| **Export session** | Write every stream of a session as one aligned XDF | A multi-stream session is focused **and stopped** |
| **Updates** (cloud icon or `vX.Y.Z` pill) | Open the **Phasic Updates** modal to check, review release notes, or install a signed update ([Updates](../installation/updates.md)) | always (with `updater` feature, enabled by default) |
| **`?` (Shortcuts)** (`?` / `F1`) | Open the two-column **Keyboard shortcuts** modal | always |
| **Theme** | Cycle Auto → Light → Dark | always |

While annotations are still parsing or an export is running, a spinner is shown alongside the
disabled **Annotations** / **Export** button.

The Export label is tinted in the accent colour when the document has unsaved edits.

## + View

Opens an analysis pane for the focused recording: **Topomap**, **Spectrum**,
**Spectrogram**, **ERP**, **ICA**, **BCI**, **Recipe**, or **Script**.

**Topomap, Spectrum, ICA and BCI are disabled unless the recording contains a scalp EEG channel**,
with the reason shown on hover:

```
Needs a scalp-EEG channel — this recording has none
```

Spectrogram, ERP, Recipe, and Script are always available (**Script** opens the live Script
pane in builds with `onnx` / Phasic Pro, and the interactive Script Workbench Preview in
standard builds). See [Panes](../panes/) for the inconsistencies in this gating.

Choosing a view that is already open **focuses the existing pane** rather than opening a
second one.

## Export session

Available only when the focused pane is a **plot** pane belonging to a session of two or more
streams. Focus a spectrum or topomap of the same session and the control disappears —
worth knowing before concluding the option is missing.

It stays disabled while the session is still recording:

```
Stop the session first, then export all its streams as one aligned XDF
```

## Processing tools are not on the toolbar

Filters, montage, bad channels, ASR, export prep and crop regions are reached from the
**Processing** section of the [inspector](side-panel.md), not from here.
