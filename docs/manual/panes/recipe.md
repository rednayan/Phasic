---
title: Recipe pane
description: The processing pipeline as an editable node graph, and the template for batch runs.
---

# Recipe pane

```
Tab:        Recipe · file name
Opened by:  + View ▸ Recipe
Requires:   (no feature flag, no data requirement)
Applies to: all channel kinds
```

Shows a processing pipeline as a node graph — eight stages wired in execution order:

```
Raw → ASR → Bad channels → Montage → Filters → Resample → Normalize → Output
```

Disabled stages are dimmed, and wires light only between two enabled stages, so the active
path through the pipeline is visible at a glance.

A recipe is what the [batch runner](../batch/) applies across a whole dataset.

## One shared recipe

**Every recipe pane shows the same recipe.** It belongs to the application, not to a
document — so opening a recipe pane on a second recording shows the same pipeline, not a
different one.

The pane's document matters for only two things: which recording **Extract** and **Apply**
act on, and reading the sample rate to bound the filter controls.

## Controls

| Control | Action |
|---|---|
| **Name** | Name this recipe |
| **Presets ▾** | Load a built-in template (**Standard EEG**, **Motor Imagery**, **P300 ERP**, **Clean & Export**) or **Clear all stages** |
| **Active `N/6`** | Live count of enabled processing stages |
| **Extract from current** | Replace the recipe with the focused recording's current processing |
| **Apply to current** | Apply these steps to the focused recording, as one undoable edit |
| **Save… / Load…** | Store and retrieve recipes as JSON |
| **Auto-arrange** | Re-flow the numbered stage cards (`1 · ASR cleaning` … `6 · Normalize`) and reset canvas pan/zoom |

Each node carries its stage's own controls — Euclidean/`rASR` mode and cutoff, bad-channel
auto-detection, montage/CSD, filter chain + `ZapLine-plus` (`50 Hz | 60 Hz`), resample rate,
and normalization mode.

## Navigation

The canvas pans by dragging the background and zooms by scrolling, **around the cursor**.
This is a different model from every other pane: the zoom is a view transform on the canvas,
not plot bounds, and there is no fit/zoom button cluster.

## Applying a recipe

**Apply** commits the whole pipeline as a single undoable edit.

One exception: if the recipe requests automatic bad-channel detection, that step is deferred
to a background detector and lands as a **second undo step** when it completes. Undoing once
after an apply may therefore leave the detection in place; undo again to remove it.

## Things to know

**The pane always renders**, even for a recording that has not finished loading. It has no
empty or loading state.

**Filter bounds fall back to 256 Hz** when the document's sample rate is not yet known. If
you edit filter parameters before a recording has loaded, the limits relate to nothing in
particular, and change once it does.
