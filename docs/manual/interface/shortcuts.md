---
title: Keyboard and mouse
description: Every binding, and an honest account of what is not bound.
---

# Keyboard and mouse

## Keyboard

Phasic binds **nine actions**. This is the complete list.

| Key | Action | Condition |
|---|---|---|
| `Ctrl+Z` · macOS `⌘Z` | Undo | A pane is focused |
| `Ctrl+Y` or `Ctrl+Shift+Z` · macOS `⌘⇧Z` | Redo | A pane is focused |
| `+` / `=` | Increase trace amplitude | A plot pane is focused |
| `-` | Decrease trace amplitude | A plot pane is focused |
| `PageUp` / `PageDown` | Page channels up / down | Pointer over a plot with overflowing channels |
| `Delete` | Delete the selected annotation | **Annotate mode only** |
| `Ctrl` / `⌘` + `S` | Export | A file is open |
| `F12` | Developer profiler overlay | `dev-profiler` builds only |

All except `F12` are suppressed while a text field has focus.

Undo and redo apply to the document of the focused pane, the same as the toolbar buttons. Any
pane type counts. One press is one step: holding the keys down does not repeat. `⌘Y` does
not redo on macOS.

**In a text field, the undo keys undo your typing, not the document.** Click outside the
field first to undo a document edit.

### What is not bound

Stated explicitly so you do not hunt for them. These have no key: opening a file, closing a pane or file, toggling either side panel, switching
theme, moving between panes or tabs, zooming or panning the time axis,
switching between annotate and crop modes, and deleting a crop region.

`Delete` outside Annotate mode does nothing.

## Mouse — plot pane

The plot's response to dragging depends on the current mode, which is **global** — it applies
to every plot pane at once, not just the focused one.

| Input | Normal | Annotate | Crop |
|---|---|---|---|
| **Drag** | Pan through time | Create a span annotation | Select a region to keep |
| **Click** | — | Select a nearby marker, or add one | — |
| **Scroll** | Zoom time, anchored at the pointer | same | same |
| **Shift + scroll** | Change amplitude | same | same |
| **Alt + scroll** *(or scroll over channel labels / scrollbar)* | Scroll channels vertically | same | same |
| **Hover** | Cursor line and time readout | same | same |

In Annotate mode, a click within a few pixels of an existing marker selects it; further away,
it creates a new one.

**Any manual navigation turns live-follow off.** Panning or zooming a live recording detaches
the view from the incoming edge until you re-enable **Follow**.

Scrollbars sit on the right for channels and along the bottom for time. **The time scrollbar
appears only when zoomed in.**

There is no double-click action and **no right-click menu** anywhere in the plot.

## Mouse — analysis panes

Spectrum, spectrogram, ERP and the ICA sub-plots share standard chart gestures: drag to pan,
scroll to zoom, double-click to reset.

The **spectrum and ERP right-hand legends are clickable** to toggle or isolate channels.

## Mouse — 3D topomap

Drag to orbit, scroll to zoom. Click an electrode to select it and show its value; click
empty space to clear.

## Mouse — the floating pane overlay

The cluster of navigation buttons in a pane's lower-right corner can be moved and resized:

- **Drag the grip** to move it. Its position is remembered for the session
- **Double-click the grip** to reset both position and size
- **Drag the corner handle** to resize it

## Mouse — inspector

| Element | Action |
|---|---|
| Section header | Click to fold or unfold |
| File row | Click to focus or open; buttons to open in a new pane, or close |
| Channel row | Click to scroll that channel into view; **double-click to rename**; drag to reorder; checkbox to show or hide |
| Dataset name | **Right-click** for run-recipe and close options |

## Drag and drop

Dropping onto the window accepts a folder or `dataset_description.json` as a BIDS dataset,
and `.bdf` / `.edf` / `.xdf` as recordings. Anything else is ignored.
