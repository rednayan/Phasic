---
title: Keyboard and mouse
description: Every binding, and an honest account of what is not bound.
---

# Keyboard and mouse

## Keyboard

Press **`?`** or **`F1`** (or click **`?`** in the top-right toolbar) at any time to open the
in-app two-column **Keyboard shortcuts** cheat-sheet modal (`Esc` to close). All shortcuts
except `F12` are suppressed while a text field has focus, and AltGr chords are ignored.

| Key | Action | Condition |
|---|---|---|
| `Ctrl` / `⌘` + `O` | Open file(s) | Always |
| `Ctrl` / `⌘` + `S` | Export recording | A file is open |
| `Ctrl` / `⌘` + `B` | Toggle left inspector sidebar | Always |
| `Ctrl+Z` · macOS `⌘Z` | Undo | A pane is focused |
| `Ctrl+Y` or `Ctrl+Shift+Z` · macOS `⌘⇧Z` | Redo | A pane is focused |
| `?` / `F1` | Toggle Keyboard shortcuts modal | Always |
| `←` / `→` | Pan time by 25% of visible window | A plot pane is focused |
| `Shift` + `←` / `→` | Step full page / epoch (100%) | A plot pane is focused |
| `↑` / `↓` | Scroll channels 1 row (`Shift`: 1 page) | A plot pane is focused |
| `PageUp` / `PageDown` | Page channels up / down | A plot pane is focused |
| `Home` / `End` | Jump to start / end (Live: jump to live edge) | A plot pane is focused |
| `+` / `=` · `-` | Increase / decrease trace amplitude | A plot pane is focused |
| `[` / `]` | Jump to previous / next filtered annotation | A file is open |
| `A` / `C` | Toggle **Annotate** / **Crop** mode | A file is open |
| `M` | Quick-drop active label at pointer or view center | A file is open |
| `1` – `9` | Rapid single-key preset stamp | **Annotate mode only** |
| `Delete` / `Backspace` | Delete selected annotation (Annotate mode or Annotations open) or selected crop region (Crop mode or Crop regions open) | Selection active |
| `Esc` | Cancel active drag, exit Annotate/Crop mode, or close open modals | Always |
| `←` / `→` · `R` | Select prev/next component · Toggle Reject/Keep | Pointer over **ICA pane** |
| `F12` | Developer profiler overlay | `dev-profiler` builds only |

Undo and redo apply to the document of the focused pane, the same as the toolbar buttons. Any
pane type counts. One press is one step: holding the keys down does not repeat. `⌘Y` does
not redo on macOS.

**In a text field, the undo keys undo your typing, not the document.** Click outside the
field first to undo a document edit.

### What is not bound

Stated explicitly so you do not hunt for them. These have no key: closing a pane or file,
toggling the right tools panel, switching theme, moving between panes or tabs, and keyboard
time-axis zoom (use scroll wheel or overlay buttons).

## Mouse — plot pane

The plot's response to dragging depends on the current mode, which is **global** — it applies
to every plot pane at once, not just the focused one. In **Annotate** and **Crop** modes,
**middle-drag** or **`Shift` + primary-drag** pans the plot without leaving edit mode.

| Input | Normal | Annotate | Crop |
|---|---|---|---|
| **Drag** | Pan through time | Create a span (`≥ 4 px`), move an existing marker/span, or drag start/end handles to resize with live duration preview | Select a region to keep |
| **Click** | Click an annotation in the top ribbon to select it | Select a nearby marker, or add one | — |
| **Scroll** | Zoom time, anchored at the pointer | same | same |
| **Shift + scroll** | Change amplitude | same | same |
| **Alt + scroll** *(or scroll over channel labels / scrollbar)* | Scroll channels vertically | same | same |
| **Hover** | Cursor line, time readout, and annotation tooltip chips (exposing narrow `< 16 px` / dense labels) | same | same |

In Annotate mode, a click within a few pixels of an existing marker selects it; further away,
it creates a new one.

**Panning pauses live-follow**, while **zooming keeps `Follow` active** and steps cleanly
along the live window widths until you pan away or toggle **Follow** off.

Scrollbars sit on the right for channels and along the bottom for time. **The time scrollbar
appears only when zoomed in.**

There is no double-click action and **no right-click menu** anywhere in the plot.

## Mouse — analysis panes

Spectrum, spectrogram, ERP, BCI, and the ICA sub-plots share standard chart gestures: drag to
pan, scroll to zoom, double-click to reset (resuming `Follow` on BCI Phase Tracker and Live
Decoder charts).

The **spectrum and ERP right-hand legends are clickable** to toggle or isolate channels. On
the **ERP latency topomap**, hover scrubs latency and **`Shift` + click** pins it.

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
| Dataset name | Inline flask (**Run recipe…**) and **`×`** (**Close**) buttons, or **right-click** for the same options |

## Drag and drop

Dropping onto the window accepts a folder or `dataset_description.json` as a BIDS dataset,
and `.bdf` / `.edf` / `.xdf` / `.vhdr` as recordings. Anything else is ignored.
