---
title: Interface
description: The window layout — toolbar, inspector, tools panel and the pane area.
---

# Interface

Phasic's window has four regions. There is **no menu bar** — the toolbar is the only global
command surface — and **no status bar**.

```
┌──────────────────────────────────────────────────────────┐
│ Toolbar                                                  │
├───────────┬──────────────────────────────┬───────────────┤
│           │                              │               │
│ Inspector │        Pane area             │  Tools panel  │
│  (left)   │        (tiled)               │    (right)    │
│           │                              │               │
└───────────┴──────────────────────────────┴───────────────┘
```

| Region | Contents | Hidden when |
|---|---|---|
| [Toolbar](toolbar.md) | Opening, editing modes, views, export, theme | never |
| [Inspector](side-panel.md) | Datasets, files, processing, channels | collapsed, **or** nothing is open |
| [Pane area](../panes/) | The tiled workspace | never |
| [Tools panel](tools-panel.md) | The focused tool's controls | collapsed, or no section is selected |

Both side panels are resizable by dragging their inner edge.

The inspector's collapsed state is **remembered between sessions**; the tools panel's is not.

## Focus

Most of the toolbar acts on the **focused** document — the one whose pane you last
interacted with. The **+ View** menu, export, undo and the editing modes all follow focus.

**Clicking a pane's tab does not focus it.** Focus follows interaction with a pane's *body*,
not its tab. Clicking into the plot, or a control in an analysis pane, focuses it.

What counts as interaction differs by pane, which is worth knowing when the toolbar does not
seem to be tracking you:

- **Plot** — click, drag, or scroll while hovering
- **Topomap, Spectrum, Spectrogram, ERP** — click or drag only. **Scrolling to zoom does not
  focus the pane**, and neither does using its control bar
- **Recipe** — only an actual edit focuses it; clicking empty canvas does not

A plot pane showing an **error or still loading cannot be focused by clicking it**, though
the equivalent states in analysis panes can.

## Empty states

With nothing open, the inspector is hidden entirely and the pane area shows a welcome screen
with quick-start actions to open a recording, open a BIDS dataset, connect to a live LSL
stream, or — in builds with the [`onnx` feature](../installation/feature-flags.md) — open the
**Model Library** (**Manage / Get Models…**).

## How errors are reported

When a recording **fails to load**, the failure is shown in two places:

1. **In the pane.** Every pane targeting that recording shows `Error: <message>` in place of
   its content — the plot, and every analysis pane alike
2. **In the inspector.** The file's name turns red in the **FILES** list. This is a marker
   rather than a message: it says which recording failed, not why

Two panes behave differently, both deliberately. A **plot pane** draws the error inside its
own chrome rather than as a bare note — the same message, better placed. **Recipe** and
**Models** (the Model Library) are document-independent and stay usable beside a file that
failed.

The toolbar goes quiet for a failed document: export, undo, **+ View** and the annotation
controls all disappear, without saying why. If a recording is open and those controls are
missing, look at the pane for the message.

## Transient surfaces

**Notices** appear briefly at the bottom of the window, then fade.

**Drag-and-drop** dims the window and shows what it will accept: a BIDS dataset folder, or
`.bdf` / `.edf` / `.vhdr` / `.xdf` files. Anything else is ignored.

**Dialogs** open as floating windows for export confirmation, recipe batch runs, batch cohort
inference (`onnx`), LSL connection, and XDF stream selection.

## Pages

- [Toolbar](toolbar.md)
- [Inspector](side-panel.md)
- [Tools panel](tools-panel.md)
- [Keyboard and mouse](shortcuts.md)
- [Theming](theming.md)
