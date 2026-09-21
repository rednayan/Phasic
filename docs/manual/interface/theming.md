---
title: Theming
description: Light and dark grounds, and the type used throughout.
---

# Theming

Phasic ships two hand-built palettes:

- **Bench** — a warm light ground, the default
- **Console** — a cool dark ground

The toolbar's theme button cycles **Auto → Light → Dark → Auto**, and your choice is
remembered between sessions.

**Auto follows the system.** Changing your desktop's appearance while Phasic is running
switches it live — no restart, and no flicker, because the style is rebuilt only when the
resolved ground actually changes.

## Type

Fonts are embedded in the binary; nothing needs installing.

| Use | Face |
|---|---|
| Interface text | IBM Plex Sans |
| Numeric readouts, axis ticks, scale bars | IBM Plex Mono, with tabular figures |
| Icons | Phosphor |

Tabular figures matter more than they sound: a live readout using proportional digits jitters
as the numbers change, because each digit is a different width. The numeric face keeps values
aligned and still.

## Surfaces

The interface uses **no shadows**. Elevation is carried entirely by steps in surface colour,
which keeps panels legible on both grounds without the muddiness that layered shadows produce
on a dark one.
