---
title: Tools panel
description: The right panel — the controls for whichever stage you selected.
---

# Tools panel

The right panel holds the controls for the stages you have opened. It is **not rendered at
all when no section is selected**, so the pane area reflows to fill the window.

Sections appear in a fixed order regardless of the order you opened them:

| Section | Opened from | Status light |
|---|---|---|
| **File info** | Toolbar | — |
| **ASR cleaning** | Inspector ▸ Processing | **Busy** while computing, On when enabled |
| **Bad channels** | Inspector ▸ Processing | **Busy** while detecting, On when any are flagged |
| **Montage** | Inspector ▸ Processing | On when a montage is set |
| **Filters** | Inspector ▸ Processing | On when any filter is enabled |
| **Export prep** | Inspector ▸ Processing | On when resampling or normalization is set |
| **Crop regions** | Inspector ▸ Processing | On when crop regions are defined |
| **Annotations** | Toolbar | — |

Each section is foldable and resizable. The ✕ in the close bar hides the whole panel while
**keeping your selections**, so reopening restores what you had.

## Status lights

A small light in each section header shows that stage's state at a glance — off, active, or
busy computing. This is why section bodies stay **fully interactive even when the stage is
off**: the light carries the on/off signal, so the controls do not need to be greyed out. You
can set up a filter chain before enabling it.

## Bad-channel detection runs only while its section is open

Detection is not a background task that runs regardless. It runs **while the Bad channels
section is open**, and stops when you close it.

If you expect detection results and see none, check that the section is actually open.

## A note on reopening the panel

The panel's sections respond slightly differently depending on where you opened them from.

A **Processing row** click while the panel is hidden only reveals the panel. A **toolbar**
button — File information or Annotations — both reveals *and* toggles, so pressing it to
bring the panel back can instead switch that section off. If it was the only section
selected, the panel stays hidden.

Click the same toolbar button again to bring it back.
