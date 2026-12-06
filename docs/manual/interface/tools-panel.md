---
title: Tools panel
description: The right panel — the controls for whichever stage you selected.
---

# Tools panel

The right panel holds the controls for the stages you have opened. It is **not rendered at
all when no section is selected**, so the pane area reflows to fill the window.

Sections follow **MRU order**: opening or expanding any section promotes it to the top at
full remaining height while folding other open sections to clickable bottom headers.

| Section | Opened from | Status light |
|---|---|---|
| **File info** | Toolbar | — |
| **ASR cleaning** | Inspector ▸ Processing | **Busy** while computing, On when enabled |
| **Bad channels** | Inspector ▸ Processing | **Busy** while detecting, On when any are flagged |
| **Montage** | Inspector ▸ Processing | On when a montage is set |
| **Filters** | Inspector ▸ Processing | **Busy** while ZapLine-plus computes, On when ZapLine-plus or any filter is enabled |
| **Export prep** | Inspector ▸ Processing | On when detrend, resampling, or normalization is set |
| **Crop regions** | Inspector ▸ Processing | — |
| **Annotations** | Toolbar | — *(header `+ Add`, `◀`/`▶` filtered jump, `⋯` TSV/CSV import, BIDS `_events.tsv` export & bulk class rename/delete; Quick-label `EEG QC` / `Clinical` / `Sleep AASM` presets with `1–9` chips & `Pt\|10s\|30s`; search, class filter chips, virtualized table, and bounded onset/duration editor)* |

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

## Reopening the panel

Both Processing rows and toolbar buttons (**File info**, **Annotations**) share the same
toggle behavior: if the panel was hidden via `✕`, clicking any section reveals the panel and
promotes/focuses that section cleanly.
