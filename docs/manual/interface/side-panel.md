---
title: Inspector
description: The left panel — datasets, open files, processing stages and channels.
---

# Inspector

The left panel holds four sections, each foldable by clicking its header.

The inspector is **hidden entirely when nothing is open**, regardless of the toggle — so if
the toggle appears to do nothing, there is nothing to show.

## Datasets

Shown only when a BIDS dataset is open. The header shows `N sub · M` alongside inline flask
(**Run recipe on dataset…**) and **`×`** (**Close dataset**) buttons.

Recordings are grouped under their subject (sorted in natural numeric order: `sub-hc1,
sub-hc2, …, sub-hc10`, auto-collapsed when `> 8` subjects), each row showing its remaining
entities — `ses-1  task-rest  run-2  recording-…  space-…  split-…` — with the file
extension on the right. When `> 5` subjects exist, a **`Filter subjects…`** box matches
subject IDs, `participants.tsv` metadata, or labels (and `participants.tsv` values appear in
subject hover tooltips).

- A recording already open is tinted and offers to focus it instead
- **Unsupported formats (e.g. EEGLAB `.set`) are faint and cannot be clicked**, with the reason on hover
- **Right-click the dataset name** (or use the inline header icons) for *Run recipe on dataset…* and *Close dataset*

## Files

Every open recording, with a one-line active-file metadata summary (`64 ch · 160 Hz · 2:05 ·
30 events`), plus:

- A spinner while loading
- A dot when the document has unsaved edits
- **A red name when the recording failed to load** — with no message. See
  [how errors are reported](index.md#how-errors-are-reported)
- The **source format** on the right — `BDF`, `EDF`, `XDF`, `BrainVision`, `LIVE`, or `BAKED`
  (from Recipe `Bake to tab`) — read from the source itself rather than the filename

Clicking a row focuses it. Each row also offers **open in a new pane** — which forces a
second plot view of the same recording rather than focusing the existing one — and **close**.

## Processing

Shown only when a loaded recording is focused. Six stages, listed in **DSP execution order**
(long summaries truncate cleanly with full hover tooltips):

| Stage | Summary shown |
|---|---|
| **ASR clean** | `cutoff 20` or `rASR 20` |
| **Bad channels** | `n bad` |
| **Montage** | `CAR`, `Re-ref (n)`, `Bipolar (n)`, `CSD` |
| **Filters** | `Off`, or the chain — `HP 1 Hz · Notch 50 Hz · ZapLine 50 Hz` |
| **Export prep** | `detrend-mean · 128 Hz · robust-norm` / `z-scored` |
| **Crop regions** | `1 region` / `3 regions` |

Each row shows a live one-line summary of its current setting and is tinted when active, so
the whole processing state is legible at a glance without opening anything.

**Clicking a row opens that stage's controls** in the [tools panel](tools-panel.md) (folding
other processing sections automatically so nothing gets clipped).

## Channels

Fills the rest of the panel, listing the focused recording's channels (and remaining populated
even when an analysis pane such as ERP, ICA, or Spectrum is focused). Includes a
**`Filter channels…`** search box above the list.

| Action | Result |
|---|---|
| Checkbox | Show or hide the channel |
| Click | Scroll that channel to the top of the focused plot |
| **Double-click** | Rename it inline |
| Drag | Reorder, with an insertion line showing the destination (disabled while `Filter channels…` is non-empty) |

A channel currently visible in the focused plot is marked with an accent bar.

The header offers **Show all** and **Hide all**, with a visible-of-total count.

With nothing focused the section reads *No file focused.*
