---
title: ERP pane
description: Averaged response time-locked to an event.
---

# ERP pane

```
Tab:        ⎍ file name
Opened by:  + View ▸ ERP
Requires:   the recording must contain annotations; no feature flag
Applies to: all displayed channels
```

Averages the signal around every occurrence of a chosen event, so that activity
time-locked to the event survives and unrelated activity averages away.

The result is drawn as a butterfly plot — every channel's average overlaid.

## Controls

| Control | Options |
|---|---|
| **Event** | Each distinct annotation label, with its count, most frequent first |
| **Channel** | `All`, or one channel highlighted with the rest dimmed |
| **GFP** | Overlay Global Field Power — the spatial spread across channels |

The most frequent event label is selected automatically when the pane opens.

Clicking a trace in the plot is equivalent to choosing it in the Channel menu. Click it again,
or click empty space, to clear.

The legend is **deliberately not clickable** here, so it cannot compete with click-to-select.

## Epoch count

A caption reads `n = N epochs`, or `n = N epochs · M dropped` when some occurrences fell too
close to the start or end of the recording to yield a full epoch.

**Check this number.** An average over very few epochs is noise, and the count is the only
indication.

## Epoch and baseline windows are fixed

The epoch runs from **−0.2 s to +0.8 s** around the event, with a baseline of **−0.2 s to
0 s**.

**These are not adjustable.** There is no control for them in the current version. A paradigm
needing a longer window cannot be analysed here as-is.

## What it needs

An event to average on — so the recording must carry annotations, from its own annotation
channel or a BIDS `events.tsv` sidecar.

Editing an annotation correctly invalidates the average and recomputes, because the cached
result is keyed on the event's onsets as well as its label.

## States

| Message | Meaning |
|---|---|
| *No events in this file to average* | No annotations. The control bar is not shown either |
| *Computing ERP…* | In progress, or the event changed |
| *No "<label>" epochs fit the recording* | Every occurrence was too close to an edge |

## Not gated on EEG

ERP works on any channel kind. Averaging time-locked responses is not specific to brain
signal.
