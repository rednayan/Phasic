---
title: BIDS datasets
description: Browsing a BIDS-EEG dataset and the sidecar metadata Phasic reads from it.
---

# BIDS datasets

```
Reads:      dataset structure + sidecar metadata; recordings in EDF, BDF, and BrainVision (.vhdr)
Writes:     BIDS Derivatives 1.8+ batch outputs (.bdf/.vhdr/.xdf + companion sidecars + provenance), BIDS _events.tsv + companion _events.json provenance sidecars from Annotations and the Inference pane, and BIDS derivative cohort inference outputs (`onnx`)
Requires:   (no feature flag)
Applies to: all channel kinds
```

Point Phasic at a BIDS folder (via **BIDS**, drag-and-drop, or a CLI folder argument) — or
open any standalone recording inside a BIDS tree — and it walks up to find the dataset root,
enumerates recordings (supporting `recording-`, `space-`, and `split-` entities with natural
numeric subject sorting), and enriches each recording with its inherited sidecar metadata.

BIDS support resolves **paths and metadata**. The recordings themselves are read by Phasic's
native [BDF/EDF](bdf-edf.md) and **BrainVision (`.vhdr`)** readers.

## What can be opened

Recordings are enumerated when their suffix is `eeg` and their extension is one of `.edf`,
`.bdf`, `.vhdr` or `.set`.

**EDF, BDF, and BrainVision (`.vhdr`) can all be opened and batch-processed.** Only **EEGLAB
(`.set`)** recordings are listed as `unsupported` and skipped by the batch runner.

Companion files — BrainVision's `.vmrk` and `.eeg`, EEGLAB's `.fdt` — are deliberately not
listed as separate recordings.

## What is not searched

- `derivatives/`, `sourcedata/`, `code/` and `stimuli/` directories
- Any directory whose name begins with a dot
- Anything more than **six levels** below the dataset root

A recording outside those bounds is invisible to the browser rather than reported as an
error.

BIDS-EEG permits XDF recordings. The BIDS inspector browser does not enumerate them (though
[Batch cohort inference](../batch/#batch-cohort-inference) with `--features onnx` does scan
`.xdf` files).

## Sidecar metadata

Sidecars are resolved by the BIDS inheritance principle: a sidecar applies to a recording
when it sits in an ancestor directory and its entities are a subset of the recording's, with
an omitted entity acting as a wildcard.

For TSV and coordinate sidecars the **single most specific match wins**; they are not merged.
For `_eeg.json`, every applicable file is applied from least to most specific, so a nearer
file overrides a more distant one field by field.

| Sidecar | Used for |
|---|---|
| `channels.tsv` | Channel display names, types, units, and **`status = bad`** (auto-seeds baseline bad channels) |
| `events.tsv` | Annotations (also exportable from the Annotations panel, or saved beside the recording with `confidence` and `source_model` provenance from the Inference pane) |
| `events.json` | Written automatically beside `_events.tsv` by the Inference pane and Batch Cohort Inference (`onnx`) with BIDS column descriptors (`onset`, `duration`, `trial_type`, `confidence`, `source_model`) and a nested `"PhasicProvenance"` object |
| `electrodes.tsv` | Measured 3D electrode positions for topomap, bad-channel interpolation, and CSD (4×4 linear least-squares sphere fit) |
| `participants.tsv` | Subject metadata (shown in subject hover tooltips and matched by `Filter subjects…`) |
| `dataset_description.json` | Dataset name and BIDS version |
| `_eeg.json` | Sampling frequency, power line frequency (auto-syncs mains Hz & batch `AutoFromBids`), reference (`EEGReference`, classified for inference provenance), **`SoftwareFilters`** (high-pass, low-pass, and notch merged across the inheritance chain into `SignalProvenance`), task name, and **Manufacturer** (`"n/a"` filtered out) |
| `coordsystem.json` | Informational only |

Those six fields are read from `_eeg.json` and loaded sidecars are listed under **BIDS
sidecars** in **File info**; anything else is ignored. Coordinate system declarations are
read but **not applied** — scalp positions are fitted onto the scalp sphere regardless of
declared units.

## `events.tsv` replaces in-file annotations

When a recording carries both an `events.tsv` sidecar and its own EDF+/BDF+ annotation
channel, **the sidecar wins and the embedded annotations are never read**.

This is usually what you want, since the sidecar is the curated version. It does mean that
annotations visible in another tool may be absent in Phasic, and the file itself is not at
fault. When saving from the Inference pane via **Export ▸ Save beside file (`_events.tsv`)**,
Phasic waits for existing embedded/manual annotations to load and merges them into the written
sidecar (with `n/a` for `confidence` and `source_model`) so pre-existing markers are never lost.

In `events.tsv`, `onset` is required and must be numeric; a row without it is skipped. A
missing duration is treated as zero. The event's text is taken from `trial_type`, then
`value`, falling back to the literal `event`. Exports from the Inference pane also include
`confidence` and `source_model` provenance columns, and the Annotations importer additionally
accepts RFC-4180 CSVs (`start_s`, `end_s`, `duration_s`, `class`) written by the Inference pane.

## Malformed sidecars never block a recording

Every sidecar parser is deliberately lenient. A missing file, a missing column, an `n/a`
cell, or JSON that does not parse yields an empty result rather than an error — a bad
sidecar should never stop a recording from opening.

The practical consequence is that **sidecar problems are silent**. If channel types or events
are not what you expect, check that the sidecar parsed rather than assuming it was applied.

The TSV reader splits on tab characters only. It does not handle quoting, escaping, comments,
or **gzip-compressed `.tsv.gz` sidecars** — a compressed sidecar reads as text and yields
nothing. Column lookup is case-insensitive, and both empty cells and `n/a` count as absent.

`channels.tsv` is matched to the recording **by row order**, not by name.

## How metadata is applied

Sidecar metadata forms the document's baseline. It is not an undoable edit and does not mark
the document as modified — it describes what the recording is, rather than a change you made
to it.
