# Phasic reference manual

The manual documents what every part of Phasic does. It is a **reference**, not a course:
each page describes one pane, format, or operation, and is meant to be looked up rather
than read front to back.

The Markdown lives in this repository, beside the code it describes, so a change to a pane
and a change to its page belong in the same commit. The website builds these files; it does
not hold its own copy.

## Contents

| Chapter | Covers |
|---------|--------|
| [About](about.md) | What Phasic is, what it is not, project status |
| [Installation](installation/) | Platforms, [updates](installation/updates.md), building, feature flags, the ONNX runtime, sample data, [releasing & signing](installation/releasing.md) |
| [Interface](interface/) | [Layout](interface/index.md), [Toolbar](interface/toolbar.md), [Inspector](interface/side-panel.md), [Tools panel](interface/tools-panel.md), [Shortcuts](interface/shortcuts.md), [Theming](interface/theming.md) |
| [Panes](panes/) | [Plot](panes/plot.md), [Topomap](panes/topomap.md), [Spectrum](panes/spectrum.md), [Spectrogram](panes/spectrogram.md), [ERP](panes/erp.md), [ICA](panes/ica.md), [BCI](panes/bci.md), [Recipe](panes/recipe.md), [Script](panes/script.md), [Inference](panes/inference.md), [Model Library](models/zoo.md#obtaining-models) |
| [Data & formats](formats/) | [BDF/EDF](formats/bdf-edf.md), [XDF](formats/xdf.md), [BIDS](formats/bids.md), [Export](formats/export.md) |
| [Editing](editing/) | Non-destructive edits, annotations, channel map, crop, undo |
| [Processing](processing/) | [Filters](processing/filters.md), [Montages](processing/montages.md), [Bad channels](processing/bad-channels.md), [ASR](processing/asr.md), [ICA](processing/ica.md), [Resampling](processing/resampling.md) |
| [Models & inference](models/) | [Concepts](models/index.md) (Dataset Profiles, Smart Fit, Signal QC), [The zoo & Model Library](models/zoo.md), [Manifest](models/manifest.md), [Adding a model](models/adding-a-model.md) |
| [Live & streaming](live/) | LSL ingest, sessions, audio monitoring, XDF recording |
| [Batch & recipes](batch/) | Recipe definition, BIDS batch runner, Batch Cohort Inference (BIDS & plain folders) |
| [Correctness](correctness/) | How results are verified: conformance oracles, parity fixtures, round-trips |
| [Appendices](appendices/) | [Troubleshooting](appendices/troubleshooting.md), [Environment variables](appendices/environment.md), [Glossary](appendices/glossary.md) |

## Conventions

Every feature page opens with a reference block:

```
Pane:       Plot
Panel:      Tools ▸ Filters
Shortcut:   —
Requires:   (no feature flag)
Applies to: electrophysiological channels
```

**Requires** names the [feature flag](installation/feature-flags.md) a build needs for the
feature to exist at all. A build without it does not show the feature.

**Applies to** names the channel kinds the operation accepts. Phasic treats no modality as
privileged, and several operations are meaningful only for some kinds — spatial operations
such as re-referencing and ICA act on electrophysiological channels and leave an SpO2 or
accelerometer channel untouched. Where an operation applies to everything, the line reads
`all channel kinds`.
