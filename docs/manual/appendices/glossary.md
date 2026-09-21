---
title: Glossary
description: Terms used throughout this manual.
---

# Glossary

**Annotation** — a marker on the timeline, with an onset, an optional duration and a text
label. Read from a file's annotation channel, a BIDS `events.tsv`, an XDF marker stream, or
added by you.

**ASR** — Artifact Subspace Reconstruction. Continuous cleaning of high-amplitude transients
by reconstructing the corrupted spatial subspace from the clean one. See
[ASR](../processing/asr.md).

**BDF** — a 24-bit variant of EDF, originating with BioSemi hardware. Phasic reads and writes
it.

**BIDS** — Brain Imaging Data Structure. A convention for organising datasets, with metadata
in sidecar files beside each recording. See [BIDS](../formats/bids.md).

**CAR** — Common Average Reference. Re-referencing each channel against the mean of the
others. See [Montages](../processing/montages.md).

**Contract** — a model's stated requirements: sample rate, window length, which channels in
which order. Compiled against a recording before inference runs. See
[Models](../models/).

**Document** — one open recording, comprising a read-only source plus your
[edits](../editing/). Several panes can view the same document.

**EDF** — European Data Format, 16-bit. Phasic reads it but **cannot write it**.

**EDF+D** — the discontinuous variant, where records carry individual start times. **Not
supported** — see [BDF and EDF](../formats/bdf-edf.md#discontinuous-files-are-refused).

**Electrophysiological** — measuring bioelectric potential: EEG, EOG, EMG, ECG. Broader than
scalp EEG, and the distinction determines which operations apply. See
[Processing](../processing/#which-channels-each-operation-touches).

**Envelope** — a min/max summary drawn when zoomed out, showing the signal's extent per pixel
rather than individual samples. Sufficient to draw, insufficient to analyse.

**Epoch** — a fixed-length segment cut around an event, averaged with others in an
[ERP](../panes/erp.md); or one window of a model's output.

**ERP** — Event-Related Potential. The average response time-locked to a repeated event.

**FastICA** — the algorithm Phasic uses for [ICA](../processing/ica.md).

**GFP** — Global Field Power. The spatial spread across channels at each instant, overlaid on
an ERP.

**ICA** — Independent Component Analysis. Separates the recording into statistically
independent components, so artifacts with a consistent spatial signature can be removed.

**Interpolation** — reconstructing a bad channel from its neighbours by spherical-spline
fitting. See [Bad channels](../processing/bad-channels.md).

**LSL** — Lab Streaming Layer. The protocol Phasic ingests live data over. See
[Live and streaming](../live/).

**Manifest** — `manifest.json`, the file describing a model's contract. See
[Manifest reference](../models/manifest.md).

**Marker stream** — in XDF, a stream whose channel format is `string`. Markers are instants
and carry no duration.

**Master grid** — the single sample rate a BDF or EDF recording is presented on, taken from
its fastest channel, with slower channels interpolated up.

**Modality** — the kind of signal a channel carries: EEG, ECG, respiration, SpO2,
acceleration, audio. Phasic privileges none of them.

**Montage** — a recombination of recorded channels: average reference, custom reference, or
bipolar derivations.

**ONNX** — the model format Phasic runs. A model is an ONNX graph plus a manifest.

**Pane** — one tile of the workspace, targeting one document. See [Panes](../panes/).

**PSD** — Power Spectral Density. How power is distributed across frequency. See
[Spectrum](../panes/spectrum.md).

**Recipe** — a saved processing pipeline, stored as intent rather than results, replayable
across a dataset. See [Batch and recipes](../batch/).

**Scalp EEG** — specifically brain channels recorded from the scalp. Narrower than
electrophysiological, and what the spatial analyses require.

**Session** — several live streams captured together on one clock into one XDF file.

**Sidecar** — a BIDS metadata file beside a recording: `channels.tsv`, `events.tsv`,
`_eeg.json` and others.

**Spec** — a serialisable description of an edit — a filter, a montage, a crop — stored
instead of a modified copy of your data.

**Welch** — the averaged method Phasic uses for spectral estimation, smoother than a single
window.

**XDF** — Extensible Data Format, the Lab Streaming Layer's recording format. Several streams
on one session clock. See [XDF](../formats/xdf.md).

**Zero-phase** — filtering forward then backward so phase shifts cancel and nothing moves in
time. Used offline; live streams are filtered causally instead.
