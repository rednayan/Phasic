---
title: Glossary
description: Terms used throughout this manual.
---

# Glossary

**AIRM** — Affine-Invariant Riemannian Metric. The geodesic distance
`δ_R(A, B) = ‖log(A^(−1/2) B A^(−1/2))‖_F` on the manifold of symmetric
positive-definite covariance matrices. Used by Riemannian BCI decoders and `rASR`. See
[BCI pane](../panes/bci.md) and [ASR](../processing/asr.md).

**Annotation** — a marker on the timeline, with an onset, an optional duration and a text
label. Read from a file's annotation channel, a BIDS `events.tsv`, an XDF marker stream, or
added by you.

**ASR** — Artifact Subspace Reconstruction. Continuous cleaning of high-amplitude transients
by reconstructing the corrupted spatial subspace from the clean one. Supports Euclidean ASR
and Riemannian `rASR`. See [ASR](../processing/asr.md).

**Autoreject** — data-driven cross-validated epoch cleaning that learns per-channel amplitude
thresholds, repairs isolated bad trial channels via spherical-spline interpolation, and drops
severely corrupted epochs. See [ERP pane](../panes/erp.md#autoreject-automated-epoch-repair-and-rejection).

**BCI** — Brain–Computer Interface. In Phasic, the [BCI pane](../panes/bci.md) providing
causal `ecHT` oscillatory phase tracking and Riemannian spatial-covariance decoding.

**BDF** — a 24-bit variant of EDF, originating with BioSemi hardware. Phasic reads and writes
it.

**BIDS** — Brain Imaging Data Structure. A convention for organising datasets, with metadata
in sidecar files beside each recording. See [BIDS](../formats/bids.md).

**CAR** — Common Average Reference. Re-referencing each channel against the mean of the
others. See [Montages](../processing/montages.md).

**Contract** — a model's stated requirements: sample rate, window length, which channels in
which order. Compiled against a recording before inference runs. See
[Models](../models/).

**CSD** — Current Source Density (Surface Laplacian). A reference-free spherical-spline
spatial filter (`µV/m²`) that suppresses volume conduction and sharpens focal
cortical sources. See [Montages](../processing/montages.md#current-source-density-csd-surface-laplacian).

**DatasetProfile** — a declarative, model-agnostic JSON description of a headset or dataset's
channel quirks and metadata (renames, kinds, scaling, virtual bipolar pairs, drops, spatial
reference, cap template, mains Hz). Saved per user (`<user_dir>/profiles/`) or beside a
folder as `phasic-profile.json`. See [Models](../models/#three-layer-separation).

**Document** — one open recording, comprising a read-only source plus your
[edits](../editing/). Several panes can view the same document.

**DPSS** — Discrete Prolate Spheroidal Sequences (Slepian tapers). Orthogonal window tapers
used in multitaper spectral estimation for lower variance and reduced spectral leakage. See
[Spectrum pane](../panes/spectrum.md) and [Spectrogram pane](../panes/spectrogram.md).

**EA** — Euclidean Alignment. Unsupervised domain adaptation that whitens trial covariances
by the inverse square root of their arithmetic mean covariance so cross-session and
cross-subject distributions align. See [BCI pane](../panes/bci.md).

**ecHT** — Endpoint-Corrected Hilbert Transform. A causal frequency-domain bandpass and
Hilbert transform that eliminates edge distortion at the latest sample for real-time phase
and amplitude tracking. See [BCI pane](../panes/bci.md).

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

**FOOOF / `specparam`** — Fitting Oscillations & One-Over-F. Parameterizes a power spectrum
into a broadband aperiodic `1/f` background (`Fixed` or `Knee`) plus Gaussian oscillatory
peaks. See [Spectrum pane](../panes/spectrum.md#1f-fit-fooof-specparam).

**GFP** — Global Field Power. The spatial spread across channels at each instant, overlaid on
an ERP.

**ICA** — Independent Component Analysis. Separates the recording into statistically
independent components, so artifacts with a consistent spatial signature can be removed.

**Interpolation** — reconstructing a bad channel from its neighbours by spherical-spline
fitting. See [Bad channels](../processing/bad-channels.md).

**Karcher mean** — the Fréchet / Riemannian geometric mean on the SPD covariance manifold,
minimizing the sum of squared AIRM geodesic distances. Used as class prototypes in MDM and as
the tangent-space reference point in TSM. See [BCI pane](../panes/bci.md).

**Live Replay** — streaming an offline recording back through Phasic's real-time live engine
at adjustable speed with timed markers, causal edit carryover, and live BCI decoding. See
[Live Replay](../live/index.md#live-replay).

**LSL** — Lab Streaming Layer. The protocol Phasic ingests live data over. See
[Live and streaming](../live/).

**Manifest** — `manifest.json`, the file describing a model's contract. See
[Manifest reference](../models/manifest.md).

**Marker stream** — in XDF, a stream whose channel format is `string`. Markers are instants
and carry no duration.

**Master grid** — the single sample rate a BDF or EDF recording is presented on, taken from
its fastest channel, with slower channels interpolated up.

**MDM** — Minimum Distance to Mean. A parameter-free Riemannian classifier that assigns each
window's covariance matrix to the class with the nearest Karcher mean under AIRM distance.
See [BCI pane](../panes/bci.md).

**Modality** — the kind of signal a channel carries: EEG, ECG, respiration, SpO2,
acceleration, audio. Phasic privileges none of them.

**Model Library (`Models` tab)** — Phasic's document-independent Master–Detail workspace tab
for searching, filtering (scope, task, modality, licence, live recording compatibility),
installing, and managing ONNX models. See [Obtaining models](../models/zoo.md#obtaining-models).

**Montage** — a recombination of recorded channels: average reference, custom reference,
bipolar derivations, or Current Source Density (CSD).

**ONNX** — the model format Phasic runs. A model is an ONNX graph plus a manifest.

**Pane** — one tile of the workspace, targeting one document. See [Panes](../panes/).

**Preflight Readiness Matrix** — the zero-decode cohort table in
[Batch cohort inference](../batch/#batch-cohort-inference) that inspects file headers across
a BIDS dataset or plain folder and classifies every recording as `Ready`, `Adapted`, or
`Blocked` before scoring starts.

**PSD** — Power Spectral Density. How power is distributed across frequency. See
[Spectrum](../panes/spectrum.md).

**rASR** — Riemannian Artifact Subspace Reconstruction. Uses Ledoit–Wolf shrinkage covariances
and the Riemannian geometric median on the SPD manifold for stronger robustness to severe
bursts during calibration. See [ASR](../processing/asr.md).

**Recipe** — a saved processing pipeline, stored as intent rather than results, replayable
across a dataset. See [Batch and recipes](../batch/).

**RPA** — Riemannian Procrustes Analysis. Domain adaptation that recenters trial covariances
around their Riemannian Karcher mean and optionally normalizes manifold dispersion. See
[BCI pane](../panes/bci.md).

**Scalp EEG** — specifically brain channels recorded from the scalp. Narrower than
electrophysiological, and what the spatial analyses require.

**Session** — several live streams captured together on one clock into one XDF file.

**Sidecar** — a BIDS metadata file beside a recording: `channels.tsv`, `events.tsv`,
`events.json`, `_eeg.json` and others.

**SignalProvenance** — metadata tracking what has already been applied to a recording
(BIDS `SoftwareFilters` & `EEGReference`, `_channels.tsv` bad channels, `Edits`,
`DatasetProfile`, and `Bake to tab` steps) so ephemeral model preparation never silently
double-filters, double-resamples, or double-normalizes.

**Smart Fit** — automatic, transparent contract adaptation during inference: deriving bipolar
`A − B` pairs or CAR when declared (`input.reference`), omitting empty `optional` dynamic
groups, and Perrin spherical-spline synthesis of missing positioned EEG electrodes within a
default 25% safety cap. See [Inference pane](../panes/inference.md#smart-fit-spline-synthesis).

**Spec** — a serialisable description of an edit — a filter, a montage, a crop — stored
instead of a modified copy of your data.

**Superlet** — Adaptive Fractional Superlet. A time–frequency estimator combining a bank of
DC-corrected Morlet wavelets via their geometric mean for simultaneous time and frequency
super-resolution. See [Spectrogram pane](../panes/spectrogram.md).

**TrustSummary** — post-run quality summary computed for every inference run: `BAD_*`
artifact overlap %, mean winning-class confidence, mean normalized Shannon entropy,
collapsed-class checks, and actionable warnings (embedded in `RESULT`, companion
`*_events.json`, and `batch_inference_qc.tsv`).

**TSM** — Tangent Space Mapping. Projects SPD covariance matrices onto the Euclidean tangent
space at their Karcher mean so linear classifiers (such as Ledoit–Wolf shrinkage LDA) can be
applied directly. See [BCI pane](../panes/bci.md).

**Welch** — the averaged method Phasic uses for spectral estimation, smoother than a single
window.

**XDF** — Extensible Data Format, the Lab Streaming Layer's recording format. Several streams
on one session clock. See [XDF](../formats/xdf.md).

**ZapLine-plus** — adaptive spatial-spectral line-noise removal combining a two-pass comb
split with Denoising Source Separation (DSS) to remove 50/60 Hz mains interference without
carving a spectral notch. See [Filters & ZapLine-plus](../processing/filters.md#zapline-plus-spatial-spectral-line-noise-removal).

**Zero-phase** — filtering forward then backward so phase shifts cancel and nothing moves in
time. Used offline; live streams are filtered causally instead.
