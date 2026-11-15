# Phasic Out-Engineers Rivals but Skips Basics

Phasic's architecture addresses the field's hardest problems more directly than any free viewer in the notes, but it is missing the dull basics that decide whether people adopt a tool. It combines GPU trace rendering, out-of-core mmap decoding, native-rate multi-stream XDF, a non-destructive and undoable edit model, BIDS browsing, ASR, and a manifest-driven ONNX model runner in one native binary. No free desktop or browser viewer in the notes documents this combination. The performance edge is measured internally (criterion benches, a profiler HUD, recorded decode timings in `perf-plan.md`) but never published or compared against other viewers, so to outsiders it is still a claim. The gaps that matter most are not exotic analysis features. Every comparator publishes licence or usage terms, and every one whose platform is documented runs on more than one operating system. Most read BrainVision or EEGLAB files, and many write EDF, export figures, or keep a reproducible record of what the user did. Phasic ships no Windows or macOS build (both are expected to compile but are unverified), has no licence file, writes only BDF and XDF, cannot export a plot image, and does not save a document's edits (annotations, crop, channel map, filters) when it closes unless the user exports. Only processing chains persist, as JSON recipes. That matters because the field's loudest complaints are large-file performance and format lock-in, ahead of MATLAB dependence and reproducibility ([eeg-browsers](https://github.com/cbrnr/eeg-browsers); [MNE Discourse](https://mne.discourse.group/t/raw-plot-slow-or-cant-scroll-scrub/11550)). Phasic addresses the first by design and the fourth in part, since its edits are not yet saved. It can answer the second cheaply because the readers it needs belong in `phasic-core`, which also feeds the active web-viewer track. The best way to stand out is human-in-the-loop review of model output, provenance that leaves the app, and diagnostics for multi-stream XDF sync, all built on machinery Phasic already has. Most other open whitespace either sits inside Phasic's declared non-goals or is speculative.

## Eight market segments, one bridging position

The field is a set of segments that barely overlap. Each segment wins on a different axis, so "how does Phasic compare" needs a different answer per segment. The map below is qualitative. The notes give no data to place tools on numeric axes, so this is a segment diagram, not a scatter plot.

```mermaid
flowchart LR
  subgraph FREE["Free desktop viewers"]
    EDFb["EDFbrowser v2.16<br/>clinical breadth, video, HRV"]
    SigV["SigViewer v0.7.3<br/>light, reads XDF"]
  end
  subgraph TOOL["Open analysis toolboxes"]
    MNE["MNE-Python + MNELAB<br/>code-first, Qt browser"]
    EEGL["EEGLAB<br/>ICA / ASR / ICLabel, MATLAB"]
    BST["Brainstorm<br/>most GUI-complete"]
  end
  subgraph COMM["Commercial research suites"]
    BVA["BrainVision Analyzer 2<br/>History Tree, no code"]
    BESA["BESA / CURRY<br/>source imaging"]
  end
  subgraph CLIN["Clinical review + regulated AI"]
    PER["Persyst 15<br/>FDA seizure/spike/ESE"]
    NAT["Natus / NK / Cadwell<br/>acquisition + review"]
  end
  subgraph SLEEP["Sleep / PSG"]
    VIS["Visbrain / Luna Moonlight<br/>hypnogram, auto-stage"]
  end
  subgraph PHYS["Physiology suites"]
    ACQ["AcqKnowledge / LabChart / Spike2<br/>HRV, EDA, video"]
  end
  subgraph LSL["LSL / real-time"]
    LSLT["LabRecorder, MNE-LSL,<br/>OpenBCI GUI, BCI2000"]
  end
  subgraph WEB["Web viewers"]
    VID["VIDEPE, edfviewer<br/>client-side, Canvas"]
    PORT["NEMAR, Ceribell, EnsoData<br/>server / vendor cloud"]
  end
  PH(("Phasic<br/>native viewer + editor<br/>+ wasm core"))
  PH -.->|"native, GPU"| FREE
  PH -.->|"GUI subset of preprocessing"| TOOL
  PH -.->|"live ingest + XDF"| LSL
  PH -.->|"phasic-web, 6 verbs"| WEB
  PH -.->|"model-only staging"| SLEEP
```

Phasic sits between three segments. It is a **free native viewer** (it competes with EDFbrowser and SigViewer), a **GUI preprocessing editor** (it overlaps the GUI layer of EEGLAB, MNELAB and Brainstorm), and an **LSL/XDF review tool** (it overlaps LabRecorder's offline viewers). The web viewer extends it into the client-side browser segment. It deliberately does not compete with the clinical overlay layer (Persyst, encevis, autoSCORE), whose product is a regulatory label as much as an algorithm. Every cleared detector is marketed as an adjunct to clinician review, and clinical vendors bundle Persyst instead of building their own ([Persyst 15](https://www.persyst.com/persyst-p15/); [FDA K222002](https://www.accessdata.fda.gov/cdrh_docs/pdf22/K222002.pdf)).

The segments also differ in size and momentum. MNE-Python has the largest open footprint (**3,590 GitHub stars**) ([mne-python](https://github.com/mne-tools/mne-python)). Brainstorm reports **over 50,000 registered users** ([Brainstorm](https://neuroimage.usc.edu/brainstorm/Introduction)). EDFbrowser released three versions in about 13 months, most recently **v2.16 on 2026-11-05** ([EDFbrowser](https://www.teuniz.net/edfbrowser/)). A 2023 survey of 213 ERP researchers found that **more than 82% used at least one MATLAB-based tool**, and EEGLAB was used by 63% ([Mikheev et al.](https://apertureneuro.org/article/116386-the-art-of-brainwaves-a-survey-on-event-related-potential-visualization-practices)). That number matters for Phasic. Labs are leaving MATLAB because of licence costs ([Neurostars](https://neurostars.org/t/mne-python-of-matlab-for-eeg/16449); [r/cogsci mirror](https://axebps-redlib.hf.space/r/cogsci/comments/1ddv0ss/r_or_python_for_analyzing_eeg_data)), so a large stock of EEGLAB `.set` files now belongs to people who have no MATLAB and do not want to write Python just to look at their data.

## The feature matrix: strong engine, thin edges

The matrix compares Phasic with eight representative tools across the sixteen dimensions. The Phasic column comes from `phasic_baseline.md`, which records code-verified evidence at commit `a603cc7`. Competitor cells come only from the research notes. A "?" means *not verified in the notes*. It does not mean "absent". This is especially true for commercial products, where the notes never confirmed an absence.

**Legend:** S = supported · P = partial / plug-in / code-only · N = a source says absent · ? = not verified. **[V]** = vendor marketing (lower confidence). **[g]** = Phasic feature needs a non-default Cargo feature (`lsl`, `onnx`, `audio`).

| Dim | **Phasic** | EDFbrowser 2.16 | MNE + MNELAB | EEGLAB (+plug-ins) | Brainstorm | BrainVision Analyzer 2 [V] | Persyst 15 [V] | Visbrain Sleep / Luna Moonlight | Client-side web (VIDEPE / edfviewer) |
|---|---|---|---|---|---|---|---|---|---|
| D1 Formats | P: reads BDF, EDF+C, XDF. Writes BDF, XDF. No EDF write, no `.vhdr`/`.set`/FIF | S: EDF/BDF plus a dozen-plus vendor/ECG formats. Writes EDF/BDF/ASCII. No XDF/BV/`.set` | S: all MNE readers. XDF has 3 import modes | S: `.set` native. BVA-io, MFF, Neuroscan plug-ins | S: many MEG/EEG/iEEG/fNIRS formats + BIDS | S: >50 import formats. Exports EDF and generic | P: "reads all major vendors" (list not public) | S: EDF + annotations. Visbrain also reads `.hyp`/CSV; Luna imports NSRR | P: VIDEPE reads BV/EDF/TRC. edfviewer reads EDF/BDF. Neither writes |
| D2 Large-file navigation | **S: mmap, async decode, min/max overview, wgpu traces** | P: claims large datasets. Renderer not stated | P: optional OpenGL. Speed depends on platform | P: history of `eegplot` lag | S: continuous review in multiple windows | ? | S: multi-day EMU/ICU | S: Visbrain uses VisPy | P: Canvas/uPlot. Lazy loading only on the roadmap |
| D3 Annotation | S: undoable add/edit/span. Reads TAL/XDF/`events.tsv` | S: editor, import/export | S: annotation mode. MNELAB keeps edit history | S | S | ? | P: spike-cluster review | S: hypnogram editing | N/P: shows triggers only |
| D4 Preprocessing | S: Butterworth/notch, CAR/bipolar/double-banana, polyphase resample | S: IIR/FIR designer, montages on F-keys | S | S | S | S: filters | S: quick montage | ? | S: HP/LP/notch. VIDEPE adds re-ref and bipolar |
| D5 Artifact | P: bad-chan detect + spline interp, FastICA, **ASR (live too)**. No IC auto-labels | P: spike/glitch removal filter only | S: ICA + **ICLabel via ONNX** | S: **ASR, ICLabel, AMICA** | S: SSP, ICA, bad chan/trial detect | S: interactive ICA | S: automatic EMG/eye artifact reduction | ? | ? |
| D6 Spectral / TF | P: Welch, band power, STFT (one channel), band topomaps. No wavelets | S: FFT, **CDSA, aEEG** | P: PSD in Report. TF only in code | S: time-frequency | S: Morlet, Hilbert, FFT | S: FFT, wavelets | S: trends, aEEG, rhythmicity | S: spindle/K-complex/REM detection | P: edfviewer has Welch A/B comparison |
| D7 ERP | P: averaging, baseline, SEM, GFP. **Window fixed in code** | P: waveform averages | P: evoked plots in Report. GUI epoching ? | S: epochs, ERP, ERPimage | S | S: ERP, area/peak export | ? | ? | ? |
| D8 Source / connectivity / stats | N | N | P: mostly code-only | S: DIPFIT, LIMO, STUDY | S: MNE/dSPM, beamformers, PLV, Granger, stats | P: LORETA, coherence | S: ESI + MRI viewer | ? | P: VIDEPE source imaging |
| D9 Sleep | P: SleepFM auto-staging + hypnogram stats [g]. **No manual scoring** | P: hypnogram from annotations, manual scoring | P: scripted tutorial only | ? | ? | ? | P: sleep-state classification | S: live hypnogram stats; Luna adds POPS auto-staging | ? |
| D10 Live / LSL | S: pure-Rust LSL inlet, multi-stream, XDF recording [g]. Ingest only | P: follows a file that is still being written | P: MNE-LSL library | ? | P: CTF head-position only | ? | S: online detection | N | ? |
| D11 ML inference | S: ONNX manifest runner, prediction lanes [g]. Models not shipped | N | P: ICLabel ONNX | P: AI chatbot (help only, no inference) | ? | ? | S: **FDA-cleared** seizure/spike/ESE | P: Luna POPS. Visbrain detectors are pluggable | ? |
| D12 Batch / repro | P: JSON recipes, BIDS batch, 50-step undo. **Edits not saved per document** | P: TCP remote control, CLI converters | S: JSON record/replay pipelines + Python | S: history to script | S: pipeline editor writes scripts | S: **History Tree** templates | ? | P: Luna CLI. Visbrain N | ? |
| D13 BIDS | P: browser, sidecar inheritance, derivatives output (EDF/BDF only) | N | P: code only (mne-bids) | S: EEG-BIDS default | S: read + export | ? (not mentioned) | ? | ? | P: VIDEPE reads `electrodes.tsv` |
| D14 Export / figures | P: signal export with edits baked in. **No PNG/SVG** | S: print, PDF, image | S: HTML Report, SVG | ? | P: Plotly | S: generic export, peak export | P: DICOM export of ESI | P: stats tables | N (edfviewer: planned) |
| D15 Platform / licence | **P: tested on Linux only; Win/macOS expected to build, unverified. No LICENSE, no CI** | Linux/Win; macOS unsupported; GPL-3 | Cross-platform; BSD-3 | Needs MATLAB (cross-platform runtime); GitHub licence NOASSERTION | Win/mac/Linux, MATLAB Runtime (snippet); GPL-3 | Dongle, one-time fee; OS ? | Sold through EEG vendors; OS ? | Python (Visbrain) / browser (Luna, snippet); open | Browser; MIT / AGPL |
| D16 UX | P: 7 shortcuts, themes, 2D+3D topomaps, 18 channel kinds. **No cursors, no video** | S: **video sync**, cursors + ruler, multi-file timelock | S: butterfly, scale bars, themes | S: IC review (Viewprops) | S: 3D source, sEEG tools | S: History Tree | S: mobile review, vsBaseline trends | S: custom detectors | ? |

Source keys for the competitor columns: EDFbrowser ([site](https://www.teuniz.net/edfbrowser/), [manual](https://gitlab.com/Teuniz/EDFbrowser/-/raw/master/doc/manual.html)); MNE ([plot_raw](https://mne.tools/stable/generated/mne.viz.plot_raw.html), [MNELAB releases](https://github.com/cbrnr/mnelab/releases), [mne.Report](https://mne.tools/stable/generated/mne.Report.html), [sleep tutorial](https://mne.tools/stable/auto_tutorials/clinical/60_sleep.html)); EEGLAB ([plug-ins](https://eeglab.org/plugins/), [tutorials](https://eeglab.org/tutorials/), [News #21](https://sccn.ucsd.edu/eeglab/eeglab_news/EEGLAB_newsletter_issue_21.pdf)); Brainstorm ([intro](https://neuroimage.usc.edu/brainstorm/Introduction), [tutorials](https://neuroimage.usc.edu/brainstorm/Tutorials)); Analyzer ([product](https://brainvision.com/product/analyzer-2/), [export](https://pressrelease.brainproducts.com/analyzer-export/)); Persyst ([P15](https://www.persyst.com/persyst-p15/), [K222002](https://fda.innolitics.com/submissions/NE/subpart-b%E2%80%94neurological-diagnostic-devices/OMB/K222002), [universal review](https://www.persyst.com/technology/universal-review/)); Visbrain ([Frontiers 2017](https://www.frontiersin.org/articles/10.3389/fninf.2017.00060/full)) and Luna (Moonlight cells rest on a search snippet; direct fetch failed) ([Moonlight](https://zzz.bwh.harvard.edu/luna/apps/moonlight), [hypnograms](https://zzz.nyspi.org/luna/ref/hypnograms/)); web ([VIDEPE](https://github.com/VIDEPE/videpe), [edfviewer](https://github.com/peachiia/edfviewer)). Phasic evidence: `src/app/loader.rs:67,105,138`, `src/io/writer.rs:12-16`, `src/app/view.rs:356,448`, `src/ui/plot_wgpu.rs:407-515`, `src/asr/mod.rs`, `src/ica/fastica.rs`, `src/app/erp_view.rs:84-86`, `src/app.rs:423-430`, `Cargo.toml`.

The matrix shows a clear pattern. Phasic's strongest cells are the hard engineering ones: D2 navigation, D4 preprocessing, D10 live ingest, D11 model running, and the edit model behind D3 and D12. In most of these, the free competitors are partial or unverified. Its weakest cells are the cheap surface ones: D1 writing, D14 figures, D15 platform and licence, and the D16 basics of cursors and shortcuts. In those, almost every comparator is ahead. The pattern recurs because Phasic was built engine-first. The fix is not more analysis features. It is to finish the surface that a first-time user meets in the first ten minutes.

## Table stakes Phasic lacks, ranked by how many leaders ship them

The ranking counts how many of the eight comparators in the matrix are *verified* to have each feature. Unverified cells do not count, so commercial counts are lower bounds. Classification follows Phasic's declared scope. "In scope, missing" means nothing in the roadmap excludes it. "Worth reopening" means the feature was dropped and new evidence argues against that decision. Effort sizes (S = days, M = 1–3 weeks, L = more than a month) and architecture landings are this author's estimates, based on the module layout in the baseline. They are not measured.

| # | Missing table stake | Comparators verified (of 8) | Class | Effort | Where it lands |
|---|---|---|---|---|---|
| 1 | Builds for more than one OS, a stated licence, CI | Licence/terms: 8/8 (EEGLAB's GitHub licence shows as NOASSERTION). Multi-OS or cross-platform runtime: 6/8 verified (EDFbrowser, MNE, EEGLAB via MATLAB, Brainstorm, Visbrain/Luna, web); Analyzer and Persyst ? | In scope, missing (findings #19–#21) | S for LICENSE + notices + CI; M for Windows/macOS (`ort` uses `load-dynamic` on Linux) | Repo root, `.github/`, `Cargo.toml` |
| 2 | Reads research formats beyond EDF/BDF (BrainVision `.vhdr`, EEGLAB `.set`) | Any format beyond EDF/BDF: 7/8 (EDFbrowser, MNE, EEGLAB, Brainstorm, Analyzer, Persyst, VIDEPE). BrainVision or `.set` named: 3/8 (MNELAB, EEGLAB, VIDEPE; Analyzer's >50 formats are not listed in the notes; SigViewer reads BV outside the matrix) | **Worth reopening** (dropped 2026-07-05) | M per format | `phasic-core` `io/` as `SignalSource` readers, so the web viewer gets them too |
| 3 | Time-frequency beyond STFT (wavelets, CDSA/aEEG trends) | 5/8: EEGLAB, Brainstorm, Analyzer (wavelets/Morlet); EDFbrowser, Persyst (CDSA/aEEG) | In scope, missing | M | `dsp/spectrum.rs` sibling (pure) + `spectrogram_view.rs` |
| 4 | Source localisation, connectivity, statistics | 5/8: EEGLAB, Brainstorm, Persyst, VIDEPE, Analyzer (partial); MNE in code | Missing. **Recommend declaring it a non-goal** | L+ | n/a |
| 5 | A reproducible record of what was done, kept across sessions | 4/8: EEGLAB history, Brainstorm pipeline editor, MNELAB JSON pipelines, Analyzer History Tree. Phasic's recipes are a partial match | In scope, missing: per-document edit persistence | M | serde on `app/edits.rs` specs → project/sidecar file |
| 6 | Configurable ERP: epoch window, rejection, condition contrasts | 4/8: EEGLAB, Brainstorm, Analyzer; MNE in code. Phasic hard-codes −0.2…+0.8 s | In scope, missing (finding #34) | S for window/baseline UI; M for rejection + contrasts | `dsp/epoch.rs` (pure) + `app/erp_view.rs` |
| 7 | Figure export (image/PDF/SVG) | 3/8: EDFbrowser (print/PDF/image), MNE Report (SVG), Brainstorm (Plotly) | In scope, missing (planned in `plot-image-export.md`) | M | `ui/plot.rs` painter path; `plot.rs:992` already reserves the hook |
| 8 | Automatic artifact/IC classification | 3/8: EEGLAB ICLabel, MNELAB ICLabel-ONNX, Persyst artifact reduction | In scope, missing | M–L | `infer/` manifest runner + `ica/` |
| 9 | EDF write | 2/8 verified (EDFbrowser, Analyzer). MNE writes through code | In scope, missing (finding #12) | S–M | `io/writer.rs` beside the BDF path |
| 10 | Manual sleep-epoch scoring | 2/8 (EDFbrowser, Visbrain); plus Polyman, Luna outside the matrix | In scope, missing | M | `app/edits.rs` annotation spec + `ui/` scoring mode |
| 11 | Measurement cursors / ruler | 1/8 verified (EDFbrowser: two crosshairs + ruler). Physiology suites: Spike2 active cursors | In scope, missing | S–M | `ui/` overlay layer (cursors are interactive, so not painter) |
| 12 | Synchronised video | 1/8 in the matrix (EDFbrowser). Standard in clinical PSG and physiology suites | In scope, missing | L | New `io/` side-car + ui pane |

Three rows need comment. **Platform and licence rank first** because this is the row the most comparators meet. It is also the cheapest gap to close, and until it closes, no lab outside this machine can legally or practically run Phasic. Even EDFbrowser leaves a platform hole: it does not support macOS, and Mac users must build it or use a third-party build ([EDFbrowser](https://www.teuniz.net/edfbrowser/)). The licence work is not trivial, though. The baseline counts about 570 dependencies, including MPL-2.0 crates, and the SleepFM model is CC BY-NC 4.0, so third-party notices and a model fetch-on-demand policy belong in the same change.

**The format readers rank second, and the case for reopening them is strong.** Format incompatibility is tied for the most frequent complaint in the notes, with five or more independent sources. Examples include rejected non-compliant EDF, vendor `.eeg` files, a blank GDF import, and a compiled EEGLAB that cannot load XDF ([cbrnr/eeg-browsers](https://github.com/cbrnr/eeg-browsers); [eeglablist 2025](https://sccn.ucsd.edu/pipermail/eeglablist/2025/018454.html); [sccn/eeglab issues](https://github.com/sccn/eeglab/issues?q=is%3Aissue+is%3Aopen+sort%3Areactions-%2B1-desc)). Phasic's own BIDS browser already lists `.vhdr` and `.set` files and then greys them out (`src/io/bids/mod.rs:16,20`, finding #11 S2), so the decision to drop them is visible to users as a defect. The original decision (`bids-plan.md`, 2026-07-05) was a scope cut, not a technical objection: BIDS was scoped to EDF/BDF for that pass, and Phase 6 (BrainVision/EEGLAB) was then dropped when BIDS was declared done. Reopening it means weighing that focus decision against the evidence below. The MATLAB exodus increases the value of a `.set` reader. One more argument tips it: readers written as `SignalSource` implementations in `phasic-core` reach the web viewer for free. VIDEPE already reads BrainVision in the browser ([VIDEPE](https://github.com/VIDEPE/videpe)), so a client-side competitor has set that bar. BrainVision is the easier first target because its header is text and its data is binary. `.set` files may embed MATLAB v7.3/HDF5 data, so treat it as the larger task. That point is an engineering judgement, not a finding from the notes.

**Source, connectivity and statistics (row 4)** are common among the toolboxes, yet they are not one of Phasic's five stated non-goals. They should become one, explicitly. Doing D8 properly needs head models, MRI co-registration and statistical frameworks. Brainstorm, MNE and the BESA/CURRY line already own that ground ([Brainstorm](https://neuroimage.usc.edu/brainstorm/Introduction); [BESA](https://www.besa.de/products/besa-research/besa-research-overview/)). Building it would pull Phasic away from its viewer-editor identity. The interop path is better: clean, well-documented exports into those tools.

## Five decided non-goals, and why competitors chose differently

Phasic's declared non-goals hold up against the evidence. In each case the competitors who have the feature are a different kind of product, and they pay a cost that Phasic should not take on.

| Non-goal | Who has it, and why | Keep it out? |
|---|---|---|
| Closed-loop BCI / LSL outlet | BCI2000, Timeflux, OpenBCI GUI (LSL out); OpenViBE and NeuroPype too, though their details are not verified in the notes. They are real-time runtimes whose product is the loop itself ([BCI-HIL](https://www.frontiersin.org/journals/human-neuroscience/articles/10.3389/fnhum.2023.1129362/text); [OpenBCI](https://docs.openbci.com/Software/CompatibleThirdPartySoftware/LSL/)) | **Keep out.** Ingest plus XDF recording already covers the review use case. An outlet would turn Phasic into a runtime with latency guarantees |
| Live model inference | Persyst online detection, Ceribell every 10 s, encevis online ([Persyst](https://www.persyst.com/products/continuous-monitoring/); [Ceribell](https://ceribell.com/product/clarity/)). All of these are regulated bedside products | **Keep out.** Its value lies in clinical alerting, which needs a regulatory label. Even cleared alerts lag by "up to several minutes" ([K222002](https://www.accessdata.fda.gov/cdrh_docs/pdf22/K222002.pdf)) |
| Scripting library | MNE-Python, EEGLAB, FieldTrip. They are code-first by design | **Keep out**, but *emit* interop artefacts (see the provenance whitespace below). That way GUI work leaves a trail scripts can pick up, without Phasic becoming an API |
| Clinical / diagnostic device | Persyst, encevis, autoSCORE, Ceribell, EnsoSleep, all with FDA 510(k) ([K243743](https://radaislice.com/fda/K243743?from=legacy); [AASM](https://aasm.org/aasm-announces-first-autoscoring-certification-awarded-to-ensodata/)) | **Keep out.** The regulatory label is a large part of what customers pay for. A non-regulated tool cannot claim diagnostic detection |
| Model training | Braindecode (2.0.0, `from_pretrained`/`push_to_hub`) ([Braindecode](https://braindecode.org/dev/whats_new.html)). EPViz listed in-tool training as future work | **Keep out.** Training lives in Python. Phasic's job is to run the result faithfully |

One related scope cut is worth tracking but not reopening yet. The web viewer was cut to six functions: open, traces, scroll/zoom, filter preset, montage and PSD (`web-plan.md:117-130`). The web notes' own survey found **no client-side tool with non-destructive editing, ERP, topomaps or a spectrogram**. VIDEPE has source imaging but no ERP or annotation ([VIDEPE](https://github.com/VIDEPE/videpe)), and edfviewer has filters and PSD but no editing ([edfviewer](https://github.com/peachiia/edfviewer)). So the excluded features are where the web whitespace lies. Consolidation should finish first, but annotation editing and topomaps are the first candidates once the six functions are solid.

## Phasic's real edge is an engine others lack, measured only in-house

The claims below rest only on code evidence in the baseline. Where competitors are listed as lacking something, it means the notes found no verified support. Feature-gated capabilities are marked, because a default build has no LSL, audio or ONNX.

**Phasic addresses large-file navigation, the field's top complaint, by design.** Phasic benchmarks itself (criterion benches in `benches/`, the F12 profiler HUD, timings logged in `perf-plan.md`), but nothing is published or compared head-to-head with other viewers, so to outsiders this is still an architectural claim. Phasic memory-maps BDF/EDF and XDF (`crates/phasic-core/src/io/bdf.rs:9`, `io/xdf/mod.rs:177`). It decodes large windows off-thread (`src/app/view.rs:448`) and shows a min/max overview while it waits. It renders traces with raw wgpu inside egui's render pass, with GPU resources kept per pane (`src/ui/plot_wgpu.rs:407-515`). Competitors still struggle here. SigViewer loads all data into RAM, mne-qt-browser lags 2–3 s per scroll on some Apple-silicon setups until users downgrade Qt bindings or force OpenGL, and EEGLAB's FAQ tells users to switch off undo history to avoid running out of memory ([eeg-browsers](https://github.com/cbrnr/eeg-browsers); [MNE Discourse](https://mne.discourse.group/t/raw-plot-slow-or-cant-scroll-scrub/11550); [EEGLAB FAQ](https://sccn.github.io/others/TIPS_and_FAQ)). In the browser, the web notes' search found no viewer that renders EEG traces with WebGL or WebGPU. That negative comes from a bounded search of about 27 queries, and the closest rival to Phasic's web track, a Rust/wasm client-side EDF viewer (web-edf-viewer), was seen only in search snippets and should be examined directly. Phasic's own web GPU rendering and PNG export are taken from `web-plan.md`, since that separate repo was not inspected. edfviewer uses Canvas 2D with WebGL only on its roadmap ([edfviewer](https://github.com/peachiia/edfviewer)), and VIDEPE uses uPlot for traces ([VIDEPE](https://github.com/VIDEPE/videpe)). That the web viewer reuses the native WGSL is recorded in the web plan (`web-plan.md`), so treat that part as documented, not code-verified.

**Non-destructive, serialisable editing is rare and addresses a known gap.** Every edit is an undoable `*Spec` over a read-only source: annotations, channel map, crop, filter, montage, interpolation, ICA reject, ASR and preprocess. They apply in one fixed order for both display and export (`src/app/edits.rs`; `docs/manual/editing/index.md`). The web notes found no browser tool with undoable editing. The pain-point notes trace irreproducibility to multi-tool pipelines where parameters go unreported ([EPAT](https://pmc.ncbi.nlm.nih.gov/articles/PMC11133744/)). This is the base layer that the provenance whitespace below builds on.

**Native-rate multi-stream XDF is something MNELAB and others fall short on.** Phasic keeps heterogeneous per-channel sample rates (`crates/phasic-core/src/signal.rs:29-75`), dejitters in-core (`dsp/dejitter.rs`), and has 16 conformance tests (counted, not run, in the baseline) against the xdf-modules example files that pyxdf uses (`tests/xdf_conformance.rs`). Competitors resample everything to one rate. MNELAB's importer has a bug (#385): it assumes even sampling and uses only the first timestamp ([mnelab#385](https://www.github.com/cbrnr/mnelab/issues/385)). MNE-LSL's legacy viewer connects to only one stream ([MNE-LSL](https://mne.tools/mne-lsl/stable/generated/api/mne_lsl.stream_viewer.StreamViewer.html)). The LSL notes call a "native-rate, multi-stream XDF timeline" the biggest gap in their segment. Phasic already has it, so this is a strength to advertise, not whitespace to build. One caveat: Phasic's XDF clock fit uses plain least squares, while pyxdf uses robust regression (finding #9).

**ASR inside a viewer, including live ASR, is unusual.** ASR in the style of clean_rawdata ships in `src/asr/mod.rs`, and live ASR runs through `doc.asr_live` (`src/app/live.rs:481-485`, needs `lsl`). In the notes, ASR appears in EEGLAB's clean_rawdata and in the server-side Squiggly pipeline ([EEGLAB plug-ins](https://eeglab.org/plugins/); [Squiggly](https://github.com/alexdni/squiggly)). It is scoped to scalp EEG only (`src/app/document.rs:758-763`).

**A bring-your-own-model runner is rare outside academic prototypes [g].** Phasic's JSON manifest declares input rate, window, channel groups, classes and licence. It refuses to run a model whose contract cannot be met instead of padding the input, and it shows restrictive licences in the UI (`src/infer/manifest.rs`; `src/app/infer_view.rs:1972`). The notes found user-loaded models only in the academic prototypes EPViz and Robin's Viewer and in SignalPlant's DeepPlayer plugin; that search was not exhaustive. Commercial detectors are locked to their vendor ([EPViz](https://pmc.ncbi.nlm.nih.gov/articles/PMC9970073/); [Medical Device Network](https://www.medicaldevice-network.com/news/natus-fully-acquires-holberg-eeg/)). The manifest also matches the design the AI notes infer a runner needs: per-model channels, rate, window, normalisation and classes. This edge needs `--features onnx`, and no models ship in the repo (`models/` is gitignored), so a new user sees none of it.

**The analysis panes answer mne-qt-browser's oldest open requests.** Phasic has an in-viewer spectrogram, 2D and 3D topomaps, a GFP toggle in ERP, and montage switching on the fly (`src/app/spectrogram_view.rs`, `src/app/topo_view.rs`, `src/ui/topo3d_wgpu.rs`, `src/ui/montage.rs`). In mne-qt-browser these are long-open issues: spectrogram #248, topomap #144, GFP #112 and dynamic montage #252, some open for two to four years ([mne-qt-browser issues](https://github.com/mne-tools/mne-qt-browser/issues?q=is%3Aissue+is%3Aopen+sort%3Areactions-%2B1-desc)).

**BIDS support goes beyond what commercial and sleep tools document.** Phasic has a subject/session browser, sidecar inheritance and derivatives output with `recipe.json` provenance (`src/io/bids/mod.rs`; `src/app/batch.rs:351-355`). BIDS was not mentioned on the Analyzer or BESA pages, and the sleep notes found no BIDS evidence for any sleep tool. The open toolboxes have it (EEGLAB, Brainstorm), so this is an edge over viewers, not over toolboxes.

**Channel kinds are modality-agnostic, with 18 types.** They cover IMU quaternions and Euler angles, SpO2, snore, audio, PPG and EDA, with per-kind units and scales. Spatial operations restrict themselves to scalp EEG (`crates/phasic-core/src/signal.rs:29-75`). That foundation is what would let Phasic close part of the physiology-suite gap (see derived channels below) without a redesign.

## Whitespace: six inventions grounded in the gaps

Each item below is tied to a pain point or gap in the notes and placed against Phasic's architecture. Items whose demand is inferred rather than evidenced are labelled **speculative**.

```mermaid
flowchart TB
  subgraph PURE["Pure layers (phasic-core / src)"]
    DSP["dsp/ — wavelets, CDSA, R-peak→tachogram"]
    REC["recipe/ — methods text + MNE script emitter"]
    XDF["io/xdf + dsp/dejitter — robust fit, sync diagnostics"]
    RD["io/ — BrainVision, EEGLAB readers; EDF writer"]
  end
  subgraph MODEL["Edit model (app/edits.rs)"]
    SPEC["*Spec + provenance field<br/>(human / model:name@ver)"]
    SIDE["project / sidecar file"]
  end
  subgraph INF["infer/"]
    ICL["ICLabel-style IC classifier manifest"]
    HITL["accept / reject → human annotation"]
  end
  subgraph UI["ui/ panes"]
    CUR["cursors overlay"]
    PNG["PNG/SVG export (painter)"]
    SCORE["sleep scoring mode"]
    DIAG["XDF sync-diagnostics pane"]
    AB["edit-layer A/B toggle"]
  end
  WEB["phasic-web (wasm)"]
  RD --> WEB
  XDF --> WEB
  RD --> SPEC
  HITL --> SPEC
  SPEC --> SIDE
  SPEC --> REC
  ICL --> HITL
  SPEC --> AB
```

**Turn model predictions into reviewable annotations.** Every cleared AI product frames its output as an adjunct to human review. Yet the notes found no public documentation of accept/reject workflows or audit trails in any shipped product ([K243743](https://radaislice.com/fda/K243743?from=legacy); AI notes, Gaps). Two pieces of evidence point at the design. U-Sleep's confidence threshold raised REM precision in a Parkinson's/iRBD cohort **from 85% to 95.6%** ([Region H](https://research.regionh.dk/da/publications/fully-automated-sleep-staging-for-parkinsons-disease-and-isolated/)). Cerebra's "Editing Helper" suggests which epochs to review ([Sleep Review guide](https://sleepreviewmag.com/sleep-diagnostics/connected-care/ai-machine-learning/autoscoring-software-guide/)). Phasic already draws prediction and probability lanes. Three additions would complete the loop. First, add a provenance field on annotation specs (`human` vs `model:<name>@<version>`). Second, add an accept/reject action that turns a machine annotation into a human one, as an undoable edit. Third, add "next low-confidence window" navigation. Effort M. It lands in `app/edits.rs`, `infer/predict.rs` and the plot overlay. It stays inside scope because inference remains offline and nothing claims a diagnosis. The sleep notes found no open desktop viewer that combines staging, a confidence display and the correction loop in one native app. Moonlight comes closest, and it runs in the browser on an R backend.

**Make provenance leave the app.** The survey ranks reproducibility and programmability above GUI plotting. MNE users have asked since 2021 for a record of which reference was applied (#8962, 32 comments). The ARTEM-IS reporting tool exists because pipeline parameters go unreported ([Mikheev et al.](https://apertureneuro.org/article/116386-the-art-of-brainwaves-a-survey-on-event-related-potential-visualization-practices); [mne-python issues](https://github.com/mne-tools/mne-python/issues?q=is%3Aissue+is%3Aopen+sort%3Areactions-%2B1-desc); [EPAT](https://pmc.ncbi.nlm.nih.gov/articles/PMC11133744/)). Phasic's edit stack is already a complete and ordered description of the processing. A pure `recipe/` function could compile it into two artefacts. One is a methods paragraph with every parameter stated. The other is an equivalent MNE-Python script, an interop file and not a Phasic API, so it does not break the scripting non-goal. Effort M for the methods text. The script half is **speculative** in its fidelity, because Phasic's Butterworth filtfilt and ASR would have to be expressed as explicit, matching MNE calls and checked numerically, in the style of the existing parity checks. This is the clearest way to turn the GUI-reproducibility complaint into an advantage.

**Add sync diagnostics for XDF.** LabRecorder stores raw timestamps and clock offsets and applies no correction until import ([LSL time sync](https://labstreaminglayer.readthedocs.io/info/time_synchronization.html)). A user who sees misaligned streams therefore has no tool that shows *why*. A diagnostics pane would plot each stream's clock offsets, dejitter residuals, gaps and clock resets. It would ship with a switch to robust regression, which also fixes finding #9. Effort M. It lands in `phasic-core` `io/xdf` and `dsp/dejitter.rs` (pure and testable), plus one ui pane. Because the core is shared, it also strengthens the web track's XDF support. Demand comes from the LSL notes' synthesis of bug reports, not from a survey, so it is **moderately speculative**.

**Compare edit layers A/B.** encevis markets a toggle between raw and artifact-reduced display [V], and MEEDAV offers a raw-versus-clean comparison ([encevis](https://encevis.com/category/release/); [MEEDAV](https://arxiv.org/abs/2605.18296)). Phasic has no overlay or diff compare (D16). Its fixed pipeline (raw→ASR→interp→montage→filters→ICA→resample→normalize) means any stage can be bypassed for display without touching the source. A per-stage bypass toggle, or a ghost overlay of the trace before a chosen stage, is cheap here and expensive in tools that change data in place. Effort S–M. It lands in `app/view.rs` decode plus the overlay layer.

**Add derived channels from detected events.** All three commercial physiology suites ship beat detection with manual beat editing, an RR tachogram channel and HRV. AcqKnowledge and LabChart also link video ([BIOPAC](https://biopac.com/?p=15913); [ADInstruments HRV](https://www.adinstruments.com/products/hrv); [Spike2](https://ced.co.uk/products/spkovan)). EDFbrowser has a Pan-Tompkins QRS detector with HRV export. Open equivalents exist only as libraries (NeuroKit2) or single-purpose apps (PhysioZoo) ([NeuroKit2](https://pypi.org/project/neurokit2/0.1.2); [PhysioZoo](https://arxiv.org/abs/2309.04498)). Phasic already treats ECG and PPG as first-class kinds. A `DerivedChannelSpec` would compile an R-peak detector into an event list and then a tachogram channel, with beat edits as ordinary undoable annotation edits. That fits the spec pattern exactly. Effort M–L. It lands in a new pure layer (for example `physio/`) plus `app/edits.rs`. It is **speculative as a priority**: no Phasic user request in the notes asks for it, but it is where the modality-agnostic design pays off.

**Open BIDS EEG from public archives.** NEMAR is the only portal with a built-in EEG viewer. OpenNeuro's viewer handles only text and NIfTI, and no third-party "open in viewer" handoff exists. NEMAR keeps a Zarr v3 copy with display-oriented `view/` arrays, but its byte-range delivery is not yet accepted ([NEMAR](https://nemar.org/dataset/on004362); [OpenNeuro guide](https://openneuro.readthedocs.io/user_guide.html)). The web viewer, which already does "open" as one of its six functions, could accept a dataset or file URL and stream BDF/EDF by HTTP range request. Effort L, and **speculative**, because it depends on how the portals handle CORS and on NEMAR's plans. It belongs on the web track after consolidation.

Smaller ideas with good fit: a **dataset QC table** over a BIDS tree that reuses the four bad-channel criteria in batch mode (MNE automated-QA requests #7098, #12384; demand for a "dashboard" is inferred, so **speculative**). Also a **de-identifying export**: the web notes found no client-side tool that documents header de-identification, and Phasic's BDF writer already blanks subject metadata to "X" by accident (finding #13), so making that a deliberate, labelled option is mostly a UI decision.

## A three-step sequence that respects consolidation

The active tracks are consolidation (findings, hardening) and the web viewer. The sequence below puts consolidation-shaped work first. It moves readers into `phasic-core` early so the web viewer benefits, and it defers anything that widens scope. Effort labels are estimates.

| Horizon | Item | Effort | Why now / why then | Track fit |
|---|---|---|---|---|
| **Now** | LICENSE + third-party notices + CI; Windows/macOS build | S / M | Blocks every outside user; every comparator publishes terms, and every one with a documented platform runs on several OSes | Consolidation (#19–#21) |
| **Now** | Fix export correctness #6, #7, #8 before adding formats | S–M | New writers would inherit silent truncation and rate loss | Consolidation |
| **Now** | ERP epoch/baseline window UI | S | Finding #34; hard-coded windows undercut the ERP pane | Consolidation |
| **Now** | Save edits as a project/sidecar file | M | Phasic's edge (the spec stack) is lost on close today; 4/8 comparators keep a reproducible record | Consolidation |
| **Now** | Measurement cursors (overlay) | S–M | EDFbrowser baseline; cheap within the overlay rule | Consolidation |
| **Now** | Publish a large-file benchmark (criterion + doc) | S | The community comparison has no quantitative benchmarks ([eeg-browsers](https://github.com/cbrnr/eeg-browsers)); makes the top edge visible | Consolidation |
| **Next** | BrainVision reader, then EEGLAB `.set`, in `phasic-core` | M + M | Reopened: format pain is top-2; BIDS already lists the files; reaches web for free | Both |
| **Next** | EDF writer | S–M | Sleep/clinical interchange is EDF-centred | Consolidation |
| **Next** | PNG/SVG figure export | M | Already planned; the web already exports PNG | Consolidation |
| **Next** | Prediction accept/reject + provenance field | M | Strongest whitespace; reuses `infer/` | Native |
| **Next** | Methods-paragraph export | M | Provenance gap; pure `recipe/` work | Native |
| **Next** | XDF sync diagnostics + robust clock fit | M | Fixes #9; extends a real edge | Both |
| **Later** | ICLabel-style IC classifier through the manifest runner | M–L | Table stake in EEGLAB/MNELAB; would let recipes include ICA (currently excluded "until an auto-classifier exists", `src/recipe/mod.rs:9-11`); `sccn/ICLabel` is BSD-2-Clause per the GitHub API, but default-build `onnx` gating must be decided | Native |
| **Later** | Manual sleep scoring mode + auto-stage-then-correct | M | Sleep baseline; pairs with HITL review | Native |
| **Later** | Wavelet TF / CDSA trends | M | Table stake for TF; CDSA common in clinical/sleep tools | Both |
| **Later** | Edit-layer A/B overlay; derived channels (R-peak/HRV); video side-car; archive deep-link | S–M / M–L / L / L | Differentiators once the basics are in | Native / web |

The sequence follows one principle. **Make the existing edge reachable before adding new edge.** The spec stack, the fast renderer and the model runner are invisible to someone who cannot install Phasic, cannot open their `.vhdr`, and loses their edits on close. The first column of work is therefore a set of fixes to reachability, not features.

## What this analysis cannot tell you

Most commercial cells are unknown. Vendor manuals for Persyst, Analyzer, NeuroWorks, Profusion and the other PSG suites sit behind logins or sales contact, so the notes never confirmed an absence. Every commercial count in the ranking is a lower bound. Many competitor claims come from vendor marketing or search snippets, and those are flagged in the notes. The NeuroWorks page returned 403 and rests on snippets. The AnyWave wiki and EEGLAB `eegplot` used standalone are mostly unverified. The notes also conflict in places. SigViewer's latest release is **v0.7.3 (2026-09-29)** by live GitHub API data in one note and "0.6.4, about 2019" in another; this report uses the live API data. mne-qt-browser's annotation and overview-bar features are verified from the `plot_raw` docs in one note and marked unverified in another. One note cites a 510(k) for encevis modules (K211452) while another found no clearance number. No source gave pain-point weights by reactions, since tracker fetches showed comment counts only, so the complaint ranking counts independent sources, not votes. On the Phasic side, the matrix uses code evidence at `a603cc7`. Several edge details remain doc-only: native-versus-wasm bit-identical decode, the roughly 200 KB wasm size, and model parity artefacts that live in the gitignored `models/` folder. The effort estimates and architecture landings are this author's judgement and have not been checked against an implementation plan.

## Conclusion

The competitive question for Phasic is not "which analysis features are missing". It is "why would anyone outside this machine reach the features that are already there". The field's two loudest complaints are slow large-file review and format lock-in. Phasic's architecture targets the first more directly than any free competitor (a published benchmark would turn that into a measured claim), and it is a few reader modules away from easing the second for both its native and web front ends. Its hard-won assets are the spec-based edit model, native-rate XDF and the manifest runner. Today they hide behind a Linux-only binary with no licence, no session file and no image export.

The more interesting implication is strategic. Phasic's spec model makes it the natural place to resolve the tension between "GUI tools are not reproducible" and "scripts are not inspectable". It can emit the trail that the reproducibility literature asks for, and it can host the human-in-the-loop review loop that every regulated AI product promises but none publicly documents. Neither needs Phasic to give up a non-goal. Both reuse code that already exists. That combination, a fast native viewer whose every click is a reviewable, exportable spec, is a position no tool in the notes occupies.
