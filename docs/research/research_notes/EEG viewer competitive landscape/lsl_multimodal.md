# LSL, Recording, and Multimodal Biosignal Tools (landscape as of Nov 2026)

Method note: 20 web searches/fetches, run 2026-11-11 ("accessed" date for all cells below). Most vendor pages carry no publication date, and I verified few 2025–2026 release notes. Where the source is older, the year is in brackets. Cells that no fetched source confirmed are marked **unknown**. Some cells come from search-result summaries, not full-page reads; these are marked (snippet). Check them before you quote them as fact.

## Capability matrix

Legend: Y = supported, P = partial, N = no, ? = unknown. Each cell has a source number. The sources are listed after the table.

| Tool | D1 formats in/out | D3 markers | D4 preproc | D6 spectral | D10 live LSL / sync | D11 online ML | D12 scripting | D15 platform/licence | D16 multimodal |
|---|---|---|---|---|---|---|---|---|---|
| **LabRecorder** | Writes XDF. Stores raw timestamps plus clock offsets, with no correction applied [S1] | Y: records marker streams as normal streams [S1] | N (recorder only) [S1] | N | Y: records every LSL stream and collects clock offsets. Offsets are applied at import, not at record time [S1] | N | ? | Open source, cross-platform [S2] (licence ?) | Y: any stream type, heterogeneous rates (format-level) [S1] |
| **pyxdf / xdf-Matlab (importers)** | Read XDF [S1] | Y: marker streams [S1] | Dejitter (linear fit) and clock-reset handling, on by default [S1][S3 snippet] | N | Applies clock-offset sync at import: a linear model per remote stream [S1] | N | Python / MATLAB | Open source | Format-level heterogeneous rates. Resample-to-common-timebase option [S11 snippet] |
| **SigViewer** | Reads XDF (since 0.6.0), GDF, EDF/BDF via BioSig. Imports/exports events as EVT (0.6.4) [S4] | Y: annotate and view events [S4][S5] | ? | ? | N (offline). libxdf 0.98 added clock-offset correction [S4] | N | ? | Win/macOS/Linux, open source (GPL per repo, not verified). Last release 0.6.4 (~2019). Last code push seen 2024-02-07 [S4] | P: loads and resamples multimodal XDF streams for post-hoc check [S5] |
| **MNELAB** | Reads XDF through pyxdf. Picks streams [S11] | Y: marker streams become annotations (well tested only for string markers) [S11] | Inherits MNE | Inherits MNE | N | N | Python | Open source | P: several streams are resampled to one rate. Bug #385: resampling assumes even sampling and uses only the first timestamp [S12] |
| **MoBILAB (EEGLAB plugin)** | Imports several EEG XDF streams plus a marker stream [S11] | Y [S11] | EEGLAB | EEGLAB | N | N | MATLAB | Needs MATLAB | P: resamples streams to a common rate [S11] |
| **EEGLAB** (xdf-EEGLAB) | Imports XDF [S2] | Y | Y | Y | N (offline). MATLABViewer is a separate tool [S2] | N | MATLAB | Free, needs MATLAB | P (EEG-centred) |
| **MNE-LSL** | LSL in. Player can replay files (feature request: XDF player that mocks all streams, including irregular ones) [S6][S7] | ? | Filters in the new viewer (proposed) [S7] | ? | Y: StreamLSL. Legacy StreamViewer connects to only **one** stream [S6] | N (gives buffers to user code) | Python | BSD, Python ≥3.10. 1.7.0 seen on PyPI [S6] | N (EEG-centred) |
| **StreamViewer (intheon)** | LSL in [S2] | ? | ? | ? | Y (online) [S2] | ? | ? | ? | ? |
| **BrainVision LSL Viewer** | LSL in [S2] | ? | ? | ? | Y (online) [S2] | ? | ? | Free download from Brain Products [S2] | ? |
| **LSL Viewer (liblsl.dart)** | LSL, serial ports, **XDF replay** [S2] | ? | ? | ? | Y. Web version uses a WebSocket bridge [S2] | ? | ? | Win/Linux/macOS/Android. iOS needs extra Apple entitlements [S2] | ? |
| **PhysioLabXR** | Records `.dats`, `.p` (pickle), `.m`, `.csv`, `.xdf` [S13] | ? | ? | ? | Y: records LSL streams [S13] | ? | Python | ? (licence not on that page) | P: screen capture as a stream (main display only). Webcam/audio not on that page [S13] |
| **PlotJuggler** | LSL plus other sources [S2] | ? | ? | ? | Y [S2] | N | Plugins | Open source | P: generic time series |
| **OpenBCI GUI** | Saves CSV or BDF+ (unfiltered). Plays back files. Reads SD files directly (v5) [S14] | ? | Filters (playback reprocessing) [S14] | Y: FFT widget [S14] | Y: LSL out (Networking widget), LSL in as a source [S14] | N | Processing (Java) | Open source, free | P: accelerometer AUX channels, EMG widgets [S14] |
| **NeuroPype / Pipeline Designer** | Offline XDF [S2] | ? | Y (pipelines) | ? | Y (online suite) [S2] | Y (pipeline-based, per vendor positioning; details not verified) | Visual pipelines + Python | Designer GPLv3. Engine is proprietary/commercial (secondary source) [S15] | ? |
| **Timeflux** | LSL / websockets [S16] | Y (event messages) | Y | ? | Y [S16] | Y: real-time classification and HIL retraining (BCI-HIL paper) [S16] | Python YAML graphs | MIT (as cited in S16) | ? |
| **BCI2000** | ? | Y (states) | Y | ? | Online. LSL listed as an online suite [S2] | Y (online signal processing) [S16] | MATLAB online code, Python layer [S16] | Free, open | N (EEG/BCI) |
| **OpenViBE** | ? | Y (stimulations) | Y | Y | Online. LSL listed [S2] | Y (well known; not verified this session) | Box-based scenarios | Free (AGPL, not verified) | ? |
| **BrainFlow** | Unified device API [S16] | ? | Y (filter utilities, not verified) | ? | ? | ? | Multi-language bindings | Open source | P (device support "still has limitations") [S16] |
| **iMotions** | Imports LSL. v9.1.7 adds an "LSL Timestamp" channel [S17] | Y | Y | ? | LSL and TTL listed (2023 brochure) [S18] | ? | API for extra sensors [S18] | Commercial (price not public) | **Y**: eye tracking, facial expression, GSR, ECG, EEG synced [S18]. v11 (5 Nov 2025): Pupil Labs Neon, Smart Eye Pro 12, Biosignalsplux [S19] |
| **BIOPAC AcqKnowledge** | Proprietary .acq (others ?) | Y: event markers | Y | Y: FFT HRV with Hamming/Hanning/Blackman windows [S20] | Acquires from BIOPAC hardware. LSL ? | N | ? | Commercial. Page date unknown (examples use v4.1) | **Y**: HRV (built-in QRS detector, RR extraction), automated EDA (tonic→phasic, SCR scoring, event-related EDA), media/video linked to data. Video sync about ±1 frame (33 ms) per hour [S20][S21] |
| **ADInstruments LabChart 8** | Proprietary .adicht (others ?) | Y | Y | ? | Hardware acquisition. LSL ? | N | ? | Commercial. BP module Windows only. HRV module Win+Mac [S22] | **Y**: HRV module (ECG or pulse, manual beat editing), Blood Pressure module (online/offline), Video Capture (.wmv, DirectShow, included in LabChart Pro) [S22] |
| **CED Spike2 v11** | Proprietary .smrx (others ?) | Y: event/marker channels [S23] | Y | ? | Hardware acquisition. LSL ? | N | Own script language (no Python found) [S23] | Windows 10/11 only, 64-bit. v11.00 dated Oct 2024 [S23] | **Y**: R-wave detection → tachogram (HRV), active cursors for peaks/thresholds/slope across channels [S23]. Video: ? |
| **PhysioZoo** | CSV, txt, PhysioNet WFDB [S24] | P (peak annotation editing) | Y | Y (HRV freq domain) | N | N | MATLAB / Python libraries | GPL. Compiled standalone, no MATLAB licence needed [S24] | Y: HRV, SpO2, ECG, PPG (pyPPG) modules. HRV works across mammal species [S24] |
| **NeuroKit2 (reference feature set)** | Library: arrays, `read_xdf` helper [S3] | Event-related analysis | Y: `*_process` per modality [S25] | Y (HRV freq) | N | N | Python | MIT (not verified this session) | **Reference set**: ECG (R-peaks → HRV time/freq/nonlinear, RSA with respiration), EDA (tonic/phasic, SCR, sympathetic index), RSP (rate, RRV, RVT), PPG, EMG. `bio_process` combines them [S25 snippet] |
| **Pupil Labs LSL relay** | Eye-tracking gaze plus events to LSL [S26] | Y (events) | N | N | Y. Docs describe post-hoc video-frame alignment with LSL time [S26] | N | Python | Open source | Eye tracking and scene video |
| **TimeShot** | Multi-USB-camera → .mp4, plus an LSL frame-index marker per frame [S27] | Y (frame markers) | N | N | Y | N | — | Windows only, .NET 8 [S27] | Video ↔ LSL sync |

D2 (performance) and D14 (export): I found no comparable published benchmarks for any tool. All cells are **unknown**, apart from the export formats listed under D1.

---

## Q1. Which multimodal capabilities are table stakes in physiology tools (AcqKnowledge, LabChart, Spike2) but usually missing from EEG-first viewers?

### Takeaway
All three commercial physiology suites ship automated beat detection with HRV/tachogram output and event-marker channels. AcqKnowledge and LabChart also ship automated EDA or blood-pressure scoring and **video recorded and linked to the data timeline**. EEG-first viewers usually have none of these. The open-source equivalents exist only as libraries (NeuroKit2) or single-purpose apps (PhysioZoo), not inside a viewer.

### Cited Findings
- AcqKnowledge HRV uses a built-in QRS detector to mark complexes for RR-interval extraction. Its FFT window can be Hamming, Hanning or Blackman. Measures can come from areas of interest or from the whole recording. — [BIOPAC](https://biopac.com/?p=15913) (snippet; page undated)
- AcqKnowledge EDA routines change tonic EDA into a phasic waveform, find and score SCRs, and do event-related EDA from stimulus events. — [BIOPAC automated EDA](https://biopac.com/?p=2363) (snippet)
- AcqKnowledge video: you scroll the video or the physiology data and the other jumps to the same point. Expected sync is within ±1 frame (33.3 ms) over 1 hour. WMV with time code is recommended. A Stimulator feature and an OUT103 LED sync cable are needed. — [BIOPAC App Note 270](https://www.biopac.com/Manuals/app_pdf/app270.pdf); [blog](https://blog.biopac.com/synchronize-participant-video-with-physiological-data/)
- LabChart HRV module: RR-interval variability from ECG or arterial pulse, human or animal. Beats can be added or removed by hand. It is not for systolic/diastolic BP variability. — [ADInstruments HRV](https://www.adinstruments.com/products/hrv); [KB](https://www.adinstruments.com/support/knowledge-base/can-i-use-hrv-module-calculate-variability-systolic-blood-pressure)
- LabChart Blood Pressure module: detects and reports cardiovascular parameters automatically, online or offline. Windows only. — [ADInstruments BP](https://www.adinstruments.com/products/blood-pressure)
- LabChart Video Capture: records and syncs video with the data file. WMV, DirectShow cameras. Included in LabChart Pro. — [ADInstruments Video Capture](https://www.adinstruments.com/products/video-capture)
- Spike2 makes tachogram channels from detected complexes (e.g. ECG R-waves for HRV). Its active cursors search for peaks, troughs, thresholds, slopes and % repolarisation across several channels. — [CED Spike2 analysis](https://ced.co.uk/products/spkovan)
- Spike2 v11: Windows 10/11, 64-bit. v11.00 dated Oct 2024. Scripting uses CED's own language. — [CED v11 history](https://ced.co.uk/ja/products/spike2history/11); [CED scripting](https://ced.co.uk/downloads/scriptspkexpr)
- PhysioZoo gives open (GPL) modules for HRV, SpO2, ECG and PPG, with CSV/txt/WFDB input and a compiled standalone build. — [arXiv 2309.04498](https://arxiv.org/abs/2309.04498); [PMC6180147](https://pmc.ncbi.nlm.nih.gov/articles/PMC6180147)
- NeuroKit2 has one `*_process()` pattern for ECG, RSP, PPG, EDA and EMG. HRV covers time, frequency and nonlinear domains, plus RSA from respiration. `bio_process`/`bio_analyze` handle several signals and switch between event-related and interval-related modes. — [PyPI neurokit2](https://pypi.org/project/neurokit2/0.1.2) (domains partly from third-party pages, not official docs)
- iMotions syncs eye tracking, facial expression, GSR, ECG and EEG. v11 (5 Nov 2025) added Pupil Labs Neon (blink and fixation import), Smart Eye Pro v12 and Biosignalsplux. — [iMotions brochure](https://imotions.com/wp-content/uploads/brochures/iMotions%20Lab.pdf); [MrWeb news](https://www.mrweb.com/drno/news38961.htm)

### Inferences
- Table-stakes list for "physiology-grade" multimodal review, as shared by the 3 commercial suites:
  1. R-peak / beat detection with manual beat add/remove editing.
  2. RR tachogram as a derived channel.
  3. HRV time and frequency domain over a selection or the whole file.
  4. Derived channels (rate from BP or pulse).
  5. Feature-search cursors across channels.
  6. Event-locked averaging/scoring (SCR).
  7. Linked video playback on the timeline.
- EDA scoring and BP parameter extraction are common but come as add-on modules (LabChart sells them separately).
- An EEG-first viewer that adds "derived channel from detected events" (R-peaks → tachogram) and a linked-video track would cover most of the gap. NeuroKit2 is the clearest open reference for which features to compute.

### Gaps
- No current (2025–2026) release notes were verified for AcqKnowledge 6.x or LabChart. Feature pages are undated.
- I found no information on whether AcqKnowledge, LabChart or Spike2 read/write XDF or bridge to LSL.
- SpO2, respiration-rate and IMU handling in the commercial suites was not verified.
- Spike2 video support was not confirmed in this session.

---

## Q2. What do XDF/LSL users say is missing in viewers for post-hoc review of multi-stream XDF files?

### Takeaway
No single offline viewer shows all XDF streams (regular, irregular, marker, video) on one synchronized timeline at their native rates. Current tools resample everything to one rate (MNELAB, MoBILAB, pyxdf), connect to one stream (MNE-LSL legacy viewer), or are unmaintained (SigViewer, last release about 2019). Video is handled outside XDF by side-car files plus frame-marker streams, and no viewer was found that plays such video back in sync.

### Cited Findings
- LabRecorder stores raw timestamps and clock offsets, with no correction. Sync and dejitter run at import (pyxdf/xdf-Matlab: linear fit per remote stream, clock-reset handling). — [LSL time sync docs](https://labstreaminglayer.readthedocs.io/info/time_synchronization.html)
- Official LSL list of offline XDF viewers: EEGLAB, NeuroPype, MNELAB, MoBILAB, SigViewer. That is all. Most online viewers are LSL-only. LSL Viewer (liblsl.dart) is the one online viewer listed that also replays XDF. — [LSL viewers page](https://labstreaminglayer.readthedocs.io/info/viewers.html)
- MNELAB bug #385: XDF resampling assumes even sampling. It uses only the first timestamp and ignores the rest. The maintainer's proposed fix is to interpolate all streams. — [mnelab#385](https://www.github.com/cbrnr/mnelab/issues/385)
- MNELAB must resample when more than one non-marker stream is selected (`fs_new`). Marker → annotation conversion is well tested only for string markers. A user got empty event IDs from an XDF marker stream. — [MNE forum: importing XDF](https://mne.discourse.group/t/importing-and-plotting-xdf-file-into-mne/9209); [MNE forum: event ids](https://mne.discourse.group/t/difficulty-reading-event-ids-from-xdf-file/8186)
- MNE users ask how to join data with different timestamps in one Raw object. — [MNE forum](https://mne.discourse.group/t/join-data-with-different-timestamps-in-mne-raw-object/3507)
- MNE-LSL: the legacy StreamViewer connects to only one LSL stream. Issues ask for a multi-stream viewer with per-channel filters/reference, and for an XDF Player that mocks all streams, including irregular ones. — [MNE-LSL StreamViewer API](https://mne.tools/mne-lsl/stable/generated/api/mne_lsl.stream_viewer.StreamViewer.html); [mne-lsl#51](https://www.github.com/mne-tools/mne-lsl/issues/51); [mne-lsl#129](https://www.github.com/mne-tools/mne-lsl/issues/129)
- SigViewer: XDF since 0.6.0, clock-offset correction via libxdf 0.98. Latest release v0.6.4 (about 7 years old). Last push seen 2024-02-07. — [ecosyste.ms releases](https://science.ecosyste.ms/projects/170405/releases); [SigViewer XDF paper](https://deepai.org/publication/sigviewer-visualizing-multimodal-signals-stored-in-xdf-extensible-data-format-files)
- A Brainstorm forum user wants to see selected (including non-EEG) channels between markers when using XDF. — [Brainstorm forum](https://neuroimage.usc.edu/forums/t/new-version-with-xdf-file-support/36484/7)
- Brain Products publishes a how-to for converting XDF into Analyzer format, which shows that mainstream EEG review tools do not read XDF natively. — [Brain Products](https://www.brainproducts.com/support-resources/how-to-convert-xdf-file-into-analyzer-compatible-format/)
- Video: raw video over LSL is "incredibly inefficient" (about 70 MB/s low-res). The advice is to record encoded video separately and stream frame counts with LSL timestamps. — [pylsl#71](https://github.com/labstreaminglayer/pylsl/issues/71). TimeShot uses this pattern (mp4 plus a per-frame LSL marker, Windows only) — [TimeShot](https://gh.hhj520.top/markspan/TimeShot). An SCCN validation found that capture devices drop frames — [SCCN video sync](https://sccn.ucsd.edu/~mgrivich/VideoSynchronization.html). Pupil Labs docs align video frames post hoc with LSL time — [Pupil Labs LSL relay](https://pupil-labs-lsl-relay.readthedocs.io/en/latest/guides/device_sync.html).
- PhysioLabXR records LSL to XDF/CSV/MAT/its own `.dats`, and can capture the screen as a stream. — [PhysioLabXR docs](https://physiolabxrdocs.readthedocs.io/en/latest/Recording.html)

### Inferences
- The biggest gap is a native-rate, multi-stream XDF timeline. Each stream would keep its own timestamps (irregular streams too) and share one time cursor, with no forced resampling.
- Further gaps:
  - Robust marker-stream → annotation mapping (numeric and string markers).
  - Visible sync/dejitter diagnostics (clock-offset plots, gaps, resets).
  - Per-stream channel selection.
  - Video side-car playback driven by an LSL frame-index stream.
- These are inferred from bug reports and workarounds. I found no formal user survey.

### Gaps
- No user survey or ranked list of complaints exists in what I found. The evidence is anecdotal (issues, forum threads).
- I could not open the mne-lsl #51/#129 threads in full. Their claims come from search snippets.
- D2 (performance with large multi-stream XDF files): no benchmarks found for any viewer.
- Current state (2026) of intheon StreamViewer, BrainVision LSL Viewer and NeuroPype pricing is not verified. The NeuroPype licence claim (Designer GPLv3, engine commercial) comes from a secondary wiki — [ruwiki](https://ru.ruwiki.ru/wiki/NeuroPype); [NITRC](https://www.nitrc.org/projects/neuropype/).
- OpenViBE, BrainFlow and BCI2000 details (D11, D12, licence) are thin. Only BCI2000 (19 amplifiers, MATLAB online code, Python layer) and Timeflux (MIT, real-time classification in BCI-HIL) are sourced — [Frontiers 2023](https://www.frontiersin.org/journals/human-neuroscience/articles/10.3389/fnhum.2023.1129362/text); [BCI-HIL](https://www.bci.lu.se/bci-hil).
- Lab.js was not researched. It is a browser experiment builder, not a signal viewer.

---

## Source key for matrix
- S1 [LSL time synchronization](https://labstreaminglayer.readthedocs.io/info/time_synchronization.html)
- S2 [LSL viewers list](https://labstreaminglayer.readthedocs.io/info/viewers.html)
- S3 [NeuroKit2 read_xdf source](https://neuropsychology.github.io/NeuroKit/_modules/neurokit2/data/read_xdf.html); [pyxdf (tessl mirror)](https://tessl.io/registry/tessl/pypi-pyxdf)
- S4 [SigViewer releases (ecosyste.ms)](https://science.ecosyste.ms/projects/170405/releases)
- S5 [SigViewer XDF paper](https://deepai.org/publication/sigviewer-visualizing-multimodal-signals-stored-in-xdf-extensible-data-format-files)
- S6 [MNE-LSL StreamViewer](https://mne.tools/mne-lsl/stable/generated/api/mne_lsl.stream_viewer.StreamViewer.html); [command line](https://mne.tools/mne-lsl/stable/resources/command_line.html)
- S7 [mne-lsl#51](https://www.github.com/mne-tools/mne-lsl/issues/51), [#129](https://www.github.com/mne-tools/mne-lsl/issues/129)
- S11 [LSL EEGLAB integration](https://labstreaminglayer.readthedocs.io/info/eeglab.html); [MNE forum](https://mne.discourse.group/t/importing-and-plotting-xdf-file-into-mne/9209)
- S12 [mnelab#385](https://www.github.com/cbrnr/mnelab/issues/385)
- S13 [PhysioLabXR recording](https://physiolabxrdocs.readthedocs.io/en/latest/Recording.html)
- S14 [OpenBCI GUI docs](https://docs.openbci.com/Software/OpenBCISoftware/GUIDocs); [widgets](https://docs.openbci.com/Software/OpenBCISoftware/GUIWidgets/); [LSL](https://docs.openbci.com/Software/CompatibleThirdPartySoftware/LSL/)
- S15 [NITRC NeuroPype](https://www.nitrc.org/projects/neuropype/)
- S16 [Frontiers 2023 BCI-HIL](https://www.frontiersin.org/journals/human-neuroscience/articles/10.3389/fnhum.2023.1129362/text)
- S17 [iMotions 9.1.7 release notes](https://imotions.com/release-notes/imotions-9-1-7)
- S18 [iMotions Lab brochure](https://imotions.com/wp-content/uploads/brochures/iMotions%20Lab.pdf)
- S19 [MrWeb iMotions 11](https://www.mrweb.com/drno/news38961.htm)
- S20 [BIOPAC HRV](https://biopac.com/?p=15913)
- S21 [BIOPAC App Note 270](https://www.biopac.com/Manuals/app_pdf/app270.pdf)
- S22 [LabChart HRV](https://www.adinstruments.com/products/hrv), [BP](https://www.adinstruments.com/products/blood-pressure), [Video Capture](https://www.adinstruments.com/products/video-capture)
- S23 [Spike2 analysis](https://ced.co.uk/products/spkovan); [v11 history](https://ced.co.uk/ja/products/spike2history/11)
- S24 [PhysioZoo arXiv](https://arxiv.org/abs/2309.04498)
- S25 [NeuroKit2 PyPI](https://pypi.org/project/neurokit2/0.1.2)
- S26 [Pupil Labs LSL relay sync](https://pupil-labs-lsl-relay.readthedocs.io/en/latest/guides/device_sync.html)
- S27 [TimeShot](https://gh.hhj520.top/markspan/TimeShot)
