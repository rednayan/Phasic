# Open-source EEG/MEG analysis toolboxes: GUI capabilities (as of 2026-11-11)

Scope: EEGLAB (+ clean_rawdata/ASR, ICLabel, AMICA, EEG-BIDS, LIMO, DIPFIT), Brainstorm, MNE-Python GUI layer
(mne-qt-browser, MNELAB, mne-gui-addons, mne.Report, MNE-LSL), FieldTrip, SPM (M/EEG), Cartool, AnyWave.
Research date: 2026-11-11. Evidence rule used: a matrix cell is `yes` / `partial` / `no` only when a page fetched in
this session said so. Everything else is `unknown`. "Not mentioned on a page" is recorded as `unknown`, not `no`.
Fetch summaries were lossy (for example, the EEGLAB plug-in page summary did not list Picard, which is known to be
distributed as an EEGLAB plug-in), so absence of evidence below is weak.

## Q1. What is each toolbox's GUI good at vs. where users must drop into code?

### Takeaway
Brainstorm is the most GUI-complete toolbox (raw review, events, artifacts, source, connectivity, stats, and a
pipeline editor that generates scripts), and runs without a MATLAB licence. EEGLAB has a full menu GUI for the
classic ICA preprocessing chain and records GUI actions as script history. MNE-Python is code-first: its GUI parts
are a raw/epochs browser, a few special-purpose viewers, HTML reports, and the third-party MNELAB front end.
FieldTrip is scripting-first; `ft_databrowser` is its interactive viewer (vertical/butterfly/component views, artifact
marking returned into the script cfg). Cartool is a Windows C++ GUI app strong in microstates and source imaging.

### Cited Findings
- **Brainstorm** features listed on its intro page: reads many MEG/EEG/iEEG/fNIRS formats incl. BIDS datasets;
  filtering, resampling, epoching, averaging, SSP and ICA artifact correction, bad trial/channel detection;
  time-frequency (Morlet, FFT, Hilbert); minimum-norm (dSPM, sLORETA, Z-score), dipole scanning/fitting;
  connectivity (correlation, coherence, Granger, PLV, PAC) at sensor and source level; parametric and
  non-parametric group statistics; pipeline editor that applies a process to many files and generates scripts;
  plug-in structure — [Brainstorm Introduction](https://neuroimage.usc.edu/brainstorm/Introduction)
- Brainstorm runs as a standalone executable (Windows/macOS/Linux) without a MATLAB licence — [Brainstorm Introduction](https://neuroimage.usc.edu/brainstorm/Introduction)
- Brainstorm standalone needs the free MATLAB Runtime (R2023a 9.14 listed) — [Brainstorm Installation (search snippet only)](https://neuroimage.usc.edu/brainstorm/Installation?action=raw)
- Brainstorm standalone cannot run MATLAB scripts or custom processes without recompiling (forum, search snippet only) — [Brainstorm forum](https://neuroimage.usc.edu/forums/t/initiating-brainstorm-after-losing-matlab-licence/55457)
- Brainstorm GUI tutorials include: continuous recordings review, multiple windows, event markers, bad channels,
  artifact detection, SSP, ICA (in epilepsy tutorial), GEDAI denoising, source estimation, scouts, beamformers,
  time-frequency, connectivity, connectivity graphs, Granger, statistics, pipeline editor, workflows, scripting,
  writing custom processes, export to BIDS, sEEG suite (CT-MRI coregistration, contact localization, GARDEL),
  NIRSTORM fNIRS, real-time head positioning (CTF MEG), export figures to Plotly — [Brainstorm Tutorials](https://neuroimage.usc.edu/brainstorm/Tutorials)
- **EEGLAB** has a "Using EEGLAB history" tutorial (11a) — the command-history mechanism; also tutorials for BIDS
  import (4d) and a BIDS pipeline (11f). Data stored as `.set` (+ optional `.fdt`) — [EEGLAB and Python](https://eeglab.org/others/EEGLAB_and_python.html)
- EEGLAB "does not work natively in Python"; options are Oct2py via Octave (most stable, ~2x slower), MNE readers,
  MATLAB Engine (not recommended), and EEGPrep (beta Python re-implementation of the default pipeline) — [EEGLAB and Python](https://eeglab.org/others/EEGLAB_and_python.html)
- EEGLAB plug-ins listed: clean_rawdata ("Rejects bad channels and bad portions of data using ASR"), ICLabel,
  Viewprops, AMICA, EEG-BIDS, BVA-io, MFF-matlab-io, Neuroscan-io, LIMO, DIPFIT, NFT, ROIconnect, trimOutlier — [EEGLAB plug-ins](https://eeglab.org/plugins/)
- EEGLAB 2026.0 "focuses on improved reproducibility across MATLAB and Python workflows, expanded STUDY level
  functionality"; ships a CLAUDE.md file to guide AI coding assistants; an AI chatbot was added to the EEGLAB home page — [EEGLAB News #21](https://sccn.ucsd.edu/eeglab/eeglab_news/EEGLAB_newsletter_issue_21.pdf)
- EEGLAB 2025.0 made EEG-BIDS a default plug-in and updated ICLabel, clean_rawdata, dipfit — [EEGLAB News #19 (search snippet)](https://sccn.ucsd.edu/eeglab/download/EEGLAB_newsletter_issue_19.pdf); 2025.1 added MATLAB 2025 compatibility — [EEGLAB News #20 (search snippet)](https://sccn.ucsd.edu/eeglab/download/EEGLAB_newsletter_issue_20.pdf)
- New EEGLAB plug-in GEDAI: unsupervised artifact correction via leadfield-based generalized eigenvalue decomposition — [EEGLAB News #21](https://sccn.ucsd.edu/eeglab/eeglab_news/EEGLAB_newsletter_issue_21.pdf)
- **mne-qt-browser** is "an alternative backend for plotting multichannel time series data", built on PyQtGraph/Qt;
  supports `ICA.plot_sources()` for Raw and Epochs; has a benchmark test suite — [mne-qt-browser GitHub](https://github.com/mne-tools/mne-qt-browser)
- **mne-gui-addons** provides two GUIs: locating intracranial contacts from CT/MR, and viewing time-frequency source
  estimates (dev version 0.2.0.dev48) — [mne-gui-addons](https://mne.tools/mne-gui-addons/)
- **mne.Report** builds HTML reports from raw (with PSD), epochs (PSD, drop log, epochs image), evoked, ICA (with
  ECG/EOG scores), BEM, covariance, forward/inverse, source estimates, coregistration, code blocks and arbitrary
  figures; figure "slides" with slider; tags and collapsible sections; images WebP/PNG/SVG — [mne.Report](https://mne.tools/stable/generated/mne.Report.html)
- MNE sleep staging is a scripted tutorial (band-power features + scikit-learn RandomForest, ~0.687 accuracy on test
  subject), not a GUI — [MNE sleep tutorial](https://mne.tools/stable/auto_tutorials/clinical/60_sleep.html)
- **MNELAB** (GUI for MNE) recent releases: v1.7.1 (2026-10-19) channel/event/annotation-type checkboxes;
  v1.7.0 XDF import modes (continuous/discrete/annotations), configurable line-noise removal, settings profiles;
  v1.6.0 pipelines that record and replay processing steps as JSON, History entries for event/annotation edits;
  v1.5.7 ONNX ICLabel model in standalone releases ("Label ICs"); v1.5.5 XDF string streams; v1.5.3 Resample;
  v1.5.2 customizable toolbar, EEGLAB import fix — [MNELAB releases](https://github.com/cbrnr/mnelab/releases)
  (only v1.7.1's year is confirmed via GitHub API; other years inferred as 2026 from ordering)
- MNELAB v1.0.3 added standalone installers for macOS and Windows — [MNELAB PyPI/ecosystem (search snippet)](https://science.ecosyste.ms/projects/1378/releases)
- **FieldTrip** latest release per homepage 20251201 (SSS with movement correction in `ft_denoise_sss`, custom
  preprocessing functions in `ft_preprocessing`); "the MATLAB toolbox for MEG, EEG, and iEEG analysis"; GPL — [FieldTrip home](https://www.fieldtriptoolbox.org/)
- **AnyWave**: free, multi-platform, plug-in based; latest stable 2.7.5; Linux build runs as a docker container;
  docker docs reference MATLAB Runtime R2024b (search snippet only) — [AnyWave wiki](https://gitlab-dynamap.timone.univ-amu.fr/anywave/anywave/-/wikis/home)
- **Cartool**: "under active development"; Apache 2 licence; Jan 2025 open-source release with EDF/BDF fix
  (search snippets only) — [Cartool docs](https://denisbrunet.github.io/Cartool/requirements.html); [Cartool group](https://groups.google.com/g/cartool)

### Inferences
- Brainstorm's GUI covers the most of the 16 dimensions from menus alone; EEGLAB covers preprocessing/ICA/ERP/STUDY;
  MNE requires Python for nearly everything beyond browsing, which is the gap MNELAB targets.
- MNELAB is converging on EEGLAB-style features (history, replayable pipelines, ICLabel, XDF), showing that
  "GUI actions become a reproducible script/pipeline" is now an expected feature.
- Users drop into code for: batch over many subjects in EEGLAB/MNE (STUDY in EEGLAB partly covers it), custom
  statistics, ML, and any FieldTrip analysis.

### Gaps
- FieldTrip `ft_databrowser` (verified from help header [FTdb](https://raw.githubusercontent.com/fieldtrip/fieldtrip/release/ft_databrowser.m)): viewmodes vertical/butterfly/component (ICA/PCA
  topographies beside time courses); shows events; manual mark/unmark of artifact segments stored as Nx2 sample
  matrices in `cfg.artfctdef.xxx.artifact` and returned in the output cfg; `cfg.preproc` on-the-fly filters. It is a
  GUI layered on a scripted cfg struct. Keyboard shortcut list not in header.
- AnyWave wiki fetch failed (connection refused); AnyWave cells rest on search snippets only.
- mne-qt-browser annotation editing, bad-channel marking, overview bar: not verified (docs URL returned 404).
- SPM (M/EEG) GUI capabilities not researched; only version/licence/stars obtained.
- Cartool and AnyWave feature lists not verified beyond snippets.

## Q2. What features are ubiquitous across ALL of them (table stakes)?

### Takeaway
Among the toolboxes with verified feature content (Brainstorm, EEGLAB, MNE+MNELAB; FieldTrip browser partially), the shared baseline is:
multi-format import, scrolling multichannel raw viewer with events, band-pass/notch filtering, re-referencing,
resampling, bad-channel handling, ICA, epoching/averaging (ERP), PSD/time-frequency, BIDS import, and some form of
scripting/reproducibility. Source localization and group statistics are near-universal in the MATLAB toolboxes
but are code-only in MNE.

### Cited Findings
- Brainstorm: filtering, resampling, epoching, averaging, SSP/ICA, bad channels/trials, TF, BIDS — [Brainstorm Introduction](https://neuroimage.usc.edu/brainstorm/Introduction)
- EEGLAB tutorial index covers import, events, channel locations, filtering, re-referencing, resampling, visual and
  automated rejection, ICA, epoching, ERP, time-frequency, STUDY statistics, scripting/history, BIDS, export — [ETu](https://eeglab.org/tutorials/)
- EEGLAB: ASR (clean_rawdata), ICLabel, AMICA, BIDS (EEG-BIDS default since 2025.0), LIMO stats, DIPFIT source — [EEGLAB plug-ins](https://eeglab.org/plugins/); [EEGLAB News #19 (snippet)](https://sccn.ucsd.edu/eeglab/download/EEGLAB_newsletter_issue_19.pdf)
- MNELAB: filtering, line-noise removal, resampling, ICA + IC labeling, XDF/EEGLAB/FIF/BrainVision import,
  pipelines/history — [MNELAB releases](https://github.com/cbrnr/mnelab/releases)
- EEGLAB default pipeline is clean_rawdata + ICA + ICLabel; the 2026 newsletter demo pipeline is high-pass 0.5 Hz →
  clean_rawdata → Extended Infomax ICA → ICLabel → epoch → baseline → ERPimage — [EEGLAB and Python](https://eeglab.org/others/EEGLAB_and_python.html); [EEGLAB News #21](https://sccn.ucsd.edu/eeglab/eeglab_news/EEGLAB_newsletter_issue_21.pdf)

### Inferences
- Automatic IC classification (ICLabel) has become table stakes for EEG preprocessing: native in EEGLAB, shipped as
  ONNX in MNELAB standalone, and named in the EEGLAB default pipeline.
- Record-and-replay of GUI operations (EEGLAB history, Brainstorm pipeline editor/script generation, MNELAB JSON
  pipelines) is common to all three verified GUI-capable tools, so it is table stakes for a research tool.
- Visual mark-bad-segment-in-browser exists in EEGLAB (6b) [ETu](https://eeglab.org/tutorials/), Brainstorm (artifact detection/bad
  channels) [BSt], and FieldTrip (ft_databrowser) [FTdb](https://raw.githubusercontent.com/fieldtrip/fieldtrip/release/ft_databrowser.m), so interactive artifact marking is table stakes.
- Sleep scoring, live LSL streaming, and ML inference are NOT table stakes: no verified GUI support in any toolbox
  checked (only scripted MNE sleep tutorial; MNE-LSL is a separate library).

### Gaps
- Cannot claim "all" including FieldTrip, SPM, Cartool, AnyWave: feature content for these was not verified.

## Q3. Usage scale indicators and last release dates

### Takeaway
MNE-Python has the largest GitHub footprint (3,590 stars); FieldTrip (993), EEGLAB (811) and Brainstorm (493) are
smaller on GitHub but Brainstorm reports 50,000+ registered users. All the major toolboxes had commits within the
last week (as of 2026-11-11), so all are actively maintained.

### Cited Findings
GitHub stars and last push, queried via GitHub API on 2026-11-11 (repo pages: github.com/<repo>):

| Project | Stars | Last push | Licence (API) | Latest release/tag |
|---|---|---|---|---|
| mne-tools/mne-python | 3590 | 2026-11-10 | BSD-3-Clause | 1.13.2, 2026-09-11 ([PyPI](https://pypi.org/project/mne/)) |
| fieldtrip/fieldtrip | 993 | 2026-11-11 | GPL-3.0 | see conflict below |
| sccn/eeglab | 811 | 2026-11-07 | NOASSERTION | tag 2026.0.0 (no GitHub release object) |
| sccn/labstreaminglayer | 798 | 2026-11-01 | NOASSERTION | — |
| raphaelvallat/yasa (sleep) | 600 | 2026-10-25 | BSD-3-Clause | — |
| brainstorm-tools/brainstorm3 | 493 | 2026-11-05 | GPL-3.0 | 3.260601, 2026-06-04 |
| cbrnr/mnelab | 294 | 2026-10-31 | BSD-3-Clause | v1.7.1, 2026-10-19 |
| spm/spm | 224 | 2026-11-06 | GPL-2.0 | 26.10.01, 2026-10-13 |
| mne-tools/mne-bids | 183 | 2026-11-10 | BSD-3-Clause | — |
| autoreject/autoreject | 163 | 2026-11-09 | BSD-3-Clause | — |
| mne-tools/mne-lsl | 94 | 2026-11-09 | BSD-3-Clause | changelog lists 1.14 ([MNE-LSL](https://mne.tools/mne-lsl/stable/index.html)) |
| sccn/ICLabel | 77 | 2026-10-03 | BSD-2-Clause | — |
| mne-tools/mne-qt-browser | 57 | 2026-11-10 | BSD-3-Clause | v0.7.5, 2026-05-18 |
| sccn/clean_rawdata | 56 | 2026-09-07 | GPL-3.0 | — |
| DenisBrunet/Cartool | 26 | 2026-01-12 | NOASSERTION | — |

- MNE-Python release cadence: 1.10.0 (2025-07-15), 1.11.0 (2025-11-21), 1.12.0 (2026-04-07), 1.13.0 (2026-09-09);
  requires Python >= 3.11 — [PyPI mne](https://pypi.org/project/mne/)
- EEGLAB releases: 2025.0.0 (Feb 2025), 2025.1.0 (Sep 2025) — [eeglabnews 2025.0](https://sccn.ucsd.edu/pipermail/eeglabnews/2025/000131.html), [eeglabnews 2025.1](https://sccn.ucsd.edu/pipermail/eeglabnews/2025/000138.html); 2026.0 announced in [EEGLAB News #21](https://sccn.ucsd.edu/eeglab/eeglab_news/EEGLAB_newsletter_issue_21.pdf) (exact date not found)
- FieldTrip version conflict: homepage says latest is 20251201 — [FieldTrip home](https://www.fieldtriptoolbox.org/);
  GitHub latest release is 20251218 (published 2026-01-08, GitHub API) and Zenodo has 20251218 — [Zenodo](https://zenodo.org/records/18540665);
  a 2026 workshop page references a `fieldtrip-20260901` folder (unconfirmed) — [FieldTrip toolkit2026](https://www.fieldtriptoolbox.org/workshop/toolkit2026/)
- Brainstorm: "over 50,000 registered users", "thousands" of publications — [Brainstorm Introduction](https://neuroimage.usc.edu/brainstorm/Introduction)
- mne-qt-browser 0.7.0–0.7.4 released Apr–Oct 2025 on conda-forge (search snippet only) — [conda-forge](https://anaconda.org/channels/conda-forge/packages/mne-qt-browser/files)
- Ecosystem scale signal: NeurIPS 2025 EEG Foundation Challenge reported 762,000 downloads (EEGDash + Braindecode),
  1,197 competitors, 8,622 submissions; HBN-EEG data prepared in BIDS with EEGLAB BIDS tools — [EEGLAB News #21](https://sccn.ucsd.edu/eeglab/eeglab_news/EEGLAB_newsletter_issue_21.pdf)
- All four big toolboxes (EEGLAB, FieldTrip, MNE-Python, Brainstorm) were taught at PracticalMEEG 2025 (Marseille,
  Oct 27–31 2025) — [EEGLAB News #21](https://sccn.ucsd.edu/eeglab/eeglab_news/EEGLAB_newsletter_issue_21.pdf)

### Inferences
- GitHub stars under-count MATLAB toolboxes (users download from project sites); the four "big" toolboxes are
  peers in community weight, as the shared PracticalMEEG curriculum shows.

### Gaps
- Citation counts for toolbox papers not retrieved this session.
- Download counts (PyPI/MATLAB File Exchange) not retrieved.
- AnyWave 2.7.5 release date and Cartool current version number not found (2024 forum post mentions 5.01).

## Q4. Capability matrix (each cell: yes / partial / no / unknown + source)

### Legend
yes = verified in a page fetched this session; partial = verified but limited/scripted/plug-in only;
no = a source says it is absent; unknown = not verified. Source keys:
[BSi](https://neuroimage.usc.edu/brainstorm/Introduction) Brainstorm intro;
[BSt](https://neuroimage.usc.edu/brainstorm/Tutorials) Brainstorm tutorials;
[EPl](https://eeglab.org/plugins/) EEGLAB plug-ins;
[EPy](https://eeglab.org/others/EEGLAB_and_python.html) EEGLAB & Python;
[EN21](https://sccn.ucsd.edu/eeglab/eeglab_news/EEGLAB_newsletter_issue_21.pdf) EEGLAB News #21;
[MLr](https://github.com/cbrnr/mnelab/releases) MNELAB releases;
[MQB](https://github.com/mne-tools/mne-qt-browser) mne-qt-browser;
[MGA](https://mne.tools/mne-gui-addons/) mne-gui-addons;
[MRp](https://mne.tools/stable/generated/mne.Report.html) mne.Report;
[MSl](https://mne.tools/stable/auto_tutorials/clinical/60_sleep.html) MNE sleep tutorial;
[MLSL](https://mne.tools/mne-lsl/stable/index.html) MNE-LSL;
[FTh](https://www.fieldtriptoolbox.org/) FieldTrip home;
[PyPI](https://pypi.org/project/mne/) MNE PyPI;
[FTdb](https://raw.githubusercontent.com/fieldtrip/fieldtrip/release/ft_databrowser.m) ft_databrowser.m help header;
[ETu](https://eeglab.org/tutorials/) EEGLAB tutorial index;
[CTd](https://denisbrunet.github.io/Cartool) Cartool docs.

### Matrix

| Dim | EEGLAB (+plug-ins) | Brainstorm | MNE GUI layer (mne-qt-browser / MNELAB / addons / Report) | FieldTrip | SPM M/EEG | Cartool | AnyWave |
|---|---|---|---|---|---|---|---|
| D1 formats | yes: .set/.fdt native; BVA-io, MFF-matlab-io (MFF→BIDS), Neuroscan-io, NWB plug-ins [EPl][EPy]; XDF/EDF plug-ins unknown | yes: many MEG/EEG/iEEG/fNIRS formats + BIDS [BSi] | yes (MNELAB): XDF (3 import modes), EEGLAB, FIF, BrainVision [MLr] | unknown | unknown | partial: EDF/BDF fix in 2025 (snippet) [group](https://groups.google.com/g/cartool) | unknown |
| D2 navigation / scale | partial: 6a/6b visual inspection of channels/data [ETu](https://eeglab.org/tutorials/); scale unknown | yes: continuous review + multiple windows tutorials [BSt]; scale unknown | partial: Qt/PyQtGraph browser with benchmark suite [MQB]; perf numbers unknown | partial: ft_databrowser vertical/butterfly/component viewmodes [FTdb](https://raw.githubusercontent.com/fieldtrip/fieldtrip/release/ft_databrowser.m); scale unknown | unknown | unknown | unknown |
| D3 annotation/event editing | yes: 4b Events tutorial [ETu](https://eeglab.org/tutorials/) | yes: event markers tutorial [BSt] | yes (MNELAB): History entries for event/annotation edits [MLr]; mne-qt-browser editing unknown | yes: events shown; mark/unmark artifact segments, peak/trough events; returned in output cfg [FTdb](https://raw.githubusercontent.com/fieldtrip/fieldtrip/release/ft_databrowser.m) | unknown | unknown | unknown |
| D4 preprocessing | yes: 5a filtering, 5b re-referencing, 5c resampling [ETu](https://eeglab.org/tutorials/) | yes: filter, resample, epoch, average [BSi] | yes (MNELAB): filter, line-noise removal, resample [MLr] | partial: `ft_preprocessing` custom functions [FTh]; on-the-fly lp filter/demean/detrend in browser [FTdb](https://raw.githubusercontent.com/fieldtrip/fieldtrip/release/ft_databrowser.m) | unknown | partial: EEG/electrode/MRI preprocessing [CTd](https://denisbrunet.github.io/Cartool) | unknown |
| D5 artifacts | yes: ASR (clean_rawdata), ICLabel, AMICA, Viewprops, trimOutlier, GEDAI [EPl][EN21]; 6a-6d bad channels, bad data, automated rejection, ICA [ETu](https://eeglab.org/tutorials/) | yes: bad channels, artifact detection, SSP, ICA, GEDAI [BSi][BSt] | yes (MNELAB): ICA + ICLabel via ONNX [MLr]; ICA sources plot [MQB]; autoreject GUI unknown | partial: SSS w/ movement correction (MEG) [FTh]; ICA component view with topographies in browser [FTdb](https://raw.githubusercontent.com/fieldtrip/fieldtrip/release/ft_databrowser.m) | unknown | unknown | unknown |
| D6 spectral / TF | yes: 8d time-frequency [ETu](https://eeglab.org/tutorials/) | yes: Morlet, FFT, Hilbert [BSi] | partial: PSD in Report [MRp]; TF source viewer [MGA] | unknown | unknown | yes: frequency analysis [CTd](https://denisbrunet.github.io/Cartool) | unknown |
| D7 ERP / epoching | yes: 7 epochs, 8a ERPs [ETu](https://eeglab.org/tutorials/); ERPimage [EN21] | yes: epoching, averaging [BSi] | partial: evoked/epochs in Report [MRp]; MNELAB epoching unknown | unknown | unknown | partial: "evoked responses" [CTd](https://denisbrunet.github.io/Cartool) | unknown |
| D8 source / connectivity / stats | yes: DIPFIT, NFT, ROIconnect, LIMO [EPl]; 10/10e STUDY group statistics [ETu](https://eeglab.org/tutorials/) | yes: MNE/dSPM/sLORETA, dipoles, beamformers, connectivity (coh, Granger, PLV, PAC), param + non-param stats [BSi][BSt] | partial: iEEG contact locator, TF source viewer [MGA]; rest code-only | unknown | unknown | yes: microstates, electrical source imaging [CTd](https://denisbrunet.github.io/Cartool) | unknown |
| D9 sleep/PSG | unknown (none on plug-in page) | unknown (no tutorial listed) [BSt] | partial: scripted RandomForest tutorial only [MSl] | unknown | unknown | unknown | unknown |
| D10 LSL / live | unknown (none on plug-in page) | partial: real-time head positioning (CTF MEG) only [BSt] | partial: MNE-LSL library (streaming, Player) [MLSL]; GUI unknown | unknown | unknown | unknown | unknown |
| D11 ML / AI | partial: CLAUDE.md + AI chatbot (assistive, not inference) [EN21] | unknown | partial: ICLabel ONNX inference in MNELAB [MLr] | unknown | unknown | unknown | unknown |
| D12 batch / repro / scripting | yes: 11 scripts, 11a history, 11f BIDS pipeline [EPy][ETu](https://eeglab.org/tutorials/); 2026.0 reproducibility focus [EN21] | yes: pipeline editor, script generation, custom processes [BSi][BSt] | yes: MNELAB JSON record/replay pipelines, settings profiles [MLr]; HTML reports [MRp] | yes (scripted by design) [FTh] | unknown | unknown | partial: plug-in based (snippet) [AnyWave wiki](https://gitlab-dynamap.timone.univ-amu.fr/anywave/anywave/-/wikis/home) |
| D13 BIDS | yes: EEG-BIDS default plug-in, import tutorial 4d [EPy][EPl] | yes: BIDS read + export raw to BIDS [BSi][BSt] | unknown in GUI (MNELAB: not mentioned); mne-bids library exists (code) | unknown | unknown | unknown | unknown |
| D14 export / figures | unknown | partial: export figures to Plotly [BSt] | yes: Report HTML, SVG option [MRp] | unknown | unknown | unknown | unknown |
| D15 platform / licence / runtime | MATLAB required (Octave route for Python) [EPy]; licence NOASSERTION on GitHub | Free; standalone with free MATLAB Runtime, Win/macOS/Linux; GPL-3.0 [BSi] | Python ≥3.11, BSD-3 [PyPI]; MNELAB standalone installers [snippet](https://science.ecosyste.ms/projects/1378/releases) | MATLAB; GPL [FTh] | GPL-2.0 (GitHub API); runtime unknown | Apache 2 (snippet) [Cartool](https://denisbrunet.github.io/Cartool/requirements.html); C++ "for Windows" [CTd](https://denisbrunet.github.io/Cartool) | free, multi-platform; Linux via docker; MATLAB Runtime R2024b for plug-ins (snippet) |
| D16 notable UX | ICLabel/Viewprops IC review [EPl]; AI chatbot on site [EN21] | 3D source/scouts, sEEG contact localization (GARDEL), NIRSTORM [BSt] | MNELAB: customizable toolbar, drag-and-drop, channel/event checkboxes [MLr] | unknown | unknown | unknown | unknown |

### Takeaway
Brainstorm and EEGLAB have the widest verified GUI coverage; MNE's GUI is partial and fragmented across projects;
SPM and AnyWave are mostly `unknown`; FieldTrip and Cartool partially verified.

### Cited Findings
- See the matrix; every non-unknown cell cites a fetched page.

### Inferences
- No verified toolbox offers GUI sleep scoring, GUI LSL streaming review, or general ML-model inference. These are
  open differentiation areas for a new viewer.

### Gaps
- Unverified leads from prior knowledge (check before use): EEGLAB `pop_*` menus for filtering/re-ref/resample and
  `eegh` history ([EEGLAB tutorials](https://eeglab.org/tutorials/)); EEGLAB Picard plug-in; EEGLAB XDF/LSL plug-ins
  (sccn/xdf, LSL-related); FieldTrip `ft_clusterstatistics` cluster permutation +
  `data2bids` + realtime module; SPM M/EEG GUI (DCM, source); Cartool file formats;
  AnyWave plug-ins (ICA, H2, delphos) — all not verified this session.
- MNE-qt-browser features (annotation edit, overview bar, OpenGL) not verified.
- NUTMEG and EEG-ExPy not researched (out of budget); other discoverable tools (e.g. YASA for sleep, autoreject) have
  only GitHub stats here.
