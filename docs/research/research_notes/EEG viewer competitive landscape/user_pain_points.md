# User Pain Points & Unmet Needs in EEG/Biosignal Viewing & Analysis Software

Scope note: ~20 tool calls (searches + page fetches), Nov 2026. Evidence is drawn from GitHub
trackers (sorted by reactions; the fetch tool showed comment counts, not thumbs-up counts),
MNE Discourse, the EEGLAB mailing list, Neurostars, one Reddit-mirror thread, and peer-reviewed
papers. Reddit, Bluesky/Mastodon, the Brainstorm forum, the EDFbrowser tracker, and the
OpenBCI forum were **not** reached directly (see Gaps). Paraphrases only, no long quotes.

## Q1. Top recurring complaints (ranked by how often they appear across independent sources)

### Takeaway
The most often repeated problems are (1) slow or laggy scrolling and high memory use on large or
long recordings, (2) format lock-in and import failures (vendor formats, non-compliant EDF, XDF
multi-stream), (3) MATLAB dependency and licence pressure pushing labs toward Python, and (4)
reproducibility and analytic variability across GUI-driven, multi-tool pipelines. Annotation
workflow, BIDS conversion friction, video sync, and figure customisation follow. Little direct
evidence turned up for undo as a stated complaint.

### Cited Findings

**1. Performance on large files: laggy scrolling, memory, all-in-RAM loading (5+ independent sources)**
- An MNE forum user (Oct 2025) on an M2 Mac saw 2–3 s of lag per scroll or scrub in `raw.plot()` (mne-qt-browser 0.7.3, pyqtgraph 0.13.7). The cause was a known pyqtgraph/Qt-binding regression (mne-qt-browser #377). The fixes were to downgrade PySide6, switch to the matplotlib backend, or force `use_opengl=True`. A maintainer said macOS still needs (deprecated) OpenGL for good performance — [MNE Discourse](https://mne.discourse.group/t/raw-plot-slow-or-cant-scroll-scrub/11550)
- A second, independent forum thread (EEGEyeNet visualization) hits the same known bug — [MNE Discourse](https://mne.discourse.group/t/loading-and-visualizing-the-eegeyenet-dataset/10970) (seen in search results only)
- A browser comparison written by an MNE maintainer finds: SigViewer must load all data into memory; MNE's matplotlib browser has "chunky", page-based scrolling; mne-qt-browser performance depends on platform and OpenGL settings. It sets the bar as smooth time and channel scroll/zoom at dozens of channels and ≥512 Hz, which needs efficient downsampling — [cbrnr/eeg-browsers](https://github.com/cbrnr/eeg-browsers)
- EEGLAB `eegplot` became slower under MATLAB R2014b, and the developers shipped a patch. A user with 64 ch × 1024 Hz × 20 min files still reported multi-second lag — [eeglablist 2015a](https://sccn.ucsd.edu/pipermail/eeglablist/2015/008564.html), [eeglablist 2015b](https://sccn.ucsd.edu/pipermail/eeglablist/2015/008764.html)
- "Out of memory" is a long-running EEGLAB FAQ. The fixes are to add RAM, turn off undo history (`eeglab('memory','off')`), use single precision, or raise the Java heap — [EEGLAB FAQ](https://sccn.github.io/others/TIPS_and_FAQ), [eeglablist 2017](https://sccn.ucsd.edu/pipermail/eeglablist/2017/011947.html), [eeglablist 2012](https://sccn.ucsd.edu/pipermail/eeglablist/2012/004887.html). Note: a 2025 eeglablist "How much RAM?" thread showed up in search, but the message I fetched (018476) was off-topic, so 2025 recurrence is unconfirmed.
- MNE has a separate thread asking how to speed up loading EDF files — [MNE Discourse](https://mne.discourse.group/t/is-there-a-way-to-speed-up-loading-edf-files/8013) (title only)
- Older mne-qt-browser issues report lag: "time window adjustment lags one step behind keyboard input" (#129) and "crosshair mode barely usable on macOS" (#125) — [mne-qt-browser issues](https://github.com/mne-tools/mne-qt-browser/issues?q=is%3Aissue+is%3Aopen+sort%3Areactions-%2B1-desc)

**2. Format incompatibility & import failures (5+ sources)**
- EDFbrowser opens only strictly standard-compliant EDF. It rejected a test file that lacked the EDF+ annotations channel, and it is not officially supported on macOS — [cbrnr/eeg-browsers](https://github.com/cbrnr/eeg-browsers)
- 2025 EEGLAB-list thread: Natus/DMS `.eeg` clinical files cannot be opened in open viewers such as EDFbrowser. EDF export reportedly needs an extra vendor licence (from search summary; the message body was not fetched) — [eeglablist 2025](https://sccn.ucsd.edu/pipermail/eeglablist/2025/018454.html)
- Clinical neurophysiology has no common standard digital format. Physicians who change vendors lose access to old recordings or must read them in unfamiliar software — [PMC4956586](https://pmc.ncbi.nlm.nih.gov/articles/PMC4956586)
- Open EEGLAB issues: GDF import produces a blank dataset (#934, Apr 2026); the compiled (non-MATLAB) EEGLAB build fails to load XDF (#502, open since 2022) — [sccn/eeglab issues](https://github.com/sccn/eeglab/issues?q=is%3Aissue+is%3Aopen+sort%3Areactions-%2B1-desc)
- MFF (EGI/Magstim) support is one of the most discussed open MNE issues (#8038, 39 comments, open since 2020) — [mne-python issues](https://github.com/mne-tools/mne-python/issues?q=is%3Aissue+is%3Aopen+sort%3Areactions-%2B1-desc)
- XDF: a user (Aug 2024) loaded an 8-channel LSL recording via pyxdf into MNE and saw flat lines, both in MNE and in MNELAB. The answers pointed to unit/scaling confusion (µV vs V) and to MNELAB's XDF importer. Combining several non-marker streams requires resampling to one rate. The thread ends unresolved — [MNE Discourse](https://mne.discourse.group/t/importing-and-plotting-xdf-file-into-mne/9209)
- The LSL docs list several offline XDF viewers (MNE-LSL Player, StreamViewer, SigViewer, EEGLAB, MNELab), but no single tool clearly shows all stream types in an XDF together. pyxdf needs resampling to merge streams — [LSL viewers docs](https://labstreaminglayer.readthedocs.io/info/viewers.html)

**3. MATLAB dependency / licence pressure (3–4 sources)**
- In the 2023 ERP-visualisation survey (n=213), more than 82% of respondents used at least one MATLAB-based tool (EEGLAB 63%, FieldTrip 46%, MNE 41%, BVA 22%, ERPLAB 22%, Brainstorm 16%) — [Mikheev et al., Aperture Neuro 2024](https://apertureneuro.org/article/116386-the-art-of-brainwaves-a-survey-on-event-related-potential-visualization-practices)
- r/cogsci (Jun 2024): a long-time EEGLAB user's university was dropping its MATLAB licence for low uptake, which forced a choice between R and Python — [r/cogsci mirror](https://axebps-redlib.hf.space/r/cogsci/comments/1ddv0ss/r_or_python_for_analyzing_eeg_data)
- Neurostars: a lab was moving to MNE-Python after about 20 years on MATLAB/EEGLAB, and another commenter has seen several labs make the same switch — [Neurostars](https://neurostars.org/t/mne-python-of-matlab-for-eeg/16449)
- EEGLAB's answer is compiled builds and Octave support. Its open compiled-build bugs (#502 XDF fails, #760 help broken) suggest the no-licence path is weaker than the main one — [sccn/eeglab issues](https://github.com/sccn/eeglab/issues?q=is%3Aissue+is%3Aopen+sort%3Areactions-%2B1-desc), [EEGLAB and Python wiki](https://sccn.ucsd.edu/wiki/EEGLAB_and_python)

**4. Reproducibility / analytic variability of multi-tool, GUI-driven pipelines (3 sources)**
- The EPAT authors describe a reproducibility crisis in EEG/ERP workflows. They attribute it to in-house tools and the mixing of several different software packages — [EPAT, PMC11133744](https://pmc.ncbi.nlm.nih.gov/articles/PMC11133744/)
- EEGManyPipelines: 168 analyst teams analysed one dataset with pipelines of their own choice. Choices varied widely and reported effect sizes varied with them. The final paper was not found (abstracts only) — [Starlab blog](https://www.starlab.es/post/what-happens-when-168-teams-analyze-the-same-eeg-dataset-eegmanypipelines), [ANT Neuromeeting 2025 abstract](https://neuromeeting.ant-neuro.com/event/ant-neuromeeting-2025-berlin-63/track/assessing-the-impact-of-analytical-choices-on-eeg-results-insights-from-the-eegmanypipelines-project-98)
- Survey respondents ranked reproducibility, programmability, and publication-ready output above GUI-based plotting. Per the first author's own summary, the GUI was rated almost unimportant — [Mikheev et al.](https://apertureneuro.org/article/116386-the-art-of-brainwaves-a-survey-on-event-related-potential-visualization-practices), [author blog](https://prog.world/the-art-of-brain-waves-how-scientists-visualize-evoked-potentials-survey-results)
- An MNE issue asks MNE to record which custom reference was applied (#8962, 32 comments), a provenance gap — [mne-python issues](https://github.com/mne-tools/mne-python/issues?q=is%3Aissue+is%3Aopen+sort%3Areactions-%2B1-desc)

**5. Poor or hard-to-customise figures (2 sources)**
- About 32% of survey respondents struggled to add uncertainty (error bars) to ERP plots. Sorting was the top problem for ERP and channel images. Users want perceptual colormaps (not jet) as the default, upward polarity, clear topoplot labelling, and consistent function names across tools — [Mikheev et al.](https://apertureneuro.org/article/116386-the-art-of-brainwaves-a-survey-on-event-related-potential-visualization-practices)
- The survey was turned into an MNE issue (#12322), and EEGLAB has a "Turbo colormap" issue (#522) and an "ERP std. dev. in studies" issue (#140) — [mne-python issues](https://github.com/mne-tools/mne-python/issues?q=is%3Aissue+is%3Aopen+sort%3Areactions-%2B1-desc), [sccn/eeglab issues](https://github.com/sccn/eeglab/issues?q=is%3Aissue+is%3Aopen+sort%3Areactions-%2B1-desc)

**6. Annotation workflow (3 sources)**
- The browser criteria call for creating, editing, deleting, and showing or hiding annotations, including overlapping and all-channel ones. Not every browser supports this — [cbrnr/eeg-browsers](https://github.com/cbrnr/eeg-browsers)
- mne-qt-browser: channel-specific interactive annotation framework (#204, Oct 2023) plus a feedback issue (#267). MNE core: `Annotations.plot()` / `viz.plot_annotations()` (#7720, open since 2020) — [mne-qt-browser issues](https://github.com/mne-tools/mne-qt-browser/issues?q=is%3Aissue+is%3Aopen+sort%3Areactions-%2B1-desc), [mne-python issues](https://github.com/mne-tools/mne-python/issues?q=is%3Aissue+is%3Aopen+sort%3Areactions-%2B1-desc)
- Manual scoring of long recordings is slow and error-prone, yet it remains the clinical gold standard — [ScoringHero (UZH)](https://kjpd.uzh.ch/en/transl-forschung/schlaf-elektro-phys/projects/ScoringHero.html)

**7. Discoverability / UX roughness (2 sources)**
- Open mne-qt-browser issues: "add a proper menu so features can be found" (#84), "a list of things that didn't work or confused me" (#68), "several usability issues" (#135), "current data scale not readable" (#128), "channel-type scaling differs from ViewBox display" (#266), "traces disappear with auto scalings" (#383, Nov 2025) — [mne-qt-browser issues](https://github.com/mne-tools/mne-qt-browser/issues?q=is%3Aissue+is%3Aopen+sort%3Areactions-%2B1-desc)
- Different plot names across tools confuse beginners (`topoplot` vs `plot_topomap`) — [Mikheev et al.](https://apertureneuro.org/article/116386-the-art-of-brainwaves-a-survey-on-event-related-potential-visualization-practices)

**8. BIDS friction (3 sources, mostly tool papers / commentary)**
- BIDS conversion "has been and often remains" a challenge. The large number of converters adds to the choice burden — [BIDS past/present/future, arXiv 2309.05768](https://arxiv.org/pdf/2309.05768)
- For EEG, the many manufacturers, configurations, and formats mean conversion needs custom scripts — [Sapien Labs](https://sapienlabs.org/the-bids-data-structure-for-eeg/)
- Most BIDS converters need command-line skill and moderate programming ability, which motivated the web-based ezBIDS — [ezBIDS, Sci Data 2024](https://www.nature.com/articles/s41597-024-02959-0.pdf)

**9. Video sync (2 sources)**
- EDFbrowser syncs video only via start date and time encoded in the video filename, and it needs an external VLC install. Otherwise it assumes the video starts at the EDF start — [EDFbrowser manual](https://teuniz.net/edfbrowser/EDFbrowser%20manual.html)
- MATLAB has trouble playing video alongside EEG time series — [EEGLAB Multistream Browser page](https://eeglab.ucsd.edu/wiki/Multistream_Browser_deconstructed) (search summary)
- MNE answered with a separate add-on, mne-videobrowser. It syncs by sample-index mapping, handles jitter, clock drift, and gaps, and supports only the Helsinki VideoMEG audio format — [mne-videobrowser docs](https://mne-videobrowser.readthedocs.io/en/latest/synchronization.html)

**10. Clinical/IT deployment & collaboration (1–2 sources)**
- Hospital IT policies often block software installs. Existing tools lack needed functionality and usability, which motivated a browser-based biosignal reviewer that supports joint review — [Frontiers Neuroinf 2019](https://www.frontiersin.org/articles/10.3389/fninf.2019.00065/pdf)
- Proprietary PSG software ties recordings to specific machines, which hinders cross-discipline collaboration — same search cluster (Frontiers Neuroinformatics, May 2024, [DOAJ](https://doaj.org/article/2ffd37381a2942cb99f118aff40649df)); not fetched, treat as weak.

**11. Numerical trust in spectral outputs (EEGLAB-specific, 1 tracker, many issues)**
- The most common open-issue theme in EEGLAB is inconsistent spectral and time-frequency scaling: 'psd' vs 'fft' giving a 60 dB difference (#172), newtimef/timef/timefreq scaling (#74, #79, #91), and STUDY FFT vs PSD (#199). Some have been open since 2019–2020 — [sccn/eeglab issues](https://github.com/sccn/eeglab/issues?q=is%3Aissue+is%3Aopen+sort%3Areactions-%2B1-desc)

**12. Plugin/extension fragility (1 tracker)**
- EEGLAB #924 (Mar 2026, the most active open issue, 13 comments): the extension/plugin list was down. #899: the clean_rawdata plugin path is broken — [sccn/eeglab issues](https://github.com/sccn/eeglab/issues?q=is%3Aissue+is%3Aopen+sort%3Areactions-%2B1-desc)

### Inferences
- Rough frequency ranking by independent-source count: performance/memory (5+) ≈ formats/import (5+) > MATLAB licence (3–4) ≈ reproducibility (3) ≈ annotation (3) ≈ BIDS (3) > figures (2) ≈ UX/discoverability (2) ≈ video sync (2) > clinical deployment/collaboration (1–2).
- The performance pain in Python viewers comes largely from the stack (pyqtgraph/Qt-binding/OpenGL version mismatches, per platform), not from the algorithms. A self-contained native renderer avoids a whole class of "works on M1, lags on M2" reports.
- Researchers who publish want *scriptable, reproducible* output, and GUIs are rated low *for plotting*. A GUI tool wins by emitting a reproducible record (spec/script) of what was clicked, not by being a GUI alone.

### Gaps
- No thumbs-up counts were captured. The tracker fetches showed comment counts only.
- Undo/redo as a complaint: no direct user complaint was found. EEGLAB's "undo history" appears only as a *memory cost* users are told to turn off.
- Crash reports for BESA, BrainVision Analyzer, and Persyst: no public user forums were reached. Commercial-tool complaints (dongle licensing, cost) are not evidenced here.
- Brainstorm forum, EDFbrowser GitLab/GitHub tracker, OpenBCI forum, and Reddit r/EEG/r/BCI were not fetched directly. The OpenBCI search returned only docs and troubleshooting pages (Java runtime hangs on Mac file dialog, SD-card playback advice), not user complaints — [OpenBCI GUI troubleshooting](https://docs.openbci.com/Troubleshooting/GUI_Troubleshooting).

## Q2. Highest-voted / longest-open feature requests in competitor trackers

### Takeaway
The longest-open, most-discussed viewer requests are: a better overview/navigation bar,
a spectrogram view, channel-specific interactive annotations, dynamic montage switching inside the
browser, a web-based viewer, and topomap/GFP inside the browser. In core toolboxes, the open
requests concern format coverage (MFF), annotation plotting, provenance (reference applied), and
plotting/statistics usability.

### Cited Findings
- **mne-qt-browser (open, sorted by reactions):** #27 Rework OverviewBar (Nov 2021, 14 comments); #248 Spectrogram viewer (May 2024, 10); #266 scaling settings inconsistency (8); #204 channel-specific interactive annotations (Oct 2023, 5); #84 proper menu for discoverability (Mar 2022); #252 change montage/trace dynamically in browser (May 2024); #112 GFP trace; #144 plot topomap from browser; #133 replace raw/ICA traces; #60 screenshot of signals; #73 Jupyter/inline backend conflict (24 comments, the most-discussed complaint) — [mne-qt-browser issues](https://github.com/mne-tools/mne-qt-browser/issues?q=is%3Aissue+is%3Aopen+sort%3Areactions-%2B1-desc)
- **mne-python:** #12217 web-based EEG/MEG browser (Nov 2023, 6 👍; HoloViz/Bokeh prototype with overview minimap, per-channel y-scaling, dynamic scale bar, and annotations. The funded project ended, and as of Apr 2025 there was no integration) — [issue #12217](https://github.com/mne-tools/mne-python/issues/12217); #8038 MFF support (39 comments, 2020); #8962 report which custom reference was applied (32 comments, 2021); #7720 `Annotations.plot()` (2020); #9591 channel tags (2021); #12322 ERP-visualisation-study suggestions (Dec 2023); #5812 within-subject confidence intervals (49 comments, 2018); #13640 long-term API consistency (Feb 2026) — [mne-python issues](https://github.com/mne-tools/mne-python/issues?q=is%3Aissue+is%3Aopen+sort%3Areactions-%2B1-desc)
- **sccn/eeglab:** #924 plugin list down (Mar 2026, 13 comments); spectral-scaling cluster #172/#74/#79/#91/#199 (2019–2020); #502 compiled version cannot load XDF (2022); #934 GDF imports blank (Apr 2026); #522 Turbo colormap; #140 ERP std. dev. plotting in STUDY; #544 integrate unfold (deconvolution) toolbox; #561 LIMO cannot handle multiple runs per subject — [sccn/eeglab issues](https://github.com/sccn/eeglab/issues?q=is%3Aissue+is%3Aopen+sort%3Areactions-%2B1-desc)

### Inferences
- Several of the top mne-qt-browser requests (spectrogram in the viewer, dynamic montage switching, topomap/GFP from the browser, overview bar) have been open for 2–4 years. They show demand for a *browser that also analyses*, not a trace-only viewer.
- "Channel-specific annotations" and "plot annotations" requests show that annotation is still thin in the main open-source stack.

### Gaps
- Brainstorm (GitHub brainstorm-tools), EDFbrowser (GitLab), and labstreaminglayer/LabRecorder trackers were not fetched due to budget. Their top requests are unknown.
- Reaction (👍) counts are unavailable except for #12217.

## Q3. "Why I switched" posts and multi-tool stitched workflows

### Takeaway
Switching is mostly MATLAB→Python, driven by licences and lab culture rather than by viewer
features. Stitched workflows are common: vendor acquisition format → convert (EDF/BIDS) → research
toolbox; LSL/XDF → pyxdf → MNE/MNELAB with manual resampling; MNE + separate video add-on; viewer for
inspection + scripts for figures.

### Cited Findings
- Licence-driven switch (university dropping MATLAB) — [r/cogsci mirror, Jun 2024](https://axebps-redlib.hf.space/r/cogsci/comments/1ddv0ss/r_or_python_for_analyzing_eeg_data)
- Lab moving EEGLAB→MNE after about 20 years, and others seen doing the same — [Neurostars](https://neurostars.org/t/mne-python-of-matlab-for-eeg/16449)
- MNE keeps migration docs for EEGLAB users (`.set` reader etc.), so the path is common enough to document — [MNE migrating guide](https://mne.tools/1.7/help/migrating.html)
- FieldTrip's 2025 workshop teaching: acquisition software writes its own format, and users should convert to EDF/BIDS before using research tools. Clinical reading software and research tools are separate categories — [FieldTrip workshop slides 2025](https://download.fieldtriptoolbox.org/workshop/nigeria2025/slides/09%20-%20What%20software%20to%20use%20for%20EEG%20analysis.pdf)
- XDF users go through pyxdf → RawArray → MNE, or MNELAB's importer, and must resample to merge streams — [MNE Discourse](https://mne.discourse.group/t/importing-and-plotting-xdf-file-into-mne/9209), [LSL viewers](https://labstreaminglayer.readthedocs.io/info/viewers.html)
- Snooz (sleep toolbox) ships a dedicated converter for EDFbrowser annotations, which shows that annotation interchange between tools needs glue code — [Snooz docs](https://snooz-toolbox-documentation.readthedocs.io/latest/user_guide/tools/Preprocessing/EDFbrowser_Converter.html)
- The heterogeneous multi-package pipeline itself is named as a cause of irreproducibility — [EPAT](https://pmc.ncbi.nlm.nih.gov/articles/PMC11133744/)

### Inferences
- A common stitched pattern: EDFbrowser/vendor viewer for quick looks → MNE/EEGLAB for processing → matplotlib/R for figures. Annotations and edits get lost or need converting at each boundary.
- Switching away from MATLAB creates demand for a *free, install-free* viewer for people who no longer have MATLAB but don't want to code Python just to look at data.

### Gaps
- No first-person "switched from EDFbrowser to X" or "left BrainVision Analyzer" posts were found. Reddit r/EEG and r/BCI were not reached.

## Q4. Unmet needs suggesting genuinely new features (whitespace)

### Takeaway
Clear whitespace: (a) AI-assisted annotation that shows model predictions with a human in the
loop, (b) provenance/edit history that records what was done (reference, filters, bad channels)
as a reproducible artifact, (c) collaborative or remote review without install, (d) a single
viewer that handles multi-stream XDF natively without manual resampling, (e) robust video+EEG
sync, and (f) data-quality dashboards. Each is evidenced by a request or a research prototype, not
by a mature product.

### Cited Findings
- **AI-assisted annotation:** Robin's Viewer (Frontiers Neuroinf 2023) overlays deep-learning predictions. It auto-annotates above a confidence threshold and leaves the rest to humans. The authors argue manual annotation is biased even for trained annotators, and fully automated pipelines give no chance to check false predictions. They also say models are still far from replacing clinical annotators — [Robin's Viewer, PMC9951202](https://pmc.ncbi.nlm.nih.gov/articles/PMC9951202/)
- **Automated quality assessment** has been requested in MNE since 2019 (pyAutomagic integration, #7098). EEG support for automated bad-channel finding is #12384 (2024) — [mne-python issues](https://github.com/mne-tools/mne-python/issues?q=is%3Aissue+is%3Aopen+sort%3Areactions-%2B1-desc)
- **Provenance:** "report which custom reference was applied" (#8962) and the EPAT reproducibility argument. The ARTEM-IS reporting tool exists because pipeline parameters go unreported — [mne-python issues](https://github.com/mne-tools/mne-python/issues?q=is%3Aissue+is%3Aopen+sort%3Areactions-%2B1-desc), [EPAT](https://pmc.ncbi.nlm.nih.gov/articles/PMC11133744/)
- **Collaborative / no-install review:** a web-based biosignal viewer for joint clinician review, motivated by hospital IT install restrictions — [Frontiers Neuroinf 2019](https://www.frontiersin.org/articles/10.3389/fninf.2019.00065/pdf); MNE's web-viewer request stalled — [mne-python #12217](https://github.com/mne-tools/mne-python/issues/12217)
- **Multi-stream XDF viewing:** no single viewer clearly visualises all XDF stream types together — [LSL viewers](https://labstreaminglayer.readthedocs.io/info/viewers.html); an older SigViewer paper claimed no standalone app did this — [SigViewer XDF paper](https://shamra-academia.com/en/show/3a43a5f38cd29d/amp) (dated)
- **Video sync** is still an add-on or filename convention, not first-class — [EDFbrowser manual](https://teuniz.net/edfbrowser/EDFbrowser%20manual.html), [mne-videobrowser](https://mne-videobrowser.readthedocs.io/en/latest/synchronization.html)
- **Analysis inside the browser** (spectrogram, topomap, GFP, live montage switching) is long requested — [mne-qt-browser issues](https://github.com/mne-tools/mne-qt-browser/issues?q=is%3Aissue+is%3Aopen+sort%3Areactions-%2B1-desc)
- **Vendor-format escape hatch** for clinical files (Natus etc.) — [eeglablist 2025](https://sccn.ucsd.edu/pipermail/eeglablist/2025/018454.html), [PMC4956586](https://pmc.ncbi.nlm.nih.gov/articles/PMC4956586)

### Inferences
- A non-destructive editor whose edits are serialisable specs already matches the provenance gap. Exporting that spec stack as a human-readable "methods" record or a runnable MNE/EEGLAB script would answer both the reproducibility complaint and the "GUI clicks aren't reproducible" complaint.
- The combination of fast native scrolling + in-viewer spectrogram/topomap/montage switching + good annotation directly targets the oldest open mne-qt-browser requests.
- Human-in-the-loop model overlays (Robin's Viewer pattern) are validated in research but not in mainstream desktop viewers. This is whitespace for a viewer that can already run models.
- Data-quality dashboards (per-channel noise, flatline, line noise, bad-segment summary across a BIDS dataset) are implied by the automated-QA requests, but I found no direct user complaint asking for a "dashboard". That part is inference.

### Gaps
- No survey directly measures clinician frustration with commercial review tools (Persyst, Natus, Nihon Kohden).
- No evidence was gathered on real-time collaboration (multi-user live annotation) demand beyond the 2019 web-viewer paper.
- No 2026 social-media (Bluesky/Mastodon/X) threads were reached.
