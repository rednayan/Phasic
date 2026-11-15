# Free / Open-Source Standalone Desktop EEG & Biosignal Viewers (as of Nov 2026)

Research date: 2026-11-11. GitHub/GitLab activity numbers were pulled live through the GitHub and GitLab APIs on that date. Where no primary source was found, the cell says "unknown". Claims from marketing or aggregator pages are marked **(lower confidence)**. Tool budget was limited (~15 calls), so many cells for second-tier tools stay "unknown" on purpose.

Legend: **S** = supported, **P** = partial, **N** = no, **?** = unknown (no primary source found).

## Which tools are actually most used / actively maintained?

### Takeaway
The free standalone segment is small. Three tools are clearly active in 2026: **EDFbrowser** (v2.16, 2026-11-05, the broadest feature set), **SigViewer** (v0.7.3, 2026-09-29, revived and now reads XDF), and the **MNE Qt Browser** (v0.7.5, 2026-05-18; not standalone, it needs MNE-Python, but MNELAB v1.7.1 wraps it into a GUI app). **AnyWave** (2.7.5, LGPL3) is active but niche (epilepsy/MEG, Marseille). **Polyman** is frozen (last free build April 2021, Windows only). There is no free BrainVision or Persyst desktop viewer.

### Cited Findings
**Activity table (live API data, 2026-11-11):**

| Tool | Latest release | Release date | Stars | Last push | Licence | Source |
|---|---|---|---|---|---|---|
| EDFbrowser | v2.16 (prior: v2.15 2026-08-23, v2.14 2025-10-26) | 2026-11-05 | 33 (GitLab; small because it is mostly distributed via website/distros) | 2026-11-11 | GPL-3.0 | [GitLab API: Teuniz/EDFbrowser tags](https://gitlab.com/Teuniz/EDFbrowser); [teuniz.net](https://www.teuniz.net/edfbrowser/) |
| SigViewer | v0.7.3 | 2026-09-29 | 157 | 2026-10-14 | GPL-3.0 | [github.com/cbrnr/sigviewer](https://github.com/cbrnr/sigviewer) |
| MNE Qt Browser | v0.7.5 | 2026-05-18 | 57 | 2026-11-10 | BSD-3-Clause | [github.com/mne-tools/mne-qt-browser](https://github.com/mne-tools/mne-qt-browser) |
| MNELAB (GUI around MNE + Qt browser) | v1.7.1 | 2026-10-19 | 294 | 2026-10-31 | BSD-3-Clause | [github.com/cbrnr/mnelab](https://github.com/cbrnr/mnelab) |
| MNE-Python (host of the browser) | v1.13.2 | 2026-09-11 | 3,590 | 2026-11-10 | BSD-3-Clause | [github.com/mne-tools/mne-python](https://github.com/mne-tools/mne-python) |
| Wonambi (Python sleep/EEG viewer) | v7.17 | 2026-04-29 | 102 | 2026-11-04 | BSD-3-Clause | [github.com/wonambi-python/wonambi](https://github.com/wonambi-python/wonambi) |
| AnyWave | 2.7.5 ("latest stable" per official wiki) | ? | ? (GitHub repo name in search result did not resolve via API) | ? | LGPL-3 | [AnyWave GitLab wiki](https://gitlab-dynamap.timone.univ-amu.fr/anywave/anywave/-/wikis/home) (via search snippet, lower confidence); [anywave-docs.ins-amu.fr](https://anywave-docs.ins-amu.fr/) |
| Polyman | last free version April 2021 | 2021-04 | n/a (closed) | n/a | freeware, closed | [edfplus.info downloads](https://www.edfplus.info/downloads/index.html) |
| EDF Viewer (Kostas Rotas) | "2023" listing | 2023 | ? | ? | MIT (desktop, C++) | [edfplus.info downloads](https://www.edfplus.info/downloads/index.html) |
| BioSig (libbiosig; backend of SigViewer) | 3.9.5 (Windows zip on SourceForge) | ? | n/a | ? | GPL | [SourceForge biosig files](https://sourceforge.net/projects/biosig/files/BioSig%20for%20Python/) |
| For context (toolboxes, not viewers): EEGLAB 811 stars, push 2026-11-07; FieldTrip 993 stars, release 20251218; Brainstorm 493 stars, release 3.260601 (2026-06-04) | | | | | | GitHub API, same date |

- Polyman: "The last free version available for download was released in April 2021"; development continues internally but no new free versions expected soon; tested for MS-Windows 10 and older; free versions may NOT be used for diagnosis/therapy — [edfplus.info downloads](https://www.edfplus.info/downloads/index.html)
- Polyman executable triggers antivirus false positives (anti-crack protection layer) — [edfplus.info downloads](https://www.edfplus.info/downloads) (via search summary)
- EDFbrowser macOS: author does not support macOS; source compiles on Mac and a third-party Apple-silicon dmg is linked; 32-bit Windows builds dropped — [teuniz.net/edfbrowser](https://www.teuniz.net/edfbrowser/)
- AnyWave on Linux is shipped as a Docker container; download requires filling a form — [anywave-docs.ins-amu.fr](https://anywave-docs.ins-amu.fr/) (via search summary, lower confidence)
- Brain Products (BrainVision): Analyzer is licensed (single-user, network, educational); educational licence only for existing Analyzer 2 users for teaching; downloads gated behind login. No free standalone BrainVision viewer found — [brainproducts.com Analyzer](https://www.brainproducts.com/solutions/analyzer/); [educational licence](https://www.brainproducts.com/support-resources/brainvision-analyzer-educational-license/)
- Persyst: no free desktop reader found. Free options are the **Persyst Mobile** iOS app and **Persyst Mobile Cloud** web viewer (for research/education hosting). Full Persyst reads ~70 formats but is sold via EEG vendors — [persyst.com mobile cloud](https://www.persyst.com/products/persyst-mobile-cloud/); [Persyst supported formats](https://persyst.com/supported-formats-2) (lower confidence, marketing)
- Other free EDF tools listed by the EDF consortium: SleepScienceViewer4 (Python, 2025), SignalPlant (2016 listing), web-based EDF viewer (2017), BrainBay (to 2022), Maximus, libRASCH (old) — [edfplus.info downloads](https://www.edfplus.info/downloads/index.html)
- SignalPlant: free stand-alone app for inspection, labelling and processing of multimodal signals (mainly ECG/EEG); third-party plugins, e.g. "DeepPlayer" for deep-learning model evaluation — [SignalPlant paper, VUT dspace](https://dspace.vut.cz/items/d2b634d2-4648-4bfb-b79f-d6d38e0e05e5/full); current version not found.

### Inferences
- EDFbrowser is the de-facto free clinical-style viewer: frequent releases (three in ~13 months), broad format list, clinical tools (aEEG, CDSA, QRS/HRV, video). Its low GitLab star count does not reflect real use; it ships in Debian/Fedora/AUR.
- SigViewer was dormant for years (edfplus lists it as "1999-2013") and is now active again with a 2026 release cadence and XDF support. That makes it the closest direct "lightweight multi-format viewer" competitor.
- Python ecosystem viewers (MNE Qt Browser, MNELAB, Wonambi) are where most active development and stars sit, but they require a Python stack.

### Gaps
- AnyWave release date for 2.7.5 and repository activity: official GitLab host was unreachable (DNS failure) and the GitHub mirror did not resolve via API.
- Neuroscore (DSI) viewer: no source found within budget; it appears to be a commercial preclinical product. Unknown if a free viewer exists.
- EEGLAB `eegplot` used standalone: not researched with a primary source within budget; it needs MATLAB (or the compiled EEGLAB) — treat as unknown.
- BioSig current version/date and the status of its own viewer tools (e.g. older "viewedf" MATLAB tool at [ISTA](https://pub.ista.ac.at/~schloegl/matlab/eeg/viewedf)) not verified.
- Kostas Rotas EDF Viewer: GitHub URL and current version not found.

## Capability matrix (D1–D16)

### Takeaway
EDFbrowser covers the widest set (formats, filters, montages, spectra, sleep/hypnogram, aEEG, ECG/HRV, video sync, multi-file timelock, streaming file follow, remote-control scripting) but has no ICA/ERP/source/ML and no BIDS. SigViewer is a fast, minimal viewer + event editor (no filters documented). MNE Qt Browser is a good interactive browser (OpenGL, bad-channel click, annotation mode) but is a component of a Python toolbox. AnyWave is the most "analysis-capable" standalone viewer (ICA, PSD, h2/r2 connectivity, artifact detectors, BIDS, MATLAB/Python plugins).

### Cited Findings

#### EDFbrowser v2.16 (Nov 2026) — sources: [site](https://www.teuniz.net/edfbrowser/), [manual](https://gitlab.com/Teuniz/EDFbrowser/-/raw/master/doc/manual.html)
- **D1 formats — S.** In: EDF/EDF+/BDF/BDF+, Nihon Kohden EEG-1100/2100, Unisens, MIT/PhysioBank, Manscan, SCP-ECG, ISHNE, Emsa, ASCII, Finometer, Nexfin, WAV, Mortara XML ECG, FM-modulated ECG. Out: EDF/BDF (incl. BDF→EDF, combine, segment extract), ASCII, print/image/PDF, annotations, RR intervals, averages, spectra — [site](https://www.teuniz.net/edfbrowser/). Note: no XDF, BrainVision, or EEGLAB .set listed. A third-party comparison says it "reads only EDF" (outdated/inaccurate vs the site) — [eeg-browsers](https://github.com/cbrnr/eeg-browsers).
- **D2 navigation/scale — P.** Site says it "can handle large datasets", no benchmark or limit given — [site](https://www.teuniz.net/edfbrowser/). Rich keyboard navigation (PgUp/PgDn, arrows = 1/10 page, Ctrl+Home/End, Ctrl+N/B jump annotation) — [manual](https://gitlab.com/Teuniz/EDFbrowser/-/raw/master/doc/manual.html). GPU/OpenGL rendering: not mentioned (?). Described as "relatively smooth" scrolling — [eeg-browsers](https://github.com/cbrnr/eeg-browsers).
- **D3 annotations — S.** Annotation editor, import/export, Biosemi Status-channel trigger reading, Delete key removes annotation — [site](https://www.teuniz.net/edfbrowser/), [manual](https://gitlab.com/Teuniz/EDFbrowser/-/raw/master/doc/manual.html).
- **D4 preprocessing — S.** Butterworth/Chebyshev/Bessel/moving-average (1st–8th order), notch, FIR designer (windowed sinc, Parks-McClellan), powerline removal, downsampling/resampler/decimator; montages store derivations + filters, matched by label, up to 12 on F1–F12 — [site](https://www.teuniz.net/edfbrowser/), [manual](https://gitlab.com/Teuniz/EDFbrowser/-/raw/master/doc/manual.html).
- **D5 artifacts — P.** Spike/glitch/pacemaker *removal* filter (needs ≥4000 Hz); no ICA/ASR/bad-channel interpolation found — [manual](https://gitlab.com/Teuniz/EDFbrowser/-/raw/master/doc/manual.html).
- **D6 spectral/TF — S.** FFT power spectrum with windows, CDSA (colour density spectral array), aEEG/CFM, Z-EEG — [site](https://www.teuniz.net/edfbrowser/).
- **D7 ERP/epoching — P.** "Waveform averages" export listed — [site](https://www.teuniz.net/edfbrowser/); no full ERP pipeline documented.
- **D8 source/connectivity/stats — N** (none listed).
- **D9 sleep — P/S (manual).** Hypnogram from annotation labels, updates on edit; manual scoring; automatic staging not described — [manual](https://gitlab.com/Teuniz/EDFbrowser/-/raw/master/doc/manual.html).
- **D10 streaming — P.** Follows a file that is still being written (default refresh 500 ms); no LSL found — [manual](https://gitlab.com/Teuniz/EDFbrowser/-/raw/master/doc/manual.html).
- **D11 ML/AI — N** (Pan-Tompkins QRS detector + HRV stats is classical DSP, not ML) — [manual](https://gitlab.com/Teuniz/EDFbrowser/-/raw/master/doc/manual.html).
- **D12 scripting — P.** Remote-control TCP port; separate CLI converters (EDF toolkit, resampler, de-identifier) — [site](https://www.teuniz.net/edfbrowser/). No plugin system found.
- **D13 BIDS — N** (not mentioned).
- **D14 export/figures — S.** Print/PDF/image, "print to EDF" of on-screen view — [manual](https://gitlab.com/Teuniz/EDFbrowser/-/raw/master/doc/manual.html).
- **D15 platform — Linux (.deb/.rpm/AUR), Win64; macOS unsupported (build from source / third-party dmg); GPL-3; free** — [site](https://www.teuniz.net/edfbrowser/).
- **D16 UX — S.** VLC-based synchronized video (timestamp parsed from filename); multi-file open with timelock modes (offset/absolute/user) and reference file; 2 crosshairs with deltas, floating ruler, page statistics (mean/RMS/zero-crossings); header editor that repairs format errors; EDF validator — [manual](https://gitlab.com/Teuniz/EDFbrowser/-/raw/master/doc/manual.html), [site](https://www.teuniz.net/edfbrowser/).

#### SigViewer v0.7.3 (2026-09-29) — source: [GitHub](https://github.com/cbrnr/sigviewer)
- **D1 — S.** In: GDF, EDF, BDF, BrainVision, CNT, BKR (via libbiosig); XDF incl. .xdf.gz/.xdfz (via libxdf). Out: events to CSV/EVT; events saved into GDF.
- **D2 — P.** Claims "designed to stay fast and responsive even with large files"; smooth scrolling, but "currently requires that all of the data is loaded into memory" — [GitHub](https://github.com/cbrnr/sigviewer); [eeg-browsers](https://github.com/cbrnr/eeg-browsers). GPU: ?.
- **D3 — S.** Create/edit/organize events (annotations and artifact selections).
- **D4 — ?** (filters not mentioned on README). **D5 — ?/N. D6–D9 — ?** (not documented). **D10 — N/?** (XDF files yes; LSL not mentioned). **D11 — N/?. D12 — ?. D13 — ?. D14 — P** (event export only documented).
- **D15 — Win x86_64, macOS arm64, Linux x86_64 + aarch64, AUR; GPL-3; free.**
- **D16 —** independent time/amplitude zoom.

#### MNE Qt Browser v0.7.5 (2026-05-18; docs MNE 1.13.2) — sources: [GitHub](https://github.com/mne-tools/mne-qt-browser), [plot_raw docs](https://mne.tools/stable/generated/mne.viz.plot_raw.html)
- **Standalone? N** — "not a standalone package—it requires MNE-Python". Usable as a GUI via MNELAB or MNE installers — [GitHub](https://github.com/mne-tools/mne-qt-browser).
- **D1 — S** (inherits all MNE readers: EDF, BDF, BrainVision, EEGLAB, FIF, etc.; out via MNE) — [eeg-browsers](https://github.com/cbrnr/eeg-browsers).
- **D2 — S/P.** Optional OpenGL (`use_opengl`), `precompute` to RAM for smooth scroll, otherwise works without loading all data; `decim='auto'` display decimation; overview bar modes — [plot_raw docs](https://mne.tools/stable/generated/mne.viz.plot_raw.html). Smoothness "depending on platform and settings" — [eeg-browsers](https://github.com/cbrnr/eeg-browsers).
- **D3 — S.** `a` toggles annotation mode; annotation colors/regex filter — [plot_raw](https://mne.tools/stable/generated/mne.viz.plot_raw.html).
- **D4 — P** in browser (display-only highpass/lowpass/bandstop, DC removal, projector toggles); full preprocessing in MNE — same source.
- **D5 — P/S.** Click label/trace to mark bad (updates `info['bads']`); ICA source browsing via `ICA.plot_sources()` — [plot_raw](https://mne.tools/stable/generated/mne.viz.plot_raw.html), [GitHub](https://github.com/mne-tools/mne-qt-browser).
- **D6–D8, D12, D13 —** not in the browser itself; available via MNE-Python scripting (D12 = S via Python; BIDS via MNE-BIDS — not verified here).
- **D15 — cross-platform via Qt/Python; BSD-3; free.**
- **D16 —** butterfly (`b`), whitening (`w`), group_by type/selection/position with lasso topomap, dark/light theme, clock time format, scale bars — [plot_raw](https://mne.tools/stable/generated/mne.viz.plot_raw.html). Known issues: non-blocking windows close when a script ends; IPython needs `%gui qt` — [GitHub](https://github.com/mne-tools/mne-qt-browser).

#### AnyWave 2.7.5 — source: [docs](https://anywave-docs.ins-amu.fr/) (feature list from doc index; version from wiki snippet)
- **D1 — S** (EEG/MEG/iEEG acquisition systems; exact list ? — not on index page). Export plug-in + file exporter.
- **D2 — ?** (multiple views listed; no perf data).
- **D3 — S.** Markers: add, list, filter rules, .mrk files, import, BIDS.
- **D4 — S/P.** Filters; montage editor (quick/saved), sensor selection.
- **D5 — S.** ICA plug-in; artifact and bad-channel detectors (MEG, EEG, sEEG).
- **D6 — P/S.** Spectral (PSD) plug-in. TF: ?.
- **D7 — ?. D8 — P.** H2/r2 (non-linear correlation connectivity) with graphs; FreeSurfer reconstruction tool. Statistics: ?.
- **D9 — ?. D10 — ?. D11 — ?** (spike detection e.g. Delphos not confirmed on the index page).
- **D12 — S.** Plug-ins in MATLAB or Python; command-line interface.
- **D13 — S.** Create/register/open BIDS databases; add EEG/iEEG/MEG/anat.
- **D14 — P** (data export). **D15 — Win/macOS/Linux (Linux via Docker), LGPL-3 (per search), free with download form.** **D16 —** multiple views.

#### Polyman (free build, April 2021, Windows ≤10) — source: [edfplus.info](https://www.edfplus.info/downloads/index.html)
- **D1 — P** (EDF/EDF+ only; EDF+ compatibility checker). Profusion XML scoring cannot be opened directly — [sleepdata.org forum](https://sleepdata.org/replies/557) (lower confidence, forum).
- **D9 — S (manual)** scoring. **D16 —** video synchronization; companion "Polyman Report Generator" — [report generator page](https://sites.google.com/view/diegoalvarezestevez/projects/polyman-report-generator).
- **D15 —** Windows only, closed freeware, not for diagnosis. All other dimensions: ? (not verified).

#### Others (thin evidence)
- **EDF Viewer (K. Rotas, 2023):** Windows/macOS/Ubuntu desktop + Android; MIT C++ source on GitHub — [edfplus.info](https://www.edfplus.info/downloads/index.html). All capabilities ?.
- **SignalPlant:** free, standalone, plugin-extensible, annotation/inspection of ECG/EEG; DeepPlayer plugin for DL model evaluation (D11 partial via plugin) — [SignalPlant paper](https://dspace.vut.cz/items/d2b634d2-4648-4bfb-b79f-d6d38e0e05e5/full). Version/date ? (paper-era, likely pre-2024; flag as old).
- **Wonambi:** active Python EEG/sleep viewer (v7.17, Apr 2026) — GitHub API only; capabilities not verified here.
- **Persyst Mobile / Cloud:** free mobile/web viewing only; not a free desktop viewer — [persyst.com](https://www.persyst.com/products/persyst-mobile-cloud/).

### Inferences
- No free viewer in this set documents GPU-accelerated trace rendering except MNE Qt Browser's optional OpenGL; none documents mmap-based out-of-core reading with numbers. A documented, benchmarked large-file story (multi-hour HD-EEG) appears to be an open differentiator.
- None of the free standalone viewers combines: XDF + BDF/EDF + BIDS browsing + non-destructive editing + modern DSP (PSD/spectrogram/ERP/topomaps) in one native app. AnyWave comes closest on analysis + BIDS; SigViewer on XDF; EDFbrowser on clinical tooling.
- ML/AI inference (spike/seizure detection, sleep staging) is essentially absent from free desktop viewers (only SignalPlant's DeepPlayer plugin found).
- macOS support is a weak point for EDFbrowser (unsupported) and Polyman (Windows only).

### Gaps
- SigViewer filter/montage/spectral support: README silent; changelog not read.
- AnyWave full format list, spike detection, video, TF, ERP: not on index page; changelog URL 404.
- EDFbrowser: remote-control protocol details and max file size not read (manual tail beyond 100k chars not fetched); no GPU info.
- LSL live streaming: not confirmed for any of the viewers here (EDFbrowser only follows growing files).

## Standout features praised and known weaknesses

### Takeaway
EDFbrowser: praised for breadth, clinical tools and EDF repair/validation; weak on macOS and non-EDF research formats. SigViewer: fast, multi-format incl. XDF; weak in analysis and loads all data into RAM. MNE Qt Browser: smooth, scriptable, tightly integrated with MNE; not standalone. AnyWave: analysis plugins + BIDS; niche, Docker on Linux, download form. Polyman: sleep scoring + video; abandoned, Windows-only.

### Cited Findings
- EDFbrowser strength: header editor "repairs many format errors", built-in EDF/BDF validator — [site](https://www.teuniz.net/edfbrowser/). Weakness: a test file without an EDF+ annotations channel failed to open in one comparison — [eeg-browsers](https://github.com/cbrnr/eeg-browsers); "not for safety-critical use", described as "experimental" — [site](https://www.teuniz.net/edfbrowser/).
- SigViewer strength: "fast and responsive even with large files" (self-claim, lower confidence) — [GitHub](https://github.com/cbrnr/sigviewer); weakness: full in-memory load — [eeg-browsers](https://github.com/cbrnr/eeg-browsers); 26 open issues at fetch time — [GitHub](https://github.com/cbrnr/sigviewer).
- MNE Qt Browser strengths: OpenGL option, overview bar, theme, click-to-bad — [plot_raw](https://mne.tools/stable/generated/mne.viz.plot_raw.html); weaknesses: event-loop issues in scripts/IPython/marimo; requires MNE — [GitHub](https://github.com/mne-tools/mne-qt-browser).
- Polyman weaknesses: last free build 2021, Windows ≤10, AV false positives — [edfplus.info](https://www.edfplus.info/downloads/index.html).
- A community comparison of free EEG browsers judges them on scrolling/zoom smoothness, annotation editing, formats, out-of-memory data and streaming; its web-browser section is empty and it has no quantitative benchmarks — [eeg-browsers](https://github.com/cbrnr/eeg-browsers).
- A new free open-source EEG annotation tool for Windows/macOS was announced on the MNE forum (details not read) — [MNE Discourse](https://mne.discourse.group/t/i-built-a-free-open-source-eeg-annotation-tool-that-runs-on-any-laptop-windows-macos-no-hospital-workstation-needed/11753).

### Inferences
- The recurring user criteria (smooth scroll/zoom, annotation editing, format breadth, out-of-core data) match where the free tools differ most; quantitative performance claims are absent across the segment.

### Gaps
- No user-review corpus (forums, papers) was mined for praise/complaints beyond the sources above; praise claims are mostly self-described.
- Neuroscore, EEGLAB eegplot standalone, and BioSig viewer tools are not characterised.
