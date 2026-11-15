# Web-based / browser / cloud EEG & biosignal viewers (late 2026)

All sources accessed 2026-11-11 unless noted. Cell legend for the matrix: **S** = supported, **P** = partial, **N** = no (explicitly stated absent or roadmap-only), **U** = unknown (not found in sources). Source keys in the matrix map to the reference list at the bottom of the first section.

## What does a serious browser-based EEG viewer look like today, and what's missing in the segment (whitespace)?

### Takeaway
The segment splits into three groups that do not overlap: (1) small open-source, client-side viewers (Canvas 2D / uPlot / Rust-wasm) with filters and maybe PSD but no editing, export, ERP, AI or collaboration; (2) research-data portals (NEMAR, Neurodesk, brainlife, Squiggly) that are server-side and pipeline-oriented; (3) closed, FDA/CE-cleared clinical cloud portals (Ceribell, Natus BrainWatch, Zeto, EnsoData, Epios) that are tied to the vendor's own hardware or service, with upload to vendor cloud, annotation and AI. No product found combines local-only privacy + GPU rendering + non-destructive editing + full DSP suite (ERP, topomaps, spectrogram) + BIDS/OpenNeuro integration.

### Cited Findings

**Group 1: client-side open-source viewers**
- edfviewer (peachiia): reads EDF (16-bit), BDF (24-bit), EDF+C, BDF+; EDF+D is rejected. Custom Canvas 2D signal renderer + uPlot for PSD; React 18/TS/Vite. WebGL rendering is listed only as a roadmap item. Zero-phase Butterworth HP/LP (orders 2–8) + 50/60 Hz notch in a Web Worker, non-destructive. Welch PSD comparison of two time zones with band shading and band-power table. Triggers from EDF+/BDF+ annotations and BioSemi Status channel. No export (planned). Lazy loading for big files is roadmap only. MIT. "100% client-side", no telemetry, no server. Footer © 2026, 24 commits, no releases listed. — [GitHub](https://github.com/peachiia/edfviewer)
- healthcareonlinetools.com EDF Viewer: EDF, EDF+C/D, BDF/BDF+ (also .rec). No filters, montage or re-reference ("signals shown as stored"). Header read first, data streamed in ~8 MB chunks, only visible records loaded, min/max envelope per pixel. Exports header JSON, signal-stats CSV, annotation CSV, single-channel window CSV (with formula-injection escaping). Local processing, no upload, no account, works offline. Free (no pricing terms). Graphics API not named. — [healthcareonlinetools.com](https://healthcareonlinetools.com/en/biosignal-tools/edf-viewer/)
- Bilal Zonjy Online EDF Viewer: plain JS/HTML/CSS, runs fully client-side and offline after load; does not read non-continuous EDF+ files. — [edfplus.info downloads](https://www.edfplus.info/downloads/); [viewer](https://bilalzonjy.github.io/EDFViewer/EDFViewer.html)
- web-edf-viewer (mleprince): Rust compiled to WebAssembly; parses EDF, applies filters and montages, builds the pixel matrix; local files via File API; described as "simple". — [GitHub](https://github.com/mleprince/web-edf-viewer) (via search snippet; repo not fetched, date unknown)
- edfcore: TypeScript EDF/EDF+/BDF/BDF+ parser library for browser and Node. — [GitHub](https://github.com/tayal-sarthak/edfcore) (search snippet only)
- VIDEPE: web viewer for EEG + neuroimaging. EEG formats BrainVision, EDF/EDF+, Micromed TRC; montage import/export (AnyWave XML, Cartool); electrodes .elc and BIDS `*_electrodes.tsv`; NIfTI/MGZ/GIFTI/PLY/OBJ/DICOM. EEG plotted with uPlot, 3D/topography with NiiVue (WebGL). Per-row zero-phase HP/LP/notch, re-referencing incl. double-banana and bipolar presets, electrical source imaging (FieldTrip inverse filters). "All data processing happens entirely in your browser"; GitHub Pages build is local-files only; a Shanoir deployment downloads data over HTTPS but still processes in-browser. No annotation features described; no OpenNeuro integration. AGPL-3.0, v0.23.0, © 2026, 274 commits, Zenodo DOI, "under active development". — [GitHub](https://github.com/VIDEPE/videpe)
- MEEDAV: open-source browser app for synchronised EEG + eye-tracking + audio (built for Muse 2 4-channel corpus, claims higher-density support), optional ICA denoising, raw-vs-clean comparison, cross-modal correlation, event markers; Plotly rendering; input from local files or GitHub streaming. arXiv v1 18 May 2026. — [arXiv 2605.18296](https://arxiv.org/abs/2605.18296)
- Robin's Viewer (RV): browser-based EEG annotation tool built on Plotly + Dash + MNE (a local Python server app, not pure client-side); optional deep-learning predictions to assist artifact/bad-segment annotation; MIT. Preprint 2022. — [bioRxiv](https://www.biorxiv.org/content/10.1101/2022.08.07.503090v3)

**Group 2: research platforms (server-side)**
- Squiggly: Next.js 14 web app for 19-channel EO/EC EEG; EDF/BDF + Divergence/Flex CSV, decimated to ~250 Hz. Analysis runs server-side (Node worker or Vercel Functions); uploads stored on server disk (Docker) or Supabase (cloud). Filters, notch, re-ref, channel QC/interpolation, ASR, ICA (classification or blink regression), adaptive epoch rejection, manual-exclusion mode. Band power, spectrograms, IAF, wPLI connectivity, graph metrics, LZ complexity, asymmetry, ratios. No ERP mentioned. Annotations (artifact/event/note regions) persisted in DB; project-level sharing and member permissions; Google OAuth. Export: JSON results, cleaned recording in original format, PDF reports, ZIP of figures, API. Read-only MCP server so LLM assistants can read measurements. MIT, but artifact pipeline depends on a private package. States research/education only, "not HIPAA compliant". — [GitHub](https://github.com/alexdni/squiggly)
- NEMAR: dataset pages have a "Signal viewer" section with Subject and Task selectors and "Copy link" / "Embed" buttons; in-browser compute "coming soon" (third route "in-browser one-click submission landing soon"). Compute today via NeuroScience Gateway (EEGLAB, Brainstorm or MNE pipelines on `s3://nemar/<id>`) or local `nemar` CLI / DataLad / git-annex / HTTPS / zip. A Zarr v3 copy exists with level-0 arrays plus separate `view/` arrays that "exist for display" (i.e. a display-oriented derived representation); "real chunk-only byte delivery still awaits... acceptance". Each page has "Open on OpenNeuro" link and version deep links (`?v=v2.0.0`). Example dataset on004362 v2.0.0 dated 31 Oct 2026. — [NEMAR on004362](https://nemar.org/dataset/on004362)
- NEMAR older "EEG browser" resource page requires login, v1.2 published April 2024 (per search snippet; page redirected and was not fetched). — [NEMAR resources](https://nemar.org/resources/eegbrowser)
- NEMAR overall: gateway to OpenNeuro for human EEG/MEG/iEEG; offers visualisation and quality-control measures of raw data and source-resolved derived data. — [arXiv 2203.02568](https://arxiv.org/pdf/2203.02568); [BRAIN Initiative](https://www.braininitiative.org/toolmakers/resources/nemar-org/)
- OpenNeuro: built-in viewer is NiiVue for MRI; user guide lists viewable extensions as csv, html, txt, json, tsv, nii, nii.gz (no EEG formats; guide may be outdated). — [OpenNeuro user guide](https://openneuro.readthedocs.io/user_guide.html); [Neurostars](https://neurostars.org/t/webviewer-for-bids-datasets/28015)
- brainlife.io: cloud platform for MRI/EEG/MEG with 400+ processing Apps; visualisers launchable from the browser. An ICM wiki says MEG/EEG apps are mainly preprocessing written in MNE-Python (that page may be dated). — [BRAIN Initiative](https://www.braininitiative.org/toolmakers/resources/brainlife-io/); [ICM wiki](https://icm-institute.atlassian.net/wiki/spaces/CENIR/pages/1256095775)
- Neurodesk: Neurodesktop gives a full Linux desktop of neuroscience apps inside a standard browser; Neurodesk Play is a hosted in-browser demo; EEGLAB documented as runnable in Neurodesk (AEDAPT project). This is remote desktop streaming of desktop apps, not a web-native viewer. — [ARDC](https://ardc.edu.au/?p=206); [Neurodesk docs](https://neurodesk.github.io/developers/_print)
- WeBrain: research web platform for large-scale EEG storage and cloud HPC analysis. — [DOAJ](https://doaj.org/article/3e4c3df83eaf460e9f1c2d440b462e36)
- MNE-Python in Pyodide/JupyterLite: only a proposal on the MNE forum (use sphinx-gallery's JupyterLite) and an installer script in the BrainWaves classroom project that loads Pyodide and MNE; no confirmed working in-browser MNE viewer. MNE's raw browsers are Matplotlib and Qt (desktop). — [MNE forum](https://mne.discourse.group/t/project-4-inquiry-ux-audit-of-the-visualizing-eeg-tutorial/11769); [BrainWaves script](https://tangled.org/teonbrooks.com/BrainWaves/blob/main/internals/scripts/InstallPyodide.mjs); [eeg-browsers](https://github.com/cbrnr/eeg-browsers)

**Group 3: clinical/commercial cloud portals**
- Ceribell EEG Portal: remote real-time review "anywhere, anytime, on any device", mobile version has same functionality as desktop portal; add annotations with one click; expert-annotated reference library; "Insights Bar" algorithm; automated report summaries; EMR integration. Stats "as of Jan 2026". — [Ceribell](https://ceribell.com/product/eeg-portal/)
- Ceribell received FDA clearance for AI epileptiform-abnormality detection and artifact reduction in its cloud-based portal (press release; date not retrieved, page returned 403). — [Ceribell IR](https://investors.ceribell.com/news-releases/news-release-details/ceribell-receives-fda-clearance-advanced-epileptiform)
- Natus BrainWatch (launched 2025): point-of-care EEG integrating Persyst 15 algorithms; remote neurologist review "from any web browser"; "NeuroWorks license not required to review studies in the BrainWatch Portal"; FDA 510(k) for electrographic status epilepticus. — [Natus](https://natus.com/neuro/brainwatch/); [PR Newswire](https://www.prnewswire.com/news-releases/natus-announces-fda-510k-clearance-for-electrographic-status-epilepticus-diagnostic-indication-in-brainwatch-point-of-care-eeg-solution-302631532.html)
- Persyst Mobile Cloud: web-hosted EEG records, labelled "NON-CLINICAL RESEARCH USE ONLY". — [Persyst](https://www.persyst.com/products/persyst-mobile-cloud/)
- Zeto: runs in Chrome on laptops/desktops/mobile; web study manager, video review, annotation, time-frequency analysis, report generator, analytics; data streamed to cloud with live view and optional remote neurologist interpretation; vendor claims HIPAA, FDA 21CFR820 cybersecurity, NIST SP800-53; SOC 2 Type II renewed. — [MedTech Innovator Q&A](https://medtechinnovator.org/?p=35589); [Newswire SOC2](https://www.newswire.com/news/zeto-successfully-completes-soc-2-type-ii-audit-for-its-cloud-platform-22265084); [Newswire service](https://www.newswire.com/news/zeto-now-offers-remote-routine-and-continuous-eeg-monitoring-service-21786666)
- Holberg autoSCORE: FDA-cleared EEG review software (K231068, Jan 2024), advisory output; not validated for home/ambulatory or neonatal EEG. Deployment (web vs desktop) not confirmed in sources. — [FDA K231068](https://www.accessdata.fda.gov/cdrh_docs/pdf23/K231068.pdf)
- EnsoData: EnsoViewer browser-based PSG/HSAT viewing, editing and reporting; EnsoSleep FDA-cleared AI sleep scoring (incl. pediatric, HSAT total sleep time); EnsoHub cloud study management from any browser; integrated into Cadwell Easy III. Pricing page: $2,000/month platform minimum, $18 per AI-scored PSG, $9.50 per HSAT, $5.50/study web study management (page may be dated). — [EnsoSleep](https://www.ensodata.com/ensosleep/); [EnsoHub](https://www.ensodata.com/sleep-study-management/); [Pricing](https://www.ensodata.com/pricing/); [RTSleepWorld 2021](https://rtsleepworld.com/2021/07/14/new-ensosleep-fda-clearance-includes-total-sleep-time-for-hsats-pediatric-scoring-web-based-platform/)
- Other autoscoring vendors listed (unverified): Compumedics ProFusion, Cerebra Michele, CloudPAT, Noxturnal, SleepImage. — [Sleep Review guide](https://sleepreviewmag.com/sleep-diagnostics/connected-care/ai-machine-learning/autoscoring-software-guide/)
- Epios Cloud (Wyss Center): web app for storing, processing and reviewing long-term (weeks–months) EEG plus heart-rate and accelerometer; annotation with real-life events; analytics flagging regions of interest; CE Class I, IEC 62304 Class A (Sept 2021); later exclusively licensed to BrainScape Medical (details not found). — [NeuroNews](https://neuronewsinternational.com/wyss-center-announces-ce-mark-for-epios-cloud-brain-data-visualisation-software/); [Business Wire 2021](https://www.businesswire.com/news/home/20210929005365/en)
- qEEG upload services: iSyncBrain (upload EDF, AI qEEG report with normative DB), qEEG-Pro (web app, EDF from listed amplifiers). — [iSyncBrain](https://linkonbiz.com/en/product/iframe-detail/1884); [qEEG-Pro FAQ](https://qeeg.pro/support/faqs/)

### Capability matrix (D1–D16; D8/D10 not in scope)

| Tool | D1 formats in/out | D2 perf / rendering | D3 annot/collab | D4 preproc | D5 artifact | D6 spectral | D7 ERP | D9 sleep | D11 AI | D12 repro/pipelines | D13 BIDS/OpenNeuro | D14 export | D15 deploy / licence / price | Source |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| edfviewer (peachiia) | S in: EDF/BDF/EDF+C/BDF+; no EDF+D; out N | P: local File API, Canvas 2D, Web Worker filters; WebGL & lazy load roadmap only (N) | P: shows triggers; no editing (U); collab N | S: HP/LP/notch | U | S: Welch PSD zone A/B, band power | U | U | U | U | U | N (planned) | Client-only, MIT, free | [gh](https://github.com/peachiia/edfviewer) |
| healthcareonlinetools EDF Viewer | S in: EDF/EDF+C/D/BDF; no GDF/BrainVision | S: chunked 8 MB streaming of visible records, min/max per pixel; GPU U | P: display + text filter; editing U; collab N | N (stated) | N | N | N | N (stated) | U | U | U | S: header JSON, CSV stats/annotations/window | Client-only, free | [site](https://healthcareonlinetools.com/en/biosignal-tools/edf-viewer/) |
| web-edf-viewer (Rust/wasm) | P: EDF | P: wasm pixel-matrix, local File API | U | P: filters, montages | U | U | U | U | U | U | U | U | Client-only; licence U | [gh](https://github.com/mleprince/web-edf-viewer) |
| VIDEPE | S in: BrainVision, EDF/EDF+, Micromed TRC + MRI/mesh; montage out | P: uPlot (Canvas) EEG, NiiVue WebGL 3D; local or HTTPS fetch | N described | S: HP/LP/notch, re-ref, bipolar | U | U | U | U | U | U | P: BIDS electrodes.tsv only; OpenNeuro N | P: montage export | Client-only processing; AGPL-3.0 | [gh](https://github.com/VIDEPE/videpe) |
| Robin's Viewer | P: via MNE | P: Plotly/Dash local server | S: annotation (single-user) | P | S: DL-assisted bad-segment marking | U | U | U | S: DL predictions | U | U | U | Local Python server, MIT | [bioRxiv](https://www.biorxiv.org/content/10.1101/2022.08.07.503090v3) |
| MEEDAV | P: EEG+ET+audio (formats U) | P: Plotly; local or GitHub stream | P: event markers | P | S: ICA denoise | U | U | U | U | U | U | U | Browser; licence U | [arXiv](https://arxiv.org/abs/2605.18296) |
| Squiggly | S in: EDF/BDF/CSV; out: original format | P: server-side analysis, decimates to 250 Hz | S: DB annotations, project sharing/permissions | S | S: ASR, ICA, epoch rejection | S: band power, spectrogram, IAF, wPLI | U | U | P: MCP for external LLMs | P: named profiles | U | S: JSON, PDF, ZIP, API | Upload (Docker or Vercel+Supabase), MIT + private dep, "not HIPAA compliant" | [gh](https://github.com/alexdni/squiggly) |
| NEMAR | S: BIDS EEG/MEG/iEEG; Zarr v3 copy | P: server-hosted, display `view/` arrays; byte-range delivery not yet accepted | P: copy-link/embed of viewer; no annotation (U) | P: via NSG pipelines | P: QC measures | U | U | U | U | S: NSG EEGLAB/Brainstorm/MNE jobs, DataLad | S: OpenNeuro gateway, "Open on OpenNeuro" | S: zip/CLI/HTTPS | Public open data, free | [NEMAR](https://nemar.org/dataset/on004362) |
| OpenNeuro | P: EEG hosted, viewer only text/NIfTI | N for EEG (NiiVue MRI) | N | N | N | N | N | N | N | P: versioned datasets | S | S: download | Hosted, free | [guide](https://openneuro.readthedocs.io/user_guide.html) |
| brainlife.io | P | U | U | S: MNE preprocessing apps | U | U | U | U | U | S: 400+ Apps | U | U | Cloud, free (academic) U | [BRAIN Init.](https://www.braininitiative.org/toolmakers/resources/brainlife-io/) |
| Neurodesk | S via EEGLAB/MNE desktop apps | P: remote desktop in browser | N native | S (via apps) | S (via apps) | S (via apps) | S (via apps) | U | U | S: containerised tools | U | S (via apps) | Hosted/self-host, open source | [ARDC](https://ardc.edu.au/?p=206) |
| Ceribell Portal | P: own device only | S: real-time stream to cloud | S: one-click annotations; reports | U | S: FDA-cleared AI artifact reduction | U | N | N | S: FDA-cleared epileptiform detection | U | N | P: report summaries, EMR | Vendor cloud, closed, price U | [Ceribell](https://ceribell.com/product/eeg-portal/) |
| Natus BrainWatch | P: own device | S: browser review | S: remote neurologist collaboration | U | U | U | N | N | S: Persyst 15 (ESE) | U | N | U | Vendor cloud, closed | [Natus](https://natus.com/neuro/brainwatch/) |
| Zeto | P: own headset | S: Chrome, live view | S: annotation, remote reading service | U | U | S: time-frequency | U | U | U | U | N | S: report generator | Vendor cloud, HIPAA/SOC2 claims | [Q&A](https://medtechinnovator.org/?p=35589) |
| EnsoData | P: PSG/HSAT | S: browser viewer | S: editing, study mgmt | U | U | U | N | S: FDA-cleared AI scoring | S | U | N | S: reporting | Vendor cloud; $2k/mo min + per study | [Enso](https://www.ensodata.com/pricing/) |
| Epios Cloud | P: own/connected devices | S: long-term (months) review | S: event annotation | U | U | U | U | U | P: ROI analytics | U | N | U | Vendor cloud, CE Class I | [NeuroNews](https://neuronewsinternational.com/wyss-center-announces-ce-mark-for-epios-cloud-brain-data-visualisation-software/) |
| Holberg autoSCORE | U | U | U | U | U | U | U | U | S: FDA-cleared advisory scoring | U | U | U | Deployment U | [FDA](https://www.accessdata.fda.gov/cdrh_docs/pdf23/K231068.pdf) |

### Inferences
- "Serious" in this segment today means one of two very different things: a clinical cloud portal (cleared AI, annotation, reports, remote reading, vendor-locked hardware), or a research pipeline portal (server compute, BIDS, versioned datasets). Open client-side viewers are still hobby/early-stage (24–274 commits, many core features on roadmap).
- Whitespace: (a) vendor-neutral, local-only viewer with GPU rendering and smooth multi-hour navigation; (b) non-destructive, undoable editing (annotations, crop, montage, filters, bad-channel interpolation) in any browser tool — none found; (c) ERP, topomaps, and spectrogram in a client-side viewer — none found (VIDEPE has source imaging but no ERP/annotation); (d) a format-agnostic "open in viewer" for OpenNeuro/NEMAR EEG — NEMAR has its own viewer but no third-party handoff; (e) open-source sleep scoring in a browser — only commercial cloud (EnsoData etc.).
- Collaboration (multi-user annotation, comments, share links) exists only in server-backed products (Squiggly, clinical portals); no client-side tool offers it, which is an inherent tension with local-only privacy.

### Gaps
- Exact current features of NEMAR's Signal viewer (what it plots, filters) could not be read from the page text.
- No source confirmed whether brainlife.io has a dedicated interactive EEG trace viewer (vs. static reports).
- Neuronic (cloud qEEG) and BrainScope: no relevant sources found in searches.
- Holberg autoSCORE deployment (cloud vs on-prem) and Persyst 15 web access were not confirmed from primary sources.
- Ceribell AI clearance date: press release blocked (HTTP 403).

## Is there any viewer that opens a local file entirely client-side (no upload) with GPU rendering? How do they handle privacy/HIPAA?

### Takeaway
Several viewers open local EDF/BDF fully client-side (edfviewer, healthcareonlinetools, Zonjy, web-edf-viewer, VIDEPE), but none was found that renders EEG traces with WebGL or WebGPU; all use Canvas 2D, uPlot or Plotly (VIDEPE uses WebGL only for 3D via NiiVue). Client-side tools treat privacy as "data never leaves the browser"; cloud vendors rely on HIPAA claims, SOC 2 and BAAs.

### Cited Findings
- edfviewer: Canvas 2D renderer; WebGL listed only as roadmap; "100% client-side", no telemetry, no server. — [GitHub](https://github.com/peachiia/edfviewer)
- healthcareonlinetools: files not uploaded, stored or transmitted; no account; offline after load; graphics API not named. — [site](https://healthcareonlinetools.com/en/biosignal-tools/edf-viewer/)
- Zonjy viewer: runs completely client-side, offline after load. — [edfplus.info](https://www.edfplus.info/downloads/)
- web-edf-viewer: Rust/wasm, local File API (CPU pixel-matrix rendering per description). — [GitHub](https://github.com/mleprince/web-edf-viewer)
- VIDEPE: "All data processing happens entirely in your browser"; EEG traces with uPlot, 3D with NiiVue (WebGL). — [GitHub](https://github.com/VIDEPE/videpe)
- Search for WebGPU EEG viewers returned none. — (search 2026-11-11; negative result)
- Squiggly explicitly states it is "not HIPAA compliant" and for research/education only, and stores uploads server-side. — [GitHub](https://github.com/alexdni/squiggly)
- Zeto claims HIPAA, 21CFR820 cybersecurity, NIST SP800-53 compliance; SOC 2 Type II renewal. — [Q&A](https://medtechinnovator.org/?p=35589); [Newswire](https://www.newswire.com/news/zeto-successfully-completes-soc-2-type-ii-audit-for-its-cloud-platform-22265084)
- General guidance: a cloud tele-EEG vendor that stores or transmits EEG is a business associate and needs a BAA. — [AccountableHQ](https://www.accountablehq.com/post/does-a-tele-eeg-platform-need-a-baa-hipaa-requirements-explained) (secondary, compliance blog)
- A search summary noted EDF headers often contain patient identifiers and no independent audit of no-upload claims exists. — (search synthesis; no primary source; treat as inference)

### Inferences
- A GPU-rendered (WebGPU/WebGL) client-side EEG trace viewer appears to be an open slot as of late 2026; the closest are a Canvas viewer with WebGL on its roadmap and a Rust/wasm CPU renderer.
- Client-side tools avoid HIPAA scope by not transmitting data, but none documents header de-identification or offers an anonymised export, which would matter if a share/export feature were added.
- Large-file handling is weak in the client-side group: only healthcareonlinetools streams visible records; edfviewer filters whole channels and lists lazy loading as roadmap.

### Gaps
- No independent verification (network audit) of any no-upload claim.
- Rendering API of healthcareonlinetools unknown.
- Performance numbers (max file size, channels, FPS) not published by any client-side tool.

## Any OpenNeuro/NEMAR "open in viewer" deep-link integrations?

### Takeaway
NEMAR is the only one with a built-in EEG signal viewer, plus "Copy link" and "Embed" buttons and version-pinned URLs, and it links back to OpenNeuro. OpenNeuro's own viewer handles text and NIfTI (NiiVue) only. No third-party viewer "open in" handoff from either portal was found.

### Cited Findings
- NEMAR dataset pages: "Signal viewer" with Subject/Task selectors, "Copy link" and "Embed" buttons; "Open on OpenNeuro" link; version deep links `?v=v2.0.0`; Zarr v3 store with display `view/` arrays; in-browser compute "coming soon". — [NEMAR on004362](https://nemar.org/dataset/on004362)
- OpenNeuro viewer supports csv, html, txt, json, tsv, nii, nii.gz (no EEG); NiiVue is the MRI viewer. — [user guide](https://openneuro.readthedocs.io/user_guide.html); [Neurostars](https://neurostars.org/t/webviewer-for-bids-datasets/28015)
- NiiVue preload is capped at 5 volumes for 4D series on OpenNeuro. — [GitHub issue](https://github.com/OpenNeuroOrg/openneuro/issues/3001)
- NEMAR compute handoff is to NeuroScience Gateway (EEGLAB/Brainstorm/MNE), not to an interactive viewer. — [NEMAR on004362](https://nemar.org/dataset/on004362)

### Inferences
- NEMAR's public Zarr store (with display-oriented arrays and planned byte-range delivery) is a natural integration point for an external viewer that streams BIDS EEG without full download; this is not yet offered by any third-party viewer.
- An "Open in <viewer>" button on OpenNeuro/NEMAR does not exist for external tools; it would need either a URL-scheme handler (desktop) or a hosted web viewer that accepts a dataset/file URL.

### Gaps
- Exact NEMAR signal-viewer deep-link URL format (per subject/task) not visible in fetched text.
- Whether NEMAR's Embed produces an iframe usable in third-party sites is unconfirmed.
- No public API doc for NEMAR Zarr `view/` array structure was fetched.
