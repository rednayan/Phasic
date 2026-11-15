# Commercial EEG Review & Analysis Software (research + clinical), as of Nov 2026

Accessed 2026-11-11. About 14 searches and fetches, so this is a breadth pass. Vendor pages are marked **[V]** (vendor marketing, lower confidence). FDA 510(k) documents are marked **[FDA]**. Peer-reviewed or independent sources are marked **[I]**. Reseller and press-release sources are marked **[R]**. No vendor publishes a full feature list, so most matrix cells are "unknown". This means *not verified in this pass*, not "absent".

Legend: **S** supported · **P** partial / add-on / via a partner · **N** no · **?** unknown.

## What do paying customers get that free tools lack? (premium tier)

### Takeaway
Paying customers get four main things. First, **regulated (FDA 510(k)/CE-MDR) automated detection**: spike, seizure, seizure burden, electrographic status epilepticus (ESE), and normal/abnormal triage. Second, **long-term-monitoring (LTM/ICU) trend panels** (aEEG, rhythmicity, suppression ratio, "vs baseline" trends) that summarise multi-day records. Third, **clinical workflow plumbing**: video-EEG, data servers and remote/mobile review, audit trails, and structured reporting. Fourth, on the research side, **turnkey, GUI-first pipelines** that need no scripting (Analyzer's History Tree, BESA/CURRY source-imaging with MRI/CT co-registration) and **normative qEEG databases** (NeuroGuide).

### Cited Findings
**Regulated AI detection (the clearest premium tier)**
- Persyst 15: FDA 510(k) K222002, product code OMB. Seizure detection is cleared for adults (≥18 y) and neonates (36–44 weeks conceptional age). Features: automated seizure/spike detection, qEEG (FFT, rhythmicity, suppression ratio), aEEG, sleep-state classification, ESI, artifact reduction **[FDA]** — [innolitics K222002](https://fda.innolitics.com/submissions/NE/subpart-b%E2%80%94neurological-diagnostic-devices/OMB/K222002); [K222002.pdf](https://www.accessdata.fda.gov/cdrh_docs/pdf22/K222002.pdf)
- Persyst 15: a later 510(k), K252160 (31 Oct 2025), lists separate components for seizure detection, seizure probability, spike detection (≥1 month old), neonatal seizure detection, and ESE **[FDA]** — [K252160.pdf](https://www.accessdata.fda.gov/cdrh_docs/pdf25/K252160.pdf). (Indications come from the search excerpt. The full PDF was not read.)
- Limits stated by Persyst: spike detection was not assessed on intracranial recordings. Notifications can lag seizure onset by "up to several minutes" and do not replace expert real-time review **[FDA]** — [innolitics K222002](https://fda.innolitics.com/submissions/NE/subpart-b%E2%80%94neurological-diagnostic-devices/OMB/K222002)
- encevis (AIT): V2.1 got FDA clearance in Oct 2024, which added seizure burden, ESE detection, and seizure-probability depiction. It is a class IIb device under EU MDR (certificate Jan 2023) **[V]** — [encevis releases](https://encevis.com/category/release/); [encevis V2.1 FDA](https://encevis.com/encevis-v2-1-receives-fda-clearance/). An earlier 510(k), K211452, covers seizure and spike detection modules with Persyst 12 as predicate **[FDA]** — [K211452.pdf](https://www.accessdata.fda.gov/cdrh_docs/pdf21/K211452.pdf)
- Independent head-to-head of encevis 2.0 vs Persyst 14. encevis: per-patient seizure detection up to 89.1% with FPR as low as 0.5/h. Between versions, encevis improved sensitivity and worsened FPR. Persyst did the reverse **[I]** — [Clin Neurophysiol 2025 (ScienceDirect)](https://www.sciencedirect.com/science/article/abs/pii/S1388245725005632)
- autoSCORE (Holberg EEG, sold by Natus): an AI tool that separates normal from abnormal EEG. It sorts abnormal records into epileptiform focal/generalized and non-epileptiform focal/diffuse. It runs only with NeuroWorks ≥10 / BRAIN QUICK ≥4.02 **[V]** — [Natus autoSCORE](https://natus.com/neuro/autoscore-ai/). FDA 510(k) K231068 (Jan 2024) **[FDA]** — [innolitics K231068](https://fda.innolitics.com/device/K231068). A v2.0.0 clearance letter dated 9 Apr 2025 was reported in a search summary. K243743 appeared in the same results, but the link between the two is not confirmed — [K243743.pdf](https://www.accessdata.fda.gov/cdrh_docs/pdf24/K243743.pdf). The 2026 Natus press release says the clearance expanded to routine, LTM and ambulatory EEG **[R]** — [PR Newswire 2026](https://tools.prnewswire.com/en-us/live/20823/release/20260305EN02217)
- Ceribell Clarity: first FDA-cleared AI for bedside diagnosis of ESE in adults (2023). Seizure-detection clearance now extends from preterm neonates to adults, but the neonate version is not yet commercial. It analyses all channels every 10 s to estimate seizure burden **[V/R]** — [Ceribell Clarity](https://ceribell.com/product/clarity/); [Ceribell FAQ](https://ceribell.com/about-us/faqs/); [HIT Consultant 2025](https://hitconsultant.net/2025/11/25/ceribell-receives-fda-clearance-for-clarity-ai/)
- Natus BrainWatch (point-of-care) got a 510(k) for an ESE indication in Dec 2025. It runs Persyst 15 algorithms for seizure detection and seizure burden **[R]** — [PR Newswire](https://www.prnewswire.com/news-releases/natus-announces-fda-510k-clearance-for-electrographic-status-epilepticus-diagnostic-indication-in-brainwatch-point-of-care-eeg-solution-302631532.html)
- Sleep staging AI is a separate regulated market. EnsoSleep has 510(k) K162627 (2017) and a 2021 expansion (pediatrics, browser-based scoring, home studies), scored to AASM rules **[R]** — [AASM](https://aasm.org/ensodata-receives-fda-510k-clearance-of-new-ensosleep-features/); [MobiHealthNews](https://www.mobihealthnews.com/news/ensodata-receives-fda-clearance-sleep-analysis-software). Nox Noxturnal Web: K241288 (Dec 2024) and K260585 (Mar 2026), scope not verified **[search summary only; no confirming URL]**

**LTM trending / qEEG panels**
- Persyst 15 has many configurable trends, "vsBaseline" trends for change over hours or days, and new intracranial trending to find seizure-onset channels **[V]** — [Persyst 15](https://www.persyst.com/persyst-p15/)
- encevis has aEEG, frequency-band, and spectrogram trends, burst-suppression detection, rhythmic/periodic pattern detection, and raw or artifact-reduced display. It is rated for up to 10 days of continuous EEG **[V]** — [encevis releases](https://encevis.com/category/release/)
- Cadwell AmpliScan (K161027) is an aEEG software add-on that runs only inside Cadwell Arc **[FDA]** — [K161027.pdf](https://www.accessdata.fda.gov/cdrh_docs/pdf16/K161027.pdf)
- Nihon Kohden sells a separate trending product, QP-160 EEG Trending Software **[V]** — [Nihon Kohden QP-160](https://us.nihonkohden.com/products/qp-160-eeg-trending-software/)

**Artifact reduction**
- Persyst Artifact Reduction offers "push button removal of EMG, eye movements, and low quality signals". It also removes artifact from trending and detection to reduce false positives, and it runs in real time **[V]** — [Persyst continuous monitoring](https://www.persyst.com/products/continuous-monitoring/); [Persyst universal review](https://www.persyst.com/technology/universal-review/)

**Clinical workflow / remote review**
- NeuroWorks 10 offers remote monitoring and review through application virtualization (Citrix/VMware) and an optional Data Server between acquisition and review stations (the Data Server comes from an older Natus document; not confirmed for v10). Editions: routine, LTM, ICU, ambulatory, sleep **[V]** — [Natus NeuroWorks](https://natus.com/neuro/neuroworks-eeg-software/) (403 on fetch; content comes from the search snippet)
- Natus says BrainWatch offers "full NeuroWorks EEG review functionality ... on any web browser" **[V]** — [Natus](https://natus.com/?p=22662) (search snippet)
- Persyst Mobile is described as "the first EEG monitoring and review application cleared by the FDA to run on mobile devices". A "Persyst Mobile Cloud" product exists but has no details **[V]** — [Persyst universal review](https://www.persyst.com/technology/universal-review/)
- Nihon Kohden NeuroWorkbench handles scheduling, protocols, and data management, plus passwords, three admin-rights levels, and audit trails **[V/R; search summary, claim-to-URL link not confirmed]** — [NK University QRG](https://nkuniversity.net/wp-content/uploads/2020/12/eeg-review-qrg.pdf); [NK University webcast](https://nkuniversity.org/webcast/review-eeg-exams-using-neuroworkbench-webcast-video/)
- Video: BRAIN QUICK (Natus/Micromed line) records synchronized full-HD (1920×1080) video. The LTM version switches cameras automatically based on patient location **[V]** — [BRAIN QUICK LTM](https://natus.com/neuro/brain-quick-ltm/)
- Structured reporting: Holberg SCORE guides the reader through standardized terminology. A free version exists, and it is translated into 12 languages. A study found it raised the quality of clinical EEG reports **[I; search summary, claim-to-URL link not confirmed]** — [SCORE 2nd version](https://scholar.barrowneuro.org/neurology/526); [PMC9516443](https://pmc.ncbi.nlm.nih.gov/articles/PMC9516443)

**Research-suite premium: GUI pipelines, source imaging, norms**
- BrainVision Analyzer 2: >50 import formats with events and coordinates, interactive ICA, FFT, wavelets, coherence, LORETA, and a History Tree in which each node stores its parameters. History Tree templates can be applied to many subjects by drag and drop. Live MATLAB link. No scripting needed. One-time purchase with no annual fee, sold as a dongle licence (stand-alone or network) **[V]** — [Analyzer 2](https://brainvision.com/product/analyzer-2/). The current version is 2.3.2 **[V]** — [Brain Products downloads](https://www.brainproducts.com/downloads/analyzer/). Export options include Generic Data Export (time, frequency, and time-frequency domains), EDF export, and area/peak exports for averaged data **[V]** — [Analyzer export](https://pressrelease.brainproducts.com/analyzer-export/)
- BESA Research 7.1: dipole fitting, cortical and volume source imaging, beamformer, DICS, regional sources, BEM vs FEM comparison, improved SESAME Bayesian imaging, source montages, and 3D whole-head mapping. Source coherence uses wavelets or complex demodulation and shows ERD/ERS. Connectivity is in the stand-alone BESA Connectivity, statistics in BESA Statistics 2.1 (batch export). MATLAB interface. Price on request **[V]** — [BESA overview](https://www.besa.de/products/besa-research/besa-research-overview/); [New in 7.1](https://www.besa.de/products/besa-research/new-features-in-besa-research-7-1/); [Source coherence](https://www.besa.de/products/besa-research/features/source-coherence/)
- Compumedics CURRY 9: dipole and distributed inverse solutions, automatic cortical surface extraction from MRI, spike and seizure-onset localization, dipole clustering, intracranial contact localization from post-implant CT/MRI, fMRI-constrained localization, SEEG review, and compatibility with Profusion studies. Vendor says it is FDA-cleared and CE-marked **[V]** — [CURRY 9 brochure](https://compumedicsneuroscan.com/wp-content/uploads/AI778-0-CURRY-9-brochure-SP.pdf); [CURRY epilepsy](https://compumedicsneuroscan.com/curry-epilepsy-evaluation/); [Compumedics CURRY](https://www.compumedics.com.au/en/products/curry/)
- Persyst 15 also has source imaging and implant tooling: an ESI MRI viewer with DICOM export, an iEEG viewer that co-registers pre- and post-implant CT/MR, and spike-cluster review with average propagation maps **[V]** — [Persyst 15](https://www.persyst.com/persyst-p15/)
- NeuroGuide (Applied Neuroscience): base licence about $3,395 / €3,395 with Eyes Open/Closed lifespan norms (N=625). Paid add-ons: LORETA source-correlation norms (~$1,200), discriminant functions (~$2,000), Brain Performance Index (~$1,500), 1–19-channel Z-score neurofeedback (~$2,000) **[R]** — [ANI NeuroGuide](https://appliedneuroscience.com/product/neuroguide/); [bio-medical.com](https://bio-medical.com/neuroguide-deluxe-qeeg-255.html); [LORETA SC norms](https://bio-medical.com/neuroguide-loreta-source-correlation-normative-database.html); [ANI brochure 2023](https://appliedneuroscience.com/PDFs/ANI_Brochure-2023.pdf)

### Inferences
- Detection algorithms (Persyst, encevis, autoSCORE) are **sold as add-ons inside acquisition vendors' viewers**. They are not stand-alone viewers. Persyst says it is "integrated, sold and supported by most major manufacturers including Natus, Nihon Kohden, Cadwell, Compumedics, Micromed" **[V]** — [Persyst 15](https://www.persyst.com/persyst-p15/). The clinical market has two layers: acquisition-plus-review (Natus, NK, Cadwell, Micromed, Compumedics) and an analytics overlay (Persyst, encevis, autoSCORE).
- A non-regulated open tool cannot claim diagnostic seizure or spike detection. The *regulatory label* is a large part of what customers pay for, separate from the algorithm itself.
- In research software, premium value is mostly **no-code reproducibility** (Analyzer History Tree templates) and **integrated MRI-based source imaging** (BESA, CURRY). Open tools such as MNE, EEGLAB, and FieldTrip match much of this in capability, but they need scripting.

### Gaps
- No public list prices found for Persyst, BESA, Analyzer, CURRY, NeuroWorks, Nihon Kohden, encevis, Cadwell, or Micromed. Only NeuroGuide has public (reseller) prices.
- Full K252160 indications and performance numbers were not read from the PDF.
- Validation metrics for autoSCORE were not extracted.

## Which features recur across nearly every commercial suite?

### Takeaway
The best-supported recurring feature is that clinical vendors (Natus, Nihon Kohden, Cadwell, Micromed, Compumedics) *integrate Persyst* for detection and trends. Each also covers LTM/EMU/ICU review. The research suites share ERP, FFT/wavelets, some source imaging, and a MATLAB bridge (Analyzer, BESA, g.BSanalyze). ICA and wide format import are verified for Analyzer only, and synchronized video for BRAIN QUICK only. BIDS was looked for on two pages (Analyzer, BESA) and not mentioned on either.

### Cited Findings
- Review basics in clinical viewers (filters, montages, display time, annotations, event viewer) appear in NeuroWorkbench training **[V]** — [NK University webcast](https://nkuniversity.org/webcast/review-eeg-exams-using-neuroworkbench-webcast-video/). NeuroWorks routine brochure lists a "flexible review toolset", bookmarks, and annotation tools **[V]** — [Natus brochure](https://natus.bynder.com/m/39c501248902d32c/original/Natus-NeuroWorks-EEG-Solutions-with-Brain-Monitor-EEG32U-Brochure.pdf)
- Micromed SystemPLUS Evolution covers acquisition, review, analysis, report, and archive in one environment across EEG, EMG, EP, and IOM. Persyst is fully integrated into it **[R/V]** — [Remma SystemPlus](https://remma.fr/en/model/electromyography-electroencephalography-system-systemplus-evolution); [GUDID](https://accessgudid.nlm.nih.gov/devices/08033928120880); [Persyst universal review](https://www.persyst.com/technology/universal-review/)
- Cadwell Arc covers routine, LTM/EMU, ICU, ambulatory, and high-channel intracranial EEG **[V]** — [Cadwell products](https://www.cadwell.com/products/); [Arc brochure](https://www.cadwell.com/arc-eeg-brochure/)
- MATLAB bridges: Analyzer 2 (live MATLAB link) **[V]** — [Analyzer 2](https://brainvision.com/product/analyzer-2/). BESA (direct MATLAB interface) **[V]** — [BESA overview](https://www.besa.de/products/besa-research/besa-research-overview/). g.BSanalyze is itself MATLAB-based. Its stand-alone build has no batch processing from the command window **[V]** — [g.BSanalyze](https://www.gtec.at/product/g-bsanalyze/); it is bundled in g.tec Suite 2024 with g.HIsys, g.Recorder, and g.NEEDaccess **[V]** — [g.tec Suite 2024](https://www.gtec.at/product/gtec-suite-2024-software/)
- Magstim EGI Net Station 5 handles acquisition, review, and analysis for 32–256 channels. It shows synchronized chart plots, topo plots and maps, and an interactive 3D scalp voltage view, and it works with BESA, EEGLAB, and FieldTrip **[R/V]** — [Philips Net Station](https://www.philips.com.tw/healthcare/product/HC6150044/net-station-software); [Waisman Center](https://www.waisman.wisc.edu/brain-imaging/eeg/). (The cited manual is v5.4.2 from 2018, so it may be stale.)
- PSG/sleep: NeuroWorks 10 has a Sleep edition **[V]** — [Natus NeuroWorks](https://natus.com/neuro/neuroworks-eeg-software/). Natus SleepWorks was FDA-cleared in 2011 for recording, review, and analysis, not for AI staging. Compumedics Profusion has the Nexus 360 cloud lab platform, FDA status unverified. Both claims come from a search summary over Sleep Review articles; which article holds which claim is not confirmed **[R]** — [Sleep Review 1](https://sleepreviewmag.com/sleep-diagnostics/connected-care/sleep-lab-automation-software/); [Sleep Review 2](https://sleepreviewmag.com/sleep-diagnostics/connected-care/what-exactly-software-medical-device/)

### Inferences
- The most reliable recurring trait is not a single feature. It is the architecture: an acquisition vendor's viewer plus a Persyst (or encevis/autoSCORE) analytics overlay.

### Gaps
- Not enough per-product verification to say which baseline features (formats, ICA, reporting) are truly universal. See the matrix Gaps.

## Capability matrix (D1–D16): each cell supported/partial/no/unknown with source

### Takeaway
Only a few dimensions are verified across many products. Out of 13 products, the best covered are D6 trends (10 S/P), D10 live (9 S/P), D11 AI (8 S/P, 4 of them only via Persyst) and D8 source (7 S/P). D13 BIDS has 0 verified, and D1 formats have only 3, all partial or research-only. No cell is "N" from evidence: absence was never confirmed.

### Cited Findings
Cell = code + source key. Source keys are listed below the table. "?" = not verified in this pass.

| Dim | Persyst 15 | encevis 2.x | Natus NeuroWorks 10 (+autoSCORE) | Nihon Kohden NeuroWorkbench | Cadwell Arc | Micromed SystemPLUS Evol. | Compumedics CURRY 9 / Profusion | BrainVision Analyzer 2.3 | BESA Research 7.1 | Magstim EGI Net Station 5 | g.tec g.BSanalyze | NeuroGuide | Ceribell Clarity |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D1 formats in/out | P: reads all major vendors [PU] (formats not listed) | ? [EN] | ? (own format) | ? | ? | ? | P: reads Profusion studies [CB] | S: >50 in; EDF/generic out [A2][AE] | ? | ? | ? | ? | ? |
| D2 LTM / large-file nav | S: EMU/ICU, multi-day trends [P15] | S: up to 10 days cEEG [EN] | S: LTM/ICU/ambulatory editions [NW] | S: LTM video-EEG [3rd-party directory, URL not confirmed] | S: LTM/EMU/ICU [CA] | ? | ? | ? | ? | ? | ? | ? | P: bedside seizure-burden monitoring [CC] |
| D3 annotation / review / report | P: spike review clusters [P15]; reports ? | P: patient overview search [EN] | S: bookmarks, annotations [NWB]; autoSCORE triage [AS] | S: annotations, event viewer [NKW]; audit trail [search summary; URL not confirmed] | ? | S: report + archive [SP] | ? | ? | ? | ? | ? | ? | ? |
| D4 filters / montages / re-ref | S: quick montage creation (iEEG) [P15] | ? | ? ("flexible review toolset" only [NWB]) | S: filters, montages [NKW] | ? | ? | ? | S: filters [A2]; re-ref ? | S: source montages [BO] | ? | ? | P: common/bipolar refs in norms [NG] | ? |
| D5 artifact (ICA / auto) | S: auto artifact reduction (EMG, eye, electrode) [FDA1][PU] | S: artifact-reduced display [EN] | ? | ? | ? | ? | ? | S: interactive ICA, ocular ICA [A2] | ? (not on overview) | ? | ? | ? | ? |
| D6 spectral / qEEG trends (CSA, aEEG, BS) | S: FFT, rhythmicity, suppression ratio, aEEG, vsBaseline [FDA1][P15] | S: aEEG, bands, spectrogram, burst suppression [EN] | ? (via Persyst [NWS]) | P: separate QP-160 trending [QP] | P: aEEG add-on AmpliScan [CAS] | P: via Persyst [PU] | ? | S: FFT, wavelets [A2] | S: wavelet / complex demod, ERD/ERS [BO] | ? | S: Hjorth, fractal, complexity [GB] | S: qEEG Z-scores [NG] | P: seizure burden [CC] |
| D7 ERP / epoching | ? | ? | ? | ? | ? | P: clinical evoked potentials (not research ERP) [SP] | ? | S: ERP, area/peak export [A2][AE] | S: ERP averaging [BO] | ? | ? | ? | ? |
| D8 source / connectivity / stats | S: ESI + MRI viewer, iEEG co-reg [P15] | P: "source reconstruction" [EN] | ? | ? | ? | ? | S: dipole, distributed, beamformer, CT/MRI contacts [CB] | P: LORETA, coherence; stats ? [A2] | S: dipole, imaging, beamformer, DICS; Connectivity/Statistics add-ons [BO] | ? (3D scalp maps only) [NS] | P: classification [GB] | S: LORETA norms (add-on) [NGL] | ? |
| D9 sleep / PSG | P: sleep-state classification [FDA1] | ? | S: NW10 Sleep edition [NW] | ? | ? | S: PSG acquisition/review (GUDID) [SP] | S: Profusion PSG [SR; search summary] | ? | ? | ? | ? | ? | ? |
| D10 live / real-time | S: online detection during acquisition [PCM] | S: online interface [EN] | S: acquisition + remote monitoring [NW] | ? | S: acquisition [CA] | S: acquisition [SP] | ? | ? | ? | S: acquisition [NS] | P: g.HIsys real-time is separate [GS] | P: Z-score NF add-on [NG] | S: every 10 s [CC] |
| D11 AI inference / FDA | S: seizure, spike, neonatal, ESE — FDA K222002/K252160 [FDA1][FDA2] | S: seizure, spike, ESE, burden — FDA V2.1 (2024), K211452 [EN][FDA3] | S: autoSCORE normal/abnormal — FDA K231068 [AS][FDA4] | P: via Persyst [PU] | P: via Persyst [PU] | P: via Persyst [PU] | P: via Persyst [PU] | ? (none listed) | ? (none listed) | ? | ? (none listed) | ? (none listed) | S: ESE / seizure — FDA [CC] |
| D12 batch / macros / history | ? | P: server processing [EN] | ? | ? | ? | ? | ? | S: History Tree, template batch, MATLAB [A2] | P: batch export, scripts, MATLAB [BO] | ? | P: MATLAB-only batch [GB] | ? | ? |
| D13 BIDS | ? | ? | ? | ? | ? | ? | ? | ? (not mentioned) | ? (not mentioned) | ? | ? | ? | ? |
| D14 export / figures / reports | P: DICOM export of ESI and electrodes [P15] | ? | ? | ? | ? | S: report module [SP] | ? | S: generic, EDF, area/peak [AE] | P: export to BESA Statistics [BC] | ? | ? | ? | ? |
| D15 platform / licence / price | P: "Persyst Prime" licence tier; price ? [P15] | ? | P: Citrix/VMware virtualization (data-server doc may predate v10) [NWS] | ? | ? | ? | ? | P: dongle, one-time purchase, no annual fee; price ? [A2] | P: price on request [BO] | ? | P: MATLAB or stand-alone [GB] | S: ~$3,395 base + add-ons [NG] | ? |
| D16 standout UX | Mobile FDA-cleared review, vsBaseline trends, spike clusters [PU][P15] | Raw / artifact-reduced toggle [EN] | autoSCORE, browser review (BrainWatch) [AS][NWS]; video detail only for sister BRAIN QUICK line | Audit trail, scheduling [search summary; URL not confirmed] | ? | All-in-one EEG/EMG/EP/IOM [SP] | MRI/CT/fMRI multimodal [CB] | History Tree [A2] | BEM/FEM compare [B71] | 3D scalp voltage [NS] | — | Normative DB [NG] | Point-of-care bedside EEG [CC] |

Source keys:
- [PU] https://www.persyst.com/technology/universal-review/
- [P15] https://www.persyst.com/persyst-p15/
- [PCM] https://www.persyst.com/products/continuous-monitoring/
- [FDA1] https://fda.innolitics.com/submissions/NE/subpart-b%E2%80%94neurological-diagnostic-devices/OMB/K222002 (clearance 2022)
- [FDA2] https://www.accessdata.fda.gov/cdrh_docs/pdf25/K252160.pdf (31 Oct 2025)
- [FDA3] https://www.accessdata.fda.gov/cdrh_docs/pdf21/K211452.pdf (2021)
- [FDA4] https://fda.innolitics.com/device/K231068 (Jan 2024)
- [EN] https://encevis.com/category/release/ (V2.1, Sep/Oct 2024)
- [NW] / [NWS] https://natus.com/neuro/neuroworks-eeg-software/ (search snippets, page 403)
- [NWB] https://natus.bynder.com/m/39c501248902d32c/original/Natus-NeuroWorks-EEG-Solutions-with-Brain-Monitor-EEG32U-Brochure.pdf
- [AS] https://natus.com/neuro/autoscore-ai/
- [NKW] https://nkuniversity.org/webcast/review-eeg-exams-using-neuroworkbench-webcast-video/
- [QP] https://us.nihonkohden.com/products/qp-160-eeg-trending-software/
- [CA] https://www.cadwell.com/products/
- [CAS] https://www.accessdata.fda.gov/cdrh_docs/pdf16/K161027.pdf (2016)
- [SP] https://remma.fr/en/model/electromyography-electroencephalography-system-systemplus-evolution and https://accessgudid.nlm.nih.gov/devices/08033928120880
- [CB] https://compumedicsneuroscan.com/wp-content/uploads/AI778-0-CURRY-9-brochure-SP.pdf (CURRY 9 brochure, about 2018; older than the 2024–26 target)
- [SR] https://sleepreviewmag.com/sleep-diagnostics/connected-care/what-exactly-software-medical-device/
- [A2] https://brainvision.com/product/analyzer-2/
- [AE] https://pressrelease.brainproducts.com/analyzer-export/
- [BO] https://www.besa.de/products/besa-research/besa-research-overview/
- [B71] https://www.besa.de/products/besa-research/new-features-in-besa-research-7-1/
- [BC] https://www.besa.de/wp-content/uploads/2021/11/BESA-Research-7.1-Booklet.pdf (2021; older than the target)
- [NS] https://www.philips.com.tw/healthcare/product/HC6150044/net-station-software (NS 5.4.2 manual era, 2018; older than the target)
- [GB] https://www.gtec.at/product/g-bsanalyze/
- [GS] https://www.gtec.at/product/gtec-suite-2024-software/
- [NG] https://appliedneuroscience.com/product/neuroguide/ and https://bio-medical.com/neuroguide-deluxe-qeeg-255.html
- [NGL] https://bio-medical.com/neuroguide-loreta-source-correlation-normative-database.html
- [CC] https://ceribell.com/product/clarity/

All accessed 2026-11-11. Every vendor-page cell is lower confidence.

### Inferences
- Common to nearly all clinical suites: LTM/video review, montage/filter review, annotations, network/remote review, and Persyst as the shared analytics layer. Common to nearly all research suites: ERP, FFT/wavelets, some source imaging, and a MATLAB bridge.
- **BIDS** is not mentioned on the Analyzer or BESA pages. This looks like an open-source-ecosystem feature, but it is not confirmed as absent.
- "Normal vs abnormal" triage (autoSCORE) and seizure burden/ESE are the 2024–2026 frontier. The research suites (Analyzer, BESA) have no AI inference.

### Gaps
- Not researched in this pass: ANT Neuro eego/asalab, Neuroscan (beyond CURRY), Compumedics Profusion EEG as a review product, Persyst Insight (as distinct from P15), the Micromed BRAIN QUICK feature set, the Nihon Kohden Polysmith PSG product, and other names such as Neuronostics or Zeto (only a partner mention of the encevis integration was found — [Zeto news](https://zeto-inc.com/news/zeto-implements-encevis-seizure-detection-and-trending-algorithms/)).
- File-format lists for the clinical viewers were not found on public pages.
- BIDS support, batch scripting in the clinical viewers, and report-generation details are unverified for most products.
- The NeuroWorks product page returned 403. NeuroWorks claims rely on search snippets.
