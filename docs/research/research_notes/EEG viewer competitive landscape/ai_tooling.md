# AI-assisted EEG/biosignal software and foundation-model tooling (as of Nov 2026)

Research budget note: about 17 searches/fetches. Several sub-questions (per-model licences, ONNX export, Neuronostics, SPaRCNet weights, encevis clearance number, UX audit-trail conventions) were not closed. They are listed under Gaps. Facts below come only from pages read this session.

## Which AI features ship in commercial/clinical tools (with FDA status) vs only in research code?

### Takeaway
Commercial EEG AI that ships with FDA 510(k) clearance is narrow and fixed. It covers seizure detection or seizure burden, electrographic status epilepticus (ESE), spike detection, and routine-EEG abnormality classification (autoSCORE). It ships as closed, vendor-locked detectors inside proprietary review suites (Persyst, Natus NeuroWorks, Ceribell). IIIC classification (SPaRCNet), foundation models and LLM reporting are still research-only.

### Cited Findings
**Persyst (Persyst Development LLC)**
- Persyst 15 EEG Review and Analysis Software, 510(k) K222002, decision Dec 30, 2022. Seizure detection covers adults (≥18 y) and neonates (36–44 weeks conceptional age). It marks previously acquired sections of adult EEG that may correspond to electrographic seizures — [FDA K222002 PDF](https://www.accessdata.fda.gov/cdrh_docs/pdf22/K222002.pdf); [Innolitics summary](https://fda.innolitics.com/submissions/NE/subpart-b%E2%80%94neurological-diagnostic-devices/OMB/K222002)
- The K222002 labelling says notifications can lag seizure onset by up to several minutes. It also says they cannot be used as a substitute for real-time monitoring — [FDA K222002 PDF](https://www.accessdata.fda.gov/cdrh_docs/pdf22/K222002.pdf) (via search snippet)
- Later clearance K252160 (letter dated Oct 31, 2025) lists an ESE component indicated for the diagnosis of ESE, plus neonatal seizure detection, spike detection and sleep-state output — [FDA K252160 PDF](https://www.accessdata.fda.gov/cdrh_docs/pdf25/K252160.pdf) (via search snippet)
- Persyst 15 marketing: the neonatal seizure detector "leverages deep learning and AI" and runs on reduced arrays down to 3 electrodes. Output surfaces include configurable scalp/intracranial trend panels, "vsBaseline" trends over hours or days, Spike Review that clusters spikes by electrode of maximal amplitude (with average propagation maps), and an ESI/MRI viewer. "Persyst Prime" delivers AI detector updates with releases. The page makes no regulatory statements and does not describe accept/reject workflow — [Persyst 15 page](https://www.persyst.com/persyst-p15/)

**Natus / Holberg autoSCORE**
- autoSCORE V2.0.0 (Holberg EEG AS), 510(k) K243743, submitted Dec 4, 2024, decision Apr 9, 2025, product code OMB. It marks potential spikes and classifies abnormalities (focal or generalized, epileptiform or non-epileptiform) in scalp EEG, giving a probability per abnormality type. It is software-only and its annotations are shown in compatible review software. The labelling says it supports clinical judgment "without replacing" it. Validation compared it with encevis and autoSCORE V1.4 — [K243743 summary (radaislice)](https://radaislice.com/fda/K243743?from=legacy)
- Natus says autoSCORE is cleared for an expanded indication covering routine, LTM and ambulatory EEG. Natus fully acquired Holberg EEG, and autoSCORE is available only with Natus NeuroWorks — [MarketScreener/Natus release](https://www.marketscreener.com/news/natus-medical-incorporated-expands-availability-to-expert-level-review-of-eeg-with-global-launch-of-ce7e5fdbdc8cf620); [Medical Device Network](https://www.medicaldevice-network.com/news/natus-fully-acquires-holberg-eeg/); [Natus case study](https://natus.com/insights/transforming-care-abbott-northwestern-autoscore-ai/)

**Natus BrainWatch**
- 510(k) clearance for the ESE diagnostic indication in the BrainWatch point-of-care EEG, announced Dec 3, 2025. It uses on-device Persyst 15 algorithms for seizure detection, seizure burden and ESE identification. This shows Persyst detectors are licensed into third-party hardware — [PR Newswire](https://www.prnewswire.com/news-releases/natus-announces-fda-510k-clearance-for-electrographic-status-epilepticus-diagnostic-indication-in-brainwatch-point-of-care-eeg-solution-302631532.html); [Xtalks](https://xtalks.com/fda-clears-natus-brainwatch-for-bedside-detection-of-electrographic-status-epilepticus-4541/)

**Ceribell Clarity**
- Clarity was extended to ages ≥1 year in April 2025 (it was previously ≥18 y only). It was extended to pre-term neonates on Nov 24, 2025 (K252070, >700 patients' EEG). Ceribell's claim to be the "first and only" AI point-of-care EEG from neonates to adults is a company claim — [GlobeNewswire](https://www.globenewswire.com/news-release/2025/11/24/3193418/0/en/Ceribell-Receives-FDA-510-k-Clearance-for-Use-of-Clarity-Algorithm-for-Neonates.html); [MedTech Dive](https://www.medtechdive.com/news/ceribell-clearance-seizure-detection-neonates/806376/); [HIT Consultant](https://hitconsultant.net/2025/11/25/ceribell-receives-fda-clearance-for-clarity-ai/)
- Clarity UI: continuous monitoring with a seizure-burden display — [Ceribell product page](https://ceribell.com/product/point-of-care-eeg/). A review defines seizure burden as the % of 10-s epochs with ictal activity across channels over the prior 5 minutes. It notes limited spatial coverage and reported false positives — [PMC12941532](https://pmc.ncbi.nlm.nih.gov/articles/PMC12941532/)
- Sources disagree on scope. One trade article says Clarity has ESE diagnostic clearance. Ceribell's company page states the narrower "suspected seizure activity" — [Clinical Trials Arena](https://www.clinicaltrialsarena.com/news/ceribells-ai-eeg-system-reduces-stay-in-icu-study-finds/); [Ceribell company](https://ceribell.com/about-us/company/)

**Other cleared or adjacent products (2025–2026)**
- EnsoData (EnsoSleep): FDA-cleared AI sleep scoring (first cleared 2017, later 510(k)s incl. pulse-oximetry-based sleep diagnosis and pediatric scoring). This is a PSG/sleep product, not a general EEG review tool — [MobiHealthNews](https://www.mobihealthnews.com/news/ensodata-receives-fda-clearance-sleep-analysis-software); [Sleep Review](https://sleepreviewmag.com/sleep-diagnostics/connected-care/ai-machine-learning/ensosleep-fda-clearance-total-sleep-time-for-hsats-pediatric-scoring/)
- NeuroPace "ECoG Assistant" announced as FDA cleared/approved, described as an AI-driven epilepsy tool for intracranial (RNS) ECoG. The source is an aggregator — [pulse.bot](https://www.pulse.bot/healthtech/news/neuropace-secures-fda-clearance-for-ecog-assistant-first-aidriven-epilepsy-tool-a6ca9e46-7f84-4e64-9aae-a2fa9d0b5d4f/)
- VoxNeuro: 510(k) for EEG/ERP cognitive-function analysis software in adults 18–70 (HospiMedica, Jul 2026) — [HospiMedica](https://mobile.hospimedica.com/critical-care/articles/294812258/fda-clears-software-for-objective-assessment-of-cognitive-function.amp.html)
- Naox Link in-ear EEG: 510(k), Jan 2026 (hardware; no AI detail seen) — [BioWorld](https://www.bioworld.com/articles/727574-naox-secures-fda-clearance-for-eeg-earbuds)

**Research-only**
- SPaRCNet: a deep network for IIIC classification (seizure, LPD, GPD, LRDA, GRDA, other) on scalp EEG. It is reported to match or exceed most of 20 fellowship-trained neurophysiologists. No commercial or FDA product was found — [ResearchGate paper listing](https://www.researchgate.net/publication/389550751_The_future_of_EEG_education_in_the_era_of_artificial_intelligence) (secondary mention)
- A 2026 systematic review says evidence-backed LLM uses in clinical EEG are mainly high-level report generation and workflow help. It says autonomous diagnosis lacks rigorous EEG-specific evidence — [PMC13710140](https://pmc.ncbi.nlm.nih.gov/articles/PMC13710140)

### Inferences
- Cleared products cluster into 4 indications: seizure detection/burden, ESE, spike detection and routine-EEG normal/abnormal classification. Each is a fixed, vendor-validated detector. None lets the user load their own model.
- Distribution is consolidating. Natus now owns autoSCORE and embeds Persyst in BrainWatch. AI is sold as a locked add-on to a proprietary review suite, not as an open plugin.
- Every clearance is "adjunct to clinician review". This sets the UX baseline: the AI marks and the human decides.

### Gaps
- encevis (AIT Austrian Institute of Technology): no 510(k) number or current US status found this session (it is named only as a comparator in K243743).
- Neuronostics (BioEP): no FDA or CE status found. The search returned nothing relevant.
- Whether Persyst 15 or any cleared product includes IIIC (LPD/GPD/LRDA) classification: not confirmed.
- Exact Ceribell April 2025 K-number and ESE indication status: unresolved because sources conflict.

## Which pretrained EEG foundation models have open weights + permissive licences, what inputs, what tasks, and which are ONNX-exportable?

### Takeaway
Many EEG foundation models (FMs) now have public code and weights: LaBraM, CBraMod, BIOT, EEGPT, BENDR, NeuroGPT, BrainOmni, LUNA, EEGMamba, REVE (gated) and others. Braindecode (2.0.0, Nov 2, 2026) has become the de-facto loader, with `from_pretrained` from the Hugging Face Hub. Licences and ONNX export were not verified in this session. No FM wins every benchmark, and one 2026 negative-control study finds classical features beat FMs on a clinical task.

### Cited Findings
**Models and inputs**
- REVE: NeurIPS 2025. Pretrained on >60,000 h from 92 datasets and 25,000 subjects. Input is (batch, channels, time) at 200 Hz plus electrode names mapped to 3D positions (4D positional encoding, so it accepts arbitrary montages and lengths). Sizes are REVE-Base and REVE-L. Weights are on HF (`brain-bzh/reve-base`, `brain-bzh/reve-positions`). Code and the open pretraining subset were released Mar 2026. The page gives no model licence (the site itself is CC BY-SA 4.0). Evaluated on TUAB, TUEV, PhysioNetMI, BCI-IV-2a, FACED, ISRUC, Mumtaz, MAT, BCI-2020-3 and HMC — [REVE project page](https://brain-bzh.github.io/reve/)
- REVE weights are gated. Users must register and accept data-usage terms on HF before download — [Braindecode REVE docs](https://braindecode.org/stable/generated/braindecode.models.REVE.html)
- LaBraM: about 2,500 h from about 20 datasets, a codebook neural tokenizer, and support for 137 channels. CBraMod: >9,000 h of cleaned TUH EEG, about 4M params, criss-cross attention for arbitrary channel layouts. EEGPT: 246 h from 5 datasets, about 25M params, 58 channels. BIOT: pretrained on 6 EEG datasets, about 3.2M params, fixed-length segment tokens — [CBraMod paper (arXiv 2412.07236)](https://arxiv.org/pdf/2412.07236) and benchmark papers in the same search ([EEG-FM-Bench arXiv 2508.17742](https://arxiv.org/pdf/2508.17742))
- Upstream repos benchmarked (code public 2026-06-15; NSR paper online 2026-08-03): LaBraM, BENDR, NeuroGPT, BrainOmni (Tiny/Base), LUNA (Base/Large/Huge, pulp-bio BioFoundation), EEGMamba, SingLEM, TFM-Tokenizer, CBraMod, EEGPT, BIOT (1D/2D/6D) and MIRepNet. The page has no per-model licence or input specs — [EEG-FM-Benchmark GitHub](https://github.com/Dingkun0817/EEG-FM-Benchmark); [EEG-FM-Compass, National Science Review](https://academic.oup.com/nsr/advance-article/doi/10.1093/nsr/nwag466/8750569)
- One search summary says LaBraM, EEGMamba and CBraMod weights are public "under their respective licences", and REVE is gated — [OmniEEG-Bench arXiv 2606.00815](https://arxiv.org/html/2606.00815v1)

**Braindecode as the model hub**
- Every Braindecode model implements `from_pretrained` / `push_to_hub`. Checkpoints are safetensors plus a JSON config. HF-hosted FMs include CBraMod, CodeBrain, REVE and NeuroRVQ (`braindecode/neurorvq-eeg-pretrained`; the classification head is not pretrained and must be fine-tuned) — [Braindecode CBraMod docs](https://braindecode.org/dev/generated/braindecode.models.CBraMod.html); [HF NeuroRVQ](https://huggingface.co/braindecode/neurorvq-eeg-pretrained)
- 1.8.x added DIVER1, MIRepNet, EEGDINO and MVPFormer. 2.0.0 (dated 2026-11-02, breaks compatibility with 1.8.1) added Guetschel2026 (encoder for 58 MAE/JEPA checkpoints), DuIN (`braindecode/duin-pretrained`) and ZUNA 1.1 (`braindecode/ZUNA`). 2.1.0dev adds MEG/ECoG models (BBL, MEGGPT, MEGXL, CORTEG). `from_pretrained()` now shows the model card's licence, base model and training datasets. The changelog does not mention ONNX — [Braindecode what's new](https://braindecode.org/dev/whats_new.html)

**Benchmarks (no single winner)**
- OmniEEG-Bench (10 models): BrainOmni has the best average rank, then CBraMod and REVE (cross-subject). Full fine-tune top 3: CBraMod, LaBraM, FEMBA. Linear probe top 3: CBraMod, REVE, BrainOmni — [OmniEEG-Bench](https://arxiv.org/html/2606.00815v1)
- Negative-control preprint: on 19-ch CAUEEG dementia, classical features scored 0.734 macro-AUROC vs BIOT 0.699, CBraMod 0.669 and REVE 0.568. It argues FMs encode dataset identity — [arXiv 2607.24519](https://arxiv.org/html/2607.24519v2)

### Inferences
- FMs are backbones, not drop-in detectors. Most need a task head fine-tuned per dataset (stated explicitly for NeuroRVQ). For a viewer, the shippable unit is "FM + fine-tuned head for a named task" (e.g., TUAB abnormal, TUEV events, sleep stages, CHB-MIT seizure), not the raw FM.
- Input contracts vary: a fixed 200 Hz rate (REVE; per the CBraMod/LaBraM lineage, likely TUH-style 200 Hz resample, unverified), named-electrode or 3D-position inputs (REVE, LaBraM, CBraMod) and fixed channel sets (BIOT, EEGPT). A model-runner needs a per-model manifest: channels/positions, rate, window, normalisation and output classes.
- Braindecode's HF model cards (licence, datasets, base_model fields) are the closest thing to a standard EEG model-card format. An ONNX zoo would have to be built on top of it.

### Gaps
- Per-model licences (LaBraM, CBraMod, BIOT, EEGPT, BENDR, NeuroGPT, LUNA, FEMBA, REVE weights terms): not verified this session. Each repo LICENSE and HF card must be checked. Do not assume MIT.
- ONNX export: no public ONNX EEG model zoo and no Braindecode ONNX support were found. Exportability per model (custom attention, FFT/STFT tokenizers, codebooks) is unverified.
- Not covered this session: NeuroLM, SleepFM, Brant, FEMBA (beyond the benchmark rank), CELM weights, or other 2026 FMs (e.g., CSBrain, BrainOmni details).
- Window lengths per model: not captured.

## Is there any viewer that lets a user drop in an arbitrary pretrained model and see predictions over the recording? (Whitespace check)

### Takeaway
Only academic Python prototypes do this: EPViz (load a PyTorch model and overlay channel-wise and time-varying predictions) and Robin's Viewer (browser, artifact model, predictions plotted under traces). No commercial or polished native viewer was found that runs arbitrary user models. The gap appears real but was not exhaustively checked.

### Cited Findings
- EPViz: an open-source PyQt + MNE viewer. It loads a PyTorch model, runs it on the EEG, overlays channel-wise and time-varying predictions on the traces, and draws topomaps of per-channel predictions. In-tool training was listed as future work — [EPViz, PMC9970073](https://pmc.ncbi.nlm.nih.gov/articles/PMC9970073/)
- Robin's Viewer: MIT-licensed, built on Plotly/Dash/MNE in the browser. It bundles a proof-of-concept artifact-detection DL model. Predictions are plotted below the EEG channels and can be recalculated from the menu — [Robin's Viewer, PMC9951202](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9951202/); [bioRxiv](https://www.biorxiv.org/content/10.1101/2022.08.07.503090v1.full)
- EEG-to-Report (2026): a browser annotation framework with a CNN ensemble and an LLM auto-report draft for neurologist review. It was pilot-tested only — [arXiv 2608.26153](https://arxiv.org/html/2608.26153v1)
- Commercial detectors are vendor-locked. autoSCORE runs only with NeuroWorks, and Persyst ships its own detectors updated via "Persyst Prime" — [Medical Device Network](https://www.medicaldevice-network.com/news/natus-fully-acquires-holberg-eeg/); [Persyst 15](https://www.persyst.com/persyst-p15/)

### Inferences
- The whitespace is a fast native viewer with a declarative model manifest. It would load ONNX models (or Braindecode exports), auto-resample and remap the montage to the model's contract, and show per-window probabilities as a trend lane and as annotations. Prototypes exist (EPViz 2022/23, RV 2022), but they are Python/Qt or browser tools and appear unmaintained relative to the 2025–26 FM wave (maintenance status unverified).

### Gaps
- Did not check MNE-Python browser plugins, EDFbrowser, Brainstorm, EEGLAB plugins, NeuroKit, or recent (2025–26) GitHub projects for model-runner features.
- EPViz and Robin's Viewer current maintenance/last-commit dates: not checked.

## What are the expected UX conventions for AI output in review?

### Takeaway
From the shipped products: time-aligned trend panels (seizure probability or burden over hours, vsBaseline), per-event marks and annotations shown inside the review software, per-class probabilities (autoSCORE), clustering of detections for batch review (Persyst Spike Review), explicit "adjunct, not replacement" framing, and stated latency. Research tools add confidence scores plus a rationale (ICVision). Accept/reject workflows and audit trails were not documented in any source read.

### Cited Findings
- Persyst: configurable trend panels, vsBaseline trends over hours or days, a neonatal-optimised trend panel, and Spike Review that clusters detections by max electrode with average maps and overlaid waveforms — [Persyst 15](https://www.persyst.com/persyst-p15/)
- autoSCORE: marks abnormal segments with a probability per abnormality type. Annotations are shown in the host review software for clinician review — [K243743](https://radaislice.com/fda/K243743?from=legacy)
- Ceribell: a seizure-burden indicator (% ictal 10-s epochs over the last 5 min) at the bedside — [PMC12941532](https://pmc.ncbi.nlm.nih.gov/articles/PMC12941532/); [Ceribell](https://ceribell.com/product/point-of-care-eeg/)
- Labelled latency caveat: Persyst notifications can lag by minutes and are not a real-time monitoring substitute — [K222002](https://www.accessdata.fda.gov/cdrh_docs/pdf22/K222002.pdf)
- Explainability via LLM: ICVision (AutocleanEEG, Nov 2025) classifies ICA components from their standard plots with a multimodal LLM. It returns label + confidence + written rationale, with κ = 0.677 vs expert consensus on 3,168 ICs from 124 datasets (better than MNE ICLabel per the authors) — [arXiv 2512.00194](https://arxiv.org/html/2512.00194v1)
- Prediction lanes under traces with recompute-on-demand (Robin's Viewer). Prediction overlay on traces plus prediction topomaps (EPViz) — [PMC9951202](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9951202/); [PMC9970073](https://pmc.ncbi.nlm.nih.gov/articles/PMC9970073/)
- LLM reports are positioned as drafts for neurologist review (EEG-to-Report, CELM) — [arXiv 2608.26153](https://arxiv.org/html/2608.26153v1); [CELM arXiv 2601.22197](https://arxiv.org/html/2601.22197v2)

### Inferences
- A credible baseline is: (1) a probability/burden trend lane aligned to the timeline, (2) thresholded detections turned into annotations that are visibly marked as machine-generated, (3) per-detection accept/reject that converts to human annotations, (4) clustering or "next detection" navigation, and (5) model identity/version shown with every output. Items (3)–(5) are inferred best practice, not documented in sources read.
- Artifact handling: ICLabel remains the reference. A 2026 study found ICA + ICLabel/MARA rejection did not improve deep decoding on 3 BCI tasks, so automatic artifact labelling matters more for human review than as a model preprocessing step — [arXiv 2605.06018 (via search)](https://arxiv.org/abs/2605.06018)

### Gaps
- Accept/reject UI, audit trails and uncertainty display in Persyst/autoSCORE/encevis: no primary documentation found (manuals are not public in sources read).
- Explainability/saliency in shipped EEG products: none found. The research survey [arXiv 2304.10755](https://arxiv.org/pdf/2304.10755) exists but was not read.
- Active-learning / human-in-the-loop labelling tools for EEG: not researched within budget.
- LLM reporting frontier: CELM (arXiv 2601.22197) is described as the first clinical EEG-to-language FM for long recordings producing multi-section reports. Weights/licence were not checked. BrainBench (arXiv 2608.04156) benchmarks LLM EEG understanding and was not read.
