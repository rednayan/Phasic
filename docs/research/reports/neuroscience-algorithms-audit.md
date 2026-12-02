# Neuroscience & BCI Algorithms Audit: 20 Candidates for Phasic

**Audit Date:** 2026-12-01  
**Scope:** Systematic literature, citation, benchmark, and repository audit spanning classic gold-standard electrophysiology algorithms (1982–2015), modern production workhorses (2016–2022), and recent breakthroughs (2023–2026).  
**Target Platform:** **Phasic** (Apache-2.0 native Rust desktop + `phasic-core` WASM engine, pure-Rust LSL via `labstream`, ONNX Runtime inference via `ort`).

---

## 1. Executive Summary & Phasic Baseline Reconciliation

Phasic already implements a strong core DSP and preprocessing stack:
- **Already in Phasic (excluded from the 20 slots to avoid duplication):** Zero-phase & causal Butterworth SOS IIR filters + biquad notch (`crates/phasic-core/src/dsp/filter.rs`), CAR/bipolar/10–20 montages (`montage/mod.rs`), polyphase Kaiser resampling (`dsp/resample.rs`), z-score & robust IQR normalization (`dsp/normalize.rs`), 4-criterion bad-channel detection + **Perrin (1989) spherical-spline interpolation** (`src/interp/`), **symmetric FastICA** (`src/ica/fastica.rs`), **offline & live ASR** (`src/asr/`), **Welch PSD & STFT spectrogram** (`dsp/spectrum.rs`, `app/spectrogram_view.rs`), **ERP averaging & GFP** (`dsp/epoch.rs`), and manifest-driven ONNX inference (`src/infer/`, validated with SleepFM and BIOT CHB-MIT).

The 20 algorithms below are selected to **fill Phasic's highest-value missing pillars** (automated IC labeling, non-notch line-noise removal, epoch rejection, reference-free CSD, clinical time-frequency, $1/f$ spectral parameterization, connectivity, source localization, nonparametric stats) and to equip Phasic with a **complete, empirically benchmarked Online/BCI engine** (from calibration-free linear algebra to 2025–2026 topology-agnostic foundation models).

```mermaid
flowchart TB
  subgraph PHASIC["Phasic Dual Execution Architecture"]
    RUST["Pure Rust Engine (phasic-core / src/)<br/>Zero Python, Native + WASM, Apache-2.0"]
    ONNX["ONNX Inference Engine (ort + manifest)<br/>License-isolated 'Get models' installer"]
  end

  subgraph OFF["10 Offline Neuroscience Candidates"]
    O1["OFF-1: ICLabel (Auto IC Labels)"]
    O2["OFF-2: ZapLine-plus (DSS Line Noise)"]
    O3["OFF-3: Autoreject (Epoch Repair)"]
    O4["OFF-4: Surface Laplacian / CSD"]
    O5["OFF-5: Multitaper DPSS PSD/TF"]
    O6["OFF-6: Superlets (Burst TF)"]
    O7["OFF-7: FOOOF / specparam (1/f)"]
    O8["OFF-8: Debiased wPLI & iCoh"]
    O9["OFF-9: sLORETA / eLORETA"]
    O10["OFF-10: Cluster Permutation Test"]
  end

  subgraph BCI["10 Online / BCI Candidates"]
    B1["BCI-1: Riemannian MDM & TSM"]
    B2["BCI-2: FBCSP (Motor Imagery)"]
    B3["BCI-3: xDAWN (P300 / ERP)"]
    B4["BCI-4: FBCCA & TRCA / TDCA (SSVEP)"]
    B5["BCI-5: rASR & ORICA (Live Clean)"]
    B6["BCI-6: Euclidean Alignment & RPA"]
    B7["BCI-7: ecHT (Real-Time Phase)"]
    B8["BCI-8: EEGNet / ATCNet / Conformer"]
    B9["BCI-9: SPDDSMBN & T-TIME (Online TTA)"]
    B10["BCI-10: LUNA / REVE / CBraMod / LaBraM"]
  end

  O2 & O3 & O4 & O5 & O6 & O7 & O8 & O9 & O10 --> RUST
  O1 --> ONNX
  B1 & B2 & B3 & B4 & B5 & B6 & B7 --> RUST
  B8 & B9 & B10 --> ONNX
```

---

## 1.5. Clean Split: Deterministic (Pure Rust, No ONNX) vs. Neural Networks (ONNX / `ort`)

Out of the 20 audited algorithms, **16 require zero ONNX and zero neural network weights** (100% pure Rust / Apache-2.0 / offline & WASM-capable), and **4 are neural networks** that belong behind Phasic's `--features onnx` manifest runner (`src/infer/` + "Get models").

### A. Pure Deterministic & Classical Algorithms — **NO ONNX** (16 / 20)

| Bucket | Offline (9) | Online / BCI (7) | Runtime Characteristics |
|---|---|---|---|
| **Pure Deterministic DSP & Linear Algebra** *(12 — zero training, zero weights)* | **OFF-2** ZapLine / ZapLine-plus<br>**OFF-4** CSD / Surface Laplacian<br>**OFF-5** Multitaper DPSS<br>**OFF-6** Superlets (SLT/ASLT)<br>**OFF-7** FOOOF / `specparam`<br>**OFF-8** Debiased wPLI & iCoh<br>**OFF-9** sLORETA / eLORETA *(core linear inverse)* | **BCI-3** xDAWN Spatial Filtering<br>**BCI-4** FBCCA & TRCA / TDCA<br>**BCI-5** rASR & ORICA<br>**BCI-6** Euclidean Alignment (EA) & RPA<br>**BCI-7** ecHT / c-ecHT Phase Tracking | 100% deterministic math (FFT, biquads, LU, QR/SVD, eigendecomp, nonlinear least squares). Compiles into `phasic-core` (native + WASM), zero external model files. |
| **Classical Statistics / Linear ML** *(4 — fitted on-the-fly in Rust, zero NN weights)* | **OFF-3** Autoreject *(CV grid search)*<br>**OFF-10** Cluster Permutation Test *(Monte Carlo)* | **BCI-1** Riemannian MDM & TSM (+ LR/ElasticNet/LDA)<br>**BCI-2** FBCSP (+ MIBIF + LDA/SVM) | Deterministic with fixed RNG seed; convex/closed-form fitting runs in milliseconds directly in Rust. Zero ONNX, zero model downloads. |

*(Honorable mentions: **Picard ICA**, **PREP RANSAC**, and **Unfold** are also 100% Pure Rust / No ONNX. **YASA**'s spindle/slow-wave detectors are pure deterministic DSP; only its LightGBM sleep stager would use ONNX.)*

### B. Neural Networks — **USE ONNX (`ort` + Model Weights)** (4 / 20, + 1 Optional Companion)

| ID | Algorithm / Family | Neural Net Type | ONNX Runtime (`ort`) Notes |
|---|---|---|---|
| **OFF-1** | **ICLabel** | Multi-branch CNN (semi-supervised GAN trained) | Pure Rust builds the 3 feature tensors (32×32 topomap, PSD, autocorr); tiny ONNX graph runs inference (`mne-icalabel` already distributes ONNX). |
| **BCI-8** | **EEGNet, ShallowFBCSPNet, ATCNet, EEG Conformer** | Compact CNNs & Conv-Transformers (2.5k–150k params) | Static forward-pass ONNX export from PyTorch/`braindecode`; 1–5 ms CPU inference. |
| **BCI-9** | **SPDDSMBN (TSMNet) & T-TIME** | Geometric CNN / Ensemble + Online Test-Time Adaptation | **Important `ort` caveat:** Standard `ort` is forward-pass-only (frozen weights). Run **SPDDSMBN**'s running Riemannian alignment in Rust before ONNX (or pass running stats as explicit ONNX state I/O). For **T-TIME**, keep the ONNX feature backbone frozen and run the online entropy-minimization gradient step only on the final linear head in Rust. |
| **BCI-10** | **LaBraM, CBraMod, LUNA, REVE** | Foundation Transformers / MAEs / VQ Tokenizers | Static ONNX encoder via "Get models" (license-isolated); fit a lightweight deterministic prototype / Ridge / LDA head in Rust for one-shot/few-shot BCI. |
| *(Optional)* | **ConvDip / ESINet** *(companion to OFF-9)* | CNN / LSTM source imaging | Only needed if adding ML-based source imaging alongside deterministic sLORETA/eLORETA. |

### C. Unified 20-Algorithm Execution & Portability Matrix

| ID | Algorithm | Mode | Type | Uses ONNX? | WASM-Safe? | Recipe-Portable? | Live-LSL Safe? | Primary Reuse Kernel |
|---|---|---|---|---|---|---|---|---|
| **OFF-1** | **ICLabel** | Offline | Neural Net (CNN) | **Yes** | No (`ort`) | **Yes** *(unblocks ICA!)* | No | `src/infer/` + `src/ica/` |
| **OFF-2** | **ZapLine / ZapLine-plus** | Offline | Deterministic DSP | No | Yes | Yes | No *(block DSS)* | `linalg::gevd` |
| **OFF-3** | **Autoreject** | Offline | Classical CV Stats | No | Yes | Yes *(epoch stage)* | No | `interp/spline.rs` |
| **OFF-4** | **CSD / Surface Laplacian** | Offline + Live | Deterministic DSP | No | Yes | Yes | **Yes** *(static linear)* | `interp/spline.rs` (`h_kernel`) |
| **OFF-5** | **Multitaper DPSS** | Offline + Live | Deterministic DSP | No | Yes | N/A *(analysis)* | **Yes** *(windowed)* | `rustfft` + tridiag eigen |
| **OFF-6** | **Superlets (SLT/ASLT)** | Offline | Deterministic DSP | No | Yes | N/A *(analysis)* | No *(windowed offline)* | `rustfft` + Morlet bank |
| **OFF-7** | **FOOOF / `specparam`** | Offline | Deterministic Opt | No | Yes | N/A *(analysis)* | Optional *(on live PSD)* | Existing `Psd` + LM solver |
| **OFF-8** | **Debiased wPLI & iCoh** | Offline | Deterministic DSP | No | Yes | N/A *(analysis)* | Windowed *(batch epochs)* | `rustfft` cross-spectra |
| **OFF-9** | **sLORETA / eLORETA** | Offline *(+ live proj)* | Deterministic Linalg | No *(ConvDip=Yes)* | Partial *(mesh)* | N/A *(analysis)* | **Yes** *(once `T` built)* | `linalg` + `topo3d_wgpu` |
| **OFF-10** | **Cluster Permutation** | Offline | Classical Nonparam | No | Yes *(slow)* | N/A *(stats)* | No | `rayon` + adjacency BFS |
| **BCI-1** | **Riemannian MDM & TSM** | Online + Offline | Classical Linear ML | No | Yes | Yes *(fitted head)* | **Yes** (<2 ms) | `linalg::spd` (Karcher/logm) |
| **BCI-2** | **FBCSP** | Online + Offline | Classical Linear ML | No | Yes | Yes *(fitted head)* | **Yes** (<1 ms) | Causal SOS + `linalg::gevd` |
| **BCI-3** | **xDAWN (+ RG)** | Online + Offline | Deterministic Linalg | No | Yes | Yes *(fitted head)* | **Yes** (<1 ms) | `linalg::gevd` + `linalg::spd` |
| **BCI-4** | **FBCCA & TRCA / TDCA** | Online + Offline | Deterministic Linalg | No | Yes | Yes | **Yes** (1–3 ms; FBCCA zero-cal) | Causal SOS + QR/SVD CCA |
| **BCI-5** | **rASR & ORICA** | Online + Offline | Deterministic Adaptive | No | Yes | Yes *(rASR)* | **Yes** (2–10 ms) | `src/asr/` + `linalg::spd` |
| **BCI-6** | **Euclidean Alignment & RPA** | Online + Offline | Deterministic Linalg | No | Yes | Yes | **Yes** (<1 ms; zero-cal EA) | `linalg::spd` (`inv_sqrt`) |
| **BCI-7** | **ecHT / c-ecHT** | Online + Offline | Deterministic DSP | No | Yes | N/A *(tracker)* | **Yes** (<1 ms) | `rustfft` + causal freq filter |
| **BCI-8** | **EEGNet / ATCNet / Conformer** | Online + Offline | Neural Net (CNN/Attn) | **Yes** | No (`ort`) | Yes *(model ref)* | **Yes** (1–5 ms CPU) | `src/infer/` (`ort`) |
| **BCI-9** | **SPDDSMBN & T-TIME** | Online | Hybrid NN + TTA | **Yes** *(frozen + head)* | No (`ort`) | Partial | **Yes** (2–10 ms) | `linalg::spd` + `src/infer/` |
| **BCI-10** | **LaBraM / CBraMod / LUNA / REVE** | Offline + Online | Foundation NN | **Yes** | No (`ort`) | Yes *(model ref)* | Windowed (10–50 ms) | `src/infer/` + `Electrode.pos3` |

---

## 2. Part I — 10 Offline Neuroscience Algorithms

### Summary Comparison Table (Offline)

| ID | Algorithm | Era / Tier | Primary Paper | Reference Repo & License | Engine Fit | Phasic Gap Closed |
|---|---|---|---|---|---|---|
| **OFF-1** | **ICLabel** | Modern Standard (2019–2022) | Pion-Tonachini et al., *NeuroImage* 2019 | `mne-tools/mne-icalabel` (BSD-3 code; SCCN weights) | ONNX (`ort`) + Rust features | Unblocks ICA inside automated `Recipe` & BIDS batch |
| **OFF-2** | **ZapLine / ZapLine-plus** | Modern Standard (2020–2022) | de Cheveigné, *NeuroImage* 2020; Klug & Kloosterman, *HBM* 2022 | `MariusKlug/zapline-plus` (CC BY 4.0) | Pure Rust (`phasic-core`) | Distortion-free 50/60 Hz removal without notch ringing |
| **OFF-3** | **Autoreject** | Modern Standard (2017) | Jas et al., *NeuroImage* 2017 | `autoreject/autoreject` (BSD-3) | Pure Rust (reuses `interp/spline.rs`) | Automated epoch rejection & per-trial channel repair |
| **OFF-4** | **Current Source Density (CSD)** | Classic Gold Standard (1989 / 2006) | Perrin et al., *Electroenceph. Clin. Neurophysiol.* 1989; Kayser & Tenke, *Clin. Neurophysiol.* 2006 | MNE `compute_current_source_density` (BSD-3) | Pure Rust (reuses `interp/spline.rs`) | Reference-free spatial sharpening for traces, ERPs, topomaps |
| **OFF-5** | **Multitaper Spectral Estimation (DPSS)** | Classic → Clinical Standard (1982 / 2017) | Thomson, *Proc. IEEE* 1982; Prerau et al., *Physiology* 2017 | `preraulab/multitaper_toolbox` (BSD-3, **has Rust impl**) | Pure Rust (`phasic-core/src/dsp`) | Clinical sleep/EEG low-variance spectrogram |
| **OFF-6** | **Superlets (Adaptive SLT)** | New & Upcoming (2021+) | Moca et al., *Nature Communications* 2021 | `TransylvanianInstituteOfNeuroscience/Superlets` (MIT) | Pure Rust (FFT + Morlet) | Super-resolution time-frequency for spindles, gamma, ripples |
| **OFF-7** | **FOOOF / `specparam`** | Modern Breakthrough (2020) | Donoghue et al., *Nature Neuroscience* 2020 | `fooof-tools/fooof` (Apache-2.0) | Pure Rust (runs on `Psd`) | Separates true oscillatory peaks from $1/f$ aperiodic background |
| **OFF-8** | **Debiased wPLI & Imaginary Coherence** | Classic Gold Standard (2004 / 2011) | Nolte et al., *Clin. Neurophysiol.* 2004; Vinck et al., *NeuroImage* 2011 | `mne-tools/mne-connectivity` (BSD-3) | Pure Rust (`phasic-core/src/dsp`) | Opens Functional Connectivity pillar (volume-conduction safe) |
| **OFF-9** | **sLORETA / eLORETA** *(+ ConvDip/ESINet)* | Classic Gold Standard (2002 / 2007) | Pascual-Marqui, *MFECP* 2002; *arXiv:0710.3341* 2007 | MNE-Python (BSD-3); `LukeTheHecker/esinet` (MIT) | Pure Rust + template leadfield | Opens 3D Cortical Source Localization pillar |
| **OFF-10** | **Cluster-Based Permutation Testing** | Classic Gold Standard (2007) | Maris & Oostenveld, *J. Neurosci. Methods* 2007 | MNE `mne.stats` (BSD-3); `fieldtrip/fieldtrip` (GPL-3) | Pure Rust (Rayon parallel) | Opens Statistics pillar (>10k citations; ERP/TF FWER control) |

---

### Detailed Audit Cards — Offline Algorithms

#### OFF-1. ICLabel — Automated Independent Component Classification
- **Tier:** Modern Production Standard (most widely adopted automated ICA classifier in EEG; >1,500 citations).
- **Papers:**
  - Pion-Tonachini, L., Kreutz-Delgado, K., & Makeig, S. (2019). *ICLabel: An automated electroencephalographic independent component classifier, dataset, and website.* **NeuroImage**, 198, 181–197.
  - Li, A., Feitelberg, J., Saini, A. P., Höchenberger, R., & Scheltienne, M. (2022). *MNE-ICALabel: Automatically annotating ICA components with ICLabel in Python.* **Journal of Open Source Software**, 7(76), 4484.
- **Established Repos & Authors:** Luca Pion-Tonachini & Scott Makeig (SCCN/UCSD, EEGLAB plugin); Adam Li & Mathieu Scheltienne (`mne-tools/mne-icalabel`, BSD-3-Clause, ships ONNX backend).
- **Algorithmic Core:** Extracts three lightweight descriptors per IC—(1) a 32×32 scalp topography grid, (2) a 1–100 Hz Welch PSD vector, and (3) an autocorrelation feature vector—and passes them through a compact multi-branch CNN trained via semi-supervised GANs on >200,000 crowdsourced ICs to output calibrated probabilities across 7 classes: *Brain, Muscle, Eye, Heart, Line Noise, Channel Noise, Other*.
- **Strengths & Caveats:** Eliminates subjective manual IC inspection; requires standard electrode coordinates (10-20/10-10) and ≥1 Hz high-pass filtered data (CAR referenced for optimal parity with EEGLAB training distribution).
- **Phasic Fit:** **Highest immediate ROI.** `src/recipe/mod.rs` explicitly notes ICA is excluded from portable batch recipes *"until an auto-classifier exists."* Phasic already computes per-IC topomaps and Welch spectra in `src/app/ica_view.rs`, and already embeds `ort` (ONNX Runtime) + a license-aware "Get models" installer—making ICLabel a drop-in ONNX model that unlocks fully automated BIDS batch ICA cleaning.

#### OFF-2. ZapLine & ZapLine-plus — Spatial-Spectral Line-Noise Removal
- **Tier:** Modern Production Standard (rapidly replacing notch filters in research pipelines).
- **Papers:**
  - de Cheveigné, A. (2020). *ZapLine: A simple and effective method to remove power line artifacts.* **NeuroImage**, 207, 116356.
  - Klug, M., & Kloosterman, N. A. (2022). *Zapline-plus: A Zapline extension for automatic and adaptive removal of frequency-specific noise artifacts in M/EEG.* **Human Brain Mapping**, 43(9), 2743–2758.
- **Established Repos & Authors:** Alain de Cheveigné (CNRS/ENS, NoiseTools); Marius Klug & Niels Kloosterman (`MariusKlug/zapline-plus`, CC BY 4.0; also ported to `meegkit` in Python, BSD-3).
- **Algorithmic Core:** Splits multichannel data into $X = X_{\text{smooth}} + X_{\text{residual}}$ via a moving-average comb filter tuned to $f_{\text{line}}$ (50/60 Hz + harmonics). Applies Denoising Source Separation (DSS / JD — a generalized eigendecomposition) to $X_{\text{residual}}$ to isolate the spatial components carrying line noise, projects out only those components, and recombines with $X_{\text{smooth}}$. *ZapLine-plus* adds automatic narrowband peak detection, adaptive segmentation for non-stationary noise, and automatic component-count selection.
- **Strengths & Caveats:** Preserves genuine neural signal power at 50/60 Hz (zero notch "hole" in the PSD and zero temporal filter ringing around ERPs); requires multichannel data (≥8–16 channels; degrades on 1–2 channels where a biquad notch remains necessary).
- **Phasic Fit:** Pure Rust in `phasic-core`. Reuses Phasic's existing symmetric eigendecomposition (`src/asr/linalg.rs` / `src/ica/fastica.rs`) and exposes a clean toggle in `FilterSpec` / `Recipe` alongside the existing biquad notch.

#### OFF-3. Autoreject — Automated Data-Driven Epoch Rejection & Local Repair
- **Tier:** Modern Production Standard (~900+ citations; standard companion to MNE-Python).
- **Paper:** Jas, M., Engemann, D. A., Bekhti, Y., Raimondo, F., & Gramfort, A. (2017). *Autoreject: Automated artifact rejection for MEG and EEG data.* **NeuroImage**, 159, 417–429.
- **Established Repos & Authors:** Mainak Jas, Denis Engemann, Alexandre Gramfort (`autoreject/autoreject`, BSD-3-Clause).
- **Algorithmic Core:** Replaces arbitrary hand-tuned peak-to-peak microvolt thresholds with $K$-fold cross-validated Bayesian optimization (or grid search) over two parameters: $\rho$ (max number of bad sensors allowed per epoch before dropping the epoch) and $\kappa$ (consensus fraction of bad sensors). Within each epoch, channels exceeding their learned per-sensor threshold are locally repaired via spherical-spline interpolation rather than discarding the whole trial.
- **Strengths & Caveats:** Recovers substantially more clean trials for ERP/TF analyses than global thresholding; computationally heavier on hundreds of epochs (easily parallelized across folds with `rayon`).
- **Phasic Fit:** Directly upgrades `src/dsp/epoch.rs` (which currently has no epoch rejection) and **reuses Phasic's existing Perrin spherical-spline solver (`src/interp/spline.rs`)** for per-epoch channel repair.

#### OFF-4. Current Source Density (CSD) / Surface Laplacian
- **Tier:** Classic Gold Standard (>3,000+ citations combined across Perrin 1989 and Kayser & Tenke 2006).
- **Papers:**
  - Perrin, F., Pernier, J., Bertrand, O., & Echallier, J. F. (1989). *Spherical splines for scalp potential and current density mapping.* **Electroencephalography and Clinical Neurophysiology**, 72(2), 184–187.
  - Kayser, J., & Tenke, C. E. (2006). *Principal components analysis of Laplacian waveforms as a generic method for identifying ERP generator patterns: I & II.* **Clinical Neurophysiology**, 117(2), 348–380.
- **Established Repos & Authors:** Jürgen Kayser & Craig Tenke (Columbia University CSD Toolbox); MNE-Python `mne.preprocessing.compute_current_source_density` (BSD-3-Clause).
- **Algorithmic Core:** Applies the analytical surface Laplacian ($\nabla^2_S$) to the spherical-spline potential expansion already solved in Perrin (1989), replacing the Legendre $g_m(\cos\theta)$ kernel with its closed-form second derivative $h_m(\cos\theta) = -\frac{1}{4\pi}\sum_{n=1}^{\infty}\frac{2n+1}{n^{m-1}(n+1)^{m-1}} P_n(\cos\theta)$. Because it is a linear spatial operator $L_{\text{CSD}}$, it transforms raw scalp potentials ($\mu\text{V}$) into reference-free radial current density ($\mu\text{V}/\text{m}^2$).
- **Strengths & Caveats:** Eliminates reference-electrode ambiguity and acts as a spatial high-pass filter that suppresses volume-conduction smearing; amplifies focal noise on very low-density montages (<19 channels) and suppresses deep/broad dipole generators.
- **Phasic Fit:** **Trivial engineering lift.** `src/interp/spline.rs` *already* computes the Perrin Legendre series and solves the bordered `[G + λI, T; T', 0]` system via `LuDecomp`! Because CSD is a static linear channel transform, it compiles straight into Phasic's existing `MontageChannel` representation—working identically across live view, offline traces, ERP, topomaps, and export with zero pipeline surgery.

#### OFF-5. Multitaper Spectral Estimation (DPSS / Slepian Sequences)
- **Tier:** Classic Foundation → Clinical Gold Standard (Thomson 1982: >6,000 citations; Prerau 2017: standard in sleep & anesthesia EEG).
- **Papers:**
  - Thomson, D. J. (1982). *Spectrum estimation and harmonic analysis.* **Proceedings of the IEEE**, 70(9), 1055–1096.
  - Prerau, M. J., Brown, R. E., Bianchi, M. T., Ellenbogen, J. M., & Purdon, P. L. (2017). *Sleep neurophysiological dynamics through the lens of multitaper spectral analysis.* **Physiology**, 32(1), 60–92.
- **Established Repos & Authors:** Michael Prerau & Patrick Purdon (Harvard/MGH, `preraulab/multitaper_toolbox`, BSD-3-Clause — **includes an official Rust implementation** alongside Python/MATLAB/R); MNE-Python `psd_array_multitaper`.
- **Algorithmic Core:** Multiplies each window by $K = \lfloor 2TW \rfloor - 1$ mutually orthogonal Discrete Prolate Spheroidal Sequences (DPSS / Slepian tapers, eigenvectors of a symmetric tridiagonal matrix) parameterized by time-half-bandwidth product $TW$, computes the FFT of each tapered copy, and averages (optionally with Thomson adaptive weights).
- **Strengths & Caveats:** Provably optimal bias-variance trade-off with dramatically cleaner frequency tracks (sleep spindles, slow oscillations, alpha shifts) than single-taper Hann Welch/STFT; cost scales linearly by $K$ (typically 3–5× a single FFT, still milliseconds in Rust).
- **Phasic Fit:** Direct upgrade to `crates/phasic-core/src/dsp/spectrum.rs` and `src/app/spectrogram_view.rs`—especially synergistic with Phasic's SleepFM / PSG suite. Having a BSD-3 Rust reference from Prerau Lab makes parity testing straightforward.

#### OFF-6. Superlets — Adaptive Time-Frequency Super-Resolution
- **Tier:** New & Upcoming Breakthrough (*Nature Communications* 2021; fast-growing adoption in oscillation/burst research, >300 citations and climbing).
- **Paper:** Moca, V. V., Bârzan, H., Nagy-Dăbâcan, A., & Mureșan, R. C. (2021). *Time-frequency super-resolution with superlets.* **Nature Communications**, 12, 337. DOI: `10.1038/s41467-020-20539-9`.
- **Established Repos & Authors:** Vasile Moca & Raul Mureșan (`TransylvanianInstituteOfNeuroscience/Superlets`, MIT License, MATLAB/Python/C++).
- **Algorithmic Core:** Combines a geometric set of $o$ complex Morlet wavelets with the same center frequency $f$ but progressively increasing cycle counts ($c_1, c_2, \dots, c_o$). Taking the **geometric mean** of their magnitudes ($\text{SLT} = \left(\prod_{i=1}^o |W_{f,c_i}(t)|\right)^{1/o}$) preserves the sharp temporal localization of short wavelets while enforcing the narrow frequency selectivity of long wavelets. Adaptive Superlets (ASLT) scale order $o$ with frequency.
- **Strengths & Caveats:** Resolves brief, closely spaced neural bursts (gamma packets, sleep spindles, ripples, mu bursts) where STFT smears in time and standard Morlet smears in frequency; produces magnitude/power super-resolution (not invertible for phase reconstruction).
- **Phasic Fit:** Pure Rust in `phasic-core` using existing `rustfft` convolution. Adding a `Welch / Multitaper / Morlet / Superlet` selector to `SpectrogramView` immediately puts Phasic ahead of almost every desktop EEG viewer on time-frequency quality.

#### OFF-7. FOOOF / `specparam` — Spectral Parameterization (Periodic vs. Aperiodic $1/f$)
- **Tier:** Modern Breakthrough (>2,500 citations since Dec 2020; transformed how neuroscience interprets band power).
- **Paper:** Donoghue, T., Haller, M., Peterson, E. J., Varma, P., Sebastian, P., Gao, R., Noto, T., Lara, A. H., Wallis, J. D., Knight, R. T., Shestyuk, A., & Voytek, B. (2020). *Parameterizing neural power spectra into periodic and aperiodic components.* **Nature Neuroscience**, 23(12), 1655–1665. DOI: `10.1038/s41593-020-00744-x`.
- **Established Repos & Authors:** Thomas Donoghue & Bradley Voytek (UCSD, `fooof-tools/fooof`, **Apache-2.0 License** — exact license match with Phasic!).
- **Algorithmic Core:** Models the log-power spectrum as $\log_{10} P(f) = L(f) + \sum_{n=1}^N G_n(f)$, where $L(f) = b - \log_{10}(k + f^\chi)$ is the aperiodic $1/f$ component (offset $b$, exponent $\chi$, optional knee $k$) and each $G_n(f)$ is a Gaussian peak (center frequency, height, bandwidth). Fits an initial robust aperiodic baseline, iteratively extracts residual Gaussian peaks via nonlinear least squares (Levenberg–Marquardt), removes peaks, refits the aperiodic background, and jointly refines the full model.
- **Strengths & Caveats:** Prevents classic misinterpretations where a shift in broadband $1/f$ slope (e.g., aging, arousal, anesthesia, E/I balance) masquerades as a change in theta/alpha/beta band power; requires reasonably smooth PSDs (Welch or Multitaper) and clean line-noise removal beforehand.
- **Phasic Fit:** **Superb, lightweight Rust fit.** Operates directly on the cached `Psd` structs in `SpectrumView` (only ~100–500 frequency bins per channel!). Renders an interactive overlaid aperiodic fit curve, extracted peak badges (CF / PW / BW), and scalp topomaps of $1/f$ exponent $\chi$ or flattened oscillatory power.

#### OFF-8. Debiased wPLI & Imaginary Coherence — Volume-Conduction-Robust Connectivity
- **Tier:** Classic Gold Standard (Vinck 2011: >1,800 citations; Nolte 2004: >2,500 citations).
- **Papers:**
  - Vinck, M., Oostenveld, R., van Wingerden, M., Battaglia, F., & Pennartz, C. M. A. (2011). *An improved index of phase-synchronization for electrophysiological data in the presence of volume-conduction, noise and sample-size bias.* **NeuroImage**, 55(4), 1548–1565. DOI: `10.1016/j.neuroimage.2011.01.055`.
  - Nolte, G., Bai, O., Wheaton, L., Mari, Z., Vorbach, S., & Hallett, M. (2004). *Identifying true brain interaction from EEG data using the imaginary part of coherency.* **Clinical Neurophysiology**, 115(10), 2292–2307.
- **Established Repos & Authors:** Martin Vinck, Robert Oostenveld, Guido Nolte; `mne-tools/mne-connectivity` (BSD-3-Clause); FieldTrip `ft_connectivityanalysis`.
- **Algorithmic Core:** Computes the cross-spectral density $S_{xy}(f) = X(f) Y^*(f)$ across epochs/segments via Welch or multitaper FFT. Because instantaneous volume conduction produces strictly real (zero-lag) cross-spectra, both metrics discard the real part and operate exclusively on $\Im\{S_{xy}(f)\}$:
  - **Imaginary Coherence:** $\text{iCoh}_{xy}(f) = \frac{|\Im\{E[S_{xy}(f)]\}|}{\sqrt{E[|X(f)|^2]E[|Y(f)|^2]}}$.
  - **wPLI / Debiased $\text{wPLI}^2$:** Weights phase-lag signs by $|\Im\{S_{xy}\}|$ so small noise perturbations near $0$ or $\pi$ cannot flip connectivity; the debiased squared estimator removes upward finite-sample bias across varying epoch counts.
- **Strengths & Caveats:** Immune to spurious zero-lag sensor mixing (unlike raw Coherence or PLV); blind to true zero-lag physiological synchrony and requires multiple segments/epochs to estimate reliably.
- **Phasic Fit:** Pure Rust in `phasic-core/src/dsp/` reusing `rustfft` + epoch windows, feeding a new **Connectivity Pane** (channel×channel matrix + 2D/3D scalp connectome arcs over Phasic's existing `topo3d_wgpu` head!).

#### OFF-9. sLORETA & eLORETA (+ Deep ESI Companion: ConvDip / ESINet)
- **Tier:** Classic Gold Standard (sLORETA 2002: >4,500 citations) + Modern ML Companion (2021).
- **Papers:**
  - Pascual-Marqui, R. D. (2002). *Standardized low-resolution brain electromagnetic tomography (sLORETA): technical details.* **Methods and Findings in Experimental and Clinical Pharmacology**, 24(Suppl D), 5–12.
  - Pascual-Marqui, R. D. (2007). *Discrete, 3D distributed linear imaging methods of electric neuronal activity. Part 1: exact, zero error localization.* **arXiv:0710.3341**.
  - *Modern Companion:* Hecker, L., Rupprecht, R., Tebartz van Elst, L., & Kornmeier, J. (2021). *ConvDip: A convolutional neural network for better EEG Source Imaging.* **Frontiers in Neuroscience**, 15, 533.
- **Established Repos & Authors:** Roberto Pascual-Marqui (KEY Institute Zurich); MNE-Python `mne.minimum_norm` (BSD-3-Clause); Brainstorm; `LukeTheHecker/esinet` (MIT).
- **Algorithmic Core:** Solves the ill-posed linear inverse problem $Y = K J + \varepsilon$ (where $K \in \mathbb{R}^{N_c \times 3N_v}$ is the leadfield matrix from a template head model like `fsaverage`/ICBM152 BEM). **sLORETA** standardizes the Tikhonov minimum-norm estimate by its theoretical resolution variance, achieving zero localization error for single point sources; **eLORETA** iteratively solves a diagonal weight matrix $W$ to yield a *true* inverse operator with exact zero-localization error even for deep sources and structured noise. Once the inverse operator $T \in \mathbb{R}^{3N_v \times N_c}$ is precomputed for a montage, projecting time-series or ERPs to cortex is a single matrix multiply $J = T Y$.
- **Strengths & Caveats:** Translates scalp activity onto intuitive 3D cortical anatomy; accuracy depends on electrode density (≥32–64 ch recommended) and head-model fidelity (template MRI vs. individual MRI).
- **Phasic Fit:** Pure Rust inverse solver + a lightweight bundled/downloadable `fsaverage` cortical mesh & BEM leadfield (a few MB). Phasic *already* has a `wgpu` 3D mesh renderer (`src/ui/topo3d_wgpu.rs`), making 3D cortical activation maps a natural evolution of the 3D topomap pane.

#### OFF-10. Cluster-Based Nonparametric Permutation Testing
- **Tier:** Classic Gold Standard (>9,000–10,000 citations; the universal statistical inference engine in M/EEG).
- **Paper:** Maris, E., & Oostenveld, R. (2007). *Nonparametric statistical testing of EEG- and MEG-data.* **Journal of Neuroscience Methods**, 164(1), 177–190. DOI: `10.1016/j.jneumeth.2007.03.024`.
- **Established Repos & Authors:** Eric Maris & Robert Oostenveld (Donders Institute; FieldTrip is GPL-3, so reference **MNE-Python** `mne.stats.spatio_temporal_cluster_test` under **BSD-3-Clause** or clean-room Rust).
- **Algorithmic Core:** Solves the massive multiple-comparisons problem across channels × time × frequency without overly conservative Bonferroni penalties: (1) compute pointwise test statistic ($t$ or $F$) across conditions, (2) threshold and group connected supra-threshold bins via a spatial-temporal/spectral adjacency graph, (3) compute each cluster's mass ($\sum |t|$), (4) randomly permute condition labels 1,000–5,000 times to build the empirical null distribution of the maximum cluster statistic, and (5) derive exact family-wise-error-controlled $p$-values.
- **Strengths & Caveats:** Distribution-free and mathematically exact FWER control; caveat (well-documented by Sassenhagen & Draschkow 2019): a significant cluster tests the *exchangeability null*, not the exact onset/offset boundaries of the cluster.
- **Phasic Fit:** Clean-room Rust parallelized with `rayon` (Phasic already uses `rayon` in `app/batch.rs`). Unlocks multi-condition ERP difference waves with statistically shaded significance regions right inside `ErpView` and `SpectrogramView`.

> **Offline Honorable Mentions (Worth Tracking for Later Releases):**
> - **Picard / Picard-O** (Ablin, Cardoso & Gramfort, *IEEE TSP* 2018; `mind-inria/picard`, BSD-3) — Drop-in L-BFGS upgrade to Phasic's `FastICA` achieving Extended-Infomax separation quality 5–10× faster.
> - **PREP Pipeline RANSAC** (Bigdely-Shamlo et al., *Front. Neuroinform.* 2015; `sappelhoff/pyprep`, MIT) — Direct upgrade to `src/interp/detect.rs` adding iterative robust CAR and randomized neighbor-prediction bad-channel scoring.
> - **Unfold Deconvolution** (Ehinger & Dimigen, *PeerJ* 2019; `unfoldtoolbox/Unfold.jl`, MIT) — Regression-based ERP deconvolution (rERP) for overlapping events and continuous covariates in naturalistic tasks.
> - **YASA** (Vallat & Walker, *eLife* 2021; `raphaelvallat/yasa`, BSD-3) — Lightweight LightGBM sleep staging + validated sleep spindle & slow-wave detectors (pure-feature alternative/complement to SleepFM).

---

## 3. Part II — 10 Online / Real-Time BCI Algorithms

### Summary Comparison Table (Online / BCI)

| ID | Algorithm | Era / Tier | Primary Paper | Reference Repo & License | Typical Latency | Calibration Need | Engine Fit |
|---|---|---|---|---|---|---|---|
| **BCI-1** | **Riemannian MDM & Tangent Space (TSM + LR/ElasticNet)** | Modern Gold Standard (**MOABB #1**, 2012–2024) | Barachant et al., *IEEE TBME* 2012; Chevallier et al., *MOABB* 2024 | `pyRiemann/pyRiemann` (BSD-3) | <1–2 ms / window | Very Low (10–30 trials/class) | Pure Rust (`asr/linalg.rs`) |
| **BCI-2** | **FBCSP (Filter Bank CSP)** | Classic Gold Standard (2000 / 2008 / 2012) | Ramoser et al., *IEEE TRE* 2000; Ang et al., *Front. Neurosci.* 2012 | `NeuroTechX/moabb` (BSD-3) | <1 ms / window | Moderate (30–60 trials/class) | Pure Rust (SOS bank + GEVD) |
| **BCI-3** | **xDAWN (+ Riemannian Super-Trials)** | Classic Gold Standard (2009 / 2014) | Rivet et al., *IEEE TBME* 2009; Barachant & Congedo, *arXiv* 2014 | `pyRiemann/pyRiemann` (BSD-3) | <1 ms / epoch | Low (1–2 min P300 flashes) | Pure Rust (QR/SVD + MDM) |
| **BCI-4** | **FBCCA & TRCA / TDCA** | Classic → SOTA SSVEP (2015 / 2018 / 2021) | Chen et al., *PNAS* 2015; Nakanishi et al., *IEEE TBME* 2018; Liu et al., *IEEE TNSRE* 2021 | `mnakanishi/TRCA-SSVEP`; `pikipity/SSVEP-Analysis-Toolbox` | 1–3 ms / window | **Zero (FBCCA)** or Tiny (TDCA) | Pure Rust (filter bank + CCA) |
| **BCI-5** | **rASR & ORICA** | Modern Real-Time Cleaning (2016 / 2019) | Hsu et al., *IEEE TNSRE* 2016; Blum et al., *Front. Hum. Neurosci.* 2019 | `goodshawn12/orica`; `meegkit/meegkit` (BSD-3) | 2–10 ms / chunk | ~30–60 s rest (rASR) / **Zero (ORICA)** | Pure Rust (upgrades `src/asr/`) |
| **BCI-6** | **Euclidean Alignment (EA) & RPA** | Modern Transfer Learning (2019 / 2020) | Rodrigues et al., *IEEE TBME* 2019; He & Wu, *IEEE TBME* 2020 | `hehe03/EA`; `plcrodrigues/RPA`; `pyRiemann` | <1 ms / window | **Zero (online causal EA)** | Pure Rust (SPD inv-sqrt) |
| **BCI-7** | **Endpoint-Corrected Hilbert Transform (ecHT / c-ecHT)** | Modern Closed-Loop Breakthrough (2021–2024) | Schreglmann et al., *Nature Comms* 2021; Osmers, *c-ecHT* 2024 | `eikeosmers/cecHT` (MIT) | <1 ms / sample-hop | **Zero** (band center freq only) | Pure Rust (`rustfft` + causal IIR) |
| **BCI-8** | **Compact Deep BCI: EEGNet → ATCNet / Conformer** | DL Gold Standard → Modern SOTA (2017–2023) | Lawhern et al., *JNE* 2018; Song et al., *TNSRE* 2023; Altaheri et al., *TII* 2023 | `braindecode/braindecode` (BSD-3); `Altaheri/EEG-ATCNet` | 1–5 ms CPU (ONNX) | Pretrained or subject-tuned | ONNX (`ort`) |
| **BCI-9** | **Online Test-Time & Geometric Adaptation (SPDDSMBN & T-TIME)** | New & Upcoming (2022–2024) | Kobler et al., *NeurIPS* 2022; Li et al., *IEEE TBME* 2024 | `rkobler/TSMNet` (BSD-3); `sylyoung/DeepTransferEEG` | 2–10 ms / trial | **Zero target labels (unsupervised TTA)** | ONNX (`ort`) + Rust SPD stats |
| **BCI-10** | **Topology-Agnostic EEG Foundation Models (LaBraM, CBraMod, LUNA, REVE)** | Bleeding-Edge Frontier (2024–2026) | Jiang et al. (*ICLR* 2024); Wang et al. (*ICLR* 2025); Döner et al. & El Ouahidi et al. (*NeurIPS* 2025) | `935963004/LaBraM` (MIT); `wjq-learning/CBraMod` (MIT); `PulpBio/BioFoundation`; `brain-bzh/reve` | 10–50 ms (LUNA/base) | **Zero / One-shot prototype head** | ONNX (`ort`, "Get models") |

---

### Detailed Audit Cards — Online / BCI Algorithms

#### BCI-1. Riemannian Geometry — MDM & Tangent Space Mapping (TSM + LR/ElasticNet)
- **Tier:** Modern Gold Standard (**Empirically #1 overall** in Chevallier et al. 2024 MOABB benchmark across 36 public BCI datasets and 30 pipelines; Barachant 2012 has >2,000 citations).
- **Papers:**
  - Barachant, A., Bonnet, S., Congedo, M., & Jutten, C. (2012). *Multiclass Brain-Computer Interface Classification by Riemannian Geometry.* **IEEE Transactions on Biomedical Engineering**, 59(4), 920–928.
  - Congedo, M., Barachant, A., & Bhatia, R. (2017). *Riemannian geometry for EEG-based brain-computer interfaces; a primer and a review.* **Brain-Computer Interfaces**, 4(3), 155–174.
  - Chevallier, S., Carrara, I., Aristimunha, B., et al. (2024). *The largest EEG-based BCI reproducibility study for open science: the MOABB benchmark.* **arXiv:2404.15319**.
- **Established Repos & Authors:** Alexandre Barachant, Marco Congedo, Sylvain Chevallier, Quentin Barthélemy (`pyRiemann/pyRiemann`, BSD-3-Clause; `NeuroTechX/moabb`, BSD-3-Clause).
- **Algorithmic Core:** Represents each sliding EEG window $X \in \mathbb{R}^{C \times T}$ by its regularized (Ledoit-Wolf / OAS) spatial covariance matrix $\Sigma \in \text{SPD}(C)$. Instead of Euclidean vector distance, operations respect the curved Affine-Invariant Riemannian Metric (AIRM) on the SPD manifold:
  - **MDM (Minimum Distance to Riemannian Mean):** Computes each class's Fréchet/Karcher geometric mean $\bar{\Sigma}_k$ and classifies new windows by shortest geodesic distance $\delta_R(\Sigma, \bar{\Sigma}_k) = \|\log(\bar{\Sigma}_k^{-1/2} \Sigma \bar{\Sigma}_k^{-1/2})\|_F$. Ultra-fast and **one-shot friendly**.
  - **TSM (Tangent Space Mapping):** Projects each $\Sigma$ onto the Euclidean tangent space at the global geometric mean via $S = \text{upper}(\log(\bar{\Sigma}^{-1/2} \Sigma \bar{\Sigma}^{-1/2}))$, then classifies with ElasticNet / Logistic Regression / Shrinkage LDA (`TS+EL` and `TS+LR` topped MOABB 2024).
- **Strengths & Caveats:** Works across Motor Imagery, P300 (with xDAWN), and SSVEP; invariant to linear spatial mixing/scaling; dramatically more sample-efficient than deep nets in low-data BCI calibration. Dimension scales as $C(C+1)/2$, so high-density (>64 ch) caps benefit from shrinkage regularization or spatial dimensionality reduction.
- **Phasic Fit:** **#1 Classical BCI Priority** (already flagged in `docs/roadmap/bci-realtime-plan.md` Phase 4!). Pure Rust using Phasic's existing symmetric eigendecomposition (`src/asr/linalg.rs`) to compute matrix $\log$, $\exp$, and inverse square root in sub-millisecond time.

#### BCI-2. Filter Bank Common Spatial Patterns (FBCSP)
- **Tier:** Classic Gold Standard (Ramoser 2000: >4,500 citations; Ang 2008/2012: >2,500 citations; winner of BCI Competition IV 2a & 2b).
- **Papers:**
  - Ramoser, H., Müller-Gerking, J., & Pfurtscheller, G. (2000). *Optimal spatial filtering of single trial EEG during imagined hand movement.* **IEEE Transactions on Rehabilitation Engineering**, 8(4), 441–446.
  - Ang, K. K., Chin, Z. Y., Zhang, H., & Guan, C. (2008). *Filter Bank Common Spatial Pattern (FBCSP) in Brain-Computer Interface.* **IEEE IJCNN**, 2390–2397.
  - Ang, K. K., Chin, Z. Y., Wang, C., Guan, C., & Zhang, H. (2012). *Filter Bank Common Spatial Pattern Algorithm on BCI Competition IV Datasets 2a and 2b.* **Frontiers in Neuroscience**, 6, 39.
- **Established Repos & Authors:** Kai Keng Ang & Cuntai Guan (I2R / NTU Singapore); `NeuroTechX/moabb`, MNE `mne.decoding.CSP` (BSD-3-Clause).
- **Algorithmic Core:** Passes streaming EEG through a bank of causal overlapping bandpass filters (typically 9 bands: 4–8, 8–12, …, 36–40 Hz), solves the generalized eigenvalue problem $\Sigma_1 W = (\Sigma_1 + \Sigma_2) W \Lambda$ per band to find spatial projections maximizing variance ratio between motor imagery classes, computes log-variance features, selects the top discriminative band-filter pairs via Mutual Information (MIBIF), and feeds Shrinkage LDA or SVM.
- **Strengths & Caveats:** Interpretable neurophysiology (sensorimotor $\mu$/$\beta$ ERD/ERS maps directly onto Phasic's 2D/3D topomaps!) and microsecond online inference; sensitive to outliers during covariance calibration (mitigated by pairing with Phasic's live ASR).
- **Phasic Fit:** Pure Rust reusing Phasic's causal SOS `FilterChain` and eigensolver; pairs naturally with live topomap visualization of learned spatial patterns.

#### BCI-3. xDAWN Spatial Filtering (+ Riemannian Super-Trials)
- **Tier:** Classic Gold Standard for P300 / ERP / Error-Related Potential (ErrP) BCIs (>1,000 citations).
- **Papers:**
  - Rivet, B., Souloumiac, A., Attina, V., & Gibert, G. (2009). *xDAWN Algorithm to Enhance Evoked Potentials: Application to Brain-Computer Interface.* **IEEE Transactions on Biomedical Engineering**, 56(8), 2035–2043.
  - Barachant, A., & Congedo, M. (2014). *A Plug&Play P300 BCI Using Information Geometry.* **arXiv:1409.0107**.
- **Established Repos & Authors:** Bertrand Rivet (GIPSA-lab), Alexandre Barachant & Marco Congedo (`pyRiemann/pyRiemann` `XdawnCovariances`, MNE `mne.preprocessing.Xdawn`, BSD-3-Clause).
- **Algorithmic Core:** Models observed EEG as $X = D A + N$ (Toeplitz event matrix $D$ × evoked ERP prototype $A$ + noise $N$) and solves a generalized eigenvalue problem maximizing the Signal-to-Signal-plus-Noise Ratio (SSNR) of the evoked response. In Barachant & Congedo's **xDAWN + Riemannian** pipeline, each incoming single trial $X_i$ is stacked vertically with the xDAWN-filtered ERP prototype $\tilde{P}_1 = W^T \hat{A}_1$ to form a "super-trial" whose spatial covariance matrix encodes *both* spatial topography and exact temporal cross-correlation with the P300 template—allowing direct classification with **BCI-1 (MDM / TSM)**!
- **Strengths & Caveats:** Cuts required P300 flash repetitions dramatically and yields high single-trial AUC; assumes time-locked external stimulus markers (already ingested in Phasic via LSL marker streams!).
- **Phasic Fit:** Pure Rust; seamlessly links Phasic's existing LSL marker inlet + `dsp/epoch.rs` + **BCI-1** Riemannian classifier.

#### BCI-4. FBCCA & TRCA / TDCA — High-Speed SSVEP Decoders
- **Tier:** Classic Calibration-Free Standard (FBCCA, *PNAS* 2015, >1,500 citations) → Calibrated SOTA (TRCA 2018: >1,200 citations; TDCA 2021: current short-window ITR leader).
- **Papers:**
  - Chen, X., Wang, Y., Nakanishi, M., Gao, X., Jung, T.-P., & Gao, S. (2015). *High-speed spelling with a noninvasive brain-computer interface.* **PNAS**, 112(44), E6058–E6067.
  - Nakanishi, M., Wang, Y., Chen, X., Wang, Y.-T., Gao, X., & Jung, T.-P. (2018). *Enhancing Detection of SSVEPs for a High-Speed Brain Speller Using Task-Related Component Analysis.* **IEEE TBME**, 65(1), 104–112.
  - Liu, B., Chen, X., Shi, N., Wang, Y., Gao, S., & Gao, X. (2021). *Improving the Performance of Individually Calibrated SSVEP-BCI by Task-Discriminant Component Analysis.* **IEEE TNSRE**, 29, 1998–2007.
- **Established Repos & Authors:** Masaki Nakanishi (UCSD, `mnakanishi/TRCA-SSVEP`), Xiaogang Chen / Xiaorong Gao / Yijun Wang (Tsinghua/CAS), `pikipity/SSVEP-Analysis-Toolbox` (Python unified least-squares framework).
- **Algorithmic Core:**
  - **FBCCA (Training-Free):** Filters EEG into sub-bands capturing fundamental + harmonic frequencies ($f_k, 2f_k, \dots, 5f_k$), computes Canonical Correlation Analysis against synthetic sine/cosine reference templates, and combines correlations with $w(n) = n^{-a}+b$. Works out-of-the-box with **zero calibration**.
  - **eTRCA / TDCA (Calibrated SOTA):** Learns subject-specific spatial filters maximizing inter-trial covariance reproducibility (TRCA) or between-class Fisher discriminability over time-augmented delay embeddings (TDCA), achieving >300 bits/min on 0.3–0.5 s windows.
- **Strengths & Caveats:** Highest Information Transfer Rate of any non-invasive BCI paradigm; requires occipital channels (O1/Oz/O2/POz) and visual flicker stimulus sync.
- **Phasic Fit:** Pure Rust (SOS filter bank + small 9×9 QR/SVD CCA). Ideal plug-and-play demo capability because FBCCA requires zero user training.

#### BCI-5. rASR (Riemannian ASR) & ORICA (Online Recursive ICA)
- **Tier:** Modern Real-Time Streaming Artifact Cleaning (Hsu 2016: >500 citations; Blum 2019: >300 citations).
- **Papers:**
  - Blum, S., Jacobsen, N. S. J., Bleichner, M. G., & Debener, S. (2019). *A Riemannian Modification of Artifact Subspace Reconstruction for EEG Artifact Handling.* **Frontiers in Human Neuroscience**, 13, 141.
  - Hsu, S.-H., Mullen, T. R., Jung, T.-P., & Cauwenberghs, G. (2016). *Real-Time Adaptive EEG Source Separation Using Online Recursive Independent Component Analysis.* **IEEE TNSRE**, 24(1), 50–61.
- **Established Repos & Authors:** Sarah Blum & Stefan Debener (Oldenburg; `meegkit/meegkit`, `timeflux/timeflux_rasr`, BSD-3); Sheng-Hsiou Hsu & Tim Mullen (SCCN/UCSD, `goodshawn12/orica`, `goodshawn12/REST`, MIT/BSD).
- **Algorithmic Core:**
  - **rASR:** Replaces standard ASR's Euclidean geometric-median covariance and Euclidean eigenspace thresholding with Riemannian Karcher-mean covariance and tangent-space projection—faster convergence, stronger eye-blink preservation of neural ERPs, and better robustness on mobile/wearable EEG.
  - **ORICA:** Uses Recursive Least Squares (RLS) online whitening paired with block-update natural-gradient Infomax ICA with an adaptive forgetting factor $\lambda_t$, continuously tracking non-stationary unmixing matrices $W(t)$ at 250–500 Hz in real time.
- **Strengths & Caveats:** rASR handles transient motion bursts cleanly; ORICA separates persistent ocular/cardiac/EMG sources continuously without offline refitting (though online IC component ordering can permute without correlation tracking or an online ICLabel head).
- **Phasic Fit:** **Direct upgrade to Phasic's existing `src/asr/` (`AsrLive`) and `src/ica/`.** Implementing rASR shares the exact same SPD Riemannian primitives built for **BCI-1**, giving double return on one linalg module.

#### BCI-6. Euclidean Alignment (EA) & Riemannian Procrustes Analysis (RPA)
- **Tier:** Modern Transfer-Learning Standard (He & Wu 2020: >650 citations; Rodrigues 2019: >450 citations; now a default preprocessing block in nearly every modern cross-subject BCI pipeline).
- **Papers:**
  - He, H., & Wu, D. (2020). *Transfer Learning for Brain-Computer Interfaces: A Euclidean Space Data Alignment Approach.* **IEEE TBME**, 67(2), 399–410.
  - Rodrigues, P. L. C., Jutten, C., & Congedo, M. (2019). *Riemannian Procrustes Analysis: Transfer Learning for Brain-Computer Interfaces.* **IEEE TBME**, 66(8), 2390–2401.
- **Established Repos & Authors:** He He & Dongrui Wu (HUST, `hehe03/EA`); Pedro Rodrigues, Christian Jutten & Marco Congedo (`plcrodrigues/RPA`, integrated into `pyRiemann/pyRiemann`, BSD-3).
- **Algorithmic Core:** Solves cross-subject and cross-session covariate shift in one line of linear algebra: compute the arithmetic mean covariance $\bar{R} = \frac{1}{N}\sum_i X_i X_i^T$ (or Riemannian geometric mean in RPA) and transform every EEG epoch via $\tilde{X}_i = \bar{R}^{-1/2} X_i$, recentering all subjects' covariance distributions onto the identity matrix $I$. **Causal Online EA** updates $\bar{R}_t$ incrementally with each arriving unlabeled window—requiring **zero labels and zero calibration**! RPA additionally adds variance scaling and optional supervised rotation on the SPD manifold.
- **Strengths & Caveats:** Boosts cross-subject transfer accuracy by +5–15% across *both* classical decoders (CSP, TSM) and deep nets (EEGNet, Conformer) at virtually zero compute cost (<0.5 ms); assumes consistent channel set and stationary first few windows to stabilize $\bar{R}_t$.
- **Phasic Fit:** Pure Rust streaming preprocessor sitting right between live ASR/filtering and any downstream decoder (classical or ONNX!). One of the highest impact-to-LOC algorithms in all of BCI.

#### BCI-7. Endpoint-Corrected Hilbert Transform (ecHT & c-ecHT)
- **Tier:** Modern Closed-Loop Neuroscience Breakthrough (*Nature Communications* 2021; rapidly becoming the gold standard for real-time phase-locked stimulation & neurofeedback).
- **Papers:**
  - Schreglmann, S. R., Wang, D., Peach, R. L., Li, J., Zhang, X., Latorre, A., Rhodes, E., Panella, E., Cassara, A. M., Boyden, E. S., Bhatia, K. P., & Grossman, N. (2021). *Non-invasive suppression of essential tremor via phase-locked disruption of its temporal coherence.* **Nature Communications**, 12, 363.
  - *Calibration Extension:* Osmers, E. (2024). *Calibrated Endpoint-Corrected Hilbert Transform (c-ecHT)* (TU Berlin).
  - *Classic Companion:* Zrenner, C., Galevska, D., Nieminen, J. O., Baur, D., Stefanou, M.-I., & Ziemann, U. (2020). *The shaky ground truth of real-time phase estimation.* **NeuroImage**, 214, 116761.
- **Established Repos & Authors:** Nir Grossman Lab (Imperial College London); Eike Osmers (`eikeosmers/cecHT`, MIT License).
- **Algorithmic Core:** Computing instantaneous oscillatory phase $\phi(t)$ in real time via a standard windowed FFT + Hilbert transform fails badly at the present edge ($t = t_{\text{now}}$) due to the Gibbs discontinuity between window start and end. **ecHT** applies a **causal bandpass filter directly in the frequency domain** to the analytic spectrum of the sliding window, selectively attenuating the right-edge discontinuity without distorting the present-time phase estimate. *c-ecHT* optimizes filter order and bandwidth for a target oscillation (alpha, theta, tremor, slow wave).
- **Strengths & Caveats:** Sub-millisecond compute, no autoregressive model fitting instability (unlike Burg-AR phase forecasting), works on single-channel or spatially filtered (Laplacian/ICA) live streams; phase accuracy naturally drops during low-amplitude desynchronization (gate triggers on instantaneous amplitude envelope!).
- **Phasic Fit:** Pure Rust (`rustfft` + ~60 lines of frequency-domain Butterworth causal response). Enables a real-time **Phase & Envelope Tracker** pane for neurofeedback, sleep slow-wave tracking, and closed-loop LSL research.

#### BCI-8. Compact Deep BCI Decoders: EEGNet → ShallowFBCSPNet → ATCNet & EEG Conformer
- **Tier:** Deep Learning Gold Standard (Lawhern 2018: >4,500 citations; Schirrmeister 2017: >3,500 citations) → Modern Conv-Attention Successors (2023: >600 citations each).
- **Papers:**
  - Lawhern, V. J., Solon, A. J., Waytowich, N. R., Gordon, S. M., Hung, C. P., & Lance, B. J. (2018). *EEGNet: a compact convolutional neural network for EEG-based brain-computer interfaces.* **Journal of Neural Engineering**, 15(5), 056013.
  - Schirrmeister, R. T., et al. (2017). *Deep learning with convolutional neural networks for EEG decoding and visualization.* **Human Brain Mapping**, 38(11), 5391–5420.
  - Song, Y., Zheng, Q., Liu, B., & Gao, X. (2023). *EEG Conformer: Convolutional Transformer for EEG Decoding and Visualization.* **IEEE TNSRE**, 31, 710–719.
  - Altaheri, H., Muhammad, G., & Alsulaiman, M. (2023). *Physics-Informed Attention Temporal Convolutional Network for EEG-Based Motor Imagery Classification (ATCNet).* **IEEE Trans. Industrial Informatics**, 19(2), 2249–2258.
- **Established Repos & Authors:** Vernon Lawhern (ARL); Robin Schirrmeister / Tonio Ball / Bruno Aristimunha (`braindecode/braindecode`, BSD-3-Clause); Yonghao Song (`eeyhsong/EEG-Conformer`); Hamdi Altaheri (`Altaheri/EEG-ATCNet`, successor `Altaheri/TCFormer`).
- **Algorithmic Core:**
  - **EEGNet (~2.5k params):** Temporal conv (learns bandpass filters) → Depthwise spatial conv (learns CSP-like spatial filters per frequency) → Separable conv. Generalizes across MI, P300, ERN, and MRCP.
  - **ShallowFBCSPNet:** Explicitly mimics FBCSP (temporal conv → spatial conv → squaring → mean pooling → log); stood out as the top-performing deep model in MOABB 2024.
  - **EEG Conformer & ATCNet:** Stack compact local temporal-spatial conv front-ends with lightweight Multi-Head Self-Attention (and dilated TCN sliding windows in ATCNet) to capture longer trial dynamics while remaining tiny enough (<150k params) for CPU real-time inference.
- **Strengths & Caveats:** Export cleanly from PyTorch/Braindecode to static ONNX graphs with **1–5 ms CPU latency**; require fixed channel order and sampling rate unless paired with Phasic's spherical-spline channel synthesis or **BCI-10**.
- **Phasic Fit:** Zero new Rust DSP required—plugs directly into Phasic's existing ONNX manifest runner (`src/infer/`). Ideal reference models for Phasic's "Get models" zoo (MIT/BSD-clean!).

#### BCI-9. Online Test-Time & Geometric Domain Adaptation (SPDDSMBN & T-TIME)
- **Tier:** New & Upcoming (2022–2024; cutting edge for non-stationary, calibration-free plug-and-play BCIs).
- **Papers:**
  - Kobler, R. J., Hirayama, J.-i., Zhao, Q., & Kawanabe, M. (2022). *SPD domain-specific batch normalization to crack interpretable unsupervised domain adaptation in EEG.* **NeurIPS 2022** (TSMNet).
  - Li, S., Wang, Z., Luo, H., Ding, L., & Wu, D. (2024). *T-TIME: Test-Time Information Maximization Ensemble for Plug-and-Play BCIs.* **IEEE Transactions on Biomedical Engineering**, 71(2), 423–432.
- **Established Repos & Authors:** Reinmar Kobler & Motoaki Kawanabe (RIKEN AIP, `rkobler/TSMNet`, BSD-3-Clause); Siyang Li & Dongrui Wu (HUST, `sylyoung/DeepTransferEEG`).
- **Algorithmic Core:** Static pretrained BCI models degrade rapidly when applied to a new user or even 20 minutes later in the same session due to impedance drift, fatigue, and mental-state shift.
  - **SPDDSMBN (TSMNet):** Embeds a learnable **Riemannian Batch Normalization** layer inside a neural network that continuously tracks the running Fréchet mean & dispersion on the SPD manifold for the target user/session without needing any labels.
  - **T-TIME:** Combines online causal Euclidean Alignment (**BCI-6**) with an ensemble of source-aligned decoders updated online at test time via **conditional entropy minimization + adaptive marginal class-balance regularization** (preventing collapse onto one predicted class during streaming).
- **Strengths & Caveats:** Bridges the gap between offline pretrained models and genuine plug-and-play live BCIs; careful learning-rate/momentum bounds are essential so prolonged artifact bursts cannot corrupt the adapted state (pair with live ASR gating!).
- **Phasic Fit:** SPDDSMBN-style covariance tracking can run in pure Rust as an online normalization front-end before ONNX inference; full gradient-step T-TIME can be implemented on a lightweight final linear/prototype classification head in Rust while keeping the ONNX backbone frozen.

#### BCI-10. Topology-Agnostic EEG Foundation Models (LaBraM, CBraMod, LUNA, REVE)
- **Tier:** Bleeding-Edge Frontier (2024–2026; ICLR 2024, ICLR 2025, NeurIPS 2025 — solving the "every EEG headset has a different montage" problem).
- **Papers:**
  - Jiang, W.-B., Zhao, L.-M., & Lu, B.-L. (2024). *Large Brain Model for Learning Generic Representations with Tremendous EEG Data in BCI (LaBraM).* **ICLR 2024**.
  - Wang, J., Zhao, S., Luo, Z., Zhou, Y., Jiang, H., Li, S., Li, T., & Pan, G. (2025). *CBraMod: A Criss-Cross Brain Foundation Model for EEG Decoding.* **ICLR 2025**.
  - Döner, B., Ingolfsson, T. M., Li, Y., et al. (2025). *LUNA: Efficient and Topology-Agnostic Foundation Model for EEG Signal Analysis.* **NeurIPS 2025** (`arXiv:2510.22257`).
  - El Ouahidi, Y., Lys, J., Thölke, P., Farrugia, N., Pasdeloup, B., Gripon, V., Jerbi, K., & Lioi, G. (2025). *REVE: A Foundation Model for EEG — Adapting to Any Setup with Large-Scale Pretraining on 25,000 Subjects.* **NeurIPS 2025** (`arXiv:2510.21585`).
- **Established Repos & Licenses:**
  - `935963004/LaBraM` (**MIT** code) · `wjq-learning/CBraMod` (**MIT** code) · `PulpBio/BioFoundation` (**LUNA**, weights under CC BY-ND 4.0) · `brain-bzh/reve` (**REVE**, 60k hours pretraining, REVE Responsible Use License; integrated in `braindecode` & Hugging Face `NeuroTechX/EEG Foundation Models`).
- **Algorithmic Core:** Pretrained via masked patch reconstruction / neural token prediction over tens of thousands of hours of heterogeneous EEG. Two 2025 breakthroughs specifically unlock real-world desktop/BCI apps:
  - **LUNA (NeurIPS 2025):** Uses a **Channel Unification Module** (learned cross-attention queries) to map *any* channel count/layout into a fixed-size latent representation—scaling **linearly** in channel count with up to **300× fewer FLOPs** than quadratic channel×time transformers.
  - **REVE (NeurIPS 2025):** Uses **4D spatio-temporal positional encoding** directly from 3D electrode coordinates $(x, y, z)$ + time patch index—matching Phasic's exact `Electrode.pos3` coordinates!
- **Strengths & Caveats:** Enables universal embeddings for **one-shot / few-shot calibration** (freeze the ONNX encoder, fit a 5-line nearest-prototype or Ridge/LDA head in Rust on 3–10 labeled epochs from the live user!). **Critical caution:** Inspect model weight licenses per checkpoint (MIT vs. CC BY-ND vs. Responsible Use) and note that 2026 auditing studies (e.g., *BrainPEC*) highlight that foundation models still need rigorous task-specific validation against simpler Riemannian baselines (**BCI-1**).
- **Phasic Fit:** **Exact match for Phasic's ONNX "Get models" architecture.** Phasic's `manifest.json` + license flag (`licence_is_restrictive`) + `Electrode.pos3` coordinate table are already built to feed REVE/LUNA/CBraMod encoders via `ort` cleanly without polluting Phasic's Apache-2.0 core.

---

## 4. Recommended Phasic Implementation Roadmap

To maximize scientific credibility and user adoption per engineering week, prioritize by **codebase reuse × user impact**:

| Priority Tier | Candidates | Why Now (Phasic Leverage) |
|---|---|---|
| **Tier 1 — High-Leverage Quick Wins** | **OFF-4 (CSD)**, **OFF-1 (ICLabel ONNX)**, **OFF-5 (Multitaper DPSS)**, **OFF-7 (FOOOF/`specparam`)**, **BCI-1 (Riemannian MDM/TSM)**, **BCI-6 (Euclidean Alignment)** | CSD reuses `src/interp/spline.rs` directly; ICLabel unblocks ICA in BIDS batch recipes via existing `ort`; Multitaper has a BSD-3 Rust reference from Prerau Lab; FOOOF runs on existing `Psd`; Riemannian MDM/TSM + EA share one small SPD linalg module built on `src/asr/linalg.rs`. |
| **Tier 2 — Core Suite Expansion** | **OFF-2 (ZapLine-plus)**, **OFF-3 (Autoreject)**, **OFF-6 (Superlets)**, **OFF-8 (wPLI & iCoh)**, **BCI-2 (FBCSP)**, **BCI-3 (xDAWN)**, **BCI-4 (FBCCA/TDCA)**, **BCI-5 (rASR)**, **BCI-7 (ecHT)**, **BCI-8 (EEGNet/ATCNet ONNX)** | Turns Phasic into a complete MATLAB/Python-free preprocessing + time-frequency + connectivity + multi-paradigm BCI workstation (MI, P300, SSVEP, closed-loop phase). |
| **Tier 3 — Frontier & Heavyweight Modules** | **OFF-10 (Cluster Permutation)**, **OFF-9 (sLORETA/eLORETA)**, **BCI-9 (SPDDSMBN / T-TIME)**, **BCI-10 (LUNA / REVE / CBraMod ONNX)** | Adds publication-grade nonparametric stats, 3D cortical imaging on Phasic's `wgpu` renderer, and 2025–2026 topology-agnostic foundation-model few-shot decoding. |

### Key Architectural Takeaways for Phasic
1. **One shared SPD Linear Algebra kernel unlocks 5 algorithms at once:** Extending `src/asr/linalg.rs` with regularized Ledoit-Wolf covariance, Fréchet/Karcher mean, and matrix $\log$/$\exp$/$A^{-1/2}$ simultaneously enables **BCI-1 (MDM/TSM)**, **BCI-5 (rASR)**, **BCI-6 (EA/RPA)**, **BCI-9 (SPDDSMBN)**, and **BCI-3 (xDAWN+RG)**.
2. **Don't skip classical Riemannian pipelines in favor of deep-only BCI:** The 2024 MOABB 36-dataset reproducibility study proved Riemannian Tangent Space (`TS+EL`, `TS+LR`) still beats deep learning across most small-to-medium BCI datasets—and runs in pure Rust with zero model downloads.
3. **Keep license hygiene strict:** Nearly all pure-Rust DSP algorithms audited above have permissive BSD-3 / MIT / Apache-2.0 reference implementations (avoid porting GPL-3 FieldTrip code directly; reference MNE-Python's BSD-3 code or clean-room papers). Keep pretrained weights (**ICLabel**, **LUNA**, **REVE**, **CBraMod**) strictly behind Phasic's existing on-demand "Get models" manifest flow with explicit license surfacing.
