---
title: BCI pane
description: Real-time causal phase tracking (ecHT) and Riemannian geometry BCI decoding (MDM, TSM + Shrinkage LDA, xDAWN + RG, EA, RPA, Cross-Recording Transfer).
---

# BCI pane

```
Tab:        BCI (or BCI · <stem> when multiple recordings are open)
Opened by:  + View ▸ BCI, or automatically on Replay, or BCI in the live bar
Requires:   a scalp-EEG channel; no feature flag (pure Rust, zero ONNX)
Applies to: eligible scalp EEG channels (ChannelKind::Eeg, excluding un-interpolated bad channels) via ROI presets
```

The BCI pane hosts Phasic's deterministic, zero-ONNX brain-computer interface algorithms in
two tabs, alongside a collapsible **`? Guide`** concept card and a **`Follow`** toggle in the
mode bar:

1. **Phase Tracker (ecHT)** — real-time causal instantaneous phase and amplitude envelope
   estimation with a polar phase dial and target-phase trigger detector.
2. **Riemannian Decoder** — SPD-manifold classification (**MDM**, **TSM + Shrinkage LDA**,
   and **xDAWN + RG**) with unsupervised alignment (**Euclidean Alignment** and **Riemannian
   Procrustes Analysis**), supporting offline Stratified/Block K-fold CV, **Cross-Recording
   Transfer**, and online live/replay decoding.

---

## Phase Tracker (ecHT)

Tracks the instantaneous phase and amplitude envelope of a single oscillation band (such as
occipital alpha, 8–12.5 Hz) strictly causally at the live signal edge.

### How it works

A standard FFT-based Hilbert transform assumes the finite analysis window is periodic. The
jump between the newest sample `x[N−1]` and the oldest sample `x[0]` causes severe Gibbs
ringing and >30° phase error right at the live edge — making naive Hilbert transforms
unusable for real-time phase-locked BCI.

Phasic implements the **Endpoint-Corrected Hilbert Transform (ecHT)** of Schreglmann et al.
(2021):

1. Remove the window's DC mean and compute the forward FFT over the causal window of length
   `N` (sized automatically to ~1 s, power of two).
2. Multiply by the discrete Hilbert analytic multiplier (`1` at DC/Nyquist, `2` on positive
   frequencies, `0` on negative frequencies).
3. Multiply by the complex frequency response `H(jω)` of a **causal** 2nd-order analog
   Butterworth bandpass prototype (`ω₀ = √(ω_lo · ω_hi)`, `B = ω_hi − ω_lo`), which has
   unity gain and exact `0°` phase at the geometric band centre `ω₀`.
4. Take the inverse FFT and read only the rightmost causal sample `z[N−1]`:
   - Instantaneous phase: `φ = atan2(Im(z), Re(z)) ∈ (−180°, 180°]` (`0°` = peak, `±180°` = trough).
   - Instantaneous amplitude envelope: `A = |z|`.

Multiplying by a causal filter concentrates the circular-wrap discontinuity at the *left*
edge (`n = 0`), leaving the live *right* edge (`n = N−1`) clean (typically `< 3°` phase
error at band centre).

### Controls

| Control | Purpose |
|---|---|
| **Ch** | Channel to track (auto-picks `Oz` / `O1` / `O2` / `POz` / `Pz` / `Cz` via normalized 10–20 lookup, stripping trailing dots like `Oz..`) |
| **Band presets & edges** | `θ 4–8`, `α 8–12.5` *(default)*, `β 13–30`, `γ 30–45 Hz`, or custom `[low, high]` Hz |
| **Target** | Desired trigger phase (`Peak 0°` *(default)*, `90°`, `Trough 180°`, `-90°`, or custom angle) |
| **Gate** | Minimum instantaneous amplitude `A` (default `2.0` in the channel's true display unit: `µV`, `µV/m²` under CSD, or `a.u.`) required to arm a trigger |
| **Refract** | Minimum refractory interval between consecutive triggers (default `80 ms`) |
| **Triggers** | Show or hide target-phase trigger markers on the band-signal chart (on by default) |
| **Follow** | Mode-bar toggle & floating chart overlay button pinning the graph to the live edge (or offline plot cursor); dragging/scrolling pauses it, zooming keeps it active, and clicking `Follow` or double-clicking snaps back |

The ecHT trace uses band-aware hop sizing (`safe_hop_for_band`) to prevent beta/gamma phase
aliasing, and warns inline if an active IIR filter attenuates or clips the selected ecHT band.
On a live LSL stream or [Live Replay](../live/#live-replay), the polar phase dial (`Peak 0°` /
`Trough 180°` cues + readout card showing `Phase`, `Envelope`, `Triggers (Hz)`, `Cursor`, and
`FFT N`) tracks the live stream edge continuously; on a static file, it scrubs across the 4 s
window with `±0.45 s` hysteresis so hovering inside the window requires zero FFT recomputation.

---

## Riemannian Decoder

Classifies multichannel EEG windows directly from their spatial covariance structure on the
manifold of Symmetric Positive-Definite (`SPD(C)`) matrices.

### How it works

1. **SPD covariance estimation.** Each epoch window `X ∈ R^{C × T}` is summarized by its
   **Ledoit–Wolf analytical shrinkage covariance** (Ledoit & Wolf, 2004):
   `Σ = (1 − α) S + α μ I`, which captures per-channel band power on the diagonal and
   instantaneous spatial co-fluctuations off the diagonal while guaranteeing strict positive
   definiteness even on short windows.
2. **Affine-Invariant Riemannian Metric (AIRM).** Rather than treating covariances as flat
   vectors, distances are measured along geodesics of the curved `SPD(C)` manifold:
   `δ_R(A, B) = ‖log(A^(−1/2) B A^(−1/2))‖_F`. This metric is invariant to any invertible
   spatial mixing (such as electrode impedance changes or linear re-referencing).
3. **Optional unsupervised alignment (`Align`):**
   - **None** — classify raw Ledoit–Wolf covariances directly.
   - **EA (Euclidean Alignment)** (He & Wu, 2020) — whitens each trial by the inverse square
     root of the running arithmetic mean covariance `R̄^(−1/2)` so the average covariance sits
     at the identity `I_C`. Requires zero labels and adapts causally online as new trials arrive.
   - **RPA (Riemannian Procrustes Analysis)** (Rodrigues et al., 2019) — recenters the
     dataset's Riemannian Karcher geometric mean to `I_C` and normalizes its Riemannian
     dispersion to `1.0`.
4. **Classifier (`Decoder`):**
   - **MDM (Minimum Distance to Mean)** (Barachant et al., 2012) — computes one Karcher
     geometric mean `M_k` per class on `SPD(C)` and assigns each new window to the closest
     class prototype by `δ_R(Σ, M_k)`. Zero hyperparameters; works even with very few trials.
   - **TSM + LDA (Tangent Space Mapping + Shrinkage LDA)** (Barachant et al., 2013;
     Blankertz et al., 2011) — projects every covariance into the Euclidean tangent space at
     the global Karcher mean `M` (`s = upper_√2(log(M^(−1/2) Σ M^(−1/2)))`, preserving
     `‖s‖₂ = δ_R(Σ, M)`), then fits an analytical Ledoit–Wolf Shrinkage LDA classifier. When
     tangent dimension `D = C(C+1)/2` exceeds the trial count `N`, Phasic automatically uses
     the exact Woodbury Matrix Inversion Lemma dual formulation so high-channel fits remain
     fast without approximation.
   - **xDAWN + RG (xDAWN Spatial Filters + Riemannian Super-Trials)** (Rivet et al., 2009;
     Barachant & Congedo, 2014) — solves the generalized eigenvalue problem
     `Σ_signal(k) w = λ Σ_total w` for each class's averaged evoked response `P_k`, retains
     the top spatial filters `W_k` and projected evoked templates `E_k = W_k P_k`, and builds
     the super-trial covariance of `[E_0; …; E_{K−1}; W_0 X; …; W_{K−1} X]`. The off-diagonal
     blocks capture exact phase-locked ERP correlation, unlocking **P300 / oddball / ErrP**
     decoding inside the same Riemannian `TSM + LDA` pipeline (with leakage-free per-fold
     fitting in offline CV and online calibration in Live Replay / LSL).

### Offline vs. Live / Replay mode

**On a static recording (offline):**

- When fewer than two non-`BAD_*` event classes have `≥ 2` trials, an empty-state card offers
  direct **`Open Annotations`** and **`Start Live Replay`** actions.
- On first open, Phasic auto-seeds **Motor Imagery** vs. **P300** defaults from annotation
  names, inter-stimulus intervals, and class ratios, and provides one-click **`Preset`** chips:
  **`MI`** (`TSM + LDA`, `0.50–3.50 s`, `Motor ROI`) and **`P300`** (`xDAWN + RG`,
  `0.00–0.80 s`, `P300 ROI`).
- Choose **`ROI`** (`10-20 Auto` ≤20 ch, `Motor ROI` ≤24 ch, `P300 ROI` ≤24 ch, `Visual ROI`
  ≤20 ch, or `All EEG (≤32)` — strictly `ChannelKind::Eeg`, excluding un-interpolated bad
  channels), **`CV`** scheme (**`Strat`** stratified or **`Block`** contiguous chronological
  per-class blocks to prevent overlapping-epoch leakage) with `2–10f` folds, and **`Reject
  BAD_*`** (on by default).
- Choose **`Eval`**: **`Single CV`** for leakage-free K-fold cross-validation, or
  **Cross-Recording Transfer (`→ <target file>`)** when a second recording is open (fits on
  this recording and evaluates on the target with separate unsupervised source/target `EA` or
  `RPA` alignment over matched channels and shared classes).
- Reports **`Balanced`** accuracy, **`Acc`** (`± fold SD`), **Cohen's `κ`**, exact binary
  **`AUC`** (Wilcoxon–Mann–Whitney on out-of-fold probabilities), **Wolpaw `ITR`** (bits/trial;
  bits/min on hover), exact one-sided binomial **`p`** badge, **`Trials`** (`−N BAD` when
  rejected), **`EEG N ch`** (picked names on hover), **per-fold accuracy bars**, a
  high-contrast **Confusion Matrix**, and (for `xDAWN + RG`) a collapsible **`xDAWN Spatial
  Patterns & Prototypes`** panel with smooth `Tps2D` Haufe scalp topomaps and evoked prototype
  waveforms `E_k`.
- Simultaneous preflight hints surface missing filters (`Apply MI 8–30 Hz` / `Apply P300
  0.5–15 Hz`), overlapping epochs (`Switch to Block CV`), skewed classes (`Try xDAWN + RG`),
  low trial counts (`< 5`), and single-recording AIRM invariance.
- The **Class Probability Timeline** overlays unbiased **out-of-fold (OOF) trial dots** (`×` =
  error; target trials in Transfer mode) on top of the in-sample `(fit)` sliding curve.

**On a live LSL stream or Live Replay:**

The decoder runs an explicit **Calibrate → Decode Live** loop with a **`Follow`** toggle (in
both the mode bar and the floating graph overlay) and **`ROI`** selector:

1. **Calibration (`CALIBRATING`):**
   - Incoming event windows `[onset + pre_s .. onset + post_s]` (skipping `BAD_*` spans) are
     shaded directly onto the main EEG trace in staggered 2-lane badges (`CAPTURING · <class>
     <pct>%` while filling, `CAL · <class>` once captured) and onto the rolling 20-second
     timeline below.
   - A compact **segmented calibration-slot meter** tracks captured trials in each class's
     color (hover any slot for its exact timestamp).
   - Use **`Pause calib / Start calib`**, **`Auto-fit at 12 tr`** (`4–100`), **`Fit model`**,
     or the trash icon to control collection, and choose **`Exp | EMA`** (`α = 0.10`) when
     `Align = EA`. Applying a filter preset resets partial calibration cleanly; fit failures
     surface in an explicit banner.
   - On marker-free recordings or raw LSL headsets, use the **Manual cue** buttons (`+ Rest`,
     `+ Task`, editable names) to commit undoable live annotations at the stream head.
2. **Live decoding (`● DECODING LIVE`):**
   - Switch between **`Continuous`** (100 ms sliding window) and **`Event-locked`** (decode
     only on incoming cues — ideal for P300).
   - Displays the learned **class separation** `δ_R`, compact numeric class probability tiles,
     and the rolling probability curve.
   - Paints a live **`DECODE · <class> <pct>%`** bracket `[head − win_len .. head]` on the
     main EEG trace.
   - Whenever a new post-calibration marker completes, updates the running **`Online`** hit
     rate + balanced accuracy, binomial `p` badge (`≥ 4` trials), and **`Recent trials`**
     verdict chip log (hover for timestamp, true/predicted labels, and confidence).
   - If filters, montage, or ROI change after calibration, a staleness banner offers
     **`Recalibrate now`**; clicking **Recalibrate** anchors `calib_start_s` at the current
     stream time so only brand-new windows are collected.

### Paradigm note

- Plain covariance-based **`MDM`** and **`TSM + LDA`** excel on **oscillatory paradigms**
  (Motor Imagery, Rest vs. Task alpha/beta modulation, mental workload) where classes differ
  in spatial band power.
- **`xDAWN + RG`** excels on **phase-locked evoked potentials** (P300 oddball, ErrP,
  stimulus-locked ERPs) where classes differ in time-locked waveform shape rather than
  broadband variance alone.
- When no bandpass filter is active, both Offline and Live Decoder tabs offer one-click
  **Apply MI 8–30 Hz** and **Apply P300 0.5–15 Hz** preset buttons directly in the tip banner.

---

## References

- **Barachant, A., Bonnet, S., Congedo, M., & Jutten, C. (2012).** Multiclass Brain–Computer
  Interface Classification by Riemannian Geometry. *IEEE Transactions on Biomedical
  Engineering*, 59(4), 920–928.
- **Barachant, A., Bonnet, S., Congedo, M., & Jutten, C. (2013).** Classification of
  covariance matrices using a Riemannian-based kernel for BCI applications. *Neurocomputing*,
  112, 172–178.
- **Barachant, A., & Congedo, M. (2014).** A Plug&Play P300 BCI Using Information Geometry.
  *arXiv:1409.0107*.
- **Blankertz, B., Lemm, S., Treder, M., Haufe, S., & Müller, K.-R. (2011).** Single-trial
  analysis and classification of ERP components — A tutorial. *NeuroImage*, 56(2), 814–825.
- **He, H., & Wu, D. (2020).** Transfer Learning for Brain–Computer Interfaces: A Euclidean
  Space Data Alignment Approach. *IEEE Transactions on Biomedical Engineering*, 67(2),
  399–410.
- **Ledoit, O., & Wolf, M. (2004).** A well-conditioned estimator for large-dimensional
  covariance matrices. *Journal of Multivariate Analysis*, 88(2), 365–411.
- **Rivet, B., Souloumiac, A., Attina, V., & Gibert, G. (2009).** xDAWN Algorithm to Enhance
  Evoked Potentials: Application to Brain–Computer Interface. *IEEE Transactions on
  Biomedical Engineering*, 56(8), 2035–2043.
- **Rodrigues, P. L. C., Jutten, C., & Congedo, M. (2019).** Riemannian Procrustes Analysis:
  Transfer Learning for Brain–Computer Interfaces. *IEEE Transactions on Biomedical
  Engineering*, 66(8), 2390–2401.
- **Schreglmann, S. R., Wang, D., Peach, R. L., Li, J., Zhang, X., Latorre, A., Rhodes, E.,
  Panella, E., Cassara, A. M., Boyden, E. S., Bhatia, K. P., Rothwell, J., & Grossman, N.
  (2021).** Non-invasive suppression of essential tremor via phase-locked disruption of its
  temporal coherence. *Nature Communications*, 12, 363.
