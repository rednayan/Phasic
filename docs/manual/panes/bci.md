---
title: BCI pane
description: Real-time causal phase tracking (ecHT) and Riemannian geometry BCI decoding (MDM, TSM + Shrinkage LDA, EA, RPA).
---

# BCI pane

```
Tab:        BCI · file name
Opened by:  + View ▸ BCI, or automatically on Replay, or BCI in the live bar
Requires:   a scalp-EEG channel; no feature flag (pure Rust, zero ONNX)
Applies to: scalp EEG channels (up to 20 evenly-spaced channels for Riemannian covariances)
```

The BCI pane hosts Phasic's deterministic, zero-ONNX brain-computer interface algorithms in
two tabs:

1. **Phase Tracker (ecHT)** — real-time causal instantaneous phase and amplitude envelope
   estimation with a polar phase dial and target-phase trigger detector.
2. **Riemannian Decoder** — SPD-manifold classification (**MDM** and **Tangent Space Mapping
   + Shrinkage LDA**) with unsupervised cross-session alignment (**Euclidean Alignment** and
   **Riemannian Procrustes Analysis**), running both as offline stratified cross-validation
   and as an online live/replay decoder.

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
| **Ch** | Channel to track (defaults to `Oz` / `O1` / `Pz` / `Cz` when present) |
| **Band presets & edges** | `θ 4–8`, `α 8–12.5`, `β 13–30`, `γ 30–45 Hz`, or custom `[low, high]` Hz |
| **Target** | Desired trigger phase (`Peak 0°`, `90°`, `Trough 180°`, `-90°`, or custom angle) |
| **Gate (µV)** | Minimum instantaneous amplitude `A` required to arm a trigger (suppresses noise triggers during flat/low-power stretches) |
| **Refract (ms)** | Minimum refractory interval between consecutive triggers |
| **Triggers** | Show or hide target-phase trigger markers on the band-signal chart |

On a live LSL stream or [Live Replay](../live/#live-replay), the polar phase dial tracks the
live stream head continuously; on a static file, it follows the plot cursor.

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

- Select two or more event classes (at least 2 trials each), choose the epoch window,
  decoder, alignment, and fold count.
- Phasic runs leakage-free **stratified K-fold cross-validation** in the background (fitting
  alignment strictly inside each training fold) and reports **Accuracy**, **Balanced
  Accuracy**, **Chance**, a color-coded **Confusion Matrix**, and a whole-recording sliding
  **Class Probability Timeline**.

**On a live LSL stream or Live Replay:**

The decoder runs an explicit **Calibrate → Decode Live** loop:

1. **Calibration (`CALIBRATING`):**
   - Incoming event windows `[onset + pre_s .. onset + post_s]` are shaded directly onto the
     main EEG trace (`CAPTURING · <class>` while filling, `CAL · <class>` once captured) and
     onto the rolling 20-second timeline below.
   - A compact **segmented calibration-slot meter** tracks captured trials in each class's
     color (hover any slot for its exact timestamp).
   - Use **Pause calib / Start calib**, **Auto-fit at N tr**, **Fit model**, or **Clear** to
     control collection. On marker-free recordings or raw LSL headsets, use the **Manual cue**
     buttons (`+ Rest`, `+ Task`, editable names) to drop live markers at the stream head.
2. **Live decoding (`● DECODING LIVE`):**
   - Displays the learned **class separation** `δ_R` (mean pairwise AIRM geodesic distance
     between class Karcher means), compact numeric class probability tiles, and the rolling
     probability curve.
   - Paints a live green **`DECODE`** bracket `[head − win_len .. head]` on the main EEG
     trace showing the exact slice currently feeding the classifier.
   - Whenever a new post-calibration marker completes, updates the running **Online** hit
     rate and `✓ / ✗` verdict.
   - Clicking **Recalibrate** anchors `calib_start_s` at the current stream time so past
     history is ignored and only brand-new windows are collected.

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
