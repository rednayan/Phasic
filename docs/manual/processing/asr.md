---
title: ASR
description: Artifact Subspace Reconstruction — continuous cleaning of high-amplitude transients.
---

# ASR — Artifact Subspace Reconstruction

```
Panel:      Tools ▸ ASR
Requires:   (no feature flag)
Applies to: good scalp EEG channels only (flagged bad channels excluded)
```

ASR removes high-amplitude transient artifacts — movement, muscle bursts, electrode pops —
without removing the segments that contain them. Rather than rejecting bad stretches, it
reconstructs the corrupted part of the signal from the part that is still clean.

It defaults to **`20.0 σ`** (Chang et al., 2020 / EEGLAB v2 standard; range `3.0..=50.0 σ`
with **`5 σ` / `10 σ` / `20 σ` / `30 σ`** preset chips) and supports two variants selectable
from the **Metric** toggle (`Euclidean | rASR`) in `Tools ▸ ASR`, in recipes, and directly
from the live/replay bar:

- **Euclidean ASR** — the original method of Mullen et al. (2015), as implemented in EEGLAB's
  `clean_rawdata`.
- **Riemannian ASR (`rASR`)** — the manifold-aware modification of Blum et al. (2019), which
  replaces Euclidean block covariance estimation with shrinkage-regularized covariances and the
  Riemannian geometric median on the symmetric positive-definite (SPD) manifold.

## How it works

**Calibration (`Source`: `Auto` | `Manual`).** **`Auto`** runs EEGLAB's `clean_windows`
auto-calibration (surveying up to `300 s` / `120 s` clean budget, hiding `Start`/`Length`)
with Kothe's 13-beta truncated generalized-Gaussian `fit_eeg_distribution` (surviving up to
50% artifact contamination). **`Manual`** lets you bracket a clean `Start`/`Length` window
(capped at `min(dur, 300 s)`), shaded on the plot as **`ASR REF`**.

**Processing.** Detection uses Kothe perceptual spectral shaping (even-reflection zero-phase
RBJ biquads) and rank-safe `pinv` (`1e-11 · λ_max` floor) while applying `(R − I) · hp` to
unshaped `0.5 Hz` HP so DC offset and clean spectrum pass through undisturbed. Windows that
look normal pass through untouched. The drawer displays a QC summary card (`Cleaned · N scalp
EEG · B bad excl. · M non-EEG excl.`, `Modified %`, `Var retained %` with an amber `< 80%`
advisory), live `%` progress, and cooperative cancellation.

The effect is that an artifact is removed while the underlying brain activity recorded at the
same moment is preserved as far as the clean subspace allows.

### Euclidean ASR vs. Riemannian ASR (`rASR`)

Standard Euclidean ASR averages sample covariances with an element-wise median and scales
component thresholds using Euclidean statistics. On clean resting calibration data this works
well, but severe non-Gaussian bursts (walking, jaw clenches, mobile dry-EEG movement) can
pull Euclidean covariance estimates away from the true clean manifold.

**`rASR`** operates directly on the Riemannian manifold `SPD(C)` of `C × C`
symmetric positive-definite covariance matrices:

1. Each calibration window's covariance is regularized with **Ledoit–Wolf shrinkage** so it
   stays strictly positive-definite even with short windows or many channels.
2. The reference covariance `M` is computed as the **Riemannian geometric median** (via
   Weiszfeld iteration under the Affine-Invariant Riemannian Metric, AIRM), which is far less
   sensitive to outlier bursts than an arithmetic or Euclidean mean.
3. Component thresholds are estimated from robust median/MAD statistics in the tangent space
   around `M`, after which the same subspace projection reconstructs corrupted windows.

During a live LSL stream or [Live Replay](../live/index.md#live-replay), the live bar's
**`rASR`** button lets you hot-swap between Euclidean ASR and `rASR` without interrupting the
stream.

## Scoped to good scalp EEG

**ASR acts only on good scalp EEG channels.** Flagged bad channels (interpolated downstream)
and non-EEG channels pass through completely untouched.

This is not a simplification — it is required for correctness. ASR learns a covariance model
of normal activity, and an ECG channel's QRS complexes are large, regular and entirely normal
for that channel. Including one would teach the model that such excursions are ordinary, and
it would then fail to clean genuine EEG artifacts of comparable amplitude.

A recording with no scalp EEG has nothing for ASR to clean.

## Where it sits

ASR runs immediately **after ZapLine-plus** (when both are enabled; Klug & Kloosterman, 2022)
and **before** bad-channel interpolation, montage, ICA, and filters: `raw → ZapLine-plus →
ASR → interpolation → …`.

It is transparent to the channel set — same count, order and names.

## Live and offline

ASR runs on both a recorded file and a live stream. On live/replay streams, use the live
bar's `Calibrate / Stop calibration / Recalibrate` controls (`(rec ≥15s)` guidance); Phasic
caches up to `120 s` of trailing reference data so cutoff and `Euclidean ↔ rASR` hot-swaps
survive even after the 5-minute live ring rolls over, and invalidates cleanly on bad-channel
edits.

The streaming implementation maintains continuity across window boundaries; chunked
processing gives the same result as processing the signal in one pass, and this is covered by
the test suite.

## Things to know

**Calibration can fail.** If no sufficiently clean reference stretch can be found, ASR
surfaces an explicit amber warning banner in the QC card and installs no overlay.

**Export length/channel validation.** On export, a channel-count or sample-length mismatch
between the materialized ASR buffer and source is never silently ignored — export refuses
with an explicit error.

**Aggressive settings remove real signal.** ASR cannot distinguish an artifact from unusual
but genuine activity beyond what the covariance model captures. A threshold tight enough to
remove every artifact will also attenuate real high-amplitude events.

## References

- **Euclidean ASR & `fit_eeg_distribution`:** Mullen, T. R., Kothe, C. A. E., Chi, Y. M., Ojeda, A., Kerth, T., Makeig, S., Jung, T.-P., & Cauwenberghs, G. (2015). Real-time neuroimaging and cognitive monitoring using wearable dry EEG. *IEEE Transactions on Biomedical Engineering*, 62(11), 2553–2567; Chang, C.-Y., Hsu, S.-H., Pion-Tonachini, L., & Jung, T.-P. (2020). Evaluation of Artifact Subspace Reconstruction for Automatic Artifact Components Removal in Multi-Channel EEG Recordings. *IEEE TBME*, 67(4), 1114–1121.
- **Riemannian ASR (`rASR`):** Blum, S., Jacobsen, N. S. J., Bleichner, M. G., & Debener, S. (2019). A Riemannian modification of artifact subspace reconstruction for EEG artifact handling. *Frontiers in Human Neuroscience*, 13, 141.
- **Shrinkage Covariance:** Ledoit, O., & Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. *Journal of Multivariate Analysis*, 88(2), 365–411.
