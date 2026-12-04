//! BCI pane state: hosts both **Phase Tracker (ecHT)** and **Riemannian
//! Decoder (MDM / TSM + Shrinkage LDA with EA / RPA)** in one analysis pane.
//!
//! - **Phase Tracker** runs instantaneously on the currently visible plot
//!   window (both recorded files and live LSL streams) with zero background
//!   latency.
//! - **Riemannian Decoder** slices peri-event epochs for the chosen event
//!   classes off-thread via `Document::ensure_bci`, runs leakage-free
//!   stratified K-fold cross-validation (`phasic_core::bci::cross_validate`),
//!   and scores a sliding-window class-probability timeline across the file.

use std::collections::{HashMap, HashSet, VecDeque};
use crate::bci::{
    BciAlignKind, BciDecoder, BciDecoderKind, CvReport, EuclideanAligner, RiemannProcrustes,
    Xdawn, DEFAULT_XDAWN_FILTERS,
};
use crate::dsp::FilterSpec;
use crate::linalg::Matrix;
use crate::montage::MontageSpec;

/// Which BCI sub-view is shown inside `Pane::Bci`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BciTab {
    /// Real-time causal Endpoint-Corrected Hilbert Transform (Schreglmann 2021).
    PhaseTracker,
    /// Riemannian MDM / TSM+LDA classifier + EA / RPA alignment (Barachant 2012/2013).
    Decoder,
}

/// Cached output of a background Riemannian BCI evaluation + timeline pass.
pub(crate) struct BciData {
    /// Human-readable event names corresponding to class indices `0..K`.
    pub(crate) class_names:    Vec<String>,
    /// Leakage-free stratified K-fold CV report (accuracy, balanced accuracy, confusion).
    pub(crate) report:         CvReport,
    /// Sliding-window timeline timestamps (seconds from file start).
    pub(crate) timeline_t:     Vec<f64>,
    /// Per-class posterior probabilities along `timeline_t`: `probs[cls][i] ∈ [0, 1]`.
    pub(crate) timeline_probs: Vec<Vec<f64>>,
    /// Event onsets per class for overlaying markers on the probability timeline.
    pub(crate) event_onsets:   Vec<Vec<f64>>,
    /// Number of scalp-EEG channels used to build SPD covariances.
    pub(crate) n_channels:     usize,
    /// Total epochs included across selected classes.
    pub(crate) n_epochs:       usize,
    /// Non-`None` if cross-validation / fitting could not complete (prevents infinite spinner).
    pub(crate) error:          Option<String>,
}

/// Cache key for the Phase Tracker's lazy ecHT window so idle UI frames never
/// re-decode EDF/BDF data or re-run the causal Hilbert transform.
#[derive(Clone, PartialEq)]
pub(crate) struct PhaseTrackerKey {
    pub(crate) ch_idx:       usize,
    pub(crate) band_lo_bits: u64,
    pub(crate) band_hi_bits: u64,
    pub(crate) target_bits:  u64,
    pub(crate) min_amp_bits: u64,
    pub(crate) refr_bits:    u64,
    pub(crate) t0_ms:        i64,
    pub(crate) t1_ms:        i64,
    pub(crate) filters:      Vec<FilterSpec>,
    pub(crate) has_montage:  bool,
    pub(crate) has_ica:      bool,
}

/// Cached causal ecHT trace for [`BciView`].
pub(crate) struct PhaseTrackerCache {
    pub(crate) key:      PhaseTrackerKey,
    pub(crate) times:    Vec<f64>,
    pub(crate) real:     Vec<f64>,
    pub(crate) amp:      Vec<f64>,
    pub(crate) phase:    Vec<f64>,
    pub(crate) triggers: Vec<f64>,
    pub(crate) max_amp:  f64,
    pub(crate) win_len:  usize,
}

/// Cache key for `Document::bci`: any change to classes, decoder, alignment,
/// window, folds, or upstream signal processing triggers a background rebuild.
#[derive(Clone, PartialEq)]
pub(crate) struct BciKey {
    /// Selected event labels (sorted, ≥ 2 classes).
    pub(crate) classes:  Vec<String>,
    /// Matching `(class_idx, onset_s)` pairs so annotation edits invalidate.
    pub(crate) events:   Vec<(usize, f64)>,
    pub(crate) decoder:  BciDecoderKind,
    pub(crate) align:    BciAlignKind,
    pub(crate) pre_s:    f64,
    pub(crate) post_s:   f64,
    pub(crate) n_folds:  usize,
    pub(crate) filters:      Vec<FilterSpec>,
    pub(crate) filter_scope: crate::dsp::FilterScope,
    pub(crate) montage:  Option<MontageSpec>,
    pub(crate) interp:   Option<crate::interp::InterpSpec>,
    pub(crate) ica:      Option<crate::ica::IcaSpec>,
    pub(crate) proj:     Option<Vec<(usize, String)>>,
}

/// One calibration epoch window captured from the live stream for visual display
/// both in the BCI trial strip and shaded directly onto the main EEG plot.
#[derive(Clone, Debug)]
pub(crate) struct CapturedWindow {
    pub(crate) start_s: f64,
    pub(crate) end_s:   f64,
    pub(crate) label:   String,
}

/// Online streaming BCI decoder state (used when `doc.is_live()` — works
/// identically on **Live Replay** and **LSL** streams).
pub(crate) struct LiveBciState {
    /// Whether incoming markers are currently being captured for calibration.
    pub(crate) collecting:       bool,
    /// Auto-fit the model once `target_trials` have been captured.
    pub(crate) auto_fit:         bool,
    /// Target number of calibration trials to collect before auto-fitting.
    pub(crate) target_trials:    usize,
    /// Stream timestamp (s) at which the current calibration session began; markers
    /// with `onset_s < calib_start_s` are ignored so `Recalibrate` / `Clear` collects
    /// genuinely fresh windows instead of re-ingesting old history.
    pub(crate) calib_start_s:    f64,
    /// Editable labels for the two quick manual cue buttons (for marker-free files / LSL).
    pub(crate) cue_a:            String,
    pub(crate) cue_b:            String,
    /// Stable color index assignment per seen label so plot bands & chips always match.
    pub(crate) label_colors:     HashMap<String, usize>,
    /// Exact `[start_s, end_s]` of every captured calibration window (in capture order).
    pub(crate) captured_windows: Vec<CapturedWindow>,
    /// Annotation ids already ingested for calibration or online scoring.
    pub(crate) seen_ann_ids:     HashSet<u64>,
    /// Collected calibration trial covariances, raw epochs (for xDAWN), and class labels.
    pub(crate) calib_covs:       Vec<Matrix>,
    pub(crate) calib_trials:     Vec<Vec<Vec<f64>>>,
    pub(crate) calib_labels:     Vec<String>,
    /// Per-class calibration counts (for live progress UI).
    pub(crate) calib_counts:     HashMap<String, usize>,
    /// Selected scalp-EEG display-channel indices fixed at calibration time.
    pub(crate) picked_ch:        Vec<usize>,
    /// Fitted live model once calibrated (`None` while still collecting).
    pub(crate) model:            Option<BciDecoder>,
    /// Optional fitted xDAWN spatial filter + prototype bank (when decoder is `XdawnRiemann`).
    pub(crate) xdawn:            Option<Xdawn>,
    /// Mean pairwise AIRM Riemannian distance `δ_R(M_i, M_j)` between class Karcher means.
    pub(crate) class_separation: Option<f64>,
    /// Sorted class names corresponding to `model` class indices `0..K`.
    pub(crate) classes:          Vec<String>,
    /// Optional causal online Euclidean Aligner (updates online while decoding!).
    pub(crate) ea:               Option<EuclideanAligner>,
    /// Optional fitted Riemannian Procrustes aligner.
    pub(crate) rpa:              Option<RiemannProcrustes>,
    /// Latest decoded probability distribution `[p_0, ..., p_{K-1}]`.
    pub(crate) latest_probs:     Vec<f64>,
    /// Rolling 20-second probability history `(live_time_s, probs)` for the live ribbon.
    pub(crate) history:          VecDeque<(f64, Vec<f64>)>,
    /// Last live stream timestamp (s) at which a sliding decode step ran.
    pub(crate) last_eval_t:      f64,
    /// Online evaluation accuracy against post-calibration incoming markers.
    pub(crate) online_correct:   usize,
    pub(crate) online_total:     usize,
    /// Per-class `(correct, total)` counts for balanced online accuracy.
    pub(crate) online_per_cls:   Vec<(usize, usize)>,
    /// Minimum calibration trial count across fitted classes (for low-N warning).
    pub(crate) min_calib_class:  usize,
    /// Most recent marker evaluation `(true_label, pred_label, was_correct)`.
    pub(crate) last_verdict:     Option<(String, String, bool)>,
    /// Incoming post-calibration event timestamps per class (for live ribbon ticks).
    pub(crate) recent_events:    Vec<Vec<f64>>,
}

impl Default for LiveBciState {
    fn default() -> Self {
        Self {
            collecting:       true,
            auto_fit:         true,
            target_trials:    12,
            calib_start_s:    0.0,
            cue_a:            "Rest".into(),
            cue_b:            "Task".into(),
            label_colors:     HashMap::new(),
            captured_windows: Vec::new(),
            seen_ann_ids:     HashSet::new(),
            calib_covs:       Vec::new(),
            calib_trials:     Vec::new(),
            calib_labels:     Vec::new(),
            calib_counts:     HashMap::new(),
            picked_ch:        Vec::new(),
            model:            None,
            xdawn:            None,
            class_separation: None,
            classes:          Vec::new(),
            ea:               None,
            rpa:              None,
            latest_probs:     Vec::new(),
            history:          VecDeque::new(),
            last_eval_t:      -1.0,
            online_correct:   0,
            online_total:     0,
            online_per_cls:   Vec::new(),
            min_calib_class:  0,
            last_verdict:     None,
            recent_events:    Vec::new(),
        }
    }
}

impl LiveBciState {
    /// Assign (or look up) a stable palette color index for event `label`.
    pub(crate) fn color_for(&mut self, label: &str) -> usize {
        if let Some(&idx) = self.label_colors.get(label) {
            return idx;
        }
        let next = self.label_colors.len();
        self.label_colors.insert(label.to_string(), next);
        next
    }

    /// Read-only palette color lookup for a previously registered label.
    pub(crate) fn color_of(&self, label: &str) -> usize {
        self.label_colors.get(label).copied().unwrap_or(0)
    }

    /// Reset back to fresh calibration collection starting at `now_s` (preserving
    /// user preferences).  Anchoring `calib_start_s = now_s` ensures already-past
    /// annotations on the live stream are skipped so recalibration collects fresh data.
    pub(crate) fn reset(&mut self, now_s: f64) {
        let tgt      = self.target_trials;
        let auto_fit = self.auto_fit;
        let cue_a    = self.cue_a.clone();
        let cue_b    = self.cue_b.clone();
        *self = Self {
            collecting: true,
            auto_fit,
            target_trials: tgt,
            calib_start_s: now_s.max(0.0),
            cue_a,
            cue_b,
            ..Self::default()
        };
    }

    /// Whether enough calibration data has been collected (≥ 2 classes with ≥ 2 trials each).
    pub(crate) fn can_fit(&self) -> bool {
        self.calib_counts.values().filter(|&&c| c >= 2).count() >= 2
    }

    /// Map a raw multichannel live window `seg[c][t]` into the SPD covariance
    /// expected by the currently fitted live model (super-trial covariance when
    /// xDAWN is active, otherwise Ledoit–Wolf spatial covariance).
    pub(crate) fn featurize_window(&self, seg: &[Vec<f64>]) -> Option<Matrix> {
        if let Some(xd) = &self.xdawn {
            xd.super_trial_cov(seg)
        } else {
            crate::linalg::cov_lwf(seg)
        }
    }

    /// Fit the chosen BCI decoder + alignment on all collected calibration
    /// trials and transition into live decoding mode.
    pub(crate) fn fit_now(&mut self, decoder: BciDecoderKind, align: BciAlignKind) -> bool {
        let mut classes: Vec<String> = self.calib_counts.iter()
            .filter(|&(_, &c)| c >= 2)
            .map(|(k, _)| k.clone())
            .collect();
        classes.sort();
        if classes.len() < 2 {
            return false;
        }

        let (covs, labels, xdawn_opt) = if decoder == BciDecoderKind::XdawnRiemann {
            let mut raw_trials = Vec::new();
            let mut lbls = Vec::new();
            let mut min_t = usize::MAX;
            for (tr, lbl) in self.calib_trials.iter().zip(&self.calib_labels) {
                if let Ok(ci) = classes.binary_search(lbl) {
                    if let Some(t0) = tr.first().map(Vec::len) {
                        min_t = min_t.min(t0);
                        raw_trials.push(tr.clone());
                        lbls.push(ci);
                    }
                }
            }
            if raw_trials.len() < 4 || min_t < 4 || min_t == usize::MAX {
                return false;
            }
            // Harmonize exact sample length if epoch window was edited mid-collection.
            for tr in &mut raw_trials {
                for ch in tr.iter_mut() {
                    ch.truncate(min_t);
                }
            }
            let Some(xd) = Xdawn::fit(&raw_trials, &lbls, DEFAULT_XDAWN_FILTERS) else {
                return false;
            };
            let mut cls_counts = vec![0usize; classes.len()];
            for &y in &lbls { cls_counts[y] += 1; }
            let Some(st_covs) = raw_trials.iter().zip(&lbls)
                .map(|(tr, &y)| xd.super_trial_cov_loo(tr, y, cls_counts[y]))
                .collect::<Option<Vec<_>>>()
            else {
                return false;
            };
            (st_covs, lbls, Some(xd))
        } else {
            let mut c_vec = Vec::new();
            let mut lbls = Vec::new();
            for (c, lbl) in self.calib_covs.iter().zip(&self.calib_labels) {
                if let Ok(ci) = classes.binary_search(lbl) {
                    c_vec.push(c.clone());
                    lbls.push(ci);
                }
            }
            (c_vec, lbls, None)
        };
        if covs.len() < 4 {
            return false;
        }
        let (fit_covs, ea_opt, rpa_opt) = match align {
            BciAlignKind::None => (covs, None, None),
            BciAlignKind::Euclidean => {
                let n_ch = covs[0].rows;
                let mut ea = EuclideanAligner::new(n_ch, None);
                for c in &covs {
                    if ea.update_cov(c).is_none() { return false; }
                }
                let Some(aligned) = covs.iter().map(|c| ea.align_cov(c)).collect::<Option<Vec<_>>>() else {
                    return false;
                };
                (aligned, Some(ea), None)
            }
            BciAlignKind::RiemannProcrustes => {
                let Some(rpa) = RiemannProcrustes::fit(&covs, true) else { return false; };
                let Some(aligned) = covs.iter().map(|c| rpa.transform(c)).collect::<Option<Vec<_>>>() else {
                    return false;
                };
                (aligned, None, Some(rpa))
            }
        };
        let Some(model) = BciDecoder::fit(decoder, &fit_covs, &labels) else {
            return false;
        };

        // Compute mean pairwise AIRM geodesic distance δ_R(M_i, M_j) between
        // class Karcher means as an immediate diagnostic of calibration quality.
        let class_means: Vec<Matrix> = (0..classes.len()).filter_map(|ci| {
            let group: Vec<Matrix> = fit_covs.iter().zip(&labels)
                .filter(|(_, &y)| y == ci)
                .map(|(c, _)| c.clone())
                .collect();
            crate::linalg::karcher_mean(&group, None, 1e-8, 40)
        }).collect();
        let separation = if class_means.len() >= 2 {
            let mut sum = 0.0;
            let mut pairs = 0usize;
            for i in 0..class_means.len() {
                for j in (i + 1)..class_means.len() {
                    if let Some(d) = crate::linalg::riemann_distance(&class_means[i], &class_means[j]) {
                        sum += d;
                        pairs += 1;
                    }
                }
            }
            (pairs > 0).then(|| sum / pairs as f64)
        } else {
            None
        };

        // Sync palette indices to sorted class order so bars, chips & plot bands match.
        for (ci, name) in classes.iter().enumerate() {
            self.label_colors.insert(name.clone(), ci);
        }

        let min_cls = classes.iter()
            .filter_map(|c| self.calib_counts.get(c).copied())
            .min()
            .unwrap_or(0);
        self.latest_probs     = vec![1.0 / classes.len() as f64; classes.len()];
        self.recent_events    = vec![Vec::new(); classes.len()];
        self.online_per_cls   = vec![(0, 0); classes.len()];
        self.min_calib_class  = min_cls;
        self.classes          = classes;
        self.model            = Some(model);
        self.xdawn            = xdawn_opt;
        self.class_separation = separation;
        self.ea               = ea_opt;
        self.rpa              = rpa_opt;
        self.collecting       = false;
        self.history.clear();
        self.last_eval_t      = -1.0;
        self.online_correct   = 0;
        self.online_total     = 0;
        self.last_verdict     = None;
        true
    }
}

/// Viewport-less BCI pane targeting `doc`.
pub(crate) struct BciView {
    pub(crate) doc:              super::DocId,
    pub(crate) tab:              BciTab,
    // ── Phase Tracker (ecHT) controls ─────────────────────────────────────────
    /// Selected display-channel index (`None` → auto-pick occipital/central EEG).
    pub(crate) phase_ch:         Option<usize>,
    /// Bandpass edges (Hz) for causal ecHT (default 8.0–12.5 Hz alpha).
    pub(crate) band_lo_hz:       f64,
    pub(crate) band_hi_hz:       f64,
    /// Target phase in degrees ∈ (−180, 180] for causal trigger detection.
    pub(crate) target_deg:       f64,
    /// Minimum amplitude threshold (in signal units, e.g. µV) to arm trigger.
    pub(crate) min_amp:          f64,
    /// Minimum refractory interval between consecutive triggers (s).
    pub(crate) refractory_s:     f64,
    /// Whether to overlay vertical phase-trigger markers on the ecHT trace.
    pub(crate) show_triggers:    bool,
    /// Cached ecHT window so idle UI frames don't re-decode or re-run ecHT.
    pub(crate) phase_cache:      Option<PhaseTrackerCache>,
    // ── Riemannian Decoder controls ───────────────────────────────────────────
    pub(crate) decoder:          BciDecoderKind,
    pub(crate) align:            BciAlignKind,
    /// Event labels selected as classes (empty until auto-seeded from annotations).
    pub(crate) selected_classes: Vec<String>,
    /// Epoch window relative to event onset (s).
    pub(crate) pre_s:            f64,
    pub(crate) post_s:           f64,
    /// Number of stratified CV folds (offline mode).
    pub(crate) n_folds:          usize,
    /// Streaming calibration + live decoding state (active on live / replay docs).
    pub(crate) live:             LiveBciState,
    /// Optional one-shot plot navigation.
    pub(crate) pending_nav:      Option<crate::ui::plotnav::Nav>,
}

impl BciView {
    pub(crate) fn new(doc: super::DocId) -> Self {
        Self {
            doc,
            tab:              BciTab::PhaseTracker,
            phase_ch:         None,
            band_lo_hz:       8.0,
            band_hi_hz:       12.5,
            target_deg:       0.0,
            min_amp:          2.0,
            refractory_s:     0.08,
            show_triggers:    true,
            phase_cache:      None,
            decoder:          BciDecoderKind::TangentSpaceLda,
            align:            BciAlignKind::Euclidean,
            selected_classes: Vec::new(),
            pre_s:            0.0,
            post_s:           0.8,
            n_folds:          5,
            live:             LiveBciState::default(),
            pending_nav:      None,
        }
    }
}
