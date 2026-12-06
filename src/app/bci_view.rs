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
use std::sync::Arc;
use crate::bci::{
    BciAlignKind, BciDecoder, BciDecoderKind, CvReport, CvScheme, EuclideanAligner,
    RiemannProcrustes, Xdawn, DEFAULT_XDAWN_FILTERS,
};
use crate::dsp::{FilterScope, FilterSpec};
use crate::io::SignalSource;
use crate::linalg::Matrix;
use crate::montage::{CommonRef, MontageChannel, MontageSpec};

/// Scalp ROI / channel-selection preset for BCI SPD covariance estimation.
/// Replaces arbitrary index-stride subsampling (`k * len / 20`) that can miss
/// sensorimotor (`C3/Cz/C4`) or P300 (`Pz/POz`) landmarks on 64-ch caps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum BciChannelRoi {
    /// Canonical 10-20 scalp landmarks (up to 20 ch), backfilled evenly.
    #[default]
    Auto1020,
    /// Sensorimotor strip (`C3/Cz/C4`, `FC*`, `CP*`, `F3/Fz/F4`, `P3/Pz/P4`, up to 24 ch).
    Motor,
    /// Midline & parieto-occipital ERP array (`Fz/Cz/Pz/POz/Oz`, `P*`, `PO*`, `O*`, up to 24 ch).
    P300,
    /// Occipital / parieto-occipital visual array (`Oz/O1/O2/PO*`, `Iz`, `P*`, up to 20 ch).
    Visual,
    /// All eligible scalp EEG channels (capped at 32 for interactive eigen speed).
    AllEeg,
}

impl BciChannelRoi {
    pub(crate) const ALL: [Self; 5] = [
        Self::Auto1020,
        Self::Motor,
        Self::P300,
        Self::Visual,
        Self::AllEeg,
    ];

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Auto1020 => "10-20 Auto",
            Self::Motor    => "Motor ROI",
            Self::P300     => "P300 ROI",
            Self::Visual   => "Visual ROI",
            Self::AllEeg   => "All EEG (≤32)",
        }
    }

    pub(crate) fn tooltip(self) -> &'static str {
        match self {
            Self::Auto1020 => "Canonical 10-20 scalp landmarks (up to 20 EEG ch) — balanced whole-head coverage",
            Self::Motor    => "Sensorimotor strip (C3/Cz/C4, FC*, CP*) — ideal for Motor Imagery ERD/ERS",
            Self::P300     => "Midline & parieto-occipital array (Fz/Cz/Pz/POz/Oz, P*, PO*) — ideal for P300 / ERP",
            Self::Visual   => "Occipital & parieto-occipital array (Oz/O1/O2/PO*/Iz) — ideal for visual/alpha tasks",
            Self::AllEeg   => "All eligible scalp EEG channels (evenly capped at 32 for fast SPD eigen)",
        }
    }

    /// Select an ordered subset of `(display_idx, name)` from eligible EEG candidates.
    pub(crate) fn select_channels(self, candidates: &[(usize, String)]) -> Vec<(usize, String)> {
        if candidates.len() <= 2 {
            return candidates.to_vec();
        }
        let evenly = |pool: &[(usize, String)], cap: usize| -> Vec<(usize, String)> {
            if pool.len() <= cap {
                pool.to_vec()
            } else {
                (0..cap).map(|k| pool[k * pool.len() / cap].clone()).collect()
            }
        };
        if self == Self::AllEeg {
            return evenly(candidates, 32);
        }

        let (landmarks, cap, backfill): (&[&str], usize, bool) = match self {
            Self::Auto1020 => (
                &[
                    "fp1", "fp2", "f7", "f3", "fz", "f4", "f8", "t7", "t3", "c3", "cz", "c4",
                    "t8", "t4", "p7", "t5", "p3", "pz", "p4", "p8", "t6", "o1", "oz", "o2", "poz",
                ],
                20,
                true,
            ),
            Self::Motor => (
                &[
                    "c3", "cz", "c4", "c1", "c2", "c5", "c6", "fc3", "fcz", "fc4", "fc1", "fc2",
                    "cp3", "cpz", "cp4", "cp1", "cp2", "f3", "fz", "f4", "p3", "pz", "p4",
                ],
                24,
                false,
            ),
            Self::P300 => (
                &[
                    "fz", "cz", "pz", "poz", "oz", "p3", "p4", "p7", "p8", "po3", "po4", "po7",
                    "po8", "o1", "o2", "cpz", "cp3", "cp4", "fcz", "c3", "c4", "p1", "p2",
                ],
                24,
                false,
            ),
            Self::Visual => (
                &[
                    "oz", "o1", "o2", "poz", "po3", "po4", "po7", "po8", "iz", "pz", "p3", "p4",
                    "p7", "p8", "p1", "p2",
                ],
                20,
                false,
            ),
            Self::AllEeg => unreachable!(),
        };

        let mut picked: Vec<(usize, String)> = Vec::new();
        let mut used: HashSet<usize> = HashSet::new();
        for &(idx, ref name) in candidates {
            let key = crate::topo::match_key(name);
            if landmarks.iter().any(|&lm| lm.eq_ignore_ascii_case(&key)) {
                picked.push((idx, name.clone()));
                used.insert(idx);
                if picked.len() >= cap {
                    break;
                }
            }
        }
        if picked.len() < 2 {
            return evenly(candidates, 20);
        }
        if backfill && picked.len() < cap && candidates.len() > picked.len() {
            let rest: Vec<(usize, String)> = candidates
                .iter()
                .filter(|(idx, _)| !used.contains(idx))
                .cloned()
                .collect();
            let need = cap - picked.len();
            picked.extend(evenly(&rest, need));
        }
        picked
    }
}

/// Parameters scheduled from `Pane::Bci` to `Document::ensure_bci`.
#[derive(Clone, Debug)]
pub(crate) struct BciRequest {
    pub(crate) doc:             super::DocId,
    pub(crate) classes:         Vec<String>,
    pub(crate) decoder:         BciDecoderKind,
    pub(crate) align:           BciAlignKind,
    pub(crate) pre_s:           f64,
    pub(crate) post_s:          f64,
    pub(crate) n_folds:         usize,
    pub(crate) roi:             BciChannelRoi,
    pub(crate) cv_scheme:       CvScheme,
    pub(crate) reject_bad:      bool,
    pub(crate) transfer_target: Option<super::DocId>,
}

/// Cache-key fingerprint of the target document in Cross-Recording Transfer mode.
#[derive(Clone, PartialEq)]
pub(crate) struct TransferKey {
    pub(crate) doc_id:       super::DocId,
    pub(crate) events:       Vec<(usize, f64)>,
    pub(crate) bad_spans:    Vec<(u64, u64)>,
    pub(crate) ch_kinds_sig: u64,
    pub(crate) filters:      Vec<FilterSpec>,
    pub(crate) filter_scope: FilterScope,
    pub(crate) montage:      Option<MontageSpec>,
    pub(crate) interp:       Option<crate::interp::InterpSpec>,
    pub(crate) ica:          Option<crate::ica::IcaSpec>,
    pub(crate) proj:         Option<Vec<(usize, String)>>,
    pub(crate) src_ptr:      usize,
}

/// Immutable snapshot of a target document passed into `Document::ensure_bci`
/// for Cross-Recording Transfer (`Train on source → Test on target`) without
/// double-borrowing `App::documents`.
pub(crate) struct TransferSnapshot {
    pub(crate) name:              String,
    pub(crate) key:               TransferKey,
    pub(crate) src:               Arc<dyn SignalSource>,
    pub(crate) sfreq:             f32,
    pub(crate) dur:               f64,
    pub(crate) montage_c:         Option<Vec<MontageChannel>>,
    pub(crate) fast:              Option<CommonRef>,
    pub(crate) filter_mask:       Vec<bool>,
    pub(crate) filters:           Vec<FilterSpec>,
    pub(crate) eligible_channels: Vec<(usize, String)>,
    pub(crate) bad_spans:         Vec<(f64, f64)>,
}

/// Fitted xDAWN spatial patterns (Haufe 2014) and projected evoked prototypes
/// ready for topomap & waveform inspection in the BCI pane.
#[derive(Clone)]
pub(crate) struct XdawnVis {
    pub(crate) class_names: Vec<String>,
    pub(crate) ch_names:    Vec<String>,
    pub(crate) times_s:     Vec<f64>,
    /// `patterns[cls][f][ch]` — Haufe spatial pattern weights.
    pub(crate) patterns:    Vec<Vec<Vec<f32>>>,
    /// `prototypes[cls][f][t]` — projected evoked prototype waveform `E_k`.
    pub(crate) prototypes:  Vec<Vec<Vec<f64>>>,
}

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
    pub(crate) class_names:          Vec<String>,
    /// Leakage-free K-fold CV (or Cross-Recording Transfer) report.
    pub(crate) report:               CvReport,
    /// Sliding-window timeline timestamps (seconds from file start).
    pub(crate) timeline_t:           Vec<f64>,
    /// Per-class posterior probabilities along `timeline_t`: `probs[cls][i] ∈ [0, 1]`.
    pub(crate) timeline_probs:       Vec<Vec<f64>>,
    /// Event onsets per class for overlaying markers on the probability timeline.
    pub(crate) event_onsets:         Vec<Vec<f64>>,
    /// Out-of-fold (or target-domain) trial points `(onset_s, true_ci, pred_ci, p_true)`.
    pub(crate) oof_points:           Vec<(f64, usize, usize, f64)>,
    /// Number of scalp-EEG channels used to build SPD covariances.
    pub(crate) n_channels:           usize,
    /// Exact picked EEG channel names (for tooltip inspection).
    pub(crate) ch_names:             Vec<String>,
    /// Total epochs included across selected classes.
    pub(crate) n_epochs:             usize,
    /// Minimum consecutive trial onset interval (s) — detects overlapping epochs.
    pub(crate) min_isi_s:            Option<f64>,
    /// Median trial interval (s) — used to convert ITR bits/trial into bits/min.
    pub(crate) median_interval_s:    Option<f64>,
    /// Number of epochs skipped because they overlapped a `BAD_*` annotation.
    pub(crate) rejected_bad_n:       usize,
    /// Spatial patterns & evoked prototypes when `decoder == XdawnRiemann`.
    pub(crate) xdawn_vis:            Option<XdawnVis>,
    /// Target recording display name when evaluated in Cross-Recording Transfer mode.
    pub(crate) transfer_target_name: Option<String>,
    /// Non-`None` if cross-validation / fitting could not complete (prevents infinite spinner).
    pub(crate) error:                Option<String>,
}

/// Cache key for the Phase Tracker's lazy ecHT window so idle UI frames and
/// cursor hovers inside the buffered window never re-decode or re-run FFTs.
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
    pub(crate) filter_scope: FilterScope,
    pub(crate) montage:      Option<MontageSpec>,
    pub(crate) interp:       Option<crate::interp::InterpSpec>,
    pub(crate) ica:          Option<crate::ica::IcaSpec>,
    pub(crate) ch_kinds_sig: u64,
    pub(crate) src_ptr:      usize,
}

impl PhaseTrackerKey {
    /// True when everything *except* the time window `[t0_ms, t1_ms]` matches.
    pub(crate) fn same_processing(&self, other: &Self) -> bool {
        self.ch_idx == other.ch_idx
            && self.band_lo_bits == other.band_lo_bits
            && self.band_hi_bits == other.band_hi_bits
            && self.target_bits == other.target_bits
            && self.min_amp_bits == other.min_amp_bits
            && self.refr_bits == other.refr_bits
            && self.filters == other.filters
            && self.filter_scope == other.filter_scope
            && self.montage == other.montage
            && self.interp == other.interp
            && self.ica == other.ica
            && self.ch_kinds_sig == other.ch_kinds_sig
            && self.src_ptr == other.src_ptr
    }
}

/// Cached causal ecHT trace for [`BciView`].
pub(crate) struct PhaseTrackerCache {
    pub(crate) key:      PhaseTrackerKey,
    pub(crate) t0:       f64,
    pub(crate) t1:       f64,
    pub(crate) times:    Vec<f64>,
    pub(crate) real:     Vec<f64>,
    pub(crate) amp:      Vec<f64>,
    pub(crate) phase:    Vec<f64>,
    pub(crate) triggers: Vec<f64>,
    pub(crate) max_amp:  f64,
    pub(crate) win_len:  usize,
}

/// Cache key for `Document::bci`: any change to classes, decoder, alignment,
/// window, folds, ROI, CV scheme, BAD rejection, transfer target, or upstream
/// signal processing triggers a background rebuild.
#[derive(Clone, PartialEq)]
pub(crate) struct BciKey {
    /// Selected event labels (sorted, ≥ 2 classes).
    pub(crate) classes:      Vec<String>,
    /// Matching `(class_idx, onset_s)` pairs so annotation edits invalidate.
    pub(crate) events:       Vec<(usize, f64)>,
    pub(crate) decoder:      BciDecoderKind,
    pub(crate) align:        BciAlignKind,
    pub(crate) pre_s:        f64,
    pub(crate) post_s:       f64,
    pub(crate) n_folds:      usize,
    pub(crate) roi:          BciChannelRoi,
    pub(crate) cv_scheme:    CvScheme,
    pub(crate) reject_bad:   bool,
    pub(crate) bad_spans:    Vec<(u64, u64)>,
    pub(crate) filters:      Vec<FilterSpec>,
    pub(crate) filter_scope: FilterScope,
    pub(crate) montage:      Option<MontageSpec>,
    pub(crate) interp:       Option<crate::interp::InterpSpec>,
    pub(crate) ica:          Option<crate::ica::IcaSpec>,
    pub(crate) proj:         Option<Vec<(usize, String)>>,
    pub(crate) ch_kinds_sig: u64,
    pub(crate) src_ptr:      usize,
    pub(crate) transfer:     Option<TransferKey>,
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
    /// Matching display-channel names fixed at calibration time.
    pub(crate) picked_names:     Vec<String>,
    /// Signal-pipeline fingerprint captured on first calibration window so mid-session
    /// filter/montage/ROI changes surface a clear recalibration warning.
    pub(crate) pipeline_sig:     Option<u64>,
    /// Last failure reason from `fit_now`, surfaced in the UI instead of silent no-op.
    pub(crate) fit_error:        Option<String>,
    /// Optional exponential forgetting factor `α` for online EA (`None` = expanding mean).
    pub(crate) ea_ema_alpha:     Option<f64>,
    /// When `true`, skip continuous 100 ms sliding polling between cues (ideal for P300).
    pub(crate) event_locked_only: bool,
    /// Rolling log of recent post-calibration trial verdicts `(onset_s, true, pred, ok, conf)`.
    pub(crate) verdict_log:      VecDeque<(f64, String, String, bool, f64)>,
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
            picked_names:     Vec::new(),
            pipeline_sig:     None,
            fit_error:        None,
            ea_ema_alpha:     None,
            event_locked_only: false,
            verdict_log:      VecDeque::new(),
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

    /// Read-only lookup returning `None` if `label` has never been captured
    /// (used for manual-cue buttons so typing never mutates `label_colors`).
    pub(crate) fn existing_color(&self, label: &str) -> Option<usize> {
        self.label_colors.get(label).copied()
    }

    /// Reset back to fresh calibration collection starting at `now_s` (preserving
    /// user preferences).  Anchoring `calib_start_s = now_s` ensures already-past
    /// annotations on the live stream are skipped so recalibration collects fresh data.
    pub(crate) fn reset(&mut self, now_s: f64) {
        let tgt      = self.target_trials;
        let auto_fit = self.auto_fit;
        let cue_a    = self.cue_a.clone();
        let cue_b    = self.cue_b.clone();
        let ea_ema   = self.ea_ema_alpha;
        let ev_only  = self.event_locked_only;
        *self = Self {
            collecting: true,
            auto_fit,
            target_trials: tgt,
            calib_start_s: now_s.max(0.0),
            cue_a,
            cue_b,
            ea_ema_alpha: ea_ema,
            event_locked_only: ev_only,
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
        self.fit_error = None;
        let mut classes: Vec<String> = self.calib_counts.iter()
            .filter(|&(_, &c)| c >= 2)
            .map(|(k, _)| k.clone())
            .collect();
        classes.sort();
        if classes.len() < 2 {
            self.fit_error = Some("Need at least 2 classes with ≥ 2 calibration trials each.".into());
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
                self.fit_error = Some("xDAWN needs ≥ 4 valid epochs (≥ 4 samples each).".into());
                return false;
            }
            for tr in &mut raw_trials {
                for ch in tr.iter_mut() {
                    ch.truncate(min_t);
                }
            }
            let Some(xd) = Xdawn::fit(&raw_trials, &lbls, DEFAULT_XDAWN_FILTERS) else {
                self.fit_error = Some("xDAWN spatial filter fit failed (signal may be flat or rank-deficient).".into());
                return false;
            };
            let mut cls_counts = vec![0usize; classes.len()];
            for &y in &lbls { cls_counts[y] += 1; }
            let Some(st_covs) = raw_trials.iter().zip(&lbls)
                .map(|(tr, &y)| xd.super_trial_cov_loo(tr, y, cls_counts[y]))
                .collect::<Option<Vec<_>>>()
            else {
                self.fit_error = Some("xDAWN super-trial covariance estimation failed.".into());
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
            self.fit_error = Some("Need at least 4 valid calibration trials to fit.".into());
            return false;
        }
        let (fit_covs, ea_opt, rpa_opt) = match align {
            BciAlignKind::None => (covs, None, None),
            BciAlignKind::Euclidean => {
                let n_ch = covs[0].rows;
                let mut ea = EuclideanAligner::new(n_ch, self.ea_ema_alpha);
                for c in &covs {
                    if ea.update_cov(c).is_none() {
                        self.fit_error = Some("Euclidean alignment failed (degenerate covariance).".into());
                        return false;
                    }
                }
                let Some(aligned) = covs.iter().map(|c| ea.align_cov(c)).collect::<Option<Vec<_>>>() else {
                    self.fit_error = Some("Euclidean alignment transform failed.".into());
                    return false;
                };
                (aligned, Some(ea), None)
            }
            BciAlignKind::RiemannProcrustes => {
                let Some(rpa) = RiemannProcrustes::fit(&covs, true) else {
                    self.fit_error = Some("Riemannian Procrustes alignment failed.".into());
                    return false;
                };
                let Some(aligned) = covs.iter().map(|c| rpa.transform(c)).collect::<Option<Vec<_>>>() else {
                    self.fit_error = Some("Riemannian Procrustes transform failed.".into());
                    return false;
                };
                (aligned, None, Some(rpa))
            }
        };
        let Some(model) = BciDecoder::fit(decoder, &fit_covs, &labels) else {
            self.fit_error = Some("Riemannian decoder fit failed on the collected trials.".into());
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
        self.verdict_log.clear();
        self.fit_error        = None;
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
    /// Number of stratified/block CV folds (offline mode).
    pub(crate) n_folds:          usize,
    /// Scalp ROI / channel-selection preset.
    pub(crate) roi:              BciChannelRoi,
    /// Cross-validation folding scheme (Stratified vs chronological Block).
    pub(crate) cv_scheme:        CvScheme,
    /// Exclude epochs overlapping `BAD_*` artifact annotations (MNE standard).
    pub(crate) reject_bad:       bool,
    /// Optional target document for Cross-Recording Transfer (`Train on doc → Test on target`).
    pub(crate) transfer_target:  Option<super::DocId>,
    /// Whether paradigm defaults (MI vs P300) have been auto-seeded once on first open.
    pub(crate) paradigm_seeded:  bool,
    /// Collapsible plain-language BCI concept guide drawer.
    pub(crate) show_guide:       bool,
    /// Streaming calibration + live decoding state (active on live / replay docs).
    pub(crate) live:             LiveBciState,
    /// Follow the live edge (or offline plot cursor window) on the Phase Tracker ecHT chart.
    pub(crate) phase_follow:     bool,
    /// Follow the live edge on the Live/Replay Riemannian Decoder probability timeline.
    pub(crate) live_follow:      bool,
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
            roi:              BciChannelRoi::Auto1020,
            cv_scheme:        CvScheme::Stratified,
            reject_bad:       true,
            transfer_target:  None,
            paradigm_seeded:  false,
            show_guide:       false,
            live:             LiveBciState::default(),
            phase_follow:     true,
            live_follow:      true,
            pending_nav:      None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roi_selection_prioritizes_canonical_landmarks() {
        let names = [
            "Fp1", "AF7", "AF3", "F1", "F3", "F5", "F7", "FT7", "FC5", "FC3", "FC1",
            "C1", "C3", "C5", "T7", "TP7", "CP5", "CP3", "CP1", "P1", "P3", "P5", "P7",
            "PO7", "PO3", "O1", "Iz", "Oz", "POz", "Pz", "CPz", "Fpz", "Fp2", "AF8",
            "Fz", "Cz", "C4", "C2", "C6", "FC4", "FCz", "CP4", "P4", "O2",
        ];
        let cands: Vec<(usize, String)> = names.iter().enumerate().map(|(i, s)| (i, (*s).into())).collect();

        let motor = BciChannelRoi::Motor.select_channels(&cands);
        let motor_names: Vec<&str> = motor.iter().map(|(_, n)| n.as_str()).collect();
        assert!(motor_names.contains(&"C3"));
        assert!(motor_names.contains(&"Cz"));
        assert!(motor_names.contains(&"C4"));
        assert!(!motor_names.contains(&"Fp1"));

        let p300 = BciChannelRoi::P300.select_channels(&cands);
        let p300_names: Vec<&str> = p300.iter().map(|(_, n)| n.as_str()).collect();
        assert!(p300_names.contains(&"Pz"));
        assert!(p300_names.contains(&"POz"));
        assert!(p300_names.contains(&"Oz"));
        assert!(p300_names.contains(&"Fz"));
    }
}
