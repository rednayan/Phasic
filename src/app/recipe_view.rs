//! A Recipe pane: edit the app's single working [`crate::recipe::Recipe`] in a
//! two-column Pipeline Workbench (honest wired execution flow + spacious Stage
//! Inspector) and extract / apply / save / load / batch-run it.
//!
//! `doc` is `Option<DocId>` so the Recipe Workbench works seamlessly even when
//! zero recordings are open (e.g. right after opening a BIDS dataset folder).

use crate::dsp::{FilterKind, FilterScope};
use crate::recipe::{Recipe, RecipeMontage, StageId, TrimMode};
use crate::signal::ChannelKind;

/// A viewport-less pane editing the working recipe, optionally targeting `doc`.
pub(crate) struct RecipeView {
    /// Target document for Extract / Apply (may be `None` when browsing BIDS with no file open).
    pub(crate) doc:            Option<super::DocId>,
    /// Currently inspected pipeline stage.
    pub(crate) selected_stage: StageId,
    /// When `true`, the right inspector shows the copyable Methods / JSON drawer.
    pub(crate) show_methods:   bool,
    /// `0` = Methods paragraph, `1` = Recipe JSON.
    pub(crate) methods_tab:    usize,
    /// Selected filter index in the Filters stage, or `None`.
    pub(crate) selected:       Option<usize>,
    /// Which filter index the filter parameter buffers are currently seeded for.
    buf_for:                   Option<usize>,
    /// Whether the always-visible buffers are seeded from `Recipe`.
    seeded:                    bool,
    // ── Scratch buffers (edited by the view) ──────────────────────────────────
    pub(crate) name:            String,
    pub(crate) description:     String,
    pub(crate) author:          String,
    pub(crate) notes:           String,
    pub(crate) cutoff:          f64,
    pub(crate) low:             f64,
    pub(crate) high:            f64,
    pub(crate) freq:            f64,
    pub(crate) q:               f64,
    pub(crate) order:           u32,
    pub(crate) asr_cutoff:      f64,
    pub(crate) asr_calib_len:   f64,
    pub(crate) asr_calib_start: f64,
    pub(crate) resample_rate:   f64,
    pub(crate) csd_lambda_exp:  f64,
    pub(crate) csd_stiffness:   u32,
    pub(crate) csd_legendre:    usize,
    pub(crate) csd_radius_cm:   f64,
    pub(crate) ref_input:       String,
    pub(crate) bip_a_input:     String,
    pub(crate) bip_b_input:     String,
    pub(crate) ica_k_buf:       usize,
    pub(crate) zap_k_buf:       usize,
    // ── Stage 1: Channel setup scratch inputs ─────────────────────────────────
    pub(crate) retype_pat:      String,
    pub(crate) retype_kind:     ChannelKind,
    pub(crate) rename_from:     String,
    pub(crate) rename_to:       String,
    pub(crate) drop_pat:        String,
    pub(crate) vbip_name:       String,
    pub(crate) vbip_pos:        String,
    pub(crate) vbip_neg:        String,
    pub(crate) vbip_kind:       ChannelKind,
    pub(crate) scale_pat:       String,
    pub(crate) scale_factor:    f64,
    // ── Stage 2: Bad-channel thresholds ───────────────────────────────────────
    pub(crate) bad_flat_uv:       f64,
    pub(crate) bad_noisy_z:       f64,
    pub(crate) bad_noisy_factor:  f64,
    pub(crate) bad_hf_z:          f64,
    pub(crate) bad_line_ratio:    f64,
    pub(crate) bad_corr_bad_frac: f64,
    // ── Stage 6: Auto-ICA cap & thresholds ────────────────────────────────────
    pub(crate) ica_max_reject_pct: f64,
    pub(crate) ic_eog_r:           f64,
    pub(crate) ic_ecg_r:           f64,
    pub(crate) ic_focal_frac:      f64,
    pub(crate) ic_line_peak_db:    f64,
    pub(crate) ic_muscle_slope:    f64,
    // ── Stage 7: Filter Bode preview scope ────────────────────────────────────
    pub(crate) bode_scope:         Option<FilterScope>,
    // ── Stage 9: Normalize clamp ──────────────────────────────────────────────
    pub(crate) norm_clamp_buf:     f64,
    // ── Stage 10: Trim & Bad-segments ─────────────────────────────────────────
    pub(crate) edge_start:         f64,
    pub(crate) edge_end:           f64,
    pub(crate) ev_start:           String,
    pub(crate) ev_end:             String,
    pub(crate) ev_pad_before:      f64,
    pub(crate) ev_pad_after:       f64,
    pub(crate) seg_ptp_uv:         f64,
    pub(crate) seg_flat_uv:        f64,
    pub(crate) seg_win_s:          f64,
    pub(crate) seg_pad_s:          f64,
    pub(crate) seg_min_ch:         usize,
}

impl RecipeView {
    pub(crate) fn new(doc: Option<super::DocId>) -> Self {
        Self {
            doc,
            selected_stage:     StageId::Filters,
            show_methods:       false,
            methods_tab:        0,
            selected:           None,
            buf_for:            None,
            seeded:             false,
            name:               String::new(),
            description:        String::new(),
            author:             String::new(),
            notes:              String::new(),
            cutoff:             1.0,
            low:                0.5,
            high:               40.0,
            freq:               50.0,
            q:                  30.0,
            order:              4,
            asr_cutoff:         20.0,
            asr_calib_len:      30.0,
            asr_calib_start:    0.0,
            resample_rate:      256.0,
            csd_lambda_exp:     -5.0,
            csd_stiffness:      4,
            csd_legendre:       50,
            csd_radius_cm:      9.5,
            ref_input:          String::new(),
            bip_a_input:        String::new(),
            bip_b_input:        String::new(),
            ica_k_buf:          20,
            zap_k_buf:          1,
            retype_pat:         String::new(),
            retype_kind:        ChannelKind::Eog,
            rename_from:        String::new(),
            rename_to:          String::new(),
            drop_pat:           String::new(),
            vbip_name:          String::new(),
            vbip_pos:           String::new(),
            vbip_neg:           String::new(),
            vbip_kind:          ChannelKind::Eog,
            scale_pat:          String::new(),
            scale_factor:       -1.0,
            bad_flat_uv:        1e-2,
            bad_noisy_z:        5.0,
            bad_noisy_factor:   5.0,
            bad_hf_z:           5.0,
            bad_line_ratio:     0.40,
            bad_corr_bad_frac:  0.40,
            ica_max_reject_pct: 40.0,
            ic_eog_r:           0.45,
            ic_ecg_r:           0.45,
            ic_focal_frac:      0.60,
            ic_line_peak_db:    10.0,
            ic_muscle_slope:    -0.30,
            bode_scope:         None,
            norm_clamp_buf:     16.0,
            edge_start:         0.0,
            edge_end:           0.0,
            ev_start:           String::new(),
            ev_end:             String::new(),
            ev_pad_before:      1.0,
            ev_pad_after:       1.0,
            seg_ptp_uv:         200.0,
            seg_flat_uv:        0.5,
            seg_win_s:          1.0,
            seg_pad_s:          0.2,
            seg_min_ch:         1,
        }
    }

    /// Reseed the always-visible buffers from the recipe the first time or after
    /// [`invalidate`](Self::invalidate) (preset / extract / load / undo / redo).
    pub(crate) fn seed_always(&mut self, recipe: &Recipe) {
        if self.seeded { return; }
        self.name               = recipe.name.clone();
        self.description        = recipe.description.clone();
        self.author             = recipe.author.clone();
        self.notes              = recipe.notes.clone();
        self.asr_cutoff         = recipe.asr.cutoff;
        self.asr_calib_len      = recipe.asr.calib_len_s;
        self.asr_calib_start    = recipe.asr.calib_start_s.unwrap_or(0.0);
        self.resample_rate      = recipe.preprocess.resample_hz.unwrap_or(256.0) as f64;
        self.ica_k_buf          = recipe.ica.n_components.unwrap_or(20);
        self.zap_k_buf          = recipe.zapline.n_remove.unwrap_or(1);
        self.bad_flat_uv        = recipe.bad_channels.thresholds.flat_uv;
        self.bad_noisy_z        = recipe.bad_channels.thresholds.noisy_z;
        self.bad_noisy_factor   = recipe.bad_channels.thresholds.noisy_factor;
        self.bad_hf_z           = recipe.bad_channels.thresholds.hf_z;
        self.bad_line_ratio     = recipe.bad_channels.thresholds.line_ratio;
        self.bad_corr_bad_frac  = recipe.bad_channels.thresholds.corr_bad_frac;
        self.ica_max_reject_pct = recipe.ica.max_reject_frac * 100.0;
        self.ic_eog_r           = recipe.ica.thresholds.eog_r;
        self.ic_ecg_r           = recipe.ica.thresholds.ecg_r;
        self.ic_focal_frac      = recipe.ica.thresholds.focal_frac;
        self.ic_line_peak_db    = recipe.ica.thresholds.line_peak_db;
        self.ic_muscle_slope    = recipe.ica.thresholds.muscle_slope;
        self.norm_clamp_buf     = recipe.preprocess.normalize_clamp.unwrap_or(16.0) as f64;
        match &recipe.trim {
            TrimMode::Edge { start_s, end_s } => {
                self.edge_start = *start_s;
                self.edge_end   = *end_s;
            }
            TrimMode::EventWindow { start_marker, end_marker, pad_before_s, pad_after_s } => {
                self.ev_start      = start_marker.clone();
                self.ev_end        = end_marker.clone();
                self.ev_pad_before = *pad_before_s;
                self.ev_pad_after  = *pad_after_s;
            }
            TrimMode::Off => {}
        }
        self.seg_ptp_uv  = recipe.bad_segments.ptp_max_uv.unwrap_or(200.0);
        self.seg_flat_uv = recipe.bad_segments.flat_min_uv.unwrap_or(0.5);
        self.seg_win_s   = recipe.bad_segments.window_s;
        self.seg_pad_s   = recipe.bad_segments.pad_s;
        self.seg_min_ch  = recipe.bad_segments.min_bad_ch;
        if let Some(RecipeMontage::Csd { lambda, stiffness, n_legendre, head_radius }) = &recipe.montage {
            self.csd_lambda_exp = lambda.max(1e-12).log10();
            self.csd_stiffness  = *stiffness;
            self.csd_legendre   = *n_legendre;
            self.csd_radius_cm  = *head_radius * 100.0;
        }
        self.seeded = true;
    }

    /// Reseed the filter parameter buffers whenever the selected filter changes.
    pub(crate) fn seed_filter(&mut self, recipe: &Recipe) {
        if self.selected == self.buf_for { return; }
        self.buf_for = self.selected;
        if let Some(kind) = self.selected.and_then(|i| recipe.filters.get(i)).map(|f| f.kind) {
            match kind {
                FilterKind::HighPass { cutoff_hz, order } | FilterKind::LowPass { cutoff_hz, order } => {
                    self.cutoff = cutoff_hz; self.order = order;
                }
                FilterKind::BandPass { low_hz, high_hz, order } => {
                    self.low = low_hz; self.high = high_hz; self.order = order;
                }
                FilterKind::Notch { freq_hz, q } => { self.freq = freq_hz; self.q = q; }
            }
        }
    }

    /// Force a reseed of every buffer (after the recipe is replaced wholesale).
    pub(crate) fn invalidate(&mut self) {
        self.seeded = false;
        self.buf_for = None;
    }
}
