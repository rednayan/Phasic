//! A Recipe pane: edit the app's single working [`crate::recipe::Recipe`] in a
//! two-column MNE-style Pipeline Workbench (ordered, drag-reorderable, multi-instance
//! steps + spacious Stage Inspector) and extract / apply / bake to tab / save / load /
//! batch-run it.
//!
//! `doc` is `Option<DocId>` so the Recipe Workbench works seamlessly even when
//! zero recordings are open (e.g. right after opening a BIDS dataset folder).

use crate::dsp::{FilterKind, FilterScope};
use crate::recipe::{Recipe, RecipeMontage, SelectedItem, StepKind, TrimMode};
use crate::signal::ChannelKind;

/// A viewport-less pane editing the working recipe, optionally targeting `doc`.
pub(crate) struct RecipeView {
    /// Target document for Extract / Apply / Bake to tab (may be `None` when browsing BIDS).
    pub(crate) doc:             Option<super::DocId>,
    /// Currently inspected spine item (`Input`, `Step(i)`, or `Output`).
    pub(crate) selected_item:   SelectedItem,
    /// When `true`, the right inspector shows the copyable Methods / JSON drawer.
    pub(crate) show_methods:    bool,
    /// `0` = Methods paragraph, `1` = Recipe JSON.
    pub(crate) methods_tab:     usize,
    /// Selected filter index inside the currently inspected `Filters` step, or `None`.
    pub(crate) selected:        Option<usize>,
    /// Which `(step_idx, filter_idx)` the filter parameter buffers are currently seeded for.
    buf_for:                    Option<(usize, usize)>,
    /// Which step index the step-specific scratch buffers are currently seeded for.
    buf_for_step:               Option<usize>,
    /// Whether the recipe metadata buffers are seeded from `Recipe`.
    seeded:                     bool,
    // ── Recipe metadata scratch buffers ───────────────────────────────────────
    pub(crate) name:            String,
    pub(crate) description:     String,
    pub(crate) author:          String,
    pub(crate) notes:           String,
    // ── Filter parameter scratch buffers ──────────────────────────────────────
    pub(crate) cutoff:          f64,
    pub(crate) low:             f64,
    pub(crate) high:            f64,
    pub(crate) freq:            f64,
    pub(crate) q:               f64,
    pub(crate) order:           u32,
    pub(crate) bode_scope:      Option<FilterScope>,
    // ── ASR / Resample / Montage / ICA / ZapLine scratch buffers ──────────────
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
    // ── Channel setup scratch inputs ──────────────────────────────────────────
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
    // ── Detect bad-channel thresholds ─────────────────────────────────────────
    pub(crate) bad_flat_uv:       f64,
    pub(crate) bad_noisy_z:       f64,
    pub(crate) bad_noisy_factor:  f64,
    pub(crate) bad_hf_z:          f64,
    pub(crate) bad_line_ratio:    f64,
    pub(crate) bad_corr_bad_frac: f64,
    // ── Auto-ICA cap & thresholds ─────────────────────────────────────────────
    pub(crate) ica_max_reject_pct: f64,
    pub(crate) ic_eog_r:           f64,
    pub(crate) ic_ecg_r:           f64,
    pub(crate) ic_focal_frac:      f64,
    pub(crate) ic_line_peak_db:    f64,
    pub(crate) ic_muscle_slope:    f64,
    // ── Normalize clamp ───────────────────────────────────────────────────────
    pub(crate) norm_clamp_buf:     f64,
    // ── Trim & Bad-segments ───────────────────────────────────────────────────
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
            selected_item:      SelectedItem::Input,
            show_methods:       false,
            methods_tab:        0,
            selected:           None,
            buf_for:            None,
            buf_for_step:       None,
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
            bode_scope:         None,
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
            norm_clamp_buf:     20.0,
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

    /// Reseed metadata buffers after [`invalidate`](Self::invalidate), and clamp
    /// `selected_item` if the step list shrank.
    pub(crate) fn seed_always(&mut self, recipe: &Recipe) {
        if let SelectedItem::Step(idx) = self.selected_item {
            if idx >= recipe.steps.len() {
                self.selected_item = if recipe.steps.is_empty() {
                    SelectedItem::Input
                } else {
                    SelectedItem::Step(recipe.steps.len() - 1)
                };
                self.buf_for_step = None;
                self.selected = None;
                self.buf_for = None;
            }
        }
        if !self.seeded {
            self.name        = recipe.name.clone();
            self.description = recipe.description.clone();
            self.author      = recipe.author.clone();
            self.notes       = recipe.notes.clone();
            self.seeded      = true;
        }
        self.seed_step(recipe);
    }

    /// Reseed step-specific scratch buffers whenever the selected step index changes
    /// (essential when a recipe contains multiple instances of the same `StepKind`).
    pub(crate) fn seed_step(&mut self, recipe: &Recipe) {
        let cur_step = match self.selected_item {
            SelectedItem::Step(i) => Some(i),
            _ => None,
        };
        if cur_step == self.buf_for_step {
            return;
        }
        self.buf_for_step = cur_step;
        self.selected = None;
        self.buf_for = None;

        let Some(idx) = cur_step else { return };
        let Some(step) = recipe.steps.get(idx) else { return };
        match &step.kind {
            StepKind::DetectBadChannels(d) => {
                self.bad_flat_uv       = d.thresholds.flat_uv;
                self.bad_noisy_z       = d.thresholds.noisy_z;
                self.bad_noisy_factor  = d.thresholds.noisy_factor;
                self.bad_hf_z          = d.thresholds.hf_z;
                self.bad_line_ratio    = d.thresholds.line_ratio;
                self.bad_corr_bad_frac = d.thresholds.corr_bad_frac;
            }
            StepKind::ZapLine(z) => {
                self.zap_k_buf = z.n_remove.unwrap_or(1);
            }
            StepKind::Asr(a) => {
                self.asr_cutoff      = a.cutoff;
                self.asr_calib_len   = a.calib_len_s;
                self.asr_calib_start = a.calib_start_s.unwrap_or(0.0);
            }
            StepKind::Montage(RecipeMontage::Csd { lambda, stiffness, n_legendre, head_radius }) => {
                self.csd_lambda_exp = lambda.max(1e-12).log10();
                self.csd_stiffness  = *stiffness;
                self.csd_legendre   = *n_legendre;
                self.csd_radius_cm  = *head_radius * 100.0;
            }
            StepKind::AutoIca(ica) => {
                self.ica_k_buf          = ica.n_components.unwrap_or(20);
                self.ica_max_reject_pct = ica.max_reject_frac * 100.0;
                self.ic_eog_r           = ica.thresholds.eog_r;
                self.ic_ecg_r           = ica.thresholds.ecg_r;
                self.ic_focal_frac      = ica.thresholds.focal_frac;
                self.ic_line_peak_db    = ica.thresholds.line_peak_db;
                self.ic_muscle_slope    = ica.thresholds.muscle_slope;
            }
            StepKind::Resample(r) => {
                self.resample_rate = r.target_hz as f64;
            }
            StepKind::Normalize(n) => {
                self.norm_clamp_buf = n.clamp.unwrap_or(20.0) as f64;
            }
            StepKind::Trim(t) => match t {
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
            },
            StepKind::BadSegments(bs) => {
                self.seg_ptp_uv  = bs.ptp_max_uv.unwrap_or(200.0);
                self.seg_flat_uv = bs.flat_min_uv.unwrap_or(0.5);
                self.seg_win_s   = bs.window_s;
                self.seg_pad_s   = bs.pad_s;
                self.seg_min_ch  = bs.min_bad_ch;
            }
            _ => {}
        }
    }

    /// Reseed filter parameter buffers whenever the selected filter changes inside
    /// the currently inspected `Filters` step.
    pub(crate) fn seed_filter(&mut self, recipe: &Recipe) {
        let SelectedItem::Step(step_idx) = self.selected_item else { return };
        let Some(StepKind::Filters(fs)) = recipe.steps.get(step_idx).map(|s| &s.kind) else { return };
        let want = self.selected.map(|fi| (step_idx, fi));
        if want == self.buf_for { return; }
        self.buf_for = want;
        if let Some(kind) = self.selected.and_then(|i| fs.filters.get(i)).map(|f| f.kind) {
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

    /// Force a reseed of the current step's scratch buffers (e.g. after reordering/mutating steps).
    pub(crate) fn invalidate_step(&mut self) {
        self.buf_for_step = None;
        self.buf_for = None;
    }

    /// Force a reseed of every buffer (after the recipe is replaced wholesale).
    pub(crate) fn invalidate(&mut self) {
        self.seeded = false;
        self.buf_for_step = None;
        self.buf_for = None;
        self.selected = None;
    }
}
