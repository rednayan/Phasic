//! A Recipe pane: edit the app's single working [`crate::recipe::Recipe`] in a
//! two-column Pipeline Workbench (honest wired execution flow + spacious Stage
//! Inspector) and extract / apply / save / load / batch-run it.
//!
//! `doc` is `Option<DocId>` so the Recipe Workbench works seamlessly even when
//! zero recordings are open (e.g. right after opening a BIDS dataset folder).

use crate::dsp::FilterKind;
use crate::recipe::{Recipe, RecipeMontage, StageId};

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
}

impl RecipeView {
    pub(crate) fn new(doc: Option<super::DocId>) -> Self {
        Self {
            doc,
            selected_stage:  StageId::Filters,
            show_methods:    false,
            methods_tab:     0,
            selected:        None,
            buf_for:         None,
            seeded:          false,
            name:            String::new(),
            description:     String::new(),
            author:          String::new(),
            notes:           String::new(),
            cutoff:          1.0,
            low:             0.5,
            high:            40.0,
            freq:            50.0,
            q:               30.0,
            order:           4,
            asr_cutoff:      20.0,
            asr_calib_len:   30.0,
            asr_calib_start: 0.0,
            resample_rate:   256.0,
            csd_lambda_exp:  -5.0,
            csd_stiffness:   4,
            csd_legendre:    50,
            csd_radius_cm:   9.5,
            ref_input:       String::new(),
            bip_a_input:     String::new(),
            bip_b_input:     String::new(),
            ica_k_buf:       20,
            zap_k_buf:       1,
        }
    }

    /// Reseed the always-visible buffers from the recipe the first time or after
    /// [`invalidate`](Self::invalidate) (preset / extract / load / undo / redo).
    pub(crate) fn seed_always(&mut self, recipe: &Recipe) {
        if self.seeded { return; }
        self.name            = recipe.name.clone();
        self.description     = recipe.description.clone();
        self.author          = recipe.author.clone();
        self.notes           = recipe.notes.clone();
        self.asr_cutoff      = recipe.asr.cutoff;
        self.asr_calib_len   = recipe.asr.calib_len_s;
        self.asr_calib_start = recipe.asr.calib_start_s.unwrap_or(0.0);
        self.resample_rate   = recipe.preprocess.resample_hz.unwrap_or(256.0) as f64;
        self.ica_k_buf       = recipe.ica.n_components.unwrap_or(20);
        self.zap_k_buf       = recipe.zapline.n_remove.unwrap_or(1);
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
