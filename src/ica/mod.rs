//! Pure ICA (independent component analysis) layer.
//!
//! No UI/IO dependencies — plain data + math, unit-tested in isolation, mirroring
//! `src/interp` and `src/montage`.  FastICA (in [`fastica`]) decomposes the
//! multichannel signal into independent components; a component is either kept or
//! **rejected** (eye-blink / muscle / heart artifacts).
//!
//! Rejection is the undoable edit, carried by an [`IcaSpec`] in `Edits`.  Like a
//! montage, it compiles into a list of [`crate::montage::MontageChannel`]s: the
//! cleaned data is the original minus the back-projection of the rejected
//! components,
//!
//! ```text
//!   X_clean = X − Σ_{i∈reject} A[:,i]·W[i,:]·X = (I − Σ A[:,i] W[i,:]) · X
//! ```
//!
//! which is a *linear channel remap* `R` (the reconstruction matrix), so it flows
//! through the exact same decode/export machinery as a montage or an
//! interpolation.  It is channel-preserving (same count/order/names — cleaning a
//! channel changes only its samples), so it composes as the outermost op over a
//! montage/interp plan.  The DC term is dropped (`R` acts on `X`, not `X−mean`);
//! for artifact rejection the constant offset is immaterial and is removed by any
//! high-pass filter anyway.

pub mod fastica;
pub mod infomax;
pub mod classify;

use std::sync::Arc;
use crate::montage::MontageChannel;

/// ICA decomposition solver.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum IcaMethod {
    /// Symmetric `logcosh` FastICA (Hyvärinen & Oja 2000).
    #[default]
    FastIca,
    /// Extended Infomax with natural gradient & kurtosis sign switching
    /// (Bell & Sejnowski 1995; Lee, Girolami & Sejnowski 1999; MNE/EEGLAB `runica`).
    ExtInfomax,
}

impl IcaMethod {
    pub fn label(self) -> &'static str {
        match self {
            Self::FastIca    => "FastICA",
            Self::ExtInfomax => "Ext. Infomax",
        }
    }
}

/// A fitted decomposition: the unmixing `U` (`S = U·(X−mean)`), the mixing matrix
/// `A = U⁻¹` (column `i` is component `i`'s scalp projection — its topomap), the
/// per-channel `mean` removed at fit time, and the `names` of the channels it was
/// fit on.  All matrices are `k×k` with `k = names.len()`.
///
/// ICA is a spatial op scoped to **electrophysiology** (Phase 3): in a mixed PSG
/// recording it decomposes only the EEG/EOG/ECG/EMG channels, never SpO2 / respiration
/// / position.  So the fit channels (`names`, `k` of them) are a *subset* of the full
/// display set: `display` records that full set and `cols[m]` is fit channel `m`'s index
/// within it, which lets the reconstruction be placed back at full width with the
/// non-electrophys channels passed through untouched (see [`IcaSpec::compile`]).  For an
/// all-electrophys document (every EEG file) the subset is the whole set and this is a
/// no-op.
pub struct IcaModel {
    pub unmixing: Vec<Vec<f64>>,
    pub mixing:   Vec<Vec<f64>>,
    pub mean:     Vec<f64>,
    pub names:    Vec<String>,
    /// The full display-channel set at fit time — the reconstruction preserves it, and a
    /// changed set makes the spec stale (falls back to identity).
    pub display:  Vec<String>,
    /// For each fit channel `m` (0..k), its index in `display`.  Empty ⇒ identity map
    /// (fit == full display), the common all-electrophys case.
    pub cols:     Vec<usize>,
}

impl IcaModel {
    pub fn n_channels(&self) -> usize { self.names.len() }
    pub fn n_components(&self) -> usize { self.unmixing.len() }

    /// Component `i`'s scalp map: column `i` of the mixing matrix (how the
    /// component projects onto each channel).  Empty for an out-of-range index.
    pub fn map(&self, i: usize) -> Vec<f64> {
        if i >= self.n_components() { return Vec::new(); }
        self.mixing.iter().map(|row| row[i]).collect()
    }

    /// Component `i`'s activation time course over `data` (row per channel):
    /// `activationᵢ(t) = Σⱼ U[i][j]·(data[j][t] − mean[j])`.
    pub fn activation(&self, i: usize, data: &[Vec<f64>]) -> Vec<f64> {
        if i >= self.n_components() || data.len() < self.n_channels() { return Vec::new(); }
        let t = data.first().map_or(0, |r| r.len());
        let u = &self.unmixing[i];
        (0..t).map(|col| {
            (0..self.n_channels()).map(|j| u[j] * (data[j][col] - self.mean[j])).sum()
        }).collect()
    }
}

/// The rejection edit: a fitted model plus the set of component indices to remove.
/// `None` on `Edits::ica` means no ICA cleaning; an empty `rejected` set compiles
/// to the identity.  The model is `Arc`-shared so cloning the spec (undo/redo
/// snapshots, change-detection) is O(1) rather than copying `n×n` matrices.
#[derive(Clone)]
pub struct IcaSpec {
    pub model:    Arc<IcaModel>,
    pub rejected: Vec<usize>,
}

/// Equality for change-detection: same underlying model (pointer identity — the
/// background fit hands out one `Arc` per decomposition) and same rejected set.
impl PartialEq for IcaSpec {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.model, &other.model) && self.rejected == other.rejected
    }
}

impl IcaSpec {
    /// No components rejected ⇒ the compiled plan is the identity (untouched
    /// data), so callers can skip ICA entirely.
    pub fn is_empty(&self) -> bool {
        self.rejected.is_empty()
    }

    /// True when `rejected` is non-empty AND this model's display channel list
    /// still matches `display_names` (so `compile` will apply real cleaning
    /// rather than falling back to identity).
    pub fn is_active_for(&self, display_names: &[String]) -> bool {
        if self.rejected.is_empty() { return false; }
        let fit_display: &[String] = if self.model.display.is_empty() {
            &self.model.names
        } else {
            &self.model.display
        };
        display_names == fit_display
    }

    /// Compile into a full display-width linear plan (same count/order/names as the
    /// display channels): the reconstruction `R = I − Σ_{i∈reject} A[:,i]·W[i,:]`
    /// applied to the fitted (electrophys) channels and placed back at their display
    /// columns, with every **non-fitted** display channel (SpO2 / respiration / …)
    /// passed through unchanged.  A `display_names` mismatch (the channel set changed
    /// since the fit) or an empty rejected set yields the identity plan, so the op is
    /// always safe and channel-preserving.
    pub fn compile(&self, display_names: &[String]) -> Vec<MontageChannel> {
        let k = self.model.names.len();                       // fitted (electrophys) channels
        // The full display set at fit time; older/degenerate models leave it empty and
        // are then implicitly all-electrophys (fit == display).
        let fit_display: &[String] = if self.model.display.is_empty() {
            &self.model.names
        } else {
            &self.model.display
        };
        let stale = display_names != fit_display;
        if self.rejected.is_empty() || stale {
            return display_names.iter().enumerate()
                .map(|(i, name)| MontageChannel { name: name.clone(), terms: vec![(i, 1.0)] })
                .collect();
        }

        // Fit channel m → its display column.  Empty `cols` ⇒ identity (fit == display).
        let cols: Vec<usize> = if self.model.cols.is_empty() {
            (0..k).collect()
        } else {
            self.model.cols.clone()
        };
        let full = display_names.len();
        let mut fit_of = vec![None; full];                    // display col → fit index
        for (m, &d) in cols.iter().enumerate() {
            if d < full { fit_of[d] = Some(m); }
        }

        let a = &self.model.mixing;   // A[fit][comp]  (k×m)
        let w = &self.model.unmixing; // W[comp][fit]  (m×k)
        let n_comp = self.model.n_components();
        let rej: Vec<usize> = self.rejected.iter().copied().filter(|&i| i < n_comp).collect();

        (0..full).map(|d| {
            let name = display_names[d].clone();
            match fit_of[d] {
                // A fitted channel: R[m][kp] = δ(m,kp) − Σ_{i∈rej} A[m][i]·W[i][kp],
                // each weight placed at fit channel kp's display column `cols[kp]`.
                Some(m) => {
                    let terms: Vec<(usize, f64)> = (0..k).filter_map(|kp| {
                        let mut r = if m == kp { 1.0 } else { 0.0 };
                        for &i in &rej { r -= a[m][i] * w[i][kp]; }
                        (r.abs() > 1e-12).then_some((cols[kp], r))
                    }).collect();
                    MontageChannel { name, terms }
                }
                // A non-fitted (non-electrophys) channel passes through untouched.
                None => MontageChannel { name, terms: vec![(d, 1.0)] },
            }
        }).collect()
    }
}

/// Outcome of an automated headless ICA decomposition + biophysical classification
/// (shared by BIDS batch processing).
pub struct AutoIcaOutcome {
    pub model:         Arc<IcaModel>,
    pub scores:        Vec<classify::IcScore>,
    pub var_explained: Vec<f64>,
    pub converged:     bool,
    pub n_iter:        usize,
    pub pca_rank:      usize,
}

/// Fit ICA (FastICA or Extended Infomax) on spread windows of `src` through `base`
/// (`montage ∘ interp`), applying a canonical Winkler et al. (2015) internal 1.0 Hz
/// zero-phase HP to the fit copy when `filters` lacks a `≥ 0.8 Hz` HP/BP, then compute
/// multi-window Welch PSDs and biophysical artifact classifications (`classify::classify_all`).
/// Returns `None` if cancelled, too few channels (`< 2`), or solver fails.
#[allow(clippy::too_many_arguments)]
pub fn fit_and_classify_auto(
    src:           &dyn crate::io::SignalSource,
    base:          &[MontageChannel],
    fit_cols:      &[usize],
    aux_eog:       &[usize],
    aux_ecg:       &[usize],
    fit_positions: &[Option<[f32; 2]>],
    filters:       &[crate::dsp::FilterSpec],
    filter_mask:   Vec<bool>,
    method:        IcaMethod,
    n_components:  Option<usize>,
    mains_hz:      f64,
    thresh:        classify::IcThresholds,
    cancel:        Option<&std::sync::atomic::AtomicBool>,
) -> Option<AutoIcaOutcome> {
    use std::sync::atomic::Ordering;
    use rayon::prelude::*;

    const ICA_BUDGET_S: f64 = 90.0;
    const ICA_WINDOW_S: f64 = 30.0;
    const PREVIEW_S: f64 = 20.0;
    const MAX_FIT_SAMPLES: usize = 24_000;

    let is_cancelled = || cancel.is_some_and(|c| c.load(Ordering::Relaxed));
    if is_cancelled() || fit_cols.len() < 2 { return None; }

    let sfreq = src.sfreq();
    let dur = src.duration_s();
    if sfreq <= 0.0 || dur <= 0.0 { return None; }

    let n = base.len();
    let k = fit_cols.len();
    let disp_names: Vec<String> = base.iter().map(|c| c.name.clone()).collect();
    let fit_names: Vec<String> = fit_cols.iter()
        .map(|&c| disp_names.get(c).cloned().unwrap_or_default())
        .collect();

    let has_hp = filters.iter().any(|f| f.enabled && match f.kind {
        crate::dsp::FilterKind::HighPass { cutoff_hz, .. } => cutoff_hz >= 0.8,
        crate::dsp::FilterKind::BandPass { low_hz, .. }    => low_hz >= 0.8,
        _ => false,
    });
    let chain = crate::dsp::FilterChain::design(filters, sfreq).with_mask(filter_mask);
    let hp_chain = (!has_hp).then(|| {
        crate::dsp::FilterChain::design(
            &[crate::dsp::FilterSpec::new(
                crate::dsp::FilterKind::HighPass { cutoff_hz: 1.0, order: 4 },
            )],
            sfreq,
        )
    });

    let decode_window = |t0: f64, t1: f64| -> Vec<Vec<f64>> {
        let cache = src.decode_view(t0, t1, 1 << 28, None, Some(base), Some(&chain), None);
        (0..n).map(|ci| cache.trace(ci).map(crate::data::stats::to_f64).unwrap_or_default()).collect()
    };
    let pick_cols = |full: &[Vec<f64>], idxs: &[usize]| -> Vec<Vec<f64>> {
        idxs.iter().map(|&c| full.get(c).cloned().unwrap_or_default()).collect()
    };
    let apply_hp = |rows: &mut [Vec<f64>]| {
        if let Some(hp) = hp_chain.as_ref() {
            rows.par_iter_mut().for_each(|r| hp.apply_zero_phase_even(r));
        }
    };

    let windows = crate::dsp::spread_windows(dur, ICA_BUDGET_S, ICA_WINDOW_S);
    let mut fit_windows_x: Vec<Vec<Vec<f64>>> = Vec::with_capacity(windows.len());
    for &(t0, t1) in &windows {
        if is_cancelled() { return None; }
        let full = decode_window(t0, t1);
        let mut xw = pick_cols(&full, fit_cols);
        apply_hp(&mut xw);
        if xw.first().is_some_and(|r| !r.is_empty()) {
            fit_windows_x.push(xw);
        }
    }
    if fit_windows_x.is_empty() || is_cancelled() { return None; }

    let total_t: usize = fit_windows_x.iter().map(|w| w[0].len()).sum();
    let stride = (total_t / MAX_FIT_SAMPLES).max(1);
    let mut x_fit: Vec<Vec<f64>> = vec![Vec::with_capacity(total_t.div_ceil(stride)); k];
    for w in &fit_windows_x {
        for ch in 0..k {
            x_fit[ch].extend(w[ch].iter().step_by(stride).copied());
        }
    }

    let cap = n_components.filter(|&c| c < k).map(|c| c.max(2));
    let mut opts = fastica::IcaOpts::default();
    opts.n_components = cap;
    opts.method = method;

    let f = fastica::fit_with_cancel(&x_fit, opts, cancel)?;
    if is_cancelled() { return None; }
    let m = f.unmixing.len();
    if m == 0 { return None; }

    let raw_energy: Vec<f64> = (0..m).map(|i| {
        (0..k).map(|ch| f.mixing[ch][i].powi(2)).sum()
    }).collect();
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| raw_energy[b].total_cmp(&raw_energy[a]));

    let unmixing: Vec<Vec<f64>> = order.iter().map(|&i| f.unmixing[i].clone()).collect();
    let mixing: Vec<Vec<f64>> = (0..k).map(|ch| {
        order.iter().map(|&i| f.mixing[ch][i]).collect()
    }).collect();
    let denom = f.total_var.max(raw_energy.iter().sum::<f64>()).max(1e-12);
    let var_explained: Vec<f64> = order.iter().map(|&i| raw_energy[i] / denom).collect();

    let model = Arc::new(IcaModel {
        unmixing, mixing, mean: f.mean,
        names: fit_names, display: disp_names, cols: fit_cols.to_vec(),
    });

    if is_cancelled() { return None; }
    let full_prev = decode_window(0.0, PREVIEW_S.min(dur));
    let mut preview = pick_cols(&full_prev, fit_cols);
    apply_hp(&mut preview);
    let mut eog_refs = pick_cols(&full_prev, aux_eog);
    apply_hp(&mut eog_refs);
    let mut ecg_refs = pick_cols(&full_prev, aux_ecg);
    apply_hp(&mut ecg_refs);

    let tp = preview.first().map_or(0, Vec::len);
    let activations: Vec<Vec<f64>> = (0..m).into_par_iter().map(|i| {
        let u = &model.unmixing[i];
        (0..tp).map(|t| (0..k).map(|j| u[j] * (preview[j][t] - model.mean[j])).sum()).collect()
    }).collect();

    let win_min_len = fit_windows_x.iter()
        .filter_map(|w| w.first().map(Vec::len))
        .min()
        .unwrap_or(0);
    let nperseg = crate::dsp::default_nperseg_for_fs(win_min_len, sfreq as f64, 2.0);
    let spectra: Vec<crate::dsp::Psd> = (0..m).into_par_iter().map(|i| {
        if nperseg > 0 && !fit_windows_x.is_empty() {
            let u = &model.unmixing[i];
            let mut avg_psd: Vec<f64> = Vec::new();
            let mut freqs: Vec<f64> = Vec::new();
            let mut count = 0usize;
            for w in &fit_windows_x {
                let tw = w.first().map_or(0, Vec::len);
                if tw < nperseg { continue; }
                let act_w: Vec<f64> = (0..tw).map(|t| {
                    (0..k).map(|j| u[j] * (w[j][t] - model.mean[j])).sum()
                }).collect();
                let p = crate::dsp::welch(&act_w, sfreq as f64, nperseg, nperseg / 2);
                if count == 0 {
                    freqs = p.freqs;
                    avg_psd = p.psd;
                } else if p.psd.len() == avg_psd.len() {
                    for (a, b) in avg_psd.iter_mut().zip(&p.psd) { *a += *b; }
                }
                count += 1;
            }
            if count > 0 {
                let inv = 1.0 / count as f64;
                for v in &mut avg_psd { *v *= inv; }
                return crate::dsp::Psd { freqs, psd: avg_psd };
            }
        }
        crate::dsp::Psd { freqs: Vec::new(), psd: Vec::new() }
    }).collect();

    let scores = classify::classify_components_with(
        &model, &activations, &spectra, fit_positions, &eog_refs, &ecg_refs, mains_hz, thresh,
    );

    Some(AutoIcaOutcome {
        model,
        scores,
        var_explained,
        converged: f.converged,
        n_iter:    f.n_iter,
        pca_rank:  f.pca_rank,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::montage::apply;

    fn names(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    /// A 3-channel model whose mixing is the exact inverse of its unmixing, so
    /// `A·W = I` — the basis for the reconstruction identities below.
    fn model_3ch() -> Arc<IcaModel> {
        // W chosen invertible; A = W⁻¹ computed by hand via the solver's inverse.
        let w = vec![
            vec![0.6, 0.2, -0.1],
            vec![-0.3, 0.8, 0.2],
            vec![0.1, -0.2, 0.9],
        ];
        let a = fastica::tests_inverse(&w); // exposed for tests
        // display/cols left empty ⇒ implicit all-electrophys (fit == display), the
        // common case; the scoped case is covered by `non_fit_channels_pass_through`.
        Arc::new(IcaModel { unmixing: w, mixing: a, mean: vec![0.0; 3],
                            names: names(&["A", "B", "C"]), display: Vec::new(), cols: Vec::new() })
    }

    /// No rejected components ⇒ identity plan (each channel maps to itself).
    #[test]
    fn empty_rejection_is_identity() {
        let spec = IcaSpec { model: model_3ch(), rejected: vec![] };
        let plan = spec.compile(&names(&["A", "B", "C"]));
        for (i, ch) in plan.iter().enumerate() {
            assert_eq!(ch.terms, vec![(i, 1.0)]);
        }
    }

    /// A changed channel set (stale spec) also falls back to identity.
    #[test]
    fn stale_names_fall_back_to_identity() {
        let spec = IcaSpec { model: model_3ch(), rejected: vec![0] };
        let plan = spec.compile(&names(&["A", "B", "X"])); // C renamed → stale
        for (i, ch) in plan.iter().enumerate() {
            assert_eq!(ch.terms, vec![(i, 1.0)]);
        }
    }

    /// Rejecting a component removes exactly that component's contribution from
    /// the reconstruction: build data as a linear mix of known component
    /// activations, then rejecting component `r` must zero out `r`'s activation
    /// while leaving the others' back-projection intact.
    #[test]
    fn rejecting_removes_that_component() {
        let model = model_3ch();
        // Known component activations over time.
        let t = 32;
        let acts: Vec<Vec<f64>> = (0..3).map(|c| {
            (0..t).map(|i| ((i as f64) * 0.3 + c as f64).sin() * (c as f64 + 1.0)).collect()
        }).collect();
        // Observed data X = A·S (mix the activations through the mixing matrix).
        let source: Vec<Vec<f64>> = (0..3).map(|ch| {
            (0..t).map(|i| (0..3).map(|c| model.mixing[ch][c] * acts[c][i]).sum()).collect()
        }).collect();

        // Reject component 1.
        let spec = IcaSpec { model: model.clone(), rejected: vec![1] };
        let plan = spec.compile(&names(&["A", "B", "C"]));
        let cleaned = apply(&plan, &source);

        // The cleaned data should equal A·S with component 1's activation zeroed.
        let expect: Vec<Vec<f64>> = (0..3).map(|ch| {
            (0..t).map(|i| (0..3).map(|c| {
                if c == 1 { 0.0 } else { model.mixing[ch][c] * acts[c][i] }
            }).sum()).collect()
        }).collect();

        for ch in 0..3 { for i in 0..t {
            assert!((cleaned[ch][i] - expect[ch][i]).abs() < 1e-9,
                "ch{ch}[{i}] = {} vs {}", cleaned[ch][i], expect[ch][i]);
        }}
    }

    /// Modality-scoped ICA: a model fit on a *subset* of display channels (the
    /// electrophys ones) reconstructs those and passes every non-fitted channel
    /// (e.g. SpO2) through untouched, keeping the full display width.
    #[test]
    fn non_fit_channels_pass_through() {
        let w = vec![
            vec![0.6, 0.2, -0.1],
            vec![-0.3, 0.8, 0.2],
            vec![0.1, -0.2, 0.9],
        ];
        let a = fastica::tests_inverse(&w);
        // Fit channels A,B,C at display cols 0,1,2; SpO2 is display col 3, not fit.
        let model = Arc::new(IcaModel {
            unmixing: w, mixing: a, mean: vec![0.0; 3],
            names: names(&["A", "B", "C"]),
            display: names(&["A", "B", "C", "SpO2"]),
            cols: vec![0, 1, 2],
        });
        let spec = IcaSpec { model: model.clone(), rejected: vec![1] };
        let plan = spec.compile(&names(&["A", "B", "C", "SpO2"]));

        assert_eq!(plan.len(), 4, "full display width preserved");
        assert_eq!(plan[3].name, "SpO2");
        assert_eq!(plan[3].terms, vec![(3, 1.0)], "non-fitted channel passes through");
        // The fitted channels only ever reference fitted columns (0..3), never SpO2.
        for ch in &plan[0..3] {
            assert!(ch.terms.iter().all(|&(c, _)| c < 3), "{}: leaked into SpO2", ch.name);
        }

        // Applied: SpO2 is bit-identical to its input; the EEG channels are cleaned
        // (component 1 removed) exactly as in the all-electrophys case.
        let t = 16;
        let acts: Vec<Vec<f64>> = (0..3).map(|c|
            (0..t).map(|i| ((i as f64) * 0.3 + c as f64).sin() * (c as f64 + 1.0)).collect()).collect();
        let mut source: Vec<Vec<f64>> = (0..3).map(|ch|
            (0..t).map(|i| (0..3).map(|c| model.mixing[ch][c] * acts[c][i]).sum()).collect()).collect();
        source.push((0..t).map(|i| 95.0 + i as f64).collect()); // SpO2 %
        let cleaned = apply(&plan, &source);
        assert_eq!(cleaned[3], source[3], "SpO2 untouched");
    }

    /// Compile preserves channel count, order, and names.
    #[test]
    fn compile_preserves_channels() {
        let spec = IcaSpec { model: model_3ch(), rejected: vec![0] };
        let plan = spec.compile(&names(&["A", "B", "C"]));
        assert_eq!(plan.len(), 3);
        assert_eq!(plan.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(), ["A", "B", "C"]);
    }

    #[test]
    fn ica_spec_is_active_for_detects_stale_display_names() {
        let spec = IcaSpec { model: model_3ch(), rejected: vec![0] };
        assert!(spec.is_active_for(&names(&["A", "B", "C"])));
        assert!(!spec.is_active_for(&names(&["A", "B", "X"])));
        let empty = IcaSpec { model: model_3ch(), rejected: vec![] };
        assert!(!empty.is_active_for(&names(&["A", "B", "C"])));
    }
}
