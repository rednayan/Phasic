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
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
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
