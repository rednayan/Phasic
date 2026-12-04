//! Pure montage layer: re-reference / re-combine channels.
//!
//! No UI/IO dependencies — plain data + math so it can be unit-tested in
//! isolation, mirroring `src/dsp`.  A `MontageSpec` is the serialisable, undoable
//! edit that lives in `Edits`; it *compiles* (against the source channel names)
//! into a list of `MontageChannel`s — each a weighted sum of source channels —
//! cached on a `Document` and applied to sample buffers during decode/export.
//!
//! A montage is a linear, memoryless re-combination: `derivedₖ = Σⱼ wₖⱼ·sourceⱼ`.
//! Because it is linear and our zero-phase filters are linear and identical per
//! channel, the two **commute** — montage is always applied first, then filters
//! run on the derived channels, with no change to the result.

pub mod spline;

fn default_csd_lambda() -> f64 { spline::DEFAULT_CSD_LAMBDA }
fn default_csd_stiffness() -> u32 { spline::DEFAULT_CSD_STIFFNESS }
fn default_csd_legendre() -> usize { spline::DEFAULT_CSD_LEGENDRE_TERMS }
fn default_csd_head_radius() -> f64 { spline::DEFAULT_CSD_HEAD_RADIUS_M }

/// How to derive displayed channels from the recorded ones.  `None` (on
/// `Edits.montage`) means the raw recorded channels; a `Some` re-derives them.
#[derive(Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum MontageSpec {
    /// Common Average Reference: `chᵢ − mean(all channels)`.
    Average,
    /// Re-reference every channel to the mean of `refs` (one or more channels):
    /// `chᵢ − mean(refs)`.  Empty `refs` is the identity.
    Reference { refs: Vec<usize> },
    /// Bipolar derivations: each output channel is `chA − chB` for a `(a, b)`
    /// pair.  (UI to build pairs arrives in a later slice.)
    Bipolar { pairs: Vec<(usize, usize)> },
    /// Current Source Density (Surface Laplacian) via Perrin et al. (1989, 1990)
    /// spherical splines — reference-free spatial sharpening (`µV/m²` when inputs
    /// are in `µV` and `head_radius` is in meters).  Applies to positioned scalp
    /// EEG channels; non-EEG / unpositioned channels pass through unchanged.
    Csd {
        /// Tikhonov smoothing parameter `λ²` added to the spline matrix diagonal.
        #[serde(default = "default_csd_lambda")]
        lambda: f64,
        /// Spline order / stiffness `m ≥ 2` (4 = Perrin / MNE default).
        #[serde(default = "default_csd_stiffness")]
        stiffness: u32,
        /// Legendre series truncation terms (50 = MNE default).
        #[serde(default = "default_csd_legendre")]
        n_legendre: usize,
        /// Spherical head radius in meters (0.095 m = standard adult head).
        #[serde(default = "default_csd_head_radius")]
        head_radius: f64,
    },
}

/// One derived channel: a display name and the source-channel terms summed to
/// produce it (`sourceᵢ × weight`).  An empty `terms` is a deliberately flat
/// (all-zero) channel — e.g. a reference channel referenced to itself.
#[derive(Clone, PartialEq)]
pub struct MontageChannel {
    pub name:  String,
    pub terms: Vec<(usize, f64)>,
}

impl MontageSpec {
    /// Standard MNE / Kayser & Tenke CSD preset (`λ² = 1e-5`, `m = 4`, `50`
    /// Legendre terms, `R = 0.095 m`).
    pub fn csd_default() -> Self {
        MontageSpec::Csd {
            lambda:      spline::DEFAULT_CSD_LAMBDA,
            stiffness:   spline::DEFAULT_CSD_STIFFNESS,
            n_legendre:  spline::DEFAULT_CSD_LEGENDRE_TERMS,
            head_radius: spline::DEFAULT_CSD_HEAD_RADIUS_M,
        }
    }

    /// True when this montage is a Current Source Density (Surface Laplacian).
    pub fn is_csd(&self) -> bool {
        matches!(self, MontageSpec::Csd { .. })
    }

    /// True when this montage replaces the channel set (different count/names from
    /// the source, i.e. a non-empty Bipolar derivation).  Channel-preserving montages
    /// (`Average`, `Reference`, `Csd`, or an empty `Bipolar`) keep all source channels
    /// 1-to-1 so user hide/reorder/rename projections continue to work on top.
    pub fn replaces_channels(&self) -> bool {
        matches!(self, MontageSpec::Bipolar { pairs } if !pairs.is_empty())
    }

    /// Compile this spec against the source channel `names` into concrete derived
    /// channels.  Out-of-range indices are ignored.  Weights for the same source
    /// channel are merged and (near-)zero terms dropped, so a self-referenced
    /// channel ends up with empty `terms` (drawn flat).
    pub fn compile(&self, names: &[String]) -> Vec<MontageChannel> {
        self.compile_full(names, None, None)
    }

    /// Like [`compile`](Self::compile), but restricts a **Common Average Reference**
    /// to the channels flagged in `ref_eligible` (typically the EEG/scalp channels).
    ///
    /// This is the modality-aware form: a scalp CAR must average over EEG electrodes
    /// only — folding an ECG, SpO2 or respiration trace into the reference is
    /// meaningless.  An eligible channel is re-referenced to the eligible mean; a
    /// non-eligible one **passes through unchanged** (identity), so the channel set is
    /// preserved.  `None` (or an all-`true` mask) reproduces the plain all-channel CAR.
    /// `Reference`/`Bipolar` use explicit user-chosen channels, so they ignore the mask.
    pub fn compile_refs(&self, names: &[String], ref_eligible: Option<&[bool]>) -> Vec<MontageChannel> {
        self.compile_full(names, ref_eligible, None)
    }

    /// Full compilation accepting both modality eligibility (`ref_eligible`,
    /// typically scalp EEG) and 3D unit-sphere electrode `positions` (required
    /// for [`MontageSpec::Csd`]).
    ///
    /// For `Csd`, channels that are both eligible and have a known 3D position
    /// (≥ 4 required) are transformed via Perrin's spherical-spline surface
    /// Laplacian; all other channels (non-EEG or unpositioned) pass through
    /// unchanged.  If `positions` is `None` or fewer than 4 positioned EEG
    /// electrodes exist, `Csd` safely degrades to the identity plan.
    pub fn compile_full(
        &self,
        names:        &[String],
        ref_eligible: Option<&[bool]>,
        positions:    Option<&[Option<[f32; 3]>]>,
    ) -> Vec<MontageChannel> {
        let n = names.len();
        match self {
            MontageSpec::Average => {
                if n == 0 { return Vec::new(); }
                // The reference set: eligible channels (or all, when unmasked).
                let refs: Vec<usize> = (0..n)
                    .filter(|&j| ref_eligible.is_none_or(|m| m.get(j).copied().unwrap_or(false)))
                    .collect();
                if refs.is_empty() {
                    // No eligible reference (e.g. a file with no EEG) ⇒ CAR is a no-op.
                    return names.iter().enumerate()
                        .map(|(i, name)| MontageChannel { name: name.clone(), terms: vec![(i, 1.0)] })
                        .collect();
                }
                let w = 1.0 / refs.len() as f64;
                let eligible = |i: usize| ref_eligible.is_none_or(|m| m.get(i).copied().unwrap_or(false));
                (0..n).map(|i| {
                    // Eligible chᵢ − mean(refs); a non-eligible channel is passed through.
                    let terms = if eligible(i) {
                        let mut acc = vec![0.0; n];
                        acc[i] += 1.0;
                        for &r in &refs { acc[r] -= w; }
                        nonzero_terms(&acc)
                    } else {
                        vec![(i, 1.0)]
                    };
                    MontageChannel { name: names[i].clone(), terms }
                }).collect()
            }
            MontageSpec::Reference { refs } => {
                let valid: Vec<usize> = refs.iter().copied().filter(|&r| r < n).collect();
                // Scope reference subtraction to eligible (scalp EEG) channels so ECG/SaO2/
                // Resp/Status are never contaminated; if the file has no eligible EEG channels
                // at all, fall back to all channels so manual referencing still works.
                let any_elig = ref_eligible.is_none_or(|m| m.iter().any(|&b| b));
                let eligible = |i: usize| !any_elig || ref_eligible.is_none_or(|m| m.get(i).copied().unwrap_or(false));
                (0..n).map(|i| {
                    let terms = if !valid.is_empty() && eligible(i) {
                        let mut acc = vec![0.0; n];
                        acc[i] += 1.0;
                        let w = 1.0 / valid.len() as f64;
                        for &r in &valid { acc[r] -= w; }
                        nonzero_terms(&acc)
                    } else {
                        vec![(i, 1.0)]
                    };
                    MontageChannel { name: names[i].clone(), terms }
                }).collect()
            }
            MontageSpec::Bipolar { pairs } => {
                let valid: Vec<(usize, usize)> = pairs.iter().copied()
                    .filter(|&(a, b)| a < n && b < n)
                    .collect();
                if valid.is_empty() {
                    return (0..n).map(|i| MontageChannel {
                        name:  names[i].clone(),
                        terms: vec![(i, 1.0)],
                    }).collect();
                }
                valid.into_iter()
                    .map(|(a, b)| MontageChannel {
                        name:  format!("{}-{}", names[a], names[b]),
                        terms: vec![(a, 1.0), (b, -1.0)],
                    })
                    .collect()
            }
            MontageSpec::Csd { lambda, stiffness, n_legendre, head_radius } => {
                let identity = || -> Vec<MontageChannel> {
                    (0..n).map(|i| MontageChannel {
                        name:  names[i].clone(),
                        terms: vec![(i, 1.0)],
                    }).collect()
                };
                let Some(pos) = positions else { return identity(); };
                let eligible = |i: usize| ref_eligible.is_none_or(|m| m.get(i).copied().unwrap_or(false));

                // Participating channels = eligible (scalp EEG) with a resolved 3D position.
                let basis: Vec<(usize, [f64; 3])> = (0..n)
                    .filter(|&i| eligible(i))
                    .filter_map(|i| pos.get(i).and_then(|p| *p)
                        .map(|p| (i, [p[0] as f64, p[1] as f64, p[2] as f64])))
                    .collect();
                if basis.len() < 4 {
                    return identity();
                }

                let pts: Vec<[f64; 3]> = basis.iter().map(|&(_, p)| p).collect();
                let solved = spline::csd_weights(&pts, *lambda, *stiffness, *n_legendre, *head_radius);

                let mut csd_terms: std::collections::HashMap<usize, Vec<(usize, f64)>> =
                    std::collections::HashMap::with_capacity(basis.len());
                for (&(ch_idx, _), row) in basis.iter().zip(&solved) {
                    if row.is_empty() { continue; }
                    let terms: Vec<(usize, f64)> = basis.iter().zip(row)
                        .filter(|(_, &w)| w.abs() > 1e-12)
                        .map(|(&(src, _), &w)| (src, w))
                        .collect();
                    csd_terms.insert(ch_idx, terms);
                }

                (0..n).map(|i| {
                    let terms = csd_terms.remove(&i).unwrap_or_else(|| vec![(i, 1.0)]);
                    MontageChannel { name: names[i].clone(), terms }
                }).collect()
            }
        }
    }
}

/// Collect a dense weight vector into sparse `(index, weight)` terms, dropping
/// (near-)zero weights.
fn nonzero_terms(weights: &[f64]) -> Vec<(usize, f64)> {
    weights.iter().enumerate()
        .filter(|(_, &w)| w.abs() > 1e-12)
        .map(|(i, &w)| (i, w))
        .collect()
}

/// Fast-application plan for montages whose every output channel is
/// `sourceᵢ − mean(refs)` — Average (refs = all channels) and Reference (refs =
/// the chosen ones).  Lets the decode path compute the shared reference signal
/// *once* (O(N·samples)) instead of re-summing it inside every output channel
/// (O(N²·samples)), which the dense `MontageChannel` terms would otherwise
/// incur.  Bipolar/arbitrary montages have no shared reference and fall back to
/// `apply_channel`.
#[derive(Clone)]
pub struct CommonRef {
    /// Output `k` takes its identity term from source channel `bases[k]`.
    pub bases: Vec<usize>,
    /// Source channels averaged into the shared reference; empty = no
    /// subtraction (identity).
    pub refs:  Vec<usize>,
    /// Whether output `k` subtracts the shared reference.  A modality-scoped CAR
    /// leaves non-eligible channels (ECG/SpO2/resp) untouched — `subtract[k] =
    /// false` passes `bases[k]` straight through.  Empty = subtract from every base
    /// (the plain all-channel case).
    pub subtract: Vec<bool>,
}

impl MontageSpec {
    /// The fast common-reference plan for this spec over `n` source channels, or
    /// `None` for montages without a shared reference (Bipolar).  Produces the
    /// same per-channel result as `compile` + `apply_channel`, in the same
    /// channel order, so the two are interchangeable in the decode path.
    pub fn common_ref(&self, n: usize) -> Option<CommonRef> {
        self.common_ref_refs(n, None)
    }

    /// Like [`common_ref`](Self::common_ref) but restricts a CAR's reference to the
    /// `ref_eligible` (EEG) channels, matching [`compile_refs`](Self::compile_refs):
    /// the reference is the eligible mean and only eligible channels subtract it.
    pub fn common_ref_refs(&self, n: usize, ref_eligible: Option<&[bool]>) -> Option<CommonRef> {
        match self {
            MontageSpec::Average => {
                let refs: Vec<usize> = (0..n)
                    .filter(|&j| ref_eligible.is_none_or(|m| m.get(j).copied().unwrap_or(false)))
                    .collect();
                // Only eligible channels are re-referenced; the rest pass through.
                let subtract: Vec<bool> = (0..n)
                    .map(|i| ref_eligible.is_none_or(|m| m.get(i).copied().unwrap_or(false)))
                    .collect();
                Some(CommonRef { bases: (0..n).collect(), refs, subtract })
            }
            MontageSpec::Reference { refs } => {
                let any_elig = ref_eligible.is_none_or(|m| m.iter().any(|&b| b));
                let subtract: Vec<bool> = (0..n)
                    .map(|i| !any_elig || ref_eligible.is_none_or(|m| m.get(i).copied().unwrap_or(false)))
                    .collect();
                Some(CommonRef {
                    bases: (0..n).collect(),
                    refs:  refs.iter().copied().filter(|&r| r < n).collect(),
                    subtract,
                })
            }
            MontageSpec::Bipolar { .. } | MontageSpec::Csd { .. } => None,
        }
    }
}

/// Apply a `CommonRef` plan: compute the shared reference (mean of `refs`) once,
/// then each output is `source[baseₖ] − reference` — except a base flagged
/// `subtract[k] == false`, which passes through unchanged (a modality-scoped CAR
/// leaves non-EEG channels alone).  Parallel across outputs.
pub fn apply_common(plan: &CommonRef, source: &[Vec<f64>]) -> Vec<Vec<f64>> {
    use rayon::prelude::*;
    let len = source.first().map_or(0, |c| c.len());
    let mut reference = vec![0.0; len];
    if !plan.refs.is_empty() {
        for &r in &plan.refs {
            if let Some(buf) = source.get(r) {
                for (acc, &x) in reference.iter_mut().zip(buf) { *acc += x; }
            }
        }
        let inv = 1.0 / plan.refs.len() as f64;
        for v in reference.iter_mut() { *v *= inv; }
    }
    plan.bases.par_iter().enumerate().map(|(k, &b)| {
        let sub = plan.subtract.get(k).copied().unwrap_or(true);
        match source.get(b) {
            Some(buf) if sub => buf.iter().zip(&reference).map(|(&x, &r)| x - r).collect(),
            Some(buf)        => buf.clone(),
            None             => vec![0.0; len],
        }
    }).collect()
}

/// Compute one derived channel's samples into `out` (length = source length),
/// as the weighted sum of its source channels.  Used by the decode/export paths;
/// callers parallelise across derived channels.
pub fn apply_channel(ch: &MontageChannel, source: &[Vec<f64>], out: &mut [f64]) {
    out.fill(0.0);
    for &(src, w) in &ch.terms {
        if let Some(buf) = source.get(src) {
            for (o, &x) in out.iter_mut().zip(buf.iter()) {
                *o += w * x;
            }
        }
    }
}

/// Apply a whole compiled montage to per-source-channel buffers, returning
/// per-derived-channel buffers.  Sequential convenience over [`apply_channel`]
/// (the decode path parallelises across channels itself).
///
/// Was `#[cfg(test)]` while this lived in the app crate; the crate split made that
/// untenable, since `ica`'s tests are on the other side of the boundary.  Un-gated rather
/// than duplicated — eight lines of pure math are cheaper than two implementations.
pub fn apply(channels: &[MontageChannel], source: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = source.first().map_or(0, |c| c.len());
    channels.iter().map(|ch| {
        let mut out = vec![0.0; n];
        apply_channel(ch, source, &mut out);
        out
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    /// Three channels = distinct constants + a shared time-varying signal.  CAR
    /// must cancel the shared part, leaving each channel at its (offset − mean).
    #[test]
    fn average_removes_common_signal() {
        let n = 64;
        // base offsets 1, 2, 3; shared s(t) added to all.
        let s: Vec<f64> = (0..n).map(|i| (i as f64 * 0.3).sin() * 10.0).collect();
        let source: Vec<Vec<f64>> = [1.0, 2.0, 3.0].iter()
            .map(|&b| s.iter().map(|&v| b + v).collect())
            .collect();

        let chans = MontageSpec::Average.compile(&names(&["a", "b", "c"]));
        let out = apply(&chans, &source);

        // mean of offsets = 2 ⇒ derived offsets −1, 0, +1, with s(t) gone.
        for t in 0..n {
            assert!((out[0][t] - (-1.0)).abs() < 1e-9, "ch0[{t}] = {}", out[0][t]);
            assert!((out[1][t] - 0.0).abs()    < 1e-9, "ch1[{t}] = {}", out[1][t]);
            assert!((out[2][t] - 1.0).abs()    < 1e-9, "ch2[{t}] = {}", out[2][t]);
        }
    }

    #[test]
    fn reference_to_single_channel_is_difference() {
        let source = vec![
            vec![1.0, 1.0, 1.0],
            vec![2.0, 2.0, 2.0],
            vec![3.0, 3.0, 3.0],
        ];
        let chans = MontageSpec::Reference { refs: vec![2] }.compile(&names(&["a", "b", "c"]));
        let out = apply(&chans, &source);

        assert_eq!(out[0], vec![-2.0, -2.0, -2.0]); // a − c
        assert_eq!(out[1], vec![-1.0, -1.0, -1.0]); // b − c
        assert_eq!(out[2], vec![0.0, 0.0, 0.0]);    // c − c (ref shown flat)
    }

    #[test]
    fn reference_to_mean_of_two() {
        let source = vec![
            vec![1.0],
            vec![2.0],
            vec![3.0],
        ];
        // a − mean(b, c) = 1 − 2.5 = −1.5
        let chans = MontageSpec::Reference { refs: vec![1, 2] }.compile(&names(&["a", "b", "c"]));
        let out = apply(&chans, &source);
        assert!((out[0][0] - (-1.5)).abs() < 1e-9, "{}", out[0][0]);
    }

    #[test]
    fn empty_reference_is_identity() {
        let source = vec![vec![5.0], vec![7.0]];
        let chans = MontageSpec::Reference { refs: vec![] }.compile(&names(&["a", "b"]));
        let out = apply(&chans, &source);
        assert_eq!(out[0], vec![5.0]);
        assert_eq!(out[1], vec![7.0]);
    }

    #[test]
    fn bipolar_pairs_subtract_and_name() {
        let source = vec![
            vec![10.0, 10.0],
            vec![4.0, 4.0],
            vec![1.0, 1.0],
        ];
        let chans = MontageSpec::Bipolar { pairs: vec![(0, 1), (1, 2)] }
            .compile(&names(&["Fp1", "F3", "C3"]));
        assert_eq!(chans.len(), 2);
        assert_eq!(chans[0].name, "Fp1-F3");
        assert_eq!(chans[1].name, "F3-C3");

        let out = apply(&chans, &source);
        assert_eq!(out[0], vec![6.0, 6.0]); // 10 − 4
        assert_eq!(out[1], vec![3.0, 3.0]); // 4 − 1
    }

    #[test]
    fn average_keeps_channel_count_and_names() {
        let chans = MontageSpec::Average.compile(&names(&["a", "b", "c"]));
        assert_eq!(chans.len(), 3);
        assert_eq!(chans.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(), ["a", "b", "c"]);
        // Each CAR channel references all source channels.
        assert!(chans.iter().all(|c| c.terms.len() == 3));
    }

    #[test]
    fn out_of_range_indices_ignored() {
        let chans = MontageSpec::Bipolar { pairs: vec![(0, 9), (1, 0)] }
            .compile(&names(&["a", "b"]));
        // First pair has an out-of-range index ⇒ dropped; only (1,0) survives.
        assert_eq!(chans.len(), 1);
        assert_eq!(chans[0].name, "b-a");
    }

    /// A modality-scoped CAR averages over the eligible (EEG) channels only and
    /// leaves the rest untouched — the fix for "don't fold ECG/SpO2 into the EEG
    /// common average".  ch0,ch1 are EEG (eligible); ch2 is not.
    #[test]
    fn scoped_average_references_eligible_only_and_passes_rest_through() {
        let source = vec![
            vec![1.0, 1.0],   // EEG a
            vec![3.0, 3.0],   // EEG b
            vec![100.0, 100.0], // ECG — must not enter the average, nor be re-referenced
        ];
        let elig = [true, true, false];
        let chans = MontageSpec::Average.compile_refs(&names(&["a", "b", "ecg"]), Some(&elig));
        let out = apply(&chans, &source);

        // Reference = mean(a, b) = 2.  a→−1, b→+1.  ECG passes through at 100.
        assert_eq!(out[0], vec![-1.0, -1.0]);
        assert_eq!(out[1], vec![ 1.0,  1.0]);
        assert_eq!(out[2], vec![100.0, 100.0], "non-EEG channel passes through untouched");
    }

    /// No eligible reference channel (a file with no EEG) ⇒ CAR degrades to identity
    /// rather than dividing by zero or blanking the signal.
    #[test]
    fn scoped_average_with_no_eligible_is_identity() {
        let source = vec![vec![5.0], vec![7.0]];
        let elig = [false, false];
        let chans = MontageSpec::Average.compile_refs(&names(&["ecg", "spo2"]), Some(&elig));
        let out = apply(&chans, &source);
        assert_eq!(out[0], vec![5.0]);
        assert_eq!(out[1], vec![7.0]);
    }

    /// The scoped fast path (`common_ref_refs` + `apply_common`) matches the scoped
    /// generic path, so the decode path can still pick either.
    #[test]
    fn scoped_common_ref_matches_generic() {
        let nm = names(&["a", "b", "c", "d"]);
        let n = nm.len();
        let elig = [true, false, true, false];   // a,c EEG; b,d not
        let source: Vec<Vec<f64>> = (0..n)
            .map(|c| (0..24).map(|i| (i as f64 * 0.3 + c as f64).sin() + c as f64).collect())
            .collect();

        let generic = apply(&MontageSpec::Average.compile_refs(&nm, Some(&elig)), &source);
        let fast = apply_common(&MontageSpec::Average.common_ref_refs(n, Some(&elig)).unwrap(), &source);
        for (gc, fc) in generic.iter().zip(&fast) {
            for (g, f) in gc.iter().zip(fc) {
                assert!((g - f).abs() < 1e-9, "{g} vs {f}");
            }
        }
        // The non-eligible channels are untouched in both.
        assert_eq!(fast[1], source[1]);
        assert_eq!(fast[3], source[3]);
    }

    /// The O(N) common-reference fast path must produce the same result as the
    /// generic O(N²) compile + apply_channel path — within floating-point
    /// rounding.  (Not bit-identical: the two sum the terms in a different order,
    /// and f64 addition isn't associative, so results differ in the last ~1 ulp.)
    /// This equivalence is what lets the decode path pick either.
    #[test]
    fn common_ref_matches_generic() {
        let nm = names(&["a", "b", "c", "d"]);
        let n = nm.len();
        let source: Vec<Vec<f64>> = (0..n)
            .map(|c| (0..32).map(|i| (i as f64 * 0.2 + c as f64).sin() + c as f64).collect())
            .collect();

        for spec in [
            MontageSpec::Average,
            MontageSpec::Reference { refs: vec![1, 3] },
            MontageSpec::Reference { refs: vec![] },        // identity
            MontageSpec::Reference { refs: vec![0, 9] },    // out-of-range filtered
        ] {
            let generic = apply(&spec.compile(&nm), &source);
            let fast = apply_common(&spec.common_ref(n).unwrap(), &source);
            assert_eq!(generic.len(), fast.len(), "channel count mismatch");
            for (gc, fc) in generic.iter().zip(&fast) {
                for (g, f) in gc.iter().zip(fc) {
                    assert!((g - f).abs() < 1e-9, "{g} vs {f} exceeds tolerance");
                }
            }
        }

        // Bipolar and CSD have no shared scalar common reference.
        assert!(MontageSpec::Bipolar { pairs: vec![(0, 1)] }.common_ref(n).is_none());
        assert!(MontageSpec::csd_default().common_ref(n).is_none());
    }

    /// Scoped CSD transforms positioned EEG electrodes (eliminating any common
    /// offset) while leaving non-EEG / unpositioned channels untouched.
    #[test]
    fn scoped_csd_transforms_eeg_and_passes_non_eeg_through() {
        // Hemisphere cap (vertex + equatorial ring) + non-EEG ECG channel.
        let nm = names(&["Cz", "Fpz", "Oz", "T7", "T8", "ECG"]);
        let pos: Vec<Option<[f32; 3]>> = vec![
            Some([0.0, 0.0, 1.0]),
            Some([0.0, 1.0, 0.0]),
            Some([0.0, -1.0, 0.0]),
            Some([-1.0, 0.0, 0.0]),
            Some([1.0, 0.0, 0.0]),
            None, // ECG has no scalp position
        ];
        let elig = [true, true, true, true, true, false];
        let plan = MontageSpec::csd_default().compile_full(&nm, Some(&elig), Some(&pos));
        assert_eq!(plan.len(), 6);
        // ECG passes through as exact identity.
        assert_eq!(plan[5].terms, vec![(5, 1.0)]);
        // Every EEG channel sums to zero (reference-free) and never references ECG (idx 5).
        for (i, ch) in plan.iter().enumerate().take(5) {
            assert!(ch.terms.iter().all(|&(src, _)| src < 5), "ch {i} leaked ECG");
            let sum: f64 = ch.terms.iter().map(|&(_, w)| w).sum();
            assert!(sum.abs() < 1e-10, "ch {i} CSD weight sum = {sum}");
        }
        // Apply to a positive Cz peak + 50 µV common offset + 800 µV ECG.
        let source = vec![
            vec![60.0], // Cz (+10 above 50)
            vec![50.0], // Fpz
            vec![50.0], // Oz
            vec![50.0], // T7
            vec![50.0], // T8
            vec![800.0], // ECG
        ];
        let out = apply(&plan, &source);
        assert!(out[0][0] > 0.0, "Cz peak must be positive CSD source, got {}", out[0][0]);
        assert!(out[1][0] < 0.0, "equatorial ring must be negative CSD sink, got {}", out[1][0]);
        assert_eq!(out[5][0], 800.0, "ECG must pass through untouched");
    }

    /// Without positions (or < 4 positioned EEG channels), CSD safely degrades to identity.
    #[test]
    fn csd_without_enough_positions_is_identity() {
        let nm = names(&["Cz", "Fz", "Pz"]);
        let pos: Vec<Option<[f32; 3]>> = vec![
            Some([0.0, 0.0, 1.0]), Some([0.0, 1.0, 0.0]), Some([0.0, -1.0, 0.0]),
        ];
        let plan_few = MontageSpec::csd_default().compile_full(&nm, None, Some(&pos));
        for (i, ch) in plan_few.iter().enumerate() {
            assert_eq!(ch.terms, vec![(i, 1.0)]);
        }
        let plan_none = MontageSpec::csd_default().compile(&nm);
        for (i, ch) in plan_none.iter().enumerate() {
            assert_eq!(ch.terms, vec![(i, 1.0)]);
        }
    }

    /// Serde round-trip and partial-default deserialization for CSD specs in recipes.
    #[test]
    fn csd_serde_round_trip_and_defaults() {
        let spec = MontageSpec::csd_default();
        let json = serde_json::to_string(&spec).unwrap();
        let back: MontageSpec = serde_json::from_str(&json).unwrap();
        assert!(back == spec);

        // Minimal JSON object fills all defaults cleanly.
        let from_empty: MontageSpec = serde_json::from_str(r#"{"Csd":{}}"#).unwrap();
        assert!(from_empty == spec);
    }

    #[test]
    fn scoped_reference_only_rereferences_eeg_and_allows_non_eeg_ref_source() {
        // EEG a, b + non-EEG mastoid M1 (chosen as ref) + non-EEG ECG.
        let nm = names(&["Fp1", "Fp2", "M1", "ECG"]);
        let elig = [true, true, false, false];
        let source = vec![
            vec![12.0, 20.0],   // Fp1 (EEG)
            vec![16.0, 24.0],   // Fp2 (EEG)
            vec![ 2.0,  4.0],   // M1 (mastoid ref source)
            vec![800.0, 900.0], // ECG (must stay untouched)
        ];
        let spec = MontageSpec::Reference { refs: vec![2] };
        let generic = apply(&spec.compile_refs(&nm, Some(&elig)), &source);
        let fast = apply_common(&spec.common_ref_refs(nm.len(), Some(&elig)).unwrap(), &source);
        for (gc, fc) in generic.iter().zip(&fast) {
            assert_eq!(gc, fc);
        }
        assert_eq!(generic[0], vec![10.0, 16.0]);   // Fp1 - M1
        assert_eq!(generic[1], vec![14.0, 20.0]);   // Fp2 - M1
        assert_eq!(generic[2], vec![ 2.0,  4.0]);   // M1 passes through
        assert_eq!(generic[3], vec![800.0, 900.0]); // ECG untouched
    }

    #[test]
    fn empty_bipolar_is_identity() {
        let nm = names(&["Fp1", "F3", "C3"]);
        let source = vec![vec![1.0], vec![2.0], vec![3.0]];
        let spec = MontageSpec::Bipolar { pairs: Vec::new() };
        assert!(!spec.replaces_channels());
        let chans = spec.compile(&nm);
        assert_eq!(chans.len(), 3);
        let out = apply(&chans, &source);
        assert_eq!(out, source);
    }
}
