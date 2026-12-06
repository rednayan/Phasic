//! Pure bad-channel interpolation layer.
//!
//! No UI/IO dependencies — plain data + math, unit-tested in isolation, mirroring
//! `src/montage`.  An [`InterpSpec`] is the serialisable, undoable edit that lives
//! in `Edits`: the set of channels flagged bad.  It *compiles* (against the source
//! channel names and electrode positions) into a list of
//! [`crate::montage::MontageChannel`]s — good channels pass through unchanged,
//! each bad channel becomes a spherical-spline weighted sum of the good ones — so
//! the decode/export paths apply it with the exact same machinery as a montage.
//!
//! Interpolation is transparent to the channel *set*: it preserves channel count,
//! order, and names (a bad channel keeps its identity, only its samples change).
//! That is why it can be composed with a montage as `montage ∘ interp` (see
//! `Document::sync_processing`) rather than owning the channel set itself.

pub mod detect;
pub mod segments;
pub mod spline;

use crate::montage::MontageChannel;
use crate::topo::Electrode;

/// Which channels (by source index) to reconstruct from the remaining good
/// channels.  `None` on `Edits::interp` means no interpolation; an empty `bad`
/// set compiles to the identity.
#[derive(Clone, PartialEq, Default)]
pub struct InterpSpec {
    /// Source-channel indices flagged bad, to be spline-interpolated.
    pub bad: Vec<usize>,
}

impl InterpSpec {
    pub fn is_empty(&self) -> bool {
        self.bad.is_empty()
    }

    /// Compile into a full N-channel linear plan (same count/order/names as the
    /// input).  Good channels get an identity term `(i, 1.0)`; each bad channel
    /// with a known position and ≥3 good positioned neighbors becomes a
    /// spherical-spline weighted sum of those good channels.  A bad channel with
    /// no electrode position, or too few good neighbors to interpolate, passes
    /// through unchanged (its original — still bad — samples), so the operation is
    /// always safe and channel-preserving.
    ///
    /// `positions[i]` is channel `i`'s unit-sphere coordinate, or `None` if the
    /// channel has no known electrode location (non-EEG, unrecognized name).
    pub fn compile(
        &self,
        names:     &[String],
        positions: &[Option<[f32; 3]>],
    ) -> Vec<MontageChannel> {
        self.compile_scoped(names, positions, None)
    }

    /// Like [`compile`](Self::compile), but restricts both the interpolation basis and
    /// interpolated targets to `eligible` channels (typically scalp EEG), so positioned
    /// non-EEG channels (e.g. mastoids `M1/M2` or retyped EOG/ECG) never enter the
    /// scalp-EEG spherical-spline basis.  `None` (or an all-`false` mask) falls back to
    /// all positioned channels.
    pub fn compile_scoped(
        &self,
        names:     &[String],
        positions: &[Option<[f32; 3]>],
        eligible:  Option<&[bool]>,
    ) -> Vec<MontageChannel> {
        let n = names.len();
        let bad: std::collections::HashSet<usize> =
            self.bad.iter().copied().filter(|&i| i < n).collect();
        let any_elig = eligible.is_none_or(|m| m.iter().any(|&b| b));
        let is_elig = |i: usize| !any_elig || eligible.is_none_or(|m| m.get(i).copied().unwrap_or(false));

        // Good, eligible, positioned channels form the interpolation basis.
        let basis: Vec<(usize, [f64; 3])> = (0..n)
            .filter(|&i| !bad.contains(&i) && is_elig(i))
            .filter_map(|i| positions.get(i).and_then(|p| *p)
                .map(|p| (i, [p[0] as f64, p[1] as f64, p[2] as f64])))
            .collect();

        // Targets = bad, eligible channels that actually have a position to interpolate to.
        let targets: Vec<(usize, [f64; 3])> = bad.iter().copied()
            .filter(|&i| is_elig(i))
            .filter_map(|i| positions.get(i).and_then(|p| *p)
                .map(|p| (i, [p[0] as f64, p[1] as f64, p[2] as f64])))
            .collect();

        let basis_pts: Vec<[f64; 3]> = basis.iter().map(|&(_, p)| p).collect();
        let target_pts: Vec<[f64; 3]> = targets.iter().map(|&(_, p)| p).collect();
        let solved = spline::weights(&basis_pts, &target_pts);

        // Map each bad target index → its compiled weighted-sum terms.
        let mut interp_terms: std::collections::HashMap<usize, Vec<(usize, f64)>> =
            std::collections::HashMap::new();
        for ((ch_idx, _), w) in targets.iter().zip(&solved) {
            if w.is_empty() { continue; } // couldn't interpolate → leave as identity
            let terms: Vec<(usize, f64)> = basis.iter().zip(w)
                .filter(|(_, &wi)| wi.abs() > 1e-12)
                .map(|(&(src, _), &wi)| (src, wi))
                .collect();
            interp_terms.insert(*ch_idx, terms);
        }

        (0..n).map(|i| {
            let terms = interp_terms.remove(&i).unwrap_or_else(|| vec![(i, 1.0)]);
            MontageChannel { name: names[i].clone(), terms }
        }).collect()
    }
}

/// Compose two linear channel plans into one: `outer[k]`'s terms index into
/// `inner`'s outputs (`0..inner.len()`), and `inner[j]`'s terms index into raw
/// source channels.  The result indexes raw source channels and is equivalent to
/// applying `inner` then `outer` (`outer ∘ inner`) — used to run a montage on top
/// of interpolated channels in a single decode pass.  `outer`'s names are kept.
pub fn compose(outer: &[MontageChannel], inner: &[MontageChannel]) -> Vec<MontageChannel> {
    outer.iter().map(|oc| {
        let mut acc: std::collections::HashMap<usize, f64> = std::collections::HashMap::new();
        for &(j, w) in &oc.terms {
            if let Some(inner_ch) = inner.get(j) {
                for &(i, v) in &inner_ch.terms {
                    *acc.entry(i).or_insert(0.0) += w * v;
                }
            }
        }
        let mut terms: Vec<(usize, f64)> = acc.into_iter()
            .filter(|&(_, w)| w.abs() > 1e-12)
            .collect();
        terms.sort_by_key(|&(i, _)| i);
        MontageChannel { name: oc.name.clone(), terms }
    }).collect()
}

/// Resolve per-channel unit-sphere positions from an electrode map (measured or
/// idealized), keyed by `topo::match_key`, falling back to the 10-20 table.  A
/// convenience for callers that hold `names` + the document's electrode map.
pub fn positions_for(
    names:      &[String],
    electrodes: Option<&std::collections::HashMap<String, Electrode>>,
) -> Vec<Option<[f32; 3]>> {
    names.iter().map(|name| {
        let measured = electrodes
            .and_then(|m| m.get(&crate::topo::match_key(name)))
            .map(|e| e.pos3);
        measured.or_else(|| crate::topo::lookup(name).map(|e| e.pos3))
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    /// No bad channels ⇒ pure identity plan (every channel maps to itself).
    #[test]
    fn empty_spec_is_identity() {
        let nm = names(&["Fp1", "Fp2", "C3", "C4"]);
        let pos: Vec<Option<[f32; 3]>> = nm.iter().map(|_| Some([0.0, 0.0, 1.0])).collect();
        let plan = InterpSpec::default().compile(&nm, &pos);
        assert_eq!(plan.len(), 4);
        for (i, ch) in plan.iter().enumerate() {
            assert_eq!(ch.terms, vec![(i, 1.0)]);
            assert_eq!(ch.name, nm[i]);
        }
    }

    /// A bad channel with real 10-20 coordinates compiles to a weighted sum over
    /// the good channels (not the identity), preserving name and channel count.
    #[test]
    fn bad_channel_becomes_weighted_sum() {
        let nm = names(&["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "Cz"]);
        let pos = positions_for(&nm, None); // resolve from the 10-20 table
        // ensure our test names actually resolve
        assert!(pos.iter().all(|p| p.is_some()), "test names must be standard 10-20");

        let spec = InterpSpec { bad: vec![4] }; // C3 is bad
        let plan = spec.compile(&nm, &pos);

        assert_eq!(plan.len(), nm.len());
        // C3 must now be a combination of OTHER channels, not itself.
        let c3 = &plan[4];
        assert_eq!(c3.name, "C3");
        assert!(!c3.terms.is_empty());
        assert!(c3.terms.iter().all(|&(src, _)| src != 4), "C3 must not reference itself");
        // Weights sum to ~1 (partition of unity).
        let sum: f64 = c3.terms.iter().map(|&(_, w)| w).sum();
        assert!((sum - 1.0).abs() < 1e-5, "weight sum = {sum}");
        // A good channel is still the identity.
        assert_eq!(plan[0].terms, vec![(0, 1.0)]);
    }

    /// A bad channel with no known position passes through unchanged (identity),
    /// so the op never drops or zeroes an un-interpolatable channel.
    #[test]
    fn bad_channel_without_position_is_identity() {
        let nm = names(&["Fp1", "F3", "C3", "TRIG"]);
        let mut pos = positions_for(&nm, None);
        pos[3] = None; // TRIG has no location
        let plan = InterpSpec { bad: vec![3] }.compile(&nm, &pos);
        assert_eq!(plan[3].terms, vec![(3, 1.0)]);
    }

    /// Composing an identity outer plan with an inner plan yields the inner plan
    /// (names come from the outer), and composing outer with an identity inner
    /// yields the outer — the two boundary cases that keep montage∘interp exact.
    #[test]
    fn compose_identities() {
        use crate::montage::MontageChannel;
        let inner = vec![
            MontageChannel { name: "a".into(), terms: vec![(0, 0.5), (1, 0.5)] },
            MontageChannel { name: "b".into(), terms: vec![(1, 1.0)] },
        ];
        let identity_outer = vec![
            MontageChannel { name: "a".into(), terms: vec![(0, 1.0)] },
            MontageChannel { name: "b".into(), terms: vec![(1, 1.0)] },
        ];
        let composed = compose(&identity_outer, &inner);
        assert_eq!(composed[0].terms, vec![(0, 0.5), (1, 0.5)]);
        assert_eq!(composed[1].terms, vec![(1, 1.0)]);

        // outer ∘ identity-inner = outer (over raw channels).
        let identity_inner = vec![
            MontageChannel { name: "a".into(), terms: vec![(0, 1.0)] },
            MontageChannel { name: "b".into(), terms: vec![(1, 1.0)] },
        ];
        let outer = vec![MontageChannel { name: "a-b".into(), terms: vec![(0, 1.0), (1, -1.0)] }];
        let composed = compose(&outer, &identity_inner);
        assert_eq!(composed[0].terms, vec![(0, 1.0), (1, -1.0)]);
        assert_eq!(composed[0].name, "a-b");
    }

    #[test]
    fn compile_scoped_excludes_non_eeg_from_spline_basis() {
        let nm = names(&["Fp1", "Fp2", "C3", "C4", "Cz", "M1"]);
        let pos = positions_for(&nm, None);
        assert!(pos.iter().all(|p| p.is_some()), "all 6 labels including M1 have 3D positions");
        let elig = [true, true, true, true, true, false]; // M1 is non-EEG
        let plan = InterpSpec { bad: vec![2, 5] }.compile_scoped(&nm, &pos, Some(&elig));
        // C3 (idx 2) is interpolated from good EEG only — M1 (idx 5) must NOT appear in its weights.
        assert!(plan[2].terms.iter().all(|&(src, _)| src != 5 && src != 2),
            "M1 leaked into C3 spline weights: {:?}", plan[2].terms);
        // M1 (idx 5) is non-EEG so it passes through untouched (not interpolated).
        assert_eq!(plan[5].terms, vec![(5, 1.0)]);
    }
}
