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

/// How to derive displayed channels from the recorded ones.  `None` (on
/// `Edits.montage`) means the raw recorded channels; a `Some` re-derives them.
#[derive(Clone, PartialEq)]
pub enum MontageSpec {
    /// Common Average Reference: `chᵢ − mean(all channels)`.
    Average,
    /// Re-reference every channel to the mean of `refs` (one or more channels):
    /// `chᵢ − mean(refs)`.  Empty `refs` is the identity.
    Reference { refs: Vec<usize> },
    /// Bipolar derivations: each output channel is `chA − chB` for a `(a, b)`
    /// pair.  (UI to build pairs arrives in a later slice.)
    Bipolar { pairs: Vec<(usize, usize)> },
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
    /// Compile this spec against the source channel `names` into concrete derived
    /// channels.  Out-of-range indices are ignored.  Weights for the same source
    /// channel are merged and (near-)zero terms dropped, so a self-referenced
    /// channel ends up with empty `terms` (drawn flat).
    pub fn compile(&self, names: &[String]) -> Vec<MontageChannel> {
        let n = names.len();
        match self {
            MontageSpec::Average => {
                if n == 0 { return Vec::new(); }
                let w = 1.0 / n as f64;
                (0..n).map(|i| {
                    // chᵢ − mean: weight on i is (1 − 1/n), every other is −1/n.
                    let acc: Vec<f64> = (0..n).map(|j| if j == i { 1.0 - w } else { -w }).collect();
                    MontageChannel { name: names[i].clone(), terms: nonzero_terms(&acc) }
                }).collect()
            }
            MontageSpec::Reference { refs } => {
                let valid: Vec<usize> = refs.iter().copied().filter(|&r| r < n).collect();
                (0..n).map(|i| {
                    let mut acc = vec![0.0; n];
                    acc[i] += 1.0;
                    if !valid.is_empty() {
                        let w = 1.0 / valid.len() as f64;
                        for &r in &valid { acc[r] -= w; }
                    }
                    MontageChannel { name: names[i].clone(), terms: nonzero_terms(&acc) }
                }).collect()
            }
            MontageSpec::Bipolar { pairs } => {
                pairs.iter()
                    .filter(|(a, b)| *a < n && *b < n)
                    .map(|&(a, b)| MontageChannel {
                        name:  format!("{}-{}", names[a], names[b]),
                        terms: vec![(a, 1.0), (b, -1.0)],
                    })
                    .collect()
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
/// per-derived-channel buffers.  Sequential convenience over `apply_channel`
/// (the decode path parallelises across channels itself); used by the tests.
#[cfg(test)]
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
}
