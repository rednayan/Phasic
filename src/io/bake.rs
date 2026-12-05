//! The pure whole-signal export bake: turn a source + already-compiled processing
//! plans into a fully-baked [`ExportData`], ready for cropping + `writer::write`.
//!
//! This is the shared core of both the interactive export (`App::do_export`) and
//! the headless batch runner (`app::batch`), lifted out so the two can never drift.
//! It is UI/thread free — the callers own the file dialog, threading and crop/write
//! tail; here we only apply the fixed transform chain.
//!
//! Order (matches the on-screen decode): **ASR (overwrite raw) → interp → montage →
//! filter → resample → normalize → projection**.  Everything is whole-signal so it
//! runs before any crop seam.

use anyhow::{bail, Result};
use super::{ExportData, FiniteSource, Normalize};
use crate::dsp::{FilterChain, FilterScope, FilterSpec};
use crate::montage::MontageChannel;

/// Bake the full processing chain into an `ExportData`.
///
/// - `asr_channels` — cleaned per-channel samples (source order) to overwrite the
///   raw signal with, or `None` for no ASR.  Applied only where lengths match.
/// - `interp` / `montage` — compiled channel plans (each a `&[MontageChannel]`),
///   applied in that order (interpolation is channel-preserving, so it runs first).
/// - `filters` — the filter spec list, compiled here against the source rate.
/// - `resample_hz` / `normalize` — the `Preprocess` fields (passed raw so `io`
///   keeps no dependency on `app::edits`).
/// - `proj` — the visible-channel `(src, name)` projection (hide/reorder/rename);
///   skipped when a montage owns the channel set (caller passes `None` then).
#[allow(clippy::too_many_arguments)]
pub fn bake(
    source:       &dyn FiniteSource,
    asr_channels: Option<&[Vec<f32>]>,
    interp:       Option<&[MontageChannel]>,
    montage:      Option<&[MontageChannel]>,
    is_csd:       bool,
    filters:      &[FilterSpec],
    filter_scope: FilterScope,
    resample_hz:  Option<f32>,
    normalize:    Normalize,
    proj:         Option<&[(usize, String)]>,
) -> Result<ExportData> {
    bake_with_kinds(
        source, asr_channels, interp, montage, is_csd, filters, filter_scope,
        resample_hz, normalize, proj, None,
    )
}

/// Same as [`bake`], optionally overriding source channel kinds (e.g. authoritative BIDS
/// `_channels.tsv` types or manual overrides) before montage & modality-scoped filtering.
#[allow(clippy::too_many_arguments)]
pub fn bake_with_kinds(
    source:         &dyn FiniteSource,
    asr_channels:   Option<&[Vec<f32>]>,
    interp:         Option<&[MontageChannel]>,
    montage:        Option<&[MontageChannel]>,
    is_csd:         bool,
    filters:        &[FilterSpec],
    filter_scope:   FilterScope,
    resample_hz:    Option<f32>,
    normalize:      Normalize,
    proj:           Option<&[(usize, String)]>,
    kind_overrides: Option<&[crate::signal::ChannelKind]>,
) -> Result<ExportData> {
    let mut data = source.export();
    if let Some(kinds) = kind_overrides {
        for (ch, &k) in data.channels.iter_mut().zip(kinds) {
            ch.kind = k;
        }
    }
    // Bake ASR cleaning first (it sits below everything): overwrite the raw samples
    // with the materialized cleaned signal, matching the decode path.  Refuse a length
    // or channel-count mismatch instead of silently leaving raw samples uncleaned.
    if let Some(clean) = asr_channels {
        if clean.len() != data.channels.len() {
            bail!(
                "ASR channel count mismatch: cleaned has {} channels, source has {}",
                clean.len(), data.channels.len(),
            );
        }
        for (dst, src_ch) in data.channels.iter_mut().zip(clean) {
            if dst.samples.len() != src_ch.len() {
                bail!(
                    "ASR length mismatch on channel '{}': cleaned has {} samples, source has {}",
                    dst.name, src_ch.len(), dst.samples.len(),
                );
            }
            dst.samples.clone_from(src_ch);
        }
    }
    // Reconstruct bad channels (spherical-spline interpolation), then re-derive
    // channels (montage), then filter — all before any crop/projection so processing
    // never crosses a seam and matches the on-screen (zero-phase) view.  Interpolation
    // is channel-preserving so the montage's source indices still line up.  Montage
    // and filter commute; montage first is cheaper.
    if let Some(i) = interp  { data.apply_montage(i); }
    if let Some(m) = montage {
        data.apply_montage(m);
        if is_csd {
            data.stamp_csd_units(m);
        }
    }
    let mask  = filter_scope.mask_kinds(data.channels.iter().map(|c| c.kind));
    let chain = FilterChain::design(filters, source.sfreq()).with_mask(mask);
    data.apply_filter(&chain);
    // Preprocessing on the full signal (before crop/projection): resample first — its
    // anti-alias low-pass composes with the filter above — then robust-normalize,
    // matching the DANCE minimal protocol.
    if let Some(hz) = resample_hz { data.resample(hz); }
    data.normalize(normalize, 16.0);
    if let Some(p) = proj { data = data.project_channels(p); }
    Ok(data)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::{ExportChannel, SignalSource};
    use crate::data::PlotCache;

    /// A minimal in-RAM source with a real `export()` (the one method `bake` reads).
    struct Src { names: Vec<String>, ch: Vec<Vec<f32>>, sf: f32 }

    impl SignalSource for Src {
        fn duration_s(&self) -> f64 { self.ch[0].len() as f64 / self.sf as f64 }
        fn sfreq(&self) -> f32 { self.sf }
        fn channel_names(&self) -> &[String] { &self.names }
        fn format(&self) -> &'static str { "TEST" }
        fn start_time(&self) -> Option<String> { None }
        fn n_samples(&self) -> usize { self.ch[0].len() }
        fn read_raw(&self, i0: usize, i1: usize) -> Vec<Vec<f32>> {
            self.ch.iter().map(|c| c[i0.min(c.len())..i1.min(c.len())].to_vec()).collect()
        }
        fn window_bytes(&self, _: f64, _: f64) -> usize { 0 }
        fn decode_view_fast(&self, _: f64, _: f64, _: usize, _: Option<f64>) -> PlotCache {
            unimplemented!("bake never decodes")
        }
    }

    impl FiniteSource for Src {
        fn file_size(&self) -> u64 { 0 }
        fn export(&self) -> ExportData {
            let channels = self.names.iter().cloned().zip(self.ch.iter().cloned())
                .map(|(name, samples)| ExportChannel {
                    name, unit: "uV".into(), kind: Default::default(), samples, bdf: None })
                .collect();
            ExportData { channels, sfreq: self.sf, samples_per_record: 0,
                         record_duration_s: 0.0, start: None, n_samples: self.ch[0].len() }
        }
    }

    fn src() -> Src {
        Src { names: vec!["A".into(), "B".into()],
              ch: vec![vec![1.0, 2.0, 3.0, 4.0], vec![10.0, 20.0, 30.0, 40.0]], sf: 4.0 }
    }

    #[test]
    fn identity_bake_returns_source_unchanged() {
        let out = bake(&src(), None, None, None, false, &[], FilterScope::All, None, crate::io::Normalize::Off, None).unwrap();
        assert_eq!(out.channels.len(), 2);
        assert_eq!(out.channels[0].samples, vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(out.channels[1].samples, vec![10.0, 20.0, 30.0, 40.0]);
    }

    #[test]
    fn asr_overwrites_raw_samples() {
        let clean = vec![vec![0.0; 4], vec![5.0; 4]];
        let out = bake(&src(), Some(&clean), None, None, false, &[], FilterScope::All, None, crate::io::Normalize::Off, None).unwrap();
        assert_eq!(out.channels[0].samples, vec![0.0; 4]);
        assert_eq!(out.channels[1].samples, vec![5.0; 4]);
    }

    #[test]
    fn asr_rejects_channel_with_mismatched_length() {
        let clean = vec![vec![9.0, 9.0], vec![5.0; 4]]; // ch0 wrong length → error
        let err = bake(&src(), Some(&clean), None, None, false, &[], FilterScope::All, None, crate::io::Normalize::Off, None)
            .err().expect("expected ASR length mismatch error").to_string();
        assert!(err.contains("ASR length mismatch"), "unexpected error: {err}");
    }

    #[test]
    fn montage_remaps_channels() {
        let m = vec![MontageChannel { name: "mean".into(), terms: vec![(0, 0.5), (1, 0.5)] }];
        let out = bake(&src(), None, None, Some(&m), false, &[], FilterScope::All, None, crate::io::Normalize::Off, None).unwrap();
        assert_eq!(out.channels.len(), 1);
        assert_eq!(out.channels[0].name, "mean");
        assert_eq!(out.channels[0].samples, vec![5.5, 11.0, 16.5, 22.0]);
    }

    #[test]
    fn projection_selects_and_renames() {
        let out = bake(&src(), None, None, None, false, &[], FilterScope::All, None, crate::io::Normalize::Off, Some(&[(1, "B2".into())])).unwrap();
        assert_eq!(out.channels.len(), 1);
        assert_eq!(out.channels[0].name, "B2");
        assert_eq!(out.channels[0].samples, vec![10.0, 20.0, 30.0, 40.0]);
    }

    #[test]
    fn interp_runs_before_montage() {
        // interp is channel-preserving: reconstruct ch A as a copy of B, then the
        // montage (sum) must see the interpolated values, proving the order.
        let interp = vec![
            MontageChannel { name: "A".into(), terms: vec![(1, 1.0)] },
            MontageChannel { name: "B".into(), terms: vec![(1, 1.0)] },
        ];
        let montage = vec![MontageChannel { name: "sum".into(), terms: vec![(0, 1.0), (1, 1.0)] }];
        let out = bake(&src(), None, Some(&interp), Some(&montage), false, &[], FilterScope::All, None, crate::io::Normalize::Off, None).unwrap();
        assert_eq!(out.channels[0].samples, vec![20.0, 40.0, 60.0, 80.0]);
    }

    /// The `io → infer` seam: a baked export borrows into the tensorizer and produces a
    /// tensor, with `Applied` telling it what `bake` already did (here: nothing).
    #[cfg(feature = "onnx")]
    #[test]
    fn baked_export_tensorizes_through_channel_refs() {
        use crate::infer::{manifest::*, tensorize::Applied, tensorize, Recording};
        use crate::io::ChannelRefs;
        let data = bake(&src(), None, None, None, false, &[], FilterScope::All, None, crate::io::Normalize::Off, None).unwrap();
        let refs = data.channel_refs();
        assert_eq!(refs.len(), 2);
        assert_eq!(refs[0].name, "A");

        let m = ModelManifest {
            version: MANIFEST_VERSION, name: "smoke".into(),
            input:  InputSpec { sfreq_hz: data.sfreq, window_s: 0.5, hop_s: 0.5,
                                pad_last: false, patch: None, normalize: Normalize::Off,
                                clamp: Some(16.0), dtype: crate::infer::Dtype::F32,
                                input_name: String::new(), ..InputSpec::default() },
            groups: vec![GroupSpec { name: "eeg".into(), count: Some(2), on_missing: OnMissing::Pad,
                                     input_name: String::new(),
                                     select: ChannelSelect::Kinds {
                                         kinds: vec![crate::signal::ChannelKind::Eeg] } }],
            stages: Vec::new(),
            output: OutputSpec::default(),
            license: None, source: None, verified: None,
        };
        let rec = Recording { channels: &refs, sfreq: data.sfreq, n_samples: data.n_samples,
                              applied: Applied::default() };
        let out = tensorize(&rec, &m).expect("baked export meets the contract");
        assert_eq!(out.tensor.shape, vec![2, 2, 2]);   // 2 windows × 2 rows × 2 samples
        assert_eq!(out.row_source, vec![Some("A".into()), Some("B".into())]);
        assert_eq!(out.tensor.data.as_f32().unwrap(), &[1.0, 2.0, 10.0, 20.0,
                                                        3.0, 4.0, 30.0, 40.0]);
    }

    /// `ExportData::normalize_*` delegates to `dsp::normalize` — the two must produce
    /// bit-identical samples.  Guards the extraction of the arithmetic out of `io`
    /// (the metadata rewrite stayed behind, and is asserted here too).
    #[test]
    fn export_normalize_matches_dsp_normalize() {
        for (mode, f) in [(crate::io::Normalize::Robust, crate::dsp::normalize::robust as fn(&mut [f32], f32)),
                          (crate::io::Normalize::ZScore, crate::dsp::normalize::zscore)] {
            let mut data = src().export();
            data.normalize(mode, 16.0);
            for (i, ch) in data.channels.iter().enumerate() {
                let mut want = src().export().channels[i].samples.clone();
                f(&mut want, 16.0);
                assert_eq!(ch.samples, want, "{mode:?} ch{i}");
                // The export-only half: unitless now, with a matching BDF range.
                assert_eq!(ch.unit, "");
                assert_eq!(ch.bdf.map(|b| (b.phys_min, b.phys_max)), Some((-16.0, 16.0)));
            }
        }
    }

    #[test]
    fn bake_with_kinds_honors_channel_type_overrides() {
        use crate::dsp::FilterKind;
        use crate::signal::ChannelKind;
        // Two DC-offset channels: ch0 = EEG, ch1 overridden to Misc (e.g. BIDS TRIG).
        // Under FilterScope::Eeg + 1 Hz HP, ch0 is filtered while ch1 passes through untouched.
        let s = Src {
            names: vec!["Fp1".into(), "TRIG".into()],
            ch: vec![vec![100.0; 200], vec![500.0; 200]],
            sf: 100.0,
        };
        let hp = [FilterSpec { kind: FilterKind::HighPass { cutoff_hz: 1.0, order: 4 }, enabled: true }];
        let out = bake_with_kinds(
            &s, None, None, None, false, &hp, FilterScope::Eeg, None,
            crate::io::Normalize::Off, None,
            Some(&[ChannelKind::Eeg, ChannelKind::Misc]),
        ).unwrap();
        assert!(out.channels[0].samples[100].abs() < 1.0, "EEG channel should be high-passed");
        assert!((out.channels[1].samples[100] - 500.0).abs() < 1e-4, "Misc channel must pass through untouched");
    }
}
