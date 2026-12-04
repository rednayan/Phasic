//! Pure recipe layer: a serializable, document-independent set of processing-step
//! *intents* that can be extracted from one document's edits and replayed onto
//! others.
//!
//! The whole point is that a recipe stores *parameters*, never fitted artifacts.
//! `FilterSpec` / `MontageSpec` / `AsrSpec` / `Preprocess` are already pure intent
//! and replay directly; bad channels are stored as the *intent* "auto-detect"
//! (re-run `interp::detect::suggested_bad` per file), NOT the resolved indices in
//! `Edits::interp`, which are file-specific.  ICA is deliberately excluded until an
//! auto-classifier exists — its rejection is manual and it carries a per-file
//! fitted `Arc<IcaModel>` that cannot be replayed onto another recording.
//!
//! No UI/IO — plain data + serde, unit-tested in isolation.  `from_edits` lifts a
//! recipe out of an `Edits`; `apply_to` writes the portable specs back into one.
//! The batch runner (a later slice) consumes the very same type.

use serde::{Deserialize, Serialize};
use crate::dsp::{FilterKind, FilterSpec};
use crate::montage::MontageSpec;
use crate::app::edits::{AsrSpec, Edits, Preprocess, ZapLineSpec};

/// Current recipe format version.  Bumped on a breaking layout change so a loader
/// can migrate (or reject) an older `.json`.
pub(crate) const RECIPE_VERSION: u32 = 1;

/// The bad-channel step.  v1 is a single on/off intent: when enabled, detection is
/// re-run per file and `interp::detect::suggested_bad` interpolated — the resolved
/// indices are never stored (they mean nothing on a different channel layout).
#[derive(Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub(crate) struct BadChannelStep {
    pub enabled: bool,
}

/// A reusable set of processing-step intents, in the app's canonical order.  Every
/// field is portable across files: parameters, not fitted state.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct Recipe {
    /// Format version for forward/backward compatibility of saved recipes.
    pub version:      u32,
    /// User-facing label (free-form; shown in the pane, saved in the file).
    pub name:         String,
    /// Auto bad-channel detect + interpolate (re-fit per file).
    pub bad_channels: BadChannelStep,
    /// Re-reference; `None` = no montage step.
    pub montage:      Option<MontageSpec>,
    /// Ordered filter chain — each `FilterSpec` carries its own `enabled`.
    pub filters:      Vec<FilterSpec>,
    /// Modality scope for `filters` (`#[serde(default)]` keeps older recipes compatible).
    #[serde(default)]
    pub filter_scope: crate::dsp::FilterScope,
    /// ASR cleaning (its `enabled` gates it); portable — recalibrates per file.
    pub asr:          AsrSpec,
    /// ZapLine-plus spatial-spectral mains removal (its `enabled` gates it).
    /// `#[serde(default)]` preserves compatibility with v1 recipes saved without it.
    #[serde(default)]
    pub zapline:      ZapLineSpec,
    /// Resample / normalize; both off = no-op.
    pub preprocess:   Preprocess,
}

impl Default for Recipe {
    fn default() -> Self {
        Recipe {
            version:      RECIPE_VERSION,
            name:         "Untitled recipe".to_string(),
            bad_channels: BadChannelStep::default(),
            montage:      None,
            filters:      Vec::new(),
            filter_scope: crate::dsp::FilterScope::default(),
            asr:          AsrSpec::default(),
            zapline:      ZapLineSpec::default(),
            preprocess:   Preprocess::default(),
        }
    }
}

impl Recipe {
    /// Lift a recipe out of a document's edits, capturing *intent*: the portable
    /// specs verbatim, and bad channels as the on/off intent (the specific indices
    /// in `edits.interp` are file-specific and deliberately discarded).  The name
    /// is the caller's to set — an extract keeps the current recipe name.
    pub fn from_edits(edits: &Edits) -> Recipe {
        Recipe {
            version:      RECIPE_VERSION,
            name:         Recipe::default().name,
            bad_channels: BadChannelStep { enabled: edits.interp.is_some() },
            montage:      edits.montage.clone(),
            filters:      edits.filters.clone(),
            filter_scope: edits.filter_scope,
            asr:          edits.asr.unwrap_or_default(),
            zapline:      edits.zapline.unwrap_or_default(),
            preprocess:   edits.preprocess,
        }
    }

    /// Write the portable specs into `edits`, replacing filters / montage / ASR /
    /// ZapLine / preprocess.  Deliberately does **not** touch `interp` (bad channels):
    /// those need the file's samples, so the caller resolves them via detection — see
    /// [`wants_auto_badchan`](Self::wants_auto_badchan).
    pub fn apply_to(&self, edits: &mut Edits) {
        edits.filters      = self.filters.clone();
        edits.filter_scope = self.filter_scope;
        edits.montage    = self.montage.clone();
        edits.asr        = if self.asr.is_empty() { None } else { Some(self.asr) };
        edits.zapline    = if self.zapline.is_empty() { None } else { Some(self.zapline) };
        edits.preprocess = self.preprocess;
    }

    /// Whether applying this recipe should also kick off auto bad-channel detection
    /// (the one step that can't be resolved without the file's data).
    pub fn wants_auto_badchan(&self) -> bool {
        self.bad_channels.enabled
    }

    /// Number of enabled processing stages across the 6 editable pipeline steps.
    pub fn active_stage_count(&self) -> usize {
        [
            self.asr.enabled,
            self.bad_channels.enabled,
            self.montage.is_some(),
            self.zapline.enabled || self.filters.iter().any(|f| f.enabled),
            self.preprocess.resample_hz.is_some(),
            self.preprocess.normalize.is_on(),
        ]
        .into_iter()
        .filter(|&on| on)
        .count()
    }

    /// Built-in starter recipes `(title, subtitle, recipe)` tuned for `mains_hz`.
    pub fn presets(mains_hz: f64) -> Vec<(&'static str, &'static str, Recipe)> {
        let mains = if mains_hz > 10.0 { mains_hz } else { 50.0 };
        let bp = |low_hz, high_hz| FilterSpec {
            kind: FilterKind::BandPass { low_hz, high_hz, order: 4 },
            enabled: true,
        };
        let notch = FilterSpec {
            kind: FilterKind::Notch { freq_hz: mains, q: 30.0 },
            enabled: true,
        };

        let std_eeg = Recipe {
            name: "Standard EEG".into(),
            montage: Some(MontageSpec::Average),
            filters: vec![bp(0.5, 40.0), notch.clone()],
            ..Recipe::default()
        };
        let motor_imagery = Recipe {
            name: "Motor Imagery".into(),
            montage: Some(MontageSpec::Average),
            filters: vec![bp(8.0, 30.0), notch.clone()],
            ..Recipe::default()
        };
        let p300_erp = Recipe {
            name: "P300 ERP".into(),
            montage: Some(MontageSpec::Average),
            filters: vec![bp(0.5, 15.0), notch.clone()],
            ..Recipe::default()
        };
        let clean_export = Recipe {
            name: "Clean & Export".into(),
            asr: AsrSpec { enabled: true, cutoff: 20.0, calib_len_s: 30.0, ..AsrSpec::default() },
            bad_channels: BadChannelStep { enabled: true },
            montage: Some(MontageSpec::Average),
            filters: vec![bp(1.0, 40.0), notch],
            preprocess: Preprocess { resample_hz: Some(256.0), normalize: crate::io::Normalize::Off },
            ..Recipe::default()
        };

        vec![
            (
                "Standard EEG (0.5–40 Hz + CAR)",
                "Common average, 0.5–40 Hz band-pass, mains notch",
                std_eeg,
            ),
            (
                "Motor Imagery (CAR + 8–30 Hz)",
                "Common average, 8–30 Hz sensorimotor band-pass, mains notch",
                motor_imagery,
            ),
            (
                "P300 ERP (0.5–15 Hz + CAR)",
                "Common average, 0.5–15 Hz evoked band-pass, mains notch",
                p300_erp,
            ),
            (
                "Clean & Export (ASR + CAR + 1–40 Hz + 256 Hz)",
                "ASR, auto bad-ch, CAR, 1–40 Hz + notch, 256 Hz resample",
                clean_export,
            ),
        ]
    }

    // ── Filter-chain mutators (mirror the `Edits` filter methods) ──────────────

    pub fn add_filter(&mut self, kind: FilterKind) {
        self.filters.push(FilterSpec { kind, enabled: true });
    }
    pub fn delete_filter(&mut self, i: usize) {
        if i < self.filters.len() { self.filters.remove(i); }
    }
    pub fn toggle_filter(&mut self, i: usize) {
        if let Some(f) = self.filters.get_mut(i) { f.enabled = !f.enabled; }
    }
    pub fn set_filter_kind(&mut self, i: usize, kind: FilterKind) {
        if let Some(f) = self.filters.get_mut(i) { f.kind = kind; }
    }
    /// Move filter `from` to insertion index `to` (in the pre-move list) — the same
    /// index math as `Edits::reorder_channel`.
    pub fn reorder_filter(&mut self, from: usize, to: usize) {
        if from >= self.filters.len() { return; }
        let insert = (if to > from { to - 1 } else { to }).min(self.filters.len() - 1);
        if insert == from { return; }
        let f = self.filters.remove(from);
        self.filters.insert(insert, f);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hp(cutoff_hz: f64) -> FilterKind { FilterKind::HighPass { cutoff_hz, order: 2 } }
    fn lp(cutoff_hz: f64) -> FilterKind { FilterKind::LowPass  { cutoff_hz, order: 4 } }

    #[test]
    fn default_recipe_is_a_no_op() {
        let r = Recipe::default();
        assert!(!r.wants_auto_badchan());
        let mut e = Edits::default();
        e.add_annotation(1.0, "keep me".into());   // untouched by apply_to
        r.apply_to(&mut e);
        assert!(e.filters.is_empty());
        assert!(e.montage.is_none());
        assert!(e.asr.is_none());
        assert!(e.preprocess == Preprocess::default());
        assert!(e.interp.is_none());
        assert_eq!(e.annotations.len(), 1);        // apply_to leaves per-file edits alone
    }

    #[test]
    fn from_edits_captures_intent_not_indices() {
        let mut e = Edits::default();
        e.add_filter(hp(1.0));
        e.add_filter(lp(40.0));
        e.montage = Some(MontageSpec::Average);
        e.asr = Some(AsrSpec { enabled: true, cutoff: 8.0, ..AsrSpec::default() });
        e.preprocess = Preprocess { resample_hz: Some(128.0), normalize: crate::io::Normalize::Robust };
        e.set_bad_channels(vec![3, 17]);            // file-specific indices

        let r = Recipe::from_edits(&e);
        assert_eq!(r.filters.len(), 2);
        assert!(r.montage == Some(MontageSpec::Average));
        assert!(r.asr.enabled && (r.asr.cutoff - 8.0).abs() < 1e-9);
        assert_eq!(r.preprocess.resample_hz, Some(128.0));
        assert_eq!(r.preprocess.normalize, crate::io::Normalize::Robust);
        // Bad channels captured as *intent* only — the [3, 17] indices are dropped.
        assert!(r.wants_auto_badchan());
    }

    #[test]
    fn apply_to_writes_portable_specs_but_not_interp() {
        let mut r = Recipe::default();
        r.add_filter(hp(0.5));
        r.montage = Some(MontageSpec::Average);
        r.asr = AsrSpec { enabled: true, ..AsrSpec::default() };
        r.preprocess = Preprocess { resample_hz: Some(256.0), normalize: crate::io::Normalize::Off };
        r.bad_channels.enabled = true;

        // A target document that already has a (file-specific) bad-channel set.
        let mut e = Edits::default();
        e.set_bad_channels(vec![5]);
        r.apply_to(&mut e);

        assert_eq!(e.filters.len(), 1);
        assert!(e.montage == Some(MontageSpec::Average));
        assert!(e.asr.is_some_and(|s| s.enabled));
        assert_eq!(e.preprocess.resample_hz, Some(256.0));
        // interp is left to the caller's detection pass, so the old set survives here.
        assert_eq!(e.interp.as_ref().map(|s| s.bad.clone()), Some(vec![5]));
    }

    #[test]
    fn disabled_asr_applies_as_none() {
        let mut e = Edits::default();
        e.asr = Some(AsrSpec { enabled: true, ..AsrSpec::default() });
        Recipe::default().apply_to(&mut e);         // default recipe's ASR is disabled
        assert!(e.asr.is_none());
    }

    #[test]
    fn reorder_filter_moves_and_clamps() {
        let mut r = Recipe::default();
        r.add_filter(hp(1.0));   // idx 0
        r.add_filter(lp(40.0));  // idx 1
        r.add_filter(FilterKind::Notch { freq_hz: 50.0, q: 30.0 }); // idx 2

        r.reorder_filter(0, 3);  // move first to the end
        assert!(matches!(r.filters[2].kind, FilterKind::HighPass { .. }));
        assert!(matches!(r.filters[0].kind, FilterKind::LowPass  { .. }));

        r.reorder_filter(9, 0);  // out-of-range = no-op
        assert!(matches!(r.filters[0].kind, FilterKind::LowPass  { .. }));
    }

    #[test]
    fn json_round_trip_is_identity() {
        let mut r = Recipe { name: "my pipeline".into(), ..Recipe::default() };
        r.add_filter(hp(1.0));
        r.add_filter(lp(35.0));
        r.montage = Some(MontageSpec::Reference { refs: vec![0, 1] });
        r.asr = AsrSpec {
            enabled: true, cutoff: 12.0, calib_len_s: 20.0, calib_start_s: Some(5.0),
            metric: crate::asr::AsrMetric::Riemannian,
        };
        r.preprocess = Preprocess { resample_hz: Some(200.0), normalize: crate::io::Normalize::Robust };
        r.bad_channels.enabled = true;

        let json = serde_json::to_string_pretty(&r).unwrap();
        let back: Recipe = serde_json::from_str(&json).unwrap();
        assert!(r == back);
    }

    #[test]
    fn csd_montage_survives_recipe_round_trip() {
        let mut e = Edits::default();
        e.montage = Some(MontageSpec::csd_default());
        let r = Recipe::from_edits(&e);
        assert!(r.montage == Some(MontageSpec::csd_default()));

        let json = serde_json::to_string(&r).unwrap();
        let back: Recipe = serde_json::from_str(&json).unwrap();
        let mut target = Edits::default();
        back.apply_to(&mut target);
        assert!(target.montage == Some(MontageSpec::csd_default()));
    }

    #[test]
    fn zapline_survives_recipe_round_trip_and_legacy_json_defaults_off() {
        let mut e = Edits::default();
        e.set_zapline(ZapLineSpec { enabled: true, line_hz: 60.0, adaptive: true, n_remove: Some(2) });
        let r = Recipe::from_edits(&e);
        assert!(r.zapline.enabled && (r.zapline.line_hz - 60.0).abs() < 1e-9 && r.zapline.adaptive && r.zapline.n_remove == Some(2));

        let json = serde_json::to_string(&r).unwrap();
        let back: Recipe = serde_json::from_str(&json).unwrap();
        let mut target = Edits::default();
        back.apply_to(&mut target);
        assert!(target.zapline == Some(ZapLineSpec { enabled: true, line_hz: 60.0, adaptive: true, n_remove: Some(2) }));

        // Legacy v1 recipe JSON without a `zapline` field must deserialize with ZapLine disabled.
        let mut v: serde_json::Value = serde_json::from_str(&json).unwrap();
        v.as_object_mut().unwrap().remove("zapline");
        let legacy: Recipe = serde_json::from_value(v).unwrap();
        assert!(!legacy.zapline.enabled);
        assert_eq!(legacy.zapline.n_remove, None);
    }

    #[test]
    fn presets_are_valid_non_empty_and_round_trip_json() {
        let presets = Recipe::presets(50.0);
        assert_eq!(presets.len(), 4);
        for (title, _sub, r) in presets {
            assert!(r.active_stage_count() > 0, "preset {title} must enable at least one stage");
            let json = serde_json::to_string(&r).unwrap();
            let back: Recipe = serde_json::from_str(&json).unwrap();
            assert!(r == back, "preset {title} must survive JSON round-trip");
        }
    }
}
