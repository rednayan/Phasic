//! Montage section — chooses how displayed channels are re-derived from the
//! recorded ones: none (raw), common average reference (CAR), or re-reference to
//! one or more selected channels.  Purely a view: it reports the chosen
//! `MontageSpec` via `MontageResult`; the document applies it as an undoable
//! commit, which re-decodes through the new montage.  Mirrors the filters section.

use eframe::egui;
use egui_phosphor::regular as icon;
use crate::montage::MontageSpec;
use super::theme::{self, UiExt};

/// Inputs for the montage section, derived from the focused document.
pub struct MontageView<'a> {
    /// The active montage, if any.
    pub spec:           Option<&'a MontageSpec>,
    /// Source channel names (the basis a reference / bipolar selection indexes into).
    pub channel_names:  &'a [String],
    /// Count of scalp EEG channels with resolved 3D positions (CSD requires ≥ 4).
    pub csd_positioned: usize,
    /// Count of eligible scalp EEG channels (for CAR / Ref / CSD status readouts).
    pub eeg_count:      usize,
    /// Per-source-channel EEG mask (parallel to `channel_names`).
    pub channel_is_eeg: &'a [bool],
}

/// Persistent buffers for the bipolar "add pair" combos & Ref search box, owned by the app.
pub struct MontageBuffers<'a> {
    pub pair_a:     &'a mut usize,
    pub pair_b:     &'a mut usize,
    pub ref_filter: &'a mut String,
}

/// What the user changed this frame.  `set = Some(None)` clears to raw;
/// `Some(Some(spec))` applies a montage.
#[derive(Default)]
pub struct MontageResult {
    pub set: Option<Option<MontageSpec>>,
}

/// Render the montage section into `ui`.
pub fn body(ui: &mut egui::Ui, view: MontageView<'_>, bufs: MontageBuffers<'_>) -> MontageResult {
    let mut res = MontageResult::default();

    let is_ref = matches!(view.spec, Some(MontageSpec::Reference { .. }));
    let is_bip = matches!(view.spec, Some(MontageSpec::Bipolar { .. }));
    let is_csd = matches!(view.spec, Some(MontageSpec::Csd { .. }));

    // Reference mode as a segmented switch (None · CAR · Ref · Bipolar · CSD).
    let sel = match view.spec {
        None                                 => 0,
        Some(MontageSpec::Average)           => 1,
        Some(MontageSpec::Reference { .. })  => 2,
        Some(MontageSpec::Bipolar { .. })    => 3,
        Some(MontageSpec::Csd { .. })        => 4,
    };
    if let Some(i) = theme::segmented(ui, &["None", "CAR", "Ref", "Bipolar", "CSD"], sel) {
        if i != sel {
            // New refs/pairs start empty (identity until channels/pairs are picked).
            res.set = Some(match i {
                0 => None,
                1 => Some(MontageSpec::Average),
                2 => Some(MontageSpec::Reference { refs: Vec::new() }),
                3 => Some(MontageSpec::Bipolar { pairs: Vec::new() }),
                _ => Some(MontageSpec::csd_default()),
            });
        }
    }
    ui.add_space(theme::space::XS);
    ui.faint_label(match sel {
        0 => "Raw recorded channels — no re-referencing.",
        1 => "Common average reference across scalp EEG channels.",
        2 => "Subtract the mean of chosen reference channels.",
        3 => "Custom bipolar A−B channel pairs.",
        _ => "Surface Laplacian (Perrin 1989) — reference-free radial current density (µV/m²).",
    });

    if sel == 1 {
        ui.add_space(theme::space::XS);
        theme::card(ui, |ui| {
            if view.eeg_count == 0 {
                ui.colored_label(theme::warn(), "No scalp EEG channels — passing through raw.");
            } else {
                ui.muted_label(format!("Common average across {} scalp EEG channels.", view.eeg_count));
                if view.eeg_count < view.channel_names.len() {
                    ui.faint_label("Non-EEG channels pass through untouched.");
                }
            }
        });
    }

    if is_csd {
        csd_editor(ui, &view, &mut res);
    } else if is_bip {
        bipolar_editor(ui, &view, bufs, &mut res);
    } else if is_ref {
        ref_editor(ui, &view, bufs, &mut res);
    }

    res
}

/// Custom reference editor: quick 10-20 reference presets, channel search, and
/// EEG-scoped channel picker.
fn ref_editor(
    ui:   &mut egui::Ui,
    view: &MontageView<'_>,
    bufs: MontageBuffers<'_>,
    res:  &mut MontageResult,
) {
    let current: Vec<usize> = match view.spec {
        Some(MontageSpec::Reference { refs }) => refs.clone(),
        _ => Vec::new(),
    };
    let names = view.channel_names;

    ui.add_space(theme::space::XS);
    if view.eeg_count > 0 && view.eeg_count < names.len() {
        ui.faint_label(format!(
            "Re-references {} scalp EEG channels; non-EEG pass through.",
            view.eeg_count,
        ));
    }

    // Quick reference presets when standard electrodes exist in this recording.
    let m1m2 = find_electrode(names, "M1").zip(find_electrode(names, "M2"));
    let a1a2 = find_electrode(names, "A1").zip(find_electrode(names, "A2"));
    let cz   = find_electrode(names, "Cz");
    if m1m2.is_some() || a1a2.is_some() || cz.is_some() || !current.is_empty() {
        ui.add_space(theme::space::XS);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(theme::space::GAP, theme::space::SM);
            if let Some((a, b)) = m1m2 {
                let mut target = vec![a, b];
                target.sort_unstable();
                if theme::chip_toggle(ui, "M1 + M2", current == target, None).clicked() {
                    res.set = Some(Some(MontageSpec::Reference { refs: target }));
                }
            }
            if let Some((a, b)) = a1a2 {
                let mut target = vec![a, b];
                target.sort_unstable();
                if theme::chip_toggle(ui, "A1 + A2", current == target, None).clicked() {
                    res.set = Some(Some(MontageSpec::Reference { refs: target }));
                }
            }
            if let Some(c) = cz {
                let target = vec![c];
                if theme::chip_toggle(ui, "Cz", current == target, None).clicked() {
                    res.set = Some(Some(MontageSpec::Reference { refs: target }));
                }
            }
            if !current.is_empty() && ui.button("Clear").clicked() {
                res.set = Some(Some(MontageSpec::Reference { refs: Vec::new() }));
            }
        });
    }

    ui.add_space(theme::space::XS);
    if current.is_empty() {
        ui.faint_label("Pick one or more reference channels (none = unchanged).");
    } else {
        let picked: String = current.iter()
            .filter_map(|&i| names.get(i).map(String::as_str))
            .collect::<Vec<_>>()
            .join(" + ");
        ui.muted_label(format!("Ref: {picked}"));
    }

    // Channel search box.
    ui.add_space(theme::space::XS);
    ui.horizontal(|ui| {
        let clear_w = if bufs.ref_filter.is_empty() { 0.0 } else { 22.0 };
        ui.add(
            egui::TextEdit::singleline(bufs.ref_filter)
                .hint_text(format!("{} Filter channels…", icon::MAGNIFYING_GLASS))
                .desired_width((ui.available_width() - clear_w).max(80.0)),
        );
        if !bufs.ref_filter.is_empty()
            && ui.add(egui::Button::new(icon::X).frame(false)).on_hover_text("Clear filter").clicked()
        {
            bufs.ref_filter.clear();
        }
    });

    ui.add_space(theme::space::XS);
    let q = bufs.ref_filter.trim().to_ascii_lowercase();
    let max_h = (ui.available_height() - 4.0).max(120.0);
    egui::ScrollArea::vertical()
        .id_salt("montage_ref_scroll")
        .auto_shrink([false, false])
        .max_height(max_h)
        .show(ui, |ui| {
            for (i, name) in names.iter().enumerate() {
                if !q.is_empty() && !name.to_ascii_lowercase().contains(&q) {
                    continue;
                }
                let mut on = current.contains(&i);
                let is_eeg = view.channel_is_eeg.get(i).copied().unwrap_or(true);
                let label = if is_eeg {
                    egui::RichText::new(name)
                } else {
                    egui::RichText::new(name).color(theme::text_muted())
                };
                if ui.checkbox(&mut on, label).changed() {
                    let mut refs = current.clone();
                    if on { refs.push(i); } else { refs.retain(|&r| r != i); }
                    refs.sort_unstable();
                    res.set = Some(Some(MontageSpec::Reference { refs }));
                }
            }
        });
}

/// CSD (Surface Laplacian) parameter editor: Tikhonov smoothing λ², spline
/// stiffness m, and spherical head radius R.
fn csd_editor(ui: &mut egui::Ui, view: &MontageView<'_>, res: &mut MontageResult) {
    let Some(MontageSpec::Csd { lambda, stiffness, n_legendre, head_radius }) = view.spec else {
        return;
    };
    let (mut lambda, mut stiffness, n_legendre, mut radius_cm) =
        (*lambda, *stiffness, *n_legendre, (*head_radius * 100.0).clamp(5.0, 15.0));
    let mut changed = false;

    ui.add_space(theme::space::XS);
    theme::card(ui, |ui| {
        if view.csd_positioned < 4 {
            ui.colored_label(
                theme::warn(),
                format!("Needs ≥ 4 positioned EEG channels (found {}) — passing through raw.", view.csd_positioned),
            );
        } else {
            ui.muted_label(format!(
                "{}/{} EEG positioned → µV/m²",
                view.csd_positioned,
                view.eeg_count.max(view.csd_positioned),
            ));
            if view.csd_positioned < 19 {
                ui.colored_label(
                    theme::warn(),
                    "Low electrode density (< 19) — CSD estimates are coarse.",
                );
            } else if view.csd_positioned < view.channel_names.len() {
                ui.faint_label("Unpositioned / non-EEG channels pass through in native units.");
            }
        }

        ui.add_space(theme::space::GAP);
        egui::Grid::new("csd_params_grid")
            .num_columns(2)
            .spacing([theme::space::MD, theme::space::GAP])
            .show(ui, |ui| {
                // Smoothing λ² (log-spaced presets matching MNE / Kayser & Tenke).
                ui.muted_label("Smoothing λ²");
                const LAMBDAS: &[(f64, &str)] = &[
                    (1e-6, "1e-6 (sharp)"),
                    (1e-5, "1e-5 (default)"),
                    (1e-4, "1e-4 (moderate)"),
                    (1e-3, "1e-3 (smooth)"),
                    (1e-2, "1e-2 (very smooth)"),
                ];
                let lam_text = LAMBDAS.iter()
                    .find(|&&(v, _)| (v - lambda).abs() / v.max(1e-12) < 1e-3)
                    .map(|&(_, s)| s.to_string())
                    .unwrap_or_else(|| format!("{lambda:.1e}"));
                egui::ComboBox::from_id_salt("csd_lambda")
                    .selected_text(lam_text)
                    .show_ui(ui, |ui| {
                        for &(val, label) in LAMBDAS {
                            let active = (val - lambda).abs() / val.max(1e-12) < 1e-3;
                            if ui.selectable_label(active, label).clicked() && !active {
                                lambda = val;
                                changed = true;
                            }
                        }
                    });
                ui.end_row();

                // Spline order / stiffness m.
                ui.muted_label("Stiffness m");
                const STIFFNESSES: &[(u32, &str)] = &[
                    (2, "2 (flexible)"),
                    (3, "3 (medium)"),
                    (4, "4 (default)"),
                    (5, "5 (stiff)"),
                ];
                let m_text = STIFFNESSES.iter()
                    .find(|&&(v, _)| v == stiffness)
                    .map(|&(_, s)| s.to_string())
                    .unwrap_or_else(|| stiffness.to_string());
                egui::ComboBox::from_id_salt("csd_stiffness")
                    .selected_text(m_text)
                    .show_ui(ui, |ui| {
                        for &(val, label) in STIFFNESSES {
                            if ui.selectable_label(stiffness == val, label).clicked() && stiffness != val {
                                stiffness = val;
                                changed = true;
                            }
                        }
                    });
                ui.end_row();

                // Head radius R in cm (stored in meters).
                ui.muted_label("Head radius");
                let r = ui.add(
                    egui::DragValue::new(&mut radius_cm)
                        .speed(0.05)
                        .range(5.0..=15.0)
                        .fixed_decimals(1)
                        .suffix(" cm"),
                );
                if r.drag_stopped() || r.lost_focus() {
                    changed = true;
                }
                ui.end_row();
            });

        let def = MontageSpec::csd_default();
        if view.spec != Some(&def) {
            ui.add_space(theme::space::SM);
            if ui.button("Reset defaults").clicked() {
                res.set = Some(Some(def));
            }
        }
    });

    if changed {
        res.set = Some(Some(MontageSpec::Csd {
            lambda,
            stiffness,
            n_legendre,
            head_radius: radius_cm / 100.0,
        }));
    }
}

/// Custom bipolar editor: list existing A−B pairs (deletable), add a new pair via
/// two channel pickers, and a 10-20 "double-banana" preset built by name match.
fn bipolar_editor(
    ui:   &mut egui::Ui,
    view: &MontageView<'_>,
    bufs: MontageBuffers<'_>,
    res:  &mut MontageResult,
) {
    let names = view.channel_names;
    if names.is_empty() {
        ui.muted_label("No channels.");
        return;
    }
    let label = |i: usize| names.get(i).map(String::as_str).unwrap_or("?");
    let pairs: Vec<(usize, usize)> = match view.spec {
        Some(MontageSpec::Bipolar { pairs }) => pairs.clone(),
        _ => Vec::new(),
    };

    ui.add_space(theme::space::XS);

    // Existing pairs (collapse the scroll area completely when empty so there's no blank void).
    if pairs.is_empty() {
        ui.faint_label("No pairs yet — passing through raw. Add a pair or load a preset below.");
    } else {
        ui.horizontal(|ui| {
            ui.muted_label(format!("{} pairs", pairs.len()));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("Clear all").clicked() {
                    res.set = Some(Some(MontageSpec::Bipolar { pairs: Vec::new() }));
                }
            });
        });
        ui.add_space(theme::space::XS);
        egui::ScrollArea::vertical()
            .id_salt("montage_bip_scroll")
            .auto_shrink([false, true])
            .max_height(180.0)
            .show(ui, |ui| {
                for (i, &(a, b)) in pairs.iter().enumerate() {
                    ui.horizontal(|ui| {
                        if ui.add(egui::Button::new(icon::X).frame(false)).on_hover_text("Remove").clicked() {
                            let mut next = pairs.clone();
                            next.remove(i);
                            res.set = Some(Some(MontageSpec::Bipolar { pairs: next }));
                        }
                        ui.label(format!("{} − {}", label(a), label(b)));
                    });
                }
            });
    }

    ui.add_space(theme::space::SM);
    ui.separator();
    ui.add_space(theme::space::SM);

    // Add a new pair via two channel pickers (deduplicated).
    *bufs.pair_a = (*bufs.pair_a).min(names.len() - 1);
    *bufs.pair_b = (*bufs.pair_b).min(names.len() - 1);
    let can_add = *bufs.pair_a != *bufs.pair_b && !pairs.contains(&(*bufs.pair_a, *bufs.pair_b));
    ui.horizontal(|ui| {
        let cb_w = ((ui.available_width() - 88.0) * 0.5).clamp(56.0, 96.0);
        egui::ComboBox::from_id_salt("bip_a").width(cb_w).selected_text(label(*bufs.pair_a)).show_ui(ui, |ui| {
            for i in 0..names.len() { ui.selectable_value(bufs.pair_a, i, label(i)); }
        });
        ui.muted_label("−");
        egui::ComboBox::from_id_salt("bip_b").width(cb_w).selected_text(label(*bufs.pair_b)).show_ui(ui, |ui| {
            for i in 0..names.len() { ui.selectable_value(bufs.pair_b, i, label(i)); }
        });
        if ui.add_enabled(can_add,
            egui::Button::new(format!("{} Add", icon::PLUS))).clicked()
        {
            let mut next = pairs.clone();
            next.push((*bufs.pair_a, *bufs.pair_b));
            res.set = Some(Some(MontageSpec::Bipolar { pairs: next }));
        }
    });

    ui.add_space(theme::space::GAP);
    let long_preset = double_banana(names);
    let trans_preset = transverse_bipolar(names);
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(theme::space::GAP, theme::space::SM);
        if ui.add_enabled(!long_preset.is_empty(),
            egui::Button::new("10-20 Double-banana"))
            .on_hover_text(format!("{} longitudinal bipolar pairs matched", long_preset.len()))
            .clicked()
        {
            res.set = Some(Some(MontageSpec::Bipolar { pairs: long_preset }));
        }
        if ui.add_enabled(!trans_preset.is_empty(),
            egui::Button::new("10-20 Transverse"))
            .on_hover_text(format!("{} transverse bipolar pairs matched", trans_preset.len()))
            .clicked()
        {
            res.set = Some(Some(MontageSpec::Bipolar { pairs: trans_preset }));
        }
    });
}

/// Standard ACNS transverse-bipolar chain (14 pairs across frontal, central, parietal,
/// and occipital coronal rows).
pub(crate) fn transverse_bipolar(names: &[String]) -> Vec<(usize, usize)> {
    const CHAIN: &[(&str, &str)] = &[
        ("Fp1", "Fp2"),
        ("F7", "F3"), ("F3", "Fz"), ("Fz", "F4"), ("F4", "F8"),
        ("T7", "C3"), ("C3", "Cz"), ("Cz", "C4"), ("C4", "T8"),
        ("P7", "P3"), ("P3", "Pz"), ("Pz", "P4"), ("P4", "P8"),
        ("O1", "O2"),
    ];
    CHAIN.iter()
        .filter_map(|&(a, b)| Some((find_electrode(names, a)?, find_electrode(names, b)?)))
        .collect()
}

/// The standard longitudinal-bipolar ("double banana") chain, as electrode-label
/// pairs.  Resolved against the file's channel names (case-insensitive, with
/// old/new 10-20 aliases); only pairs whose *both* electrodes exist are kept.
pub(crate) fn double_banana(names: &[String]) -> Vec<(usize, usize)> {
    const CHAIN: &[(&str, &str)] = &[
        ("Fp1", "F7"), ("F7", "T7"), ("T7", "P7"), ("P7", "O1"),
        ("Fp1", "F3"), ("F3", "C3"), ("C3", "P3"), ("P3", "O1"),
        ("Fp2", "F8"), ("F8", "T8"), ("T8", "P8"), ("P8", "O2"),
        ("Fp2", "F4"), ("F4", "C4"), ("C4", "P4"), ("P4", "O2"),
        ("Fz", "Cz"), ("Cz", "Pz"),
    ];
    CHAIN.iter()
        .filter_map(|&(a, b)| Some((find_electrode(names, a)?, find_electrode(names, b)?)))
        .collect()
}

/// Find a channel by 10-20 electrode label, case-insensitively, accepting:
/// - leading `"EEG "` prefix (`EEG Fp1-REF`),
/// - referential suffixes (`-REF`, `-LE`, `-AR`, `-AVG`, `-CAR`, `-M1`, `-M2`, `-A1`, `-A2`),
///   while rejecting already-bipolar electrode pairs (`FP1-F7`, `F3-C3`),
/// - trailing BCI2000 dots (`Fc5.`, `Cz..`),
/// - old (T3/T4/T5/T6) ⇄ new (T7/T8/P7/P8) naming.
pub(crate) fn find_electrode(names: &[String], label: &str) -> Option<usize> {
    const REF_SUFFIXES: &[&str] = &["REF", "LE", "AR", "AVG", "CAR", "M1", "M2", "A1", "A2"];
    let label_up = label.trim().to_ascii_uppercase();
    let alias = match label_up.as_str() {
        "T7" => "T3", "T8" => "T4", "P7" => "T5", "P8" => "T6",
        "T3" => "T7", "T4" => "T8", "T5" => "P7", "T6" => "P8",
        _ => "",
    };
    names.iter().position(|raw| {
        let mut s = raw.trim();
        if s.len() >= 4 && s[..4].eq_ignore_ascii_case("eeg ") {
            s = s[4..].trim_start();
        }
        let base = if let Some((l, r)) = s.split_once('-') {
            let r_clean = r.trim().trim_end_matches('.');
            if REF_SUFFIXES.iter().any(|&suf| r_clean.eq_ignore_ascii_case(suf)) {
                l.trim()
            } else {
                // Already a bipolar pair (e.g. "FP1-F7") — do not match as a single electrode.
                return false;
            }
        } else {
            s
        };
        let n = base.trim_end_matches('.');
        n.eq_ignore_ascii_case(label) || (!alias.is_empty() && n.eq_ignore_ascii_case(alias))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn find_electrode_is_case_insensitive_and_aliased() {
        let n = names(&["fp1", "T3", " O1 "]);
        assert_eq!(find_electrode(&n, "Fp1"), Some(0));   // case-insensitive
        assert_eq!(find_electrode(&n, "T7"), Some(1));    // new→old alias (T7≡T3)
        assert_eq!(find_electrode(&n, "O1"), Some(2));    // trimmed
        assert_eq!(find_electrode(&n, "Cz"), None);       // absent
    }

    #[test]
    fn double_banana_keeps_only_present_pairs() {
        // Only Fp1, F3, C3 present ⇒ just the Fp1-F3 and F3-C3 links survive.
        let n = names(&["Fp1", "F3", "C3"]);
        let pairs = double_banana(&n);
        let labelled: Vec<(String, String)> = pairs.iter()
            .map(|&(a, b)| (n[a].clone(), n[b].clone())).collect();
        assert!(labelled.contains(&("Fp1".into(), "F3".into())));
        assert!(labelled.contains(&("F3".into(), "C3".into())));
        // No pair references a missing electrode.
        assert!(pairs.iter().all(|&(a, b)| a < n.len() && b < n.len()));
    }

    #[test]
    fn double_banana_empty_when_no_match() {
        let n = names(&["EEG1", "EEG2", "X"]);
        assert!(double_banana(&n).is_empty());
    }

    #[test]
    fn find_electrode_handles_clinical_ref_and_skips_bipolar() {
        let n = names(&["EEG Fp1-REF", "F3-M2", "Cz..", "FP1-F7", "F7-T7"]);
        assert_eq!(find_electrode(&n, "Fp1"), Some(0));
        assert_eq!(find_electrode(&n, "F3"),  Some(1));
        assert_eq!(find_electrode(&n, "Cz"),  Some(2));
        // Already-bipolar channels must not falsely match as single electrodes.
        assert_eq!(find_electrode(&n, "F7"),  None);
    }
}
