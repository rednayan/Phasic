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
}

/// Persistent buffers for the bipolar "add pair" combos, owned by the app.
pub struct MontageBuffers<'a> {
    pub pair_a: &'a mut usize,
    pub pair_b: &'a mut usize,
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

    if is_csd {
        csd_editor(ui, &view, &mut res);
    }

    if is_bip {
        bipolar_editor(ui, &view, bufs, &mut res);
    }

    if is_ref {
        let current: Vec<usize> = match view.spec {
            Some(MontageSpec::Reference { refs }) => refs.clone(),
            _ => Vec::new(),
        };
        ui.add_space(theme::space::XS);
        ui.muted_label("Subtract the mean of:");
        if current.is_empty() {
            ui.faint_label("Pick one or more reference channels (none = unchanged).");
        }
        ui.add_space(theme::space::XS);
        let max_h = (ui.available_height() - 4.0).max(120.0);
        egui::ScrollArea::vertical()
            .id_salt("montage_ref_scroll")
            .auto_shrink([false, false])
            .max_height(max_h)
            .show(ui, |ui| {
                for (i, name) in view.channel_names.iter().enumerate() {
                    let mut on = current.contains(&i);
                    if ui.checkbox(&mut on, name).changed() {
                        let mut refs = current.clone();
                        if on { refs.push(i); } else { refs.retain(|&r| r != i); }
                        refs.sort_unstable();
                        res.set = Some(Some(MontageSpec::Reference { refs }));
                    }
                }
            });
    }

    res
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
    if view.csd_positioned < 4 {
        ui.colored_label(
            theme::warn(),
            format!("Needs ≥ 4 positioned EEG channels (found {}) — passing through raw.", view.csd_positioned),
        );
    } else {
        ui.muted_label(format!("{} positioned EEG channels → µV/m²", view.csd_positioned));
    }

    ui.add_space(theme::space::XS);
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

    // Existing pairs, each deletable.
    egui::ScrollArea::vertical().auto_shrink([false, false]).max_height(160.0).show(ui, |ui| {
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
    if pairs.is_empty() {
        ui.muted_label("No pairs yet — add below, or load the 10-20 preset.");
    }

    ui.add_space(theme::space::SM);
    ui.separator();
    ui.add_space(theme::space::SM);

    // Add a new pair via two channel pickers.
    *bufs.pair_a = (*bufs.pair_a).min(names.len() - 1);
    *bufs.pair_b = (*bufs.pair_b).min(names.len() - 1);
    ui.horizontal(|ui| {
        egui::ComboBox::from_id_salt("bip_a").selected_text(label(*bufs.pair_a)).show_ui(ui, |ui| {
            for i in 0..names.len() { ui.selectable_value(bufs.pair_a, i, label(i)); }
        });
        ui.muted_label("−");
        egui::ComboBox::from_id_salt("bip_b").selected_text(label(*bufs.pair_b)).show_ui(ui, |ui| {
            for i in 0..names.len() { ui.selectable_value(bufs.pair_b, i, label(i)); }
        });
        if ui.add_enabled(*bufs.pair_a != *bufs.pair_b,
            egui::Button::new(format!("{}  Add", icon::PLUS))).clicked()
        {
            let mut next = pairs.clone();
            next.push((*bufs.pair_a, *bufs.pair_b));
            res.set = Some(Some(MontageSpec::Bipolar { pairs: next }));
        }
    });

    ui.add_space(theme::space::XS);
    let preset = double_banana(names);
    if ui.add_enabled(!preset.is_empty(),
        egui::Button::new("Load 10-20 double-banana"))
        .on_hover_text(format!("{} standard pairs matched to this file's channels", preset.len()))
        .clicked()
    {
        res.set = Some(Some(MontageSpec::Bipolar { pairs: preset }));
    }
}

/// The standard longitudinal-bipolar ("double banana") chain, as electrode-label
/// pairs.  Resolved against the file's channel names (case-insensitive, with
/// old/new 10-20 aliases); only pairs whose *both* electrodes exist are kept.
fn double_banana(names: &[String]) -> Vec<(usize, usize)> {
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

/// Find a channel by 10-20 electrode label, case-insensitively, accepting the
/// old (T3/T4/T5/T6) ⇄ new (T7/T8/P7/P8) naming on either side.
fn find_electrode(names: &[String], label: &str) -> Option<usize> {
    let alias = match label {
        "T7" => "T3", "T8" => "T4", "P7" => "T5", "P8" => "T6",
        _ => "",
    };
    names.iter().position(|n| {
        let n = n.trim().trim_end_matches('.');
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
}
