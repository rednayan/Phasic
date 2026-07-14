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
    pub spec:          Option<&'a MontageSpec>,
    /// Source channel names (the basis a reference / bipolar selection indexes into).
    pub channel_names: &'a [String],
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

    // Reference mode as a segmented switch (None · CAR · Ref · Bipolar).
    let sel = match view.spec {
        None                                 => 0,
        Some(MontageSpec::Average)           => 1,
        Some(MontageSpec::Reference { .. })  => 2,
        Some(MontageSpec::Bipolar { .. })    => 3,
    };
    if let Some(i) = theme::segmented(ui, &["None", "CAR", "Ref", "Bipolar"], sel) {
        if i != sel {
            // New refs/pairs start empty (identity until channels/pairs are picked).
            res.set = Some(match i {
                0 => None,
                1 => Some(MontageSpec::Average),
                2 => Some(MontageSpec::Reference { refs: Vec::new() }),
                _ => Some(MontageSpec::Bipolar { pairs: Vec::new() }),
            });
        }
    }
    ui.add_space(theme::space::XS);
    ui.faint_label(match sel {
        0 => "Raw recorded channels — no re-referencing.",
        1 => "Common average reference across all channels.",
        2 => "Subtract the mean of chosen reference channels.",
        _ => "Custom bipolar A−B channel pairs.",
    });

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
        ui.add_space(theme::space::XS);
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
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
        if current.is_empty() {
            ui.add_space(theme::space::XS);
            ui.muted_label("Pick one or more reference channels (none = unchanged).");
        }
    }

    res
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
        let n = n.trim();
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
