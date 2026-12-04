//! Bad-channel section — review per-channel quality metrics and choose which
//! channels to reconstruct via spherical-spline interpolation.
//!
//! Hybrid workflow: a background detection pass suggests bad channels (flat,
//! noisy, line-noise, or uncorrelated with neighbors); the user confirms with
//! "Auto-detect", or toggles any channel manually.  Purely a view — it reports
//! the chosen bad set via `BadChannelsResult`; the document applies it as an
//! undoable commit that re-decodes through the interpolation.  Mirrors montage.

use eframe::egui;
use egui_phosphor::regular as icon;
use crate::interp::detect::ChannelMetrics;
use super::theme::{self, UiExt};

/// Inputs for the bad-channel section, derived from the focused document.
pub struct BadChannelsView<'a> {
    /// Completed detection metrics (source order), or `None` while computing.
    pub metrics:             Option<&'a [ChannelMetrics]>,
    /// Source-channel indices currently flagged bad (from the interp spec).
    pub bad:                 &'a [usize],
    /// Source channel names, used when metrics haven't arrived yet.
    pub channel_names:       &'a [String],
    /// Per-source-channel 3D position availability (parallel to `channel_names`).
    pub positions_available: &'a [bool],
    /// Per-source-channel scalp-EEG mask (parallel to `channel_names`).
    pub channel_is_eeg:      &'a [bool],
}

/// Persistent UI filter state for the bad-channel drawer, owned by the app.
pub struct BadChannelsBuffers<'a> {
    pub filter:       &'a mut String,
    pub flagged_only: &'a mut bool,
}

/// What the user changed this frame: a replacement bad-channel set, if any.
#[derive(Default)]
pub struct BadChannelsResult {
    pub set: Option<Vec<usize>>,
}

/// Render the bad-channel section into `ui`.
pub fn body(
    ui:   &mut egui::Ui,
    view: BadChannelsView<'_>,
    bufs: BadChannelsBuffers<'_>,
) -> BadChannelsResult {
    let mut res = BadChannelsResult::default();
    let bad: std::collections::HashSet<usize> = view.bad.iter().copied().collect();

    let suggested_count = view.metrics.map_or(0, |m| m.iter().filter(|c| c.evaluated && c.flags.any()).count());
    let any_eeg = view.channel_is_eeg.iter().any(|&b| b);
    let is_elig = |i: usize| !any_eeg || view.channel_is_eeg.get(i).copied().unwrap_or(true);
    let has_pos = |i: usize| view.positions_available.get(i).copied().unwrap_or(false);
    let n_good_pos = (0..view.channel_names.len())
        .filter(|&i| !bad.contains(&i) && is_elig(i) && has_pos(i))
        .count();
    let is_interp = |i: usize| bad.contains(&i) && is_elig(i) && has_pos(i) && n_good_pos >= 3;
    let n_interp = bad.iter().filter(|&&i| is_interp(i)).count();
    let n_uninterp = bad.len().saturating_sub(n_interp);

    // ── Actions: auto-detect from metrics, clear all, or filter to flagged ───
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(theme::space::GAP, theme::space::SM);
        let ready = view.metrics.is_some();
        if ui.add_enabled(ready, egui::Button::new("Auto-detect"))
            .on_hover_text("Flag every scalp EEG channel suggested by PREP QC (flat / noisy / HF noise / line / uncorrelated)")
            .clicked()
        {
            if let Some(m) = view.metrics {
                res.set = Some(crate::interp::detect::suggested_bad(m));
            }
        }
        if ui.add_enabled(!bad.is_empty(), egui::Button::new("Clear"))
            .on_hover_text("Un-flag all channels (no interpolation)")
            .clicked()
        {
            res.set = Some(Vec::new());
        }
        if ready && (suggested_count > 0 || !bad.is_empty()) {
            if theme::chip_toggle(ui, "Flagged only", *bufs.flagged_only, None)
                .on_hover_text("Show only suggested or bad channels")
                .clicked()
            {
                *bufs.flagged_only = !*bufs.flagged_only;
            }
        } else {
            *bufs.flagged_only = false;
        }
    });

    // ── Summary card ─────────────────────────────────────────────────────────
    ui.add_space(theme::space::XS);
    theme::card(ui, |ui| {
        match view.metrics {
            None => { ui.muted_label("Analyzing scalp EEG channels…"); }
            Some(m) => {
                let n_eeg = m.iter().filter(|c| c.evaluated).count();
                ui.muted_label(format!("{n_eeg} EEG · {suggested_count} suggested · {n_interp} interpolated"));
                if n_uninterp > 0 {
                    ui.colored_label(
                        theme::warn(),
                        format!("{n_uninterp} marked bad without 3D pos (excluded from CAR, not interpolated)."),
                    );
                }
            }
        }
    });

    // ── Channel search box ───────────────────────────────────────────────────
    ui.add_space(theme::space::XS);
    ui.horizontal(|ui| {
        let clear_w = if bufs.filter.is_empty() { 0.0 } else { 22.0 };
        ui.add(
            egui::TextEdit::singleline(bufs.filter)
                .hint_text(format!("{} Filter channels…", icon::MAGNIFYING_GLASS))
                .desired_width((ui.available_width() - clear_w).max(80.0)),
        );
        if !bufs.filter.is_empty()
            && ui.add(egui::Button::new(icon::X).frame(false)).on_hover_text("Clear filter").clicked()
        {
            bufs.filter.clear();
        }
    });
    ui.add_space(theme::space::XS);

    // ── Per-channel list ─────────────────────────────────────────────────────
    // Toggling emits the full new bad set (add or remove the toggled index).
    let mut toggle = |idx: usize, now_bad: bool| {
        let mut next: Vec<usize> = bad.iter().copied().collect();
        next.retain(|&i| i != idx);
        if now_bad { next.push(idx); }
        next.sort_unstable();
        res.set = Some(next);
    };
    let q = bufs.filter.trim().to_ascii_lowercase();
    let matches_q = |name: &str| q.is_empty() || name.to_ascii_lowercase().contains(&q);

    egui::ScrollArea::vertical()
        .id_salt("badchan_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            match view.metrics {
                Some(metrics) => {
                    // 1. Evaluated scalp EEG channels first.
                    for m in metrics.iter().filter(|m| m.evaluated) {
                        let on = bad.contains(&m.index);
                        if *bufs.flagged_only && !m.flags.any() && !on { continue; }
                        if !matches_q(&m.name) { continue; }
                        let mut checked = on;
                        let tip = metric_tooltip(m);
                        ui.horizontal(|ui| {
                            let cb = ui.checkbox(&mut checked, &m.name).on_hover_text(&tip);
                            if cb.changed() {
                                toggle(m.index, checked);
                            }
                            if m.flags.any() {
                                theme::chip_badge(ui, &format!("{} {}", icon::FLAG, m.flags.reason()), theme::error())
                                    .on_hover_text(&tip);
                            }
                            if on {
                                if is_interp(m.index) {
                                    theme::chip_badge(ui, "interp", theme::accent())
                                        .on_hover_text("Reconstructed via spherical-spline interpolation");
                                } else {
                                    theme::chip_badge(ui, "no pos", theme::warn())
                                        .on_hover_text("No 3D position — excluded from CAR, not spline-interpolated");
                                }
                            } else if !m.has_position {
                                ui.faint_label("no pos");
                            }
                        });
                    }
                    // 2. Non-EEG channels separated below (hidden when "Flagged only" is active unless manually flagged).
                    let non_eeg: Vec<&ChannelMetrics> = metrics.iter()
                        .filter(|m| !m.evaluated && matches_q(&m.name) && (!*bufs.flagged_only || bad.contains(&m.index)))
                        .collect();
                    if !non_eeg.is_empty() {
                        ui.add_space(theme::space::SM);
                        ui.separator();
                        ui.add_space(theme::space::XS);
                        ui.faint_label("Non-EEG (excluded from auto-QC)");
                        for m in non_eeg {
                            let mut checked = bad.contains(&m.index);
                            ui.horizontal(|ui| {
                                let label = egui::RichText::new(&m.name).color(theme::text_muted());
                                if ui.checkbox(&mut checked, label).changed() {
                                    toggle(m.index, checked);
                                }
                            });
                        }
                    }
                }
                // Metrics not ready yet — still allow manual flagging by name.
                None => {
                    for (i, name) in view.channel_names.iter().enumerate() {
                        if !matches_q(name) { continue; }
                        let mut checked = bad.contains(&i);
                        if ui.checkbox(&mut checked, name).changed() {
                            toggle(i, checked);
                        }
                    }
                }
            }
        });

    res
}

/// Hover detail: quantitative PREP-aligned QC metrics for any evaluated EEG channel.
fn metric_tooltip(m: &ChannelMetrics) -> String {
    let corr = if m.neighbor_corr.is_finite() {
        format!("{:.2} ({:.0}% low)", m.neighbor_corr, m.low_corr_frac * 100.0)
    } else {
        "no 3D pos".to_string()
    };
    let mut s = format!(
        "{}\nrobust σ: {:.2} µV (z {:+.1})\nline ({:.0} Hz): {:.0}%",
        m.name, m.robust_std, m.z_dev, m.line_hz, m.line_ratio * 100.0,
    );
    if m.hf_ratio > 0.0 {
        s.push_str(&format!("\nHF noise ratio: {:.2}", m.hf_ratio));
    }
    s.push_str(&format!("\nneighbor r (1s): {corr}"));
    s
}
