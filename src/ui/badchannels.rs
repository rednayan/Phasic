//! Bad-channel section — review per-channel quality metrics and choose which
//! channels to reconstruct via spherical-spline interpolation.
//!
//! Hybrid workflow: a background detection pass suggests bad channels (flat,
//! noisy, line-noise, or uncorrelated with neighbors); the user confirms with
//! "Auto-detect", or toggles any channel manually.  Purely a view — it reports
//! the chosen bad set via `BadChannelsResult`; the document applies it as an
//! undoable commit that re-decodes through the interpolation.  Mirrors montage.

use eframe::egui;
use crate::interp::detect::ChannelMetrics;
use super::theme::{self, UiExt};

/// Inputs for the bad-channel section, derived from the focused document.
pub struct BadChannelsView<'a> {
    /// Completed detection metrics (source order), or `None` while computing.
    pub metrics:       Option<&'a [ChannelMetrics]>,
    /// Source-channel indices currently flagged bad (from the interp spec).
    pub bad:           &'a [usize],
    /// Source channel names, used when metrics haven't arrived yet.
    pub channel_names: &'a [String],
}

/// What the user changed this frame: a replacement bad-channel set, if any.
#[derive(Default)]
pub struct BadChannelsResult {
    pub set: Option<Vec<usize>>,
}

/// Soft red for a suggested-bad reason.
const FLAG_COLOR: egui::Color32 = egui::Color32::from_rgb(0xE0, 0x6C, 0x6C);

/// Render the bad-channel section into `ui`.
pub fn body(ui: &mut egui::Ui, view: BadChannelsView<'_>) -> BadChannelsResult {
    let mut res = BadChannelsResult::default();
    let bad: std::collections::HashSet<usize> = view.bad.iter().copied().collect();

    // ── Actions: auto-detect from metrics, or clear all ──────────────────────
    ui.horizontal(|ui| {
        let ready = view.metrics.is_some();
        if ui.add_enabled(ready, egui::Button::new("Auto-detect"))
            .on_hover_text("Flag every channel the detector suggests (flat / noisy / line-noise / uncorrelated)")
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
    });

    // ── Status line ──────────────────────────────────────────────────────────
    ui.add_space(theme::space::XS);
    match view.metrics {
        None => { ui.muted_label("Analyzing channels…"); }
        Some(m) => {
            let suggested = m.iter().filter(|c| c.flags.any()).count();
            ui.muted_label(format!("{suggested} suggested · {} interpolated", bad.len()));
        }
    }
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

    egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
        match view.metrics {
            Some(metrics) => {
                for m in metrics {
                    let mut on = bad.contains(&m.index);
                    ui.horizontal(|ui| {
                        if ui.checkbox(&mut on, &m.name).changed() {
                            toggle(m.index, on);
                        }
                        if m.flags.any() {
                            egui::Frame::none()
                                .fill(FLAG_COLOR.gamma_multiply(0.14))
                                .stroke(egui::Stroke::new(1.0, FLAG_COLOR.gamma_multiply(0.5)))
                                .rounding(egui::Rounding::same(8.0))
                                .inner_margin(egui::Margin::symmetric(6.0, 1.0))
                                .show(ui, |ui| {
                                    ui.colored_label(FLAG_COLOR, format!("⚑ {}", m.flags.reason()));
                                })
                                .response
                                .on_hover_text(metric_tooltip(m));
                        }
                    });
                }
            }
            // Metrics not ready yet — still allow manual flagging by name.
            None => {
                for (i, name) in view.channel_names.iter().enumerate() {
                    let mut on = bad.contains(&i);
                    if ui.checkbox(&mut on, name).changed() {
                        toggle(i, on);
                    }
                }
            }
        }
    });

    res
}

/// Hover detail: the raw metric values behind a channel's flags.
fn metric_tooltip(m: &ChannelMetrics) -> String {
    let corr = if m.neighbor_corr.is_finite() {
        format!("{:.2}", m.neighbor_corr)
    } else {
        "n/a".to_string()
    };
    format!(
        "robust σ: {:.2} µV\nline power: {:.0}%\nneighbor corr: {corr}",
        m.robust_std,
        m.line_ratio * 100.0,
    )
}
