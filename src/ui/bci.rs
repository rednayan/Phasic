//! Visual components for the BCI pane:
//! - **Polar Phase Dial** + **ecHT Causal Envelope & Trigger Trace** (BCI-7)
//! - **Confusion Matrix** + **Sliding-Window Class Probability Timeline** (BCI-1 / BCI-6)

use std::f32::consts::PI;
use eframe::egui::{self, Color32, Pos2, Stroke, Vec2};
use egui_plot::VLine;
use crate::bci::EchtSample;
use super::chart::{self, Chart};
use super::plotnav::Nav;
use super::theme;

/// Draw a vector polar phase dial displaying the instantaneous ecHT analytic
/// state `(amplitude, phase_rad)`, target phase angle, and trigger indicator.
pub fn draw_polar_dial(
    ui:         &mut egui::Ui,
    size:       f32,
    sample:     EchtSample,
    max_amp:    f64,
    target_deg: f64,
    min_amp:    f64,
    near_trig:  bool,
    unit:       &str,
) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(size), egui::Sense::hover());
    let p = ui.painter_at(rect);
    let center = rect.center();
    let radius = (size * 0.5 - 40.0).max(20.0);

    // Dial background & outer ring.
    p.circle_filled(center, radius, theme::bg());
    p.circle_stroke(center, radius, Stroke::new(1.2, theme::border()));
    p.circle_stroke(center, radius * 0.5, Stroke::new(0.8, theme::border().gamma_multiply(0.5)));

    // Minimum amplitude gate circle (dashed/faint).
    let scale = max_amp.max(min_amp * 1.5).max(1e-6);
    let gate_r = ((min_amp / scale) as f32).clamp(0.0, 1.0) * radius;
    if gate_r > 2.0 {
        p.circle_stroke(center, gate_r, Stroke::new(1.0, theme::warn().gamma_multiply(0.55)));
    }

    // Crosshairs + compass labels: 0° = right (Peak), 90° = top, 180° = left (Trough), -90° = bottom.
    p.line_segment(
        [Pos2::new(center.x - radius, center.y), Pos2::new(center.x + radius, center.y)],
        Stroke::new(0.8, theme::border().gamma_multiply(0.6)),
    );
    p.line_segment(
        [Pos2::new(center.x, center.y - radius), Pos2::new(center.x, center.y + radius)],
        Stroke::new(0.8, theme::border().gamma_multiply(0.6)),
    );
    let lbl_font = egui::FontId::proportional(theme::text::SMALL);
    let lbl_col = theme::text_faint();
    p.text(Pos2::new(center.x + radius + 4.0, center.y), egui::Align2::LEFT_CENTER, "0°", lbl_font.clone(), lbl_col);
    p.text(Pos2::new(center.x, center.y - radius - 3.0), egui::Align2::CENTER_BOTTOM, "90°", lbl_font.clone(), lbl_col);
    p.text(Pos2::new(center.x - radius - 4.0, center.y), egui::Align2::RIGHT_CENTER, "±180°", lbl_font.clone(), lbl_col);
    p.text(Pos2::new(center.x, center.y + radius + 3.0), egui::Align2::CENTER_TOP, "-90°", lbl_font.clone(), lbl_col);

    // Target phase marker ray (amber/warn).
    let tgt_rad = (target_deg as f32).to_radians();
    let tgt_dir = Vec2::new(tgt_rad.cos(), -tgt_rad.sin());
    let tgt_tip = center + tgt_dir * radius;
    p.line_segment([center, tgt_tip], Stroke::new(1.8, theme::warn()));
    p.circle_filled(tgt_tip, 3.5, theme::warn());

    // Live instantaneous phase vector (scaled by amplitude / max_amp).
    let ph = sample.phase_rad as f32;
    let norm_r = ((sample.amplitude / scale) as f32).clamp(0.12, 1.0) * radius;
    let tip = center + Vec2::new(ph.cos(), -ph.sin()) * norm_r;
    let vec_col = if near_trig { theme::asr_clean() } else { theme::accent() };
    p.line_segment([center, tip], Stroke::new(2.4, vec_col));
    p.circle_filled(tip, 4.5, vec_col);
    p.circle_filled(center, 2.5, theme::text_muted());

    // Outer pulse ring when aligned with target phase.
    if near_trig {
        p.circle_stroke(center, radius + 3.0, Stroke::new(2.0, theme::asr_clean()));
    }

    resp.on_hover_text(format!(
        "Instantaneous phase: {:+.1}°\nAmplitude: {:.2} {unit}\nTarget phase: {:+.0}°",
        sample.phase_deg(), sample.amplitude, target_deg
    ))
}

/// Draw the causal ecHT band-limited waveform, instantaneous amplitude envelope,
/// and target-phase trigger lines.
#[allow(clippy::too_many_arguments)]
pub fn draw_echt_trace(
    ui:            &mut egui::Ui,
    times:         &[f64],
    real:          &[f64],
    amp:           &[f64],
    triggers:      &[f64],
    show_triggers: bool,
    cursor_t:      Option<f64>,
    nav:           Option<Nav>,
    unit:          &str,
) -> egui::Response {
    let mut y_max = 1e-6f64;
    for &a in amp {
        if a.is_finite() { y_max = y_max.max(a.abs()); }
    }
    let y_pad = y_max * 1.15;
    let y_lbl = format!("Band signal ({unit})");
    let unit_owned = unit.to_string();

    Chart::new("bci_echt_plot")
        .legend_static()
        .x_label("Time (s)")
        .y_label(&y_lbl)
        .x_steps([1.0, 1.0, 0.2])
        .include_y(-y_pad, y_pad)
        .nav(nav)
        .tooltip(move |name, p| {
            if name.is_empty() {
                format!("{:.3} s\n{:.2} {}", p.x, p.y, unit_owned)
            } else {
                format!("{name}\n{:.3} s\n{:.2} {}", p.x, p.y, unit_owned)
            }
        })
        .show(ui, |pui| {
            // Softened target-phase trigger vertical markers so the causal wave stays legible.
            if show_triggers {
                let trig_col = theme::warn().gamma_multiply(0.32);
                for &tt in triggers {
                    pui.vline(VLine::new(tt).color(trig_col).width(1.0));
                }
            }
            if let Some(ct) = cursor_t {
                pui.vline(VLine::new(ct).color(theme::text_primary().gamma_multiply(0.45)).width(1.4));
            }
            // Instantaneous amplitude envelope ±A(t).
            let env_col = theme::accent().gamma_multiply(0.55);
            if let Some(line) = chart::finite_line(times.iter().zip(amp).map(|(&t, &a)| [t, a])) {
                pui.line(line.color(env_col).width(1.3).name("Envelope +A"));
            }
            if let Some(line) = chart::finite_line(times.iter().zip(amp).map(|(&t, &a)| [t, -a])) {
                pui.line(line.color(env_col).width(1.0));
            }
            // Causal band-limited real waveform Re(z).
            if let Some(line) = chart::finite_line(times.iter().zip(real).map(|(&t, &r)| [t, r])) {
                pui.line(line.color(theme::text_primary()).width(1.6).name("ecHT real"));
            }
        })
        .response
}

/// Draw a compact color-coded confusion matrix for the Riemannian BCI decoder.
pub fn draw_confusion_matrix(
    ui:          &mut egui::Ui,
    class_names: &[String],
    confusion:   &[Vec<usize>],
) {
    let k = class_names.len();
    if k == 0 || confusion.len() != k { return; }

    egui::Grid::new(ui.id().with("bci_cm"))
        .spacing([theme::space::GAP, theme::space::GAP])
        .show(ui, |ui| {
            ui.label(egui::RichText::new("True \\ Pred").small().color(theme::text_faint()));
            for name in class_names {
                ui.label(egui::RichText::new(name).small().strong().color(theme::text_muted()));
            }
            ui.end_row();

            for (r, row) in confusion.iter().enumerate() {
                ui.label(egui::RichText::new(&class_names[r]).small().strong().color(theme::text_muted()));
                let row_sum: usize = row.iter().sum();
                for (c, &cnt) in row.iter().enumerate() {
                    let frac = if row_sum > 0 { cnt as f32 / row_sum as f32 } else { 0.0 };
                    let bg = if r == c {
                        theme::accent().gamma_multiply(0.15 + 0.55 * frac)
                    } else if cnt > 0 {
                        theme::warn().gamma_multiply(0.12 + 0.45 * frac)
                    } else {
                        theme::surface()
                    };
                    egui::Frame::none()
                        .fill(bg)
                        .rounding(theme::RADIUS_SM)
                        .inner_margin(egui::Margin::symmetric(theme::space::MD, theme::space::SM))
                        .show(ui, |ui| {
                            let pct = (frac * 100.0).round() as usize;
                            ui.label(
                                egui::RichText::new(format!("{cnt} ({pct}%)"))
                                    .small()
                                    .monospace()
                                    .color(if frac > 0.5 && r == c { theme::text_primary() } else { theme::text_muted() }),
                            );
                        });
                }
                ui.end_row();
            }
        });
}

/// Draw the sliding-window decoded class probability timeline (`0–100%`) with
/// event onsets overlaid so the user can visually inspect decoder alignment.
pub fn draw_prob_timeline(
    ui:           &mut egui::Ui,
    times:        &[f64],
    class_names:  &[String],
    probs:        &[Vec<f64>],
    event_onsets: &[Vec<f64>],
    nav:          Option<Nav>,
) -> egui::Response {
    let span = times.last().copied().unwrap_or(0.0) - times.first().copied().unwrap_or(0.0);
    let x_steps = if span <= 40.0 {
        [10.0, 5.0, 1.0]
    } else if span <= 180.0 {
        [30.0, 20.0, 10.0]
    } else {
        [60.0, 30.0, 10.0]
    };
    Chart::new("bci_prob_timeline")
        .legend_static()
        .x_label("Recording time (s)")
        .y_label("Class probability (%)")
        .x_steps(x_steps)
        .include_y(0.0, 100.0)
        .nav(nav)
        .tooltip(|name, p| {
            if name.is_empty() {
                format!("{:.2} s\n{:.1}%", p.x, p.y)
            } else {
                format!("{name}\n{:.2} s\n{:.1}%", p.x, p.y)
            }
        })
        .show(ui, |pui| {
            // Chance reference line.
            if !class_names.is_empty() {
                let chance = 100.0 / class_names.len() as f64;
                pui.hline(egui_plot::HLine::new(chance).color(theme::border()).width(1.0));
            }
            // Event onset ticks per class (faint vertical lines in that class's hue).
            for (ci, onsets) in event_onsets.iter().enumerate() {
                let col = class_color(ci).gamma_multiply(0.35);
                for &t in onsets {
                    pui.vline(VLine::new(t).color(col).width(1.0));
                }
            }
            // Decoded probability curve per class.
            for (ci, (name, pvec)) in class_names.iter().zip(probs).enumerate() {
                let pts = times.iter().zip(pvec).map(|(&t, &p)| [t, p * 100.0]);
                if let Some(line) = chart::finite_line(pts) {
                    pui.line(line.color(class_color(ci)).width(1.8).name(name));
                }
            }
        })
        .response
}

/// Draw the always-visible live BCI timeline (`0–100%`): during calibration it
/// shows captured & active calibration windows scrolling alongside the live head;
/// once fitted, decoded class probability curves draw continuously on the same axes.
#[allow(clippy::too_many_arguments)]
pub fn draw_live_prob_timeline(
    ui:           &mut egui::Ui,
    x_span:       (f64, f64),
    head_t:       f64,
    calib_spans:  &[(f64, f64, usize, bool)],
    times:        &[f64],
    class_names:  &[String],
    probs:        &[Vec<f64>],
    event_onsets: &[Vec<f64>],
    nav:          Option<Nav>,
) -> egui::Response {
    Chart::new("bci_live_prob_timeline")
        .legend_static()
        .x_label("Stream time (s)")
        .y_label("Class probability (%)")
        .include_x(x_span.0, x_span.1.max(x_span.0 + 1.0))
        .include_y(0.0, 100.0)
        .nav(nav)
        .tooltip(|name, p| {
            if name.is_empty() {
                format!("{:.2} s\n{:.1}%", p.x, p.y)
            } else {
                format!("{name}\n{:.2} s\n{:.1}%", p.x, p.y)
            }
        })
        .show(ui, |pui| {
            // Shaded calibration windows directly on the timeline.
            for &(a, b, ci, active) in calib_spans {
                if b <= x_span.0 || a >= x_span.1 { continue; }
                let col = class_color(ci);
                let [r, g, bl, _] = col.to_array();
                let fill = Color32::from_rgba_unmultiplied(r, g, bl, if active { 46 } else { 22 });
                let edge = Color32::from_rgba_unmultiplied(r, g, bl, if active { 190 } else { 110 });
                pui.polygon(
                    egui_plot::Polygon::new(vec![[a, 0.0], [b, 0.0], [b, 100.0], [a, 100.0]])
                        .fill_color(fill)
                        .stroke(Stroke::new(if active { 1.2 } else { 0.8 }, edge)),
                );
            }
            // Chance reference line (50% while calibrating, or 100/K once fitted).
            let chance = if class_names.len() >= 2 { 100.0 / class_names.len() as f64 } else { 50.0 };
            pui.hline(egui_plot::HLine::new(chance).color(theme::border()).width(1.0));

            // Current live stream head marker.
            pui.vline(VLine::new(head_t).color(theme::sweep_head().gamma_multiply(0.75)).width(1.2));

            // Post-calibration event onset ticks.
            for (ci, onsets) in event_onsets.iter().enumerate() {
                let col = class_color(ci).gamma_multiply(0.45);
                for &t in onsets {
                    pui.vline(VLine::new(t).color(col).width(1.0));
                }
            }
            // Decoded probability curves once model is fitted.
            for (ci, (name, pvec)) in class_names.iter().zip(probs).enumerate() {
                let pts = times.iter().zip(pvec).map(|(&t, &p)| [t, p * 100.0]);
                if let Some(line) = chart::finite_line(pts) {
                    pui.line(line.color(class_color(ci)).width(1.8).name(name));
                }
            }
        })
        .response
}

/// Draw a compact, instrument-grade live class-probability readout strip:
/// framed side-by-side numeric tiles with a 2.5 px class accent stripe,
/// tabular monospace percentage, and hairline micro-gauge.
pub fn draw_live_prob_readout(
    ui:          &mut egui::Ui,
    class_names: &[String],
    probs:       &[f64],
) {
    if class_names.is_empty() { return; }
    let best = probs.iter().enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i);

    let gap = 6.0f32;
    let avail = ui.available_width();
    let cols = class_names.len().clamp(1, 4);
    let card_w = ((avail - gap * (cols as f32 - 1.0)) / cols as f32).clamp(108.0, 220.0);

    ui.allocate_ui_with_layout(
        Vec2::new(avail, 0.0),
        egui::Layout::left_to_right(egui::Align::Center).with_main_wrap(true),
        |ui| {
            ui.spacing_mut().item_spacing = Vec2::new(gap, gap);
            for (ci, (name, &p)) in class_names.iter().zip(probs).enumerate() {
                let frac = p.clamp(0.0, 1.0) as f32;
                let is_best = best == Some(ci);
                let col = class_color(ci);
                let [r, g, b, _] = col.to_array();

                let (rect, _) = ui.allocate_exact_size(Vec2::new(card_w, 34.0), egui::Sense::hover());
                let painter = ui.painter();
                let bg = if is_best {
                    Color32::from_rgba_unmultiplied(r, g, b, 16)
                } else {
                    theme::surface()
                };
                let border = if is_best {
                    Color32::from_rgba_unmultiplied(r, g, b, 145)
                } else {
                    theme::border()
                };
                painter.rect_filled(rect, theme::RADIUS, bg);
                painter.rect_stroke(rect, theme::RADIUS, Stroke::new(1.0, border));

                // Crisp left accent stripe.
                let stripe = egui::Rect::from_min_size(rect.min, Vec2::new(3.0, rect.height()));
                painter.rect_filled(
                    stripe,
                    egui::Rounding { nw: theme::RADIUS, sw: theme::RADIUS, ne: 0.0, se: 0.0 },
                    if is_best { col } else { col.gamma_multiply(0.45) },
                );

                // Top row: class name (left) + tabular percentage (right).
                let text_y = rect.top() + 12.0;
                painter.text(
                    Pos2::new(rect.left() + 10.0, text_y),
                    egui::Align2::LEFT_CENTER,
                    name,
                    egui::FontId::proportional(theme::text::SMALL),
                    if is_best { theme::text_primary() } else { theme::text_muted() },
                );
                painter.text(
                    Pos2::new(rect.right() - 8.0, text_y),
                    egui::Align2::RIGHT_CENTER,
                    format!("{:5.1}%", p * 100.0),
                    egui::FontId::monospace(theme::text::BODY),
                    if is_best { col } else { theme::text_muted() },
                );

                // Bottom hairline micro-gauge (2.5 px precision track + fill).
                let track = egui::Rect::from_min_max(
                    Pos2::new(rect.left() + 10.0, rect.bottom() - 7.5),
                    Pos2::new(rect.right() - 8.0, rect.bottom() - 5.0),
                );
                painter.rect_filled(track, 1.0, theme::border().gamma_multiply(0.65));
                if frac > 0.005 {
                    let fill = egui::Rect::from_min_size(
                        track.min,
                        Vec2::new(track.width() * frac, track.height()),
                    );
                    painter.rect_filled(fill, 1.0, if is_best { col } else { col.gamma_multiply(0.5) });
                }
            }
        },
    );
}

/// Draw a sleek, fixed-height segmented calibration-slot meter spanning the full
/// pane width (zero overflow at any width): one slot per target trial, filled in
/// that captured window's class color, with a live filling progress bar inside the
/// next slot while a window is actively capturing, and per-slot hover tooltips.
pub fn draw_calib_slots(
    ui:          &mut egui::Ui,
    target:      usize,
    captured:    &[(f64, f64, &str, usize)],
    filling_pct: Option<(f32, usize, &str)>,
) {
    let n_slots = target.max(captured.len()).max(1);
    let avail_w = ui.available_width().max(80.0);
    let h = 12.0f32;
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(avail_w, h), egui::Sense::hover());
    let painter = ui.painter();

    let gap = if n_slots > 32 { 1.5 } else { 3.0 };
    let slot_w = ((rect.width() - gap * (n_slots as f32 - 1.0)) / n_slots as f32).max(2.0);
    let hover_pos = resp.hover_pos();
    let mut hovered_tip: Option<String> = None;

    for i in 0..n_slots {
        let x0 = rect.left() + i as f32 * (slot_w + gap);
        let slot = egui::Rect::from_min_size(Pos2::new(x0, rect.top()), Vec2::new(slot_w, h));
        if let Some(&(s0, s1, lbl, ci)) = captured.get(i) {
            let col = class_color(ci);
            let [r, g, b, _] = col.to_array();
            painter.rect_filled(slot, 2.0, Color32::from_rgba_unmultiplied(r, g, b, 195));
            painter.rect_stroke(slot, 2.0, Stroke::new(0.8, col));
            if hover_pos.is_some_and(|p| slot.contains(p)) {
                hovered_tip = Some(format!("#{} · {lbl} · {s0:.1}–{s1:.1} s", i + 1));
            }
        } else if i == captured.len() {
            painter.rect_filled(slot, 2.0, theme::surface());
            if let Some((pct, ci, lbl)) = filling_pct {
                let col = class_color(ci);
                let [r, g, b, _] = col.to_array();
                let fw = (slot.width() * pct.clamp(0.05, 1.0)).max(2.0);
                let fill = egui::Rect::from_min_size(slot.min, Vec2::new(fw, h));
                painter.rect_filled(fill, 2.0, Color32::from_rgba_unmultiplied(r, g, b, 140));
                painter.rect_stroke(slot, 2.0, Stroke::new(1.0, col));
                if hover_pos.is_some_and(|p| slot.contains(p)) {
                    hovered_tip = Some(format!("Capturing {lbl} ({:.0}%)", pct * 100.0));
                }
            } else {
                painter.rect_stroke(slot, 2.0, Stroke::new(0.8, theme::border()));
            }
        } else {
            painter.rect_filled(slot, 2.0, theme::surface());
            painter.rect_stroke(slot, 2.0, Stroke::new(0.8, theme::border().gamma_multiply(0.7)));
        }
    }

    if let Some(tip) = hovered_tip {
        resp.on_hover_text(tip);
    }
}

fn class_color(i: usize) -> Color32 {
    theme::categorical(i)
}

#[allow(dead_code)]
fn _pi_check() -> f32 { PI }
