//! Visual components for the BCI pane:
//! - **Polar Phase Dial** + **ecHT Causal Envelope & Trigger Trace** (BCI-7)
//! - **Confusion Matrix** + **Sliding-Window Class Probability Timeline** (BCI-1 / BCI-6)

use std::collections::HashMap;
use std::f32::consts::PI;
use eframe::egui::{self, Color32, Pos2, Stroke, Vec2};
use egui_phosphor::regular as icon;
use egui_plot::{MarkerShape, Points, VLine};
use crate::app::XdawnVis;
use crate::bci::EchtSample;
use super::chart::{self, Chart};
use super::plotnav::Nav;
use super::theme;

/// Linearly blend two opaque theme colors in sRGB space (`t ∈ [0, 1]`).
fn lerp_color(a: Color32, b: Color32, t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    let [ar, ag, ab, _] = a.to_array();
    let [br, bg, bb, _] = b.to_array();
    let mix = |u: u8, v: u8| -> u8 { (u as f32 + (v as f32 - u as f32) * t).round() as u8 };
    Color32::from_rgb(mix(ar, br), mix(ag, bg), mix(ab, bb))
}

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
        "Instantaneous phase: {:+.1}°  (0° = Peak, ±180° = Trough)\nAmplitude: {:.2} {unit}\nTarget phase: {:+.0}°\nGate: {:.1} {unit}",
        sample.phase_deg(), sample.amplitude, target_deg, min_amp
    ))
}

/// How a BCI time-series chart tracks moving data when `follow` is enabled.
#[derive(Clone, Copy)]
enum FollowMode {
    LiveEdge { head_x: f64, x_lo: f64, x_hi: f64 },
    Cursor   { cursor_x: f64, x_lo: f64, x_hi: f64 },
}

/// Compute the right-edge X bound to pin a zoomed-in live chart to `head_x`
/// without showing negative time early in a stream or losing `[x_lo, x_hi]`.
fn follow_live_right_hi(head_x: f64, x_lo: f64, x_hi: f64, width: f64) -> f64 {
    head_x.max(x_lo + width).min(x_hi)
}

/// Compute the horizontal shift needed to keep `cursor_x` comfortably inside a
/// zoomed-in offline chart window `[b_min, b_max]`, returning `0.0` while inside
/// the inner 80% deadband.
fn follow_cursor_dx(cursor_x: f64, x_lo: f64, x_hi: f64, b_min: f64, b_max: f64) -> f64 {
    let w = b_max - b_min;
    if !w.is_finite() || w <= 1e-9 || !cursor_x.is_finite() {
        return 0.0;
    }
    let margin = 0.1 * w;
    if cursor_x >= b_min + margin && cursor_x <= b_max - margin {
        return 0.0;
    }
    let mut new_min = cursor_x - 0.5 * w;
    let span = x_hi - x_lo;
    if span.is_finite() && w <= span {
        new_min = new_min.clamp(x_lo, x_hi - w);
    }
    new_min - b_min
}

/// Keep a BCI `egui_plot` chart synchronized with its `follow` toggle:
/// dragging, scrolling, box-zooming, or clicking pan pauses `follow`;
/// double-clicking or `Nav::Reset` resumes `follow` and refits both axes;
/// zooming keeps `follow` active while preserving the zoomed width.
fn apply_follow(
    pui:    &mut egui_plot::PlotUi,
    nav:    Option<Nav>,
    follow: &mut bool,
    mode:   FollowMode,
) {
    let resp = pui.response();
    if resp.double_clicked() || nav == Some(Nav::Reset) {
        *follow = true;
        pui.set_auto_bounds(egui::Vec2b::new(true, true));
        return;
    }
    let scroll_panned = resp.hovered() && pui.ctx().input(|i| {
        (i.smooth_scroll_delta.x.abs() > 0.5 || i.smooth_scroll_delta.y.abs() > 0.5)
            && !i.modifiers.ctrl && !i.modifiers.command
    });
    let user_panned = resp.dragged_by(egui::PointerButton::Primary)
        || resp.dragged_by(egui::PointerButton::Middle)
        || resp.dragged_by(egui::PointerButton::Secondary)
        || scroll_panned
        || matches!(nav, Some(Nav::PanLeft | Nav::PanRight));
    if user_panned {
        *follow = false;
        return;
    }
    if !*follow {
        if pui.auto_bounds().x || pui.auto_bounds().y {
            pui.set_auto_bounds(egui::Vec2b::new(false, false));
        }
        return;
    }
    if matches!(nav, Some(Nav::ZoomIn | Nav::ZoomOut)) {
        return;
    }
    if !pui.auto_bounds().x {
        let mut b = pui.plot_bounds();
        let w = b.width();
        if w.is_finite() && w > 1e-9 {
            let dx = match mode {
                FollowMode::LiveEdge { head_x, x_lo, x_hi } => {
                    follow_live_right_hi(head_x, x_lo, x_hi, w) - b.max()[0]
                }
                FollowMode::Cursor { cursor_x, x_lo, x_hi } => {
                    follow_cursor_dx(cursor_x, x_lo, x_hi, b.min()[0], b.max()[0])
                }
            };
            if dx.is_finite() && dx.abs() > 1e-6 {
                b.translate((dx, 0.0));
                pui.set_plot_bounds(b);
            }
        }
    }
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
    follow:        &mut bool,
    is_live:       bool,
) -> egui::Response {
    let mut y_max = 1e-6f64;
    for &a in amp {
        if a.is_finite() { y_max = y_max.max(a.abs()); }
    }
    let y_pad = y_max * 1.15;
    let y_lbl = format!("Band signal ({unit})");
    let unit_owned = unit.to_string();
    let x_lo = times.first().copied().unwrap_or(0.0);
    let x_hi = times.last().copied().unwrap_or(x_lo + 1.0).max(x_lo + 1e-3);
    let mode = if is_live {
        FollowMode::LiveEdge { head_x: x_hi, x_lo, x_hi }
    } else {
        FollowMode::Cursor { cursor_x: cursor_t.unwrap_or(x_hi), x_lo, x_hi }
    };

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
            apply_follow(pui, nav, follow, mode);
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

/// Draw a compact, high-contrast color-coded confusion matrix for the Riemannian BCI decoder.
/// Uniform cell widths, `1 px` hairline borders, and AAA text contrast on both Light & Dark grounds.
pub fn draw_confusion_matrix(
    ui:          &mut egui::Ui,
    class_names: &[String],
    confusion:   &[Vec<usize>],
) {
    let k = class_names.len();
    if k == 0 || confusion.len() != k { return; }

    let cell_w = 80.0f32;
    let cell_h = theme::CONTROL_H;
    let num_font = theme::num_font(theme::text::SMALL);

    egui::Grid::new(ui.id().with("bci_cm"))
        .spacing([theme::space::SM, theme::space::SM])
        .show(ui, |ui| {
            ui.label(egui::RichText::new("True \\ Pred").small().color(theme::text_faint()));
            for (ci, name) in class_names.iter().enumerate() {
                ui.allocate_ui_with_layout(
                    Vec2::new(cell_w, 18.0),
                    egui::Layout::centered_and_justified(egui::Direction::LeftToRight),
                    |ui| {
                        ui.label(
                            egui::RichText::new(name)
                                .small()
                                .strong()
                                .color(class_color(ci)),
                        );
                    },
                );
            }
            ui.end_row();

            for (r, row) in confusion.iter().enumerate() {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = theme::space::SM;
                    let (drect, _) = ui.allocate_exact_size(Vec2::new(8.0, cell_h), egui::Sense::hover());
                    ui.painter().circle_filled(drect.center(), 3.2, class_color(r));
                    ui.label(egui::RichText::new(&class_names[r]).small().strong().color(theme::text_muted()));
                });
                let row_sum: usize = row.iter().sum();
                for (c, &cnt) in row.iter().enumerate() {
                    let frac = if row_sum > 0 { cnt as f32 / row_sum as f32 } else { 0.0 };
                    let (bg, fg) = if r == c {
                        let fill = lerp_color(theme::surface(), theme::accent(), 0.14 + 0.74 * frac);
                        let text = if frac >= 0.45 { theme::on_accent() } else { theme::text_primary() };
                        (fill, text)
                    } else if cnt > 0 {
                        let fill = lerp_color(theme::surface(), theme::warn(), 0.12 + 0.48 * frac);
                        (fill, theme::text_primary())
                    } else {
                        (theme::surface(), theme::text_faint())
                    };
                    let (rect, resp) = ui.allocate_exact_size(Vec2::new(cell_w, cell_h), egui::Sense::hover());
                    let p = ui.painter();
                    p.rect(
                        rect,
                        theme::RADIUS_SM,
                        bg,
                        Stroke::new(theme::BORDER_W, theme::border()),
                    );
                    let pct = (frac * 100.0).round() as usize;
                    p.text(
                        rect.center(),
                        egui::Align2::CENTER_CENTER,
                        format!("{cnt} ({pct}%)"),
                        num_font.clone(),
                        fg,
                    );
                    resp.on_hover_text(format!(
                        "True: {} → Pred: {}\n{cnt} / {row_sum} ({:.1}%)",
                        class_names[r], class_names[c], frac * 100.0
                    ));
                }
                ui.end_row();
            }
        });
}

/// Compact per-fold cross-validation accuracy strip with chance reference tick.
pub fn draw_fold_bars(ui: &mut egui::Ui, fold_accuracies: &[f64], chance: f64) {
    if fold_accuracies.len() < 2 {
        return;
    }
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(theme::space::SM, theme::space::SM);
        ui.label(egui::RichText::new("Folds").small().color(theme::text_faint()));
        let bar_w = 46.0f32;
        let bar_h = 18.0f32;
        let font = theme::num_font(theme::text::MICRO);
        for (i, &acc) in fold_accuracies.iter().enumerate() {
            let pct = (acc * 100.0).clamp(0.0, 100.0);
            let frac = (acc as f32).clamp(0.0, 1.0);
            let (rect, resp) = ui.allocate_exact_size(Vec2::new(bar_w, bar_h), egui::Sense::hover());
            let p = ui.painter();
            p.rect(rect, theme::RADIUS_SM, theme::surface(), Stroke::new(theme::BORDER_W, theme::border()));
            let above = pct > chance + 0.5;
            let fill_col = if above { theme::accent().gamma_multiply(0.32) } else { theme::warn().gamma_multiply(0.28) };
            let fill = egui::Rect::from_min_size(rect.min, Vec2::new((rect.width() * frac).max(2.0), rect.height()));
            p.rect_filled(fill, theme::RADIUS_SM, fill_col);
            // Chance vertical hairline tick.
            let cx = rect.left() + rect.width() * ((chance / 100.0) as f32).clamp(0.0, 1.0);
            p.line_segment([Pos2::new(cx, rect.top() + 2.0), Pos2::new(cx, rect.bottom() - 2.0)],
                Stroke::new(1.0, theme::border_strong()));
            p.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                format!("{pct:.0}%"),
                font.clone(),
                theme::text_primary(),
            );
            resp.on_hover_text(format!("Fold {} accuracy: {pct:.1}% (chance: {chance:.1}%)", i + 1));
        }
    });
}

/// Render fitted xDAWN spatial patterns (Haufe 2014) as smooth `Tps2D` scalp
/// topomaps plus a compact projected evoked prototype waveform chart.
pub(crate) fn draw_xdawn_patterns(
    ui:         &mut egui::Ui,
    vis:        &XdawnVis,
    electrodes: Option<&HashMap<String, crate::topo::Electrode>>,
) {
    let positions: Vec<Option<[f32; 2]>> = vis.ch_names.iter().map(|name| {
        electrodes
            .and_then(|m| m.get(&crate::topo::match_key(name)).copied())
            .or_else(|| crate::topo::lookup(name))
            .map(|e| e.pos2)
    }).collect();

    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(theme::space::GAP, theme::space::GAP);
        for (ci, cls_name) in vis.class_names.iter().enumerate() {
            let Some(cls_pats) = vis.patterns.get(ci) else { continue };
            for (fi, pat) in cls_pats.iter().enumerate() {
                let markers: Vec<([f32; 2], f32)> = positions.iter().zip(pat)
                    .filter_map(|(pos, &v)| pos.map(|p| (p, v)))
                    .collect();
                let vmax = markers.iter().map(|(_, v)| v.abs()).fold(0.0f32, f32::max).max(1e-6);
                egui::Frame::none()
                    .fill(theme::surface())
                    .stroke(Stroke::new(theme::BORDER_W, theme::border()))
                    .rounding(theme::RADIUS)
                    .inner_margin(egui::Margin::symmetric(theme::space::GAP, theme::space::SM))
                    .show(ui, |ui| {
                        ui.set_width(78.0);
                        ui.vertical_centered(|ui| {
                            ui.spacing_mut().item_spacing.y = theme::space::XS;
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = theme::space::SM;
                                let (dr, _) = ui.allocate_exact_size(Vec2::new(7.0, 12.0), egui::Sense::hover());
                                ui.painter().circle_filled(dr.center(), 3.0, class_color(ci));
                                ui.label(
                                    egui::RichText::new(format!("{cls_name} · F{}", fi + 1))
                                        .size(theme::text::MICRO)
                                        .strong()
                                        .color(theme::text_muted()),
                                );
                            });
                            let (mrect, mresp) = ui.allocate_exact_size(Vec2::splat(68.0), egui::Sense::hover());
                            super::ica::mini_map(ui.painter(), mrect, &markers, vmax);
                            mresp.on_hover_text(format!(
                                "xDAWN spatial pattern A_{} (filter {}) — Haufe et al. 2014 ({} positioned EEG ch)",
                                cls_name, fi + 1, markers.len()
                            ));
                        });
                    });
            }
        }
    });

    if !vis.times_s.is_empty() && !vis.prototypes.is_empty() {
        ui.add_space(theme::space::XS);
        ui.allocate_ui(Vec2::new(ui.available_width(), 108.0), |ui| {
            Chart::new("bci_xdawn_proto")
                .legend_static()
                .x_label("Epoch time (s)")
                .y_label("xDAWN F1")
                .tooltip(|name, p| format!("{name}\n{:.3} s\n{:.2}", p.x, p.y))
                .show(ui, |pui| {
                    pui.hline(egui_plot::HLine::new(0.0).color(theme::border()).width(1.0));
                    for (ci, cls_name) in vis.class_names.iter().enumerate() {
                        if let Some(f0) = vis.prototypes.get(ci).and_then(|v| v.first()) {
                            let pts = vis.times_s.iter().zip(f0).map(|(&t, &v)| [t, v]);
                            if let Some(line) = chart::finite_line(pts) {
                                pui.line(line.color(class_color(ci)).width(1.6).name(cls_name));
                            }
                        }
                    }
                });
        });
    }
}

/// Collapsible plain-language BCI concept guide (Phase Tracker ecHT & Riemannian Decoder).
pub fn draw_concept_guide(ui: &mut egui::Ui, is_phase_tab: bool, is_live: bool) {
    theme::pane_card(ui, |ui| {
        ui.spacing_mut().item_spacing.y = theme::space::SM;
        if is_phase_tab {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(theme::space::SM, theme::space::SM);
                theme::chip_badge(ui, "1. Bandpass", theme::accent());
                ui.label(egui::RichText::new(icon::ARROW_RIGHT).small().color(theme::text_faint()));
                theme::chip_badge(ui, "2. Causal ecHT", theme::accent());
                ui.label(egui::RichText::new(icon::ARROW_RIGHT).small().color(theme::text_faint()));
                theme::chip_badge(ui, "3. Phase Dial & Gate", theme::warn());
            });
            ui.label(
                egui::RichText::new(
                    "ecHT (Schreglmann 2021) computes instantaneous oscillation phase & amplitude at the live right edge \
                     without FFT wrap-around ringing (< 5° error). The blue dial vector shows current (amplitude, phase): \
                     0° = cosine peak, ±180° = trough. Triggers fire when phase crosses the amber Target ray while envelope ≥ Gate \
                     and outside the Refractory window."
                )
                .small()
                .color(theme::text_muted()),
            );
        } else {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(theme::space::SM, theme::space::SM);
                theme::chip_badge(ui, "1. Epoch [pre..post]", theme::accent());
                ui.label(egui::RichText::new(icon::ARROW_RIGHT).small().color(theme::text_faint()));
                theme::chip_badge(ui, "2. SPD Covariance", theme::accent());
                ui.label(egui::RichText::new(icon::ARROW_RIGHT).small().color(theme::text_faint()));
                theme::chip_badge(ui, "3. Align (EA / RPA)", theme::accent());
                ui.label(egui::RichText::new(icon::ARROW_RIGHT).small().color(theme::text_faint()));
                theme::chip_badge(ui, "4. Classify", theme::warn());
            });
            let body = if is_live {
                "Each event window is summarized by its spatial covariance on the curved SPD(C) manifold. \
                 MDM / TSM+LDA decode oscillatory band-power tasks (Motor Imagery, 8–30 Hz, 0.5–3.5 s); \
                 xDAWN + RG stacks averaged evoked templates to decode phase-locked ERPs (P300, 0.5–15 Hz, 0.0–0.8 s). \
                 Online EA adapts R̄^(−1/2) causally to track session drift; δ_R measures Riemannian separation between calibrated class means."
            } else {
                "Each epoch is mapped to its regularized spatial covariance on SPD(C). \
                 Use TSM + LDA (or MDM) for Motor Imagery (8–30 Hz, 0.5–3.5 s) and xDAWN + RG for phase-locked P300/ERPs (0.5–15 Hz, 0.0–0.8 s). \
                 Why EA/RPA barely change single-session CV: AIRM distance is affine-invariant — switch Eval to Transfer (Train on A → Test on B) \
                 to see unsupervised EA/RPA align cross-session/subject shifts. Watch Balanced Accuracy, Cohen's κ, ROC-AUC (binary), and Wolpaw ITR."
            };
            ui.label(egui::RichText::new(body).small().color(theme::text_muted()));
        }
    });
}

/// Draw the sliding-window decoded class probability timeline (`0–100%`) with
/// event onsets and unbiased out-of-fold (or transfer) trial dots overlaid.
#[allow(clippy::too_many_arguments)]
pub fn draw_prob_timeline(
    ui:           &mut egui::Ui,
    times:        &[f64],
    class_names:  &[String],
    probs:        &[Vec<f64>],
    event_onsets: &[Vec<f64>],
    oof_points:   &[(f64, usize, usize, f64)],
    is_transfer:  bool,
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
                let col = class_color(ci).gamma_multiply(0.28);
                for &t in onsets {
                    pui.vline(VLine::new(t).color(col).width(1.0));
                }
            }
            // Decoded probability curve per class.
            for (ci, (name, pvec)) in class_names.iter().zip(probs).enumerate() {
                let pts = times.iter().zip(pvec).map(|(&t, &p)| [t, p * 100.0]);
                let series_name = if is_transfer {
                    name.clone()
                } else {
                    format!("{name} (fit)")
                };
                if let Some(line) = chart::finite_line(pts) {
                    pui.line(line.color(class_color(ci)).width(1.6).name(series_name));
                }
            }
            // Out-of-fold (or target transfer) per-trial probability markers:
            // circles = correctly classified, red crosses = misclassified.
            if !oof_points.is_empty() {
                for ci in 0..class_names.len() {
                    let ok_pts: Vec<[f64; 2]> = oof_points.iter()
                        .filter(|&&(_, t_ci, p_ci, _)| t_ci == ci && p_ci == t_ci)
                        .map(|&(t, _, _, p)| [t, p * 100.0])
                        .collect();
                    if !ok_pts.is_empty() {
                        pui.points(
                            Points::new(ok_pts)
                                .shape(MarkerShape::Circle)
                                .radius(3.4)
                                .color(class_color(ci)),
                        );
                    }
                }
                let err_pts: Vec<[f64; 2]> = oof_points.iter()
                    .filter(|&&(_, t_ci, p_ci, _)| p_ci != t_ci)
                    .map(|&(t, _, _, p)| [t, p * 100.0])
                    .collect();
                if !err_pts.is_empty() {
                    pui.points(
                        Points::new(err_pts)
                            .shape(MarkerShape::Cross)
                            .radius(4.0)
                            .color(theme::error())
                            .name(if is_transfer { "Transfer error" } else { "OOF error" }),
                    );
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
    follow:       &mut bool,
) -> egui::Response {
    let x_hi = x_span.1.max(x_span.0 + 1.0);
    Chart::new("bci_live_prob_timeline")
        .legend_static()
        .x_label("Stream time (s)")
        .y_label("Class probability (%)")
        .include_x(x_span.0, x_hi)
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
            apply_follow(pui, nav, follow, FollowMode::LiveEdge { head_x: head_t, x_lo: x_span.0, x_hi });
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

                // Top row: clipped class name (left) + tabular percentage (right).
                let text_y = rect.top() + 12.0;
                let name_clip = egui::Rect::from_min_max(
                    Pos2::new(rect.left() + 10.0, rect.top()),
                    Pos2::new((rect.right() - 62.0).max(rect.left() + 10.0), rect.bottom()),
                );
                painter.with_clip_rect(name_clip).text(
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
                    theme::num_font(theme::text::BODY),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn follow_helpers_pin_live_edge_and_recenter_cursor() {
        // Early stream (dur < 20s): zoomed-in 4s view follows head at 8s, avoids negative at 2s.
        assert!((follow_live_right_hi(8.0, 0.0, 20.0, 4.0) - 8.0).abs() < 1e-9);
        assert!((follow_live_right_hi(2.0, 0.0, 20.0, 4.0) - 4.0).abs() < 1e-9);
        // Zoomed-out beyond 20s window stays anchored at x_hi = 20s.
        assert!((follow_live_right_hi(8.0, 0.0, 20.0, 25.0) - 20.0).abs() < 1e-9);
        // Rolling stream past 20s pins right edge strictly to head = 35s.
        assert!((follow_live_right_hi(35.0, 15.0, 35.0, 4.0) - 35.0).abs() < 1e-9);
        // Replay wrap back to 0s snaps right edge back to [0, 4].
        assert!((follow_live_right_hi(0.5, 0.0, 20.0, 4.0) - 4.0).abs() < 1e-9);

        // Offline cursor inside inner 80% deadband produces zero shift.
        assert_eq!(follow_cursor_dx(5.0, 0.0, 10.0, 3.0, 7.0), 0.0);
        // Offline cursor outside right edge recenters and clamps within [x_lo, x_hi].
        let dx = follow_cursor_dx(9.5, 0.0, 10.0, 2.0, 6.0);
        assert!((2.0 + dx - 6.0).abs() < 1e-9);
        // Offline cursor outside left edge clamps to x_lo.
        let dx_lo = follow_cursor_dx(0.2, 0.0, 10.0, 4.0, 8.0);
        assert!((4.0 + dx_lo - 0.0).abs() < 1e-9);
    }
}
