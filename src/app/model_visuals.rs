//! Shared miniature scientific output graphics for model cards and detail views.
//!
//! Used by both the default non-ONNX preview pane (`models_preview.rs`) and the
//! Phasic Pro Model Library (`model_library.rs`, `--features onnx`) so both editions
//! share the exact same theme-aware visual vocabulary.

use eframe::egui;

use crate::ui::theme;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ModelVisualKind {
    BiotBipolar16,
    CbramodEeg,
    LabramEeg,
    UniversalBrainEeg,
    SleepFmPsg,
    #[cfg_attr(not(feature = "onnx"), allow(dead_code))]
    ArtifactDetection,
    #[cfg_attr(not(feature = "onnx"), allow(dead_code))]
    ErpWaveform,
    #[cfg_attr(not(feature = "onnx"), allow(dead_code))]
    BciMotorImagery,
    #[cfg_attr(not(feature = "onnx"), allow(dead_code))]
    PathologyScore,
    #[cfg_attr(not(feature = "onnx"), allow(dead_code))]
    GenericBiosignal,
}

fn lerp_color(a: egui::Color32, b: egui::Color32, t: f32) -> egui::Color32 {
    let t = t.clamp(0.0, 1.0);
    let mix = |u: u8, v: u8| -> u8 { (u as f32 + (v as f32 - u as f32) * t).round().clamp(0.0, 255.0) as u8 };
    egui::Color32::from_rgba_unmultiplied(
        mix(a.r(), b.r()),
        mix(a.g(), b.g()),
        mix(a.b(), b.b()),
        mix(a.a(), b.a()),
    )
}

fn paint_corner_tag(p: &egui::Painter, rect: egui::Rect, text: &str) {
    let font = theme::num_font(9.5);
    let galley = p.layout_no_wrap(text.to_owned(), font, theme::text_muted());
    let pad = egui::vec2(5.0, 2.0);
    let size = galley.size() + pad * 2.0;
    let tag_rect = egui::Rect::from_min_size(
        egui::pos2(rect.right() - size.x - 5.0, rect.top() + 4.0),
        size,
    );
    p.rect(
        tag_rect,
        2.5,
        theme::panel().gamma_multiply(0.88),
        egui::Stroke::new(0.8, theme::border()),
    );
    p.galley(tag_rect.min + pad, galley, theme::text_muted());
}

#[cfg_attr(feature = "onnx", allow(dead_code))]
pub(crate) fn paint_model_preview(ui: &mut egui::Ui, kind: ModelVisualKind, height: f32, detailed: bool) {
    paint_model_preview_tagged(ui, kind, height, detailed, None);
}

pub(crate) fn paint_model_preview_tagged(
    ui:           &mut egui::Ui,
    kind:         ModelVisualKind,
    height:       f32,
    detailed:     bool,
    tag_override: Option<&str>,
) {
    let w = ui.available_width().max(120.0);
    let (rect, _) = ui.allocate_exact_size(egui::vec2(w, height), egui::Sense::hover());
    let p = ui.painter().with_clip_rect(rect);

    p.rect(
        rect,
        theme::RADIUS_SM,
        theme::surface(),
        egui::Stroke::new(theme::BORDER_W, theme::border()),
    );

    // Subtle background gridlines.
    let inner = rect.shrink2(egui::vec2(6.0, 5.0));
    let vlines = if detailed { 8 } else { 5 };
    for i in 1..vlines {
        let x = inner.left() + inner.width() * (i as f32 / vlines as f32);
        p.line_segment(
            [egui::pos2(x, inner.top()), egui::pos2(x, inner.bottom())],
            egui::Stroke::new(0.75, theme::grid()),
        );
    }

    match kind {
        ModelVisualKind::BiotBipolar16 => {
            // Top 40%: 2 bipolar EEG traces with rhythmic ictal burst over [0.46, 0.72].
            let eeg_h = inner.height() * 0.40;
            let steps = 90usize;
            for ch in 0..2 {
                let cy = inner.top() + eeg_h * (0.30 + ch as f32 * 0.48);
                let pts: Vec<egui::Pos2> = (0..=steps)
                    .map(|i| {
                        let u = i as f32 / steps as f32;
                        let ictal = (-((u - 0.59) * 8.5).powi(2)).exp();
                        let amp = (2.2 + (eeg_h * 0.24) * ictal).min(eeg_h * 0.32);
                        let y = cy
                            + ((u * 34.0 + ch as f32 * 1.6).sin() * 0.6
                                + (u * 88.0 + ch as f32).sin() * 0.4)
                                * amp;
                        egui::pos2(inner.left() + u * inner.width(), y)
                    })
                    .collect();
                p.add(egui::Shape::line(
                    pts,
                    egui::Stroke::new(1.1, theme::trace().gamma_multiply(0.72)),
                ));
            }

            // Bottom 56%: detection bout shade + threshold line + P(seizure) curve.
            let lane = egui::Rect::from_min_max(
                egui::pos2(inner.left(), inner.top() + eeg_h + 2.0),
                inner.max,
            );
            let bout = egui::Rect::from_min_max(
                egui::pos2(lane.left() + lane.width() * 0.46, lane.top()),
                egui::pos2(lane.left() + lane.width() * 0.72, lane.bottom()),
            );
            p.rect_filled(bout, 2.0, theme::error().gamma_multiply(0.15));

            // Dashed threshold line at P = 0.50.
            let thr_y = lane.bottom() - lane.height() * 0.52;
            let mut dx = lane.left();
            while dx < lane.right() {
                let x2 = (dx + 4.5).min(lane.right());
                p.line_segment(
                    [egui::pos2(dx, thr_y), egui::pos2(x2, thr_y)],
                    egui::Stroke::new(1.0, theme::warn().gamma_multiply(0.75)),
                );
                dx += 8.0;
            }

            let curve: Vec<egui::Pos2> = (0..=steps)
                .map(|i| {
                    let u = i as f32 / steps as f32;
                    let prob = 0.08
                        + 0.05 * (u * 13.0).sin().abs()
                        + 0.82 * (-((u - 0.59) * 8.2).powi(2)).exp();
                    let prob = prob.clamp(0.04, 0.94);
                    let y = lane.bottom() - lane.height() * prob;
                    egui::pos2(lane.left() + u * lane.width(), y)
                })
                .collect();
            p.add(egui::Shape::line(curve, egui::Stroke::new(1.8, theme::error())));

            if detailed {
                p.text(
                    egui::pos2(lane.left() + 3.0, thr_y - 12.0),
                    egui::Align2::LEFT_TOP,
                    "thr 0.50",
                    theme::num_font(9.0),
                    theme::warn(),
                );
                p.text(
                    egui::pos2(bout.left() + 5.0, lane.top() + 2.0),
                    egui::Align2::LEFT_TOP,
                    "seizure bout",
                    egui::FontId::proportional(9.5),
                    theme::error(),
                );
            }
            paint_corner_tag(&p, rect, tag_override.unwrap_or("P(seizure) 0.91"));
        }

        ModelVisualKind::CbramodEeg => {
            // Crisp 24 x 6 FEATURE FINGERPRINT heatmap showing 3 structured brain-state regimes.
            let cols = if detailed { 32 } else { 24 };
            let rows = if detailed { 8 } else { 6 };
            let gap = 1.2;
            let cw = (inner.width() - gap * (cols as f32 - 1.0)) / cols as f32;
            let ch = (inner.height() - gap * (rows as f32 - 1.0)) / rows as f32;
            let c_lo = theme::accent_weak();
            let c_mid = theme::trace();
            let c_hi = theme::warn();

            for c in 0..cols {
                let u = c as f32 / cols as f32;
                let regime = if u < 0.34 { 0.0 } else if u < 0.68 { 1.7 } else { 3.2 };
                for r in 0..rows {
                    let v = r as f32 / rows as f32;
                    let raw = 0.5
                        + 0.34 * (v * 5.2 + regime).sin()
                        + 0.16 * (u * 14.0 - v * 3.0 + regime).cos();
                    let val = raw.clamp(0.0, 1.0);
                    let col = if val < 0.55 {
                        lerp_color(c_lo, c_mid, val / 0.55)
                    } else {
                        lerp_color(c_mid, c_hi, (val - 0.55) / 0.45)
                    };
                    let cell = egui::Rect::from_min_size(
                        egui::pos2(
                            inner.left() + c as f32 * (cw + gap),
                            inner.top() + r as f32 * (ch + gap),
                        ),
                        egui::vec2(cw.max(1.0), ch.max(1.0)),
                    );
                    p.rect_filled(cell, 1.0, col.gamma_multiply(0.86));
                }
            }
            paint_corner_tag(&p, rect, tag_override.unwrap_or("200-D fingerprint"));
        }

        ModelVisualKind::LabramEeg => {
            // Left scalp contour + 10-20 electrode dots; right 10-10 token activation heatmap.
            let head_w = (inner.height() * 1.05).min(inner.width() * 0.28);
            let center = egui::pos2(inner.left() + head_w * 0.5, inner.center().y + 1.0);
            let rad = (head_w.min(inner.height()) * 0.42).max(10.0);

            // Nose triangle tick at top.
            p.line_segment(
                [
                    egui::pos2(center.x - rad * 0.16, center.y - rad * 0.96),
                    egui::pos2(center.x, center.y - rad * 1.15),
                ],
                egui::Stroke::new(1.1, theme::border_strong()),
            );
            p.line_segment(
                [
                    egui::pos2(center.x + rad * 0.16, center.y - rad * 0.96),
                    egui::pos2(center.x, center.y - rad * 1.15),
                ],
                egui::Stroke::new(1.1, theme::border_strong()),
            );
            p.circle_stroke(center, rad, egui::Stroke::new(1.2, theme::border_strong()));

            let electrodes: [(f32, f32, bool); 9] = [
                (-0.32, -0.62, false),
                (0.32, -0.62, false),
                (-0.58, 0.0, true),
                (0.0, 0.0, true),
                (0.58, 0.0, true),
                (-0.36, 0.56, false),
                (0.36, 0.56, false),
                (0.0, -0.34, true),
                (0.0, 0.36, false),
            ];
            for (ex, ey, hot) in electrodes {
                let pt = egui::pos2(center.x + ex * rad, center.y + ey * rad);
                let col = if hot { theme::trace() } else { theme::accent() };
                p.circle_filled(pt, if detailed { 2.8 } else { 2.1 }, col);
            }

            let hm_left = inner.left() + head_w + 8.0;
            let hm_w = (inner.right() - hm_left).max(20.0);
            let cols = if detailed { 22 } else { 16 };
            let rows = if detailed { 7 } else { 5 };
            let gap = 1.4;
            let cw = (hm_w - gap * (cols as f32 - 1.0)) / cols as f32;
            let ch = (inner.height() - gap * (rows as f32 - 1.0)) / rows as f32;
            let c0 = theme::accent_weak();
            let c1 = theme::categorical(0);
            let c2 = theme::trace();
            for c in 0..cols {
                for r in 0..rows {
                    let phase = (c as f32 * 0.45 + r as f32 * 1.1).cos() * 0.5 + 0.5;
                    let col = if phase < 0.5 {
                        lerp_color(c0, c1, phase * 2.0)
                    } else {
                        lerp_color(c1, c2, (phase - 0.5) * 2.0)
                    };
                    let cell = egui::Rect::from_min_size(
                        egui::pos2(
                            hm_left + c as f32 * (cw + gap),
                            inner.top() + r as f32 * (ch + gap),
                        ),
                        egui::vec2(cw.max(1.0), ch.max(1.0)),
                    );
                    p.rect_filled(cell, 1.0, col.gamma_multiply(0.85));
                }
            }
            paint_corner_tag(&p, rect, tag_override.unwrap_or("10-10 tokens"));
        }

        ModelVisualKind::UniversalBrainEeg => {
            // Left 3D hemisphere wireframe dome + electrode coordinates; right 128-D barcode.
            let dome_w = (inner.height() * 1.15).min(inner.width() * 0.30);
            let cx = inner.left() + dome_w * 0.5;
            let cy = inner.center().y + 1.0;
            let rx = (dome_w * 0.44).max(11.0);
            let ry = (inner.height() * 0.42).max(11.0);

            // Outer ellipse + latitude/longitude wireframe arcs.
            let wire_col = theme::border_strong().gamma_multiply(0.85);
            for ring in [1.0f32, 0.58] {
                let pts: Vec<egui::Pos2> = (0..=32)
                    .map(|i| {
                        let a = i as f32 / 32.0 * std::f32::consts::TAU;
                        egui::pos2(cx + a.cos() * rx * ring, cy + a.sin() * ry * ring * 0.85)
                    })
                    .collect();
                p.add(egui::Shape::line(pts, egui::Stroke::new(0.95, wire_col)));
            }
            // Meridian arc.
            let mer: Vec<egui::Pos2> = (0..=20)
                .map(|i| {
                    let a = -std::f32::consts::FRAC_PI_2
                        + (i as f32 / 20.0) * std::f32::consts::PI;
                    egui::pos2(cx + a.cos() * rx * 0.36, cy + a.sin() * ry * 0.85)
                })
                .collect();
            p.add(egui::Shape::line(mer, egui::Stroke::new(0.9, wire_col)));

            let nodes: [(f32, f32); 11] = [
                (-0.62, -0.32), (-0.20, -0.58), (0.28, -0.52), (0.64, -0.22),
                (-0.70, 0.12),  (-0.22, -0.05), (0.26, 0.04),  (0.68, 0.20),
                (-0.42, 0.48),  (0.04, 0.56),   (0.46, 0.46),
            ];
            for (idx, (nx, ny)) in nodes.iter().enumerate() {
                let pt = egui::pos2(cx + nx * rx, cy + ny * ry * 0.85);
                let col = if idx % 3 == 0 { theme::warn() } else { theme::trace() };
                p.circle_filled(pt, if detailed { 2.7 } else { 2.0 }, col);
            }

            // Right 128-D vertical embedding barcode.
            let bar_left = inner.left() + dome_w + 8.0;
            let bar_w = (inner.right() - bar_left).max(20.0);
            let n_bars = if detailed { 34 } else { 26 };
            let gap = 1.6;
            let bw = ((bar_w - gap * (n_bars as f32 - 1.0)) / n_bars as f32).max(1.5);
            let mid_y = inner.center().y;
            for i in 0..n_bars {
                let u = i as f32 / n_bars as f32;
                let mag = ((u * 17.0).sin() * 0.55 + (u * 31.0 + 0.8).cos() * 0.45).clamp(-0.92, 0.92);
                let h = mag.abs() * (inner.height() * 0.44);
                let (y0, y1) = if mag >= 0.0 { (mid_y - h, mid_y) } else { (mid_y, mid_y + h) };
                let col = if mag >= 0.35 {
                    theme::trace()
                } else if mag >= 0.0 {
                    theme::categorical(4)
                } else {
                    theme::accent()
                };
                let bar = egui::Rect::from_min_max(
                    egui::pos2(bar_left + i as f32 * (bw + gap), y0),
                    egui::pos2(bar_left + i as f32 * (bw + gap) + bw, y1),
                );
                p.rect_filled(bar, 1.0, col.gamma_multiply(0.85));
            }
            p.line_segment(
                [egui::pos2(bar_left, mid_y), egui::pos2(inner.right(), mid_y)],
                egui::Stroke::new(0.8, theme::baseline()),
            );
            paint_corner_tag(&p, rect, tag_override.unwrap_or("3D coords · 128-D"));
        }

        ModelVisualKind::SleepFmPsg => {
            // 5-stage clinical hypnogram staircase: 0=W, 1=REM, 2=N1, 3=N2, 4=N3.
            let stages: &[usize] = &[
                0, 2, 3, 4, 4, 3, 1, 1, 2, 3, 4, 3, 3, 1, 1, 1, 2, 3, 1, 0,
            ];
            let label_w = if detailed { 22.0 } else { 16.0 };
            let plot = egui::Rect::from_min_max(
                egui::pos2(inner.left() + label_w, inner.top() + 2.0),
                egui::pos2(inner.right(), inner.bottom() - 2.0),
            );
            let y_for = |st: usize| -> f32 {
                plot.top() + plot.height() * (st as f32 / 4.0)
            };

            // Tiny stage axis labels on the left.
            for (st, lbl) in [(0usize, "W"), (1, "R"), (3, "N2"), (4, "N3")] {
                p.text(
                    egui::pos2(inner.left() + 1.0, y_for(st)),
                    egui::Align2::LEFT_CENTER,
                    lbl,
                    theme::num_font(if detailed { 9.0 } else { 8.0 }),
                    theme::text_faint(),
                );
            }

            let step_w = plot.width() / stages.len() as f32;
            for (i, &st) in stages.iter().enumerate() {
                let x0 = plot.left() + i as f32 * step_w;
                let x1 = x0 + step_w;
                let y = y_for(st);
                let col = theme::categorical(st);
                let fill_rect = egui::Rect::from_min_max(
                    egui::pos2(x0, y),
                    egui::pos2(x1, plot.bottom()),
                );
                p.rect_filled(fill_rect, 0.0, col.gamma_multiply(0.18));
                p.line_segment(
                    [egui::pos2(x0, y), egui::pos2(x1, y)],
                    egui::Stroke::new(2.0, col),
                );
                if i + 1 < stages.len() {
                    let y_next = y_for(stages[i + 1]);
                    p.line_segment(
                        [egui::pos2(x1, y), egui::pos2(x1, y_next)],
                        egui::Stroke::new(1.2, theme::border_strong()),
                    );
                }
            }
            paint_corner_tag(&p, rect, tag_override.unwrap_or("5-stage hypnogram"));
        }

        ModelVisualKind::ArtifactDetection => {
            // Top 45%: 2 EEG traces with a sharp blink/EMG transient over [0.38, 0.56].
            let eeg_h = inner.height() * 0.45;
            let steps = 90usize;
            for ch in 0..2 {
                let cy = inner.top() + eeg_h * (0.30 + ch as f32 * 0.46);
                let pts: Vec<egui::Pos2> = (0..=steps)
                    .map(|i| {
                        let u = i as f32 / steps as f32;
                        let blink = (-((u - 0.47) * 14.0).powi(2)).exp();
                        let base = (u * 30.0 + ch as f32 * 1.4).sin() * 2.0;
                        let spike = if ch == 0 {
                            -blink * eeg_h * 0.34
                        } else {
                            (u * 120.0).sin() * blink * eeg_h * 0.30
                        };
                        let y = (cy + base + spike).clamp(inner.top() + 1.0, inner.top() + eeg_h);
                        egui::pos2(inner.left() + u * inner.width(), y)
                    })
                    .collect();
                p.add(egui::Shape::line(
                    pts,
                    egui::Stroke::new(1.1, theme::trace().gamma_multiply(0.75)),
                ));
            }

            // Bottom 50%: amber mask window + artifact probability curve.
            let lane = egui::Rect::from_min_max(
                egui::pos2(inner.left(), inner.top() + eeg_h + 2.0),
                inner.max,
            );
            let mask = egui::Rect::from_min_max(
                egui::pos2(lane.left() + lane.width() * 0.38, lane.top()),
                egui::pos2(lane.left() + lane.width() * 0.56, lane.bottom()),
            );
            p.rect_filled(mask, 2.0, theme::warn().gamma_multiply(0.16));

            let curve: Vec<egui::Pos2> = (0..=steps)
                .map(|i| {
                    let u = i as f32 / steps as f32;
                    let prob = (0.07
                        + 0.04 * (u * 19.0).sin().abs()
                        + 0.84 * (-((u - 0.47) * 11.5).powi(2)).exp())
                        .clamp(0.04, 0.94);
                    let y = lane.bottom() - lane.height() * prob;
                    egui::pos2(lane.left() + u * lane.width(), y)
                })
                .collect();
            p.add(egui::Shape::line(curve, egui::Stroke::new(1.8, theme::warn())));

            if detailed {
                p.text(
                    egui::pos2(mask.left() + 4.0, lane.top() + 2.0),
                    egui::Align2::LEFT_TOP,
                    "artifact",
                    egui::FontId::proportional(9.5),
                    theme::warn(),
                );
            }
            paint_corner_tag(&p, rect, tag_override.unwrap_or("artifact mask"));
        }

        ModelVisualKind::ErpWaveform => {
            // Time-locked averaged ERP around t = 0 stimulus line with N100 dip & P300 peak.
            let base_y = inner.top() + inner.height() * 0.56;
            p.line_segment(
                [egui::pos2(inner.left(), base_y), egui::pos2(inner.right(), base_y)],
                egui::Stroke::new(0.8, theme::baseline()),
            );

            // Dashed vertical stimulus line at u = 0.28.
            let stim_x = inner.left() + inner.width() * 0.28;
            let mut dy = inner.top();
            while dy < inner.bottom() {
                let y2 = (dy + 3.5).min(inner.bottom());
                p.line_segment(
                    [egui::pos2(stim_x, dy), egui::pos2(stim_x, y2)],
                    egui::Stroke::new(1.0, theme::border_strong()),
                );
                dy += 6.5;
            }

            let steps = 90usize;
            let erp_val = |u: f32| -> f32 {
                let n100 = -0.34 * (-((u - 0.44) * 14.0).powi(2)).exp();
                let p300 = 0.78 * (-((u - 0.66) * 9.0).powi(2)).exp();
                let ripple = 0.04 * (u * 28.0).sin();
                (n100 + p300 + ripple).clamp(-0.6, 0.92)
            };

            let amp_scale = inner.height() * 0.48;
            // Subtle shaded P300 peak fill under the positive lobe.
            let mut shade_pts: Vec<egui::Pos2> = Vec::with_capacity(34);
            shade_pts.push(egui::pos2(inner.left() + inner.width() * 0.52, base_y));
            for i in 0..=30 {
                let u = 0.52 + (i as f32 / 30.0) * 0.30;
                let y = base_y - erp_val(u).max(0.0) * amp_scale;
                shade_pts.push(egui::pos2(inner.left() + u * inner.width(), y));
            }
            shade_pts.push(egui::pos2(inner.left() + inner.width() * 0.82, base_y));
            p.add(egui::Shape::convex_polygon(
                shade_pts,
                theme::trace().gamma_multiply(0.14),
                egui::Stroke::NONE,
            ));

            let pts: Vec<egui::Pos2> = (0..=steps)
                .map(|i| {
                    let u = i as f32 / steps as f32;
                    let y = (base_y - erp_val(u) * amp_scale).clamp(inner.top() + 2.0, inner.bottom() - 2.0);
                    egui::pos2(inner.left() + u * inner.width(), y)
                })
                .collect();
            p.add(egui::Shape::line(pts, egui::Stroke::new(1.8, theme::trace())));

            if detailed {
                p.text(
                    egui::pos2(stim_x + 3.0, inner.bottom() - 12.0),
                    egui::Align2::LEFT_TOP,
                    "0 ms",
                    theme::num_font(9.0),
                    theme::text_faint(),
                );
                let p300_x = inner.left() + inner.width() * 0.66;
                let p300_y = base_y - erp_val(0.66) * amp_scale - 11.0;
                p.text(
                    egui::pos2(p300_x, p300_y.max(inner.top() + 1.0)),
                    egui::Align2::CENTER_TOP,
                    "P300",
                    theme::num_font(9.0),
                    theme::trace(),
                );
            }
            paint_corner_tag(&p, rect, tag_override.unwrap_or("ERP · P300"));
        }

        ModelVisualKind::BciMotorImagery => {
            // Left mini scalp outline highlighting sensorimotor strip (C3/Cz/C4).
            let head_w = (inner.height() * 1.05).min(inner.width() * 0.28);
            let center = egui::pos2(inner.left() + head_w * 0.5, inner.center().y + 1.0);
            let rad = (head_w.min(inner.height()) * 0.42).max(10.0);

            p.line_segment(
                [
                    egui::pos2(center.x - rad * 0.16, center.y - rad * 0.96),
                    egui::pos2(center.x, center.y - rad * 1.15),
                ],
                egui::Stroke::new(1.1, theme::border_strong()),
            );
            p.line_segment(
                [
                    egui::pos2(center.x + rad * 0.16, center.y - rad * 0.96),
                    egui::pos2(center.x, center.y - rad * 1.15),
                ],
                egui::Stroke::new(1.1, theme::border_strong()),
            );
            p.circle_stroke(center, rad, egui::Stroke::new(1.2, theme::border_strong()));

            let perim: [(f32, f32); 4] = [(-0.32, -0.58), (0.32, -0.58), (-0.34, 0.56), (0.34, 0.56)];
            for (ex, ey) in perim {
                p.circle_filled(
                    egui::pos2(center.x + ex * rad, center.y + ey * rad),
                    if detailed { 2.2 } else { 1.7 },
                    theme::accent().gamma_multiply(0.65),
                );
            }
            let motor: [(f32, f32, bool); 3] = [(-0.54, 0.0, true), (0.0, 0.0, false), (0.54, 0.0, true)];
            for (ex, ey, hot) in motor {
                p.circle_filled(
                    egui::pos2(center.x + ex * rad, center.y + ey * rad),
                    if detailed { 3.1 } else { 2.4 },
                    if hot { theme::trace() } else { theme::warn() },
                );
            }

            // Right: 3 horizontal class-probability bars (Left / Right / Rest).
            let bar_left = inner.left() + head_w + 10.0;
            let lbl_w = if detailed { 34.0 } else { 0.0 };
            let track_left = bar_left + lbl_w;
            let track_w = (inner.right() - track_left - 4.0).max(24.0);
            let classes: [(&str, f32, usize); 3] = [("Left", 0.74, 0), ("Right", 0.18, 1), ("Rest", 0.08, 2)];
            let slot_h = inner.height() / classes.len() as f32;
            let bar_h = (slot_h * 0.52).clamp(6.0, 14.0);

            for (idx, (lbl, prob, cat_i)) in classes.iter().enumerate() {
                let cy = inner.top() + slot_h * (idx as f32 + 0.5);
                if detailed {
                    p.text(
                        egui::pos2(bar_left, cy),
                        egui::Align2::LEFT_CENTER,
                        *lbl,
                        theme::num_font(9.0),
                        theme::text_muted(),
                    );
                }
                let track = egui::Rect::from_min_size(
                    egui::pos2(track_left, cy - bar_h * 0.5),
                    egui::vec2(track_w, bar_h),
                );
                p.rect_filled(track, 2.0, theme::accent_weak().gamma_multiply(0.7));
                let fill = egui::Rect::from_min_size(
                    track.min,
                    egui::vec2((track_w * prob).max(3.0), bar_h),
                );
                p.rect_filled(fill, 2.0, theme::categorical(*cat_i).gamma_multiply(0.88));
            }
            paint_corner_tag(&p, rect, tag_override.unwrap_or("BCI decode"));
        }

        ModelVisualKind::PathologyScore => {
            // Top 45%: 2 slowed/asymmetric EEG traces.
            let eeg_h = inner.height() * 0.45;
            let steps = 90usize;
            for ch in 0..2 {
                let cy = inner.top() + eeg_h * (0.30 + ch as f32 * 0.46);
                let pts: Vec<egui::Pos2> = (0..=steps)
                    .map(|i| {
                        let u = i as f32 / steps as f32;
                        let slow = (u * 14.0 + ch as f32 * 1.1).sin() * (eeg_h * 0.22);
                        let fast = (u * 46.0 + ch as f32 * 2.3).sin() * 1.8;
                        let y = (cy + slow * (0.5 + 0.5 * u) + fast)
                            .clamp(inner.top() + 1.0, inner.top() + eeg_h);
                        egui::pos2(inner.left() + u * inner.width(), y)
                    })
                    .collect();
                p.add(egui::Shape::line(
                    pts,
                    egui::Stroke::new(1.1, theme::trace().gamma_multiply(0.75)),
                ));
            }

            // Bottom 50%: dashed 0.50 threshold + smooth abnormal probability curve.
            let lane = egui::Rect::from_min_max(
                egui::pos2(inner.left(), inner.top() + eeg_h + 2.0),
                inner.max,
            );
            let thr_y = lane.bottom() - lane.height() * 0.50;
            let band = egui::Rect::from_min_max(
                egui::pos2(lane.left() + lane.width() * 0.34, lane.top()),
                egui::pos2(lane.right(), thr_y),
            );
            p.rect_filled(band, 2.0, theme::warn().gamma_multiply(0.11));

            let mut dx = lane.left();
            while dx < lane.right() {
                let x2 = (dx + 4.5).min(lane.right());
                p.line_segment(
                    [egui::pos2(dx, thr_y), egui::pos2(x2, thr_y)],
                    egui::Stroke::new(1.0, theme::border_strong()),
                );
                dx += 8.0;
            }

            let curve: Vec<egui::Pos2> = (0..=steps)
                .map(|i| {
                    let u = i as f32 / steps as f32;
                    let prob = (0.24 + 0.52 / (1.0 + (-(u - 0.42) * 8.0).exp())
                        + 0.05 * (u * 16.0).sin())
                        .clamp(0.05, 0.94);
                    let y = lane.bottom() - lane.height() * prob;
                    egui::pos2(lane.left() + u * lane.width(), y)
                })
                .collect();
            p.add(egui::Shape::line(curve, egui::Stroke::new(1.8, theme::warn())));

            if detailed {
                p.text(
                    egui::pos2(lane.left() + 3.0, thr_y - 12.0),
                    egui::Align2::LEFT_TOP,
                    "thr 0.50",
                    theme::num_font(9.0),
                    theme::text_muted(),
                );
            }
            paint_corner_tag(&p, rect, tag_override.unwrap_or("P(abnormal)"));
        }

        ModelVisualKind::GenericBiosignal => {
            // Top 62%: 3 clean multi-channel biosignal traces.
            let trace_h = inner.height() * 0.62;
            let steps = 80usize;
            let cols = [theme::trace(), theme::categorical(0), theme::categorical(1)];
            for (ch, col) in cols.iter().enumerate() {
                let cy = inner.top() + trace_h * (0.20 + ch as f32 * 0.30);
                let amp = (trace_h * 0.11).max(2.0);
                let pts: Vec<egui::Pos2> = (0..=steps)
                    .map(|i| {
                        let u = i as f32 / steps as f32;
                        let y = cy
                            + ((u * 24.0 + ch as f32 * 1.8).sin() * 0.65
                                + (u * 55.0 + ch as f32 * 0.9).cos() * 0.35)
                                * amp;
                        egui::pos2(inner.left() + u * inner.width(), y)
                    })
                    .collect();
                p.add(egui::Shape::line(pts, egui::Stroke::new(1.15, col.gamma_multiply(0.78))));
            }

            // Bottom 28%: segmented per-window score ribbon.
            let strip = egui::Rect::from_min_max(
                egui::pos2(inner.left(), inner.top() + trace_h + 4.0),
                inner.max,
            );
            let n_cells = if detailed { 16 } else { 12 };
            let gap = 2.0;
            let cw = ((strip.width() - gap * (n_cells as f32 - 1.0)) / n_cells as f32).max(2.0);
            let c_lo = theme::accent_weak();
            let c_mid = theme::trace();
            let c_hi = theme::warn();
            for i in 0..n_cells {
                let u = i as f32 / n_cells as f32;
                let v = ((u * 7.5 + 0.4).sin() * 0.45 + 0.50).clamp(0.0, 1.0);
                let col = if v < 0.55 {
                    lerp_color(c_lo, c_mid, v / 0.55)
                } else {
                    lerp_color(c_mid, c_hi, (v - 0.55) / 0.45)
                };
                let cell = egui::Rect::from_min_size(
                    egui::pos2(strip.left() + i as f32 * (cw + gap), strip.top()),
                    egui::vec2(cw, strip.height().max(4.0)),
                );
                p.rect_filled(cell, 2.0, col.gamma_multiply(0.84));
            }
            paint_corner_tag(&p, rect, tag_override.unwrap_or("window score"));
        }
    }
}

#[cfg_attr(not(feature = "onnx"), allow(dead_code))]
pub(crate) fn output_caption(kind: ModelVisualKind) -> &'static str {
    match kind {
        ModelVisualKind::BiotBipolar16 =>
            "Probability lane P(seizure) + threshold slider + ROC-AUC vs annotations + BIDS _events.tsv export",
        ModelVisualKind::CbramodEeg =>
            "200-D feature fingerprint heatmap + Cosine / Ridge few-shot probes + .f32/.json export",
        ModelVisualKind::LabramEeg =>
            "200-D channel-token fingerprint heatmap + Cosine / Ridge few-shot probes + .f32/.json export",
        ModelVisualKind::UniversalBrainEeg =>
            "128-D 3D-coordinate fingerprint heatmap + Cosine / Ridge few-shot probes + .f32/.json export",
        ModelVisualKind::SleepFmPsg =>
            "5-stage hypnogram + probability ribbon + sleep-architecture metrics + BIDS _events.tsv export",
        ModelVisualKind::ArtifactDetection =>
            "Per-window artifact probability lane + highlighted mask bouts + annotation export",
        ModelVisualKind::ErpWaveform =>
            "Time-locked event-related detection lane + thresholded markers + BIDS _events.tsv export",
        ModelVisualKind::BciMotorImagery =>
            "Per-window class probability lanes + predicted class markers + evaluation metrics",
        ModelVisualKind::PathologyScore =>
            "Recording-level and per-window abnormal probability lane + thresholded markers",
        ModelVisualKind::GenericBiosignal =>
            "Per-window model output lane overlaid directly on your recording",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paint_all_visual_kinds_without_panic() {
        let all_kinds = [
            ModelVisualKind::BiotBipolar16,
            ModelVisualKind::CbramodEeg,
            ModelVisualKind::LabramEeg,
            ModelVisualKind::UniversalBrainEeg,
            ModelVisualKind::SleepFmPsg,
            ModelVisualKind::ArtifactDetection,
            ModelVisualKind::ErpWaveform,
            ModelVisualKind::BciMotorImagery,
            ModelVisualKind::PathologyScore,
            ModelVisualKind::GenericBiosignal,
        ];
        let ctx = egui::Context::default();
        theme::install_fonts(&ctx);
        let _ = ctx.run(egui::RawInput::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                for kind in all_kinds {
                    paint_model_preview_tagged(ui, kind, 58.0, false, None);
                    paint_model_preview_tagged(ui, kind, 108.0, true, Some("custom tag"));
                    assert!(!output_caption(kind).is_empty());
                }
            });
        });
    }
}
