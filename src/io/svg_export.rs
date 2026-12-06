//! Publication-grade vector SVG export of a plot pane's visible waveform window.
//!
//! Renders the exact visible channels, processed traces (post-filter / montage / ASR),
//! time axis, physical scale bar, and in-window annotations as a clean, light-background
//! `<svg>` document suitable for papers, slides, and vector editors (Inkscape / Illustrator).

use std::fmt::Write as _;
use crate::io::Annotation;

/// One visible trace row to render in the SVG.
pub struct SvgChannel {
    pub name:       String,
    pub unit:       String,
    pub samples:    Vec<f32>,
    /// Physical units corresponding to one row height (`base_row_height / amplitude`).
    pub row_height: f64,
}

/// Complete snapshot of a plot pane's visible window for off-thread SVG rendering.
pub struct SvgPlotSpec {
    pub title:       String,
    pub x0:          f64,
    pub width_s:     f64,
    pub timestamps:  Vec<f64>,
    /// Parallel to `timestamps`; empty means all points are valid.
    pub valid:       Vec<bool>,
    pub channels:    Vec<SvgChannel>,
    pub annotations: Vec<Annotation>,
}

fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&'  => out.push_str("&amp;"),
            '<'  => out.push_str("&lt;"),
            '>'  => out.push_str("&gt;"),
            '"'  => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _    => out.push(c),
        }
    }
    out
}

/// Choose a clean 1 / 2 / 5 × 10^k tick step targeting ~6–10 ticks across `span`.
fn nice_step(span: f64) -> f64 {
    if !(span.is_finite() && span > 0.0) {
        return 1.0;
    }
    let raw = span / 8.0;
    let exp = raw.log10().floor();
    let mag = 10f64.powf(exp);
    let norm = raw / mag;
    let nice = if norm < 1.5 {
        1.0
    } else if norm < 3.5 {
        2.0
    } else if norm < 7.5 {
        5.0
    } else {
        10.0
    };
    nice * mag
}

fn fmt_scale_value(v: f64, unit: &str) -> String {
    let num = if v >= 100.0 || (v - v.round()).abs() < 1e-3 {
        format!("{v:.0}")
    } else if v >= 10.0 {
        format!("{v:.1}")
    } else {
        format!("{v:.2}")
    };
    if unit.trim().is_empty() {
        num
    } else {
        format!("{num} {}", unit.trim())
    }
}

fn fmt_svg_time(t: f64, long_recording: bool, fractional: bool) -> String {
    if long_recording {
        let sign = if t < 0.0 { "-" } else { "" };
        let abs = t.abs();
        let total_s = abs.floor() as u64;
        let h = total_s / 3600;
        let m = (total_s % 3600) / 60;
        let s = total_s % 60;
        if fractional {
            let frac = abs - total_s as f64;
            format!("{sign}{h}:{m:02}:{:04.1}", s as f64 + frac)
        } else {
            format!("{sign}{h}:{m:02}:{s:02}")
        }
    } else if fractional {
        format!("{t:.2} s")
    } else {
        format!("{t:.0} s")
    }
}

/// Render `spec` into a self-contained publication-grade SVG string.
pub fn render_svg(spec: &SvgPlotSpec) -> String {
    let n_ch = spec.channels.len().max(1);
    let row_px = 46.0_f64;
    let margin_left = 96.0_f64;
    let margin_right = 88.0_f64;
    let margin_top = 48.0_f64;
    let margin_bottom = 46.0_f64;
    let plot_w = 1040.0_f64;
    let plot_h = (n_ch as f64 * row_px).max(240.0);
    let total_w = margin_left + plot_w + margin_right;
    let total_h = margin_top + plot_h + margin_bottom;

    let x0 = spec.x0;
    let span = spec.width_s.max(1e-6);
    let x1 = x0 + span;
    let time_to_x = |t: f64| margin_left + ((t - x0) / span) * plot_w;

    let mut svg = String::with_capacity(16 * 1024);
    let _ = writeln!(
        svg,
        r#"<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{total_w:.0}" height="{total_h:.0}" viewBox="0 0 {total_w:.0} {total_h:.0}">
  <style>
    .bg {{ fill: #ffffff; }}
    .title {{ font-family: "IBM Plex Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; font-size: 14px; font-weight: 600; fill: #18222b; }}
    .sub {{ font-family: "IBM Plex Mono", ui-monospace, monospace; font-size: 11px; fill: #5b6b78; }}
    .ch-label {{ font-family: "IBM Plex Mono", ui-monospace, monospace; font-size: 11px; fill: #243340; }}
    .tick {{ font-family: "IBM Plex Mono", ui-monospace, monospace; font-size: 10px; fill: #5b6b78; }}
    .grid {{ stroke: #e5ebf0; stroke-width: 1; }}
    .axis {{ stroke: #9fb0be; stroke-width: 1; }}
    .trace {{ fill: none; stroke: #1b3a4b; stroke-width: 1.15; stroke-linejoin: round; stroke-linecap: round; }}
    .ann-line {{ stroke: #d97706; stroke-width: 1; stroke-dasharray: 4 3; opacity: 0.85; }}
    .ann-label {{ font-family: "IBM Plex Sans", sans-serif; font-size: 10px; fill: #b45309; }}
    .scale-bar {{ stroke: #18222b; stroke-width: 1.5; }}
    .scale-lbl {{ font-family: "IBM Plex Mono", ui-monospace, monospace; font-size: 10px; fill: #18222b; }}
  </style>
  <rect class="bg" width="100%" height="100%" />"#
    );

    let long_rec = x1 >= 3600.0;
    // Header title + time window
    let _ = writeln!(
        svg,
        r#"  <text class="title" x="{margin_left:.1}" y="24">{}</text>"#,
        xml_escape(&spec.title),
    );
    let _ = writeln!(
        svg,
        r#"  <text class="sub" x="{:.1}" y="24" text-anchor="end">{} – {} ({span:.2} s)</text>"#,
        margin_left + plot_w,
        fmt_svg_time(x0, long_rec, true),
        fmt_svg_time(x1, long_rec, true),
    );

    // Vertical time gridlines + bottom ticks
    let step = nice_step(span);
    let first_tick = (x0 / step).ceil() * step;
    let mut t = first_tick;
    while t <= x1 + step * 1e-6 {
        let px = time_to_x(t);
        if px >= margin_left - 0.5 && px <= margin_left + plot_w + 0.5 {
            let _ = writeln!(
                svg,
                r#"  <line class="grid" x1="{px:.2}" y1="{margin_top:.1}" x2="{px:.2}" y2="{:.1}" />"#,
                margin_top + plot_h,
            );
            let label = fmt_svg_time(t, long_rec, step < 1.0);
            let _ = writeln!(
                svg,
                r#"  <text class="tick" x="{px:.2}" y="{:.1}" text-anchor="middle">{label}</text>"#,
                margin_top + plot_h + 18.0,
            );
        }
        t += step;
    }

    // Plot border / axes
    let _ = writeln!(
        svg,
        r##"  <rect fill="none" stroke="#c8d4de" stroke-width="1" x="{margin_left:.1}" y="{margin_top:.1}" width="{plot_w:.1}" height="{plot_h:.1}" />"##
    );

    // Annotations overlapping [x0, x1] (shade duration spans + draw onset markers)
    for a in &spec.annotations {
        if a.duration_s > 0.0 {
            let a_end = a.onset_s + a.duration_s;
            let ov0 = a.onset_s.max(x0);
            let ov1 = a_end.min(x1);
            if ov1 > ov0 {
                let rx = time_to_x(ov0);
                let rw = (time_to_x(ov1) - rx).max(1.0);
                let _ = writeln!(
                    svg,
                    r##"  <rect fill="#d97706" fill-opacity="0.10" x="{rx:.2}" y="{margin_top:.1}" width="{rw:.2}" height="{plot_h:.1}" />"##
                );
            }
        }
        if a.onset_s >= x0 && a.onset_s <= x1 {
            let px = time_to_x(a.onset_s);
            let _ = writeln!(
                svg,
                r#"  <line class="ann-line" x1="{px:.2}" y1="{margin_top:.1}" x2="{px:.2}" y2="{:.1}" />"#,
                margin_top + plot_h,
            );
            if !a.text.is_empty() {
                let _ = writeln!(
                    svg,
                    r#"  <text class="ann-label" x="{:.2}" y="{:.1}">{}</text>"#,
                    px + 3.0,
                    margin_top - 6.0,
                    xml_escape(&a.text),
                );
            }
        }
    }

    // Clip path for waveforms
    let _ = writeln!(
        svg,
        r#"  <defs><clipPath id="plot-clip"><rect x="{margin_left:.1}" y="{margin_top:.1}" width="{plot_w:.1}" height="{plot_h:.1}" /></clipPath></defs>"#
    );

    let step_y = plot_h / spec.channels.len().max(1) as f64;
    let _ = writeln!(svg, r#"  <g clip-path="url(#plot-clip)">"#);

    for (idx, ch) in spec.channels.iter().enumerate() {
        let cy = margin_top + (idx as f64 + 0.5) * step_y;
        let scale_px_per_unit = if ch.row_height.is_finite() && ch.row_height > 1e-12 {
            (step_y * 0.85) / ch.row_height
        } else {
            0.0
        };
        let clamp_px = step_y * 1.4;

        let n = spec.timestamps.len().min(ch.samples.len());
        let mut path = String::with_capacity(n * 12);
        let mut pen_down = false;
        for i in 0..n {
            let ok = spec.valid.is_empty() || spec.valid.get(i).copied().unwrap_or(true);
            let ts = spec.timestamps[i];
            let val = ch.samples[i] as f64;
            if !ok || !val.is_finite() || ts < x0 - span * 0.05 || ts > x1 + span * 0.05 {
                pen_down = false;
                continue;
            }
            let px = time_to_x(ts);
            let dy = (val * scale_px_per_unit).clamp(-clamp_px, clamp_px);
            let py = cy - dy;
            if pen_down {
                let _ = write!(path, " L{px:.2},{py:.2}");
            } else {
                let _ = write!(path, "M{px:.2},{py:.2}");
                pen_down = true;
            }
        }
        if !path.is_empty() {
            let _ = writeln!(svg, r#"    <path class="trace" d="{path}" />"#);
        }
    }
    let _ = writeln!(svg, "  </g>");

    // Channel labels on left gutter
    for (idx, ch) in spec.channels.iter().enumerate() {
        let cy = margin_top + (idx as f64 + 0.5) * step_y;
        let _ = writeln!(
            svg,
            r#"  <text class="ch-label" x="{:.1}" y="{:.2}" text-anchor="end" dominant-baseline="middle">{}</text>"#,
            margin_left - 10.0,
            cy,
            xml_escape(&ch.name),
        );
    }

    // Per-modality physical scale bars on right margin (drawn on the first channel
    // of each distinct `(unit, row_height)` group so multimodal PSG figures label
    // EEG, Resp, SpO2, and ECG separately).
    let mut seen_scales: Vec<(String, i64)> = Vec::new();
    for (idx, ch) in spec.channels.iter().enumerate() {
        if !(ch.row_height.is_finite() && ch.row_height > 0.0) {
            continue;
        }
        let key = (ch.unit.trim().to_string(), (ch.row_height * 1000.0).round() as i64);
        if seen_scales.contains(&key) {
            continue;
        }
        seen_scales.push(key);
        let bar_h = step_y * 0.85;
        let bx = margin_left + plot_w + 18.0;
        let cy = margin_top + (idx as f64 + 0.5) * step_y;
        let by0 = cy - bar_h * 0.5;
        let by1 = by0 + bar_h;
        let _ = writeln!(
            svg,
            r#"  <line class="scale-bar" x1="{bx:.1}" y1="{by0:.2}" x2="{bx:.1}" y2="{by1:.2}" />"#
        );
        let _ = writeln!(
            svg,
            r#"  <line class="scale-bar" x1="{:.1}" y1="{by0:.2}" x2="{:.1}" y2="{by0:.2}" />"#,
            bx - 4.0, bx + 4.0,
        );
        let _ = writeln!(
            svg,
            r#"  <line class="scale-bar" x1="{:.1}" y1="{by1:.2}" x2="{:.1}" y2="{by1:.2}" />"#,
            bx - 4.0, bx + 4.0,
        );
        let lbl = fmt_scale_value(ch.row_height, &ch.unit);
        let _ = writeln!(
            svg,
            r#"  <text class="scale-lbl" x="{:.1}" y="{:.2}" dominant-baseline="middle">{}</text>"#,
            bx + 8.0,
            cy,
            xml_escape(&lbl),
        );
    }

    // Bottom-right Phasic logo + wordmark branding
    let bx = margin_left + plot_w + margin_right - 14.0;
    let by = total_h - 14.0;
    let icon_x = bx - 68.0;
    let icon_y = by - 13.0;
    let _ = writeln!(
        svg,
        r##"  <g transform="translate({icon_x:.1} {icon_y:.1}) scale(0.25)">
    <rect width="64" height="64" rx="14" fill="#1B3A4B"/>
    <g transform="translate(12 12)" fill="none" stroke-linecap="round">
      <path d="M3 8 H22" stroke="#6E8C9B" stroke-width="3.2"/>
      <path d="M3 17 H31" stroke="#6E8C9B" stroke-width="3.2"/>
      <path d="M3 36 H17" stroke="#6E8C9B" stroke-width="3.2"/>
      <path d="M3 27 H13 C15 27 16 13 18.5 13 C21 13 22 22 25 25.5 C27.5 27.5 31 27 37 27" stroke="#3FD1B0" stroke-width="3.8"/>
    </g>
  </g>
  <text class="sub" x="{:.1}" y="{:.1}" font-weight="600" fill="#1b3a4b">Phasic</text>"##,
        icon_x + 21.0,
        by - 1.0,
    );

    let _ = writeln!(svg, "</svg>");
    svg
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_valid_svg_with_channels_traces_and_annotations() {
        let spec = SvgPlotSpec {
            title: "sub-01_eeg.bdf".into(),
            x0: 0.0,
            width_s: 2.0,
            timestamps: vec![0.0, 0.5, 1.0, 1.5, 2.0],
            valid: vec![true, true, false, true, true],
            channels: vec![
                SvgChannel {
                    name: "Fp1 & Fp2".into(),
                    unit: "µV".into(),
                    samples: vec![0.0, 25.0, 0.0, -25.0, 10.0],
                    row_height: 100.0,
                },
                SvgChannel {
                    name: "Cz".into(),
                    unit: "µV".into(),
                    samples: vec![5.0, -5.0, 0.0, 5.0, -5.0],
                    row_height: 100.0,
                },
            ],
            annotations: vec![Annotation {
                onset_s: 1.0,
                duration_s: 0.0,
                text: "Stim <S1>".into(),
            }],
        };

        let out = render_svg(&spec);
        assert!(out.starts_with("<?xml version=\"1.0\""));
        assert!(out.contains("<svg "));
        assert!(out.contains("Fp1 &amp; Fp2"));
        assert!(out.contains("Stim &lt;S1&gt;"));
        assert!(out.contains("100 µV"));
        assert!(out.contains(r#"class="trace""#));
        assert!(out.contains(">Phasic</text>"));
        assert!(out.trim_end().ends_with("</svg>"));
    }

    #[test]
    fn render_svg_shades_duration_annotations_uses_multimodal_scale_bars_and_hms_ticks() {
        let spec = SvgPlotSpec {
            title: "tr03-0005.edf".into(),
            x0: 7200.0,
            width_s: 10.0,
            timestamps: vec![7200.0, 7205.0, 7210.0],
            valid: vec![],
            channels: vec![
                SvgChannel { name: "F3-M2".into(), unit: "µV".into(), samples: vec![0.0, 20.0, -10.0], row_height: 100.0 },
                SvgChannel { name: "SaO2".into(),  unit: "%".into(),  samples: vec![0.0, 1.0, -1.0],   row_height: 2.0 },
                SvgChannel { name: "ECG".into(),   unit: "mV".into(), samples: vec![0.0, 0.5, -0.2],   row_height: 1.0 },
            ],
            annotations: vec![Annotation { onset_s: 7198.0, duration_s: 6.0, text: "Stage N2".into() }],
        };
        let out = render_svg(&spec);
        assert!(out.contains(r##"fill="#d97706" fill-opacity="0.10""##), "duration annotation must be shaded");
        assert!(out.contains("100 µV") && out.contains("2 %") && out.contains("1 mV"), "all modality scale bars must appear");
        assert!(out.contains("2:00:00"), "multi-hour ticks must format as H:MM:SS");
    }
}
