//! Central UI theme — the single source of truth for colors, spacing, and type.
//!
//! Mood: light, technical/dense.  Accent: teal `#14B8A6`.
//!
//! Three layers:
//!   1. **Tokens** (this file's `pub const`s) — semantic, never raw hex at call sites.
//!   2. **`apply`** — pushes tokens into `egui::Style` once at startup, so plain
//!      `ui.button` / `ui.label` / panels inherit the theme with no per-call work.
//!   3. **`UiExt`** — thin component helpers for the few cases defaults don't cover.
//!
//! To retheme the whole app, edit the constants below.  To restyle a default
//! widget globally, edit `apply`.  Avoid hardcoding a `Color32` anywhere else.
//!
//! The palette is intentionally complete — some tokens (status colors, the
//! disabled accent, larger spacing steps) are defined ahead of their first use
//! so features can reach for them without touching this file.
#![allow(dead_code)]

use eframe::egui::{self, Color32};

// ── Chrome: surfaces & text ──────────────────────────────────────────────────
/// App window background / faintest surface.
pub const BG: Color32 = Color32::from_rgb(0xF4, 0xF5, 0xF6);
/// Side/top panels (toolbar, label gutter).
pub const PANEL: Color32 = Color32::from_rgb(0xF7, 0xF8, 0xFA);
/// The plot canvas — the brightest surface, where data lives.
pub const SURFACE: Color32 = Color32::WHITE;
/// Strip behind the time axis, just dim enough to separate from the canvas.
pub const AXIS_BG: Color32 = Color32::from_rgb(0xF1, 0xF3, 0xF5);
/// Default hairline borders / separators.
pub const BORDER: Color32 = Color32::from_rgb(0xD9, 0xDC, 0xE0);
/// Heavier borders for emphasis.
pub const BORDER_STRONG: Color32 = Color32::from_rgb(0xC2, 0xC7, 0xCE);

/// Primary text — near-black for a crisp, technical read.
pub const TEXT: Color32 = Color32::from_rgb(0x1A, 0x1D, 0x21);
/// Secondary text (metadata, captions).
pub const TEXT_MUTED: Color32 = Color32::from_rgb(0x5A, 0x60, 0x68);
/// Tertiary text (units, fps, hints).
pub const TEXT_FAINT: Color32 = Color32::from_rgb(0x8A, 0x90, 0x99);

// ── Accent ramp (teal #0D9488) ───────────────────────────────────────────────
pub const ACCENT: Color32 = Color32::from_rgb(0x0D, 0x94, 0x88);
pub const ACCENT_HOVER: Color32 = Color32::from_rgb(0x0F, 0x76, 0x6E);
pub const ACCENT_ACTIVE: Color32 = Color32::from_rgb(0x11, 0x5E, 0x59);
pub const ACCENT_DISABLED: Color32 = Color32::from_rgb(0x99, 0xCF, 0xC8);
/// Faint accent tint for selection / active-control fills.
pub const ACCENT_WEAK: Color32 = Color32::from_rgb(0xD3, 0xF1, 0xEC);

// ── Status ───────────────────────────────────────────────────────────────────
pub const ERROR: Color32 = Color32::from_rgb(0xDC, 0x26, 0x26);
pub const SUCCESS: Color32 = Color32::from_rgb(0x16, 0xA3, 0x4A);
pub const WARN: Color32 = Color32::from_rgb(0xD9, 0x77, 0x06);

// ── Instrument-panel chrome ──────────────────────────────────────────────────
/// A stage status LED that reads "off" — a neutral grey dot (no glow).
pub const LED_OFF: Color32 = Color32::from_rgb(0xB4, 0xB9, 0xC0);

// ── Plot / signal tokens ─────────────────────────────────────────────────────
// Kept beside the chrome tokens so waveforms stay visually coherent with the UI.
/// Signal trace color.
pub const TRACE: Color32 = ACCENT;
/// Per-axis trace colours for a multi-modal document (IMU and friends).  The three axes of
/// a sensor are otherwise three identical lines stacked together and impossible to tell
/// apart — which is the whole difficulty of reading motion data.  X/Y/Z follow the
/// near-universal convention (red / green / blue), muted to sit in this palette rather than
/// shouting; W (a quaternion's scalar part) takes the house accent.
///
/// Used **only** when a document actually holds several channel groups — a plain EEG file
/// keeps its single [`TRACE`] colour, unchanged.
pub const TRACE_X: Color32 = Color32::from_rgb(0xC0, 0x4B, 0x4B);
pub const TRACE_Y: Color32 = Color32::from_rgb(0x4C, 0x9A, 0x51);
pub const TRACE_Z: Color32 = Color32::from_rgb(0x3D, 0x77, 0xC2);
pub const TRACE_W: Color32 = ACCENT;
/// A channel-group boundary (accel → gyro → mag → orientation): stronger than the
/// per-channel separator, so the groups read as distinct blocks.
pub const GROUP_RULE: Color32 = Color32::from_rgb(0x6B, 0x72, 0x7C);
/// The group's name + scale, drawn in the label gutter at the top of its block.
pub const GROUP_LABEL: Color32 = TEXT_MUTED;
/// ASR-cleaned trace color — a warm gold in the same jewel-tone family as the teal
/// accent, drawn on top of the dimmed original so the cleaned signal reads as the
/// emphasised layer.
pub const ASR_CLEAN: Color32 = Color32::from_rgb(0xE3, 0xB3, 0x41);
/// Dimmed "original" ghost trace drawn under the ASR-cleaned trace for comparison —
/// the signal's own accent (teal) at ~38% opacity (premultiplied: ACCENT × α), clearly
/// subordinate so the amber cleaned trace reads as an overlay *on top of* a dim original
/// rather than the signal merely changing colour.
pub const GHOST: Color32 = Color32::from_rgba_premultiplied(0x05, 0x38, 0x33, 0x61);
/// Translucent band marking the ASR calibration window (the clean reference segment
/// the model was learned from), drawn behind the traces.
pub const CALIB_BAND: Color32 = Color32::from_rgba_premultiplied(0x1A, 0x1C, 0x20, 0x1C);
/// The same band while a **live** calibration is actively being recorded — far more
/// prominent (the user is bracketing a clean window right now), an amber "recording" tint.
pub const CALIB_BAND_ACTIVE: Color32 = Color32::from_rgba_premultiplied(0x3A, 0x2B, 0x0C, 0x59);
/// Leading-edge line + label colour for the active calibration band.
pub const CALIB_EDGE: Color32 = ASR_CLEAN;
/// Vertical time gridlines.
pub const GRID: Color32 = Color32::from_rgb(0xDA, 0xDD, 0xE2);
/// Per-channel zero baseline.
pub const BASELINE: Color32 = Color32::from_rgb(0xC4, 0xC8, 0xCE);
/// Inter-channel separator lines.
pub const SEPARATOR: Color32 = Color32::from_rgb(0x9A, 0xA0, 0xA8);
/// Axis tick marks.
pub const TICK: Color32 = Color32::from_rgb(0x96, 0x96, 0x9A);
/// Axis tick labels.
pub const TICK_LABEL: Color32 = TEXT_MUTED;
/// Axis unit glyph ("s").
pub const UNIT_LABEL: Color32 = TEXT_FAINT;
/// Hover crosshair cursor (translucent) — follows the *pointer*.
pub const CURSOR: Color32 = Color32::from_rgba_premultiplied(42, 42, 42, 180);
/// Live sweep write head — the oscilloscope cursor at the newest sample, with the
/// stale previous-page ink standing to its right.  Deliberately unlike [`CURSOR`]:
/// that one tracks the pointer, this one tracks the *data*, so it reads as a bright,
/// opaque marker in the warm gold (the same jewel-tone counterpoint to the teal trace
/// as [`ASR_CLEAN`]) rather than a faint grey hairline.  Not red — that's reserved for
/// annotation markers, which also appear on a live plot.
pub const SWEEP_HEAD: Color32 = Color32::from_rgb(0xE3, 0xB3, 0x41);
/// Soft leading glow just behind the sweep head, hinting at the direction of travel.
pub const SWEEP_GLOW: Color32 = Color32::from_rgba_premultiplied(0x38, 0x2C, 0x10, 0x38);
/// Annotation / event markers drawn on the plot (themed red).
pub const ANNOTATION: Color32 = Color32::from_rgb(0xDC, 0x26, 0x26);
/// Crop boundary lines (the kept range's edges).
pub const CROP_EDGE: Color32 = ACCENT_ACTIVE;
/// Translucent dim over the regions a crop would cut.
pub const CROP_DIM: Color32 = Color32::from_rgba_premultiplied(0x10, 0x12, 0x14, 0x66);
/// Translucent fill for ranged (duration > 0) annotation spans.
pub const ANNOTATION_FILL: Color32 = Color32::from_rgba_premultiplied(0x1A, 0x04, 0x04, 0x1E);

// ── Scrollbar tokens ─────────────────────────────────────────────────────────
pub const SCROLL_TRACK: Color32 = Color32::from_rgb(0xE4, 0xE6, 0xE9);
pub const SCROLL_THUMB: Color32 = Color32::from_rgb(0xB4, 0xB9, 0xC0);
/// Thumb lights up in the accent on hover/drag — ties the chrome together.
pub const SCROLL_THUMB_HOVER: Color32 = ACCENT;
pub const SCROLL_THUMB_DISABLED: Color32 = Color32::from_rgb(0xCD, 0xD0, 0xD5);

// ── Spacing & sizing (dense) ─────────────────────────────────────────────────
pub mod space {
    pub const XS: f32 = 2.0;
    pub const SM: f32 = 4.0;
    pub const MD: f32 = 8.0;
    pub const LG: f32 = 12.0;
}
/// Corner radius — small, for an instrument-panel feel.
pub const RADIUS: f32 = 2.0;
/// Hairline width.
pub const BORDER_W: f32 = 1.0;
/// Compact control height.
pub const CONTROL_H: f32 = 22.0;

// ── Type sizes ───────────────────────────────────────────────────────────────
pub mod text {
    pub const HEADING: f32 = 15.0;
    pub const BODY: f32 = 13.0;
    /// Top toolbar — a touch larger than body for legibility.
    pub const TOOLBAR: f32 = 15.0;
    pub const SMALL: f32 = 11.0;
    pub const MONO: f32 = 12.0;
    /// In-plot channel labels.
    pub const CHANNEL: f32 = 14.0;
    /// Axis tick labels.
    pub const TICK: f32 = 11.0;
    /// Axis unit glyph.
    pub const UNIT: f32 = 10.0;
    /// On-plot annotation marker labels.
    pub const ANNOTATION: f32 = 14.0;
    /// On-canvas scale-bar value.
    pub const SCALE_BAR: f32 = 20.0;
    /// Centered empty-state / loading placeholder text.
    pub const PLACEHOLDER: f32 = 16.0;
}

/// Push all tokens into `egui::Style`.  Call **once** at startup
/// (`theme::apply(&cc.egui_ctx)`), not per frame.
pub fn apply(ctx: &egui::Context) {
    use egui::{FontFamily, FontId, Stroke, TextStyle};

    // Register the Phosphor icon font so toolbar buttons can use named icons.
    let mut fonts = egui::FontDefinitions::default();
    egui_phosphor::add_to_fonts(&mut fonts, egui_phosphor::Variant::Regular);
    ctx.set_fonts(fonts);

    let mut style = (*ctx.style()).clone();
    let mut v = egui::Visuals::light();

    v.override_text_color = Some(TEXT);
    v.panel_fill = PANEL;
    v.window_fill = PANEL;
    v.extreme_bg_color = SURFACE;
    v.faint_bg_color = BG;
    v.window_stroke = Stroke::new(BORDER_W, BORDER);
    v.window_rounding = egui::Rounding::same(RADIUS);
    v.selection.bg_fill = ACCENT_WEAK;
    v.selection.stroke = Stroke::new(1.0, ACCENT_ACTIVE);
    v.hyperlink_color = ACCENT_ACTIVE;

    let rounding = egui::Rounding::same(RADIUS);
    let w = &mut v.widgets;

    // Non-interactive: panels, labels, separators.
    w.noninteractive.bg_fill = PANEL;
    w.noninteractive.weak_bg_fill = PANEL;
    w.noninteractive.bg_stroke = Stroke::new(BORDER_W, BORDER);
    w.noninteractive.fg_stroke = Stroke::new(1.0, TEXT);
    w.noninteractive.rounding = rounding;

    // Inactive: resting buttons & inputs.
    w.inactive.bg_fill = SURFACE;
    w.inactive.weak_bg_fill = SURFACE;
    w.inactive.bg_stroke = Stroke::new(BORDER_W, BORDER);
    w.inactive.fg_stroke = Stroke::new(1.0, TEXT);
    w.inactive.rounding = rounding;
    w.inactive.expansion = 0.0;

    // Hovered: subtle lift, accent outline.
    w.hovered.bg_fill = BG;
    w.hovered.weak_bg_fill = BG;
    w.hovered.bg_stroke = Stroke::new(BORDER_W, ACCENT);
    w.hovered.fg_stroke = Stroke::new(1.0, TEXT);
    w.hovered.rounding = rounding;
    w.hovered.expansion = 0.0;

    // Active (pressed) & open (menus): accent tint.
    w.active.bg_fill = ACCENT_WEAK;
    w.active.weak_bg_fill = ACCENT_WEAK;
    w.active.bg_stroke = Stroke::new(BORDER_W, ACCENT_ACTIVE);
    w.active.fg_stroke = Stroke::new(1.0, ACCENT_ACTIVE);
    w.active.rounding = rounding;
    w.active.expansion = 0.0;

    w.open = w.active;

    style.visuals = v;

    // Dense spacing.
    style.spacing.item_spacing = egui::vec2(space::MD, space::SM);
    style.spacing.button_padding = egui::vec2(space::MD, space::XS + 1.0);
    style.spacing.window_margin = egui::Margin::same(space::MD);
    style.spacing.menu_margin = egui::Margin::same(space::SM);
    style.spacing.interact_size.y = CONTROL_H;

    // Type scale.
    style.text_styles = [
        (TextStyle::Heading, FontId::new(text::HEADING, FontFamily::Proportional)),
        (TextStyle::Body, FontId::new(text::BODY, FontFamily::Proportional)),
        (TextStyle::Button, FontId::new(text::BODY, FontFamily::Proportional)),
        (TextStyle::Small, FontId::new(text::SMALL, FontFamily::Proportional)),
        (TextStyle::Monospace, FontId::new(text::MONO, FontFamily::Monospace)),
    ]
    .into();

    ctx.set_style(style);
}

/// Component helpers for cases egui's themed defaults don't cover.
/// Because egui is immediate-mode, "components" are just `Ui` methods.
pub trait UiExt {
    /// Solid accent call-to-action button.
    fn primary_button(&mut self, text: impl Into<String>) -> egui::Response;
    /// Secondary text (metadata).
    fn muted_label(&mut self, text: impl Into<String>) -> egui::Response;
    /// Tertiary small text (hints, captions).
    fn faint_label(&mut self, text: impl Into<String>) -> egui::Response;
    /// Faint monospace text (counters, fps).
    fn mono_faint(&mut self, text: impl Into<String>) -> egui::Response;
}

impl UiExt for egui::Ui {
    fn primary_button(&mut self, text: impl Into<String>) -> egui::Response {
        let label = egui::RichText::new(text).color(Color32::WHITE);
        let fill = if self.ui_contains_pointer() { ACCENT_HOVER } else { ACCENT };
        self.add(egui::Button::new(label).fill(fill).stroke(egui::Stroke::NONE))
    }

    fn muted_label(&mut self, text: impl Into<String>) -> egui::Response {
        self.label(egui::RichText::new(text).color(TEXT_MUTED))
    }

    fn faint_label(&mut self, text: impl Into<String>) -> egui::Response {
        self.label(egui::RichText::new(text).color(TEXT_FAINT).small())
    }

    fn mono_faint(&mut self, text: impl Into<String>) -> egui::Response {
        self.label(
            egui::RichText::new(text)
                .monospace()
                .size(text::SMALL)
                .color(TEXT_FAINT),
        )
    }
}

// ── Instrument widgets ───────────────────────────────────────────────────────
// The processing panels are dressed as lab-instrument "modules": a status LED per
// stage, tick-marked sliders with a monospace meter readout, and segmented
// switches for discrete choices.  All monochrome-teal; identity comes from the
// per-stage glyph in the header, not colour.

/// A processing stage's live state, surfaced as a header LED.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum StageStatus {
    /// Inert — the stage isn't changing the signal.
    Off,
    /// Active — the stage is shaping the signal.
    On,
    /// A background pass is in flight (ASR cleaning / bad-channel detection).
    Busy,
}

impl StageStatus {
    /// The LED colour for this state.
    pub fn color(self) -> Color32 {
        match self {
            StageStatus::Off  => LED_OFF,
            StageStatus::On   => ACCENT,
            StageStatus::Busy => WARN,
        }
    }
}

/// Paint a stage status LED (a small dot with a soft glow when lit) at the
/// current cursor; used in module headers.
pub fn stage_led(ui: &mut egui::Ui, status: StageStatus) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(12.0, 12.0), egui::Sense::hover());
    let c = rect.center();
    let col = status.color();
    let p = ui.painter();
    if status != StageStatus::Off {
        p.circle_filled(c, 5.5, col.gamma_multiply(0.30)); // glow halo
    }
    p.circle_filled(c, 3.2, col);
    p.circle_stroke(c, 3.2, egui::Stroke::new(1.0, col.gamma_multiply(0.6)));
    resp
}

/// Fraction [0,1] of `value` within `range` (clamped, guards a zero span).
fn slider_frac(value: f64, range: &std::ops::RangeInclusive<f64>) -> f32 {
    let (lo, hi) = (*range.start(), *range.end());
    if hi <= lo { return 0.0; }
    (((value - lo) / (hi - lo)).clamp(0.0, 1.0)) as f32
}

/// Value at fraction `t` (clamped) within `range`.
fn slider_value(t: f32, range: &std::ops::RangeInclusive<f64>) -> f64 {
    let (lo, hi) = (*range.start(), *range.end());
    lo + (t.clamp(0.0, 1.0) as f64) * (hi - lo)
}

/// Caption column width shared by all instrument rows, so labels + tracks align.
pub const CAP_W: f32 = 78.0;

/// The tick-marked track + accent fill + knob.  Click/drag sets the value; returns
/// the response so the caller can commit on release.
fn slider_track(ui: &mut egui::Ui, value: &mut f64, range: &std::ops::RangeInclusive<f64>) -> egui::Response {
    let w = ui.available_width().max(48.0);
    let (rect, mut resp) = ui.allocate_exact_size(egui::vec2(w, CONTROL_H), egui::Sense::click_and_drag());

    if let Some(pos) = resp.interact_pointer_pos() {
        let t = ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0);
        let nv = slider_value(t, range);
        if (nv - *value).abs() > f64::EPSILON { *value = nv; resp.mark_changed(); }
    }

    let p = ui.painter();
    let mid = rect.center().y;
    let round = egui::Rounding::same(2.0);
    let track = egui::Rect::from_min_max(egui::pos2(rect.left(), mid - 2.0), egui::pos2(rect.right(), mid + 2.0));
    p.rect_filled(track, round, SURFACE);
    p.rect_stroke(track, round, egui::Stroke::new(BORDER_W, BORDER));

    // Evenly-spaced ticks along the track.
    const TICKS: usize = 8;
    for i in 0..=TICKS {
        let x = rect.left() + rect.width() * (i as f32 / TICKS as f32);
        p.line_segment([egui::pos2(x, mid - 3.0), egui::pos2(x, mid + 3.0)], egui::Stroke::new(1.0, BORDER_STRONG));
    }

    // Accent fill up to the knob.
    let t = slider_frac(*value, range);
    let hx = rect.left() + rect.width() * t;
    let fill = egui::Rect::from_min_max(egui::pos2(rect.left(), mid - 2.0), egui::pos2(hx, mid + 2.0));
    p.rect_filled(fill, round, ACCENT.gamma_multiply(0.45));

    let knob = egui::pos2(hx, mid);
    let ring = if resp.hovered() || resp.dragged() { ACCENT_HOVER } else { ACCENT };
    p.circle_filled(knob, 5.5, SURFACE);
    p.circle_stroke(knob, 5.5, egui::Stroke::new(2.0, ring));
    resp
}

/// A full instrument row: `caption`, a tick slider, and a monospace "meter"
/// readout that doubles as a `DragValue` for exact entry.  Mutates `value` in
/// place; returns `true` when the edit should be committed (drag released / value
/// typed / track clicked) — matching the panels' commit-on-release idiom.
pub fn tick_slider(
    ui:      &mut egui::Ui,
    caption: &str,
    value:   &mut f64,
    range:   std::ops::RangeInclusive<f64>,
    speed:   f64,
    unit:    &str,
) -> bool {
    let mut committed = false;
    ui.horizontal(|ui| {
        ui.add_sized(
            [CAP_W, CONTROL_H],
            egui::Label::new(egui::RichText::new(caption).color(TEXT_MUTED).size(text::BODY)).truncate(),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            // Monospace meter readout on the right, editable as a DragValue.
            let dv = ui.scope(|ui| {
                ui.style_mut().override_text_style = Some(egui::TextStyle::Monospace);
                ui.add(
                    egui::DragValue::new(value)
                        .range(range.clone())
                        .speed(speed)
                        .suffix(unit),
                )
            }).inner;
            committed |= dv.drag_stopped() || dv.lost_focus();
            // The slider fills the space between caption and readout.
            let s = slider_track(ui, value, &range);
            committed |= s.drag_stopped() || s.clicked();
        });
    });
    committed
}

/// A segmented switch: adjacent buttons, one selected.  Returns the clicked index
/// (if any) this frame.  Used for discrete choices (filter order, montage mode).
pub fn segmented(ui: &mut egui::Ui, labels: &[&str], selected: usize) -> Option<usize> {
    let mut clicked = None;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 0.0;
        for (i, &lbl) in labels.iter().enumerate() {
            let sel = i == selected;
            let text = egui::RichText::new(lbl)
                .color(if sel { ACCENT_ACTIVE } else { TEXT_MUTED });
            let fill = if sel { ACCENT_WEAK } else { SURFACE };
            let stroke = egui::Stroke::new(BORDER_W, if sel { ACCENT } else { BORDER });
            let btn = egui::Button::new(text)
                .fill(fill)
                .stroke(stroke)
                .rounding(0.0)
                .min_size(egui::vec2(0.0, CONTROL_H - 2.0));
            if ui.add(btn).clicked() { clicked = Some(i); }
        }
    });
    clicked
}

#[cfg(test)]
mod tests {
    use super::{slider_frac, slider_value};

    #[test]
    fn frac_maps_endpoints_and_midpoint() {
        let r = 0.0..=40.0;
        assert_eq!(slider_frac(0.0, &r), 0.0);
        assert_eq!(slider_frac(40.0, &r), 1.0);
        assert_eq!(slider_frac(20.0, &r), 0.5);
    }

    #[test]
    fn frac_clamps_out_of_range() {
        let r = 1.0..=10.0;
        assert_eq!(slider_frac(-5.0, &r), 0.0);
        assert_eq!(slider_frac(99.0, &r), 1.0);
    }

    #[test]
    fn frac_handles_zero_span() {
        let r = 5.0..=5.0;
        assert_eq!(slider_frac(5.0, &r), 0.0); // no NaN / div-by-zero
    }

    #[test]
    fn value_is_inverse_of_frac() {
        // frac is f32 (pixel math), so the round-trip is exact only to f32 precision.
        let r = 3.0..=50.0;
        for &v in &[3.0, 10.0, 26.5, 50.0] {
            let round_tripped = slider_value(slider_frac(v, &r), &r);
            assert!((round_tripped - v).abs() < 1e-3, "{v} -> {round_tripped}");
        }
    }

    #[test]
    fn value_clamps_fraction() {
        let r = 0.0..=100.0;
        assert_eq!(slider_value(-1.0, &r), 0.0);
        assert_eq!(slider_value(2.0, &r), 100.0);
    }
}
