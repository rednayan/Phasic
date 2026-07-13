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

// ── Plot / signal tokens ─────────────────────────────────────────────────────
// Kept beside the chrome tokens so waveforms stay visually coherent with the UI.
/// Signal trace color.
pub const TRACE: Color32 = ACCENT;
/// ASR-cleaned trace color — a warm gold in the same jewel-tone family as the teal
/// accent, drawn on top of the dimmed original so the cleaned signal reads as the
/// emphasised layer.
pub const ASR_CLEAN: Color32 = Color32::from_rgb(0xE3, 0xB3, 0x41);
/// Dimmed "original" ghost trace drawn under the ASR-cleaned trace for comparison —
/// the signal's own accent (teal) at ~70% opacity (premultiplied: ACCENT × α), so
/// the original keeps its identity but sits subordinate to the cleaned trace.
pub const GHOST: Color32 = Color32::from_rgba_premultiplied(0x09, 0x68, 0x5F, 0xB3);
/// Translucent band marking the ASR calibration window (the clean reference segment
/// the model was learned from), drawn behind the traces.
pub const CALIB_BAND: Color32 = Color32::from_rgba_premultiplied(0x1A, 0x1C, 0x20, 0x1C);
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
/// Hover crosshair cursor (translucent).
pub const CURSOR: Color32 = Color32::from_rgba_premultiplied(42, 42, 42, 180);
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
