//! Central UI theme — the single source of truth for colors, spacing, and type.
//!
//! Mood: technical/dense.  Two grounds — **Bench** (warm light) and **Console**
//! (cool dark) — sharing one three-role colour vocabulary:
//!
//!   * **structure** — chrome & hierarchy (primary action, active tab, selected
//!     row, section rules).  Navy on Bench, pale steel on Console — same hue
//!     family, opposite ends of the ramp.  It *inverts* between grounds, it does
//!     not dim.  Exposed as the `accent*` tokens, which is what call sites already
//!     name it.
//!   * **data** — the signal.  Teal.  Traces only.  Exposed as `trace*`.
//!   * **attention** — "something happened": playhead, calibration edge, stim /
//!     alarm.  Amber.  Exposed as `warn` / `sweep_head` / `asr_clean` / `calib_*`.
//!
//! The rule that matters: **data and chrome never share a hue** — teal is data and
//! nothing else, navy/steel is chrome and nothing else.
//!
//! Four layers:
//!   1. **[`Palette`]** — one flat struct of `Color32`s; two `const` instances
//!      ([`BENCH`], [`CONSOLE`]).
//!   2. **Token accessors** (the free fns below, `bg()`, `accent()`, `trace()`,
//!      …) — read the *active* palette.  Call sites name these, never raw hex.
//!   3. **[`apply`]** — pushes the active palette into `egui::Style`; call it at
//!      startup **and** whenever the ground changes (it swaps at runtime, no
//!      restart).
//!   4. **[`UiExt`]** — thin component helpers for cases defaults don't cover.
//!
//! To retheme, edit [`BENCH`] / [`CONSOLE`].  To restyle a default widget
//! globally, edit `apply`.  Avoid hardcoding a `Color32` anywhere else.
#![allow(dead_code)]

use eframe::egui::{self, Color32};
use std::sync::atomic::{AtomicU8, Ordering};

/// The full set of semantic colour tokens for one ground.  All `Color32`, so a
/// `Palette` is `Copy` and both instances are `const`.  Field names are the token
/// names call sites use (via the accessor fns of the same name).
#[derive(Clone, Copy)]
pub struct Palette {
    // ── Surfaces & text ──
    /// App window background / faintest surface.
    pub bg: Color32,
    /// Side/top panels (toolbar, label gutter).
    pub panel: Color32,
    /// The plot canvas — the extreme surface (lightest on Bench, darkest on
    /// Console), where data gets maximum headroom.
    pub surface: Color32,
    /// Strip behind the time axis, just off the canvas.
    pub axis_bg: Color32,
    /// Resting fill of an interactive control (button/input) — a raised step.
    pub control: Color32,
    /// A control's fill on hover.
    pub control_hover: Color32,
    /// Default hairline borders / separators.
    pub border: Color32,
    /// Heavier borders for emphasis.
    pub border_strong: Color32,
    /// Primary text.
    pub text_primary: Color32,
    /// Secondary text (metadata, captions).
    pub text_muted: Color32,
    /// Tertiary text (units, fps, hints).
    pub text_faint: Color32,

    // ── Structure role (chrome accent — navy on Bench, steel on Console) ──
    pub accent: Color32,
    pub accent_hover: Color32,
    pub accent_active: Color32,
    pub accent_disabled: Color32,
    /// Faint structure tint for selection / active-row fills.
    pub accent_weak: Color32,
    /// Text/icon colour that sits legibly *on* a filled `accent` surface
    /// (white on navy for Bench, near-black on steel for Console).
    pub on_accent: Color32,

    // ── Status ──
    pub error: Color32,
    pub success: Color32,
    /// Attention amber (also the "busy" LED and the live-readout warning tint).
    pub warn: Color32,
    /// A stage status LED that reads "off" — a neutral grey dot (no glow).
    pub led_off: Color32,

    // ── Data role (traces) ──
    /// Signal trace colour.
    pub trace: Color32,
    /// Per-axis trace colours for a multi-modal document (IMU and friends).  X/Y/Z
    /// follow the near-universal red/green/blue convention, muted into the palette;
    /// W (a quaternion's scalar) takes the data colour.  Used **only** when a
    /// document holds several channel groups — a plain EEG file keeps [`trace`].
    pub trace_x: Color32,
    pub trace_y: Color32,
    pub trace_z: Color32,
    pub trace_w: Color32,
    /// A channel-group boundary (accel → gyro → mag → orientation).
    pub group_rule: Color32,
    /// The group's name + scale, drawn in the label gutter atop its block.
    pub group_label: Color32,

    // ── ASR / live overlays (attention family) ──
    /// ASR-cleaned trace colour — warm amber, drawn atop the dimmed original.
    pub asr_clean: Color32,
    /// Dimmed "original" ghost trace under the ASR-cleaned trace — the data colour
    /// at ~38% opacity, clearly subordinate.
    pub ghost: Color32,
    /// Translucent band marking the ASR calibration window, behind the traces.
    pub calib_band: Color32,
    /// The band while a **live** calibration is actively recording — an amber
    /// "recording" tint, far more prominent.
    pub calib_band_active: Color32,
    /// Leading-edge line + label for the active calibration band.
    pub calib_edge: Color32,
    /// Live sweep write head — the oscilloscope cursor at the newest sample.  In
    /// the attention amber (tracks the *data*), deliberately unlike [`cursor`]
    /// (grey, tracks the *pointer*) and not red (reserved for annotation markers).
    pub sweep_head: Color32,
    /// Soft leading glow behind the sweep head.
    pub sweep_glow: Color32,

    // ── Plot furniture (derived from the ground, never near trace contrast) ──
    /// Vertical time gridlines.
    pub grid: Color32,
    /// Per-channel zero baseline.
    pub baseline: Color32,
    /// Inter-channel separator lines.
    pub separator: Color32,
    /// Axis tick marks.
    pub tick: Color32,
    /// Axis tick labels.
    pub tick_label: Color32,
    /// Axis unit glyph ("s").
    pub unit_label: Color32,
    /// Hover crosshair cursor (translucent) — follows the *pointer*.
    pub cursor: Color32,
    /// Annotation / event markers drawn on the plot (red — the "bad" hue, kept
    /// distinct from the amber playhead so both read on a live plot at once).
    pub annotation: Color32,
    /// Translucent fill for ranged (duration > 0) annotation spans.
    pub annotation_fill: Color32,
    /// Crop boundary lines (the kept range's edges).
    pub crop_edge: Color32,
    /// Translucent dim over the regions a crop would cut.
    pub crop_dim: Color32,

    // ── Scrollbars ──
    pub scroll_track: Color32,
    pub scroll_thumb: Color32,
    /// Thumb lights up in `structure` on hover/drag.
    pub scroll_thumb_hover: Color32,
    pub scroll_thumb_disabled: Color32,

    /// Qualitative series colours — for a *categorical* track where each class needs to be
    /// told apart from its neighbours (a hypnogram's sleep stages, a model's classes).
    /// Every other colour here is semantic; these carry no meaning beyond "different".
    ///
    /// Six hues, ordered so adjacent entries stay distinguishable, and kept at similar
    /// lightness within a ground so no class looks more important than another.  Read
    /// through [`categorical`], which wraps for indices past the end.
    pub cat_0: Color32,
    pub cat_1: Color32,
    pub cat_2: Color32,
    pub cat_3: Color32,
    pub cat_4: Color32,
    pub cat_5: Color32,
}

impl Palette {
    /// Every colour token as `(name, value)` — the names are the field names, which are the
    /// token names call sites already use.
    ///
    /// Exists so the web build can *generate* its CSS custom properties from this file rather
    /// than transcribe them (`cargo run --example theme_css`).  A hand-copied palette drifts
    /// silently, and is only visibly wrong to someone with both surfaces open at once.
    ///
    /// **The destructuring below is load-bearing, not style.**  It is exhaustive, so adding a
    /// field to `Palette` fails to compile here until the token is listed — which is what
    /// keeps the generated stylesheet from falling behind this struct.
    pub fn tokens(&self) -> Vec<(&'static str, Color32)> {
        let Palette {
            bg, panel, surface, axis_bg, control, control_hover, border, border_strong,
            text_primary, text_muted, text_faint,
            accent, accent_hover, accent_active, accent_disabled, accent_weak, on_accent,
            error, success, warn, led_off,
            trace, trace_x, trace_y, trace_z, trace_w, group_rule, group_label,
            asr_clean, ghost, calib_band, calib_band_active, calib_edge, sweep_head, sweep_glow,
            grid, baseline, separator, tick, tick_label, unit_label, cursor,
            annotation, annotation_fill, crop_edge, crop_dim,
            scroll_track, scroll_thumb, scroll_thumb_hover, scroll_thumb_disabled,
            cat_0, cat_1, cat_2, cat_3, cat_4, cat_5,
        } = *self;
        vec![
            ("bg", bg), ("panel", panel), ("surface", surface), ("axis-bg", axis_bg),
            ("control", control), ("control-hover", control_hover),
            ("border", border), ("border-strong", border_strong),
            ("text-primary", text_primary), ("text-muted", text_muted), ("text-faint", text_faint),
            ("accent", accent), ("accent-hover", accent_hover), ("accent-active", accent_active),
            ("accent-disabled", accent_disabled), ("accent-weak", accent_weak),
            ("on-accent", on_accent),
            ("error", error), ("success", success), ("warn", warn), ("led-off", led_off),
            ("trace", trace), ("trace-x", trace_x), ("trace-y", trace_y), ("trace-z", trace_z),
            ("trace-w", trace_w), ("group-rule", group_rule), ("group-label", group_label),
            ("asr-clean", asr_clean), ("ghost", ghost), ("calib-band", calib_band),
            ("calib-band-active", calib_band_active), ("calib-edge", calib_edge),
            ("sweep-head", sweep_head), ("sweep-glow", sweep_glow),
            ("grid", grid), ("baseline", baseline), ("separator", separator),
            ("tick", tick), ("tick-label", tick_label), ("unit-label", unit_label),
            ("cursor", cursor), ("annotation", annotation), ("annotation-fill", annotation_fill),
            ("crop-edge", crop_edge), ("crop-dim", crop_dim),
            ("scroll-track", scroll_track), ("scroll-thumb", scroll_thumb),
            ("scroll-thumb-hover", scroll_thumb_hover),
            ("scroll-thumb-disabled", scroll_thumb_disabled),
            ("cat-0", cat_0), ("cat-1", cat_1), ("cat-2", cat_2),
            ("cat-3", cat_3), ("cat-4", cat_4), ("cat-5", cat_5),
        ]
    }
}

/// **Bench** — the warm-light ground (default).  Optimised for figure export and
/// a bright room.  Structure is navy; data is a deep teal; attention is amber.
pub const BENCH: Palette = Palette {
    bg:            Color32::from_rgb(0xF3, 0xF1, 0xEA),
    panel:         Color32::from_rgb(0xFA, 0xF9, 0xF6),
    surface:       Color32::from_rgb(0xFC, 0xFB, 0xF7),
    axis_bg:       Color32::from_rgb(0xF3, 0xF1, 0xEA),
    control:       Color32::from_rgb(0xFC, 0xFB, 0xF7),
    control_hover: Color32::from_rgb(0xEF, 0xEC, 0xE3),
    border:        Color32::from_rgb(0xDF, 0xDA, 0xCE),
    border_strong: Color32::from_rgb(0xC9, 0xC2, 0xB2),
    text_primary:  Color32::from_rgb(0x23, 0x22, 0x1E),
    text_muted:    Color32::from_rgb(0x5E, 0x5A, 0x51),
    text_faint:    Color32::from_rgb(0x8C, 0x88, 0x79),

    accent:          Color32::from_rgb(0x1B, 0x3A, 0x4B),
    accent_hover:    Color32::from_rgb(0x23, 0x4A, 0x5E),
    accent_active:   Color32::from_rgb(0x12, 0x30, 0x3E),
    accent_disabled: Color32::from_rgb(0xA9, 0xBA, 0xC2),
    accent_weak:     Color32::from_rgb(0xDC, 0xE6, 0xEA),
    on_accent:       Color32::from_rgb(0xFC, 0xFB, 0xF7),

    error:   Color32::from_rgb(0xB4, 0x43, 0x2F),
    success: Color32::from_rgb(0x2E, 0x80, 0x5C),
    warn:    Color32::from_rgb(0xC0, 0x7C, 0x34),
    led_off: Color32::from_rgb(0xB7, 0xB0, 0xA0),

    trace:       Color32::from_rgb(0x0E, 0x8A, 0x70),
    trace_x:     Color32::from_rgb(0xC0, 0x4B, 0x4B),
    trace_y:     Color32::from_rgb(0x4C, 0x9A, 0x51),
    trace_z:     Color32::from_rgb(0x3D, 0x77, 0xC2),
    trace_w:     Color32::from_rgb(0x0E, 0x8A, 0x70),
    group_rule:  Color32::from_rgb(0x8A, 0x84, 0x74),
    group_label: Color32::from_rgb(0x5E, 0x5A, 0x51),

    asr_clean:         Color32::from_rgb(0xC0, 0x7C, 0x34),
    ghost:             Color32::from_rgba_premultiplied(0x05, 0x34, 0x2B, 0x61),
    calib_band:        Color32::from_rgba_premultiplied(0x1A, 0x1C, 0x20, 0x1C),
    calib_band_active: Color32::from_rgba_premultiplied(0x3A, 0x2B, 0x0C, 0x50),
    calib_edge:        Color32::from_rgb(0xC0, 0x7C, 0x34),
    sweep_head:        Color32::from_rgb(0xC0, 0x7C, 0x34),
    sweep_glow:        Color32::from_rgba_premultiplied(0x38, 0x2C, 0x10, 0x38),

    grid:            Color32::from_rgb(0xEA, 0xE6, 0xDC),
    baseline:        Color32::from_rgb(0xDA, 0xD5, 0xC8),
    separator:       Color32::from_rgb(0xC4, 0xBD, 0xAD),
    tick:            Color32::from_rgb(0xB0, 0xAA, 0x9B),
    tick_label:      Color32::from_rgb(0x5E, 0x5A, 0x51),
    unit_label:      Color32::from_rgb(0x8C, 0x88, 0x79),
    cursor:          Color32::from_rgba_premultiplied(42, 42, 42, 180),
    annotation:      Color32::from_rgb(0xB4, 0x43, 0x2F),
    annotation_fill: Color32::from_rgba_premultiplied(0x2E, 0x0C, 0x08, 0x1E),
    crop_edge:       Color32::from_rgb(0x12, 0x30, 0x3E),
    crop_dim:        Color32::from_rgba_premultiplied(0x10, 0x12, 0x14, 0x66),

    scroll_track:          Color32::from_rgb(0xEC, 0xE9, 0xE1),
    scroll_thumb:          Color32::from_rgb(0xC9, 0xC2, 0xB2),
    scroll_thumb_hover:    Color32::from_rgb(0x1B, 0x3A, 0x4B),
    scroll_thumb_disabled: Color32::from_rgb(0xDD, 0xD9, 0xCF),

    // Qualitative series — muted, ink-like on the warm ground, so a dense track reads as
    // a chart rather than a set of highlighter stripes.
    cat_0: Color32::from_rgb(0x2E, 0x5E, 0x77),   // deep teal-blue
    cat_1: Color32::from_rgb(0xB5, 0x7A, 0x2E),   // ochre
    cat_2: Color32::from_rgb(0x5B, 0x7A, 0x3A),   // olive
    cat_3: Color32::from_rgb(0x8E, 0x44, 0x5B),   // maroon
    cat_4: Color32::from_rgb(0x55, 0x4A, 0x82),   // indigo
    cat_5: Color32::from_rgb(0x2F, 0x7D, 0x76),   // pine
};

/// **Console** — the cool-dark ground.  Optimised for a long session in a dim
/// room.  Structure inverts to pale steel; data brightens to a light teal;
/// attention stays amber.
pub const CONSOLE: Palette = Palette {
    bg:            Color32::from_rgb(0x12, 0x17, 0x1B),
    panel:         Color32::from_rgb(0x17, 0x1D, 0x22),
    surface:       Color32::from_rgb(0x0D, 0x12, 0x16),
    axis_bg:       Color32::from_rgb(0x12, 0x17, 0x1B),
    control:       Color32::from_rgb(0x1E, 0x26, 0x2C),
    control_hover: Color32::from_rgb(0x26, 0x2F, 0x36),
    border:        Color32::from_rgb(0x2A, 0x33, 0x3A),
    border_strong: Color32::from_rgb(0x3B, 0x45, 0x4D),
    text_primary:  Color32::from_rgb(0xE3, 0xEB, 0xEF),
    text_muted:    Color32::from_rgb(0x93, 0xA6, 0xB0),
    text_faint:    Color32::from_rgb(0x6A, 0x7C, 0x86),

    accent:          Color32::from_rgb(0x7F, 0xB2, 0xC9),
    accent_hover:    Color32::from_rgb(0x96, 0xC3, 0xD7),
    accent_active:   Color32::from_rgb(0xB0, 0xD6, 0xE6),
    accent_disabled: Color32::from_rgb(0x4A, 0x60, 0x6C),
    accent_weak:     Color32::from_rgb(0x21, 0x32, 0x3C),
    on_accent:       Color32::from_rgb(0x0D, 0x12, 0x16),

    error:   Color32::from_rgb(0xE0, 0x76, 0x5A),
    success: Color32::from_rgb(0x4F, 0xC7, 0x9A),
    warn:    Color32::from_rgb(0xE0, 0xA4, 0x58),
    led_off: Color32::from_rgb(0x4A, 0x58, 0x60),

    trace:       Color32::from_rgb(0x3F, 0xD1, 0xB0),
    trace_x:     Color32::from_rgb(0xD6, 0x6B, 0x6B),
    trace_y:     Color32::from_rgb(0x6B, 0xC0, 0x72),
    trace_z:     Color32::from_rgb(0x6B, 0x9F, 0xD8),
    trace_w:     Color32::from_rgb(0x3F, 0xD1, 0xB0),
    group_rule:  Color32::from_rgb(0x56, 0x66, 0x72),
    group_label: Color32::from_rgb(0x93, 0xA6, 0xB0),

    asr_clean:         Color32::from_rgb(0xE0, 0xA4, 0x58),
    ghost:             Color32::from_rgba_premultiplied(0x18, 0x4F, 0x43, 0x61),
    calib_band:        Color32::from_rgba_premultiplied(0x1E, 0x27, 0x2D, 0x40),
    calib_band_active: Color32::from_rgba_premultiplied(0x4A, 0x37, 0x12, 0x60),
    calib_edge:        Color32::from_rgb(0xE0, 0xA4, 0x58),
    sweep_head:        Color32::from_rgb(0xE0, 0xA4, 0x58),
    sweep_glow:        Color32::from_rgba_premultiplied(0x4A, 0x38, 0x14, 0x40),

    grid:            Color32::from_rgb(0x1A, 0x21, 0x27),
    baseline:        Color32::from_rgb(0x24, 0x2E, 0x35),
    separator:       Color32::from_rgb(0x35, 0x40, 0x4A),
    tick:            Color32::from_rgb(0x46, 0x52, 0x5B),
    tick_label:      Color32::from_rgb(0x93, 0xA6, 0xB0),
    unit_label:      Color32::from_rgb(0x6A, 0x7C, 0x86),
    cursor:          Color32::from_rgba_premultiplied(140, 143, 147, 170),
    annotation:      Color32::from_rgb(0xE0, 0x76, 0x5A),
    annotation_fill: Color32::from_rgba_premultiplied(0x3A, 0x14, 0x0E, 0x24),
    crop_edge:       Color32::from_rgb(0xB0, 0xD6, 0xE6),
    crop_dim:        Color32::from_rgba_premultiplied(0x00, 0x00, 0x00, 0x70),

    scroll_track:          Color32::from_rgb(0x1A, 0x21, 0x27),
    scroll_thumb:          Color32::from_rgb(0x3B, 0x45, 0x4D),
    scroll_thumb_hover:    Color32::from_rgb(0x7F, 0xB2, 0xC9),
    scroll_thumb_disabled: Color32::from_rgb(0x23, 0x2B, 0x31),

    // Same six hues lifted for the dark ground — brighter and slightly desaturated so they
    // sit on `surface` without glowing.
    cat_0: Color32::from_rgb(0x6E, 0xA8, 0xC7),   // deep teal-blue
    cat_1: Color32::from_rgb(0xE0, 0xA4, 0x58),   // ochre
    cat_2: Color32::from_rgb(0x9C, 0xC2, 0x60),   // olive
    cat_3: Color32::from_rgb(0xD8, 0x7E, 0x99),   // maroon
    cat_4: Color32::from_rgb(0x9E, 0x92, 0xD4),   // indigo
    cat_5: Color32::from_rgb(0x5F, 0xC0, 0xB4),   // pine
};

// ── Active palette ───────────────────────────────────────────────────────────
// A single lock-free byte selects the ground.  Painting is main-thread, but a
// plain atomic keeps the accessors `Sync` for free and costs nothing to read.
static ACTIVE: AtomicU8 = AtomicU8::new(0); // 0 = Bench, 1 = Console

/// Select the ground.  Cheap; call from [`apply`] (which also rebuilds `Style`).
pub fn set_palette(dark: bool) { ACTIVE.store(dark as u8, Ordering::Relaxed); }

/// The user's theme preference.  `Auto` follows the OS; `Light`/`Dark` pin a
/// ground.  Persisted as a short key so it survives restarts.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub enum ThemeMode {
    /// Follow the operating system's light/dark preference.
    #[default]
    Auto,
    /// Bench (warm light), regardless of the OS.
    Light,
    /// Console (cool dark), regardless of the OS.
    Dark,
}

impl ThemeMode {
    /// Stable string for persistence.
    pub fn as_key(self) -> &'static str {
        match self { ThemeMode::Auto => "auto", ThemeMode::Light => "light", ThemeMode::Dark => "dark" }
    }
    /// Parse a persisted key (unknown → `Auto`).
    pub fn from_key(s: &str) -> Self {
        match s { "light" => ThemeMode::Light, "dark" => ThemeMode::Dark, _ => ThemeMode::Auto }
    }
    /// The next mode in the Auto → Light → Dark → Auto cycle (for a toggle button).
    pub fn next(self) -> Self {
        match self { ThemeMode::Auto => ThemeMode::Light, ThemeMode::Light => ThemeMode::Dark, ThemeMode::Dark => ThemeMode::Auto }
    }
    /// Human label for tooltips / menus.
    pub fn label(self) -> &'static str {
        match self { ThemeMode::Auto => "Auto", ThemeMode::Light => "Light", ThemeMode::Dark => "Dark" }
    }
    /// Resolve to a concrete ground — consulting the OS preference for `Auto`.
    pub fn is_dark(self, ctx: &egui::Context) -> bool {
        match self {
            ThemeMode::Light => false,
            ThemeMode::Dark => true,
            ThemeMode::Auto => ctx.input(|i| i.raw.system_theme) == Some(egui::Theme::Dark),
        }
    }
}

/// `true` when the active ground is Console (dark).
pub fn is_dark() -> bool { ACTIVE.load(Ordering::Relaxed) == 1 }

/// The active palette — swaps at runtime with [`set_palette`].
#[inline]
pub fn palette() -> &'static Palette {
    if ACTIVE.load(Ordering::Relaxed) == 1 { &CONSOLE } else { &BENCH }
}

/// Emit one accessor fn per token, reading the active palette.  Fn name == field
/// name, so call sites read `theme::accent()`, `theme::trace()`, and so on.
macro_rules! tokens {
    ($($name:ident),+ $(,)?) => {
        $( #[inline] pub fn $name() -> Color32 { palette().$name } )+
    };
}
tokens!(
    bg, panel, surface, axis_bg, control, control_hover, border, border_strong,
    text_primary, text_muted, text_faint,
    accent, accent_hover, accent_active, accent_disabled, accent_weak, on_accent,
    error, success, warn, led_off,
    trace, trace_x, trace_y, trace_z, trace_w, group_rule, group_label,
    asr_clean, ghost, calib_band, calib_band_active, calib_edge, sweep_head, sweep_glow,
    grid, baseline, separator, tick, tick_label, unit_label, cursor,
    annotation, annotation_fill, crop_edge, crop_dim,
    scroll_track, scroll_thumb, scroll_thumb_hover, scroll_thumb_disabled,
    cat_0, cat_1, cat_2, cat_3, cat_4, cat_5,
);

/// The `i`-th qualitative series colour, wrapping past the last.  Use for anything keyed by
/// *class* rather than by meaning — a prediction track's stages, a legend's swatches.
///
/// Wrapping means two classes 6 apart share a colour; that is the honest failure mode for a
/// categorical scale, and a track with more than six classes should be showing a legend
/// anyway.
pub fn categorical(i: usize) -> Color32 {
    let p = palette();
    [p.cat_0, p.cat_1, p.cat_2, p.cat_3, p.cat_4, p.cat_5][i % 6]
}

// ── Spacing, sizing & permanent layout rules ─────────────────────────────────
//
// ## Phasic UI Layout & Spacing System (Permanent Rule)
//
// Every current and future UI element in Phasic MUST follow these layout rules
// (see also `docs/design/ui-layout-rules.md`):
//
// 1. **Spacing rhythm (`theme::space`)**: Never invent ad-hoc margins or pixel
//    offsets. Use the named scale (`XS`, `SM`, `GAP`, `MD`, `LG`, `XL`,
//    `PAD_X`, `PAD_Y`, `BAR_PAD_X`, `BAR_PAD_Y`).
// 2. **Uniform control geometry**: All bar controls (`Button`, `ComboBox`,
//    `menu_button`, `DragValue`, `TextEdit`, `theme::segmented`) share
//    `CONTROL_H` (26 px) and `RADIUS` (6 px). Binary/multi-option switches on
//    control bars MUST use `theme::segmented` / `theme::segmented_tips`, never
//    bare `ui.selectable_value` pairs.
// 3. **Framed pane control bars (`theme::pane_bar` / `pane_bar_wrapped`)**:
//    Every analysis pane and plot sub-bar renders its controls inside
//    `theme::pane_bar`, guaranteeing `BAR_PAD_X` (10 px) horizontal margin,
//    `BAR_PAD_Y` (6 px) vertical margin, and a full-width 1 px bottom border.
//    Never draw controls flush against tab borders or pane splitters.
// 4. **Centered bar dividers (`theme::bar_divider`)**: Separate control groups
//    on horizontal bars with `theme::bar_divider`, never raw `ui.separator()`.
// 5. **Framed cards (`theme::card` / `theme::pane_card`)**: Summary strips and
//    grouped sub-modules use `theme::card` (inside drawers) or `theme::pane_card`
//    (inside analysis panes, adding outer side and vertical clearance so cards
//    never touch pane borders or collide with plots).
// 6. **Uniform chips & pills (`theme::chip_toggle`, `chip_kv`, `chip_badge`)**:
//    All filter chips, preset chips, and data pills share `CHIP_H` (24 px),
//    `RADIUS_SM` (4 px), 1 px borders, and `space::GAP` (6 px) spacing.
// 7. **Uniform side-panel & drawer padding (`theme::drawer_body`)**: Every right
//    tool drawer and left inspector section keeps consistent outer breathing
//    room from panel borders; never use magic `- 10.0` width subtractions.
pub mod space {
    pub const XS: f32 = 2.0;
    pub const SM: f32 = 4.0;
    /// Standard row gap, chip gap, and compact vertical spacing.
    pub const GAP: f32 = 6.0;
    pub const MD: f32 = 8.0;
    pub const LG: f32 = 12.0;
    pub const XL: f32 = 16.0;
    /// Inner padding of a framed card or side-panel drawer body.
    pub const PAD_X: f32 = 10.0;
    pub const PAD_Y: f32 = 8.0;
    /// Inner padding of a pane control bar or toolbar strip.
    pub const BAR_PAD_X: f32 = 10.0;
    pub const BAR_PAD_Y: f32 = 6.0;
}
/// Corner radius — uniform across buttons, cards, and panels.  6 reads as
/// instrument; 12+ reads as consumer app.
pub const RADIUS: f32 = 6.0;
/// Corner radius for small inline elements — chips, pills, badges, swatches.
pub const RADIUS_SM: f32 = 4.0;
/// Hairline width — **structure**: borders, separators, gridlines, axes.
pub const BORDER_W: f32 = 1.0;
/// Width of a drawn **data** curve or an emphasised mark — a trace, a hypnogram trajectory,
/// a probability line, a marker's halo.
///
/// Two steps, not six.  Strokes had drifted to 1.2 / 1.3 / 1.4 / 1.5 for curves that are all
/// the same kind of thing; the differences were never chosen and read as noise.  What
/// separates one curve from another is colour, which the palette already handles.
pub const TRACE_W: f32 = 1.5;
/// Uniform height for all interactive bar controls (buttons, combos, segmented switches, fields).
pub const CONTROL_H: f32 = 26.0;
/// Uniform height for inline filter chips, preset pills, and data pills.
pub const CHIP_H: f32 = 24.0;

// ── Type sizes ───────────────────────────────────────────────────────────────
pub mod text {
    pub const HEADING: f32 = 16.0;
    pub const BODY: f32 = 14.5;
    /// Top toolbar — a touch larger than body for legibility.
    pub const TOOLBAR: f32 = 16.0;
    pub const SMALL: f32 = 12.5;
    /// The smallest legible label: uppercase section captions, per-tile units, chip
    /// counts.  Named because it was already in use as `SMALL - 1.0` across five files —
    /// a real step in the scale that simply had no name, which is how a scale stops being
    /// one.  Same value as [`UNIT`], different role.
    pub const MICRO: f32 = 11.5;
    /// A card's or module's lead line — one step above body, below a true heading.
    /// Previously spelled `BODY + 1.0`.
    pub const SUBHEAD: f32 = 15.0;
    pub const MONO: f32 = 13.5;
    /// In-plot channel labels.
    pub const CHANNEL: f32 = 15.0;
    /// Axis tick labels.
    pub const TICK: f32 = 12.5;
    /// Axis unit glyph.
    pub const UNIT: f32 = 11.5;
    /// On-plot annotation marker labels.
    pub const ANNOTATION: f32 = 15.0;
    /// On-canvas scale-bar value.
    pub const SCALE_BAR: f32 = 20.0;
    /// Centered empty-state / loading placeholder text.
    pub const PLACEHOLDER: f32 = 17.0;
}

/// The interface + numeric typefaces, embedded in the binary.
///
/// **To experiment with a different face:** drop a `.ttf`/`.otf` into
/// `assets/fonts/` and point the relevant const at it, then rebuild — that's the
/// whole swap.  `ab_glyph` (egui's rasteriser) reads TrueType/OpenType only, so
/// `.woff`/`.woff2` won't work; convert to `.ttf` first.
pub mod font {
    /// Proportional interface face — labels, buttons, headings.
    pub const UI: &[u8] = include_bytes!("../../assets/fonts/IBMPlexSans-Regular.ttf");
    /// Monospace / numeric face.  Its digits are tabular (fixed width), which is
    /// mandatory for live readouts — a value repainting at 60fps visibly shudders
    /// if digit widths differ.
    pub const MONO: &[u8] = include_bytes!("../../assets/fonts/IBMPlexMono-Regular.ttf");
}

/// A named font family readouts can pin to guarantee tabular figures, decoupled
/// from whatever the general [`FontFamily::Monospace`](egui::FontFamily::Monospace)
/// style becomes.  Request with `egui::FontFamily::Name(theme::NUM_FAMILY.into())`.
pub const NUM_FAMILY: &str = "num";

/// A [`FontId`](egui::FontId) in the numeric (Plex Mono, tabular) family, for
/// canvas-painted readouts — axis ticks, the scale bar, live counters.  Digits
/// are fixed-width so a value repainting at 60fps doesn't shudder.
#[inline]
pub fn num_font(size: f32) -> egui::FontId {
    egui::FontId::new(size, egui::FontFamily::Name(NUM_FAMILY.into()))
}

/// `RichText` extensions for widget-level (non-canvas) text.
pub trait RichTextExt {
    /// Render in the tabular numeric family (Plex Mono), keeping the current
    /// size/style — for live readouts built as `ui.label`s.
    fn num(self) -> Self;
}

impl RichTextExt for egui::RichText {
    fn num(self) -> Self { self.family(egui::FontFamily::Name(NUM_FAMILY.into())) }
}

/// Register the UI + numeric faces (plus Phosphor icon glyphs).  Call **once** at
/// startup — the atlas doesn't depend on the ground, so a theme toggle must not
/// rebuild it.
pub fn install_fonts(ctx: &egui::Context) {
    use egui::{FontData, FontFamily};

    let mut fonts = egui::FontDefinitions::default();
    // egui 0.29 takes `FontData` by value (the `Arc<FontData>` wrapping is 0.31+).
    fonts.font_data.insert("ui".to_owned(), FontData::from_static(font::UI));
    fonts.font_data.insert("mono".to_owned(), FontData::from_static(font::MONO));

    // Plex leads each stack; egui's bundled defaults stay on as fallback so
    // glyphs Plex lacks (emoji, exotic scripts) still render.
    fonts.families.entry(FontFamily::Proportional).or_default().insert(0, "ui".to_owned());
    fonts.families.entry(FontFamily::Monospace).or_default().insert(0, "mono".to_owned());
    // The explicit numeric family — Plex Mono, with the UI face as a fallback.
    fonts.families.insert(
        FontFamily::Name(NUM_FAMILY.into()),
        vec!["mono".to_owned(), "ui".to_owned()],
    );

    // Phosphor icon glyphs, appended as a fallback across the families.
    egui_phosphor::add_to_fonts(&mut fonts, egui_phosphor::Variant::Regular);
    ctx.set_fonts(fonts);
}

/// Push the active palette into `egui::Style`.  Call at startup **and** whenever
/// the ground changes: it first selects `dark`'s palette, then derives every
/// `Visuals` colour from the token accessors, so the swap is live (no restart).
pub fn apply(ctx: &egui::Context, dark: bool) {
    use egui::{FontFamily, FontId, Stroke, TextStyle};

    set_palette(dark);

    let mut style = (*ctx.style()).clone();
    let mut v = if dark { egui::Visuals::dark() } else { egui::Visuals::light() };
    v.dark_mode = dark;

    v.override_text_color = Some(text_primary());
    v.panel_fill = panel();
    v.window_fill = panel();
    v.extreme_bg_color = surface();
    v.faint_bg_color = bg();
    v.window_stroke = Stroke::new(BORDER_W, border());
    v.window_rounding = egui::Rounding::same(RADIUS);
    // Elevation is carried by surface steps alone — shadows smear against dense
    // traces and cost fill rate for nothing.
    v.window_shadow = egui::Shadow::NONE;
    v.popup_shadow = egui::Shadow::NONE;
    v.selection.bg_fill = accent_weak();
    v.selection.stroke = Stroke::new(1.0, accent_active());
    v.hyperlink_color = accent_active();

    let rounding = egui::Rounding::same(RADIUS);
    let w = &mut v.widgets;

    // Non-interactive: panels, labels, separators.
    w.noninteractive.bg_fill = panel();
    w.noninteractive.weak_bg_fill = panel();
    w.noninteractive.bg_stroke = Stroke::new(BORDER_W, border());
    w.noninteractive.fg_stroke = Stroke::new(1.0, text_primary());
    w.noninteractive.rounding = rounding;

    // Inactive: resting buttons & inputs.
    w.inactive.bg_fill = control();
    w.inactive.weak_bg_fill = control();
    w.inactive.bg_stroke = Stroke::new(BORDER_W, border());
    w.inactive.fg_stroke = Stroke::new(1.0, text_primary());
    w.inactive.rounding = rounding;
    w.inactive.expansion = 0.0;

    // Hovered: subtle lift, structure outline.
    w.hovered.bg_fill = control_hover();
    w.hovered.weak_bg_fill = control_hover();
    w.hovered.bg_stroke = Stroke::new(BORDER_W, accent());
    w.hovered.fg_stroke = Stroke::new(1.0, text_primary());
    w.hovered.rounding = rounding;
    w.hovered.expansion = 0.0;

    // Active (pressed) & open (menus): structure tint.
    w.active.bg_fill = accent_weak();
    w.active.weak_bg_fill = accent_weak();
    w.active.bg_stroke = Stroke::new(BORDER_W, accent_active());
    w.active.fg_stroke = Stroke::new(1.0, accent_active());
    w.active.rounding = rounding;
    w.active.expansion = 0.0;

    w.open = w.active;

    style.visuals = v;

    // Structured spacing rhythm (see Phasic UI Layout & Spacing System above).
    style.spacing.item_spacing = egui::vec2(space::MD, space::GAP);
    style.spacing.button_padding = egui::vec2(space::MD, 3.0);
    style.spacing.window_margin = egui::Margin::symmetric(space::PAD_X, space::PAD_Y);
    style.spacing.menu_margin = egui::Margin::same(space::GAP);
    style.spacing.interact_size.y = CONTROL_H;
    style.spacing.combo_height = 260.0;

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
        let label = egui::RichText::new(text).color(on_accent());
        let fill = if self.ui_contains_pointer() { accent_hover() } else { accent() };
        self.add(egui::Button::new(label).fill(fill).stroke(egui::Stroke::NONE))
    }

    fn muted_label(&mut self, text: impl Into<String>) -> egui::Response {
        self.label(egui::RichText::new(text).color(text_muted()))
    }

    fn faint_label(&mut self, text: impl Into<String>) -> egui::Response {
        self.label(egui::RichText::new(text).color(text_faint()).small())
    }

    fn mono_faint(&mut self, text: impl Into<String>) -> egui::Response {
        self.label(
            egui::RichText::new(text)
                .monospace()
                .size(text::SMALL)
                .color(text_faint()),
        )
    }
}

// ── Instrument widgets ───────────────────────────────────────────────────────
// The processing panels are dressed as lab-instrument "modules": a status LED per
// stage, tick-marked sliders with a monospace meter readout, and segmented
// switches for discrete choices.  Monochrome structure; identity comes from the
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
    /// The stage cannot do its job — a contract this recording does not satisfy, a graph
    /// that would not load.  Distinct from `Off`, which means "inert by choice".
    Error,
}

impl StageStatus {
    /// The LED colour for this state.
    pub fn color(self) -> Color32 {
        match self {
            StageStatus::Off   => led_off(),
            StageStatus::On    => accent(),
            StageStatus::Busy  => warn(),
            StageStatus::Error => error(),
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
    p.rect_filled(track, round, control());
    p.rect_stroke(track, round, egui::Stroke::new(BORDER_W, border()));

    // Evenly-spaced ticks along the track.
    const TICKS: usize = 8;
    for i in 0..=TICKS {
        let x = rect.left() + rect.width() * (i as f32 / TICKS as f32);
        p.line_segment([egui::pos2(x, mid - 3.0), egui::pos2(x, mid + 3.0)], egui::Stroke::new(1.0, border_strong()));
    }

    // Accent fill up to the knob.
    let t = slider_frac(*value, range);
    let hx = rect.left() + rect.width() * t;
    let fill = egui::Rect::from_min_max(egui::pos2(rect.left(), mid - 2.0), egui::pos2(hx, mid + 2.0));
    p.rect_filled(fill, round, accent().gamma_multiply(0.45));

    let knob = egui::pos2(hx, mid);
    let ring = if resp.hovered() || resp.dragged() { accent_hover() } else { accent() };
    p.circle_filled(knob, 5.5, control());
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
            egui::Label::new(egui::RichText::new(caption).color(text_muted()).size(text::BODY)).truncate(),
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

/// Logarithmic fraction `[0, 1]` of `value` within positive `range`.
fn slider_frac_log(value: f64, range: &std::ops::RangeInclusive<f64>) -> f32 {
    let lo = (*range.start()).max(1e-4);
    let hi = (*range.end()).max(lo * 1.001);
    let v  = value.clamp(lo, hi);
    (((v / lo).ln() / (hi / lo).ln()).clamp(0.0, 1.0)) as f32
}

/// Value at logarithmic fraction `t` within positive `range`.
fn slider_value_log(t: f32, range: &std::ops::RangeInclusive<f64>) -> f64 {
    let lo = (*range.start()).max(1e-4);
    let hi = (*range.end()).max(lo * 1.001);
    lo * (hi / lo).powf(t.clamp(0.0, 1.0) as f64)
}

/// Logarithmic-scale variant of [`tick_slider`]: gives equal visual travel per
/// decade (`0.01 → 0.1 → 1 → 10 → 100 Hz`), with adaptive `DragValue` speed so
/// both `0.10 Hz` ERP cut-offs and `100 Hz` gamma cut-offs adjust smoothly.
pub fn tick_slider_log(
    ui:      &mut egui::Ui,
    caption: &str,
    value:   &mut f64,
    range:   std::ops::RangeInclusive<f64>,
    unit:    &str,
) -> bool {
    let mut committed = false;
    ui.horizontal(|ui| {
        ui.add_sized(
            [CAP_W, CONTROL_H],
            egui::Label::new(egui::RichText::new(caption).color(text_muted()).size(text::BODY)).truncate(),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let speed = (*value * 0.02).clamp(0.01, 1.0);
            let dv = ui.scope(|ui| {
                ui.style_mut().override_text_style = Some(egui::TextStyle::Monospace);
                ui.add(
                    egui::DragValue::new(value)
                        .range(range.clone())
                        .speed(speed)
                        .max_decimals(2)
                        .suffix(unit),
                )
            }).inner;
            committed |= dv.drag_stopped() || dv.lost_focus();

            let w = ui.available_width().max(48.0);
            let (rect, mut resp) = ui.allocate_exact_size(egui::vec2(w, CONTROL_H), egui::Sense::click_and_drag());
            if let Some(pos) = resp.interact_pointer_pos() {
                let t = ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0);
                let nv = slider_value_log(t, &range);
                // Round to 2 decimals for clean readout while dragging.
                let nv = (nv * 100.0).round() / 100.0;
                if (nv - *value).abs() > f64::EPSILON { *value = nv; resp.mark_changed(); }
            }
            let p = ui.painter();
            let mid = rect.center().y;
            let round = egui::Rounding::same(2.0);
            let track = egui::Rect::from_min_max(egui::pos2(rect.left(), mid - 2.0), egui::pos2(rect.right(), mid + 2.0));
            p.rect_filled(track, round, control());
            p.rect_stroke(track, round, egui::Stroke::new(BORDER_W, border()));

            const TICKS: usize = 8;
            for i in 0..=TICKS {
                let x = rect.left() + rect.width() * (i as f32 / TICKS as f32);
                p.line_segment([egui::pos2(x, mid - 3.0), egui::pos2(x, mid + 3.0)], egui::Stroke::new(1.0, border_strong()));
            }
            let t = slider_frac_log(*value, &range);
            let hx = rect.left() + rect.width() * t;
            let fill = egui::Rect::from_min_max(egui::pos2(rect.left(), mid - 2.0), egui::pos2(hx, mid + 2.0));
            p.rect_filled(fill, round, accent().gamma_multiply(0.45));

            let knob = egui::pos2(hx, mid);
            let ring = if resp.hovered() || resp.dragged() { accent_hover() } else { accent() };
            p.circle_filled(knob, 5.5, control());
            p.circle_stroke(knob, 5.5, egui::Stroke::new(2.0, ring));
            committed |= resp.drag_stopped() || resp.clicked();
        });
    });
    committed
}

/// A segmented switch: adjacent buttons with rounded outer corners and crisp
/// inner joints, matching [`CONTROL_H`] height pixel-for-pixel.  Returns the
/// clicked index (if any) this frame.
pub fn segmented(ui: &mut egui::Ui, labels: &[&str], selected: usize) -> Option<usize> {
    let items: Vec<(&str, &str)> = labels.iter().map(|&l| (l, "")).collect();
    segmented_tips(ui, &items, selected)
}

/// Same as [`segmented`], with an optional per-option hover tooltip (empty
/// string = no tooltip).
pub fn segmented_tips(ui: &mut egui::Ui, items: &[(&str, &str)], selected: usize) -> Option<usize> {
    let mut clicked = None;
    let n = items.len();
    let rtl = ui.layout().main_dir() == egui::Direction::RightToLeft;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 0.0;
        ui.spacing_mut().button_padding = egui::vec2(space::MD + 1.0, 3.0);
        // When placed inside a right-to-left parent bar, egui's `ui.horizontal`
        // keeps RightToLeft flow; emit segments in reverse order so visual order
        // is always `[items[0] | ... | items[n-1]]` left-to-right.
        let order: Vec<usize> = if rtl { (0..n).rev().collect() } else { (0..n).collect() };
        for i in order {
            let (lbl, tip) = items[i];
            let sel = i == selected;
            let text = egui::RichText::new(lbl)
                .color(if sel { accent_active() } else { text_muted() });
            let fill = if sel { accent_weak() } else { control() };
            let stroke = egui::Stroke::new(BORDER_W, if sel { accent() } else { border() });
            let r_left = if i == 0 { RADIUS } else { 0.0 };
            let r_right = if i + 1 == n { RADIUS } else { 0.0 };
            let rounding = egui::Rounding { nw: r_left, sw: r_left, ne: r_right, se: r_right };
            let btn = egui::Button::new(text)
                .fill(fill)
                .stroke(stroke)
                .rounding(rounding)
                .min_size(egui::vec2(0.0, CONTROL_H));
            let resp = ui.add(btn);
            let resp = if tip.is_empty() { resp } else { resp.on_hover_text(tip) };
            if resp.clicked() { clicked = Some(i); }
        }
    });
    clicked
}

// ── Layout & container primitives ────────────────────────────────────────────
// Every analysis pane bar, card, chip, and side-panel drawer uses these helpers
// so padding, borders, control heights, and rhythm stay identical across the app.

/// Framed full-width control bar for analysis panes and plot sub-bars.
/// Provides uniform `BAR_PAD_X × BAR_PAD_Y` breathing room on `theme::panel()`
/// and paints a crisp 1 px bottom hairline so controls never touch tab borders,
/// pane splitters, or plots.
pub fn pane_bar<R>(ui: &mut egui::Ui, add_contents: impl FnOnce(&mut egui::Ui) -> R) -> R {
    let outer_w = ui.available_width();
    let frame = egui::Frame::none()
        .fill(panel())
        .inner_margin(egui::Margin::symmetric(space::BAR_PAD_X, space::BAR_PAD_Y))
        .show(ui, |ui| {
            let inner_w = (outer_w - space::BAR_PAD_X * 2.0).max(40.0);
            ui.set_min_width(inner_w);
            ui.set_max_width(inner_w);
            ui.spacing_mut().item_spacing = egui::vec2(space::MD, space::GAP);
            add_contents(ui)
        });
    let r = frame.response.rect;
    ui.painter().line_segment(
        [egui::pos2(r.left(), r.bottom()), egui::pos2(r.right(), r.bottom())],
        egui::Stroke::new(BORDER_W, border()),
    );
    frame.inner
}

/// Shorthand for a single-row wrapping [`pane_bar`] — prevents clipping on
/// narrow split panes while aligning controls cleanly on wide panes.
pub fn pane_bar_wrapped<R>(ui: &mut egui::Ui, add_contents: impl FnOnce(&mut egui::Ui) -> R) -> R {
    pane_bar(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(space::MD, space::GAP);
            add_contents(ui)
        })
        .inner
    })
}

/// Centered 16 px hairline divider for horizontal control bars and toolbars.
/// Replaces raw `ui.separator()` so dividers never poke into top/bottom borders.
pub fn bar_divider(ui: &mut egui::Ui) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(space::MD, CONTROL_H), egui::Sense::hover());
    let x = rect.center().x;
    let cy = rect.center().y;
    ui.painter().line_segment(
        [egui::pos2(x, cy - 8.0), egui::pos2(x, cy + 8.0)],
        egui::Stroke::new(BORDER_W, border()),
    );
}

/// Framed instrument card on `theme::bg()` with uniform `PAD_X × PAD_Y` inner
/// padding and 1 px `border()` stroke. Use directly inside drawers.
pub fn card<R>(ui: &mut egui::Ui, add_contents: impl FnOnce(&mut egui::Ui) -> R) -> R {
    egui::Frame::none()
        .fill(bg())
        .stroke(egui::Stroke::new(BORDER_W, border()))
        .rounding(RADIUS)
        .inner_margin(egui::Margin::symmetric(space::PAD_X, space::PAD_Y))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.spacing_mut().item_spacing = egui::vec2(space::MD, space::GAP);
            add_contents(ui)
        })
        .inner
}

/// Framed card inside an analysis pane (e.g. `1/f Fit` summary, BCI metrics).
/// Adds uniform outer horizontal (`PAD_X`) and vertical clearance so cards never
/// touch pane splitters or crowd the chart beneath.
pub fn pane_card<R>(ui: &mut egui::Ui, add_contents: impl FnOnce(&mut egui::Ui) -> R) -> R {
    egui::Frame::none()
        .inner_margin(egui::Margin {
            left:   space::PAD_X,
            right:  space::PAD_X,
            top:    space::XS,
            bottom: space::XS,
        })
        .show(ui, |ui| card(ui, add_contents))
        .inner
}

/// Uniform body padding for side-panel drawers so no field, chip, or card ever
/// touches panel boundaries.
pub fn drawer_body<R>(ui: &mut egui::Ui, add_contents: impl FnOnce(&mut egui::Ui) -> R) -> R {
    egui::Frame::none()
        .inner_margin(egui::Margin {
            left:   space::PAD_X,
            right:  space::PAD_X,
            top:    space::SM,
            bottom: space::PAD_Y,
        })
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing = egui::vec2(space::MD, space::GAP);
            add_contents(ui)
        })
        .inner
}

/// Uniform clickable chip / filter pill (`CHIP_H` tall, `RADIUS_SM` corners,
/// 1 px border, optional colored vector dot).
pub fn chip_toggle(
    ui:     &mut egui::Ui,
    label:  &str,
    active: bool,
    dot:    Option<Color32>,
) -> egui::Response {
    let font = egui::FontId::proportional(text::SMALL);
    let fg = if active { accent_active() } else { text_primary() };
    let galley = ui.painter().layout_no_wrap(label.to_owned(), font, fg);
    let pad_x = space::MD;
    let dot_space = if dot.is_some() { 12.0 } else { 0.0 };
    let size = egui::vec2(
        galley.size().x + dot_space + pad_x * 2.0,
        CHIP_H,
    );
    let (rect, resp) = ui.allocate_exact_size(size, egui::Sense::click());
    let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
    let fill = if active {
        accent_weak()
    } else if resp.hovered() {
        control_hover()
    } else {
        control()
    };
    let stroke_col = if active || resp.hovered() { accent() } else { border() };
    let p = ui.painter();
    p.rect(rect, RADIUS_SM, fill, egui::Stroke::new(BORDER_W, stroke_col));
    let cy = rect.center().y;
    let mut x = rect.left() + pad_x;
    if let Some(col) = dot {
        p.circle_filled(egui::pos2(x + 3.2, cy), 3.2, col);
        x += dot_space;
    }
    p.galley(egui::pos2(x, cy - galley.size().y * 0.5), galley, fg);
    resp
}

/// Uniform non-breaking 2-part data pill (e.g. `12.9 Hz  +6.1 dB`), `CHIP_H`
/// tall with `RADIUS_SM` corners and 1 px `border()` stroke.
pub fn chip_kv(
    ui:        &mut egui::Ui,
    key:       &str,
    key_color: Color32,
    val:       &str,
    val_color: Color32,
) -> egui::Response {
    let font = egui::FontId::proportional(text::SMALL);
    let g_k = ui.painter().layout_no_wrap(key.to_owned(), font.clone(), key_color);
    let g_v = ui.painter().layout_no_wrap(val.to_owned(), font, val_color);
    let pad_x = space::MD;
    let gap = space::GAP;
    let size = egui::vec2(
        g_k.size().x + gap + g_v.size().x + pad_x * 2.0,
        CHIP_H,
    );
    let (rect, resp) = ui.allocate_exact_size(size, egui::Sense::hover());
    let p = ui.painter();
    p.rect(rect, RADIUS_SM, panel(), egui::Stroke::new(BORDER_W, border()));
    let cy = rect.center().y;
    let x0 = rect.left() + pad_x;
    let wk = g_k.size().x;
    p.galley(egui::pos2(x0, cy - g_k.size().y * 0.5), g_k, key_color);
    p.galley(egui::pos2(x0 + wk + gap, cy - g_v.size().y * 0.5), g_v, val_color);
    resp
}

/// Uniform compact inline status/flag badge (e.g. bad-channel reason tag).
pub fn chip_badge(ui: &mut egui::Ui, label: &str, tint: Color32) -> egui::Response {
    let font = egui::FontId::proportional(text::SMALL);
    let galley = ui.painter().layout_no_wrap(label.to_owned(), font, tint);
    let pad_x = space::MD;
    let size = egui::vec2(galley.size().x + pad_x * 2.0, CHIP_H - 2.0);
    let (rect, resp) = ui.allocate_exact_size(size, egui::Sense::hover());
    let p = ui.painter();
    p.rect(
        rect,
        RADIUS_SM,
        tint.gamma_multiply(0.14),
        egui::Stroke::new(BORDER_W, tint.gamma_multiply(0.5)),
    );
    p.galley(
        egui::pos2(rect.left() + pad_x, rect.center().y - galley.size().y * 0.5),
        galley,
        tint,
    );
    resp
}

#[cfg(test)]
mod tests {
    use super::{slider_frac, slider_value};
    use super::{ThemeMode, set_palette, palette, is_dark, BENCH, CONSOLE};

    #[test]
    fn set_palette_swaps_active_ground() {
        set_palette(false);
        assert!(!is_dark());
        assert_eq!(palette().surface, BENCH.surface);
        set_palette(true);
        assert!(is_dark());
        assert_eq!(palette().surface, CONSOLE.surface);
        set_palette(false); // leave the global as the default for other tests
    }

    #[test]
    fn grounds_are_distinct_and_split_hues() {
        // Two grounds genuinely differ where it counts.
        assert_ne!(BENCH.surface, CONSOLE.surface);
        assert_ne!(BENCH.text_primary, CONSOLE.text_primary);
        // The rule that matters: data (trace) and chrome (accent) never share a
        // hue, on either ground.
        assert_ne!(BENCH.trace, BENCH.accent);
        assert_ne!(CONSOLE.trace, CONSOLE.accent);
    }

    #[test]
    fn install_fonts_makes_plex_the_proportional_face() {
        use eframe::egui::{self, FontFamily, FontId};
        let glyph_w = |ctx: &egui::Context| {
            ctx.fonts(|f| f.glyph_width(&FontId::new(100.0, FontFamily::Proportional), 'W'))
        };
        // egui's bundled default, for comparison.
        let base = egui::Context::default();
        let _ = base.run(Default::default(), |_| {});
        let w_default = glyph_w(&base);
        // The real startup path.
        let themed = egui::Context::default();
        super::install_fonts(&themed);
        let _ = themed.run(Default::default(), |_| {});
        let w_plex = glyph_w(&themed);
        assert!(
            (w_default - w_plex).abs() > 0.5,
            "install_fonts did not change the proportional face \
             (W: default {w_default:.3} vs themed {w_plex:.3}) — Plex isn't being applied",
        );
    }

    #[test]
    fn num_font_is_tabular_monospace() {
        use eframe::egui;
        let ctx = egui::Context::default();
        super::install_fonts(&ctx);
        let _ = ctx.run(Default::default(), |_| {});
        // A genuine monospace face advances every glyph equally — that's what
        // makes live readouts tabular.  If `num_font` fell back to Plex Sans
        // (proportional), '0' and 'W' would differ markedly.
        let (w0, ww) = ctx.fonts(|f| (
            f.glyph_width(&super::num_font(100.0), '0'),
            f.glyph_width(&super::num_font(100.0), 'W'),
        ));
        assert!(
            (w0 - ww).abs() < 0.5,
            "num_font is not monospace: '0'={w0:.3} vs 'W'={ww:.3} — Plex Mono isn't being applied",
        );
    }

    #[test]
    fn embedded_fonts_are_valid_sfnt() {
        // Guards against a swap that points a `font::*` const at a bad file (an
        // LFS pointer, a 404 page, or a .woff `ab_glyph` can't read): every
        // TrueType/OpenType file opens with a known sfnt version tag.
        for (name, bytes) in [("UI", super::font::UI), ("MONO", super::font::MONO)] {
            assert!(bytes.len() > 4, "{name} font is empty/truncated");
            let magic = &bytes[..4];
            let ok = magic == [0x00, 0x01, 0x00, 0x00] // TrueType outlines
                || magic == b"OTTO"                     // OpenType (CFF) outlines
                || magic == b"true"                     // legacy Apple TrueType
                || magic == b"ttcf";                    // TrueType collection
            assert!(ok, "{name} font is not a TTF/OTF (magic {magic:02X?})");
        }
    }

    #[test]
    fn theme_mode_key_roundtrips_and_cycles() {
        for m in [ThemeMode::Auto, ThemeMode::Light, ThemeMode::Dark] {
            assert_eq!(ThemeMode::from_key(m.as_key()), m);
        }
        assert_eq!(ThemeMode::from_key("nonsense"), ThemeMode::Auto);
        // Auto → Light → Dark → Auto.
        assert_eq!(ThemeMode::Auto.next(), ThemeMode::Light);
        assert_eq!(ThemeMode::Light.next(), ThemeMode::Dark);
        assert_eq!(ThemeMode::Dark.next(), ThemeMode::Auto);
    }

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
