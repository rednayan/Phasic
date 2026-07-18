//! Floating per-pane navigation overlay.
//!
//! Zoom / pan / amplitude / channel-scroll controls used to live in the top
//! toolbar and act on whichever pane was focused.  In a multi-pane layout that's
//! ambiguous and it crowded the toolbar, so each pane now docks its own controls
//! as a small floating cluster in its body — acting directly on that pane, right
//! where the user is looking.
//!
//! The cluster is **movable** (drag its grip handle) and **scalable** (scroll on
//! the grip), with the position + size remembered per pane for the session and
//! reset by double-clicking the grip.  This module provides the container and
//! button primitives; each pane (in `app::panes`) builds its own button set and
//! mutates its own view, since that's where the view types live.

use eframe::egui;
use super::theme;

/// Base font size for the overlay's icons and readouts, before the user scale —
/// a touch larger than default body text so the corner controls are tappable.
const OVERLAY_TEXT: f32 = 17.0;
/// Bounds on the user's resize factor.
const SCALE_MIN: f32 = 0.7;
const SCALE_MAX: f32 = 2.2;

/// Default inset of the overlay from the pane's bottom-right corner, uniform
/// across pane types so the resting position is consistent everywhere.  Sized to
/// clear the main plot's right scrollbar (right) and time axis + h-scrollbar
/// (bottom).
const INSET_RIGHT:  f32 = 22.0;
const INSET_BOTTOM: f32 = 44.0;

/// Per-overlay user state (kept in egui temp memory, keyed by the pane's id).
#[derive(Clone, Copy)]
struct OverlayState {
    /// Dragged bottom-right pivot position (screen coords); `None` = default corner.
    pos:   Option<egui::Pos2>,
    /// Scroll-to-resize factor applied to the overlay typography/padding.
    scale: f32,
}

impl Default for OverlayState {
    fn default() -> Self { Self { pos: None, scale: 1.0 } }
}

/// Draw a floating control cluster for a pane and return the inner closure's
/// value.  It starts in the bottom-right of `body`, but the user can drag it by
/// its grip and scroll on the grip to resize; the position/scale persist per
/// pane (double-click the grip to reset).  Rendered in a foreground `Area` so its
/// buttons sit above the pane's plot and take clicks; `constrain_to(body)` keeps
/// it inside the pane.
pub fn bar<R>(
    ui:   &egui::Ui,
    body: egui::Rect,
    id:   egui::Id,
    add:  impl FnOnce(&mut egui::Ui) -> R,
) -> R {
    let state_id = id.with("overlay_state");
    let mut st: OverlayState =
        ui.ctx().data_mut(|d| d.get_temp(state_id)).unwrap_or_default();

    // Default corner, consistent across every pane type: inset from the pane's
    // bottom-right by a fixed amount chosen to clear the main plot's chrome (the
    // right channel-scrollbar and the bottom time-axis / h-scrollbar), so the
    // overlay lands in the same relative spot on plots, spectra, and topomaps.
    let default_anchor = body.right_bottom() - egui::vec2(INSET_RIGHT, INSET_BOTTOM);
    let anchor = st.pos.unwrap_or(default_anchor);
    let scale = st.scale;

    let out = egui::Area::new(id)
        .order(egui::Order::Middle)
        .pivot(egui::Align2::RIGHT_BOTTOM)
        .fixed_pos(anchor)
        .constrain_to(body)
        .show(ui.ctx(), |ui| {
            let frame = egui::Frame::popup(ui.style())
                .fill(theme::surface())
                .inner_margin(egui::Margin::symmetric(theme::space::MD, theme::space::SM))
                .show(ui, |ui| {
                    // Scale the overlay's typography + button metrics (scoped here).
                    for ts in [egui::TextStyle::Body, egui::TextStyle::Button, egui::TextStyle::Monospace] {
                        if let Some(font) = ui.style_mut().text_styles.get_mut(&ts) {
                            font.size = OVERLAY_TEXT * scale;
                        }
                    }
                    ui.spacing_mut().item_spacing.x = theme::space::SM * scale;
                    ui.spacing_mut().button_padding =
                        egui::vec2(theme::space::SM, theme::space::XS) * scale;
                    ui.horizontal(|ui| {
                        // Reserve the bottom-left corner for the resize handle
                        // (a hair wider than its hit-area so buttons stay clickable).
                        ui.add_space(OVERLAY_TEXT * scale * 1.25);
                        let r = add(ui);
                        ui.separator();
                        // Move handle on the right.
                        grip(ui, &mut st, default_anchor, body);
                        r
                    })
                    .inner
                });
            // iPad Stage-Manager-style corner resize handle (bottom-left).
            resize_handle(ui, frame.response.rect, &mut st);
            frame.inner
        });

    ui.ctx().data_mut(|d| d.insert_temp(state_id, st));
    out.inner
}

/// The move handle: an iPad-style rounded "grabber" pill on the left edge.
/// Drag = move, double-click = reset.
fn grip(ui: &mut egui::Ui, st: &mut OverlayState, default_anchor: egui::Pos2, body: egui::Rect) {
    let h = OVERLAY_TEXT * st.scale;
    let (rect, resp) = ui.allocate_exact_size(
        egui::vec2(h * 0.55, h),
        egui::Sense::click_and_drag(),
    );

    // A vertical capsule (fully rounded), brighter when hovered/dragged — the
    // familiar "grabber" affordance.
    let active = resp.hovered() || resp.dragged();
    let pill_w = (h * 0.17).clamp(3.0, 5.0);
    let pill_h = h * 0.60;
    let pill = egui::Rect::from_center_size(rect.center(), egui::vec2(pill_w, pill_h));
    ui.painter().rect_filled(
        pill,
        pill_w * 0.5,
        if active { theme::accent() } else { theme::border_strong() },
    );

    // Grab cursor for that tactile "pick me up" feel.
    if active {
        ui.ctx().set_cursor_icon(
            if resp.dragged() { egui::CursorIcon::Grabbing } else { egui::CursorIcon::Grab },
        );
    }

    if resp.dragged() {
        // Drag moves the cluster; the pivot is kept inside the pane.
        let base = st.pos.unwrap_or(default_anchor) + resp.drag_delta();
        st.pos = Some(egui::pos2(
            base.x.clamp(body.left(), body.right()),
            base.y.clamp(body.top(), body.bottom()),
        ));
    }
    if resp.double_clicked() {
        *st = OverlayState::default();
    }
    resp.on_hover_text("Drag to move · double-click to reset");
}

/// The resize handle: an iPad Stage-Manager-style curved mark hugging the
/// overlay's bottom-left corner.  Drag it to scale the controls (out = bigger).
fn resize_handle(ui: &mut egui::Ui, frame: egui::Rect, st: &mut OverlayState) {
    let h = OVERLAY_TEXT * st.scale;
    let sz = h * 1.15;
    let corner = frame.left_bottom();
    let hit = egui::Rect::from_min_max(corner - egui::vec2(0.0, sz), corner + egui::vec2(sz, 0.0));
    let resp = ui.interact(hit, ui.id().with("overlay_resize"), egui::Sense::drag());

    let active = resp.hovered() || resp.dragged();
    let color = if active { theme::accent() } else { theme::border_strong() };
    let width = (h * 0.12).clamp(2.5, 4.0);

    // A short quarter-arc curving around the bottom-left corner (south → west).
    let c = corner + egui::vec2(h * 0.42, -h * 0.42);
    let r = h * 0.36;
    let pts: Vec<egui::Pos2> = (0..=14)
        .map(|i| {
            let ang = std::f32::consts::FRAC_PI_2 * (1.0 + i as f32 / 14.0); // 90° → 180°
            egui::pos2(c.x + r * ang.cos(), c.y + r * ang.sin())
        })
        .collect();
    ui.painter().add(egui::Shape::line(pts.clone(), egui::Stroke::new(width, color)));
    // Rounded end-caps (pts is a fixed-length arc, but stay index-panic-free).
    if let (Some(&first), Some(&last)) = (pts.first(), pts.last()) {
        ui.painter().circle_filled(first, width * 0.5, color);
        ui.painter().circle_filled(last,  width * 0.5, color);
    }

    if active {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeNeSw);
    }
    if resp.dragged() {
        let d = resp.drag_delta();
        // Drag toward the corner (down-left) enlarges; up-right shrinks.
        st.scale = (st.scale * (1.0 + (d.y - d.x) * 0.004)).clamp(SCALE_MIN, SCALE_MAX);
    }
    resp.on_hover_text("Drag to resize");
}

/// A compact frameless icon button with a hover hint, for use inside [`bar`].
pub fn tool(ui: &mut egui::Ui, icon: &str, hover: &str) -> egui::Response {
    ui.add(egui::Button::new(icon).frame(false)).on_hover_text(hover)
}
