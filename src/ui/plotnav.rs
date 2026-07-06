//! Shared `egui_plot` navigation used by the analysis panes (spectrum + spectrogram).
//!
//! The panes expose zoom/pan/fit as toolbar buttons (for parity with the main
//! plot); each button produces a [`Nav`] that the pane applies to its plot's
//! bounds on the next frame.  Mouse scroll-zoom, drag-pan, box-zoom and
//! double-click-reset are handled by `egui_plot` natively and don't go through here.

use eframe::egui;
use egui_plot::PlotUi;

/// A one-shot navigation command from a pane's toolbar buttons.
#[derive(Clone, Copy, PartialEq)]
pub enum Nav {
    /// Refit both axes to the data (like double-click).
    Reset,
    ZoomIn,
    ZoomOut,
    /// Pan along the X axis (frequency for the spectrum, time for the spectrogram).
    PanLeft,
    PanRight,
}

/// Apply a one-shot navigation to the plot's current bounds.  Zoom is centred and
/// affects both axes (like scroll-zoom); pan moves along X; reset re-enables
/// auto-fit.
pub fn apply(pui: &mut PlotUi, nav: Nav) {
    /// Multiplicative zoom per button press, and pan step as a fraction of the
    /// visible width.
    const ZOOM: f32 = 1.4;
    const PAN: f64 = 0.2;
    match nav {
        Nav::Reset => pui.set_auto_bounds(egui::Vec2b::new(true, true)),
        Nav::ZoomIn | Nav::ZoomOut => {
            let f = if nav == Nav::ZoomIn { ZOOM } else { 1.0 / ZOOM };
            let mut b = pui.plot_bounds();
            let c = b.center();
            b.zoom(egui::vec2(f, f), c);
            pui.set_plot_bounds(b);
        }
        Nav::PanLeft | Nav::PanRight => {
            let mut b = pui.plot_bounds();
            let dx = b.width() * PAN * if nav == Nav::PanRight { 1.0 } else { -1.0 };
            b.translate((dx, 0.0));
            pui.set_plot_bounds(b);
        }
    }
}
