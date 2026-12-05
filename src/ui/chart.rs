//! Common plotting architecture for the analysis panes.
//!
//! Every non-main plot (spectrum, ERP, spectrogram, the two ICA charts) is an
//! interactive `egui_plot` surface that wants the *same* house style — scroll to
//! zoom, drag to pan, box-zoom, double-click reset, axis labels, an optional
//! legend, one-shot toolbar navigation ([`Nav`]) and a hover read-out.  Rather
//! than each pane re-deriving that config (and drifting — the ICA charts used to
//! ship a bare, zoom-less plot), they build a [`Chart`] and declare only what
//! differs: labels, bounds, legend style, tooltip, and the series drawn in the
//! body.
//!
//! Two shared helpers round it out: [`finite_line`] — the finite-filter + minimum
//! length guard every series needs so a stray `NaN` can't poison the plot bounds —
//! and the [`diverging`]/[`sequential`] colour ramps, the canonical value→colour
//! maps shared by the scalp field ([`super::scalp`]), the spectrogram heat-map, and
//! the ICA component maps.  This is deliberately *not* the main signal plot, which
//! is a bespoke min/max-envelope painter (`ui::plot`) with its own interaction model.

use eframe::egui;
use egui_plot::{Corner, Legend, Line, Plot, PlotPoint, PlotResponse, PlotUi};
use super::plotnav::{self, Nav};

/// A house-style interactive XY line chart: an `egui_plot::Plot` pre-wired with the
/// interaction defaults (zoom / drag / scroll) and adornments (labels, legend, nav,
/// tooltip) the analysis panes share.  Build it, then draw the series in the body
/// closure (typically via [`finite_line`]); the return mirrors `Plot::show` so
/// callers can still reach `response` / `hovered_plot_item`.
pub struct Chart<'a> {
    id:        &'a str,
    x_label:   &'a str,
    y_label:   &'a str,
    /// `Some(interactive)`: draw a legend; `interactive == false` neutralises its
    /// click-to-hide so it stays a pure colour key (the ERP wants this so the
    /// legend can't fight click/dropdown channel selection).
    legend:    Option<bool>,
    nav:       Option<Nav>,
    include_x: Option<(f64, f64)>,
    include_y: Option<(f64, f64)>,
    x_steps:   Option<[f64; 3]>,
    #[allow(clippy::type_complexity)]
    x_fmt:     Option<Box<dyn Fn(egui_plot::GridMark, &std::ops::RangeInclusive<f64>) -> String + 'a>>,
    #[allow(clippy::type_complexity)]
    y_fmt:     Option<Box<dyn Fn(egui_plot::GridMark, &std::ops::RangeInclusive<f64>) -> String + 'a>>,
    #[allow(clippy::type_complexity)]
    tooltip:   Option<Box<dyn Fn(&str, &PlotPoint) -> String + 'a>>,
}

impl<'a> Chart<'a> {
    /// A chart whose `egui` id is derived from `id` (unique per pane).  Axis labels
    /// default to empty and no legend/bounds/tooltip until requested.
    pub fn new(id: &'a str) -> Self {
        Self {
            id, x_label: "", y_label: "", legend: None, nav: None,
            include_x: None, include_y: None, x_steps: None, x_fmt: None, y_fmt: None, tooltip: None,
        }
    }

    pub fn x_label(mut self, s: &'a str) -> Self { self.x_label = s; self }
    pub fn y_label(mut self, s: &'a str) -> Self { self.y_label = s; self }

    /// A clickable legend (toggles series) in the top-right corner.
    pub fn legend(mut self) -> Self { self.legend = Some(true); self }
    /// A non-interactive colour-key legend (hover-highlight only, no hide toggle).
    pub fn legend_static(mut self) -> Self { self.legend = Some(false); self }

    /// Apply a one-shot toolbar navigation to the view this frame (mouse gestures
    /// are handled natively and don't go through here).
    pub fn nav(mut self, nav: Option<Nav>) -> Self { self.nav = nav; self }

    /// Pad the initial auto-fit to include `[lo, hi]` on the given axis (the user
    /// can still zoom past it).
    pub fn include_x(mut self, lo: f64, hi: f64) -> Self { self.include_x = Some((lo, hi)); self }
    pub fn include_y(mut self, lo: f64, hi: f64) -> Self { self.include_y = Some((lo, hi)); self }
    /// Preferred major/mid/minor uniform X-axis grid steps (e.g. `[0.5, 0.2, 0.1]`
    /// so sub-second ERP axes always keep readable decimal tick labels).
    pub fn x_steps(mut self, steps: [f64; 3]) -> Self { self.x_steps = Some(steps); self }
    /// Custom X-axis tick formatter (e.g. true Hz labels on a `log10(f)` axis).
    pub fn x_formatter(
        mut self,
        f: impl Fn(egui_plot::GridMark, &std::ops::RangeInclusive<f64>) -> String + 'a,
    ) -> Self {
        self.x_fmt = Some(Box::new(f));
        self
    }
    /// Custom Y-axis tick formatter (e.g. negative-up ERP polarity labels).
    pub fn y_formatter(
        mut self,
        f: impl Fn(egui_plot::GridMark, &std::ops::RangeInclusive<f64>) -> String + 'a,
    ) -> Self {
        self.y_fmt = Some(Box::new(f));
        self
    }

    /// Hover read-out: `(series_name, point) → text`.
    pub fn tooltip(mut self, f: impl Fn(&str, &PlotPoint) -> String + 'a) -> Self {
        self.tooltip = Some(Box::new(f));
        self
    }

    /// Render into `ui`, drawing the series in `body`.  The one-shot `nav` (if any)
    /// is applied before the body runs.
    pub fn show<R>(self, ui: &mut egui::Ui, body: impl FnOnce(&mut PlotUi) -> R) -> PlotResponse<R> {
        let mut plot = Plot::new(ui.id().with(self.id))
            .x_axis_label(self.x_label)
            .allow_zoom(true)
            .allow_drag(true)
            .allow_scroll(true);
        if !self.y_label.is_empty() {
            plot = plot.y_axis_label(self.y_label).y_axis_min_width(52.0);
        }
        if let Some(interactive) = self.legend {
            let mut legend = Legend::default().position(Corner::RightTop).background_alpha(0.5);
            if !interactive {
                legend = legend.hidden_items(std::iter::empty::<String>());
            }
            plot = plot.legend(legend);
        }
        if let Some((lo, hi)) = self.include_x { plot = plot.include_x(lo).include_x(hi); }
        if let Some((lo, hi)) = self.include_y { plot = plot.include_y(lo).include_y(hi); }
        if let Some(steps) = self.x_steps {
            plot = plot.x_grid_spacer(egui_plot::uniform_grid_spacer(move |_| steps));
        }
        if let Some(fmt) = self.x_fmt {
            plot = plot.x_axis_formatter(fmt);
        }
        if let Some(fmt) = self.y_fmt {
            plot = plot.y_axis_formatter(fmt);
        }
        if let Some(fmt) = self.tooltip { plot = plot.label_formatter(fmt); }

        let nav = self.nav;
        plot.show(ui, move |pui| {
            if let Some(nav) = nav { plotnav::apply(pui, nav); }
            body(pui)
        })
    }
}

/// Build a line from `(x, y)` points, dropping any non-finite one; returns `None`
/// if fewer than two survive.  A single `NaN`/`Inf` would make `egui_plot`'s
/// auto-bounds non-finite and trip its "Bad plot bounds" assertion, so every pane
/// needs this guard — centralised here.  The caller styles the returned line
/// (`.color().width().name().id()…`) before handing it to `pui.line`.
pub fn finite_line(pts: impl IntoIterator<Item = [f64; 2]>) -> Option<Line> {
    let pts: Vec<[f64; 2]> = pts.into_iter()
        .filter(|p| p[0].is_finite() && p[1].is_finite())
        .collect();
    (pts.len() >= 2).then(|| Line::new(pts))
}

/// Diverging blue → white → red colour map for `t ∈ [−1, 1]` — the signed ramp
/// (ICA component maps, instantaneous topomaps): no privileged zero side.
pub fn diverging(t: f32) -> egui::Color32 {
    let t = t.clamp(-1.0, 1.0);
    let white = [245.0f32, 245.0, 245.0];
    let (a, end) = if t < 0.0 { (-t, [56.0f32, 96.0, 205.0]) } else { (t, [205.0f32, 64.0, 60.0]) };
    let mix = |i: usize| (white[i] + (end[i] - white[i]) * a) as u8;
    egui::Color32::from_rgb(mix(0), mix(1), mix(2))
}

/// Perceptually uniform **Inferno** sequential colour map for `t ∈ [0, 1]`
/// (deep indigo-black → purple → crimson → orange → bright pale yellow).
/// Strictly monotonic luminance and colorblind-safe (deuteranopia / protanopia /
/// tritanopia), matching MNE-Python & Prerau et al. (2017).
pub fn sequential(t: f32) -> egui::Color32 {
    const STOPS: [[f32; 3]; 8] = [
        [10.0,   8.0,  36.0],
        [40.0,  11.0,  84.0],
        [101.0, 21.0, 110.0],
        [159.0, 42.0,  99.0],
        [212.0, 72.0,  66.0],
        [245.0, 125.0, 21.0],
        [250.0, 193.0, 39.0],
        [252.0, 255.0, 164.0],
    ];
    let t = t.clamp(0.0, 1.0) * (STOPS.len() - 1) as f32;
    let i = (t.floor() as usize).min(STOPS.len() - 2);
    let f = t - i as f32;
    let mix = |k: usize| (STOPS[i][k] + (STOPS[i + 1][k] - STOPS[i][k]) * f) as u8;
    egui::Color32::from_rgb(mix(0), mix(1), mix(2))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A series with a `NaN` drops that point; a series with fewer than two finite
    /// points yields no line (the plot-bounds guard).
    #[test]
    fn finite_line_filters_and_guards() {
        assert!(finite_line([[0.0, 0.0], [1.0, f64::NAN], [2.0, 4.0]]).is_some());
        assert!(finite_line([[0.0, 0.0], [1.0, f64::NAN]]).is_none()); // only 1 finite
        assert!(finite_line(std::iter::empty()).is_none());
    }

    /// Diverging endpoints are distinctly blue and red; sequential ends differ.
    #[test]
    fn colormaps_span_their_ranges() {
        assert!(diverging(-1.0).b() > diverging(-1.0).r(), "neg should be blue-ish");
        assert!(diverging(1.0).r() > diverging(1.0).b(), "pos should be red-ish");
        assert_ne!(sequential(0.0), sequential(1.0));
    }
}
