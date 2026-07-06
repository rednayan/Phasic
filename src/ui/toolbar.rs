use std::path::PathBuf;
use eframe::egui;
use egui_phosphor::regular as icon;
use crate::data::PlotCache;
use crate::format::format_uv;
use super::theme::{self, UiExt};
use super::{AppCmd, N_VISIBLE};

/// Time-zoom multipliers per button click (in shrinks the window, out grows it).
const ZOOM_IN:  f64 = 0.8;
const ZOOM_OUT: f64 = 1.0 / ZOOM_IN;
/// Time pan per click, as a fraction of the visible window.
const PAN_STEP: f64 = 0.25;
/// Amplitude multiplier per click.
const AMP_STEP: f64 = 1.25;

pub struct ToolbarState<'a> {
    /// Whether a file is loaded — gates the info button & view tools.
    pub has_file:   bool,
    /// Whether the active file's annotation parse has finished — gates the
    /// annotations button (shown even when the file has zero markers, so they
    /// can be added).
    pub annotations_ready: bool,
    /// Whether the active file's annotations are still being parsed.
    pub annotations_loading: bool,
    /// Whether undo / redo are available for the active document.
    pub can_undo:   bool,
    pub can_redo:   bool,
    /// Whether annotation edit mode is active.
    pub annotate_mode: bool,
    /// Whether crop mode is active.
    pub crop_mode:  bool,
    /// Whether the focused document has any enabled filters (button accent).
    pub filters_active: bool,
    /// Whether the focused document has an active montage (button accent).
    pub montage_active: bool,
    /// Whether the focused document has any channels flagged for interpolation.
    pub badchannels_active: bool,
    /// Whether the focused document has active preprocessing (button accent).
    pub preprocess_active: bool,
    /// Whether the focused pane is a topomap (shows the head-view controls).
    pub topo_focused: bool,
    /// Whether the focused topomap is auto-rotating (button accent).
    pub topo_spinning: bool,
    /// Whether the focused pane is a spectrum (shows the zoom/pan/fit controls).
    pub spectrum_focused: bool,
    /// Whether the focused pane is a spectrogram (shares the zoom/pan/fit controls).
    pub spectrogram_focused: bool,
    /// Whether the focused document has unsaved edits.
    pub dirty:      bool,
    /// Whether an export is currently running.
    pub saving:     bool,
    pub cache:      Option<&'a PlotCache>,
    pub uv_per_div: f64,
    /// Most-recently-opened file paths (newest first) for the recent menu.
    pub recent:     &'a [PathBuf],
}

pub fn show(ctx: &egui::Context, s: &ToolbarState<'_>) -> AppCmd {
    let mut cmd = AppCmd::default();

    egui::TopBottomPanel::top("toolbar")
        .frame(egui::Frame::side_top_panel(&ctx.style()).inner_margin(egui::Margin::symmetric(
            theme::space::MD,
            theme::space::MD + theme::space::XS,
        )))
        .show(ctx, |ui| {
            // Enlarge toolbar typography (scoped to this panel only).
            for ts in [egui::TextStyle::Body, egui::TextStyle::Button, egui::TextStyle::Monospace] {
                if let Some(font) = ui.style_mut().text_styles.get_mut(&ts) {
                    font.size = theme::text::TOOLBAR;
                }
            }

            ui.horizontal(|ui| {
                // ── Left: file actions ────────────────────────────────────────
                if ui
                    .add(egui::Button::new(icon::SIDEBAR_SIMPLE).frame(false))
                    .on_hover_text("Toggle inspector panel")
                    .clicked()
                {
                    cmd.toggle_sidebar = true;
                }
                if ui.primary_button(format!("{}  Open File…", icon::FOLDER_OPEN)).clicked() {
                    cmd.open_file = true;
                }
                if ui.button(icon::FOLDERS)
                    .on_hover_text("Open a BIDS dataset folder")
                    .clicked()
                {
                    cmd.open_dataset = true;
                }
                if !s.recent.is_empty() {
                    ui.menu_button(icon::CLOCK_COUNTER_CLOCKWISE, |ui| {
                        ui.label(egui::RichText::new("Recent files").color(theme::TEXT_FAINT).small());
                        for (i, path) in s.recent.iter().enumerate() {
                            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("?");
                            if ui.button(name).on_hover_text(path.display().to_string()).clicked() {
                                cmd.open_recent = Some(i);
                                ui.close_menu();
                            }
                        }
                    })
                    .response
                    .on_hover_text("Recent files");
                }
                if s.has_file && tool(ui, icon::INFO, "File information").clicked() {
                    cmd.toggle_info = true;
                }

                // ── Right: annotations + edit controls + view tools ───────────
                // Built right-to-left, so each cluster is written in reverse and
                // reads left→right as: Zoom · Pan · Amp · Ch …
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    // Export the focused document to a new file.
                    if s.has_file {
                        ui.separator();
                        if s.saving {
                            ui.add(egui::Spinner::new().size(14.0));
                            ui.add_enabled(false, egui::Button::new(format!("{}  Export", icon::EXPORT)));
                        } else {
                            let label = egui::RichText::new(format!("{}  Export", icon::EXPORT));
                            let label = if s.dirty { label.color(theme::ACCENT) } else { label };
                            if ui.button(label).on_hover_text("Export to a new file").clicked() {
                                cmd.save = true;
                            }
                        }
                    }

                    // Annotations + editing + edit history.  Added right-to-left,
                    // so this reads left→right as: Annotations · edit · undo · redo.
                    if s.has_file {
                        ui.separator();
                        if ui
                            .add_enabled(s.can_redo, egui::Button::new(icon::ARROW_CLOCKWISE))
                            .on_hover_text("Redo")
                            .clicked()
                        {
                            cmd.redo = true;
                        }
                        if ui
                            .add_enabled(s.can_undo, egui::Button::new(icon::ARROW_COUNTER_CLOCKWISE))
                            .on_hover_text("Undo")
                            .clicked()
                        {
                            cmd.undo = true;
                        }
                        // Crop: dialog button + mode toggle (drag to select).
                        if ui
                            .add(egui::Button::new(icon::CROP).selected(s.crop_mode))
                            .on_hover_text("Crop mode — drag on the plot to select a region to keep")
                            .clicked()
                        {
                            cmd.toggle_crop_mode = true;
                        }
                        if ui
                            .button("Crop")
                            .on_hover_text("View / edit crop regions")
                            .clicked()
                        {
                            cmd.toggle_crops = true;
                        }
                        // Filters: dialog button with an "active" accent.
                        if ui
                            .add(egui::Button::new(format!("{}  Filters", icon::WAVE_SINE))
                                .selected(s.filters_active))
                            .on_hover_text("View / edit signal filters (high-pass, …)")
                            .clicked()
                        {
                            cmd.toggle_filters = true;
                        }
                        // Montage: re-reference / re-combine channels.
                        if ui
                            .add(egui::Button::new(format!("{}  Montage", icon::ARROWS_MERGE))
                                .selected(s.montage_active))
                            .on_hover_text("Re-reference channels (average / re-reference)")
                            .clicked()
                        {
                            cmd.toggle_montage = true;
                        }
                        // Bad channels: detect + spline-interpolate noisy/flat channels.
                        if ui
                            .add(egui::Button::new(format!("{}  Bad chans", icon::WRENCH))
                                .selected(s.badchannels_active))
                            .on_hover_text("Detect and interpolate bad channels (spherical spline)")
                            .clicked()
                        {
                            cmd.toggle_badchannels = true;
                        }
                        // Preprocess: resample / normalize (applied on export).
                        if ui
                            .add(egui::Button::new(format!("{}  Preprocess", icon::SLIDERS))
                                .selected(s.preprocess_active))
                            .on_hover_text("Resample / normalize the recording on export")
                            .clicked()
                        {
                            cmd.toggle_preprocess = true;
                        }
                        // Topomap: open a scalp heat-map pane for this document.
                        if ui
                            .add(egui::Button::new(format!("{}  Topomap", icon::CIRCLE_HALF)))
                            .on_hover_text("Open a scalp topomap of this file in a new pane")
                            .clicked()
                        {
                            cmd.open_topomap = true;
                        }
                        // Spectrum: open a Welch-PSD line-plot pane for this document.
                        if ui
                            .add(egui::Button::new(format!("{}  Spectrum", icon::CHART_LINE)))
                            .on_hover_text("Open a power-spectrum (PSD) view of this file in a new pane")
                            .clicked()
                        {
                            cmd.open_spectrum = true;
                        }
                        // Spectrogram: open a time×frequency heat-map pane.
                        if ui
                            .add(egui::Button::new(format!("{}  Spectrogram", icon::WAVEFORM)))
                            .on_hover_text("Open a spectrogram (time × frequency) view of this file in a new pane")
                            .clicked()
                        {
                            cmd.open_spectrogram = true;
                        }
                        if s.annotations_ready {
                            if ui
                                .add(egui::Button::new(icon::PENCIL_SIMPLE).selected(s.annotate_mode))
                                .on_hover_text("Edit annotations on the plot (click to add, drag to sweep a span)")
                                .clicked()
                            {
                                cmd.toggle_edit_mode = true;
                            }
                            if ui
                                .button(format!("{}  Annotations", icon::TAG))
                                .on_hover_text("View / edit annotations")
                                .clicked()
                            {
                                cmd.toggle_annotations = true;
                            }
                        } else if s.annotations_loading {
                            ui.add_enabled(
                                false,
                                egui::Button::new(format!("{}  Annotations", icon::TAG)),
                            )
                            .on_hover_text("Loading annotations…");
                            ui.add(egui::Spinner::new().size(14.0));
                        }
                    }

                    // Topomap head-view controls — the view-tools area is empty
                    // for a focused topomap, so these live here.
                    if s.topo_focused {
                        ui.separator();
                        if ui
                            .add(egui::Button::new(icon::ARROWS_CLOCKWISE).selected(s.topo_spinning))
                            .on_hover_text("Auto-rotate the head")
                            .clicked()
                        {
                            cmd.topo_autorotate = true;
                        }
                        if tool(ui, icon::CROSSHAIR, "Recenter the head view").clicked() {
                            cmd.topo_reset = true;
                        }
                    }

                    // Analysis-pane zoom / pan / fit controls (spectrum + spectrogram)
                    // — like the topomap block, these live here because the view-tools
                    // area is otherwise empty for a focused analysis pane.  Mouse
                    // scroll/drag also work.
                    if s.spectrum_focused || s.spectrogram_focused {
                        use crate::ui::plotnav::Nav;
                        // Pan tooltip differs by axis meaning (freq vs time).
                        let (pan_hi, pan_lo) = if s.spectrogram_focused {
                            ("Pan to later time  ·  drag plot", "Pan to earlier time  ·  drag plot")
                        } else {
                            ("Pan to higher frequencies  ·  drag plot", "Pan to lower frequencies  ·  drag plot")
                        };
                        ui.separator();
                        if tool(ui, icon::ARROWS_OUT, "Fit both axes to the data  ·  double-click").clicked() {
                            cmd.analysis_nav = Some(Nav::Reset);
                        }
                        if tool(ui, icon::MAGNIFYING_GLASS_PLUS, "Zoom in  ·  scroll up").clicked() {
                            cmd.analysis_nav = Some(Nav::ZoomIn);
                        }
                        if tool(ui, icon::MAGNIFYING_GLASS_MINUS, "Zoom out  ·  scroll down").clicked() {
                            cmd.analysis_nav = Some(Nav::ZoomOut);
                        }
                        if tool(ui, icon::CARET_RIGHT, pan_hi).clicked() {
                            cmd.analysis_nav = Some(Nav::PanRight);
                        }
                        if tool(ui, icon::CARET_LEFT, pan_lo).clicked() {
                            cmd.analysis_nav = Some(Nav::PanLeft);
                        }
                    }

                    if let Some(cache) = s.cache {
                        // Channels (only when they overflow the visible window).
                        if cache.n_channels > N_VISIBLE {
                            ui.separator();
                            if tool(ui, icon::CARET_DOWN, "Scroll to later channels").clicked() {
                                cmd.ch_step = Some(1);
                            }
                            if tool(ui, icon::CARET_UP, "Scroll to earlier channels").clicked() {
                                cmd.ch_step = Some(-1);
                            }
                        }

                        // Amplitude.
                        ui.separator();
                        if tool(ui, icon::PLUS, "Increase amplitude  ·  Shift+scroll up").clicked() {
                            cmd.amp_multiply = Some(AMP_STEP);
                        }
                        ui.label(egui::RichText::new(format_uv(s.uv_per_div)).monospace());
                        if tool(ui, icon::MINUS, "Decrease amplitude  ·  Shift+scroll down").clicked() {
                            cmd.amp_multiply = Some(1.0 / AMP_STEP);
                        }

                        // Pan.
                        ui.separator();
                        if tool(ui, icon::CARET_RIGHT, "Pan right  ·  drag plot").clicked() {
                            cmd.pan = Some(PAN_STEP);
                        }
                        if tool(ui, icon::CARET_LEFT, "Pan left  ·  drag plot").clicked() {
                            cmd.pan = Some(-PAN_STEP);
                        }

                        // Zoom.
                        ui.separator();
                        if tool(ui, icon::ARROWS_OUT, "Fit the whole recording").clicked() {
                            cmd.fit_time = true;
                        }
                        if tool(ui, icon::MAGNIFYING_GLASS_PLUS, "Zoom in  ·  scroll up").clicked() {
                            cmd.zoom = Some((ZOOM_IN, 0.5));
                        }
                        if tool(ui, icon::MAGNIFYING_GLASS_MINUS, "Zoom out  ·  scroll down").clicked() {
                            cmd.zoom = Some((ZOOM_OUT, 0.5));
                        }
                    }
                });
            });
        });

    cmd
}

/// A compact toolbar icon button with a hover hint.
fn tool(ui: &mut egui::Ui, icon: &str, hover: &str) -> egui::Response {
    ui.button(icon).on_hover_text(hover)
}
