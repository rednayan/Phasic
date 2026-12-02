//! Right tools panel — a width-resizable side panel of stacked, collapsible
//! sections (File information, Crop regions, Annotations) for the focused pane's
//! file.  Mirrors the left inspector: each section folds to its header on click.
//! Which sections are *present* is toggled from the toolbar (the `show_*` flags);
//! this panel only owns their expanded/collapsed (fold) state.

use eframe::egui;
use egui_phosphor::regular as icon;
use crate::data::PlotCache;
use super::theme::{self, StageStatus};
use super::{annotations, asr, badchannels, crop, filters, info, montage, preprocess, FileInfo};

/// Per-section expanded/collapsed (fold) state, owned by the app.  Independent of
/// whether a section is *present* (that is the toolbar's `show_*` flags).
#[derive(Clone, Copy)]
pub struct ToolSections {
    pub info:        bool,
    pub crops:       bool,
    pub filters:     bool,
    pub montage:     bool,
    pub badchannels: bool,
    pub asr:         bool,
    pub preprocess:  bool,
    pub annotations: bool,
}

impl Default for ToolSections {
    fn default() -> Self {
        Self { info: true, crops: true, filters: true, montage: true, badchannels: true, asr: true, preprocess: true, annotations: true }
    }
}

/// Per-frame inputs for the panel, derived from app state.  A `show_*` flag false
/// means that section is not present this frame (panel hides if none are).
pub struct PanelInput<'a> {
    pub show_info:        bool,
    pub info:             Option<&'a FileInfo>,
    pub info_cache:       Option<&'a PlotCache>,

    pub show_crops:       bool,
    pub crop_rows:        &'a [crop::CropRow<'a>],
    pub crop_selected:    Option<u64>,
    pub crop_per_region:  bool,
    pub duration:         f64,

    pub show_filters:     bool,
    pub filter_rows:      &'a [filters::FilterRow],
    pub filter_selected:  Option<usize>,
    pub filter_nyquist:   f64,
    pub zapline:          filters::ZapLineView,

    pub show_montage:     bool,
    pub montage:          montage::MontageView<'a>,

    pub show_badchannels: bool,
    pub badchannels:      badchannels::BadChannelsView<'a>,

    pub show_asr:         bool,
    pub asr:              asr::AsrView,

    pub show_preprocess:  bool,
    pub preprocess:       preprocess::PreprocessView,

    pub show_annotations: bool,
    pub ann_rows:         &'a [annotations::AnnRow<'a>],
    pub ann_selected:     Option<u64>,
}

/// Mutable edit buffers the section editors write into, owned by the app.
pub struct Buffers<'a> {
    pub crop:       crop::CropBuffers<'a>,
    pub filter:     filters::FilterBuffers<'a>,
    pub montage:    montage::MontageBuffers<'a>,
    pub asr:        asr::AsrBuffers<'a>,
    pub preprocess: preprocess::PreprocessBuffers<'a>,
    pub ann:        annotations::EditBuffers<'a>,
}

/// What the user did in the panel this frame — forwarded to the existing
/// per-tool apply paths in the app.
#[derive(Default)]
pub struct PanelResult {
    /// The panel's ✕ was clicked — hide the panel (selections are kept).
    pub close_panel: bool,
    pub crop:        crop::CropResult,
    pub filter:      filters::FiltersResult,
    pub montage:     montage::MontageResult,
    pub badchannels: badchannels::BadChannelsResult,
    pub asr:         asr::AsrResult,
    pub preprocess:  preprocess::PreprocessResult,
    pub ann:         annotations::AnnotationsResult,
}

const HEADER_H:  f32 = 24.0;
const ROW_H:     f32 = 24.0;
/// Default height of an expanded, non-last section before the user resizes it.
const DEFAULT_H: f32 = 240.0;

/// Render the right tools panel.  The caller must only call this when at least
/// one section is present (`show_*`), otherwise an empty panel is reserved.
pub fn show(
    ctx:   &egui::Context,
    input: PanelInput<'_>,
    secs:  &mut ToolSections,
    bufs:  Buffers<'_>,
) -> PanelResult {
    let mut res = PanelResult::default();

    // Each present section is a height-resizable `TopBottomPanel`, except the
    // last one, which fills the remainder as a `CentralPanel` (so the dividers
    // sit between sections — exactly like the left inspector).  Order is fixed:
    // info, crops, annotations; `last_*` marks the final present section.
    let last_info  = input.show_info && !input.show_crops && !input.show_filters && !input.show_montage && !input.show_badchannels && !input.show_asr && !input.show_preprocess && !input.show_annotations;
    let last_crops = input.show_crops && !input.show_filters && !input.show_montage && !input.show_badchannels && !input.show_asr && !input.show_preprocess && !input.show_annotations;
    let last_filt  = input.show_filters && !input.show_montage && !input.show_badchannels && !input.show_asr && !input.show_preprocess && !input.show_annotations;
    let last_mont  = input.show_montage && !input.show_badchannels && !input.show_asr && !input.show_preprocess && !input.show_annotations;
    let last_bad   = input.show_badchannels && !input.show_asr && !input.show_preprocess && !input.show_annotations;
    let last_asr   = input.show_asr && !input.show_preprocess && !input.show_annotations;
    let last_prep  = input.show_preprocess && !input.show_annotations;

    egui::SidePanel::right("tools_panel")
        .resizable(true)
        .default_width(360.0)
        .min_width(260.0)
        .max_width(560.0)
        .show(ctx, |ui| {
            // Force the content to span the full panel width.  egui stores the
            // *content* rect as the panel's new width each frame; with stacked
            // sections the content can fall short of the dragged width, so the
            // panel would snap back on the next frame.  Pinning min-width to the
            // panel rect makes the stored width equal the dragged width.
            ui.set_min_width(ui.max_rect().width());
            // egui paints the panel frame only out to the content width, so any
            // surplus would show the (black) window backdrop.  Paint the whole
            // panel rect first; sections draw on top.
            ui.painter().rect_filled(ui.max_rect(), 0.0, theme::panel());
            // Close bar: a trailing ✕ that hides the whole panel without
            // touching which sections are selected (mirrors the left panel's
            // close affordance).  Sits above the stacked sections.
            egui::TopBottomPanel::top("ts_closebar")
                .exact_height(HEADER_H)
                .frame(egui::Frame::none())
                .show_inside(ui, |ui| {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.add(egui::Button::new(icon::X).frame(false))
                            .on_hover_text("Close panel")
                            .clicked()
                        {
                            res.close_panel = true;
                        }
                    });
                });
            if input.show_info {
                let toggled = section(ui, "ts_info", icon::INFO, "FILE INFO", secs.info, last_info, None, |ui| {
                    info::body(ui, input.info, input.info_cache);
                });
                if toggled { secs.info = !secs.info; }
            }
            if input.show_crops {
                let toggled = section(ui, "ts_crops", icon::CROP, "CROP REGIONS", secs.crops, last_crops, None, |ui| {
                    res.crop = crop::body(
                        ui, input.crop_rows, input.crop_selected, input.duration,
                        input.crop_per_region, bufs.crop,
                    );
                });
                if toggled { secs.crops = !secs.crops; }
            }
            if input.show_filters {
                let st = if input.zapline.enabled && input.zapline.computing { StageStatus::Busy }
                         else if input.filter_rows.iter().any(|r| r.enabled) || input.zapline.enabled { StageStatus::On }
                         else { StageStatus::Off };
                let toggled = section(ui, "ts_filters", icon::WAVE_SINE, "FILTERS", secs.filters, last_filt, Some(st), |ui| {
                    res.filter = filters::body(
                        ui, input.filter_rows, input.filter_selected,
                        input.filter_nyquist, input.zapline, bufs.filter,
                    );
                });
                if toggled { secs.filters = !secs.filters; }
            }
            if input.show_montage {
                let st = if input.montage.spec.is_some() { StageStatus::On } else { StageStatus::Off };
                let toggled = section(ui, "ts_montage", icon::ARROWS_MERGE, "MONTAGE", secs.montage, last_mont, Some(st), |ui| {
                    res.montage = montage::body(ui, input.montage, bufs.montage);
                });
                if toggled { secs.montage = !secs.montage; }
            }
            if input.show_badchannels {
                let st = if input.badchannels.metrics.is_none() { StageStatus::Busy }
                         else if !input.badchannels.bad.is_empty() { StageStatus::On }
                         else { StageStatus::Off };
                let toggled = section(ui, "ts_badchannels", icon::WRENCH, "BAD CHANNELS", secs.badchannels, last_bad, Some(st), |ui| {
                    res.badchannels = badchannels::body(ui, input.badchannels);
                });
                if toggled { secs.badchannels = !secs.badchannels; }
            }
            if input.show_asr {
                let st = if input.asr.computing { StageStatus::Busy }
                         else if input.asr.enabled { StageStatus::On }
                         else { StageStatus::Off };
                let toggled = section(ui, "ts_asr", icon::BROOM, "ASR CLEANING", secs.asr, last_asr, Some(st), |ui| {
                    res.asr = asr::body(ui, input.asr, bufs.asr);
                });
                if toggled { secs.asr = !secs.asr; }
            }
            if input.show_preprocess {
                let st = if input.preprocess.resample_hz.is_some() || input.preprocess.normalize.is_on() { StageStatus::On } else { StageStatus::Off };
                let toggled = section(ui, "ts_preprocess", icon::SLIDERS, "PREPROCESS", secs.preprocess, last_prep, Some(st), |ui| {
                    res.preprocess = preprocess::body(ui, input.preprocess, bufs.preprocess);
                });
                if toggled { secs.preprocess = !secs.preprocess; }
            }
            if input.show_annotations {
                // Annotations is always last when present.
                let toggled = section(ui, "ts_ann", icon::TAG, "ANNOTATIONS", secs.annotations, true, None, |ui| {
                    res.ann = annotations::body(
                        ui, input.ann_rows, input.ann_selected, bufs.ann,
                    );
                });
                if toggled { secs.annotations = !secs.annotations; }
            }
        });

    res
}

/// One foldable, height-resizable section.  Renders as a top `TopBottomPanel`
/// (draggable bottom divider) unless `is_last`, in which case it fills the
/// remaining height as a `CentralPanel`.  A collapsed section shrinks to just
/// its header.  Returns whether the header was clicked (toggle deferred to the
/// caller so the panel height stays consistent within the frame).
#[allow(clippy::too_many_arguments)] // a section is genuinely (id, glyph, title, fold, last, status, body)
fn section(
    ui:      &mut egui::Ui,
    id:      &str,
    glyph:   &str,
    title:   &str,
    open:    bool,
    is_last: bool,
    status:  Option<StageStatus>,
    body:    impl FnOnce(&mut egui::Ui),
) -> bool {
    let mut toggled = false;
    let inner = |ui: &mut egui::Ui| {
        toggled = module_header(ui, glyph, title, open, status);
        if open {
            ui.add_space(theme::space::SM);
            // The body owns its own scrolling (and any pinned editor), so it is
            // called directly rather than wrapped in a scroll area here.  It stays
            // fully interactive even when the stage is Off — that's exactly when
            // the user reaches for its controls to switch it on; the LED, not a
            // disabled body, carries the on/off signal.
            body(ui);
        }
    };

    if is_last {
        egui::CentralPanel::default()
            .frame(egui::Frame::none())
            .show_inside(ui, inner);
    } else {
        let panel = egui::TopBottomPanel::top(egui::Id::new(id));
        let panel = if open {
            panel.resizable(true).default_height(DEFAULT_H).min_height(HEADER_H + ROW_H)
        } else {
            panel.exact_height(HEADER_H).resizable(false)
        };
        panel.frame(egui::Frame::none()).show_inside(ui, inner);
    }

    toggled
}

/// A full-width clickable section header, styled like the left inspector: a
/// centered caret + stage glyph + title, sitting flat on the panel (no fill or
/// divider), with a state LED at the right edge.  Returns whether it was clicked.
fn module_header(ui: &mut egui::Ui, glyph: &str, title: &str, open: bool, status: Option<StageStatus>) -> bool {
    let w = ui.available_width();
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(w, HEADER_H), egui::Sense::click());

    let font_t = egui::FontId::proportional(theme::text::SMALL);
    let font_g = egui::FontId::proportional(theme::text::BODY);
    let caret = if open { icon::CARET_DOWN } else { icon::CARET_RIGHT };

    // Measure so the caret + glyph + title read as one centered group.
    let measure = |s: &str, f: &egui::FontId|
        ui.fonts(|fo| fo.layout_no_wrap(s.to_owned(), f.clone(), theme::text_primary()).size().x);
    let (cw, gw, tw) = (measure(caret, &font_t), measure(glyph, &font_g), measure(title, &font_t));
    const GAP: f32 = 6.0;

    let cy = rect.center().y;
    let mut x = rect.center().x - (cw + GAP + gw + GAP + tw) / 2.0;
    // Subtle click affordance without a filled strip: the title brightens on hover.
    let title_col = if resp.hovered() { theme::text_primary() } else { theme::text_muted() };

    let p = ui.painter();
    p.text(egui::pos2(x, cy), egui::Align2::LEFT_CENTER, caret, font_t.clone(), theme::text_faint());
    x += cw + GAP;
    p.text(egui::pos2(x, cy), egui::Align2::LEFT_CENTER, glyph, font_g, theme::accent());
    x += gw + GAP;
    p.text(egui::pos2(x, cy), egui::Align2::LEFT_CENTER, title, font_t, title_col);

    // State LED, right-aligned.
    if let Some(s) = status {
        let c = egui::pos2(rect.right() - theme::space::MD - 3.0, cy);
        let col = s.color();
        if s != StageStatus::Off {
            p.circle_filled(c, 5.5, col.gamma_multiply(0.30));
        }
        p.circle_filled(c, 3.2, col);
        p.circle_stroke(c, 3.2, egui::Stroke::new(1.0, col.gamma_multiply(0.6)));
    }

    resp.clicked()
}
