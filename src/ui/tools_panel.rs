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

/// Identifies one section inside the right tools panel for MRU ordering and
/// single-active-section focus.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ToolId {
    Info,
    Asr,
    BadChannels,
    Montage,
    Filters,
    Preprocess,
    Crops,
    Annotations,
}

impl ToolId {
    const ALL: [ToolId; 8] = [
        ToolId::Info,
        ToolId::Asr,
        ToolId::BadChannels,
        ToolId::Montage,
        ToolId::Filters,
        ToolId::Preprocess,
        ToolId::Crops,
        ToolId::Annotations,
    ];
}

/// Per-section expanded/collapsed (fold) state and MRU display order, owned by
/// the app.  Independent of whether a section is *present* (`show_*` flags).
#[derive(Clone)]
pub struct ToolSections {
    pub info:        bool,
    pub crops:       bool,
    pub filters:     bool,
    pub montage:     bool,
    pub badchannels: bool,
    pub asr:         bool,
    pub preprocess:  bool,
    pub annotations: bool,
    /// Most-recently-opened section first (`order[0]` renders at the top).
    pub order:       Vec<ToolId>,
}

impl Default for ToolSections {
    fn default() -> Self {
        Self {
            info:        true,
            crops:       true,
            filters:     true,
            montage:     true,
            badchannels: true,
            asr:         true,
            preprocess:  true,
            annotations: true,
            order:       ToolId::ALL.to_vec(),
        }
    }
}

impl ToolSections {
    pub fn is_open(&self, id: ToolId) -> bool {
        match id {
            ToolId::Info        => self.info,
            ToolId::Crops       => self.crops,
            ToolId::Filters     => self.filters,
            ToolId::Montage     => self.montage,
            ToolId::BadChannels => self.badchannels,
            ToolId::Asr         => self.asr,
            ToolId::Preprocess  => self.preprocess,
            ToolId::Annotations => self.annotations,
        }
    }

    pub fn set_open(&mut self, id: ToolId, open: bool) {
        match id {
            ToolId::Info        => self.info        = open,
            ToolId::Crops       => self.crops       = open,
            ToolId::Filters     => self.filters     = open,
            ToolId::Montage     => self.montage     = open,
            ToolId::BadChannels => self.badchannels = open,
            ToolId::Asr         => self.asr         = open,
            ToolId::Preprocess  => self.preprocess  = open,
            ToolId::Annotations => self.annotations = open,
        }
    }

    /// Move `id` to the top of the right panel, expand it, and collapse every
    /// other section so the newly focused tool gets full height immediately.
    pub fn promote_and_focus(&mut self, id: ToolId) {
        self.order.retain(|&x| x != id);
        self.order.insert(0, id);
        for other in ToolId::ALL {
            self.set_open(other, other == id);
        }
    }
}

/// Per-frame inputs for the panel, derived from app state.  A `show_*` flag false
/// means that section is not present this frame (panel hides if none are).
pub struct PanelInput<'a> {
    pub show_info:        bool,
    pub info:             Option<&'a FileInfo>,
    pub info_cache:       Option<&'a PlotCache>,
    pub info_meta:        &'a [crate::signal::ChannelMeta],

    pub show_crops:       bool,
    pub crop_rows:        &'a [crop::CropRow<'a>],
    pub crop_selected:    Option<u64>,
    pub crop_per_region:  bool,
    pub duration:         f64,

    pub show_filters:     bool,
    pub filter_rows:      &'a [filters::FilterRow],
    pub filter_selected:  Option<usize>,
    pub filter_info:      filters::FilterPanelInfo,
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
    pub ann_view:         annotations::AnnView<'a>,
}

/// Mutable edit buffers the section editors write into, owned by the app.
pub struct Buffers<'a> {
    pub crop:       crop::CropBuffers<'a>,
    pub filter:     filters::FilterBuffers<'a>,
    pub montage:     montage::MontageBuffers<'a>,
    pub badchannels: badchannels::BadChannelsBuffers<'a>,
    pub asr:         asr::AsrBuffers<'a>,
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

const HEADER_H:  f32 = 26.0;
const ROW_H:     f32 = 26.0;
/// Default height of an expanded, non-last section before the user resizes it.
/// Sized to fit full tool drawers like ASR Cleaning (with calibration box + legend)
/// without clipping.
const DEFAULT_H: f32 = 360.0;

/// Render the right tools panel.  The caller must only call this when at least
/// one section is present (`show_*`), otherwise an empty panel is reserved.
pub fn show(
    ctx:   &egui::Context,
    input: PanelInput<'_>,
    secs:  &mut ToolSections,
    bufs:  Buffers<'_>,
) -> PanelResult {
    let mut res = PanelResult::default();
    let mut montage_view = Some(input.montage);
    let mut badchannels_view = Some(input.badchannels);
    let mut asr_view = Some(input.asr);
    let mut preprocess_view = Some(input.preprocess);
    let mut zapline_view = Some(input.zapline);
    let montage_on = montage_view.as_ref().is_some_and(|m| m.spec.is_some());
    let bad_status = match badchannels_view.as_ref() {
        Some(b) if b.metrics.is_none() => StageStatus::Busy,
        Some(b) if !b.bad.is_empty()   => StageStatus::On,
        _                              => StageStatus::Off,
    };
    let asr_status = match asr_view.as_ref() {
        Some(a) if a.enabled && a.computing => StageStatus::Busy,
        Some(a) if a.enabled                => StageStatus::On,
        _                                   => StageStatus::Off,
    };
    let filt_status = match zapline_view.as_ref() {
        Some(z) if z.enabled && z.computing => StageStatus::Busy,
        Some(z) if z.enabled || input.filter_rows.iter().any(|r| r.enabled) => StageStatus::On,
        _ => StageStatus::Off,
    };
    let prep_status = match preprocess_view.as_ref() {
        Some(p) if p.detrend != crate::dsp::DetrendMode::Off || p.resample_hz.is_some() || p.normalize.is_on() => StageStatus::On,
        _ => StageStatus::Off,
    };

    let is_shown = |id: ToolId| match id {
        ToolId::Info        => input.show_info,
        ToolId::Asr         => input.show_asr,
        ToolId::BadChannels => input.show_badchannels,
        ToolId::Montage     => input.show_montage,
        ToolId::Filters     => input.show_filters,
        ToolId::Preprocess  => input.show_preprocess,
        ToolId::Crops       => input.show_crops,
        ToolId::Annotations => input.show_annotations,
    };

    // Build visible sections in MRU order (most recently opened at index 0),
    // appending any shown tool missing from `secs.order` defensively.
    let mut visible: Vec<ToolId> = secs.order.iter().copied().filter(|&id| is_shown(id)).collect();
    for id in ToolId::ALL {
        if is_shown(id) && !visible.contains(&id) {
            visible.push(id);
        }
    }

    // Track which section header (if any) was clicked this frame; applied after
    // rendering so panel heights stay consistent within the frame.
    let mut clicked_header: Option<ToolId> = None;

    egui::SidePanel::right("tools_panel")
        .resizable(true)
        .default_width(380.0)
        .min_width(260.0)
        .max_width(560.0)
        .show(ctx, |ui| {
            let panel_w = ui.max_rect().width();
            ui.set_min_width(panel_w);
            ui.set_max_width(panel_w);
            ui.painter().rect_filled(ui.max_rect(), 0.0, theme::panel());

            // Close bar: a trailing ✕ that hides the whole panel without
            // touching which sections are selected.
            egui::TopBottomPanel::top("ts_closebar")
                .exact_height(HEADER_H)
                .frame(egui::Frame::none().inner_margin(egui::Margin::symmetric(theme::space::PAD_X, 0.0)))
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

            // Place the last expanded section in `CentralPanel` so the active
            // tool at the top ALWAYS opens to its full height immediately with
            // zero clipping or manual resizing.  Collapsed sections after it
            // dock cleanly as 24 px clickable headers at the bottom.
            let active_idx = visible.iter().rposition(|&id| secs.is_open(id));

            let mut render_one = |ui: &mut egui::Ui, id: ToolId, slot: SectionSlot| {
                let open = secs.is_open(id);
                let (sid, glyph, title, status) = match id {
                    ToolId::Info        => ("ts_info", icon::INFO, "FILE INFO", None),
                    ToolId::Asr         => ("ts_asr", icon::BROOM, "ASR CLEANING", Some(asr_status)),
                    ToolId::BadChannels => ("ts_badchannels", icon::WRENCH, "BAD CHANNELS", Some(bad_status)),
                    ToolId::Montage     => ("ts_montage", icon::ARROWS_MERGE, "MONTAGE", Some(if montage_on { StageStatus::On } else { StageStatus::Off })),
                    ToolId::Filters     => ("ts_filters", icon::WAVE_SINE, "FILTERS", Some(filt_status)),
                    ToolId::Preprocess  => ("ts_preprocess", icon::SLIDERS, "EXPORT PREP", Some(prep_status)),
                    ToolId::Crops       => ("ts_crops", icon::CROP, "CROP REGIONS", None),
                    ToolId::Annotations => ("ts_ann", icon::TAG, "ANNOTATIONS", None),
                };

                let toggled = section(ui, sid, glyph, title, open, slot, status, |ui| match id {
                    ToolId::Info => info::body(ui, input.info, input.info_cache, input.info_meta),
                    ToolId::Asr => {
                        if let Some(v) = asr_view.take() {
                            res.asr = asr::body(
                                ui,
                                v,
                                asr::AsrBuffers {
                                    cutoff: bufs.asr.cutoff,
                                    calib_len: bufs.asr.calib_len,
                                    calib_start: bufs.asr.calib_start,
                                    calib_auto: bufs.asr.calib_auto,
                                },
                            );
                        }
                    }
                    ToolId::BadChannels => {
                        if let Some(v) = badchannels_view.take() {
                            res.badchannels = badchannels::body(
                                ui,
                                v,
                                badchannels::BadChannelsBuffers {
                                    filter: bufs.badchannels.filter,
                                    flagged_only: bufs.badchannels.flagged_only,
                                },
                            );
                        }
                    }
                    ToolId::Montage => {
                        if let Some(v) = montage_view.take() {
                            res.montage = montage::body(
                                ui,
                                v,
                                montage::MontageBuffers {
                                    pair_a: bufs.montage.pair_a,
                                    pair_b: bufs.montage.pair_b,
                                    ref_filter: bufs.montage.ref_filter,
                                },
                            );
                        }
                    }
                    ToolId::Filters => {
                        if let Some(z) = zapline_view.take() {
                            res.filter = filters::body(
                                ui,
                                input.filter_rows,
                                input.filter_selected,
                                input.filter_info,
                                z,
                                filters::FilterBuffers {
                                    cutoff: bufs.filter.cutoff,
                                    low: bufs.filter.low,
                                    high: bufs.filter.high,
                                    freq: bufs.filter.freq,
                                    q: bufs.filter.q,
                                    order: bufs.filter.order,
                                    mains: bufs.filter.mains,
                                },
                            );
                        }
                    }
                    ToolId::Preprocess => {
                        if let Some(v) = preprocess_view.take() {
                            res.preprocess = preprocess::body(
                                ui,
                                v,
                                preprocess::PreprocessBuffers { rate: bufs.preprocess.rate },
                            );
                        }
                    }
                    ToolId::Crops => {
                        res.crop = crop::body(
                            ui,
                            input.crop_rows,
                            input.crop_selected,
                            input.duration,
                            input.crop_per_region,
                            crop::CropBuffers {
                                name: bufs.crop.name,
                                start: bufs.crop.start,
                                end: bufs.crop.end,
                            },
                        );
                    }
                    ToolId::Annotations => {
                        res.ann = annotations::body(
                            ui,
                            input.ann_rows,
                            input.ann_selected,
                            annotations::AnnView {
                                duration:      input.ann_view.duration,
                                annotate_mode: input.ann_view.annotate_mode,
                                preset:        input.ann_view.preset,
                                stamp_dur:     input.ann_view.stamp_dur,
                                auto_advance:  input.ann_view.auto_advance,
                                class_filter:  input.ann_view.class_filter,
                            },
                            annotations::EditBuffers {
                                onset:        bufs.ann.onset,
                                label:        bufs.ann.label,
                                duration:     bufs.ann.duration,
                                active_label: bufs.ann.active_label,
                                search:       bufs.ann.search,
                                rename_buf:   bufs.ann.rename_buf,
                            },
                        );
                    }
                });
                if toggled {
                    clicked_header = Some(id);
                }
            };

            match active_idx {
                Some(ai) => {
                    // 1. Any sections above the active one (top-down).
                    for &id in &visible[..ai] {
                        render_one(ui, id, SectionSlot::Top);
                    }
                    // 2. Any collapsed sections below the active one (docked
                    //    cleanly at the bottom in MRU order; egui stacks bottom
                    //    panels bottom-up so iterate in reverse).
                    for &id in visible[ai + 1..].iter().rev() {
                        render_one(ui, id, SectionSlot::Bottom);
                    }
                    // 3. The active expanded section fills 100% of remaining space.
                    render_one(ui, visible[ai], SectionSlot::Center);
                }
                None => {
                    // All sections collapsed: stack their headers neatly at top.
                    for &id in &visible {
                        render_one(ui, id, SectionSlot::Top);
                    }
                }
            }
        });

    if let Some(id) = clicked_header {
        if secs.is_open(id) {
            secs.set_open(id, false);
        } else {
            // Opening a collapsed section promotes it to the top and collapses others.
            secs.promote_and_focus(id);
        }
    }

    res
}

#[derive(Clone, Copy)]
enum SectionSlot {
    Top,
    Bottom,
    Center,
}

/// One foldable section rendered into a top, bottom, or center slot.
#[allow(clippy::too_many_arguments)]
fn section(
    ui:     &mut egui::Ui,
    id:     &str,
    glyph:  &str,
    title:  &str,
    open:   bool,
    slot:   SectionSlot,
    status: Option<StageStatus>,
    body:   impl FnOnce(&mut egui::Ui),
) -> bool {
    let mut toggled = false;
    let inner = |ui: &mut egui::Ui| {
        toggled = module_header(ui, glyph, title, open, status);
        if open {
            theme::drawer_body(ui, |ui| {
                body(ui);
            });
        }
    };

    match slot {
        SectionSlot::Center => {
            egui::CentralPanel::default()
                .frame(egui::Frame::none())
                .show_inside(ui, inner);
        }
        SectionSlot::Top => {
            let panel = egui::TopBottomPanel::top(egui::Id::new(id));
            let panel = if open {
                panel.resizable(true).default_height(DEFAULT_H).min_height(HEADER_H + ROW_H)
            } else {
                panel.exact_height(HEADER_H).resizable(false)
            };
            panel.frame(egui::Frame::none()).show_inside(ui, inner);
        }
        SectionSlot::Bottom => {
            egui::TopBottomPanel::bottom(egui::Id::new(id))
                .exact_height(HEADER_H)
                .resizable(false)
                .frame(egui::Frame::none())
                .show_inside(ui, inner);
        }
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

    // State LED, right-aligned to the drawer's PAD_X grid.
    if let Some(s) = status {
        let c = egui::pos2(rect.right() - theme::space::PAD_X - 3.0, cy);
        let col = s.color();
        if s != StageStatus::Off {
            p.circle_filled(c, 5.5, col.gamma_multiply(0.30));
        }
        p.circle_filled(c, 3.2, col);
        p.circle_stroke(c, 3.2, egui::Stroke::new(1.0, col.gamma_multiply(0.6)));
    }

    resp.clicked()
}
