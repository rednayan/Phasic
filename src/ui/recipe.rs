//! Recipe Workbench UI — a two-column **Wired Pipeline Flow + Stage Inspector**
//! over Phasic's exact canonical execution order:
//!
//! `Raw → 1·Bad-ch detect → 2·ZapLine-plus → 3·ASR/rASR → (↳ Spline interp) →
//!  4·Montage → 5·Auto-ICA → 6·IIR Filters → 7·Resample → 8·Normalize → Output`
//!
//! Purely a view: emits actions via [`RecipeResult`] and never mutates `App`
//! directly.  Side-by-side when the pane is `≥ 680 px` wide, auto-stacking
//! cleanly on narrow splits, with zero scroll-wheel hijacking and continuous
//! active signal-flow wiring (bypass rails around disabled stages).

use eframe::egui;
use egui::{Sense, Stroke, pos2, vec2};
use egui_phosphor::regular as icon;
use crate::app::DocId;
use crate::app::edits::AsrSpec;
use crate::dsp::{DetrendMode, FilterChain, FilterKind, FilterScope, FilterSpec};
use crate::ica::{IcaMethod, classify::IcThresholds};
use crate::interp::detect::BadThresholds;
use crate::recipe::{
    BadChannelAction, BadChannelSource, BadChannelStep, BadSegmentAction, BadSegmentStep,
    BatchFormat, BipolarPreset, ChannelPolicy, ChannelSetupStep, IcaRecipeStep, LineFreqMode,
    OutputStep, Recipe, RecipeMontage, RenameRule, RetypeRule, STAGE_COUNT, ScaleRule, StageId,
    TrimMode, ValidationContext, ValidationIssue, ValidationSeverity, VirtualBipolar, ZapLineStep,
    fmt_num,
};
use crate::signal::ChannelKind;
use super::theme::{self, UiExt};

/// Selectable Butterworth orders (matches the interactive Filters panel).
const ORDERS: [u32; 4] = [2, 4, 6, 8];

/// Common resample rate presets (Hz).
const RESAMPLE_PRESETS: [f32; 5] = [128.0, 200.0, 250.0, 256.0, 500.0];

/// Context about open documents, datasets, and recipe undo/dirty state.
pub(crate) struct RecipeContext<'a> {
    pub target_doc:     Option<DocId>,
    pub open_docs:      &'a [(DocId, String)],
    pub datasets:       &'a [(usize, String)],
    pub sfreq:          Option<f64>,
    pub duration_s:     Option<f64>,
    pub channel_names:  &'a [String],
    pub eeg_count:      Option<usize>,
    pub csd_positioned: Option<usize>,
    pub file_line_hz:   Option<f64>,
    pub mains_hz:       f64,
    pub can_undo:       bool,
    pub can_redo:       bool,
    pub dirty:          bool,
    pub dataset_powerlines: &'a [(u32, usize)],
    pub dataset_sfreqs:     &'a [(u32, usize)],
}

/// Working edit buffers owned by `RecipeView`.
pub(crate) struct RecipeBuffers<'a> {
    pub selected_stage:  &'a mut StageId,
    pub show_methods:    &'a mut bool,
    pub methods_tab:     &'a mut usize,
    pub name:            &'a mut String,
    pub description:     &'a mut String,
    pub author:          &'a mut String,
    pub notes:           &'a mut String,
    pub selected:        &'a mut Option<usize>,
    pub cutoff:          &'a mut f64,
    pub low:             &'a mut f64,
    pub high:            &'a mut f64,
    pub freq:            &'a mut f64,
    pub q:               &'a mut f64,
    pub order:           &'a mut u32,
    pub asr_cutoff:      &'a mut f64,
    pub asr_calib_len:   &'a mut f64,
    pub asr_calib_start: &'a mut f64,
    pub resample_rate:   &'a mut f64,
    pub csd_lambda_exp:  &'a mut f64,
    pub csd_stiffness:   &'a mut u32,
    pub csd_legendre:    &'a mut usize,
    pub csd_radius_cm:   &'a mut f64,
    pub ref_input:       &'a mut String,
    pub bip_a_input:     &'a mut String,
    pub bip_b_input:     &'a mut String,
    pub ica_k_buf:          &'a mut usize,
    pub zap_k_buf:          &'a mut usize,
    pub retype_pat:         &'a mut String,
    pub retype_kind:        &'a mut ChannelKind,
    pub rename_from:        &'a mut String,
    pub rename_to:          &'a mut String,
    pub drop_pat:           &'a mut String,
    pub vbip_name:          &'a mut String,
    pub vbip_pos:           &'a mut String,
    pub vbip_neg:           &'a mut String,
    pub vbip_kind:          &'a mut ChannelKind,
    pub scale_pat:          &'a mut String,
    pub scale_factor:       &'a mut f64,
    pub bad_flat_uv:        &'a mut f64,
    pub bad_noisy_z:        &'a mut f64,
    pub bad_noisy_factor:   &'a mut f64,
    pub bad_hf_z:           &'a mut f64,
    pub bad_line_ratio:     &'a mut f64,
    pub bad_corr_bad_frac:  &'a mut f64,
    pub ica_max_reject_pct: &'a mut f64,
    pub ic_eog_r:           &'a mut f64,
    pub ic_ecg_r:           &'a mut f64,
    pub ic_focal_frac:      &'a mut f64,
    pub ic_line_peak_db:    &'a mut f64,
    pub ic_muscle_slope:    &'a mut f64,
    pub bode_scope:         &'a mut Option<FilterScope>,
    pub norm_clamp_buf:     &'a mut f64,
    pub edge_start:         &'a mut f64,
    pub edge_end:           &'a mut f64,
    pub ev_start:           &'a mut String,
    pub ev_end:             &'a mut String,
    pub ev_pad_before:      &'a mut f64,
    pub ev_pad_after:       &'a mut f64,
    pub seg_ptp_uv:         &'a mut f64,
    pub seg_flat_uv:        &'a mut f64,
    pub seg_win_s:          &'a mut f64,
    pub seg_pad_s:          &'a mut f64,
    pub seg_min_ch:         &'a mut usize,
}

/// Actions emitted by the Recipe Workbench this frame.
#[derive(Default)]
pub(crate) struct RecipeResult {
    // ── Meta / App-level ──────────────────────────────────────────────────────
    pub set_target:              Option<DocId>,
    pub undo:                    bool,
    pub redo:                    bool,
    pub extract:                 bool,
    pub apply:                   bool,
    pub apply_all:               bool,
    pub run_batch:               Option<usize>,
    pub save:                    bool,
    pub load:                    bool,
    pub load_preset:             Option<Recipe>,
    pub clear_all:               bool,
    pub convert_legacy_montage:  bool,
    // ── Metadata ──────────────────────────────────────────────────────────────
    pub set_name:                Option<String>,
    pub set_description:         Option<String>,
    pub set_author:              Option<String>,
    pub set_notes:               Option<String>,
    // ── Stage edits ───────────────────────────────────────────────────────────
    pub set_channel_setup:       Option<ChannelSetupStep>,
    pub set_badchan:             Option<BadChannelStep>,
    pub set_zapline:             Option<ZapLineStep>,
    pub disable_overlap_notches: Option<f64>,
    pub set_asr:                 Option<AsrSpec>,
    pub set_montage:             Option<Option<RecipeMontage>>,
    pub set_ica:                 Option<IcaRecipeStep>,
    pub set_detrend:             Option<DetrendMode>,
    pub set_detrend_scope:       Option<FilterScope>,
    pub set_filter_scope:        Option<FilterScope>,
    pub set_notch_auto:          Option<bool>,
    pub set_filters:             Option<Vec<FilterSpec>>,
    pub filter_add:              Option<FilterKind>,
    pub filter_add_harmonics:    Option<(f64, f64)>,
    pub filter_select:           Option<usize>,
    pub filter_toggle:           Option<usize>,
    pub filter_delete:           Option<usize>,
    pub filter_set_kind:         Option<(usize, FilterKind)>,
    pub filter_set_scope:        Option<(usize, Option<FilterScope>)>,
    pub filter_reorder:          Option<(usize, usize)>,
    pub set_resample:            Option<Option<f32>>,
    pub set_early_resample:      Option<bool>,
    pub set_normalize:           Option<crate::io::Normalize>,
    pub set_normalize_scope:     Option<FilterScope>,
    pub set_normalize_clamp:     Option<Option<f32>>,
    pub set_trim:                Option<TrimMode>,
    pub set_bad_segments:        Option<BadSegmentStep>,
    pub set_output:              Option<OutputStep>,
}

/// Render the Recipe Workbench pane.
pub(crate) fn body(
    ui:       &mut egui::Ui,
    recipe:   &Recipe,
    ctx_info: &RecipeContext<'_>,
    mut bufs: RecipeBuffers<'_>,
) -> RecipeResult {
    let mut res = RecipeResult::default();
    let sel = bufs.selected.filter(|&i| i < recipe.filters.len());

    let val_ctx = ValidationContext {
        sfreq:              ctx_info.sfreq,
        duration_s:         ctx_info.duration_s,
        channel_names:      ctx_info.channel_names,
        eeg_count:          ctx_info.eeg_count,
        csd_positioned:     ctx_info.csd_positioned,
        file_line_hz:       ctx_info.file_line_hz,
        app_mains_hz:       ctx_info.mains_hz,
        dataset_powerlines: ctx_info.dataset_powerlines,
        dataset_sfreqs:     ctx_info.dataset_sfreqs,
    };
    let issues = recipe.validate(&val_ctx);

    theme::pane_bar(ui, |ui| {
        header(ui, recipe, ctx_info, &issues, &mut bufs, &mut res);
    });

    let avail = ui.available_rect_before_wrap();
    let side_by_side = avail.width() >= 680.0;

    egui::Frame::none()
        .fill(theme::surface())
        .inner_margin(egui::Margin::symmetric(theme::space::MD, theme::space::SM))
        .show(ui, |ui| {
            if side_by_side {
                let flow_w = (avail.width() * 0.40).clamp(256.0, 350.0);
                let insp_w = (ui.available_width() - flow_w - theme::space::LG).max(240.0);
                ui.horizontal_top(|ui| {
                    ui.spacing_mut().item_spacing.x = theme::space::LG;
                    ui.allocate_ui_with_layout(
                        vec2(flow_w, ui.available_height()),
                        egui::Layout::top_down(egui::Align::LEFT),
                        |ui| {
                            ui.set_min_width(flow_w);
                            ui.set_max_width(flow_w);
                            egui::ScrollArea::vertical()
                                .id_salt("recipe_flow_scroll")
                                .auto_shrink([false, false])
                                .show(ui, |ui| {
                                    ui.set_max_width(flow_w - 6.0);
                                    pipeline_flow(ui, recipe, ctx_info, &issues, &mut bufs, &mut res);
                                });
                        },
                    );
                    ui.allocate_ui_with_layout(
                        vec2(insp_w, ui.available_height()),
                        egui::Layout::top_down(egui::Align::LEFT),
                        |ui| {
                            ui.set_min_width(insp_w);
                            ui.set_max_width(insp_w);
                            egui::ScrollArea::vertical()
                                .id_salt("recipe_insp_scroll")
                                .auto_shrink([false, false])
                                .show(ui, |ui| {
                                    ui.set_max_width(insp_w - 6.0);
                                    stage_inspector(ui, recipe, ctx_info, &issues, sel, &mut bufs, &mut res);
                                });
                        },
                    );
                });
            } else {
                egui::ScrollArea::vertical()
                    .id_salt("recipe_stacked_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        pipeline_flow(ui, recipe, ctx_info, &issues, &mut bufs, &mut res);
                        ui.add_space(theme::space::MD);
                        ui.separator();
                        ui.add_space(theme::space::MD);
                        stage_inspector(ui, recipe, ctx_info, &issues, sel, &mut bufs, &mut res);
                    });
            }
        });

    res
}

// ── Header Bar ────────────────────────────────────────────────────────────────

fn header(
    ui:       &mut egui::Ui,
    recipe:   &Recipe,
    ctx_info: &RecipeContext<'_>,
    issues:   &[ValidationIssue],
    bufs:     &mut RecipeBuffers<'_>,
    res:      &mut RecipeResult,
) {
    // Row 1: Name + Active badge + Undo/Redo + Target doc + Preflight status pill.
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(theme::space::GAP, theme::space::XS);
        ui.muted_label("Recipe");
        let name_r = ui.add(
            egui::TextEdit::singleline(bufs.name)
                .desired_width(172.0)
                .hint_text("Recipe name"),
        );
        if name_r.changed() && *bufs.name != recipe.name {
            res.set_name = Some(bufs.name.clone());
        }
        if ctx_info.dirty {
            ui.label(egui::RichText::new("●").small().color(theme::warn()))
                .on_hover_text("Unsaved changes to working recipe");
        }
        let active = recipe.active_stage_count();
        let val_col = if active > 0 { theme::accent_active() } else { theme::text_muted() };
        let _ = theme::chip_kv(ui, "Active", theme::text_muted(), &format!("{active}/{STAGE_COUNT}"), val_col);

        theme::bar_divider(ui);
        if ui.add_enabled(ctx_info.can_undo, egui::Button::new(icon::ARROW_U_UP_LEFT))
            .on_hover_text("Undo recipe edit")
            .clicked()
        {
            res.undo = true;
        }
        if ui.add_enabled(ctx_info.can_redo, egui::Button::new(icon::ARROW_U_UP_RIGHT))
            .on_hover_text("Redo recipe edit")
            .clicked()
        {
            res.redo = true;
        }

        theme::bar_divider(ui);
        ui.muted_label("Target");
        if ctx_info.open_docs.is_empty() {
            ui.faint_label("No file open");
        } else {
            let cur_name = ctx_info.target_doc
                .and_then(|id| ctx_info.open_docs.iter().find(|(d, _)| *d == id))
                .map(|(_, n)| n.as_str())
                .unwrap_or("Select file…");
            egui::ComboBox::from_id_salt("recipe_target_doc")
                .width(170.0)
                .selected_text(cur_name)
                .show_ui(ui, |ui| {
                    for (id, name) in ctx_info.open_docs {
                        if ui.selectable_label(ctx_info.target_doc == Some(*id), name).clicked() {
                            res.set_target = Some(*id);
                        }
                    }
                });
        }

        let n_warn = issues.iter()
            .filter(|i| matches!(i.severity, ValidationSeverity::Warn | ValidationSeverity::Error))
            .count();
        if n_warn > 0 {
            let col = if issues.iter().any(|i| i.severity == ValidationSeverity::Error) {
                theme::error()
            } else {
                theme::warn()
            };
            if ui.add(egui::Button::new(
                egui::RichText::new(format!("{}  {n_warn}", icon::WARNING)).small().color(col),
            ).frame(false))
                .on_hover_text("Click to jump to the first preflight warning")
                .clicked()
            {
                if let Some(first) = issues.iter().find(|i| matches!(i.severity, ValidationSeverity::Warn | ValidationSeverity::Error)) {
                    *bufs.selected_stage = first.stage;
                    *bufs.show_methods = false;
                }
            }
        }
    });

    ui.add_space(theme::space::XS);

    // Row 2: Presets · Extract · Apply · Apply all · Run BIDS · Save / Load · Methods · Reset.
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(theme::space::GAP, theme::space::XS);
        ui.menu_button(format!("{}  Presets", icon::SPARKLE), |ui| {
            ui.set_min_width(280.0);
            for (title, sub, preset) in Recipe::presets(ctx_info.mains_hz) {
                if ui.button(title).on_hover_text(sub).clicked() {
                    res.load_preset = Some(preset);
                    ui.close_menu();
                }
            }
        }).response.on_hover_text("Load a literature-grounded EEG preprocessing template");

        let has_target = ctx_info.target_doc.is_some();
        if ui.add_enabled(has_target, egui::Button::new(format!("{}  Extract", icon::DOWNLOAD_SIMPLE)))
            .on_hover_text("Capture the target file's current processing steps as a portable recipe")
            .clicked()
        {
            res.extract = true;
        }
        if ui.add_enabled(has_target, egui::Button::new(
            egui::RichText::new(format!("{}  Apply", icon::PLAY))
                .color(if has_target { theme::on_accent() } else { theme::text_muted() }),
        ).fill(if has_target { theme::accent() } else { theme::panel() }))
            .on_hover_text("Apply this recipe to the target file (single undoable step)")
            .clicked()
        {
            res.apply = true;
        }
        if ctx_info.open_docs.len() >= 2 {
            if ui.button(format!("{}  Apply all ({})", icon::PLAY_CIRCLE, ctx_info.open_docs.len()))
                .on_hover_text("Apply this recipe to every open recording")
                .clicked()
            {
                res.apply_all = true;
            }
        }
        if !ctx_info.datasets.is_empty() {
            if ctx_info.datasets.len() == 1 {
                let (di, ref ds_name) = ctx_info.datasets[0];
                if ui.button(egui::RichText::new(format!("{}  Run BIDS…", icon::FOLDERS)).color(theme::accent()))
                    .on_hover_text(format!("Run this recipe across BIDS dataset “{ds_name}”"))
                    .clicked()
                {
                    res.run_batch = Some(di);
                }
            } else {
                ui.menu_button(
                    egui::RichText::new(format!("{}  Run BIDS…", icon::FOLDERS)).color(theme::accent()),
                    |ui| {
                        for (di, ds_name) in ctx_info.datasets {
                            if ui.button(ds_name).clicked() {
                                res.run_batch = Some(*di);
                                ui.close_menu();
                            }
                        }
                    },
                );
            }
        }

        theme::bar_divider(ui);
        if ui.button(format!("{}  Save…", icon::FLOPPY_DISK))
            .on_hover_text("Save recipe to .json (v2 portable format)")
            .clicked()
        {
            res.save = true;
        }
        if ui.button(format!("{}  Load…", icon::FOLDER_OPEN))
            .on_hover_text("Load a recipe .json (supports v1 auto-migration)")
            .clicked()
        {
            res.load = true;
        }

        theme::bar_divider(ui);
        if ui.selectable_label(*bufs.show_methods, format!("{}  Methods / JSON", icon::FILE_TEXT))
            .on_hover_text("View copyable publication Methods paragraph & recipe JSON")
            .clicked()
        {
            *bufs.show_methods = !*bufs.show_methods;
        }
        if ui.button(egui::RichText::new(format!("{}  Reset", icon::TRASH)).color(theme::error()))
            .on_hover_text("Reset all stages to off (undoable)")
            .clicked()
        {
            res.clear_all = true;
        }
    });
}

// ── Left Column: Honest Wired Pipeline Flow ──────────────────────────────────

fn pipeline_flow(
    ui:       &mut egui::Ui,
    recipe:   &Recipe,
    ctx_info: &RecipeContext<'_>,
    issues:   &[ValidationIssue],
    bufs:     &mut RecipeBuffers<'_>,
    res:      &mut RecipeResult,
) {
    ui.horizontal(|ui| {
        ui.label(egui::RichText::new("PIPELINE EXECUTION ORDER").small().strong().color(theme::text_muted()));
    });
    ui.add_space(theme::space::XS);

    // Reserve a left rail (`RAIL_W`) where we paint the continuous active signal wire
    // + bypass rails after recording every card's vertical center.
    const RAIL_W: f32 = 22.0;
    let rail_x = ui.cursor().left() + 9.0;
    let mut anchors: Vec<(StageId, f32, bool)> = Vec::with_capacity(StageId::ALL.len());

    for &stage in &StageId::ALL {
        let on = recipe.stage_enabled(stage);
        let selected = !*bufs.show_methods && *bufs.selected_stage == stage;
        let stage_warn = issues.iter()
            .filter(|i| i.stage == stage && matches!(i.severity, ValidationSeverity::Warn | ValidationSeverity::Error))
            .max_by_key(|i| if i.severity == ValidationSeverity::Error { 2 } else { 1 });

        let card_rect = ui.horizontal(|ui| {
            ui.add_space(RAIL_W);
            let card_w = (ui.available_width() - 2.0).max(160.0);
            let fill = if selected {
                theme::accent_weak()
            } else if on {
                theme::panel()
            } else {
                theme::bg()
            };
            let stroke_col = if selected {
                theme::accent()
            } else if on {
                theme::border_strong()
            } else {
                theme::border()
            };
            let fr = egui::Frame::none()
                .fill(fill)
                .stroke(Stroke::new(if selected { 1.5 } else { 1.0 }, stroke_col))
                .rounding(theme::RADIUS)
                .inner_margin(egui::Margin::symmetric(theme::space::MD, 4.0))
                .show(ui, |ui| {
                    let inner_w = (card_w - 2.0 * theme::space::MD).max(120.0);
                    ui.vertical(|ui| {
                        ui.set_min_width(inner_w);
                        ui.set_max_width(inner_w);
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = theme::space::SM;
                            // Independent quick enable checkbox for toggleable stages.
                            match stage {
                                StageId::BadChannels => {
                                    let mut v = recipe.bad_channels.enabled;
                                    if ui.checkbox(&mut v, "").changed() {
                                        res.set_badchan = Some(BadChannelStep { enabled: v, ..recipe.bad_channels });
                                    }
                                }
                                StageId::ZapLine => {
                                    let mut v = recipe.zapline.enabled;
                                    if ui.checkbox(&mut v, "").changed() {
                                        res.set_zapline = Some(ZapLineStep { enabled: v, ..recipe.zapline });
                                    }
                                }
                                StageId::Asr => {
                                    let mut v = recipe.asr.enabled;
                                    if ui.checkbox(&mut v, "").changed() {
                                        res.set_asr = Some(AsrSpec { enabled: v, ..recipe.asr });
                                    }
                                }
                                StageId::Ica => {
                                    let mut v = recipe.ica.enabled;
                                    if ui.checkbox(&mut v, "").changed() {
                                        res.set_ica = Some(IcaRecipeStep { enabled: v, ..recipe.ica });
                                    }
                                }
                                StageId::Resample => {
                                    let mut v = recipe.preprocess.resample_hz.is_some();
                                    if ui.checkbox(&mut v, "").changed() {
                                        let rate = (*bufs.resample_rate).clamp(16.0, 4096.0) as f32;
                                        res.set_resample = Some(v.then_some(rate));
                                    }
                                }
                                _ => {}
                            }

                            // Title + step number.
                            let title = match stage.step_num() {
                                Some(n) => format!("{n} · {}", stage.label()),
                                None    => stage.label().to_string(),
                            };
                            let tcol = if selected {
                                theme::accent_active()
                            } else if on {
                                theme::text_primary()
                            } else {
                                theme::text_muted()
                            };
                            ui.label(egui::RichText::new(title).strong().color(tcol));

                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if let Some(iss) = stage_warn {
                                    let wc = if iss.severity == ValidationSeverity::Error { theme::error() } else { theme::warn() };
                                    ui.label(egui::RichText::new(icon::WARNING).small().color(wc))
                                        .on_hover_text(&iss.message);
                                }
                            });
                        });
                        let summary = stage_summary(stage, recipe, ctx_info);
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(summary)
                                    .small()
                                    .color(if on { theme::text_muted() } else { theme::text_faint() }),
                            ).truncate(),
                        );
                    });
                });
            let resp = ui.interact(
                fr.response.rect,
                ui.id().with(("recipe_stage_card", stage)),
                Sense::click(),
            ).on_hover_cursor(egui::CursorIcon::PointingHand);
            if resp.clicked() {
                *bufs.selected_stage = stage;
                *bufs.show_methods = false;
            }
            fr.response.rect
        }).inner;

        anchors.push((stage, card_rect.center().y, on));
        ui.add_space(4.0);

        // Inline Early-resample link pill right after Channel setup when enabled.
        if stage == StageId::Channels && recipe.preprocess.early_resample {
            if let Some(hz) = recipe.preprocess.resample_hz {
                ui.horizontal(|ui| {
                    ui.add_space(RAIL_W + 4.0);
                    let link = ui.add(
                        egui::Label::new(
                            egui::RichText::new(format!(
                                "{}  Early resample to {} Hz (from step 8)",
                                icon::ARROW_ELBOW_DOWN_RIGHT, fmt_num(hz as f64),
                            ))
                            .small()
                            .color(theme::accent()),
                        ).sense(Sense::click()),
                    ).on_hover_cursor(egui::CursorIcon::PointingHand)
                     .on_hover_text("Early polyphase downsampling runs here in BIDS batch runs before ZapLine, ASR, and ICA.");
                    if link.clicked() {
                        *bufs.selected_stage = StageId::Resample;
                        *bufs.show_methods = false;
                    }
                });
                ui.add_space(4.0);
            }
        }

        // Linked bad-channel handling indicator right after ASR so the exact 2-phase
        // execution is completely transparent.
        if stage == StageId::Asr && recipe.bad_channels.enabled {
            let (msg, tip) = match recipe.bad_channels.action {
                BadChannelAction::Interpolate => (
                    format!("{}  Spline-interpolate flagged bad channels (from step 2)", icon::ARROW_ELBOW_DOWN_RIGHT),
                    "Flagged bad channels are excluded from ZapLine & ASR above, then reconstructed here before Montage.",
                ),
                BadChannelAction::FlagOnly => (
                    format!("{}  Flagged bad channels kept excluded (no interpolation)", icon::ARROW_ELBOW_DOWN_RIGHT),
                    "Flagged bad channels remain excluded from CAR/ICA and are recorded as status = bad in _channels.tsv.",
                ),
                BadChannelAction::Drop => (
                    format!("{}  Flagged bad channels dropped on export", icon::ARROW_ELBOW_DOWN_RIGHT),
                    "Flagged bad channels are excluded from ZapLine/ASR/CAR/ICA and omitted from exported outputs.",
                ),
            };
            ui.horizontal(|ui| {
                ui.add_space(RAIL_W + 4.0);
                let link = ui.add(
                    egui::Label::new(egui::RichText::new(msg).small().color(theme::accent()))
                        .sense(Sense::click()),
                ).on_hover_cursor(egui::CursorIcon::PointingHand)
                 .on_hover_text(tip);
                if link.clicked() {
                    *bufs.selected_stage = StageId::BadChannels;
                    *bufs.show_methods = false;
                }
            });
            ui.add_space(4.0);
        }
    }

    // Paint the continuous active signal-flow spine along `rail_x`:
    // - Always solid `theme::accent()` connecting consecutive active stages so signal
    //   never appears broken.
    // - Disabled stages get a hollow muted bypass node on the rail.
    let p = ui.painter();
    if anchors.len() >= 2 {
        let top_y = anchors.first().unwrap().1;
        let bot_y = anchors.last().unwrap().1;
        p.line_segment(
            [pos2(rail_x, top_y), pos2(rail_x, bot_y)],
            Stroke::new(2.0, theme::accent()),
        );
        for &(stage, cy, on) in &anchors {
            let selected = !*bufs.show_methods && *bufs.selected_stage == stage;
            let c = pos2(rail_x, cy);
            if on {
                let r = if selected { 5.5 } else { 4.2 };
                p.circle_filled(c, r, theme::accent());
                if selected {
                    p.circle_stroke(c, r + 2.0, Stroke::new(1.5, theme::accent_weak()));
                }
            } else {
                p.circle_filled(c, 3.8, theme::surface());
                p.circle_stroke(c, 3.8, Stroke::new(1.5, theme::border_strong()));
            }
        }
    }
}

fn stage_summary(stage: StageId, r: &Recipe, ctx: &RecipeContext<'_>) -> String {
    match stage {
        StageId::Input => {
            if let Some(fs) = ctx.sfreq {
                let ch = ctx.channel_names.len();
                let line = ctx.file_line_hz.map(|f| format!(" · {f:.0} Hz mains")).unwrap_or_default();
                format!("{fs:.0} Hz · {ch} ch{line}")
            } else {
                "Portable template (no file bound)".to_string()
            }
        }
        StageId::Channels => {
            if r.channel_setup.is_active() {
                let mut parts = Vec::new();
                if !r.channel_setup.retype.is_empty() { parts.push(format!("{} retype", r.channel_setup.retype.len())); }
                if !r.channel_setup.derive_bipolar.is_empty() { parts.push(format!("{} aux bip", r.channel_setup.derive_bipolar.len())); }
                if !r.channel_setup.drop.is_empty() { parts.push(format!("{} drop", r.channel_setup.drop.len())); }
                if !r.channel_setup.rename.is_empty() { parts.push(format!("{} rename", r.channel_setup.rename.len())); }
                if !r.channel_setup.scale.is_empty() { parts.push(format!("{} scale", r.channel_setup.scale.len())); }
                parts.join(" · ")
            } else {
                "Bypassed".to_string()
            }
        }
        StageId::BadChannels => {
            if r.bad_channels.enabled {
                format!(
                    "{} · {} · cap {:.0}%",
                    r.bad_channels.source.label(),
                    r.bad_channels.action.label(),
                    r.bad_channels.max_bad_frac * 100.0,
                )
            } else {
                "Bypassed".to_string()
            }
        }
        StageId::ZapLine => {
            if r.zapline.enabled {
                let hz = match r.zapline.line_mode {
                    LineFreqMode::AutoFromBids { fallback_hz } => format!("Auto ({fallback_hz:.0} Hz)"),
                    LineFreqMode::Fixed(f) => format!("{f:.0} Hz"),
                };
                let mode = if r.zapline.adaptive { "adaptive" } else { "single" };
                let comp = r.zapline.n_remove.map_or("auto k".into(), |k| format!("k={k}"));
                format!("{hz} · {mode} · {comp}")
            } else {
                "Bypassed".to_string()
            }
        }
        StageId::Asr => {
            if r.asr.enabled {
                let m = match r.asr.metric {
                    crate::asr::AsrMetric::Euclidean  => "Eucl",
                    crate::asr::AsrMetric::Riemannian => "rASR",
                };
                let cal = match r.asr.calib_start_s {
                    None    => "Auto".to_string(),
                    Some(s) => format!("Manual {s:.0}s+{:.0}s", r.asr.calib_len_s),
                };
                format!("{m} · {:.1} σ · {cal}", r.asr.cutoff)
            } else {
                "Bypassed".to_string()
            }
        }
        StageId::Montage => {
            r.montage.as_ref().map_or_else(|| "Bypassed (raw)".to_string(), RecipeMontage::short_label)
        }
        StageId::Ica => {
            if r.ica.enabled {
                format!("{} · reject {}", r.ica.method.label(), r.ica.reject.summary())
            } else {
                "Bypassed".to_string()
            }
        }
        StageId::Filters => {
            let mut parts: Vec<String> = Vec::new();
            if r.preprocess.detrend.is_on() {
                parts.push(format!("Detrend {}", r.preprocess.detrend.label()));
            }
            let active: Vec<String> = r.filters.iter().filter(|f| f.enabled).map(|f| {
                match f.scope {
                    Some(sc) => format!("[{}] {}", sc.label(), describe(&f.kind)),
                    None     => describe(&f.kind),
                }
            }).collect();
            if !active.is_empty() {
                let has_per = r.filters.iter().any(|f| f.enabled && f.scope.is_some());
                if has_per {
                    parts.push(active.join(" · "));
                } else {
                    parts.push(format!("{} · {}", r.filter_scope.label(), active.join(" · ")));
                }
            }
            if parts.is_empty() { "Bypassed".to_string() } else { parts.join(" · ") }
        }
        StageId::Resample => {
            match r.preprocess.resample_hz {
                Some(hz) if r.preprocess.early_resample => format!("{} Hz · Early (before ZapLine)", fmt_num(hz as f64)),
                Some(hz) => format!("{} Hz · polyphase FIR", fmt_num(hz as f64)),
                None     => "Bypassed".to_string(),
            }
        }
        StageId::Normalize => {
            let clamp_s = match r.preprocess.normalize_clamp {
                Some(c) => format!("±{}", fmt_num(c as f64)),
                None    => "unclamped".to_string(),
            };
            match r.preprocess.normalize {
                crate::io::Normalize::Off    => "Bypassed (keep µV)".to_string(),
                crate::io::Normalize::Robust => format!("{} · Robust · {clamp_s}", r.preprocess.normalize_scope.label()),
                crate::io::Normalize::ZScore => format!("{} · Z-score · {clamp_s}", r.preprocess.normalize_scope.label()),
            }
        }
        StageId::Trim => {
            let mut parts = Vec::new();
            match &r.trim {
                TrimMode::Off => {}
                TrimMode::Edge { start_s, end_s } if *start_s > 0.0 || *end_s > 0.0 => {
                    parts.push(format!("Trim {}s / {}s", fmt_num(*start_s), fmt_num(*end_s)));
                }
                TrimMode::EventWindow { .. } => parts.push("Event window".into()),
                _ => {}
            }
            if r.bad_segments.enabled {
                parts.push(format!("BAD segs ({})", r.bad_segments.action.label()));
            }
            if parts.is_empty() { "Bypassed".to_string() } else { parts.join(" · ") }
        }
        StageId::Output => {
            let sc = if r.output.write_bids_sidecars { " · BIDS sidecars" } else { "" };
            format!("{} · {}{sc}", r.output.channel_policy.label(), r.output.format.label())
        }
    }
}

// ── Right Column: Spacious Stage Inspector + Methods Drawer + Preflight ──────

#[allow(clippy::too_many_arguments)]
fn stage_inspector(
    ui:       &mut egui::Ui,
    recipe:   &Recipe,
    ctx_info: &RecipeContext<'_>,
    issues:   &[ValidationIssue],
    sel:      Option<usize>,
    bufs:     &mut RecipeBuffers<'_>,
    res:      &mut RecipeResult,
) {
    if *bufs.show_methods {
        methods_drawer(ui, recipe, bufs);
        return;
    }

    let stage = *bufs.selected_stage;
    ui.horizontal(|ui| {
        let heading = match stage.step_num() {
            Some(n) => format!("Stage {n} · {}", stage.label()),
            None    => stage.label().to_string(),
        };
        ui.label(egui::RichText::new(heading).size(theme::text::HEADING).strong().color(theme::text_primary()));
    });
    ui.add_space(theme::space::XS);
    ui.separator();
    ui.add_space(theme::space::SM);

    match stage {
        StageId::Input       => inspect_input(ui, recipe, ctx_info, bufs, res),
        StageId::Channels    => inspect_channels(ui, recipe, bufs, res),
        StageId::BadChannels => inspect_badchan(ui, recipe, bufs, res),
        StageId::ZapLine     => inspect_zapline(ui, recipe, ctx_info, bufs, res),
        StageId::Asr         => inspect_asr(ui, recipe, ctx_info, bufs, res),
        StageId::Montage     => inspect_montage(ui, recipe, ctx_info, bufs, res),
        StageId::Ica         => inspect_ica(ui, recipe, bufs, res),
        StageId::Filters     => inspect_filters(ui, recipe, ctx_info, sel, bufs, res),
        StageId::Resample    => inspect_resample(ui, recipe, ctx_info, bufs, res),
        StageId::Normalize   => inspect_normalize(ui, recipe, bufs, res),
        StageId::Trim        => inspect_trim(ui, recipe, bufs, res),
        StageId::Output      => inspect_output(ui, recipe, res),
    }

    ui.add_space(theme::space::MD);
    preflight_card(ui, issues, bufs);
}

fn methods_drawer(ui: &mut egui::Ui, recipe: &Recipe, bufs: &mut RecipeBuffers<'_>) {
    ui.horizontal(|ui| {
        if let Some(i) = theme::segmented(ui, &["Methods paragraph", "Recipe JSON"], *bufs.methods_tab) {
            *bufs.methods_tab = i;
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.button(icon::X).on_hover_text("Back to stage inspector").clicked() {
                *bufs.show_methods = false;
            }
            let text = if *bufs.methods_tab == 0 {
                recipe.methods_text()
            } else {
                serde_json::to_string_pretty(recipe).unwrap_or_default()
            };
            if ui.button(format!("{}  Copy", icon::COPY))
                .on_hover_text("Copy to clipboard")
                .clicked()
            {
                ui.ctx().copy_text(text);
            }
        });
    });
    ui.add_space(theme::space::SM);
    let mut text = if *bufs.methods_tab == 0 {
        recipe.methods_text()
    } else {
        serde_json::to_string_pretty(recipe).unwrap_or_default()
    };
    let mut te = egui::TextEdit::multiline(&mut text)
        .desired_width(f32::INFINITY)
        .desired_rows(14);
    if *bufs.methods_tab == 1 {
        te = te.code_editor();
    }
    ui.add_enabled(true, te);
    ui.add_space(theme::space::XS);
    ui.faint_label("Automatically generated from the current recipe parameters (also written to methods.txt & recipe.json on BIDS batch runs).");
}

fn inspect_input(
    ui:       &mut egui::Ui,
    recipe:   &Recipe,
    ctx_info: &RecipeContext<'_>,
    bufs:     &mut RecipeBuffers<'_>,
    res:      &mut RecipeResult,
) {
    theme::card(ui, |ui| {
        ui.muted_label("Recipe metadata");
        ui.add_space(theme::space::XS);
        ui.horizontal(|ui| {
            ui.add_sized([78.0, theme::CONTROL_H], egui::Label::new(egui::RichText::new("Description").small().color(theme::text_muted())));
            if ui.add(egui::TextEdit::singleline(bufs.description).desired_width(f32::INFINITY).hint_text("Short summary of pipeline purpose")).changed()
                && *bufs.description != recipe.description
            {
                res.set_description = Some(bufs.description.clone());
            }
        });
        ui.horizontal(|ui| {
            ui.add_sized([78.0, theme::CONTROL_H], egui::Label::new(egui::RichText::new("Author").small().color(theme::text_muted())));
            if ui.add(egui::TextEdit::singleline(bufs.author).desired_width(f32::INFINITY).hint_text("Lab / researcher name")).changed()
                && *bufs.author != recipe.author
            {
                res.set_author = Some(bufs.author.clone());
            }
        });
        ui.add_space(theme::space::XS);
        ui.muted_label("Notes");
        if ui.add(egui::TextEdit::multiline(bufs.notes).desired_width(f32::INFINITY).desired_rows(3).hint_text("Protocol notes, dataset assumptions, references…")).changed()
            && *bufs.notes != recipe.notes
        {
            res.set_notes = Some(bufs.notes.clone());
        }
    });
    ui.add_space(theme::space::SM);
    theme::card(ui, |ui| {
        ui.muted_label("Target recording context");
        ui.add_space(theme::space::XS);
        if let Some(fs) = ctx_info.sfreq {
            let dur = ctx_info.duration_s.map(|d| format!(" · {d:.1} s")).unwrap_or_default();
            let eeg = ctx_info.eeg_count.map(|e| format!(" · {e} scalp EEG")).unwrap_or_default();
            let line = ctx_info.file_line_hz.map(|f| format!(" · {f:.0} Hz mains")).unwrap_or_default();
            ui.label(format!("{fs:.0} Hz · {} ch{eeg}{dur}{line}", ctx_info.channel_names.len()));
        } else {
            ui.faint_label("No recording bound. Recipes remain fully editable and can be saved or run directly on a BIDS dataset.");
        }
    });
}

fn kind_label(k: ChannelKind) -> &'static str {
    match k {
        ChannelKind::Eeg   => "EEG",
        ChannelKind::Eog   => "EOG",
        ChannelKind::Emg   => "EMG",
        ChannelKind::Ecg   => "ECG",
        ChannelKind::Resp  => "Resp",
        ChannelKind::Misc  => "Misc",
        _                  => "Other",
    }
}

const CHANNEL_KINDS: [ChannelKind; 6] = [
    ChannelKind::Eeg,
    ChannelKind::Eog,
    ChannelKind::Emg,
    ChannelKind::Ecg,
    ChannelKind::Resp,
    ChannelKind::Misc,
];

fn inspect_channels(
    ui:     &mut egui::Ui,
    recipe: &Recipe,
    bufs:   &mut RecipeBuffers<'_>,
    res:    &mut RecipeResult,
) {
    let mut step = recipe.channel_setup.clone();
    let mut changed = false;

    ui.faint_label("Portable per-channel preparation rules resolved by name or * wildcard before bad-channel detection, spatial cleaning, and filtering.");
    ui.add_space(theme::space::SM);

    // 1. Retype modality rules
    theme::card(ui, |ui| {
        ui.muted_label("Retype channel modality (e.g. EXG1 → EOG, EXG5 → ECG)");
        ui.add_space(theme::space::XS);
        let mut del = None;
        for (i, r) in step.retype.iter().enumerate() {
            ui.horizontal(|ui| {
                ui.label(format!("{}  →  {}", r.pattern, kind_label(r.kind)));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.add(egui::Button::new(icon::X).frame(false)).clicked() { del = Some(i); }
                });
            });
        }
        if let Some(i) = del { step.retype.remove(i); changed = true; }
        ui.horizontal_wrapped(|ui| {
            ui.add(egui::TextEdit::singleline(bufs.retype_pat).desired_width(110.0).hint_text("Pattern (EXG*)…"));
            egui::ComboBox::from_id_salt("recipe_retype_kind")
                .width(68.0)
                .selected_text(kind_label(*bufs.retype_kind))
                .show_ui(ui, |ui| {
                    for &k in &CHANNEL_KINDS {
                        ui.selectable_value(bufs.retype_kind, k, kind_label(k));
                    }
                });
            if ui.button(format!("{}  Add", icon::PLUS)).clicked() && !bufs.retype_pat.trim().is_empty() {
                step.retype.push(RetypeRule { pattern: bufs.retype_pat.trim().to_string(), kind: *bufs.retype_kind });
                bufs.retype_pat.clear();
                changed = true;
            }
        });
    });

    ui.add_space(theme::space::SM);

    // 2. Virtual bipolar auxiliary derivations (appended alongside scalp EEG!)
    theme::card(ui, |ui| {
        ui.muted_label("Virtual bipolar aux derivations (appended alongside scalp EEG)");
        ui.add_space(theme::space::XS);
        let mut del = None;
        for (i, v) in step.derive_bipolar.iter().enumerate() {
            ui.horizontal(|ui| {
                ui.label(format!("{} = {} − {}  [{}]", v.name, v.pos, v.neg, kind_label(v.kind)));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.add(egui::Button::new(icon::X).frame(false)).clicked() { del = Some(i); }
                });
            });
        }
        if let Some(i) = del { step.derive_bipolar.remove(i); changed = true; }
        ui.horizontal_wrapped(|ui| {
            ui.add(egui::TextEdit::singleline(bufs.vbip_name).desired_width(68.0).hint_text("HEOG"));
            ui.faint_label("=");
            ui.add(egui::TextEdit::singleline(bufs.vbip_pos).desired_width(64.0).hint_text("EXG1"));
            ui.faint_label("−");
            ui.add(egui::TextEdit::singleline(bufs.vbip_neg).desired_width(64.0).hint_text("EXG2"));
            egui::ComboBox::from_id_salt("recipe_vbip_kind")
                .width(62.0)
                .selected_text(kind_label(*bufs.vbip_kind))
                .show_ui(ui, |ui| {
                    for &k in &[ChannelKind::Eog, ChannelKind::Ecg, ChannelKind::Emg, ChannelKind::Eeg] {
                        ui.selectable_value(bufs.vbip_kind, k, kind_label(k));
                    }
                });
            if ui.button(format!("{}  Add", icon::PLUS)).clicked()
                && !bufs.vbip_name.trim().is_empty()
                && !bufs.vbip_pos.trim().is_empty()
                && !bufs.vbip_neg.trim().is_empty()
            {
                step.derive_bipolar.push(VirtualBipolar {
                    name: bufs.vbip_name.trim().to_string(),
                    pos:  bufs.vbip_pos.trim().to_string(),
                    neg:  bufs.vbip_neg.trim().to_string(),
                    kind: *bufs.vbip_kind,
                });
                bufs.vbip_name.clear();
                bufs.vbip_pos.clear();
                bufs.vbip_neg.clear();
                changed = true;
            }
        });
    });

    ui.add_space(theme::space::SM);

    // 3. Drop channels + Rename + Polarity/Gain scale
    theme::card(ui, |ui| {
        ui.muted_label("Drop channels by name / wildcard (e.g. Status, GSR*)");
        ui.add_space(theme::space::XS);
        if !step.drop.is_empty() {
            let mut del = None;
            ui.horizontal_wrapped(|ui| {
                for (i, pat) in step.drop.iter().enumerate() {
                    if ui.button(format!("{pat}  {}", icon::X)).clicked() { del = Some(i); }
                }
            });
            if let Some(i) = del { step.drop.remove(i); changed = true; }
        }
        ui.horizontal(|ui| {
            ui.add(egui::TextEdit::singleline(bufs.drop_pat).desired_width(130.0).hint_text("Pattern…"));
            if ui.button(format!("{}  Add", icon::PLUS)).clicked() && !bufs.drop_pat.trim().is_empty() {
                step.drop.push(bufs.drop_pat.trim().to_string());
                bufs.drop_pat.clear();
                changed = true;
            }
        });

        ui.add_space(theme::space::SM);
        ui.muted_label("Rename channels (e.g. T3 → T7)");
        let mut del_r = None;
        for (i, rr) in step.rename.iter().enumerate() {
            ui.horizontal(|ui| {
                ui.label(format!("{}  →  {}", rr.from, rr.to));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.add(egui::Button::new(icon::X).frame(false)).clicked() { del_r = Some(i); }
                });
            });
        }
        if let Some(i) = del_r { step.rename.remove(i); changed = true; }
        ui.horizontal_wrapped(|ui| {
            ui.add(egui::TextEdit::singleline(bufs.rename_from).desired_width(76.0).hint_text("From…"));
            ui.faint_label("→");
            ui.add(egui::TextEdit::singleline(bufs.rename_to).desired_width(76.0).hint_text("To…"));
            if ui.button(format!("{}  Add", icon::PLUS)).clicked()
                && !bufs.rename_from.trim().is_empty()
                && !bufs.rename_to.trim().is_empty()
            {
                step.rename.push(RenameRule {
                    from: bufs.rename_from.trim().to_string(),
                    to:   bufs.rename_to.trim().to_string(),
                });
                bufs.rename_from.clear();
                bufs.rename_to.clear();
                changed = true;
            }
        });

        ui.add_space(theme::space::SM);
        ui.muted_label("Polarity flip / gain scaling (e.g. × -1.0 invert, × 1000 mV→µV)");
        let mut del_s = None;
        for (i, sr) in step.scale.iter().enumerate() {
            ui.horizontal(|ui| {
                ui.label(format!("{}  ×  {}", sr.pattern, fmt_num(sr.factor)));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.add(egui::Button::new(icon::X).frame(false)).clicked() { del_s = Some(i); }
                });
            });
        }
        if let Some(i) = del_s { step.scale.remove(i); changed = true; }
        ui.horizontal_wrapped(|ui| {
            ui.add(egui::TextEdit::singleline(bufs.scale_pat).desired_width(96.0).hint_text("Pattern (* for all)…"));
            ui.faint_label("×");
            ui.add(egui::DragValue::new(bufs.scale_factor).speed(0.1).range(-1e6..=1e6));
            if ui.button(format!("{}  Add", icon::PLUS)).clicked()
                && !bufs.scale_pat.trim().is_empty()
                && bufs.scale_factor.is_finite()
                && *bufs.scale_factor != 0.0
            {
                step.scale.push(ScaleRule {
                    pattern: bufs.scale_pat.trim().to_string(),
                    factor:  *bufs.scale_factor,
                });
                bufs.scale_pat.clear();
                changed = true;
            }
        });
    });

    if changed {
        res.set_channel_setup = Some(step);
    }
}

fn inspect_badchan(
    ui:     &mut egui::Ui,
    recipe: &Recipe,
    bufs:   &mut RecipeBuffers<'_>,
    res:    &mut RecipeResult,
) {
    let mut step = recipe.bad_channels;
    let mut changed = false;
    if ui.checkbox(&mut step.enabled, "Enable bad-channel detection & handling").changed() {
        changed = true;
    }
    ui.add_space(theme::space::XS);
    ui.faint_label("Two-phase execution: bad channels are flagged first, excluded from ZapLine-plus & ASR covariance estimation, then interpolated, kept flagged, or dropped.");
    ui.add_space(theme::space::SM);

    ui.add_enabled_ui(step.enabled, |ui| {
        theme::card(ui, |ui| {
            ui.horizontal(|ui| {
                ui.muted_label("Action");
                let cur_a = match step.action {
                    BadChannelAction::Interpolate => 0,
                    BadChannelAction::FlagOnly    => 1,
                    BadChannelAction::Drop        => 2,
                };
                if let Some(i) = theme::segmented(ui, &["Interpolate", "Flag only", "Drop"], cur_a) {
                    step.action = match i {
                        1 => BadChannelAction::FlagOnly,
                        2 => BadChannelAction::Drop,
                        _ => BadChannelAction::Interpolate,
                    };
                    changed = true;
                }
            });
            ui.add_space(theme::space::XS);
            ui.horizontal(|ui| {
                ui.muted_label("Source");
                let cur = match step.source {
                    BadChannelSource::AutoAndBids => 0,
                    BadChannelSource::AutoOnly    => 1,
                    BadChannelSource::BidsOnly    => 2,
                };
                if let Some(i) = theme::segmented(ui, &["Auto + BIDS", "Auto (PREP)", "BIDS only"], cur) {
                    step.source = match i {
                        1 => BadChannelSource::AutoOnly,
                        2 => BadChannelSource::BidsOnly,
                        _ => BadChannelSource::AutoAndBids,
                    };
                    changed = true;
                }
            });
            if step.source != BadChannelSource::BidsOnly {
                ui.add_space(theme::space::SM);
                ui.muted_label("PREP criteria (Bigdely-Shamlo et al. 2015)");
                ui.horizontal_wrapped(|ui| {
                    changed |= ui.checkbox(&mut step.criteria.flat, "Flat").changed();
                    changed |= ui.checkbox(&mut step.criteria.noisy, "Noisy (z-dev)").changed();
                    changed |= ui.checkbox(&mut step.criteria.hf_noise, "HF noise").changed();
                    changed |= ui.checkbox(&mut step.criteria.line_noise, "Line noise").changed();
                    changed |= ui.checkbox(&mut step.criteria.uncorrelated, "Uncorrelated").changed();
                });
                ui.add_space(theme::space::SM);
                let mut cap_pct = step.max_bad_frac * 100.0;
                if theme::tick_slider(ui, "Safety cap", &mut cap_pct, 5.0..=60.0, 1.0, "%") {
                    step.max_bad_frac = (cap_pct / 100.0).clamp(0.05, 1.0);
                    changed = true;
                }
                ui.faint_label("Skips auto-handling (with warning) if more than this share of EEG channels trips.");

                ui.add_space(theme::space::XS);
                egui::CollapsingHeader::new("PREP thresholds")
                    .id_salt("recipe_badchan_thresholds")
                    .default_open(false)
                    .show(ui, |ui| {
                        let mut tc = false;
                        tc |= theme::tick_slider(ui, "Noisy z-score", bufs.bad_noisy_z, 2.0..=15.0, 0.5, " σ");
                        tc |= theme::tick_slider(ui, "Noisy ×median", bufs.bad_noisy_factor, 2.0..=15.0, 0.5, "×");
                        tc |= theme::tick_slider(ui, "HF z-score", bufs.bad_hf_z, 2.0..=15.0, 0.5, " σ");
                        tc |= theme::tick_slider(ui, "Line ratio", bufs.bad_line_ratio, 0.1..=0.9, 0.05, "");
                        tc |= theme::tick_slider(ui, "Low-corr frac", bufs.bad_corr_bad_frac, 0.1..=0.9, 0.05, "");
                        ui.horizontal(|ui| {
                            ui.muted_label("Flat floor");
                            let r = ui.add(egui::DragValue::new(bufs.bad_flat_uv).speed(0.005).range(1e-4..=5.0).suffix(" µV"));
                            tc |= r.drag_stopped() || r.lost_focus();
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui.small_button("Reset defaults").clicked() {
                                    let d = BadThresholds::default();
                                    *bufs.bad_flat_uv       = d.flat_uv;
                                    *bufs.bad_noisy_z       = d.noisy_z;
                                    *bufs.bad_noisy_factor  = d.noisy_factor;
                                    *bufs.bad_hf_z          = d.hf_z;
                                    *bufs.bad_line_ratio    = d.line_ratio;
                                    *bufs.bad_corr_bad_frac = d.corr_bad_frac;
                                    step.thresholds = d;
                                    changed = true;
                                }
                            });
                        });
                        if tc {
                            step.thresholds = BadThresholds {
                                flat_uv:       *bufs.bad_flat_uv,
                                noisy_z:       *bufs.bad_noisy_z,
                                noisy_factor:  *bufs.bad_noisy_factor,
                                hf_z:          *bufs.bad_hf_z,
                                line_ratio:    *bufs.bad_line_ratio,
                                corr_bad_frac: *bufs.bad_corr_bad_frac,
                            };
                            changed = true;
                        }
                    });
            }
        });
    });

    ui.add_space(theme::space::SM);
    if ui.checkbox(&mut step.clear_when_disabled, "Clear existing bad-channel flags when stage is off")
        .on_hover_text("When this stage is bypassed, also clear any previous bad-channel interpolation on Apply")
        .changed()
    {
        changed = true;
    }

    if changed {
        res.set_badchan = Some(step);
    }
}

fn inspect_zapline(
    ui:       &mut egui::Ui,
    recipe:   &Recipe,
    ctx_info: &RecipeContext<'_>,
    bufs:     &mut RecipeBuffers<'_>,
    res:      &mut RecipeResult,
) {
    let mut step = recipe.zapline;
    let mut changed = false;
    if ui.checkbox(&mut step.enabled, "Enable ZapLine-plus spatial-spectral mains removal").changed() {
        changed = true;
    }
    ui.faint_label("Removes mains fundamental + harmonics via DSS on good scalp-EEG channels before ASR without carving a spectral notch hole (de Cheveigné 2020; Klug & Kloosterman 2022).");
    ui.add_space(theme::space::SM);

    ui.add_enabled_ui(step.enabled, |ui| {
        theme::card(ui, |ui| {
            ui.horizontal(|ui| {
                ui.muted_label("Mains");
                let cur = match step.line_mode {
                    LineFreqMode::AutoFromBids { .. } => 0,
                    LineFreqMode::Fixed(f) if (f - 60.0).abs() < 1.0 => 2,
                    LineFreqMode::Fixed(_) => 1,
                };
                if let Some(i) = theme::segmented(ui, &["Auto (_eeg.json)", "50 Hz", "60 Hz"], cur) {
                    step.line_mode = match i {
                        1 => LineFreqMode::Fixed(50.0),
                        2 => LineFreqMode::Fixed(60.0),
                        _ => LineFreqMode::AutoFromBids { fallback_hz: ctx_info.mains_hz },
                    };
                    changed = true;
                }
            });
            if let LineFreqMode::AutoFromBids { mut fallback_hz } = step.line_mode {
                ui.add_space(theme::space::XS);
                ui.horizontal(|ui| {
                    ui.faint_label("Fallback if absent:");
                    let cur = if (fallback_hz - 60.0).abs() < 1.0 { 1 } else { 0 };
                    if let Some(i) = theme::segmented(ui, &["50 Hz", "60 Hz"], cur) {
                        fallback_hz = if i == 0 { 50.0 } else { 60.0 };
                        step.line_mode = LineFreqMode::AutoFromBids { fallback_hz };
                        changed = true;
                    }
                });
            }

            ui.add_space(theme::space::SM);
            ui.horizontal(|ui| {
                ui.muted_label("Mode");
                let cur = if step.adaptive { 0 } else { 1 };
                if let Some(i) = theme::segmented(ui, &["Adaptive (30 s chunks)", "Single chunk"], cur) {
                    step.adaptive = i == 0;
                    changed = true;
                }
            });

            ui.add_space(theme::space::SM);
            ui.horizontal(|ui| {
                ui.muted_label("DSS components");
                let cur = if step.n_remove.is_none() { 0 } else { 1 };
                if let Some(i) = theme::segmented(ui, &["Auto", "Fixed"], cur) {
                    step.n_remove = if i == 0 { None } else { Some((*bufs.zap_k_buf).clamp(1, 10)) };
                    changed = true;
                }
                if step.n_remove.is_some() {
                    let r = ui.add(egui::DragValue::new(bufs.zap_k_buf).range(1..=10).speed(0.1));
                    if r.changed() {
                        step.n_remove = Some((*bufs.zap_k_buf).clamp(1, 10));
                        changed = true;
                    }
                }
            });
        });
    });

    // Overlap warning + one-click fix if an IIR Notch sits at the same mains frequency.
    if step.enabled {
        let z_hz = step.line_mode.resolve(ctx_info.file_line_hz, ctx_info.mains_hz);
        let overlap = recipe.filters.iter().any(|f| {
            f.enabled && matches!(f.kind, FilterKind::Notch { freq_hz, .. } if (freq_hz - z_hz).abs() <= 2.0)
        });
        if overlap {
            ui.add_space(theme::space::SM);
            theme::card(ui, |ui| {
                ui.colored_label(theme::warn(), format!(
                    "{}  An enabled IIR Notch overlaps ZapLine-plus ({z_hz:.0} Hz).",
                    icon::WARNING,
                ));
                if ui.button("Disable overlapping notches").clicked() {
                    res.disable_overlap_notches = Some(z_hz);
                }
            });
        }
    }

    if changed {
        res.set_zapline = Some(step);
    }
}

fn inspect_asr(
    ui:       &mut egui::Ui,
    recipe:   &Recipe,
    ctx_info: &RecipeContext<'_>,
    bufs:     &mut RecipeBuffers<'_>,
    res:      &mut RecipeResult,
) {
    let mut spec = recipe.asr;
    let mut changed = false;
    if ui.checkbox(&mut spec.enabled, "Enable ASR continuous artifact cleaning").changed() {
        changed = true;
    }
    ui.add_space(theme::space::SM);

    ui.add_enabled_ui(spec.enabled, |ui| {
        theme::card(ui, |ui| {
            ui.horizontal(|ui| {
                ui.muted_label("Metric");
                let cur = if spec.metric == crate::asr::AsrMetric::Euclidean { 0 } else { 1 };
                if let Some(i) = theme::segmented(ui, &["Euclidean (ASR)", "Riemannian (rASR)"], cur) {
                    spec.metric = if i == 0 {
                        crate::asr::AsrMetric::Euclidean
                    } else {
                        crate::asr::AsrMetric::Riemannian
                    };
                    changed = true;
                }
            });
            ui.add_space(theme::space::SM);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = theme::space::XS;
                for (val, lbl, tip) in [
                    (5.0,  "5 σ",  "Aggressive burst removal; may attenuate cortical rhythms"),
                    (10.0, "10 σ", "Moderate burst rejection"),
                    (20.0, "20 σ", "Standard EEGLAB / Chang et al. (2020) default"),
                    (30.0, "30 σ", "Conservative — large non-stationary artifacts only"),
                ] {
                    if theme::chip_toggle(ui, lbl, (*bufs.asr_cutoff - val).abs() < 0.25, None)
                        .on_hover_text(tip)
                        .clicked()
                    {
                        *bufs.asr_cutoff = val;
                        spec.cutoff = val;
                        changed = true;
                    }
                }
            });
            ui.add_space(theme::space::XS);
            if theme::tick_slider(ui, "Cutoff σ", bufs.asr_cutoff, 3.0..=50.0, 0.2, " σ") {
                spec.cutoff = bufs.asr_cutoff.clamp(3.0, 50.0);
                changed = true;
            }
            ui.add_space(theme::space::SM);
            ui.horizontal(|ui| {
                ui.muted_label("Calibration");
                let is_auto = spec.calib_start_s.is_none();
                if let Some(i) = theme::segmented(ui, &["Auto (clean_windows)", "Manual"], if is_auto { 0 } else { 1 }) {
                    spec.calib_start_s = if i == 0 { None } else { Some(bufs.asr_calib_start.max(0.0)) };
                    changed = true;
                }
            });
            if spec.calib_start_s.is_none() {
                ui.add_space(theme::space::XS);
                ui.faint_label("Automatically selects clean 1 s windows per recording (up to 300 s surveyed). Ideal for portable recipes & BIDS batch runs.");
            } else {
                ui.add_space(theme::space::XS);
                let max_dur = ctx_info.duration_s.unwrap_or(600.0).max(10.0);
                if theme::tick_slider(ui, "Start", bufs.asr_calib_start, 0.0..=(max_dur - 1.0).max(1.0), 1.0, " s") {
                    spec.calib_start_s = Some(bufs.asr_calib_start.max(0.0));
                    changed = true;
                }
                if theme::tick_slider(ui, "Length", bufs.asr_calib_len, 5.0..=300.0, 1.0, " s") {
                    spec.calib_len_s = bufs.asr_calib_len.clamp(5.0, 300.0);
                    changed = true;
                }
                ui.colored_label(
                    theme::warn(),
                    format!("{}  Fixed manual start times may not align across recordings of varying length.", icon::WARNING),
                );
            }
        });
    });

    if changed {
        res.set_asr = Some(spec);
    }
}

fn inspect_montage(
    ui:       &mut egui::Ui,
    recipe:   &Recipe,
    ctx_info: &RecipeContext<'_>,
    bufs:     &mut RecipeBuffers<'_>,
    res:      &mut RecipeResult,
) {
    let cur_mode = match &recipe.montage {
        None                                    => 0,
        Some(RecipeMontage::Average)            => 1,
        Some(RecipeMontage::Reference { .. })   => 2,
        Some(RecipeMontage::BipolarPreset { .. } | RecipeMontage::Bipolar { .. }) => 3,
        Some(RecipeMontage::Csd { .. })         => 4,
        Some(RecipeMontage::LegacyIndices { .. }) => 5,
    };

    if let Some(i) = theme::segmented(ui, &["Off", "CAR", "Ref", "Bipolar", "CSD"], cur_mode.min(4)) {
        if i != cur_mode {
            res.set_montage = Some(match i {
                0 => None,
                1 => Some(RecipeMontage::Average),
                2 => Some(RecipeMontage::Reference {
                    channels: vec!["M1".into(), "M2".into()],
                    drop_refs: false,
                    fallback_car: true,
                }),
                3 => Some(RecipeMontage::BipolarPreset { preset: BipolarPreset::DoubleBanana }),
                _ => Some(RecipeMontage::csd_default()),
            });
            return;
        }
    }
    ui.add_space(theme::space::SM);

    match &recipe.montage {
        None => {
            ui.faint_label("No re-referencing — raw recorded reference is preserved.");
        }
        Some(RecipeMontage::Average) => {
            theme::card(ui, |ui| {
                ui.muted_label("Common Average Reference (CAR)");
                ui.faint_label("Averages across good/interpolated scalp-EEG channels only; non-EEG & un-interpolatable bad channels pass through untouched.");
            });
        }
        Some(RecipeMontage::Reference { channels, drop_refs, fallback_car }) => {
            let (mut dr, mut fc) = (*drop_refs, *fallback_car);
            theme::card(ui, |ui| {
                ui.muted_label("Named reference electrodes (portable across channel orders)");
                ui.add_space(theme::space::XS);
                ui.horizontal_wrapped(|ui| {
                    for (lbl, preset) in [
                        ("M1 + M2", vec!["M1".to_string(), "M2".to_string()]),
                        ("A1 + A2", vec!["A1".to_string(), "A2".to_string()]),
                        ("Cz",      vec!["Cz".to_string()]),
                    ] {
                        if theme::chip_toggle(ui, lbl, *channels == preset, None).clicked() {
                            res.set_montage = Some(Some(RecipeMontage::Reference {
                                channels: preset, drop_refs: dr, fallback_car: fc,
                            }));
                        }
                    }
                });
                ui.add_space(theme::space::SM);
                if channels.is_empty() {
                    ui.faint_label("No reference electrodes selected.");
                } else {
                    ui.horizontal_wrapped(|ui| {
                        for (idx, name) in channels.iter().enumerate() {
                            if ui.button(format!("{name}  {}", icon::X)).clicked() {
                                let mut next = channels.clone();
                                next.remove(idx);
                                res.set_montage = Some(Some(RecipeMontage::Reference {
                                    channels: next, drop_refs: dr, fallback_car: fc,
                                }));
                            }
                        }
                    });
                }
                ui.add_space(theme::space::XS);
                ui.horizontal(|ui| {
                    let r = ui.add(
                        egui::TextEdit::singleline(bufs.ref_input)
                            .desired_width(120.0)
                            .hint_text("Electrode name…"),
                    );
                    let add_now = ui.button(format!("{}  Add", icon::PLUS)).clicked()
                        || (r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)));
                    if add_now {
                        let t = bufs.ref_input.trim().to_string();
                        if !t.is_empty() && !channels.iter().any(|c| c.eq_ignore_ascii_case(&t)) {
                            let mut next = channels.clone();
                            next.push(t);
                            res.set_montage = Some(Some(RecipeMontage::Reference {
                                channels: next, drop_refs: dr, fallback_car: fc,
                            }));
                        }
                        bufs.ref_input.clear();
                    }
                    if !ctx_info.channel_names.is_empty() {
                        ui.menu_button("From file ▾", |ui| {
                            egui::ScrollArea::vertical().max_height(200.0).show(ui, |ui| {
                                for ch in ctx_info.channel_names {
                                    if ui.button(ch).clicked() {
                                        if !channels.iter().any(|c| c.eq_ignore_ascii_case(ch)) {
                                            let mut next = channels.clone();
                                            next.push(ch.clone());
                                            res.set_montage = Some(Some(RecipeMontage::Reference {
                                                channels: next, drop_refs: dr, fallback_car: fc,
                                            }));
                                        }
                                        ui.close_menu();
                                    }
                                }
                            });
                        });
                    }
                });
                ui.add_space(theme::space::SM);
                let mut opt_changed = false;
                opt_changed |= ui.checkbox(&mut dr, "Drop reference channels after re-referencing")
                    .on_hover_text("Excludes the reference electrode(s) from downstream ICA and export (avoids flat-zero Cz − Cz channels)")
                    .changed();
                opt_changed |= ui.checkbox(&mut fc, "Fall back to CAR if reference electrodes are missing")
                    .on_hover_text("Useful on multi-site BIDS cohorts where some sites lack mastoids (M1/M2)")
                    .changed();
                if opt_changed {
                    res.set_montage = Some(Some(RecipeMontage::Reference {
                        channels: channels.clone(), drop_refs: dr, fallback_car: fc,
                    }));
                }
            });
        }
        Some(RecipeMontage::BipolarPreset { preset }) => {
            theme::card(ui, |ui| {
                ui.muted_label("Portable 10-20 bipolar preset");
                ui.add_space(theme::space::XS);
                ui.horizontal_wrapped(|ui| {
                    for p in [BipolarPreset::DoubleBanana, BipolarPreset::Transverse] {
                        if theme::chip_toggle(ui, p.label(), *preset == p, None).clicked() {
                            res.set_montage = Some(Some(RecipeMontage::BipolarPreset { preset: p }));
                        }
                    }
                    if ui.button("Custom pairs…").clicked() {
                        res.set_montage = Some(Some(RecipeMontage::Bipolar {
                            pairs: vec![("Fp1".into(), "F3".into()), ("F3".into(), "C3".into())],
                        }));
                    }
                });
                ui.add_space(theme::space::XS);
                ui.faint_label("Resolved per file by 10-20 electrode names (with T3/T7, T4/T8, T5/P7, T6/P8 aliases).");
            });
        }
        Some(RecipeMontage::Bipolar { pairs }) => {
            theme::card(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.muted_label("Custom named bipolar pairs");
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.button("10-20 Double-banana").clicked() {
                            res.set_montage = Some(Some(RecipeMontage::BipolarPreset { preset: BipolarPreset::DoubleBanana }));
                        }
                    });
                });
                ui.add_space(theme::space::XS);
                for (i, (a, b)) in pairs.iter().enumerate() {
                    ui.horizontal(|ui| {
                        if ui.add(egui::Button::new(icon::X).frame(false)).clicked() {
                            let mut next = pairs.clone();
                            next.remove(i);
                            res.set_montage = Some(Some(RecipeMontage::Bipolar { pairs: next }));
                        }
                        ui.label(format!("{a} − {b}"));
                    });
                }
                ui.add_space(theme::space::XS);
                ui.horizontal(|ui| {
                    ui.add(egui::TextEdit::singleline(bufs.bip_a_input).desired_width(72.0).hint_text("Anode"));
                    ui.muted_label("−");
                    ui.add(egui::TextEdit::singleline(bufs.bip_b_input).desired_width(72.0).hint_text("Cathode"));
                    if ui.button(format!("{}  Add", icon::PLUS)).clicked() {
                        let (a, b) = (bufs.bip_a_input.trim().to_string(), bufs.bip_b_input.trim().to_string());
                        if !a.is_empty() && !b.is_empty() && !a.eq_ignore_ascii_case(&b) {
                            let mut next = pairs.clone();
                            next.push((a, b));
                            res.set_montage = Some(Some(RecipeMontage::Bipolar { pairs: next }));
                            bufs.bip_a_input.clear();
                            bufs.bip_b_input.clear();
                        }
                    }
                });
            });
        }
        Some(RecipeMontage::Csd { lambda, stiffness, n_legendre, head_radius }) => {
            theme::card(ui, |ui| {
                ui.muted_label("Surface Laplacian (CSD · Perrin et al. 1989)");
                ui.add_space(theme::space::XS);
                let mut changed = false;
                if theme::tick_slider(ui, "log₁₀ λ²", bufs.csd_lambda_exp, -8.0..=-2.0, 0.25, "") {
                    changed = true;
                }
                ui.horizontal(|ui| {
                    ui.muted_label("Stiffness m");
                    if let Some(i) = theme::segmented(ui, &["3", "4", "5"], (*bufs.csd_stiffness).saturating_sub(3).min(2) as usize) {
                        *bufs.csd_stiffness = (i + 3) as u32;
                        changed = true;
                    }
                });
                if theme::tick_slider(ui, "Head radius", bufs.csd_radius_cm, 7.0..=12.0, 0.1, " cm") {
                    changed = true;
                }
                ui.horizontal(|ui| {
                    ui.faint_label(format!(
                        "λ² = {:.1e} · m = {} · {} Legendre · R = {:.1} cm",
                        lambda, stiffness, n_legendre, head_radius * 100.0
                    ));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.button("Defaults").clicked() {
                            *bufs.csd_lambda_exp = -5.0;
                            *bufs.csd_stiffness = 4;
                            *bufs.csd_legendre = 50;
                            *bufs.csd_radius_cm = 9.5;
                            res.set_montage = Some(Some(RecipeMontage::csd_default()));
                        }
                    });
                });
                if changed {
                    res.set_montage = Some(Some(RecipeMontage::Csd {
                        lambda:      10.0_f64.powf(*bufs.csd_lambda_exp),
                        stiffness:   (*bufs.csd_stiffness).clamp(2, 6),
                        n_legendre:  (*bufs.csd_legendre).clamp(20, 100),
                        head_radius: (*bufs.csd_radius_cm / 100.0).clamp(0.05, 0.15),
                    }));
                }
            });
        }
        Some(RecipeMontage::LegacyIndices { .. }) => {
            theme::card(ui, |ui| {
                ui.colored_label(
                    theme::warn(),
                    format!("{}  Legacy v1 index-based montage (not portable across differing channel layouts).", icon::WARNING),
                );
                if !ctx_info.channel_names.is_empty() {
                    ui.add_space(theme::space::XS);
                    if ui.button("Convert indices to electrode names using target file").clicked() {
                        res.convert_legacy_montage = true;
                    }
                }
            });
        }
    }
}

fn inspect_ica(
    ui:     &mut egui::Ui,
    recipe: &Recipe,
    bufs:   &mut RecipeBuffers<'_>,
    res:    &mut RecipeResult,
) {
    let mut step = recipe.ica;
    let mut changed = false;
    if ui.checkbox(&mut step.enabled, "Enable Auto-ICA biophysical artifact rejection").changed() {
        changed = true;
    }
    ui.faint_label("Fits ICA on scalp EEG using an internal 1.0 Hz zero-phase HP copy (Winkler et al. 2015), correlates with external EOG/ECG when present, and projects out selected artifact classes.");
    ui.add_space(theme::space::SM);

    ui.add_enabled_ui(step.enabled, |ui| {
        theme::card(ui, |ui| {
            ui.horizontal(|ui| {
                ui.muted_label("Solver");
                let cur = if step.method == IcaMethod::FastIca { 0 } else { 1 };
                if let Some(i) = theme::segmented(ui, &["FastICA", "Ext. Infomax"], cur) {
                    step.method = if i == 0 { IcaMethod::FastIca } else { IcaMethod::ExtInfomax };
                    changed = true;
                }
            });
            ui.add_space(theme::space::SM);
            ui.horizontal(|ui| {
                ui.muted_label("Components");
                let cur = if step.n_components.is_none() { 0 } else { 1 };
                if let Some(i) = theme::segmented(ui, &["All EEG", "Cap"], cur) {
                    step.n_components = if i == 0 { None } else { Some((*bufs.ica_k_buf).clamp(2, 128)) };
                    changed = true;
                }
                if step.n_components.is_some() {
                    let r = ui.add(egui::DragValue::new(bufs.ica_k_buf).range(2..=128).speed(1.0));
                    if r.changed() {
                        step.n_components = Some((*bufs.ica_k_buf).clamp(2, 128));
                        changed = true;
                    }
                }
            });
            ui.add_space(theme::space::SM);
            ui.muted_label("Auto-reject artifact classes");
            changed |= ui.checkbox(&mut step.reject.eye, "Eye (EOG |r| ≥ 0.45 or frontal delta + kurtosis)").changed();
            changed |= ui.checkbox(&mut step.reject.heart, "Heart (ECG |r| ≥ 0.45)").changed();
            changed |= ui.checkbox(&mut step.reject.muscle, "Muscle (flat/rising 7–45 Hz myogenic slope)").changed();
            changed |= ui.checkbox(&mut step.reject.line, "Line (narrowband mains peak ≥ 10 dB)").changed();
            changed |= ui.checkbox(&mut step.reject.channel_noise, "Channel noise (≥ 60% single-electrode focal energy)").changed();
            ui.add_space(theme::space::SM);
            if theme::tick_slider(ui, "Max reject cap", bufs.ica_max_reject_pct, 10.0..=100.0, 5.0, "%") {
                step.max_reject_frac = (*bufs.ica_max_reject_pct / 100.0).clamp(0.05, 1.0);
                changed = true;
            }
            ui.faint_label("Skips auto-rejection (with warning) if more than this share of ICs trips.");
            ui.add_space(theme::space::XS);
            egui::CollapsingHeader::new("Classification thresholds")
                .id_salt("recipe_ica_thresholds")
                .default_open(false)
                .show(ui, |ui| {
                    let mut tc = false;
                    tc |= theme::tick_slider(ui, "EOG |r|", bufs.ic_eog_r, 0.20..=0.90, 0.05, "");
                    tc |= theme::tick_slider(ui, "ECG |r|", bufs.ic_ecg_r, 0.20..=0.90, 0.05, "");
                    tc |= theme::tick_slider(ui, "Focal energy", bufs.ic_focal_frac, 0.30..=0.95, 0.05, "");
                    tc |= theme::tick_slider(ui, "Line peak", bufs.ic_line_peak_db, 4.0..=25.0, 1.0, " dB");
                    tc |= theme::tick_slider(ui, "Muscle slope", bufs.ic_muscle_slope, -1.0..=0.5, 0.05, "");
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("Reset defaults").clicked() {
                            let d = IcThresholds::default();
                            *bufs.ic_eog_r        = d.eog_r;
                            *bufs.ic_ecg_r        = d.ecg_r;
                            *bufs.ic_focal_frac   = d.focal_frac;
                            *bufs.ic_line_peak_db = d.line_peak_db;
                            *bufs.ic_muscle_slope = d.muscle_slope;
                            step.thresholds = d;
                            changed = true;
                        }
                    });
                    if tc {
                        step.thresholds = IcThresholds {
                            eog_r:        *bufs.ic_eog_r,
                            ecg_r:        *bufs.ic_ecg_r,
                            focal_frac:   *bufs.ic_focal_frac,
                            line_peak_db: *bufs.ic_line_peak_db,
                            muscle_slope: *bufs.ic_muscle_slope,
                        };
                        changed = true;
                    }
                });
        });
    });

    if changed {
        res.set_ica = Some(step);
    }
}

#[allow(clippy::too_many_arguments)]
fn inspect_filters(
    ui:       &mut egui::Ui,
    recipe:   &Recipe,
    ctx_info: &RecipeContext<'_>,
    selected: Option<usize>,
    bufs:     &mut RecipeBuffers<'_>,
    res:      &mut RecipeResult,
) {
    let mains = ctx_info.file_line_hz.unwrap_or(ctx_info.mains_hz);

    // Compact Detrend card (runs before IIR filters; tames DC/ramps without HP phase distortion).
    theme::card(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(theme::space::GAP, theme::space::XS);
            ui.muted_label("Detrend");
            let cur_d = match recipe.preprocess.detrend {
                DetrendMode::Off    => 0,
                DetrendMode::Mean   => 1,
                DetrendMode::Median => 2,
                DetrendMode::Linear => 3,
            };
            if let Some(i) = theme::segmented(ui, &["Off", "Mean", "Median", "Linear"], cur_d) {
                res.set_detrend = Some(match i {
                    1 => DetrendMode::Mean,
                    2 => DetrendMode::Median,
                    3 => DetrendMode::Linear,
                    _ => DetrendMode::Off,
                });
            }
            if recipe.preprocess.detrend.is_on() {
                ui.muted_label("Scope");
                let cur_ds = match recipe.preprocess.detrend_scope {
                    FilterScope::Eeg => 0,
                    FilterScope::Exg => 1,
                    _                => 2,
                };
                if let Some(i) = theme::segmented(ui, &["EEG", "ExG", "All"], cur_ds) {
                    res.set_detrend_scope = Some(match i {
                        0 => FilterScope::Eeg,
                        1 => FilterScope::Exg,
                        _ => FilterScope::All,
                    });
                }
            }
        });
    });
    ui.add_space(theme::space::SM);

    // Default Scope + quick paradigm chips + Add menu.
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(theme::space::GAP, theme::space::XS);
        ui.muted_label("Default scope");
        let cur_sc = match recipe.filter_scope {
            FilterScope::Eeg => 0,
            FilterScope::Exg => 1,
            _                => 2,
        };
        if let Some(i) = theme::segmented(ui, &["EEG", "ExG", "All"], cur_sc) {
            res.set_filter_scope = Some(match i {
                0 => FilterScope::Eeg,
                1 => FilterScope::Exg,
                _ => FilterScope::All,
            });
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.menu_button(format!("{}  Add", icon::PLUS), |ui| {
                for (label, kind) in add_menu(mains) {
                    if ui.button(label).clicked() {
                        res.filter_add = Some(kind);
                        ui.close_menu();
                    }
                }
            });
        });
    });

    ui.add_space(theme::space::XS);
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = theme::space::XS;
        for (lbl, lo, hi) in [
            ("0.5–40 Hz", 0.5, 40.0),
            ("1–40 Hz",   1.0, 40.0),
            ("0.1–30 ERP", 0.1, 30.0),
            ("8–30 MI",   8.0, 30.0),
        ] {
            if ui.small_button(lbl).on_hover_text(format!("Set filter chain to {lo}–{hi} Hz order-4 band-pass")).clicked() {
                res.set_filters = Some(vec![FilterSpec::new(
                    FilterKind::BandPass { low_hz: lo, high_hz: hi, order: 4 },
                )]);
            }
        }
    });

    ui.add_space(theme::space::XS);
    let mut auto_mains = recipe.notch_auto_mains;
    if ui.checkbox(&mut auto_mains, "Adapt 50/60 Hz notch (& harmonics) to BIDS _eeg.json PowerLineFrequency")
        .changed()
    {
        res.set_notch_auto = Some(auto_mains);
    }

    const PER_FILTER_SCOPES: [Option<FilterScope>; 8] = [
        None,
        Some(FilterScope::Eeg),
        Some(FilterScope::Exg),
        Some(FilterScope::All),
        Some(FilterScope::Eog),
        Some(FilterScope::Emg),
        Some(FilterScope::Ecg),
        Some(FilterScope::Resp),
    ];

    ui.add_space(theme::space::SM);
    if recipe.filters.is_empty() {
        theme::card(ui, |ui| {
            ui.faint_label("No IIR filters in cascade — click + Add or a band chip above.");
        });
    } else {
        theme::card(ui, |ui| {
            for (idx, f) in recipe.filters.iter().enumerate() {
                let row = ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = theme::space::SM;
                    let handle = ui.add(
                        egui::Label::new(egui::RichText::new(icon::DOTS_SIX_VERTICAL).color(theme::text_faint()))
                            .sense(Sense::drag()),
                    );
                    handle.dnd_set_drag_payload(idx);
                    let mut on = f.enabled;
                    if ui.checkbox(&mut on, "").changed() { res.filter_toggle = Some(idx); }
                    let label_w = (ui.available_width() - 96.0).max(80.0);
                    let text = if f.enabled {
                        egui::RichText::new(describe(&f.kind))
                    } else {
                        egui::RichText::new(describe(&f.kind)).color(theme::text_muted())
                    };
                    if ui.add_sized(vec2(label_w, theme::CHIP_H), egui::SelectableLabel::new(selected == Some(idx), text))
                        .clicked()
                    {
                        res.filter_select = Some(idx);
                    }
                    let sc_lbl = f.scope.map_or("Def", FilterScope::label);
                    egui::ComboBox::from_id_salt(("recipe_flt_scope", idx))
                        .width(56.0)
                        .selected_text(sc_lbl)
                        .show_ui(ui, |ui| {
                            for &opt in &PER_FILTER_SCOPES {
                                let lbl = opt.map_or("Default", FilterScope::label);
                                if ui.selectable_label(f.scope == opt, lbl).clicked() {
                                    res.filter_set_scope = Some((idx, opt));
                                }
                            }
                        });
                    if ui.add(egui::Button::new(icon::X).frame(false)).on_hover_text("Delete filter").clicked() {
                        res.filter_delete = Some(idx);
                    }
                });
                let resp = row.response;
                let rect = resp.rect;
                let ptr = ui.input(|inp| inp.pointer.interact_pos());
                if let (Some(p), Some(_)) = (ptr, resp.dnd_hover_payload::<usize>()) {
                    let before = p.y < rect.center().y;
                    let y = if before { rect.top() } else { rect.bottom() };
                    ui.painter().hline(rect.x_range(), y, Stroke::new(2.0, theme::accent()));
                    if let Some(from) = resp.dnd_release_payload::<usize>() {
                        let to = if before { idx } else { idx + 1 };
                        res.filter_reorder = Some((*from, to));
                    }
                }
            }
        });

        // Selected-filter parameter editor (document-independent range 0.01..=2000 Hz).
        if let Some(idx) = selected {
            if let Some(f) = recipe.filters.get(idx) {
                ui.add_space(theme::space::SM);
                theme::card(ui, |ui| {
                    filter_editor(ui, idx, &f.kind, bufs, res);
                });
            }
        }

        // Live composite zero-phase Bode magnitude response preview.
        if recipe.filters.iter().any(|f| f.enabled) {
            ui.add_space(theme::space::SM);
            let has_mixed_scopes = recipe.filters.iter().any(|f| f.enabled && f.scope.is_some());
            let bode_specs: Vec<FilterSpec> = if has_mixed_scopes {
                let mut distinct: Vec<FilterScope> = Vec::new();
                for f in &recipe.filters {
                    if f.enabled {
                        let sc = f.scope.unwrap_or(recipe.filter_scope);
                        if !distinct.contains(&sc) { distinct.push(sc); }
                    }
                }
                if bufs.bode_scope.is_none_or(|s| !distinct.contains(&s)) {
                    *bufs.bode_scope = distinct.first().copied();
                }
                ui.horizontal_wrapped(|ui| {
                    ui.muted_label("Bode preview");
                    for &sc in &distinct {
                        if theme::chip_toggle(ui, sc.label(), *bufs.bode_scope == Some(sc), None).clicked() {
                            *bufs.bode_scope = Some(sc);
                        }
                    }
                });
                let preview = bufs.bode_scope.unwrap_or(FilterScope::Eeg);
                recipe.filters.iter().copied()
                    .filter(|f| f.enabled && {
                        let fs = f.scope.unwrap_or(recipe.filter_scope);
                        fs == preview || fs == FilterScope::All
                            || (fs == FilterScope::Exg && matches!(preview, FilterScope::Eeg | FilterScope::Eog | FilterScope::Emg | FilterScope::Ecg))
                    })
                    .collect()
            } else {
                recipe.filters.clone()
            };
            let eval_fs = ctx_info.sfreq.unwrap_or(512.0).max(20.0);
            let chain = FilterChain::design(&bode_specs, eval_fs as f32);
            crate::ui::filters::draw_bode_response(ui, &chain, &bode_specs, eval_fs, false);
        }
    }
}

fn inspect_resample(
    ui:       &mut egui::Ui,
    recipe:   &Recipe,
    ctx_info: &RecipeContext<'_>,
    bufs:     &mut RecipeBuffers<'_>,
    res:      &mut RecipeResult,
) {
    let mut on = recipe.preprocess.resample_hz.is_some();
    if ui.checkbox(&mut on, "Enable polyphase FIR anti-alias resampling").changed() {
        let rate = (*bufs.resample_rate).clamp(16.0, 4096.0) as f32;
        res.set_resample = Some(on.then_some(rate));
    }
    ui.add_space(theme::space::SM);
    ui.add_enabled_ui(on, |ui| {
        theme::card(ui, |ui| {
            ui.horizontal(|ui| {
                ui.muted_label("Target rate");
                let r = ui.add(
                    egui::DragValue::new(bufs.resample_rate)
                        .speed(1.0)
                        .range(16.0..=4096.0)
                        .suffix(" Hz"),
                );
                if r.drag_stopped() || r.lost_focus() {
                    res.set_resample = Some(Some((*bufs.resample_rate).clamp(16.0, 4096.0) as f32));
                }
            });
            ui.add_space(theme::space::XS);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = theme::space::XS;
                for &hz in &RESAMPLE_PRESETS {
                    let active = recipe.preprocess.resample_hz.is_some_and(|v| (v - hz).abs() < 0.5);
                    if theme::chip_toggle(ui, &format!("{hz:.0} Hz"), active, None).clicked() {
                        *bufs.resample_rate = hz as f64;
                        res.set_resample = Some(Some(hz));
                    }
                }
            });
            if let (Some(target), Some(src)) = (recipe.preprocess.resample_hz, ctx_info.sfreq) {
                if (target as f64) > src + 0.5 {
                    ui.add_space(theme::space::XS);
                    ui.colored_label(
                        theme::warn(),
                        format!("Upsamples from {src:.0} Hz — does not add high-frequency detail."),
                    );
                }
            }
            ui.add_space(theme::space::SM);
            ui.horizontal(|ui| {
                ui.muted_label("Batch timing");
                let cur_t = if recipe.preprocess.early_resample { 1 } else { 0 };
                if let Some(i) = theme::segmented(ui, &["Late (after filters)", "Early (before ZapLine/ASR)"], cur_t) {
                    res.set_early_resample = Some(i == 1);
                }
            });
            ui.faint_label("Early downsampling speeds up ZapLine/ASR/ICA by 4–8× on 2048 Hz recordings (ensure Nyquist stays above line/filter cut-offs).");
        });
    });
}

fn inspect_normalize(
    ui:     &mut egui::Ui,
    recipe: &Recipe,
    bufs:   &mut RecipeBuffers<'_>,
    res:    &mut RecipeResult,
) {
    use crate::io::Normalize;
    let cur = recipe.preprocess.normalize;
    let modes = [
        (Normalize::Off,    "Off",     "Preserve physical units (µV or µV/m²)."),
        (Normalize::Robust, "Robust",  "Per-channel (x − median) / IQR — robust to outliers."),
        (Normalize::ZScore, "Z-score", "Per-channel (x − mean) / SD — zero mean, unit variance."),
    ];
    let labels: Vec<&str> = modes.iter().map(|(_, l, _)| *l).collect();
    let sel = modes.iter().position(|(m, _, _)| *m == cur).unwrap_or(0);
    theme::card(ui, |ui| {
        if let Some(i) = theme::segmented(ui, &labels, sel) {
            res.set_normalize = Some(modes[i].0);
        }
        ui.add_space(theme::space::XS);
        ui.muted_label(modes[sel].2);
        if cur.is_on() {
            ui.add_space(theme::space::SM);
            ui.horizontal(|ui| {
                ui.muted_label("Scope");
                let cur_s = match recipe.preprocess.normalize_scope {
                    FilterScope::Eeg => 0,
                    FilterScope::Exg => 1,
                    _                => 2,
                };
                if let Some(i) = theme::segmented(ui, &["EEG", "ExG", "All"], cur_s) {
                    res.set_normalize_scope = Some(match i {
                        0 => FilterScope::Eeg,
                        1 => FilterScope::Exg,
                        _ => FilterScope::All,
                    });
                }
            });
            ui.add_space(theme::space::XS);
            ui.horizontal_wrapped(|ui| {
                ui.muted_label("Clamp");
                let cur_c = recipe.preprocess.normalize_clamp;
                if theme::chip_toggle(ui, "Off", cur_c.is_none(), None).clicked() {
                    res.set_normalize_clamp = Some(None);
                }
                for &v in &[5.0_f32, 10.0, 16.0] {
                    let active = cur_c.is_some_and(|c| (c - v).abs() < 0.05);
                    if theme::chip_toggle(ui, &format!("±{v:.0}"), active, None).clicked() {
                        *bufs.norm_clamp_buf = v as f64;
                        res.set_normalize_clamp = Some(Some(v));
                    }
                }
                if cur_c.is_some() {
                    let r = ui.add(egui::DragValue::new(bufs.norm_clamp_buf).speed(0.5).range(1.0..=100.0).prefix("±"));
                    if r.drag_stopped() || r.lost_focus() {
                        res.set_normalize_clamp = Some(Some((*bufs.norm_clamp_buf).clamp(1.0, 100.0) as f32));
                    }
                }
            });
            ui.add_space(theme::space::XS);
            ui.faint_label("Protects Status/trigger channels when scoped to EEG or ExG. Use BrainVision or XDF for unclipped float32 output.");
        }
    });
}

fn inspect_trim(
    ui:     &mut egui::Ui,
    recipe: &Recipe,
    bufs:   &mut RecipeBuffers<'_>,
    res:    &mut RecipeResult,
) {
    // Card 1: Portable Time Trim
    theme::card(ui, |ui| {
        ui.muted_label("Time trimming / portable crop (runs after filtering & resampling)");
        ui.add_space(theme::space::XS);
        let cur = match &recipe.trim {
            TrimMode::Off             => 0,
            TrimMode::Edge { .. }     => 1,
            TrimMode::EventWindow { .. } => 2,
        };
        if let Some(i) = theme::segmented(ui, &["Off", "Edge trim", "Event window"], cur) {
            res.set_trim = Some(match i {
                1 => TrimMode::Edge { start_s: bufs.edge_start.max(0.0), end_s: bufs.edge_end.max(0.0) },
                2 => TrimMode::EventWindow {
                    start_marker: bufs.ev_start.clone(),
                    end_marker:   bufs.ev_end.clone(),
                    pad_before_s: *bufs.ev_pad_before,
                    pad_after_s:  *bufs.ev_pad_after,
                },
                _ => TrimMode::Off,
            });
        }
        match &recipe.trim {
            TrimMode::Off => {
                ui.add_space(theme::space::XS);
                ui.faint_label("Keeps the full recording duration.");
            }
            TrimMode::Edge { .. } => {
                ui.add_space(theme::space::SM);
                let mut changed = false;
                ui.horizontal_wrapped(|ui| {
                    ui.muted_label("Drop start");
                    let r1 = ui.add(egui::DragValue::new(bufs.edge_start).speed(0.5).range(0.0..=3600.0).suffix(" s"));
                    ui.muted_label("Drop end");
                    let r2 = ui.add(egui::DragValue::new(bufs.edge_end).speed(0.5).range(0.0..=3600.0).suffix(" s"));
                    changed |= r1.drag_stopped() || r1.lost_focus() || r2.drag_stopped() || r2.lost_focus();
                });
                if changed {
                    res.set_trim = Some(TrimMode::Edge {
                        start_s: bufs.edge_start.max(0.0),
                        end_s:   bufs.edge_end.max(0.0),
                    });
                }
            }
            TrimMode::EventWindow { .. } => {
                ui.add_space(theme::space::SM);
                let mut changed = false;
                ui.horizontal_wrapped(|ui| {
                    ui.muted_label("Start marker");
                    let r1 = ui.add(egui::TextEdit::singleline(bufs.ev_start).desired_width(110.0).hint_text("(first event)"));
                    ui.muted_label("End marker");
                    let r2 = ui.add(egui::TextEdit::singleline(bufs.ev_end).desired_width(110.0).hint_text("(last event)"));
                    changed |= r1.lost_focus() || r2.lost_focus();
                });
                ui.horizontal_wrapped(|ui| {
                    ui.muted_label("Pad before");
                    let r1 = ui.add(egui::DragValue::new(bufs.ev_pad_before).speed(0.1).range(-60.0..=600.0).suffix(" s"));
                    ui.muted_label("Pad after");
                    let r2 = ui.add(egui::DragValue::new(bufs.ev_pad_after).speed(0.1).range(-60.0..=600.0).suffix(" s"));
                    changed |= r1.drag_stopped() || r1.lost_focus() || r2.drag_stopped() || r2.lost_focus();
                });
                if changed {
                    res.set_trim = Some(TrimMode::EventWindow {
                        start_marker: bufs.ev_start.clone(),
                        end_marker:   bufs.ev_end.clone(),
                        pad_before_s: *bufs.ev_pad_before,
                        pad_after_s:  *bufs.ev_pad_after,
                    });
                }
            }
        }
    });

    ui.add_space(theme::space::SM);

    // Card 2: Automatic BAD_segment Detection
    let mut seg = recipe.bad_segments;
    let mut sch = false;
    theme::card(ui, |ui| {
        if ui.checkbox(&mut seg.enabled, "Enable automatic BAD_segment marking (DC-invariant)").changed() {
            sch = true;
        }
        ui.faint_label("Flags windows exceeding peak-to-peak µV or flat floor on physical-µV scalp EEG before normalization.");
        ui.add_space(theme::space::XS);
        ui.add_enabled_ui(seg.enabled, |ui| {
            ui.horizontal(|ui| {
                ui.muted_label("Action");
                let cur_a = if seg.action == BadSegmentAction::Excise { 1 } else { 0 };
                if let Some(i) = theme::segmented(ui, &["Annotate only (_events.tsv)", "Excise spans"], cur_a) {
                    seg.action = if i == 1 { BadSegmentAction::Excise } else { BadSegmentAction::AnnotateOnly };
                    sch = true;
                }
            });
            ui.add_space(theme::space::XS);
            ui.horizontal_wrapped(|ui| {
                let mut use_ptp = seg.ptp_max_uv.is_some();
                if ui.checkbox(&mut use_ptp, "Max ptp").changed() {
                    seg.ptp_max_uv = use_ptp.then_some((*bufs.seg_ptp_uv).max(1.0));
                    sch = true;
                }
                if use_ptp {
                    let r = ui.add(egui::DragValue::new(bufs.seg_ptp_uv).speed(5.0).range(10.0..=5000.0).suffix(" µV"));
                    if r.drag_stopped() || r.lost_focus() {
                        seg.ptp_max_uv = Some((*bufs.seg_ptp_uv).max(1.0));
                        sch = true;
                    }
                }
                let mut use_flat = seg.flat_min_uv.is_some();
                if ui.checkbox(&mut use_flat, "Flat min").changed() {
                    seg.flat_min_uv = use_flat.then_some((*bufs.seg_flat_uv).max(0.0));
                    sch = true;
                }
                if use_flat {
                    let r = ui.add(egui::DragValue::new(bufs.seg_flat_uv).speed(0.05).range(0.0..=50.0).suffix(" µV"));
                    if r.drag_stopped() || r.lost_focus() {
                        seg.flat_min_uv = Some((*bufs.seg_flat_uv).max(0.0));
                        sch = true;
                    }
                }
            });
            ui.horizontal_wrapped(|ui| {
                ui.muted_label("Window");
                let r1 = ui.add(egui::DragValue::new(bufs.seg_win_s).speed(0.1).range(0.2..=10.0).suffix(" s"));
                ui.muted_label("Pad ±");
                let r2 = ui.add(egui::DragValue::new(bufs.seg_pad_s).speed(0.05).range(0.0..=5.0).suffix(" s"));
                ui.muted_label("Min ch");
                let r3 = ui.add(egui::DragValue::new(bufs.seg_min_ch).speed(1.0).range(1..=64));
                if r1.drag_stopped() || r1.lost_focus() || r2.drag_stopped() || r2.lost_focus() || r3.changed() {
                    seg.window_s = (*bufs.seg_win_s).clamp(0.2, 10.0);
                    seg.pad_s = (*bufs.seg_pad_s).clamp(0.0, 5.0);
                    seg.min_bad_ch = (*bufs.seg_min_ch).max(1);
                    sch = true;
                }
            });
        });
    });
    if sch {
        res.set_bad_segments = Some(seg);
    }
}

fn inspect_output(ui: &mut egui::Ui, recipe: &Recipe, res: &mut RecipeResult) {
    let mut out = recipe.output;
    let mut changed = false;
    theme::card(ui, |ui| {
        ui.muted_label("Channel retention (batch & derivative export)");
        ui.add_space(theme::space::XS);
        let cur_p = match out.channel_policy {
            ChannelPolicy::BidsVisible     => 0,
            ChannelPolicy::EegOnly         => 1,
            ChannelPolicy::ElectrophysOnly => 2,
            ChannelPolicy::All             => 3,
        };
        if let Some(i) = theme::segmented(ui, &["BIDS visible", "EEG only", "ExG", "All"], cur_p) {
            out.channel_policy = match i {
                1 => ChannelPolicy::EegOnly,
                2 => ChannelPolicy::ElectrophysOnly,
                3 => ChannelPolicy::All,
                _ => ChannelPolicy::BidsVisible,
            };
            changed = true;
        }
        ui.add_space(theme::space::SM);
        ui.muted_label("Default batch output format");
        ui.add_space(theme::space::XS);
        let cur_f = match out.format {
            BatchFormat::Bdf         => 0,
            BatchFormat::BrainVision => 1,
            BatchFormat::Xdf         => 2,
        };
        if let Some(i) = theme::segmented(ui, &["BDF (24-bit)", "BrainVision (f32)", "XDF (f32)"], cur_f) {
            out.format = match i {
                1 => BatchFormat::BrainVision,
                2 => BatchFormat::Xdf,
                _ => BatchFormat::Bdf,
            };
            changed = true;
        }
        ui.add_space(theme::space::SM);
        if ui.checkbox(&mut out.write_bids_sidecars, "Write BIDS Derivatives sidecars (_eeg.json, _channels.tsv, _events.tsv)")
            .changed()
        {
            changed = true;
        }
    });
    if changed {
        res.set_output = Some(out);
    }
}

fn preflight_card(ui: &mut egui::Ui, issues: &[ValidationIssue], bufs: &mut RecipeBuffers<'_>) {
    theme::card(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("PREFLIGHT VALIDATION").small().strong().color(theme::text_muted()));
        });
        ui.add_space(theme::space::XS);
        if issues.is_empty() {
            ui.label(
                egui::RichText::new(format!("{}  All checks passed — ready to apply or batch-run.", icon::CHECK))
                    .small()
                    .color(theme::accent()),
            );
        } else {
            for iss in issues {
                let (glyph, col) = match iss.severity {
                    ValidationSeverity::Error => (icon::X_CIRCLE, theme::error()),
                    ValidationSeverity::Warn  => (icon::WARNING,  theme::warn()),
                    ValidationSeverity::Info  => (icon::INFO,     theme::text_muted()),
                };
                let resp = ui.horizontal_wrapped(|ui| {
                    ui.label(egui::RichText::new(glyph).small().color(col));
                    ui.label(egui::RichText::new(&iss.message).small().color(col));
                }).response;
                if resp.interact(Sense::click()).on_hover_cursor(egui::CursorIcon::PointingHand).clicked() {
                    *bufs.selected_stage = iss.stage;
                }
            }
        }
    });
}

// ── Filter Editor Helpers ────────────────────────────────────────────────────

fn add_menu(mains_hz: f64) -> [(&'static str, FilterKind); 4] {
    let mains = if mains_hz > 10.0 { mains_hz } else { 50.0 };
    [
        ("High-pass (1 Hz · ord 4)",      FilterKind::HighPass { cutoff_hz: 1.0, order: 4 }),
        ("Low-pass (40 Hz · ord 4)",      FilterKind::LowPass  { cutoff_hz: 40.0, order: 4 }),
        ("Band-pass (0.5–40 Hz · ord 4)", FilterKind::BandPass { low_hz: 0.5, high_hz: 40.0, order: 4 }),
        ("Mains notch (50/60 Hz)",        FilterKind::Notch    { freq_hz: mains, q: 30.0 }),
    ]
}

/// Compact frequency formatting (`40.0` → `"40"`, `0.5` → `"0.5"`, `12.25` → `"12.25"`).
pub(crate) fn fmt_hz(v: f64) -> String {
    if (v - v.round()).abs() < 1e-3 {
        format!("{:.0}", v.round())
    } else if (v * 10.0 - (v * 10.0).round()).abs() < 1e-3 {
        format!("{v:.1}")
    } else {
        format!("{v:.2}")
    }
}

pub(crate) fn describe(kind: &FilterKind) -> String {
    match kind {
        FilterKind::HighPass { cutoff_hz, order } =>
            format!("HP {} Hz · ord {order}", fmt_hz(*cutoff_hz)),
        FilterKind::LowPass  { cutoff_hz, order } =>
            format!("LP {} Hz · ord {order}", fmt_hz(*cutoff_hz)),
        FilterKind::BandPass { low_hz, high_hz, order } =>
            format!("BP {}–{} Hz · ord {order}", fmt_hz(*low_hz), fmt_hz(*high_hz)),
        FilterKind::Notch    { freq_hz, q } =>
            format!("Notch {} Hz · Q {q:.0}", fmt_hz(*freq_hz)),
    }
}

fn freq_field(ui: &mut egui::Ui, label: &str, val: &mut f64) -> bool {
    ui.muted_label(label);
    let r = ui.add(egui::DragValue::new(val).speed(0.1).range(0.01..=2000.0).suffix(" Hz"));
    r.drag_stopped() || r.lost_focus()
}

fn order_combo(ui: &mut egui::Ui, val: &mut u32) -> bool {
    let mut changed = false;
    ui.muted_label("Order");
    egui::ComboBox::from_id_salt("recipe_flt_order")
        .width(56.0)
        .selected_text(format!("{val}"))
        .show_ui(ui, |ui| {
            for o in ORDERS {
                if ui.selectable_value(val, o, format!("{o}")).clicked() { changed = true; }
            }
        });
    changed
}

fn filter_editor(
    ui:   &mut egui::Ui,
    idx:  usize,
    kind: &FilterKind,
    bufs: &mut RecipeBuffers<'_>,
    res:  &mut RecipeResult,
) {
    match kind {
        FilterKind::HighPass { .. } | FilterKind::LowPass { .. } => {
            let is_high = matches!(kind, FilterKind::HighPass { .. });
            let mut commit = false;
            ui.horizontal(|ui| {
                commit |= freq_field(ui, "Cut-off", bufs.cutoff);
                commit |= order_combo(ui, bufs.order);
            });
            if commit {
                let k = if is_high {
                    FilterKind::HighPass { cutoff_hz: *bufs.cutoff, order: *bufs.order }
                } else {
                    FilterKind::LowPass { cutoff_hz: *bufs.cutoff, order: *bufs.order }
                };
                res.filter_set_kind = Some((idx, k));
            }
        }
        FilterKind::BandPass { .. } => {
            let mut commit = false;
            ui.horizontal_wrapped(|ui| {
                commit |= freq_field(ui, "Low", bufs.low);
                commit |= freq_field(ui, "High", bufs.high);
                commit |= order_combo(ui, bufs.order);
            });
            if commit {
                let lo = bufs.low.min(*bufs.high);
                let hi = bufs.low.max(*bufs.high).max(lo + 0.05);
                *bufs.low = lo;
                *bufs.high = hi;
                res.filter_set_kind = Some((idx, FilterKind::BandPass { low_hz: lo, high_hz: hi, order: *bufs.order }));
            }
        }
        FilterKind::Notch { .. } => {
            let mut commit = false;
            ui.horizontal_wrapped(|ui| {
                commit |= freq_field(ui, "Freq", bufs.freq);
                ui.muted_label("Q");
                let r = ui.add(egui::DragValue::new(bufs.q).speed(0.2).range(0.5..=100.0));
                commit |= r.drag_stopped() || r.lost_focus();
                if ui.button("+ Harmonics")
                    .on_hover_text("Add integer harmonics (2f₀, 3f₀, …) below Nyquist")
                    .clicked()
                {
                    res.filter_add_harmonics = Some((*bufs.freq, *bufs.q));
                }
            });
            if commit {
                res.filter_set_kind = Some((idx, FilterKind::Notch { freq_hz: *bufs.freq, q: *bufs.q }));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fmt_hz_strips_trailing_zeros() {
        assert_eq!(fmt_hz(40.0), "40");
        assert_eq!(fmt_hz(0.5), "0.5");
        assert_eq!(fmt_hz(12.25), "12.25");
    }

    #[test]
    fn stage_order_puts_badchan_before_zapline_before_asr_before_montage() {
        let pos = |s: StageId| StageId::ALL.iter().position(|&x| x == s).unwrap();
        assert!(pos(StageId::Channels) < pos(StageId::BadChannels));
        assert!(pos(StageId::BadChannels) < pos(StageId::ZapLine));
        assert!(pos(StageId::ZapLine) < pos(StageId::Asr));
        assert!(pos(StageId::Asr) < pos(StageId::Montage));
        assert!(pos(StageId::Montage) < pos(StageId::Ica));
        assert!(pos(StageId::Ica) < pos(StageId::Filters));
        assert!(pos(StageId::Filters) < pos(StageId::Resample));
        assert!(pos(StageId::Resample) < pos(StageId::Normalize));
        assert!(pos(StageId::Normalize) < pos(StageId::Trim));
    }
}
