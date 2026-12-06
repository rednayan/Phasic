//! Recipe Workbench UI — an MNE-style two-column **Ordered Pipeline Spine + Stage Inspector**
//! over `Recipe v4` (`steps: Vec<RecipeStep>`).
//!
//! Purely a view: emits actions via [`RecipeResult`] and never mutates `App` directly.
//! Side-by-side when the pane is `≥ 680 px` wide, auto-stacking cleanly on narrow splits,
//! with drag-to-reorder step cards, multi-instance step support, order-aware preflight
//! validation, and `Bake to tab` for exact sequential multi-pass execution.

use eframe::egui;
use egui::{Sense, Stroke, pos2, vec2};
use egui_phosphor::regular as icon;
use crate::app::DocId;
use crate::app::edits::AsrSpec;
use crate::dsp::{DetrendMode, FilterChain, FilterKind, FilterScope, FilterSpec};
use crate::ica::{IcaMethod, classify::IcThresholds};
use crate::interp::detect::BadThresholds;
use crate::recipe::{
    BadChannelSource, BadSegmentAction, BadSegmentStep, BatchFormat, BipolarPreset,
    ChannelPolicy, ChannelSetupStep, DetectBadStep, DetrendStep, FilterStep, IcaRecipeStep,
    LineFreqMode, NormalizeStep, OutputStep, Recipe, RecipeMontage, RenameRule, ResampleStep,
    RetypeRule, ScaleRule, SelectedItem, StepKind, TrimMode, ValidationContext, ValidationIssue,
    ValidationSeverity, VirtualBipolar, ZapLineStep, fmt_num,
};
use crate::signal::ChannelKind;
use super::theme::{self, UiExt};

/// Selectable Butterworth orders (matches the interactive Filters panel).
const ORDERS: [u32; 4] = [2, 4, 6, 8];

/// Common resample rate presets (Hz).
const RESAMPLE_PRESETS: [f32; 5] = [128.0, 200.0, 250.0, 256.0, 500.0];

/// Distinct drag-and-drop payload for pipeline spine step reordering (cannot collide
/// with filter-row `usize` payloads inside `inspect_filters`).
#[derive(Clone, Copy)]
struct StepDrag(usize);

/// Context about open documents, datasets, and recipe undo/dirty state.
pub(crate) struct RecipeContext<'a> {
    pub target_doc:         Option<DocId>,
    pub open_docs:          &'a [(DocId, String)],
    pub datasets:           &'a [(usize, String)],
    pub sfreq:              Option<f64>,
    pub duration_s:         Option<f64>,
    pub channel_names:      &'a [String],
    pub eeg_count:          Option<usize>,
    pub csd_positioned:     Option<usize>,
    pub file_line_hz:       Option<f64>,
    pub mains_hz:           f64,
    pub can_undo:           bool,
    pub can_redo:           bool,
    pub dirty:              bool,
    pub busy_status:        Option<(String, Option<u32>)>,
    pub dataset_powerlines: &'a [(u32, usize)],
    pub dataset_sfreqs:     &'a [(u32, usize)],
}

/// Working edit buffers owned by `RecipeView`.
pub(crate) struct RecipeBuffers<'a> {
    pub selected_item:      &'a mut SelectedItem,
    pub show_methods:       &'a mut bool,
    pub methods_tab:        &'a mut usize,
    pub name:               &'a mut String,
    pub description:        &'a mut String,
    pub author:             &'a mut String,
    pub notes:              &'a mut String,
    pub selected:           &'a mut Option<usize>,
    pub cutoff:             &'a mut f64,
    pub low:                &'a mut f64,
    pub high:               &'a mut f64,
    pub freq:               &'a mut f64,
    pub q:                  &'a mut f64,
    pub order:              &'a mut u32,
    pub asr_cutoff:         &'a mut f64,
    pub asr_calib_len:      &'a mut f64,
    pub asr_calib_start:    &'a mut f64,
    pub resample_rate:      &'a mut f64,
    pub csd_lambda_exp:     &'a mut f64,
    pub csd_stiffness:      &'a mut u32,
    pub csd_legendre:       &'a mut usize,
    pub csd_radius_cm:      &'a mut f64,
    pub ref_input:          &'a mut String,
    pub bip_a_input:        &'a mut String,
    pub bip_b_input:        &'a mut String,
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
    pub bake_to_tab:             bool,
    pub apply_all:               bool,
    pub run_batch:               Option<usize>,
    pub save:                    bool,
    pub load:                    bool,
    pub load_preset:             Option<Recipe>,
    pub clear_all:               bool,
    pub convert_legacy_montage:  Option<usize>,
    // ── Metadata ──────────────────────────────────────────────────────────────
    pub set_name:                Option<String>,
    pub set_description:         Option<String>,
    pub set_author:              Option<String>,
    pub set_notes:               Option<String>,
    // ── Ordered step list mutations ───────────────────────────────────────────
    pub add_step:                Option<StepKind>,
    pub remove_step:             Option<usize>,
    pub duplicate_step:          Option<usize>,
    pub move_step:               Option<(usize, usize)>,
    pub toggle_step:             Option<usize>,
    pub sort_canonical:          bool,
    pub set_step:                Option<(usize, StepKind)>,
    // ── Cross-step & filter helpers ───────────────────────────────────────────
    pub disable_overlap_notches: Option<f64>,
    pub filter_select:           Option<usize>,
    pub filter_add_harmonics:    Option<(usize, f64, f64)>,
    // ── Output policy ─────────────────────────────────────────────────────────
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

    let avail = ui.max_rect();
    let side_by_side = avail.width() >= 680.0;

    egui::Frame::none()
        .fill(theme::surface())
        .inner_margin(egui::Margin::symmetric(theme::space::MD, theme::space::SM))
        .show(ui, |ui| {
            if side_by_side {
                let flow_w = (avail.width() * 0.40).clamp(256.0, 360.0);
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
                                    stage_inspector(ui, recipe, ctx_info, &issues, &mut bufs, &mut res);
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
                        stage_inspector(ui, recipe, ctx_info, &issues, &mut bufs, &mut res);
                    });
            }
        });

    res
}

// ── Grouped "+ Step" Menu ─────────────────────────────────────────────────────

fn add_step_menu_contents(ui: &mut egui::Ui, mains_hz: f64, res: &mut RecipeResult) {
    let mains = if mains_hz > 10.0 { mains_hz } else { 50.0 };
    ui.set_min_width(220.0);

    ui.label(egui::RichText::new("CHANNELS & PREP").small().strong().color(theme::text_muted()));
    if ui.button("Channel setup (retype / bipolar / drop / scale)").clicked() {
        res.add_step = Some(StepKind::ChannelSetup(ChannelSetupStep::default()));
        ui.close_menu();
    }
    if ui.button("Detect bad channels (PREP / BIDS)").clicked() {
        res.add_step = Some(StepKind::DetectBadChannels(DetectBadStep::default()));
        ui.close_menu();
    }
    if ui.button("Interpolate bad channels (spherical spline)").clicked() {
        res.add_step = Some(StepKind::InterpolateBadChannels);
        ui.close_menu();
    }
    if ui.button("Drop bad channels").clicked() {
        res.add_step = Some(StepKind::DropBadChannels);
        ui.close_menu();
    }

    ui.separator();
    ui.label(egui::RichText::new("SPATIAL CLEANING").small().strong().color(theme::text_muted()));
    if ui.button("ZapLine-plus (mains removal)").clicked() {
        res.add_step = Some(StepKind::ZapLine(ZapLineStep {
            enabled: true,
            line_mode: LineFreqMode::AutoFromBids { fallback_hz: mains },
            adaptive: true,
            n_remove: None,
        }));
        ui.close_menu();
    }
    if ui.button("ASR cleaning (burst rejection)").clicked() {
        res.add_step = Some(StepKind::Asr(AsrSpec { enabled: true, cutoff: 20.0, ..AsrSpec::default() }));
        ui.close_menu();
    }

    ui.separator();
    ui.label(egui::RichText::new("REFERENCE & ICA").small().strong().color(theme::text_muted()));
    if ui.button("Montage (CAR / Ref / Bipolar / CSD)").clicked() {
        res.add_step = Some(StepKind::Montage(RecipeMontage::Average));
        ui.close_menu();
    }
    if ui.button("Auto-ICA (biophysical artifact rejection)").clicked() {
        res.add_step = Some(StepKind::AutoIca(IcaRecipeStep::default()));
        ui.close_menu();
    }

    ui.separator();
    ui.label(egui::RichText::new("SPECTRAL & RATE").small().strong().color(theme::text_muted()));
    if ui.button("Detrend (Mean / Median / Linear)").clicked() {
        res.add_step = Some(StepKind::Detrend(DetrendStep::default()));
        ui.close_menu();
    }
    if ui.button("Filters (IIR band-pass / HP / LP / Notch)").clicked() {
        res.add_step = Some(StepKind::Filters(FilterStep {
            filters: vec![FilterSpec::new(FilterKind::BandPass { low_hz: 0.5, high_hz: 40.0, order: 4 })],
            default_scope: FilterScope::Eeg,
            notch_auto_mains: false,
        }));
        ui.close_menu();
    }
    if ui.button("Resample (polyphase FIR)").clicked() {
        res.add_step = Some(StepKind::Resample(ResampleStep::default()));
        ui.close_menu();
    }

    ui.separator();
    ui.label(egui::RichText::new("QC & FRAMING").small().strong().color(theme::text_muted()));
    if ui.button("Bad segments (DC-invariant peak-to-peak / flat)").clicked() {
        res.add_step = Some(StepKind::BadSegments(BadSegmentStep::default()));
        ui.close_menu();
    }
    if ui.button("Normalize (Robust / Z-score)").clicked() {
        res.add_step = Some(StepKind::Normalize(NormalizeStep::default()));
        ui.close_menu();
    }
    if ui.button("Trim (edge crop / event window)").clicked() {
        res.add_step = Some(StepKind::Trim(TrimMode::Edge { start_s: 2.0, end_s: 2.0 }));
        ui.close_menu();
    }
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
    // Row 1: Name + dirty dot + Steps chip + Undo/Redo + Target doc + Warning jump badge.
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
            let (rect, resp) = ui.allocate_exact_size(vec2(8.0, 14.0), Sense::hover());
            ui.painter().circle_filled(rect.center(), 3.2, theme::warn());
            resp.on_hover_text("Unsaved changes to working recipe");
        }
        let active = recipe.active_step_count();
        let total = recipe.steps.len();
        let chip_val = if active == total {
            format!("{active}")
        } else {
            format!("{active}/{total}")
        };
        let val_col = if active > 0 { theme::accent_active() } else { theme::text_muted() };
        let _ = theme::chip_kv(ui, "Steps", theme::text_muted(), &chip_val, val_col);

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
                .width(150.0)
                .selected_text(cur_name)
                .show_ui(ui, |ui| {
                    for (id, name) in ctx_info.open_docs {
                        if ui.selectable_label(ctx_info.target_doc == Some(*id), name).clicked() {
                            res.set_target = Some(*id);
                        }
                    }
                });
        }

        if let Some((ref lbl, pct)) = ctx_info.busy_status {
            theme::bar_divider(ui);
            super::loading::Busy::new(lbl).with_progress(pct).inline(ui, 13.0, true);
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
                    *bufs.selected_item = first.target;
                    *bufs.show_methods = false;
                }
            }
        }
    });

    ui.add_space(theme::space::XS);

    // Row 2: Presets · + Step · Sort (if non-canonical) · Extract · Apply · Bake to tab · Apply all · Run BIDS · Save / Load · Methods · Reset.
    let live_ok = recipe.is_live_compatible();
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(theme::space::GAP, theme::space::XS);
        ui.menu_button(format!("{}  Presets", icon::SPARKLE), |ui| {
            ui.set_min_width(300.0);
            for (title, sub, preset) in Recipe::presets(ctx_info.mains_hz) {
                if ui.button(title).on_hover_text(sub).clicked() {
                    res.load_preset = Some(preset);
                    ui.close_menu();
                }
            }
        }).response.on_hover_text("Load a literature-grounded EEG/PSG preprocessing template");

        ui.menu_button(format!("{}  Step", icon::PLUS), |ui| {
            add_step_menu_contents(ui, ctx_info.mains_hz, res);
        }).response.on_hover_text("Append a processing step to the pipeline");

        if !recipe.is_canonical_order() {
            if ui.button(format!("{}  Sort", icon::SORT_ASCENDING))
                .on_hover_text("Sort steps into canonical neuroscience order (undoable)")
                .clicked()
            {
                res.sort_canonical = true;
            }
        }

        theme::bar_divider(ui);
        let has_target = ctx_info.target_doc.is_some();
        if ui.add_enabled(has_target, egui::Button::new(format!("{}  Extract", icon::DOWNLOAD_SIMPLE)))
            .on_hover_text("Capture the target file's current live edits as an ordered recipe")
            .clicked()
        {
            res.extract = true;
        }

        // Primary action promotes `Bake to tab` when the recipe is multi-pass or custom-ordered.
        let apply_btn = if live_ok && has_target {
            egui::Button::new(
                egui::RichText::new(format!("{}  Apply", icon::PLAY)).color(theme::on_accent()),
            ).fill(theme::accent())
        } else {
            egui::Button::new(format!("{}  Apply", icon::PLAY))
        };
        let apply_tip = if live_ok {
            "Apply this recipe to the target file as a live non-destructive overlay (single undo)"
        } else {
            "Project single-pass live steps onto the target file — use 'Bake to tab' for exact multi-pass/custom order"
        };
        if ui.add_enabled(has_target, apply_btn).on_hover_text(apply_tip).clicked() {
            res.apply = true;
        }

        let bake_btn = if !live_ok && has_target {
            egui::Button::new(
                egui::RichText::new(format!("{}  Bake to tab", icon::FLASK)).color(theme::on_accent()),
            ).fill(theme::accent())
        } else {
            egui::Button::new(format!("{}  Bake to tab", icon::FLASK))
        };
        if ui.add_enabled(has_target, bake_btn)
            .on_hover_text("Execute every step sequentially in exact order and open the baked result in a new tab")
            .clicked()
        {
            res.bake_to_tab = true;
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
            .on_hover_text("Save recipe to .json (v4 portable ordered format)")
            .clicked()
        {
            res.save = true;
        }
        if ui.button(format!("{}  Load…", icon::FOLDER_OPEN))
            .on_hover_text("Load a recipe .json (supports v1–v3 auto-migration)")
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
            .on_hover_text("Clear all steps from this recipe (undoable)")
            .clicked()
        {
            res.clear_all = true;
        }
    });
}

// ── Left Column: Dynamic Ordered Pipeline Spine ───────────────────────────────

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
        if !recipe.is_canonical_order() {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(egui::RichText::new("Custom order").small().color(theme::warn()));
            });
        }
    });
    ui.add_space(theme::space::XS);

    const RAIL_W: f32 = 22.0;
    let rail_x = ui.cursor().left() + 9.0;
    let mut anchors: Vec<(SelectedItem, f32, bool)> = Vec::with_capacity(recipe.steps.len() + 2);

    // 1. Pinned Raw input card
    {
        let item = SelectedItem::Input;
        let selected = !*bufs.show_methods && *bufs.selected_item == item;
        let summary = if let Some(fs) = ctx_info.sfreq {
            let ch = ctx_info.channel_names.len();
            let line = ctx_info.file_line_hz.map(|f| format!(" · {f:.0} Hz mains")).unwrap_or_default();
            format!("{fs:.0} Hz · {ch} ch{line}")
        } else {
            "Portable template (no file bound)".to_string()
        };
        let rect = pinned_card(ui, RAIL_W, "Raw input", &summary, selected, item, issues, bufs);
        anchors.push((item, rect.center().y, true));
        ui.add_space(4.0);
    }

    // 2. Dynamic ordered step cards (or clean empty-state prompt)
    if recipe.steps.is_empty() {
        ui.horizontal(|ui| {
            ui.add_space(RAIL_W);
            let card_w = (ui.available_width() - 2.0).max(160.0);
            egui::Frame::none()
                .fill(theme::bg())
                .stroke(Stroke::new(1.0, theme::border()))
                .rounding(theme::RADIUS)
                .inner_margin(egui::Margin::symmetric(theme::space::MD, theme::space::SM))
                .show(ui, |ui| {
                    let inner_w = (card_w - 2.0 * theme::space::MD).max(120.0);
                    ui.vertical(|ui| {
                        ui.set_min_width(inner_w);
                        ui.set_max_width(inner_w);
                        ui.muted_label("No processing steps yet.");
                        ui.faint_label("Pick a Preset above or click + Add step below to build your pipeline in any order.");
                    });
                });
        });
        ui.add_space(4.0);
    } else {
        for (idx, step) in recipe.steps.iter().enumerate() {
            let item = SelectedItem::Step(idx);
            let on = step.enabled;
            let selected = !*bufs.show_methods && *bufs.selected_item == item;
            let step_warn = issues.iter()
                .filter(|i| i.target == item && matches!(i.severity, ValidationSeverity::Warn | ValidationSeverity::Error))
                .max_by_key(|i| if i.severity == ValidationSeverity::Error { 2 } else { 1 });

            let row_resp = ui.horizontal(|ui| {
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
                let mut select_clicked = false;
                let fr = egui::Frame::none()
                    .fill(fill)
                    .stroke(Stroke::new(if selected { 1.5 } else { 1.0 }, stroke_col))
                    .rounding(theme::RADIUS)
                    .inner_margin(egui::Margin::symmetric(theme::space::SM, 4.0))
                    .show(ui, |ui| {
                        let inner_w = (card_w - 2.0 * theme::space::SM).max(120.0);
                        ui.vertical(|ui| {
                            ui.set_min_width(inner_w);
                            ui.set_max_width(inner_w);
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 4.0;
                                // Drag-to-reorder grip handle
                                let grip = ui.add(
                                    egui::Label::new(
                                        egui::RichText::new(icon::DOTS_SIX_VERTICAL).color(theme::text_faint()),
                                    ).sense(Sense::drag()),
                                ).on_hover_cursor(egui::CursorIcon::Grab)
                                 .on_hover_text("Drag to reorder step");
                                grip.dnd_set_drag_payload(StepDrag(idx));

                                // Bypass checkbox
                                let mut v = on;
                                if ui.checkbox(&mut v, "").on_hover_text("Enable / bypass step").changed() {
                                    res.toggle_step = Some(idx);
                                }

                                // Step number + label (truncated & clickable without overlapping controls)
                                let title = format!("{} · {}", idx + 1, step.kind.label());
                                let tcol = if selected {
                                    theme::accent_active()
                                } else if on {
                                    theme::text_primary()
                                } else {
                                    theme::text_muted()
                                };
                                let reserve = if step_warn.is_some() { 38.0 } else { 20.0 };
                                let lbl_w = (ui.available_width() - reserve).max(60.0);
                                let title_area = ui.allocate_ui_with_layout(
                                    vec2(lbl_w, 18.0),
                                    egui::Layout::left_to_right(egui::Align::Center),
                                    |ui| {
                                        ui.add(egui::Label::new(egui::RichText::new(title).strong().color(tcol)).truncate());
                                    },
                                );
                                if ui.interact(
                                    title_area.response.rect,
                                    ui.id().with(("recipe_step_title", idx)),
                                    Sense::click(),
                                ).on_hover_cursor(egui::CursorIcon::PointingHand).clicked() {
                                    select_clicked = true;
                                }

                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    if ui.add(egui::Button::new(egui::RichText::new(icon::X).small().color(theme::text_faint())).frame(false))
                                        .on_hover_text("Remove step")
                                        .clicked()
                                    {
                                        res.remove_step = Some(idx);
                                    }
                                    if let Some(iss) = step_warn {
                                        let wc = if iss.severity == ValidationSeverity::Error { theme::error() } else { theme::warn() };
                                        ui.label(egui::RichText::new(icon::WARNING).small().color(wc))
                                            .on_hover_text(&iss.message);
                                    }
                                });
                            });
                            let summary = if on { step.kind.summary() } else { format!("Bypassed · {}", step.kind.summary()) };
                            let sum_area = ui.allocate_ui_with_layout(
                                vec2(inner_w, 16.0),
                                egui::Layout::left_to_right(egui::Align::Center),
                                |ui| {
                                    ui.add(
                                        egui::Label::new(
                                            egui::RichText::new(summary)
                                                .small()
                                                .color(if on { theme::text_muted() } else { theme::text_faint() }),
                                        ).truncate(),
                                    );
                                },
                            );
                            if ui.interact(
                                sum_area.response.rect,
                                ui.id().with(("recipe_step_sum", idx)),
                                Sense::click(),
                            ).on_hover_cursor(egui::CursorIcon::PointingHand).clicked() {
                                select_clicked = true;
                            }
                        });
                    });
                if select_clicked {
                    *bufs.selected_item = item;
                    *bufs.show_methods = false;
                }
                fr.response
            });

            // Drop target indicator for drag-reordering
            let rect = row_resp.inner.rect;
            let ptr = ui.input(|inp| inp.pointer.interact_pos());
            if let (Some(p), Some(_)) = (ptr, row_resp.response.dnd_hover_payload::<StepDrag>()) {
                let before = p.y < rect.center().y;
                let y = if before { rect.top() } else { rect.bottom() };
                ui.painter().hline(rect.x_range(), y, Stroke::new(2.0, theme::accent()));
                if let Some(from) = row_resp.response.dnd_release_payload::<StepDrag>() {
                    let to = if before { idx } else { idx + 1 };
                    res.move_step = Some((from.0, to));
                }
            }

            anchors.push((item, rect.center().y, on));
            ui.add_space(4.0);
        }
    }

    // 3. Inline "+ Add step" button before Output
    ui.horizontal(|ui| {
        ui.add_space(RAIL_W);
        ui.menu_button(format!("{}  Add step", icon::PLUS), |ui| {
            add_step_menu_contents(ui, ctx_info.mains_hz, res);
        }).response.on_hover_text("Append a new processing step to the pipeline");
    });
    ui.add_space(6.0);

    // 4. Pinned Output card
    {
        let item = SelectedItem::Output;
        let selected = !*bufs.show_methods && *bufs.selected_item == item;
        let sc = if recipe.output.write_bids_sidecars { " · BIDS sidecars" } else { "" };
        let summary = format!("{} · {}{sc}", recipe.output.channel_policy.label(), recipe.output.format.label());
        let rect = pinned_card(ui, RAIL_W, "Output", &summary, selected, item, issues, bufs);
        anchors.push((item, rect.center().y, true));
    }

    // 5. Paint continuous vertical signal spine along `rail_x`
    let p = ui.painter();
    if anchors.len() >= 2 {
        let top_y = anchors.first().unwrap().1;
        let bot_y = anchors.last().unwrap().1;
        p.line_segment(
            [pos2(rail_x, top_y), pos2(rail_x, bot_y)],
            Stroke::new(2.0, theme::accent()),
        );
        for &(item, cy, on) in &anchors {
            let selected = !*bufs.show_methods && *bufs.selected_item == item;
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

#[allow(clippy::too_many_arguments)]
fn pinned_card(
    ui:       &mut egui::Ui,
    rail_w:   f32,
    title:    &str,
    summary:  &str,
    selected: bool,
    item:     SelectedItem,
    issues:   &[ValidationIssue],
    bufs:     &mut RecipeBuffers<'_>,
) -> egui::Rect {
    let warn = issues.iter()
        .filter(|i| i.target == item && matches!(i.severity, ValidationSeverity::Warn | ValidationSeverity::Error))
        .max_by_key(|i| if i.severity == ValidationSeverity::Error { 2 } else { 1 });

    ui.horizontal(|ui| {
        ui.add_space(rail_w);
        let card_w = (ui.available_width() - 2.0).max(160.0);
        let fill = if selected { theme::accent_weak() } else { theme::panel() };
        let stroke_col = if selected { theme::accent() } else { theme::border_strong() };
        let mut select_clicked = false;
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
                        let tcol = if selected { theme::accent_active() } else { theme::text_primary() };
                        let reserve = if warn.is_some() { 20.0 } else { 0.0 };
                        let lbl_w = (inner_w - reserve).max(60.0);
                        let title_area = ui.allocate_ui_with_layout(
                            vec2(lbl_w, 18.0),
                            egui::Layout::left_to_right(egui::Align::Center),
                            |ui| {
                                ui.add(egui::Label::new(egui::RichText::new(title).strong().color(tcol)).truncate());
                            },
                        );
                        if ui.interact(
                            title_area.response.rect,
                            ui.id().with(("recipe_pinned_title", title)),
                            Sense::click(),
                        ).on_hover_cursor(egui::CursorIcon::PointingHand).clicked() {
                            select_clicked = true;
                        }
                        if let Some(iss) = warn {
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                let wc = if iss.severity == ValidationSeverity::Error { theme::error() } else { theme::warn() };
                                ui.label(egui::RichText::new(icon::WARNING).small().color(wc))
                                    .on_hover_text(&iss.message);
                            });
                        }
                    });
                    let sum_area = ui.allocate_ui_with_layout(
                        vec2(inner_w, 16.0),
                        egui::Layout::left_to_right(egui::Align::Center),
                        |ui| {
                            ui.add(
                                egui::Label::new(egui::RichText::new(summary).small().color(theme::text_muted())).truncate(),
                            );
                        },
                    );
                    if ui.interact(
                        sum_area.response.rect,
                        ui.id().with(("recipe_pinned_sum", title)),
                        Sense::click(),
                    ).on_hover_cursor(egui::CursorIcon::PointingHand).clicked() {
                        select_clicked = true;
                    }
                });
            });
        if select_clicked {
            *bufs.selected_item = item;
            *bufs.show_methods = false;
        }
        fr.response.rect
    }).inner
}

// ── Right Column: Spacious Stage Inspector + Methods Drawer + Preflight ──────

fn stage_inspector(
    ui:       &mut egui::Ui,
    recipe:   &Recipe,
    ctx_info: &RecipeContext<'_>,
    issues:   &[ValidationIssue],
    bufs:     &mut RecipeBuffers<'_>,
    res:      &mut RecipeResult,
) {
    if *bufs.show_methods {
        methods_drawer(ui, recipe, bufs);
        return;
    }

    match *bufs.selected_item {
        SelectedItem::Input => {
            ui.label(egui::RichText::new("Raw input").size(theme::text::HEADING).strong().color(theme::text_primary()));
            ui.add_space(theme::space::XS);
            ui.separator();
            ui.add_space(theme::space::SM);
            inspect_input(ui, recipe, ctx_info, bufs, res);
        }
        SelectedItem::Output => {
            ui.label(egui::RichText::new("Output").size(theme::text::HEADING).strong().color(theme::text_primary()));
            ui.add_space(theme::space::XS);
            ui.separator();
            ui.add_space(theme::space::SM);
            inspect_output(ui, recipe, res);
        }
        SelectedItem::Step(idx) => {
            if let Some(step) = recipe.steps.get(idx) {
                let n_steps = recipe.steps.len();
                ui.horizontal(|ui| {
                    let heading = format!("Step {} · {}", idx + 1, step.kind.label());
                    ui.label(egui::RichText::new(heading).size(theme::text::HEADING).strong().color(theme::text_primary()));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = theme::space::XS;
                        if ui.button(egui::RichText::new(icon::X).color(theme::error()))
                            .on_hover_text("Remove step")
                            .clicked()
                        {
                            res.remove_step = Some(idx);
                        }
                        if ui.button(icon::COPY)
                            .on_hover_text("Duplicate step")
                            .clicked()
                        {
                            res.duplicate_step = Some(idx);
                        }
                        if ui.add_enabled(idx + 1 < n_steps, egui::Button::new(icon::ARROW_DOWN))
                            .on_hover_text("Move step down")
                            .clicked()
                        {
                            res.move_step = Some((idx, idx + 2));
                        }
                        if ui.add_enabled(idx > 0, egui::Button::new(icon::ARROW_UP))
                            .on_hover_text("Move step up")
                            .clicked()
                        {
                            res.move_step = Some((idx, idx - 1));
                        }
                    });
                });
                ui.add_space(theme::space::XS);
                ui.separator();
                ui.add_space(theme::space::SM);

                // Master step bypass checkbox in inspector
                let mut enabled = step.enabled;
                if ui.checkbox(&mut enabled, format!("Enable {}", step.kind.label())).changed() {
                    res.toggle_step = Some(idx);
                }
                ui.add_space(theme::space::XS);

                ui.add_enabled_ui(step.enabled, |ui| {
                    match &step.kind {
                        StepKind::ChannelSetup(cs) => inspect_channels(ui, idx, cs, bufs, res),
                        StepKind::DetectBadChannels(d) => inspect_detect_bad(ui, idx, d, bufs, res),
                        StepKind::InterpolateBadChannels => inspect_interp_bad(ui),
                        StepKind::DropBadChannels => inspect_drop_bad(ui),
                        StepKind::ZapLine(z) => inspect_zapline(ui, idx, z, recipe, ctx_info, bufs, res),
                        StepKind::Asr(a) => inspect_asr(ui, idx, a, ctx_info, bufs, res),
                        StepKind::Montage(m) => inspect_montage(ui, idx, m, ctx_info, bufs, res),
                        StepKind::AutoIca(ica) => inspect_ica(ui, idx, ica, bufs, res),
                        StepKind::Detrend(d) => inspect_detrend(ui, idx, d, res),
                        StepKind::Filters(fs) => inspect_filters(ui, idx, fs, ctx_info, bufs, res),
                        StepKind::Resample(r) => inspect_resample(ui, idx, r, ctx_info, bufs, res),
                        StepKind::Normalize(n) => inspect_normalize(ui, idx, n, bufs, res),
                        StepKind::Trim(t) => inspect_trim(ui, idx, t, bufs, res),
                        StepKind::BadSegments(bs) => inspect_bad_segments(ui, idx, bs, bufs, res),
                    }
                });
            }
        }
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
    ui.faint_label("Automatically generated from the current ordered pipeline (also written to methods.txt & recipe.json on BIDS batch runs).");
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
    ui:       &mut egui::Ui,
    step_idx: usize,
    cur:      &ChannelSetupStep,
    bufs:     &mut RecipeBuffers<'_>,
    res:      &mut RecipeResult,
) {
    let mut step = cur.clone();
    let mut changed = false;

    ui.faint_label("Portable per-channel preparation rules resolved by name or * wildcard at this point in the pipeline.");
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
            egui::ComboBox::from_id_salt(("recipe_retype_kind", step_idx))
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

    // 2. Virtual bipolar auxiliary derivations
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
            egui::ComboBox::from_id_salt(("recipe_vbip_kind", step_idx))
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

    // 3. Drop + Rename + Scale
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
        res.set_step = Some((step_idx, StepKind::ChannelSetup(step)));
    }
}

fn inspect_detect_bad(
    ui:       &mut egui::Ui,
    step_idx: usize,
    cur:      &DetectBadStep,
    bufs:     &mut RecipeBuffers<'_>,
    res:      &mut RecipeResult,
) {
    let mut step = *cur;
    let mut changed = false;

    ui.faint_label("Flags bad scalp-EEG channels so subsequent ZapLine-plus, ASR, CAR, and ICA exclude them. Add an 'Interpolate bad channels' or 'Drop bad channels' step wherever you want them repaired or removed (e.g. before CAR or after Auto-ICA).");
    ui.add_space(theme::space::SM);

    theme::card(ui, |ui| {
        ui.horizontal(|ui| {
            ui.muted_label("Source");
            let cur_s = match step.source {
                BadChannelSource::AutoAndBids => 0,
                BadChannelSource::AutoOnly    => 1,
                BadChannelSource::BidsOnly    => 2,
            };
            if let Some(i) = theme::segmented(ui, &["Auto + BIDS", "Auto (PREP)", "BIDS only"], cur_s) {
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
            ui.faint_label("Skips auto-flagging (with warning) if more than this share of EEG channels trips.");

            ui.add_space(theme::space::XS);
            egui::CollapsingHeader::new("PREP thresholds")
                .id_salt(("recipe_badchan_thresholds", step_idx))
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

    if changed {
        res.set_step = Some((step_idx, StepKind::DetectBadChannels(step)));
    }
}

fn inspect_interp_bad(ui: &mut egui::Ui) {
    theme::card(ui, |ui| {
        ui.muted_label("Perrin spherical-spline interpolation (1989)");
        ui.add_space(theme::space::XS);
        ui.faint_label("Reconstructs all currently flagged bad scalp-EEG channels using 50 Legendre terms from good positioned neighbors, then clears their bad flags for downstream steps.");
        ui.add_space(theme::space::XS);
        ui.faint_label("Tip: Place after Auto-ICA to preserve full numerical rank during ICA decomposition, then interpolate before Surface Laplacian (CSD) or grand-averaging.");
    });
}

fn inspect_drop_bad(ui: &mut egui::Ui) {
    theme::card(ui, |ui| {
        ui.muted_label("Drop flagged bad channels");
        ui.add_space(theme::space::XS);
        ui.faint_label("Removes all currently flagged bad scalp-EEG channels from the recording immediately, remapping channel indices cleanly for every downstream step.");
    });
}

#[allow(clippy::too_many_arguments)]
fn inspect_zapline(
    ui:       &mut egui::Ui,
    step_idx: usize,
    cur:      &ZapLineStep,
    recipe:   &Recipe,
    ctx_info: &RecipeContext<'_>,
    bufs:     &mut RecipeBuffers<'_>,
    res:      &mut RecipeResult,
) {
    let mut step = *cur;
    let mut changed = false;

    ui.faint_label("Removes mains fundamental + harmonics via DSS on good scalp-EEG channels without carving a spectral notch hole (de Cheveigné 2020; Klug & Kloosterman 2022).");
    ui.add_space(theme::space::SM);

    theme::card(ui, |ui| {
        ui.horizontal(|ui| {
            ui.muted_label("Mains");
            let cur_m = match step.line_mode {
                LineFreqMode::AutoFromBids { .. } => 0,
                LineFreqMode::Fixed(f) if (f - 60.0).abs() < 1.0 => 2,
                LineFreqMode::Fixed(_) => 1,
            };
            if let Some(i) = theme::segmented(ui, &["Auto (_eeg.json)", "50 Hz", "60 Hz"], cur_m) {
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
                let cur_f = if (fallback_hz - 60.0).abs() < 1.0 { 1 } else { 0 };
                if let Some(i) = theme::segmented(ui, &["50 Hz", "60 Hz"], cur_f) {
                    fallback_hz = if i == 0 { 50.0 } else { 60.0 };
                    step.line_mode = LineFreqMode::AutoFromBids { fallback_hz };
                    changed = true;
                }
            });
        }

        ui.add_space(theme::space::SM);
        ui.horizontal(|ui| {
            ui.muted_label("Mode");
            let cur_a = if step.adaptive { 0 } else { 1 };
            if let Some(i) = theme::segmented(ui, &["Adaptive (30 s chunks)", "Single chunk"], cur_a) {
                step.adaptive = i == 0;
                changed = true;
            }
        });

        ui.add_space(theme::space::SM);
        ui.horizontal(|ui| {
            ui.muted_label("DSS components");
            let cur_k = if step.n_remove.is_none() { 0 } else { 1 };
            if let Some(i) = theme::segmented(ui, &["Auto", "Fixed"], cur_k) {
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

    // Overlap warning + one-click fix if any enabled Filters step has a Notch at the same frequency.
    let z_hz = step.line_mode.resolve(ctx_info.file_line_hz, ctx_info.mains_hz);
    let overlap = recipe.steps.iter().any(|s| {
        s.enabled && match &s.kind {
            StepKind::Filters(fs) => fs.filters.iter().any(|f| {
                f.enabled && matches!(f.kind, FilterKind::Notch { freq_hz, .. } if (freq_hz - z_hz).abs() <= 2.0)
            }),
            _ => false,
        }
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

    if changed {
        res.set_step = Some((step_idx, StepKind::ZapLine(step)));
    }
}

fn inspect_asr(
    ui:       &mut egui::Ui,
    step_idx: usize,
    cur:      &AsrSpec,
    ctx_info: &RecipeContext<'_>,
    bufs:     &mut RecipeBuffers<'_>,
    res:      &mut RecipeResult,
) {
    let mut spec = AsrSpec { enabled: true, ..*cur };
    let mut changed = false;

    theme::card(ui, |ui| {
        ui.horizontal(|ui| {
            ui.muted_label("Metric");
            let cur_m = if spec.metric == crate::asr::AsrMetric::Euclidean { 0 } else { 1 };
            if let Some(i) = theme::segmented(ui, &["Euclidean (ASR)", "Riemannian (rASR)"], cur_m) {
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

    if changed {
        res.set_step = Some((step_idx, StepKind::Asr(spec)));
    }
}

fn inspect_montage(
    ui:       &mut egui::Ui,
    step_idx: usize,
    cur:      &RecipeMontage,
    ctx_info: &RecipeContext<'_>,
    bufs:     &mut RecipeBuffers<'_>,
    res:      &mut RecipeResult,
) {
    let cur_mode = match cur {
        RecipeMontage::Average            => 0,
        RecipeMontage::Reference { .. }   => 1,
        RecipeMontage::BipolarPreset { .. } | RecipeMontage::Bipolar { .. } => 2,
        RecipeMontage::Csd { .. }         => 3,
        RecipeMontage::LegacyIndices { .. } => 4,
    };

    if let Some(i) = theme::segmented(ui, &["CAR", "Ref", "Bipolar", "CSD"], cur_mode.min(3)) {
        if i != cur_mode {
            let next = match i {
                0 => RecipeMontage::Average,
                1 => RecipeMontage::Reference {
                    channels: vec!["M1".into(), "M2".into()],
                    drop_refs: false,
                    fallback_car: true,
                },
                2 => RecipeMontage::BipolarPreset { preset: BipolarPreset::DoubleBanana },
                _ => RecipeMontage::csd_default(),
            };
            res.set_step = Some((step_idx, StepKind::Montage(next)));
            return;
        }
    }
    ui.add_space(theme::space::SM);

    match cur {
        RecipeMontage::Average => {
            theme::card(ui, |ui| {
                ui.muted_label("Common Average Reference (CAR)");
                ui.faint_label("Averages across good/interpolated scalp-EEG channels only; non-EEG & flagged bad channels pass through untouched.");
            });
        }
        RecipeMontage::Reference { channels, drop_refs, fallback_car } => {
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
                            res.set_step = Some((step_idx, StepKind::Montage(RecipeMontage::Reference {
                                channels: preset, drop_refs: dr, fallback_car: fc,
                            })));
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
                                res.set_step = Some((step_idx, StepKind::Montage(RecipeMontage::Reference {
                                    channels: next, drop_refs: dr, fallback_car: fc,
                                })));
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
                            res.set_step = Some((step_idx, StepKind::Montage(RecipeMontage::Reference {
                                channels: next, drop_refs: dr, fallback_car: fc,
                            })));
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
                                            res.set_step = Some((step_idx, StepKind::Montage(RecipeMontage::Reference {
                                                channels: next, drop_refs: dr, fallback_car: fc,
                                            })));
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
                    .on_hover_text("Excludes the reference electrode(s) after subtraction (avoids flat-zero Cz − Cz channels)")
                    .changed();
                opt_changed |= ui.checkbox(&mut fc, "Fall back to CAR if reference electrodes are missing")
                    .on_hover_text("Useful on multi-site BIDS cohorts where some sites lack mastoids (M1/M2)")
                    .changed();
                if opt_changed {
                    res.set_step = Some((step_idx, StepKind::Montage(RecipeMontage::Reference {
                        channels: channels.clone(), drop_refs: dr, fallback_car: fc,
                    })));
                }
            });
        }
        RecipeMontage::BipolarPreset { preset } => {
            theme::card(ui, |ui| {
                ui.muted_label("Portable 10-20 bipolar preset");
                ui.add_space(theme::space::XS);
                ui.horizontal_wrapped(|ui| {
                    for p in [BipolarPreset::DoubleBanana, BipolarPreset::Transverse] {
                        if theme::chip_toggle(ui, p.label(), *preset == p, None).clicked() {
                            res.set_step = Some((step_idx, StepKind::Montage(RecipeMontage::BipolarPreset { preset: p })));
                        }
                    }
                    if ui.button("Custom pairs…").clicked() {
                        res.set_step = Some((step_idx, StepKind::Montage(RecipeMontage::Bipolar {
                            pairs: vec![("Fp1".into(), "F3".into()), ("F3".into(), "C3".into())],
                        })));
                    }
                });
                ui.add_space(theme::space::XS);
                ui.faint_label("Resolved per file by 10-20 electrode names (with T3/T7, T4/T8, T5/P7, T6/P8 aliases).");
            });
        }
        RecipeMontage::Bipolar { pairs } => {
            theme::card(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.muted_label("Custom named bipolar pairs");
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.button("10-20 Double-banana").clicked() {
                            res.set_step = Some((step_idx, StepKind::Montage(RecipeMontage::BipolarPreset { preset: BipolarPreset::DoubleBanana })));
                        }
                    });
                });
                ui.add_space(theme::space::XS);
                for (i, (a, b)) in pairs.iter().enumerate() {
                    ui.horizontal(|ui| {
                        if ui.add(egui::Button::new(icon::X).frame(false)).clicked() {
                            let mut next = pairs.clone();
                            next.remove(i);
                            res.set_step = Some((step_idx, StepKind::Montage(RecipeMontage::Bipolar { pairs: next })));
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
                            res.set_step = Some((step_idx, StepKind::Montage(RecipeMontage::Bipolar { pairs: next })));
                            bufs.bip_a_input.clear();
                            bufs.bip_b_input.clear();
                        }
                    }
                });
            });
        }
        RecipeMontage::Csd { lambda, stiffness, n_legendre, head_radius } => {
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
                            res.set_step = Some((step_idx, StepKind::Montage(RecipeMontage::csd_default())));
                        }
                    });
                });
                if changed {
                    res.set_step = Some((step_idx, StepKind::Montage(RecipeMontage::Csd {
                        lambda:      10.0_f64.powf(*bufs.csd_lambda_exp),
                        stiffness:   (*bufs.csd_stiffness).clamp(2, 6),
                        n_legendre:  (*bufs.csd_legendre).clamp(20, 100),
                        head_radius: (*bufs.csd_radius_cm / 100.0).clamp(0.05, 0.15),
                    })));
                }
            });
        }
        RecipeMontage::LegacyIndices { .. } => {
            theme::card(ui, |ui| {
                ui.colored_label(
                    theme::warn(),
                    format!("{}  Legacy v1 index-based montage (not portable across differing channel layouts).", icon::WARNING),
                );
                if !ctx_info.channel_names.is_empty() {
                    ui.add_space(theme::space::XS);
                    if ui.button("Convert indices to electrode names using target file").clicked() {
                        res.convert_legacy_montage = Some(step_idx);
                    }
                }
            });
        }
    }
}

fn inspect_ica(
    ui:       &mut egui::Ui,
    step_idx: usize,
    cur:      &IcaRecipeStep,
    bufs:     &mut RecipeBuffers<'_>,
    res:      &mut RecipeResult,
) {
    let mut step = IcaRecipeStep { enabled: true, ..*cur };
    let mut changed = false;

    ui.faint_label("Fits ICA on scalp EEG using an internal 1.0 Hz zero-phase HP copy (Winkler et al. 2015), correlates with external EOG/ECG when present, and projects out selected artifact classes.");
    ui.add_space(theme::space::SM);

    theme::card(ui, |ui| {
        ui.horizontal(|ui| {
            ui.muted_label("Solver");
            let cur_m = if step.method == IcaMethod::FastIca { 0 } else { 1 };
            if let Some(i) = theme::segmented(ui, &["FastICA", "Ext. Infomax"], cur_m) {
                step.method = if i == 0 { IcaMethod::FastIca } else { IcaMethod::ExtInfomax };
                changed = true;
            }
        });
        ui.add_space(theme::space::SM);
        ui.horizontal(|ui| {
            ui.muted_label("Components");
            let cur_k = if step.n_components.is_none() { 0 } else { 1 };
            if let Some(i) = theme::segmented(ui, &["All EEG", "Cap"], cur_k) {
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
            .id_salt(("recipe_ica_thresholds", step_idx))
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

    if changed {
        res.set_step = Some((step_idx, StepKind::AutoIca(step)));
    }
}

fn inspect_detrend(
    ui:       &mut egui::Ui,
    step_idx: usize,
    cur:      &DetrendStep,
    res:      &mut RecipeResult,
) {
    let mut step = *cur;
    let mut changed = false;
    theme::card(ui, |ui| {
        ui.muted_label("DC / slow-drift detrending (exact f64)");
        ui.add_space(theme::space::XS);
        ui.horizontal_wrapped(|ui| {
            ui.muted_label("Mode");
            let cur_m = match step.mode {
                DetrendMode::Mean   => 0,
                DetrendMode::Median => 1,
                DetrendMode::Linear => 2,
                DetrendMode::Off    => 0,
            };
            if let Some(i) = theme::segmented(ui, &["Mean", "Median", "Linear"], cur_m) {
                step.mode = match i {
                    1 => DetrendMode::Median,
                    2 => DetrendMode::Linear,
                    _ => DetrendMode::Mean,
                };
                changed = true;
            }
        });
        ui.add_space(theme::space::SM);
        ui.horizontal(|ui| {
            ui.muted_label("Scope");
            let cur_s = match step.scope {
                FilterScope::Eeg => 0,
                FilterScope::Exg => 1,
                _                => 2,
            };
            if let Some(i) = theme::segmented(ui, &["EEG", "ExG", "All"], cur_s) {
                step.scope = match i {
                    0 => FilterScope::Eeg,
                    1 => FilterScope::Exg,
                    _ => FilterScope::All,
                };
                changed = true;
            }
        });
        ui.add_space(theme::space::XS);
        ui.faint_label("Removes DC offsets or linear ramps without IIR high-pass phase ringing.");
    });
    if changed {
        res.set_step = Some((step_idx, StepKind::Detrend(step)));
    }
}

fn inspect_filters(
    ui:       &mut egui::Ui,
    step_idx: usize,
    cur:      &FilterStep,
    ctx_info: &RecipeContext<'_>,
    bufs:     &mut RecipeBuffers<'_>,
    res:      &mut RecipeResult,
) {
    let mut fs = cur.clone();
    let mut changed = false;
    let mains = ctx_info.file_line_hz.unwrap_or(ctx_info.mains_hz);
    let selected = bufs.selected.filter(|&i| i < fs.filters.len());

    // Default Scope + Add menu
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(theme::space::GAP, theme::space::XS);
        ui.muted_label("Default scope");
        let cur_sc = match fs.default_scope {
            FilterScope::Eeg => 0,
            FilterScope::Exg => 1,
            _                => 2,
        };
        if let Some(i) = theme::segmented(ui, &["EEG", "ExG", "All"], cur_sc) {
            fs.default_scope = match i {
                0 => FilterScope::Eeg,
                1 => FilterScope::Exg,
                _ => FilterScope::All,
            };
            changed = true;
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.menu_button(format!("{}  Add", icon::PLUS), |ui| {
                for (label, kind) in add_menu(mains) {
                    if ui.button(label).clicked() {
                        fs.add_filter(kind);
                        *bufs.selected = Some(fs.filters.len().saturating_sub(1));
                        changed = true;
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
            if ui.small_button(lbl).on_hover_text(format!("Set this filter step to {lo}–{hi} Hz order-4 band-pass")).clicked() {
                fs.filters = vec![FilterSpec::new(FilterKind::BandPass { low_hz: lo, high_hz: hi, order: 4 })];
                *bufs.selected = None;
                changed = true;
            }
        }
    });

    ui.add_space(theme::space::XS);
    if ui.checkbox(&mut fs.notch_auto_mains, "Adapt 50/60 Hz notch (& harmonics) to BIDS _eeg.json PowerLineFrequency")
        .changed()
    {
        changed = true;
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
    if fs.filters.is_empty() {
        theme::card(ui, |ui| {
            ui.faint_label("No IIR filters in cascade — click + Add or a band chip above.");
        });
    } else {
        let mut toggle_i = None;
        let mut delete_i = None;
        let mut scope_set: Option<(usize, Option<FilterScope>)> = None;
        let mut reorder: Option<(usize, usize)> = None;

        theme::card(ui, |ui| {
            for (idx, f) in fs.filters.iter().enumerate() {
                let row = ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = theme::space::SM;
                    let handle = ui.add(
                        egui::Label::new(egui::RichText::new(icon::DOTS_SIX_VERTICAL).color(theme::text_faint()))
                            .sense(Sense::drag()),
                    );
                    handle.dnd_set_drag_payload(idx);
                    let mut on = f.enabled;
                    if ui.checkbox(&mut on, "").changed() { toggle_i = Some(idx); }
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
                    egui::ComboBox::from_id_salt(("recipe_flt_scope", step_idx, idx))
                        .width(56.0)
                        .selected_text(sc_lbl)
                        .show_ui(ui, |ui| {
                            for &opt in &PER_FILTER_SCOPES {
                                let lbl = opt.map_or("Default", FilterScope::label);
                                if ui.selectable_label(f.scope == opt, lbl).clicked() {
                                    scope_set = Some((idx, opt));
                                }
                            }
                        });
                    if ui.add(egui::Button::new(icon::X).frame(false)).on_hover_text("Delete filter").clicked() {
                        delete_i = Some(idx);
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
                        reorder = Some((*from, to));
                    }
                }
            }
        });

        if let Some(i) = toggle_i { fs.toggle_filter(i); changed = true; }
        if let Some((i, sc)) = scope_set { fs.set_filter_scope_at(i, sc); changed = true; }
        if let Some((from, to)) = reorder { fs.reorder_filter(from, to); *bufs.selected = None; changed = true; }
        if let Some(i) = delete_i { fs.delete_filter(i); *bufs.selected = None; changed = true; }

        // Selected-filter parameter editor
        if let Some(idx) = selected {
            if let Some(f) = fs.filters.get(idx).copied() {
                ui.add_space(theme::space::SM);
                theme::card(ui, |ui| {
                    if let Some(new_kind) = filter_editor(ui, step_idx, &f.kind, bufs, res) {
                        fs.set_filter_kind(idx, new_kind);
                        changed = true;
                    }
                });
            }
        }

        // Live composite zero-phase Bode magnitude response preview
        if fs.filters.iter().any(|f| f.enabled) {
            ui.add_space(theme::space::SM);
            let has_mixed_scopes = fs.filters.iter().any(|f| f.enabled && f.scope.is_some());
            let bode_specs: Vec<FilterSpec> = if has_mixed_scopes {
                let mut distinct: Vec<FilterScope> = Vec::new();
                for f in &fs.filters {
                    if f.enabled {
                        let sc = f.scope.unwrap_or(fs.default_scope);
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
                fs.filters.iter().copied()
                    .filter(|f| f.enabled && {
                        let fsc = f.scope.unwrap_or(fs.default_scope);
                        fsc == preview || fsc == FilterScope::All
                            || (fsc == FilterScope::Exg && matches!(preview, FilterScope::Eeg | FilterScope::Eog | FilterScope::Emg | FilterScope::Ecg))
                    })
                    .collect()
            } else {
                fs.filters.clone()
            };
            let eval_fs = ctx_info.sfreq.unwrap_or(512.0).max(20.0);
            let chain = FilterChain::design(&bode_specs, eval_fs as f32);
            crate::ui::filters::draw_bode_response(ui, &chain, &bode_specs, eval_fs, false);
        }
    }

    if changed {
        res.set_step = Some((step_idx, StepKind::Filters(fs)));
    }
}

fn inspect_resample(
    ui:       &mut egui::Ui,
    step_idx: usize,
    cur:      &ResampleStep,
    ctx_info: &RecipeContext<'_>,
    bufs:     &mut RecipeBuffers<'_>,
    res:      &mut RecipeResult,
) {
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
                res.set_step = Some((step_idx, StepKind::Resample(ResampleStep {
                    target_hz: (*bufs.resample_rate).clamp(16.0, 4096.0) as f32,
                })));
            }
        });
        ui.add_space(theme::space::XS);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = theme::space::XS;
            for &hz in &RESAMPLE_PRESETS {
                let active = (cur.target_hz - hz).abs() < 0.5;
                if theme::chip_toggle(ui, &format!("{hz:.0} Hz"), active, None).clicked() {
                    *bufs.resample_rate = hz as f64;
                    res.set_step = Some((step_idx, StepKind::Resample(ResampleStep { target_hz: hz })));
                }
            }
        });
        if let Some(src) = ctx_info.sfreq {
            if (cur.target_hz as f64) > src + 0.5 {
                ui.add_space(theme::space::XS);
                ui.colored_label(
                    theme::warn(),
                    format!("Upsamples from {src:.0} Hz — does not add high-frequency detail."),
                );
            }
        }
        ui.add_space(theme::space::SM);
        ui.faint_label("Polyphase FIR anti-aliasing (DC-demeaned to prevent edge ringing). Drag this step above ZapLine/ASR/Auto-ICA to perform early downsampling.");
    });
}

fn inspect_normalize(
    ui:       &mut egui::Ui,
    step_idx: usize,
    cur:      &NormalizeStep,
    bufs:     &mut RecipeBuffers<'_>,
    res:      &mut RecipeResult,
) {
    use crate::io::Normalize;
    let mut step = *cur;
    let mut changed = false;
    let modes = [
        (Normalize::Robust, "Robust",  "Per-channel (x − median) / IQR — robust to outliers."),
        (Normalize::ZScore, "Z-score", "Per-channel (x − mean) / SD — zero mean, unit variance."),
    ];
    let labels: Vec<&str> = modes.iter().map(|(_, l, _)| *l).collect();
    let sel = modes.iter().position(|(m, _, _)| *m == step.mode).unwrap_or(0);
    theme::card(ui, |ui| {
        if let Some(i) = theme::segmented(ui, &labels, sel) {
            step.mode = modes[i].0;
            changed = true;
        }
        ui.add_space(theme::space::XS);
        ui.muted_label(modes[sel].2);
        ui.add_space(theme::space::SM);
        ui.horizontal(|ui| {
            ui.muted_label("Scope");
            let cur_s = match step.scope {
                FilterScope::Eeg => 0,
                FilterScope::Exg => 1,
                _                => 2,
            };
            if let Some(i) = theme::segmented(ui, &["EEG", "ExG", "All"], cur_s) {
                step.scope = match i {
                    0 => FilterScope::Eeg,
                    1 => FilterScope::Exg,
                    _ => FilterScope::All,
                };
                changed = true;
            }
        });
        ui.add_space(theme::space::XS);
        ui.horizontal_wrapped(|ui| {
            ui.muted_label("Clamp");
            if theme::chip_toggle(ui, "Off", step.clamp.is_none(), None).clicked() {
                step.clamp = None;
                changed = true;
            }
            for &v in &[5.0_f32, 10.0, 20.0] {
                let active = step.clamp.is_some_and(|c| (c - v).abs() < 0.05);
                if theme::chip_toggle(ui, &format!("±{v:.0}"), active, None).clicked() {
                    *bufs.norm_clamp_buf = v as f64;
                    step.clamp = Some(v);
                    changed = true;
                }
            }
            if step.clamp.is_some() {
                let r = ui.add(egui::DragValue::new(bufs.norm_clamp_buf).speed(0.5).range(1.0..=100.0).prefix("±"));
                if r.drag_stopped() || r.lost_focus() {
                    step.clamp = Some((*bufs.norm_clamp_buf).clamp(1.0, 100.0) as f32);
                    changed = true;
                }
            }
        });
        ui.add_space(theme::space::XS);
        ui.faint_label("Protects Status/trigger channels when scoped to EEG or ExG. Use BrainVision or XDF for unclipped float32 output.");
    });
    if changed {
        res.set_step = Some((step_idx, StepKind::Normalize(step)));
    }
}

fn inspect_trim(
    ui:       &mut egui::Ui,
    step_idx: usize,
    cur:      &TrimMode,
    bufs:     &mut RecipeBuffers<'_>,
    res:      &mut RecipeResult,
) {
    theme::card(ui, |ui| {
        ui.muted_label("Portable time trim / crop");
        ui.add_space(theme::space::XS);
        let cur_m = match cur {
            TrimMode::EventWindow { .. } => 1,
            _                            => 0,
        };
        if let Some(i) = theme::segmented(ui, &["Edge trim", "Event window"], cur_m) {
            let next = if i == 1 {
                TrimMode::EventWindow {
                    start_marker: bufs.ev_start.clone(),
                    end_marker:   bufs.ev_end.clone(),
                    pad_before_s: *bufs.ev_pad_before,
                    pad_after_s:  *bufs.ev_pad_after,
                }
            } else {
                TrimMode::Edge { start_s: bufs.edge_start.max(0.0), end_s: bufs.edge_end.max(0.0) }
            };
            res.set_step = Some((step_idx, StepKind::Trim(next)));
            return;
        }
        match cur {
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
                    res.set_step = Some((step_idx, StepKind::Trim(TrimMode::EventWindow {
                        start_marker: bufs.ev_start.clone(),
                        end_marker:   bufs.ev_end.clone(),
                        pad_before_s: *bufs.ev_pad_before,
                        pad_after_s:  *bufs.ev_pad_after,
                    })));
                }
            }
            _ => {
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
                    res.set_step = Some((step_idx, StepKind::Trim(TrimMode::Edge {
                        start_s: bufs.edge_start.max(0.0),
                        end_s:   bufs.edge_end.max(0.0),
                    })));
                }
            }
        }
    });
}

fn inspect_bad_segments(
    ui:       &mut egui::Ui,
    step_idx: usize,
    cur:      &BadSegmentStep,
    bufs:     &mut RecipeBuffers<'_>,
    res:      &mut RecipeResult,
) {
    let mut seg = BadSegmentStep { enabled: true, ..*cur };
    let mut changed = false;
    theme::card(ui, |ui| {
        ui.muted_label("Automatic BAD_segment marking (DC-invariant)");
        ui.faint_label("Flags windows exceeding peak-to-peak µV or flat floor on physical-µV scalp EEG.");
        ui.add_space(theme::space::SM);
        ui.horizontal(|ui| {
            ui.muted_label("Action");
            let cur_a = if seg.action == BadSegmentAction::Excise { 1 } else { 0 };
            if let Some(i) = theme::segmented(ui, &["Annotate only (_events.tsv)", "Excise spans"], cur_a) {
                seg.action = if i == 1 { BadSegmentAction::Excise } else { BadSegmentAction::AnnotateOnly };
                changed = true;
            }
        });
        ui.add_space(theme::space::XS);
        ui.horizontal_wrapped(|ui| {
            let mut use_ptp = seg.ptp_max_uv.is_some();
            if ui.checkbox(&mut use_ptp, "Max ptp").changed() {
                seg.ptp_max_uv = use_ptp.then_some((*bufs.seg_ptp_uv).max(1.0));
                changed = true;
            }
            if use_ptp {
                let r = ui.add(egui::DragValue::new(bufs.seg_ptp_uv).speed(5.0).range(10.0..=5000.0).suffix(" µV"));
                if r.drag_stopped() || r.lost_focus() {
                    seg.ptp_max_uv = Some((*bufs.seg_ptp_uv).max(1.0));
                    changed = true;
                }
            }
            let mut use_flat = seg.flat_min_uv.is_some();
            if ui.checkbox(&mut use_flat, "Flat min").changed() {
                seg.flat_min_uv = use_flat.then_some((*bufs.seg_flat_uv).max(0.0));
                changed = true;
            }
            if use_flat {
                let r = ui.add(egui::DragValue::new(bufs.seg_flat_uv).speed(0.05).range(0.0..=50.0).suffix(" µV"));
                if r.drag_stopped() || r.lost_focus() {
                    seg.flat_min_uv = Some((*bufs.seg_flat_uv).max(0.0));
                    changed = true;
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
                changed = true;
            }
        });
    });
    if changed {
        res.set_step = Some((step_idx, StepKind::BadSegments(seg)));
    }
}

fn inspect_output(ui: &mut egui::Ui, recipe: &Recipe, res: &mut RecipeResult) {
    let mut out = recipe.output;
    let mut changed = false;
    theme::card(ui, |ui| {
        ui.muted_label("Channel retention (Bake to tab & BIDS derivative export)");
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
                egui::RichText::new(format!("{}  All checks passed — ready to apply, bake, or batch-run.", icon::CHECK))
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
                    *bufs.selected_item = iss.target;
                    *bufs.show_methods = false;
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

fn order_combo(ui: &mut egui::Ui, step_idx: usize, val: &mut u32) -> bool {
    let mut changed = false;
    ui.muted_label("Order");
    egui::ComboBox::from_id_salt(("recipe_flt_order", step_idx))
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
    ui:       &mut egui::Ui,
    step_idx: usize,
    kind:     &FilterKind,
    bufs:     &mut RecipeBuffers<'_>,
    res:      &mut RecipeResult,
) -> Option<FilterKind> {
    match kind {
        FilterKind::HighPass { .. } | FilterKind::LowPass { .. } => {
            let is_high = matches!(kind, FilterKind::HighPass { .. });
            let mut commit = false;
            ui.horizontal(|ui| {
                commit |= freq_field(ui, "Cut-off", bufs.cutoff);
                commit |= order_combo(ui, step_idx, bufs.order);
            });
            commit.then(|| {
                if is_high {
                    FilterKind::HighPass { cutoff_hz: *bufs.cutoff, order: *bufs.order }
                } else {
                    FilterKind::LowPass { cutoff_hz: *bufs.cutoff, order: *bufs.order }
                }
            })
        }
        FilterKind::BandPass { .. } => {
            let mut commit = false;
            ui.horizontal_wrapped(|ui| {
                commit |= freq_field(ui, "Low", bufs.low);
                commit |= freq_field(ui, "High", bufs.high);
                commit |= order_combo(ui, step_idx, bufs.order);
            });
            if commit {
                let lo = bufs.low.min(*bufs.high);
                let hi = bufs.low.max(*bufs.high).max(lo + 0.05);
                *bufs.low = lo;
                *bufs.high = hi;
                Some(FilterKind::BandPass { low_hz: lo, high_hz: hi, order: *bufs.order })
            } else {
                None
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
                    res.filter_add_harmonics = Some((step_idx, *bufs.freq, *bufs.q));
                }
            });
            commit.then_some(FilterKind::Notch { freq_hz: *bufs.freq, q: *bufs.q })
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
    fn canonical_ranks_preserve_neuroscience_order() {
        let r = |k: StepKind| k.canonical_rank();
        assert!(r(StepKind::ChannelSetup(Default::default())) < r(StepKind::DetectBadChannels(Default::default())));
        assert!(r(StepKind::DetectBadChannels(Default::default())) < r(StepKind::ZapLine(Default::default())));
        assert!(r(StepKind::ZapLine(Default::default())) < r(StepKind::Asr(Default::default())));
        assert!(r(StepKind::Asr(Default::default())) < r(StepKind::InterpolateBadChannels));
        assert!(r(StepKind::InterpolateBadChannels) < r(StepKind::Montage(RecipeMontage::Average)));
        assert!(r(StepKind::Montage(RecipeMontage::Average)) < r(StepKind::AutoIca(Default::default())));
        assert!(r(StepKind::AutoIca(Default::default())) < r(StepKind::Detrend(Default::default())));
        assert!(r(StepKind::Detrend(Default::default())) < r(StepKind::Filters(Default::default())));
        assert!(r(StepKind::Filters(Default::default())) < r(StepKind::Resample(Default::default())));
        assert!(r(StepKind::Resample(Default::default())) < r(StepKind::BadSegments(Default::default())));
        assert!(r(StepKind::BadSegments(Default::default())) < r(StepKind::Normalize(Default::default())));
        assert!(r(StepKind::Normalize(Default::default())) < r(StepKind::Trim(Default::default())));
    }
}
