//! Recipe pane view — a Blender-style **node canvas** over the app's linear
//! processing pipeline.  Each stage in canonical execution order
//! (raw → ASR → bad channels → montage → filters → resample → normalize → output)
//! is a draggable node card, wired left-to-right by bezier connectors on a
//! pan/zoom canvas.  Only the filter chain is reorderable (order is the one thing
//! that matters there); the topology is otherwise fixed — the wires visualise the
//! recipe's data flow, they are not user-connectable.
//!
//! Purely a view: it reports actions via [`RecipeResult`]; the pane glue applies
//! them to the (document-independent) working [`crate::recipe::Recipe`] and, for
//! the meta actions, extracts / applies / saves / loads it.  The node bodies reuse
//! the same field editors the old card list used, so the `RecipeResult` contract is
//! unchanged.
//!
//! Canvas mechanics follow egui's own `pan_zoom` pattern: each node is an
//! [`egui::Area`] whose layer carries a [`TSTransform`] (pan + zoom); wires and the
//! backdrop grid are painted on the base layer (below the floating node areas),
//! mapping canvas → screen through the same transform — the "static painter,
//! interactive overlay separate" rule the plot code follows.

use eframe::egui;
use egui::{Pos2, Rect, Vec2, Sense, Stroke, Color32, pos2, vec2};
use egui::emath::TSTransform;
use egui::epaint::CubicBezierShape;
use egui_phosphor::regular as icon;
use crate::recipe::Recipe;
use crate::dsp::FilterKind;
use crate::montage::MontageSpec;
use crate::app::edits::AsrSpec;
use super::theme::{self, UiExt};

/// Working edit buffers owned by the pane (seeded from the recipe; see
/// `RecipeView`).  Only the fields relevant to the selected filter / visible
/// stages are read each frame.
pub(crate) struct RecipeBuffers<'a> {
    /// Recipe name edit buffer.
    pub name:          &'a mut String,
    /// Selected filter index (its editor is shown), or `None`.
    pub selected:      &'a mut Option<usize>,
    /// High-/low-pass cut-off (Hz).
    pub cutoff:        &'a mut f64,
    /// Band-pass edges (Hz).
    pub low:           &'a mut f64,
    pub high:          &'a mut f64,
    /// Notch centre (Hz) + Q.
    pub freq:          &'a mut f64,
    pub q:             &'a mut f64,
    /// Butterworth order.
    pub order:         &'a mut u32,
    /// ASR cutoff (SD) + calibration-window length (s).
    pub asr_cutoff:    &'a mut f64,
    pub asr_calib_len: &'a mut f64,
    /// Resample target rate (Hz).
    pub resample_rate: &'a mut f64,
}

/// Node-canvas viewport state, borrowed from `RecipeView` for the frame.
pub(crate) struct Canvas<'a> {
    /// Pan offset in screen px.
    pub pan:         &'a mut Vec2,
    /// Zoom factor.
    pub zoom:        &'a mut f32,
    /// Per-node top-left in canvas space (length [`NODE_COUNT`]).
    pub node_pos:    &'a mut [Pos2],
    /// Auto-arrange: re-flow into a responsive grid each frame until a node is dragged.
    pub auto:        &'a mut bool,
    /// Per-row max heights measured last frame (spaces each auto-grid row tightly).
    pub row_heights: &'a mut Vec<f32>,
}

/// Actions emitted by the recipe pane this frame.  Meta actions act on the focused
/// document / a file dialog; the rest mutate the working recipe.
#[derive(Default)]
pub(crate) struct RecipeResult {
    // ── Meta ──────────────────────────────────────────────────────────────────
    /// Replace the recipe with one extracted from the focused document's edits.
    pub extract: bool,
    /// Apply the recipe to the focused document.
    pub apply:   bool,
    /// Save the recipe to a `.json` file.
    pub save:    bool,
    /// Load a recipe from a `.json` file.
    pub load:    bool,
    /// Replace the working recipe with a built-in starter preset.
    pub load_preset: Option<Recipe>,
    /// Reset all stages to defaults.
    pub clear_all:   bool,
    /// Commit a new recipe name.
    pub set_name: Option<String>,
    // ── Stage edits ───────────────────────────────────────────────────────────
    pub set_asr:      Option<AsrSpec>,
    pub set_zapline:  Option<crate::app::edits::ZapLineSpec>,
    pub set_badchan:  Option<bool>,
    /// `Some(None)` clears the montage; `Some(Some(spec))` sets it.
    pub set_montage:  Option<Option<MontageSpec>>,
    pub filter_add:      Option<FilterKind>,
    pub filter_select:   Option<usize>,
    pub filter_toggle:   Option<usize>,
    pub filter_delete:   Option<usize>,
    pub filter_set_kind: Option<(usize, FilterKind)>,
    pub filter_reorder:  Option<(usize, usize)>,
    /// `Some(None)` disables resampling; `Some(Some(hz))` sets the target rate.
    pub set_resample:  Option<Option<f32>>,
    pub set_normalize: Option<crate::io::Normalize>,
}

/// Selectable Butterworth orders (matches the filters panel).
const ORDERS: [u32; 4] = [2, 4, 6, 8];

// ── Node model ────────────────────────────────────────────────────────────────

/// The pipeline stages, in canonical execution (left→right) order.  `Raw`/`Output`
/// are pin-only endcaps; the rest map to an editable stage of the recipe.
#[derive(Clone, Copy, PartialEq)]
enum Node { Raw, Asr, BadChan, Montage, Filters, Resample, Normalize, Output }

const NODES: [Node; NODE_COUNT] =
    [Node::Raw, Node::Asr, Node::BadChan, Node::Montage,
     Node::Filters, Node::Resample, Node::Normalize, Node::Output];

/// Number of pipeline nodes on the canvas.
pub(crate) const NODE_COUNT: usize = 8;

// Canvas geometry (canvas-space units at zoom 1).
const NODE_W:        f32 = 232.0;
const COL_GAP:       f32 = 36.0;
const ROW_GAP:       f32 = 36.0;
const MARGIN:        f32 = 18.0;
const DEFAULT_ROW_H: f32 = 104.0;
const PIN_R:         f32 = 4.5;
const ZOOM_MIN:      f32 = 0.35;
const ZOOM_MAX:      f32 = 2.4;

/// Responsive auto-layout: fit as many [`NODE_W`] columns as `avail_w` allows, then
/// flow the nodes row-major (left→right, top→bottom), rows spaced by `row_h` + gap.
/// Deterministic, so it's also unit-testable.
pub(crate) fn layout_grid(avail_w: f32, row_h: f32) -> [Pos2; NODE_COUNT] {
    let cols = (((avail_w - 2.0 * MARGIN + COL_GAP) / (NODE_W + COL_GAP)) as usize).clamp(1, NODE_COUNT);
    let mut out = [Pos2::ZERO; NODE_COUNT];
    for (i, p) in out.iter_mut().enumerate() {
        let (row, col) = (i / cols, i % cols);
        *p = pos2(MARGIN + col as f32 * (NODE_W + COL_GAP),
                  MARGIN + row as f32 * (row_h + ROW_GAP));
    }
    out
}

/// Responsive auto-layout using per-row measured heights so short rows stay compact
/// even when the Filters row expands vertically.  Returns `(positions, cols)`.
pub(crate) fn layout_grid_rows(avail_w: f32, row_heights: &[f32]) -> ([Pos2; NODE_COUNT], usize) {
    let cols = (((avail_w - 2.0 * MARGIN + COL_GAP) / (NODE_W + COL_GAP)) as usize).clamp(1, NODE_COUNT);
    let n_rows = NODE_COUNT.div_ceil(cols);
    let mut row_y = Vec::with_capacity(n_rows);
    let mut y = MARGIN;
    for r in 0..n_rows {
        row_y.push(y);
        let rh = row_heights.get(r).copied().unwrap_or(DEFAULT_ROW_H).max(64.0);
        y += rh + ROW_GAP;
    }
    let mut out = [Pos2::ZERO; NODE_COUNT];
    for (i, p) in out.iter_mut().enumerate() {
        let (row, col) = (i / cols, i % cols);
        *p = pos2(MARGIN + col as f32 * (NODE_W + COL_GAP), row_y[row]);
    }
    (out, cols)
}

/// Input (left-centre) and output (right-centre) pin anchors of a node rect.
fn pin_anchors(rect: Rect) -> (Pos2, Pos2) {
    (pos2(rect.left(), rect.center().y), pos2(rect.right(), rect.center().y))
}

/// Whether a stage is active (drives node/wire dimming).  Endcaps always read as
/// active; `Filters` is active only when ZapLine-plus or ≥ 1 filter is enabled.
fn stage_enabled(node: Node, r: &Recipe) -> bool {
    match node {
        Node::Raw | Node::Output => true,
        Node::Asr       => r.asr.enabled,
        Node::BadChan   => r.bad_channels.enabled,
        Node::Montage   => r.montage.is_some(),
        Node::Filters   => r.zapline.enabled || r.filters.iter().any(|f| f.enabled),
        Node::Resample  => r.preprocess.resample_hz.is_some(),
        Node::Normalize => r.preprocess.normalize.is_on(),
    }
}

fn node_title(node: Node) -> &'static str {
    match node {
        Node::Raw       => "Raw",
        Node::Asr       => "1 · ASR cleaning",
        Node::BadChan   => "2 · Bad channels",
        Node::Montage   => "3 · Montage",
        Node::Filters   => "4 · Filters",
        Node::Resample  => "5 · Resample",
        Node::Normalize => "6 · Normalize",
        Node::Output    => "Output",
    }
}

// ── Body ──────────────────────────────────────────────────────────────────────

/// Render the recipe pane.  `nyquist` (focused file's sfreq / 2, or a default)
/// bounds the frequency fields; `mains_hz` seeds preset notch frequencies.
pub(crate) fn body(
    ui:       &mut egui::Ui,
    recipe:   &Recipe,
    nyquist:  f64,
    mains_hz: f64,
    mut bufs: RecipeBuffers<'_>,
    canvas:   Canvas<'_>,
) -> RecipeResult {
    let mut res = RecipeResult::default();
    let sel = bufs.selected.filter(|&i| i < recipe.filters.len());

    theme::pane_bar(ui, |ui| {
        header(ui, recipe, mains_hz, bufs.name, canvas.auto, canvas.pan, canvas.zoom, &mut res);
    });

    // ── Canvas region ─────────────────────────────────────────────────────────
    let rect = ui.available_rect_before_wrap();
    let bg = ui.interact(rect, ui.id().with("recipe_canvas"), Sense::click_and_drag());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 0.0, theme::surface());

    // Pan/zoom → the inner transform (translation = pan, scaling = zoom); the outer
    // translation shifts canvas-space into the pane's screen position.
    let mut inner = TSTransform { translation: *canvas.pan, scaling: *canvas.zoom };
    if bg.dragged() { inner.translation += bg.drag_delta(); }
    if bg.double_clicked() { inner = TSTransform::IDENTITY; }
    // Zoom whenever the cursor is over the canvas — including over a node (the
    // background reports `hovered == false` there, so gate on the rect instead).
    let hover = ui.ctx().input(|i| i.pointer.hover_pos()).filter(|p| rect.contains(*p));
    if let Some(ptr) = hover {
        // Scroll-wheel zooms about the cursor (Blender-style); pinch too.
        let (scroll_y, pinch) = ui.input(|i| (i.smooth_scroll_delta.y, i.zoom_delta()));
        let factor = pinch * (scroll_y * 0.0018).exp();
        if (factor - 1.0).abs() > f32::EPSILON {
            let full = TSTransform::from_translation(rect.left_top().to_vec2()) * inner;
            let p = full.inverse() * ptr;                       // cursor in canvas space
            let target  = (inner.scaling * factor).clamp(ZOOM_MIN, ZOOM_MAX);
            let applied = target / inner.scaling;
            inner = inner
                * TSTransform::from_translation(p.to_vec2())
                * TSTransform::from_scaling(applied)
                * TSTransform::from_translation(-p.to_vec2());
        }
    }
    *canvas.pan  = inner.translation;
    *canvas.zoom = inner.scaling;
    let zoom = inner.scaling;
    let transform = TSTransform::from_translation(rect.left_top().to_vec2()) * inner;

    // Auto-arrange: re-flow the grid to the visible pane width using per-row heights.
    let avail_w = (rect.width() / zoom).max(NODE_W + 2.0 * MARGIN);
    let mut grid_cols = (((avail_w - 2.0 * MARGIN + COL_GAP) / (NODE_W + COL_GAP)) as usize).clamp(1, NODE_COUNT);
    if *canvas.auto {
        let (positions, cols) = layout_grid_rows(avail_w, canvas.row_heights);
        grid_cols = cols;
        canvas.node_pos.copy_from_slice(&positions);
    }

    // Backdrop dot-grid (canvas space; screen density held ~constant across zoom).
    draw_grid(&painter, transform, rect, zoom);

    // ── Nodes (floating, transformed layers) ──────────────────────────────────
    let pane_layer = ui.layer_id();
    let clip = transform.inverse() * rect;
    let mut sizes = [Vec2::ZERO; NODE_COUNT];
    for i in 0..NODE_COUNT {
        let node = NODES[i];
        let pos  = canvas.node_pos[i];
        let dim  = !stage_enabled(node, recipe);
        let area = egui::Area::new(ui.id().with(("recipe_node", i)))
            .fixed_pos(pos)
            .order(egui::Order::Middle)
            .constrain(false)
            .show(ui.ctx(), |ui| {
                node_ui(ui, node, i, recipe, sel, nyquist, dim, clip, transform, &mut bufs, &mut res)
            });
        ui.ctx().set_transform_layer(area.response.layer_id, transform);
        ui.ctx().set_sublayer(pane_layer, area.response.layer_id);   // nest under the pane
        sizes[i] = area.response.rect.size();
        // Header drag moves the node and drops out of auto-arrange.
        if area.inner.dragged() {
            canvas.node_pos[i] += area.inner.drag_delta();
            *canvas.auto = false;
        }
    }
    // Feed per-row tallest nodes into next frame's auto-grid row heights.
    let n_rows = NODE_COUNT.div_ceil(grid_cols);
    let mut next_rh = vec![DEFAULT_ROW_H; n_rows];
    for i in 0..NODE_COUNT {
        let r = i / grid_cols;
        if sizes[i].y > 1.0 {
            next_rh[r] = if i % grid_cols == 0 { sizes[i].y } else { next_rh[r].max(sizes[i].y) };
        }
    }
    *canvas.row_heights = next_rh;

    // Compute per-row bottom Y (canvas space) so row-wrap wires route cleanly through the gutter.
    let mut row_bottoms = vec![0.0f32; n_rows];
    for i in 0..NODE_COUNT {
        let r = i / grid_cols;
        let b = canvas.node_pos[i].y + sizes[i].y;
        if b > row_bottoms[r] { row_bottoms[r] = b; }
    }

    // ── Wires + pins (base layer, painted below the node areas) ────────────────
    for i in 0..NODE_COUNT - 1 {
        let a = Rect::from_min_size(canvas.node_pos[i],     sizes[i]);
        let b = Rect::from_min_size(canvas.node_pos[i + 1], sizes[i + 1]);
        let out = transform * pin_anchors(a).1;
        let inp = transform * pin_anchors(b).0;
        let on  = stage_enabled(NODES[i], recipe) && stage_enabled(NODES[i + 1], recipe);
        let r_from = i / grid_cols;
        let from_row_bot = (transform * pos2(0.0, row_bottoms[r_from].max(a.bottom()))).y;
        let to_row_top   = (transform * pos2(0.0, b.top())).y;
        wire(&painter, out, inp, from_row_bot, to_row_top, on, zoom);
    }

    res
}

/// Name field, active-stage badge, presets/extract/apply/save/load controls, and
/// auto-arrange (which also resets pan & zoom so nodes return cleanly into view).
#[allow(clippy::too_many_arguments)]
fn header(
    ui:       &mut egui::Ui,
    recipe:   &Recipe,
    mains_hz: f64,
    name:     &mut String,
    auto:     &mut bool,
    pan:      &mut Vec2,
    zoom:     &mut f32,
    res:      &mut RecipeResult,
) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = theme::space::GAP;
        ui.muted_label("Recipe");
        let r = ui.add(egui::TextEdit::singleline(name).desired_width(160.0).hint_text("name"));
        if r.lost_focus() && *name != recipe.name {
            res.set_name = Some(name.clone());
        }
        let active = recipe.active_stage_count();
        let val_col = if active > 0 { theme::accent_active() } else { theme::text_muted() };
        let _ = theme::chip_kv(ui, "Active", theme::text_muted(), &format!("{active}/6"), val_col);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let hint = if *auto { "auto-arranged · drag a node to place freely" }
                       else     { "manual · drag canvas to pan · double-click to reset" };
            ui.faint_label(hint);
        });
    });
    ui.add_space(theme::space::XS);
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(theme::space::GAP, theme::space::SM);
        ui.menu_button(format!("{}  Presets", icon::SPARKLE), |ui| {
            ui.set_min_width(240.0);
            for (title, sub, preset) in Recipe::presets(mains_hz) {
                if ui.button(title).on_hover_text(sub).clicked() {
                    res.load_preset = Some(preset);
                    ui.close_menu();
                }
            }
            ui.separator();
            if ui.button(egui::RichText::new(format!("{}  Clear all stages", icon::TRASH)).color(theme::error()))
                .on_hover_text("Reset every stage to off")
                .clicked()
            {
                res.clear_all = true;
                ui.close_menu();
            }
        }).response.on_hover_text("Load a built-in EEG preprocessing template");
        if ui.button(format!("{}  Extract from current", icon::DOWNLOAD_SIMPLE))
            .on_hover_text("Replace this recipe with the focused file's current processing steps")
            .clicked() { res.extract = true; }
        if ui.primary_button(format!("{}  Apply to current", icon::PLAY))
            .on_hover_text("Apply these steps to the focused file (undoable)")
            .clicked() { res.apply = true; }

        theme::bar_divider(ui);
        if ui.button(format!("{}  Save…", icon::FLOPPY_DISK))
            .on_hover_text("Save this recipe to a .json file").clicked() { res.save = true; }
        if ui.button(format!("{}  Load…", icon::FOLDER_OPEN))
            .on_hover_text("Load a recipe from a .json file").clicked() { res.load = true; }

        theme::bar_divider(ui);
        // Auto-arrange highlights when active; clicking re-flows the grid and resets pan/zoom.
        let tidy = egui::RichText::new(format!("{}  Auto-arrange", icon::SQUARES_FOUR));
        let tidy = if *auto { tidy.color(theme::accent_active()) } else { tidy };
        if ui.button(tidy).on_hover_text("Re-flow nodes into a tidy grid and reset canvas pan/zoom").clicked() {
            *auto = true;
            *pan = Vec2::ZERO;
            *zoom = 1.0;
        }
    });
}

// ── Node rendering ─────────────────────────────────────────────────────────────

/// One node card: a coloured title bar (drag handle + enable/add control) over the
/// stage's field editors.  Returns the title-bar drag response so the caller can
/// move the node.
#[allow(clippy::too_many_arguments)]
fn node_ui(
    ui:        &mut egui::Ui,
    node:      Node,
    idx:       usize,
    recipe:    &Recipe,
    sel:       Option<usize>,
    nyquist:   f64,
    dim:       bool,
    clip:      Rect,
    transform: TSTransform,
    bufs:      &mut RecipeBuffers<'_>,
    res:       &mut RecipeResult,
) -> egui::Response {
    ui.set_clip_rect(clip);          // keep the node inside the canvas (no bleed)
    ui.set_min_width(NODE_W);
    ui.set_max_width(NODE_W);
    let frame = egui::Frame::none()
        .fill(if dim { theme::panel() } else { theme::surface() })
        .stroke(Stroke::new(1.0, if dim { theme::border() } else { theme::border_strong() }))
        .rounding(egui::Rounding::same(theme::RADIUS))
        .shadow(egui::epaint::Shadow {
            offset: vec2(0.0, 2.0), blur: 10.0, spread: 0.0,
            color: Color32::from_black_alpha(20),
        })
        .inner_margin(egui::Margin::ZERO);
    frame.show(ui, |ui| {
        ui.vertical(|ui| {
            let drag = node_titlebar(ui, node, recipe, dim, res);
            egui::Frame::none().inner_margin(theme::space::MD).show(ui, |ui| {
                node_content(ui, node, idx, recipe, sel, nyquist, transform, bufs, res);
            });
            drag
        }).inner
    }).inner
}

/// The node's title strip: an enable checkbox (toggle stages) as an independent
/// click target, then a full-width **drag handle** (senses drag → node move) that
/// deliberately does *not* overlap the checkbox, plus the filters Add menu.
/// Returns the handle's drag response.
fn node_titlebar(ui: &mut egui::Ui, node: Node, recipe: &Recipe, dim: bool, res: &mut RecipeResult) -> egui::Response {
    egui::Frame::none()
        .fill(if dim { theme::bg() } else { theme::accent_weak() })
        .inner_margin(egui::Margin::symmetric(theme::space::MD, theme::space::SM))
        .rounding(egui::Rounding { nw: theme::RADIUS, ne: theme::RADIUS, sw: 0.0, se: 0.0 })
        .show(ui, |ui| {
            ui.set_width(NODE_W - 2.0 * theme::space::MD);
            ui.horizontal(|ui| {
                // Enable toggle for the on/off stages — its own click target, kept
                // to the left of the drag handle so both stay independently usable.
                match node {
                    Node::Asr => {
                        let mut on = recipe.asr.enabled;
                        if ui.checkbox(&mut on, "").changed() { res.set_asr = Some(AsrSpec { enabled: on, ..recipe.asr }); }
                    }
                    Node::BadChan => {
                        let mut on = recipe.bad_channels.enabled;
                        if ui.checkbox(&mut on, "").changed() { res.set_badchan = Some(on); }
                    }
                    Node::Resample => {
                        let mut on = recipe.preprocess.resample_hz.is_some();
                        if ui.checkbox(&mut on, "").changed() {
                            res.set_resample = Some(on.then_some(recipe.preprocess.resample_hz.unwrap_or(128.0)));
                        }
                    }
                    _ => {}
                }
                // Drag handle: fills the remaining width (reserving room for the
                // filters Add button) and paints the title left-aligned.
                let reserve = if node == Node::Filters { 64.0 } else { 0.0 };
                let avail = (ui.available_width() - reserve).max(24.0);
                let (r, drag) = ui.allocate_exact_size(vec2(avail, theme::CONTROL_H), Sense::drag());
                let tcol = if dim { theme::text_muted() } else { theme::accent_active() };
                ui.painter().text(r.left_center(), egui::Align2::LEFT_CENTER, node_title(node),
                    egui::TextStyle::Body.resolve(ui.style()), tcol);
                if drag.hovered() { ui.ctx().set_cursor_icon(egui::CursorIcon::Grab); }
                if drag.dragged()  { ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing); }
                if node == Node::Filters {
                    ui.menu_button(format!("{}  Add", icon::PLUS), |ui| {
                        for (label, kind) in add_menu() {
                            if ui.button(label).clicked() { res.filter_add = Some(kind); ui.close_menu(); }
                        }
                    });
                }
                drag
            }).inner
        }).inner
}

/// The stage's field editors, sized strictly within `NODE_W - 2 * MD`.
#[allow(clippy::too_many_arguments)]
fn node_content(
    ui:        &mut egui::Ui,
    node:      Node,
    idx:       usize,
    recipe:    &Recipe,
    sel:       Option<usize>,
    nyquist:   f64,
    transform: TSTransform,
    bufs:      &mut RecipeBuffers<'_>,
    res:       &mut RecipeResult,
) {
    let inner_w = NODE_W - 2.0 * theme::space::MD;
    ui.set_min_width(inner_w);
    ui.set_max_width(inner_w);
    match node {
        Node::Raw    => { ui.muted_label("Input recording"); }
        Node::Output => { ui.muted_label("Cleaned signal"); }

        Node::Asr => {
            if recipe.asr.enabled {
                ui.horizontal(|ui| {
                    ui.muted_label("Metric");
                    let cur = if recipe.asr.metric == crate::asr::AsrMetric::Euclidean { 0 } else { 1 };
                    if let Some(i) = theme::segmented(ui, &["Eucl", "rASR"], cur) {
                        let m = if i == 0 { crate::asr::AsrMetric::Euclidean } else { crate::asr::AsrMetric::Riemannian };
                        res.set_asr = Some(AsrSpec { metric: m, ..recipe.asr });
                    }
                });
                ui.horizontal(|ui| {
                    ui.muted_label("Cutoff (SD)");
                    let r = ui.add(egui::DragValue::new(bufs.asr_cutoff).speed(0.1).range(1.0..=100.0));
                    if r.drag_stopped() || r.lost_focus() { commit_asr(recipe, bufs, res); }
                });
                ui.horizontal(|ui| {
                    ui.muted_label("Calib (s)");
                    let r = ui.add(egui::DragValue::new(bufs.asr_calib_len).speed(0.5).range(5.0..=600.0).suffix(" s"));
                    if r.drag_stopped() || r.lost_focus() { commit_asr(recipe, bufs, res); }
                });
            } else {
                ui.faint_label("off — enable to configure");
            }
        }

        Node::BadChan => {
            if recipe.bad_channels.enabled {
                ui.muted_label("Auto-detect + interpolate,");
                ui.muted_label("re-fit per file.");
            } else {
                ui.faint_label("off");
            }
        }

        Node::Montage => {
            let cur = &recipe.montage;
            let label = match cur {
                None                                  => "Off".to_string(),
                Some(MontageSpec::Average)            => "Common average (CAR)".to_string(),
                Some(MontageSpec::Csd { .. })         => "Surface Laplacian (CSD)".to_string(),
                Some(MontageSpec::Reference { refs }) => format!("Reference · {} ch", refs.len()),
                Some(MontageSpec::Bipolar { pairs })  => format!("Bipolar · {} pairs", pairs.len()),
            };
            egui::ComboBox::from_id_salt(("recipe_montage", idx))
                .width(inner_w)
                .selected_text(label)
                .show_ui(ui, |ui| {
                    if ui.selectable_label(cur.is_none(), "Off").clicked() {
                        res.set_montage = Some(None);
                    }
                    if ui.selectable_label(matches!(cur, Some(MontageSpec::Average)), "Common average (CAR)").clicked() {
                        res.set_montage = Some(Some(MontageSpec::Average));
                    }
                    if ui.selectable_label(matches!(cur, Some(MontageSpec::Csd { .. })), "Surface Laplacian (CSD)").clicked() {
                        res.set_montage = Some(Some(MontageSpec::csd_default()));
                    }
                });
            if matches!(cur, Some(MontageSpec::Reference { .. }) | Some(MontageSpec::Bipolar { .. })) {
                ui.faint_label("extracted — replays as-is");
            }
        }

        Node::Filters => {
            let edit = FilterEdit {
                cutoff: &mut *bufs.cutoff, low: &mut *bufs.low, high: &mut *bufs.high,
                freq:   &mut *bufs.freq,   q:   &mut *bufs.q,    order: &mut *bufs.order,
            };
            filters_body(ui, recipe, sel, nyquist, inner_w, transform, edit, res);
        }

        Node::Resample => {
            if recipe.preprocess.resample_hz.is_some() {
                ui.horizontal(|ui| {
                    ui.muted_label("Rate");
                    let r = ui.add(egui::DragValue::new(bufs.resample_rate).speed(1.0).range(16.0..=4096.0).suffix(" Hz"));
                    if r.drag_stopped() || r.lost_focus() { res.set_resample = Some(Some(*bufs.resample_rate as f32)); }
                });
            } else {
                ui.faint_label("off");
            }
        }

        Node::Normalize => {
            use crate::io::Normalize;
            let cur = recipe.preprocess.normalize;
            let label = |m: Normalize| match m {
                Normalize::Off    => "Off",
                Normalize::Robust => "Robust (median / IQR)",
                Normalize::ZScore => "Z-score",
            };
            egui::ComboBox::from_id_salt(("recipe_normalize", idx))
                .width(inner_w)
                .selected_text(label(cur))
                .show_ui(ui, |ui| {
                    for m in [Normalize::Off, Normalize::Robust, Normalize::ZScore] {
                        if ui.selectable_label(cur == m, label(m)).clicked() {
                            res.set_normalize = Some(m);
                        }
                    }
                });
            match cur {
                Normalize::Off    => { ui.faint_label("off"); }
                Normalize::Robust => { ui.muted_label("Median / IQR scaling"); }
                Normalize::ZScore => { ui.muted_label("Zero mean, unit variance"); }
            }
        }
    }
}

/// Commit the ASR buffers as an enabled `AsrSpec` (keeps the recipe's calib start).
fn commit_asr(recipe: &Recipe, bufs: &RecipeBuffers<'_>, res: &mut RecipeResult) {
    res.set_asr = Some(AsrSpec {
        enabled: true,
        cutoff:  *bufs.asr_cutoff,
        calib_len_s:   *bufs.asr_calib_len,
        calib_start_s: recipe.asr.calib_start_s,
        metric:        recipe.asr.metric,
    });
}

// ── Filter sub-list (drag-reorderable) ─────────────────────────────────────────

/// Filter-editor buffers grouped so the filters node takes one argument.
struct FilterEdit<'a> {
    cutoff: &'a mut f64,
    low:    &'a mut f64,
    high:   &'a mut f64,
    freq:   &'a mut f64,
    q:      &'a mut f64,
    order:  &'a mut u32,
}

/// The reorderable filter rows + the selected-filter parameter editor.  `transform`
/// maps the (global) drag pointer into this node's canvas-local space so the
/// above/below insertion split is correct at any zoom.
#[allow(clippy::too_many_arguments)]
fn filters_body(
    ui:        &mut egui::Ui,
    recipe:    &Recipe,
    selected:  Option<usize>,
    nyquist:   f64,
    inner_w:   f32,
    transform: TSTransform,
    edit:      FilterEdit<'_>,
    res:       &mut RecipeResult,
) {
    // Compact ZapLine-plus toggle inside the Filters stage.
    let mut on = recipe.zapline.enabled;
    if ui.checkbox(&mut on, "ZapLine-plus")
        .on_hover_text("Spatial-spectral DSS mains removal (de Cheveigné 2020; Klug & Kloosterman 2022)")
        .changed()
    {
        let mut next = recipe.zapline;
        next.enabled = on;
        res.set_zapline = Some(next);
    }
    if recipe.zapline.enabled {
        ui.horizontal(|ui| {
            ui.muted_label("Line");
            let cur = if (recipe.zapline.line_hz - 60.0).abs() < 0.5 { 1 } else { 0 };
            if let Some(i) = theme::segmented(ui, &["50 Hz", "60 Hz"], cur) {
                let mut next = recipe.zapline;
                next.line_hz = if i == 0 { 50.0 } else { 60.0 };
                res.set_zapline = Some(next);
            }
        });
    }
    ui.add_space(theme::space::XS);

    if recipe.filters.is_empty() {
        ui.faint_label("No filters — click + Add above.");
        return;
    }

    // Rows: drag-handle carries reorder payload; checkbox = toggle, click = select.
    egui::Frame::none()
        .fill(theme::bg())
        .stroke(Stroke::new(1.0, theme::border()))
        .rounding(theme::RADIUS_SM)
        .inner_margin(theme::space::SM)
        .show(ui, |ui| {
            let list_w = (inner_w - 2.0 * theme::space::SM).max(120.0);
            ui.set_min_width(list_w);
            ui.set_max_width(list_w);
            for (idx, f) in recipe.filters.iter().enumerate() {
                let row = ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = theme::space::SM;
                    let handle = ui.add(egui::Label::new(
                        egui::RichText::new(icon::DOTS_SIX_VERTICAL).color(theme::text_faint()))
                        .sense(Sense::drag()));
                    handle.dnd_set_drag_payload(idx);
                    let mut on = f.enabled;
                    if ui.checkbox(&mut on, "").changed() { res.filter_toggle = Some(idx); }
                    let label_w = ui.available_width().max(40.0);
                    let text = if f.enabled {
                        egui::RichText::new(describe(&f.kind)).small()
                    } else {
                        egui::RichText::new(describe(&f.kind)).small().color(theme::text_muted())
                    };
                    let sel_resp = ui.add_sized(
                        vec2(label_w, theme::CHIP_H),
                        egui::SelectableLabel::new(selected == Some(idx), text),
                    );
                    if sel_resp.clicked() {
                        res.filter_select = Some(idx);
                    }
                });
                let resp = row.response;
                let rect = resp.rect;
                let ptr = ui.input(|inp| inp.pointer.interact_pos()).map(|p| transform.inverse() * p);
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

    // Selected-filter parameter editor.
    if let Some(idx) = selected {
        if let Some(f) = recipe.filters.get(idx) {
            ui.add_space(theme::space::XS);
            filter_editor(ui, idx, &f.kind, nyquist, edit, res);
        }
    }
}

// ── Canvas painting ────────────────────────────────────────────────────────────

/// A faint dot-grid on the canvas.  Drawn in canvas space (via `transform`) with a
/// zoom-scaled step so the on-screen dot spacing — and thus the dot count — stays
/// roughly constant regardless of zoom.
fn draw_grid(painter: &egui::Painter, transform: TSTransform, screen: Rect, zoom: f32) {
    let step = 32.0 / zoom;                       // canvas units → ~32 px on screen
    let region = transform.inverse() * screen;    // visible canvas rect
    let mut x = (region.left() / step).floor() * step;
    while x <= region.right() {
        let mut y = (region.top() / step).floor() * step;
        while y <= region.bottom() {
            painter.circle_filled(transform * pos2(x, y), 0.9, theme::border());
            y += step;
        }
        x += step;
    }
}

/// Connector between two screen-space pins (output `from` → input `to`), plus pin
/// dots.  Forward hops use a short horizontal bezier; row-wrap hops route cleanly
/// through the horizontal gutter midway between `from_row_bot` and `to_row_top` so
/// wires never cut across adjacent node cards.
fn wire(
    painter:      &egui::Painter,
    from:         Pos2,
    to:           Pos2,
    from_row_bot: f32,
    to_row_top:   f32,
    on:           bool,
    zoom:         f32,
) {
    let col = if on { theme::accent() } else { theme::border_strong() };
    let stroke = Stroke::new(2.0 * zoom, col);
    if to.x >= from.x - 1.0 {
        let dx = ((to.x - from.x) * 0.5).max(24.0 * zoom);
        let pts = [from, pos2(from.x + dx, from.y), pos2(to.x - dx, to.y), to];
        painter.add(CubicBezierShape::from_points_stroke(pts, false, Color32::TRANSPARENT, stroke));
    } else {
        let stub = 16.0 * zoom;
        let gutter_y = ((from_row_bot + to_row_top) * 0.5).max(from_row_bot + 10.0 * zoom);
        let rx = from.x + stub;
        let lx = to.x - stub;
        let max_r = 8.0 * zoom;
        let r1 = max_r.min((gutter_y - from.y).abs() * 0.45).max(1.0);
        let r2 = max_r.min((to.y - gutter_y).abs() * 0.45).max(1.0);

        let mut pts = Vec::with_capacity(20);
        pts.push(from);
        // Corner 1: right → down into gutter
        let d1 = (gutter_y - from.y).signum();
        arc_quad(&mut pts, pos2(rx - r1, from.y), pos2(rx, from.y), pos2(rx, from.y + d1 * r1));
        // Corner 2: down → left along gutter
        arc_quad(&mut pts, pos2(rx, gutter_y - d1 * r1), pos2(rx, gutter_y), pos2(rx - r1, gutter_y));
        // Corner 3: left → down toward target row
        let d2 = (to.y - gutter_y).signum();
        arc_quad(&mut pts, pos2(lx + r2, gutter_y), pos2(lx, gutter_y), pos2(lx, gutter_y + d2 * r2));
        // Corner 4: down → right into target pin
        arc_quad(&mut pts, pos2(lx, to.y - d2 * r2), pos2(lx, to.y), pos2(lx + r2, to.y));
        pts.push(to);

        painter.add(egui::epaint::PathShape::line(pts, stroke));
    }
    painter.circle_filled(from, PIN_R * zoom, col);
    painter.circle_filled(to,   PIN_R * zoom, col);
}

/// Append a 4-segment quadratic bezier corner (`p0 → ctrl → p2`) to `pts`.
fn arc_quad(pts: &mut Vec<Pos2>, p0: Pos2, ctrl: Pos2, p2: Pos2) {
    for step in 0..=4 {
        let t = step as f32 / 4.0;
        let u = 1.0 - t;
        let x = u * u * p0.x + 2.0 * u * t * ctrl.x + t * t * p2.x;
        let y = u * u * p0.y + 2.0 * u * t * ctrl.y + t * t * p2.y;
        pts.push(pos2(x, y));
    }
}

// ── Filter editors (shared helpers) ────────────────────────────────────────────

/// The "Add" menu entries and their default-parameterised kinds (matches filters).
fn add_menu() -> [(&'static str, FilterKind); 4] {
    [
        ("High-pass",        FilterKind::HighPass { cutoff_hz: 1.0, order: 2 }),
        ("Low-pass",         FilterKind::LowPass  { cutoff_hz: 40.0, order: 2 }),
        ("Band-pass",        FilterKind::BandPass { low_hz: 1.0, high_hz: 40.0, order: 2 }),
        ("Notch (50/60 Hz)", FilterKind::Notch    { freq_hz: 50.0, q: 30.0 }),
    ]
}

/// Compact frequency formatting (`40.0` → `"40"`, `0.5` → `"0.5"`, `12.5` → `"12.5"`).
fn fmt_hz(v: f64) -> String {
    if (v - v.round()).abs() < 1e-3 {
        format!("{:.0}", v.round())
    } else if (v * 10.0 - (v * 10.0).round()).abs() < 1e-3 {
        format!("{v:.1}")
    } else {
        format!("{v:.2}")
    }
}

fn describe(kind: &FilterKind) -> String {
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

fn freq_field(ui: &mut egui::Ui, label: &str, val: &mut f64, max: f64) -> bool {
    ui.muted_label(label);
    let r = ui.add(egui::DragValue::new(val).speed(0.05).range(0.01..=max.max(0.02)).suffix(" Hz"));
    r.drag_stopped() || r.lost_focus()
}

fn order_combo(ui: &mut egui::Ui, val: &mut u32) -> bool {
    let mut changed = false;
    ui.muted_label("Order");
    egui::ComboBox::from_id_salt("recipe_flt_order").width(52.0).selected_text(format!("{val}"))
        .show_ui(ui, |ui| {
            for o in ORDERS {
                if ui.selectable_value(val, o, format!("{o}")).clicked() { changed = true; }
            }
        });
    changed
}

fn filter_editor(
    ui:      &mut egui::Ui,
    idx:     usize,
    kind:    &FilterKind,
    nyquist: f64,
    edit:    FilterEdit<'_>,
    res:     &mut RecipeResult,
) {
    let nyq = (nyquist * 0.99).max(0.02);
    match kind {
        FilterKind::HighPass { .. } | FilterKind::LowPass { .. } => {
            let is_high = matches!(kind, FilterKind::HighPass { .. });
            let mut commit = false;
            ui.horizontal(|ui| { commit |= freq_field(ui, "Cut-off", edit.cutoff, nyq); });
            ui.horizontal(|ui| { commit |= order_combo(ui, edit.order); });
            if commit {
                let k = if is_high {
                    FilterKind::HighPass { cutoff_hz: *edit.cutoff, order: *edit.order }
                } else {
                    FilterKind::LowPass { cutoff_hz: *edit.cutoff, order: *edit.order }
                };
                res.filter_set_kind = Some((idx, k));
            }
        }
        FilterKind::BandPass { .. } => {
            let mut commit = false;
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = theme::space::SM;
                commit |= freq_field(ui, "Low", edit.low, nyq);
                commit |= freq_field(ui, "High", edit.high, nyq);
            });
            ui.horizontal(|ui| { commit |= order_combo(ui, edit.order); });
            if commit {
                let (lo, hi) = (edit.low.min(*edit.high), edit.low.max(*edit.high));
                res.filter_set_kind = Some((idx, FilterKind::BandPass { low_hz: lo, high_hz: hi, order: *edit.order }));
            }
        }
        FilterKind::Notch { .. } => {
            let mut commit = false;
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = theme::space::SM;
                commit |= freq_field(ui, "Freq", edit.freq, nyq);
                ui.muted_label("Q");
                let r = ui.add(egui::DragValue::new(edit.q).speed(0.2).range(0.5..=100.0));
                commit |= r.drag_stopped() || r.lost_focus();
            });
            if commit {
                res.filter_set_kind = Some((idx, FilterKind::Notch { freq_hz: *edit.freq, q: *edit.q }));
            }
        }
    }

    ui.add_space(theme::space::XS);
    if ui.button(egui::RichText::new(format!("{}  Delete filter", icon::TRASH)).color(theme::error())).clicked() {
        res.filter_delete = Some(idx);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A representative node size for overlap checks (roughly a real node's footprint).
    fn node_rect(p: Pos2) -> Rect { Rect::from_min_size(p, vec2(NODE_W, 160.0)) }

    #[test]
    fn grid_has_one_pos_per_node() {
        assert_eq!(layout_grid(900.0, 150.0).len(), NODE_COUNT);
    }

    #[test]
    fn grid_single_row_when_wide() {
        // Ample width → one row: x strictly increases, y shared.
        let p = layout_grid(10_000.0, 150.0);
        for i in 1..NODE_COUNT {
            assert!(p[i].x > p[i - 1].x, "x must increase along a single row");
            assert!((p[i].y - p[i - 1].y).abs() < f32::EPSILON, "single row shares y");
        }
    }

    #[test]
    fn grid_wraps_to_new_rows_when_narrow() {
        // A pane that fits ~2 columns must push later nodes onto lower rows.
        let p = layout_grid(600.0, 150.0);
        assert!(p.iter().any(|q| q.y > p[0].y + 1.0), "narrow width must wrap to a new row");
        // First two nodes still share the top row, left→right.
        assert!((p[1].y - p[0].y).abs() < f32::EPSILON && p[1].x > p[0].x);
    }

    #[test]
    fn grid_never_overlaps_at_any_width() {
        for w in [300.0, 520.0, 700.0, 1100.0, 2000.0] {
            let p = layout_grid(w, 150.0);
            for i in 0..NODE_COUNT {
                for j in i + 1..NODE_COUNT {
                    assert!(!node_rect(p[i]).intersects(node_rect(p[j])),
                        "nodes {i} and {j} overlap at width {w}");
                }
            }
        }
    }

    #[test]
    fn grid_rows_packs_variable_heights_without_overlap() {
        let heights = [90.0, 240.0, 100.0, 100.0];
        for w in [300.0, 560.0, 810.0, 1200.0, 2000.0] {
            let (p, cols) = layout_grid_rows(w, &heights);
            for i in 0..NODE_COUNT {
                let ri = i / cols;
                let hi = heights.get(ri).copied().unwrap_or(DEFAULT_ROW_H);
                let rect_i = Rect::from_min_size(p[i], vec2(NODE_W, hi));
                for j in i + 1..NODE_COUNT {
                    let rj = j / cols;
                    let hj = heights.get(rj).copied().unwrap_or(DEFAULT_ROW_H);
                    let rect_j = Rect::from_min_size(p[j], vec2(NODE_W, hj));
                    assert!(!rect_i.intersects(rect_j), "nodes {i} and {j} overlap at width {w}");
                }
            }
        }
        // At 810 px (50/50 split on 1920x1080), 3 columns fit cleanly.
        let (_, cols_split) = layout_grid_rows(810.0, &heights);
        assert_eq!(cols_split, 3);
    }

    #[test]
    fn fmt_hz_strips_trailing_zeros() {
        assert_eq!(fmt_hz(40.0), "40");
        assert_eq!(fmt_hz(0.5), "0.5");
        assert_eq!(fmt_hz(12.25), "12.25");
    }

    #[test]
    fn pin_anchors_sit_on_opposite_edges() {
        let r = Rect::from_min_size(pos2(10.0, 20.0), vec2(100.0, 40.0));
        let (inp, out) = pin_anchors(r);
        assert_eq!(inp, pos2(10.0, 40.0));   // left-centre
        assert_eq!(out, pos2(110.0, 40.0));  // right-centre
    }
}
