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
    pub pan:      &'a mut Vec2,
    /// Zoom factor.
    pub zoom:     &'a mut f32,
    /// Per-node top-left in canvas space (length [`NODE_COUNT`]).
    pub node_pos: &'a mut [Pos2],
    /// Auto-arrange: re-flow into a responsive grid each frame until a node is dragged.
    pub auto:     &'a mut bool,
    /// Row height for the auto grid (tallest node measured last frame).
    pub row_h:    &'a mut f32,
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
const NODE_W:   f32 = 208.0;
const COL_GAP:  f32 = 66.0;
const ROW_GAP:  f32 = 34.0;
const MARGIN:   f32 = 32.0;
const PIN_R:    f32 = 4.5;
const ZOOM_MIN: f32 = 0.35;
const ZOOM_MAX: f32 = 2.4;

/// Responsive auto-layout: fit as many [`NODE_W`] columns as `avail_w` allows, then
/// flow the nodes row-major (left→right, top→bottom), rows spaced by `row_h` + gap.
/// Re-run each frame in auto mode so the grid tracks the pane size; deterministic,
/// so it's also unit-testable.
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

/// Input (left-centre) and output (right-centre) pin anchors of a node rect.
fn pin_anchors(rect: Rect) -> (Pos2, Pos2) {
    (pos2(rect.left(), rect.center().y), pos2(rect.right(), rect.center().y))
}

/// Whether a stage is active (drives node/wire dimming).  Endcaps + the filter
/// chain always read as "on".
fn stage_enabled(node: Node, r: &Recipe) -> bool {
    match node {
        Node::Raw | Node::Output | Node::Filters => true,
        Node::Asr       => r.asr.enabled,
        Node::BadChan   => r.bad_channels.enabled,
        Node::Montage   => r.montage.is_some(),
        Node::Resample  => r.preprocess.resample_hz.is_some(),
        Node::Normalize => r.preprocess.normalize.is_on(),
    }
}

fn node_title(node: Node) -> &'static str {
    match node {
        Node::Raw       => "Raw",
        Node::Asr       => "ASR cleaning",
        Node::BadChan   => "Bad channels",
        Node::Montage   => "Montage",
        Node::Filters   => "Filters",
        Node::Resample  => "Resample",
        Node::Normalize => "Normalize",
        Node::Output    => "Output",
    }
}

// ── Body ──────────────────────────────────────────────────────────────────────

/// Render the recipe pane.  `nyquist` (focused file's sfreq / 2, or a default)
/// bounds the frequency fields.  Returns the actions taken this frame.
pub(crate) fn body(
    ui:      &mut egui::Ui,
    recipe:  &Recipe,
    nyquist: f64,
    mut bufs: RecipeBuffers<'_>,
    canvas:  Canvas<'_>,
) -> RecipeResult {
    let mut res = RecipeResult::default();
    let sel = bufs.selected.filter(|&i| i < recipe.filters.len());

    header(ui, recipe, bufs.name, canvas.auto, &mut res);
    ui.add_space(theme::space::SM);
    ui.separator();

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

    // Auto-arrange: re-flow the grid to the visible pane width (in canvas units, so
    // the column count tracks the pane size).  Manual drags below turn `auto` off.
    if *canvas.auto {
        let avail_w = (rect.width() / zoom).max(NODE_W + 2.0 * MARGIN);
        canvas.node_pos.copy_from_slice(&layout_grid(avail_w, *canvas.row_h));
    }

    // Backdrop dot-grid (canvas space; screen density held ~constant across zoom).
    draw_grid(&painter, transform, rect, zoom);

    // ── Nodes (floating, transformed layers) ──────────────────────────────────
    // Each node paints into its own transformed layer clipped to the canvas region:
    // `clip` is the visible canvas rect in *canvas* space, so after the layer
    // transform it lands exactly on `rect` — nodes never bleed past the pane.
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
        // Header drag moves the node (drag_delta is already canvas-local — egui
        // divides it by the layer scaling for us) and drops out of auto-arrange.
        if area.inner.dragged() {
            canvas.node_pos[i] += area.inner.drag_delta();
            *canvas.auto = false;
        }
    }
    // Feed the tallest node into next frame's auto grid row height.
    let tallest = sizes.iter().map(|s| s.y).fold(0.0_f32, f32::max);
    if tallest > 1.0 { *canvas.row_h = tallest; }

    // ── Wires + pins (base layer, painted below the node areas) ────────────────
    for i in 0..NODE_COUNT - 1 {
        let a = Rect::from_min_size(canvas.node_pos[i],     sizes[i]);
        let b = Rect::from_min_size(canvas.node_pos[i + 1], sizes[i + 1]);
        let out = transform * pin_anchors(a).1;
        let inp = transform * pin_anchors(b).0;
        let on  = stage_enabled(NODES[i], recipe) && stage_enabled(NODES[i + 1], recipe);
        wire(&painter, out, inp, on, zoom);
    }

    res
}

/// Name field + the extract / apply / save / load controls and the auto-arrange
/// toggle (`auto` re-flows the node grid to the pane; a drag turns it off).
fn header(ui: &mut egui::Ui, recipe: &Recipe, name: &mut String, auto: &mut bool, res: &mut RecipeResult) {
    ui.horizontal(|ui| {
        ui.muted_label("Recipe");
        let r = ui.add(egui::TextEdit::singleline(name).desired_width(160.0).hint_text("name"));
        if r.lost_focus() && *name != recipe.name {
            res.set_name = Some(name.clone());
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let hint = if *auto { "auto-arranged · drag a node to place it freely" }
                       else     { "manual · drag canvas to pan · scroll to zoom" };
            ui.faint_label(hint);
        });
    });
    ui.add_space(theme::space::XS);
    ui.horizontal_wrapped(|ui| {
        if ui.button(format!("{}  Extract from current", icon::DOWNLOAD_SIMPLE))
            .on_hover_text("Replace this recipe with the focused file's current processing steps")
            .clicked() { res.extract = true; }
        if ui.button(format!("{}  Apply to current", icon::PLAY))
            .on_hover_text("Apply these steps to the focused file (undoable)")
            .clicked() { res.apply = true; }
        if ui.button(format!("{}  Save…", icon::FLOPPY_DISK))
            .on_hover_text("Save this recipe to a .json file").clicked() { res.save = true; }
        if ui.button(format!("{}  Load…", icon::FOLDER_OPEN))
            .on_hover_text("Load a recipe from a .json file").clicked() { res.load = true; }
        // Auto-arrange highlights when active; clicking re-flows the grid to the pane.
        let tidy = egui::RichText::new(format!("{}  Auto-arrange", icon::SQUARES_FOUR));
        let tidy = if *auto { tidy.color(theme::accent_active()) } else { tidy };
        if ui.button(tidy).on_hover_text("Re-flow the nodes into a grid that fits the pane").clicked() {
            *auto = true;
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
    ui.set_max_width(NODE_W);
    let frame = egui::Frame::none()
        .fill(if dim { theme::panel() } else { theme::surface() })
        .stroke(Stroke::new(1.0, if dim { theme::border() } else { theme::border_strong() }))
        .rounding(egui::Rounding::same(4.0))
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
        .rounding(egui::Rounding { nw: 4.0, ne: 4.0, sw: 0.0, se: 0.0 })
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
                    Node::Normalize => {
                        use crate::io::Normalize;
                        let cur = recipe.preprocess.normalize;
                        let label = |m: Normalize| match m {
                            Normalize::Off => "Off", Normalize::Robust => "Robust", Normalize::ZScore => "Z-score",
                        };
                        egui::ComboBox::from_id_salt("recipe_normalize")
                            .selected_text(label(cur))
                            .show_ui(ui, |ui| {
                                for m in [Normalize::Off, Normalize::Robust, Normalize::ZScore] {
                                    if ui.selectable_label(cur == m, label(m)).clicked() {
                                        res.set_normalize = Some(m);
                                    }
                                }
                            });
                    }
                    _ => {}
                }
                // Drag handle: fills the remaining width (reserving room for the
                // filters Add button) and paints the title left-aligned.
                let reserve = if node == Node::Filters { 62.0 } else { 0.0 };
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

/// The stage's field editors, reused verbatim from the old card list.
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
    ui.set_min_width(NODE_W - 2.0 * theme::space::MD);
    match node {
        Node::Raw    => { ui.muted_label("Input recording"); }
        Node::Output => { ui.muted_label("Cleaned signal"); }

        Node::Asr => {
            if recipe.asr.enabled {
                ui.horizontal(|ui| {
                    ui.muted_label("Metric");
                    let cur = recipe.asr.metric;
                    for (m, lbl) in [(crate::asr::AsrMetric::Euclidean, "Eucl"), (crate::asr::AsrMetric::Riemannian, "rASR")] {
                        if ui.selectable_label(cur == m, lbl).clicked() && cur != m {
                            res.set_asr = Some(AsrSpec { metric: m, ..recipe.asr });
                        }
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
            filters_body(ui, recipe, sel, nyquist, transform, edit, res);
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

        Node::Normalize => { ui.muted_label("Robust (median / IQR)"); }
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
fn filters_body(
    ui:        &mut egui::Ui,
    recipe:    &Recipe,
    selected:  Option<usize>,
    nyquist:   f64,
    transform: TSTransform,
    edit:      FilterEdit<'_>,
    res:       &mut RecipeResult,
) {
    // Compact ZapLine-plus toggle inside the Filters stage.
    ui.horizontal(|ui| {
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
            for m in [50.0, 60.0] {
                if ui.selectable_label((recipe.zapline.line_hz - m).abs() < 0.5, format!("{m:.0} Hz")).clicked() {
                    let mut next = recipe.zapline;
                    next.line_hz = m;
                    res.set_zapline = Some(next);
                }
            }
        }
    });
    ui.add_space(theme::space::XS);

    if recipe.filters.is_empty() {
        ui.muted_label("No filters. Add one — drag rows to reorder.");
        return;
    }

    // Rows: a drag-handle carries the reorder payload; checkbox = toggle, click =
    // select.  The whole row is the drop zone (insertion marker above/below).
    egui::Frame::group(ui.style()).show(ui, |ui| {
        for (idx, f) in recipe.filters.iter().enumerate() {
            let row = ui.horizontal(|ui| {
                let handle = ui.add(egui::Label::new(
                    egui::RichText::new(icon::DOTS_SIX_VERTICAL).color(theme::text_faint()))
                    .sense(Sense::drag()));
                handle.dnd_set_drag_payload(idx);
                let mut on = f.enabled;
                if ui.checkbox(&mut on, "").changed() { res.filter_toggle = Some(idx); }
                // Disabled = unchecked box + muted text (not strikethrough, which
                // is reserved for genuinely excluded things).
                let text = if f.enabled {
                    egui::RichText::new(describe(&f.kind))
                } else {
                    egui::RichText::new(describe(&f.kind)).color(theme::text_muted())
                };
                if ui.selectable_label(selected == Some(idx), text).clicked() {
                    res.filter_select = Some(idx);
                }
            });
            let resp = row.response;
            let rect = resp.rect;
            // Insertion marker + drop while another row is dragged over this one.  The
            // pointer is global; map it into canvas space to match `rect`.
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

/// A bezier connector between two screen-space pins (output `from` → input `to`),
/// plus the pin dots.  Dimmed when either endpoint's stage is off.  A *forward* hop
/// (target to the right) uses horizontal tangents for a short clean arc; a *wrap*
/// (target to the left — the row-break, or a node dragged back) drops into the row
/// gutter and arrives horizontally into the input pin, instead of a long diagonal.
fn wire(painter: &egui::Painter, from: Pos2, to: Pos2, on: bool, zoom: f32) {
    let col = if on { theme::accent() } else { theme::border_strong() };
    let stroke = Stroke::new(2.0 * zoom, col);
    let pts = if to.x >= from.x - 1.0 {
        // forward: control handles pushed horizontally toward each other
        let dx = ((to.x - from.x) * 0.5).max(30.0 * zoom);
        [from, pos2(from.x + dx, from.y), pos2(to.x - dx, to.y), to]
    } else {
        // wrap: leave `from` heading down into the gutter, sweep left, come into
        // `to` from its left (horizontal), so it reads as a tidy return cable
        let vy   = to.y - from.y;
        let drop = if vy.abs() < 1.0 { 56.0 * zoom } else { vy * 0.5 };
        let hx   = ((from.x - to.x) * 0.4).clamp(44.0 * zoom, 180.0 * zoom);
        [from, pos2(from.x, from.y + drop), pos2(to.x - hx, to.y), to]
    };
    painter.add(CubicBezierShape::from_points_stroke(pts, false, Color32::TRANSPARENT, stroke));
    painter.circle_filled(from, PIN_R * zoom, col);
    painter.circle_filled(to,   PIN_R * zoom, col);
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

fn describe(kind: &FilterKind) -> String {
    match kind {
        FilterKind::HighPass { cutoff_hz, order } => format!("High-pass · {cutoff_hz:.2} Hz · order {order}"),
        FilterKind::LowPass  { cutoff_hz, order } => format!("Low-pass · {cutoff_hz:.2} Hz · order {order}"),
        FilterKind::BandPass { low_hz, high_hz, order } => format!("Band-pass · {low_hz:.2}–{high_hz:.2} Hz · order {order}"),
        FilterKind::Notch    { freq_hz, q } => format!("Notch · {freq_hz:.1} Hz · Q {q:.0}"),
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
    egui::ComboBox::from_id_salt("recipe_flt_order").width(56.0).selected_text(format!("{val}"))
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
            ui.horizontal(|ui| {
                commit |= freq_field(ui, "Cut-off", edit.cutoff, nyq);
                ui.add_space(theme::space::MD);
                commit |= order_combo(ui, edit.order);
            });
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
                commit |= freq_field(ui, "Low", edit.low, nyq);
                ui.add_space(theme::space::MD);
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
                commit |= freq_field(ui, "Freq", edit.freq, nyq);
                ui.add_space(theme::space::MD);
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
    fn pin_anchors_sit_on_opposite_edges() {
        let r = Rect::from_min_size(pos2(10.0, 20.0), vec2(100.0, 40.0));
        let (inp, out) = pin_anchors(r);
        assert_eq!(inp, pos2(10.0, 40.0));   // left-centre
        assert_eq!(out, pos2(110.0, 40.0));  // right-centre
    }
}
