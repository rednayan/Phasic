//! egui_tiles glue: the `Behavior` that renders each plot pane, and the
//! per-pane normalise → draw → apply step.  Each pane owns its viewport, so
//! interactions (pan / zoom / channel scroll / on-plot annotation edits) apply
//! to *that* pane; the toolbar acts on the focused pane separately.

use std::collections::HashMap;
use std::sync::Arc;
use eframe::egui;
use crate::data::PlotCache;
use crate::dsp::{FilterChain, FilterKind, FilterSpec};
use crate::ui::{self, theme, N_VISIBLE};
use super::{Band, Dim, Document, DocId, PlotView, ScalarMode, TopoView};

/// The per-frame value source for a topomap pane: a plot cache of the same
/// document and the query time to sample it at (the plot's view centre for now;
/// B4 will make this follow the cursor).
pub(crate) struct TopoInput {
    pub time:  f64,
    pub cache: Arc<PlotCache>,
}

/// One tile in the plot area: either a signal plot or a scalp topomap.  Both
/// target a `Document` by id; a topomap has no viewport, so viewport/decode logic
/// filters to the `Plot` variant (`as_plot*`).
pub(crate) enum Pane {
    Plot(PlotView),
    Topo(TopoView),
}

impl Pane {
    /// The document this pane visualises (either variant carries one).
    pub(crate) fn doc(&self) -> DocId {
        match self { Pane::Plot(v) => v.doc, Pane::Topo(v) => v.doc }
    }
    pub(crate) fn as_plot(&self) -> Option<&PlotView> {
        match self { Pane::Plot(v) => Some(v), Pane::Topo(_) => None }
    }
    pub(crate) fn as_plot_mut(&mut self) -> Option<&mut PlotView> {
        match self { Pane::Plot(v) => Some(v), Pane::Topo(_) => None }
    }
}

pub(crate) struct PaneBehavior<'a> {
    pub documents:     &'a mut Vec<Document>,
    pub mode:          crate::ui::PlotMode,
    pub pending_onset: &'a mut Option<f64>,
    /// Anchor of an in-progress crop drag (the live preview's fixed edge).
    pub crop_pending:  &'a mut Option<f64>,
    /// Per-document value source for topomap panes (keyed by document id).
    pub topo:          &'a HashMap<DocId, TopoInput>,
    /// Set to the pane whose body was interacted with this frame.
    pub new_focus:     Option<egui_tiles::TileId>,
}

impl egui_tiles::Behavior<Pane> for PaneBehavior<'_> {
    fn pane_ui(
        &mut self,
        ui:      &mut egui::Ui,
        tile_id: egui_tiles::TileId,
        pane:    &mut Pane,
    ) -> egui_tiles::UiResponse {
        let interacted = match pane {
            Pane::Plot(view) => self.documents.iter_mut().find(|d| d.id == view.doc)
                .is_some_and(|doc|
                    render_pane(ui, view, doc, self.mode, self.pending_onset, self.crop_pending)),
            Pane::Topo(view) => {
                let input = self.topo.get(&view.doc);
                if let Some(doc) = self.documents.iter().find(|d| d.id == view.doc) {
                    render_topo(ui, view, doc, input)
                } else {
                    false
                }
            }
        };
        if interacted {
            self.new_focus = Some(tile_id);
        }
        egui_tiles::UiResponse::None
    }

    fn tab_title_for_pane(&mut self, pane: &Pane) -> egui::WidgetText {
        let doc = self.documents.iter().find(|d| d.id == pane.doc());
        let name = doc.and_then(|d| d.file_name.as_deref()).unwrap_or("(file)");
        match pane {
            Pane::Plot(_) => {
                let dirty = doc.is_some_and(|d| d.dirty);
                if dirty { format!("● {name}").into() } else { name.to_owned().into() }
            }
            // Distinguish a topomap tab from its file's plot tab.
            Pane::Topo(_) => format!("◐ {name}").into(),
        }
    }

    /// Every pane can be closed individually via its tab's ✕.  Closing the last
    /// pane of a file just hides it from the plot area; the document stays open in
    /// the sidebar and can be reopened from there.  egui_tiles removes the tile
    /// itself (default `on_tab_close`); `reconcile_focus` fixes focus next.
    fn is_tab_closable(
        &self,
        _tiles:   &egui_tiles::Tiles<Pane>,
        _tile_id: egui_tiles::TileId,
    ) -> bool {
        true
    }

    fn simplification_options(&self) -> egui_tiles::SimplificationOptions {
        egui_tiles::SimplificationOptions {
            all_panes_must_have_tabs: true,
            prune_empty_tabs: true,
            prune_empty_containers: true,
            ..egui_tiles::SimplificationOptions::OFF
        }
    }
}

/// Draw the topomap pane: a control bar (scalar mode / band), then resolve each
/// channel to its 10-20 position, compute its scalar, and render the interpolated
/// scalp map with contours + electrode selection.  Returns whether the map body
/// was clicked (so the tile focuses).
fn render_topo(ui: &mut egui::Ui, view: &mut TopoView, doc: &Document, input: Option<&TopoInput>) -> bool {
    // ── Control bar: scalar mode, and the band when in band-power mode ─────────
    ui.horizontal(|ui| {
        ui.label(egui::RichText::new("Show").small().color(theme::TEXT_MUTED));
        egui::ComboBox::from_id_salt(ui.id().with("topo_mode"))
            .selected_text(view.scalar.label())
            .show_ui(ui, |ui| {
                for m in ScalarMode::ALL {
                    ui.selectable_value(&mut view.scalar, m, m.label());
                }
            });
        if view.scalar == ScalarMode::Band {
            egui::ComboBox::from_id_salt(ui.id().with("topo_band"))
                .selected_text(view.band.label())
                .show_ui(ui, |ui| {
                    for b in Band::ALL {
                        ui.selectable_value(&mut view.band, b, b.label());
                    }
                });
        }
        // 2D disc vs 3D head, right-aligned.
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.selectable_value(&mut view.dim, Dim::D3, "3D");
            ui.selectable_value(&mut view.dim, Dim::D2, "2D");
        });
    });

    let rect = ui.available_rect_before_wrap();
    let resp = ui.interact(rect, ui.id().with("topo_body"), egui::Sense::click_and_drag());

    // A bipolar montage's channels are edges between two electrodes, not single
    // scalp points, so a topomap is ill-defined — say so rather than mislead.
    if matches!(doc.edits.montage, Some(crate::montage::MontageSpec::Bipolar { .. })) {
        note(ui, rect, "Topomap is unavailable for a bipolar montage");
        return resp.clicked();
    }
    let Some(input) = input else {
        note(ui, rect, "No decoded data yet — open this file in a plot pane");
        return resp.clicked();
    };
    let cache = &input.cache;
    // Band power needs the true samples; a min/max-enveloped (zoomed-out) cache
    // can't give them, so ask the user to zoom in rather than show a wrong map.
    if view.scalar == ScalarMode::Band && enveloped(cache) {
        note(ui, rect, "Zoom in on the plot to compute band power");
        return resp.clicked();
    }

    // One placed electrode per channel that maps to a standard position; the value
    // is the chosen scalar.  Kept generic so both the 2D and 3D views can use it.
    let mut placed = Vec::new();
    let mut unplaced = 0usize;
    for (i, name) in cache.channel_names.iter().enumerate() {
        // Prefer the dataset's measured electrode positions (BIDS electrodes.tsv);
        // fall back to the idealised 10-20 table for unmatched / non-BIDS names.
        let e = doc.electrodes.as_ref()
            .and_then(|m| m.get(&crate::topo::match_key(name)).copied())
            .or_else(|| crate::topo::lookup(name));
        let Some(e) = e else { unplaced += 1; continue };
        let value = match view.scalar {
            ScalarMode::Instant => cache.value_at(i, input.time).unwrap_or(0.0) as f32,
            ScalarMode::Rms     => rms(&cache.traces[i]),
            ScalarMode::Band    => band_power(&cache.traces[i], cache.sfreq, view.band),
        };
        let label = crate::topo::canonical(name).unwrap_or(name).to_string();
        placed.push((i, e, value, label));
    }

    let signed = view.scalar.signed();
    let hit = match view.dim {
        Dim::D2 => {
            let markers: Vec<ui::topomap::Marker> = placed.iter()
                .map(|(ch, e, v, l)| ui::topomap::Marker { ch: *ch, pos: e.pos2, value: *v, label: l.clone() })
                .collect();
            let click_pos = resp.clicked().then(|| resp.interact_pointer_pos()).flatten();
            ui::topomap::draw(ui, &markers, unplaced, signed, view.selected, click_pos)
        }
        Dim::D3 => {
            // Auto-rotate: advance the azimuth and keep repainting.
            if view.spin {
                view.cam.az += 0.012;
                ui.ctx().request_repaint();
            }
            let markers: Vec<ui::topo3d::Marker3> = placed.iter()
                .map(|(ch, e, v, l)| ui::topo3d::Marker3 { ch: *ch, pos3: e.pos3, value: *v, label: l.clone() })
                .collect();
            ui::topo3d::show(ui, rect, &resp, &markers, signed, view.selected, &mut view.cam, &view.gl)
        }
    };
    // Click an electrode to select it (readout); click empty space clears it.
    if resp.clicked() {
        view.selected = hit;
    }
    resp.clicked() || resp.dragged()
}

/// A centred muted message filling `rect` (topomap fallbacks).
fn note(ui: &egui::Ui, rect: egui::Rect, msg: &str) {
    ui.painter().text(rect.center(), egui::Align2::CENTER_CENTER, msg,
        egui::FontId::proportional(theme::text::BODY), theme::TEXT_MUTED);
}

/// Root-mean-square of a (mean-subtracted) trace.
fn rms(trace: &[f64]) -> f32 {
    if trace.is_empty() { return 0.0; }
    (trace.iter().map(|v| v * v).sum::<f64>() / trace.len() as f64).sqrt() as f32
}

/// Band-limited RMS amplitude: zero-phase band-pass the trace to `band`, then take
/// its RMS.  A crude but dependency-free power estimate that reuses the DSP layer.
fn band_power(trace: &[f64], sfreq: f32, band: Band) -> f32 {
    let (low_hz, high_hz) = band.range();
    let chain = FilterChain::design(
        &[FilterSpec { kind: FilterKind::BandPass { low_hz, high_hz, order: 4 }, enabled: true }],
        sfreq,
    );
    let mut buf = trace.to_vec();
    chain.apply_zero_phase(&mut buf);
    rms(&buf)
}

/// Whether a cache is min/max-enveloped (zoomed out) rather than at true sample
/// resolution — the envelope emits two equal-time points per bin.
fn enveloped(cache: &PlotCache) -> bool {
    cache.timestamps.len() >= 2 && cache.timestamps[0] == cache.timestamps[1]
}

/// Normalise the pane's viewport, draw it, and apply the resulting commands to
/// the view (viewport) and document (annotation edits).  Returns whether the
/// plot body was interacted with (so the caller can focus this pane).
fn render_pane(
    ui:            &mut egui::Ui,
    view:          &mut PlotView,
    doc:           &mut Document,
    mode:          crate::ui::PlotMode,
    pending_onset: &mut Option<f64>,
    crop_pending:  &mut Option<f64>,
) -> bool {
    // ── Normalise viewport from the current cache ─────────────────────────────
    let (dur, row_height_uv, sfreq) = view.cache.as_deref()
        .map(|c| (c.duration_s, c.row_height_uv, c.sfreq))
        .unwrap_or((1.0, 100.0, 1.0));
    let min_view = if sfreq > 0.0 { (20.0 / sfreq as f64).min(dur) } else { dur * 1e-4 };
    view.amplitude  = view.amplitude.clamp(0.005, 1000.0);
    view.view_width = view.view_width.clamp(min_view, dur);
    view.view_x0    = view.view_x0.clamp(0.0, (dur - view.view_width).max(0.0));
    let uv_per_div = row_height_uv / view.amplitude;
    let zoomed_in  = view.cache.is_some() && view.view_width < dur * 0.9999;

    // Apply the document's channel projection (subset / reorder / rename) to the
    // decoded cache: `proj[display_row] = (source_channel, display_name)`.
    let layout = view.cache.as_deref().map(|c| {
        let proj       = doc.edits.channel_projection(&c.channel_names);
        let n_total    = proj.len();
        let max_scroll = n_total.saturating_sub(N_VISIBLE);
        let ch_start   = view.ch_scroll.min(max_scroll);
        let ch_end     = (ch_start + N_VISIBLE).min(n_total);
        let row_h      = c.row_height_uv;
        // Display offset for a projected row (top row highest µV).
        let off = |d: usize| (n_total - 1 - d) as f64 * row_h;
        let vis_src:    Vec<usize>  = proj[ch_start..ch_end].iter().map(|(s, _)| *s).collect();
        let vis_offset: Vec<f64>    = (ch_start..ch_end).map(off).collect();
        let vis_names:  Vec<String> = proj[ch_start..ch_end].iter().map(|(_, n)| n.clone()).collect();
        let y_hi = vis_offset.first().copied().unwrap_or(row_h * 0.6) + row_h * 0.6;
        let y_lo = vis_offset.last().copied().unwrap_or(-row_h * 0.6) - row_h * 0.6;
        ui::ViewLayout { n_total, max_scroll, y_hi, y_lo, vis_src, vis_offset, vis_names }
    });
    if let Some(ref l) = layout {
        view.ch_scroll = view.ch_scroll.min(l.max_scroll);
    }

    // Crop regions to draw + the selected region's range (for emphasis).
    let crops = doc.edits.crop_ranges();
    let crop_sel = doc.crop_selected
        .and_then(|id| doc.edits.crops.iter().find(|c| c.id == id))
        .map(|c| (c.start_s, c.end_s));

    // ── Draw (borrows scoped so the apply section can mutate freely) ──────────
    let cmd = {
        let markers: Vec<ui::plot::PlotMarker> = doc.edits.annotations.iter()
            .map(|a| ui::plot::PlotMarker {
                id:         a.id,
                onset_s:    a.onset_s,
                duration_s: a.duration_s,
                text:       &a.text,
                selected:   doc.selected == Some(a.id),
            })
            .collect();

        let plot_state = view.cache.as_deref().zip(layout.as_ref()).map(|(cache, l)| {
            ui::plot::PlotState {
                cache,
                y_hi:          l.y_hi,
                y_lo:          l.y_lo,
                view_x0:       view.view_x0,
                view_width:    view.view_width,
                amplitude:     view.amplitude,
                uv_per_div,
                annotations:   &markers,
                mode,
                pending_onset: *pending_onset,
                crops:         &crops,
                crop_sel,
                crop_pending:  *crop_pending,
                vis_src:       &l.vis_src,
                vis_offset:    &l.vis_offset,
                vis_names:     &l.vis_names,
                n_total:       l.n_total,
                max_scroll:    l.max_scroll,
                ch_scroll:     view.ch_scroll,
                ch_scroll_f:   view.ch_scroll_f,
                duration_s:    dur,
                zoomed_in,
            }
        });

        let content = if let Some(ref e) = doc.error {
            ui::plot::PlotContent::Error(e.as_str())
        } else if let Some(ref ps) = plot_state {
            ui::plot::PlotContent::Ready(ps)
        } else {
            ui::plot::PlotContent::Idle { loading: doc.loading.is_some() }
        };
        ui::plot::show_in(ui, content)
    };

    // ── Apply viewport commands to this pane's view ───────────────────────────
    // Latch the hovered time (for a topomap of this file to sample); `None` clears
    // it when the pointer leaves, so the topomap falls back to the view centre.
    view.hover_time = cmd.hover_time;
    if let Some(f)  = cmd.amp_multiply { view.amplitude *= f; }
    if let Some(x0) = cmd.new_view_x0  { view.view_x0 = x0; }
    if let Some((factor, anchor)) = cmd.zoom {
        let ax = view.view_x0 + anchor * view.view_width;
        view.view_width = (view.view_width * factor).clamp(min_view, dur);
        view.view_x0 = ax - anchor * view.view_width;
    }
    if let Some((s, sf)) = cmd.ch_scroll {
        view.ch_scroll = s;
        view.ch_scroll_f = sf;
    }

    // ── Apply on-plot annotation edits to this pane's document ────────────────
    if let Some(onset) = cmd.ann_span_begin {
        *pending_onset = Some(onset);
    }
    if let Some(end) = cmd.ann_span_commit {
        if let Some(start) = pending_onset.take() {
            let onset = start.min(end);
            let d = (end - start).abs();
            let new_id = doc.edits.next_id;
            doc.commit(|e| {
                e.add_annotation(onset, "marker".to_string());
                e.set_duration(new_id, d);
            });
            doc.selected = Some(new_id);
        }
    }
    if let Some(id) = cmd.ann_select {
        doc.selected = Some(id);
    }
    if let Some(t) = cmd.ann_add_at {
        let new_id = doc.edits.next_id;
        doc.commit(|e| e.add_annotation(t, "marker".to_string()));
        doc.selected = Some(new_id);
    }

    // ── Apply crop drag-selection to this pane's document ─────────────────────
    if let Some(t) = cmd.crop_begin {
        *crop_pending = Some(t);
    }
    if let Some(end) = cmd.crop_commit {
        if let Some(start) = crop_pending.take() {
            let mut new_id = None;
            doc.commit(|e| new_id = e.add_crop(start, end, dur, "crop".to_string()));
            if new_id.is_some() { doc.crop_selected = new_id; }
        }
    }

    cmd.focus_requested
}
