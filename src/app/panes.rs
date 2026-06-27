//! egui_tiles glue: the `Behavior` that renders each plot pane, and the
//! per-pane normalise → draw → apply step.  Each pane owns its viewport, so
//! interactions (pan / zoom / channel scroll / on-plot annotation edits) apply
//! to *that* pane; the toolbar acts on the focused pane separately.

use eframe::egui;
use crate::ui::{self, N_VISIBLE};
use super::{Document, PlotView};

pub(crate) struct PaneBehavior<'a> {
    pub documents:     &'a mut Vec<Document>,
    pub edit_mode:     bool,
    pub pending_onset: &'a mut Option<f64>,
    /// Set to the pane whose body was interacted with this frame.
    pub new_focus:     Option<egui_tiles::TileId>,
}

impl egui_tiles::Behavior<PlotView> for PaneBehavior<'_> {
    fn pane_ui(
        &mut self,
        ui:      &mut egui::Ui,
        tile_id: egui_tiles::TileId,
        view:    &mut PlotView,
    ) -> egui_tiles::UiResponse {
        let doc_id = view.doc;
        if let Some(doc) = self.documents.iter_mut().find(|d| d.id == doc_id) {
            if render_pane(ui, view, doc, self.edit_mode, self.pending_onset) {
                self.new_focus = Some(tile_id);
            }
        }
        egui_tiles::UiResponse::None
    }

    fn tab_title_for_pane(&mut self, view: &PlotView) -> egui::WidgetText {
        let doc = self.documents.iter().find(|d| d.id == view.doc);
        let name = doc.and_then(|d| d.file_name.as_deref()).unwrap_or("(file)");
        let dirty = doc.is_some_and(|d| d.dirty);
        if dirty { format!("● {name}").into() } else { name.to_owned().into() }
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

/// Normalise the pane's viewport, draw it, and apply the resulting commands to
/// the view (viewport) and document (annotation edits).  Returns whether the
/// plot body was interacted with (so the caller can focus this pane).
fn render_pane(
    ui:            &mut egui::Ui,
    view:          &mut PlotView,
    doc:           &mut Document,
    edit_mode:     bool,
    pending_onset: &mut Option<f64>,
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

    let layout = view.cache.as_deref().map(|c| {
        let n_total    = c.n_channels;
        let max_scroll = n_total.saturating_sub(N_VISIBLE);
        let ch_start   = view.ch_scroll.min(max_scroll);
        let ch_end     = (ch_start + N_VISIBLE).min(n_total);
        let y_hi = c.offsets_uv[ch_start] + c.row_height_uv * 0.6;
        let y_lo = c.offsets_uv[ch_end - 1] - c.row_height_uv * 0.6;
        ui::ViewLayout {
            n_total, max_scroll, ch_start, ch_end, y_hi, y_lo,
            label_names:   c.channel_names[ch_start..ch_end].to_vec(),
            label_offsets: c.offsets_uv[ch_start..ch_end].to_vec(),
        }
    });
    if let Some(ref l) = layout {
        view.ch_scroll = view.ch_scroll.min(l.max_scroll);
    }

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
                ch_start:      l.ch_start,
                ch_end:        l.ch_end,
                y_hi:          l.y_hi,
                y_lo:          l.y_lo,
                view_x0:       view.view_x0,
                view_width:    view.view_width,
                amplitude:     view.amplitude,
                uv_per_div,
                annotations:   &markers,
                edit_mode,
                pending_onset: *pending_onset,
                label_names:   &l.label_names,
                label_offsets: &l.label_offsets,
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

    cmd.focus_requested
}
