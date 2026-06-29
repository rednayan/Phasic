//! Filters section — lists the file's signal filters (high-pass, low-pass,
//! band-pass, notch) and edits them: add, enable/disable, select, set
//! parameters, delete.  Purely a view: it reports actions via `FiltersResult`;
//! the document applies them as undoable commits, which trigger a re-decode
//! through the new chain.  Mirrors the crop section.

use eframe::egui;
use egui_phosphor::regular as icon;
use crate::dsp::FilterKind;
use super::theme::{self, UiExt};

/// One filter as handed to the section for display.
pub struct FilterRow {
    pub enabled: bool,
    pub kind:    FilterKind,
}

/// Working edit buffers for the selected filter, owned by the caller.  Only the
/// fields relevant to the selected filter's kind are used each frame.
pub struct FilterBuffers<'a> {
    /// High-/low-pass cut-off (Hz).
    pub cutoff: &'a mut f64,
    /// Band-pass low / high edges (Hz).
    pub low:    &'a mut f64,
    pub high:   &'a mut f64,
    /// Notch centre frequency (Hz) and quality factor.
    pub freq:   &'a mut f64,
    pub q:      &'a mut f64,
    /// Butterworth order (high-/low-/band-pass).
    pub order:  &'a mut u32,
}

/// User actions emitted by the filters section this frame.
#[derive(Default)]
pub struct FiltersResult {
    /// Add a new filter of this kind (parameters are the picker's defaults).
    pub add:      Option<FilterKind>,
    /// Select this filter (by index) for editing.
    pub select:   Option<usize>,
    /// Toggle this filter's enabled flag.
    pub toggle:   Option<usize>,
    /// Delete this filter.
    pub delete:   Option<usize>,
    /// Commit new parameters for the selected filter.
    pub set_kind: Option<(usize, FilterKind)>,
}

/// Selectable Butterworth orders offered in the editor.
const ORDERS: [u32; 4] = [2, 4, 6, 8];

/// Render the filters section into `ui`.  `nyquist` (sfreq / 2) bounds the
/// frequency fields; `selected` is the index being edited.
pub fn body(
    ui:       &mut egui::Ui,
    rows:     &[FilterRow],
    selected: Option<usize>,
    nyquist:  f64,
    bufs:     FilterBuffers<'_>,
) -> FiltersResult {
    let mut res = FiltersResult::default();
    let sel = selected.filter(|&i| i < rows.len());

    // Editor pinned at the bottom (a uniquely-id'd `TopBottomPanel`, no nested
    // `CentralPanel` — that would clash ids with the other sections and leave a
    // black region).  Reserve it first so the list fills the space above it.
    if let Some(idx) = sel {
        egui::TopBottomPanel::bottom("filter_editor")
            .frame(egui::Frame::none())
            .show_inside(ui, |ui| {
                ui.add_space(theme::space::SM);
                ui.separator();
                ui.add_space(theme::space::SM);
                editor(ui, idx, &rows[idx], nyquist, bufs, &mut res);
            });
    }

    // Add picker + scrollable filter list, filling the remaining space.
    ui.horizontal(|ui| {
        ui.menu_button(format!("{}  Add filter", icon::PLUS), |ui| {
            for (label, kind) in add_menu() {
                if ui.button(label).clicked() {
                    res.add = Some(kind);
                    ui.close_menu();
                }
            }
        });
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let active = rows.iter().filter(|r| r.enabled).count();
            ui.muted_label(format!("{} filters · {active} on", rows.len()));
        });
    });
    ui.add_space(theme::space::SM);

    egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
        if rows.is_empty() {
            ui.muted_label("No filters — the raw signal is shown and exported. \
                            Add a filter to shape the signal.");
        } else {
            for (idx, row) in rows.iter().enumerate() {
                let mut on = row.enabled;
                ui.horizontal(|ui| {
                    if ui.checkbox(&mut on, "").changed() {
                        res.toggle = Some(idx);
                    }
                    let label = describe(&row.kind);
                    let text = if row.enabled {
                        egui::RichText::new(label)
                    } else {
                        egui::RichText::new(label).color(theme::TEXT_MUTED).strikethrough()
                    };
                    if ui.selectable_label(selected == Some(idx), text).clicked() {
                        res.select = Some(idx);
                    }
                });
            }
        }
    });

    res
}

/// The "Add filter" menu entries and the default-parameterised kind each adds.
fn add_menu() -> [(&'static str, FilterKind); 4] {
    [
        ("High-pass",        FilterKind::HighPass { cutoff_hz: 1.0, order: 2 }),
        ("Low-pass",         FilterKind::LowPass  { cutoff_hz: 40.0, order: 2 }),
        ("Band-pass",        FilterKind::BandPass { low_hz: 1.0, high_hz: 40.0, order: 2 }),
        ("Notch (50/60 Hz)", FilterKind::Notch    { freq_hz: 50.0, q: 30.0 }),
    ]
}

/// A one-line human description of a filter's type and parameters.
fn describe(kind: &FilterKind) -> String {
    match kind {
        FilterKind::HighPass { cutoff_hz, order } =>
            format!("High-pass · {cutoff_hz:.2} Hz · order {order}"),
        FilterKind::LowPass { cutoff_hz, order } =>
            format!("Low-pass · {cutoff_hz:.2} Hz · order {order}"),
        FilterKind::BandPass { low_hz, high_hz, order } =>
            format!("Band-pass · {low_hz:.2}–{high_hz:.2} Hz · order {order}"),
        FilterKind::Notch { freq_hz, q } =>
            format!("Notch · {freq_hz:.1} Hz · Q {q:.0}"),
    }
}

/// A frequency `DragValue` (Hz); returns whether the edit was committed.
fn freq_field(ui: &mut egui::Ui, label: &str, val: &mut f64, max: f64) -> bool {
    ui.muted_label(label);
    let r = ui.add(egui::DragValue::new(val)
        .speed(0.05)
        .range(0.01..=max.max(0.02))
        .suffix(" Hz"));
    r.drag_stopped() || r.lost_focus()
}

/// The Butterworth order combo; returns whether a new order was picked.
fn order_combo(ui: &mut egui::Ui, val: &mut u32, salt: &str) -> bool {
    let mut changed = false;
    ui.muted_label("Order");
    egui::ComboBox::from_id_salt(salt)
        .width(56.0)
        .selected_text(format!("{val}"))
        .show_ui(ui, |ui| {
            for o in ORDERS {
                if ui.selectable_value(val, o, format!("{o}")).clicked() { changed = true; }
            }
        });
    changed
}

/// Parameter controls for the selected filter.
fn editor(
    ui:      &mut egui::Ui,
    idx:     usize,
    row:     &FilterRow,
    nyquist: f64,
    bufs:    FilterBuffers<'_>,
    res:     &mut FiltersResult,
) {
    let nyq = (nyquist * 0.99).max(0.02);
    match row.kind {
        FilterKind::HighPass { .. } | FilterKind::LowPass { .. } => {
            let is_high = matches!(row.kind, FilterKind::HighPass { .. });
            let mut commit = false;
            ui.horizontal(|ui| {
                commit |= freq_field(ui, "Cut-off", &mut *bufs.cutoff, nyq);
                ui.add_space(theme::space::MD);
                commit |= order_combo(ui, &mut *bufs.order, "flt_order");
            });
            if commit {
                let kind = if is_high {
                    FilterKind::HighPass { cutoff_hz: *bufs.cutoff, order: *bufs.order }
                } else {
                    FilterKind::LowPass { cutoff_hz: *bufs.cutoff, order: *bufs.order }
                };
                res.set_kind = Some((idx, kind));
            }
        }
        FilterKind::BandPass { .. } => {
            let mut commit = false;
            ui.horizontal(|ui| {
                commit |= freq_field(ui, "Low", &mut *bufs.low, nyq);
                ui.add_space(theme::space::MD);
                commit |= freq_field(ui, "High", &mut *bufs.high, nyq);
            });
            ui.add_space(theme::space::XS);
            ui.horizontal(|ui| {
                commit |= order_combo(ui, &mut *bufs.order, "flt_order");
            });
            if commit {
                // Keep low < high so the band is well-formed.
                let (lo, hi) = (bufs.low.min(*bufs.high), bufs.low.max(*bufs.high));
                res.set_kind = Some((idx, FilterKind::BandPass {
                    low_hz: lo, high_hz: hi, order: *bufs.order,
                }));
            }
        }
        FilterKind::Notch { .. } => {
            let mut commit = false;
            ui.horizontal(|ui| {
                commit |= freq_field(ui, "Freq", &mut *bufs.freq, nyq);
                ui.add_space(theme::space::MD);
                ui.muted_label("Q");
                let r = ui.add(egui::DragValue::new(&mut *bufs.q).speed(0.2).range(0.5..=100.0));
                commit |= r.drag_stopped() || r.lost_focus();
            });
            if commit {
                res.set_kind = Some((idx, FilterKind::Notch {
                    freq_hz: *bufs.freq, q: *bufs.q,
                }));
            }
        }
    }

    // Delete on its own row so it never gets clipped in a narrow panel.
    ui.add_space(theme::space::XS);
    if ui.button(egui::RichText::new(format!("{}  Delete filter", icon::TRASH))
        .color(theme::ERROR)).clicked()
    {
        res.delete = Some(idx);
    }
}
