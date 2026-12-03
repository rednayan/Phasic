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
    /// Mains frequency (50 / 60 Hz) the EEG preset notches — the document's setting.
    pub mains:  &'a mut f64,
}

/// ZapLine / ZapLine-plus spatial-spectral mains removal state handed to the filters section.
#[derive(Clone, Copy, Default)]
pub struct ZapLineView {
    pub enabled:   bool,
    pub line_hz:   f64,
    pub adaptive:  bool,
    /// Number of scalp-EEG channels available (ZapLine requires ≥ 3).
    pub eeg_count: usize,
    /// Background cleaning pass is currently running.
    pub computing: bool,
    /// Diagnostic summary `(max_removed_components, n_chunks)` when active.
    pub summary:   Option<(usize, usize)>,
    /// True for a live unbounded stream (whole-recording ZapLine only applies to finite files).
    pub is_live:   bool,
}

/// Chosen ZapLine-plus settings emitted when the user toggles or edits ZapLine.
#[derive(Clone, Copy)]
pub struct ZapLineSettings {
    pub enabled:  bool,
    pub line_hz:  f64,
    pub adaptive: bool,
}

/// User actions emitted by the filters section this frame.
#[derive(Default)]
pub struct FiltersResult {
    /// Add a new filter of this kind (parameters are the picker's defaults).
    pub add:         Option<FilterKind>,
    /// Select this filter (by index) for editing.
    pub select:      Option<usize>,
    /// Toggle this filter's enabled flag.
    pub toggle:      Option<usize>,
    /// Delete this filter.
    pub delete:      Option<usize>,
    /// Commit new parameters for the selected filter.
    pub set_kind:    Option<(usize, FilterKind)>,
    /// Paradigm preset: `Some(Some((band, mains)))` = replace the chain with the
    /// band-pass + mains-notch preset; `Some(None)` = switch it off (clear the chain).
    pub preset:      Option<Option<((f64, f64), f64)>>,
    /// ZapLine-plus spatial-spectral line-noise cleaning update.
    pub set_zapline: Option<ZapLineSettings>,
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
    zapline:  ZapLineView,
    bufs:     FilterBuffers<'_>,
) -> FiltersResult {
    let mut res = FiltersResult::default();
    let sel = selected.filter(|&i| i < rows.len());

    // ── One-click EEG paradigm presets ────────────────────────────────────────
    // Standard band-pass + mains-notch chains as one-click toggles (undoable).
    // The 50/60 Hz choice is the document's, and updates whichever preset is active.
    const PARADIGMS: &[(&str, (f64, f64), &str)] = &[
        ("EEG 0.5–40",  crate::dsp::EEG_PRESET_BAND, "Standard clinical/viewing EEG: 0.5–40 Hz band-pass + mains notch"),
        ("MI 8–30",     (8.0, 30.0),                 "Motor Imagery / BCI sensorimotor µ+β band: 8–30 Hz + mains notch"),
        ("P300 0.5–15", (0.5, 15.0),                 "ERP / P300 oddball band: 0.5–15 Hz + mains notch"),
    ];
    let sfreq = nyquist * 2.0;
    let specs: Vec<crate::dsp::FilterSpec> =
        rows.iter().map(|r| crate::dsp::FilterSpec { kind: r.kind, enabled: r.enabled }).collect();
    let active_preset: Option<(f64, f64)> = PARADIGMS
        .iter()
        .find(|&&(_, band, _)| crate::dsp::band_preset_mains(&specs, band, sfreq).is_some())
        .map(|&(_, band, _)| band);

    ui.horizontal(|ui| {
        ui.muted_label("Presets");
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            for m in [60.0, 50.0] {
                if ui.selectable_label(*bufs.mains == m, format!("{m:.0} Hz"))
                    .on_hover_text("Mains frequency (50 Hz: Europe, Asia, Africa, Australia; 60 Hz: the Americas)")
                    .clicked() && *bufs.mains != m
                {
                    *bufs.mains = m;
                    if let Some(band) = active_preset {
                        res.preset = Some(Some((band, m)));
                    }
                    if zapline.enabled {
                        res.set_zapline = Some(ZapLineSettings {
                            enabled: true, line_hz: m, adaptive: zapline.adaptive,
                        });
                    }
                }
            }
        });
    });
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(4.0, 4.0);
        for &(name, band, desc) in PARADIGMS {
            let on = active_preset == Some(band);
            let label = format!("{} {name}", if on { icon::CHECK_CIRCLE } else { icon::CIRCLE });
            let text = if on {
                egui::RichText::new(label).color(theme::accent()).strong().small()
            } else {
                egui::RichText::new(label).small()
            };
            let hint = format!("{desc} ({:.0} Hz). Click again to clear. Undoable.", *bufs.mains);
            if ui.add(egui::Button::new(text).selected(on)).on_hover_text(hint).clicked() {
                res.preset = Some(if on { None } else { Some((band, *bufs.mains)) });
            }
        }
    });
    ui.add_space(theme::space::XS);

    // ── ZapLine-plus spatial-spectral mains removal ───────────────────────────
    let zap_line = if zapline.enabled { zapline.line_hz } else { *bufs.mains };
    let zap_can = !zapline.is_live && zapline.eeg_count >= 3 && nyquist > zap_line;
    ui.horizontal(|ui| {
        let label = format!("{}  ZapLine-plus", if zapline.enabled { icon::CHECK_CIRCLE } else { icon::LIGHTNING });
        let text = if zapline.enabled {
            egui::RichText::new(label).color(theme::accent()).strong()
        } else {
            egui::RichText::new(label)
        };
        let hint = if zapline.is_live {
            "ZapLine-plus runs on recorded files (not unbounded live streams).".to_string()
        } else if zapline.eeg_count < 3 {
            format!("ZapLine-plus requires at least 3 scalp-EEG channels ({} available).", zapline.eeg_count)
        } else if nyquist <= zap_line {
            format!("Sample rate too low for {zap_line:.0} Hz mains removal (Nyquist {nyquist:.1} Hz).")
        } else {
            format!("Spatial-spectral DSS line-noise removal (de Cheveigné 2020; Klug & Kloosterman 2022) at {zap_line:.0} Hz + harmonics. \
                     Removes mains noise across scalp EEG without a spectral notch hole.")
        };
        if ui.add_enabled(zap_can || zapline.enabled, egui::Button::new(text).selected(zapline.enabled))
            .on_hover_text(hint)
            .clicked()
        {
            res.set_zapline = Some(ZapLineSettings {
                enabled:  !zapline.enabled,
                line_hz:  *bufs.mains,
                adaptive: zapline.adaptive,
            });
        }
        if zapline.enabled {
            let mut adaptive = zapline.adaptive;
            if ui.checkbox(&mut adaptive, "Adaptive")
                .on_hover_text("ZapLine-plus adaptive chunking with cosine crossfades (handles drifting noise topography)")
                .changed()
            {
                res.set_zapline = Some(ZapLineSettings {
                    enabled: true, line_hz: zapline.line_hz, adaptive,
                });
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if zapline.computing {
                    ui.faint_label("cleaning…");
                } else if let Some((max_comp, n_chunks)) = zapline.summary {
                    let msg = if n_chunks > 1 {
                        format!("{max_comp} comp · {n_chunks} chunks")
                    } else {
                        format!("{max_comp} comp")
                    };
                    ui.faint_label(msg);
                }
            });
        }
    });
    ui.add_space(theme::space::SM);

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

    // Add picker: the four filter types as response-curve buttons — all visible
    // at once (no hidden menu), each drawn as its own frequency response so the
    // shape, not a word, tells you what it does.
    ui.horizontal(|ui| {
        ui.muted_label("Add filter");
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let active = rows.iter().filter(|r| r.enabled).count();
            ui.faint_label(format!("{} filters · {active} on", rows.len()));
        });
    });
    ui.add_space(theme::space::XS);
    if let Some(kind) = add_filter_buttons(ui) {
        res.add = Some(kind);
    }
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
                    // Disabled = the unchecked box + muted text.  Strikethrough is
                    // reserved for genuinely *excluded* things (bad channels), where
                    // it means "dropped", not merely "off".
                    let text = if row.enabled {
                        egui::RichText::new(label)
                    } else {
                        egui::RichText::new(label).color(theme::text_muted())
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

/// The default-parameterised filter kind each add button creates.
fn default_kind(i: usize) -> FilterKind {
    match i {
        0 => FilterKind::HighPass { cutoff_hz: 1.0,  order: 2 },
        1 => FilterKind::LowPass  { cutoff_hz: 40.0, order: 2 },
        2 => FilterKind::BandPass { low_hz: 1.0, high_hz: 40.0, order: 2 },
        _ => FilterKind::Notch    { freq_hz: 50.0, q: 30.0 },
    }
}

/// The four filter types as a row of response-curve buttons; returns the kind to
/// add when one is clicked.
fn add_filter_buttons(ui: &mut egui::Ui) -> Option<FilterKind> {
    const ITEMS: [(&str, &str); 4] = [
        ("HP",    "High-pass"),
        ("LP",    "Low-pass"),
        ("BP",    "Band-pass"),
        ("Notch", "Notch (50/60 Hz)"),
    ];
    let gap = theme::space::SM;
    let n   = ITEMS.len();
    let bw  = ((ui.available_width() - gap * (n as f32 - 1.0)) / n as f32).max(38.0);
    let mut chosen = None;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = gap;
        for (i, (short, full)) in ITEMS.iter().enumerate() {
            if add_filter_button(ui, bw, i, short)
                .on_hover_text(format!("Add {full} filter"))
                .clicked()
            {
                chosen = Some(default_kind(i));
            }
        }
    });
    chosen
}

/// One response-curve add button: a framed card with the filter's frequency
/// response drawn above a short label.  Returns its click response.
fn add_filter_button(ui: &mut egui::Ui, w: f32, curve: usize, label: &str) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(w, 46.0), egui::Sense::click());
    let hover = resp.hovered();
    let p = ui.painter();
    let round = egui::Rounding::same(theme::RADIUS);
    p.rect_filled(rect, round, if hover { theme::accent_weak() } else { theme::surface() });
    p.rect_stroke(rect, round, egui::Stroke::new(theme::BORDER_W, if hover { theme::accent() } else { theme::border() }));

    // Response curve in the upper area.
    let m = 6.0;
    let curve_rect = egui::Rect::from_min_max(
        egui::pos2(rect.left() + m, rect.top() + m),
        egui::pos2(rect.right() - m, rect.top() + m + 18.0),
    );
    draw_response(p, curve_rect, curve, if hover { theme::accent_active() } else { theme::accent() });

    // Short label beneath.
    p.text(
        egui::pos2(rect.center().x, rect.bottom() - 9.0),
        egui::Align2::CENTER_CENTER, label,
        egui::FontId::proportional(theme::text::SMALL),
        if hover { theme::accent_active() } else { theme::text_muted() },
    );
    resp
}

/// Draw a schematic magnitude response for filter kind `curve` into `r`
/// (x: low→high frequency, y: 0→1 gain).
fn draw_response(p: &egui::Painter, r: egui::Rect, curve: usize, color: egui::Color32) {
    let pts: &[(f32, f32)] = match curve {
        0 => &[(0.0, 0.12), (0.32, 0.16), (0.5, 0.55), (0.68, 0.86), (1.0, 0.9)],  // high-pass
        1 => &[(0.0, 0.9), (0.32, 0.86), (0.5, 0.55), (0.68, 0.16), (1.0, 0.12)],  // low-pass
        2 => &[(0.0, 0.1), (0.24, 0.28), (0.5, 0.9), (0.76, 0.28), (1.0, 0.1)],    // band-pass
        _ => &[(0.0, 0.85), (0.36, 0.8), (0.5, 0.1), (0.64, 0.8), (1.0, 0.85)],    // notch
    };
    // Faint baseline, then the response polyline.
    p.line_segment(
        [egui::pos2(r.left(), r.bottom()), egui::pos2(r.right(), r.bottom())],
        egui::Stroke::new(1.0, theme::border()),
    );
    let line: Vec<egui::Pos2> = pts.iter()
        .map(|&(fx, fy)| egui::pos2(r.left() + fx * r.width(), r.bottom() - fy * r.height()))
        .collect();
    p.add(egui::Shape::line(line, egui::Stroke::new(1.6, color)));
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

/// The Butterworth order as a segmented switch; returns whether it changed.
fn order_row(ui: &mut egui::Ui, order: &mut u32) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.add_sized([theme::CAP_W, theme::CONTROL_H],
            egui::Label::new(egui::RichText::new("Order").color(theme::text_muted())));
        let cur = ORDERS.iter().position(|&o| o == *order).unwrap_or(1);
        let labels: Vec<String> = ORDERS.iter().map(|o| o.to_string()).collect();
        let lref:   Vec<&str>   = labels.iter().map(String::as_str).collect();
        if let Some(i) = theme::segmented(ui, &lref, cur) {
            *order = ORDERS[i];
            changed = true;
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
            commit |= theme::tick_slider(ui, "Cut-off", &mut *bufs.cutoff, 0.01..=nyq, 0.05, " Hz");
            commit |= order_row(ui, &mut *bufs.order);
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
            commit |= theme::tick_slider(ui, "Low",  &mut *bufs.low,  0.01..=nyq, 0.05, " Hz");
            commit |= theme::tick_slider(ui, "High", &mut *bufs.high, 0.01..=nyq, 0.05, " Hz");
            commit |= order_row(ui, &mut *bufs.order);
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
            commit |= theme::tick_slider(ui, "Freq", &mut *bufs.freq, 0.01..=nyq, 0.05, " Hz");
            commit |= theme::tick_slider(ui, "Q",    &mut *bufs.q,    0.5..=100.0, 0.2, "");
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
        .color(theme::error())).clicked()
    {
        res.delete = Some(idx);
    }
}
