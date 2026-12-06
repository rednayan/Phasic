//! Filters section — lists the file's signal filters (high-pass, low-pass,
//! band-pass, notch) and edits them: add, enable/disable, select, set
//! parameters, delete.  Purely a view: it reports actions via `FiltersResult`;
//! the document applies them as undoable commits, which trigger a re-decode
//! through the new chain.  Mirrors the crop section.

use eframe::egui;
use egui_phosphor::regular as icon;
use crate::dsp::{FilterChain, FilterKind, FilterScope, FilterSpec};
use super::theme::{self, UiExt};

/// Context about the focused document handed to the filters section.
#[derive(Clone, Copy, Default)]
pub struct FilterPanelInfo {
    pub nyquist:     f64,
    pub is_live:     bool,
    pub scope:       FilterScope,
    pub eeg_count:   usize,
    pub exg_count:   usize,
    pub total_count: usize,
}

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
    pub enabled:        bool,
    pub line_hz:        f64,
    pub adaptive:       bool,
    pub n_remove:       Option<usize>,
    /// Number of scalp-EEG channels available (ZapLine requires ≥ 3).
    pub eeg_count:      usize,
    /// Background cleaning pass is currently running.
    pub computing:      bool,
    /// Diagnostic summary `(max_removed_components, n_chunks, detected_hz, snr_before_db, snr_after_db)`.
    pub report_summary: Option<(usize, usize, f64, f64, f64)>,
    /// Optional alternate mains frequency `(alt_hz, alt_snr_db)` when probing 50 vs 60 Hz.
    pub alt_mains:      Option<(f64, f64)>,
    /// True for a live unbounded stream (whole-recording ZapLine only applies to finite files).
    pub is_live:        bool,
}

/// Chosen ZapLine-plus settings emitted when the user toggles or edits ZapLine.
#[derive(Clone, Copy)]
pub struct ZapLineSettings {
    pub enabled:  bool,
    pub line_hz:  f64,
    pub adaptive: bool,
    pub n_remove: Option<usize>,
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
    pub set_zapline:                 Option<ZapLineSettings>,
    /// Modality scope update (`EEG` / `ExG` / `All`).
    pub set_scope:                   Option<FilterScope>,
    /// Add notch harmonics (`(fundamental_hz, q)`) for `2f₀, 3f₀, … < 0.95·Nyq`.
    pub add_harmonics:               Option<(f64, f64)>,
    /// Disable any enabled IIR Notch filter within `±2 Hz` of `line_hz` to avoid
    /// carving a notch hole on top of ZapLine-plus.
    pub disable_overlapping_notches: Option<f64>,
}

/// Selectable Butterworth orders offered in the editor.
const ORDERS: [u32; 4] = [2, 4, 6, 8];

/// Render the filters section into `ui`.  `info` supplies Nyquist, live/file
/// mode, and channel-modality counts; `selected` is the index being edited.
pub fn body(
    ui:       &mut egui::Ui,
    rows:     &[FilterRow],
    selected: Option<usize>,
    info:     FilterPanelInfo,
    zapline:  ZapLineView,
    bufs:     FilterBuffers<'_>,
) -> FiltersResult {
    let mut res = FiltersResult::default();
    let sel = selected.filter(|&i| i < rows.len());
    let nyquist = info.nyquist;

    // ── One-click EEG paradigm presets ────────────────────────────────────────
    // Standard band-pass + mains-notch chains as one-click toggles (undoable).
    // The 50/60 Hz choice is the document's, and updates whichever preset is active.
    const PARADIGMS: &[(&str, (f64, f64), &str)] = &[
        ("EEG 0.5–40",  crate::dsp::EEG_PRESET_BAND, "Standard clinical/viewing EEG: 0.5–40 Hz band-pass + mains notch"),
        ("ERP 0.1–30",  (0.1, 30.0),                 "Slow-wave ERP / N400 / P600 (Luck 2014): 0.1–30 Hz band-pass + mains notch"),
        ("MI 8–30",     (8.0, 30.0),                 "Motor Imagery / BCI sensorimotor µ+β band: 8–30 Hz + mains notch"),
        ("P300 0.5–15", (0.5, 15.0),                 "ERP / P300 oddball band: 0.5–15 Hz + mains notch"),
    ];
    let sfreq = nyquist * 2.0;
    let specs: Vec<FilterSpec> =
        rows.iter().map(|r| FilterSpec { kind: r.kind, enabled: r.enabled, scope: None }).collect();
    let active_preset: Option<(f64, f64)> = PARADIGMS
        .iter()
        .find(|&&(_, band, _)| crate::dsp::band_preset_mains(&specs, band, sfreq).is_some())
        .map(|&(_, band, _)| band);

    ui.horizontal(|ui| {
        ui.muted_label("Presets");
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let cur_m = if (*bufs.mains - 50.0).abs() < 1.0 { 0 } else { 1 };
            let tip = "Mains frequency (50 Hz: Europe, Asia, Africa, Australia; 60 Hz: the Americas)";
            if let Some(i) = theme::segmented_tips(ui, &[("50 Hz", tip), ("60 Hz", tip)], cur_m) {
                let m = if i == 0 { 50.0 } else { 60.0 };
                if (*bufs.mains - m).abs() > 0.5 {
                    *bufs.mains = m;
                    if let Some(band) = active_preset {
                        res.preset = Some(Some((band, m)));
                    }
                    if zapline.enabled {
                        res.set_zapline = Some(ZapLineSettings {
                            enabled: true, line_hz: m, adaptive: zapline.adaptive, n_remove: zapline.n_remove,
                        });
                    }
                }
            }
        });
    });
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(theme::space::GAP, theme::space::GAP);
        for &(name, band, desc) in PARADIGMS {
            let on = active_preset == Some(band);
            let label = format!("{} {name}", if on { icon::CHECK_CIRCLE } else { icon::CIRCLE });
            let hint = format!("{desc} ({:.0} Hz). Click again to clear. Undoable.", *bufs.mains);
            if theme::chip_toggle(ui, &label, on, None).on_hover_text(hint).clicked() {
                res.preset = Some(if on { None } else { Some((band, *bufs.mains)) });
            }
        }
    });
    ui.add_space(theme::space::XS);

    // ── Modality scope (shown when mixed modalities coexist, e.g. PSG or BIDS+Status) ──
    if info.eeg_count > 0 && info.eeg_count < info.total_count {
        ui.horizontal(|ui| {
            ui.muted_label("Scope");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let cur = match info.scope {
                    FilterScope::Eeg => 0,
                    FilterScope::Exg => 1,
                    _                => 2,
                };
                let tip_eeg = format!(
                    "Filter scalp EEG only ({}/{} ch) — matches MNE raw.filter(picks='data'); leaves Resp, SpO₂, ECG, and trigger channels untouched",
                    info.eeg_count, info.total_count
                );
                let tip_exg = format!(
                    "Filter electrical biopotentials ({}/{} ch: EEG/EOG/EMG/ECG) — protects Resp, SpO₂, IMU, and trigger channels",
                    info.exg_count, info.total_count
                );
                let tip_all = format!("Filter all {} channels regardless of modality", info.total_count);
                let items = [
                    ("EEG", tip_eeg.as_str()),
                    ("ExG", tip_exg.as_str()),
                    ("All", tip_all.as_str()),
                ];
                if let Some(i) = theme::segmented_tips(ui, &items, cur) {
                    let next = match i {
                        0 => FilterScope::Eeg,
                        1 => FilterScope::Exg,
                        _ => FilterScope::All,
                    };
                    if next != info.scope {
                        res.set_scope = Some(next);
                    }
                }
            });
        });
        ui.add_space(theme::space::XS);
    }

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
                n_remove: zapline.n_remove,
            });
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if zapline.enabled && zapline.computing {
                ui.faint_label("cleaning…");
            } else {
                ui.faint_label(format!("{zap_line:.0} Hz"));
            }
        });
    });

    if zapline.enabled {
        ui.add_space(theme::space::XS);
        theme::card(ui, |ui| {
            // Controls row: Adaptive chunking + Components (Auto | 1 | 2 | 3 | 4 | 6).
            ui.horizontal(|ui| {
                let mut adaptive = zapline.adaptive;
                if ui.checkbox(&mut adaptive, "Adaptive")
                    .on_hover_text("ZapLine-plus adaptive 30 s chunking with cosine crossfades (handles drifting noise topography)")
                    .changed()
                {
                    res.set_zapline = Some(ZapLineSettings {
                        enabled: true, line_hz: zapline.line_hz, adaptive, n_remove: zapline.n_remove,
                    });
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let cur_lbl = match zapline.n_remove {
                        None    => "Auto".to_string(),
                        Some(n) => format!("{n} comp"),
                    };
                    egui::ComboBox::from_id_salt("zapline_n_remove")
                        .selected_text(cur_lbl)
                        .width(74.0)
                        .show_ui(ui, |ui| {
                            const OPTS: &[Option<usize>] = &[None, Some(1), Some(2), Some(3), Some(4), Some(6)];
                            for &opt in OPTS {
                                let txt = match opt {
                                    None    => "Auto (spectral)".to_string(),
                                    Some(n) => format!("{n} comp"),
                                };
                                if ui.selectable_label(zapline.n_remove == opt, txt).clicked()
                                    && zapline.n_remove != opt
                                {
                                    res.set_zapline = Some(ZapLineSettings {
                                        enabled:  true,
                                        line_hz:  zapline.line_hz,
                                        adaptive: zapline.adaptive,
                                        n_remove: opt,
                                    });
                                }
                            }
                        });
                    ui.faint_label("Remove");
                });
            });

            // Spectral diagnostics from the finished ZapLine-plus pass.
            if let Some((max_comp, n_chunks, det_hz, snr_before, snr_after)) = zapline.report_summary {
                ui.add_space(2.0);
                let chunk_str = if n_chunks == 1 { "1 chunk".to_string() } else { format!("{n_chunks} chunks") };
                if max_comp > 0 {
                    let delta = snr_after - snr_before;
                    ui.label(
                        egui::RichText::new(format!(
                            "{det_hz:.1} Hz: {snr_before:+.1} → {snr_after:+.1} dB ({delta:+.1} dB) · {max_comp} comp · {chunk_str}"
                        ))
                        .small()
                        .color(theme::text_muted()),
                    );
                } else {
                    ui.label(
                        egui::RichText::new(format!(
                            "No {:.0} Hz line peak detected ({snr_before:+.1} dB) — signal unchanged",
                            zapline.line_hz
                        ))
                        .small()
                        .color(theme::text_faint()),
                    );
                }

                // Alternate-mains mismatch warning (e.g. BIDS declared 50 Hz on a 60 Hz recording).
                if let Some((alt_hz, alt_snr)) = zapline.alt_mains {
                    if alt_snr > 3.0 && alt_snr > snr_before + 2.0 {
                        ui.add_space(3.0);
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new(format!(
                                    "{} Stronger {alt_hz:.0} Hz peak ({alt_snr:+.1} dB)",
                                    icon::WARNING
                                ))
                                .small()
                                .color(theme::warn()),
                            );
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui.small_button(format!("Switch to {alt_hz:.0} Hz")).clicked() {
                                    *bufs.mains = alt_hz;
                                    res.set_zapline = Some(ZapLineSettings {
                                        enabled:  true,
                                        line_hz:  alt_hz,
                                        adaptive: zapline.adaptive,
                                        n_remove: zapline.n_remove,
                                    });
                                }
                            });
                        });
                    }
                }
            }

            // Redundant IIR Notch overlap warning.
            let has_overlap_notch = rows.iter().any(|r| {
                r.enabled && matches!(r.kind, FilterKind::Notch { freq_hz, .. } if (freq_hz - zapline.line_hz).abs() <= 2.0)
            });
            if has_overlap_notch {
                ui.add_space(3.0);
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new(format!(
                            "{} Notch at {:.0} Hz overlaps ZapLine",
                            icon::WARNING, zapline.line_hz
                        ))
                        .small()
                        .color(theme::warn()),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("Disable notch").clicked() {
                            res.disable_overlapping_notches = Some(zapline.line_hz);
                        }
                    });
                });
            }
        });
    }
    ui.add_space(theme::space::SM);

    let mains_val = *bufs.mains;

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
    if let Some(kind) = add_filter_buttons(ui, mains_val, nyquist) {
        res.add = Some(kind);
    }
    ui.add_space(theme::space::SM);

    // ── Live Bode magnitude response of the active cascade ────────────────────
    if sfreq > 0.0 && rows.iter().any(|r| r.enabled) {
        let chain = FilterChain::design(&specs, sfreq as f32);
        if !chain.is_empty() {
            draw_bode_response(ui, &chain, &specs, sfreq, info.is_live);
            ui.add_space(theme::space::SM);
        }
    }

    egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
        if rows.is_empty() {
            let msg = if zapline.enabled {
                "No IIR filters — ZapLine-plus line-noise cleaning is active."
            } else {
                "No filters — the raw signal is shown and exported. Add a filter to shape the signal."
            };
            ui.muted_label(msg);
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

/// The default-parameterised filter kind each add button creates, clamped safely
/// below `nyquist` and using the document's `mains_hz` for Notch.
fn default_kind(i: usize, mains_hz: f64, nyquist: f64) -> FilterKind {
    let hi_cap = if nyquist > 0.5 { (nyquist * 0.8).max(0.5) } else { 40.0 };
    let notch_cap = if nyquist > 1.0 { (nyquist * 0.95).max(1.0) } else { mains_hz };
    match i {
        0 => FilterKind::HighPass { cutoff_hz: 1.0_f64.min(hi_cap * 0.5), order: 2 },
        1 => FilterKind::LowPass  { cutoff_hz: 40.0_f64.min(hi_cap), order: 2 },
        2 => {
            let hi = 40.0_f64.min(hi_cap);
            let lo = 1.0_f64.min(hi * 0.5);
            FilterKind::BandPass { low_hz: lo, high_hz: hi, order: 2 }
        }
        _ => FilterKind::Notch { freq_hz: mains_hz.min(notch_cap), q: 30.0 },
    }
}

/// The four filter types as a row of response-curve buttons; returns the kind to
/// add when one is clicked.
fn add_filter_buttons(ui: &mut egui::Ui, mains_hz: f64, nyquist: f64) -> Option<FilterKind> {
    const ITEMS: [(&str, &str); 4] = [
        ("HP",    "High-pass"),
        ("LP",    "Low-pass"),
        ("BP",    "Band-pass"),
        ("Notch", "Notch (mains)"),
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
                chosen = Some(default_kind(i, mains_hz, nyquist));
            }
        }
    });
    chosen
}

/// Live Bode magnitude plot (`dB` vs log `Hz`) of the compiled filter cascade,
/// plus a technical readout of zero-phase vs causal mode and settling margin.
pub(crate) fn draw_bode_response(
    ui:      &mut egui::Ui,
    chain:   &FilterChain,
    specs:   &[FilterSpec],
    sfreq:   f64,
    is_live: bool,
) {
    let nyq = (sfreq * 0.5).max(1.0);
    let has_sub_02 = specs.iter().filter(|s| s.enabled).any(|s| match s.kind {
        FilterKind::HighPass { cutoff_hz, .. } | FilterKind::LowPass { cutoff_hz, .. } => cutoff_hz < 0.2,
        FilterKind::BandPass { low_hz, .. } => low_hz < 0.2,
        FilterKind::Notch { freq_hz, .. } => freq_hz < 0.2,
    });
    let f_min = if has_sub_02 { 0.05_f64 } else { 0.1_f64 }.min(nyq * 0.1);
    let f_max = nyq;
    let ln_min = f_min.ln();
    let ln_span = (f_max / f_min).ln().max(1e-6);

    const DB_TOP: f64 = 3.0;
    const DB_BOT: f64 = -40.0;
    const DB_SPAN: f64 = DB_TOP - DB_BOT;

    theme::card(ui, |ui| {
        let w = ui.available_width().max(120.0);
        let h = 92.0;
        let (rect, resp) = ui.allocate_exact_size(egui::vec2(w, h), egui::Sense::hover());
        let p = ui.painter();

        // Inner plot area with space for Y dB labels (left) and X Hz labels (bottom).
        let plot = egui::Rect::from_min_max(
            egui::pos2(rect.left() + 26.0, rect.top() + 4.0),
            egui::pos2(rect.right() - 6.0, rect.bottom() - 14.0),
        );
        let x_of = |f: f64| -> f32 {
            let t = ((f.clamp(f_min, f_max).ln() - ln_min) / ln_span) as f32;
            plot.left() + t * plot.width()
        };
        let y_of = |db: f64| -> f32 {
            let t = ((DB_TOP - db.clamp(DB_BOT, DB_TOP)) / DB_SPAN) as f32;
            plot.top() + t * plot.height()
        };

        // Horizontal gridlines: 0 dB, -20 dB, -40 dB + cutoff reference (-6 dB zero-phase / -3 dB causal).
        let ref_db = if is_live { -3.0 } else { -6.0 };
        for (db, lbl) in [(0.0, "0"), (-20.0, "-20"), (-40.0, "-40")] {
            let y = y_of(db);
            p.line_segment(
                [egui::pos2(plot.left(), y), egui::pos2(plot.right(), y)],
                egui::Stroke::new(1.0, theme::border()),
            );
            p.text(
                egui::pos2(plot.left() - 3.0, y),
                egui::Align2::RIGHT_CENTER,
                lbl,
                egui::FontId::monospace(9.0),
                theme::text_faint(),
            );
        }
        // Subtle dashed reference line at -6 dB (zero-phase) or -3 dB (causal).
        let y_ref = y_of(ref_db);
        let mut dx = plot.left();
        while dx < plot.right() {
            let x2 = (dx + 4.0).min(plot.right());
            p.line_segment(
                [egui::pos2(dx, y_ref), egui::pos2(x2, y_ref)],
                egui::Stroke::new(1.0, theme::accent().gamma_multiply(0.35)),
            );
            dx += 8.0;
        }

        // Vertical decade gridlines (0.1, 1, 10, 100 Hz).
        for &(f, lbl) in &[(0.1, "0.1"), (1.0, "1"), (10.0, "10"), (100.0, "100")] {
            if f >= f_min * 0.99 && f <= f_max * 1.01 {
                let x = x_of(f);
                p.line_segment(
                    [egui::pos2(x, plot.top()), egui::pos2(x, plot.bottom())],
                    egui::Stroke::new(1.0, theme::border()),
                );
                // Avoid colliding with the right-aligned "Hz" unit label when Nyquist ≈ 100 Hz.
                if x < plot.right() - 18.0 {
                    p.text(
                        egui::pos2(x, plot.bottom() + 2.0),
                        egui::Align2::CENTER_TOP,
                        lbl,
                        egui::FontId::monospace(9.0),
                        theme::text_faint(),
                    );
                }
            }
        }
        p.text(
            egui::pos2(plot.right(), plot.bottom() + 2.0),
            egui::Align2::RIGHT_TOP,
            if (f_max - 100.0).abs() < 1.0 { "100 Hz" } else { "Hz" },
            egui::FontId::monospace(9.0),
            theme::text_faint(),
        );

        // Evaluate magnitude response at 128 log-spaced frequencies.
        const N_PTS: usize = 128;
        let eval_mag = |f: f64| -> f64 {
            let (re, im) = chain.frequency_response(f, sfreq);
            if is_live { re.hypot(im) } else { re * re + im * im }
        };
        let mut pts = Vec::with_capacity(N_PTS);
        for i in 0..N_PTS {
            let t = i as f64 / (N_PTS - 1) as f64;
            let f = f_min * (f_max / f_min).powf(t);
            let mag = eval_mag(f).max(1e-4);
            let db = 20.0 * mag.log10();
            pts.push(egui::pos2(x_of(f), y_of(db)));
        }
        p.add(egui::Shape::line(pts, egui::Stroke::new(1.75, theme::accent())));

        // Interactive hover crosshair + exact frequency / dB readout.
        if let Some(pos) = resp.hover_pos() {
            if plot.contains(pos) {
                let t = ((pos.x - plot.left()) / plot.width().max(1.0)).clamp(0.0, 1.0) as f64;
                let f = f_min * (f_max / f_min).powf(t);
                let mag = eval_mag(f);
                let db = 20.0 * mag.max(1e-6).log10();
                let cy = y_of(db);
                p.line_segment(
                    [egui::pos2(pos.x, plot.top()), egui::pos2(pos.x, plot.bottom())],
                    egui::Stroke::new(1.0, theme::text_faint()),
                );
                p.circle_filled(egui::pos2(pos.x, cy), 3.0, theme::accent());
                resp.on_hover_text(format!("{f:.2} Hz → {db:+.1} dB ({:.1}%)", mag * 100.0));
            }
        }
    });

    // Technical summary line directly beneath the Bode plot.
    ui.add_space(2.0);
    let summary = if is_live {
        format!("Causal (online) · -3 dB at cut-off · {} biquads", chain.section_count())
    } else {
        let warmup_s = chain.warmup_samples() as f64 / sfreq.max(1.0);
        format!("Zero-phase (filtfilt) · -6 dB at cut-off · eff. 2× order · warmup {warmup_s:.1}s")
    };
    ui.faint_label(summary);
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
            commit |= theme::tick_slider_log(ui, "Cut-off", &mut *bufs.cutoff, 0.01..=nyq, " Hz");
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
            commit |= theme::tick_slider_log(ui, "Low",  &mut *bufs.low,  0.01..=nyq, " Hz");
            commit |= theme::tick_slider_log(ui, "High", &mut *bufs.high, 0.01..=nyq, " Hz");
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
            commit |= theme::tick_slider_log(ui, "Freq", &mut *bufs.freq, 0.01..=nyq, " Hz");
            commit |= theme::tick_slider_log(ui, "Q",    &mut *bufs.q,    0.5..=100.0, "");
            if commit {
                res.set_kind = Some((idx, FilterKind::Notch {
                    freq_hz: *bufs.freq, q: *bufs.q,
                }));
            }
        }
    }

    // Action row: Delete filter (+ Harmonics for Notch).
    ui.add_space(theme::space::XS);
    ui.horizontal(|ui| {
        if ui.button(egui::RichText::new(format!("{}  Delete filter", icon::TRASH))
            .color(theme::error())).clicked()
        {
            res.delete = Some(idx);
        }
        if matches!(row.kind, FilterKind::Notch { .. }) {
            let f0 = *bufs.freq;
            let can_harm = f0 > 0.0 && f0 * 2.0 < nyquist * 0.95;
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.add_enabled(can_harm, egui::Button::new(format!("{}  Harmonics", icon::PLUS)))
                    .on_hover_text("Add mains harmonics (2f₀, 3f₀, … below Nyquist) matching MNE notch_filter")
                    .clicked()
                {
                    res.add_harmonics = Some((f0, *bufs.q));
                }
            });
        }
    });
}
