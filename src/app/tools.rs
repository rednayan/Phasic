//! The right tools panel and the edit actions it returns.
//!
//! One concern, in two halves that only make sense together. `show_tools_panel` renders
//! whichever tool sections the toolbar has enabled; each section reports what the user did
//! as a plain `*Result` value, and the `apply_*_actions` methods below turn those into
//! `Edits` on the focused document. The panel decides nothing itself — which is what keeps
//! the document borrows out of the render closures.
//!
//! The `sync_*_buffers` methods are the other direction: the panel's widgets need owned
//! editor buffers (`crop_start_buf`, `filter_low_buf`, the annotation fields …) living on
//! `App`, and these reseed them when the underlying document changes out from under the
//! panel — without fighting a drag in progress.
//!
//! The `App` methods live in an `impl` block here rather than in `app.rs`; `App`'s fields
//! are private to the parent module, which a child module can still see.

use super::{App, BadChanData};
use crate::data::PlotCache;
use std::sync::Arc;
use eframe::egui;

impl App {
    // ── Right tools panel (File info / Crop / Annotations) ────────────────────
    /// Render the right tools panel with whichever tool sections the toolbar has
    /// turned on.  Snapshots all needed data into owned locals first, so the
    /// document borrows are released before the editor buffers (other `self`
    /// fields) are borrowed mutably for the panel call.
    pub(super) fn show_tools_panel(&mut self, ctx: &egui::Context) {
        let has_file = self.focused_doc().is_some_and(|d| d.info.is_some());
        let ann_ready = self
            .focused_doc()
            .is_some_and(|d| d.annotations_done && d.info.is_some());

        let show_info = self.show_info && has_file;
        let show_crops = self.show_crops && has_file;
        let show_filters = self.show_filters && has_file;
        let show_montage = self.show_montage && has_file;
        let show_badchannels = self.show_badchannels && has_file;
        let show_asr = self.show_asr && has_file;
        let show_preprocess = self.show_preprocess && has_file;
        let show_ann = self.show_annotations && ann_ready;
        if !(show_info || show_crops || show_filters || show_montage || show_badchannels || show_asr || show_preprocess || show_ann)
        {
            return;
        }
        // Hidden by its ✕: keep the `show_*` selections but don't render the
        // panel.  A processing-step click in the left inspector re-opens it.
        if self.tools_panel_collapsed {
            return;
        }

        // Reseed editor buffers when the selection changed (no-ops otherwise).
        if show_crops {
            self.sync_crop_buffers();
        }
        if show_filters {
            self.sync_filter_buffers();
        }
        if show_preprocess {
            self.sync_preprocess_buffers();
        }
        if show_ann {
            self.sync_ann_buffers();
        }

        // ── Owned snapshots (release &self borrows) ───────────────────────────
        let info: Option<crate::ui::FileInfo> = self.focused_doc().and_then(|d| d.info.clone());
        let info_cache: Option<Arc<PlotCache>> = {
            let view_cache = self.focused_view().and_then(|v| v.cache.clone());
            self.focused_doc()
                .and_then(|d| d.overview.clone())
                .or(view_cache)
        };
        let info_meta: Vec<crate::signal::ChannelMeta> = self.focused_doc()
            .map(|d| {
                let names: Vec<String> = info_cache.as_deref()
                    .map(|c| c.channel_names.clone())
                    .or_else(|| d.source.as_ref().map(|s| s.channel_names().to_vec()))
                    .unwrap_or_default();
                d.source_meta(&names)
            })
            .unwrap_or_default();
        // Prefer the focused plot view's cache, but fall back to the focused
        // document's overview / source: a viewport-less pane (ICA, ASR, spectrum…)
        // has no view cache, and a 0-length `duration` would invert the tools
        // panel's duration-bounded ranges (e.g. ASR's `calib_len.clamp(5.0, dur)`).
        let duration = self
            .focused_view()
            .and_then(|v| v.cache.as_deref())
            .map(|c| c.duration_s)
            .or_else(|| self.focused_doc().and_then(|d| {
                d.overview.as_ref().map(|c| c.duration_s)
                    .or_else(|| d.source.as_ref().map(|s| s.duration_s()))
            }))
            .unwrap_or(0.0);

        let (crop_owned, crop_selected) = self
            .focused_doc()
            .map(|doc| {
                let rows: Vec<(u64, f64, f64, String)> = doc
                    .edits
                    .crops
                    .iter()
                    .map(|c| (c.id, c.start_s, c.end_s, c.name.clone()))
                    .collect();
                (rows, doc.crop_selected)
            })
            .unwrap_or_default();

        let (ann_owned, ann_selected) = self
            .focused_doc()
            .map(|doc| {
                let rows: Vec<(u64, f64, f64, String)> = doc
                    .edits
                    .annotations
                    .iter()
                    .map(|a| (a.id, a.onset_s, a.duration_s, a.text.clone()))
                    .collect();
                (rows, doc.selected)
            })
            .unwrap_or_default();

        let filter_rows: Vec<crate::ui::filters::FilterRow> = self
            .focused_doc()
            .map(|d| {
                d.edits
                    .filters
                    .iter()
                    .map(|f| crate::ui::filters::FilterRow {
                        enabled: f.enabled,
                        kind: f.kind,
                    })
                    .collect()
            })
            .unwrap_or_default();
        let filter_selected = self.filter_selected.filter(|&i| i < filter_rows.len());
        let filter_info = self
            .focused_doc()
            .map(|d| {
                let nyquist = d.source.as_ref().map_or(0.0, |s| s.sfreq() as f64 * 0.5);
                let (eeg_count, exg_count, total_count) = d.source.as_ref().map_or((0, 0, 0), |s| {
                    let meta = d.source_meta(s.channel_names());
                    let eeg = meta.iter().filter(|m| m.kind == crate::signal::ChannelKind::Eeg).count();
                    let exg = meta.iter().filter(|m| m.kind.is_electrophys()).count();
                    (eeg, exg, meta.len())
                });
                crate::ui::filters::FilterPanelInfo {
                    nyquist,
                    is_live: d.is_live(),
                    scope: d.edits.filter_scope,
                    eeg_count,
                    exg_count,
                    total_count,
                }
            })
            .unwrap_or_default();

        // Montage snapshot: the active spec + the *source* channel names its
        // references index into (not the cache's, which may be montage names).
        let montage_spec: Option<crate::montage::MontageSpec> =
            self.focused_doc().and_then(|d| d.edits.montage.clone());
        let montage_names: Vec<String> = self
            .focused_doc()
            .and_then(|d| d.source.as_ref().map(|s| s.channel_names().to_vec()))
            .unwrap_or_default();
        let montage_csd_positioned: usize = self
            .focused_doc()
            .map(|d| d.csd_positioned_count())
            .unwrap_or(0);
        let montage_channel_is_eeg: Vec<bool> = self
            .focused_doc()
            .map(|d| d.car_ref_mask(&montage_names))
            .unwrap_or_default();
        let montage_eeg_count: usize = montage_channel_is_eeg.iter().filter(|&&b| b).count();

        // Bad-channel snapshot: the cached detection metrics (Arc-cloned so it
        // outlives the render borrow) + the source indices currently flagged bad.
        let badchan_data: Option<Arc<BadChanData>> =
            self.focused_doc().and_then(|d| d.badchan.value.clone());
        let bad_channels: Vec<usize> = self
            .focused_doc()
            .and_then(|d| d.edits.interp.as_ref().map(|s| s.bad.clone()))
            .unwrap_or_default();
        let badchan_positions_ok: Vec<bool> = self
            .focused_doc()
            .map(|d| {
                crate::interp::positions_for(&montage_names, d.electrodes.as_deref())
                    .into_iter().map(|p| p.is_some()).collect()
            })
            .unwrap_or_default();
        let badchan_is_eeg: Vec<bool> = self
            .focused_doc()
            .map(|d| d.eeg_mask(&montage_names))
            .unwrap_or_default();

        // ASR + ZapLine snapshot: committed specs + decoupled active/computing state + reports.
        let asr_spec = self.focused_doc().map(|d| d.edits.asr.unwrap_or_default()).unwrap_or_default();
        let zap_spec = self.focused_doc().map(|d| d.edits.zapline.unwrap_or_default()).unwrap_or_default();
        let (
            asr_computing,
            asr_active,
            asr_progress_pct,
            asr_report,
            asr_good_eeg,
            asr_bad_excl,
            zap_computing,
            zap_eeg_count,
            zap_report_summary,
            zap_alt_mains,
            is_live,
        ) = self
            .focused_doc()
            .map(|d| {
                let all_eeg = d.source.as_ref()
                    .map(|s| d.eeg_channel_indices(s.channel_names()))
                    .unwrap_or_default();
                let bad_slice: &[usize] = d.edits.interp.as_ref()
                    .map(|s| s.bad.as_slice()).unwrap_or(&[]);
                let good_n = all_eeg.iter().filter(|i| !bad_slice.contains(i)).count();
                let bad_excl = all_eeg.len().saturating_sub(good_n);
                let summary = d.zapline_report.as_ref().map(|r| {
                    let max_comp = r.removed_components.iter().copied().max().unwrap_or(0);
                    (max_comp, r.n_chunks, r.detected_hz, r.snr_before_db, r.snr_after_db)
                });
                let alt = d.zapline_report.as_ref().and_then(|r| r.alt_mains);
                let asr_busy = d.asr_rx.is_some() && d.asr_for.is_some();
                let asr_act  = d.asr_source.is_some() && d.asr_for.is_some();
                let zap_busy = d.asr_rx.is_some() && d.zapline_for.is_some();
                let pct = d.asr_progress.load(std::sync::atomic::Ordering::Relaxed);
                (
                    asr_busy, asr_act, pct, d.asr_report.clone(), good_n, bad_excl,
                    zap_busy, good_n, summary, alt, d.is_live(),
                )
            })
            .unwrap_or((false, false, 0, None, 0, 0, false, 0, None, None, false));

        // Preprocess snapshot: source rate + committed detrend/resample/normalize settings.
        let (pp_source_hz, pp_spec) = self
            .focused_doc()
            .map(|d| {
                let hz = d.source.as_ref().map_or(0.0, |s| s.sfreq() as f64);
                (hz, d.edits.preprocess)
            })
            .unwrap_or((0.0, super::edits::Preprocess::default()));

        let crop_rows: Vec<crate::ui::crop::CropRow> = crop_owned
            .iter()
            .map(|(id, s, e, name)| crate::ui::crop::CropRow {
                id: *id,
                start_s: *s,
                end_s: *e,
                name,
            })
            .collect();
        let ann_rows: Vec<crate::ui::annotations::AnnRow> = ann_owned
            .iter()
            .map(|(id, onset, dur, text)| crate::ui::annotations::AnnRow {
                id: *id,
                onset_s: *onset,
                duration_s: *dur,
                text,
            })
            .collect();

        // ── Render (borrow only the buffer fields + fold state) ───────────────
        let per_region = self.export_per_region;
        let ann_class_filter_owned: Option<String> = self.active_ann_class_filter().map(|s| s.to_string());
        let ann_annotate_mode = self.plot_mode == crate::ui::PlotMode::Annotate;
        let ann_preset = self.ann_preset;
        let ann_stamp_dur = self.ann_stamp_dur;
        let ann_auto_advance = self.ann_auto_advance;
        let res = {
            let Self {
                tool_sections,
                crop_name_buf,
                crop_start_buf,
                crop_end_buf,
                filter_cutoff_buf,
                filter_low_buf,
                filter_high_buf,
                filter_freq_buf,
                filter_q_buf,
                filter_order_buf,
                mains_hz,
                montage_pair_a,
                montage_pair_b,
                montage_ref_filter,
                badchan_filter,
                badchan_flagged_only,
                asr_cutoff_buf,
                asr_calib_len_buf,
                asr_calib_start_buf,
                asr_calib_auto_buf,
                preprocess_rate_buf,
                ann_onset_buf,
                ann_label_buf,
                ann_duration_buf,
                ann_active_label,
                ann_search,
                ann_rename_buf,
                ..
            } = self;
            crate::ui::tools_panel::show(
                ctx,
                crate::ui::tools_panel::PanelInput {
                    show_info,
                    info: info.as_ref(),
                    info_cache: info_cache.as_deref(),
                    info_meta: &info_meta,
                    show_crops,
                    crop_rows: &crop_rows,
                    crop_selected,
                    crop_per_region: per_region,
                    duration,
                    show_filters,
                    filter_rows: &filter_rows,
                    filter_selected,
                    filter_info,
                    zapline: crate::ui::filters::ZapLineView {
                        enabled:        zap_spec.enabled,
                        line_hz:        zap_spec.line_hz,
                        adaptive:       zap_spec.adaptive,
                        n_remove:       zap_spec.n_remove,
                        eeg_count:      zap_eeg_count,
                        computing:      zap_computing,
                        report_summary: zap_report_summary,
                        alt_mains:      zap_alt_mains,
                        is_live,
                    },
                    show_montage,
                    montage: crate::ui::montage::MontageView {
                        spec: montage_spec.as_ref(),
                        channel_names: &montage_names,
                        csd_positioned: montage_csd_positioned,
                        eeg_count: montage_eeg_count,
                        channel_is_eeg: &montage_channel_is_eeg,
                    },
                    show_badchannels,
                    badchannels: crate::ui::badchannels::BadChannelsView {
                        metrics: badchan_data.as_deref().map(|d| d.metrics.as_slice()),
                        bad: &bad_channels,
                        channel_names: &montage_names,
                        positions_available: &badchan_positions_ok,
                        channel_is_eeg: &badchan_is_eeg,
                    },
                    show_asr,
                    asr: crate::ui::asr::AsrView {
                        enabled:       asr_spec.enabled,
                        cutoff:        asr_spec.cutoff,
                        calib_len_s:   asr_spec.calib_len_s,
                        calib_start_s: asr_spec.calib_start_s,
                        metric:        asr_spec.metric,
                        duration_s:    duration,
                        eeg_count:     asr_good_eeg,
                        bad_excluded:  asr_bad_excl,
                        is_live,
                        computing:     asr_computing,
                        progress_pct:  asr_progress_pct,
                        active:        asr_active,
                        report:        asr_report,
                    },
                    show_preprocess,
                    preprocess: crate::ui::preprocess::PreprocessView {
                        source_hz:       pp_source_hz,
                        detrend:         pp_spec.detrend,
                        detrend_scope:   pp_spec.detrend_scope,
                        resample_hz:     pp_spec.resample_hz,
                        normalize:       pp_spec.normalize,
                        normalize_scope: pp_spec.normalize_scope,
                        normalize_clamp: pp_spec.normalize_clamp,
                    },
                    show_annotations: show_ann,
                    ann_rows: &ann_rows,
                    ann_selected,
                    ann_view: crate::ui::annotations::AnnView {
                        duration,
                        annotate_mode: ann_annotate_mode,
                        preset:        ann_preset,
                        stamp_dur:     ann_stamp_dur,
                        auto_advance:  ann_auto_advance,
                        class_filter:  ann_class_filter_owned.as_deref(),
                    },
                },
                tool_sections,
                crate::ui::tools_panel::Buffers {
                    crop: crate::ui::crop::CropBuffers {
                        name: crop_name_buf,
                        start: crop_start_buf,
                        end: crop_end_buf,
                    },
                    filter: crate::ui::filters::FilterBuffers {
                        cutoff: filter_cutoff_buf,
                        low: filter_low_buf,
                        high: filter_high_buf,
                        freq: filter_freq_buf,
                        q: filter_q_buf,
                        order: filter_order_buf,
                        mains: mains_hz,
                    },
                    montage: crate::ui::montage::MontageBuffers {
                        pair_a: montage_pair_a,
                        pair_b: montage_pair_b,
                        ref_filter: montage_ref_filter,
                    },
                    badchannels: crate::ui::badchannels::BadChannelsBuffers {
                        filter: badchan_filter,
                        flagged_only: badchan_flagged_only,
                    },
                    asr: crate::ui::asr::AsrBuffers {
                        cutoff:      asr_cutoff_buf,
                        calib_len:   asr_calib_len_buf,
                        calib_start: asr_calib_start_buf,
                        calib_auto:  asr_calib_auto_buf,
                    },
                    preprocess: crate::ui::preprocess::PreprocessBuffers {
                        rate: preprocess_rate_buf,
                    },
                    ann: crate::ui::annotations::EditBuffers {
                        onset:        ann_onset_buf,
                        label:        ann_label_buf,
                        duration:     ann_duration_buf,
                        active_label: ann_active_label,
                        search:       ann_search,
                        rename_buf:   ann_rename_buf,
                    },
                },
            )
        };

        // ── Apply emitted actions (default results are no-ops) ────────────────
        self.apply_crop_actions(res.crop, duration);
        self.apply_filter_actions(res.filter);
        self.apply_montage_actions(res.montage);
        self.apply_badchannels_actions(res.badchannels);
        self.apply_asr_actions(res.asr);
        self.apply_preprocess_actions(res.preprocess);
        self.apply_annotation_actions(res.ann, duration);
        if res.close_panel {
            self.tools_panel_collapsed = true;
        }
    }

    /// Reseed the resample rate buffer when the focused document or committed
    /// resample target changes (e.g. Undo/Redo or tab switch), without clobbering
    /// an active drag.
    fn sync_preprocess_buffers(&mut self) {
        let cur = self.focused_doc().map(|d| (d.id, d.edits.preprocess.resample_hz));
        if cur == self.preprocess_buf_for {
            return;
        }
        self.preprocess_buf_for = cur;
        if let Some((_, Some(hz))) = cur {
            self.preprocess_rate_buf = hz as f64;
        }
    }

    /// Apply the preprocess section's actions to the focused document (undoable).
    /// These only affect the exported file, so no re-decode is triggered.
    fn apply_preprocess_actions(&mut self, res: crate::ui::preprocess::PreprocessResult) {
        let mut synced_rate: Option<(super::DocId, Option<f32>)> = None;
        if let Some(doc) = self.focused_doc_mut() {
            if let Some(mode) = res.set_detrend {
                if doc.edits.preprocess.detrend != mode {
                    doc.commit(|e| e.set_detrend(mode));
                }
            }
            if let Some(scope) = res.set_detrend_scope {
                if doc.edits.preprocess.detrend_scope != scope {
                    doc.commit(|e| e.set_detrend_scope(scope));
                }
            }
            if let Some(hz) = res.set_resample {
                if doc.edits.preprocess.resample_hz != hz {
                    let id = doc.id;
                    doc.commit(|e| e.set_resample(hz));
                    synced_rate = Some((id, hz));
                }
            }
            if let Some(on) = res.set_normalize {
                if doc.edits.preprocess.normalize != on {
                    doc.commit(|e| e.set_normalize(on));
                }
            }
            if let Some(scope) = res.set_normalize_scope {
                if doc.edits.preprocess.normalize_scope != scope {
                    doc.commit(|e| e.set_normalize_scope(scope));
                }
            }
            if let Some(clamp) = res.set_normalize_clamp {
                if doc.edits.preprocess.normalize_clamp != clamp {
                    doc.commit(|e| e.set_normalize_clamp(clamp));
                }
            }
        }
        if let Some(sr) = synced_rate {
            self.preprocess_buf_for = Some(sr);
        }
        if res.export {
            self.request_export();
        }
    }

    /// Apply the montage section's change to the focused document (undoable).  The
    /// committed `edits.montage` change is picked up by `sync_processing` next
    /// frame, which re-decodes through the new montage.
    fn apply_montage_actions(&mut self, res: crate::ui::montage::MontageResult) {
        if let Some(new) = res.set {
            if let Some(doc) = self.focused_doc_mut() {
                if doc.edits.montage != new {
                    doc.commit(|e| e.montage = new);
                }
            }
        }
    }

    /// Apply the bad-channel section's chosen set to the focused document
    /// (undoable).  The committed `edits.interp` change is folded into the decode
    /// plan by `sync_processing` next frame (spline-interpolating the flagged
    /// channels).  Commits only on a real change so it doesn't spam undo history.
    fn apply_badchannels_actions(&mut self, res: crate::ui::badchannels::BadChannelsResult) {
        let Some(mut bad) = res.set else { return };
        bad.sort_unstable();
        bad.dedup();
        if let Some(doc) = self.focused_doc_mut() {
            let cur = doc.edits.interp.as_ref().map(|s| s.bad.clone()).unwrap_or_default();
            if cur != bad {
                doc.commit(|e| e.set_bad_channels(bad));
            }
        }
    }

    /// Apply the ASR section's actions (enable + cutoff) to the focused document as
    /// an undoable commit; the background pass then (re)builds off the new spec.
    fn apply_asr_actions(&mut self, res: crate::ui::asr::AsrResult) {
        let Some(s) = res.set else { return };
        let next = crate::app::edits::AsrSpec {
            enabled:       s.enabled,
            cutoff:        s.cutoff,
            calib_len_s:   s.calib_len_s,
            calib_start_s: s.calib_start_s,
            metric:        s.metric,
        };
        if let Some(doc) = self.focused_doc_mut() {
            if doc.edits.asr != Some(next) {
                doc.commit(|e| e.set_asr(next));
            }
        }
    }

    /// Reseed the crop editor buffers whenever the focused document, selected region,
    /// or its committed bounds/name change (e.g. tab switch or Undo/Redo).
    fn sync_crop_buffers(&mut self) {
        let cur = self.focused_doc().and_then(|d| {
            let id = d.crop_selected?;
            d.edits.crops.iter().find(|c| c.id == id).map(|c| {
                (d.id, id, c.start_s.to_bits(), c.end_s.to_bits(), c.name.clone())
            })
        });
        if cur == self.crop_buf_for {
            return;
        }
        self.crop_buf_for = cur.clone();
        if let Some((_, _, sb, eb, name)) = cur {
            self.crop_start_buf = f64::from_bits(sb);
            self.crop_end_buf = f64::from_bits(eb);
            self.crop_name_buf = name;
        }
    }

    /// Apply the crop window's actions to the focused document (all undoable).
    fn apply_crop_actions(&mut self, res: crate::ui::crop::CropResult, duration: f64) {
        // Export-mode preference is app state, not a document edit.
        if let Some(pr) = res.set_per_region {
            self.export_per_region = pr;
        }
        let Some((doc, view)) = self.focused_doc_view_mut() else {
            return;
        };
        if res.add {
            // New region spanning the current view.
            let (a, b) = (view.view_x0, view.view_x0 + view.view_width);
            let mut new_id = None;
            doc.commit(|e| new_id = e.add_crop(a, b, duration, "crop".to_string()));
            if new_id.is_some() {
                doc.crop_selected = new_id;
            }
        }
        if let Some(id) = res.select {
            doc.crop_selected = Some(id);
        }
        let mut resync_bounds: Option<(f64, f64)> = None;
        if let Some((id, s)) = res.set_start {
            if doc.edits.crops.iter().any(|c| c.id == id && c.start_s != s) {
                doc.commit(|e| e.set_crop_start(id, s, duration));
            }
            if let Some(c) = doc.edits.crops.iter().find(|c| c.id == id) {
                resync_bounds = Some((c.start_s, c.end_s));
            }
        }
        if let Some((id, e2)) = res.set_end {
            if doc.edits.crops.iter().any(|c| c.id == id && c.end_s != e2) {
                doc.commit(|e| e.set_crop_end(id, e2, duration));
            }
            if let Some(c) = doc.edits.crops.iter().find(|c| c.id == id) {
                resync_bounds = Some((c.start_s, c.end_s));
            }
        }
        if let Some((id, name)) = res.set_name {
            if doc.edits.crops.iter().any(|c| c.id == id && c.name != name) {
                doc.commit(|e| e.set_crop_name(id, name));
            }
        }
        if let Some(id) = res.delete {
            doc.commit(|e| e.delete_crop(id));
            if doc.crop_selected == Some(id) {
                doc.crop_selected = None;
            }
        }
        if let Some(start) = res.jump_to {
            view.view_x0 = start - view.view_width * 0.5;
        }
        if let Some((s, e2)) = resync_bounds {
            self.crop_start_buf = s;
            self.crop_end_buf = e2;
        }
        if res.export {
            self.request_export();
        }
    }

    /// Reseed the filter editor buffers when the focused document, selected filter
    /// index, or committed filter parameters change (e.g. Undo/Redo or tab switch),
    /// without overwriting an active slider drag.
    fn sync_filter_buffers(&mut self) {
        let cur = self.focused_doc().and_then(|d| {
            self.filter_selected
                .and_then(|i| d.edits.filters.get(i).map(|f| (d.id, i, f.kind)))
        });
        if cur == self.filter_buf_for {
            return;
        }
        self.filter_buf_for = cur;
        match cur.map(|(_, _, k)| k) {
            Some(crate::dsp::FilterKind::HighPass { cutoff_hz, order })
            | Some(crate::dsp::FilterKind::LowPass { cutoff_hz, order }) => {
                self.filter_cutoff_buf = cutoff_hz;
                self.filter_order_buf = order;
            }
            Some(crate::dsp::FilterKind::BandPass {
                low_hz,
                high_hz,
                order,
            }) => {
                self.filter_low_buf = low_hz;
                self.filter_high_buf = high_hz;
                self.filter_order_buf = order;
            }
            Some(crate::dsp::FilterKind::Notch { freq_hz, q }) => {
                self.filter_freq_buf = freq_hz;
                self.filter_q_buf = q;
            }
            None => {}
        }
    }

    /// Apply the filters section's actions to the focused document (all undoable).
    /// Each commit changes `edits.filters`, which `poll_background` detects next
    /// frame to rebuild the chain and re-decode.
    fn apply_filter_actions(&mut self, res: crate::ui::filters::FiltersResult) {
        if let Some(i) = res.select {
            self.filter_selected = Some(i);
        }

        let Some(doc) = self.focused_doc_mut() else {
            return;
        };
        let mut new_sel: Option<Option<usize>> = None;
        let mut new_buf_for: Option<(super::DocId, usize, crate::dsp::FilterKind)> = None;

        if let Some(kind) = res.add {
            doc.commit(|e| e.add_filter(kind));
            new_sel = Some(Some(doc.edits.filters.len().saturating_sub(1)));
        }
        if let Some(i) = res.toggle {
            doc.commit(|e| e.toggle_filter(i));
        }
        // Paradigm filter preset on (replace the chain with it) / off (clear the chain).
        if let Some(p) = res.preset {
            let sfreq = doc.source.as_ref().map_or(0.0, |s| s.sfreq() as f64);
            let specs = match p {
                Some((band, m)) if sfreq > 0.0 => crate::dsp::band_preset(band, m, sfreq),
                _ => Vec::new(),
            };
            doc.commit(|e| e.set_filters(specs));
            new_sel = Some(None);
        }
        if let Some((i, kind)) = res.set_kind {
            if doc.edits.filters.get(i).is_some_and(|f| f.kind != kind) {
                let doc_id = doc.id;
                doc.commit(|e| e.set_filter_kind(i, kind));
                new_buf_for = Some((doc_id, i, kind));
            }
        }
        if let Some(i) = res.delete {
            doc.commit(|e| e.delete_filter(i));
            new_sel = Some(None);
        }
        if let Some(scope) = res.set_scope {
            if doc.edits.filter_scope != scope {
                doc.commit(|e| e.set_filter_scope(scope));
            }
        }
        if let Some((f0, q)) = res.add_harmonics {
            let nyq = doc.source.as_ref().map_or(0.0, |s| s.sfreq() as f64 * 0.5);
            let mut to_add = Vec::new();
            for k in 2..=6 {
                let fk = f0 * k as f64;
                if fk >= nyq * 0.95 {
                    break;
                }
                let exists = doc.edits.filters.iter().any(|f| {
                    matches!(f.kind, crate::dsp::FilterKind::Notch { freq_hz, .. } if (freq_hz - fk).abs() < 0.5)
                });
                if !exists {
                    to_add.push(crate::dsp::FilterKind::Notch { freq_hz: fk, q });
                }
            }
            if !to_add.is_empty() {
                doc.commit(|e| {
                    for kind in to_add {
                        e.add_filter(kind);
                    }
                });
            }
        }
        let mut synced_mains: Option<f64> = None;
        if let Some(z) = res.set_zapline {
            let next = crate::app::edits::ZapLineSpec {
                enabled:  z.enabled,
                line_hz:  z.line_hz,
                adaptive: z.adaptive,
                n_remove: z.n_remove,
            };
            if doc.edits.zapline != Some(next) {
                doc.commit(|e| e.set_zapline(next));
            }
            if z.enabled && ((z.line_hz - 50.0).abs() < 1.0 || (z.line_hz - 60.0).abs() < 1.0) {
                synced_mains = Some(z.line_hz);
            }
        }
        if let Some(line_hz) = res.disable_overlapping_notches {
            let indices: Vec<usize> = doc.edits.filters.iter().enumerate()
                .filter_map(|(i, f)| {
                    (f.enabled && matches!(f.kind, crate::dsp::FilterKind::Notch { freq_hz, .. } if (freq_hz - line_hz).abs() <= 2.0))
                        .then_some(i)
                })
                .collect();
            if !indices.is_empty() {
                doc.commit(|e| {
                    for i in indices {
                        e.toggle_filter(i);
                    }
                });
            }
        }
        if let Some(m) = synced_mains {
            self.mains_hz = m;
        }
        if let Some(bf) = new_buf_for {
            self.filter_buf_for = Some(bf);
        }
        if let Some(ns) = new_sel {
            self.filter_selected = ns;
        }
    }

    /// Reseed the editor buffers whenever the focused document, selected annotation,
    /// or its committed onset/duration/label change (prevents cross-tab bleed and
    /// stale values after Undo/Redo).
    fn sync_ann_buffers(&mut self) {
        let cur = self.focused_doc().and_then(|d| {
            let id = d.selected?;
            d.edits.annotations.iter().find(|a| a.id == id).map(|a| {
                (d.id, id, a.onset_s.to_bits(), a.duration_s.to_bits(), a.text.clone())
            })
        });
        if cur == self.ann_buf_for {
            return;
        }
        self.ann_buf_for = cur.clone();
        if let Some((_, _, ob, db, text)) = cur {
            self.ann_onset_buf = f64::from_bits(ob);
            self.ann_duration_buf = f64::from_bits(db);
            self.ann_label_buf = text;
        }
    }

    /// Apply the annotations window's emitted actions to the focused document.
    fn apply_annotation_actions(&mut self, res: crate::ui::annotations::AnnotationsResult, duration: f64) {
        if let Some(preset) = res.set_preset {
            self.ann_preset = preset;
            if let Some(&first) = preset.labels().first() {
                self.ann_active_label = first.to_string();
            }
        }
        if let Some(sd) = res.set_stamp_dur {
            self.ann_stamp_dur = sd;
        }
        if let Some(aa) = res.set_auto_advance {
            self.ann_auto_advance = aa;
        }
        if let Some(cf) = res.set_class_filter {
            let doc_id = self.focused_doc_id();
            self.ann_class_filter = cf.and_then(|c| doc_id.map(|id| (id, c)));
        }

        if res.import_tsv_merge || res.import_tsv_replace {
            if let Some(path) = rfd::FileDialog::new()
                .set_title("Import annotations (BIDS _events.tsv / CSV)")
                .add_filter("Events TSV / CSV", &["tsv", "csv"])
                .add_filter("All files", &["*"])
                .pick_file()
            {
                let imported = crate::io::bids::sidecar::parse_events_file(&path);
                let fname = path.file_name().and_then(|n| n.to_str()).unwrap_or("file");
                if imported.is_empty() {
                    self.notice = Some((format!("No valid events found in {fname}"), std::time::Instant::now()));
                } else if let Some(doc) = self.focused_doc_mut() {
                    let count = imported.len();
                    if res.import_tsv_replace {
                        doc.commit(|e| e.replace_annotations(&imported));
                        doc.selected = None;
                    } else {
                        doc.commit(|e| e.merge_annotations(&imported));
                    }
                    self.notice = Some((format!("Imported {count} markers from {fname}"), std::time::Instant::now()));
                }
            }
        }
        if res.export_tsv {
            if let Some(doc) = self.focused_doc() {
                let anns = doc.edits.annotations_io();
                let stem = doc.file_name.as_deref()
                    .and_then(|n| std::path::Path::new(n).file_stem())
                    .and_then(|s| s.to_str())
                    .unwrap_or("recording");
                if let Some(mut dst) = rfd::FileDialog::new()
                    .set_title("Export annotations as BIDS _events.tsv")
                    .set_file_name(format!("{stem}_events.tsv"))
                    .add_filter("BIDS events TSV", &["tsv"])
                    .save_file()
                {
                    if dst.extension().is_none() {
                        dst.set_extension("tsv");
                    }
                    let tsv = crate::io::bids::sidecar::format_events_tsv(&anns);
                    match std::fs::write(&dst, tsv) {
                        Ok(()) => {
                            let label = dst.file_name().and_then(|n| n.to_str()).unwrap_or("events.tsv");
                            self.notice = Some((format!("Saved {label}"), std::time::Instant::now()));
                        }
                        Err(e) => {
                            self.notice = Some((format!("TSV export failed: {e}"), std::time::Instant::now()));
                        }
                    }
                }
            }
        }

        if let Some((from, to)) = res.rename_class {
            let mut renamed = 0;
            let mut doc_id = None;
            if let Some(doc) = self.focused_doc_mut() {
                doc_id = Some(doc.id);
                doc.commit(|e| renamed = e.rename_annotation_class(&from, &to));
            }
            if renamed > 0 {
                if let Some(id) = doc_id {
                    if self.ann_class_filter.as_ref().is_some_and(|(d, c)| *d == id && c == &from) {
                        self.ann_class_filter = Some((id, to.clone()));
                    }
                }
                self.notice = Some((format!("Renamed {renamed} markers to \"{to}\""), std::time::Instant::now()));
            }
        }
        if let Some(target) = res.delete_class {
            let mut removed = 0;
            let mut doc_id = None;
            if let Some(doc) = self.focused_doc_mut() {
                doc_id = Some(doc.id);
                doc.commit(|e| removed = e.delete_annotation_class(&target));
                if let Some(sel) = doc.selected {
                    if !doc.edits.annotations.iter().any(|a| a.id == sel) {
                        doc.selected = None;
                    }
                }
            }
            if removed > 0 {
                if let Some(id) = doc_id {
                    if self.ann_class_filter.as_ref().is_some_and(|(d, c)| *d == id && c == &target) {
                        self.ann_class_filter = None;
                    }
                }
                self.notice = Some((format!("Deleted {removed} \"{target}\" markers"), std::time::Instant::now()));
            }
        }

        if res.jump_prev {
            self.jump_annotation(-1);
        }
        if res.jump_next {
            self.jump_annotation(1);
        }

        let active_label = {
            let t = self.ann_active_label.trim();
            if t.is_empty() { "marker".to_string() } else { t.to_string() }
        };
        let stamp_dur = self.ann_stamp_dur.seconds();

        let Some((doc, view)) = self.focused_doc_view_mut() else {
            return;
        };

        if res.add {
            let onset = (view.view_x0 + view.view_width * 0.5).clamp(0.0, duration.max(0.0));
            let mut new_id = 0;
            doc.commit(|e| {
                new_id = e.add_annotation_with_duration(onset, stamp_dur, active_label.clone());
            });
            doc.selected = Some(new_id);
        }
        if let Some(id) = res.select {
            doc.selected = Some(id);
        }
        if let Some((id, onset)) = res.set_onset {
            let onset = onset.clamp(0.0, duration.max(0.0));
            if doc
                .edits
                .annotations
                .iter()
                .any(|a| a.id == id && a.onset_s != onset)
            {
                doc.commit(|e| e.set_onset(id, onset));
            }
        }
        if let Some((id, text)) = res.set_text {
            if doc
                .edits
                .annotations
                .iter()
                .any(|a| a.id == id && a.text != text)
            {
                doc.commit(|e| e.set_text(id, text));
            }
        }
        if let Some((id, dur)) = res.set_duration {
            let dur = dur.clamp(0.0, duration.max(0.0));
            if doc
                .edits
                .annotations
                .iter()
                .any(|a| a.id == id && a.duration_s != dur)
            {
                doc.commit(|e| e.set_duration(id, dur));
            }
        }
        if let Some(id) = res.delete {
            doc.commit(|e| e.delete(id));
            if doc.selected == Some(id) {
                doc.selected = None;
            }
        }
        if let Some(onset) = res.jump_to {
            view.view_x0 = (onset - view.view_width * 0.5).max(0.0);
            view.follow = false;
        }
    }
}
