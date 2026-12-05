//! Headless batch runner: apply a [`Recipe`] to every EEG recording in a BIDS
//! dataset and write processed derivatives — the "define once, run over everything"
//! payoff of the recipe abstraction.
//!
//! Everything here is UI-free and runs on a worker thread.  Per file it re-does the
//! same work the interactive app does, but without a `Document`: open the source,
//! apply the sidecars + recipe to a fresh `Edits`, **re-fit** the per-file steps
//! (bad-channel detection, ASR calibration) against *this* recording, compile the
//! channel plans, bake via the shared [`crate::io::bake::bake`], and write.  A
//! recipe stores intent, so nothing fitted is carried between files.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::Arc;

use rayon::prelude::*;

use crate::io::bids::{Entities, Recording};
use crate::io::{FiniteSource, SignalSource};
use crate::recipe::Recipe;
use crate::app::edits::Edits;
use crate::interp::detect::{self, DetectInput};

/// Where a batch run writes its outputs.
#[derive(Clone)]
pub(crate) enum OutputLayout {
    /// A BIDS derivatives tree: `<root>/derivatives/<pipeline>/sub-XX/[ses-YY/]eeg/…`.
    Derivatives,
    /// A single flat folder the user picked (files named from the source stem).
    Flat(PathBuf),
}

/// One recording's outcome.
pub(crate) struct FileStatus {
    /// The recording's file name (for the progress list).
    pub name:   String,
    /// The written output path, or an error message.
    pub result: Result<PathBuf, String>,
}

/// Progress messages from the worker thread to the UI.
pub(crate) enum BatchMsg {
    Started { total: usize },
    File    { status: FileStatus },
    Done,
}

/// The batch dialog + run state on `App`: a config phase (`job` is `None`) then a
/// running/done phase (`job` is `Some`).
pub(crate) struct Batch {
    /// Index into `App.datasets` (revalidated at run time).
    pub dataset_idx:  usize,
    pub dataset_name: String,
    /// The dataset root (derivatives are written under `root/derivatives/…`).
    pub root:         PathBuf,
    /// Pipeline / `desc-` label being edited in the dialog.
    pub pipeline_buf: String,
    /// `true` = write a BIDS derivatives tree; `false` = a flat folder (`flat_dir`).
    pub derivatives:  bool,
    pub flat_dir:     Option<PathBuf>,
    /// The in-flight job, once Run is pressed.
    pub job:          Option<BatchJob>,
}

/// A running (or finished) batch job: the progress channel + accumulated results.
pub(crate) struct BatchJob {
    pub rx:       std::sync::mpsc::Receiver<BatchMsg>,
    pub total:    usize,
    pub statuses: Vec<FileStatus>,
    pub done:     bool,
}

/// Run `recipe` over `recordings`, writing provenance then one output per supported
/// recording, reporting progress over `tx`.  Recordings are independent (each opens
/// its own source and writes its own file), so they process in **parallel** over
/// rayon's pool; `File` messages therefore arrive in completion order, not input
/// order.  A dropped receiver (dialog closed / cancelled) trips a shared flag so
/// not-yet-started recordings skip their work.
pub(crate) fn run(
    recipe:     Recipe,
    recordings: Vec<Recording>,
    root:       PathBuf,
    layout:     OutputLayout,
    pipeline:   String,
    tx:         Sender<BatchMsg>,
) {
    let supported: Vec<Recording> = recordings.into_iter().filter(|r| r.is_supported()).collect();
    let _ = tx.send(BatchMsg::Started { total: supported.len() });
    // Best-effort provenance; a failure here still lets the files process.
    let _ = write_provenance(&root, &layout, &pipeline, &recipe);

    let cancelled = AtomicBool::new(false);
    // `for_each_with` hands each worker its own `Sender` clone (mpsc `Sender` is not
    // `Sync`); the shared `&cancelled`/`&recipe`/… refs are all `Sync`.
    supported.par_iter().for_each_with(tx.clone(), |tx, rec| {
        if cancelled.load(Ordering::Relaxed) { return; }
        let status = process_recording(&recipe, rec, &root, &layout, &pipeline);
        if tx.send(BatchMsg::File { status }).is_err() {
            cancelled.store(true, Ordering::Relaxed);   // receiver gone → stop early
        }
    });
    let _ = tx.send(BatchMsg::Done);
}

/// Process one recording end-to-end, returning its status (never panics — errors
/// are captured per file so one bad recording doesn't sink the run).
fn process_recording(
    recipe:   &Recipe,
    rec:      &Recording,
    root:     &Path,
    layout:   &OutputLayout,
    pipeline: &str,
) -> FileStatus {
    let name = rec.file_name().to_string();
    let result = process_inner(recipe, rec, root, layout, pipeline);
    FileStatus { name, result }
}

fn process_inner(
    recipe:   &Recipe,
    rec:      &Recording,
    root:     &Path,
    layout:   &OutputLayout,
    pipeline: &str,
) -> Result<PathBuf, String> {
    // 1. Open the source (BIDS EEG entry formats are edf/bdf; both use BdfReader).
    let source: Arc<dyn FiniteSource> = match rec.ext() {
        "bdf" | "edf" => Arc::new(crate::io::bdf::BdfReader::open(&rec.path).map_err(|e| e.to_string())?),
        other         => return Err(format!("unsupported format .{other}")),
    };
    let sc = rec.load_sidecars();
    let names = source.channel_names().to_vec();

    // 2. Build the edits: sidecar channel projection + events, then the recipe.
    let mut edits = Edits::default();
    if !sc.channels.is_empty() { edits.seed_channels(&names, &sc.channels); }
    if let Some(events) = &sc.events { edits.seed_annotations(events); }
    recipe.apply_to(&mut edits);

    // 3. Electrode positions (measured sidecar → 10-20 fallback), scalp-EEG mask & line frequency.
    let electrodes = (!sc.electrodes.is_empty())
        .then(|| crate::topo::place_measured(&sc.electrodes));
    let line_hz = sc.eeg.power_line_frequency.unwrap_or(detect::DEFAULT_LINE_HZ);
    let positions = crate::interp::positions_for(&names, electrodes.as_ref());
    let car_mask: Vec<bool> = {
        let base = source.channel_meta()
            .map(<[_]>::to_vec)
            .unwrap_or_else(|| names.iter().map(|n| crate::signal::ChannelMeta::eeg(n)).collect());
        // Honour BIDS `_channels.tsv` types when present (matching Document::apply_sidecars).
        let with_bids: Vec<crate::signal::ChannelMeta> = if sc.channels.is_empty() {
            base
        } else {
            names.iter().enumerate().map(|(i, name)| {
                let fallback = base.get(i).cloned()
                    .unwrap_or_else(|| crate::signal::ChannelMeta::eeg(name));
                if let Some(c) = sc.channels.iter().find(|c| c.name.eq_ignore_ascii_case(name)) {
                    let unit_in = if !c.units.is_empty() { c.units.as_str() } else { fallback.unit.as_str() };
                    crate::signal::ChannelMeta::resolve(name, "", &c.kind, unit_in)
                } else {
                    fallback
                }
            }).collect()
        };
        edits.effective_meta(&with_bids).iter()
            .map(|m| m.kind == crate::signal::ChannelKind::Eeg)
            .collect()
    };

    // 4. Bad channels: re-detect on THIS file (intent, not stored indices), scoped to scalp EEG.
    if recipe.wants_auto_badchan() {
        let bad = resolve_bad_channels(&*source, &edits.filters, edits.filter_scope, &names, electrodes.as_ref(), &car_mask, line_hz);
        edits.set_bad_channels(bad);
    }

    // 5. Compile the channel-derivation plans (mirrors do_export's non-ICA branch).
    let montage_plan = edits.montage.as_ref()
        .map(|spec| spec.compile_full(&names, Some(&car_mask), Some(&positions)));
    let is_csd = edits.montage.as_ref().is_some_and(|m| m.is_csd())
        && car_mask.iter().zip(&positions).filter(|(&ok, p)| ok && p.is_some()).count() >= 4;
    let interp_plan = edits.interp.as_ref().filter(|s| !s.is_empty()).map(|spec| {
        spec.compile_scoped(&names, &positions, Some(&car_mask))
    });
    let proj: Option<Vec<(usize, String)>> = if edits.montage.as_ref().is_some_and(|m| m.replaces_channels()) {
        None
    } else {
        edits.visible_projection(usize::MAX)
    };

    // 6. Materialized whole-signal cleaning: ZapLine-plus (if enabled) → ASR (if enabled),
    //    both scoped to good scalp-EEG channels (excluding flagged bad channels).
    let cleaned = resolve_cleaned(&source, &edits, &car_mask);

    // 7. Bake (shared with the interactive export) → write.
    let data = crate::io::bake::bake(
        &*source,
        cleaned.as_deref(),
        interp_plan.as_deref(),
        montage_plan.as_deref(),
        is_csd,
        &edits.filters,
        edits.filter_scope,
        edits.preprocess.resample_hz,
        edits.preprocess.normalize,
        proj.as_deref(),
    ).map_err(|e| e.to_string())?;
    let out = output_path(root, layout, rec, pipeline);
    if let Some(parent) = out.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    crate::io::writer::write(&out, &data, &edits.annotations_io()).map_err(|e| e.to_string())?;
    Ok(out)
}

/// Re-run bad-channel detection on the source, replicating `Document::ensure_badchan`'s
/// windowed sampling (so batch flags the same channels the review panel would).
fn resolve_bad_channels(
    source:       &dyn SignalSource,
    filters:      &[crate::dsp::FilterSpec],
    filter_scope: crate::dsp::FilterScope,
    names:        &[String],
    electrodes:   Option<&std::collections::HashMap<String, crate::topo::Electrode>>,
    eeg_mask:     &[bool],
    line_hz:      f64,
) -> Vec<usize> {
    const BUDGET_S: f64 = 60.0;   // total seconds analyzed
    const WINDOW_S: f64 = 20.0;   // each spread window
    let sfreq = source.sfreq();
    let positions = crate::interp::positions_for(names, electrodes);
    let mask = source.channel_meta()
        .map(|meta| filter_scope.mask_kinds(meta.iter().map(|m| m.kind)))
        .unwrap_or_else(|| vec![true; names.len()]);
    let chain = crate::dsp::FilterChain::design(filters, sfreq).with_mask(mask);

    let (data, window_lens) = detect::sample_filtered_windows(source, &chain, BUDGET_S, WINDOW_S);
    let metrics = detect::detect(&DetectInput {
        names, data: &data, fs: sfreq as f64, positions: &positions, line_hz,
        eligible: Some(eeg_mask), window_lens: &window_lens,
    });
    detect::suggested_bad(&metrics)
}

/// Calibration mode for [`asr_clean_scoped`] / [`asr_clean_in_memory`].
#[derive(Clone, Copy, Debug)]
pub(crate) enum AsrCalibMode {
    /// Automatic EEGLAB `clean_windows` selection across up to 300 s of the recording.
    AutoClean,
    /// User-specified manual `[start, end)` sample range.
    Manual { start: usize, end: usize },
}

/// Run whole-recording ZapLine-plus and/or ASR on the source, replicating
/// `Document::ensure_asr`: both exclude flagged bad channels (`edits.interp`) and
/// non-EEG channels, and when both are enabled ZapLine strips stationary mains
/// before ASR fits its broadband spatial covariance (Klug & Kloosterman 2022).
fn resolve_cleaned(
    source:   &Arc<dyn FiniteSource>,
    edits:    &Edits,
    eeg_mask: &[bool],
) -> Option<Vec<Vec<f32>>> {
    let asr_spec = edits.asr.filter(|s| s.enabled);
    let zap_spec = edits.zapline.filter(|s| s.enabled);
    if asr_spec.is_none() && zap_spec.is_none() {
        return None;
    }
    let fs    = source.sfreq() as f64;
    let dur   = source.duration_s();
    let total = source.n_samples();
    let n_all = source.channel_names().len();
    let bad: &[usize] = edits.interp.as_ref().map(|s| s.bad.as_slice()).unwrap_or(&[]);
    let all_eeg: Vec<usize> = eeg_mask.iter().enumerate()
        .filter(|&(_, &is_eeg)| is_eeg)
        .map(|(i, _)| i)
        .collect();
    let good_eeg: Vec<usize> = all_eeg.iter().copied()
        .filter(|i| !bad.contains(i))
        .collect();
    let n_excluded_bad = all_eeg.len().saturating_sub(good_eeg.len());
    let n_excluded_other = n_all.saturating_sub(all_eeg.len());

    let calib_mode = |spec: super::edits::AsrSpec| -> AsrCalibMode {
        if spec.calib_start_s.is_some() {
            let (cal_start, cal_end) = spec.calib_range(dur);
            let a = ((cal_start * fs) as usize).min(total);
            let b = ((cal_end   * fs) as usize).clamp(a, total);
            AsrCalibMode::Manual { start: a, end: b }
        } else {
            AsrCalibMode::AutoClean
        }
    };

    match (zap_spec, asr_spec) {
        (Some(z), Some(spec)) => {
            let mut channels = source.read_raw(0, total);
            let _ = zapline_clean_scoped(&mut channels, &good_eeg, fs, z, None);
            let (cleaned, _) = asr_clean_in_memory(
                channels, &good_eeg, n_excluded_bad, n_excluded_other,
                calib_mode(spec), fs, spec.cutoff, spec.metric,
                crate::asr::AsrParams::default(), None, (0, 100), None, None,
            )?;
            Some(cleaned)
        }
        (Some(z), None) => {
            let mut channels = source.read_raw(0, total);
            let _ = zapline_clean_scoped(&mut channels, &good_eeg, fs, z, None);
            Some(channels)
        }
        (None, Some(spec)) => {
            let (cleaned, _) = asr_clean_scoped(
                source, &good_eeg, n_excluded_bad, n_excluded_other,
                calib_mode(spec), fs, spec.cutoff, spec.metric,
                crate::asr::AsrParams::default(), None, (0, 100), None, None,
            )?;
            Some(cleaned)
        }
        (None, None) => None,
    }
}

/// Apply ZapLine / ZapLine-plus in place to the `eeg` source channels of `channels`,
/// leaving non-EEG channels (ECG, EOG, SpO2, IMU, …) completely untouched.  Shared
/// by the interactive (`Document::ensure_asr`) and batch (`resolve_cleaned`) paths.
/// Returns `None` if disabled, too few EEG channels (< 3), or Nyquist ≤ `line_hz`.
pub(crate) fn zapline_clean_scoped(
    channels: &mut [Vec<f32>],
    eeg:      &[usize],
    fs:       f64,
    spec:     super::edits::ZapLineSpec,
    progress: Option<&std::sync::atomic::AtomicU32>,
) -> Option<crate::dsp::ZapLineReport> {
    if !spec.enabled || eeg.len() < 3 || channels.is_empty() || fs <= 2.0 * spec.line_hz {
        return None;
    }
    let rows: Vec<usize> = eeg.iter().copied().filter(|&c| c < channels.len()).collect();
    if rows.len() < 3 {
        return None;
    }
    let eeg_f64: Vec<Vec<f64>> = rows.iter()
        .map(|&c| channels[c].iter().map(|&v| v as f64).collect())
        .collect();
    let cfg = crate::dsp::ZapLineConfig {
        line_hz:  spec.line_hz,
        n_remove: spec.n_remove,
        chunk_s:  if spec.adaptive { Some(30.0) } else { None },
        ..crate::dsp::ZapLineConfig::default()
    };
    let (cleaned, report) = crate::dsp::zapline_clean_with_progress(&eeg_f64, fs, &cfg, progress);
    for (&c, clean_row) in rows.iter().zip(cleaned.iter()) {
        for (dst, &src) in channels[c].iter_mut().zip(clean_row.iter()) {
            *dst = src as f32;
        }
    }
    Some(report)
}

/// Source-channel indices that are scalp EEG (original source's typed meta + manual
/// overrides).  The batch mirror of `Document::eeg_channel_indices`.
#[cfg(test)]
pub(crate) fn eeg_indices(source: &Arc<dyn FiniteSource>, edits: &Edits) -> Vec<usize> {
    let base = source.channel_meta().map(<[_]>::to_vec)
        .unwrap_or_else(|| source.channel_names().iter()
            .map(|n| crate::signal::ChannelMeta::eeg(n)).collect());
    edits.effective_meta(&base).iter().enumerate()
        .filter(|(_, m)| m.kind == crate::signal::ChannelKind::Eeg)
        .map(|(i, _)| i)
        .collect()
}

/// Build calibration blocks for `AutoClean` mode (whole recording if `<= 300 s`,
/// otherwise 12 evenly spread 25 s blocks = 300 s survey budget).
fn auto_calib_ranges(total: usize, fs: f64) -> Vec<(usize, usize)> {
    let max_survey = (300.0 * fs) as usize;
    if total <= max_survey {
        return vec![(0, total)];
    }
    let n_blocks = 12usize;
    let blk_len = ((25.0 * fs) as usize).min(total / n_blocks).max(1);
    let stride = (total - blk_len) / (n_blocks - 1).max(1);
    (0..n_blocks).map(|k| {
        let s = (k * stride).min(total.saturating_sub(blk_len));
        (s, (s + blk_len).min(total))
    }).collect()
}

/// Core scoped ASR calibration + streaming cleaning over an arbitrary `read_eeg(i0, i1)`
/// reader returning `good_eeg.len()` rows of `f32`.  Shared by [`asr_clean_scoped`]
/// (streaming from a `FiniteSource`) and [`asr_clean_in_memory`] (cleaning an
/// already-materialized ZapLine-cleaned buffer).
#[allow(clippy::too_many_arguments)]
fn asr_clean_rows(
    read_eeg:         &(impl Fn(usize, usize) -> Vec<Vec<f32>> + Sync),
    n_good:           usize,
    n_excluded_bad:   usize,
    n_excluded_other: usize,
    total:            usize,
    calib:            AsrCalibMode,
    fs:               f64,
    cutoff:           f64,
    metric:           crate::asr::AsrMetric,
    params:           crate::asr::AsrParams,
    progress:         Option<&std::sync::atomic::AtomicU32>,
    prog_range:       (u32, u32),
    cancel:           Option<&std::sync::atomic::AtomicBool>,
    on_progress:      Option<&(dyn Fn() + Sync)>,
) -> Option<(Option<Vec<Vec<f32>>>, crate::asr::AsrReport)> {
    use std::sync::atomic::Ordering;
    let cancelled = || cancel.is_some_and(|c| c.load(Ordering::Relaxed));
    if cancelled() { return None; }

    let fallback_calib = match calib {
        AsrCalibMode::AutoClean => crate::asr::AsrCalibSummary::AutoClean {
            clean_s: 0.0, surveyed_s: (total as f64 / fs.max(1.0)).min(300.0),
        },
        AsrCalibMode::Manual { start, end } => crate::asr::AsrCalibSummary::Manual {
            start_s: start as f64 / fs.max(1.0), end_s: end as f64 / fs.max(1.0),
        },
    };
    if n_good < 2 {
        return Some((None, crate::asr::AsrReport {
            metric, n_eeg_cleaned: n_good, n_excluded_bad, n_excluded_other,
            calib: fallback_calib, windows_total: 0, windows_modified: 0,
            var_retained_pct: 100.0, calibrated: false,
            note: Some("Need ≥ 2 good scalp-EEG channels".into()),
        }));
    }

    let (p_lo, p_hi) = (prog_range.0.min(100), prog_range.1.min(100));
    let cal_done_pct = (p_lo + ((p_hi.saturating_sub(p_lo)) / 10).max(1)).min(p_hi);

    // 1. Calibrate (AutoClean or Manual).
    let (state_opt, calib_summary) = match calib {
        AsrCalibMode::AutoClean => {
            let ranges = auto_calib_ranges(total, fs);
            let mut blocks: Vec<Vec<Vec<f64>>> = Vec::with_capacity(ranges.len());
            for (a, b) in ranges {
                if cancelled() { return None; }
                let raw = read_eeg(a, b);
                blocks.push(raw.into_iter().map(|r| r.into_iter().map(|v| v as f64).collect()).collect());
            }
            match crate::asr::calibrate_auto_clean(&blocks, fs, cutoff, metric, cancel) {
                Some((st, clean_s, surveyed_s)) => (
                    Some(st),
                    crate::asr::AsrCalibSummary::AutoClean { clean_s, surveyed_s },
                ),
                None => {
                    if cancelled() { return None; }
                    (None, fallback_calib)
                }
            }
        }
        AsrCalibMode::Manual { start, end } => {
            let raw = read_eeg(start, end);
            let cal: Vec<Vec<f64>> = raw.into_iter()
                .map(|r| r.into_iter().map(|v| v as f64).collect())
                .collect();
            let st = crate::asr::calibrate_with_metric_cancel(&cal, fs, cutoff, metric, cancel);
            if st.is_none() && cancelled() { return None; }
            (st, fallback_calib)
        }
    };

    let Some(state) = state_opt else {
        return Some((None, crate::asr::AsrReport {
            metric, n_eeg_cleaned: n_good, n_excluded_bad, n_excluded_other,
            calib: calib_summary, windows_total: 0, windows_modified: 0,
            var_retained_pct: 100.0, calibrated: false,
            note: Some("Calibration failed — reference signal too flat or short".into()),
        }));
    };

    if let Some(pr) = progress { pr.store(cal_done_pct, Ordering::Relaxed); }
    if let Some(cb) = on_progress { cb(); }

    // 2. Stream-clean with live progress + stats.
    let (cleaned, stats) = crate::asr::clean_streaming_with_stats(
        &state, n_good, total, fs, params,
        |i0, i1| read_eeg(i0, i1),
        progress, (cal_done_pct, p_hi), cancel, on_progress,
    )?;

    let report = crate::asr::AsrReport {
        metric,
        n_eeg_cleaned: n_good,
        n_excluded_bad,
        n_excluded_other,
        calib: calib_summary,
        windows_total: stats.windows_total,
        windows_modified: stats.windows_modified,
        var_retained_pct: stats.var_retained_pct(),
        calibrated: true,
        note: None,
    };
    Some((Some(cleaned), report))
}

/// Calibrate + clean ASR **scoped to `good_eeg` source channels**, streaming from
/// `source` and returning `(full_channels, AsrReport)` (or `None` if cancelled).
#[allow(clippy::too_many_arguments)]
pub(crate) fn asr_clean_scoped(
    source:           &Arc<dyn FiniteSource>,
    good_eeg:         &[usize],
    n_excluded_bad:   usize,
    n_excluded_other: usize,
    calib:            AsrCalibMode,
    fs:               f64,
    cutoff:           f64,
    metric:           crate::asr::AsrMetric,
    params:           crate::asr::AsrParams,
    progress:         Option<&std::sync::atomic::AtomicU32>,
    prog_range:       (u32, u32),
    cancel:           Option<&std::sync::atomic::AtomicBool>,
    on_progress:      Option<&(dyn Fn() + Sync)>,
) -> Option<(Vec<Vec<f32>>, crate::asr::AsrReport)> {
    let total = source.n_samples();
    let n     = source.channel_names().len();
    let all_eeg = good_eeg.len() == n;
    let reader = source.clone();
    let sel = good_eeg.to_vec();
    let read_eeg = move |i0: usize, i1: usize| -> Vec<Vec<f32>> {
        let all = reader.read_raw(i0, i1);
        if all_eeg { all } else { sel.iter().map(|&c| all[c].clone()).collect() }
    };
    let (cleaned_opt, report) = asr_clean_rows(
        &read_eeg, good_eeg.len(), n_excluded_bad, n_excluded_other,
        total, calib, fs, cutoff, metric, params, progress, prog_range, cancel, on_progress,
    )?;
    match cleaned_opt {
        Some(cleaned) if all_eeg => Some((cleaned, report)),
        Some(cleaned) => {
            let mut full = source.read_raw(0, total);
            crate::asr::scatter_cleaned(&mut full, good_eeg, &cleaned);
            Some((full, report))
        }
        None => Some((source.read_raw(0, total), report)),
    }
}

/// Calibrate + clean ASR **scoped to `good_eeg`** on an already-materialized
/// source-order channel buffer (used when ZapLine-plus runs first).
#[allow(clippy::too_many_arguments)]
pub(crate) fn asr_clean_in_memory(
    mut full:         Vec<Vec<f32>>,
    good_eeg:         &[usize],
    n_excluded_bad:   usize,
    n_excluded_other: usize,
    calib:            AsrCalibMode,
    fs:               f64,
    cutoff:           f64,
    metric:           crate::asr::AsrMetric,
    params:           crate::asr::AsrParams,
    progress:         Option<&std::sync::atomic::AtomicU32>,
    prog_range:       (u32, u32),
    cancel:           Option<&std::sync::atomic::AtomicBool>,
    on_progress:      Option<&(dyn Fn() + Sync)>,
) -> Option<(Vec<Vec<f32>>, crate::asr::AsrReport)> {
    let total = full.first().map_or(0, Vec::len);
    let read_eeg = |i0: usize, i1: usize| -> Vec<Vec<f32>> {
        good_eeg.iter().map(|&c| full[c][i0..i1].to_vec()).collect()
    };
    let (cleaned_opt, report) = asr_clean_rows(
        &read_eeg, good_eeg.len(), n_excluded_bad, n_excluded_other,
        total, calib, fs, cutoff, metric, params, progress, prog_range, cancel, on_progress,
    )?;
    if let Some(cleaned) = cleaned_opt {
        crate::asr::scatter_cleaned(&mut full, good_eeg, &cleaned);
    }
    Some((full, report))
}

// ── Output paths + provenance ────────────────────────────────────────────────

/// The output path for one recording under `layout`.  Always `.bdf` (the only
/// EDF sources re-encode to BDF).
fn output_path(root: &Path, layout: &OutputLayout, rec: &Recording, pipeline: &str) -> PathBuf {
    match layout {
        OutputLayout::Derivatives => {
            let e = &rec.entities;
            let mut dir = root.join("derivatives").join(pipeline);
            if let Some(sub) = &e.sub { dir.push(format!("sub-{sub}")); }
            if let Some(ses) = &e.ses { dir.push(format!("ses-{ses}")); }
            dir.push("eeg");
            dir.join(format!("{}_desc-{pipeline}_eeg.bdf", entity_stem(e)))
        }
        OutputLayout::Flat(folder) => {
            let stem = Path::new(rec.file_name()).file_stem()
                .and_then(|s| s.to_str()).unwrap_or("recording");
            folder.join(format!("{stem}_desc-{pipeline}.bdf"))
        }
    }
}

/// Reassemble the `sub..run` entity chunks into a BIDS filename stem.
fn entity_stem(e: &Entities) -> String {
    let mut parts = Vec::new();
    for (k, v) in [("sub", &e.sub), ("ses", &e.ses), ("task", &e.task),
                   ("acq", &e.acq), ("run", &e.run)] {
        if let Some(val) = v { parts.push(format!("{k}-{val}")); }
    }
    if parts.is_empty() { parts.push("recording".to_string()); }
    parts.join("_")
}

/// A BIDS-safe label (alphanumeric only) for the pipeline `desc-`/derivatives slug.
pub(crate) fn sanitize(label: &str) -> String {
    let s: String = label.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
    if s.is_empty() { "phasic".to_string() } else { s }
}

/// Write the provenance: for a derivatives tree, a minimal `dataset_description.json`
/// + the full `recipe.json`; for a flat folder, just `recipe.json`.
fn write_provenance(root: &Path, layout: &OutputLayout, pipeline: &str, recipe: &Recipe) -> Result<(), String> {
    let dir = match layout {
        OutputLayout::Derivatives => root.join("derivatives").join(pipeline),
        OutputLayout::Flat(folder) => folder.clone(),
    };
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    if matches!(layout, OutputLayout::Derivatives) {
        let dd = serde_json::json!({
            "Name": pipeline,
            "BIDSVersion": "1.8.0",
            "DatasetType": "derivative",
            "GeneratedBy": [{ "Name": "Phasic", "Description": "Reproducible processing recipe" }],
        });
        let json = serde_json::to_string_pretty(&dd).map_err(|e| e.to_string())?;
        std::fs::write(dir.join("dataset_description.json"), json).map_err(|e| e.to_string())?;
    }
    let recipe_json = serde_json::to_string_pretty(recipe).map_err(|e| e.to_string())?;
    std::fs::write(dir.join("recipe.json"), recipe_json).map_err(|e| e.to_string())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::bids::SidecarPaths;

    fn rec(entities: Entities, file: &str) -> Recording {
        Recording { path: PathBuf::from(file), entities, sidecars: SidecarPaths::default() }
    }

    #[test]
    fn derivatives_path_nests_by_subject_and_session() {
        let e = Entities {
            sub: Some("01".into()), ses: Some("test".into()),
            task: Some("rest".into()), run: Some("2".into()),
            suffix: Some("eeg".into()), ext: Some("bdf".into()), ..Entities::default()
        };
        let out = output_path(Path::new("/data/ds"), &OutputLayout::Derivatives,
            &rec(e, "sub-01_ses-test_task-rest_run-2_eeg.bdf"), "clean");
        assert_eq!(out, PathBuf::from(
            "/data/ds/derivatives/clean/sub-01/ses-test/eeg/sub-01_ses-test_task-rest_run-2_desc-clean_eeg.bdf"));
    }

    #[test]
    fn derivatives_path_without_session_or_task() {
        let e = Entities { sub: Some("05".into()), suffix: Some("eeg".into()), ext: Some("edf".into()), ..Entities::default() };
        let out = output_path(Path::new("/root"), &OutputLayout::Derivatives, &rec(e, "sub-05_eeg.edf"), "p1");
        assert_eq!(out, PathBuf::from("/root/derivatives/p1/sub-05/eeg/sub-05_desc-p1_eeg.bdf"));
    }

    #[test]
    fn flat_path_uses_source_stem_and_forces_bdf() {
        let e = Entities { sub: Some("01".into()), ext: Some("edf".into()), ..Entities::default() };
        let out = output_path(Path::new("/ignored"), &OutputLayout::Flat(PathBuf::from("/out")),
            &rec(e, "sub-01_task-rest_eeg.edf"), "clean");
        assert_eq!(out, PathBuf::from("/out/sub-01_task-rest_eeg_desc-clean.bdf"));
    }

    #[test]
    fn sanitize_strips_delimiters_and_falls_back() {
        assert_eq!(sanitize("My Recipe v2!"), "MyRecipev2");
        assert_eq!(sanitize("___"), "phasic");
        assert_eq!(sanitize(""), "phasic");
    }

    #[test]
    fn entity_stem_falls_back_when_empty() {
        assert_eq!(entity_stem(&Entities::default()), "recording");
    }

    // ── end-to-end pipeline (open → seed → recipe → bake → write) ──────────────

    use crate::io::{BdfEncoding, ExportChannel, ExportData, SignalSource};

    /// Write a synthetic `n_ch`-channel BDF (100 Hz, `n_samp` samples) to `path`.
    fn write_synthetic_bdf(path: &Path, n_ch: usize, n_samp: usize) {
        let enc = BdfEncoding { phys_min: -1000.0, phys_max: 1000.0,
                                dig_min: -8_388_608, dig_max: 8_388_607 };
        let channels = (0..n_ch).map(|c| {
            // Distinct per-channel signal: a slow ramp + a channel-specific offset.
            let samples = (0..n_samp).map(|i| ((i as f32) * 0.5).sin() * 100.0 + c as f32 * 10.0).collect();
            ExportChannel { name: format!("C{c}"), unit: "uV".into(), kind: Default::default(),
                            samples, bdf: Some(enc) }
        }).collect();
        let data = ExportData { channels, sfreq: 100.0, samples_per_record: 100,
                                record_duration_s: 1.0, start: None, n_samples: n_samp };
        crate::io::writer::write(path, &data, &[]).expect("write synthetic bdf");
    }

    fn bdf_recording(path: &Path) -> Recording {
        let e = Entities { sub: Some("01".into()), task: Some("rest".into()),
                           suffix: Some("eeg".into()), ext: Some("bdf".into()), ..Entities::default() };
        rec(e, path.to_str().unwrap())
    }

    /// ASR is scoped to scalp EEG: in a mixed file the SpO2 channel is neither
    /// calibrated on nor "cleaned" — it passes through byte-identical — while the full
    /// channel set is preserved.  (`eeg_indices` picks the EEG channel from the typed
    /// meta the reader infers at load.)
    #[test]
    fn asr_scopes_to_eeg_and_passes_non_eeg_through() {
        let enc = BdfEncoding { phys_min: -1000.0, phys_max: 1000.0,
                                dig_min: -8_388_608, dig_max: 8_388_607 };
        let n = 400usize;
        let eeg_samples: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.4).sin() * 50.0).collect();
        let spo2_samples: Vec<f32> = (0..n).map(|i| 95.0 + ((i as f32) * 0.1).sin() * 2.0).collect();
        let channels = vec![
            ExportChannel { name: "C3".into(),   unit: "uV".into(), kind: Default::default(),
                            samples: eeg_samples, bdf: Some(enc) },
            ExportChannel { name: "SpO2".into(), unit: "%".into(),  kind: Default::default(),
                            samples: spo2_samples, bdf: Some(enc) },
        ];
        let data = ExportData { channels, sfreq: 100.0, samples_per_record: 100,
                                record_duration_s: 1.0, start: None, n_samples: n };
        let path = std::env::temp_dir().join(format!("phasic_asr_scope_{}.bdf", std::process::id()));
        crate::io::writer::write(&path, &data, &[]).expect("write bdf");

        let reader: Arc<dyn FiniteSource> =
            Arc::new(crate::io::bdf::BdfReader::open(&path).expect("open bdf"));
        let edits = Edits::default();

        // The reader inferred kinds: C3 (µV) → EEG, SpO2 (%) → Spo2.
        assert_eq!(eeg_indices(&reader, &edits), vec![0], "only the EEG channel is eligible");

        let total = reader.n_samples();
        let orig  = reader.read_raw(0, total);
        let (out, rep) = asr_clean_scoped(
            &reader, &[0], 0, 1,
            AsrCalibMode::Manual { start: 0, end: total }, 100.0, 20.0,
            crate::asr::AsrMetric::Euclidean,
            crate::asr::AsrParams::default(), None, (0, 100), None, None,
        ).expect("not cancelled");
        let _ = std::fs::remove_file(&path);

        assert!(!rep.calibrated, "1 EEG channel should honestly report calibrated=false");
        assert_eq!(out.len(), 2, "full channel set preserved");
        assert_eq!(out[1], orig[1], "SpO2 passed through untouched by ASR");
    }

    #[test]
    fn asr_excludes_flagged_bad_channels_and_runs_after_zapline() {
        let enc = BdfEncoding { phys_min: -5000.0, phys_max: 5000.0,
                                dig_min: -8_388_608, dig_max: 8_388_607 };
        let fs = 200.0_f64;
        let n = 4000usize; // 20 s
        let mut channels = Vec::new();
        for (c, name) in ["Fp1", "Fp2", "C3", "C4", "O1"].iter().enumerate() {
            let mut s: Vec<f32> = (0..n).map(|i| {
                let t = i as f64 / fs;
                let eeg = 15.0 * (2.0 * std::f64::consts::PI * (8.0 + c as f64) * t).sin()
                    + 40.0 * (2.0 * std::f64::consts::PI * 50.0 * t).sin();
                eeg as f32
            }).collect();
            // Channel 4 (O1) is a broken/bad electrode with huge erratic spikes.
            if c == 4 {
                for (i, v) in s.iter_mut().enumerate() {
                    if i % 37 < 5 { *v += 1500.0; }
                }
            }
            channels.push(ExportChannel {
                name: (*name).into(), unit: "uV".into(), kind: Default::default(),
                samples: s, bdf: Some(enc),
            });
        }
        let data = ExportData {
            channels, sfreq: fs as f32, samples_per_record: 200,
            record_duration_s: 1.0, start: None, n_samples: n,
        };
        let path = std::env::temp_dir().join(format!("phasic_asr_bad_zap_{}.bdf", std::process::id()));
        crate::io::writer::write(&path, &data, &[]).expect("write bdf");
        let reader: Arc<dyn FiniteSource> =
            Arc::new(crate::io::bdf::BdfReader::open(&path).expect("open bdf"));
        let orig = reader.read_raw(0, n);

        let mut edits = Edits::default();
        edits.set_bad_channels(vec![4]); // O1 flagged bad
        edits.set_zapline(super::super::edits::ZapLineSpec {
            enabled: true, line_hz: 50.0, adaptive: false, n_remove: Some(1),
        });
        edits.set_asr(super::super::edits::AsrSpec {
            enabled: true, cutoff: 20.0, ..Default::default()
        });
        let eeg_mask = vec![true; 5];
        let cleaned = resolve_cleaned(&reader, &edits, &eeg_mask).expect("cleaned");
        let _ = std::fs::remove_file(&path);

        // Bad channel 4 (O1) must be excluded from ZapLine + ASR (passed through raw for downstream interp).
        assert_eq!(cleaned[4], orig[4], "flagged bad channel must be excluded from ASR & ZapLine");
        // Good channels should have 50 Hz mains strongly attenuated by ZapLine-before-ASR.
        let rms_in: f64 = orig[0].iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
        let rms_out: f64 = cleaned[0].iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
        assert!(rms_out < 0.7 * rms_in, "ZapLine+ASR did not attenuate 50 Hz mains: {rms_out} vs {rms_in}");
    }

    #[test]
    fn process_inner_filters_and_montages_end_to_end() {
        let src = std::env::temp_dir().join(format!("phasic_batch_src_{}.bdf", std::process::id()));
        write_synthetic_bdf(&src, 3, 300);
        let out_dir = std::env::temp_dir().join(format!("phasic_batch_out_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&out_dir);

        // Recipe: high-pass 1 Hz + average reference (CAR keeps the channel count).
        let recipe = Recipe {
            filters: vec![crate::dsp::FilterSpec {
                kind: crate::dsp::FilterKind::HighPass { cutoff_hz: 1.0, order: 2 }, enabled: true }],
            montage: Some(crate::montage::MontageSpec::Average),
            ..Recipe::default()
        };

        let out = process_inner(&recipe, &bdf_recording(&src), Path::new("/ignored"),
                                &OutputLayout::Flat(out_dir.clone()), "clean")
            .expect("pipeline runs");

        assert!(out.exists(), "output file written");
        let reader = crate::io::bdf::BdfReader::open(&out).expect("reopen output");
        assert_eq!(SignalSource::channel_names(&reader).len(), 3, "CAR preserves channel count");
        assert_eq!(SignalSource::n_samples(&reader), 300, "filter/montage preserve length");
        // Output must be finite (a NaN/inf here would mean the chain corrupted the signal).
        let raw = reader.read_raw(0, 300);
        assert!(raw.iter().all(|ch| ch.iter().all(|v| v.is_finite())), "no NaN/inf in output");

        let _ = std::fs::remove_file(&src);
        let _ = std::fs::remove_dir_all(&out_dir);
    }

    #[test]
    fn run_processes_all_recordings_and_writes_provenance() {
        let src = std::env::temp_dir().join(format!("phasic_batch_run_src_{}.bdf", std::process::id()));
        write_synthetic_bdf(&src, 2, 200);
        let out_dir = std::env::temp_dir().join(format!("phasic_batch_run_out_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&out_dir);

        let recipe = Recipe {
            filters: vec![crate::dsp::FilterSpec {
                kind: crate::dsp::FilterKind::LowPass { cutoff_hz: 30.0, order: 4 }, enabled: true }],
            ..Recipe::default()
        };
        let (tx, rx) = std::sync::mpsc::channel();
        run(recipe, vec![bdf_recording(&src)], PathBuf::from("/ignored"),
            OutputLayout::Flat(out_dir.clone()), "clean".into(), tx);

        // Drain the progress channel: Started(1) → File(ok) → Done.
        let mut total = None;
        let mut oks = 0;
        let mut done = false;
        for msg in rx {
            match msg {
                BatchMsg::Started { total: t } => total = Some(t),
                BatchMsg::File { status } => if status.result.is_ok() { oks += 1; },
                BatchMsg::Done => done = true,
            }
        }
        assert_eq!(total, Some(1), "one supported recording");
        assert_eq!(oks, 1, "recording processed OK");
        assert!(done, "run signals completion");
        assert!(out_dir.join("recipe.json").exists(), "recipe provenance written");

        let _ = std::fs::remove_file(&src);
        let _ = std::fs::remove_dir_all(&out_dir);
    }
}
