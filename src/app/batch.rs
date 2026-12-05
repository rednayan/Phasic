//! Headless BIDS batch runner: apply a portable [`Recipe`] to selected EEG
//! recordings in a BIDS dataset and write BIDS Derivatives 1.8+ outputs +
//! per-recording sidecars + provenance (`dataset_description.json`, `recipe.json`,
//! `methods.txt`, `batch_qc.tsv`).
//!
//! Everything here is UI-free and runs on bounded worker threads.  Per file it
//! mirrors the interactive pipeline 1-to-1 using the same shared helpers:
//! open (`edf`/`bdf`/`vhdr`) → BIDS sidecars (`resolve_channel_meta`) →
//! bad-channel detection (`AutoAndBids` / `AutoOnly` / `BidsOnly` + safety cap) →
//! ZapLine-plus (good scalp EEG) → ASR / rASR (good scalp EEG) →
//! spherical-spline bad-channel interpolation → portable Montage (`car_ref_mask`) →
//! Auto-ICA → modality-scoped IIR Filters (`bake_with_kinds`) → Resample →
//! Normalize → channel retention policy → write + BIDS sidecars.

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::app::edits::Edits;
use crate::interp::detect::{self, DetectInput};
use crate::io::bids::{Entities, Recording};
use crate::io::{FiniteSource, SignalSource};
use crate::recipe::{BadChannelSource, BatchFormat, ChannelPolicy, Recipe};
use crate::signal::{ChannelKind, ChannelMeta};

/// Where a batch run writes its outputs.
#[derive(Clone)]
pub(crate) enum OutputLayout {
    /// A BIDS derivatives tree: `<root>/derivatives/<pipeline>/sub-XX/[ses-YY/]eeg/…`.
    Derivatives,
    /// A single flat folder the user picked (files named from the source stem).
    Flat(PathBuf),
}

/// Execution options for [`run`].
#[derive(Clone)]
pub(crate) struct BatchOptions {
    pub layout:         OutputLayout,
    pub pipeline:       String,
    pub format:         BatchFormat,
    pub overwrite:      bool,
    pub write_sidecars: bool,
    /// `None` = Auto (`1` when ZapLine/ASR/ICA run since internal rayon saturates cores,
    /// `2` otherwise); `Some(k)` = explicit `1..=8` concurrent files.
    pub max_workers:    Option<usize>,
    pub app_mains_hz:   f64,
}

/// Per-recording numerical QC metrics collected during batch processing and
/// serialized to `batch_qc.tsv`.
#[derive(Clone, Debug, Default)]
pub(crate) struct FileQc {
    pub sfreq_in:             f32,
    pub sfreq_out:            f32,
    pub duration_s:           f64,
    pub n_ch_in:              usize,
    pub n_ch_out:             usize,
    pub n_eeg:                usize,
    pub bad_bids:             usize,
    pub bad_auto:             usize,
    pub bad_interp:           usize,
    pub bad_unrepaired:       usize,
    pub zapline_removed:      Option<usize>,
    pub zapline_snr_before:   Option<f64>,
    pub zapline_snr_after:    Option<f64>,
    pub asr_calibrated:       Option<bool>,
    pub asr_clean_s:          Option<f64>,
    pub asr_modified_pct:     Option<f64>,
    pub asr_var_retained_pct: Option<f64>,
    pub ica_rejected:         Option<usize>,
    pub ica_var_removed_pct:  Option<f64>,
    pub warnings:             Vec<String>,
    pub elapsed_s:            f64,
    pub skipped_existing:     bool,
}

impl FileQc {
    /// Compact one-line summary for the batch progress table.
    pub fn compact_summary(&self) -> String {
        if self.skipped_existing {
            return "skipped (already exists)".to_string();
        }
        let mut parts = Vec::new();
        if self.bad_interp > 0 {
            parts.push(format!("{} bad interp", self.bad_interp));
        }
        if self.bad_unrepaired > 0 {
            parts.push(format!("{} unrep", self.bad_unrepaired));
        }
        if let Some(k) = self.zapline_removed {
            parts.push(format!("ZL -{k}"));
        }
        if let Some(mod_pct) = self.asr_modified_pct {
            if let Some(var_pct) = self.asr_var_retained_pct {
                parts.push(format!("ASR {mod_pct:.1}% · {var_pct:.0}% var"));
            } else {
                parts.push(format!("ASR {mod_pct:.1}%"));
            }
        } else if self.asr_calibrated == Some(false) {
            parts.push("ASR skipped".into());
        }
        if let Some(k) = self.ica_rejected {
            parts.push(format!("ICA -{k}"));
        }
        if self.elapsed_s > 0.0 {
            parts.push(format!("{:.1}s", self.elapsed_s));
        }
        parts.join(" · ")
    }
}

/// One recording's outcome.
#[derive(Clone)]
pub(crate) struct FileStatus {
    /// The recording's file name (for the progress list).
    pub name:   String,
    /// Original recording (retained so "Retry failed" can re-run failed items).
    pub recording: Recording,
    /// The written output path, or an error message.
    pub result: Result<PathBuf, String>,
    /// Quantitative QC summary for this file.
    pub qc:     FileQc,
}

/// Progress messages from the worker thread to the UI.
pub(crate) enum BatchMsg {
    Started { total: usize },
    File    { status: FileStatus },
    Done    { qc_path: Option<PathBuf>, cancelled: bool },
}

/// Fast preflight summary of a BIDS dataset (parsed from `_eeg.json` sidecars +
/// filenames only — no signal I/O).
#[derive(Clone, Debug, Default)]
pub(crate) struct DatasetSummary {
    pub supported:   usize,
    pub unsupported: usize,
    pub tasks:       Vec<String>,
    pub sessions:    Vec<String>,
    /// `(rounded_hz, count)` sorted ascending.
    pub powerlines:  Vec<(u32, usize)>,
    /// `(rounded_sfreq, count)` sorted ascending.
    pub sfreqs:      Vec<(u32, usize)>,
}

/// Scan a dataset's recordings for tasks, sessions, supported counts, and
/// `PowerLineFrequency` / `SamplingFrequency` heterogeneity.
pub(crate) fn scan_dataset_summary(recordings: &[Recording]) -> DatasetSummary {
    let mut supported = 0usize;
    let mut unsupported = 0usize;
    let mut tasks = std::collections::BTreeSet::new();
    let mut sessions = std::collections::BTreeSet::new();
    let mut pls: BTreeMap<u32, usize> = BTreeMap::new();
    let mut sfs: BTreeMap<u32, usize> = BTreeMap::new();

    for rec in recordings {
        if rec.is_supported() { supported += 1; } else { unsupported += 1; }
        if let Some(t) = &rec.entities.task { tasks.insert(t.clone()); }
        if let Some(s) = &rec.entities.ses  { sessions.insert(s.clone()); }
        if !rec.sidecars.eeg_json.is_empty() {
            let eeg = crate::io::bids::sidecar::parse_eeg_json(&rec.sidecars.eeg_json);
            if let Some(pl) = eeg.power_line_frequency.filter(|&v| v.is_finite() && v > 0.0) {
                *pls.entry(pl.round() as u32).or_insert(0) += 1;
            }
            if let Some(sf) = eeg.sampling_frequency.filter(|&v| v.is_finite() && v > 0.0) {
                *sfs.entry(sf.round() as u32).or_insert(0) += 1;
            }
        }
    }
    DatasetSummary {
        supported,
        unsupported,
        tasks:      tasks.into_iter().collect(),
        sessions:   sessions.into_iter().collect(),
        powerlines: pls.into_iter().collect(),
        sfreqs:     sfs.into_iter().collect(),
    }
}

/// Filter for the batch results table.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum ResultFilter {
    #[default]
    All,
    Warnings,
    Failed,
}

/// The batch dialog + run state on `App`: a config phase (`job` is `None`) then a
/// running/done phase (`job` is `Some`).
pub(crate) struct Batch {
    /// Index into `App.datasets` (revalidated at run time).
    pub dataset_idx:    usize,
    pub dataset_name:   String,
    /// The dataset root (derivatives are written under `root/derivatives/…`).
    pub root:           PathBuf,
    /// Pipeline / `desc-` label being edited in the dialog.
    pub pipeline_buf:   String,
    /// `true` = write a BIDS derivatives tree; `false` = a flat folder (`flat_dir`).
    pub derivatives:    bool,
    pub flat_dir:       Option<PathBuf>,
    pub format:         BatchFormat,
    pub overwrite:      bool,
    pub write_sidecars: bool,
    pub max_workers:    Option<usize>,
    /// Preflight dataset summary computed once when the dialog opens.
    pub summary:        DatasetSummary,
    /// Selected recording indices (into `ds.recordings`).
    pub selected:       HashSet<usize>,
    /// Optional quick task / session filters (`None` = all).
    pub filter_task:    Option<String>,
    pub filter_session: Option<String>,
    pub show_rec_list:  bool,
    /// The in-flight job, once Run is pressed.
    pub job:            Option<BatchJob>,
}

/// A running (or finished) batch job: the progress channel, cancel handle, and results.
pub(crate) struct BatchJob {
    pub rx:         std::sync::mpsc::Receiver<BatchMsg>,
    pub cancel:     Arc<AtomicBool>,
    pub started_at: Instant,
    pub out_dir:    PathBuf,
    pub qc_path:    Option<PathBuf>,
    pub total:      usize,
    pub statuses:   Vec<FileStatus>,
    pub done:       bool,
    pub cancelled:  bool,
    pub filter:     ResultFilter,
}

/// Run `recipe` over `recordings` using bounded worker concurrency and cooperative
/// cancellation, writing provenance (`dataset_description.json`, `recipe.json`,
/// `methods.txt`), outputs + optional BIDS Derivatives sidecars, and `batch_qc.tsv`.
pub(crate) fn run(
    recipe:     Recipe,
    recordings: Vec<Recording>,
    root:       PathBuf,
    opts:       BatchOptions,
    cancel:     Arc<AtomicBool>,
    tx:         Sender<BatchMsg>,
) {
    let supported: Vec<Recording> = recordings.into_iter().filter(|r| r.is_supported()).collect();
    let total = supported.len();
    let _ = tx.send(BatchMsg::Started { total });

    let out_root = provenance_dir(&root, &opts.layout, &opts.pipeline);
    let _ = write_provenance(&root, &opts.layout, &opts.pipeline, &recipe);

    // Pick bounded concurrency: heavy whole-recording ops (ZapLine, ASR, ICA) already
    // saturate all CPU cores internally via rayon and hold full-recording f64 buffers,
    // so running 1 file at a time in Auto mode prevents OOM & nested-rayon thrashing.
    let heavy = recipe.zapline.enabled || recipe.asr.enabled || recipe.ica.enabled;
    let cpus = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2);
    let n_workers = match opts.max_workers {
        Some(k) => k.clamp(1, 8),
        None    => if heavy { 1 } else { cpus.min(2).max(1) },
    }
    .min(total.max(1));

    let next_idx = AtomicUsize::new(0);
    let collected: Mutex<Vec<FileStatus>> = Mutex::new(Vec::with_capacity(total));

    std::thread::scope(|s| {
        for _ in 0..n_workers {
            let tx = tx.clone();
            let cancel = Arc::clone(&cancel);
            let recipe = &recipe;
            let supported = &supported;
            let root = &root;
            let opts = &opts;
            let next_idx = &next_idx;
            let collected = &collected;
            s.spawn(move || {
                loop {
                    if cancel.load(Ordering::Relaxed) { break; }
                    let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                    if idx >= supported.len() { break; }
                    let status = process_recording(recipe, &supported[idx], root, opts, &cancel);
                    if cancel.load(Ordering::Relaxed) && status.result.is_err() {
                        break;
                    }
                    collected.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
                        .push(status.clone());
                    if tx.send(BatchMsg::File { status }).is_err() {
                        cancel.store(true, Ordering::Relaxed);
                        break;
                    }
                }
            });
        }
    });

    let statuses = collected.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner);
    let qc_path = write_batch_qc(&out_root, &statuses).ok();
    let was_cancelled = cancel.load(Ordering::Relaxed);
    let _ = tx.send(BatchMsg::Done { qc_path, cancelled: was_cancelled });
}

/// Process one recording end-to-end, returning its status + QC (never panics).
fn process_recording(
    recipe: &Recipe,
    rec:    &Recording,
    root:   &Path,
    opts:   &BatchOptions,
    cancel: &Arc<AtomicBool>,
) -> FileStatus {
    let name = rec.file_name().to_string();
    let t0 = Instant::now();
    let mut qc = FileQc::default();
    let result = process_inner(recipe, rec, root, opts, cancel, &mut qc);
    qc.elapsed_s = t0.elapsed().as_secs_f64();
    FileStatus { name, recording: rec.clone(), result, qc }
}

fn process_inner(
    recipe: &Recipe,
    rec:    &Recording,
    root:   &Path,
    opts:   &BatchOptions,
    cancel: &AtomicBool,
    qc:     &mut FileQc,
) -> Result<PathBuf, String> {
    if cancel.load(Ordering::Relaxed) {
        return Err("cancelled".into());
    }
    let out = output_path(root, &opts.layout, rec, &opts.pipeline, opts.format);
    if !opts.overwrite && out.is_file() {
        qc.skipped_existing = true;
        return Ok(out);
    }

    // 1. Open the source (`bdf`, `edf`, or BrainVision `vhdr`).
    let source: Arc<dyn FiniteSource> = match rec.ext() {
        "bdf" | "edf" => Arc::new(
            crate::io::bdf::BdfReader::open(&rec.path).map_err(|e| e.to_string())?,
        ),
        "vhdr" => Arc::new(
            crate::io::brainvision::BrainVisionReader::open(&rec.path).map_err(|e| e.to_string())?,
        ),
        other => return Err(format!("unsupported format .{other}")),
    };
    let sc = rec.load_sidecars();
    let names = source.channel_names().to_vec();
    qc.sfreq_in = source.sfreq();
    qc.duration_s = source.duration_s();
    qc.n_ch_in = names.len();

    // 2. Build edits: BIDS sidecars + portable recipe resolution.
    let mut edits = Edits::default();
    if !sc.channels.is_empty() { edits.seed_channels(&names, &sc.channels); }
    if let Some(events) = &sc.events {
        edits.seed_annotations(events);
    } else {
        let embedded = source.annotations();
        if !embedded.is_empty() {
            edits.seed_annotations(&embedded);
        }
    }
    let file_line_hz = sc.eeg.power_line_frequency;
    let apply_warns = recipe.apply_to_named(&mut edits, &names, file_line_hz, opts.app_mains_hz);
    qc.warnings.extend(apply_warns);

    // 3. Authoritative channel metadata + BIDS `status = bad` flags (shared with Document).
    let base_meta: Vec<ChannelMeta> = source.channel_meta()
        .map(<[_]>::to_vec)
        .unwrap_or_else(|| names.iter().map(|n| ChannelMeta::eeg(n)).collect());
    let (resolved_meta, bids_bad) = if sc.channels.is_empty() {
        (base_meta, Vec::new())
    } else {
        crate::io::bids::resolve_channel_meta(&names, &base_meta, &sc.channels)
    };
    let effective_meta = edits.effective_meta(&resolved_meta);
    let kind_overrides: Vec<ChannelKind> = effective_meta.iter().map(|m| m.kind).collect();
    let eeg_mask: Vec<bool> = kind_overrides.iter().map(|&k| k == ChannelKind::Eeg).collect();
    qc.n_eeg = eeg_mask.iter().filter(|&&b| b).count();
    qc.bad_bids = bids_bad.len();

    let electrodes = (!sc.electrodes.is_empty())
        .then(|| crate::topo::place_measured(&sc.electrodes));
    let positions = crate::interp::positions_for(&names, electrodes.as_ref());
    let line_hz = file_line_hz.unwrap_or(opts.app_mains_hz.max(10.0));

    // 4. Bad channels: honor `BadChannelStep` source (`AutoAndBids` / `AutoOnly` / `BidsOnly`),
    //    PREP criteria, and `max_bad_frac` safety cap.
    let mut bad_all: Vec<usize> = Vec::new();
    if recipe.bad_channels.enabled {
        let use_bids = matches!(recipe.bad_channels.source, BadChannelSource::AutoAndBids | BadChannelSource::BidsOnly);
        let use_auto = matches!(recipe.bad_channels.source, BadChannelSource::AutoAndBids | BadChannelSource::AutoOnly);
        if use_bids {
            bad_all.extend(&bids_bad);
        }
        if use_auto {
            if cancel.load(Ordering::Relaxed) { return Err("cancelled".into()); }
            let auto_bad = resolve_bad_channels_with(
                &*source, &edits.filters, edits.filter_scope, &kind_overrides,
                &names, electrodes.as_ref(), &eeg_mask, line_hz, recipe.bad_channels.criteria,
            );
            qc.bad_auto = auto_bad.len();
            let max_allowed = ((qc.n_eeg as f64) * recipe.bad_channels.max_bad_frac).ceil() as usize;
            if qc.n_eeg > 0 && auto_bad.len() > max_allowed {
                qc.warnings.push(format!(
                    "Auto bad-channel detection flagged {}/{} EEG channels (exceeds {:.0}% cap) — skipped auto-interp",
                    auto_bad.len(), qc.n_eeg, recipe.bad_channels.max_bad_frac * 100.0,
                ));
            } else {
                bad_all.extend(auto_bad);
            }
        }
        bad_all.sort_unstable();
        bad_all.dedup();
        if !bad_all.is_empty() {
            edits.set_bad_channels(bad_all.clone());
        }
    } else if !bids_bad.is_empty() && !recipe.bad_channels.clear_when_disabled {
        // Record BIDS bad count in QC; leave untouched unless stage enabled.
    }

    // Track which bad channels can actually be spline-interpolated vs unpositioned.
    let bad_set: HashSet<usize> = bad_all.iter().copied().collect();
    let n_good_pos = (0..names.len())
        .filter(|i| eeg_mask[*i] && !bad_set.contains(i) && positions.get(*i).copied().flatten().is_some())
        .count();
    let mut interp_set: HashSet<usize> = HashSet::new();
    let mut unrep_set: HashSet<usize> = HashSet::new();
    for &b in &bad_all {
        if eeg_mask.get(b).copied().unwrap_or(false)
            && n_good_pos >= 3
            && positions.get(b).copied().flatten().is_some()
        {
            interp_set.insert(b);
        } else {
            unrep_set.insert(b);
        }
    }
    qc.bad_interp = interp_set.len();
    qc.bad_unrepaired = unrep_set.len();
    if qc.bad_unrepaired > 0 {
        qc.warnings.push(format!(
            "{} bad channel(s) could not be spline-interpolated (no 3D position or <3 good neighbors)",
            qc.bad_unrepaired,
        ));
    }

    // 5. Shared `car_ref_mask` (excludes un-interpolatable bad channels from CAR / CSD!).
    let car_mask = crate::io::bids::car_ref_mask(&effective_meta, &bad_all, &positions);

    let interp_plan = edits.interp.as_ref().filter(|s| !s.is_empty()).map(|spec| {
        spec.compile_scoped(&names, &positions, Some(&eeg_mask))
    });
    let mut montage_plan = edits.montage.as_ref()
        .map(|spec| spec.compile_full(&names, Some(&car_mask), Some(&positions)));
    let is_csd = edits.montage.as_ref().is_some_and(|m| m.is_csd())
        && car_mask.iter().zip(&positions).filter(|(&ok, p)| ok && p.is_some()).count() >= 4;

    // 6. Materialized whole-signal cleaning: ZapLine-plus → ASR (both exclude bad & non-EEG).
    if cancel.load(Ordering::Relaxed) { return Err("cancelled".into()); }
    let cleaned = resolve_cleaned_with_qc(&source, &edits, &eeg_mask, Some(cancel), qc)?;

    // 7. Optional Auto-ICA (decomposes post-cleaned + post-interp/montage scalp EEG,
    //    auto-rejects selected biophysical artifact classes, composes into `montage_plan`).
    if recipe.ica.enabled && recipe.ica.reject.any() {
        if cancel.load(Ordering::Relaxed) { return Err("cancelled".into()); }
        let ica_source: Arc<dyn FiniteSource> = match &cleaned {
            Some(ch) => Arc::new(crate::io::mem::MemSource::new(Arc::new(
                crate::asr::AsrClean {
                    channels: ch.clone(),
                    names: names.clone(),
                    sfreq: source.sfreq(),
                    duration_s: source.duration_s(),
                },
            ))),
            None => source.clone(),
        };
        let base_plan: Vec<crate::montage::MontageChannel> = match (&montage_plan, &interp_plan) {
            (Some(m), Some(i)) => crate::interp::compose(m, i),
            (Some(m), None)    => m.clone(),
            (None, Some(i))    => i.clone(),
            (None, None)       => names.iter().enumerate()
                .map(|(i, n)| crate::montage::MontageChannel { name: n.clone(), terms: vec![(i, 1.0)] })
                .collect(),
        };
        let replaces = edits.montage.as_ref().is_some_and(|m| m.replaces_channels());
        let fit_cols: Vec<usize> = if replaces {
            (0..base_plan.len()).collect()
        } else {
            let eeg: Vec<usize> = (0..base_plan.len())
                .filter(|&i| kind_overrides.get(i).copied() == Some(ChannelKind::Eeg))
                .collect();
            if eeg.len() >= 2 { eeg } else {
                (0..base_plan.len())
                    .filter(|&i| kind_overrides.get(i).is_some_and(|k| k.is_electrophys()))
                    .collect()
            }
        };
        let aux_eog: Vec<usize> = if replaces { Vec::new() } else {
            (0..base_plan.len()).filter(|&i| kind_overrides.get(i).copied() == Some(ChannelKind::Eog)).collect()
        };
        let aux_ecg: Vec<usize> = if replaces { Vec::new() } else {
            (0..base_plan.len()).filter(|&i| kind_overrides.get(i).copied() == Some(ChannelKind::Ecg)).collect()
        };
        let fit_pos: Vec<Option<[f32; 2]>> = fit_cols.iter().map(|&c| {
            let nm = &base_plan[c].name;
            electrodes.as_ref()
                .and_then(|m| m.get(&crate::topo::match_key(nm)).copied())
                .or_else(|| crate::topo::lookup(nm))
                .map(|e| e.pos2)
        }).collect();
        let fmask = edits.filter_scope.mask_kinds(
            (0..base_plan.len()).map(|i| kind_overrides.get(i).copied().unwrap_or(ChannelKind::Eeg))
        );
        if let Some(outcome) = crate::ica::fit_and_classify_auto(
            &*ica_source, &base_plan, &fit_cols, &aux_eog, &aux_ecg, &fit_pos,
            &edits.filters, fmask, recipe.ica.method, recipe.ica.n_components,
            line_hz, Some(cancel),
        ) {
            let rejected: Vec<usize> = outcome.scores.iter().enumerate()
                .filter(|(_, sc)| recipe.ica.reject.matches(sc.class))
                .map(|(i, _)| i)
                .collect();
            let var_rem: f64 = rejected.iter()
                .filter_map(|&i| outcome.var_explained.get(i))
                .sum::<f64>() * 100.0;
            qc.ica_rejected = Some(rejected.len());
            qc.ica_var_removed_pct = Some(var_rem);
            if !outcome.converged {
                qc.warnings.push(format!("ICA did not fully converge in {} iterations", outcome.n_iter));
            }
            if !rejected.is_empty() {
                let disp_names: Vec<String> = base_plan.iter().map(|c| c.name.clone()).collect();
                let ica_spec = crate::ica::IcaSpec { model: outcome.model, rejected };
                let ica_plan = ica_spec.compile(&disp_names);
                // Compose `ica_plan` over `montage_plan` (remember `bake` applies `interp` then `montage`).
                montage_plan = Some(match &montage_plan {
                    Some(m) => crate::interp::compose(&ica_plan, m),
                    None    => ica_plan,
                });
            }
        } else if cancel.load(Ordering::Relaxed) {
            return Err("cancelled".into());
        } else {
            qc.warnings.push("Auto-ICA skipped (too few channels or solver failed)".into());
        }
    }

    // 8. Channel retention projection (honoring `recipe.output.channel_policy`).
    let proj: Option<Vec<(usize, String)>> = if edits.montage.as_ref().is_some_and(|m| m.replaces_channels()) {
        None
    } else {
        match recipe.output.channel_policy {
            ChannelPolicy::BidsVisible => edits.visible_projection(names.len()),
            ChannelPolicy::All         => None,
            ChannelPolicy::EegOnly     => {
                let v: Vec<(usize, String)> = names.iter().enumerate()
                    .filter(|(i, _)| kind_overrides.get(*i).copied() == Some(ChannelKind::Eeg))
                    .map(|(i, n)| (i, n.clone()))
                    .collect();
                (!v.is_empty()).then_some(v)
            }
            ChannelPolicy::ElectrophysOnly => {
                let v: Vec<(usize, String)> = names.iter().enumerate()
                    .filter(|(i, _)| kind_overrides.get(*i).is_some_and(|k| k.is_electrophys()))
                    .map(|(i, n)| (i, n.clone()))
                    .collect();
                (!v.is_empty()).then_some(v)
            }
        }
    };

    // 9. Bake (using authoritative BIDS channel kinds!) → write.
    if cancel.load(Ordering::Relaxed) { return Err("cancelled".into()); }
    let data = crate::io::bake::bake_with_kinds(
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
        Some(&kind_overrides),
    ).map_err(|e| e.to_string())?;
    qc.sfreq_out = data.sfreq;
    qc.n_ch_out = data.channels.len();

    if let Some(parent) = out.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let anns = edits.annotations_io();
    crate::io::writer::write(&out, &data, &anns).map_err(|e| e.to_string())?;

    // 10. BIDS Derivatives 1.8+ companion sidecars (`_eeg.json`, `_channels.tsv`, `_events.tsv`).
    if opts.write_sidecars {
        let _ = write_derivative_sidecars(
            &out, root, rec, &sc, &data, &anns, recipe, &interp_set, &unrep_set, proj.as_deref(),
        );
    }

    Ok(out)
}

/// Re-run bad-channel detection on `source` using authoritative channel kinds and
/// selectable PREP `criteria`.
#[allow(clippy::too_many_arguments)]
fn resolve_bad_channels_with(
    source:         &dyn SignalSource,
    filters:        &[crate::dsp::FilterSpec],
    filter_scope:   crate::dsp::FilterScope,
    channel_kinds:  &[ChannelKind],
    names:          &[String],
    electrodes:     Option<&std::collections::HashMap<String, crate::topo::Electrode>>,
    eeg_mask:       &[bool],
    line_hz:        f64,
    criteria:       detect::BadCriteria,
) -> Vec<usize> {
    const BUDGET_S: f64 = 60.0;
    const WINDOW_S: f64 = 20.0;
    let sfreq = source.sfreq();
    let positions = crate::interp::positions_for(names, electrodes);
    let mask = filter_scope.mask_kinds(channel_kinds.iter().copied());
    let chain = crate::dsp::FilterChain::design(filters, sfreq).with_mask(mask);

    let (data, window_lens) = detect::sample_filtered_windows(source, &chain, BUDGET_S, WINDOW_S);
    let metrics = detect::detect(&DetectInput {
        names, data: &data, fs: sfreq as f64, positions: &positions, line_hz,
        eligible: Some(eeg_mask), window_lens: &window_lens,
    });
    detect::suggested_bad_with(&metrics, criteria)
}

/// Calibration mode for [`asr_clean_scoped`] / [`asr_clean_in_memory`].
#[derive(Clone, Copy, Debug)]
pub(crate) enum AsrCalibMode {
    /// Automatic EEGLAB `clean_windows` selection across up to 300 s of the recording.
    AutoClean,
    /// User-specified manual `[start, end)` sample range.
    Manual { start: usize, end: usize },
}

/// Run whole-recording ZapLine-plus and/or ASR on `source`, populating `qc` and
/// honoring cooperative cancellation.
fn resolve_cleaned_with_qc(
    source:   &Arc<dyn FiniteSource>,
    edits:    &Edits,
    eeg_mask: &[bool],
    cancel:   Option<&AtomicBool>,
    qc:       &mut FileQc,
) -> Result<Option<Vec<Vec<f32>>>, String> {
    let asr_spec = edits.asr.filter(|s| s.enabled);
    let zap_spec = edits.zapline.filter(|s| s.enabled);
    if asr_spec.is_none() && zap_spec.is_none() {
        return Ok(None);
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

    let record_zap = |zrep: Option<crate::dsp::ZapLineReport>, qc: &mut FileQc| {
        if let Some(r) = zrep {
            qc.zapline_removed = Some(r.removed_components.iter().copied().max().unwrap_or(0));
            qc.zapline_snr_before = Some(r.snr_before_db);
            qc.zapline_snr_after = Some(r.snr_after_db);
        } else {
            qc.warnings.push("ZapLine-plus skipped (<3 good EEG channels or above Nyquist)".into());
        }
    };
    let record_asr = |rep: &crate::asr::AsrReport, qc: &mut FileQc| {
        qc.asr_calibrated = Some(rep.calibrated);
        if rep.calibrated {
            if let crate::asr::AsrCalibSummary::AutoClean { clean_s, .. } = rep.calib {
                qc.asr_clean_s = Some(clean_s);
            }
            let mod_pct = if rep.windows_total > 0 {
                100.0 * rep.windows_modified as f64 / rep.windows_total as f64
            } else { 0.0 };
            qc.asr_modified_pct = Some(mod_pct);
            qc.asr_var_retained_pct = Some(rep.var_retained_pct);
            if rep.var_retained_pct < 80.0 {
                qc.warnings.push(format!(
                    "ASR retained only {:.1}% variance (heavy artifact removal)",
                    rep.var_retained_pct,
                ));
            }
        } else {
            qc.warnings.push(rep.note.clone().unwrap_or_else(|| "ASR calibration failed".into()));
        }
    };

    match (zap_spec, asr_spec) {
        (Some(z), Some(spec)) => {
            let mut channels = source.read_raw(0, total);
            let zrep = zapline_clean_scoped_cancel(&mut channels, &good_eeg, fs, z, None, cancel)
                .ok_or_else(|| "cancelled".to_string())?;
            record_zap(zrep, qc);
            let Some((cleaned, arep)) = asr_clean_in_memory(
                channels, &good_eeg, n_excluded_bad, n_excluded_other,
                calib_mode(spec), fs, spec.cutoff, spec.metric,
                crate::asr::AsrParams::default(), None, (0, 100), cancel, None,
            ) else {
                return Err("cancelled".into());
            };
            record_asr(&arep, qc);
            Ok(Some(cleaned))
        }
        (Some(z), None) => {
            let mut channels = source.read_raw(0, total);
            let zrep = zapline_clean_scoped_cancel(&mut channels, &good_eeg, fs, z, None, cancel)
                .ok_or_else(|| "cancelled".to_string())?;
            record_zap(zrep, qc);
            Ok(Some(channels))
        }
        (None, Some(spec)) => {
            let Some((cleaned, arep)) = asr_clean_scoped(
                source, &good_eeg, n_excluded_bad, n_excluded_other,
                calib_mode(spec), fs, spec.cutoff, spec.metric,
                crate::asr::AsrParams::default(), None, (0, 100), cancel, None,
            ) else {
                return Err("cancelled".into());
            };
            record_asr(&arep, qc);
            Ok(Some(cleaned))
        }
        (None, None) => Ok(None),
    }
}

/// Apply ZapLine / ZapLine-plus in place to the `eeg` source channels of `channels`,
/// leaving non-EEG channels completely untouched.  Shared with interactive `loader.rs`.
pub(crate) fn zapline_clean_scoped(
    channels: &mut [Vec<f32>],
    eeg:      &[usize],
    fs:       f64,
    spec:     super::edits::ZapLineSpec,
    progress: Option<&std::sync::atomic::AtomicU32>,
) -> Option<crate::dsp::ZapLineReport> {
    zapline_clean_scoped_cancel(channels, eeg, fs, spec, progress, None).flatten()
}

/// Cancellable variant of [`zapline_clean_scoped`]: returns `None` if cancelled,
/// `Some(None)` if skipped (disabled / < 3 EEG / above Nyquist), or `Some(Some(report))`.
pub(crate) fn zapline_clean_scoped_cancel(
    channels: &mut [Vec<f32>],
    eeg:      &[usize],
    fs:       f64,
    spec:     super::edits::ZapLineSpec,
    progress: Option<&std::sync::atomic::AtomicU32>,
    cancel:   Option<&AtomicBool>,
) -> Option<Option<crate::dsp::ZapLineReport>> {
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) { return None; }
    if !spec.enabled || eeg.len() < 3 || channels.is_empty() || fs <= 2.0 * spec.line_hz {
        return Some(None);
    }
    let rows: Vec<usize> = eeg.iter().copied().filter(|&c| c < channels.len()).collect();
    if rows.len() < 3 {
        return Some(None);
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
    let (cleaned, report) = crate::dsp::zapline_clean_with_cancel(&eeg_f64, fs, &cfg, progress, cancel)?;
    for (&c, clean_row) in rows.iter().zip(cleaned.iter()) {
        for (dst, &src) in channels[c].iter_mut().zip(clean_row.iter()) {
            *dst = src as f32;
        }
    }
    Some(Some(report))
}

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

// ── Output Paths, Sidecars & Provenance ──────────────────────────────────────

pub(crate) fn provenance_dir(root: &Path, layout: &OutputLayout, pipeline: &str) -> PathBuf {
    match layout {
        OutputLayout::Derivatives => root.join("derivatives").join(pipeline),
        OutputLayout::Flat(folder) => folder.clone(),
    }
}

fn output_path(
    root:     &Path,
    layout:   &OutputLayout,
    rec:      &Recording,
    pipeline: &str,
    format:   BatchFormat,
) -> PathBuf {
    let ext = format.ext();
    match layout {
        OutputLayout::Derivatives => {
            let e = &rec.entities;
            let mut dir = root.join("derivatives").join(pipeline);
            if let Some(sub) = &e.sub { dir.push(format!("sub-{sub}")); }
            if let Some(ses) = &e.ses { dir.push(format!("ses-{ses}")); }
            dir.push("eeg");
            dir.join(format!("{}_desc-{pipeline}_eeg.{ext}", entity_stem(e)))
        }
        OutputLayout::Flat(folder) => {
            let stem = Path::new(rec.file_name()).file_stem()
                .and_then(|s| s.to_str()).unwrap_or("recording");
            folder.join(format!("{stem}_desc-{pipeline}.{ext}"))
        }
    }
}

/// Reassemble all BIDS entities (`sub..split`) into a filename stem.
fn entity_stem(e: &Entities) -> String {
    let mut parts = Vec::new();
    for (k, v) in [
        ("sub", &e.sub), ("ses", &e.ses), ("task", &e.task), ("acq", &e.acq),
        ("run", &e.run), ("recording", &e.recording), ("space", &e.space), ("split", &e.split),
    ] {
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

/// Write dataset-level provenance: `dataset_description.json` (BIDS Derivatives 1.8+),
/// `recipe.json`, and `methods.txt`.
fn write_provenance(root: &Path, layout: &OutputLayout, pipeline: &str, recipe: &Recipe) -> Result<(), String> {
    let dir = provenance_dir(root, layout, pipeline);
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    if matches!(layout, OutputLayout::Derivatives) {
        let dd = serde_json::json!({
            "Name": pipeline,
            "BIDSVersion": "1.8.0",
            "DatasetType": "derivative",
            "GeneratedBy": [{
                "Name": "Phasic",
                "Version": env!("CARGO_PKG_VERSION"),
                "Description": if recipe.description.is_empty() {
                    format!("Reproducible EEG preprocessing recipe: {}", recipe.name)
                } else {
                    recipe.description.clone()
                },
            }],
            "SourceDatasets": [{ "URL": root.file_name().and_then(|n| n.to_str()).unwrap_or("raw") }],
        });
        let json = serde_json::to_string_pretty(&dd).map_err(|e| e.to_string())?;
        std::fs::write(dir.join("dataset_description.json"), json).map_err(|e| e.to_string())?;
    }
    let recipe_json = serde_json::to_string_pretty(recipe).map_err(|e| e.to_string())?;
    std::fs::write(dir.join("recipe.json"), recipe_json).map_err(|e| e.to_string())?;
    std::fs::write(dir.join("methods.txt"), recipe.methods_text()).map_err(|e| e.to_string())?;
    Ok(())
}

/// Write BIDS Derivatives 1.8+ companion sidecars (`_eeg.json`, `_channels.tsv`,
/// `_events.tsv`) alongside a processed output recording.
#[allow(clippy::too_many_arguments)]
fn write_derivative_sidecars(
    out_path:   &Path,
    root:       &Path,
    rec:        &Recording,
    sc:         &crate::io::bids::Sidecars,
    data:       &crate::io::ExportData,
    anns:       &[crate::io::Annotation],
    recipe:     &Recipe,
    interp_set: &HashSet<usize>,
    unrep_set:  &HashSet<usize>,
    proj:       Option<&[(usize, String)]>,
) -> Result<(), String> {
    let dir = out_path.parent().ok_or_else(|| "missing output dir".to_string())?;
    let stem = out_path.file_stem().and_then(|s| s.to_str()).unwrap_or("recording");
    let prefix = stem.strip_suffix("_eeg").unwrap_or(stem);

    // 1. `_eeg.json`
    let mut n_eeg = 0usize;
    let mut n_eog = 0usize;
    let mut n_ecg = 0usize;
    let mut n_emg = 0usize;
    let mut n_misc = 0usize;
    for ch in &data.channels {
        match ch.kind {
            ChannelKind::Eeg => n_eeg += 1,
            ChannelKind::Eog => n_eog += 1,
            ChannelKind::Ecg => n_ecg += 1,
            ChannelKind::Emg => n_emg += 1,
            _                => n_misc += 1,
        }
    }
    let ref_desc = match &recipe.montage {
        Some(m) => m.short_label(),
        None    => sc.eeg.eeg_reference.clone().unwrap_or_else(|| "n/a".into()),
    };
    let rel_src = rec.path.strip_prefix(root)
        .map(|p| format!("bids:raw:{}", p.to_string_lossy().replace('\\', "/")))
        .unwrap_or_else(|_| rec.file_name().to_string());
    let dur_s = if data.sfreq > 0.0 { data.n_samples as f64 / data.sfreq as f64 } else { 0.0 };
    let eeg_json = serde_json::json!({
        "TaskName": sc.eeg.task_name.as_deref().or(rec.entities.task.as_deref()).unwrap_or("n/a"),
        "SamplingFrequency": data.sfreq,
        "PowerLineFrequency": sc.eeg.power_line_frequency.map(|v| serde_json::json!(v)).unwrap_or_else(|| serde_json::json!("n/a")),
        "EEGReference": ref_desc,
        "Manufacturer": sc.eeg.manufacturer.as_deref().unwrap_or("n/a"),
        "RecordingDuration": dur_s,
        "RecordingType": "continuous",
        "EEGChannelCount": n_eeg,
        "EOGChannelCount": n_eog,
        "ECGChannelCount": n_ecg,
        "EMGChannelCount": n_emg,
        "MiscChannelCount": n_misc,
        "Sources": [rel_src],
        "SoftwareFilters": {
            "PhasicRecipe": {
                "Name": recipe.name,
                "ActiveStages": recipe.pipeline_chips(),
            }
        }
    });
    let json_txt = serde_json::to_string_pretty(&eeg_json).map_err(|e| e.to_string())?;
    std::fs::write(dir.join(format!("{prefix}_eeg.json")), json_txt).map_err(|e| e.to_string())?;

    // 2. `_channels.tsv`
    let mut ch_tsv = String::from("name\ttype\tunits\tsampling_frequency\tstatus\tstatus_description\n");
    for (out_i, ch) in data.channels.iter().enumerate() {
        let src_idx = proj.and_then(|p| p.get(out_i).map(|(s, _)| *s)).unwrap_or(out_i);
        let kind_str = match ch.kind {
            ChannelKind::Eeg   => "EEG",
            ChannelKind::Eog   => "EOG",
            ChannelKind::Ecg   => "ECG",
            ChannelKind::Emg   => "EMG",
            ChannelKind::Resp  => "RESP",
            ChannelKind::Ppg   => "PPG",
            ChannelKind::Eda   => "EDA",
            ChannelKind::Audio => "AUDIO",
            _                  => "MISC",
        };
        let unit_str = if ch.unit.is_empty() { "n/a" } else { ch.unit.as_str() };
        let (status, desc) = if unrep_set.contains(&src_idx) {
            ("bad", "uninterpolated")
        } else if interp_set.contains(&src_idx) {
            ("good", "interpolated")
        } else {
            ("good", "n/a")
        };
        ch_tsv.push_str(&format!(
            "{}\t{}\t{}\t{:.4}\t{}\t{}\n",
            ch.name, kind_str, unit_str, data.sfreq, status, desc,
        ));
    }
    std::fs::write(dir.join(format!("{prefix}_channels.tsv")), ch_tsv).map_err(|e| e.to_string())?;

    // 3. `_events.tsv` (when non-empty)
    if !anns.is_empty() {
        let mut ev_tsv = String::from("onset\tduration\ttrial_type\n");
        for a in anns {
            let txt = a.text.replace(['\t', '\r', '\n'], " ");
            ev_tsv.push_str(&format!("{:.6}\t{:.6}\t{}\n", a.onset_s, a.duration_s, txt));
        }
        std::fs::write(dir.join(format!("{prefix}_events.tsv")), ev_tsv).map_err(|e| e.to_string())?;
    }

    Ok(())
}

/// Write a deterministic per-recording QC report (`batch_qc.tsv`).
fn write_batch_qc(dir: &Path, statuses: &[FileStatus]) -> Result<PathBuf, String> {
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let mut rows: Vec<&FileStatus> = statuses.iter().collect();
    rows.sort_by(|a, b| crate::io::bids::natural_cmp(&a.name, &b.name));

    let mut out = String::from(
        "recording\tstatus\tsfreq_in\tsfreq_out\tduration_s\tn_ch_in\tn_ch_out\tn_eeg\t\
         bad_bids\tbad_auto\tbad_interp\tbad_unrepaired\tzapline_removed\tzapline_snr_before_db\t\
         zapline_snr_after_db\tasr_calibrated\tasr_clean_s\tasr_modified_pct\tasr_var_retained_pct\t\
         ica_rejected\tica_var_removed_pct\twarnings\telapsed_s\toutput_path\terror\n"
    );
    let opt_u = |v: Option<usize>| v.map_or("n/a".into(), |x| x.to_string());
    let opt_f = |v: Option<f64>| v.map_or("n/a".into(), |x| format!("{x:.2}"));
    let opt_b = |v: Option<bool>| -> &'static str {
        v.map_or("n/a", |x| if x { "true" } else { "false" })
    };
    for s in rows {
        let status = match &s.result {
            Ok(_) if s.qc.skipped_existing => "skipped",
            Ok(_) if !s.qc.warnings.is_empty() => "warn",
            Ok(_) => "ok",
            Err(_) => "failed",
        };
        let path_str = s.result.as_ref().map(|p| p.display().to_string()).unwrap_or_else(|_| "n/a".into());
        let err_str = s.result.as_ref().err().cloned().unwrap_or_else(|| "n/a".into())
            .replace(['\t', '\r', '\n'], " ");
        let warns = if s.qc.warnings.is_empty() {
            "n/a".to_string()
        } else {
            s.qc.warnings.join("; ").replace(['\t', '\r', '\n'], " ")
        };
        out.push_str(&format!(
            "{}\t{}\t{:.2}\t{:.2}\t{:.2}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.3}\t{}\t{}\n",
            s.name, status, s.qc.sfreq_in, s.qc.sfreq_out, s.qc.duration_s,
            s.qc.n_ch_in, s.qc.n_ch_out, s.qc.n_eeg,
            s.qc.bad_bids, s.qc.bad_auto, s.qc.bad_interp, s.qc.bad_unrepaired,
            opt_u(s.qc.zapline_removed), opt_f(s.qc.zapline_snr_before), opt_f(s.qc.zapline_snr_after),
            opt_b(s.qc.asr_calibrated), opt_f(s.qc.asr_clean_s), opt_f(s.qc.asr_modified_pct),
            opt_f(s.qc.asr_var_retained_pct), opt_u(s.qc.ica_rejected), opt_f(s.qc.ica_var_removed_pct),
            warns, s.qc.elapsed_s, path_str, err_str,
        ));
    }
    let path = dir.join("batch_qc.tsv");
    std::fs::write(&path, out).map_err(|e| e.to_string())?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::bids::SidecarPaths;
    use crate::io::{Annotation, BdfEncoding, ExportChannel, ExportData, SignalSource};
    use crate::recipe::RecipeMontage;

    fn rec(entities: Entities, file: &str) -> Recording {
        Recording { path: PathBuf::from(file), entities, sidecars: SidecarPaths::default() }
    }

    fn default_opts(layout: OutputLayout, pipeline: &str) -> BatchOptions {
        BatchOptions {
            layout,
            pipeline: pipeline.into(),
            format: BatchFormat::Bdf,
            overwrite: true,
            write_sidecars: true,
            max_workers: Some(1),
            app_mains_hz: 50.0,
        }
    }

    #[test]
    fn derivatives_path_nests_by_subject_and_session() {
        let e = Entities {
            sub: Some("01".into()), ses: Some("test".into()),
            task: Some("rest".into()), run: Some("2".into()),
            suffix: Some("eeg".into()), ext: Some("bdf".into()), ..Entities::default()
        };
        let out = output_path(Path::new("/data/ds"), &OutputLayout::Derivatives,
            &rec(e, "sub-01_ses-test_task-rest_run-2_eeg.bdf"), "clean", BatchFormat::Bdf);
        assert_eq!(out, PathBuf::from(
            "/data/ds/derivatives/clean/sub-01/ses-test/eeg/sub-01_ses-test_task-rest_run-2_desc-clean_eeg.bdf"));
    }

    #[test]
    fn derivatives_path_preserves_recording_and_split_and_format() {
        let e = Entities {
            sub: Some("05".into()), recording: Some("a".into()), split: Some("01".into()),
            suffix: Some("eeg".into()), ext: Some("vhdr".into()), ..Entities::default()
        };
        let out = output_path(Path::new("/root"), &OutputLayout::Derivatives,
            &rec(e, "sub-05_recording-a_split-01_eeg.vhdr"), "p1", BatchFormat::BrainVision);
        assert_eq!(out, PathBuf::from(
            "/root/derivatives/p1/sub-05/eeg/sub-05_recording-a_split-01_desc-p1_eeg.vhdr"));
    }

    #[test]
    fn flat_path_uses_source_stem_and_chosen_ext() {
        let e = Entities { sub: Some("01".into()), ext: Some("edf".into()), ..Entities::default() };
        let out = output_path(Path::new("/ignored"), &OutputLayout::Flat(PathBuf::from("/out")),
            &rec(e, "sub-01_task-rest_eeg.edf"), "clean", BatchFormat::Bdf);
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

    fn write_synthetic_bdf(path: &Path, n_ch: usize, n_samp: usize) {
        let enc = BdfEncoding { phys_min: -1000.0, phys_max: 1000.0,
                                dig_min: -8_388_608, dig_max: 8_388_607 };
        let channels = (0..n_ch).map(|c| {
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
        assert_eq!(eeg_indices(&reader, &edits), vec![0]);

        let total = reader.n_samples();
        let orig  = reader.read_raw(0, total);
        let (out, rep) = asr_clean_scoped(
            &reader, &[0], 0, 1,
            AsrCalibMode::Manual { start: 0, end: total }, 100.0, 20.0,
            crate::asr::AsrMetric::Euclidean,
            crate::asr::AsrParams::default(), None, (0, 100), None, None,
        ).expect("not cancelled");
        let _ = std::fs::remove_file(&path);

        assert!(!rep.calibrated);
        assert_eq!(out.len(), 2);
        assert_eq!(out[1], orig[1]);
    }

    #[test]
    fn asr_excludes_flagged_bad_channels_and_runs_after_zapline() {
        let enc = BdfEncoding { phys_min: -5000.0, phys_max: 5000.0,
                                dig_min: -8_388_608, dig_max: 8_388_607 };
        let fs = 200.0_f64;
        let n = 4000usize;
        let mut channels = Vec::new();
        for (c, name) in ["Fp1", "Fp2", "C3", "C4", "O1"].iter().enumerate() {
            let mut s: Vec<f32> = (0..n).map(|i| {
                let t = i as f64 / fs;
                let eeg = 15.0 * (2.0 * std::f64::consts::PI * (8.0 + c as f64) * t).sin()
                    + 40.0 * (2.0 * std::f64::consts::PI * 50.0 * t).sin();
                eeg as f32
            }).collect();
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
        edits.set_bad_channels(vec![4]);
        edits.set_zapline(super::super::edits::ZapLineSpec {
            enabled: true, line_hz: 50.0, adaptive: false, n_remove: Some(1),
        });
        edits.set_asr(super::super::edits::AsrSpec {
            enabled: true, cutoff: 20.0, ..Default::default()
        });
        let eeg_mask = vec![true; 5];
        let mut qc = FileQc::default();
        let cleaned = resolve_cleaned_with_qc(&reader, &edits, &eeg_mask, None, &mut qc)
            .expect("ok").expect("cleaned");
        let _ = std::fs::remove_file(&path);

        assert_eq!(cleaned[4], orig[4]);
        let rms_in: f64 = orig[0].iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
        let rms_out: f64 = cleaned[0].iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
        assert!(rms_out < 0.7 * rms_in);
    }

    #[test]
    fn process_inner_filters_and_montages_end_to_end() {
        let src = std::env::temp_dir().join(format!("phasic_batch_src_{}.bdf", std::process::id()));
        write_synthetic_bdf(&src, 3, 300);
        let out_dir = std::env::temp_dir().join(format!("phasic_batch_out_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&out_dir);

        let recipe = Recipe {
            filters: vec![crate::dsp::FilterSpec {
                kind: crate::dsp::FilterKind::HighPass { cutoff_hz: 1.0, order: 4 }, enabled: true }],
            montage: Some(RecipeMontage::Average),
            ..Recipe::default()
        };
        let opts = default_opts(OutputLayout::Flat(out_dir.clone()), "clean");
        let cancel = AtomicBool::new(false);
        let mut qc = FileQc::default();
        let out = process_inner(&recipe, &bdf_recording(&src), Path::new("/ignored"), &opts, &cancel, &mut qc)
            .expect("pipeline runs");

        assert!(out.exists());
        let reader = crate::io::bdf::BdfReader::open(&out).expect("reopen output");
        assert_eq!(SignalSource::channel_names(&reader).len(), 3);
        assert_eq!(SignalSource::n_samples(&reader), 300);
        let raw = reader.read_raw(0, 300);
        assert!(raw.iter().all(|ch| ch.iter().all(|v| v.is_finite())));

        let _ = std::fs::remove_file(&src);
        let _ = std::fs::remove_dir_all(&out_dir);
    }

    #[test]
    fn batch_processes_brainvision_writes_sidecars_qc_and_skips_existing() {
        let dir = std::env::temp_dir().join(format!("phasic_batch_bv_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let eeg_dir = dir.join("sub-01/eeg");
        std::fs::create_dir_all(&eeg_dir).unwrap();
        let vhdr = eeg_dir.join("sub-01_task-rest_eeg.vhdr");

        let data = ExportData {
            channels: vec![
                ExportChannel { name: "Fp1".into(), unit: "uV".into(), kind: ChannelKind::Eeg,
                                samples: vec![10.0; 200], bdf: None },
                ExportChannel { name: "Cz".into(),  unit: "uV".into(), kind: ChannelKind::Eeg,
                                samples: vec![20.0; 200], bdf: None },
            ],
            sfreq: 100.0, samples_per_record: 0, record_duration_s: 0.0, start: None, n_samples: 200,
        };
        let anns = vec![Annotation { onset_s: 0.5, duration_s: 0.1, text: "stim".into() }];
        crate::io::brainvision::write(&vhdr, &data, &anns).unwrap();

        let rec_bv = Recording {
            path: vhdr.clone(),
            entities: Entities::parse("sub-01_task-rest_eeg.vhdr"),
            sidecars: SidecarPaths::default(),
        };
        let recipe = Recipe {
            name: "BV test".into(),
            montage: Some(RecipeMontage::Average),
            ..Recipe::default()
        };
        let opts = BatchOptions {
            layout: OutputLayout::Derivatives,
            pipeline: "bvclean".into(),
            format: BatchFormat::BrainVision,
            overwrite: false,
            write_sidecars: true,
            max_workers: Some(1),
            app_mains_hz: 50.0,
        };
        let (tx, rx) = std::sync::mpsc::channel();
        run(recipe.clone(), vec![rec_bv.clone()], dir.clone(), opts.clone(), Arc::new(AtomicBool::new(false)), tx);

        let mut oks = 0;
        let mut qc_file = None;
        for msg in rx {
            match msg {
                BatchMsg::File { status } => if status.result.is_ok() { oks += 1; },
                BatchMsg::Done { qc_path, .. } => qc_file = qc_path,
                _ => {}
            }
        }
        assert_eq!(oks, 1, "BrainVision .vhdr must process cleanly in batch");
        let deriv = dir.join("derivatives/bvclean");
        assert!(deriv.join("dataset_description.json").exists());
        assert!(deriv.join("recipe.json").exists());
        assert!(deriv.join("methods.txt").exists());
        assert!(qc_file.as_ref().is_some_and(|p| p.exists()), "batch_qc.tsv must be written");
        let out_eeg = deriv.join("sub-01/eeg");
        assert!(out_eeg.join("sub-01_task-rest_desc-bvclean_eeg.vhdr").exists());
        assert!(out_eeg.join("sub-01_task-rest_desc-bvclean_eeg.json").exists());
        assert!(out_eeg.join("sub-01_task-rest_desc-bvclean_channels.tsv").exists());
        assert!(out_eeg.join("sub-01_task-rest_desc-bvclean_events.tsv").exists());

        // Second run with overwrite=false must skip existing output cleanly.
        let (tx2, rx2) = std::sync::mpsc::channel();
        run(recipe, vec![rec_bv], dir.clone(), opts, Arc::new(AtomicBool::new(false)), tx2);
        let skipped = rx2.into_iter().any(|m| matches!(m, BatchMsg::File { status } if status.qc.skipped_existing));
        assert!(skipped, "overwrite=false must skip existing outputs");

        let _ = std::fs::remove_dir_all(&dir);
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
        let opts = default_opts(OutputLayout::Flat(out_dir.clone()), "clean");
        let (tx, rx) = std::sync::mpsc::channel();
        run(recipe, vec![bdf_recording(&src)], PathBuf::from("/ignored"), opts, Arc::new(AtomicBool::new(false)), tx);

        let mut total = None;
        let mut oks = 0;
        let mut done = false;
        for msg in rx {
            match msg {
                BatchMsg::Started { total: t } => total = Some(t),
                BatchMsg::File { status } => if status.result.is_ok() { oks += 1; },
                BatchMsg::Done { .. } => done = true,
            }
        }
        assert_eq!(total, Some(1));
        assert_eq!(oks, 1);
        assert!(done);
        assert!(out_dir.join("recipe.json").exists());
        assert!(out_dir.join("methods.txt").exists());
        assert!(out_dir.join("batch_qc.tsv").exists());

        let _ = std::fs::remove_file(&src);
        let _ = std::fs::remove_dir_all(&out_dir);
    }
}
