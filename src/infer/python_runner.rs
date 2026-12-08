//! Out-of-process local Python model backend (`ModelBackend::Python`).
//!
//! Runs a local `manifest.json` + `predict.py` through the exact same `PreparedSignal`
//! (after `DatasetProfile`, Smart Fit, `SignalProvenance`, and `Signal QC`) and decodes
//! the returned matrix or items into [`Predictions`].

use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

use anyhow::{bail, Context, Result};

use crate::script::protocol::PredictionTrackOut;
use crate::script::{
    run_script_blocking, ChannelDesc, GroupRangeDesc, ModelRequestMeta, PythonEnv,
    PythonModelWorker, RequestMeta, ScriptError, ScriptMode, ScriptOutput, ScriptProgress,
    ScriptRunOpts,
};

use super::manifest::{ModelBackend, ModelManifest};
use super::predict::{decode_with_geometry, Prediction, Predictions};
use super::runner::resolve_graph_path;
use super::PreparedSignal;

/// Resolve and validate the Python script path and environment declared by `manifest`.
pub fn resolve_python_script(
    manifest:  &ModelManifest,
    model_dir: &Path,
) -> Result<(PathBuf, PythonEnv)> {
    let ModelBackend::Python { script, python, .. } = &manifest.backend else {
        bail!("manifest does not declare a Python backend");
    };
    let path = resolve_graph_path(model_dir, script)
        .with_context(|| format!("invalid Python model script {script:?}"))?;
    if !path.is_file() {
        bail!("Python model script not found: {}", path.display());
    }
    let env = match python.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(exe) => PythonEnv::Executable(PathBuf::from(exe)),
        None => crate::script::env::load_env_config().active,
    };
    Ok((path, env))
}

/// Compute `(script_path, sha256_hex, is_trusted)` for a `ModelBackend::Python` manifest.
pub fn script_trust_info(
    manifest:  &ModelManifest,
    model_dir: &Path,
) -> Result<(PathBuf, String, bool), String> {
    let (path, _) = resolve_python_script(manifest, model_dir).map_err(|e| format!("{e:#}"))?;
    let sha = crate::script::trust::sha256_file_hex(&path)
        .map_err(|e| format!("cannot hash {}: {e}", path.display()))?;
    let trusted = crate::script::trust::is_trusted(&path, &sha);
    Ok((path, sha, trusted))
}

/// Decode a standalone script's `PredictionTrackOut` (either inline `items` or a 2D
/// `values_file` raw `f32` matrix) into [`Predictions`].
pub fn decode_raw_prediction_track(
    track:           &PredictionTrackOut,
    pred_values:     Option<&(Vec<usize>, Vec<f32>)>,
    fallback_labels: &[String],
) -> Result<Predictions, String> {
    let labels = if track.labels.is_empty() {
        fallback_labels.to_vec()
    } else {
        track.labels.clone()
    };

    if let Some((shape, values)) = pred_values {
        if shape.len() != 2 || shape[0] == 0 || shape[1] == 0 {
            return Err(format!("expected 2D [N, C] prediction shape, got {shape:?}"));
        }
        let (n_rows, n_cls) = (shape[0], shape[1]);
        if values.len() != n_rows * n_cls {
            return Err(format!(
                "prediction value count {} does not match shape {shape:?}",
                values.len()
            ));
        }
        let is_logits = track.kind.eq_ignore_ascii_case("logits");
        let t0 = track.start_s.unwrap_or(0.0);
        let win_s = track.window_s.unwrap_or(1.0).max(1e-6);
        let hop_s = track.hop_s.unwrap_or(win_s).max(1e-6);
        let eff_labels = if labels.is_empty() {
            (0..n_cls).map(|i| format!("Class {i}")).collect()
        } else {
            labels
        };
        let mut items = Vec::with_capacity(n_rows);
        for r in 0..n_rows {
            let row = &values[r * n_cls..(r + 1) * n_cls];
            let probs: Vec<f32> = if is_logits {
                let max_v = row
                    .iter()
                    .copied()
                    .filter(|x| x.is_finite())
                    .fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = row
                    .iter()
                    .map(|&x| if x.is_finite() { (x - max_v).exp() } else { 0.0 })
                    .collect();
                let sum: f32 = exps.iter().sum();
                if sum > 0.0 {
                    exps.into_iter().map(|e| e / sum).collect()
                } else {
                    vec![1.0 / n_cls as f32; n_cls]
                }
            } else {
                row.iter()
                    .map(|&x| if x.is_finite() { x.clamp(0.0, 1.0) } else { 0.0 })
                    .collect()
            };
            let (class, score) = probs
                .iter()
                .enumerate()
                .fold((0usize, -1.0f32), |(bi, bs), (i, &p)| {
                    if p > bs { (i, p) } else { (bi, bs) }
                });
            let start_s = t0 + r as f64 * hop_s;
            items.push(Prediction {
                window: r,
                start_s,
                end_s: start_s + win_s,
                class,
                score: score.clamp(0.0, 1.0),
                probs,
            });
        }
        return Ok(Predictions { labels: eff_labels, items });
    }

    if !track.items.is_empty() {
        let items: Vec<Prediction> = track
            .items
            .iter()
            .enumerate()
            .map(|(window, it)| Prediction {
                window,
                start_s: it.start_s,
                end_s:   it.end_s,
                class:   it.class,
                score:   it.score.clamp(0.0, 1.0),
                probs:   it.probs.clone(),
            })
            .collect();
        return Ok(Predictions { labels, items });
    }

    Err("script returned neither predictions.values_file nor predictions.items".into())
}

fn build_model_payload(
    manifest:  &ModelManifest,
    model_dir: &Path,
    prep:      &PreparedSignal,
) -> (Vec<ChannelDesc>, ModelRequestMeta) {
    let channels: Vec<ChannelDesc> = (0..prep.n_rows())
        .map(|i| ChannelDesc {
            name:  prep
                .row_source
                .get(i)
                .and_then(|s| s.clone())
                .unwrap_or_else(|| format!("pad_{i}")),
            kind:  "Unknown".into(),
            unit:  String::new(),
            valid: prep.channel_mask.get(i).copied().unwrap_or(false),
            pos:   None,
        })
        .collect();

    let groups: Vec<GroupRangeDesc> = prep
        .groups
        .iter()
        .map(|(name, r)| GroupRangeDesc {
            name:  name.clone(),
            start: r.start,
            end:   r.end,
        })
        .collect();

    let model_meta = ModelRequestMeta {
        dir:          model_dir.to_string_lossy().into_owned(),
        name:         manifest.name.clone(),
        window_len:   prep.window_len,
        starts:       prep.starts.clone(),
        valid_len:    prep.valid_len.clone(),
        channel_mask: prep.channel_mask.clone(),
        groups,
        output_kind:  format!("{:?}", manifest.output.kind),
        output_dim:   manifest.output.dim,
        labels:       manifest.output.labels.clone(),
        span_s:       manifest.output.span_s,
    };
    (channels, model_meta)
}

fn decode_model_output(
    manifest: &ModelManifest,
    prep:     &PreparedSignal,
    out:      ScriptOutput,
) -> Result<Predictions> {
    if let Some((shape, values)) = out.pred_values {
        let preds = decode_with_geometry(
            prep.n,
            &prep.starts,
            prep.window_len,
            prep.sfreq,
            &manifest.output,
            &shape,
            &values,
        )
        .context("decoding Python model output tensor")?;
        return Ok(preds);
    }

    if let Some(track) = out.response.predictions {
        return decode_raw_prediction_track(&track, None, &manifest.output.labels)
            .map_err(|e| anyhow::anyhow!(e));
    }

    bail!("Python model returned neither predictions.values_file nor predictions.items")
}

/// Execute a `ModelBackend::Python` model on `prep` and decode into [`Predictions`].
/// Returns `Ok(None)` when cancelled.
#[allow(clippy::too_many_arguments)]
pub fn run_python_model(
    manifest:     &ModelManifest,
    model_dir:    &Path,
    prep:         &PreparedSignal,
    source_file:  Option<&str>,
    env_override: Option<PythonEnv>,
    log_sink:     Option<&Arc<Mutex<Vec<String>>>>,
    cancel:       &Arc<AtomicBool>,
    tick:         &mut dyn FnMut(usize, usize) -> ControlFlow<()>,
) -> Result<Option<Predictions>> {
    let (script_path, default_env) = resolve_python_script(manifest, model_dir)?;
    let env = env_override.unwrap_or(default_env);
    let (channels, model_meta) = build_model_payload(manifest, model_dir, prep);

    let progress = ScriptProgress::with_cancel(Arc::clone(cancel));
    let opts = ScriptRunOpts {
        script_path,
        env,
        working_dir: Some(model_dir.to_path_buf()),
        mode:        ScriptMode::Model,
        timeout:     None,
        params:      serde_json::json!({}),
    };

    let rows = prep.row_slices();
    let total_w = prep.n.max(1);
    let tick_cell = std::cell::RefCell::new(tick);
    let on_tick = || {
        if let Some(sink) = log_sink {
            if let Ok(mut dst) = sink.lock() {
                *dst = progress.logs_snapshot();
            }
        }
        let done = ((progress.fraction().clamp(0.0, 1.0) * total_w as f32).round() as usize).min(prep.n);
        if let Ok(mut cb) = tick_cell.try_borrow_mut() {
            if matches!((**cb)(done, prep.n), ControlFlow::Break(())) {
                progress.cancel();
            }
        }
    };

    let res = run_script_blocking(
        &rows,
        prep.total_samples,
        prep.sfreq,
        0.0,
        RequestMeta { source_file, ..Default::default() },
        channels,
        Vec::new(),
        Some(model_meta),
        &opts,
        &progress,
        &on_tick,
    );
    if let Some(sink) = log_sink {
        if let Ok(mut dst) = sink.lock() {
            *dst = progress.logs_snapshot();
        }
    }

    let out = match res {
        Ok(o) => o,
        Err(ScriptError::Cancelled) => return Ok(None),
        Err(e) => bail!("{e}"),
    };
    Ok(Some(decode_model_output(manifest, prep, out)?))
}

/// Warm persistent Python batch session (`persistent: true`) that keeps the Python
/// process and loaded model weights resident across all files in a cohort.
pub struct PythonBatchSession {
    worker: PythonModelWorker,
}

impl PythonBatchSession {
    pub fn start(
        manifest:     &ModelManifest,
        model_dir:    &Path,
        env_override: Option<PythonEnv>,
    ) -> Result<Self> {
        let (script_path, default_env) = resolve_python_script(manifest, model_dir)?;
        let env = env_override.unwrap_or(default_env);
        let worker = PythonModelWorker::spawn(&script_path, &env, Some(model_dir))
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        Ok(Self { worker })
    }

    pub fn is_alive(&self) -> bool {
        self.worker.is_alive()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn score(
        &mut self,
        manifest:    &ModelManifest,
        model_dir:   &Path,
        prep:        &PreparedSignal,
        source_file: Option<&str>,
        cancel:      &Arc<AtomicBool>,
        tick:        &mut dyn FnMut(usize, usize) -> ControlFlow<()>,
    ) -> Result<Option<Predictions>> {
        let (channels, model_meta) = build_model_payload(manifest, model_dir, prep);
        let progress = ScriptProgress::with_cancel(Arc::clone(cancel));
        let rows = prep.row_slices();
        let total_w = prep.n.max(1);
        let tick_cell = std::cell::RefCell::new(tick);
        let on_tick = || {
            let done = ((progress.fraction().clamp(0.0, 1.0) * total_w as f32).round() as usize).min(prep.n);
            if let Ok(mut cb) = tick_cell.try_borrow_mut() {
                if matches!((**cb)(done, prep.n), ControlFlow::Break(())) {
                    progress.cancel();
                }
            }
        };

        let out = match self.worker.run_one(
            &rows,
            prep.total_samples,
            prep.sfreq,
            0.0,
            RequestMeta { source_file, ..Default::default() },
            channels,
            Vec::new(),
            Some(model_meta),
            ScriptMode::Model,
            serde_json::json!({}),
            None,
            &progress,
            &on_tick,
        ) {
            Ok(o) => o,
            Err(ScriptError::Cancelled) => return Ok(None),
            Err(e) => bail!("{e}"),
        };
        Ok(Some(decode_model_output(manifest, prep, out)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsp::Normalize;
    use crate::infer::manifest::{ChannelSelect, GroupSpec, InputSpec, OnMissing, OutputKind, OutputSpec, MANIFEST_VERSION};
    use crate::infer::{ChannelRef, Recording, SignalProvenance};
    use crate::signal::ChannelKind;

    fn py_env() -> PythonEnv {
        PythonEnv::Executable(PathBuf::from(if cfg!(windows) { "python" } else { "python3" }))
    }

    #[test]
    fn runs_local_python_model_and_decodes_logits_with_geometry() {
        let dir = std::env::temp_dir().join(format!("phasic-py-model-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        std::fs::write(
            dir.join("predict.py"),
            r#"import phasic
with phasic.open() as rec:
    meta = rec.model
    ch0 = rec.channel(0)
    wlen = meta["window_len"]
    rows = []
    for s0 in meta["starts"]:
        seg = ch0[s0 : s0 + wlen]
        mean_abs = sum(abs(v) for v in seg) / max(1, len(seg))
        rows.append([0.0, 4.0] if mean_abs > 5.0 else [4.0, 0.0])
    rec.set_predictions(meta["labels"], values=rows, kind="Logits", name=meta["name"])
"#,
        )
        .unwrap();

        let manifest = ModelManifest {
            version: MANIFEST_VERSION,
            name: "PyDemo".into(),
            backend: ModelBackend::Python { script: "predict.py".into(), python: None, persistent: false },
            input: InputSpec {
                sfreq_hz: 10.0, window_s: 1.0, hop_s: 1.0, pad_last: false,
                normalize: Normalize::Off, clamp: None, ..InputSpec::default()
            },
            groups: vec![GroupSpec {
                name: "eeg".into(), count: Some(1),
                select: ChannelSelect::Kinds { kinds: vec![ChannelKind::Eeg] },
                on_missing: OnMissing::Error, input_name: String::new(), optional: false,
            }],
            output: OutputSpec {
                kind: OutputKind::Logits, dim: 2,
                labels: vec!["Normal".into(), "Seizure".into()],
                ..OutputSpec::default()
            },
            ..ModelManifest::default()
        };

        let mut samples = vec![0.1f32; 10];
        samples.extend(vec![20.0f32; 10]);
        let chs = [ChannelRef {
            name: "Fp1", kind: ChannelKind::Eeg, unit: "uV",
            unit_declared: true, pos: None, samples: &samples,
        }];
        let rec = Recording::new(&chs, 10.0, SignalProvenance::default());
        let prep = manifest.compile(&rec).unwrap().prepare(&rec);

        let cancel = Arc::new(AtomicBool::new(false));
        let logs = Arc::new(Mutex::new(Vec::new()));
        let mut tick = |_, _| ControlFlow::Continue(());
        let preds = run_python_model(
            &manifest, &dir, &prep, Some("demo.edf"), Some(py_env()), Some(&logs), &cancel, &mut tick,
        )
        .expect("python model run")
        .expect("not cancelled");

        assert_eq!(preds.labels, vec!["Normal", "Seizure"]);
        assert_eq!(preds.items.len(), 2);
        assert_eq!(preds.items[0].class, 0);
        assert_eq!(preds.items[1].class, 1);
        assert!(preds.items[1].score > 0.95);
        assert!((preds.items[1].start_s - 1.0).abs() < 1e-6);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
