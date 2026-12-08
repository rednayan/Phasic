//! Out-of-process local Python model backend (`ModelBackend::Python`).
//!
//! Runs a local `manifest.json` + `predict.py` through the exact same `PreparedSignal`
//! (after `DatasetProfile`, Smart Fit, `SignalProvenance`, and `Signal QC`) and decodes
//! the returned matrix or items into [`Predictions`].

use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use anyhow::{bail, Context, Result};

use crate::script::{
    run_script_blocking, ChannelDesc, GroupRangeDesc, ModelRequestMeta, PythonEnv, ScriptError,
    ScriptMode, ScriptProgress, ScriptRunOpts,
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
    let ModelBackend::Python { script, python } = &manifest.backend else {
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

/// Execute a `ModelBackend::Python` model on `prep` and decode into [`Predictions`].
/// Returns `Ok(None)` when cancelled.
#[allow(clippy::too_many_arguments)]
pub fn run_python_model(
    manifest:     &ModelManifest,
    model_dir:    &Path,
    prep:         &PreparedSignal,
    source_file:  Option<&str>,
    env_override: Option<PythonEnv>,
    cancel:       &Arc<AtomicBool>,
    tick:         &mut dyn FnMut(usize, usize) -> ControlFlow<()>,
) -> Result<Option<Predictions>> {
    let (script_path, default_env) = resolve_python_script(manifest, model_dir)?;
    let env = env_override.unwrap_or(default_env);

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
        let done = ((progress.fraction().clamp(0.0, 1.0) * total_w as f32).round() as usize).min(prep.n);
        if let Ok(mut cb) = tick_cell.try_borrow_mut() {
            if matches!((**cb)(done, prep.n), ControlFlow::Break(())) {
                progress.cancel();
            }
        }
    };

    let out = match run_script_blocking(
        &rows,
        prep.total_samples,
        prep.sfreq,
        0.0,
        source_file,
        channels,
        Vec::new(),
        Some(model_meta),
        &opts,
        &progress,
        &on_tick,
    ) {
        Ok(o) => o,
        Err(ScriptError::Cancelled) => return Ok(None),
        Err(e) => bail!("{e}"),
    };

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
        return Ok(Some(preds));
    }

    if let Some(track) = out.response.predictions {
        if !track.items.is_empty() {
            let labels = if track.labels.is_empty() {
                manifest.output.labels.clone()
            } else {
                track.labels
            };
            let items: Vec<Prediction> = track
                .items
                .into_iter()
                .enumerate()
                .map(|(window, it)| Prediction {
                    window,
                    start_s: it.start_s,
                    end_s:   it.end_s,
                    class:   it.class,
                    score:   it.score.clamp(0.0, 1.0),
                    probs:   it.probs,
                })
                .collect();
            return Ok(Some(Predictions { labels, items }));
        }
    }

    bail!("Python model returned neither predictions.values_file nor predictions.items")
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
            r#"import array, json, mmap, os, sys
req = json.load(sys.stdin)
meta = req["model"]
starts = meta["starts"]
wlen = meta["window_len"]
n_ch, n_samp = req["shape"]
with open(req["signal_path"], "rb") as f:
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    view = memoryview(mm).cast("f")
    out = array.array("f")
    for s0 in starts:
        seg = view[s0 : s0 + wlen]
        mean_abs = sum(abs(v) for v in seg) / max(1, len(seg))
        seg.release()
        # High amplitude → class 1 ("Seizure"), low → class 0 ("Normal")
        if mean_abs > 5.0:
            out.extend([0.0, 4.0])
        else:
            out.extend([4.0, 0.0])
    view.release()
    mm.close()
if sys.byteorder != "little":
    out.byteswap()
with open(os.path.join(req["out_dir"], "scores.f32"), "wb") as f:
    out.tofile(f)
resp = {
    "protocol": "phasic-script/v1",
    "ok": True,
    "predictions": {
        "name": meta["name"],
        "labels": meta["labels"],
        "kind": "Logits",
        "values_file": "scores.f32",
        "shape": [len(starts), 2],
    },
}
with open(os.path.join(req["out_dir"], "response.json"), "w", encoding="utf-8") as f:
    json.dump(resp, f)
"#,
        )
        .unwrap();

        let manifest = ModelManifest {
            version: MANIFEST_VERSION,
            name: "PyDemo".into(),
            backend: ModelBackend::Python { script: "predict.py".into(), python: None },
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

        // 2 seconds at 10 Hz: window 0 quiet (0.1), window 1 loud (20.0).
        let mut samples = vec![0.1f32; 10];
        samples.extend(vec![20.0f32; 10]);
        let chs = [ChannelRef {
            name: "Fp1", kind: ChannelKind::Eeg, unit: "uV",
            unit_declared: true, pos: None, samples: &samples,
        }];
        let rec = Recording::new(&chs, 10.0, SignalProvenance::default());
        let prep = manifest.compile(&rec).unwrap().prepare(&rec);

        let cancel = Arc::new(AtomicBool::new(false));
        let mut tick = |_, _| ControlFlow::Continue(());
        let preds = run_python_model(&manifest, &dir, &prep, Some("demo.edf"), Some(py_env()), &cancel, &mut tick)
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
