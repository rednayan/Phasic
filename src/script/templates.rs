//! Starter Python script templates for `Pane::Script` (phasic-script/v1).
//!
//! Every template uses the auto-injected stdlib `phasic` helper and declarative
//! `# phasic:param` controls.

pub struct ScriptTemplate {
    pub name:        &'static str,
    pub description: &'static str,
    pub filename:    &'static str,
    pub code:        &'static str,
}

pub const TEMPLATES: &[ScriptTemplate] = &[
    ScriptTemplate {
        name:        "Burst detector (annotations + metrics)",
        description: "Pure stdlib example using `import phasic` and sliders: detects high-amplitude windows.",
        filename:    "burst_detector.py",
        code: r#"# phasic:param channel channel 0 label="Channel"
# phasic:param threshold float 2.5 min=0.5 max=10.0 label="RMS multiplier"
# phasic:param window_s float 1.0 min=0.1 max=30.0 label="Window (s)"
# phasic:param tag str "burst" label="Label"
import math
import phasic

with phasic.open() as rec:
    if rec.n_channels == 0 or rec.n_samples == 0:
        rec.set_summary("Open a recording first (or pick the Custom loader template).")
    else:
        ch_idx = int(rec.params.get("channel", 0))
        mult = float(rec.params.get("threshold", 2.5))
        win_s = max(0.05, float(rec.params.get("window_s", 1.0)))
        tag = str(rec.params.get("tag", "burst"))

        sig = rec.channel(ch_idx)
        ch_name = rec.channel_names[ch_idx] if ch_idx < len(rec.channel_names) else f"Ch{ch_idx}"
        rms_all = math.sqrt(sum(v * v for v in sig) / max(1, len(sig)))
        thresh = max(rms_all * mult, 1e-6)
        win = max(1, int(round(rec.sfreq * win_s)))
        n_win = max(1, len(sig) // win)

        first_onset = None
        count = 0
        for w in range(n_win):
            if w % 25 == 0:
                rec.progress(w / n_win, f"Scanning window {w}/{n_win}")
            seg = sig[w * win : min(len(sig), (w + 1) * win)]
            w_rms = math.sqrt(sum(v * v for v in seg) / max(1, len(seg)))
            if w_rms > thresh:
                onset = rec.time_offset_s + (w * win) / rec.sfreq
                if first_onset is None:
                    first_onset = onset
                rec.add_annotation(onset, len(seg) / rec.sfreq, f"{tag} ({w_rms:.1f})")
                count += 1

        rec.add_metric("Baseline RMS", f"{rms_all:.2f}", channel=ch_name)
        rec.add_metric("Bursts detected", count, channel=ch_name)
        if first_onset is not None:
            rec.seek(first_onset)
        rec.set_summary(f"Detected {count} {tag} window(s) on {ch_name}")
"#,
    },
    ScriptTemplate {
        name:        "Sliding-window RMS lane (predictions)",
        description: "Emits a 2-class activity prediction lane via raw f32 scores.f32.",
        filename:    "rms_score_lane.py",
        code: r#"# phasic:param channel channel 0 label="Channel"
# phasic:param window_s float 5.0 min=0.5 max=60.0 label="Window (s)"
# phasic:param sensitivity float 1.2 min=0.2 max=5.0 label="Sensitivity"
import math
import phasic

with phasic.open() as rec:
    if rec.n_channels == 0 or rec.n_samples == 0:
        rec.set_summary("Open a recording to score.")
    else:
        ch_idx = int(rec.params.get("channel", 0))
        win_s = max(0.25, float(rec.params.get("window_s", 5.0)))
        sens = float(rec.params.get("sensitivity", 1.2))

        sig = rec.channel(ch_idx)
        base = math.sqrt(sum(v * v for v in sig) / max(1, len(sig))) or 1.0
        win = max(1, int(round(rec.sfreq * win_s)))
        n_win = max(1, len(sig) // win)

        rows = []
        for w in range(n_win):
            seg = sig[w * win : min(len(sig), (w + 1) * win)]
            rms = math.sqrt(sum(v * v for v in seg) / max(1, len(seg)))
            p_active = 1.0 / (1.0 + math.exp(-(rms / base - sens) * 3.0))
            rows.append([1.0 - p_active, p_active])

        rec.set_predictions(
            ["Rest", "Active"],
            values=rows,
            kind="Probs",
            name="RMS Activity",
            start_s=rec.time_offset_s,
            window_s=win / rec.sfreq,
            hop_s=win / rec.sfreq,
        )
        rec.add_metric("Windows scored", len(rows))
        rec.set_summary(f"Scored {len(rows)} window(s)")
"#,
    },
    ScriptTemplate {
        name:        "Derived channels (CAR → new tab)",
        description: "Computes common-average-referenced channels and opens them in a new BAKED tab.",
        filename:    "car_derived.py",
        code: r#"# phasic:param title str "Python CAR" label="New tab title"
import phasic

with phasic.open() as rec:
    if rec.n_channels == 0 or rec.n_samples == 0:
        raise RuntimeError("Open a recording with at least one channel")

    rows = [rec.channel(c) for c in range(rec.n_channels)]
    inv_c = 1.0 / rec.n_channels
    mean = [sum(rows[c][i] for c in range(rec.n_channels)) * inv_c for i in range(rec.n_samples)]
    car = [[rows[c][i] - mean[i] for i in range(rec.n_samples)] for c in range(rec.n_channels)]
    chs = [
        {"name": f"{c['name']}_car", "kind": c.get("kind", "Eeg"), "unit": c.get("unit", "uV")}
        for c in rec.channels
    ]
    rec.set_derived(car, rec.sfreq, channels=chs, title=str(rec.params.get("title", "Python CAR")))
    rec.set_summary(f"Computed CAR across {rec.n_channels} channel(s)")
"#,
    },
    ScriptTemplate {
        name:        "Local Python model backend (predict.py)",
        description: "PEP 723 warm-worker skeleton for manifest.json + predict.py (`persistent: true`).",
        filename:    "predict.py",
        code: r#"# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""Template for a local Python model backend declared in manifest.json:
  "backend": { "Python": { "script": "predict.py", "persistent": true } }
"""
import numpy as np
import phasic

# Load PyTorch / sklearn weights ONCE here when `persistent: true` is enabled.
WEIGHT_SCALE = 1.0


def predict_one(rec: phasic.Recording) -> None:
    meta = rec.model or {}
    starts = meta.get("starts", [0])
    win_len = int(meta.get("window_len", rec.n_samples))
    dim = int(meta.get("output_dim", 2))

    sig = rec.numpy()
    scores = np.zeros((len(starts), dim), dtype="<f4")
    for i, s0 in enumerate(starts):
        if i % 16 == 0:
            rec.progress(i / max(1, len(starts)), f"Window {i}/{len(starts)}")
        window = sig[:, s0 : s0 + win_len]
        energy = float(np.sqrt(np.mean(window * window))) * WEIGHT_SCALE if window.size else 0.0
        scores[i, 0] = -energy
        if dim > 1:
            scores[i, 1] = energy

    rec.set_predictions(
        meta.get("labels", []),
        values=scores,
        kind=meta.get("output_kind", "Logits"),
        name=meta.get("name", "Custom Python Model"),
    )


if __name__ == "__main__":
    phasic.serve(predict_one)
"#,
    },
    ScriptTemplate {
        name:        "Custom loader + preprocess + model hand-off",
        description: "Works with zero files open: loads/generates a signal, annotates it, opens a BAKED tab, and optionally runs a Phasic model.",
        filename:    "load_and_infer.py",
        code: r#"# phasic:param duration_s float 10.0 min=1.0 max=120.0 label="Duration (s)"
# phasic:param sfreq_hz float 100.0 min=20.0 max=500.0 label="Sample rate (Hz)"
# phasic:param run_model model "" label="Run model"
"""Standalone loader template — works even when no file is open in Phasic.

Replace the synthetic generator below with `mne.io.read_raw_fif(...)`,
`scipy.io.loadmat(...)`, `h5py.File(...)`, or `csv` to load any custom format
directly into a Phasic tab (with annotations + optional automatic model run).
"""
import math
import phasic

with phasic.open() as rec:
    dur_s = float(rec.params.get("duration_s", 10.0))
    sfreq = float(rec.params.get("sfreq_hz", 100.0))
    n = max(1, int(round(dur_s * sfreq)))

    # Example: 2-channel 10 Hz alpha wave with a 2 s burst in the middle
    ch_fp1 = []
    ch_o1 = []
    b0, b1 = int(0.4 * n), int(0.6 * n)
    for i in range(n):
        t = i / sfreq
        gain = 3.0 if b0 <= i < b1 else 1.0
        ch_fp1.append(15.0 * gain * math.sin(2.0 * math.pi * 10.0 * t))
        ch_o1.append(20.0 * gain * math.cos(2.0 * math.pi * 10.0 * t))

    rec.set_derived(
        [ch_fp1, ch_o1],
        sfreq,
        channels=[
            {"name": "Fp1", "kind": "Eeg", "unit": "uV"},
            {"name": "O1", "kind": "Eeg", "unit": "uV"},
        ],
        title="Loaded EEG (Python)",
    )
    rec.add_annotation(b0 / sfreq, (b1 - b0) / sfreq, "alpha_burst")
    rec.add_metric("Samples loaded", n)
    rec.add_metric("Sample rate", f"{sfreq:.1f} Hz")

    model_id = str(rec.params.get("run_model", "")).strip()
    if model_id:
        rec.run_model(model_id)
    rec.set_summary(f"Loaded 2 EEG channels ({dur_s:.1f} s @ {sfreq:.0f} Hz)")
"#,
    },
    ScriptTemplate {
        name:        "MNE-Python preprocess + model hand-off",
        description: "PEP 723 MNE-Python pipeline: bandpass + notch + CAR + bad-channel check → BAKED tab + optional model run.",
        filename:    "mne_preprocess.py",
        code: r#"# /// script
# requires-python = ">=3.10"
# dependencies = ["mne", "numpy"]
# ///
# phasic:param hp_hz float 1.0 min=0.1 max=10.0 label="High-pass (Hz)"
# phasic:param lp_hz float 40.0 min=10.0 max=100.0 label="Low-pass (Hz)"
# phasic:param notch_hz float 50.0 min=0.0 max=60.0 label="Notch (Hz, 0=off)"
# phasic:param car bool true label="Average reference (CAR)"
# phasic:param run_model model "" label="Run model"
import mne
import numpy as np
import phasic

with phasic.open() as rec:
    if rec.n_channels == 0 or rec.n_samples == 0:
        raise RuntimeError("Open an EEG recording before running MNE preprocessing.")

    sig_uv = rec.numpy().astype(np.float64)
    rms_before = float(np.sqrt(np.mean(sig_uv ** 2)))

    info = mne.create_info(rec.channel_names, sfreq=rec.sfreq, ch_types="eeg")
    raw = mne.io.RawArray(sig_uv * 1e-6, info, verbose=False)

    hp = float(rec.params.get("hp_hz", 1.0))
    lp = float(rec.params.get("lp_hz", 40.0))
    raw.filter(l_freq=hp if hp > 0.05 else None, h_freq=lp if lp < rec.sfreq * 0.49 else None, verbose=False)

    notch = float(rec.params.get("notch_hz", 50.0))
    if notch > 0.0 and notch < rec.sfreq * 0.49:
        raw.notch_filter([notch], verbose=False)

    if bool(rec.params.get("car", True)) and rec.n_channels >= 2:
        raw.set_eeg_reference("average", projection=False, verbose=False)

    cleaned_uv = (raw.get_data() * 1e6).astype(np.float32)
    rms_after = float(np.sqrt(np.mean(cleaned_uv.astype(np.float64) ** 2)))

    # Flag channels with extreme RMS z-score (> 3.5) for review in Phasic.
    ch_rms = np.sqrt(np.mean(cleaned_uv ** 2, axis=1))
    med = float(np.median(ch_rms))
    mad = float(np.median(np.abs(ch_rms - med))) + 1e-6
    bad = [rec.channel_names[i] for i, v in enumerate(ch_rms) if (v - med) / (1.4826 * mad) > 3.5]
    if bad:
        rec.flag_bad_channels(bad)

    rec.set_derived(cleaned_uv, rec.sfreq, channels=rec.channels, title="MNE Preprocessed")
    rec.add_metric("RMS before", f"{rms_before:.1f} uV")
    rec.add_metric("RMS after", f"{rms_after:.1f} uV")
    rec.add_metric("Flagged bad ch", len(bad))

    model_id = str(rec.params.get("run_model", "")).strip()
    if model_id:
        rec.run_model(model_id)
    rec.set_summary(f"MNE filtered {rec.n_channels} ch ({hp:.1f}–{lp:.0f} Hz) → BAKED tab")
"#,
    },
    ScriptTemplate {
        name:        "Universal Brain embeddings → 2D latent space",
        description: "PEP 723 scikit-learn pipeline: PCA + k-means clustering over exported Universal Brain 128-D embeddings → state lane.",
        filename:    "universal_brain_latent.py",
        code: r#"# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "scikit-learn"]
# ///
# phasic:param emb_path str "" label="Embeddings .f32 (blank = run model)"
# phasic:param n_clusters int 3 min=2 max=5 label="Latent clusters (k)"
# phasic:param projection str "pca" label="Projection (pca / spectral)"
import json
from pathlib import Path
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import phasic

with phasic.open() as rec:
    emb_path = str(rec.params.get("emb_path", "")).strip()
    k = max(2, min(5, int(rec.params.get("n_clusters", 3))))

    if not emb_path:
        rec.run_model("universal-brain-xtiny")
        rec.set_summary("Launched Meta Universal Brain (xtiny) — export .f32 embeddings and pass path to cluster.")
    else:
        p = Path(emb_path)
        meta = json.loads(p.with_suffix(".json").read_text()) if p.with_suffix(".json").exists() else {}
        dim = int(meta.get("dim", 128))
        hop_s = float(meta.get("hop_s", 4.0))
        win_s = float(meta.get("window_s", 8.0))

        X = np.fromfile(p, dtype="<f4").reshape(-1, dim)
        X_norm = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)

        pca = PCA(n_components=2, random_state=0)
        Z = pca.fit_transform(X_norm)
        km = KMeans(n_clusters=k, n_init="auto", random_state=0).fit(Z)
        sil = float(silhouette_score(Z, km.labels_)) if len(Z) > k else 0.0

        # Convert distances to soft state probabilities and attach to the recording timeline.
        dists = np.linalg.norm(Z[:, None, :] - km.cluster_centers_[None, :, :], axis=2)
        logits = -dists * 2.5
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)

        labels = [f"State {i + 1}" for i in range(k)]
        rec.set_predictions(
            labels,
            values=probs.astype("<f4"),
            kind="Probs",
            name="Universal Brain States",
            start_s=rec.time_offset_s,
            window_s=win_s,
            hop_s=hop_s,
        )
        for i in range(1, len(km.labels_)):
            if km.labels_[i] != km.labels_[i - 1]:
                rec.add_annotation(rec.time_offset_s + i * hop_s, 0.0, f"→ {labels[km.labels_[i]]}")

        rec.add_metric("Windows clustered", len(Z))
        rec.add_metric("Silhouette (2D)", f"{sil:.2f}")
        rec.add_metric("PCA var (PC1+PC2)", f"{pca.explained_variance_ratio_.sum() * 100:.1f}%")
        rec.set_summary(f"Clustered {len(Z)} × {dim}-D Universal Brain windows into {k} latent states")
"#,
    },
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_templates_have_valid_metadata_and_parseable_params() {
        assert!(TEMPLATES.len() >= 7);
        for tpl in TEMPLATES {
            assert!(!tpl.name.is_empty());
            assert!(tpl.filename.ends_with(".py"));
            assert!(!tpl.code.is_empty());
            let _ = super::super::params::parse_script_params(tpl.code);
        }
        assert_eq!(TEMPLATES[5].filename, "mne_preprocess.py");
        assert_eq!(TEMPLATES[6].filename, "universal_brain_latent.py");
    }
}
