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
# phasic:param run_model str "" label="Run model ID (optional)"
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
];
