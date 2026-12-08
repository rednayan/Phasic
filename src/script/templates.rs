//! Starter Python script templates for `Pane::Script` (phasic-script/v1).

pub struct ScriptTemplate {
    pub name:        &'static str,
    pub description: &'static str,
    pub filename:    &'static str,
    pub code:        &'static str,
}

pub const TEMPLATES: &[ScriptTemplate] = &[
    ScriptTemplate {
        name:        "Burst detector (annotations + metrics)",
        description: "Pure stdlib mmap example: detects high-amplitude 1 s windows and emits annotations + RMS metrics.",
        filename:    "burst_detector.py",
        code: r#"# Phasic script (phasic-script/v1) — pure Python stdlib (no pip packages required)
import json, math, mmap, os, struct, sys

req = json.load(sys.stdin)
n_ch, n_samp = req["shape"]
sfreq = float(req["sfreq_hz"])
t0 = float(req.get("time_offset_s", 0.0))

annotations = []
metrics = []

if n_ch > 0 and n_samp > 0:
    win = max(1, int(round(sfreq)))
    with open(req["signal_path"], "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        view = memoryview(mm).cast("f")
        # Scan channel 0 in 1-second steps
        ch0 = view[0:n_samp]
        rms_all = math.sqrt(sum(v * v for v in ch0) / max(1, n_samp))
        thresh = max(rms_all * 2.5, 1e-6)
        ch_name = req["channels"][0]["name"] if req["channels"] else "Ch0"
        metrics.append({"name": "RMS", "value": f"{rms_all:.2f}", "channel": ch_name})

        n_win = max(1, n_samp // win)
        for w in range(n_win):
            if w % 20 == 0:
                print(json.dumps({"type": "progress", "frac": w / n_win, "msg": f"Window {w}/{n_win}"}), flush=True)
            seg = ch0[w * win : min(n_samp, (w + 1) * win)]
            w_rms = math.sqrt(sum(v * v for v in seg) / max(1, len(seg)))
            seg_len = len(seg)
            seg.release()
            if w_rms > thresh:
                annotations.append({
                    "onset_s": t0 + (w * win) / sfreq,
                    "duration_s": seg_len / sfreq,
                    "text": f"burst ({w_rms:.1f})",
                })
        ch0.release()
        view.release()
        mm.close()

metrics.append({"name": "Bursts detected", "value": str(len(annotations))})

resp = {
    "protocol": "phasic-script/v1",
    "ok": True,
    "summary": f"Detected {len(annotations)} high-amplitude window(s)",
    "annotations": annotations,
    "metrics": metrics,
}
out_path = os.path.join(req["out_dir"], "response.json")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(resp, f)
"#,
    },
    ScriptTemplate {
        name:        "Sliding-window RMS lane (predictions)",
        description: "Pure stdlib mmap example: emits a 2-class activity score lane over 5-second windows.",
        filename:    "rms_score_lane.py",
        code: r#"# Phasic script (phasic-script/v1) — emits a 2-class prediction lane
import json, math, mmap, os, sys

req = json.load(sys.stdin)
n_ch, n_samp = req["shape"]
sfreq = float(req["sfreq_hz"])
t0 = float(req.get("time_offset_s", 0.0))

items = []
metrics = []

if n_ch > 0 and n_samp > 0:
    win = max(1, int(round(sfreq * 5.0)))
    with open(req["signal_path"], "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        view = memoryview(mm).cast("f")
        ch0 = view[0:n_samp]
        base = math.sqrt(sum(v * v for v in ch0) / max(1, n_samp)) or 1.0
        n_win = max(1, n_samp // win)
        for w in range(n_win):
            s0 = w * win
            s1 = min(n_samp, s0 + win)
            seg = ch0[s0:s1]
            rms = math.sqrt(sum(v * v for v in seg) / max(1, len(seg)))
            seg.release()
            p_active = 1.0 / (1.0 + math.exp(-(rms / base - 1.2) * 3.0))
            p_rest = 1.0 - p_active
            cls = 1 if p_active >= 0.5 else 0
            items.append({
                "start_s": t0 + s0 / sfreq,
                "end_s": t0 + s1 / sfreq,
                "class": cls,
                "score": p_active if cls == 1 else p_rest,
                "probs": [p_rest, p_active],
            })
        ch0.release()
        view.release()
        mm.close()
    metrics.append({"name": "Windows scored", "value": str(len(items))})

resp = {
    "protocol": "phasic-script/v1",
    "ok": True,
    "summary": f"Scored {len(items)} 5 s window(s)",
    "predictions": {
        "name": "RMS Activity",
        "labels": ["Rest", "Active"],
        "kind": "Probs",
        "items": items,
    },
    "metrics": metrics,
}
with open(os.path.join(req["out_dir"], "response.json"), "w", encoding="utf-8") as f:
    json.dump(resp, f)
"#,
    },
    ScriptTemplate {
        name:        "Derived channels (CAR → new tab)",
        description: "Pure stdlib mmap example: computes common-average-referenced channels and writes out/derived.f32.",
        filename:    "car_derived.py",
        code: r#"# Phasic script (phasic-script/v1) — writes derived channels to out/derived.f32
import array, json, mmap, os, sys

req = json.load(sys.stdin)
n_ch, n_samp = req["shape"]
sfreq = float(req["sfreq_hz"])

if n_ch == 0 or n_samp == 0:
    raise RuntimeError("Recording has no samples")

out_file = os.path.join(req["out_dir"], "derived.f32")
with open(req["signal_path"], "rb") as f:
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    view = memoryview(mm).cast("f")
    # Compute mean across channels per sample
    mean = [0.0] * n_samp
    inv_c = 1.0 / n_ch
    for c in range(n_ch):
        row = view[c * n_samp : (c + 1) * n_samp]
        for i in range(n_samp):
            mean[i] += row[i] * inv_c
        row.release()
    with open(out_file, "wb") as out_f:
        for c in range(n_ch):
            row = view[c * n_samp : (c + 1) * n_samp]
            buf = array.array("f", (row[i] - mean[i] for i in range(n_samp)))
            row.release()
            if sys.byteorder != "little":
                buf.byteswap()
            buf.tofile(out_f)
    view.release()
    mm.close()

channels = [
    {"name": f"{c['name']}_car", "kind": c.get("kind", "Eeg"), "unit": c.get("unit", "uV")}
    for c in req["channels"]
]
resp = {
    "protocol": "phasic-script/v1",
    "ok": True,
    "summary": f"Computed CAR across {n_ch} channel(s)",
    "derived": {
        "title": "Python CAR",
        "sfreq_hz": sfreq,
        "file": "derived.f32",
        "shape": [n_ch, n_samp],
        "channels": channels,
    },
}
with open(os.path.join(req["out_dir"], "response.json"), "w", encoding="utf-8") as f:
    json.dump(resp, f)
"#,
    },
    ScriptTemplate {
        name:        "Local Python model backend (predict.py)",
        description: "PEP 723 skeleton for a custom manifest.json + predict.py PyTorch/NumPy model.",
        filename:    "predict.py",
        code: r#"# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""Template for a local Python model backend declared in manifest.json:
  "backend": { "Python": { "script": "predict.py" } }
"""
import json, os, sys
import numpy as np

req = json.load(sys.stdin)
n_ch, n_samp = req["shape"]
meta = req.get("model") or {}
starts = meta.get("starts", [0])
win_len = int(meta.get("window_len", n_samp))
dim = int(meta.get("output_dim", 2))

sig = np.memmap(req["signal_path"], dtype="<f4", mode="r", shape=(n_ch, n_samp))
scores = np.zeros((len(starts), dim), dtype="<f4")

for i, s0 in enumerate(starts):
    if i % 16 == 0:
        print(json.dumps({"type": "progress", "frac": i / max(1, len(starts)), "msg": f"Window {i}/{len(starts)}"}), flush=True)
    window = sig[:, s0 : s0 + win_len]
    # Replace with your PyTorch / sklearn / custom model forward pass:
    energy = float(np.sqrt(np.mean(window * window))) if window.size else 0.0
    scores[i, 0] = -energy
    if dim > 1:
        scores[i, 1] = energy

scores.tofile(os.path.join(req["out_dir"], "scores.f32"))
resp = {
    "protocol": "phasic-script/v1",
    "ok": True,
    "predictions": {
        "name": meta.get("name", "Custom Python Model"),
        "labels": meta.get("labels", []),
        "kind": meta.get("output_kind", "Logits"),
        "values_file": "scores.f32",
        "shape": [len(starts), dim],
    },
}
with open(os.path.join(req["out_dir"], "response.json"), "w", encoding="utf-8") as f:
    json.dump(resp, f)
"#,
    },
];
