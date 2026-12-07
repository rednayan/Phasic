#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10,<3.11"
# dependencies = [
#   "torch==2.5.1",
#   "numpy==1.25.2",
#   "mne==1.7.0",
#   "scipy==1.11.3",
#   "einops==0.7.0",
#   "linear_attention_transformer==0.19.1",
#   "onnxruntime>=1.17",
#   "scikit-learn==1.3.2",
# ]
#
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
#
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
# ///
"""Validate the CHB-MIT seizure pipeline against a **real** annotated recording.

    uv run scripts/validate_chbmit.py test_files/chbmit/chb01_03.edf

Two questions, deliberately kept apart because they have different right answers — and,
for this model, a third that only a detector raises.

1. **Is our Rust port faithful?**  Run the PyTorch reference and the Rust pipeline over
   the same EDF and compare their **P(seizure) per window**.  Any gap is a port bug.

   Note what is *not* used here: argmax agreement.  For SleepFM that was the right metric,
   but this head was trained on 1.1% positives and is badly uncalibrated — it calls every
   window `non_seizure`.  Both sides therefore agree on `class` 100% of the time no matter
   how far apart their probabilities are, so class agreement proves nothing at all.  The
   probabilities are the only honest comparison.

2. **Where does any gap come from?**  Two things differ between the reference and the app,
   and lumping them together would leave a nonzero result uninterpretable.  So we run
   three pipelines, not two:

       A  torch  + reference prep    per-window scipy-FFT resample, real torch.stft
       C  onnx   + reference prep    same tensors, the shipped graph
       B  onnx   + Rust prep         whole-recording polyphase resample  ← the app

       A vs C  = graph fidelity.      Should be ~1e-6, re-proving the export's
                                      self-verification on real data rather than noise.
       C vs B  = preprocessing gap.   The open question flagged in model-integration.md
                                      §6: upstream preps with an FFT resample *per 10 s
                                      window*; the manifest declares `Polyphase` over the
                                      *whole recording*.  This isolates that choice.
       A vs B  = what a user gets.    The sum of the two.

3. **Is the model any good?**  Score against the seizure intervals in `chbNN-summary.txt`.
   Accuracy is meaningless at ~1% prevalence (all-negative scores 99%), so report **AUROC**
   — a ranking metric — plus where the seizure windows actually land in the ranking.  That
   is the number BIOT's own cross-patient CHB-MIT results (~0.7) are comparable to.

CHB-MIT is open on PhysioNet; fetch a record with:

    curl -o test_files/chbmit/chb01_03.edf \\
      https://physionet-open.s3.amazonaws.com/chbmit/1.0.0/chb01/chb01_03.edf
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np


# ══ the recording ══════════════════════════════════════════════════════════════════════

def load_windows(edf: Path, zoo: Path, to_microvolts: bool) -> np.ndarray:
    """(N, 16, 2000) windows prepped **exactly as training prepped them**.

    Reuses `prep_chbmit.pick_channels` / `to_2000` rather than reimplementing them, so this
    can never drift from the parity target it exists to measure.
    """
    sys.path.insert(0, str(zoo / "chbmit"))
    import mne
    from prep_chbmit import RAW_WIN, pick_channels, to_2000
    import config as C

    raw = mne.io.read_raw_edf(str(edf), preload=True, verbose="ERROR")
    data = pick_channels(raw)
    if data is None:
        sys.exit(f"{edf.name}: missing one of the 16 bipolar channels")
    # mne returns volts; Phasic's reader hands the model the EDF's own physical units (µV).
    # The baked p95 norm divides the scale out, so this should not matter — `--volts` runs
    # it the other way to keep that a measurement rather than an assumption.
    if to_microvolts:
        data = data * 1e6
    n = data.shape[1] // RAW_WIN
    return np.stack([to_2000(data[:, w * RAW_WIN:(w + 1) * RAW_WIN]) for w in range(n)])


def truth_from_summary(edf: Path, zoo: Path, n_windows: int) -> np.ndarray | None:
    """Per-window seizure label from `chbNN-summary.txt`, or None if it isn't beside the EDF."""
    sys.path.insert(0, str(zoo / "chbmit"))
    from prep_chbmit import parse_summary
    import config as C

    summary = edf.parent / f"{edf.stem.split('_')[0]}-summary.txt"
    if not summary.exists():
        return None
    seizures = parse_summary(summary).get(edf.name, [])
    win = int(C.WINDOW_S)
    return np.array([int(any(s < (w + 1) * win and e > w * win for s, e in seizures))
                     for w in range(n_windows)], dtype=int)


# ══ the three pipelines ════════════════════════════════════════════════════════════════

def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def torch_reference(windows: np.ndarray, zoo: Path, ckpt: Path) -> np.ndarray:
    """A — PyTorch, real `torch.stft`, baked p95 norm.  Returns P(seizure) per window."""
    sys.path.insert(0, str(zoo))
    import torch
    from common.biot_export import BiotExportConfig, ExportWrapper, load_classifier
    sys.path.insert(0, str(zoo / "chbmit"))
    import config as C

    cfg = BiotExportConfig(
        name="ref", upstream_dir=(zoo / "chbmit" / C.UPSTREAM_DIR).resolve(),
        ckpt=ckpt, out=Path("/dev/null"),
        bipolar_channels=C.BIPOLAR_CHANNELS, labels=C.LABELS,
        n_channels=C.N_CHANNELS, n_fft=C.N_FFT, hop_length=C.HOP_LENGTH,
        emb=C.EMB_SIZE, heads=C.HEADS, depth=C.DEPTH)
    model = ExportWrapper(load_classifier(cfg)).eval()

    out = []
    with torch.no_grad():
        for i in range(0, len(windows), 32):
            batch = torch.from_numpy(windows[i:i + 32].astype(np.float32))
            out.append(model(batch).numpy())
    return softmax(np.concatenate(out))[:, 1]


def onnx_reference(windows: np.ndarray, models: Path) -> np.ndarray:
    """C — the shipped graph, fed the reference's own tensors."""
    import onnxruntime as ort
    sess = ort.InferenceSession(str(models / "classifier.onnx"),
                                providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    out = []
    for i in range(0, len(windows), 32):
        out.append(sess.run(None, {name: windows[i:i + 32].astype(np.float32)})[0])
    return softmax(np.concatenate(out))[:, 1]


def rust_pipeline(root: Path, edf: Path, models: Path) -> tuple[np.ndarray, np.ndarray]:
    """B — the app.  Returns (start_s, P(seizure)) straight out of the example binary."""
    out = models / "_validate" / "rust.csv"
    cmd = ["cargo", "run", "--release", "--quiet", "--features", "onnx", "--example", "sleepfm_run", "--",
           str(edf), str(models), "--csv", str(out)]
    print("  $ " + " ".join(cmd[:7]) + " …")
    subprocess.run(cmd, cwd=root, check=True)

    starts, probs = [], []
    with out.open() as f:
        for row in csv.DictReader(f):
            starts.append(float(row["start_s"]))
            probs.append([float(v) for v in row["probs"].split("|")])
    return np.array(starts), np.array(probs)[:, 1]


# ══ scoring ════════════════════════════════════════════════════════════════════════════

def compare(label: str, a: np.ndarray, b: np.ndarray, tol: float,
            starts: np.ndarray | None = None) -> float:
    n = min(len(a), len(b))
    d = np.abs(a[:n] - b[:n])
    i = int(d.argmax())
    mark = "✓" if d.max() <= tol else "⚠"
    where = f"  worst @ {starts[i]:.0f} s ({a[i]:.4f} vs {b[i]:.4f})" if starts is not None else ""
    print(f"  {mark} {label:<34} max |Δp| {d.max():.3e}   mean {d.mean():.3e}{where}")
    return float(d.max())


def quality(p: np.ndarray, truth: np.ndarray, starts: np.ndarray,
            ref: np.ndarray | None = None) -> None:
    from sklearn.metrics import roc_auc_score

    n = min(len(p), len(truth))
    p, truth, starts = p[:n], truth[:n], starts[:n]
    pos = int(truth.sum())
    if not 0 < pos < n:
        print(f"  no seizure in this record ({pos} positive windows) — quality not scorable")
        return

    print(f"  {pos} seizure window(s) of {n} ({100 * pos / n:.1f}%)")
    print(f"  AUROC {roc_auc_score(truth, p):.4f}"
          "     (BIOT's own cross-patient CHB-MIT ≈ 0.7)")
    # The question a raw |Δp| cannot answer: does the preprocessing gap change the model's
    # *answer*?  Report the delta in the only unit that means anything here — AUROC over
    # `pos × neg` pairs moves in steps of 1/(pos·neg), so the gap is best read as "how many
    # ranking pairs swapped".  A bare 4-decimal difference invites reading noise as signal.
    if ref is not None:
        pairs = pos * (n - pos)
        delta = roc_auc_score(truth, ref[:n]) - roc_auc_score(truth, p)
        print(f"        reference AUROC {roc_auc_score(truth, ref[:n]):.4f} — "
              f"Δ {delta:+.4f} = {abs(delta) * pairs:.0f} of {pairs} ranking pairs swapped")

    order = np.argsort(-p)
    ranks = np.flatnonzero(truth[order] == 1) + 1
    print(f"  seizure windows rank {ranks.tolist()} of {n} by P(seizure)")
    print(f"  top-ranked window: {starts[order[0]]:.0f} s  p={p[order[0]]:.4f}"
          f"  ({'SEIZURE' if truth[order[0]] else 'not a seizure'})")
    print(f"  P(seizure): max {p.max():.4f} on seizure windows "
          f"{p[truth == 1].max():.4f}, median elsewhere {np.median(p[truth == 0]):.4f}")
    if p.max() < 0.5:
        print("  ⓘ never crosses 0.5, so argmax reports non_seizure everywhere: the head is")
        print("    uncalibrated (BCE on ~1% positives), not blind.  Ranking is what works.")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("edf", type=Path, help="a CHB-MIT record, e.g. chb01_03.edf")
    ap.add_argument("--zoo", type=Path, default=root.parent / "model-zoo",
                    help="the external training repo (for the reference model + prep)")
    ap.add_argument("--models", type=Path, default=root / "models" / "chbmit")
    ap.add_argument("--ckpt", type=Path, default=None,
                    help="finetuned .pt for the PyTorch reference "
                         "[default: <zoo>/chbmit/checkpoints/biot_chbmit.pt]")
    ap.add_argument("--tol", type=float, default=1e-3,
                    help="max |Δp| accepted as port-faithful")
    ap.add_argument("--volts", action="store_true",
                    help="feed the reference volts (mne's native units) instead of µV, to "
                         "check the baked p95 norm really is scale-invariant")
    a = ap.parse_args()

    ckpt = a.ckpt or (a.zoo / "chbmit" / "checkpoints" / "biot_chbmit.pt")
    edf = a.edf.resolve()
    print(f"record  {edf}")
    for p, what in [(edf, "recording"), (ckpt, "checkpoint"),
                    (a.models / "classifier.onnx", "exported graph")]:
        if not p.exists():
            sys.exit(f"missing {what}: {p}")

    print("\nreference prep (as trained: per-window scipy-FFT resample 2560 → 2000)")
    windows = load_windows(edf, a.zoo, to_microvolts=not a.volts)
    print(f"  {len(windows)} windows × {windows.shape[1]} ch × {windows.shape[2]} samples"
          f"   ({'volts' if a.volts else 'µV'}, p95 |x| = "
          f"{np.quantile(np.abs(windows), 0.95):.4g})")

    print("\nA  pytorch reference")
    ref = torch_reference(windows, a.zoo, ckpt)
    print("\nC  onnx graph, reference tensors")
    onnx = onnx_reference(windows, a.models)
    print("\nB  rust pipeline (whole-recording polyphase resample)")
    starts, rust = rust_pipeline(root, edf, a.models)
    print(f"  {len(rust)} predictions")

    print("\n" + "=" * 72)
    print("PORT FIDELITY   compared on P(seizure), not argmax — see the module docstring")
    compare("A vs C   graph  (torch → onnx)", ref, onnx, a.tol, starts)
    pre = compare("C vs B   prep   (fft/window → polyphase)", onnx, rust, a.tol, starts)
    end = compare("A vs B   end to end", ref, rust, a.tol, starts)

    if end <= a.tol:
        print(f"\n  ✓ the Rust pipeline reproduces the reference within {a.tol:g}")
    elif pre > a.tol:
        print("\n  ⚠ the gap is in PREPROCESSING, not the graph.  The reference resamples")
        print("    each 10 s window with an FFT; the manifest asks for polyphase over the")
        print("    whole recording.  Either switch the manifest to `Linear`/re-prep to")
        print("    match, or accept it — but it is now measured, not assumed.")
    else:
        print("\n  ⚠ the graph itself disagrees — export or runtime bug, not preprocessing.")

    print("\nMODEL QUALITY   vs the seizure intervals in chbNN-summary.txt")
    truth = truth_from_summary(edf, a.zoo, len(rust))
    if truth is None:
        print("  no chbNN-summary.txt beside the EDF — skipping "
              "(download it next to the record to score quality)")
    else:
        quality(rust, truth, starts, ref)


if __name__ == "__main__":
    main()
