#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10,<3.11"
# dependencies = [
#   "torch==2.5.1",
#   "einops==0.7.0",
#   "numpy==1.25.2",
#   "h5py==3.11.0",
#   "mne==1.7.0",
#   "pyedflib==0.1.37",
#   "scipy==1.11.3",
#   "loguru==0.7.2",
#   "pandas==2.1.1",
#   "pyyaml",
#   "tqdm==4.66.2",
#   "wfdb==4.1.2",
#   "scikit-learn==1.3.1",
#   "onnxruntime>=1.17",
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
"""Validate the SleepFM pipeline against a **real** annotated polysomnogram.

    uv run scripts/validate_sleepfm.py test_files/real-psg/tr03-0005

Two questions, deliberately kept apart because they have different right answers:

1. **Is our Rust port faithful?**  Run the PyTorch reference and our Rust pipeline over
   the same recording and compare their hypnograms.  These should agree almost exactly;
   any disagreement is a bug in the port, not a property of the model.  This is the claim
   worth proving, and the only one that can approach 100%.

2. **Is the model any good on this recording?**  Compare both against the technician's
   scoring.  SleepFM's paper reports mean F1 **0.70–0.78** for staging, and human
   inter-scorer agreement is only ~82%, so ~70–80% here is the *expected* result.
   Agreement near 100% would mean the labels had leaked; agreement near chance (20%), or
   another degenerate all-one-stage output, would mean the preprocessing is broken.

The recording is one record of the PhysioNet Challenge 2018 training set (Open Data
Commons Attribution License), chosen because it carries all four modality groups SleepFM
requires — most public PSG corpora are missing ECG or respiration entirely.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

# The 30-second epochs the technician scored, mapped onto SleepFM's class order.
# `undefined` is dropped rather than folded into Wake: it means "not scored", and
# scoring our prediction against it would penalise the model for the annotator's gap.
STAGE_TO_CLASS = {
    "wake": 0, "w": 0,
    "nonrem1": 1, "n1": 1,
    "nonrem2": 2, "n2": 2,
    "nonrem3": 3, "n3": 3,
    "rem": 4, "r": 4,
}
CLASS_LABELS = ["Wake", "N1", "N2", "N3", "REM"]


# ══ the recording ══════════════════════════════════════════════════════════════════════

def to_edf(record: Path, out: Path) -> tuple[float, list[str]]:
    """Convert a WFDB record to EDF so the Rust reader and MNE see the *same* bytes.

    Both sides then start from one file rather than from two independent readers of the
    WFDB format, which removes an entire class of "did they load it identically?" doubt
    from the comparison below.
    """
    import wfdb
    import pyedflib

    rec = wfdb.rdrecord(str(record))
    sig = np.asarray(rec.p_signal, dtype=np.float64)          # [samples, channels]
    fs = float(rec.fs)
    names = list(rec.sig_name)
    print(f"  {len(names)} channels @ {fs:g} Hz, {sig.shape[0] / fs / 3600:.2f} h")

    out.parent.mkdir(parents=True, exist_ok=True)
    w = pyedflib.EdfWriter(str(out), len(names), file_type=pyedflib.FILETYPE_EDFPLUS)
    headers = []
    for i, name in enumerate(names):
        col = sig[:, i]
        finite = col[np.isfinite(col)]
        lo, hi = (float(finite.min()), float(finite.max())) if finite.size else (-1.0, 1.0)
        # EDF stores the physical bounds as 8 ASCII characters, so a value like
        # -134.31605432609805 is written truncated — *inwards*, which clips the very peaks
        # it was meant to bracket.  Round outwards to integers instead: the source is
        # int16-quantised anyway, so this costs no resolution and can never clip.
        lo, hi = float(np.floor(lo)) - 1.0, float(np.ceil(hi)) + 1.0
        if hi <= lo:                       # a constant channel still needs a valid range
            lo, hi = lo - 1.0, hi + 1.0
        headers.append({
            "label": name, "dimension": rec.units[i] or "uV",
            "sample_frequency": fs,
            "physical_min": lo, "physical_max": hi,
            "digital_min": -32768, "digital_max": 32767,
            "transducer": "", "prefilter": "",
        })
    w.setSignalHeaders(headers)
    w.writeSamples([np.nan_to_num(sig[:, i]) for i in range(len(names))])
    w.close()
    print(f"  wrote {out} ({out.stat().st_size / 1e6:.0f} MB)")
    return fs, names


def expert_stages(record: Path, fs: float, n_samples: int) -> np.ndarray:
    """The technician's scoring, as one class per **5-second** epoch (SleepFM's grain).

    The challenge stores stages as per-sample binary masks, one array per stage, inside
    `<record>-arousal.mat` (a MATLAB v7.3 / HDF5 file).  Sampling the mask at each epoch's
    midpoint avoids the boundary ambiguity of a 30 s label straddling 5 s epochs.
    """
    import h5py

    path = record.with_name(record.name + "-arousal.mat")
    per_sample = np.full(n_samples, -1, dtype=np.int8)
    with h5py.File(path, "r") as f:
        group = f["data"]["sleep_stages"]
        for key in group:
            cls = STAGE_TO_CLASS.get(key.lower())
            if cls is None:                       # "undefined" — left as -1
                continue
            mask = np.asarray(group[key]).reshape(-1).astype(bool)
            per_sample[: len(mask)][mask[:n_samples]] = cls

    step = int(round(5.0 * fs))                   # 5 s epochs
    mids = np.arange(step // 2, n_samples, step)
    return per_sample[mids]


# ══ the two pipelines ══════════════════════════════════════════════════════════════════

def reference_hypnogram(repo: Path, edf: Path, models: Path) -> np.ndarray:
    """Run the PyTorch reference end to end and return one class per 5 s epoch."""
    sys.path[:0] = [str(repo), str(repo / "sleepfm")]
    import torch
    from export_sleepfm import (import_repo, build_encoder, build_stager, preprocess,
                                encode_recording, stage_sequence, EncoderEmbedding, Stager)

    (SetTransformer, SleepEventLSTM, DatasetCls, collate_fn, Converter) = import_repo(repo)
    ckpt = repo / "sleepfm" / "checkpoints"
    base_cfg = json.loads((ckpt / "model_base" / "config.json").read_text())
    stage_cfg = json.loads((ckpt / "model_sleep_staging" / "config.json").read_text())
    groups = json.loads((repo / "sleepfm" / "configs" / "channel_groups.json").read_text())

    enc = EncoderEmbedding(build_encoder(
        SetTransformer, base_cfg, ckpt / "model_base" / "best.pt")).eval()
    head = Stager(build_stager(
        SleepEventLSTM, stage_cfg, ckpt / "model_sleep_staging" / "best.pth")).eval()

    hdf5 = models / "_validate" / "recording.hdf5"
    hdf5.parent.mkdir(parents=True, exist_ok=True)
    if hdf5.exists():
        hdf5.unlink()
    preprocess(Converter, edf, hdf5, base_cfg["sampling_freq"])

    embeddings, _ = encode_recording(
        DatasetCls, collate_fn, enc, base_cfg, groups, hdf5)
    x, mask = stage_sequence(embeddings, base_cfg["modality_types"])
    with torch.no_grad():
        logits = head(torch.from_numpy(x), torch.from_numpy(mask)).numpy()
    return logits[0].argmax(-1)


def rust_hypnogram(root: Path, edf: Path, models: Path) -> np.ndarray:
    """Run our Rust pipeline via the example binary and read back its per-epoch classes."""
    out = models / "_validate" / "rust.csv"
    cmd = ["cargo", "run", "--release", "--quiet", "--features", "onnx", "--example", "sleepfm_run", "--",
           str(edf), str(models), "--csv", str(out)]
    print("  $ " + " ".join(cmd[:6]) + " …")
    subprocess.run(cmd, cwd=root, check=True)
    classes = np.loadtxt(out, delimiter=",", skiprows=1, usecols=1, dtype=int)
    return classes


# ══ scoring ════════════════════════════════════════════════════════════════════════════

def agreement(a: np.ndarray, b: np.ndarray, keep: np.ndarray | None = None) -> float:
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    if keep is not None:
        k = keep[:n]
        a, b = a[k], b[k]
    return float((a == b).mean()) if len(a) else float("nan")


def confusion(truth: np.ndarray, pred: np.ndarray) -> None:
    from sklearn.metrics import f1_score
    n = min(len(truth), len(pred))
    truth, pred = truth[:n], pred[:n]
    keep = truth >= 0
    truth, pred = truth[keep], pred[keep]

    print(f"\n  per-stage F1 ({len(truth)} scored epochs)")
    f1 = f1_score(truth, pred, average=None, labels=range(5), zero_division=0)
    for i, name in enumerate(CLASS_LABELS):
        share = (truth == i).mean() * 100
        print(f"    {name:<5} F1 {f1[i]:.3f}   ({share:4.1f}% of the night)")
    print(f"    macro F1 {f1.mean():.3f}")

    print("\n  confusion (rows = scored, cols = predicted)")
    print("           " + "".join(f"{c:>7}" for c in CLASS_LABELS))
    for i, name in enumerate(CLASS_LABELS):
        row = [(int(((truth == i) & (pred == j)).sum())) for j in range(5)]
        total = max(sum(row), 1)
        print(f"    {name:<5} " + "".join(f"{100 * v / total:6.1f}%" for v in row))


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("record", type=Path,
                    help="WFDB record stem, e.g. test_files/real-psg/tr03-0005")
    ap.add_argument("--repo", type=Path,
                    default=root.parent / "third-party" / "sleepfm-clinical")
    ap.add_argument("--models", type=Path, default=root / "models" / "sleepfm")
    ap.add_argument("--skip-reference", action="store_true",
                    help="only run the Rust pipeline (skips the PyTorch comparison)")
    a = ap.parse_args()

    record = a.record.resolve()
    edf = record.with_suffix(".edf")
    print(f"record  {record}")
    if not edf.exists():
        print("converting WFDB → EDF")
        fs, _names = to_edf(record, edf)
    else:
        import wfdb
        hea = wfdb.rdheader(str(record))
        fs = float(hea.fs)
        print(f"  reusing {edf.name}")

    import wfdb
    n_samples = wfdb.rdheader(str(record)).sig_len
    truth = expert_stages(record, fs, n_samples)
    scored = (truth >= 0).sum()
    print(f"expert  {len(truth)} epochs of 5 s, {scored} scored "
          f"({scored / len(truth) * 100:.0f}%)")

    print("\nrust pipeline")
    rust = rust_hypnogram(root, edf, a.models)
    print(f"  {len(rust)} predictions")
    # Expected, not a defect: the contract sets `pad_last: false` because upstream drops
    # the trailing remainder, so the last partial 300 s window is never scored.  Say so,
    # or the count mismatch below reads as a bug.
    if len(rust) < len(truth):
        short = (len(truth) - len(rust)) * 5 / 60
        print(f"  {len(truth) - len(rust)} fewer than the technician ({short:.1f} min): "
              f"the trailing partial window is dropped, as upstream drops it")

    ref = None
    if not a.skip_reference:
        print("\npytorch reference")
        ref = reference_hypnogram(a.repo, edf, a.models)
        print(f"  {len(ref)} predictions")

    print("\n" + "=" * 68)
    if ref is not None:
        same = agreement(ref, rust)
        print(f"PORT FIDELITY   rust vs pytorch: {same * 100:.3f}% of epochs identical")
        n = min(len(ref), len(rust))
        bad = np.flatnonzero(ref[:n] != rust[:n])
        if bad.size:
            # Expect a handful: the two implementations differ numerically by ~1e-5, so an
            # epoch flips only when its top two logits are within that — i.e. where the
            # model is undecided anyway.  Many differences, or ones on confident epochs,
            # would mean something else.
            print(f"  {len(bad)} differing epoch(s) at {bad[:10].tolist()}"
                  f"{' …' if bad.size > 10 else ''}")
        if same < 0.995:
            print("  ⚠ too many to be tie-breaking — the port is NOT faithful")
        else:
            print("  ✓ the Rust pipeline reproduces the reference, to argmax ties")

    keep = truth >= 0
    print(f"\nMODEL ACCURACY  rust vs technician: "
          f"{agreement(truth, rust, keep) * 100:.1f}% of scored epochs")
    if ref is not None:
        print(f"                pytorch vs technician: "
              f"{agreement(truth, ref, keep) * 100:.1f}%")
    print("  expected ~70–80%: SleepFM reports F1 0.70–0.78, and human inter-scorer")
    print("  agreement is itself only ~82%.  Near 100% would mean leaked labels.")
    confusion(truth, rust)


if __name__ == "__main__":
    main()
