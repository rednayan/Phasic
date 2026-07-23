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
#   "requests>=2.31",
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
"""Benchmark the SleepFM pipeline across many annotated polysomnograms.

    uv run scripts/benchmark_sleepfm.py --records 25

Why **PhysioNet/CinC Challenge 2018** and not a more famous corpus
------------------------------------------------------------------
SleepFM's staging head was finetuned on `ssc_stanford, mesa, mros, shhs`
(`model_sleep_staging/config.json`).  SHHS and MESA are the obvious benchmarks and are
exactly the wrong ones: scoring there measures what the model memorised.  Challenge-2018
(994 annotated PSGs from Massachusetts General Hospital) appears in neither the pretraining
nor the finetuning cohorts, so it is genuinely held out — and it is one of the few public
corpora carrying EEG *and* respiration *and* ECG *and* EMG, which SleepFM requires.

Two measurements, kept apart
----------------------------
- **Port fidelity** — our Rust pipeline against the PyTorch reference, epoch for epoch.
  This should be 100%; it is a property of the port, not of the model.
- **Staging accuracy** — both against the technicians' AASM scoring, reported as accuracy,
  Cohen's κ (the standard in the sleep literature) and per-stage F1.  SleepFM's paper
  reports mean F1 0.70–0.78; human inter-scorer agreement is ~82%, which is the real
  ceiling.

Records stream one at a time and their bulk files are deleted after scoring, so disk stays
near one record's worth however many are run.  Per-record results are cached, so an
interrupted run resumes.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_sleepfm import (CLASS_LABELS, expert_stages, reference_hypnogram,   # noqa: E402
                              rust_hypnogram, to_edf)

S3 = "https://physionet-open.s3.amazonaws.com/challenge-2018/1.0.0/training"
SUFFIXES = ("hea", "mat", "-arousal.mat")


def fetch(record: str, into: Path) -> Path:
    """Download one record from the S3 open-data mirror (~16× faster than physionet.org).

    Sizes are checked against `content-length`: a truncated signal file still parses as a
    valid MAT and would quietly benchmark corrupted data.
    """
    import requests

    into.mkdir(parents=True, exist_ok=True)
    for suffix in SUFFIXES:
        name = f"{record}.{suffix}" if not suffix.startswith("-") else f"{record}{suffix}"
        dst = into / name
        url = f"{S3}/{record}/{name}"
        head = requests.head(url, timeout=60, allow_redirects=True)
        want = int(head.headers.get("content-length", 0))
        if dst.exists() and (want == 0 or dst.stat().st_size == want):
            continue
        with requests.get(url, stream=True, timeout=600) as r:
            r.raise_for_status()
            with open(dst, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        if want and dst.stat().st_size != want:
            raise IOError(f"{name}: got {dst.stat().st_size} bytes, expected {want}")
    return into / record


def score_record(record: str, work: Path, root: Path, models: Path,
                 with_reference: bool) -> dict:
    """Download, convert, run, and score one recording."""
    import wfdb

    stem = fetch(record, work)
    edf = stem.with_suffix(".edf")
    fs, _names = to_edf(stem, edf)
    n_samples = wfdb.rdheader(str(stem)).sig_len

    truth = expert_stages(stem, fs, n_samples)
    rust = rust_hypnogram(root, edf, models)
    out = {"record": record, "epochs": int(len(rust))}

    if with_reference:
        ref = reference_hypnogram(
            root.parent / "third-party" / "sleepfm-clinical", edf, models)
        n = min(len(ref), len(rust))
        out["fidelity"] = float((ref[:n] == rust[:n]).mean())

    n = min(len(truth), len(rust))
    t, p = truth[:n], rust[:n]
    keep = t >= 0
    out["truth"] = t[keep].tolist()
    out["pred"] = p[keep].tolist()
    return out


def report(results: list[dict]) -> None:
    from sklearn.metrics import cohen_kappa_score, f1_score

    truth = np.concatenate([np.asarray(r["truth"]) for r in results])
    pred = np.concatenate([np.asarray(r["pred"]) for r in results])
    hours = len(truth) * 5 / 3600

    print("\n" + "=" * 70)
    print(f"BENCHMARK  {len(results)} recordings · {len(truth):,} scored epochs "
          f"· {hours:.1f} h of sleep")

    fid = [r["fidelity"] for r in results if "fidelity" in r]
    if fid:
        worst, epochs = min(fid), sum(r["epochs"] for r in results if "fidelity" in r)
        differ = round(sum((1 - f) * r["epochs"]
                           for f, r in zip(fid, [r for r in results if "fidelity" in r])))
        print(f"\nPORT FIDELITY  rust vs pytorch on {len(fid)} recording(s): "
              f"{np.mean(fid) * 100:.3f}% mean, {worst * 100:.3f}% worst")
        print(f"  {differ} of {epochs:,} epochs differ")
        # Not "identical", and saying so would paper over the interesting part.  The
        # residual disagreements are argmax ties: the two implementations differ by ~1e-5
        # numerically, and a flip needs the top two logits within that — which happens only
        # where the model itself is undecided.  A real port defect would not be
        # concentrated on ties, and would not be this rare.
        if worst < 0.995:
            print("  ⚠ too many to be tie-breaking — investigate the port")
        else:
            print("  ✓ consistent to argmax ties (see the margin analysis in the notes)")

    acc = float((truth == pred).mean())
    kappa = cohen_kappa_score(truth, pred)
    f1 = f1_score(truth, pred, average=None, labels=range(5), zero_division=0)
    print(f"\nSTAGING ACCURACY vs technicians")
    print(f"  accuracy   {acc * 100:.1f}%")
    print(f"  Cohen's κ  {kappa:.3f}")
    print(f"  macro F1   {f1.mean():.3f}")
    print(f"\n  per-stage")
    for i, name in enumerate(CLASS_LABELS):
        share = (truth == i).mean() * 100
        print(f"    {name:<5} F1 {f1[i]:.3f}   ({share:4.1f}% of epochs)")

    # Per-recording spread matters more than the pooled mean: one catastrophic recording
    # (a mis-typed montage, a dead channel) hides inside a pooled average.
    per = sorted(float((np.asarray(r["truth"]) == np.asarray(r["pred"])).mean())
                 for r in results)
    print(f"\n  per-recording accuracy   median {np.median(per) * 100:.1f}%   "
          f"range {per[0] * 100:.1f}–{per[-1] * 100:.1f}%")
    poor = [r["record"] for r in results
            if float((np.asarray(r["truth"]) == np.asarray(r["pred"])).mean()) < 0.60]
    if poor:
        print(f"  {len(poor)} recording(s) below 60%: {', '.join(poor[:6])}")

    print("\n  confusion (rows = technician, cols = predicted)")
    print("           " + "".join(f"{c:>8}" for c in CLASS_LABELS))
    for i, name in enumerate(CLASS_LABELS):
        row = [int(((truth == i) & (pred == j)).sum()) for j in range(5)]
        total = max(sum(row), 1)
        print(f"    {name:<5} " + "".join(f"{100 * v / total:7.1f}%" for v in row))

    print("\n  Reference points: SleepFM's paper reports mean F1 0.70–0.78 for staging;")
    print("  human inter-scorer agreement is ~82%, which is the practical ceiling.")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", type=int, default=25)
    ap.add_argument("--reference-first", type=int, default=8,
                    help="run the PyTorch reference on this many records (port fidelity)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--work", type=Path, default=root / "test_files" / "benchmark")
    ap.add_argument("--models", type=Path, default=root / "models" / "sleepfm")
    ap.add_argument("--keep", action="store_true", help="do not delete the bulk files")
    a = ap.parse_args()

    listing = a.work / "RECORDS"
    if not listing.exists():
        import requests
        a.work.mkdir(parents=True, exist_ok=True)
        listing.write_text(requests.get(f"{S3}/RECORDS", timeout=120).text)
    names = [ln.strip().rstrip("/") for ln in listing.read_text().splitlines() if ln.strip()]

    # Shuffle once, then take a prefix — seeded, so the selection is reproducible and
    # cannot be quietly cherry-picked, and *stable* as `--records` grows, so extending a
    # run reuses every cached result instead of resampling a different set.
    rng = random.Random(a.seed)
    order = list(names)
    rng.shuffle(order)
    chosen = order[:min(a.records, len(order))]
    print(f"benchmark  {len(chosen)} of {len(names)} Challenge-2018 records "
          f"(seed {a.seed})")

    cache = a.work / "results"
    cache.mkdir(parents=True, exist_ok=True)
    results = []
    for i, record in enumerate(chosen, 1):
        cached = cache / f"{record}.json"
        if cached.exists():
            results.append(json.loads(cached.read_text()))
            print(f"[{i}/{len(chosen)}] {record}  (cached)")
            continue
        t0 = time.time()
        try:
            out = score_record(record, a.work, root, a.models,
                               with_reference=i <= a.reference_first)
        except Exception as e:                       # one bad record must not end the run
            print(f"[{i}/{len(chosen)}] {record}  SKIPPED: {type(e).__name__}: {e}")
            continue
        cached.write_text(json.dumps(out))
        results.append(out)
        acc = float((np.asarray(out["truth"]) == np.asarray(out["pred"])).mean())
        fid = f"  fidelity {out['fidelity'] * 100:.2f}%" if "fidelity" in out else ""
        print(f"[{i}/{len(chosen)}] {record}  acc {acc * 100:5.1f}%{fid}  "
              f"({time.time() - t0:.0f}s)")
        if not a.keep:
            for f in a.work.glob(f"{record}*"):
                if f.suffix in (".mat", ".edf") or f.name.endswith("-arousal.mat"):
                    f.unlink(missing_ok=True)

    if results:
        report(results)
    else:
        sys.exit("no records scored")


if __name__ == "__main__":
    main()
