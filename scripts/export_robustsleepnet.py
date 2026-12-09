#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "torch>=2.2",
#   "numpy>=1.26",
#   "onnx>=1.16",
#   "onnxruntime>=1.19",
# ]
# ///
"""Export Dreem-Organization/RobustSleepNet (MIT) to a verified Phasic DirectOnnx bundle.

Supports `--print-manifest` offline (stdlib only) to inspect/validate the v2 `ModelManifest`
schema, and full PyTorch -> ONNX export + parity verification (`<= 1e-4` F32, `<= 1e-2` F16)
when given `--checkpoint` and `--out`.

Usage:
    python3 scripts/export_robustsleepnet.py --print-manifest
    uv run scripts/export_robustsleepnet.py --checkpoint path/to/robustsleepnet.pth --out dist/robustsleepnet
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

MIT_LICENSE_NOTICE = """\
MIT License — RobustSleepNet (Dreem-Organization/RobustSleepNet)
Upstream: https://github.com/Dreem-Organization/RobustSleepNet
Citation: Guillot, A., & Thorey, V. (2021). RobustSleepNet: Transfer Learning for
Automated Sleep Staging at Scale. IEEE Trans. Neural Systems & Rehab. Eng., 29, 1441-1451.
"""


def build_manifest(*, f16: bool = False, max_abs_err: float | None = None) -> dict[str, Any]:
    dtype = "F16" if f16 else "F32"
    manifest: dict[str, Any] = {
        "version": 2,
        "name": "RobustSleepNet — EEG sleep staging",
        "backend": "Onnx",
        "input": {
            "sfreq_hz": 60.0,
            "window_s": 30.0,
            "hop_s": 30.0,
            "pad_last": False,
            "patch": None,
            "resample": "Polyphase",
            "normalize": "ZScore",
            "clamp": 20.0,
            "dtype": dtype,
            "input_name": "",
            "reference": "Any",
            "prep": {
                "bandpass_hz": [0.3, 25.0],
                "filter_order": 4,
                "filter_scope": "Eeg",
                "window_norm": {"ZScore": {"clamp": 20.0}},
            },
        },
        "groups": [
            {
                "name": "eeg",
                "count": None,
                "select": {"Kinds": {"kinds": ["Eeg"]}},
                "on_missing": "Error",
                "input_name": "",
                "optional": False,
            }
        ],
        "stages": [
            {
                "id": "stage",
                "kind": {
                    "Windows": {
                        "graph": {
                            "file": "robustsleepnet.onnx",
                            "inputs": [
                                {"name": "x", "role": "Data", "dtype": "F32", "group": None}
                            ],
                            "output": "logits",
                        }
                    }
                },
            }
        ],
        "output": {
            "kind": "Logits",
            "dim": 5,
            "labels": ["Wake", "N1", "N2", "N3", "REM"],
            "output_name": "logits",
            "span_s": None,
            "presentation": "StateSequence",
        },
        "_license": "MIT",
        "_source": "https://github.com/Dreem-Organization/RobustSleepNet",
        "_notes": "Fast permissive EEG-only sleep stager (30 s epochs, 60 Hz).",
    }
    if max_abs_err is not None:
        manifest["_verified"] = {
            "max_abs_error_vs_pytorch": {"robustsleepnet": float(max_abs_err)},
            "dtype": dtype,
        }
    return manifest


def export_model(repo_dir: Path, checkpoint: Path, out_dir: Path, f16: bool) -> float:
    import numpy as np
    import onnxruntime as ort
    import torch

    sys.path.insert(0, str(repo_dir.resolve()))
    try:
        from robustsleepnet.models.robustsleepnet import RobustSleepNet  # type: ignore
    except Exception as exc:
        sys.exit(
            f"ERROR: could not import RobustSleepNet from {repo_dir} ({exc}). "
            f"Clone https://github.com/Dreem-Organization/RobustSleepNet and pass --repo-dir."
        )

    state = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]

    model = RobustSleepNet(n_classes=5)
    model.load_state_dict(state, strict=False)
    model.eval()
    if f16:
        model = model.half()

    dummy = torch.randn(2, 2, 1800, dtype=torch.float16 if f16 else torch.float32)
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "robustsleepnet.onnx"
    torch.onnx.export(
        model,
        (dummy,),
        str(onnx_path),
        input_names=["x"],
        output_names=["logits"],
        dynamic_axes={"x": {0: "N", 1: "C"}, "logits": {0: "N"}},
        opset_version=17,
    )

    with torch.no_grad():
        ref = model(dummy).float().numpy()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    got = sess.run(["logits"], {"x": dummy.numpy()})[0].astype(np.float32)
    max_abs = float(np.max(np.abs(ref - got)))
    tol = 1e-2 if f16 else 1e-4
    if max_abs > tol:
        sys.exit(f"ERROR: parity check failed (max_abs={max_abs:.6f} > {tol})")

    manifest = build_manifest(f16=f16, max_abs_err=max_abs)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    lic_src = repo_dir / "LICENSE"
    if lic_src.is_file():
        (out_dir / "LICENSE").write_text(lic_src.read_text(encoding="utf-8"), encoding="utf-8")
    else:
        (out_dir / "LICENSE").write_text(MIT_LICENSE_NOTICE, encoding="utf-8")
    return max_abs


def main() -> int:
    ap = argparse.ArgumentParser(description="Export RobustSleepNet (MIT) to a Phasic DirectOnnx bundle.")
    ap.add_argument("--print-manifest", action="store_true", help="Emit manifest.json to stdout without torch")
    ap.add_argument("--repo-dir", type=Path, default=None, help="Path to cloned Dreem-Organization/RobustSleepNet")
    ap.add_argument("--checkpoint", type=Path, default=None, help="Path to pretrained .pth checkpoint")
    ap.add_argument("--out", type=Path, default=None, help="Output bundle directory")
    ap.add_argument("--f16", action="store_true", help="Export in IEEE-754 float16 (parity gate <= 1e-2)")
    args = ap.parse_args()

    if args.print_manifest:
        print(json.dumps(build_manifest(f16=args.f16), indent=2))
        return 0

    if not (args.repo_dir and args.checkpoint and args.out):
        sys.exit("ERROR: --repo-dir, --checkpoint, and --out are required unless --print-manifest is set")

    err = export_model(args.repo_dir, args.checkpoint, args.out, args.f16)
    print(f"Exported RobustSleepNet to {args.out} (max_abs_err={err:.3e})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
