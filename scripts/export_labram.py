#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "torch>=2.2",
#   "numpy>=1.26",
#   "onnx>=1.16",
#   "onnxruntime>=1.19",
#   "braindecode[hub]>=0.9",
#   "safetensors>=0.4",
#   "huggingface-hub>=0.25",
# ]
# ///
"""Export LaBraM (MIT / BSD-3-Clause) EEG foundation encoder to a verified Phasic DirectOnnx bundle.

Uses Phasic's `InputRole::VocabIds` (`BindDtype::I64`) binding so each recording channel is
automatically mapped to LaBraM's standard 10-20 / 10-10 positional token vocabulary.

Usage:
    python3 scripts/export_labram.py --print-manifest
    uv run scripts/export_labram.py --out dist/labram-base
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Standard 10-20 / 10-10 positional vocabulary (index 0 = unknown/CLS offset).
LABRAM_STANDARD_1020_VOCAB: list[str] = [
    "UNK",
    "FP1", "FPZ", "FP2", "AF9", "AF7", "AF5", "AF3", "AF1", "AFZ", "AF2", "AF4", "AF6", "AF8", "AF10",
    "F9", "F7", "F5", "F3", "F1", "FZ", "F2", "F4", "F6", "F8", "F10",
    "FT9", "FT7", "FC5", "FC3", "FC1", "FCZ", "FC2", "FC4", "FC6", "FT8", "FT10",
    "T9", "T7", "C5", "C3", "C1", "CZ", "C2", "C4", "C6", "T8", "T10",
    "TP9", "TP7", "CP5", "CP3", "CP1", "CPZ", "CP2", "CP4", "CP6", "TP8", "TP10",
    "P9", "P7", "P5", "P3", "P1", "PZ", "P2", "P4", "P6", "P8", "P10",
    "PO9", "PO7", "PO5", "PO3", "PO1", "POZ", "PO2", "PO4", "PO6", "PO8", "PO10",
    "O1", "OZ", "O2", "O9", "IZ", "O10",
    "T3", "T5", "T4", "T6", "M1", "M2", "A1", "A2",
]

LABRAM_LICENSE_NOTICE = """\
LaBraM Foundation Encoder — Licence & Attribution Notice
Upstream code:    https://github.com/935963004/LaBraM (MIT License)
Braindecode port: https://huggingface.co/braindecode/labram-pretrained (BSD-3-Clause)
Citation: Jiang, W.-B., Zhao, L.-M., & Lu, B.-L. (2024). Large Brain Model for Learning
Generic Representations with Tremendous EEG Data in BCI. ICLR 2024 Spotlight.
"""


def build_manifest(*, f16: bool = False, dim: int = 200, max_abs_err: float | None = None) -> dict[str, Any]:
    dtype = "F16" if f16 else "F32"
    manifest: dict[str, Any] = {
        "version": 2,
        "name": "LaBraM — EEG foundation encoder",
        "backend": "Onnx",
        "input": {
            "sfreq_hz": 200.0,
            "window_s": 4.0,
            "hop_s": 4.0,
            "pad_last": False,
            "patch": {"len_s": 1.0, "hop_s": 1.0},
            "resample": "Polyphase",
            "normalize": "Off",
            "clamp": None,
            "dtype": dtype,
            "input_name": "",
            "reference": "Any",
            "prep": {
                "bandpass_hz": [0.1, 75.0],
                "filter_order": 4,
                "notch": {"AutoMains": {"harmonics": False}},
                "unit": "uV",
                "filter_scope": "Eeg",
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
                "id": "encode",
                "kind": {
                    "Windows": {
                        "graph": {
                            "file": "encoder.onnx",
                            "inputs": [
                                {"name": "x", "role": "Data", "dtype": "F32", "group": None},
                                {
                                    "name": "input_chans",
                                    "role": {
                                        "VocabIds": {
                                            "vocab": LABRAM_STANDARD_1020_VOCAB,
                                            "unknown_id": 0,
                                            "unbatched": True,
                                        }
                                    },
                                    "dtype": "I64",
                                    "group": None,
                                },
                            ],
                            "output": "embedding",
                        }
                    }
                },
            }
        ],
        "output": {
            "kind": "Embedding",
            "dim": dim,
            "labels": [],
            "output_name": "embedding",
            "span_s": None,
            "presentation": None,
        },
        "_license": "MIT",
        "_source": "https://github.com/935963004/LaBraM ; https://huggingface.co/braindecode/labram-pretrained",
        "_notes": "200 Hz EEG foundation encoder with 10-20/10-10 channel vocabulary IDs; train a few-shot probe in Phasic's Infer pane.",
    }
    if max_abs_err is not None:
        manifest["_verified"] = {
            "max_abs_error_vs_pytorch": {"encoder": float(max_abs_err)},
            "dtype": dtype,
        }
    return manifest


def export_model(hf_repo: str, out_dir: Path, f16: bool) -> float:
    import inspect
    import numpy as np
    import onnxruntime as ort
    import torch
    from braindecode.models import Labram  # type: ignore

    def _pool(feats: Any) -> torch.Tensor:
        if isinstance(feats, dict):
            t = feats.get("features")
            if t is None:
                t = feats.get("embedding")
            if t is None:
                raise KeyError(f"feature dict missing 'features'/'embedding': {list(feats.keys())}")
            feats = t
        while feats.ndim > 2:
            feats = feats.mean(dim=1)
        return feats

    class LabramEncoder(torch.nn.Module):
        def __init__(self, base: torch.nn.Module, mode: str):
            super().__init__()
            self.base = base
            self.mode = mode

        def forward(self, x: torch.Tensor, input_chans: torch.Tensor) -> torch.Tensor:
            # x: [N, C, P, 200] (uV -> /100), input_chans: [C] int64 token ids
            xs = x / 100.0
            cls_zero = torch.zeros(1, dtype=torch.int64, device=input_chans.device)
            full_chans = torch.cat([cls_zero, input_chans], dim=0)
            if self.mode == "ff_3d_cls":
                return _pool(self.base.forward_features(xs.flatten(2), input_chans=full_chans))
            if self.mode == "ff_3d_raw":
                return _pool(self.base.forward_features(xs.flatten(2), input_chans=input_chans))
            if self.mode == "ff_4d_cls":
                return _pool(self.base.forward_features(xs, input_chans=full_chans))
            if self.mode == "ff_4d_raw":
                return _pool(self.base.forward_features(xs, input_chans=input_chans))
            raise ValueError(f"unknown LaBraM export mode: {self.mode}")

    base = Labram.from_pretrained(hf_repo).eval()
    dtype = torch.float16 if f16 else torch.float32
    dummy_x19 = torch.randn(2, 19, 4, 200, dtype=dtype)
    dummy_ch19 = torch.arange(1, 20, dtype=torch.int64)
    dummy_x8 = torch.randn(1, 8, 4, 200, dtype=dtype)
    dummy_ch8 = torch.arange(1, 9, dtype=torch.int64)

    chosen_model: LabramEncoder | None = None
    chosen_mode = ""
    dim = 0
    errors: list[str] = []
    c19_passed_only: list[str] = []
    for mode in ("ff_3d_cls", "ff_3d_raw", "ff_4d_cls", "ff_4d_raw"):
        cand = LabramEncoder(base, mode).eval()
        if f16:
            cand = cand.half()
        try:
            with torch.no_grad():
                o19 = cand(dummy_x19, dummy_ch19)
        except Exception as exc:
            errors.append(f"  - {mode} (C=19): {type(exc).__name__}: {exc}")
            continue
        try:
            with torch.no_grad():
                o8 = cand(dummy_x8, dummy_ch8)
            if o19.ndim != 2 or o8.ndim != 2 or o19.shape[0] != 2 or o8.shape[0] != 1:
                raise RuntimeError(f"unexpected output shapes {tuple(o19.shape)} / {tuple(o8.shape)}")
            if o19.shape[1] != o8.shape[1] or o19.shape[1] <= 1:
                raise RuntimeError(f"mismatched/degenerate embedding dim {tuple(o19.shape)} / {tuple(o8.shape)}")
            chosen_model = cand
            chosen_mode = mode
            dim = int(o19.shape[1])
            break
        except Exception as exc:
            c19_passed_only.append(mode)
            errors.append(f"  - {mode} (C=19 ok {tuple(o19.shape)}, C=8 failed): {type(exc).__name__}: {exc}")

    if chosen_model is None:
        pos_shape = tuple(base.position_embedding.shape) if getattr(base, "position_embedding", None) is not None else None
        print(f"ERROR: no LaBraM feature pathway passed both C=19 and C=8 ({type(base).__name__}):", file=sys.stderr)
        print("\n".join(errors), file=sys.stderr)
        print(f"  base.n_chans={getattr(base, 'n_chans', None)}, position_embedding.shape={pos_shape}", file=sys.stderr)
        if c19_passed_only:
            print(
                f"  NOTE: C=19 passed for {c19_passed_only} while C=8 failed — Braindecode's Labram likely reads static self.n_chans.",
                file=sys.stderr,
            )
        sys.exit(1)

    print(f"LaBraM pathway: {chosen_mode} (embedding dim={dim})", file=sys.stderr)

    for p in chosen_model.parameters():
        p.requires_grad_(False)

    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "encoder.onnx"
    export_kwargs: dict[str, Any] = {
        "input_names": ["x", "input_chans"],
        "output_names": ["embedding"],
        "dynamic_axes": {
            "x": {0: "N", 1: "C"},
            "input_chans": {0: "C"},
            "embedding": {0: "N"},
        },
        "opset_version": 17,
        "do_constant_folding": False,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False
    prev_mha = torch.backends.mha.get_fastpath_enabled() if hasattr(torch.backends, "mha") else None
    if prev_mha is not None:
        torch.backends.mha.set_fastpath_enabled(False)
    try:
        with torch.no_grad():
            torch.onnx.export(chosen_model, (dummy_x19, dummy_ch19), str(onnx_path), **export_kwargs)
    finally:
        if prev_mha is not None:
            torch.backends.mha.set_fastpath_enabled(prev_mha)

    with torch.no_grad():
        ref_19 = chosen_model(dummy_x19, dummy_ch19).float().numpy()
        ref_8 = chosen_model(dummy_x8, dummy_ch8).float().numpy()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    got_19 = sess.run(
        ["embedding"],
        {"x": dummy_x19.numpy(), "input_chans": dummy_ch19.numpy()},
    )[0].astype(np.float32)
    got_8 = sess.run(
        ["embedding"],
        {"x": dummy_x8.numpy(), "input_chans": dummy_ch8.numpy()},
    )[0].astype(np.float32)
    err_19 = float(np.max(np.abs(ref_19 - got_19)))
    err_8 = float(np.max(np.abs(ref_8 - got_8)))
    max_abs = max(err_19, err_8)
    print(f"ORT parity: C=19 err={err_19:.3e}, C=8 err={err_8:.3e}", file=sys.stderr)
    tol = 1e-2 if f16 else 1e-4
    if max_abs > tol:
        sys.exit(f"ERROR: parity check failed (max_abs={max_abs:.6f} > {tol})")

    manifest = build_manifest(f16=f16, dim=dim, max_abs_err=max_abs)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (out_dir / "LICENSE").write_text(LABRAM_LICENSE_NOTICE, encoding="utf-8")
    return max_abs


def main() -> int:
    ap = argparse.ArgumentParser(description="Export LaBraM (MIT/BSD-3) to a Phasic DirectOnnx bundle.")
    ap.add_argument("--print-manifest", action="store_true", help="Emit manifest.json to stdout without torch")
    ap.add_argument("--hf-repo", default="braindecode/labram-pretrained", help="Hugging Face source repo")
    ap.add_argument("--out", type=Path, default=None, help="Output bundle directory")
    ap.add_argument("--f16", action="store_true", help="Export in IEEE-754 float16 (parity gate <= 1e-2)")
    args = ap.parse_args()

    if args.print_manifest:
        print(json.dumps(build_manifest(f16=args.f16), indent=2))
        return 0

    if not args.out:
        sys.exit("ERROR: --out is required unless --print-manifest is set")

    err = export_model(args.hf_repo, args.out, args.f16)
    print(f"Exported LaBraM to {args.out} (max_abs_err={err:.3e})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
