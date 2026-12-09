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
"""Export CBraMod (MIT / BSD-3-Clause) EEG foundation encoder to a verified Phasic DirectOnnx bundle.

CBraMod uses criss-cross attention with asymmetric conditional positional encoding, so it
accepts arbitrary scalp-EEG channel sets without 3D coordinates or a fixed channel vocabulary,
and emits continuous window embeddings (`OutputKind::Embedding`) usable with Phasic's built-in
few-shot Cosine/Ridge probes.

Usage:
    python3 scripts/export_cbramod.py --print-manifest
    uv run scripts/export_cbramod.py --out dist/cbramod-base
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

CBRAMOD_LICENSE_NOTICE = """\
CBraMod Foundation Encoder — Licence & Attribution Notice
Upstream code:    https://github.com/wjq-learning/CBraMod (MIT License)
Braindecode port: https://huggingface.co/braindecode/cbramod-pretrained (BSD-3-Clause)
Citation: Wang, J., Zhao, S., Luo, Z., Zhou, Y., Jiang, H., Li, S., Li, T., & Pan, G. (2025).
CBraMod: A Criss-Cross Brain Foundation Model for EEG Decoding. ICLR 2025.
"""


def build_manifest(*, f16: bool = False, dim: int = 200, max_abs_err: float | None = None) -> dict[str, Any]:
    dtype = "F16" if f16 else "F32"
    manifest: dict[str, Any] = {
        "version": 2,
        "name": "CBraMod — EEG foundation encoder",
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
                "bandpass_hz": [0.3, 75.0],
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
                                {"name": "x", "role": "Data", "dtype": "F32", "group": None}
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
        "_source": "https://github.com/wjq-learning/CBraMod ; https://huggingface.co/braindecode/cbramod-pretrained",
        "_notes": "Arbitrary-montage 200 Hz EEG foundation encoder (4 s windows, 1 s patches); train a few-shot probe from annotations in Phasic's Infer pane.",
    }
    if max_abs_err is not None:
        manifest["_verified"] = {
            "max_abs_error_vs_pytorch": {"encoder": float(max_abs_err)},
            "dtype": dtype,
        }
    return manifest


def export_model(hf_repo: str, out_dir: Path, f16: bool, tol: float | None = None) -> float:
    import contextlib
    import inspect
    import math
    import numpy as np
    import onnxruntime as ort
    import torch
    from braindecode.models import CBraMod  # type: ignore

    @contextlib.contextmanager
    def _patch_rfft_for_onnx(root_module: torch.nn.Module):
        """Replace torch.fft.rfft with an exact real DFT MatMul for ONNX opset 17
        (universal across CPU, CUDA, CoreML, and DirectML — no complex tensors or DFT op)."""
        orig_rfft = torch.fft.rfft
        orig_abs = torch.abs
        orig_real = torch.real
        orig_imag = torch.imag
        orig_angle = torch.angle
        orig_view_as_real = torch.view_as_real

        class _RfftResult:
            __slots__ = ("real", "imag")

            def __init__(self, real: torch.Tensor, imag: torch.Tensor):
                self.real = real
                self.imag = imag

            @property
            def shape(self):
                return self.real.shape

            @property
            def ndim(self) -> int:
                return self.real.ndim

            @property
            def device(self):
                return self.real.device

            @property
            def dtype(self):
                return self.real.dtype

            def size(self, *args: Any, **kwargs: Any):
                return self.real.size(*args, **kwargs)

            def abs(self) -> torch.Tensor:
                if self.real.dtype == torch.float32:
                    return torch.sqrt(self.real * self.real + self.imag * self.imag)
                re32 = self.real.float()
                im32 = self.imag.float()
                return torch.sqrt(re32 * re32 + im32 * im32).to(dtype=self.real.dtype)

            def __abs__(self) -> torch.Tensor:
                return self.abs()

            def angle(self) -> torch.Tensor:
                if self.real.dtype == torch.float32:
                    return torch.atan2(self.imag, self.real)
                return torch.atan2(self.imag.float(), self.real.float()).to(dtype=self.real.dtype)

            def __getitem__(self, idx: Any) -> "_RfftResult":
                return _RfftResult(self.real[idx], self.imag[idx])

            def reshape(self, *args: Any, **kwargs: Any) -> "_RfftResult":
                return _RfftResult(self.real.reshape(*args, **kwargs), self.imag.reshape(*args, **kwargs))

            def view(self, *args: Any, **kwargs: Any) -> "_RfftResult":
                return _RfftResult(self.real.view(*args, **kwargs), self.imag.view(*args, **kwargs))

            def transpose(self, *args: Any, **kwargs: Any) -> "_RfftResult":
                return _RfftResult(self.real.transpose(*args, **kwargs), self.imag.transpose(*args, **kwargs))

            def permute(self, *args: Any, **kwargs: Any) -> "_RfftResult":
                return _RfftResult(self.real.permute(*args, **kwargs), self.imag.permute(*args, **kwargs))

            def to(self, *args: Any, **kwargs: Any) -> "_RfftResult":
                return _RfftResult(self.real.to(*args, **kwargs), self.imag.to(*args, **kwargs))

            def float(self) -> "_RfftResult":
                return _RfftResult(self.real.float(), self.imag.float())

            def __mul__(self, other: Any) -> "_RfftResult":
                return _RfftResult(self.real * other, self.imag * other)

            def __rmul__(self, other: Any) -> "_RfftResult":
                return _RfftResult(other * self.real, other * self.imag)

            def __truediv__(self, other: Any) -> "_RfftResult":
                return _RfftResult(self.real / other, self.imag / other)

        def _dft_rfft(
            x: torch.Tensor,
            n: int | None = None,
            dim: int = -1,
            norm: str | None = None,
            *,
            out: Any = None,
        ) -> _RfftResult:
            if out is not None:
                raise NotImplementedError("out= argument not supported in ONNX DFT replacement")
            nd = x.ndim
            d = dim if dim >= 0 else nd + dim
            if d != nd - 1:
                x = x.movedim(d, -1)
            orig_n = int(x.shape[-1])
            n_fft = orig_n if n is None else int(n)
            if n_fft < orig_n:
                x = x[..., :n_fft]
            elif n_fft > orig_n:
                x = torch.nn.functional.pad(x, (0, n_fft - orig_n))
            k = np.arange(n_fft // 2 + 1, dtype=np.float64)
            t = np.arange(n_fft, dtype=np.float64)
            angles = -2.0 * math.pi * np.outer(t, k) / float(n_fft)
            if norm in (None, "backward"):
                scale = 1.0
            elif norm == "forward":
                scale = 1.0 / float(n_fft)
            elif norm == "ortho":
                scale = 1.0 / math.sqrt(float(n_fft))
            else:
                raise ValueError(f"unsupported rfft norm={norm!r}")
            cos_m = torch.from_numpy((np.cos(angles) * scale).astype(np.float32)).to(device=x.device)
            sin_m = torch.from_numpy((np.sin(angles) * scale).astype(np.float32)).to(device=x.device)
            x32 = x if x.dtype == torch.float32 else x.float()
            re = torch.matmul(x32, cos_m)
            im = torch.matmul(x32, sin_m)
            if x.dtype != torch.float32:
                re = re.to(dtype=x.dtype)
                im = im.to(dtype=x.dtype)
            if d != nd - 1:
                re = re.movedim(-1, d)
                im = im.movedim(-1, d)
            return _RfftResult(re, im)

        patched_mods: list[tuple[Any, str, Any]] = []
        seen_mods: set[int] = set()
        for sub in root_module.modules():
            mod = inspect.getmodule(sub)
            if mod is not None and id(mod) not in seen_mods:
                seen_mods.add(id(mod))
                if getattr(mod, "rfft", None) is orig_rfft:
                    patched_mods.append((mod, "rfft", orig_rfft))
                    setattr(mod, "rfft", _dft_rfft)

        torch.fft.rfft = _dft_rfft  # type: ignore[assignment]
        torch.abs = lambda t, *a, **kw: t.abs() if isinstance(t, _RfftResult) else orig_abs(t, *a, **kw)  # type: ignore[assignment]
        torch.real = lambda t: t.real if isinstance(t, _RfftResult) else orig_real(t)  # type: ignore[assignment]
        torch.imag = lambda t: t.imag if isinstance(t, _RfftResult) else orig_imag(t)  # type: ignore[assignment]
        torch.angle = lambda t, *a, **kw: t.angle() if isinstance(t, _RfftResult) else orig_angle(t, *a, **kw)  # type: ignore[assignment]
        torch.view_as_real = lambda t: torch.stack([t.real, t.imag], dim=-1) if isinstance(t, _RfftResult) else orig_view_as_real(t)  # type: ignore[assignment]
        try:
            yield
        finally:
            torch.fft.rfft = orig_rfft
            torch.abs = orig_abs
            torch.real = orig_real
            torch.imag = orig_imag
            torch.angle = orig_angle
            torch.view_as_real = orig_view_as_real
            for mod, attr, orig in patched_mods:
                setattr(mod, attr, orig)

    class _DynamicMHA(torch.nn.Module):
        """Drop-in replacement for nn.MultiheadAttention during TorchScript ONNX tracing.

        PyTorch's F.multi_head_attention_forward bakes `tgt_len` into a constant Reshape,
        breaking arbitrary channel counts. Using `.unflatten(-1, ...)` + `.flatten(-2)`
        (proven in export_sleepfm.py) keeps every batch and sequence dimension dynamic.
        """

        def __init__(self, mha: torch.nn.MultiheadAttention):
            super().__init__()
            self.mha = mha
            self.num_heads = int(mha.num_heads)
            self.head_dim = int(mha.head_dim)
            self.embed_dim = int(mha.embed_dim)
            self.batch_first = bool(mha.batch_first)

        def forward(
            self,
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            key_padding_mask: torch.Tensor | None = None,
            need_weights: bool = True,
            attn_mask: torch.Tensor | None = None,
            average_attn_weights: bool = True,
            is_causal: bool = False,
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            if not self.batch_first:
                query = query.transpose(0, 1)
                key = key.transpose(0, 1)
                value = value.transpose(0, 1)
            m = self.mha
            if m._qkv_same_embed_dim and query is key and key is value:
                qkv = torch.nn.functional.linear(query, m.in_proj_weight, m.in_proj_bias)
                qkv = qkv.unflatten(-1, (3, self.num_heads, self.head_dim)).permute(2, 0, 3, 1, 4)
                q, k, v = qkv[0], qkv[1], qkv[2]
            else:
                if m._qkv_same_embed_dim:
                    w_q, w_k, w_v = m.in_proj_weight.chunk(3, dim=0)
                else:
                    w_q, w_k, w_v = m.q_proj_weight, m.k_proj_weight, m.v_proj_weight
                if m.in_proj_bias is not None:
                    b_q, b_k, b_v = m.in_proj_bias.chunk(3, dim=0)
                else:
                    b_q = b_k = b_v = None
                q = torch.nn.functional.linear(query, w_q, b_q).unflatten(-1, (self.num_heads, self.head_dim)).transpose(1, 2)
                k = torch.nn.functional.linear(key, w_k, b_k).unflatten(-1, (self.num_heads, self.head_dim)).transpose(1, 2)
                v = torch.nn.functional.linear(value, w_v, b_v).unflatten(-1, (self.num_heads, self.head_dim)).transpose(1, 2)

            scale = 1.0 / math.sqrt(float(self.head_dim))
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale
            if attn_mask is not None:
                if attn_mask.dtype == torch.bool:
                    scores = scores.masked_fill(attn_mask, float("-inf"))
                else:
                    scores = scores + attn_mask
            if key_padding_mask is not None:
                kpm = key_padding_mask[:, None, None, :]
                if kpm.dtype == torch.bool:
                    scores = scores.masked_fill(kpm, float("-inf"))
                else:
                    scores = scores + kpm
            if is_causal:
                raise NotImplementedError("causal mask not implemented in _DynamicMHA")
            weights = torch.softmax(scores, dim=-1)
            out = torch.matmul(weights, v)
            out = out.permute(0, 2, 1, 3).flatten(-2)
            out = torch.nn.functional.linear(out, m.out_proj.weight, m.out_proj.bias)
            if not self.batch_first:
                out = out.transpose(0, 1)
            attn_out = (weights.mean(dim=1) if average_attn_weights else weights) if need_weights else None
            return out, attn_out

    @contextlib.contextmanager
    def _patch_mha_for_onnx(root_module: torch.nn.Module):
        swapped: list[tuple[torch.nn.Module, str, torch.nn.MultiheadAttention]] = []
        for _, parent in list(root_module.named_modules()):
            for name, child in list(parent.named_children()):
                if (
                    isinstance(child, torch.nn.MultiheadAttention)
                    and child.bias_k is None
                    and child.bias_v is None
                    and not child.add_zero_attn
                ):
                    swapped.append((parent, name, child))
        for parent, name, child in swapped:
            setattr(parent, name, _DynamicMHA(child))
        print(f"Wrapped {len(swapped)} MultiheadAttention module(s) for dynamic ONNX export", file=sys.stderr)
        try:
            yield
        finally:
            for parent, name, child in swapped:
                setattr(parent, name, child)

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

    class PooledCBraMod(torch.nn.Module):
        def __init__(self, base: torch.nn.Module, mode: str):
            super().__init__()
            self.base = base
            self.mode = mode

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: [N, C, P, 200] -> rescale uV/100 per CBraMod convention
            xs = x / 100.0
            if self.mode == "return_features_3d":
                return _pool(self.base(xs.flatten(2), return_features=True))
            if self.mode == "encoder_submodules_4d":
                return _pool(self.base.encoder(self.base.patch_embedding(xs)))
            if self.mode == "forward_features_3d":
                return _pool(self.base.forward_features(xs.flatten(2)))
            if self.mode == "forward_features_4d":
                return _pool(self.base.forward_features(xs))
            if self.mode == "return_encoder_output_3d":
                return _pool(self.base(xs.flatten(2)))
            raise ValueError(f"unknown CBraMod export mode: {self.mode}")

    base = CBraMod.from_pretrained(hf_repo).eval()
    dtype = torch.float16 if f16 else torch.float32
    dummy_19 = torch.randn(2, 19, 4, 200, dtype=dtype)
    dummy_8 = torch.randn(1, 8, 4, 200, dtype=dtype)

    candidates: list[tuple[str, torch.nn.Module]] = [
        ("return_features_3d", base),
        ("encoder_submodules_4d", base),
        ("forward_features_3d", base),
        ("forward_features_4d", base),
    ]
    if hasattr(base, "return_encoder_output"):
        try:
            enc_base = CBraMod.from_pretrained(hf_repo, return_encoder_output=True).eval()
        except Exception:
            enc_base = base
            enc_base.return_encoder_output = True  # type: ignore[attr-defined]
        candidates.append(("return_encoder_output_3d", enc_base))

    chosen_model: PooledCBraMod | None = None
    chosen_mode = ""
    dim = 0
    errors: list[str] = []
    for mode, cand_base in candidates:
        cand = PooledCBraMod(cand_base, mode).eval()
        if f16:
            cand = cand.half()
        try:
            with torch.no_grad():
                o19 = cand(dummy_19)
                o8 = cand(dummy_8)
            if o19.ndim != 2 or o8.ndim != 2 or o19.shape[0] != 2 or o8.shape[0] != 1:
                raise RuntimeError(f"unexpected output shapes {tuple(o19.shape)} / {tuple(o8.shape)}")
            if o19.shape[1] != o8.shape[1] or o19.shape[1] <= 1:
                raise RuntimeError(f"mismatched/degenerate embedding dim {tuple(o19.shape)} / {tuple(o8.shape)}")
            chosen_model = cand
            chosen_mode = mode
            dim = int(o19.shape[1])
            break
        except Exception as exc:
            errors.append(f"  - {mode}: {type(exc).__name__}: {exc}")

    if chosen_model is None:
        attrs = [a for a in dir(base) if a.startswith("forward") or a in ("patch_embedding", "encoder", "return_encoder_output")]
        print(f"ERROR: no CBraMod feature pathway passed both C=19 and C=8 ({type(base).__name__}):", file=sys.stderr)
        print("\n".join(errors), file=sys.stderr)
        print(f"  available attrs: {attrs}", file=sys.stderr)
        sys.exit(1)

    print(f"CBraMod pathway: {chosen_mode} (embedding dim={dim})", file=sys.stderr)

    for p in chosen_model.parameters():
        p.requires_grad_(False)

    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "encoder.onnx"
    export_kwargs: dict[str, Any] = {
        "input_names": ["x"],
        "output_names": ["embedding"],
        "dynamic_axes": {"x": {0: "N", 1: "C"}, "embedding": {0: "N"}},
        "opset_version": 17,
        "do_constant_folding": False,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False
    prev_mha = torch.backends.mha.get_fastpath_enabled() if hasattr(torch.backends, "mha") else None
    if prev_mha is not None:
        torch.backends.mha.set_fastpath_enabled(False)
    try:
        with torch.no_grad(), _patch_rfft_for_onnx(chosen_model), _patch_mha_for_onnx(chosen_model):
            torch.onnx.export(chosen_model, (dummy_19,), str(onnx_path), **export_kwargs)
    finally:
        if prev_mha is not None:
            torch.backends.mha.set_fastpath_enabled(prev_mha)

    with torch.no_grad():
        ref_19 = chosen_model(dummy_19).float().numpy()
        ref_8 = chosen_model(dummy_8).float().numpy()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    got_19 = sess.run(["embedding"], {"x": dummy_19.numpy()})[0].astype(np.float32)
    got_8 = sess.run(["embedding"], {"x": dummy_8.numpy()})[0].astype(np.float32)
    err_19 = float(np.max(np.abs(ref_19 - got_19)))
    err_8 = float(np.max(np.abs(ref_8 - got_8)))
    max_abs = max(err_19, err_8)

    def _min_cos(a: np.ndarray, b: np.ndarray) -> float:
        num = np.sum(a * b, axis=-1)
        den = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-12
        return float(np.min(num / den))

    min_cos = min(_min_cos(ref_19, got_19), _min_cos(ref_8, got_8))
    print(f"ORT parity: C=19 err={err_19:.3e}, C=8 err={err_8:.3e}, min_cos={min_cos:.7f}", file=sys.stderr)
    eff_tol = tol if tol is not None else (1e-2 if f16 else 1e-4)
    if max_abs > eff_tol:
        sys.exit(f"ERROR: parity check failed (max_abs={max_abs:.6f} > {eff_tol})")

    manifest = build_manifest(f16=f16, dim=dim, max_abs_err=max_abs)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (out_dir / "LICENSE").write_text(CBRAMOD_LICENSE_NOTICE, encoding="utf-8")
    return max_abs


def main() -> int:
    ap = argparse.ArgumentParser(description="Export CBraMod (MIT/BSD-3) to a Phasic DirectOnnx bundle.")
    ap.add_argument("--print-manifest", action="store_true", help="Emit manifest.json to stdout without torch")
    ap.add_argument("--hf-repo", default="braindecode/cbramod-pretrained", help="Hugging Face source repo")
    ap.add_argument("--out", type=Path, default=None, help="Output bundle directory")
    ap.add_argument("--f16", action="store_true", help="Export in IEEE-754 float16 (parity gate <= 1e-2)")
    ap.add_argument("--tol", type=float, default=None, help="Override max abs parity tolerance (default: 1e-4 F32, 1e-2 F16)")
    args = ap.parse_args()

    if args.print_manifest:
        print(json.dumps(build_manifest(f16=args.f16), indent=2))
        return 0

    if not args.out:
        sys.exit("ERROR: --out is required unless --print-manifest is set")

    err = export_model(args.hf_repo, args.out, args.f16, args.tol)
    print(f"Exported CBraMod to {args.out} (max_abs_err={err:.3e})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
