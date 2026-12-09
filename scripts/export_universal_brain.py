#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "universal-brain>=0.1.1",
#   "numpy>=1.26",
#   "onnx>=1.16",
#   "onnxruntime>=1.19",
#   "torch",
#   "torchvision",
#   "torchaudio",
# ]
# [tool.uv.sources]
# torch = [{ index = "pytorch-cpu" }]
# torchvision = [{ index = "pytorch-cpu" }]
# torchaudio = [{ index = "pytorch-cpu" }]
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Export Meta's Universal Brain EEG encoder (CC BY-NC 4.0 weights / MIT code) to a
verified Phasic ONNX bundle.

Universal Brain accepts arbitrary scalp-EEG channel counts plus per-channel 3D
coordinates in meters (`InputRole::Coords { frame: "Meters" }`, with `[0, 0, 0]`
mapped to the learned unknown-position embedding) and emits continuous window
embeddings (`OutputKind::Embedding`) usable with Phasic's few-shot probes.

Usage:
    python3 scripts/export_universal_brain.py --print-manifest
    uv run --no-config --locked --script scripts/export_universal_brain.py --out models/universal-brain-xtiny
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

# Headless converter exit codes matching src/app/model_install.rs::exit_message
EXIT_CHECKOUT = 2  # upstream repo, weights, or imports failed
EXIT_PARITY   = 3  # ONNX export did not reproduce PyTorch within tolerance
EXIT_IO       = 4  # file read/write error

SIZES_DIM = {
    "xtiny": 128,
    "tiny": 192,
    "small": 384,
    "base": 768,
}

# Frozen Hugging Face Hub commit revisions & model.safetensors SHA-256 digests.
PINNED_REVISIONS: dict[str, str] = {
    "xtiny": "7efc94d6b562e96b2ac4f0c1746153bc999e8488",
}
PINNED_WEIGHTS_SHA256: dict[str, str] = {
    "xtiny": "57b0999d1c163b94de88ecc70562335cf16bbb06eb00045925e2d22d3e54a304",
}

UNIVERSAL_BRAIN_LICENSE_NOTICE = """\
Meta Universal Brain — Licence & Attribution Notice
Upstream code:      https://github.com/facebookresearch/universal-brain (MIT License)
Pretrained weights: https://huggingface.co/facebook/universal-brain-{size} (CC BY-NC 4.0 — Non-Commercial)
Important: The pretrained model weights are licensed under Creative Commons Attribution-NonCommercial 4.0
International (CC BY-NC 4.0) and may NOT be used for commercial purposes.
"""

_PROGRESS = None


class _CheckoutError(RuntimeError):
    pass


class _ParityError(RuntimeError):
    pass


def progress(step: str, frac: float, msg: str) -> None:
    """Emit one JSON-lines progress record in headless mode; no-op otherwise."""
    if _PROGRESS is not None:
        _PROGRESS.write(json.dumps({"step": step, "frac": round(float(frac), 3), "msg": msg}) + "\n")
        _PROGRESS.flush()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def build_manifest(
    *,
    size: str = "xtiny",
    f16: bool = False,
    dim: int = 128,
    window_s: float = 8.0,
    hop_s: float = 4.0,
    max_abs_err: float | None = None,
) -> dict[str, Any]:
    dtype = "F16" if f16 else "F32"
    manifest: dict[str, Any] = {
        "version": 2,
        "name": f"Universal Brain ({size}) — EEG foundation encoder",
        "backend": "Onnx",
        "input": {
            "sfreq_hz": 200.0,
            "window_s": float(window_s),
            "hop_s": float(hop_s),
            "pad_last": False,
            "patch": None,
            "resample": "Polyphase",
            "normalize": "Robust",
            "clamp": 20.0,
            "dtype": dtype,
            "input_name": "",
            "reference": "Any",
            "prep": {
                "bandpass_hz": [0.1, 75.0],
                "filter_order": 4,
                "notch": {"Fixed": [50.0, 60.0]},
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
                                {"name": "x", "role": "Data", "dtype": dtype, "group": None},
                                {
                                    "name": "channel_positions",
                                    "role": {
                                        "Coords": {
                                            "frame": "Meters",
                                            "bipolar": "Midpoint",
                                            "unbatched": False,
                                        }
                                    },
                                    "dtype": dtype,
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
        "_license": "CC BY-NC 4.0 (weights) / MIT (code) — non-commercial research use",
        "_source": f"https://github.com/facebookresearch/universal-brain ; https://huggingface.co/facebook/universal-brain-{size}",
        "_notes": (
            f"Arbitrary-montage 200 Hz EEG foundation encoder ({window_s:g} s windows, 0.5 s CNN patches, "
            "3D electrode coordinates in meters); train a few-shot probe from annotations in Phasic's Infer pane."
        ),
    }
    if max_abs_err is not None:
        manifest["_verified"] = {
            "max_abs_error_vs_pytorch": {"encoder": float(max_abs_err)},
            "dtype": dtype,
        }
    return manifest


def export_model(
    size: str,
    out_dir: Path,
    f16: bool,
    window_s: float,
    hop_s: float,
    tol: float | None = None,
    revision: str | None = None,
    repo_dir: Path | None = None,
) -> tuple[float, int]:
    if repo_dir is not None and not (repo_dir / "LICENSE").is_file():
        raise _CheckoutError(f"upstream checkout {repo_dir} is missing LICENSE")

    progress("load", 0.05, f"importing PyTorch and universal-brain ({size})")
    try:
        import inspect as _inspect
        import numpy as np
        import onnxruntime as ort
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from huggingface_hub import hf_hub_download
        from universal_brain import load_encoder
    except Exception as exc:
        raise _CheckoutError(f"failed to import conversion dependencies: {exc}") from exc

    rev = revision if revision is not None else PINNED_REVISIONS.get(size)
    expected_sha = PINNED_WEIGHTS_SHA256.get(size) if revision is None else None

    progress("download", 0.15, f"fetching facebook/universal-brain-{size} weights")
    try:
        weights_path = Path(
            hf_hub_download(
                repo_id=f"facebook/universal-brain-{size}",
                filename="model.safetensors",
                revision=rev,
            )
        )
    except Exception as exc:
        raise _CheckoutError(f"failed to fetch facebook/universal-brain-{size}: {exc}") from exc

    if expected_sha is not None:
        progress("verify_weights", 0.25, "verifying checkpoint SHA-256")
        got_sha = _sha256_file(weights_path)
        if got_sha != expected_sha:
            raise _CheckoutError(
                f"model.safetensors SHA-256 mismatch: got {got_sha}, expected {expected_sha}"
            )

    progress("load", 0.32, f"loading Meta Universal Brain ({size}, device='eeg')")
    print(f"Loading Meta Universal Brain ({size}, device='eeg', revision={rev})…")
    try:
        orig_enc = load_encoder(size, device="eeg", revision=rev, progress=False)
    except Exception as exc:
        raise _CheckoutError(f"failed to load universal-brain-{size}: {exc}") from exc
    orig_enc.eval()

    sfreq = 200
    n_samples = int(round(window_s * sfreq))
    time_patch_size = int(orig_enc.time_patch_size)
    if n_samples % time_patch_size != 0:
        raise ValueError(
            f"window_s={window_s} ({n_samples} samples at {sfreq} Hz) must be a multiple of time_patch_size={time_patch_size}"
        )
    n_time_patches = n_samples // time_patch_size

    pretrained = orig_enc.model
    tokenizer = pretrained.tokenizers["eeg"]
    transformer = pretrained.encoder
    dim = int(pretrained.encoder_dim)
    n_heads = int(transformer.args.n_heads)
    head_dim = dim // n_heads
    pos_embed_mode = str(transformer.pos_embed)
    rope_theta = float(transformer.args.rope_theta)

    def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        orig_dtype = x.dtype
        x32 = x.float()
        normed = x32 * torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (normed * weight.float()).to(orig_dtype)

    class _OnnxTransformerBlock(nn.Module):
        def __init__(self, block: nn.Module, n_heads_: int, head_dim_: int) -> None:
            super().__init__()
            self.n_heads = n_heads_
            self.head_dim = head_dim_
            self.scale = 1.0 / math.sqrt(head_dim_)
            self.wq = block.attention.wq
            self.wk = block.attention.wk
            self.wv = block.attention.wv
            self.wo = block.attention.wo
            self.w1 = block.feed_forward.w1
            self.w2 = block.feed_forward.w2
            self.w3 = block.feed_forward.w3
            self.attn_norm_weight = block.attention_norm.weight
            self.attn_norm_eps = float(block.attention_norm.eps)
            self.ffn_norm_weight = block.ffn_norm.weight
            self.ffn_norm_eps = float(block.ffn_norm.eps)

        def forward(
            self,
            x: torch.Tensor,
            cos: torch.Tensor | None = None,
            sin: torch.Tensor | None = None,
        ) -> torch.Tensor:
            h = _rms_norm(x, self.attn_norm_weight, self.attn_norm_eps)
            bsz = h.shape[0]
            seq_len = h.shape[1]
            q = self.wq(h).reshape(bsz, seq_len, self.n_heads, self.head_dim)
            k = self.wk(h).reshape(bsz, seq_len, self.n_heads, self.head_dim)
            v = self.wv(h).reshape(bsz, seq_len, self.n_heads, self.head_dim)
            if cos is not None and sin is not None:
                q_even, q_odd = q[..., 0::2], q[..., 1::2]
                k_even, k_odd = k[..., 0::2], k[..., 1::2]
                q = torch.stack([q_even * cos - q_odd * sin, q_even * sin + q_odd * cos], dim=-1).flatten(-2)
                k = torch.stack([k_even * cos - k_odd * sin, k_even * sin + k_odd * cos], dim=-1).flatten(-2)
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            attn = torch.softmax(attn.float(), dim=-1).to(q.dtype)
            out = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, seq_len, self.n_heads * self.head_dim)
            x = x + self.wo(out)

            h2 = _rms_norm(x, self.ffn_norm_weight, self.ffn_norm_eps)
            x = x + self.w2(F.silu(self.w1(h2)) * self.w3(h2))
            return x

    class PooledUniversalBrain(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.time_patch_size = time_patch_size
            self.n_time_patches = n_time_patches
            self.dim = dim
            self.pos_embed_mode = pos_embed_mode
            self.head_dim = head_dim
            self.rope_theta = rope_theta

            self.cnn_layers = tokenizer.input_proj.module.layers
            self.cnn_proj = tokenizer.input_proj.module.proj

            space_emb = tokenizer.encoder_pos_embeds["space"]
            self.coord_scale = float(space_emb.coordinate_scale)
            self.register_buffer("space_freqs", space_emb.frequencies.detach().clone().float())
            self.unknown_pos = space_emb.unknown

            time_emb = tokenizer.encoder_pos_embeds["time"]
            with torch.no_grad():
                t_coords = time_emb.coordinates(n_time_patches, torch.device("cpu"))
                t_pe = time_emb.embedding(t_coords).float()
            self.register_buffer("time_pe", t_pe.view(1, 1, n_time_patches, dim))

            self.modality_embed = (
                tokenizer.encoder_modality_embed if getattr(tokenizer, "modality_embedding", False) else None
            )

            self.register_tokens = pretrained.register_tokens
            self.n_registers = int(pretrained.register_tokens.shape[0]) if pretrained.register_tokens is not None else 0

            self.blocks = nn.ModuleList(
                [_OnnxTransformerBlock(layer, n_heads, head_dim) for layer in transformer.layers.values()]
            )
            self.final_norm_weight = transformer.norm.weight
            self.final_norm_eps = float(transformer.norm.eps)

            if pos_embed_mode == "rotary":
                inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
                self.register_buffer("rope_inv_freq", inv_freq)
            else:
                self.register_buffer("rope_inv_freq", torch.empty(0))

        def forward(self, x: torch.Tensor, channel_positions: torch.Tensor) -> torch.Tensor:
            bsz = x.shape[0]
            n_ch = x.shape[1]
            t_p = self.n_time_patches
            p_len = self.time_patch_size

            patches = x.reshape(bsz * n_ch * t_p, 1, p_len)
            h = self.cnn_layers(patches)
            tokens = self.cnn_proj(h.flatten(1)).reshape(bsz, n_ch, t_p, self.dim)

            coords = channel_positions.float()
            angles = (2.0 * math.pi * self.coord_scale) * coords.unsqueeze(-1) * self.space_freqs
            s_emb = torch.cat([angles.sin(), angles.cos()], dim=-1).flatten(2)
            if s_emb.shape[-1] < self.dim:
                s_emb = F.pad(s_emb, (0, self.dim - s_emb.shape[-1]))
            s_emb = s_emb[..., : self.dim]
            if self.unknown_pos is not None:
                is_zero = (coords == 0.0).all(dim=-1, keepdim=True)
                s_emb = torch.where(is_zero, self.unknown_pos.float(), s_emb)
            tokens = tokens + s_emb.to(tokens.dtype).unsqueeze(2)
            tokens = tokens + self.time_pe.to(tokens.dtype)
            if self.modality_embed is not None:
                tokens = tokens + self.modality_embed.to(tokens.dtype).view(1, 1, 1, self.dim)

            seq = tokens.reshape(bsz, n_ch * t_p, self.dim)
            n_data_tokens = n_ch * t_p
            if self.register_tokens is not None:
                regs = self.register_tokens.to(seq.dtype).unsqueeze(0).expand(bsz, -1, -1)
                seq = torch.cat([seq, regs], dim=1)

            cos = None
            sin = None
            if self.pos_embed_mode == "rotary":
                seq_len = seq.shape[1]
                pos_idx = torch.arange(seq_len, device=seq.device, dtype=torch.float32)
                freqs = torch.outer(pos_idx, self.rope_inv_freq)
                cos = freqs.cos().to(seq.dtype).view(1, seq_len, 1, -1)
                sin = freqs.sin().to(seq.dtype).view(1, seq_len, 1, -1)

            for blk in self.blocks:
                seq = blk(seq, cos, sin)
            seq = _rms_norm(seq, self.final_norm_weight, self.final_norm_eps)

            if self.n_registers > 0:
                seq = seq[:, :n_data_tokens, :]
            return seq.mean(dim=1)

    wrapper = PooledUniversalBrain().eval()

    progress("verify_wrapper", 0.45, "checking wrapper parity against PyTorch reference")
    rng = torch.Generator().manual_seed(42)
    test_cases = [
        ("19ch", 2, 19, False),
        ("8ch", 1, 8, False),
        ("64ch+unknown", 2, 64, True),
    ]
    ref_inputs: list[tuple[str, torch.Tensor, torch.Tensor, np.ndarray]] = []
    max_wrap_err = 0.0
    with torch.no_grad():
        for tag, bsz, n_ch, with_unknown in test_cases:
            x = torch.randn(bsz, n_ch, n_samples, generator=rng, dtype=torch.float32)
            pos = torch.randn(bsz, n_ch, 3, generator=rng, dtype=torch.float32)
            pos = pos / pos.norm(dim=-1, keepdim=True).clamp_min(1e-6) * 0.085
            if with_unknown:
                pos[:, -1, :] = 0.0
            ref = orig_enc(x=x, channel_positions=pos).mean(dim=1).numpy().astype(np.float32)
            got_pt = wrapper(x, pos).numpy().astype(np.float32)
            err_pt = float(np.max(np.abs(ref - got_pt)))
            max_wrap_err = max(max_wrap_err, err_pt)
            print(f"PyTorch wrapper parity ({tag}, B={bsz}, C={n_ch}): max_abs_err={err_pt:.3e}")
            ref_inputs.append((tag, x, pos, ref))
    if max_wrap_err > 1e-4:
        raise _ParityError(f"PyTorch wrapper diverged from Meta encoder: max_abs_err={max_wrap_err:.3e}")

    chosen = wrapper.half() if f16 else wrapper
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "encoder.onnx"

    dummy_x = ref_inputs[0][1].half() if f16 else ref_inputs[0][1]
    dummy_pos = ref_inputs[0][2].half() if f16 else ref_inputs[0][2]

    export_kwargs: dict[str, Any] = dict(
        input_names=["x", "channel_positions"],
        output_names=["embedding"],
        dynamic_axes={
            "x": {0: "windows", 1: "channels"},
            "channel_positions": {0: "windows", 1: "channels"},
            "embedding": {0: "windows"},
        },
        opset_version=17,
        do_constant_folding=True,
    )
    if "dynamo" in _inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    progress("export", 0.65, f"exporting ONNX opset 17 ({'F16' if f16 else 'F32'})")
    print(f"Exporting ONNX opset 17 ({'F16' if f16 else 'F32'}) -> {onnx_path}")
    with torch.no_grad():
        torch.onnx.export(chosen, (dummy_x, dummy_pos), str(onnx_path), **export_kwargs)

    progress("verify_onnx", 0.85, "verifying ONNX Runtime parity across 8, 19, and 64 channels")
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    max_ort_err = 0.0
    for tag, x, pos, ref in ref_inputs:
        x_np = x.half().numpy() if f16 else x.numpy()
        pos_np = pos.half().numpy() if f16 else pos.numpy()
        got = sess.run(["embedding"], {"x": x_np, "channel_positions": pos_np})[0].astype(np.float32)
        err = float(np.max(np.abs(ref - got)))
        max_ort_err = max(max_ort_err, err)
        print(f"ONNX Runtime parity ({tag}, shape={tuple(x_np.shape)}): max_abs_err={err:.3e}")

    limit = tol if tol is not None else (5e-2 if f16 else 1e-4)
    if max_ort_err > limit:
        raise _ParityError(f"ONNX parity check failed: max_abs_err={max_ort_err:.3e} > tol={limit:.3e}")

    manifest = build_manifest(
        size=size,
        f16=f16,
        dim=dim,
        window_s=window_s,
        hop_s=hop_s,
        max_abs_err=max_ort_err,
    )
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (out_dir / "LICENSE-WEIGHTS-CC-BY-NC-4.0.txt").write_text(
        UNIVERSAL_BRAIN_LICENSE_NOTICE.format(size=size), encoding="utf-8"
    )
    size_mb = onnx_path.stat().st_size / (1024 * 1024)
    print(f"Export OK: {onnx_path} ({size_mb:.2f} MB), max_abs_err={max_ort_err:.3e}, dim={dim}")
    progress("done", 1.0, f"exported {size_mb:.1f} MB ONNX (max err {max_ort_err:.1e})")
    return max_ort_err, dim


def main() -> int:
    global _PROGRESS

    ap = argparse.ArgumentParser(description="Export Meta Universal Brain EEG encoder to Phasic ONNX.")
    ap.add_argument("--size", choices=list(SIZES_DIM), default="xtiny", help="Model size (default: xtiny)")
    ap.add_argument("--repo", type=Path, default=None, help="Verified upstream universal-brain checkout directory")
    ap.add_argument("--out", type=Path, default=Path("models/universal-brain-xtiny"))
    ap.add_argument("--revision", type=str, default=None, help="Override pinned HF commit revision")
    ap.add_argument("--f16", action="store_true", help="Export in float16")
    ap.add_argument("--window-s", type=float, default=8.0, help="Window duration in seconds (default: 8.0)")
    ap.add_argument("--hop-s", type=float, default=4.0, help="Window hop in seconds (default: 4.0)")
    ap.add_argument("--tol", type=float, default=None, help="Override parity tolerance")
    ap.add_argument("--json-progress", action="store_true", help="Emit JSON-lines progress on stdout")
    ap.add_argument("--print-manifest", action="store_true", help="Print manifest JSON and exit")
    args = ap.parse_args()

    if args.print_manifest:
        print(
            json.dumps(
                build_manifest(
                    size=args.size,
                    f16=args.f16,
                    dim=SIZES_DIM[args.size],
                    window_s=args.window_s,
                    hop_s=args.hop_s,
                ),
                indent=2,
            )
        )
        return 0

    if args.json_progress:
        _PROGRESS = sys.stdout
        sys.stdout = sys.stderr

    try:
        export_model(
            args.size,
            args.out,
            args.f16,
            args.window_s,
            args.hop_s,
            tol=args.tol,
            revision=args.revision,
            repo_dir=args.repo,
        )
    except _CheckoutError as exc:
        print(f"ERROR (checkout/weights): {exc}", file=sys.stderr)
        return EXIT_CHECKOUT
    except _ParityError as exc:
        print(f"ERROR (parity): {exc}", file=sys.stderr)
        return EXIT_PARITY
    except OSError as exc:
        print(f"ERROR (io): {exc}", file=sys.stderr)
        return EXIT_IO
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
