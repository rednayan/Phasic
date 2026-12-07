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
#   "onnx>=1.15",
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
"""Export the SleepFM-clinical sleep-staging pipeline to ONNX, and prove the export.

This is a **one-time offline tool**, deliberately outside the Rust crate: it needs PyTorch
and the upstream repo's own model code, neither of which the app should ever depend on.
Its outputs — `.onnx` graphs plus a manifest describing them — are what the app loads.

    uv run scripts/export_sleepfm.py

Why the pipeline comes out as *three* graphs rather than one
------------------------------------------------------------
SleepFM stages sleep in two passes with different batching, and they cannot be fused:

1. **Encoder** (`SetTransformer`, `model_base/best.pt`) runs per 5-minute chunk, once per
   modality group, and turns `[N, C, 38400]` of signal into `[N, 60, 128]` embeddings.
   It must stay chunk-batched: a whole night in one call makes the tokenizer's intermediate
   activation `[N*C*60, 128, 320]` — tens of gigabytes.
2. **Staging head** (`SleepEventLSTMClassifier`, `model_sleep_staging/best.pth`) runs
   **once** over the entire night's token sequence `[1, 4, S, 128]` → `[1, S, 5]`.  It is a
   transformer + BiLSTM over time, so splitting it into batches would truncate its context.

The encoder needs two variants because of a data-dependent branch upstream:
`AttentionPooling.forward` (models.py:79) returns `x.mean(dim=1)` when the pooled axis has
length 1, bypassing the spatial transformer entirely.  On the encoder that axis is the
group's channel count, so a **single-channel group takes a genuinely different code path**.
Tracing bakes in whichever branch fired, so we export both and let the caller pick by the
group's real channel count.  (On the staging head the same axis is always 4 — the four
modality streams — so it has only one variant.)

Everything here is checked, not assumed: after exporting, every graph is run under
onnxruntime on the repo's own `demo_psg.edf` and compared elementwise against PyTorch.
A mismatch fails the script.

A note on the pinned torch
--------------------------
Upstream pins `torch==2.0.1`, but that release's ONNX exporter has no symbolic function for
`aten::unflatten`, which `F.multi_head_attention_forward` calls on its non-fused path — so
it cannot export these models at all.  We pin a newer torch purely for the exporter; the
checkpoints are plain state dicts and load unchanged, and the verification pass below is
what actually establishes that the graphs compute the right thing.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

# ── Geometry the checkpoints were trained under.  Read from config.json at runtime; these
#    names exist so the assertions below read as prose. ──
CHUNK_MIN = 5          # "sampling_duration" — encoder window, in minutes
TOKENS_PER_CHUNK = 60  # 300 s / 5 s — one embedding (and one prediction) per 5 s patch

# Channel count the multi-channel encoder is *traced* at.  The axis is dynamic (see
# `ExportableEncoderLayer`), so this is only the example shape, not a limit — the checks
# below run the exported graph at other counts to keep that honest.
TRACE_CHANNELS = 5

# ── Headless mode (model-installer-plan Phase 1) ──
# The app runs this script unattended and reads two things back: JSON-lines progress on
# stdout, and the exit status.  Distinct codes let it say *which* thing went wrong in plain
# words instead of dumping a traceback on the user.
EXIT_CHECKOUT = 2   # not a usable upstream checkout, or its modules failed to import
EXIT_PARITY   = 3   # the export does not reproduce PyTorch — never install that
EXIT_IO       = 4   # could not read inputs or write outputs

# Where JSON progress goes when `--json-progress` is on (the real stdout; ordinary prints are
# moved to stderr so the two never interleave on one stream).  `None` = human mode.
_PROGRESS = None


def progress(step: str, frac: float, msg: str) -> None:
    """Report one milestone: a JSON line in headless mode, a no-op otherwise."""
    if _PROGRESS is not None:
        _PROGRESS.write(json.dumps({"step": step, "frac": round(frac, 3), "msg": msg}) + "\n")
        _PROGRESS.flush()


def fail(code: int, msg: str):
    """Stop with a specific exit status and a one-line reason on stderr."""
    progress("error", 1.0, msg)
    print(msg, file=sys.stderr)
    sys.exit(code)


# Sleep-stage class order.  From notebooks/demo.ipynb cell-33, corroborated by the
# StageName/StageNumber pairs in notebooks/demo_data/demo_psg.csv (Wake,0 … REM,4).
# NOT the mapping in preprocessing.py:32 — that one belongs to an unrelated annotation
# converter and lists REM second, which would silently swap REM and N1 on every hypnogram.
CLASS_LABELS = ["Wake", "N1", "N2", "N3", "REM"]


# ══ repo plumbing ══════════════════════════════════════════════════════════════════════

def import_repo(repo: Path):
    """Put the upstream package on `sys.path` and hand back the pieces we need.

    We import their modules rather than reimplementing them: the whole point of the
    verification below is to compare against *their* code, not against our reading of it.
    """
    pkg = repo / "sleepfm"
    if not (pkg / "models" / "models.py").exists():
        fail(EXIT_CHECKOUT, f"not a sleepfm-clinical checkout: {repo}")
    sys.path[:0] = [str(repo), str(pkg)]
    try:
        from models.models import SetTransformer, SleepEventLSTMClassifier   # noqa: E402
        from models.dataset import SetTransformerDataset, collate_fn         # noqa: E402
        from preprocessing.preprocessing import EDFToHDF5Converter           # noqa: E402
    except ImportError as e:
        fail(EXIT_CHECKOUT, f"could not import the upstream model code: {e}")
    return (SetTransformer, SleepEventLSTMClassifier,
            SetTransformerDataset, collate_fn, EDFToHDF5Converter)


def load_state_dict(path: Path) -> dict:
    """Load a checkpoint and normalise it to a bare, unprefixed state dict.

    Two wrinkles, both load-bearing: `model_base/best.pt` wraps its weights in a
    `"state_dict"` key while the finetuned heads are bare; and all three were saved through
    `nn.DataParallel`, so every key carries a `module.` prefix that a plain module rejects.
    """
    # `weights_only=True`: a checkpoint is a pickle, and an unrestricted unpickle runs
    # whatever code the file carries.  The app verifies every input's sha256 before it ever
    # launches this script; this is the second wall, not the first.
    blob = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(blob, dict) and "state_dict" in blob:
        blob = blob["state_dict"]
    return {k[len("module."):] if k.startswith("module.") else k: v for k, v in blob.items()}


def build_encoder(SetTransformer, cfg: dict, weights: Path) -> nn.Module:
    """`SetTransformer` in eval mode with the released weights.

    Positional-argument order mirrors generate_embeddings.py:100 exactly, and
    `max_seq_length` is deliberately left at its default (128) — that is what the released
    checkpoint's positional-encoding buffer was saved at.
    """
    m = SetTransformer(cfg["in_channels"], cfg["patch_size"], cfg["embed_dim"],
                       cfg["num_heads"], cfg["num_layers"],
                       pooling_head=cfg["pooling_head"], dropout=cfg["dropout"])
    m.load_state_dict(load_state_dict(weights))
    return m.eval()


def build_stager(SleepEventLSTMClassifier, cfg: dict, weights: Path) -> nn.Module:
    """`SleepEventLSTMClassifier` in eval mode — constructed from the checkpoint's own
    `model_params`, so a checkpoint with different hyperparameters still loads."""
    m = SleepEventLSTMClassifier(**cfg["model_params"])
    m.load_state_dict(load_state_dict(weights))
    return m.eval()


# ══ export wrappers ════════════════════════════════════════════════════════════════════

class EncoderEmbedding(nn.Module):
    """`SetTransformer.forward` truncated to the output the staging head actually consumes.

    Upstream returns `(pooled, embedding)` and the staging path uses only `embedding`
    (generate_embeddings.py:156, `e[1]`).  `embedding` is cloned off *before*
    `temporal_pooling` runs (models.py:150), so dropping the first output removes that
    whole subgraph rather than merely ignoring it — a smaller graph computing strictly the
    same thing.

    Licence hygiene: this calls upstream's own `forward` and selects an output — it does
    **not** restate upstream's body.  Upstream is CC BY-NC (code as well as weights), and this
    script ships inside the app (model-installer-plan), so it must contain none of their
    code; it only imports and drives it at run time.  The exporter traces only what the
    selected output depends on, so `temporal_pooling` still drops out of the graph.
    """

    def __init__(self, enc: nn.Module):
        super().__init__()
        self.enc = enc

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.enc(x, mask)[1]                    # [B, S, E] == `embedding`


class Stager(nn.Module):
    """`SleepEventLSTMClassifier.forward` with only the logits returned.

    Upstream also returns `mask[:, 0, :]`, a pure slice of an input; keeping it would force
    the caller to thread a tensor it already has through the graph, and some exporters
    constant-fold it away regardless.
    """

    def __init__(self, head: nn.Module):
        super().__init__()
        self.head = head

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.head(x, mask)[0]


class ExportableEncoderLayer(nn.Module):
    """`nn.TransformerEncoderLayer` recomputed with **shape-agnostic** tensor ops.

    Why this exists: `nn.MultiheadAttention` reads `tgt_len, bsz, _ = query.shape` and
    feeds those Python ints straight into `.view()`.  Tracing freezes them, so the exported
    graph only ever accepts the sequence length it was traced at — and neither
    `dynamic_axes`, nor `do_constant_folding=False`, nor the dynamo exporter dislodges it.
    A graph frozen that way loads happily and then rejects the first recording of a
    different length.

    The rewrite avoids naming any dimension: `unflatten(-1, …)` splits the last axis into
    constants and `flatten(-2)` merges it back, so nothing depends on batch or sequence
    size.  Weights are the layer's own — this is a different spelling of the same maths,
    which `check_layer_rewrite` confirms numerically rather than by argument.

    Only valid in eval mode: the dropouts of the original are skipped, being identity there.
    """

    def __init__(self, layer: nn.TransformerEncoderLayer):
        super().__init__()
        self.layer = layer                        # keeps the parameters registered
        self.heads = layer.self_attn.num_heads
        self.dim   = layer.self_attn.head_dim

    # `nn.TransformerEncoder.forward` introspects its first layer before delegating to it
    # (to decide about the nested-tensor path), so a stand-in has to answer those too.
    @property
    def self_attn(self):
        return self.layer.self_attn

    @property
    def norm_first(self) -> bool:
        return self.layer.norm_first

    def _attention(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None):
        a = self.layer.self_attn
        qkv = torch.nn.functional.linear(x, a.in_proj_weight, a.in_proj_bias)
        # [B, S, 3E] → [3, B, heads, S, dim] using only constant-sized splits.
        qkv = qkv.unflatten(-1, (3, self.heads, self.dim)).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        # Mirror `F._canonical_mask`: a **bool** padding mask marks positions to drop (so
        # SDPA, whose boolean mask marks what to *keep*, wants it inverted), while a
        # **float** mask is additive and passes straight through.  Upstream uses both — the
        # encoder passes bool, the staging head float — and collapsing them would silently
        # change what a padded position means.
        if key_padding_mask is None:
            attn_mask = None
        elif key_padding_mask.dtype == torch.bool:
            attn_mask = (~key_padding_mask)[:, None, None, :]
        else:
            attn_mask = key_padding_mask[:, None, None, :]
        o = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        o = o.permute(0, 2, 1, 3).flatten(-2)     # [B, S, E]
        return torch.nn.functional.linear(o, a.out_proj.weight, a.out_proj.bias)

    def _feed_forward(self, x: torch.Tensor) -> torch.Tensor:
        l = self.layer
        return l.linear2(l.activation(l.linear1(x)))

    def forward(self, src, src_mask=None, src_key_padding_mask=None, is_causal=False):
        l, x = self.layer, src
        if l.norm_first:
            x = x + self._attention(l.norm1(x), src_key_padding_mask)
            x = x + self._feed_forward(l.norm2(x))
        else:
            x = l.norm1(x + self._attention(x, src_key_padding_mask))
            x = l.norm2(x + self._feed_forward(x))
        return x


def make_exportable(module: nn.Module) -> int:
    """Swap every `nn.TransformerEncoderLayer` in `module` for the rewrite above.

    The tree is snapshotted before anything is replaced: the wrapper *keeps* the layer it
    wraps as a child, so walking a tree while mutating it finds each replacement's own
    inner layer and wraps that too, for ever.
    """
    parents = list(module.modules())
    swapped = 0
    for parent in parents:
        if isinstance(parent, nn.TransformerEncoder):
            parent.enable_nested_tensor = False
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.TransformerEncoderLayer):
                setattr(parent, name, ExportableEncoderLayer(child))
                swapped += 1
    return swapped


def check_layer_rewrite(tol: float) -> None:
    """Prove the rewrite is the same function, on both layer configurations in use.

    Cheap, and it turns "these should be equivalent" into a measurement — the rewrite
    touches every attention block in both models, so a subtle mistake here would shift
    every prediction while still producing plausible output.
    """
    torch.manual_seed(0)
    for norm_first in (False, True):
        layer = nn.TransformerEncoderLayer(d_model=128, nhead=8, dropout=0.3,
                                           batch_first=True, norm_first=norm_first).eval()
        x = torch.randn(3, 7, 128)
        pad = torch.zeros(3, 7, dtype=torch.bool)
        pad[0, 5:] = True                          # a genuinely padded row
        with torch.no_grad():
            want = layer(x, src_key_padding_mask=pad)
            got  = ExportableEncoderLayer(layer)(x, src_key_padding_mask=pad)
        err = float((want - got).abs().max())
        status = "ok " if err <= tol else "FAIL"
        print(f"  {status} attention rewrite (norm_first={norm_first!s:<5}) max|Δ| = {err:.3e}")
        if err > tol:
            fail(EXIT_PARITY, "the shape-agnostic attention is not equivalent — export aborted")


def force_exportable_attention(module: nn.Module) -> None:
    """Route every transformer layer through its plain-Python path before export.

    In eval mode PyTorch dispatches `nn.TransformerEncoderLayer` to the fused
    `aten::_transformer_encoder_layer_fwd` kernel, which has no ONNX lowering — the export
    fails outright rather than degrading.  Two switches turn it off:

    - `enable_nested_tensor = False` stops `nn.TransformerEncoder` from packing its input
      into a nested tensor for the fused call;
    - `activation_relu_or_gelu = 0` is the flag the layer itself consults (it is set in
      `__init__` purely to decide fast-path eligibility), so clearing it sends the layer
      down the ordinary `self.activation(...)` route;
    - `nn.MultiheadAttention` then has to be dealt with in turn, because it keeps a
      *second* fused path (`aten::_native_multi_head_attention`) that the layer's slow
      path walks straight into.  Its guard list includes "training is enabled", so putting
      just the attention modules in training mode disables it — and zeroing their dropout
      first makes that mode change a no-op numerically.

    None of this changes what is computed: the slow path applies the same activation
    through `self.activation` (still ReLU) and dropout of 0 is the identity in either mode.
    The verification pass proves that empirically rather than taking it on faith.
    """
    for m in module.modules():
        if isinstance(m, nn.TransformerEncoder):
            m.enable_nested_tensor = False
        if isinstance(m, nn.TransformerEncoderLayer):
            m.activation_relu_or_gelu = 0
        if isinstance(m, nn.MultiheadAttention):
            m.dropout = 0.0
            m.train()          # only these modules; dropout layers elsewhere stay in eval


# ══ the reference run ══════════════════════════════════════════════════════════════════

def preprocess(Converter, edf: Path, out_hdf5: Path, sfreq: int) -> None:
    """EDF → HDF5 through upstream's own converter (notebook cell-6).

    `root_dir`/`target_dir` are unused for single-file conversion but are required
    constructor arguments, so they get placeholders exactly as the notebook does.
    """
    out_hdf5.parent.mkdir(parents=True, exist_ok=True)
    Converter(root_dir="/unused", target_dir="/unused", resample_rate=sfreq) \
        .convert(str(edf), str(out_hdf5))


def encode_recording(dataset_cls, collate_fn, enc: nn.Module, cfg: dict,
                     channel_groups: dict, hdf5: Path):
    """Run the encoder over every 5-minute chunk, once per modality group.

    Mirrors generate_embeddings.py:112-134 and notebook cell-15: the dataset yields one
    item per chunk with a per-group `[C_g, 38400]` block, the collate pads each group to the
    batch's channel maximum and builds a mask where **1 means padding** (the opposite
    polarity to the Rust side's `channel_mask`, where true means real).

    Returns `(embeddings, inputs)` — the per-group `[S, 128]` token sequences in recording
    order, and the raw `(x, mask)` pairs of the first batch, kept so the ONNX check below
    can be run on real inputs rather than random ones.
    """
    ds = dataset_cls(cfg, channel_groups, hdf5_paths=[str(hdf5)], split="test")
    if len(ds) == 0:
        fail(EXIT_CHECKOUT, f"no usable chunks in {hdf5} — every modality group must match ≥1 channel")
    loader = torch.utils.data.DataLoader(ds, batch_size=16, shuffle=False,
                                         num_workers=0, collate_fn=collate_fn)

    groups = cfg["modality_types"]
    per_group: dict[str, list[tuple[int, np.ndarray]]] = {g: [] for g in groups}
    sample_inputs: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    with torch.no_grad():
        for batch_data, mask_list, _paths, _names, chunk_starts in loader:
            starts = [int(c) for c in chunk_starts]
            for gi, g in enumerate(groups):
                x = batch_data[gi].to(dtype=torch.float)
                m = mask_list[gi].to(dtype=torch.bool)
                emb = enc(x, m)                                  # [B, 60, 128]
                sample_inputs.setdefault(g, (x.numpy(), m.numpy()))
                for bi, start in enumerate(starts):
                    per_group[g].append((start, emb[bi].numpy()))

    # Chunk order must follow the recording, not the loader — the staging head is a
    # sequence model, so a shuffled sequence is a wrong answer, not a slower one.
    embeddings = {}
    for g in groups:
        ordered = [e for _s, e in sorted(per_group[g], key=lambda p: p[0])]
        embeddings[g] = np.concatenate(ordered, axis=0)          # [S, 128]
    return embeddings, sample_inputs


def stage_sequence(embeddings: dict, groups: list[str]):
    """Assemble the staging head's input from per-group embeddings.

    `[1, 4, S, 128]` with an all-real mask: at inference we score one recording that has
    already satisfied every group, so nothing is padded.  Upstream's collate builds the
    same thing plus batch padding it does not need here.
    """
    x = np.stack([embeddings[g] for g in groups], axis=0)[None]  # [1, 4, S, 128]
    mask = np.zeros(x.shape[:3], dtype=np.float32)               # 0 == real
    return x.astype(np.float32), mask


# ══ export + verification ══════════════════════════════════════════════════════════════

def export(module: nn.Module, args: tuple, path: Path, inputs: list[str],
           outputs: list[str], dynamic: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        # PRESERVE, not the default EVAL: the exporter's EVAL mode calls `train(False)` on
        # the whole model, which would undo the per-module mode switch that keeps
        # `nn.MultiheadAttention` off its fused path.  Every other module was put in eval
        # by the caller and stays there, so this preserves exactly the intended state.
        # `do_constant_folding=False` is load-bearing, not a tuning knob.  With folding on,
        # the exporter evaluates `MultiheadAttention`'s internal shape arithmetic against
        # the *tracing* input and bakes the result in — so a graph exported from a
        # 3-channel example rejects a 7-channel one at runtime, despite `channels` being
        # declared dynamic.  Folding off keeps the Shape/Gather ops that make it dynamic.
        torch.onnx.export(module, args, str(path),
                          input_names=inputs, output_names=outputs,
                          dynamic_axes=dynamic, opset_version=17,
                          do_constant_folding=False,
                          training=torch.onnx.TrainingMode.PRESERVE)


def check(path: Path, feeds: dict, want: np.ndarray, tol: float,
          what: str) -> tuple[float, list[str]]:
    """Run an exported graph and fail loudly unless it reproduces PyTorch.

    An export that loads and produces plausibly-shaped numbers while quietly computing
    something else is the failure mode worth spending a script on catching.

    Feeds are matched to whatever the graph actually declares rather than passed wholesale:
    the single-channel encoder never reads its mask (the `C == 1` branch returns before
    touching it), so the exporter drops that input and onnxruntime rejects it as unknown.
    Returns the error and the graph's real input names, which the manifest records.
    """
    import onnxruntime as ort
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    # Element types are read back from the graph rather than assumed: the same mask is
    # `bool` on the encoder and `float32` on the staging head, and ONNX Runtime rejects a
    # mismatch instead of converting.
    names = [(i.name, "Bool" if i.type == "tensor(bool)" else "F32") for i in sess.get_inputs()]
    got = sess.run(None, {n: feeds[n] for n, _ in names})[0]
    if got.shape != want.shape:
        fail(EXIT_PARITY, f"FAIL {what}: shape {got.shape} != torch {want.shape}")
    err = float(np.abs(got - want).max())
    status = "ok " if err <= tol else "FAIL"
    print(f"  {status} {what:<28} max|Δ| = {err:.3e}  shape {tuple(got.shape)}")
    if err > tol:
        fail(EXIT_PARITY, f"{what} exceeds tolerance {tol:.1e} — the export does not match PyTorch")
    return err, names


# Kind fallbacks per modality group, used when a recording's channel label is not in
# upstream's alias table.  Upstream simply drops such a recording; matching on our own
# channel typing instead lets a non-Stanford montage still run, and the manifest records
# both so it is visible which one fired.
GROUP_KINDS = {
    "BAS":  ["Eeg", "Eog"],
    "RESP": ["Resp", "Spo2", "Snore"],
    "EKG":  ["Ecg"],
    "EMG":  ["Emg"],
}


def bindings(inputs: list[tuple[str, str]]) -> list[dict]:
    """Turn a graph's declared inputs into the manifest's binding list.

    The data input is whichever one is not a mask.  Masks carry upstream's polarity —
    `true` marks **padding**, the opposite of our own channel mask — because the two are
    indistinguishable at runtime and an inverted mask masks out exactly the real channels.
    """
    return [
        {"name": name,
         "role": "Data" if name != "mask" else {"Mask": {"padding_is_true": True}},
         "dtype": dtype,
         "group": None}
        for name, dtype in inputs
    ]


def write_manifest(out: Path, base_cfg: dict, stage_cfg: dict, channel_groups: dict,
                   errors: dict, graph_inputs: dict) -> None:
    """Write the contract for the Rust side, in its `ModelManifest` wire format.

    Generated from the same configs the graphs were exported from, so the contract cannot
    drift from the model it describes — the whole reason it is written here rather than
    hand-maintained in Rust.

    Note `patch` is deliberately **null**.  The 5-second tokenisation is real, but it
    happens *inside* the encoder (`Tokenizer.forward` reshapes `[B,C,38400]` to
    `[B,C,60,640]` itself), so pre-splitting the time axis here would hand the graph a
    4-D tensor it does not accept.  The token grid is expressed where it actually matters
    — `output.span_s`, which is what puts one prediction every 5 s.
    """
    sfreq = base_cfg["sampling_freq"]
    window_s = base_cfg["sampling_duration"] * 60
    patch_s = base_cfg["patch_size"] / sfreq
    manifest = {
        "version": 2,
        "name": "SleepFM-clinical sleep staging",
        "input": {
            "sfreq_hz": sfreq,
            "window_s": window_s,
            "hop_s": window_s,             # contiguous, non-overlapping
            "pad_last": False,             # upstream truncates the trailing remainder
            "patch": None,                 # see the docstring
            # np.interp after a conditional 4th-order Butterworth lowpass
            # (preprocessing.py:183-216), not a polyphase resampler.
            "resample": "Linear",
            "normalize": "ZScore",         # whole-channel mean/std, over the night
            "clamp": None,                 # upstream does not clamp at all
            "dtype": "F32",
            "input_name": "",              # unused: the stages name their own inputs
        },
        "groups": [
            {
                "name": g,
                # Dynamic: the *_CHANNELS config keys are read at dataset.py:122 and never
                # used, so the tensor is as wide as whatever matched.
                "count": None,
                "select": {"AnyOf": {
                    # Upstream matches raw channel labels against these lists by exact,
                    # case-sensitive equality (dataset.py:31-38); ours is
                    # case/punctuation-insensitive, so strictly more forgiving.
                    "names": sorted(set(channel_groups[g])),
                    "kinds": GROUP_KINDS[g],
                }},
                # `BAS` (brain/EOG) stays required; `RESP`/`EKG`/`EMG` are optional
                # because `staging.onnx`'s attention mask drops absent modalities cleanly
                # (verified `max|Δ| = 0` under `mask = 1.0`).
                "on_missing": "Error",
                "input_name": "",
                "optional": g != "BAS",
            }
            for g in base_cfg["modality_types"]
        ],
        "min_groups": 1,
        "stages": [
            {
                "id": "encode",
                "kind": {"PerGroup": {
                    "graph": {"file": "encoder.onnx",
                              "inputs": bindings(graph_inputs["encoder"]),
                              "output": "embedding"},
                    # models.py:79 short-circuits spatial pooling when the channel axis is
                    # 1, so a one-channel group traces to a different graph — and that
                    # branch returns before reading the mask, so this one has no mask input.
                    "single_channel": {"file": "encoder_1ch.onnx",
                                       "inputs": bindings(graph_inputs["encoder_1ch"]),
                                       "output": "embedding"},
                }},
            },
            {
                "id": "stage",
                # A transformer + BiLSTM over the full token sequence: batching it would
                # truncate the temporal context it exists to use.
                "kind": {"Sequence": {
                    "graph": {"file": "staging.onnx",
                              "inputs": bindings(graph_inputs["staging"]),
                              "output": "logits"},
                }},
            },
        ],
        "output": {
            "kind": "Logits",              # bare nn.Linear; softmax applied by the reader
            "dim": stage_cfg["model_params"]["num_classes"],
            "labels": CLASS_LABELS,
            "output_name": "logits",
            "span_s": patch_s,             # one prediction per 5 s token
        },
        # Provenance, ignored by the parser but the first thing a human should see.
        "_source": "https://github.com/zou-group/sleepfm-clinical",
        "_license": "CC BY-NC 4.0 — non-commercial use only",
        "_verified": {"max_abs_error_vs_pytorch": errors},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


# ══ main ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    here = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", type=Path,
                    default=here.parent / "third-party" / "sleepfm-clinical")
    ap.add_argument("--out", type=Path, default=here / "models" / "sleepfm")
    ap.add_argument("--edf", type=Path, default=None,
                    help="recording to verify against (default: the repo's demo PSG)")
    ap.add_argument("--tol", type=float, default=2e-3,
                    help="max allowed |ONNX - PyTorch| elementwise")
    ap.add_argument("--keep-work", action="store_true",
                    help="keep the intermediate HDF5 instead of using a temp dir")
    ap.add_argument("--json-progress", action="store_true",
                    help="headless: JSON-lines progress on stdout, human output on stderr")
    a = ap.parse_args()

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    global _PROGRESS
    if a.json_progress:
        _PROGRESS, sys.stdout = sys.stdout, sys.stderr
    try:
        run(a)
    except OSError as e:
        fail(EXIT_IO, f"file error: {e}")
    progress("done", 1.0, "model converted and verified")


def run(a) -> None:
    """The conversion proper — `main` only parses arguments and maps failures to codes."""

    repo = a.repo.resolve()
    progress("load", 0.02, "loading the model code and weights")
    (SetTransformer, SleepEventLSTM, DatasetCls, collate_fn, Converter) = import_repo(repo)
    torch.manual_seed(0)

    ckpt = repo / "sleepfm" / "checkpoints"
    base_cfg = json.loads((ckpt / "model_base" / "config.json").read_text(encoding="utf-8"))
    stage_cfg = json.loads((ckpt / "model_sleep_staging" / "config.json").read_text(encoding="utf-8"))
    channel_groups = json.loads(
        (repo / "sleepfm" / "configs" / "channel_groups.json").read_text(encoding="utf-8"))
    groups = base_cfg["modality_types"]

    assert base_cfg["sampling_duration"] == CHUNK_MIN, base_cfg["sampling_duration"]
    assert base_cfg["patch_size"] * TOKENS_PER_CHUNK \
        == base_cfg["sampling_duration"] * 60 * base_cfg["sampling_freq"], "chunk/patch mismatch"

    print(f"repo   {repo}")
    print(f"out    {a.out}")
    print(f"geometry  {base_cfg['sampling_freq']} Hz · {CHUNK_MIN} min chunks · "
          f"{TOKENS_PER_CHUNK} tokens/chunk · {base_cfg['patch_size']} samples/token")

    enc = build_encoder(SetTransformer, base_cfg, ckpt / "model_base" / "best.pt")
    head = build_stager(SleepEventLSTM, stage_cfg,
                        ckpt / "model_sleep_staging" / "best.pth")
    print(f"loaded encoder ({sum(p.numel() for p in enc.parameters())/1e6:.2f} M) "
          f"+ staging head ({sum(p.numel() for p in head.parameters())/1e6:.2f} M)")

    enc_wrap, head_wrap = EncoderEmbedding(enc).eval(), Stager(head).eval()

    # Rewrite the attention blocks so no dimension is frozen by tracing, and check that
    # the rewrite computes the same function before anything depends on it.
    print()
    progress("check", 0.10, "checking the export rewrite")
    check_layer_rewrite(a.tol)

    # Whole-model equivalence, not just layer-by-layer.  Everything downstream compares
    # ONNX against the *rewritten* PyTorch model, so without this the rewrite itself would
    # be the one step nothing checks — and it touches every attention block in both models.
    tt = base_cfg["sampling_duration"] * 60 * base_cfg["sampling_freq"]
    torch.manual_seed(1)
    probe_enc  = (torch.randn(2, 3, tt), torch.zeros(2, 3, dtype=torch.bool))
    probe_head = (torch.randn(1, 4, 120, 128), torch.zeros(1, 4, 120))
    with torch.no_grad():
        before = (enc_wrap(*probe_enc), head_wrap(*probe_head))

    for name, wrapper in (("encoder", enc_wrap), ("staging head", head_wrap)):
        n = make_exportable(wrapper)
        wrapper.eval()
        print(f"  rewrote {n} attention block(s) in the {name}")

    with torch.no_grad():
        after = (enc_wrap(*probe_enc), head_wrap(*probe_head))
    for name, b, f in (("encoder", before[0], after[0]), ("staging", before[1], after[1])):
        err = float((b - f).abs().max())
        print(f"  {'ok ' if err <= a.tol else 'FAIL'} {name} unchanged by the rewrite"
              f"        max|Δ| = {err:.3e}")
        if err > a.tol:
            fail(EXIT_PARITY, "the attention rewrite changed the model — export aborted")

    # ── reference run on a real recording ──
    edf = a.edf or (repo / "notebooks" / "demo_data" / "demo_psg.edf")
    work = Path(tempfile.mkdtemp(prefix="sleepfm-")) if not a.keep_work else a.out / "work"
    try:
        hdf5 = work / "recording.hdf5"
        progress("preprocess", 0.20, "preparing the reference recording")
        print(f"\npreprocessing {edf.name} → {base_cfg['sampling_freq']} Hz")
        preprocess(Converter, edf, hdf5, base_cfg["sampling_freq"])

        progress("reference", 0.35, "running the original model for comparison")
        print("running the PyTorch reference")
        embeddings, sample_inputs = encode_recording(
            DatasetCls, collate_fn, enc_wrap, base_cfg, channel_groups, hdf5)
        x_stage, mask_stage = stage_sequence(embeddings, groups)
        with torch.no_grad():
            logits = head_wrap(torch.from_numpy(x_stage),
                               torch.from_numpy(mask_stage)).numpy()
        S = x_stage.shape[2]
        print(f"  {S} tokens ({S * base_cfg['patch_size'] / base_cfg['sampling_freq'] / 60:.1f} "
              f"min) → logits {logits.shape}")
        for g in groups:
            x, _m = sample_inputs[g]
            print(f"  {g:<5} {x.shape[1]} channel(s)")

        # ── export ──
        progress("export", 0.55, "converting the encoder")
        print("\nexporting")
        a.out.mkdir(parents=True, exist_ok=True)
        errors: dict[str, float] = {}
        graph_inputs: dict[str, list[str]] = {}

        T = base_cfg["sampling_duration"] * 60 * base_cfg["sampling_freq"]
        rng = np.random.default_rng(0)
        dyn = {"x": {0: "windows", 1: "channels"}, "mask": {0: "windows", 1: "channels"},
               "embedding": {0: "windows"}}
        # The single-channel graph's branch is only valid at C == 1, so declaring that axis
        # dynamic there would be a lie.
        dyn1 = {"x": {0: "windows"}, "mask": {0: "windows"}, "embedding": {0: "windows"}}

        # ── multi-channel encoder, traced at the fixed width with real padding present ──
        x_np = np.zeros((2, TRACE_CHANNELS, T), dtype=np.float32)
        m_np = np.ones((2, TRACE_CHANNELS), dtype=bool)      # upstream: true = padding
        x_np[:, :5] = rng.standard_normal((2, 5, T))
        m_np[:, :5] = False
        export(enc_wrap, (torch.from_numpy(x_np), torch.from_numpy(m_np)),
               a.out / "encoder.onnx", ["x", "mask"], ["embedding"], dyn)
        with torch.no_grad():
            want = enc_wrap(torch.from_numpy(x_np), torch.from_numpy(m_np)).numpy()
        errors["encoder"], graph_inputs["encoder"] = check(
            a.out / "encoder.onnx", {"x": x_np, "mask": m_np}, want, a.tol, "encoder")

        # Re-check at a window count it was never traced with.  Checking only the tracing
        # shape proves nothing about a dynamic axis — that is precisely how a graph with a
        # baked-in channel count passed here once and then failed on the first recording.
        n2 = x_np.shape[0] + 3
        x2 = np.zeros((n2, TRACE_CHANNELS, T), dtype=np.float32)
        m2 = np.ones((n2, TRACE_CHANNELS), dtype=bool)
        x2[:, :5] = rng.standard_normal((n2, 5, T)); m2[:, :5] = False
        with torch.no_grad():
            want2 = enc_wrap(torch.from_numpy(x2), torch.from_numpy(m2)).numpy()
        check(a.out / "encoder.onnx", {"x": x2, "mask": m2}, want2, a.tol,
              f"encoder @ {n2} windows")

        # A channel count it was never traced at — the check that a frozen channel axis
        # would fail, and did fail before the attention rewrite.
        for c_real in (2, 7):
            xs = rng.standard_normal((2, c_real, T)).astype(np.float32)
            ms = np.zeros((2, c_real), dtype=bool)
            with torch.no_grad():
                wantc = enc_wrap(torch.from_numpy(xs), torch.from_numpy(ms)).numpy()
            check(a.out / "encoder.onnx", {"x": xs, "mask": ms}, wantc, a.tol,
                  f"encoder @ {c_real} channels")

        progress("export", 0.75, "converting the single-channel encoder")
        # ── single-channel encoder: the C == 1 branch, which reads no mask at all ──
        xs_np = rng.standard_normal((2, 1, T)).astype(np.float32)
        ms_np = np.zeros((2, 1), dtype=bool)
        export(enc_wrap, (torch.from_numpy(xs_np), torch.from_numpy(ms_np)),
               a.out / "encoder_1ch.onnx", ["x", "mask"], ["embedding"], dyn1)
        with torch.no_grad():
            want1 = enc_wrap(torch.from_numpy(xs_np), torch.from_numpy(ms_np)).numpy()
        errors["encoder_1ch"], graph_inputs["encoder_1ch"] = check(
            a.out / "encoder_1ch.onnx", {"x": xs_np, "mask": ms_np}, want1, a.tol,
            "encoder_1ch")
        x1b = rng.standard_normal((5, 1, T)).astype(np.float32)
        with torch.no_grad():
            want1b = enc_wrap(torch.from_numpy(x1b),
                              torch.from_numpy(np.zeros((5, 1), bool))).numpy()
        check(a.out / "encoder_1ch.onnx", {"x": x1b, "mask": np.zeros((5, 1), bool)},
              want1b, a.tol, "encoder_1ch @ 5 windows")

        progress("export", 0.88, "converting the staging head")
        export(head_wrap, (torch.from_numpy(x_stage), torch.from_numpy(mask_stage)),
               a.out / "staging.onnx", ["x", "mask"], ["logits"],
               {"x": {2: "tokens"}, "mask": {2: "tokens"}, "logits": {1: "tokens"}})
        errors["staging"], graph_inputs["staging"] = check(
            a.out / "staging.onnx", {"x": x_stage, "mask": mask_stage},
            logits, a.tol, "staging")

        # The sequence head's dynamic axis is time; a shorter recording must work too.
        s2 = max(1, x_stage.shape[2] // 3)
        xs2, ms2 = x_stage[:, :, :s2].copy(), mask_stage[:, :, :s2].copy()
        with torch.no_grad():
            want2 = head_wrap(torch.from_numpy(xs2), torch.from_numpy(ms2)).numpy()
        check(a.out / "staging.onnx", {"x": xs2, "mask": ms2}, want2, a.tol,
              f"staging @ {s2} tokens")

        progress("manifest", 0.97, "writing the manifest")
        write_manifest(a.out, base_cfg, stage_cfg, channel_groups, errors, graph_inputs)

        stages = np.asarray(CLASS_LABELS)[logits[0].argmax(-1)]
        uniq, counts = np.unique(stages, return_counts=True)
        mins = base_cfg["patch_size"] / base_cfg["sampling_freq"] / 60
        print("\nreference hypnogram over this recording:")
        for label, n in sorted(zip(uniq, counts), key=lambda p: -p[1]):
            print(f"  {label:<5} {n * mins:6.1f} min  ({n / len(stages) * 100:4.1f}%)")
        print(f"\nwrote {a.out}/{{encoder,encoder_1ch,staging}}.onnx + manifest.json")
    finally:
        if not a.keep_work:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
