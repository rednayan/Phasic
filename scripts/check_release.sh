#!/usr/bin/env bash
# Release guard (model-installer-plan, Phase 6): fail if a release bundle carries anything a
# model's licence forbids us to distribute.
#
#   scripts/check_release.sh <bundle_dir>
#
# Phasic installs restricted-licence models (SleepFM-clinical, CC BY-NC 4.0) by converting
# them on the user's machine, so a bundle must contain none of: model graphs, PyTorch
# checkpoints, or a model manifest.  The in-binary half of the rule — the embedded converter
# restates no upstream code — is checked by `cargo test --features onnx` (infer::catalog).
set -euo pipefail

bundle="${1:?usage: check_release.sh <bundle_dir>}"
[ -d "$bundle" ] || { echo "not a directory: $bundle" >&2; exit 2; }

bad=$(find "$bundle" \( -type f -o -type l \) \( \
        -iname '*.onnx' -o -iname '*.onnx.data' \
        -o -iname '*.pt' -o -iname '*.pth' -o -iname '*.ckpt' \
        -o -iname '*.safetensors' -o -iname '*.bin' -o -iname '*.pkl' \
        -o -iname '*.h5' -o -iname '*.hdf5' -o -iname '*.edf' -o -iname '*.py' \
        -o -iname 'manifest.json' \) | sort)

if [ -n "$bad" ]; then
    echo "RELEASE BLOCKED — model files must not ship (users install them via Get models):" >&2
    echo "$bad" | sed 's/^/  /' >&2
    exit 1
fi
echo "ok: no model weights, graphs or manifests in $bundle"
