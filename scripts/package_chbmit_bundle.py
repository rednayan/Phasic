#!/usr/bin/env python3
"""Package the local verified BIOT (CHB-MIT) ONNX bundle for Hugging Face DirectOnnx publishing.

Reads `models/chbmit/manifest.json` and `models/chbmit/classifier.onnx` read-only, copies
them into `--out <dir>`, and writes a combined MIT + PhysioNet ODC-By 1.0 `LICENSE` file
so `scripts/publish_hf_model.py` can validate, hash, and publish the bundle.

Usage:
    python3 scripts/package_chbmit_bundle.py --out dist/biot-chbmit
    python3 scripts/publish_hf_model.py dist/biot-chbmit --org <org> --id biot-chbmit \\
        --category Seizure --license-name MIT --dry-run
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

BIOT_CHBMIT_LICENSE = """\
BIOT (CHB-MIT) Phasic ONNX Model Bundle — Licence & Attribution Notice
======================================================================

1. BIOT Architecture & Pretrained SSL Encoder (MIT License)
   Upstream: https://github.com/ycq091044/BIOT
   Citation: Yang, C., Westover, M. B., & Sun, J. (2023). BIOT: Biosignal Transformer
   for Cross-data Learning in the Wild. NeurIPS 2023.

   Permission is hereby granted, free of charge, to any person obtaining a copy
   of this software and associated documentation files (the "Software"), to deal
   in the Software without restriction, including without limitation the rights
   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
   copies of the Software, and to permit persons to whom the Software is
   furnished to do so, subject to the following conditions:

   The above copyright notice and this permission notice shall be included in all
   copies or substantial portions of the Software.

   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
   SOFTWARE.

2. CHB-MIT Scalp EEG Database Attribution (Open Data Commons Attribution License v1.0)
   Upstream: https://physionet.org/content/chbmit/1.0.0/
   Licence:  https://opendatacommons.org/licenses/by/1-0/
   Citations:
     - Shoeb, A. (2009). Application of Machine Learning to Epileptic Seizure Onset
       Detection and Treatment. PhD Thesis, Massachusetts Institute of Technology.
     - Goldberger, A., et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet:
       Components of a new research resource for complex physiologic signals.
       Circulation, 101(23), e215-e220.
"""


def main() -> int:
    ap = argparse.ArgumentParser(description="Package local models/chbmit for DirectOnnx publishing.")
    ap.add_argument(
        "--src",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "models" / "chbmit",
        help="Source directory containing manifest.json and classifier.onnx",
    )
    ap.add_argument("--out", type=Path, required=True, help="Output bundle directory")
    args = ap.parse_args()

    src = args.src.resolve()
    manifest = src / "manifest.json"
    onnx = src / "classifier.onnx"
    if not manifest.is_file():
        sys.exit(f"ERROR: missing {manifest}")
    if not onnx.is_file():
        sys.exit(f"ERROR: missing {onnx}")

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(manifest, out / "manifest.json")
    shutil.copy2(onnx, out / "classifier.onnx")
    (out / "LICENSE").write_text(BIOT_CHBMIT_LICENSE, encoding="utf-8")

    print(f"Packaged BIOT (CHB-MIT) DirectOnnx bundle into {out}", file=sys.stderr)
    print(
        f"Next: python3 scripts/publish_hf_model.py {out} --id biot-chbmit "
        f"--category Seizure --license-name MIT --dry-run",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
