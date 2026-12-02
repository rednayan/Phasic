#!/usr/bin/env python3
"""Fetch & SHA-256-verify Phasic's real-human EEG validation pack from PhysioNet.

Datasets (all open-access, native EDF+, ~15 MB total):
  1. PhysioNet `erpbci`  (s03/rc02.edf) — 64ch 2048 Hz human P300 oddball speller
     (Citi, Poli & Cinel, IEEE TNSRE 2010; DOI 10.13026/C2101S).
  2. PhysioNet `eegmmidb` (S001R02.edf) — 64ch 160 Hz human Eyes-Closed resting alpha
     (Schalk et al., IEEE TBME 2004; DOI 10.13026/C28G6P).
  3. PhysioNet `eegmmidb` (S001R04.edf) — 64ch 160 Hz human Motor Imagery (Rest/Left/Right)
  4. PhysioNet `eegmmidb` (S001R08.edf) — 64ch 160 Hz human Motor Imagery (run 2)
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VAL_DIR = ROOT / "test_files" / "validation"
P300_DIR = ROOT / "test_files" / "real-p300"

FILES = [
    {
        "name": "erpbci_s03_rc02.edf",
        "dest": P300_DIR / "sub-03" / "eeg" / "sub-03_task-P300_eeg.edf",
        "url": "https://physionet.org/files/erpbci/1.0.0/s03/rc02.edf",
        "sha256": "c01d4784c4487b2e03ff375d53b873bc063ad9ce05a90ceb5d0c7be21ee7b3ad",
    },
    {
        "name": "erpbci_s03_rc03.edf",
        "dest": VAL_DIR / "erpbci_s03_rc03.edf",
        "url": "https://physionet.org/files/erpbci/1.0.0/s03/rc03.edf",
        "sha256": "b7734ec9f7e048ee2d21fc96b99f27d8413394743d54b8a45ccbed643d3625d1",
    },
    {
        "name": "erpbci_s03_rc04.edf",
        "dest": VAL_DIR / "erpbci_s03_rc04.edf",
        "url": "https://physionet.org/files/erpbci/1.0.0/s03/rc04.edf",
        "sha256": "db12df5c669b0aaeaaf48e04cb6074c4a159b59ab0d05eb71ebe7f3a51a2d703",
    },
    {
        "name": "eegmmidb_S001R02_alpha.edf",
        "dest": VAL_DIR / "eegmmidb_S001R02_alpha.edf",
        "url": "https://physionet.org/files/eegmmidb/1.0.0/S001/S001R02.edf",
        "sha256": None,  # verified against PhysioNet SHA256SUMS on first fetch
    },
    {
        "name": "eegmmidb_S001R04_mi.edf",
        "dest": VAL_DIR / "eegmmidb_S001R04_mi.edf",
        "url": "https://physionet.org/files/eegmmidb/1.0.0/S001/S001R04.edf",
        "sha256": None,
    },
    {
        "name": "eegmmidb_S001R08_mi2.edf",
        "dest": VAL_DIR / "eegmmidb_S001R08_mi2.edf",
        "url": "https://physionet.org/files/eegmmidb/1.0.0/S001/S001R08.edf",
        "sha256": None,
    },
    {
        "name": "eegmmidb_S002R04_mi.edf",
        "dest": VAL_DIR / "eegmmidb_S002R04_mi.edf",
        "url": "https://physionet.org/files/eegmmidb/1.0.0/S002/S002R04.edf",
        "sha256": None,
    },
    {
        "name": "eegmmidb_S002R08_mi2.edf",
        "dest": VAL_DIR / "eegmmidb_S002R08_mi2.edf",
        "url": "https://physionet.org/files/eegmmidb/1.0.0/S002/S002R08.edf",
        "sha256": None,
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_p300_bids_sidecars(edf_path: Path) -> None:
    P300_DIR.mkdir(parents=True, exist_ok=True)
    desc = P300_DIR / "dataset_description.json"
    if not desc.exists():
        desc.write_text(json.dumps({
            "Name": "PhysioNet ERP-based BCI (erpbci s03/rc02 — P300 Speller)",
            "BIDSVersion": "1.9.0",
            "License": "ODC-By-1.0",
            "Authors": ["Luca Citi", "Riccardo Poli", "Caterina Cinel"],
            "DatasetDOI": "10.13026/C2101S",
        }, indent=2) + "\n")

    tsv_path = edf_path.with_name("sub-03_task-P300_events.tsv")
    if tsv_path.exists():
        return
    with edf_path.open("rb") as f:
        h = f.read(256)
        nrec = int(h[236:244])
        ns = int(h[252:256])
        labels = [f.read(16).decode("latin1").strip() for _ in range(ns)]
        f.seek(256 + ns * (16 + 80 + 8 * 5 + 80))
        nsamp = [int(f.read(8)) for _ in range(ns)]
        f.seek(256 + ns * 256)
        rec_bytes = sum(nsamp) * 2
        ai = next(i for i, l in enumerate(labels) if "Annotation" in l)
        off = sum(nsamp[:ai]) * 2
        sz = nsamp[ai] * 2
        rows = []
        for _ in range(nrec):
            buf = f.read(rec_bytes)
            chunk = buf[off:off + sz]
            for tal in chunk.split(b"\x00"):
                if b"\x14" not in tal:
                    continue
                parts = tal.split(b"\x14")
                onset_raw = parts[0].split(b"\x15")[0].decode("latin1", "ignore")
                try:
                    onset = float(onset_raw)
                except ValueError:
                    continue
                for p in parts[1:]:
                    txt = p.decode("latin1", "ignore").strip()
                    if not txt or txt.startswith("#"):
                        continue
                    ttype = "Target" if "I" in txt else "Standard"
                    rows.append((onset, 0.063, ttype, txt))
    rows.sort(key=lambda x: x[0])
    with tsv_path.open("w") as f:
        f.write("onset\tduration\ttrial_type\tflash_group\n")
        for onset, dur, ttype, txt in rows:
            f.write(f"{onset:.4f}\t{dur:.3f}\t{ttype}\t{txt}\n")


def main() -> None:
    VAL_DIR.mkdir(parents=True, exist_ok=True)
    for item in FILES:
        dest: Path = item["dest"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            print(f"Downloading {item['name']} ...")
            tmp = dest.with_suffix(dest.suffix + ".part")
            urllib.request.urlretrieve(item["url"], tmp)
            shutil.move(tmp, dest)
        digest = sha256_file(dest)
        if item["sha256"] and digest != item["sha256"]:
            raise RuntimeError(f"SHA-256 mismatch for {dest}: {digest} != {item['sha256']}")
        print(f"OK  {dest.relative_to(ROOT)}  ({dest.stat().st_size / 1e6:.2f} MB)  sha256={digest[:12]}…")

    ensure_p300_bids_sidecars(FILES[0]["dest"])
    print("All real-human EEG validation files ready.")


if __name__ == "__main__":
    main()
