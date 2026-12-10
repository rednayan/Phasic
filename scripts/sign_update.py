#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "cryptography>=42.0.0",
# ]
# ///
"""Generate and Ed25519-sign Phasic `latest.json` update manifests.

Usage:
  # 1. One-time keypair setup (store private seed in GitHub Secret PHASIC_UPDATE_SIGNING_KEY,
  #    embed public key in src/update/mod.rs::EMBEDDED_PUBLIC_KEY_HEX):
  uv run scripts/sign_update.py keygen

  # 2. Build & sign latest.json + latest.json.sig in CI (release.yml):
  python3 scripts/sign_update.py build-manifest \
      --version 0.3.1 \
      --channel standard \
      --artifacts-dir artifacts \
      --base-url https://github.com/rednayan/Phasic/releases/download/v0.3.1 \
      --release-url https://github.com/rednayan/Phasic/releases/tag/v0.3.1 \
      --changelog CHANGELOG.md \
      --out-dir artifacts \
      --signing-key-env PHASIC_UPDATE_SIGNING_KEY

  # 3. Verify an existing manifest + signature:
  uv run scripts/sign_update.py verify \
      --manifest artifacts/latest.json \
      --sig artifacts/latest.json.sig \
      --pubkey-hex <64-hex-public-key>
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import secrets
import sys
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    PublicFormat,
)

# Canonical artifact key mapping for Standard (`phasic-*`) and AI Build (`phasic-ai-*`) filenames.
ARTIFACT_MAP: dict[str, str] = {
    "phasic-windows-x86_64.msi":         "windows-x86_64-msi",
    "phasic-ai-windows-x86_64.msi":      "windows-x86_64-msi",
    "phasic-windows-x86_64.zip":         "windows-x86_64-zip",
    "phasic-ai-windows-x86_64.zip":      "windows-x86_64-zip",
    "phasic-macos-aarch64-app.tar.gz":   "macos-aarch64-app",
    "phasic-ai-macos-aarch64-app.tar.gz": "macos-aarch64-app",
    "phasic-macos-aarch64.dmg":          "macos-aarch64-dmg",
    "phasic-ai-macos-aarch64.dmg":       "macos-aarch64-dmg",
    "phasic-macos-aarch64.tar.gz":       "macos-aarch64-tar",
    "phasic-ai-macos-aarch64.tar.gz":    "macos-aarch64-tar",
    "phasic-linux-x86_64.AppImage":      "linux-x86_64-appimage",
    "phasic-ai-linux-x86_64.AppImage":   "linux-x86_64-appimage",
    "phasic-linux-x86_64.deb":           "linux-x86_64-deb",
    "phasic-ai-linux-x86_64.deb":        "linux-x86_64-deb",
    "phasic-linux-x86_64.tar.gz":        "linux-x86_64-tar",
    "phasic-ai-linux-x86_64.tar.gz":     "linux-x86_64-tar",
}


def sha256_file(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    total = 0
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 16)
            if not chunk:
                break
            h.update(chunk)
            total += len(chunk)
    return h.hexdigest(), total


def extract_changelog_notes(changelog_path: Path, version: str) -> str:
    if not changelog_path.is_file():
        return ""
    text = changelog_path.read_text(encoding="utf-8")
    ver = version.lstrip("vV")
    pat = re.compile(rf"^##\s+\[{re.escape(ver)}\][^\n]*\n", re.MULTILINE)
    m = pat.search(text)
    if not m:
        return ""
    rest = text[m.end():]
    next_hdr = re.search(r"^##\s+\[", rest, re.MULTILINE)
    section = rest[: next_hdr.start()] if next_hdr else rest
    # Trim trailing compare-link block if this was the last section.
    section = re.split(r"\n\[Unreleased\]:", section, maxsplit=1)[0]
    return section.strip()


def cmd_keygen() -> int:
    seed = secrets.token_bytes(32)
    priv = Ed25519PrivateKey.from_private_bytes(seed)
    pub = priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    print("Ed25519 Update Signing Keypair Generated")
    print("=" * 44)
    print(f"PRIVATE SEED (keep secret -> GitHub Secret PHASIC_UPDATE_SIGNING_KEY):\n  {seed.hex()}\n")
    print(f"PUBLIC KEY   (safe to commit -> src/update/mod.rs EMBEDDED_PUBLIC_KEY_HEX):\n  {pub.hex()}\n")
    return 0


def cmd_build_manifest(args: argparse.Namespace) -> int:
    key_hex = args.signing_key_hex
    if not key_hex:
        key_hex = os.environ.get(args.signing_key_env, "").strip()
    if not key_hex:
        print(f"ERROR: signing key not set in --signing-key-hex or ${args.signing_key_env}", file=sys.stderr)
        return 2

    seed = bytes.fromhex(key_hex)
    if len(seed) != 32:
        print(f"ERROR: Ed25519 private seed must be 32 bytes (64 hex chars), got {len(seed)}", file=sys.stderr)
        return 2
    priv = Ed25519PrivateKey.from_private_bytes(seed)
    pub = priv.public_key()

    artifacts_dir = Path(args.artifacts_dir)
    if not artifacts_dir.is_dir():
        print(f"ERROR: artifacts directory not found: {artifacts_dir}", file=sys.stderr)
        return 2

    base_url = args.base_url.rstrip("/")
    artifacts: dict[str, dict[str, object]] = {}
    seen_files: dict[str, str] = {}
    for fname, key in ARTIFACT_MAP.items():
        fpath = artifacts_dir / fname
        if fpath.is_file():
            if key in seen_files:
                print(
                    f"ERROR: conflicting artifacts for key {key!r}: {seen_files[key]} and {fname}",
                    file=sys.stderr,
                )
                return 2
            seen_files[key] = fname
            digest, size = sha256_file(fpath)
            artifacts[key] = {
                "url": f"{base_url}/{fname}",
                "sha256": digest,
                "size": size,
            }

    if not artifacts:
        print(f"ERROR: no recognized Phasic release artifacts found in {artifacts_dir}", file=sys.stderr)
        return 1

    notes = args.notes or ""
    if not notes and args.changelog:
        notes = extract_changelog_notes(Path(args.changelog), args.version)

    version = args.version.lstrip("vV")
    manifest = {
        "schema": 1,
        "version": version,
        "channel": args.channel,
        "pub_date": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d"),
        "notes": notes,
        "release_url": args.release_url or None,
        "artifacts": artifacts,
    }

    raw_json = (json.dumps(manifest, indent=2, sort_keys=False) + "\n").encode("utf-8")
    sig = priv.sign(raw_json)
    # Self-verify immediately before writing.
    pub.verify(sig, raw_json)

    manifest_name = args.manifest_name
    if not manifest_name:
        manifest_name = "ai-latest.json" if args.channel == "ai" else "latest.json"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    man_path = out_dir / manifest_name
    sig_path = out_dir / f"{manifest_name}.sig"
    man_path.write_bytes(raw_json)
    sig_path.write_text(sig.hex() + "\n", encoding="utf-8")

    pub_hex = pub.public_bytes(Encoding.Raw, PublicFormat.Raw).hex()
    print(f"Wrote {man_path} ({len(artifacts)} artifacts) and {sig_path}")
    print(f"Verified Ed25519 signature with public key {pub_hex[:16]}...")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    raw_json = Path(args.manifest).read_bytes()
    sig_text = Path(args.sig).read_text(encoding="utf-8").strip()
    sig = bytes.fromhex(sig_text)
    pub = Ed25519PublicKey.from_public_bytes(bytes.fromhex(args.pubkey_hex.strip()))
    pub.verify(sig, raw_json)
    print(f"OK: {args.manifest} signature verified.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Phasic Ed25519 update manifest signer")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("keygen", help="Generate a new Ed25519 keypair")

    bm = sub.add_parser("build-manifest", help="Build and sign latest.json + latest.json.sig")
    bm.add_argument("--version", required=True)
    bm.add_argument("--channel", default="standard", choices=["standard", "ai"])
    bm.add_argument("--artifacts-dir", required=True)
    bm.add_argument("--base-url", required=True)
    bm.add_argument("--release-url", default="")
    bm.add_argument("--changelog", default="CHANGELOG.md")
    bm.add_argument("--notes", default="")
    bm.add_argument("--out-dir", required=True)
    bm.add_argument("--manifest-name", default="")
    bm.add_argument("--signing-key-env", default="PHASIC_UPDATE_SIGNING_KEY")
    bm.add_argument("--signing-key-hex", default="")

    vf = sub.add_parser("verify", help="Verify latest.json against latest.json.sig")
    vf.add_argument("--manifest", required=True)
    vf.add_argument("--sig", required=True)
    vf.add_argument("--pubkey-hex", required=True)

    args = ap.parse_args()
    if args.cmd == "keygen":
        return cmd_keygen()
    if args.cmd == "build-manifest":
        return cmd_build_manifest(args)
    if args.cmd == "verify":
        return cmd_verify(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
