#!/usr/bin/env python3
"""Zero-dependency CLI to mint, list, hash, and revoke Phasic AI Build invite/access codes.

Codes are stored in Cloudflare KV ONLY as SHA-256 hashes (`key:<hex>`), with user metadata
attached so `list` shows every issued user in one call and `revoke` works by code OR `key:<hex>`.

Examples:
  # Mint a new access code for a user and push directly to Cloudflare KV:
  python3 deploy/ai-gate-worker/manage_keys.py generate \
      --label "Dr. Jane Smith (EEG Lab)" --email jane@lab.edu --push

  # List all issued users & key statuses:
  python3 deploy/ai-gate-worker/manage_keys.py list

  # Revoke by plaintext code OR by `key:<sha256>` from `list`:
  python3 deploy/ai-gate-worker/manage_keys.py revoke PHASIC-XXXX-XXXX-XXXX-XXXX --push
  python3 deploy/ai-gate-worker/manage_keys.py revoke key:<sha256> --push
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import secrets
import shlex
import subprocess
import sys
from pathlib import Path

# Unambiguous 32-character alphabet (omits 0/O, 1/I/L) -> 5 bits per char, 100 bits total.
ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
DEFAULT_KV_ID = "89d4f345084548a282e6476b6bff16b6"
WORKER_DIR = Path(__file__).resolve().parent


def mint_code() -> str:
    groups = ["".join(secrets.choice(ALPHABET) for _ in range(4)) for _ in range(4)]
    return "PHASIC-" + "-".join(groups)


def kv_key_for(code_or_key: str) -> str:
    s = code_or_key.strip()
    if s.startswith("key:") and len(s) == 68 and all(c in "0123456789abcdefABCDEF" for c in s[4:]):
        return f"key:{s[4:].lower()}"
    digest = hashlib.sha256(s.encode("utf-8")).hexdigest()
    return f"key:{digest}"


def run_wrangler(cmd: list[str], push: bool) -> int:
    printable = " ".join(shlex.quote(c) for c in cmd)
    if not push:
        print("\nRun this command inside deploy/ai-gate-worker/ to apply in Cloudflare KV:")
        print(f"  {printable}")
        return 0
    print(f"Running: {printable}")
    return subprocess.call(cmd, cwd=str(WORKER_DIR))


def cmd_generate(args: argparse.Namespace) -> int:
    code = mint_code()
    k = kv_key_for(code)
    expires_at = None
    if args.expires:
        dt.datetime.fromisoformat(args.expires.replace("Z", "+00:00"))
        expires_at = args.expires if "T" in args.expires else f"{args.expires}T23:59:59Z"

    record = {
        "label": args.label,
        "email": args.email or "",
        "created_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "expires_at": expires_at,
        "revoked": False,
    }
    val = json.dumps(record, separators=(",", ":"))

    print("Phasic AI Build Access Code")
    print("=" * 44)
    print(f"ACCESS CODE (share once with user): {code}")
    print(f"KEY ID (shown in Worker logs)     : {k[4:16]}")
    print(f"KV KEY (SHA-256 hash only)        : {k}")
    print(f"KV VALUE / METADATA               : {val}")

    kv_id = args.kv_id or DEFAULT_KV_ID
    cmd = ["npx", "wrangler", "kv", "key", "put", "--namespace-id", kv_id, "--metadata", val, k, val]
    return run_wrangler(cmd, args.push)


def cmd_hash(args: argparse.Namespace) -> int:
    print(kv_key_for(args.code))
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    kv_id = args.kv_id or DEFAULT_KV_ID
    cmd = ["npx", "wrangler", "kv", "key", "list", "--namespace-id", kv_id, "--prefix", "key:"]
    out = subprocess.check_output(cmd, cwd=str(WORKER_DIR), text=True)
    entries = json.loads(out)
    if not entries:
        print("No access keys found.")
        return 0
    print(f"{'KEY_ID':<14} {'STATUS':<9} {'LABEL':<28} {'EMAIL':<26} {'EXPIRES':<12} KV_KEY")
    print("-" * 120)
    for e in entries:
        name = str(e.get("name", ""))
        meta = e.get("metadata") or {}
        kid = name[4:16] if name.startswith("key:") else name[:12]
        status = "REVOKED" if meta.get("revoked") else "active"
        label = str(meta.get("label") or "-")[:27]
        email = str(meta.get("email") or "-")[:25]
        exp = str(meta.get("expires_at") or "never")[:10]
        print(f"{kid:<14} {status:<9} {label:<28} {email:<26} {exp:<12} {name}")
    return 0


def cmd_revoke(args: argparse.Namespace) -> int:
    k = kv_key_for(args.code_or_key)
    kv_id = args.kv_id or DEFAULT_KV_ID
    if args.delete:
        cmd = ["npx", "wrangler", "kv", "key", "delete", "--namespace-id", kv_id, k]
    else:
        record = {
            "label": args.reason or "revoked",
            "email": "",
            "revoked": True,
            "revoked_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        val = json.dumps(record, separators=(",", ":"))
        cmd = ["npx", "wrangler", "kv", "key", "put", "--namespace-id", kv_id, "--metadata", val, k, val]
    print(f"KEY ID: {k[4:16]}  KV KEY: {k}")
    return run_wrangler(cmd, args.push)


def main() -> int:
    ap = argparse.ArgumentParser(description="Manage Phasic AI Build Cloudflare KV access codes")
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="Generate a new invite/access code")
    g.add_argument("--label", required=True, help="Human-readable label (e.g. lab or user name)")
    g.add_argument("--email", default="", help="Optional user email for tracking")
    g.add_argument("--expires", default="", help="Optional expiry date (YYYY-MM-DD or ISO-8601)")
    g.add_argument("--kv-id", default=DEFAULT_KV_ID, help="Cloudflare KV namespace ID")
    g.add_argument("--push", action="store_true", help="Execute wrangler kv key put immediately")

    l = sub.add_parser("list", help="List all issued access keys and metadata from Cloudflare KV")
    l.add_argument("--kv-id", default=DEFAULT_KV_ID, help="Cloudflare KV namespace ID")

    h = sub.add_parser("hash", help="Print the KV key (`key:<sha256>`) for an existing code")
    h.add_argument("code")

    r = sub.add_parser("revoke", help="Revoke or delete an existing access code or `key:<sha256>`")
    r.add_argument("code_or_key", help="Plaintext PHASIC-... code or `key:<sha256>` from `list`")
    r.add_argument("--reason", default="", help="Optional note stored on the revoked record")
    r.add_argument("--delete", action="store_true", help="Hard-delete the key instead of marking revoked")
    r.add_argument("--kv-id", default=DEFAULT_KV_ID, help="Cloudflare KV namespace ID")
    r.add_argument("--push", action="store_true", help="Execute wrangler immediately")

    args = ap.parse_args()
    if args.cmd == "generate":
        return cmd_generate(args)
    if args.cmd == "list":
        return cmd_list(args)
    if args.cmd == "hash":
        return cmd_hash(args)
    if args.cmd == "revoke":
        return cmd_revoke(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
