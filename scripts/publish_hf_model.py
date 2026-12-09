#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "huggingface_hub>=0.26,<1.0",
# ]
# ///
"""Publish a permissively licensed ONNX model bundle to Hugging Face Hub and emit/update
Phasic's `catalog.json` (schema v1) with commit-pinned URLs and SHA-256 checksums.

Usage:
  # Validate locally and preview catalog.json (works with plain python3, no HF_TOKEN):
  python3 scripts/publish_hf_model.py ./my_model --license-name MIT --dry-run

  # Upload to Hugging Face Hub and push updated catalog.json (uses HF_TOKEN or `huggingface-cli login`):
  uv run scripts/publish_hf_model.py ./my_model \\
      --org phasicapp --license-name MIT --license-url https://opensource.org/license/mit \\
      --category Sleep --push-catalog

  # Normalize legacy categories in phasicapp/catalog/catalog.json in place:
  uv run scripts/publish_hf_model.py --fix-catalog
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

CATALOG_SCHEMA_VERSION = 1

RESTRICTED_LICENSE_PATTERNS = (
    "by-nc",
    "non-commercial",
    "noncommercial",
    "nc-sa",
    "nc-nd",
    "research only",
    "academic only",
    "proprietary",
)

TASK_CATEGORIES = ("Sleep", "Seizure", "Pathology", "Artifacts", "Erp", "Bci", "Foundation", "Other")

LEGACY_CATEGORY_MAP = {
    "Embedding": "Foundation",
    "Event": "Other",
}


def resolve_hf_token() -> str:
    env_tok = (os.environ.get("HF_TOKEN") or "").strip()
    if env_tok:
        return env_tok
    from huggingface_hub import get_token  # lazy import so --dry-run works with plain python3

    saved = (get_token() or "").strip()
    if saved:
        return saved
    sys.exit(
        'ERROR: No Hugging Face token found. Set HF_TOKEN or run '
        '`uv run --with "huggingface_hub>=0.26,<1.0" huggingface-cli login` first '
        '(or pass --dry-run for local validation).'
    )


def fix_catalog(catalog_repo: str, catalog_out: Path | None, dry_run: bool) -> int:
    token: str | None = None
    if dry_run and catalog_out is not None and catalog_out.is_file():
        cat = json.loads(catalog_out.read_text(encoding="utf-8"))
    else:
        token = resolve_hf_token()
        from huggingface_hub import hf_hub_download

        cached_path = hf_hub_download(
            repo_id=catalog_repo,
            filename="catalog.json",
            repo_type="model",
            token=token,
            force_download=True,
        )
        cat = json.loads(Path(cached_path).read_text(encoding="utf-8"))

    models = cat.get("models")
    if not isinstance(models, list):
        sys.exit("ERROR: catalog.json has no 'models' list")

    changed: list[tuple[str, str, str]] = []
    invalid: list[tuple[str, Any]] = []
    for m in models:
        if not isinstance(m, dict):
            continue
        mid = str(m.get("id", "<unknown>"))
        old_cat = m.get("category")
        if isinstance(old_cat, str) and old_cat in LEGACY_CATEGORY_MAP:
            new_cat = LEGACY_CATEGORY_MAP[old_cat]
            m["category"] = new_cat
            changed.append((mid, old_cat, new_cat))
        if m.get("category") not in TASK_CATEGORIES:
            invalid.append((mid, m.get("category")))

    if invalid:
        sys.exit(
            f"ERROR: catalog.json still has unsupported categories {invalid}; "
            f"expected one of {TASK_CATEGORIES}"
        )

    if changed:
        cat["updated_at"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    catalog_json = json.dumps(cat, indent=2) + "\n"
    if catalog_out is not None:
        catalog_out.parent.mkdir(parents=True, exist_ok=True)
        catalog_out.write_text(catalog_json, encoding="utf-8")

    summary = [(m.get("id"), m.get("category")) for m in models if isinstance(m, dict)]
    if not changed:
        print(f"catalog.json already uses valid categories: {summary}", file=sys.stderr)
        return 0

    for mid, old_cat, new_cat in changed:
        print(f"Remapped {mid}: {old_cat} -> {new_cat}", file=sys.stderr)

    if dry_run:
        if catalog_out is None:
            print(catalog_json, end="")
        return 0

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.upload_file(
        path_or_fileobj=catalog_json.encode("utf-8"),
        path_in_repo="catalog.json",
        repo_id=catalog_repo,
        repo_type="model",
        commit_message="Normalize catalog.json categories",
    )
    print(f"Pushed updated catalog.json to {catalog_repo}: {summary}", file=sys.stderr)
    return 0


def is_safe_relative(rel: str) -> bool:
    if not rel or rel.startswith("/") or "\\" in rel or "\0" in rel:
        return False
    parts = rel.split("/")
    return all(p not in ("", ".", "..") for p in parts)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def check_permissive_license(license_name: str) -> None:
    low = license_name.strip().lower()
    if not low:
        sys.exit(
            "ERROR: --license-name is required (or set _license in manifest.json). "
            "Refusing to publish a model with an unknown licence."
        )
    for pat in RESTRICTED_LICENSE_PATTERNS:
        if pat in low:
            sys.exit(
                f"ERROR: Refusing to publish restricted/non-commercial licence {license_name!r} "
                f"(matched {pat!r}). Non-commercial models must be distributed as local-convert "
                f"recipes in Phasic rather than redistributed ONNX weights."
            )


def extract_graph_files(manifest: dict[str, Any]) -> list[str]:
    graphs: list[str] = []
    stages = manifest.get("stages") or []
    for stage in stages:
        kind = stage.get("kind") if isinstance(stage, dict) else None
        if not isinstance(kind, dict):
            continue
        for variant in ("Windows", "Sequence", "PerGroup"):
            body = kind.get(variant)
            if not isinstance(body, dict):
                continue
            for key in ("graph", "single_channel"):
                g = body.get(key)
                if isinstance(g, dict):
                    f = g.get("file")
                    if isinstance(f, str) and f:
                        graphs.append(f)
    # Deduplicate preserving order
    seen: set[str] = set()
    out: list[str] = []
    for g in graphs:
        if g not in seen:
            seen.add(g)
            out.append(g)
    return out


def extract_modalities(manifest: dict[str, Any]) -> list[str]:
    mods: list[str] = []
    for grp in manifest.get("groups") or []:
        sel = grp.get("select") if isinstance(grp, dict) else None
        if isinstance(sel, dict) and isinstance(sel.get("Kinds"), dict):
            for k in sel["Kinds"].get("kinds") or []:
                if isinstance(k, str) and k not in mods:
                    mods.append(k)
    return mods or ["Eeg"]


def extract_channels_summary(manifest: dict[str, Any]) -> str:
    parts: list[str] = []
    for grp in manifest.get("groups") or []:
        if not isinstance(grp, dict):
            continue
        name = grp.get("name", "ch")
        cnt = grp.get("count")
        parts.append(f"{name} ({cnt} ch)" if cnt is not None else f"{name} (dyn)")
    return " · ".join(parts) or "EEG"


def find_license_file(model_dir: Path) -> Path:
    candidates = [p for p in sorted(model_dir.iterdir()) if p.is_file()]
    for p in candidates:
        if p.name.lower() in ("license", "license.txt", "license.md"):
            return p
    for p in candidates:
        if p.name.upper().startswith("LICENSE"):
            return p
    sys.exit(
        f"ERROR: No root LICENSE* file found in {model_dir}. "
        f"Every published ONNX bundle must include its licence file."
    )


HF_KNOWN_LICENSES = frozenset({
    "mit",
    "apache-2.0",
    "bsd-3-clause",
    "bsd-2-clause",
    "isc",
    "mpl-2.0",
    "unlicense",
    "cc0-1.0",
    "cc-by-4.0",
    "cc-by-sa-4.0",
    "odc-by",
    "zlib",
    "lgpl-3.0",
    "gpl-3.0",
    "agpl-3.0",
})


def build_readme(
    display_name: str,
    model_id: str,
    task: str,
    license_name: str,
    license_url: str,
    attribution: str,
    notes: str,
    license_file_name: str = "LICENSE",
) -> str:
    raw_slug = re.sub(r"[^a-z0-9.-]+", "-", license_name.lower()).strip("-")
    if raw_slug in HF_KNOWN_LICENSES:
        lic_yaml = [f"license: {raw_slug}"]
    else:
        lic_yaml = [
            "license: other",
            f"license_name: {raw_slug or 'custom'}",
            f"license_link: {license_file_name}",
        ]
    lines = [
        "---",
        *lic_yaml,
        "tags:",
        "  - phasic",
        "  - onnx",
        "  - biosignal",
        "  - eeg",
        "---",
        "",
        f"# {display_name}",
        "",
        f"{task}",
        "",
        "## Phasic Model Bundle",
        "",
        f"- **Model ID:** `{model_id}`",
        f"- **Licence:** {license_name}" + (f" ({license_url})" if license_url else ""),
    ]
    if attribution:
        lines.append(f"- **Attribution:** {attribution}")
    if notes:
        lines.extend(["", "## Notes", "", notes])
    lines.extend([
        "",
        "Install directly inside [Phasic](https://github.com/syien/Phasic) via the **Models** tab "
        "(Catalog → Check for online updates).",
        "",
    ])
    return "\n".join(lines)


def merge_catalog(existing: dict[str, Any] | None, entry: dict[str, Any]) -> dict[str, Any]:
    now_iso = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    models: list[dict[str, Any]] = []
    if existing and isinstance(existing.get("models"), list):
        models = [
            m for m in existing["models"]
            if isinstance(m, dict) and str(m.get("id", "")).lower() != entry["id"].lower()
        ]
    models.append(entry)
    models.sort(key=lambda m: str(m.get("id", "")).lower())
    return {
        "schema_version": CATALOG_SCHEMA_VERSION,
        "catalog_name": existing.get("catalog_name", "Phasic Model Catalog") if existing else "Phasic Model Catalog",
        "updated_at": now_iso,
        "models": models,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Publish a Phasic DirectOnnx model bundle to Hugging Face Hub.")
    ap.add_argument(
        "model_dir",
        type=Path,
        nargs="?",
        default=None,
        help="Local directory containing manifest.json, .onnx graphs, and LICENSE",
    )
    ap.add_argument("--org", default="phasicapp", help="Hugging Face organization or username (default: phasicapp)")
    ap.add_argument("--id", dest="model_id", default=None, help="Stable model id (default: folder name)")
    ap.add_argument("--repo", default=None, help="Target HF repo id (default: <org>/<id>)")
    ap.add_argument("--catalog-repo", default=None, help="HF catalog repo id (default: <org>/catalog)")
    ap.add_argument("--category", choices=TASK_CATEGORIES, default="Other", help="Task category")
    ap.add_argument("--task", default=None, help="One-line task summary")
    ap.add_argument("--notes", default="", help="Optional notes shown in the Models tab")
    ap.add_argument("--license-name", default=None, help="Permissive SPDX/licence name (e.g. MIT, Apache-2.0)")
    ap.add_argument("--license-url", default="", help="URL to licence text")
    ap.add_argument("--attribution", default="", help="Author/paper attribution")
    ap.add_argument("--version", default="1.0.0", help="Bundle version string (default: 1.0.0)")
    ap.add_argument("--collection", default=None, help="Optional HF collection slug to attach the repo to")
    ap.add_argument("--catalog-out", type=Path, default=None, help="Path to write/merge catalog.json")
    ap.add_argument("--push-catalog", action="store_true", help="Upload updated catalog.json to --catalog-repo")
    ap.add_argument("--dry-run", action="store_true", help="Validate and emit catalog.json locally without uploading")
    ap.add_argument(
        "--fix-catalog",
        action="store_true",
        help="Normalize legacy categories in catalog.json (Embedding -> Foundation, Event -> Other) and push unless --dry-run",
    )
    args = ap.parse_args()

    if args.fix_catalog:
        return fix_catalog(args.catalog_repo or f"{args.org}/catalog", args.catalog_out, args.dry_run)
    if args.model_dir is None:
        ap.error("model_dir is required unless --fix-catalog is set")

    model_dir: Path = args.model_dir.resolve()
    if not model_dir.is_dir():
        sys.exit(f"ERROR: {model_dir} is not a directory")

    manifest_path = model_dir / "manifest.json"
    if not manifest_path.is_file():
        sys.exit(f"ERROR: {manifest_path} not found")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        sys.exit(f"ERROR: could not parse manifest.json: {exc}")
    if not isinstance(manifest, dict):
        sys.exit("ERROR: manifest.json must be a JSON object")

    model_id = (args.model_id or model_dir.name).strip()
    if not is_safe_relative(model_id) or "/" in model_id:
        sys.exit(f"ERROR: invalid model id {model_id!r}")

    license_name = (args.license_name or manifest.get("_license") or "").strip()
    check_permissive_license(license_name)

    license_file = find_license_file(model_dir)
    graph_files = extract_graph_files(manifest)
    if not graph_files:
        sys.exit("ERROR: manifest.json stages do not reference any .onnx graph files")

    bundle_rel_paths: list[str] = ["manifest.json"]
    for g in graph_files:
        if not is_safe_relative(g):
            sys.exit(f"ERROR: unsafe graph path in manifest.json: {g!r}")
        gp = model_dir / g
        if not gp.is_file():
            sys.exit(f"ERROR: referenced graph file missing: {gp}")
        bundle_rel_paths.append(g)
        sidecar = model_dir / f"{g}.data"
        if sidecar.is_file():
            bundle_rel_paths.append(f"{g}.data")
    bundle_rel_paths.append(license_file.name)

    display_name = str(manifest.get("name") or model_id).strip()
    labels = [str(x) for x in (manifest.get("output") or {}).get("labels") or []]
    task = args.task or (
        f"{len(labels)}-class classification: {', '.join(labels)}" if labels else display_name
    )
    attribution = (args.attribution or manifest.get("_attribution") or "").strip()
    repo_id = args.repo or f"{args.org}/{model_id}"
    catalog_repo = args.catalog_repo or f"{args.org}/catalog"

    readme_path = model_dir / "README.md"
    readme_text = build_readme(
        display_name,
        model_id,
        task,
        license_name,
        args.license_url,
        attribution,
        args.notes,
        license_file_name=license_file.name,
    )

    token: str | None = None
    if args.dry_run:
        commit_oid = "0" * 40
    else:
        token = resolve_hf_token()
        from huggingface_hub import HfApi  # lazy import so --dry-run works with plain python3

        api = HfApi(token=token)
        api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
        created_readme = not readme_path.is_file()
        if created_readme:
            readme_path.write_text(readme_text, encoding="utf-8")
        allow_patterns = list(bundle_rel_paths) + ["README.md"]
        try:
            commit_info = api.upload_folder(
                folder_path=str(model_dir),
                repo_id=repo_id,
                repo_type="model",
                allow_patterns=allow_patterns,
                commit_message=f"Publish {display_name} ({args.version})",
            )
        except Exception:
            if created_readme and readme_path.is_file():
                readme_path.unlink()
            raise
        commit_oid = getattr(commit_info, "oid", None) or "main"
        if args.collection:
            api.add_collection_item(
                collection_slug=args.collection,
                item_id=repo_id,
                item_type="model",
                exists_ok=True,
            )

    files_spec: list[dict[str, Any]] = []
    total_bytes = 0
    for rel in bundle_rel_paths:
        p = model_dir / rel
        sz = p.stat().st_size
        total_bytes += sz
        files_spec.append({
            "path": rel,
            "url": f"https://huggingface.co/{repo_id}/resolve/{commit_oid}/{rel}",
            "mirrors": [],
            "bytes": sz,
            "sha256": sha256_file(p),
        })

    inp = manifest.get("input") or {}
    out = manifest.get("output") or {}
    entry = {
        "id": model_id,
        "display_name": display_name,
        "version": args.version,
        "task": task,
        "category": args.category,
        "specs": {
            "modalities": extract_modalities(manifest),
            "sfreq_hz": float(inp.get("sfreq_hz", 100.0)),
            "window_s": float(inp.get("window_s", 30.0)),
            "span_s": out.get("span_s"),
            "channels_summary": extract_channels_summary(manifest),
            "classes": labels,
            "output_mb": max(1, (total_bytes + 999_999) // 1_000_000),
        },
        "licence": {
            "name": license_name,
            "url": args.license_url,
            "commercial_ok": True,
        },
        "attribution": attribution,
        "notes": args.notes,
        "source_url": f"https://huggingface.co/{repo_id}",
        "source_label": f"huggingface.co/{repo_id}",
        "files": files_spec,
    }

    existing_cat: dict[str, Any] | None = None
    if args.catalog_out and args.catalog_out.is_file():
        existing_cat = json.loads(args.catalog_out.read_text(encoding="utf-8"))
    elif args.push_catalog and not args.dry_run:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import EntryNotFoundError, HfHubHTTPError, RepositoryNotFoundError

        try:
            cached_path = hf_hub_download(
                repo_id=catalog_repo,
                filename="catalog.json",
                repo_type="model",
                token=token,
            )
            existing_cat = json.loads(Path(cached_path).read_text(encoding="utf-8"))
        except (EntryNotFoundError, RepositoryNotFoundError):
            existing_cat = None
        except HfHubHTTPError as exc:
            if getattr(getattr(exc, "response", None), "status_code", None) == 404:
                existing_cat = None
            else:
                sys.exit(
                    f"ERROR: failed to fetch existing catalog.json from {catalog_repo} ({exc}). "
                    f"Aborting to avoid overwriting an existing remote catalog."
                )
        except Exception as exc:
            sys.exit(
                f"ERROR: failed to fetch/parse existing catalog.json from {catalog_repo} ({exc}). "
                f"Aborting to avoid overwriting an existing remote catalog."
            )
    catalog_doc = merge_catalog(existing_cat, entry)
    catalog_json = json.dumps(catalog_doc, indent=2) + "\n"

    if args.catalog_out:
        args.catalog_out.parent.mkdir(parents=True, exist_ok=True)
        args.catalog_out.write_text(catalog_json, encoding="utf-8")
        print(f"Wrote {args.catalog_out}", file=sys.stderr)
    else:
        print(catalog_json, end="")

    if args.push_catalog and not args.dry_run:
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        api.create_repo(repo_id=catalog_repo, repo_type="model", exist_ok=True)
        api.upload_file(
            path_or_fileobj=catalog_json.encode("utf-8"),
            path_in_repo="catalog.json",
            repo_id=catalog_repo,
            repo_type="model",
            commit_message=f"Update catalog.json with {model_id} ({args.version})",
        )
        print(f"Pushed catalog.json to {catalog_repo}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
