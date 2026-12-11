---
title: Environment variables
description: The variables Phasic reads, and what each overrides.
---

# Environment variables

| Variable | Effect |
|---|---|
| `PHASIC_HOME` | Sets the application root — where `models/`, `runtime/` and `assets/` are found. Must be an existing directory. Overrides all other resolution |
| `PHASIC_USER_DIR` | Sets the per-user data directory, where the **Model Library (`Models` tab)** installs models (`models/`), caches remote catalogs (`catalog-cache.json`, `catalog-sources.json`), stores saved `DatasetProfile` JSONs (`profiles/`), caches extracted embeddings (`embeddings/`), keeps user Python scripts & stubs (`scripts/`, `python-env.json`, `script-trust.json`), stores updater preferences & verified downloads (`update-state.json`, `updates/`), and stores managed `uv` / standalone Python / conversion caches (`tools/`). Defaults to the platform data directory (`~/.local/share/phasic` on Linux) |
| `PHASIC_NO_UPDATE_CHECK` | Set to `1` (or `true`) to disable automatic daily startup update checks without changing the UI setting |
| `PHASIC_CATALOG_URL` | Overrides the default remote `catalog.json` URL (`https://huggingface.co/phasicapp/catalog/resolve/main/catalog.json`) used by the **Model Library** |
| `ORT_DYLIB_PATH` | Points at a specific ONNX Runtime library, bypassing the search. Fails loudly if the specified file does not exist |
| `ORT_VERSION` | Read by `runtime/fetch.sh` to pin which ONNX Runtime version is downloaded. Not read by the application |
| `PHASIC_REQUEST` / `PHASIC_SERVE` | Set automatically by Phasic's out-of-process Python runner (`phasic-script/v1`) when invoking scripts or persistent `phasic.serve` model workers |
| `UV_CACHE_DIR` / `UV_PYTHON_INSTALL_DIR` / `UV_PYTHON_DOWNLOADS` | When running scripts via `uv run`, Phasic defaults these to `<user_dir>/tools/uv-cache`, `<user_dir>/tools/python`, and `automatic` if unset (so scripts work without a pre-installed Python). Any value already set in your environment is honoured |

Phasic resolves everything else relative to its own binary, so a packaged build needs no
environment configuration at all. See [File layout](../installation/file-layout.md).

## Build-time variables

| Variable | Effect |
|---|---|
| `RUSTFLAGS` | Standard Cargo behaviour |
| `CARGO_TARGET_DIR` | Standard Cargo behaviour |

## Debug & test-only variables

The following variables are compiled **only** in debug and test builds (`cfg(any(test, debug_assertions))`) and are ignored in `--release` binaries so official releases cannot be redirected or given an untrusted public key:

| Variable | Effect |
|---|---|
| `PHASIC_UPDATE_URL` | Overrides the update manifest URL (allows `http://127.0.0.1:` / `http://[::1]:` loopback servers for local updater testing). See [Releasing & Signing](../installation/releasing.md#testing-the-updater-locally) |
| `PHASIC_UPDATE_PUBKEY` | Overrides the 64-hex Ed25519 public key used to verify `latest.json.sig` against a local test keypair. See [Updates](../installation/updates.md) |
