---
title: Environment variables
description: The variables Phasic reads, and what each overrides.
---

# Environment variables

| Variable | Effect |
|---|---|
| `PHASIC_HOME` | Sets the application root — where `models/`, `runtime/` and `assets/` are found. Must be an existing directory. Overrides all other resolution |
| `PHASIC_USER_DIR` | Sets the per-user data directory, where the **Model Library (`Models` tab)** installs models (`models/`), saved `DatasetProfile` JSONs live (`profiles/`), and conversion tools are cached (`tools/`). Defaults to the platform data directory (`~/.local/share/phasic` on Linux) |
| `ORT_DYLIB_PATH` | Points at a specific ONNX Runtime library, bypassing the search. Fails loudly if the specified file does not exist |
| `ORT_VERSION` | Read by `runtime/fetch.sh` to pin which ONNX Runtime version is downloaded. Not read by the application |

Phasic resolves everything else relative to its own binary, so a packaged build needs no
environment configuration at all. See [File layout](../installation/file-layout.md).

## Build-time variables

| Variable | Effect |
|---|---|
| `RUSTFLAGS` | Standard Cargo behaviour |
| `CARGO_TARGET_DIR` | Standard Cargo behaviour |
