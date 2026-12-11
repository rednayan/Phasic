---
title: File layout
description: Where Phasic looks for models, runtimes and assets, and how to relocate them.
---

# File layout

Phasic carries data beside its binary:

```
<application root>/
  models/        the model zoo — one directory per model
  runtime/       the ONNX Runtime shared library
  assets/        fonts, icons, the head mesh
```

## Finding the root

The root is resolved at run time, never baked in at build time — a compile-time path stops
existing the moment the project is moved or the binary is packaged. Resolution order:

1. **`PHASIC_HOME`**, if set and it is a directory. An explicit override
2. **The executable's own directory** and its ancestors, which covers both a packaged build
   sitting beside its `runtime/` and a development build under `target/`
3. **The working directory** and its ancestors, which covers running from inside the tree
4. The build-time manifest directory, as a last resort

A directory counts as the root when it contains `Cargo.toml`, `runtime/` or `models/` —
markers that identify both a source checkout and an unpacked build.

## Model paths and moving the project

Stored paths — recent files, the last model used — are written relative to the root as
`@root/models/…` rather than as absolute paths, so they survive the project being moved or
the application being installed elsewhere. A stale absolute path that once pointed into a
`models/` directory is re-anchored against the current root.

## Per-user data directory

User-installed models, saved dataset profiles, and isolated model-conversion tools live in
the per-user data directory (`~/.local/share/phasic` on Linux,
`~/Library/Application Support/Phasic` on macOS, `%APPDATA%\Phasic\data` on Windows, or
`PHASIC_USER_DIR` when set):

```
<user data dir>/
  models/               models installed via the Model Library (`Models` tab)
  profiles/             saved DatasetProfile JSON files
  scripts/              user Python scripts and auto-generated `phasic.py` / `phasic.pyi`
  embeddings/           cached foundation-model embedding matrices
  updates/              verified downloaded update packages (staged as `*.part-<pid>`)
  update-state.json     daily auto-check toggle, last-checked timestamp, and skipped version
  catalog-cache.json    cached remote Model Library catalog
  catalog-sources.json  configured Model Library catalog URLs
  python-env.json       selected Python / `uv` runner configuration
  script-trust.json     SHA-256 trust records for local Python models
  tools/                managed uv binary (`uv/`), standalone Python (`python/`), `uv` package cache (`uv-cache/`), and Hugging Face conversion cache (`hf-cache/`) — shared by Script pane and Model Library converter, reclaimable via Free conversion tools
```

In-place updates briefly stage a sibling `.phasic-update-*` file (and `.old` backup on Windows / macOS bundles) beside the running executable and remove leftovers automatically on the next startup. See [Updates](updates.md).

Dataset profiles can also live beside a recording or dataset folder as
**`phasic-profile.json`**, where the Inference pane and Batch Cohort Inference discover them
automatically.

## Overriding

| Variable | Effect |
|---|---|
| `PHASIC_HOME` | Sets the application root explicitly |
| `PHASIC_USER_DIR` | Sets the per-user data directory (`models/`, `profiles/`, `tools/`) |
| `ORT_DYLIB_PATH` | Points at a specific ONNX Runtime library, bypassing the search |
