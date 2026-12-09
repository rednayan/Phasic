---
title: The ONNX runtime
description: Installing the shared library that model inference loads, and how Phasic finds it.
---

# The ONNX runtime

Model inference needs the ONNX Runtime shared library. Phasic loads it **from beside its own
executable** rather than from a system installation, so a packaged build is self-contained:
no system install, no `pip`, no environment variable.

**This page applies only to a build with the `onnx` feature**, which is off by default. A
plain `cargo run` contains no inference and never looks for the runtime.

Whether you have to do anything depends on the platform.

## Linux — once

```sh
./runtime/fetch.sh                       # matching runtime for this OS and architecture (SHA-256 verified)
ORT_VERSION=1.24.3 ./runtime/fetch.sh    # or pin a specific version
```

Linux needs this step because the `ort` crate's prebuilt binary targets **glibc 2.38 or
newer**; on an older system it fails to link. Phasic therefore loads the library
dynamically and supplies its own — `fetch.sh` downloads Microsoft's official *manylinux*
build, whose older glibc baseline runs on any modern distribution.

Loading dynamically also disables the crate's build-time download, which is why this step is
manual on Linux and nowhere else.

## Windows and macOS — nothing

The runtime is downloaded and linked at build time by `ort` during `cargo build`, so no
external shared library lookup happens at run time. The first build with the `onnx` feature
needs network access.

## Without the runtime

Phasic starts and runs normally. Everything except model inference works. Loading a model
fails immediately with an error naming every location that was searched:

```
ONNX Runtime (libonnxruntime.so) not found, so no model can be loaded.  Looked in:
  …/target/release/libonnxruntime.so
  …/target/release/runtime/libonnxruntime.so
  …/target/release/lib/libonnxruntime.so
  …/target/lib/libonnxruntime.so
  …/runtime/libonnxruntime.so
Install it once with `./runtime/fetch.sh`, or point ORT_DYLIB_PATH at a copy.
```

## How Phasic finds it

In order:

1. `ORT_DYLIB_PATH`, if set — an explicit override for a custom install (fails loudly if the path does not exist)
2. Beside the executable: `<exe>/`, `<exe>/runtime/`, `<exe>/lib/`, `<exe>/../`, `<exe>/../lib/`, `<exe>/../Frameworks/` — the layouts a packaged application uses
3. The `runtime/` directory under the application root, so a source checkout works after `fetch.sh`

Because the search is relative to the binary, the same build works on any machine with
nothing for the user to install.

## Hardware acceleration (GPU) & F16

Both the **Inference pane** and **Batch Inference pane** expose **Device** (`Auto` / `CPU` /
`GPU`) and **Threads** selectors (persisted in `<user_dir>/infer-runtime.json`):

| Platform | GPU execution provider |
|---|---|
| **macOS (Apple Silicon)** | CoreML |
| **Windows** | DirectML |
| **Linux** | CUDA *(requires a CUDA-enabled `libonnxruntime.so` and NVIDIA driver)* |

When `Auto` or `GPU` cannot initialize the hardware provider on your machine, Phasic
automatically falls back to CPU execution and displays a concise amber notice explaining why.
Both **`F32`** and half-precision **`F16`** ONNX graphs are supported natively.

## Version

The runtime must match the version the `ort` crate wraps — currently ONNX Runtime **1.24**.
A mismatch fails to load with an API-version error.

## Packaging

A distributable build must place the platform's runtime beside the application binary, or in
one of the bundle layouts above:

| Platform | Placement |
|---|---|
| Linux | `libonnxruntime.so` beside the binary, or in an AppImage `usr/lib` |
| Windows | `onnxruntime.dll` next to the `.exe` |
| macOS | `libonnxruntime.dylib` in the bundle's `Contents/Frameworks`, or beside the binary |

The library files are large and are not committed to the repository.
