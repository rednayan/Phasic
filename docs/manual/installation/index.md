---
title: Installation
description: Platforms, requirements, and the shortest path to a running build.
---

# Installation

Phasic is built from source with Cargo. A default build needs **no system packages, no C++
toolchain, no CMake and no network access beyond crates.io** — `git clone` followed by
`cargo build` is the whole procedure.

```sh
git clone <repository-url> && cd phasic
cargo run --release
```

A cold build of the default feature set takes a few minutes and compiles roughly 570 crates.

## Requirements

| | |
|---|---|
| **Rust** | 1.88 or newer (declared as `rust-version`; `rustup update` if older) |
| **GPU** | Vulkan-capable. Phasic renders traces and the 3D head through `wgpu` |
| **Display** | X11 or Wayland. Phasic is a windowed application and does not run headless |

At run time the binary loads the system's windowing libraries dynamically — `libX11`,
`libxkbcommon`, `libwayland-client` and `libEGL`. These are present on any normal desktop
installation but absent from a minimal container image.

None of them are needed to *build*: the windowing dependencies are `dlopen`-based, so no
development headers are required.

## Platform support

| Platform | Status |
|---|---|
| **Linux** | Developed and tested here. The full test suite runs on it |
| **Windows** | Expected to build; **not yet verified**. The ONNX runtime is fetched during the build, so the first build needs network access |
| **macOS** | Expected to build; **not yet verified**. Same build-time runtime fetch as Windows |

Windows and macOS have no known blocker — the dependency tree is portable and the
platform-specific paths are written and reviewed — but nobody has yet run a build on either,
so treat them as untested rather than supported. Reports are welcome.

## Next steps

- [Building from source](building.md) — profiles, tests, the workspace layout
- [Feature flags](feature-flags.md) — what the optional features add, and what they cost
- [The ONNX runtime](onnx-runtime.md) — required once on Linux for model inference
- [Sample data](sample-data.md) — generate recordings to open without supplying your own
- [File layout](file-layout.md) — where Phasic looks for models, runtimes and assets
