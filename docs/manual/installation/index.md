---
title: Installation
description: Platforms, requirements, and the shortest path to a running build.
---

# Installation

## Prebuilt releases

Download the latest release from [GitHub Releases](https://github.com/rednayan/Phasic/releases/latest) (all builds include pure-Rust LSL live streaming by default):

| Platform | Package | Notes |
|---|---|---|
| **Windows (x86_64)** | `phasic-windows-x86_64.msi` *(installer)* or `phasic-windows-x86_64.zip` *(portable)* | The `.msi` installs to `Program Files\Phasic`, adds a Start Menu shortcut, and registers `.bdf`, `.edf`, `.xdf`, and `.vhdr` file associations. |
| **macOS (Apple Silicon)** | `phasic-macos-aarch64.dmg` *(app bundle)* or `phasic-macos-aarch64.tar.gz` *(CLI binary)* | Open the `.dmg` and drag **Phasic.app** to **Applications**. *(Unsigned build: on first launch, right-click → Open or allow in System Settings → Privacy & Security.)* Releases also include `phasic-macos-aarch64-app.tar.gz` for in-app bundle updates. |
| **Linux (x86_64)** | `phasic-linux-x86_64.deb` *(Debian/Ubuntu)*, `phasic-linux-x86_64.AppImage` *(universal)*, or `phasic-linux-x86_64.tar.gz` *(tarball)* | Install the `.deb` with `sudo apt install ./phasic-linux-x86_64.deb` (adds app launcher entry, icon, and `.bdf`/`.edf`/`.xdf`/`.vhdr` MIME associations), or `chmod +x phasic-linux-x86_64.AppImage && ./phasic-linux-x86_64.AppImage`. |

Verify downloads against the accompanying `SHA256SUMS.txt`. Official builds also include signed in-app live updates (`latest.json` + Ed25519 `latest.json.sig` + SHA-256 package verification) — see [Updates](updates.md).

## Building from source

Phasic can also be built from source with Cargo. A default build needs **no system packages, no C++
toolchain, no CMake and no network access beyond crates.io** — `git clone` followed by
`cargo build` is the whole procedure.

```sh
git clone https://github.com/rednayan/Phasic.git && cd Phasic
cargo run --release
```

A cold build of the default feature set takes a few minutes and compiles roughly 570 crates.

## Requirements

| | |
|---|---|
| **Rust** | 1.88 or newer (declared as `rust-version`; `rustup update` if older) |
| **GPU** | `wgpu`-compatible GPU — Vulkan on Linux, DirectX 12 / Vulkan on Windows, Metal on macOS |
| **Display** | Windowed desktop (X11 or Wayland on Linux; native windowing on Windows and macOS) |

On Linux, the binary loads the system's windowing libraries dynamically at run time —
`libX11`, `libxkbcommon`, `libwayland-client`, and `libEGL`. These are present on any normal
desktop installation but absent from a minimal container image.

None of them are needed to *build*: the windowing dependencies are `dlopen`-based, so no
development headers are required.

## Platform support

| Platform | Status |
|---|---|
| **Linux (x86_64)** | Primary development and test platform; full CI checks, test suite, `.deb`, `.AppImage`, and `.tar.gz` built on every release |
| **Windows (x86_64)** | Built and packaged in CI (`.msi` and `.zip`) on every tagged release (`--features onnx` builds fetch ONNX Runtime at build time) |
| **macOS (Apple Silicon)** | Built and packaged in CI (`.dmg` and `.tar.gz`) on every tagged release (`--features onnx` builds fetch ONNX Runtime at build time) |

Interactive testing is primarily conducted on Linux; reports from Windows and macOS users are
always welcome.

## Next steps

- [Updates](updates.md) — signed in-app live updates, security verification, and opting out
- [Building from source](building.md) — profiles, tests, the workspace layout
- [Feature flags](feature-flags.md) — what the optional features add, and what they cost
- [The ONNX runtime](onnx-runtime.md) — required once on Linux for model inference
- [Sample data](sample-data.md) — generate recordings to open without supplying your own
- [File layout](file-layout.md) — where Phasic looks for models, runtimes and assets
- [Releasing & Signing](releasing.md) — maintainer runbook for cutting signed releases
