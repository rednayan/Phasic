# Bundled ONNX Runtime

Model inference (the `onnx` feature, off by default — build with `--features onnx`) needs the
ONNX Runtime shared library.
The app is built to be **standalone**: it loads the runtime **from beside its own
executable** — no system install, no `pip`, no environment variable.

## Do you need to do anything?

**Windows / macOS — no.** `ort` downloads a prebuilt ONNX Runtime during `cargo build` and
copies it next to the binary, which is the first place the app looks. This directory is
irrelevant there. (First build with the feature needs network.)

**Linux — yes, once:**

```sh
./runtime/fetch.sh                    # matching ONNX Runtime for this OS/arch
ORT_VERSION=1.24.0 ./runtime/fetch.sh # pin a specific version
```

Linux is the exception because `ort`'s prebuilt binary targets **glibc ≥ 2.38**; on an
older glibc (e.g. 2.35) it fails to link with `__isoc23_*` undefined. So the Linux build
uses `ort`'s `load-dynamic` and we supply the library ourselves — `fetch.sh` grabs
Microsoft's official **manylinux** release, whose old glibc baseline runs anywhere modern.
That choice also disables `ort`'s build-time download (`load-dynamic` implies
`ort-sys/disable-linking`, whose build script fetches nothing), which is exactly why the
step is manual *only here*. See the per-target `[dependencies]` in `Cargo.toml`.

Without the library the app still starts and runs normally — only *running a model* fails,
with a clear error at load time.

The `.so`/`.dll`/`.dylib` files are large and **not committed** (see `.gitignore`) — they're
fetched here in dev and bundled by the packaging step for release.

## Version

Pin to the ONNX Runtime the `ort` crate wraps (see `Cargo.toml` — currently the 2.x rc line
wraps ONNX Runtime **1.24**). A mismatch will fail to load with an API-version error.

## How the app finds it (`src/infer/onnx.rs::locate_runtime`)

In order:
1. `ORT_DYLIB_PATH` (explicit override, for a custom install).
2. Beside the executable: `<exe>/`, `<exe>/runtime/`, `<exe>/lib/`, `<exe>/../lib/` — the
   layouts a packaged app (AppImage / installer / `.app`) uses.
3. This vendored `runtime/` dir — so a dev checkout works after `./fetch.sh`.

## Packaging a standalone release

The installer/bundle must place the platform's runtime next to the app binary (or in one of
the bundle layouts above):

- **Linux** — bundle `libonnxruntime.so` beside the binary (or in an AppImage `usr/lib`).
- **Windows** — ship `onnxruntime.dll` next to the `.exe`.
- **macOS** — put `libonnxruntime.dylib` in the `.app`'s `Contents/Frameworks` (or beside
  the binary) — build for both `arm64` and `x86_64`.

Because loading is dynamic and relative to the binary, the same code works on every machine
with no glibc surprises and nothing for the user to install.
