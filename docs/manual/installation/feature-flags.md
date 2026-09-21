---
title: Feature flags
description: The optional Cargo features, what each one adds, and what it costs to enable.
---

# Feature flags

Several capabilities are optional at compile time. A build without a feature does not
contain the code for it, and the corresponding controls do not appear in the interface.

Every page in this manual names the flag its feature needs in the **Requires** line of its
reference block.

| Flag | Default | Adds | Cost of enabling |
|------|---------|------|------------------|
| `onnx` | **on** | Model inference — loading ONNX graphs and scoring recordings | Pulls the `ort` crate. On Linux also needs a [runtime library fetched once](onnx-runtime.md) |
| `lsl` | off | Live stream ingest over Lab Streaming Layer | Pulls `labstream`, a pure-Rust LSL stack. Opens UDP multicast and TCP sockets at run time |
| `audio` | off | Playback of an incoming audio stream through the speakers | Pulls `cpal`, which **links the system audio library at build time** — ALSA on Linux, CoreAudio or WASAPI elsewhere |
| `dev-profiler` | off | A developer performance overlay, toggled with **F12**, with allocation counters | Installs a counting global allocator. Not intended for normal use |

## Enabling features

```sh
cargo run --features lsl                 # live streaming
cargo run --features lsl,audio           # live streaming with audio monitoring
cargo run --features dev-profiler        # performance overlay
cargo build --no-default-features        # no inference; a completely ort-free binary
```

## Why these are optional

Each flag adds something a plain file viewer has no business carrying. `lsl` opens network
sockets. `audio` links a system library and is the only flag that introduces a build-time
system dependency. `dev-profiler` replaces the allocator. Leaving them off keeps a default
build self-contained and quiet.

`onnx` is the exception and is **on by default**: the runtime is loaded dynamically rather
than linked, so the feature costs no build-time system dependency, and a missing runtime is
reported clearly when a model is loaded rather than breaking the build. Without it the
inference pane would have no way to run anything, making the feature invisible in a normal
build.

## Testing with features off

The pure layers behind each flag compile and test without it. Only the transport or runtime
boundary is gated — the LSL ring buffer, the inference manifest and tensorizer, and their
tests build either way. `cargo test` therefore covers those layers regardless of which
features are enabled.
