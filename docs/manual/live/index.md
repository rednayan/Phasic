---
title: Live and streaming
description: Ingesting Lab Streaming Layer sources, Live Replay of offline files, sessions, and XDF recording.
---

# Live and streaming

```
Opened by:  LSL or Replay in the toolbar, or "LSL visualizer" on the welcome screen
Requires:   `lsl` feature for LSL ingest (enabled by default); Live Replay needs no feature flag
Applies to: all channel kinds
```

Phasic can ingest live streams over **Lab Streaming Layer** and display them as they arrive,
with the same processing chain a file gets — montage, filters, ASR, spectral views.

**Phasic ingests but does not transmit.** There is no LSL outlet and no closed-loop control;
those were considered and deliberately dropped as out of scope. See [About](../about.md).

The `lsl` feature is **enabled by default** (and included in all prebuilt release binaries).
To build an offline-only viewer with no network sockets, pass `--no-default-features`.

No C library is needed. The transport is a pure-Rust LSL implementation (`labstream`) — an
ordinary dependency with nothing to install or locate. It supports `SHM` / `UDP` / `TCP`,
`resume/1` dropout recovery, `select/1` channel and rate selection, `meta/1` live metadata
and hardware impedance reporting, optional `enc/1` transport encryption, and built-in
`doctor` network diagnostics.

## Sessions

A **session** is several streams captured together onto one clock, recorded into **one XDF
file**.

Sessions grow by **additive join**: connecting a second stream appends it to the running
session rather than starting a rival one. The first stream is the **anchor** — it resolves
the shared marker stream, and its first sample defines time zero for everything.

Each stream gets its own pane, and each keeps its own sample rate. Nothing is resampled to
match anything else.

Use **Link** in a stream's control bar to synchronise pan and zoom across the session's
panes.

## What is kept in memory

Only the **most recent 5 minutes** of each stream is held in RAM. The full recording spools
continuously to disk.

Scrolling back beyond the retained window shows a flat line rather than an error — the data
is in the file, not in memory. To review earlier material, stop the session and reopen the
recording.

This is what makes an indefinitely long session possible: memory use is bounded by the
retention window, not by session length.

## Recording

Live streams are visualized without writing to disk until you click **Record** in the live
control bar. While recording, everything received is spooled continuously to a single XDF
file as it arrives.

**The file is complete at every moment.** There is no finalisation step, so an interrupted
session — a crash, a power loss — leaves a readable recording of everything up to that point.
Streams may start and stop independently while the file continues.

When you click **Stop rec**, Phasic spools any manual annotations added during the live
session into a late-declared **`PhasicMarkers`** stream, prompts for a save location
off-thread, saves the XDF file, and reopens it as an ordinary recording so you move directly
from monitoring to analysis.

See [XDF](../formats/xdf.md#recording-xdf) for what the written file contains — in particular
that Phasic deliberately writes no clock-offset chunks, because its inputs are already
corrected as they arrive.

## Connect live stream browser

Clicking **LSL** scans the network off-thread (`Escape` dismisses the modal) and groups
discovered sources deterministically into **Signal streams** (sorted alphabetically, showing
adaptive rate and `source_id`; a sole available signal stream is selected automatically so
**Connect 1 stream** works in one click) and **Marker streams** (attached automatically to
the session). Connecting automatically enables the causal viewing filter whenever any channel
is EEG. Clicking anywhere on a stream card toggles its selection, and streams already active
in a live session show a **Connected** badge to prevent duplicates. When no LSL streams are
found and an offline recording is open, the empty state offers a direct **Replay** shortcut.

## Encrypted streams (`enc/1`)

Under the collapsible **Security (enc/1)** disclosure in the **Connect live stream** browser,
you can configure optional `labstream` `enc/1` transport encryption:

- **Off** *(default)* — standard unencrypted LSL connections.
- **Prefer** — encrypts when the outlet supports `enc/1`, otherwise connects unencrypted.
- **Require** — refuses unencrypted outlets.

Enter a **pre-shared key** (masked field) when connecting to outlets configured with a PSK.

## Live processing

A live stream is a signal source like any other, so the ordinary processing chain applies —
montage, filters, envelopes, spectral views.

Two differences from a file:

**Filters run causally (gap-safe).** A single forward pass, introducing the filter's phase
delay, because the backward pass of zero-phase filtering needs samples that have not arrived.
Across dropped-packet gaps, the live sweep holds each channel's last valid sample into the
filter state (while keeping gap bins marked invalid) so DC offsets never ring across gaps.
See [Filters](../processing/filters.md#zero-phase-on-a-file-causal-on-a-live-stream).

**ASR must be calibrated first.** It defaults to **`20.0 σ`**, learns a covariance model from
a clean stretch (`(rec ≥15s)` guidance), caches up to `120 s` of trailing reference data so
cutoff and Euclidean/`rASR` hot-swaps survive after the 5-minute ring rolls over, and
invalidates on bad-channel edits. Live spectrum and Band topomaps sync with the active
decode source, viewing filter, and channel-preserving montage.

**Live BCI mode.** Any live LSL stream or Live Replay carrying scalp EEG can open the
[BCI pane](../panes/bci.md) directly from the **`BCI`** button in the live bar for real-time
`ecHT` phase tracking and online Riemannian calibration and decoding.

## Monitoring what you are receiving

The live control bar reports connection health, electrode quality, and view controls:

| Readout / Control | Meaning |
|---|---|
| **● LIVE** | Solid red indicator and elapsed duration (`H:MM:SS` for `≥ 1 hr`; total sample count on hover) |
| **Stream** | Measured delivered (`n − lost`) rate, transport (`SHM`/`UDP`/`TCP`), `ENC`, `{N} lost` / `{N} recovered`, and link health (**warned** if rate drifts > 10% or samples drop) |
| **Electrodes** | Passive signal quality scoped to **scalp EEG** (Hann-windowed Goertzel excluding packet gaps, preventing false ECG mains-hum flags; `meta/1` hardware impedance on hover) |
| **Meta (N)** | Shown when in-band `meta/1` metadata is present |
| **`↔ {W} s` / `☰ {N} ch`** | Time window width (`1–60 s`, default `6 s`) and visible channels per page (`8 / 16 / 32 / All` up to 64) |
| **Filter / Trail / Fit / Auto / ASR / BCI** | Causal viewing filter, phosphor persistence, scaling, online ASR/rASR, and split BCI Studio |
| **Reset view** | Shown only when drifted from the default live follow/window/scale |
| **Record / Stop rec** | Start or finalize XDF capture; **Disconnect** ends the stream |

A measured rate drifting from nominal usually means the source is struggling, and is the
earliest warning available.

## Audio monitoring

A stream carrying audio can be played through the speakers while it is plotted, with a level
meter, clip indicator and volume control.

This needs the **`audio`** feature, which links the system audio library at build time — the
one optional feature with a build-time system dependency. Without it, the audio controls are
absent.

Playback stays a fixed latency behind the write head and resamples to the sound card's rate.
It is best-effort throughout: any problem produces silence rather than a stall.

## Live Replay

You do not need live hardware or an external LSL sender to test a real-time processing or BCI
pipeline. With any offline recording open, click **Replay** beside **LSL** in the toolbar to
stream that file back through Phasic's real-time engine.

### How it works

- **Separate live document:** Live Replay opens a new live document backed by the same
  streaming `LiveRing` / `LiveSource` pipeline as an LSL stream. Your original offline file,
  its undo stack, and its edits remain completely untouched.
- **Raw samples + causal edit carryover:** The replay worker streams the original file's raw
  samples in ~20 ms chunks (closing the LSL browser modal if open). Compatible causal edits
  currently active on the offline document — **filters + `filter_scope`**, **montage / CSD**,
  **bad-channel interpolation**, **channel types**, **channel selection**, and **ASR /
  rASR** — are carried over automatically, with filters running causally (single forward
  pass). Offline-only acausal stages (**ZapLine-plus**, **ICA**, and **crops**) are
  intentionally omitted so replay reflects an authentic real-time pipeline.
- **Timed event markers:** Annotations from the offline file are emitted on the live clock as
  playback reaches each marker's onset (and re-emitted on subsequent loops), automatically
  feeding live BCI calibration windows.
- **Automatic BCI split:** When the replayed file contains scalp EEG, Phasic automatically
  opens a split [BCI pane](../panes/bci.md) beside the live plot so you can immediately watch
  `ecHT` phase tracking or live Riemannian calibration and decoding.

### Replay transport bar

| Control | Function |
|---|---|
| **Play / Pause** | Pause or resume sample streaming without losing state |
| **Speed** | Stream at `0.25×`, `0.5×`, `1×`, `2×`, or `4×` real-time |
| **Loop** | Wrap back to the start of the recording at EOF (re-emitting markers) |
| **Seek** | Scrub directly to any timestamp (`cur / total`, formatted `M:SS` or `H:MM:SS` for long files) |
| **`rASR`** | Hot-swap Euclidean ASR and Riemannian `rASR` live |
| **`BCI`** | Open or focus the split BCI Studio pane |
| **Stop replay** | End the replay worker and freeze the live buffer |

## Testing without hardware

`scripts/mock_lsl_stream.py` emits synthetic EEG and marker streams, so the live path can be
exercised with no device.

It is built for testing ASR specifically: the first 60 seconds are kept clean so ASR can
calibrate on an uncontaminated baseline, after which it injects the artifacts ASR is meant to
remove — frontal eye-blinks, lateral EMG bursts and single-channel electrode pops.
