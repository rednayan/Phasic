# Test fixtures (`gen_fixtures`)

Synthetic recordings that exercise every corner of the app. They're **deterministic**
(no RNG), so re-running produces byte-identical files.

```sh
cargo run --example gen_fixtures -- list                 # list all fixtures
cargo run --example gen_fixtures -- all [dir]            # generate all (default ./fixtures)
cargo run --example gen_fixtures -- <name> [dir]         # generate one (default cwd)
cargo run --example gen_fixtures -- verify [dir]         # open them all through the app's readers
```

Then open a file in the app: `cargo run --release` → **Open File…** → pick the fixture.

`verify` is a self-test: it opens every generated file through the app's own BDF/EDF/XDF
readers and prints the channel count, rate, and inferred `ChannelKind`s — a quick check
that a fixture loads and types correctly before you eyeball it in the GUI.

Most fixtures are **BDF** (written through the app's own `io::writer`, so they round-trip
exactly). `psg-no-eeg` is a hand-written **EDF** (it needs heterogeneous per-channel rates
the uniform writer can't express), and `xdf-multistream` uses the app's XDF spooler.

> Signals are *plausible*, not physiological ground truth — enough to make each feature do
> something visible and correct.

---

## Core formats

### `eeg-standard` — the canonical file
- **Contains:** 19-channel 10-20 montage, 256 Hz, 60 s. Broadband EEG background + posterior
  alpha (strong at O1/O2/P*) + frontal eye-blinks (Fp1/Fp2).
- **On open:** one µV plot, all channels in the `signal` group, `50 µV/div`-ish scale.
- **Test:** the EEG happy path — **Montage** (CAR / bipolar), **Bad channels**, **Filters**,
  and every analysis in **+ View**: **Topomap** (posterior alpha hot at the back),
  **Spectrum** (10 Hz peak), **Spectrogram**, **ICA**.

### `eeg-hd` — high-density (BDF i24)
- **Contains:** 64-channel 10-10 layout, 512 Hz, 30 s. Written as 24-bit BDF (BioSemi).
- **On open:** 64 rows (channel scrollbar), dense topomap coverage.
- **Test:** the **i24 decode** path, **topomap** interpolation with many electrodes, channel
  scrolling, and rendering perf at high channel count.

### `eeg-events` — annotations (EDF+/BDF+)
- **Contains:** 19-ch EEG, 256 Hz, 240 s, with **sleep-stage annotations** every 30 s
  (W / N1 / N2 / N3 / REM); spindles on the central channels during N2.
- **On open:** annotation markers along the time axis.
- **Test:** annotation **display + editing**, jumping between markers, and the **ERP** pane
  (it needs an event to average on).

### `xdf-multistream` — the LSL-native format
- **Contains:** three streams on one session clock — 8-ch **EEG** @ 256 Hz, 6-axis **IMU**
  (accel + gyro) @ 52 Hz, and a **marker** stream (an event every 5 s). 30 s.
- **On open:** the XDF stream picker, then linked per-stream views sharing the session clock.
- **Test:** multi-stream loading, heterogeneous rates *across* streams, marker alignment,
  and **session export**.

### `bids-dataset` — a BIDS folder
- **Contains:** `bids-dataset/sub-01/eeg/` with a BDF recording plus `_channels.tsv`,
  `_events.tsv`, `_eeg.json`, and a top-level `dataset_description.json`.
- **On open:** point the app at the folder (or the `.bdf`); channel types/units come from the
  sidecar, events from `_events.tsv`.
- **Test:** BIDS browsing + **sidecar enrichment** (types, reference, line frequency).

---

## Modality coverage

### `psg-no-eeg` — polysomnography, no EEG (EDF, heterogeneous rates)
- **Contains:** ECG (256 Hz, mV) + Airflow/Thorax/Abdomen/Snore (32 Hz, a.u.) + SpO2/Position/
  Body Temp (1 Hz, %/·/°C). **No EEG at all.** 120 s.
- **On open:** loads first-class (no EEG-shaped error); channels split into per-modality groups,
  each with its **own unit and scale** (≈ 2 mV, 20 %, 0.5 °C/div). Master grid 256 Hz.
- **Test:** the **modality-agnostic litmus** — heterogeneous-rate load (Phase 1), per-modality
  display (Phase 6), and that **Topomap / Spectrum / ICA are disabled** (no scalp EEG). Also the
  **negative case for model inference**: a sleep-staging contract requiring brain signal must
  refuse this file by name, never pad it into a tensor of zeros.

### `psg-full` — complete clinical PSG montage (EDF, heterogeneous rates)
- **Contains:** 4× EEG + 2× EOG (256 Hz, µV, with alpha/spindles/blinks) + 2× EMG (chin, leg) +
  ECG (mV) + Airflow/Thorax/Abdomen/Snore (32 Hz) + SpO2/Position (1 Hz). **10 min** — two full
  SleepFM 5-minute windows. Channel names use the real `EEG C3-M2` convention.
- **On open:** every modality group present; EEG-only panes enabled. Master grid 256 Hz.
- **Test:** the **model-inference positive case** — the SleepFM contract compiles against it
  (all four groups BAS/RESP/EKG/EMG populate, tensor `[2, 23, 60, 640]` at 128 Hz), and
  **name-based** channel selection resolves `C3` against the decorated `EEG C3-M2` label.
  Pairs with `psg-no-eeg`, which the same contract must *refuse*.

### `mixed-clinical` — EEG + everything
- **Contains:** 6× EEG + 2× EOG + ECG + 2× EMG + 2× respiration, 256 Hz, 60 s.
- **On open:** EEG-only panes are **enabled** (there *is* EEG), grouped display for the rest.
- **Test:** **modality-scoped ops** — a **CAR montage** must reference only the EEG channels
  (ECG/EOG left alone), and **ICA/ASR** fit only the electrophys set. The EOG blinks and ECG
  give ICA real artifact components to reject.

### `imu-motion` — accelerometer / gyroscope / magnetometer / orientation
- **Contains:** accel xyz (g) + gyro xyz (dps) + mag xyz (µT) + fused quaternion wxyz, 104 Hz.
- **On open:** four groups on independent scales, **per-axis R/G/B colouring**, the quaternion
  group **pinned to ±1** (not auto-ranged).
- **Test:** multi-group display, axis colouring, orientation pinning; EEG panes **disabled**.

### `units-zoo` — one channel per unit
- **Contains:** channels in **µV, mV, V, %, °C, g, dps**, 100 Hz, 60 s.
- **On open:** each on its own group/scale in its real unit.
- **Test:** the per-modality **unit read-out** — every scale should be physically sane
  (`2 mV/div`, not `2000 mV/div`), the bug the µV-space fix addressed.

---

## Signal content for the analyses

### `rhythms` — spectral changes over time
- **Contains:** 4 posterior channels; **eyes-closed alpha** for 0–30 s, then **eyes-open**
  (alpha suppressed) 30–60 s, with sleep spindles. Annotated at the transition.
- **Test:** **Spectrum** (sharp 10 Hz peak that drops when eyes open) and **Spectrogram**
  (alpha band appearing/vanishing at 30 s).

### `erp-paradigm` — event-related potentials
- **Contains:** 8 EEG channels, ~100 stimulus events (1/s), a **P300-like evoked bump** peaking
  parietally (Pz). Events annotated `target`/`standard`.
- **Test:** the **ERP** pane — average epochs on the event; expect a positive deflection ~300 ms
  post-stimulus, largest at Pz.

### `artifacts` — everything a filter/ICA should catch
- **Contains:** eye-blinks, muscle (EMG) bursts, **50 Hz line noise**, and periodic **electrode
  pops**, over 8 EEG channels.
- **Test:** **Filters** (a 50 Hz notch removes the hum; high-pass tames drift), **ASR** (bursts
  cleaned), **ICA** (a blink component and a line-noise component to reject).

### `bad-channels` — detection + interpolation
- **Contains:** 19-ch EEG with three planted bad channels — one **flat/dead** (F3), one
  **railed/clipping** (T7), one **very noisy** (T8) — among good electrodes.
- **Test:** **Bad channels** — auto-detect should flag those three; spherical-spline
  **interpolation** reconstructs them from their neighbours.

---

## Edge cases / robustness

### `nonstandard-names`
- **Contains:** cryptic labels (`Ch1`, `X7`, `node_a`, `sensor-03`, …) that match no 10-20
  position, 256 Hz.
- **Test:** inference fallback (µV ⇒ EEG) and that **Topomap** degrades gracefully when a
  channel has no scalp position.

### `resample-rates`
- **Contains:** the *same* 10 Hz-alpha signal captured at **250 / 500 / 1000 Hz**
  (`resample-250hz.bdf`, …).
- **Test:** the **Preprocess ▸ Resample** step (e.g. 250 → 128) and export; the alpha peak must
  survive the rate change.

### `degenerate`
- **Contains:** three tiny edge-case files — `degenerate-single-channel.bdf` (1 ch),
  `degenerate-flat.bdf` (a zero-variance channel beside a normal one), `degenerate-short.bdf`
  (a single 1-second record).
- **Test:** load robustness — no crashes, no `±inf`, empty/degenerate analyses handled.

### `large-long`
- **Contains:** 64-ch @ 512 Hz, **10 minutes** (~150 MB). Bump `MINUTES` in the source for a
  full hour.
- **Test:** **async decode** (big windows decode off-thread while the overview shows), overview
  build time, scroll/zoom perf, and the profiler HUD (`cargo run --features dev-profiler`, F12).
