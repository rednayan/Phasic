---
title: Troubleshooting
description: Symptoms with non-obvious causes, and where to look.
---

# Troubleshooting

Collected here are the cases where Phasic's behaviour is correct but its explanation is not
visible — the ones most likely to look like a bug in your data.

## A pane says "Computing…" and never finishes

A load failure is **not** the cause: a recording that failed to load shows `Error: <message>`
in the pane itself. See [how errors are reported](../interface/index.md#how-errors-are-reported).

What remains:

**The computation is genuinely slow.** ICA and whole-recording spectra sample across the
whole file. On a long, high-density recording this takes time.

**The spectrogram is recomputing.** Changing the channel discards the previous grid, so the
pane returns to the busy state each time.

**Bad-channel detection is not running.** It runs only while its section is open in the tools
panel — see below.

If a pane stays busy far longer than the recording's size can explain, and no error appears,
that is worth reporting as a bug rather than waiting.

## A recording failed to load

The pane shows `Error: <message>` in place of its content, and the file's name turns red in
the inspector's **FILES** list. The red name says *which* recording failed; the pane says why.

A supporting sign: the toolbar goes quiet for a failed document. If Export, Undo and **+ View**
have all disappeared while a recording is open, that recording did not load.

## Model inference opens an "AI Models" preview instead of running locally

Local ONNX model inference is an optional feature (`onnx`) and is **off by default**. In a default build, **Run model** / **Models** opens the interactive **AI Models** compatibility preview tab (which checks your recording against Phasic's model catalog without running ONNX Runtime). To run models locally, build with:

```sh
cargo run --release --features onnx
```

On Linux the feature also needs the runtime library once — see
[the ONNX runtime](../installation/onnx-runtime.md).

## An analysis pane asks me to open a plot pane

The **Topomap** and **Spectrum** panes read their data from a plot pane's decoded view rather
than decoding for themselves:

```
No decoded data yet — open this file in a plot pane
```

Open a plot pane for the same recording. This affects the topomap in `Instant µV` mode or any
`Current view` scope, and the spectrum in `Current view` scope. Whole-recording scopes are
unaffected.

## "Zoom in on the plot to compute…"

When the plot is zoomed far out, its cache holds a **min/max envelope** rather than true
samples — enough to draw the shape of the signal, not enough to compute a spectrum from.

Zoom the plot in until it holds real samples.

## A menu item is greyed out: "Needs a scalp-EEG channel"

**Topomap**, **Spectrum** and **ICA** require the recording to contain a channel typed as
scalp EEG.

If your recording does have EEG, its channels may not be **typed** as EEG — check with
**Channel types** in the toolbar, which lets you label them.

Note the inconsistency: the **Spectrogram** pane computes the same quantity as the spectrum
and has no such requirement. On a recording without EEG you can still open a spectrogram.

## The topomap is empty, or says channels have no position

The topomap and ICA maps need **scalp positions**, resolved from a BIDS `electrodes.tsv` or
from channel names matching the standard 10-20 layout.

A recording with non-standard channel names — `Ch1`, `X7`, `sensor-03` — passes the EEG gate
but has nothing to place. Rename the channels to standard labels, or supply positions via a
sidecar.

In the **ICA** pane this failure is silent: components draw as empty circles with no
explanation. A grid of empty circles usually means missing positions, not a failed
decomposition.

## A model refuses to run

The **Contract** module states what is missing, by name. This is deliberate: a model whose
requirements cannot be met is refused rather than silently fed zero-padded channels, which
would produce confident predictions from mostly-silence.

Common fixes right inside `CONTRACT`:

- **Different channel names, types, units, or polarity:** choose a **Dataset Profile** preset
  or click **Fix channels…** to rename, retype, scale, derive virtual bipolar pairs, or drop
  channels ephemerally (and save as a user profile or folder-local `phasic-profile.json`).
- **Missing positioned EEG electrodes:** if the recording has at least 4 positioned
  same-reference EEG donors, click **Spline interpolate** (or **Override 25% cap &
  interpolate** if more than 25% are missing) to synthesize missing electrodes via Perrin
  spherical splines.
- **Provenance conflict:** Phasic refuses contradictory chains (double resampling to a
  different sample rate, conflicting normalization, or feeding CSD/incompatible bipolar data
  to a model that requires monopolar/CAR/bipolar). Revert the conflicting edit or run on the
  raw file and let the model's ephemeral prep handle it.
- **Live stream:** a live recording has no fixed finite span to compile against, so inference
  is unavailable until the session is stopped.

## Model Library (`Models` tab) install fails

The **Models** tab names the step that failed:

- **Getting conversion tools** — no usable `uv`. On Windows install it from
  <https://docs.astral.sh/uv/>; elsewhere check the network, since Phasic downloads it.
- **Downloading from the authors** — the network, a proxy, or GitHub is unreachable. Try again;
  nothing was installed.
- **Verifying files** — a file did not match its pinned hash. The download is deleted so the
  next attempt fetches it fresh. If it fails again, the authors' files have changed and Phasic
  needs an updated recipe.
- **Converting and checking accuracy** — the message includes the converter's last lines. "Did
  not reproduce the original" means the parity check failed and the model was deliberately not
  installed. "Is the disk full?" means a file could not be written: the first install needs
  about 1.4 GB.

On a computer without internet access, convert elsewhere and use **Import converted folder…**.

## Model inference fails with "ONNX Runtime not found"

On Linux the runtime is fetched once:

```sh
./runtime/fetch.sh
```

The error lists every location searched. See [the ONNX runtime](../installation/onnx-runtime.md).

## Undo does not respond to Ctrl+Z

`Ctrl+Z` (macOS `⌘Z`) undoes the last edit. If nothing happens, check these:

- **A text field has focus.** The keys then undo your typing in that field. Click outside the
  field, then press the keys again.
- **No pane is focused.** Undo acts on the document of the focused pane. Click a pane first.
- **There is nothing to undo.** The toolbar Undo button is grey when there is nothing to undo.

See [shortcuts](../interface/shortcuts.md#keyboard).

## Bad-channel detection produces nothing

**Detection runs only while its section is open** in the tools panel. Open
**Processing ▸ Bad channels** and leave it open.

## ASR appears to do nothing

Three possibilities:

- **It has not been calibrated.** ASR learns a covariance model from a clean stretch before
  it can clean anything
- **The recording has no scalp EEG.** ASR is scoped to EEG channels only; everything else
  passes through untouched by design
- **A length mismatch.** Where ASR's output length does not match the source for a channel,
  that channel's raw signal passes through unchanged — silently

## A discontinuous recording will not open

```
discontinuous recordings (EDF+D) are not supported
```

`EDF+D` files carry individual per-record start times. Phasic lays records out contiguously,
which would misplace samples wherever a gap falls, so it refuses rather than produce a
plausible but wrong timeline. Convert the file to a continuous one.

## I cannot save as EDF

**EDF is read-only.** Save as BDF or XDF. See [Export](../formats/export.md).

## Saving lost my per-channel sample rates

**BDF and EDF place every channel on one master grid.** A recording mixing 256 Hz EEG with
1 Hz SpO2 is written uniformly at the master rate.

Export to **XDF**, which preserves each stream's own rate.

## My annotations are missing

If the recording is part of a BIDS dataset, **`events.tsv` replaces the file's own embedded
annotations entirely**. Annotations visible in another tool may legitimately be absent here.
(When saving model results from the Inference pane via **Export ▸ Save beside file
(`_events.tsv`)**, Phasic merges pre-existing embedded annotations before creating or
overwriting the sidecar so they are not dropped.)

If annotations are missing from a file that is *not* part of a BIDS dataset, check that the
recording carries them at all — some tools write events to a separate sidecar rather than
into the file.

## The live view's timing differs from the recorded file

**Live streams are filtered causally; files are filtered zero-phase.** The live view carries
the filter's phase delay; the recorded file does not. The file is the more accurate of the
two.

## Scrolling back in a live session shows a flat line

Only the **most recent 5 minutes** is held in memory. Earlier data is in the spooled file,
not in RAM. Stop the session and reopen the recording to review it.

## "Export session" has disappeared

It requires a **plot** pane of the session to be focused. Focus a spectrum or topomap of the
same session and the control vanishes.

It is also disabled while the session is still recording — stop it first.

## Updates

See [Updates](../installation/updates.md) for the full per-platform update behaviour.

- **The update downloaded a `.deb` instead of installing automatically:** When Phasic is installed under `/usr/bin` (Debian/Ubuntu `.deb`), overwriting the binary directly would desync `dpkg`. Phasic downloads and verifies the `.deb`, then shows a copyable `sudo apt install '<path>'` command and **Open folder**.
- **AppImage or `Phasic.app` cannot replace itself:** If the directory containing `$APPIMAGE` or `Phasic.app` (for example `/Applications` on a non-admin account) is not writable, Phasic downloads and verifies the package and hands it off with **Open folder** (and a copyable `chmod +x && mv` command for AppImages).
- **"Install & Restart" is disabled:** Phasic blocks restarting while a live LSL stream, file export, batch recipe, Python script, model download/conversion, or batch cohort inference job is active. Wait for the listed task to finish; open recordings with unsaved edits require a second confirmation click.
- **Modal says "Developer build" or "Signing key not embedded in this build":** Cargo builds under `target/debug` or `target/release` save verified packages without overwriting the Cargo target binary; custom builds without `EMBEDDED_PUBLIC_KEY_HEX` fail closed rather than accepting unsigned manifests.
- **Windows UAC prompt cancelled during MSI update:** If you cancel the UAC or Windows Installer prompt, `msiexec.exe` exits without upgrading and Phasic does not falsely reopen the old version. Reopen Phasic and retry from **Phasic Updates**.

## Python scripting & `uv`

See [Script pane](../panes/script.md) for the full scripting reference.

- **No Python installed on this machine:** You do not need to install Python, Conda, or a virtualenv manually. In the Script pane, click **`Install uv`** (or **`Install uv & Run`**) to download Phasic's SHA-256-verified `uv` binary (~15 MB) into `<user_dir>/tools/uv/`. On the first script run, `uv` downloads a standalone Python interpreter and any declared `# /// script` packages into `<user_dir>/tools/` automatically (requires internet once; subsequent runs reuse the local cache offline).
- **`ModuleNotFoundError` under `uv run`:** `uv run` executes each script in an isolated environment containing only the packages listed in its `# /// script` `dependencies = [...]` header. Add the missing package to that header so `uv` resolves and caches it automatically, or switch the Python environment picker to an existing venv/conda environment that already has the package installed.
- **Reclaiming disk space:** Managed `uv`, standalone Python, and cached wheels live under `<user_dir>/tools/` and can be removed at any time via **Free conversion tools** in the Model Library (or by deleting `<user_dir>/tools/`). Your saved scripts under `<user_dir>/scripts/` are untouched.
