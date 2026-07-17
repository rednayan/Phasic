#!/usr/bin/env python3
"""Verify a g-signals XDF recording against the reference readers (pyxdf, optionally MNE).

g-signals has its own XDF reader, and its writer is tested against it — but a reader and a
writer of the same codebase can agree with each other and both be wrong about the format.
This checks the recording against *pyxdf*, the reference implementation the rest of the
ecosystem uses, so "it round-trips" becomes "LabRecorder-compatible tooling reads it".

With no argument it verifies the newest g-signals live spool (`/tmp/gsig_live_*.xdf`), which
is what a session records to, so the whole loop is:

    # 1. start the mock streams
    /tmp/lslenv/bin/python scripts/mock_lsl_stream.py
    # 2. in g-signals (built with `cargo run --features lsl`):
    #    broadcast icon -> Refresh -> check MockEEG + MockAudio -> "Connect 2 streams"
    #    let it run, fire some markers, then Stop
    # 3. check what it wrote
    /tmp/lslenv/bin/python scripts/verify_xdf.py

Or point it at any file:

    /tmp/lslenv/bin/python scripts/verify_xdf.py path/to/rec.xdf
    /tmp/lslenv/bin/python scripts/verify_xdf.py --mne          # also build an MNE Raw
    /tmp/lslenv/bin/python scripts/verify_xdf.py --any tests/data/xdf/minimal.xdf

`--any` relaxes the checks that are specific to *our* writer (see CHECKS below), so it can be
pointed at third-party recordings — including `tests/data/xdf/`, which are pyxdf's own
reference files and therefore a good check that this script itself is honest.

Exits non-zero if any check fails, so it is usable as a gate.

Setup (once — the same venv `mock_lsl_stream.py` uses):
    python3 -m venv /tmp/lslenv
    /tmp/lslenv/bin/pip install pyxdf numpy
    /tmp/lslenv/bin/pip install mne          # only for --mne

CHECKS
------
Any XDF:
  * loads at all
  * timestamps are monotonic per stream
  * the footer's sample_count matches the samples actually present
  * the measured rate is within 10% of the declared one (irregular streams exempt)

g-signals output specifically (skipped by --any):
  * every channel carries a label and a unit — proves the header XML survived escaping, and
    that an accelerometer is recorded as one rather than as microvolts
  * a marker stream exists and its events are non-empty — markers used to live only on the
    edit overlay, so a recording with none is the old behaviour leaking back
  * clock synchronisation is a NO-OP. Our inlets are already ClockSync-corrected, so we
    deliberately write no ClockOffset chunks; if any crept in, pyxdf would correct a second
    time and every timestamp would shift. Loading with and without `synchronize_clocks`
    must give identical stamps.
"""
import sys
import glob
import os
import logging

try:
    import numpy as np
    import pyxdf
except ImportError as e:
    sys.exit(f"missing dependency ({e}).\n"
             f"  python3 -m venv /tmp/lslenv && /tmp/lslenv/bin/pip install pyxdf numpy\n"
             f"then run with /tmp/lslenv/bin/python")

# pyxdf logs "Stream N: Segments and clock-segments differ" on every one of our recordings.
# It is not a defect: it means the stream has one jitter segment and *zero* clock segments,
# because we deliberately write no ClockOffset chunks (our inlets are already ClockSync'd, so
# offsets in the file would make any reader correct twice). It is noise here — the
# "clock sync is a no-op" check below covers the same ground, and states it as an intent.
logging.getLogger("pyxdf").setLevel(logging.ERROR)

# Tolerated drift between a stream's declared rate and the rate its timestamps imply. A real
# device is a few tenths of a percent off; 10% means the header is describing another stream.
RATE_TOLERANCE = 0.10

OK, BAD, WARN, DIM = "\033[32m", "\033[31m", "\033[33m", "\033[2m"
OFF = "\033[0m"

failures = []


def check(cond, label, detail=""):
    """Record a pass/fail and print it. Returns cond, so callers can branch."""
    mark = f"{OK}  ok{OFF}" if cond else f"{BAD}FAIL{OFF}"
    print(f"  [{mark}] {label}" + (f"  {DIM}{detail}{OFF}" if detail else ""))
    if not cond:
        failures.append(label)
    return cond


def newest_spool():
    """The most recent live spool, which is what a g-signals session records to."""
    import tempfile
    pat = os.path.join(tempfile.gettempdir(), "gsig_live_*.xdf")
    hits = sorted(glob.glob(pat), key=os.path.getmtime)
    if not hits:
        sys.exit(f"no g-signals spool found ({pat}).\n"
                 f"Record a session in g-signals first, or pass a path.")
    return hits[-1]


def xml_first(info, key, default=None):
    """Unwrap an XML value from pyxdf's info dict, tolerating absence.

    pyxdf wraps parsed XML values in single-element lists — except the few it synthesises
    itself (`stream_id`, `effective_srate`), which are bare. Handle both.
    """
    v = info.get(key)
    if v is None:
        return default
    if not isinstance(v, list):
        return v
    if not v or v[0] is None:
        return default
    return v[0]


def channels_of(info):
    """The `<desc><channels><channel>` list, or [] when the stream declared none."""
    desc = xml_first(info, "desc")
    if not isinstance(desc, dict):
        return []
    chans = desc.get("channels")
    if not chans or not isinstance(chans[0], dict):
        return []
    return chans[0].get("channel") or []


def is_marker_stream(info):
    return xml_first(info, "channel_format") == "string"


def describe(s, strict):
    info = s["info"]
    name = xml_first(info, "name", "?")
    typ = xml_first(info, "type", "?")
    n_ch = int(xml_first(info, "channel_count", "0"))
    nominal = float(xml_first(info, "nominal_srate", "0") or 0)
    eff = info.get("effective_srate") or 0.0
    ts = np.asarray(s["time_stamps"])
    series = s["time_series"]
    n = len(ts)

    print(f"\n{'─' * 72}\nstream {xml_first(info, 'stream_id', '?')}  "
          f"{name!r}  type={typ!r}  {n_ch} ch  "
          f"nominal={nominal:g} Hz  measured={eff:.4f} Hz  {n} samples")

    if n:
        print(f"  {DIM}t = {ts[0]:.4f} … {ts[-1]:.4f}  ({ts[-1] - ts[0]:.3f} s){OFF}")

    # ── any XDF ───────────────────────────────────────────────────────────────
    if n > 1:
        check(bool(np.all(np.diff(ts) >= 0)), "timestamps are monotonic",
              f"{int(np.sum(np.diff(ts) < 0))} backward steps")

    footer = s.get("footer", {}).get("info", {})
    declared = xml_first(footer, "sample_count")
    if declared is not None:
        check(int(declared) == n, "footer sample_count matches the samples present",
              f"footer says {declared}, found {n}")

    if nominal > 0 and eff and n > 1:
        drift = abs(eff - nominal) / nominal
        check(drift <= RATE_TOLERANCE, "measured rate matches the declared rate",
              f"{eff:.4f} vs {nominal:g} Hz ({drift * 100:.2f}% off)")

    # ── channels ──────────────────────────────────────────────────────────────
    chans = channels_of(info)
    if chans:
        labels = [xml_first(c, "label") or xml_first(c, "name") for c in chans]
        units = [xml_first(c, "unit") for c in chans]
        types = [xml_first(c, "type") for c in chans]
        shown = ", ".join(str(x) for x in labels[:6]) + (" …" if len(labels) > 6 else "")
        print(f"  {DIM}channels: {shown}{OFF}")
        print(f"  {DIM}units:    {sorted(set(str(u) for u in units))}   "
              f"types: {sorted(set(str(t) for t in types))}{OFF}")
        if strict:
            check(all(labels), "every channel has a label")
            check(all(units), "every channel has a unit")
    elif strict and not is_marker_stream(info):
        check(False, "channels are declared in the header",
              "no <desc><channels> — an accelerometer here would read as microvolts")

    # ── markers ───────────────────────────────────────────────────────────────
    if is_marker_stream(info):
        texts = [row[0] if len(row) else "" for row in series]
        nonempty = [t for t in texts if t]
        print(f"  {DIM}markers: {len(nonempty)} non-empty of {len(texts)}{OFF}")
        for t, txt in list(zip(ts, texts))[:5]:
            print(f"    {DIM}{t:.4f}  {txt!r}{OFF}")
        if len(texts) > 5:
            print(f"    {DIM}… {len(texts) - 5} more{OFF}")
        if strict:
            check(bool(nonempty), "the marker stream carries events",
                  "markers must be in the file, not only on the edit overlay")
    else:
        arr = np.asarray(series)
        if arr.size:
            print(f"  {DIM}values: shape {arr.shape}  "
                  f"range [{np.nanmin(arr):.4g}, {np.nanmax(arr):.4g}]  "
                  f"first sample {np.round(arr[0][:4], 4).tolist()}{OFF}")
            check(bool(np.all(np.isfinite(arr))), "all values are finite",
                  f"{int(np.sum(~np.isfinite(arr)))} non-finite")
    return name, nominal, ts, series, chans


def clock_sync_is_a_noop(path):
    """Loading with and without clock sync must give identical timestamps.

    Our recordings carry no ClockOffset chunks *by design*: the inlet already applied
    ClockSync, so offsets in the file would make any reader correct a second time. This is the
    check that would catch it — pyxdf applies offsets only if they are there to apply.
    """
    a, _ = pyxdf.load_xdf(path, synchronize_clocks=True, dejitter_timestamps=False)
    b, _ = pyxdf.load_xdf(path, synchronize_clocks=False, dejitter_timestamps=False)
    by_id = {x["info"]["stream_id"]: x for x in b}
    worst = 0.0
    for sa in a:
        sb = by_id.get(sa["info"]["stream_id"])
        if sb is None or not len(sa["time_stamps"]):
            continue
        d = np.abs(np.asarray(sa["time_stamps"]) - np.asarray(sb["time_stamps"]))
        worst = max(worst, float(d.max()) if d.size else 0.0)
    return worst


def try_mne(streams):
    """Build an MNE Raw from each continuous stream — the other reader people will use."""
    try:
        import mne
    except ImportError:
        print(f"\n{WARN}--mne given but mne is not installed{OFF}  "
              f"({DIM}/tmp/lslenv/bin/pip install mne{OFF})")
        return
    mne.set_log_level("ERROR")
    print(f"\n{'═' * 72}\nMNE")
    for s in streams:
        info = s["info"]
        if is_marker_stream(info):
            continue
        sfreq = info.get("effective_srate") or float(xml_first(info, "nominal_srate", "0") or 0)
        if not sfreq:
            continue
        name = xml_first(info, "name", "?")
        chans = channels_of(info)
        labels = [xml_first(c, "label") or xml_first(c, "name") or f"ch{i}"
                  for i, c in enumerate(chans)]
        data = np.asarray(s["time_series"], dtype=float).T          # MNE wants ch × samples
        if not labels or len(labels) != data.shape[0]:
            labels = [f"ch{i}" for i in range(data.shape[0])]
        # µV → V: MNE's native unit for EEG. Anything else is passed through as misc, since
        # only the electrophysiology has a unit MNE would rescale.
        units = [(xml_first(c, "unit") or "").lower() for c in chans]
        eeg = all(u in ("microvolts", "uv", "µv") for u in units) if units else False
        kinds = ["eeg" if eeg else "misc"] * data.shape[0]
        if eeg:
            data = data * 1e-6
        raw = mne.io.RawArray(data, mne.create_info(labels, sfreq, kinds), verbose=False)
        print(f"  {OK}ok{OFF} {name!r}: {raw}")
        print(f"     {DIM}{raw.info['nchan']} ch, {raw.n_times} samples, "
              f"{raw.times[-1] if raw.n_times else 0:.2f} s, kinds={sorted(set(kinds))}{OFF}")


def main():
    args = [a for a in sys.argv[1:]]
    use_mne = "--mne" in args
    strict = "--any" not in args
    paths = [a for a in args if not a.startswith("-")]
    path = paths[0] if paths else newest_spool()

    if not os.path.exists(path):
        sys.exit(f"no such file: {path}")

    print(f"{'═' * 72}\n{path}  {DIM}({os.path.getsize(path):,} bytes){OFF}")
    print(f"{DIM}mode: {'g-signals (strict)' if strict else 'any XDF'}{OFF}")

    streams, header = pyxdf.load_xdf(path)
    print(f"{DIM}file version {xml_first(header['info'], 'version', '?')}, "
          f"{len(streams)} streams{OFF}")
    check(len(streams) > 0, "the file declares at least one stream")

    described = [describe(s, strict) for s in streams]

    # ── cross-stream alignment: what the session clock encodes ────────────────
    starts = [(n, ts[0]) for (n, _, ts, _, _) in described if len(ts)]
    if len(starts) > 1:
        origin = min(t for _, t in starts)
        print(f"\n{'═' * 72}\nsession alignment  {DIM}(relative to the earliest stream){OFF}")
        for n, t in sorted(starts, key=lambda x: x[1]):
            print(f"  {n!r:40s} starts +{t - origin:8.4f} s")
        print(f"  {DIM}these offsets are what g-signals shows as each pane's start; a shared "
              f"file means\n  they come from the timestamps rather than a sidecar.{OFF}")

    if strict:
        print(f"\n{'═' * 72}\ng-signals invariants")
        worst = clock_sync_is_a_noop(path)
        check(worst == 0.0, "clock sync is a no-op (no ClockOffset chunks were written)",
              "sync moved no timestamp" if worst == 0.0 else
              f"sync shifted timestamps by up to {worst:.6g} s — a reader is correcting an "
              f"already-corrected clock, so every stamp in the file is wrong by that much")
        check(any(is_marker_stream(s["info"]) for s in streams),
              "the recording contains a marker stream")

    if use_mne:
        try_mne(streams)

    print(f"\n{'═' * 72}")
    if failures:
        print(f"{BAD}{len(failures)} check(s) failed:{OFF}")
        for f in failures:
            print(f"  - {f}")
        return 1
    print(f"{OK}all checks passed{OFF} — pyxdf reads this recording as intended")
    return 0


if __name__ == "__main__":
    sys.exit(main())
