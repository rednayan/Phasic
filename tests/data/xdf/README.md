# XDF conformance fixtures

Vendored from **[xdf-modules/example-files](https://github.com/xdf-modules/example-files)**
at commit `354bfe26c92cfac8d1f0454dbe046721df043153`, MIT licensed (see `LICENSE`,
© 2019 xdf-modules). These are the reference files the XDF ecosystem tests readers against —
pyxdf's own suite uses them.

They are vendored rather than fetched so `cargo test` stays offline and hermetic.
Upstream's `README.md` documents each file's exact expected contents (headers, sample values,
timestamps, clock offsets); that documentation is the oracle `tests/xdf_conformance.rs`
asserts against. Consult it there rather than duplicating it here — but the short version:

| File | Size | What it pins down |
|---|---|---|
| `minimal.xdf` | 1.9 K | Two streams: 3×`int16` @ 10 Hz (9 samples) + a `string` marker stream. Stream id `0`. The EEG carries a −0.1 s clock offset and the markers carry none, so markers must land 0.1 s *after* the EEG start — a reader that ignores per-stream offsets gets 0.0 and looks fine on every other file. |
| `twochannel_string_marker.xdf` | 1.5 K | 64×`double64` @ 1000 Hz + a **two-channel** string marker stream (`"Marker 0A"`, `"Marker 0B"`). Stream ids `46202862` / `3735928559` — large ids that overflow a signed 32-bit reader. |
| `empty_streams.xdf` | 7.2 K | Empty *and* non-empty data and marker streams together. A `ctrl` marker sits **0.2 s before the first data sample**, so it pins the rule that markers count toward the session origin. |
| `clock_resets.xdf` | 1.2 M | 8×`float32` (27 815 samples) + 175 markers across a **clock reset** — sender time jumps backwards 653 456 s mid-recording and the offsets swing from −652 340 s to +1 121 s. Pins clock-range splitting. |

`clock_resets.xdf` is 1.2 M — the bulk of this directory. It earns it: it is the only file
that exercises reset handling, and it is generated data, so there is no smaller equivalent.

## Caveats worth knowing before writing assertions

- **`clock_resets.xdf` really does run at ~92.93 Hz**, not the 100 Hz its header declares.
  Its sample intervals are ~10.9 ms throughout with no gaps. The nominal rate is a claim;
  the timestamps are the measurement, and `dsp::dejitter` reports the latter. Do not "fix"
  this to 100.
- **`minimal.xdf`'s first marker is the literal text of an XML footer.** Upstream notes this
  is a quirk of the file being code-generated. It is data, not a parsing failure.
- Upstream's clock-offset *times* in some footers do not match the ClockOffset chunks. Only
  the chunks are used for synchronisation; the footers are ignored.
- **A broken clock-reset fit is not visible in the total span.** Fitting one line across
  `clock_resets.xdf`'s reset tilts the timeline rather than collapsing it: markers still
  span ~287 s, but the early ones squash into under a millisecond while the tail stretches.
  Assert *local spacing*, not span — a span check passes with the bug present.

