//! XDF reader conformance, against the ecosystem's own reference files.
//!
//! The unit tests beside `io::xdf` drive hand-built byte fixtures: they pin the layout we
//! *believe* the spec describes, which is exactly what they cannot check. These files come
//! from [xdf-modules/example-files] — the same ones pyxdf tests against — and upstream's
//! README documents every expected value, so this is a real oracle rather than a smoke test.
//!
//! Both of the bugs these caught on first run are pinned below: a marker stranded at a
//! negative onset (`empty_streams.xdf`), and 175 markers collapsed into one instant by a
//! clock reset (`clock_resets.xdf`).
//!
//! See `tests/data/xdf/README.md` for provenance, licence, and the traps in each file.
//!
//! [xdf-modules/example-files]: https://github.com/xdf-modules/example-files

use g_signals::io::xdf;
use g_signals::io::SignalSource;
use std::path::PathBuf;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/xdf").join(name)
}

fn read(name: &str) -> xdf::XdfFile {
    xdf::read(&fixture(name), &[]).unwrap_or_else(|e| panic!("{name}: {e:#}"))
}

/// Marker texts in onset order.
fn texts(f: &xdf::XdfFile) -> Vec<&str> {
    f.markers.iter().map(|m| m.text.as_str()).collect()
}

// ── minimal.xdf ───────────────────────────────────────────────────────────────

#[test]
fn minimal_reads_the_documented_stream() {
    // Upstream: 3 int16 channels, 9 samples, nominal 10 Hz, stream id 0.
    let f = read("minimal.xdf");
    assert_eq!(f.streams.len(), 1, "one signal stream; the other is string markers");
    let s = &f.streams[0];
    assert_eq!(s.id(), 0, "stream id 0 must not be mistaken for 'absent'");
    assert_eq!(s.name(), "SendDataC");
    assert_eq!(s.stream_type(), "EEG");
    assert_eq!(s.channel_names().len(), 3);
    assert_eq!(s.n_samples(), 9);
    assert!((s.sfreq() - 10.0).abs() < 1e-3, "got {}", s.sfreq());
}

#[test]
fn minimal_decodes_the_documented_int16_samples() {
    // Upstream's time-series table, first and last rows:
    //   5.1 → 192 255 238   …   5.9 → 15 25 35
    let f = read("minimal.xdf");
    let ch = f.streams[0].read_raw(0, 9);
    assert_eq!(ch.len(), 3);
    assert_eq!(ch[0][0], 192.0);
    assert_eq!(ch[1][0], 255.0);
    assert_eq!(ch[2][0], 238.0);
    assert_eq!(ch[0][1], 12.0);
    assert_eq!(ch[1][1], 22.0);
    assert_eq!(ch[2][1], 32.0);
    assert_eq!(ch[0][8], 15.0);
    assert_eq!(ch[1][8], 25.0);
    assert_eq!(ch[2][8], 35.0);
}

#[test]
fn minimal_applies_the_clock_offset_per_stream() {
    // The sharp end of this file. The EEG stream has offsets of ≈ -0.1 s; the marker
    // stream has none. So markers must sit 0.1 s *after* the EEG's start — a reader that
    // skipped per-stream offsets would put the first marker at 0.0 and look perfectly
    // plausible.
    let f = read("minimal.xdf");
    assert_eq!(f.markers.len(), 9);
    assert!((f.markers[0].onset_s - 0.1).abs() < 1e-6,
            "first marker at {} — clock offset not applied per stream?", f.markers[0].onset_s);
    // Markers are 10 Hz apart, exactly as the samples are.
    assert!((f.markers[8].onset_s - 0.9).abs() < 1e-6, "got {}", f.markers[8].onset_s);
}

#[test]
fn minimal_reads_the_documented_marker_text() {
    // Upstream's table: "(XML footer)", Hello, World, from, LSL, Hello, World, from, LSL.
    // The first value really is an XML document as text — a quirk of the generated file,
    // not a parse escaping into the wrong field.
    let f = read("minimal.xdf");
    assert_eq!(&texts(&f)[1..], ["Hello", "World", "from", "LSL", "Hello", "World", "from", "LSL"]);
    assert!(f.markers[0].text.contains("<writer>LabRecorder xdfwriter</writer>"),
            "first marker should be the literal XML footer text, got {:?}", f.markers[0].text);
}

// ── twochannel_string_marker.xdf ──────────────────────────────────────────────

#[test]
fn a_large_stream_id_survives() {
    // Ids 0x02C0FFEE (46202862) and 0xDEADBEEF (3735928559). The latter is > i32::MAX, so
    // a reader that signed the id would wrap it negative.
    let f = read("twochannel_string_marker.xdf");
    assert_eq!(f.streams.len(), 1);
    assert_eq!(f.streams[0].id(), 46202862);
    assert_eq!(f.streams[0].channel_names().len(), 64, "64 double64 channels");
    assert_eq!(f.streams[0].n_samples(), 1);
    assert!((f.streams[0].sfreq() - 1000.0).abs() < 1.0, "got {}", f.streams[0].sfreq());
}

#[test]
fn a_multi_channel_marker_sample_joins_its_channels() {
    // Two string channels in one marker sample. An annotation is one piece of text, so
    // they are joined rather than one of them dropped.
    let f = read("twochannel_string_marker.xdf");
    assert_eq!(texts(&f), ["Marker 0A Marker 0B"]);
}

#[test]
fn a_rate_bearing_string_stream_is_still_markers_not_signal() {
    // This file's marker stream declares nominal_srate = 1000. Text at 1 kHz is still text.
    let infos = xdf::scan(&fixture("twochannel_string_marker.xdf")).unwrap();
    let m = infos.iter().find(|s| s.id == 3735928559).expect("the 0xDEADBEEF marker stream");
    assert_eq!(m.nominal_srate, 1000.0);
    assert!(m.is_marker() && !m.is_signal());
}

// ── empty_streams.xdf ─────────────────────────────────────────────────────────

#[test]
fn empty_streams_opens_only_the_stream_with_data() {
    // Four streams: a 1-sample ctrl marker, an empty marker stream, an empty data stream,
    // and one int32 stream with 10 samples. Only the last is openable.
    let f = read("empty_streams.xdf");
    assert_eq!(f.streams.len(), 1);
    let s = &f.streams[0];
    assert_eq!(s.id(), 4);
    assert_eq!(s.n_samples(), 10);
    assert!((s.sfreq() - 1.0).abs() < 1e-6, "got {}", s.sfreq());
    assert_eq!(s.read_raw(0, 10)[0], (0..10).map(|i| i as f32).collect::<Vec<_>>(),
               "upstream's counter stream is 0..9");
}

#[test]
fn an_empty_data_stream_is_reported_rather_than_vanishing() {
    let f = read("empty_streams.xdf");
    let (info, why) = f.unsupported.iter().find(|(i, _)| i.id == 3)
        .expect("the empty float32 data stream must be accounted for");
    assert!(info.name.starts_with("Empty data stream"));
    assert!(why.contains("no samples"), "{why}");
}

#[test]
fn a_marker_before_the_first_sample_is_not_stranded() {
    // Regression: the `ctrl` marker is 0.2 s *before* the first data sample. Anchoring the
    // session on samples alone put it at -0.1999 s — before every pane's t=0, unreachable.
    // The earliest event defines t=0, so the marker sits at 0 and the data starts 0.2 s in.
    let f = read("empty_streams.xdf");
    assert_eq!(texts(&f), [r#"{"state": 2}"#]);
    assert!(f.markers[0].onset_s.abs() < 1e-6,
            "the earliest event must define t=0, got {}", f.markers[0].onset_s);
    assert!((f.streams[0].time_origin_s() - 0.1999).abs() < 1e-3,
            "data should start ~0.2 s into the session, got {}", f.streams[0].time_origin_s());
}

// ── clock_resets.xdf ──────────────────────────────────────────────────────────

#[test]
fn clock_resets_reads_the_documented_stream() {
    // Upstream: 8 float32 channels, 27815 samples.
    let f = read("clock_resets.xdf");
    assert_eq!(f.streams.len(), 1);
    let s = &f.streams[0];
    assert_eq!(s.id(), 2);
    assert_eq!(s.name(), "BioSemi");
    assert_eq!(s.channel_names().len(), 8);
    assert_eq!(s.n_samples(), 27815);
}

#[test]
fn clock_resets_reports_the_measured_rate_not_the_declared_one() {
    // The header declares 100 Hz. The file's actual intervals are ~10.9 ms throughout, with
    // no gaps — it really ran at ~92.93 Hz. Reporting the measurement over the claim is the
    // entire point of dejittering; this is not a rounding error to be tuned away.
    let f = read("clock_resets.xdf");
    let s = &f.streams[0];
    assert!((s.sfreq() - 92.93).abs() < 0.05, "got {}", s.sfreq());
    assert!((s.duration_s() - 299.3).abs() < 0.5, "got {}", s.duration_s());
}

#[test]
fn a_clock_reset_does_not_squash_the_marker_timeline() {
    // Regression, and the reason this 1.2 M file is vendored. Sender time jumps backwards
    // 653 456 s mid-recording; the offsets swing from -652 340 s to +1 121 s.
    //
    // Fitting one line across that reset does *not* collapse the whole span — it tilts it:
    // the early markers get squashed into under a millisecond while the tail stretches out,
    // so total span stays ~287 s and looks fine. Only the local spacing gives it away.
    // (Checking the span alone is how this bug survives a test suite.)
    let f = read("clock_resets.xdf");
    assert_eq!(f.markers.len(), 175);
    let head = f.markers[4].onset_s - f.markers[0].onset_s;
    assert!(head > 1.0,
            "the first 5 markers span {head:.5} s — upstream has them 5.46 s apart, so the \
             clock reset squashed them");
}

#[test]
fn clock_resets_markers_match_the_documented_order_and_spacing() {
    // Upstream's table: XXX, Test, Blah, Test, Test-1-2-3 … at 653153.212, 653156.002,
    // 653158.236, 653158.674. Absolute onsets depend on the origin, so pin the *gaps*,
    // which the clock correction must preserve exactly.
    let f = read("clock_resets.xdf");
    assert_eq!(&texts(&f)[..5], ["XXX", "Test", "Blah", "Test", "Test-1-2-3"]);
    let t0 = f.markers[0].onset_s;
    for (i, want) in [(1, 2.7895), (2, 5.0234), (3, 5.4622)] {
        let got = f.markers[i].onset_s - t0;
        assert!((got - want).abs() < 1e-3, "marker {i}: {got:.4} s after the first, want {want:.4}");
    }
    assert_eq!(texts(&f).last(), Some(&"XXX"), "upstream's last marker");
}

// ── invariants that must hold for every file ──────────────────────────────────

#[test]
fn no_file_ever_produces_an_event_before_zero_or_a_negative_origin() {
    // The session clock's contract: t=0 is the first thing that happened, so nothing can
    // precede it, and every stream starts at or after it. Both halves were violated before
    // these files existed — by empty_streams.xdf and clock_resets.xdf respectively.
    for name in ["minimal.xdf", "twochannel_string_marker.xdf", "empty_streams.xdf", "clock_resets.xdf"] {
        let f = read(name);
        for m in &f.markers {
            assert!(m.onset_s >= -1e-6, "{name}: marker {:?} at {}", m.text, m.onset_s);
        }
        for s in &f.streams {
            assert!(s.time_origin_s() >= -1e-6, "{name}: {:?} origin {}", s.name(), s.time_origin_s());
            assert!(s.sfreq() > 0.0 && s.sfreq().is_finite(), "{name}: {:?} rate {}", s.name(), s.sfreq());
            assert!(s.n_samples() > 0, "{name}: {:?} opened with no samples", s.name());
        }
        // Exactly one stream must anchor the session, or the origins are not a common clock.
        if !f.streams.is_empty() {
            let earliest = f.streams.iter().map(|s| s.time_origin_s()).fold(f64::INFINITY, f64::min);
            let anchored = earliest.abs() < 1e-6 || f.markers.iter().any(|m| m.onset_s.abs() < 1e-6);
            assert!(anchored, "{name}: nothing sits at t=0 (earliest stream origin {earliest})");
        }
    }
}

#[test]
fn scan_agrees_with_read_about_what_is_openable() {
    // The picker lists streams from `scan` (headers only) and `read` decides what actually
    // opens. If they disagree, the user checks a box and gets nothing.
    for name in ["minimal.xdf", "twochannel_string_marker.xdf", "empty_streams.xdf", "clock_resets.xdf"] {
        let scanned = xdf::scan(&fixture(name)).unwrap_or_else(|e| panic!("{name}: {e:#}"));
        let f = read(name);
        for s in &f.streams {
            let info = scanned.iter().find(|i| i.id == s.id())
                .unwrap_or_else(|| panic!("{name}: opened stream {} was not in the scan", s.id()));
            assert!(info.is_signal(), "{name}: stream {} opened but scan called it unopenable", s.id());
            assert_eq!(info.channel_count, s.channel_names().len(), "{name}: stream {}", s.id());
        }
        // Everything the scan called openable must open or be explained.
        for info in scanned.iter().filter(|i| i.is_signal()) {
            let opened = f.streams.iter().any(|s| s.id() == info.id);
            let explained = f.unsupported.iter().any(|(u, _)| u.id == info.id);
            assert!(opened || explained,
                    "{name}: stream {} was offered but neither opened nor explained", info.id);
        }
    }
}
