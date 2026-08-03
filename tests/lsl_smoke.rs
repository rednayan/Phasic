//! Live LSL round trip over `labstream-net`, the pure-Rust core the `lsl` feature now uses.
//!
//! Needs no hardware: the test is its own outlet.  It does open real UDP multicast +
//! TCP sockets on the loopback network, so it runs only with `--features lsl`:
//!   cargo test --features lsl --test lsl_smoke -- --nocapture
#![cfg(feature = "lsl")]

use labstream_net::{clock, Inlet, Outlet, StreamInfo};
use labstream_wire::{Format, Sample, Value};
use std::time::Duration;

/// 10 Hz alpha at 20 µV plus a little noise — a healthy EEG channel.
fn want(i: usize, c: usize, fs: f64) -> f32 {
    let t = i as f64 / fs;
    (20.0 * (2.0 * std::f64::consts::PI * 10.0 * t + c as f64).sin()
     + 3.0 * (2.0 * std::f64::consts::PI * 37.0 * t).sin()) as f32
}

/// Discovery → description tree → feed, through the app's own `io::lsl` entry points,
/// so this covers what the connect browser and the live worker actually do.
#[test]
fn round_trip() {
    const FS: f64 = 250.0;
    const LABELS: [&str; 8] = ["Fp1", "Fp2", "C3", "C4", "P3", "P4", "O1", "O2"];

    // ── an 8-channel outlet with real channel labels ────────────────────────────
    let mut info = StreamInfo::new("PhasicSmoke", "EEG", 8, Format::Float32, FS);
    info.source_id = "phasic-smoke-1".into();
    {
        let chans = info.desc.append_child("channels");
        for l in LABELS {
            let c = chans.append_child("channel");
            c.append_child_value("label", l);
            c.append_child_value("unit",  "microvolts");
            c.append_child_value("type",  "EEG");
        }
    }
    let outlet = Outlet::new(info).expect("outlet");

    // ── discovery ───────────────────────────────────────────────────────────────
    let found = g_signals::io::lsl::resolve(2.0).expect("resolve failed");
    println!("resolved {} stream(s): {:?}", found.len(),
             found.iter().map(|d| d.name.as_str()).collect::<Vec<_>>());
    let desc = found.iter().find(|d| d.name == "PhasicSmoke").expect("outlet not discovered");
    assert_eq!(desc.source_id, "phasic-smoke-1");

    // ── the description tree: labels come back off the wire ─────────────────────
    let full = g_signals::io::lsl::describe(desc, 2.0).expect("describe failed");
    println!("described: {}ch @ {}Hz {:?}", full.n_channels(), full.sfreq, full.channel_names);
    assert_eq!(full.sfreq, FS as f32);
    assert_eq!(full.channel_names, LABELS);
    assert!(full.is_signal());
    assert_eq!(full.channel_meta().len(), 8);

    // ── the feed ────────────────────────────────────────────────────────────────
    let resolved = labstream_net::resolve("source_id='phasic-smoke-1'", 1, Duration::from_secs(5))
        .expect("resolve");
    let mut inlet = Inlet::open_recovering(&resolved[0], Duration::from_secs(5), 2000).expect("inlet");
    inlet.set_postprocessing_all();
    assert!(outlet.wait_for_consumers(Duration::from_secs(2)), "outlet saw no consumer");

    // 3 s of signal, pushed while the inlet drains — the live shape.
    let n = (FS * 3.0) as usize;
    let t0 = clock();
    let mut chans = vec![Vec::<f64>::new(); 8];
    let mut stamps = Vec::new();
    let drain = |inlet: &mut Inlet, chans: &mut Vec<Vec<f64>>, stamps: &mut Vec<f64>| {
        while let Some(s) = inlet.pull(Duration::ZERO).expect("pull") {
            assert_eq!(s.values.len(), 8, "sample has {} channels, want 8", s.values.len());
            for (c, out) in chans.iter_mut().enumerate() {
                out.push(match s.values[c] { Value::F32(v) => v as f64, ref v => panic!("{v:?}") });
            }
            stamps.push(s.timestamp);
        }
    };
    for i in 0..n {
        outlet.push(&Sample {
            timestamp: t0 + i as f64 / FS,
            values: (0..8).map(|c| Value::F32(want(i, c, FS))).collect(),
        });
        if i % 25 == 24 {
            std::thread::sleep(Duration::from_millis(10));
            drain(&mut inlet, &mut chans, &mut stamps);
        }
    }
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while chans[0].len() < n && std::time::Instant::now() < deadline {
        drain(&mut inlet, &mut chans, &mut stamps);
        std::thread::sleep(Duration::from_millis(5));
    }

    println!("pulled {} sample(s)", chans[0].len());
    assert_eq!(chans[0].len(), n, "lost samples");
    for (c, ch) in chans.iter().enumerate() {
        for (i, &v) in ch.iter().enumerate() {
            assert!((v - want(i, c, FS) as f64).abs() < 1e-3,
                    "ch{c} sample{i}: got {v}, want {}", want(i, c, FS));
        }
    }

    // Timestamps: post-processing must leave them monotonic and on the nominal rate.
    assert!(stamps.windows(2).all(|w| w[1] > w[0]), "timestamps not monotonic");
    let dt = (stamps[n - 1] - stamps[0]) / (n - 1) as f64;
    println!("mean dt = {dt:.6}s (nominal {:.6})", 1.0 / FS);
    assert!((dt - 1.0 / FS).abs() < 1e-4, "dejittered rate is off: {dt}");
    println!("time_correction = {:?}", inlet.time_correction());

    // ── and the verdict the live view's status dots show ────────────────────────
    for (c, ch) in chans.iter().enumerate() {
        let q = g_signals::dsp::quality::channel_quality(ch, FS);
        println!("ch{c}: std={:.2} clip={:.3} line={:.3} → {:?}",
                 q.std, q.clip_frac, q.line_ratio, q.status());
        assert_eq!(q.status(), g_signals::dsp::quality::QualityStatus::Good,
                   "healthy 20 µV alpha read as {:?} on ch{c}", q.status());
    }
}
