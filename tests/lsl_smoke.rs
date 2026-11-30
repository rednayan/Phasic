//! Live LSL round trip over `labstream`, the pure-Rust stack the `lsl` feature now uses.
//!
//! Needs no hardware: the test is its own outlet.  It does open real UDP multicast +
//! TCP sockets on the loopback network, so it runs only with `--features lsl`:
//!   cargo test --features lsl --test lsl_smoke -- --nocapture
#![cfg(feature = "lsl")]

use labstream::{clock, Buffer, Channel, Chunk, Format, Inlet, Outlet, Post, Query, StreamInfo};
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
    // The channel list sets the channel count, so the description cannot disagree
    // with itself the way a hand-written `<channels>` tree can.
    let info = StreamInfo::builder("PhasicSmoke", "EEG", Format::Float32)
        .rate(FS)
        .source_id("phasic-smoke-1")
        .channels(LABELS.iter().map(|l| Channel::new(l).unit("microvolts").kind("EEG")))
        .build()
        .expect("a description");
    let outlet = Outlet::new(info).expect("outlet");

    // ── discovery ───────────────────────────────────────────────────────────────
    let found = phasic::io::lsl::resolve(2.0).expect("resolve failed");
    println!("resolved {} stream(s): {:?}", found.len(),
             found.iter().map(|d| d.name.as_str()).collect::<Vec<_>>());
    let desc = found.iter().find(|d| d.name == "PhasicSmoke").expect("outlet not discovered");
    assert_eq!(desc.source_id, "phasic-smoke-1");

    // ── the description tree: labels come back off the wire ─────────────────────
    let full = phasic::io::lsl::describe(desc, 2.0).expect("describe failed");
    println!("described: {}ch @ {}Hz {:?}", full.n_channels(), full.sfreq, full.channel_names);
    assert_eq!(full.sfreq, FS as f32);
    assert_eq!(full.channel_names, LABELS);
    assert!(full.is_signal());
    assert_eq!(full.channel_meta().len(), 8);

    // ── the feed ────────────────────────────────────────────────────────────────
    let resolved = labstream::resolve_first(&Query::source_id("phasic-smoke-1"),
                                            Duration::from_secs(5))
        .expect("resolve").expect("the stream");
    let mut inlet = Inlet::builder(&resolved)
        .buffer(Buffer::Samples(2000))
        .postprocess(Post::ALL | Post::DRIFT | Post::DEVICE_DELAY)
        .open(Duration::from_secs(5))
        .expect("inlet");
    assert!(outlet.wait_for_consumers(Duration::from_secs(2)), "outlet saw no consumer");

    // 3 s of signal, pushed while the inlet drains — the live shape.
    let n = (FS * 3.0) as usize;
    let t0 = clock();
    let mut chans = vec![Vec::<f64>::new(); 8];
    let mut stamps = Vec::new();
    // One buffer, filled in place: the same shape the live worker uses.
    let mut chunk = Chunk::<f32>::new(8, 4096);
    let mut drain = |inlet: &mut Inlet, chans: &mut Vec<Vec<f64>>, stamps: &mut Vec<f64>| {
        chunk.clear();
        inlet.pull_chunk(&mut chunk, Duration::ZERO).expect("pull");
        assert_eq!(chunk.channels(), 8, "chunk has {} channels, want 8", chunk.channels());
        for (c, out) in chans.iter_mut().enumerate() {
            out.extend(chunk.channel(c).map(f64::from));
        }
        stamps.extend_from_slice(chunk.timestamps());
    };
    let mut sample = [0f32; 8];
    for i in 0..n {
        for (c, v) in sample.iter_mut().enumerate() { *v = want(i, c, FS); }
        outlet.push_at(&sample, t0 + i as f64 / FS).expect("push");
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
    let health = inlet.health();
    println!("health = connected:{} shm:{} udp:{} lost:{:?} resent:{:?} latency:{:?}",
             health.connected, health.on_shm, health.on_udp,
             health.lost, health.resent, health.latency);
    assert!(health.connected, "inlet should report connected");
    assert_eq!(health.lost, Some(0), "seq/1 should report 0 lost samples");
    assert!(inlet.take_gaps().is_empty(), "expected no gaps on clean loopback");

    // ── and the verdict the live view's status dots show ────────────────────────
    for (c, ch) in chans.iter().enumerate() {
        let q = phasic::dsp::quality::channel_quality(ch, FS);
        println!("ch{c}: std={:.2} clip={:.3} line={:.3} → {:?}",
                 q.std, q.clip_frac, q.line_ratio, q.status());
        assert_eq!(q.status(), phasic::dsp::quality::QualityStatus::Good,
                   "healthy 20 µV alpha read as {:?} on ch{c}", q.status());
    }
}

/// `select/1` channel projection + integer decimation through `phasic::io::lsl::open`.
#[test]
fn select_channels_and_decimate() {
    const FS: f64 = 500.0;
    const LABELS: [&str; 6] = ["Fp1", "Fp2", "C3", "C4", "O1", "O2"];

    let info = StreamInfo::builder("PhasicSelectSmoke", "EEG", Format::Float32)
        .rate(FS)
        .source_id("phasic-select-smoke-1")
        .channels(LABELS.iter().map(|l| Channel::new(l).unit("microvolts").kind("EEG")))
        .build()
        .expect("a description");
    let _outlet = Outlet::new(info).expect("outlet");

    let found = phasic::io::lsl::resolve(2.0).expect("resolve failed");
    let desc = found.iter().find(|d| d.source_id == "phasic-select-smoke-1")
        .expect("outlet not discovered");

    let sel = phasic::io::lsl::StreamSelect {
        channels: vec![0, 2, 5],
        decimate: 2,
    };
    let (negotiated, opened) = phasic::io::lsl::open(desc, &sel, 5.0).expect("open selected");
    assert!(opened.select_accepted, "labstream outlet must accept select/1");
    assert_eq!(negotiated.channel_names, vec!["Fp1", "C3", "O2"]);
    assert!((negotiated.sfreq - 250.0).abs() < 1e-3, "got {}", negotiated.sfreq);
}

/// In-band live metadata (`meta/1`) end-to-end through `open` → `spawn_worker` → `LiveRing`.
#[test]
fn live_metadata_round_trip() {
    use std::sync::{Arc, Mutex};
    const FS: f64 = 100.0;

    let info = StreamInfo::builder("PhasicMetaSmoke", "EEG", Format::Float32)
        .rate(FS)
        .source_id("phasic-meta-smoke-1")
        .channels([Channel::new("Fp1").unit("microvolts").kind("EEG")])
        .build()
        .expect("a description");
    let outlet = Outlet::new(info).expect("outlet");

    let found = phasic::io::lsl::resolve(2.0).expect("resolve failed");
    let desc = found.iter().find(|d| d.source_id == "phasic-meta-smoke-1")
        .expect("outlet not discovered");

    let (negotiated, opened) = phasic::io::lsl::open(
        desc,
        &phasic::io::lsl::StreamSelect::default(),
        5.0,
    ).expect("open");
    assert!(outlet.wait_for_consumers(Duration::from_secs(2)), "outlet saw no consumer");

    let ring = Arc::new(Mutex::new(phasic::data::live::LiveRing::new(
        negotiated.channel_names.clone(),
        negotiated.sfreq,
        10.0,
    )));
    let spool_path = std::env::temp_dir().join(format!("phasic_meta_smoke_{}.xdf", std::process::id()));
    let mut sp = phasic::io::xdf::write::XdfSpooler::create(&spool_path).expect("spool");
    sp.add_stream(1, &negotiated.name, &negotiated.stream_type, negotiated.sfreq as f64, &negotiated.channel_meta())
        .expect("add_stream");
    let spool = Arc::new(Mutex::new(Some(sp)));
    let (mtx, _mrx) = std::sync::mpsc::channel();

    let handle = phasic::io::lsl::spawn_worker(
        &negotiated, opened, 1, ring.clone(), spool, mtx, Vec::new(),
    ).expect("spawn_worker");

    outlet.push_metadata("impedance/Fp1", "4.2 kOhm");
    outlet.push_metadata("battery", "92%");
    outlet.push_at(&[10.0f32], clock()).expect("push");
    outlet.push_metadata("impedance/Fp1", "2.8 kOhm");
    outlet.push_at(&[11.0f32], clock() + 1.0 / FS).expect("push");

    let deadline = std::time::Instant::now() + Duration::from_secs(3);
    loop {
        let ready = {
            let r = ring.lock().unwrap();
            r.metadata().get("impedance/Fp1").is_some_and(|e| e.value == "2.8 kOhm")
                && r.metadata().get("battery").is_some_and(|e| e.value == "92%")
        };
        if ready { break; }
        assert!(std::time::Instant::now() < deadline, "timed out waiting for live metadata");
        std::thread::sleep(Duration::from_millis(10));
    }

    let r = ring.lock().unwrap();
    assert!(r.health().is_some_and(|h| h.live_metadata), "health should report live_metadata=true");
    assert!(r.metadata_version() > 0);
    drop(r);

    handle.stop();
    let _ = handle.done.recv_timeout(Duration::from_secs(3));
    let _ = std::fs::remove_file(&spool_path);
}
