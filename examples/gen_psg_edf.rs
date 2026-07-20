//! Generate a realistic **no-EEG polysomnography EDF** for exercising the
//! modality-agnostic litmus test (preprocessing-plan Phases 1–6):
//!
//!   ECG + airflow/thorax/abdomen respiration + SpO2 + snore + body position +
//!   temperature — no EEG at all, and **heterogeneous per-channel sample rates**
//!   (ECG 256 Hz, respiration/snore 32 Hz, SpO2/position/temperature 1 Hz).
//!
//! Opening the result should: load without an EEG-shaped error (Phase 1 + 6 load
//! gate), type each channel by modality (Phase 2 — ECG/Resp/Spo2/Position/Temp),
//! display each trace on its own per-group scale/unit (Phase 6), and offer only the
//! analyses that fit (topomap/spectrum/ICA disabled — no electrophys scalp signal).
//!
//! Run:  `cargo run --example gen_psg_edf -- [output.edf]`   (default: ./psg_no_eeg.edf)

use std::f64::consts::PI;

/// One EDF signal: label, physical unit, sample rate (Hz), physical range, and a
/// generator `value(t_seconds)` in that physical unit.
struct Sig {
    label: &'static str,
    unit:  &'static str,
    rate:  usize,
    pmin:  f64,
    pmax:  f64,
    gen:   fn(f64) -> f64,
}

// ── Synthetic, modality-appropriate waveforms (physical units) ──────────────────

/// ECG in mV: a narrow R-peak every heartbeat (~72 bpm) over a small baseline wander.
fn ecg(t: f64) -> f64 {
    let beat = (t * 1.2).fract();                       // 1.2 Hz ≈ 72 bpm
    let r = (-((beat - 0.5) * 22.0).powi(2)).exp();     // sharp R
    let s = -0.15 * (-((beat - 0.56) * 40.0).powi(2)).exp();
    1.1 * r + s + 0.03 * (2.0 * PI * 0.2 * t).sin()
}
/// Respiratory effort / airflow (a.u.): a slow ~0.25 Hz breathing sine.
fn resp(t: f64) -> f64 { 0.85 * (2.0 * PI * 0.25 * t).sin() }
fn resp_abd(t: f64) -> f64 { 0.75 * (2.0 * PI * 0.25 * t + 0.4).sin() }   // slightly phase-lagged
/// SpO2 (%): rides ~96 %, with a periodic desaturation dip toward ~88 %.
fn spo2(t: f64) -> f64 {
    let dip = (-(((t % 40.0) - 20.0) * 0.6).powi(2)).exp(); // a dip every 40 s
    96.5 + 1.0 * (2.0 * PI * 0.01 * t).sin() - 8.0 * dip
}
/// Snore (a.u.): bursts of a ~30 Hz vibration during the first 3 s of each 10 s block.
fn snore(t: f64) -> f64 {
    if (t % 10.0) < 3.0 { 0.6 * (2.0 * PI * 30.0 * t).sin() } else { 0.0 }
}
/// Body position code: supine/left/right/prone, changing every 30 s.
fn position(t: f64) -> f64 { ((t / 30.0) as i64 % 4) as f64 }
/// Core temperature (°C): a slow drift around 36.8.
fn temp(t: f64) -> f64 { 36.8 + 0.25 * (2.0 * PI * t / 600.0).sin() }

const DURATION_S: usize = 120;               // 2-minute clip
const REC_DUR_S:  usize = 1;                 // 1-second EDF records ⇒ nsr == rate

fn signals() -> Vec<Sig> {
    vec![
        Sig { label: "ECG",         unit: "mV", rate: 256, pmin: -4.0,  pmax: 4.0,   gen: ecg },
        Sig { label: "Airflow",     unit: "",   rate: 32,  pmin: -1.0,  pmax: 1.0,   gen: resp },
        Sig { label: "Thorax",      unit: "",   rate: 32,  pmin: -1.0,  pmax: 1.0,   gen: resp },
        Sig { label: "Abdomen",     unit: "",   rate: 32,  pmin: -1.0,  pmax: 1.0,   gen: resp_abd },
        Sig { label: "Snore",       unit: "",   rate: 32,  pmin: -1.0,  pmax: 1.0,   gen: snore },
        Sig { label: "SpO2",        unit: "%",  rate: 1,   pmin: 70.0,  pmax: 100.0, gen: spo2 },
        Sig { label: "Position",    unit: "",   rate: 1,   pmin: 0.0,   pmax: 7.0,   gen: position },
        Sig { label: "Body Temp",   unit: "°C", rate: 1,   pmin: 30.0,  pmax: 42.0,  gen: temp },
    ]
}

// ── EDF writer (16-bit; the header is the same ASCII layout g-signals reads) ─────

/// Append `s` as a fixed-`width` ASCII field, space-padded (EDF fields are
/// left-justified, space-filled).  Truncates if too long.
fn field(buf: &mut Vec<u8>, s: &str, width: usize) {
    let b = s.as_bytes();
    let n = b.len().min(width);
    buf.extend_from_slice(&b[..n]);
    buf.extend(std::iter::repeat_n(b' ', width - n));
}

/// Encode a physical value onto the full i16 digital range for [`pmin`, `pmax`].
fn encode(v: f64, pmin: f64, pmax: f64) -> i16 {
    let frac = ((v - pmin) / (pmax - pmin)).clamp(0.0, 1.0);
    (-32768.0 + frac * 65535.0).round().clamp(-32768.0, 32767.0) as i16
}

fn build_edf(sigs: &[Sig]) -> Vec<u8> {
    let ns = sigs.len();
    let n_records = DURATION_S / REC_DUR_S;
    let mut buf = Vec::new();

    // ── main header (256 bytes) ──
    field(&mut buf, "0", 8);                                  // version → EDF (i16)
    field(&mut buf, "X X X sleep-study", 80);                // patient id
    field(&mut buf, "Startdate 01-JAN-2024 synthetic PSG", 80); // recording id
    field(&mut buf, "01.01.24", 8);                          // startdate dd.mm.yy
    field(&mut buf, "22.00.00", 8);                          // starttime hh.mm.ss
    field(&mut buf, &format!("{}", 256 * (ns + 1)), 8);      // header bytes
    field(&mut buf, "", 44);                                 // reserved (plain EDF)
    field(&mut buf, &format!("{n_records}"), 8);             // number of data records
    field(&mut buf, &format!("{REC_DUR_S}"), 8);             // record duration (s)
    field(&mut buf, &format!("{ns}"), 4);                    // number of signals
    assert_eq!(buf.len(), 256);

    // ── signal headers (256·ns), one field-block at a time ──
    for s in sigs { field(&mut buf, s.label, 16); }          // labels
    for _ in sigs { field(&mut buf, "", 80); }               // transducer type
    for s in sigs { field(&mut buf, s.unit, 8); }            // physical dimension
    for s in sigs { field(&mut buf, &fmt(s.pmin), 8); }      // physical min
    for s in sigs { field(&mut buf, &fmt(s.pmax), 8); }      // physical max
    for _ in sigs { field(&mut buf, "-32768", 8); }          // digital min
    for _ in sigs { field(&mut buf, "32767", 8); }           // digital max
    for _ in sigs { field(&mut buf, "", 80); }               // prefiltering
    for s in sigs { field(&mut buf, &format!("{}", s.rate * REC_DUR_S), 8); } // samples/record
    for _ in sigs { field(&mut buf, "", 32); }               // reserved
    assert_eq!(buf.len(), 256 * (ns + 1));

    // ── data records: per record, each signal's samples interleaved (i16 LE) ──
    for r in 0..n_records {
        let t0 = (r * REC_DUR_S) as f64;
        for s in sigs {
            let nsr = s.rate * REC_DUR_S;
            for j in 0..nsr {
                let t = t0 + j as f64 / s.rate as f64;
                let d = encode((s.gen)(t), s.pmin, s.pmax);
                buf.extend_from_slice(&d.to_le_bytes());
            }
        }
    }
    buf
}

/// Format a physical-range bound into ≤ 8 chars (EDF field width).
fn fmt(v: f64) -> String {
    let s = format!("{v}");
    if s.len() <= 8 { s } else { format!("{v:.3}") }
}

fn main() {
    let path = std::env::args().nth(1).unwrap_or_else(|| "psg_no_eeg.edf".to_string());
    let sigs = signals();
    let bytes = build_edf(&sigs);
    std::fs::write(&path, &bytes).expect("write EDF");
    println!("wrote {} ({} bytes, {} s, no EEG)\n", path, bytes.len(), DURATION_S);

    // Self-verify through the library: it must load and type each channel by modality.
    use g_signals::io::SignalSource;
    let reader = g_signals::io::bdf::BdfReader::open(std::path::Path::new(&path))
        .expect("g-signals should open this file (no EEG-shaped error)");
    let meta = SignalSource::channel_meta(&reader).expect("inferred channel meta");

    println!("{:<12} {:>6}   {:<10} {:<6}", "channel", "rate", "kind", "unit");
    println!("{}", "-".repeat(40));
    for (s, m) in sigs.iter().zip(meta) {
        println!("{:<12} {:>4} Hz   {:<10} {:<6}", s.label, s.rate, format!("{:?}", m.kind), m.unit);
    }
    let has_eeg = meta.iter().any(|m| m.kind == g_signals::signal::ChannelKind::Eeg);
    println!("\nsource sfreq (master grid): {} Hz", reader.sfreq());
    println!("has scalp-EEG channel: {has_eeg}  → EEG-only panes (topomap/spectrum/ICA) are {}",
             if has_eeg { "OFFERED" } else { "DISABLED" });
    // What one plot row will read as, per modality group (post-fix these are realistic).
    let cache = reader.decode_view(0.0, reader.duration_s(), 20_000, None, None, None, None);
    let (_gains, scales) = g_signals::signal::group_gains(meta, &cache.ch_range, cache.row_height_uv);
    println!("\nper-group scale (one plot row):");
    for gs in &scales {
        let per_div = gs.per_row / g_signals::signal::uv_factor(&gs.unit);
        println!("  {:<9} {:.3} {}/div", gs.group, per_div, if gs.unit.is_empty() { "(a.u.)" } else { &gs.unit });
    }

    println!("\nopen it with:  cargo run --release   (then File ▸ Open ▸ {path})");
}
