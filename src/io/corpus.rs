//! Synthetic BDF corpus generator — dev tooling for the Phase 6 perf program.
//!
//! Streams data records straight to disk (one record's worth held at a time), so
//! even the worst-case 256-channel multi-hour file (~14 GB) generates with
//! negligible RAM — unlike the [`super::writer`] export path, which holds every
//! sample in memory and so can't reach the worst-case tier.
//!
//! Reuses the writer's tested header/encoding primitives so the output loads in
//! the app exactly like a real BDF.  Invoked as a CLI subcommand from `main`:
//! ```text
//! cargo run --release --features dev-profiler -- gen-corpus \
//!     --out big.bdf --channels 256 --hz 512 --hours 10
//! ```

use std::f64::consts::PI;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use anyhow::{Context, Result};
use super::writer::{field, push_field, trim_num, write_i24_le};

/// What to synthesize.
pub struct CorpusSpec {
    pub channels:   usize,
    pub sfreq:      f64,
    pub duration_s: f64,
}

impl CorpusSpec {
    /// Named presets matching the perf-plan corpus tiers.
    pub fn preset(name: &str) -> Option<Self> {
        let mk = |channels, sfreq, duration_s| Some(Self { channels, sfreq, duration_s });
        match name {
            "small" => mk(16,  256.0, 60.0),          // sanity check: tiny
            "dense" => mk(256, 512.0, 300.0),         // 256 ch × 5 min  (~225 MB)
            "long"  => mk(32,  512.0, 2.0 * 3600.0),  // 32 ch × 2 h     (~680 MB)
            "worst" => mk(256, 512.0, 10.0 * 3600.0), // 256 ch × 10 h   (~14 GB)
            _ => None,
        }
    }
}

// Fixed physical/digital encoding for every generated channel.  Synthetic EEG
// peaks near ±125 µV, comfortably inside this ±500 µV range.
const PHYS_MIN: f64 = -500.0; // µV
const PHYS_MAX: f64 =  500.0;
const DIG_MIN:  i32 = -8_388_608;
const DIG_MAX:  i32 =  8_388_607;

/// Generate a BDF+C file at `path` matching `spec`.
pub fn generate(path: &Path, spec: &CorpusSpec) -> Result<()> {
    let n_sig     = spec.channels.max(1);
    let sfreq     = spec.sfreq.max(1.0);
    let n_per     = sfreq.round() as usize;        // one-second data records
    let rec_dur   = n_per as f64 / sfreq;
    let n_samples = (spec.duration_s * sfreq).round() as usize;
    let n_records = n_samples.div_ceil(n_per).max(1);

    // Annotation channel carries only per-record timekeeping TALs; size it to the
    // longest (the final record's start time has the most digits).
    let max_start  = (n_records - 1) as f64 * rec_dur;
    let tal_len    = format!("+{}", trim_num(max_start)).len() + 3; // + \x14\x14\0
    let anno_per   = tal_len.div_ceil(3).max(1);                    // 3 bytes/sample

    let ns = n_sig + 1; // signals + annotation channel
    let file = File::create(path).with_context(|| format!("creating {}", path.display()))?;
    let mut w = BufWriter::with_capacity(1 << 20, file);

    // Per-channel encoding: signals share the µV grid; the annotation channel
    // uses the conventional ±1 / full-range mapping.
    let enc = |i: usize| -> (f64, f64, i32, i32) {
        if i < n_sig { (PHYS_MIN, PHYS_MAX, DIG_MIN, DIG_MAX) }
        else         { (-1.0, 1.0, DIG_MIN, DIG_MAX) }
    };

    // ── Main header (256 bytes) ──────────────────────────────────────────────
    let mut main = [b' '; 256];
    main[0] = 0xFF;
    main[1..8].copy_from_slice(b"BIOSEMI");
    field(&mut main[8..88],    "synthetic");
    field(&mut main[88..168],  "g-signals perf corpus");
    field(&mut main[168..176], "01.01.00");
    field(&mut main[176..184], "00.00.00");
    field(&mut main[184..192], &(256 * (ns + 1)).to_string());
    field(&mut main[192..236], "BDF+C");
    field(&mut main[236..244], &n_records.to_string());
    field(&mut main[244..252], &trim_num(rec_dur));
    field(&mut main[252..256], &ns.to_string());
    w.write_all(&main)?;

    // ── Signal headers (256 bytes per channel, field-major across all ns) ─────
    let mut shdr: Vec<u8> = Vec::with_capacity(256 * ns);
    for i in 0..n_sig { push_field(&mut shdr, 16, &format!("EEG{:03}", i + 1)); }
    push_field(&mut shdr, 16, "BDF Annotations");
    for _ in 0..ns { push_field(&mut shdr, 80, ""); }                       // transducer
    for _ in 0..n_sig { push_field(&mut shdr, 8, "uV"); }                   // physical dim
    push_field(&mut shdr, 8, "");
    for i in 0..ns { push_field(&mut shdr, 8, &trim_num(enc(i).0)); }       // phys min
    for i in 0..ns { push_field(&mut shdr, 8, &trim_num(enc(i).1)); }       // phys max
    for i in 0..ns { push_field(&mut shdr, 8, &enc(i).2.to_string()); }     // dig min
    for i in 0..ns { push_field(&mut shdr, 8, &enc(i).3.to_string()); }     // dig max
    for _ in 0..ns { push_field(&mut shdr, 80, ""); }                       // prefiltering
    for _ in 0..n_sig { push_field(&mut shdr, 8, &n_per.to_string()); }     // samples/record
    push_field(&mut shdr, 8, &anno_per.to_string());
    for _ in 0..ns { push_field(&mut shdr, 32, ""); }                       // reserved
    w.write_all(&shdr)?;

    // ── Data records ──────────────────────────────────────────────────────────
    let gain   = (PHYS_MAX - PHYS_MIN) / ((DIG_MAX - DIG_MIN) as f64);
    let inv_sf = 1.0 / sfreq;
    let mut tal: Vec<u8> = Vec::with_capacity(anno_per * 3);
    for r in 0..n_records {
        for ch in 0..n_sig {
            for j in 0..n_per {
                let idx  = r * n_per + j;
                let phys = sample(ch, idx as f64 * inv_sf, idx);
                let dig  = (DIG_MIN as f64 + (phys - PHYS_MIN) / gain).round() as i32;
                write_i24_le(&mut w, dig.clamp(DIG_MIN, DIG_MAX))?;
            }
        }
        // Annotation channel: mandatory per-record timekeeping TAL, zero-padded.
        tal.clear();
        tal.extend_from_slice(format!("+{}", trim_num(r as f64 * rec_dur)).as_bytes());
        tal.extend_from_slice(&[0x14, 0x14, 0x00]);
        w.write_all(&tal)?;
        for _ in tal.len()..anno_per * 3 { w.write_all(&[0])?; }
    }

    w.flush()?;
    Ok(())
}

/// Synthetic EEG-ish sample in µV: a few band-limited sinusoids whose phase and
/// amplitude vary per channel, plus white noise — enough structure that filters
/// and montages do real work, while staying cheap to evaluate.
fn sample(ch: usize, t: f64, idx: usize) -> f64 {
    let c     = ch as f64;
    let delta = 50.0 * (2.0 * PI *  2.0 * t + c * 0.10).sin();
    let alpha = 30.0 * (2.0 * PI * 10.0 * t + c * 0.30).sin();
    let beta  = 10.0 * (2.0 * PI * 20.0 * t + c * 0.70).sin();
    let drift = 20.0 * (2.0 * PI *  0.2 * t).sin();
    delta + alpha + beta + drift + 15.0 * noise(idx.wrapping_mul(2_654_435_761).wrapping_add(ch))
}

/// Cheap deterministic white noise in [-1, 1) (xorshift; no `rand` dependency).
fn noise(seed: usize) -> f64 {
    let mut x = (seed as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    let u = (x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64;
    u * 2.0 - 1.0
}
