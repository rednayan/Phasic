//! Writers that serialise an edited document to a new file.  The viewer never
//! mutates the source; saving re-encodes the effective `ExportData` (signal +
//! edits) plus annotations into a fresh BDF or CSV.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use anyhow::{bail, Context, Result};
use super::{Annotation, ExportData};

/// Write `data` + `annotations` to `path`, choosing the format by extension.
pub fn write(path: &Path, data: &ExportData, annotations: &[Annotation]) -> Result<()> {
    match path.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase()).as_deref() {
        Some("bdf") => write_bdf(path, data, annotations),
        Some("csv") => write_csv(path, data, annotations),
        _ => bail!("unsupported save extension (use .bdf or .csv)"),
    }
}

// ── CSV ───────────────────────────────────────────────────────────────────────

/// Write an ExG CSV (timestamp + channels) and a sibling `…Marker.csv`.
fn write_csv(path: &Path, data: &ExportData, annotations: &[Annotation]) -> Result<()> {
    let file = File::create(path).with_context(|| format!("creating {}", path.display()))?;
    let mut w = BufWriter::new(file);

    // Header: timestamp + channel names.
    write!(w, "TimeStamp")?;
    for ch in &data.channels {
        write!(w, ",{}", ch.name)?;
    }
    writeln!(w)?;

    // Rows: t = i / sfreq, then each channel's sample.
    let inv_sf = if data.sfreq > 0.0 { 1.0 / data.sfreq as f64 } else { 0.0 };
    for i in 0..data.n_samples {
        write!(w, "{:.6}", i as f64 * inv_sf)?;
        for ch in &data.channels {
            write!(w, ",{}", ch.samples.get(i).copied().unwrap_or(0.0))?;
        }
        writeln!(w)?;
    }
    w.flush()?;

    // Markers sibling (TimeStamp,Code,Duration) — onsets share the ExG base.
    let marker_path = marker_path(path);
    let mfile = File::create(&marker_path)
        .with_context(|| format!("creating {}", marker_path.display()))?;
    let mut mw = BufWriter::new(mfile);
    writeln!(mw, "TimeStamp,Code,Duration")?;
    for a in annotations {
        writeln!(mw, "{:.6},{},{:.6}", a.onset_s, csv_escape(&a.text), a.duration_s)?;
    }
    mw.flush()?;
    Ok(())
}

/// `<base>ExG.csv` → `<base>Marker.csv` (matches the reader's convention);
/// otherwise `<stem>Marker.csv`.
fn marker_path(csv_path: &Path) -> PathBuf {
    let dir  = csv_path.parent().unwrap_or(Path::new("."));
    let stem = csv_path.file_stem().and_then(|s| s.to_str()).unwrap_or("out");
    let base = stem.strip_suffix("ExG").unwrap_or(stem);
    dir.join(format!("{base}Marker.csv"))
}

/// Minimal CSV field escaping for the marker code.
fn csv_escape(s: &str) -> String {
    if s.contains([',', '"', '\n']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

// ── BDF (BioSemi 24-bit; BDF+ continuous with an annotation channel) ───────────

fn write_bdf(path: &Path, data: &ExportData, annotations: &[Annotation]) -> Result<()> {
    let n_sig = data.channels.len();
    if n_sig == 0 { bail!("nothing to write (no channels)"); }
    let n_per = data.samples_per_record.max(1);
    let rec_dur = if data.record_duration_s > 0.0 {
        data.record_duration_s
    } else if data.sfreq > 0.0 {
        n_per as f64 / data.sfreq as f64
    } else {
        1.0
    };
    let n_records = data.n_samples.div_ceil(n_per);

    // Build each record's annotation-channel text (timekeeping TAL + any markers
    // whose onset falls in that record), then size the annotation channel to the
    // largest record's byte need.
    let mut rec_anno: Vec<Vec<u8>> = (0..n_records).map(|r| {
        let mut tal = Vec::new();
        let start = r as f64 * rec_dur;
        // Mandatory per-record timekeeping TAL: "+<start>\x14\x14\0".
        tal.extend_from_slice(format!("+{}", trim_num(start)).as_bytes());
        tal.extend_from_slice(&[0x14, 0x14, 0x00]);
        tal
    }).collect();
    for a in annotations {
        let r = ((a.onset_s / rec_dur).floor() as isize).clamp(0, n_records as isize - 1) as usize;
        let tal = &mut rec_anno[r];
        tal.extend_from_slice(format!("+{}", trim_num(a.onset_s)).as_bytes());
        if a.duration_s > 0.0 {
            tal.push(0x15);
            tal.extend_from_slice(trim_num(a.duration_s).as_bytes());
        }
        tal.push(0x14);
        tal.extend_from_slice(a.text.as_bytes());
        tal.extend_from_slice(&[0x14, 0x00]);
    }
    let anno_bytes = rec_anno.iter().map(|t| t.len()).max().unwrap_or(3).max(3);
    let anno_per = anno_bytes.div_ceil(3); // 3 bytes/sample in BDF

    let ns = n_sig + 1; // + annotation channel
    let file = File::create(path).with_context(|| format!("creating {}", path.display()))?;
    let mut w = BufWriter::new(file);

    // ── Main header (256 bytes) ──────────────────────────────────────────────
    let mut main = [b' '; 256];
    main[0] = 0xFF;
    main[1..8].copy_from_slice(b"BIOSEMI");
    field(&mut main[8..88],   "X");                       // patient id
    field(&mut main[88..168], "X");                       // recording id
    let (date, time) = start_fields(data.start.as_deref());
    field(&mut main[168..176], &date);
    field(&mut main[176..184], &time);
    field(&mut main[184..192], &(256 * (ns + 1)).to_string());
    field(&mut main[192..236], "BDF+C");                  // continuous BDF+
    field(&mut main[236..244], &n_records.to_string());
    field(&mut main[244..252], &trim_num(rec_dur));
    field(&mut main[252..256], &ns.to_string());
    w.write_all(&main)?;

    // ── Signal headers ───────────────────────────────────────────────────────
    // Default annotation-channel encoding.
    const A_DMIN: i32 = -8_388_608;
    const A_DMAX: i32 =  8_388_607;

    let enc = |i: usize| -> (f64, f64, i32, i32) {
        if i < n_sig {
            data.channels[i].bdf
                .map(|b| (b.phys_min, b.phys_max, b.dig_min, b.dig_max))
                .unwrap_or((-1.0, 1.0, A_DMIN, A_DMAX))
        } else {
            (-1.0, 1.0, A_DMIN, A_DMAX)
        }
    };

    // labels (16)
    let mut shdr: Vec<u8> = Vec::with_capacity(256 * ns);
    for i in 0..n_sig { push_field(&mut shdr, 16, &data.channels[i].name); }
    push_field(&mut shdr, 16, "BDF Annotations");
    // transducer (80)
    for _ in 0..ns { push_field(&mut shdr, 80, ""); }
    // physical dimension (8)
    for i in 0..n_sig { push_field(&mut shdr, 8, &data.channels[i].unit); }
    push_field(&mut shdr, 8, "");
    // physical min / max (8)
    for i in 0..ns { push_field(&mut shdr, 8, &trim_num(enc(i).0)); }
    for i in 0..ns { push_field(&mut shdr, 8, &trim_num(enc(i).1)); }
    // digital min / max (8)
    for i in 0..ns { push_field(&mut shdr, 8, &enc(i).2.to_string()); }
    for i in 0..ns { push_field(&mut shdr, 8, &enc(i).3.to_string()); }
    // prefiltering (80)
    for _ in 0..ns { push_field(&mut shdr, 80, ""); }
    // samples per record (8)
    for _ in 0..n_sig { push_field(&mut shdr, 8, &n_per.to_string()); }
    push_field(&mut shdr, 8, &anno_per.to_string());
    // reserved (32)
    for _ in 0..ns { push_field(&mut shdr, 32, ""); }
    w.write_all(&shdr)?;

    // ── Data records ─────────────────────────────────────────────────────────
    // Precompute per-channel digital encoders.
    let encoders: Vec<(f64, f64, i32, i32)> = (0..n_sig).map(enc).collect();
    for r in 0..n_records {
        let s0 = r * n_per;
        for ch in 0..n_sig {
            let (pmin, pmax, dmin, dmax) = encoders[ch];
            let gain = (pmax - pmin) / ((dmax - dmin) as f64).max(1e-30);
            let samples = &data.channels[ch].samples;
            for j in 0..n_per {
                let phys = samples.get(s0 + j).copied().unwrap_or(0.0) as f64;
                let dig = (dmin as f64 + (phys - pmin) / gain).round() as i32;
                write_i24_le(&mut w, dig.clamp(dmin, dmax))?;
            }
        }
        // Annotation channel: the record's TAL bytes, zero-padded.
        let tal = &rec_anno[r];
        w.write_all(tal)?;
        for _ in tal.len()..anno_per * 3 { w.write_all(&[0])?; }
    }

    w.flush()?;
    Ok(())
}

/// Write a signed 24-bit little-endian sample.
pub(crate) fn write_i24_le(w: &mut impl Write, v: i32) -> std::io::Result<()> {
    let b = v.to_le_bytes();
    w.write_all(&b[0..3])
}

/// Left-justify `s` into a fixed-width ASCII field, space-padded / truncated.
pub(crate) fn field(dst: &mut [u8], s: &str) {
    for b in dst.iter_mut() { *b = b' '; }
    let bytes = s.as_bytes();
    let n = bytes.len().min(dst.len());
    dst[..n].copy_from_slice(&bytes[..n]);
}

pub(crate) fn push_field(out: &mut Vec<u8>, width: usize, s: &str) {
    let mut f = vec![b' '; width];
    field(&mut f, s);
    out.extend_from_slice(&f);
}

/// Format a number compactly to fit an 8-char header field.
pub(crate) fn trim_num(v: f64) -> String {
    if v == v.trunc() && v.abs() < 1e8 {
        return format!("{}", v as i64);
    }
    let mut s = format!("{v:.6}");
    while s.contains('.') && (s.ends_with('0') || s.ends_with('.')) {
        s.pop();
    }
    if s.len() > 8 { s.truncate(8); }
    s
}

/// Split a "YYYY-MM-DD HH:MM:SS" start string into BDF dd.mm.yy / hh.mm.ss.
fn start_fields(start: Option<&str>) -> (String, String) {
    if let Some(s) = start {
        let bytes = s.as_bytes();
        // Expect at least "YYYY-MM-DD HH:MM:SS".
        if s.len() >= 19 && bytes.get(4) == Some(&b'-') {
            let y = &s[2..4]; let mo = &s[5..7]; let d = &s[8..10];
            let h = &s[11..13]; let mi = &s[14..16]; let se = &s[17..19];
            return (format!("{d}.{mo}.{y}"), format!("{h}.{mi}.{se}"));
        }
    }
    ("01.01.00".to_string(), "00.00.00".to_string())
}
