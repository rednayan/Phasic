//! Writers that serialise an edited document to a new file.  The viewer never
//! mutates the source; saving re-encodes the effective `ExportData` (signal +
//! edits) plus annotations into a fresh BDF or XDF.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use anyhow::{bail, Context, Result};
use super::{Annotation, ExportData};

/// Verify every channel in `data` has the same sample count, refusing ragged exports
/// instead of silently truncating the longer channels.
fn check_uniform_len(data: &ExportData) -> Result<usize> {
    let Some(first) = data.channels.first() else { bail!("nothing to write (no channels)"); };
    let expected = first.samples.len();
    for ch in &data.channels[1..] {
        if ch.samples.len() != expected {
            bail!(
                "ragged channels on export: '{}' has {} samples, expected {} (from '{}')",
                ch.name, ch.samples.len(), expected, first.name,
            );
        }
    }
    Ok(data.n_samples.min(expected))
}

/// Write `data` + `annotations` to `path`, choosing the format by extension.
pub fn write(path: &Path, data: &ExportData, annotations: &[Annotation]) -> Result<()> {
    match path.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase()).as_deref() {
        Some("bdf")  => write_bdf(path, data, annotations),
        Some("xdf")  => write_xdf(path, data, annotations),
        Some("vhdr") => crate::io::brainvision::write(path, data, annotations),
        _ => bail!("unsupported save extension (use .bdf, .xdf, or .vhdr)"),
    }
}

// ── XDF ───────────────────────────────────────────────────────────────────────

/// Write a single-stream XDF: the signal, plus the annotations as a marker stream.
///
/// The format that costs the data nothing. BDF stores fixed-point on a 24-bit grid, so it
/// needs a physical range guessed per channel and quantises to it; XDF stores the `f32` it
/// was handed. For a source that *is* XDF — a recorded live session, or a file — a BDF export
/// would re-quantise samples that never needed a grid in the first place, and drop the LSL
/// channel metadata on the way.
///
/// One stream, because that is what an `ExportData` is: the edits (crop, montage, filters)
/// have already been baked into one channel set at one rate. A whole multi-stream session is
/// not exported, it is *recorded* — see [`crate::io::xdf::write::XdfSpooler`], which this
/// reuses so there is one implementation of the format's framing.
fn write_xdf(path: &Path, data: &ExportData, annotations: &[Annotation]) -> Result<()> {
    use crate::io::xdf::write::XdfSpooler;
    use crate::signal::ChannelMeta;

    if data.channels.is_empty() { bail!("nothing to write (no channels)"); }

    // The channels' semantics, taken from the export rather than guessed back out of it:
    // "Fp1" and "µV" do not between them say EEG, so a re-inferred kind would land on Misc
    // and the exported file would forget what it was recording.
    let meta: Vec<ChannelMeta> = data.channels.iter()
        .map(|c| ChannelMeta {
            name: c.name.clone(),
            kind: c.kind,
            unit: c.unit.clone(),
            unit_declared: !c.unit.trim().is_empty(),
            group: c.kind.group().to_string(),
        })
        .collect();
    // The stream's type is what its channels are, which for any real recording is all one
    // thing.
    let kind = meta.first().map(|m| m.kind).unwrap_or_default();
    let name = path.file_stem().and_then(|s| s.to_str()).unwrap_or("export");

    let mut s = XdfSpooler::create(path)?;
    s.add_stream(SIGNAL_ID, name, &format!("{kind:?}"), data.sfreq as f64, &meta)?;
    if !annotations.is_empty() {
        s.add_marker_stream(MARKER_ID, "Markers")?;
    }

    // Timestamps are index-derived: by export time the signal *is* a regular grid (the source
    // was dejittered on load, or was a file to begin with), so `i / sfreq` is the honest
    // timeline rather than an invention.
    let inv_sf = if data.sfreq > 0.0 { 1.0 / data.sfreq as f64 } else { 0.0 };
    let n = check_uniform_len(data)?;

    // Chunked, so a long recording doesn't build one enormous buffer to hand the writer —
    // and so the file's chunking resembles a recorded one's.
    for start in (0..n).step_by(XDF_EXPORT_CHUNK) {
        let end = (start + XDF_EXPORT_CHUNK).min(n);
        let ts: Vec<f64> = (start..end).map(|i| i as f64 * inv_sf).collect();
        let chans: Vec<Vec<f32>> = data.channels.iter()
            .map(|c| c.samples[start..end].to_vec())
            .collect();
        s.push(SIGNAL_ID, &chans, &ts)?;
    }
    for a in annotations {
        s.push_marker(MARKER_ID, a.onset_s, &a.text)?;
    }
    s.finish_stream(SIGNAL_ID)?;
    if !annotations.is_empty() { s.finish_stream(MARKER_ID)?; }
    Ok(())
}

/// Stream ids within an exported XDF. Per-file, so a fresh export always uses these.
const SIGNAL_ID: crate::io::xdf::header::StreamId = 1;
const MARKER_ID: crate::io::xdf::header::StreamId = 2;

/// Samples per Samples chunk on export — the same order as a real writer's bursts.
const XDF_EXPORT_CHUNK: usize = 256;

/// One stream of a multi-stream session export: its baked signal, the offset of its `t = 0`
/// on the session's shared clock (`origin_s`), and the name to record it under.
pub struct SessionStream {
    pub data:     ExportData,
    /// Session-clock offset (seconds): sample `i` lands at `origin_s + i / sfreq`, so several
    /// streams recorded at different times stay aligned.  This is each source's
    /// [`time_origin_s`](crate::io::SignalSource::time_origin_s).
    pub origin_s: f64,
    pub name:     String,
}

/// Write a whole session — several streams that share one clock — into ONE multi-stream XDF.
///
/// Unlike [`write_xdf`] (a single stream re-based to `t = 0`), each stream's samples are placed
/// at their **absolute** session time `origin_s + i / sfreq`, so the file preserves the
/// cross-stream alignment the panes show.  Each stream keeps its own rate and channel set (the
/// edits are already baked into each `ExportData`); XDF is natively multi-rate.  `annotations`
/// are the merged session markers, already on the session clock, written once as a marker
/// stream.  This is the file the plain [`write`]/[`write_xdf`] path can't produce: it exports
/// one stream, whereas a session is several on one timeline.
pub fn write_session(path: &Path, streams: &[SessionStream], annotations: &[Annotation]) -> Result<()> {
    use crate::io::xdf::write::XdfSpooler;
    use crate::signal::ChannelMeta;

    if streams.is_empty() { bail!("nothing to write (no streams)"); }
    if streams.iter().all(|s| s.data.channels.is_empty()) {
        bail!("nothing to write (no channels)");
    }

    let mut s = XdfSpooler::create(path)?;
    // Signal streams get ids 1..=N; the marker stream (if any) follows them, so ids never
    // collide however many streams the session has.
    let marker_id = SIGNAL_ID + streams.len() as crate::io::xdf::header::StreamId;

    // Declare every signal stream up front (a reader needs each header before its samples).
    for (k, ss) in streams.iter().enumerate() {
        let id = SIGNAL_ID + k as crate::io::xdf::header::StreamId;
        let meta: Vec<ChannelMeta> = ss.data.channels.iter()
            .map(|c| ChannelMeta {
                name: c.name.clone(),
                kind: c.kind,
                unit: c.unit.clone(),
                unit_declared: !c.unit.trim().is_empty(),
                group: c.kind.group().to_string(),
            })
            .collect();
        let kind = meta.first().map(|m| m.kind).unwrap_or_default();
        s.add_stream(id, &ss.name, &format!("{kind:?}"), ss.data.sfreq as f64, &meta)?;
    }
    if !annotations.is_empty() {
        s.add_marker_stream(marker_id, "Markers")?;
    }

    // Then the samples, each stream on its own absolute timeline.
    for (k, ss) in streams.iter().enumerate() {
        let id = SIGNAL_ID + k as crate::io::xdf::header::StreamId;
        let data = &ss.data;
        let inv_sf = if data.sfreq > 0.0 { 1.0 / data.sfreq as f64 } else { 0.0 };
        let n = check_uniform_len(data)?;
        for start in (0..n).step_by(XDF_EXPORT_CHUNK) {
            let end = (start + XDF_EXPORT_CHUNK).min(n);
            // Absolute session time: the stream's origin plus its within-stream offset.
            let ts: Vec<f64> = (start..end).map(|i| ss.origin_s + i as f64 * inv_sf).collect();
            let chans: Vec<Vec<f32>> = data.channels.iter()
                .map(|c| c.samples[start..end].to_vec())
                .collect();
            s.push(id, &chans, &ts)?;
        }
    }
    // Markers are already on the session clock (the caller converted each to absolute onset).
    for a in annotations {
        s.push_marker(marker_id, a.onset_s, &a.text)?;
    }

    for k in 0..streams.len() {
        s.finish_stream(SIGNAL_ID + k as crate::io::xdf::header::StreamId)?;
    }
    if !annotations.is_empty() { s.finish_stream(marker_id)?; }
    Ok(())
}


// ── BDF (BioSemi 24-bit; BDF+ continuous with an annotation channel) ───────────

fn write_bdf(path: &Path, data: &ExportData, annotations: &[Annotation]) -> Result<()> {
    let n_sig = data.channels.len();
    if n_sig == 0 { bail!("nothing to write (no channels)"); }
    let _ = check_uniform_len(data)?;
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

    let file = File::create(path).with_context(|| format!("creating {}", path.display()))?;
    let mut w = BufWriter::new(file);

    // Per-channel digital encoders (annotation channel uses the default grid).
    // When `bdf` is `None` (e.g. XDF, BrainVision, or live LSL exported to BDF),
    // derive a clean symmetric physical range covering the channel's actual samples
    // so signals larger than ±1.0 are never clipped, and round it to match the
    // 8-byte ASCII BDF header field exactly.
    let encoders: Vec<(f64, f64, i32, i32)> = (0..n_sig).map(|i| {
        if let Some(b) = data.channels[i].bdf {
            (b.phys_min, b.phys_max, b.dig_min, b.dig_max)
        } else {
            let max_abs = data.channels[i].samples.iter()
                .copied()
                .filter(|v| v.is_finite())
                .map(|v| (v as f64).abs())
                .fold(0.0f64, f64::max);
            let bound = if max_abs <= 1e-6 {
                1.0
            } else if max_abs >= 0.5 {
                (max_abs * 1.05).ceil()
            } else {
                // Keep small-amplitude channels (e.g. Volts) exact within 8 ASCII chars.
                let s = format!("{:.5}", max_abs * 1.05);
                s.parse::<f64>().unwrap_or(1.0).max(1e-5)
            };
            (-bound, bound, ANNO_DMIN, ANNO_DMAX)
        }
    }).collect();
    let units: Vec<&str> = data.channels.iter().map(|c| c.unit.as_str()).collect();
    let names: Vec<&str> = data.channels.iter().map(|c| c.name.as_str()).collect();

    // ── Header (main + signal headers) ────────────────────────────────────────
    write_bdf_header(&mut w, &BdfHeader {
        names: &names, units: &units, encoders: &encoders,
        n_per, rec_dur, anno_per, start: data.start.as_deref(), n_records,
    })?;

    // ── Data records ─────────────────────────────────────────────────────────
    for r in 0..n_records {
        let s0 = r * n_per;
        for (ch, &enc) in encoders.iter().enumerate() {
            let samples = &data.channels[ch].samples;
            for j in 0..n_per {
                let phys = samples.get(s0 + j).copied().unwrap_or(0.0);
                write_i24_le(&mut w, encode_dig(phys, enc))?;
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

/// Default BDF annotation-channel digital range (full signed 24-bit).
pub(crate) const ANNO_DMIN: i32 = -8_388_608;
pub(crate) const ANNO_DMAX: i32 =  8_388_607;

/// The fields a BDF+ header needs.  `encoders`/`units`/`names` cover the `n_sig` data
/// channels; the annotation channel is appended automatically.
pub(crate) struct BdfHeader<'a> {
    pub names:     &'a [&'a str],
    pub units:     &'a [&'a str],
    pub encoders:  &'a [(f64, f64, i32, i32)],
    pub n_per:     usize,
    pub rec_dur:   f64,
    pub anno_per:  usize,
    pub start:     Option<&'a str>,
    pub n_records: usize,
}


/// Write the 256-byte main header + `(n_sig + 1) × 256` signal headers.
pub(crate) fn write_bdf_header(w: &mut impl Write, h: &BdfHeader) -> std::io::Result<()> {
    let n_sig = h.names.len();
    let ns    = n_sig + 1; // + annotation channel

    // ── Main header (256 bytes) ──────────────────────────────────────────────
    let mut main = [b' '; 256];
    main[0] = 0xFF;
    main[1..8].copy_from_slice(b"BIOSEMI");
    field(&mut main[8..88],   "X");                       // patient id
    field(&mut main[88..168], "X");                       // recording id
    let (date, time) = start_fields(h.start);
    field(&mut main[168..176], &date);
    field(&mut main[176..184], &time);
    field(&mut main[184..192], &(256 * (ns + 1)).to_string());
    field(&mut main[192..236], "BDF+C");                  // continuous BDF+
    field(&mut main[236..244], &h.n_records.to_string());
    field(&mut main[244..252], &trim_num(h.rec_dur));
    field(&mut main[252..256], &ns.to_string());
    w.write_all(&main)?;

    // ── Signal headers ───────────────────────────────────────────────────────
    let enc = |i: usize| -> (f64, f64, i32, i32) {
        if i < n_sig { h.encoders[i] } else { (-1.0, 1.0, ANNO_DMIN, ANNO_DMAX) }
    };
    let mut shdr: Vec<u8> = Vec::with_capacity(256 * ns);
    for &name in h.names { push_field(&mut shdr, 16, name); }   // labels (16)
    push_field(&mut shdr, 16, "BDF Annotations");
    for _ in 0..ns { push_field(&mut shdr, 80, ""); }          // transducer (80)
    for &unit in h.units { push_field(&mut shdr, 8, unit); }    // physical dim (8)
    push_field(&mut shdr, 8, "");
    for i in 0..ns { push_field(&mut shdr, 8, &trim_num(enc(i).0)); }   // phys min
    for i in 0..ns { push_field(&mut shdr, 8, &trim_num(enc(i).1)); }   // phys max
    for i in 0..ns { push_field(&mut shdr, 8, &enc(i).2.to_string()); } // dig min
    for i in 0..ns { push_field(&mut shdr, 8, &enc(i).3.to_string()); } // dig max
    for _ in 0..ns { push_field(&mut shdr, 80, ""); }          // prefiltering (80)
    for _ in 0..n_sig { push_field(&mut shdr, 8, &h.n_per.to_string()); } // samples/rec
    push_field(&mut shdr, 8, &h.anno_per.to_string());
    for _ in 0..ns { push_field(&mut shdr, 32, ""); }          // reserved (32)
    w.write_all(&shdr)
}

/// Encode one physical sample to a clamped 24-bit digital value under `enc`
/// `(phys_min, phys_max, dig_min, dig_max)`.
pub(crate) fn encode_dig(phys: f32, enc: (f64, f64, i32, i32)) -> i32 {
    let (pmin, pmax, dmin, dmax) = enc;
    let gain = (pmax - pmin) / ((dmax - dmin) as f64).max(1e-30);
    let dig  = (dmin as f64 + (phys as f64 - pmin) / gain).round() as i32;
    dig.clamp(dmin, dmax)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::{BdfEncoding, ExportChannel, ExportData, SignalSource};
    use crate::io::bdf::BdfReader;
    use crate::signal::ChannelKind;

    // ── header/helper unit tests ──────────────────────────────────────────────

    #[test]
    fn trim_num_compacts_integers_and_fractions() {
        assert_eq!(trim_num(5.0),    "5");        // integral → no decimal point
        assert_eq!(trim_num(-3.0),   "-3");
        assert_eq!(trim_num(0.5),    "0.5");      // trailing zeros stripped
        assert_eq!(trim_num(0.25),   "0.25");
        assert_eq!(trim_num(1.5000), "1.5");
        assert!(trim_num(123456.789).len() <= 8, "must fit an 8-char BDF field");
    }

    #[test]
    fn field_pads_and_truncates() {
        let mut buf = [0u8; 4];
        field(&mut buf, "ab");
        assert_eq!(&buf, b"ab  ");           // space-padded
        field(&mut buf, "abcdef");
        assert_eq!(&buf, b"abcd");           // truncated to width
    }

    #[test]
    fn write_i24_le_little_endian_signed() {
        let mut out = Vec::new();
        write_i24_le(&mut out, 1).unwrap();
        write_i24_le(&mut out, -1).unwrap();
        write_i24_le(&mut out, 0).unwrap();
        assert_eq!(out, vec![0x01, 0x00, 0x00,  0xFF, 0xFF, 0xFF,  0x00, 0x00, 0x00]);
    }

    #[test]
    fn start_fields_reformats_or_defaults() {
        assert_eq!(start_fields(Some("2020-01-02 13:04:05")),
                   ("02.01.20".into(), "13.04.05".into()));
        assert_eq!(start_fields(None),         ("01.01.00".into(), "00.00.00".into()));
        assert_eq!(start_fields(Some("junk")), ("01.01.00".into(), "00.00.00".into()));
    }

    // ── full BDF write → read round-trip ──────────────────────────────────────

    fn ramp_export() -> ExportData {
        // ±1000 µV over the full signed-24-bit range ⇒ ≈ 1.2e-4 µV/LSB.
        let enc = BdfEncoding { phys_min: -1000.0, phys_max: 1000.0,
                                dig_min: -8_388_608, dig_max: 8_388_607 };
        let ch0: Vec<f32> = (0..10).map(|i| i as f32 * 50.0 - 200.0).collect(); // -200..+250
        let ch1: Vec<f32> = (0..10).map(|_| 123.5).collect();                   // constant
        ExportData {
            channels: vec![
                ExportChannel { name: "Fp1".into(), unit: "uV".into(), kind: ChannelKind::Eeg,
                                samples: ch0, bdf: Some(enc) },
                ExportChannel { name: "Fp2".into(), unit: "uV".into(), kind: ChannelKind::Eeg,
                                samples: ch1, bdf: Some(enc) },
            ],
            sfreq: 10.0,
            samples_per_record: 10,
            record_duration_s: 1.0,
            start: Some("2020-01-02 13:04:05".into()),
            n_samples: 10,
        }
    }

    #[test]
    fn bdf_round_trip_preserves_physical_uv_and_annotations() {
        let data = ramp_export();
        let anns = vec![crate::io::Annotation { onset_s: 0.4, duration_s: 0.2, text: "blink".into() }];

        let path = std::env::temp_dir().join(format!("phasic_writer_rt_{}.bdf", std::process::id()));
        write(&path, &data, &anns).expect("write bdf");

        let reader = BdfReader::open(&path).expect("reopen bdf");
        assert_eq!(SignalSource::format(&reader), "BDF");
        assert_eq!(SignalSource::channel_names(&reader), &["Fp1".to_string(), "Fp2".to_string()]);
        assert_eq!(SignalSource::sfreq(&reader), 10.0);
        assert_eq!(SignalSource::n_samples(&reader), 10);

        let got = reader.read_raw(0, 10);
        for (ch, orig) in data.channels.iter().enumerate() {
            for (i, &want) in orig.samples.iter().enumerate() {
                assert!((got[ch][i] - want).abs() < 0.5,
                        "ch{ch}[{i}]: got {} want {want}", got[ch][i]);
            }
        }

        // The event survives the annotation-channel encode/decode.
        let ra = SignalSource::annotations(&reader);
        assert_eq!(ra.len(), 1, "one annotation round-trips");
        assert!((ra[0].onset_s - 0.4).abs() < 1e-6);
        assert!((ra[0].duration_s - 0.2).abs() < 1e-6);
        assert_eq!(ra[0].text, "blink");

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn write_rejects_unknown_extension_and_empty_channels() {
        let data = ramp_export();
        let bad = std::env::temp_dir().join("phasic_writer.xyz");
        assert!(write(&bad, &data, &[]).is_err(), "unknown extension must error");

        let empty = ExportData { channels: vec![], ..ramp_export() };
        let p = std::env::temp_dir().join(format!("phasic_writer_empty_{}.bdf", std::process::id()));
        assert!(write(&p, &empty, &[]).is_err(), "no channels must error");
        let _ = std::fs::remove_file(&p);
    }

    // ── multi-stream session export (XDF, absolute clock) ─────────────────────

    /// A single-channel `ExportData` of `n` ramp samples at `sfreq`, values `base + i`.
    fn ramp_stream(name: &str, n: usize, sfreq: f32, base: f32) -> ExportData {
        let ch: Vec<f32> = (0..n).map(|i| base + i as f32).collect();
        ExportData {
            channels: vec![ExportChannel {
                name: name.into(), unit: "uV".into(), kind: ChannelKind::Eeg,
                samples: ch, bdf: None,
            }],
            sfreq, samples_per_record: 0, record_duration_s: 0.0, start: None, n_samples: n,
        }
    }

    /// A session export writes every stream into one XDF, each on its own rate, and preserves
    /// the inter-stream clock offset — the alignment `write_xdf` (single stream, re-based to 0)
    /// cannot express.  Markers on the session clock survive as a marker stream.
    #[test]
    fn session_export_preserves_streams_rates_and_relative_offset() {
        // Stream A anchors the session (origin 100.0); stream B starts 2 s later, at a
        // different rate — the exact multi-rate, staggered case a real session is.
        let streams = vec![
            SessionStream { data: ramp_stream("Fp1", 100, 100.0, 0.0),  origin_s: 100.0, name: "EEG".into() },
            SessionStream { data: ramp_stream("Ax",   50,  50.0, 500.0), origin_s: 102.0, name: "IMU".into() },
        ];
        // Two session-clock markers (absolute onsets, as the caller supplies them).
        let anns = vec![
            crate::io::Annotation { onset_s: 100.5, duration_s: 0.0, text: "cue".into() },
            crate::io::Annotation { onset_s: 103.0, duration_s: 0.0, text: "resp".into() },
        ];

        let path = std::env::temp_dir().join(format!("phasic_session_{}.xdf", std::process::id()));
        write_session(&path, &streams, &anns).expect("write session");

        let f = crate::io::xdf::read(&path, &[]).expect("reopen session");
        assert_eq!(f.streams.len(), 2, "both signal streams present (markers are not opened)");

        let eeg = &f.streams[0];
        assert_eq!(eeg.channel_names(), &["Fp1"]);
        assert_eq!(SignalSource::n_samples(eeg), 100);
        assert!((SignalSource::sfreq(eeg) - 100.0).abs() < 0.01);
        assert_eq!(eeg.read_raw(0, 3)[0], vec![0.0, 1.0, 2.0], "EEG samples intact");

        let imu = &f.streams[1];
        assert_eq!(imu.channel_names(), &["Ax"]);
        assert_eq!(SignalSource::n_samples(imu), 50);
        assert!((SignalSource::sfreq(imu) - 50.0).abs() < 0.01);
        assert_eq!(imu.read_raw(0, 3)[0], vec![500.0, 501.0, 502.0], "IMU samples intact");

        // The reader normalises the earliest stream to t=0, so the *relative* 2 s stagger is
        // what must survive — that's the whole point of writing absolute timestamps.
        assert!(SignalSource::time_origin_s(eeg).abs() < 1e-6,
                "earliest stream anchors at 0, got {}", SignalSource::time_origin_s(eeg));
        assert!((SignalSource::time_origin_s(imu) - 2.0).abs() < 1e-6,
                "the 2 s inter-stream offset survives, got {}", SignalSource::time_origin_s(imu));

        // Markers land relative to the same origin (100.0): 100.5 → 0.5, 103.0 → 3.0.
        assert_eq!(f.markers.len(), 2);
        assert_eq!(f.markers[0].text, "cue");
        assert!((f.markers[0].onset_s - 0.5).abs() < 1e-6, "got {}", f.markers[0].onset_s);
        assert_eq!(f.markers[1].text, "resp");
        assert!((f.markers[1].onset_s - 3.0).abs() < 1e-6, "got {}", f.markers[1].onset_s);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn session_export_rejects_empty() {
        let p = std::env::temp_dir().join(format!("phasic_session_empty_{}.xdf", std::process::id()));
        assert!(write_session(&p, &[], &[]).is_err(), "no streams must error");
        let only_empty = vec![SessionStream {
            data: ExportData { channels: vec![], ..ramp_stream("x", 0, 100.0, 0.0) },
            origin_s: 0.0, name: "e".into(),
        }];
        assert!(write_session(&p, &only_empty, &[]).is_err(), "all-empty channels must error");
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn ragged_channels_are_rejected_on_export() {
        let mut data = ramp_stream("A", 10, 100.0, 0.0);
        data.channels.push(ExportChannel {
            name: "B".into(), unit: "µV".into(), kind: ChannelKind::Eeg,
            samples: vec![0.0; 7], bdf: None,
        });
        let px = std::env::temp_dir().join(format!("phasic_ragged_{}.xdf", std::process::id()));
        let pb = std::env::temp_dir().join(format!("phasic_ragged_{}.bdf", std::process::id()));
        assert!(write(&px, &data, &[]).unwrap_err().to_string().contains("ragged channels"));
        assert!(write(&pb, &data, &[]).unwrap_err().to_string().contains("ragged channels"));
        let _ = std::fs::remove_file(&px);
        let _ = std::fs::remove_file(&pb);
    }

    #[test]
    fn bdf_export_without_source_encoding_scales_large_signals_without_clipping() {
        let samples: Vec<f32> = (0..100).map(|i| -95.0 + 1.9 * i as f32).collect();
        let data = ExportData {
            channels: vec![ExportChannel {
                name: "Oz".into(), unit: "uV".into(), kind: ChannelKind::Eeg,
                samples: samples.clone(), bdf: None,
            }],
            sfreq: 100.0,
            samples_per_record: 100,
            record_duration_s: 1.0,
            start: None,
            n_samples: 100,
        };
        let pb = std::env::temp_dir().join(format!("phasic_bdf_autoscale_{}.bdf", std::process::id()));
        write(&pb, &data, &[]).expect("write bdf");
        let reader = crate::io::bdf::BdfReader::open(&pb).expect("read back bdf");
        let got = reader.read_raw(0, 100);
        for (&a, &b) in samples.iter().zip(&got[0]) {
            assert!((a - b).abs() < 1e-3, "clipped or mis-scaled: wrote {a}, read {b}");
        }
        let _ = std::fs::remove_file(&pb);
    }
}
