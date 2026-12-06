//! BrainVision Core Data Format 1.0 reader (`.vhdr` + `.eeg` + optional `.vmrk`).
//!
//! Opens the `.vhdr` text header, resolves the companion binary `.eeg` data file and
//! optional `.vmrk` marker file in the same directory, and memory-maps the `.eeg` payload
//! so multi-gigabyte recordings open in milliseconds.
//!
//! Supports `BINARY` data in both `MULTIPLEXED` and `VECTORIZED` orientations and all
//! three standard sample formats: `INT_16`, `UINT_16`, and `IEEE_FLOAT_32`.

use std::fs::File;
use std::path::{Path, PathBuf};
use anyhow::{anyhow, bail, Context, Result};
use memmap2::Mmap;
use rayon::prelude::*;
use crate::data::PlotCache;
use crate::io::{Annotation, ExportChannel, ExportData, FiniteSource, SignalSource};
use crate::signal::ChannelMeta;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Orientation {
    Multiplexed,
    Vectorized,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BinaryFormat {
    Int16,
    Uint16,
    Float32,
}

impl BinaryFormat {
    fn byte_width(self) -> usize {
        match self {
            BinaryFormat::Int16 | BinaryFormat::Uint16 => 2,
            BinaryFormat::Float32 => 4,
        }
    }
}

/// Memory-mapped BrainVision recording (`.vhdr` / `.eeg` / `.vmrk`).
pub struct BrainVisionReader {
    mmap:        Mmap,
    file_size:   u64,
    sfreq:       f32,
    n_samples:   usize,
    orientation: Orientation,
    bin_fmt:     BinaryFormat,
    names:       Vec<String>,
    /// Per-channel multiplier into display physical units (resolution × unit scale).
    scales:      Vec<f32>,
    meta:        Vec<ChannelMeta>,
    annotations: Vec<Annotation>,
    start_time:  Option<String>,
    warnings:    Vec<String>,
}

/// Read a BrainVision `.vhdr` or `.vmrk` text file as UTF-8, falling back to
/// Windows-1252 / ISO-8859-1 when legacy BrainProducts `Codepage=ANSI` files
/// contain raw `0xB5` (`µ`) or similar Latin-1 bytes.
fn read_text_utf8_or_latin1(path: &Path) -> Result<String> {
    let bytes = std::fs::read(path)
        .with_context(|| format!("reading {}", path.display()))?;
    match String::from_utf8(bytes) {
        Ok(s) => Ok(s),
        Err(e) => Ok(e.into_bytes().into_iter().map(win1252_char).collect()),
    }
}

fn win1252_char(b: u8) -> char {
    match b {
        0x80 => '€', 0x82 => '‚', 0x83 => 'ƒ', 0x84 => '„', 0x85 => '…',
        0x86 => '†', 0x87 => '‡', 0x88 => 'ˆ', 0x89 => '‰', 0x8A => 'Š',
        0x8B => '‹', 0x8C => 'Œ', 0x8E => 'Ž', 0x91 => '‘', 0x92 => '’',
        0x93 => '“', 0x94 => '”', 0x95 => '•', 0x96 => '–', 0x97 => '—',
        0x98 => '˜', 0x99 => '™', 0x9A => 'š', 0x9B => '›', 0x9C => 'œ',
        0x9E => 'ž', 0x9F => 'Ÿ',
        _ => b as char,
    }
}

impl BrainVisionReader {
    /// Open a BrainVision recording from its `.vhdr` header path.
    pub fn open(vhdr_path: &Path) -> Result<Self> {
        let text = read_text_utf8_or_latin1(vhdr_path)?;
        let dir = vhdr_path.parent().unwrap_or_else(|| Path::new("."));

        let mut section = String::new();
        let mut data_file: Option<String> = None;
        let mut marker_file: Option<String> = None;
        let mut data_format = String::from("BINARY");
        let mut orientation = Orientation::Multiplexed;
        let mut n_channels: Option<usize> = None;
        let mut sampling_interval_us: Option<f64> = None;
        let mut bin_fmt = BinaryFormat::Int16;
        let mut ch_entries: Vec<(usize, String, f64, String)> = Vec::new();

        for raw_line in text.lines() {
            let line = raw_line.trim_start_matches('\u{feff}').trim();
            if line.is_empty() || line.starts_with(';') {
                continue;
            }
            if line.starts_with('[') && line.ends_with(']') {
                section = line[1..line.len() - 1].trim().to_ascii_lowercase();
                continue;
            }
            let Some((k, v)) = line.split_once('=') else { continue };
            let key = k.trim();
            let val = v.trim();
            match section.as_str() {
                "common infos" => match key.to_ascii_lowercase().as_str() {
                    "datafile" => data_file = Some(val.to_string()),
                    "markerfile" => if !val.is_empty() { marker_file = Some(val.to_string()); },
                    "dataformat" => data_format = val.to_ascii_uppercase(),
                    "dataorientation" => match val.to_ascii_uppercase().as_str() {
                        "MULTIPLEXED" => orientation = Orientation::Multiplexed,
                        "VECTORIZED"  => orientation = Orientation::Vectorized,
                        other => bail!("unsupported BrainVision DataOrientation '{other}'"),
                    },
                    "numberofchannels" => {
                        n_channels = Some(val.parse::<usize>()
                            .with_context(|| format!("invalid NumberOfChannels '{val}'"))?);
                    }
                    "samplinginterval" => {
                        sampling_interval_us = Some(val.parse::<f64>()
                            .with_context(|| format!("invalid SamplingInterval '{val}'"))?);
                    }
                    _ => {}
                },
                "binary infos" => {
                    if key.eq_ignore_ascii_case("binaryformat") {
                        bin_fmt = match val.to_ascii_uppercase().as_str() {
                            "INT_16"        => BinaryFormat::Int16,
                            "UINT_16"       => BinaryFormat::Uint16,
                            "IEEE_FLOAT_32" => BinaryFormat::Float32,
                            other => bail!("unsupported BrainVision BinaryFormat '{other}'"),
                        };
                    }
                }
                "channel infos" => {
                    if let Some(num_str) = key.strip_prefix("Ch").or_else(|| key.strip_prefix("ch")) {
                        if let Ok(idx1) = num_str.parse::<usize>() {
                            if idx1 >= 1 {
                                let parts: Vec<&str> = val.split(',').collect();
                                let name = unescape_bv(parts.first().copied().unwrap_or("")).trim().to_string();
                                let res = parts.get(2)
                                    .map(|s| s.trim())
                                    .filter(|s| !s.is_empty())
                                    .and_then(|s| s.parse::<f64>().ok())
                                    .unwrap_or(1.0);
                                let unit = parts.get(3).map(|s| s.trim()).unwrap_or("");
                                ch_entries.push((idx1 - 1, name, res, unit.to_string()));
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        if data_format != "BINARY" {
            bail!("unsupported BrainVision DataFormat '{data_format}' (only BINARY is supported)");
        }
        let n_ch = n_channels.filter(|&n| n > 0)
            .ok_or_else(|| anyhow!("BrainVision header missing valid NumberOfChannels"))?;
        let dt_us = sampling_interval_us.filter(|&dt| dt.is_finite() && dt > 0.0)
            .ok_or_else(|| anyhow!("BrainVision header missing valid SamplingInterval"))?;
        let sfreq = (1_000_000.0 / dt_us) as f32;

        // Resolve channel names, resolutions, and units in 0..n_ch order.
        // Per BrainVision Core Data Format, an omitted/blank 4th field defaults to µV,
        // while an explicit dimensionless tag ("n/a", "1", "unitless", "none") stays empty.
        let mut names: Vec<String> = (0..n_ch).map(|i| format!("Ch{}", i + 1)).collect();
        let mut resolutions = vec![1.0f64; n_ch];
        let mut units = vec![String::from("µV"); n_ch];
        for (idx, name, res, unit) in ch_entries {
            if idx < n_ch {
                if !name.is_empty() { names[idx] = name; }
                if res.is_finite() && res != 0.0 { resolutions[idx] = res; }
                if !unit.is_empty() { units[idx] = normalize_unit(&unit); }
            }
        }
        let meta: Vec<ChannelMeta> = names.iter().zip(&units)
            .map(|(n, u)| ChannelMeta::resolve_file(n, u))
            .collect();
        // Match Phasic's display space: EEG/voltage channels scale into µV via `uv_factor`.
        let scales: Vec<f32> = resolutions.iter().zip(&meta)
            .map(|(&res, m)| (res * crate::signal::uv_factor(&m.unit)) as f32)
            .collect();

        // Locate the companion `.eeg` file (declared name, or `<stem>.eeg` fallback if renamed).
        let eeg_path = resolve_companion(dir, vhdr_path, data_file.as_deref(), "eeg")
            .ok_or_else(|| anyhow!(
                "BrainVision data file not found (declared: {:?})",
                data_file
            ))?;
        let file = File::open(&eeg_path)
            .with_context(|| format!("opening {}", eeg_path.display()))?;
        let file_size = file.metadata().map(|m| m.len()).unwrap_or(0);
        // SAFETY: read-only mapping of an immutable recording file; mirrors `BdfReader`.
        let mmap = unsafe { Mmap::map(&file) }
            .with_context(|| format!("mapping {}", eeg_path.display()))?;

        let frame_bytes = n_ch * bin_fmt.byte_width();
        let n_samples = if frame_bytes > 0 { mmap.len() / frame_bytes } else { 0 };
        let mut warnings = Vec::new();
        if frame_bytes > 0 && mmap.len() % frame_bytes != 0 {
            warnings.push(format!(
                "Data file has {} trailing bytes (truncated final frame ignored)",
                mmap.len() % frame_bytes
            ));
        }

        // Optional `.vmrk` marker file.
        let (annotations, start_time) = match resolve_companion(dir, vhdr_path, marker_file.as_deref(), "vmrk") {
            Some(vmrk_path) => match read_text_utf8_or_latin1(&vmrk_path) {
                Ok(vmrk_txt) => parse_vmrk(&vmrk_txt, sfreq as f64),
                Err(e) => {
                    warnings.push(format!("Could not read marker file {}: {e}", vmrk_path.display()));
                    (Vec::new(), None)
                }
            },
            None => (Vec::new(), None),
        };

        Ok(Self {
            mmap,
            file_size,
            sfreq,
            n_samples,
            orientation,
            bin_fmt,
            names,
            scales,
            meta,
            annotations,
            start_time,
            warnings,
        })
    }

    #[inline]
    fn sample_at(&self, ch: usize, i: usize) -> f32 {
        let w = self.bin_fmt.byte_width();
        let off = match self.orientation {
            Orientation::Multiplexed => (i * self.names.len() + ch) * w,
            Orientation::Vectorized  => (ch * self.n_samples + i) * w,
        };
        let b = &self.mmap[off..off + w];
        let raw = match self.bin_fmt {
            BinaryFormat::Int16   => i16::from_le_bytes([b[0], b[1]]) as f32,
            BinaryFormat::Uint16  => u16::from_le_bytes([b[0], b[1]]) as f32,
            BinaryFormat::Float32 => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        };
        raw * self.scales[ch]
    }
}

impl SignalSource for BrainVisionReader {
    fn duration_s(&self) -> f64 { self.n_samples as f64 / self.sfreq as f64 }
    fn sfreq(&self) -> f32 { self.sfreq }
    fn channel_names(&self) -> &[String] { &self.names }
    fn format(&self) -> &'static str { "BrainVision" }
    fn start_time(&self) -> Option<String> { self.start_time.clone() }
    fn warnings(&self) -> &[String] { &self.warnings }
    fn annotations(&self) -> Vec<Annotation> { self.annotations.clone() }
    fn n_samples(&self) -> usize { self.n_samples }
    fn channel_meta(&self) -> Option<&[ChannelMeta]> { Some(&self.meta) }

    fn window_bytes(&self, t_start: f64, t_end: f64) -> usize {
        let (i0, i1) = crate::io::sample_range(self.sfreq, self.n_samples, t_start, t_end);
        (i1 - i0) * self.names.len() * self.bin_fmt.byte_width()
    }

    fn read_raw(&self, i0: usize, i1: usize) -> Vec<Vec<f32>> {
        let i0 = i0.min(self.n_samples);
        let i1 = i1.min(self.n_samples).max(i0);
        let n = i1 - i0;
        let n_ch = self.names.len();
        let mut out = vec![vec![0.0f32; n]; n_ch];
        match self.orientation {
            Orientation::Multiplexed => {
                for (k, i) in (i0..i1).enumerate() {
                    for ch in 0..n_ch {
                        out[ch][k] = self.sample_at(ch, i);
                    }
                }
            }
            Orientation::Vectorized => {
                for (ch, dst) in out.iter_mut().enumerate() {
                    for (k, i) in (i0..i1).enumerate() {
                        dst[k] = self.sample_at(ch, i);
                    }
                }
            }
        }
        out
    }

    fn decode_view_fast(
        &self,
        t_start: f64,
        t_end: f64,
        target_points: usize,
        fixed_row_height: Option<f64>,
    ) -> PlotCache {
        let dur = self.duration_s();
        let (i0, i1) = crate::io::sample_range(self.sfreq, self.n_samples, t_start, t_end);
        let n_raw = i1 - i0;
        if n_raw == 0 {
            let rh = fixed_row_height.unwrap_or(100.0);
            return crate::data::empty_cache(&self.names, self.sfreq, dur, rh);
        }

        let bins        = (target_points / 2).max(1);
        let raw_per_bin = n_raw.div_ceil(bins);
        let envelope    = raw_per_bin >= 2;
        let inv_sf      = 1.0 / self.sfreq as f64;
        let n_ch        = self.names.len();

        let traces: Vec<Vec<f32>> = (0..n_ch).into_par_iter().map(|ch| {
            if envelope {
                let mut out = Vec::with_capacity(n_raw.div_ceil(raw_per_bin) * 2);
                let mut s = 0;
                while s < n_raw {
                    let e = (s + raw_per_bin).min(n_raw);
                    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
                    let (mut lo_at, mut hi_at) = (0usize, 0usize);
                    for k in s..e {
                        let v = self.sample_at(ch, i0 + k);
                        if v < lo { lo = v; lo_at = k; }
                        if v > hi { hi = v; hi_at = k; }
                    }
                    let (a, b) = crate::data::in_time_order(lo, lo_at, hi, hi_at);
                    out.push(a);
                    out.push(b);
                    s = e;
                }
                out
            } else {
                (i0..i1).map(|i| self.sample_at(ch, i)).collect()
            }
        }).collect();

        let t_base     = i0 as f64 * inv_sf;
        let timestamps = crate::io::view_timestamps(t_base, inv_sf, n_raw, raw_per_bin, envelope);
        let n_points   = crate::data::view_n_points(n_raw, raw_per_bin, envelope);
        let mut samples = vec![0.0f32; n_ch * n_points];
        for (ch, trace) in traces.iter().enumerate() {
            let dst = &mut samples[ch * n_points..(ch + 1) * n_points];
            let n = trace.len().min(n_points);
            dst[..n].copy_from_slice(&trace[..n]);
        }
        crate::data::assemble_cache(
            &self.names, timestamps, samples, n_points, self.sfreq, dur, fixed_row_height,
        )
    }
}

impl FiniteSource for BrainVisionReader {
    fn file_size(&self) -> u64 { self.file_size }

    fn export(&self) -> ExportData {
        let raw = self.read_raw(0, self.n_samples);
        let channels = raw.into_iter().enumerate().map(|(ch, mut samples)| {
            let m = &self.meta[ch];
            let k = crate::signal::uv_factor(&m.unit) as f32;
            if k != 1.0 && k != 0.0 {
                for v in &mut samples { *v /= k; }
            }
            ExportChannel {
                name: m.name.clone(),
                unit: m.unit.clone(),
                kind: m.kind,
                samples,
                bdf: None,
            }
        }).collect();
        ExportData {
            channels,
            sfreq: self.sfreq,
            samples_per_record: 0,
            record_duration_s: 0.0,
            start: self.start_time.clone(),
            n_samples: self.n_samples,
        }
    }
}

/// Resolve a companion `.eeg` or `.vmrk` path next to `vhdr_path`: tries the filename
/// declared in the header first, then falls back to `<vhdr_stem>.<fallback_ext>` (common
/// when a BIDS/OpenNeuro file was renamed without editing the `.vhdr` text).
fn resolve_companion(
    dir: &Path,
    vhdr_path: &Path,
    declared: Option<&str>,
    fallback_ext: &str,
) -> Option<PathBuf> {
    if let Some(name) = declared {
        let p = dir.join(name);
        if p.is_file() { return Some(p); }
        // Strip Windows/Unix directory prefix if the header stored a path.
        if let Some(base) = name.rsplit(['/', '\\']).next() {
            let p2 = dir.join(base);
            if p2.is_file() { return Some(p2); }
        }
    }
    let fallback = vhdr_path.with_extension(fallback_ext);
    fallback.is_file().then_some(fallback)
}

fn unescape_bv(s: &str) -> String {
    s.replace("\\1", ",")
}

fn normalize_unit(u: &str) -> String {
    match u.trim().to_ascii_lowercase().as_str() {
        "" | "µv" | "μv" | "uv"              => "µV".to_string(),
        // Keep an explicit dimensionless marker ("n/a") so `ChannelMeta::resolve_file`
        // treats the unit as declared and canonicalises it to `""` rather than falling
        // back to `Misc`'s default `"a.u."`.
        "n/a" | "1" | "unitless" | "none"    => "n/a".to_string(),
        _                                    => u.trim().to_string(),
    }
}

/// Parse a BrainVision `.vmrk` marker file into `(annotations, start_time)`.
fn parse_vmrk(text: &str, sfreq: f64) -> (Vec<Annotation>, Option<String>) {
    let mut in_markers = false;
    let mut anns = Vec::new();
    let mut start_time = None;
    for raw_line in text.lines() {
        let line = raw_line.trim_start_matches('\u{feff}').trim();
        if line.is_empty() || line.starts_with(';') { continue; }
        if line.starts_with('[') && line.ends_with(']') {
            in_markers = line[1..line.len() - 1].trim().eq_ignore_ascii_case("marker infos");
            continue;
        }
        if !in_markers { continue; }
        let Some((k, v)) = line.split_once('=') else { continue };
        if !k.trim().starts_with("Mk") && !k.trim().starts_with("mk") { continue; }
        let parts: Vec<&str> = v.split(',').collect();
        if parts.len() < 3 { continue; }
        let ty   = unescape_bv(parts[0].trim());
        let desc = unescape_bv(parts[1].trim());
        let pos: usize = parts[2].trim().parse().unwrap_or(1);
        let size: usize = parts.get(3).and_then(|s| s.trim().parse().ok()).unwrap_or(0);
        // `New Segment` carries the recording start timestamp in field 6 (`YYYYMMDDHHMMSSuuuuuu`).
        if ty.eq_ignore_ascii_case("new segment") {
            if let Some(date) = parts.get(5).map(|s| s.trim()).filter(|s| s.len() >= 14) {
                start_time.get_or_insert_with(|| format!(
                    "{}-{}-{} {}:{}:{}",
                    &date[0..4], &date[4..6], &date[6..8],
                    &date[8..10], &date[10..12], &date[12..14],
                ));
            }
            if desc.is_empty() { continue; }
        }
        let onset_s = pos.saturating_sub(1) as f64 / sfreq.max(1e-6);
        let duration_s = if size > 1 { size as f64 / sfreq.max(1e-6) } else { 0.0 };
        let text = match (ty.is_empty(), desc.is_empty()) {
            (false, false) => format!("{ty}: {desc}"),
            (true,  false) => desc,
            (false, true)  => ty,
            (true,  true)  => continue,
        };
        anns.push(Annotation { onset_s, duration_s, text });
    }
    anns.sort_by(|a, b| a.onset_s.total_cmp(&b.onset_s));
    (anns, start_time)
}

// ── Writer (.vhdr + .eeg + .vmrk) ─────────────────────────────────────────────

/// Escape commas as `\1` per the BrainVision Core Data Format specification.
fn bv_escape(s: &str) -> String {
    s.replace(',', "\\1").replace(['\r', '\n'], " ")
}

/// Format an ISO-like start timestamp (`"YYYY-MM-DD HH:MM:SS"`) into BrainVision's
/// 20-digit `YYYYMMDDHHMMSSffffff` form, returning an empty string if unparseable.
fn bv_start_date(start: Option<&str>) -> String {
    let Some(s) = start else { return String::new() };
    let digits: String = s.chars().filter(|c| c.is_ascii_digit()).collect();
    if digits.len() >= 14 {
        format!("{}000000", &digits[..14])
    } else {
        String::new()
    }
}

/// Write `data` + `annotations` as a BrainVision Core Data Format 1.0 trio
/// (`.vhdr` header, `.eeg` `IEEE_FLOAT_32` multiplexed binary payload, and `.vmrk`
/// marker file) next to `vhdr_path`.
pub fn write(vhdr_path: &Path, data: &ExportData, annotations: &[Annotation]) -> Result<()> {
    use std::io::{BufWriter, Write};

    let n_ch = data.channels.len();
    if n_ch == 0 {
        bail!("nothing to write (no channels)");
    }
    if !(data.sfreq.is_finite() && data.sfreq > 0.0) {
        bail!("invalid sample rate for BrainVision export: {}", data.sfreq);
    }
    let expected = data.channels[0].samples.len();
    for ch in &data.channels[1..] {
        if ch.samples.len() != expected {
            bail!(
                "ragged channels on export: '{}' has {} samples, expected {} (from '{}')",
                ch.name, ch.samples.len(), expected, data.channels[0].name,
            );
        }
    }
    let n_samples = data.n_samples.min(expected);

    let eeg_path = vhdr_path.with_extension("eeg");
    let vmrk_path = vhdr_path.with_extension("vmrk");
    let eeg_name = eeg_path.file_name().and_then(|s| s.to_str())
        .ok_or_else(|| anyhow!("invalid BrainVision .eeg path"))?;
    let vmrk_name = vmrk_path.file_name().and_then(|s| s.to_str())
        .ok_or_else(|| anyhow!("invalid BrainVision .vmrk path"))?;

    // 1. Binary `.eeg` — MULTIPLEXED IEEE_FLOAT_32 little-endian (lossless f32).
    {
        let f = File::create(&eeg_path)
            .with_context(|| format!("creating {}", eeg_path.display()))?;
        let mut w = BufWriter::new(f);
        for i in 0..n_samples {
            for ch in &data.channels {
                w.write_all(&ch.samples[i].to_le_bytes())?;
            }
        }
        w.flush()?;
    }

    // 2. Header `.vhdr`.
    {
        let f = File::create(vhdr_path)
            .with_context(|| format!("creating {}", vhdr_path.display()))?;
        let mut w = BufWriter::new(f);
        let interval_us = 1_000_000.0 / data.sfreq as f64;
        writeln!(w, "Brain Vision Data Exchange Header File Version 1.0")?;
        writeln!(w, "; Exported by Phasic")?;
        writeln!(w)?;
        writeln!(w, "[Common Infos]")?;
        writeln!(w, "Codepage=UTF-8")?;
        writeln!(w, "DataFile={eeg_name}")?;
        writeln!(w, "MarkerFile={vmrk_name}")?;
        writeln!(w, "DataFormat=BINARY")?;
        writeln!(w, "DataOrientation=MULTIPLEXED")?;
        writeln!(w, "NumberOfChannels={n_ch}")?;
        writeln!(w, "SamplingInterval={interval_us:.6}")?;
        writeln!(w)?;
        writeln!(w, "[Binary Infos]")?;
        writeln!(w, "BinaryFormat=IEEE_FLOAT_32")?;
        writeln!(w)?;
        writeln!(w, "[Channel Infos]")?;
        writeln!(w, "; Each entry: Ch<Channel number>=<Name>,<Reference channel name>,<Resolution in \"Unit\">,<Unit>")?;
        for (i, ch) in data.channels.iter().enumerate() {
            let name = bv_escape(&ch.name);
            // BrainVision treats an empty 4th field as µV, so write explicit "n/a"
            // for dimensionless/normalized channels to preserve unitlessness on reopen.
            let unit = if ch.unit.trim().is_empty() { "n/a" } else { ch.unit.trim() };
            writeln!(w, "Ch{}={},,1,{}", i + 1, name, bv_escape(unit))?;
        }
        w.flush()?;
    }

    // 3. Markers `.vmrk`.
    {
        let f = File::create(&vmrk_path)
            .with_context(|| format!("creating {}", vmrk_path.display()))?;
        let mut w = BufWriter::new(f);
        writeln!(w, "Brain Vision Data Exchange Marker File, Version 1.0")?;
        writeln!(w)?;
        writeln!(w, "[Common Infos]")?;
        writeln!(w, "Codepage=UTF-8")?;
        writeln!(w, "DataFile={eeg_name}")?;
        writeln!(w)?;
        writeln!(w, "[Marker Infos]")?;
        writeln!(w, "; Each entry: Mk<Marker number>=<Type>,<Description>,<Position in data points>,<Size in data points>,<Channel number (0 = marker is related to all channels)>")?;
        let date = bv_start_date(data.start.as_deref());
        if date.is_empty() {
            writeln!(w, "Mk1=New Segment,,1,1,0")?;
        } else {
            writeln!(w, "Mk1=New Segment,,1,1,0,{date}")?;
        }
        let sf = data.sfreq as f64;
        for (idx, a) in annotations.iter().enumerate() {
            let pos = (a.onset_s.max(0.0) * sf).round() as usize + 1;
            let size = (a.duration_s.max(0.0) * sf).round().max(1.0) as usize;
            let (ty, desc) = match a.text.split_once(": ") {
                Some((t, d)) if !t.is_empty() => (t, d),
                _ => ("Comment", a.text.as_str()),
            };
            writeln!(w, "Mk{}={},{},{},{},0", idx + 2, bv_escape(ty), bv_escape(desc), pos, size)?;
        }
        w.flush()?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp_dir(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("phasic_bv_{tag}_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&p);
        p
    }

    #[test]
    fn reads_multiplexed_int16_and_vmrk() {
        let dir = tmp_dir("mux_i16");
        let vhdr = dir.join("rec.vhdr");
        let eeg  = dir.join("rec.eeg");
        let vmrk = dir.join("rec.vmrk");

        std::fs::write(&vhdr, "\
Brain Vision Data Exchange Header File Version 1.0
[Common Infos]
DataFile=rec.eeg
MarkerFile=rec.vmrk
DataFormat=BINARY
DataOrientation=MULTIPLEXED
NumberOfChannels=2
SamplingInterval=4000

[Binary Infos]
BinaryFormat=INT_16

[Channel Infos]
Ch1=Fp1,,0.5,µV
Ch2=Cz,,0.1,µV
").unwrap();

        std::fs::write(&vmrk, "\
Brain Vision Data Exchange Marker File, Version 1.0
[Marker Infos]
Mk1=New Segment,,1,1,0,20261130120000000000
Mk2=Stimulus,S  1,251,1,0
").unwrap();

        // 500 samples × 2 channels: ch0 = 20 (→ 10.0 µV), ch1 = -50 (→ -5.0 µV).
        let mut bytes = Vec::with_capacity(500 * 4);
        for _ in 0..500 {
            bytes.extend_from_slice(&20i16.to_le_bytes());
            bytes.extend_from_slice(&(-50i16).to_le_bytes());
        }
        std::fs::write(&eeg, &bytes).unwrap();

        let r = BrainVisionReader::open(&vhdr).unwrap();
        assert_eq!(r.format(), "BrainVision");
        assert!((r.sfreq() - 250.0).abs() < 1e-3);
        assert_eq!(r.n_samples(), 500);
        assert_eq!(r.channel_names(), &["Fp1", "Cz"]);
        assert_eq!(r.start_time().as_deref(), Some("2026-11-30 12:00:00"));
        let raw = r.read_raw(0, 3);
        assert_eq!(raw[0], vec![10.0, 10.0, 10.0]);
        assert_eq!(raw[1], vec![-5.0, -5.0, -5.0]);
        let anns = r.annotations();
        assert_eq!(anns.len(), 1);
        assert_eq!(anns[0].text, "Stimulus: S  1");
        assert!((anns[0].onset_s - 1.0).abs() < 1e-6);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn reads_vectorized_float32_and_decodes() {
        let dir = tmp_dir("vec_f32");
        let vhdr = dir.join("vec.vhdr");
        let eeg  = dir.join("vec.eeg");

        std::fs::write(&vhdr, "\
[Common Infos]
DataFile=vec.eeg
DataFormat=BINARY
DataOrientation=VECTORIZED
NumberOfChannels=2
SamplingInterval=10000

[Binary Infos]
BinaryFormat=IEEE_FLOAT_32

[Channel Infos]
Ch1=O1,,1.0,µV
Ch2=O2,,2.0,µV
").unwrap();

        let mut bytes = Vec::new();
        for i in 0..100 { bytes.extend_from_slice(&(i as f32).to_le_bytes()); }
        for i in 0..100 { bytes.extend_from_slice(&(i as f32).to_le_bytes()); }
        std::fs::write(&eeg, &bytes).unwrap();

        let r = BrainVisionReader::open(&vhdr).unwrap();
        assert!((r.sfreq() - 100.0).abs() < 1e-3);
        assert_eq!(r.n_samples(), 100);
        let raw = r.read_raw(10, 13);
        assert_eq!(raw[0], vec![10.0, 11.0, 12.0]);
        assert_eq!(raw[1], vec![20.0, 22.0, 24.0]);
        let cache = r.decode_view_fast(0.0, 1.0, 200, None);
        assert_eq!(cache.n_channels, 2);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn write_and_read_round_trip() {
        let dir = tmp_dir("roundtrip");
        let vhdr = dir.join("out.vhdr");

        let data = ExportData {
            channels: vec![
                ExportChannel {
                    name: "Fp1".into(),
                    unit: "µV".into(),
                    kind: crate::signal::ChannelKind::Eeg,
                    samples: vec![1.5, -2.25, 3.75, 0.0],
                    bdf: None,
                },
                ExportChannel {
                    name: "Ch,2".into(),
                    unit: "mV".into(),
                    kind: crate::signal::ChannelKind::Ecg,
                    samples: vec![0.1, 0.2, 0.3, 0.4],
                    bdf: None,
                },
            ],
            sfreq: 200.0,
            n_samples: 4,
            samples_per_record: 200,
            record_duration_s: 1.0,
            start: Some("2026-11-30 13:00:00".into()),
        };
        let anns = vec![
            Annotation { onset_s: 0.01, duration_s: 0.0, text: "Stimulus: S 1".into() },
            Annotation { onset_s: 0.015, duration_s: 0.01, text: "Blink, eye".into() },
        ];

        write(&vhdr, &data, &anns).unwrap();
        let r = BrainVisionReader::open(&vhdr).unwrap();
        assert!((r.sfreq() - 200.0).abs() < 1e-3);
        assert_eq!(r.n_samples(), 4);
        assert_eq!(r.channel_names(), &["Fp1", "Ch,2"]);
        assert_eq!(r.start_time().as_deref(), Some("2026-11-30 13:00:00"));
        let raw = r.read_raw(0, 4);
        assert_eq!(raw[0], vec![1.5, -2.25, 3.75, 0.0]);
        // `mV` in the header is converted to µV on read (×1000).
        assert_eq!(raw[1], vec![100.0, 200.0, 300.0, 400.0]);
        let back_anns = r.annotations();
        assert_eq!(back_anns.len(), 2);
        assert_eq!(back_anns[0].text, "Stimulus: S 1");
        assert!((back_anns[0].onset_s - 0.01).abs() < 1e-6);
        assert_eq!(back_anns[1].text, "Comment: Blink, eye");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn round_trip_preserves_multimodal_kinds_unitless_channels_start_time_and_latin1() {
        use crate::signal::ChannelKind;
        let dir = tmp_dir("multimodal_latin1");
        let vhdr = dir.join("psg.vhdr");

        let data = ExportData {
            channels: vec![
                ExportChannel { name: "Fp1".into(), unit: "µV".into(), kind: ChannelKind::Eeg, samples: vec![10.0, -10.0], bdf: None },
                ExportChannel { name: "ECG".into(), unit: "mV".into(), kind: ChannelKind::Ecg, samples: vec![0.5, -0.5], bdf: None },
                ExportChannel { name: "SaO2".into(), unit: "%".into(), kind: ChannelKind::Spo2, samples: vec![98.0, 97.0], bdf: None },
                ExportChannel { name: "ZNorm".into(), unit: "".into(), kind: ChannelKind::Misc, samples: vec![1.5, -1.5], bdf: None },
            ],
            sfreq: 200.0,
            n_samples: 2,
            samples_per_record: 0,
            record_duration_s: 0.0,
            start: Some("2026-12-06 10:20:30".into()),
        };
        write(&vhdr, &data, &[]).unwrap();

        let r = BrainVisionReader::open(&vhdr).unwrap();
        let meta = r.channel_meta().unwrap();
        assert_eq!(meta[0].kind, ChannelKind::Eeg);
        assert_eq!(meta[1].kind, ChannelKind::Ecg, "ECG must not be coerced to EEG");
        assert_eq!(meta[2].kind, ChannelKind::Spo2, "SaO2 must not be coerced to EEG");
        assert_eq!(meta[3].unit, "", "normalized unitless channel must not become µV");
        let exp = r.export();
        assert_eq!(exp.start.as_deref(), Some("2026-12-06 10:20:30"), "export() must preserve start_time");

        // Verify legacy BrainProducts Latin-1 / Windows-1252 (0xB5 = µ) `.vhdr` opens cleanly.
        let vhdr_l1 = dir.join("latin1.vhdr");
        let mut l1_bytes = b"Brain Vision Data Exchange Header File Version 1.0\n\
            [Common Infos]\nDataFile=psg.eeg\nDataFormat=BINARY\nDataOrientation=MULTIPLEXED\n\
            NumberOfChannels=4\nSamplingInterval=5000\n\
            [Binary Infos]\nBinaryFormat=IEEE_FLOAT_32\n\
            [Channel Infos]\nCh1=Fp1,,1,".to_vec();
        l1_bytes.push(0xB5); // Latin-1 'µ'
        l1_bytes.extend_from_slice(b"V\nCh2=ECG,,1,mV\nCh3=SaO2,,1,%\nCh4=ZNorm,,1,n/a\n");
        std::fs::write(&vhdr_l1, &l1_bytes).unwrap();
        let rl1 = BrainVisionReader::open(&vhdr_l1).expect("Latin-1 .vhdr must open");
        assert_eq!(rl1.channel_meta().unwrap()[0].unit, "µV");
        assert_eq!(rl1.channel_meta().unwrap()[3].unit, "");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
