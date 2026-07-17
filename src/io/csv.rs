use std::path::{Path, PathBuf};
use std::io::BufReader;
use std::fs::File;
use std::time::Instant;
use anyhow::{bail, Context, Result};
use memmap2::Mmap;
use memchr::memchr_iter;
use rayon::prelude::*;
use crate::data::PlotCache;

/// A memory-mapped CSV indexed by row-start byte offset, parsed to views on
/// demand — the text analogue of the BDF reader.  Opening only scans newlines
/// (no float parsing) and reads two rows for the sample rate, so the first view
/// paints quickly and only the visible window is ever parsed.
/// Assumes a uniform sample rate (EEG export convention).
pub struct CsvData {
    mmap:          Mmap,
    channel_names: Vec<String>,
    /// Byte offset of each data row, plus a trailing sentinel (= end of file),
    /// so row `i` occupies `mmap[line_starts[i] .. line_starts[i + 1]]`.
    line_starts:   Vec<usize>,
    sfreq:         f32,
    n_samples:     usize,
    duration_s:    f64,
    annotations:   Vec<crate::io::Annotation>,
}

pub fn read_csv(path: &Path) -> Result<CsvData> {
    let t_total = Instant::now();

    let file = File::open(path).context("opening CSV")?;
    let mmap = unsafe { Mmap::map(&file).context("mmapping CSV")? };
    #[cfg(unix)]
    let _ = mmap.advise(memmap2::Advice::Sequential);
    let bytes: &[u8] = &mmap;

    // ── Header ──────────────────────────────────────────────────────────────
    let nl = bytes.iter().position(|&b| b == b'\n').context("CSV has no rows")?;
    let header = std::str::from_utf8(&bytes[..nl]).unwrap_or("");
    let cols: Vec<&str> = header.trim_end_matches(['\r', '\n']).split(',').collect();
    if cols.len() < 2 {
        bail!("CSV has fewer than 2 columns (need timestamp + at least one channel)");
    }
    let channel_names: Vec<String> = cols[1..].iter().map(|s| s.trim().to_string()).collect();
    if channel_names.iter().any(|n| n.is_empty()) {
        bail!("CSV header has an empty channel name (a trailing comma or blank column?)");
    }

    // ── Index every non-empty data row (newline scan only — no float parse) ──
    let t_idx = Instant::now();
    let body_off = nl + 1;
    let body     = &bytes[body_off..];
    let mut line_starts: Vec<usize> = Vec::new();
    let mut start = 0usize;
    for nl_pos in memchr_iter(b'\n', body) {
        let end = if nl_pos > start && body[nl_pos - 1] == b'\r' { nl_pos - 1 } else { nl_pos };
        if end > start { line_starts.push(body_off + start); }
        start = nl_pos + 1;
    }
    if start < body.len() {                       // final row without a newline
        let end = if body.len() > start && body[body.len() - 1] == b'\r' { body.len() - 1 } else { body.len() };
        if end > start { line_starts.push(body_off + start); }
    }
    let n_samples = line_starts.len();
    if n_samples == 0 { bail!("no data rows found in CSV"); }
    line_starts.push(bytes.len());                // sentinel for the last row's end

    eprintln!("[CSV] opened ({} ch, {:.1} MB) — indexed {} rows in {:.0} ms",
        channel_names.len(), bytes.len() as f64 / 1e6, n_samples,
        t_idx.elapsed().as_secs_f64() * 1000.0);

    // ── Sample rate: Meta CSV wins, else infer from first/last timestamp ──────
    let row_t = |row: usize| -> Option<f64> {
        let slice = &bytes[line_starts[row]..line_starts[row + 1]];
        let f = slice.split(|&b| b == b',').next()?;
        fast_float::parse(f.trim_ascii()).ok()
    };
    let sfreq = if let Some(sr) = read_meta_sfreq(&meta_csv_path(path)) {
        sr
    } else {
        match (row_t(0), row_t(n_samples - 1)) {
            (Some(f), Some(l)) if n_samples >= 2 && l > f => ((n_samples - 1) as f64 / (l - f)) as f32,
            _ => bail!("cannot determine sample rate (no Meta CSV, non-increasing timestamps)"),
        }
    };

    // Guard the trusted Meta-CSV rate (the inferred branch is already positive by its
    // `l > f` test): a non-positive/non-finite rate makes duration + sample times inf.
    if !(sfreq.is_finite() && sfreq > 0.0) {
        bail!("CSV sample rate is not a positive number ({sfreq} Hz)");
    }
    let duration_s = n_samples as f64 / sfreq as f64;

    // Markers live in a sibling `…Marker.csv`; onsets are in the ExG time base,
    // so offset by the first sample's timestamp to land on the plot's 0-axis.
    let t0 = row_t(0).unwrap_or(0.0);
    let annotations = read_markers(&marker_csv_path(path), t0).unwrap_or_default();

    eprintln!("[CSV] TOTAL {:.1} ms  ({} samples, {:.0} Hz, {} markers)",
        t_total.elapsed().as_secs_f64() * 1000.0, n_samples, sfreq, annotations.len());

    Ok(CsvData { mmap, channel_names, line_starts, sfreq, n_samples, duration_s, annotations })
}

impl CsvData {
    /// Parse one row's channel values (µV) into `buf`; missing/garbage → 0.0.
    #[inline]
    fn parse_row(&self, row: usize, buf: &mut [f32]) {
        let slice = &self.mmap[self.line_starts[row]..self.line_starts[row + 1]];
        let mut it = slice.split(|&b| b == b',');
        it.next(); // skip timestamp
        for slot in buf.iter_mut() {
            *slot = it.next().map_or(0.0, |f| fast_float::parse(f.trim_ascii()).unwrap_or(0.0));
        }
    }

    /// Parse every row into per-channel sample vectors for export.
    fn export_data(&self) -> crate::io::ExportData {
        let n_ch = self.channel_names.len();
        let mut chans: Vec<Vec<f32>> = (0..n_ch).map(|_| Vec::with_capacity(self.n_samples)).collect();
        let mut buf = vec![0.0f32; n_ch];
        for row in 0..self.n_samples {
            self.parse_row(row, &mut buf);
            for ch in 0..n_ch { chans[ch].push(buf[ch]); }
        }
        let channels = self.channel_names.iter().cloned().zip(chans)
            .map(|(name, samples)| crate::io::ExportChannel {
                // A CSV declares nothing about its channels, so their names are the only
                // evidence available.
                kind: crate::signal::ChannelMeta::resolve(&name, "", "", "").kind,
                name,
                unit: "uV".to_string(),
                samples,
                bdf: None,
            })
            .collect();
        crate::io::ExportData {
            channels,
            sfreq: self.sfreq,
            samples_per_record: 0,
            record_duration_s: 0.0,
            start: None,
            n_samples: self.n_samples,
        }
    }
}

impl crate::io::SignalSource for CsvData {
    fn duration_s(&self) -> f64 { self.duration_s }
    fn sfreq(&self) -> f32 { self.sfreq }
    fn channel_names(&self) -> &[String] { &self.channel_names }
    fn format(&self) -> &'static str { "CSV" }

    fn n_samples(&self) -> usize { self.n_samples }

    fn read_raw(&self, i0: usize, i1: usize) -> Vec<Vec<f32>> {
        let n_ch = self.channel_names.len();
        let i0 = i0.min(self.n_samples);
        let i1 = i1.clamp(i0, self.n_samples);
        let mut out: Vec<Vec<f32>> = (0..n_ch).map(|_| Vec::with_capacity(i1 - i0)).collect();
        let mut buf = vec![0.0f32; n_ch];
        for row in i0..i1 {
            self.parse_row(row, &mut buf);
            for ch in 0..n_ch { out[ch].push(buf[ch]); }
        }
        out
    }
    fn start_time(&self) -> Option<String> { None }
    fn annotations(&self) -> Vec<crate::io::Annotation> { self.annotations.clone() }

    fn window_bytes(&self, t_start: f64, t_end: f64) -> usize {
        // Actual bytes the window's rows occupy — the real parse cost.
        let (i0, i1) = crate::io::sample_range(self.sfreq, self.n_samples, t_start, t_end);
        self.line_starts[i1].saturating_sub(self.line_starts[i0])
    }

    /// Untouched fast path (no montage / no filter): parse rows in parallel,
    /// enveloping each contiguous, bin-aligned slice front-to-back.
    fn decode_view_fast(&self, t_start: f64, t_end: f64, target_points: usize,
                        fixed_row_height: Option<f64>) -> PlotCache {
        let t0 = Instant::now();
        let n_ch = self.channel_names.len();
        let (i0, i1) = crate::io::sample_range(self.sfreq, self.n_samples, t_start, t_end);
        let n_raw = i1 - i0;

        if n_raw == 0 {
            let rh = fixed_row_height.unwrap_or(100.0);
            return crate::data::empty_cache(&self.channel_names, self.sfreq, self.duration_s, rh);
        }

        let bins        = (target_points / 2).max(1);
        let raw_per_bin = (n_raw + bins - 1) / bins; // ≥ 1
        let envelope    = raw_per_bin >= 2;
        let inv_sf      = 1.0 / self.sfreq as f64;

        let traces_uv: Vec<Vec<f64>> = if envelope {
            // Parallel across contiguous, bin-aligned row ranges — each thread
            // parses (and so faults) its own slice of the mmap front-to-back.
            let bins_total = (n_raw + raw_per_bin - 1) / raw_per_bin;
            let n_threads  = rayon::current_num_threads().max(1);
            let bins_per   = (bins_total + n_threads - 1) / n_threads;

            let parts: Vec<Vec<Vec<f64>>> = (0..n_threads).into_par_iter().map(|t| {
                let b0 = t * bins_per;
                let b1 = ((t + 1) * bins_per).min(bins_total);
                if b0 >= b1 { return (0..n_ch).map(|_| Vec::new()).collect(); }
                let s0 = b0 * raw_per_bin;
                let s1 = (b1 * raw_per_bin).min(n_raw);
                let nb = b1 - b0;

                let mut out: Vec<Vec<f64>> = (0..n_ch).map(|_| Vec::with_capacity(nb * 2)).collect();
                let mut lo  = vec![f32::INFINITY;      n_ch];
                let mut hi  = vec![f32::NEG_INFINITY;  n_ch];
                let mut buf = vec![0.0f32; n_ch];
                let mut cnt = 0usize;

                for s in s0..s1 {
                    self.parse_row(i0 + s, &mut buf);
                    for ch in 0..n_ch {
                        let v = buf[ch];
                        if v < lo[ch] { lo[ch] = v; }
                        if v > hi[ch] { hi[ch] = v; }
                    }
                    cnt += 1;
                    if cnt == raw_per_bin {
                        for ch in 0..n_ch {
                            out[ch].push(lo[ch] as f64); out[ch].push(hi[ch] as f64);
                            lo[ch] = f32::INFINITY; hi[ch] = f32::NEG_INFINITY;
                        }
                        cnt = 0;
                    }
                }
                if cnt > 0 {
                    for ch in 0..n_ch { out[ch].push(lo[ch] as f64); out[ch].push(hi[ch] as f64); }
                }
                out
            }).collect();

            let mut traces: Vec<Vec<f64>> = (0..n_ch)
                .map(|_| Vec::with_capacity(bins_total * 2))
                .collect();
            for part in parts {
                for (ch, p) in part.into_iter().enumerate() { traces[ch].extend(p); }
            }
            traces
        } else {
            // Raw detail (tiny window): one sequential pass.
            let mut out: Vec<Vec<f64>> = (0..n_ch).map(|_| Vec::with_capacity(n_raw)).collect();
            let mut buf = vec![0.0f32; n_ch];
            for s in 0..n_raw {
                self.parse_row(i0 + s, &mut buf);
                for ch in 0..n_ch { out[ch].push(buf[ch] as f64); }
            }
            out
        };

        let t_base = i0 as f64 * inv_sf;
        let timestamps = crate::io::view_timestamps(t_base, inv_sf, n_raw, raw_per_bin, envelope);

        eprintln!("[CSV] view [{:.1}s, {:.1}s]: {} pts/ch ({}) in {:.0}ms",
            t_start, t_end, timestamps.len(),
            if envelope { "envelope" } else { "raw" },
            t0.elapsed().as_secs_f64() * 1000.0);

        crate::data::assemble_cache(
            &self.channel_names, timestamps, traces_uv,
            self.sfreq, self.duration_s, fixed_row_height,
        )
    }
}

impl crate::io::FiniteSource for CsvData {
    fn file_size(&self) -> u64 { self.mmap.len() as u64 }
    fn export(&self) -> crate::io::ExportData { self.export_data() }
}

/// Mentalab convention: `{base}ExG.csv`  →  `{base}Meta.csv`
fn meta_csv_path(csv_path: &Path) -> PathBuf {
    let dir  = csv_path.parent().unwrap_or(Path::new("."));
    let stem = csv_path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
    let base = stem.strip_suffix("ExG").unwrap_or(stem);
    dir.join(format!("{}Meta.csv", base))
}

fn read_meta_sfreq(path: &Path) -> Option<f32> {
    let file   = File::open(path).ok()?;
    let reader = BufReader::new(file);
    let mut rdr = csv::ReaderBuilder::new().has_headers(true).from_reader(reader);
    let headers = rdr.headers().ok()?.clone();
    let sr_col  = headers.iter().position(|c| c.trim() == "sr")?;
    let mut rec = csv::StringRecord::new();
    rdr.read_record(&mut rec).ok()?;
    rec.get(sr_col)?.trim().parse().ok()
}

/// Mentalab convention: `{base}ExG.csv`  →  `{base}Marker.csv`
fn marker_csv_path(csv_path: &Path) -> PathBuf {
    let dir  = csv_path.parent().unwrap_or(Path::new("."));
    let stem = csv_path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
    let base = stem.strip_suffix("ExG").unwrap_or(stem);
    dir.join(format!("{}Marker.csv", base))
}

/// Read a marker CSV if it exists and its header confirms it (a timestamp-like
/// column + a code-like column).  Onsets are offset by `t0` (the ExG file's
/// first timestamp) to land on the plot's 0-based time axis.  Returns `None`
/// when the file is absent or not a recognisable marker file.
fn read_markers(path: &Path, t0: f64) -> Option<Vec<crate::io::Annotation>> {
    let file = File::open(path).ok()?;
    let mut rdr = csv::ReaderBuilder::new().has_headers(true).from_reader(BufReader::new(file));
    let headers = rdr.headers().ok()?.clone();

    let find = |names: &[&str]| {
        headers.iter().position(|c| {
            let c = c.trim().to_ascii_lowercase();
            names.contains(&c.as_str())
        })
    };
    // Both columns must be present for this to count as a marker file.
    let ts_col   = find(&["timestamp", "time", "onset", "t"])?;
    let code_col = find(&["code", "marker", "label", "annotation", "type", "event"])?;

    let mut out = Vec::new();
    for rec in rdr.records().flatten() {
        let Some(ts) = rec.get(ts_col).and_then(|s| s.trim().parse::<f64>().ok()) else { continue };
        let text = rec.get(code_col).map(|s| s.trim()).unwrap_or("");
        if text.is_empty() { continue; }
        out.push(crate::io::Annotation {
            onset_s:    ts - t0,
            duration_s: 0.0,
            text:       text.to_string(),
        });
    }
    out.sort_by(|a, b| a.onset_s.partial_cmp(&b.onset_s).unwrap_or(std::cmp::Ordering::Equal));
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::{FiniteSource, SignalSource};

    fn tmp(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("gsig_csv_{}_{}", std::process::id(), name))
    }

    #[test]
    fn reads_header_rows_and_infers_sfreq() {
        // 5 rows spanning 0.0…0.4 s ⇒ 4 intervals / 0.4 s ⇒ 10 Hz.  No Meta sibling.
        let p = tmp("basicExG.csv");
        std::fs::write(&p, "TimeStamp,Fp1,Fp2\n0.0,1.0,-1.0\n0.1,2.0,-2.0\n0.2,3.0,-3.0\n0.3,4.0,-4.0\n0.4,5.0,-5.0\n").unwrap();
        let d = read_csv(&p).expect("read");
        assert_eq!(d.channel_names(), &["Fp1".to_string(), "Fp2".to_string()]);
        assert_eq!(d.n_samples(), 5);
        assert!((d.sfreq() - 10.0).abs() < 1e-3, "inferred sfreq = {}", d.sfreq());

        let ex = d.export();
        assert_eq!(ex.channels[0].samples, vec![1.0, 2.0, 3.0, 4.0, 5.0]);
        assert_eq!(ex.channels[1].samples, vec![-1.0, -2.0, -3.0, -4.0, -5.0]);
        // read_raw sub-range matches.
        let sub = d.read_raw(1, 3);
        assert_eq!(sub[0], vec![2.0, 3.0]);
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn meta_csv_sfreq_overrides_inferred() {
        let p = tmp("m2ExG.csv");
        std::fs::write(&p, "TimeStamp,C\n0.0,1.0\n1.0,2.0\n").unwrap(); // inference alone ⇒ 1 Hz
        let meta = meta_csv_path(&p);
        std::fs::write(&meta, "sr,other\n250,x\n").unwrap();
        let d = read_csv(&p).expect("read");
        assert_eq!(d.sfreq(), 250.0, "Meta.csv sr must win over inference");
        let _ = std::fs::remove_file(&p);
        let _ = std::fs::remove_file(&meta);
    }

    #[test]
    fn reads_marker_sibling_offset_by_first_timestamp() {
        let p = tmp("mkExG.csv");
        std::fs::write(&p, "TimeStamp,C\n100.0,1.0\n100.1,2.0\n100.2,3.0\n").unwrap();
        let mk = marker_csv_path(&p);
        std::fs::write(&mk, "TimeStamp,Code\n100.1,go\n100.2,stop\n").unwrap();
        let d = read_csv(&p).expect("read");
        let a = d.annotations();
        assert_eq!(a.len(), 2);
        assert!((a[0].onset_s - 0.1).abs() < 1e-6, "onset offset by t0=100.0, got {}", a[0].onset_s);
        assert_eq!(a[0].text, "go");
        assert_eq!(a[1].text, "stop");
        let _ = std::fs::remove_file(&p);
        let _ = std::fs::remove_file(&mk);
    }

    #[test]
    fn garbage_and_missing_cells_become_zero() {
        let p = tmp("garbageExG.csv");
        // row0: B is non-numeric; row1: A is an empty cell.
        std::fs::write(&p, "TimeStamp,A,B\n0.0,1.0,xyz\n1.0,,3.0\n").unwrap();
        let ex = read_csv(&p).expect("read").export();
        assert_eq!(ex.channels[0].samples, vec![1.0, 0.0]);
        assert_eq!(ex.channels[1].samples, vec![0.0, 3.0]);
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn rejects_too_few_columns() {
        let p = tmp("onecol.csv");
        std::fs::write(&p, "TimeStamp\n0.0\n1.0\n").unwrap();
        assert!(read_csv(&p).is_err(), "needs timestamp + ≥1 channel");
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn rejects_file_with_no_data_rows() {
        let p = tmp("norows.csv");
        std::fs::write(&p, "TimeStamp,C\n").unwrap();
        assert!(read_csv(&p).is_err(), "header only ⇒ no data rows");
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn rejects_empty_channel_name() {
        let p = tmp("emptycol.csv");
        // A blank middle column (two consecutive commas) yields an empty channel name.
        std::fs::write(&p, "TimeStamp,A,,C\n0.0,1,2,3\n1.0,4,5,6\n").unwrap();
        assert!(read_csv(&p).is_err(), "empty channel name must be rejected");
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn rejects_nonpositive_meta_sfreq() {
        let p = tmp("badmetaExG.csv");
        std::fs::write(&p, "TimeStamp,C\n0.0,1.0\n1.0,2.0\n").unwrap();
        let meta = meta_csv_path(&p);
        std::fs::write(&meta, "sr\n0\n").unwrap(); // a zero rate must not slip through
        assert!(read_csv(&p).is_err(), "non-positive Meta sr must be rejected");
        let _ = std::fs::remove_file(&p);
        let _ = std::fs::remove_file(&meta);
    }
}
