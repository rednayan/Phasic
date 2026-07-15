//! Incremental BDF+ spooler: streams a growing recording to disk one data record
//! at a time, so a live session is *also* an ordinary file the offline suite can
//! reopen.
//!
//! The one-shot [`crate::io::writer`] builds the whole recording in RAM then writes
//! it (record count known up front).  A live stream's length is unknown until it
//! stops, so this writes the header with a placeholder record count, appends full
//! data records as samples arrive, and on [`finalize`](BdfSpooler::finalize) seeks
//! back to patch the count.  (Our own [`BdfReader`](crate::io::bdf::BdfReader)
//! derives the record count from the file size, so the patch is for external tools;
//! the reopen works regardless.)  Header building and digital encoding are shared
//! with `writer` so the two stay in lock-step.
//!
//! Markers are **not** written here — they live on the Document's edit overlay and
//! are persisted on Save — which keeps the per-record geometry fixed (no variable
//! annotation-channel width to size up front).

use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use anyhow::{Context, Result};
use super::writer::{
    encode_dig, field, trim_num, write_bdf_header, write_i24_le,
    BdfHeader, ANNO_DMAX, ANNO_DMIN, N_RECORDS_OFFSET,
};

/// Physical range (µV) a live channel is encoded with.  Wide enough for any
/// realistic EEG including electrode DC offset; at full 24-bit that is still
/// ≈ 0.045 µV/LSB, far below the noise floor.  Live streams carry no per-channel
/// BDF encoding, so every channel shares this grid.
const LIVE_PHYS_UV: f64 = 375_000.0;

/// Annotation-channel width reserved per record — enough for the mandatory BDF+
/// per-record timekeeping TAL at any realistic session length.
const SPOOL_ANNO_PER: usize = 16;

/// Streams a growing BDF+ recording to disk one data record at a time.
pub struct BdfSpooler {
    w:       BufWriter<File>,
    path:    PathBuf,
    /// Per-channel BDF encoding.  Per-channel, not shared, because the physical range is
    /// what maps a value onto the 24-bit grid: encoding ±2 g of accelerometer on the EEG
    /// range (±375 000 µV) would spend ~18 of the 24 bits on headroom that can never occur.
    encs:    Vec<(f64, f64, i32, i32)>,
    n_sig:   usize,
    n_per:   usize,             // samples per record per channel
    rec_dur: f64,
    pending: Vec<Vec<f32>>,     // per-channel samples not yet flushed (< n_per each)
    records: usize,             // whole records written so far
}

impl BdfSpooler {
    /// Create `path` and write the header with a placeholder record count.  `n_per`
    /// is samples-per-record per channel (pick ≈ one second at `sfreq`).
    /// `meta` carries each channel's semantics (kind → physical range, and its unit); pass
    /// an empty slice for a plain-EEG stream, which encodes exactly as before.
    pub fn create(
        path:  &Path,
        names: &[String],
        sfreq: f32,
        n_per: usize,
        meta:  &[crate::signal::ChannelMeta],
    ) -> Result<Self> {
        let n_sig   = names.len();
        let n_per   = n_per.max(1);
        let rec_dur = n_per as f64 / (sfreq as f64).max(1e-9);

        // Each channel is encoded on the grid its *kind* calls for, and labelled with its
        // own unit — so an accelerometer records as ±16 g of accelerometer, not as a
        // sliver of an EEG range labelled "uV".
        let encs: Vec<(f64, f64, i32, i32)> = (0..n_sig).map(|i| {
            // Unit-aware: a channel whose unit the stream *declared* is encoded tightly (a
            // milli-unit scales the grid with it); one whose unit we merely guessed gets a
            // generous grid, because a too-tight guess would clip the recording outright.
            let range = meta.get(i).map_or(LIVE_PHYS_UV, |m| m.phys_range());
            (-range, range, ANNO_DMIN, ANNO_DMAX)
        }).collect();
        let units: Vec<&str> = (0..n_sig)
            .map(|i| meta.get(i).map_or("uV", |m| m.unit.as_str()))
            .collect();

        let file = File::create(path).with_context(|| format!("creating {}", path.display()))?;
        let mut w = BufWriter::new(file);
        let names_ref: Vec<&str> = names.iter().map(String::as_str).collect();
        write_bdf_header(&mut w, &BdfHeader {
            names: &names_ref, units: &units, encoders: &encs,
            n_per, rec_dur, anno_per: SPOOL_ANNO_PER, start: None, n_records: 0,
        })?;
        Ok(Self { w, path: path.to_path_buf(), encs, n_sig, n_per, rec_dur,
                  pending: vec![Vec::new(); n_sig], records: 0 })
    }

    pub fn path(&self) -> &Path { &self.path }

    /// Append a chunk (`chunk[ch]` = new samples for channel `ch`); flushes whole
    /// records as they fill.
    pub fn push(&mut self, chunk: &[Vec<f32>]) -> Result<()> {
        for (ch, buf) in self.pending.iter_mut().enumerate() {
            if let Some(src) = chunk.get(ch) { buf.extend_from_slice(src); }
        }
        while self.pending.first().map_or(0, Vec::len) >= self.n_per {
            self.flush_record(false)?;
        }
        Ok(())
    }

    /// Flush any partial final record (zero-padded), patch the record count, close,
    /// and return the spooled path.
    pub fn finalize(mut self) -> Result<PathBuf> {
        if self.pending.first().map_or(0, Vec::len) > 0 {
            self.flush_record(true)?;
        }
        self.w.flush()?;
        let mut file = self.w.into_inner().context("flushing BDF spool")?;
        file.seek(SeekFrom::Start(N_RECORDS_OFFSET))?;
        let mut fld = [b' '; 8];
        field(&mut fld, &self.records.to_string());
        file.write_all(&fld)?;
        file.flush()?;
        Ok(self.path)
    }

    /// Encode + write one data record from the front of `pending`.  `pad` zero-fills
    /// a final short record up to `n_per`.
    fn flush_record(&mut self, pad: bool) -> Result<()> {
        let n_per = self.n_per;
        for ch in 0..self.n_sig {
            let enc = self.encs[ch];
            for j in 0..n_per {
                let phys = self.pending[ch].get(j).copied().unwrap_or(0.0);
                write_i24_le(&mut self.w, encode_dig(phys, enc))?;
            }
        }
        // Mandatory per-record timekeeping TAL: "+<start>\x14\x14\0", zero-padded.
        let start   = self.records as f64 * self.rec_dur;
        let mut tal = format!("+{}", trim_num(start)).into_bytes();
        tal.extend_from_slice(&[0x14, 0x14, 0x00]);
        self.w.write_all(&tal)?;
        for _ in tal.len()..SPOOL_ANNO_PER * 3 { self.w.write_all(&[0])?; }

        // Drain the samples just written (a padded final record drains all it had).
        let drain = if pad { self.pending.first().map_or(0, Vec::len) } else { n_per };
        for buf in &mut self.pending {
            let d = drain.min(buf.len());
            buf.drain(0..d);
        }
        self.records += 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::bdf::BdfReader;
    use crate::io::SignalSource;

    #[test]
    fn spool_round_trip_reopens_as_bdf_with_physical_uv() {
        let names = vec!["Fz".to_string(), "Cz".to_string()];
        let sfreq = 10.0f32;
        let n_per = 10; // 1 s records

        let path = std::env::temp_dir().join(format!("gsig_spool_{}.bdf", std::process::id()));
        let mut sp = BdfSpooler::create(&path, &names, sfreq, n_per, &[]).expect("create spool");

        // 25 samples/channel in irregular chunks → 2 full records + a padded 3rd.
        let ch0: Vec<f32> = (0..25).map(|i| i as f32 * 4.0 - 40.0).collect();
        let ch1: Vec<f32> = (0..25).map(|i| 100.0 - i as f32).collect();
        sp.push(&[ch0[0..7].to_vec(),   ch1[0..7].to_vec()]).unwrap();
        sp.push(&[ch0[7..20].to_vec(),  ch1[7..20].to_vec()]).unwrap();
        sp.push(&[ch0[20..25].to_vec(), ch1[20..25].to_vec()]).unwrap();
        let out = sp.finalize().expect("finalize spool");

        let reader = BdfReader::open(&out).expect("reopen spooled bdf");
        assert_eq!(SignalSource::channel_names(&reader), &names[..]);
        assert_eq!(SignalSource::sfreq(&reader), sfreq);
        // 25 samples → 3 records × 10 = 30 (final record zero-padded).
        assert_eq!(SignalSource::n_samples(&reader), 30);

        let got = reader.read_raw(0, 25);
        for (ch, orig) in [&ch0, &ch1].iter().enumerate() {
            for (i, &want) in orig.iter().enumerate() {
                assert!((got[ch][i] - want).abs() < 0.1,
                        "ch{ch}[{i}]: got {} want {want}", got[ch][i]);
            }
        }
        // The zero-padded tail of the final record reads back as ~0 µV.
        let tail = reader.read_raw(25, 30);
        assert!(tail[0].iter().all(|v| v.abs() < 0.1), "padding must be ~0");

        let _ = std::fs::remove_file(&out);
    }

    /// A channel whose unit the stream **declared** is encoded on its own tight grid, and
    /// keeps the full 24 bits.
    ///
    /// This is the bug the per-channel encoding exists to fix: ±2 g of accelerometer on
    /// the old shared ±375 000 µV range resolved to ~0.045 µV/LSB — i.e. the entire signal
    /// lived in ~6 of the 24 bits, and slow rotations stair-stepped.  On its own ±16 g
    /// grid the same signal keeps ~2e-6 g/LSB, so a fine ramp round-trips essentially
    /// exactly.
    #[test]
    fn a_declared_unit_encodes_tightly_and_keeps_its_precision() {
        use crate::signal::ChannelMeta;
        let names = vec!["acc_x".to_string()];
        let meta  = vec![ChannelMeta::resolve("acc_x", "Accelerometer", "", "g")];
        assert_eq!(meta[0].phys_range(), 16.0, "a declared 'g' encodes on a ±16 grid");

        let path = std::env::temp_dir().join(format!("gsig_spool_imu_{}.bdf", std::process::id()));
        let mut sp = BdfSpooler::create(&path, &names, 10.0, 10, &meta).expect("create spool");

        // A slow ramp with steps far finer than the old EEG grid could have resolved.
        let acc: Vec<f32> = (0..10).map(|i| i as f32 * 0.001).collect();  // 0 … 0.009 g
        sp.push(&[acc.clone()]).unwrap();
        let out = sp.finalize().expect("finalize");

        let reader = BdfReader::open(&out).expect("reopen");
        let got    = reader.read_raw(0, 10);
        for (i, &want) in acc.iter().enumerate() {
            assert!((got[0][i] - want).abs() < 1e-4,
                    "acc[{i}]: got {} want {want} — quantised onto the wrong grid?", got[0][i]);
        }
        let _ = std::fs::remove_file(&out);
    }

    /// …and a channel whose unit we only **guessed** must never be clipped by that guess.
    ///
    /// The real case: a device (Mentalab's Explore among them) sends an accelerometer in
    /// **mg** and declares no unit.  We guess "g".  If that guess also picked the tight
    /// ±16 grid, ±2000 mg of ordinary movement would slam into it and the recording would
    /// be destroyed — while the plot, which auto-ranges, still looked perfectly fine.
    /// Losing resolution is recoverable; clipping is not.
    #[test]
    fn an_undeclared_unit_is_never_clipped_by_our_guess() {
        use crate::signal::ChannelMeta;
        let names = vec!["acc_x".to_string()];
        let meta  = vec![ChannelMeta::resolve("acc_x", "ORN", "", "")]; // no unit declared
        assert!(!meta[0].unit_declared);

        let path = std::env::temp_dir().join(format!("gsig_spool_mg_{}.bdf", std::process::id()));
        let mut sp = BdfSpooler::create(&path, &names, 10.0, 10, &meta).expect("create spool");

        // Real Explore-style values: milli-g, so a normal ±1 g tilt is ±1000.
        let acc: Vec<f32> = vec![-2000.0, -1000.0, -12.5, 0.0, 12.5, 1000.0, 2000.0, 980.0, -980.0, 4000.0];
        sp.push(&[acc.clone()]).unwrap();
        let out = sp.finalize().expect("finalize");

        let reader = BdfReader::open(&out).expect("reopen");
        let got    = reader.read_raw(0, 10);
        for (i, &want) in acc.iter().enumerate() {
            // Tolerance is loose on purpose — the generous grid *does* cost resolution.
            // What must not happen is clipping: ±2000 coming back pinned at ±16.
            assert!((got[0][i] - want).abs() < 1.0,
                    "acc[{i}]: got {} want {want} — clipped onto a guessed grid?", got[0][i]);
        }
        let _ = std::fs::remove_file(&out);
    }

    #[test]
    fn empty_spool_finalizes_cleanly() {
        let path = std::env::temp_dir().join(format!("gsig_spool_empty_{}.bdf", std::process::id()));
        let sp = BdfSpooler::create(&path, &["a".to_string()], 10.0, 10, &[]).unwrap();
        let out = sp.finalize().unwrap();       // no pushes at all
        // Zero data records: reader rejects a recordless BDF, which is the correct
        // signal that nothing was captured.
        assert!(BdfReader::open(&out).is_err());
        let _ = std::fs::remove_file(&out);
    }
}
