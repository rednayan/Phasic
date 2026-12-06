//! Incremental XDF writer: streams a live session to disk as it arrives.
//!
//! **One file per session, not per stream.** That is the whole point. A BDF holds one sample
//! rate, so a multi-modal session had to spool one BDF per stream plus a JSON sidecar
//! recording how they lined up in time — a workaround whose own doc comment admitted it was
//! one. XDF holds mixed rates natively and stores each sample's real timestamp, so the
//! session *is* the file: the streams' alignment is in the data rather than beside it.
//!
//! Concurrency is native to the format rather than bolted on. Every Samples chunk carries its
//! own stream id and its own timestamps, so chunks from different streams may interleave in
//! any order — which is exactly what LabRecorder does. N worker threads therefore share one
//! spooler behind a mutex and simply append; the only requirement is that a chunk is written
//! whole.
//!
//! ## What this does *not* need, and why that matters
//!
//! - **No `finalize`.** `BdfSpooler` had to seek back and patch a record count it could not
//!   know up front; XDF has no such field, so a stream's `StreamFooter` is written when *that*
//!   stream stops and the file is complete the moment the last write lands. Dropping the
//!   spooler closes it.
//! - **No digital encoding.** BDF quantises onto a 24-bit grid, which is why a physical range
//!   had to be guessed per channel (`LIVE_PHYS_UV`, `phys_range`) and why an accelerometer on
//!   an EEG range wasted most of its bits. XDF stores `f32` directly: no grid, no range, no
//!   clipping, no precision question at all.
//!
//! ## The trap: do not write ClockOffset chunks
//!
//! Our inlets run with `ClockSync | Dejitter | Monotonize` (see `io/lsl.rs`), so the
//! timestamps handed to [`push`](XdfSpooler::push) are *already* on the shared clock. XDF's
//! ClockOffset chunks tell a reader to correct timestamps — so writing them would make our own
//! reader (correctly) apply a correction that has already been applied. Files we write carry
//! no offsets, and mean it.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use anyhow::{bail, Context, Result};
use super::chunk::{build, MAGIC};
use super::header::StreamId;
use crate::signal::ChannelMeta;

/// XDF version this writer emits. 1.0 is the only version in the wild.
const VERSION: &str = "1.0";

/// A stopped stream's handle on the session file: which stream, and how much of the file was
/// complete when it stopped.
///
/// The `len` is what makes a shared session file reopenable per stream — see
/// [`XdfSpooler::finish_stream`] and [`read_prefix`](super::read_prefix). Replaces the bare
/// `PathBuf` a per-stream BDF spool used to hand back, which no longer identifies anything:
/// every stream of a session now resolves to the same path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpoolSnapshot {
    pub path:      PathBuf,
    pub stream_id: StreamId,
    pub len:       u64,
}

/// What the spooler tracks per open stream, to frame its samples and footer.
struct StreamState {
    n_ch:    usize,
    /// String-valued (a marker stream) rather than numeric.
    markers: bool,
    written: u64,
    first:   Option<f64>,
    last:    Option<f64>,
    /// Set once the footer is out; a second stop must not write another.
    closed:  bool,
}

/// Streams a growing multi-stream session to one XDF file.
///
/// Shared across a session's worker threads as `Arc<Mutex<XdfSpooler>>`.
pub struct XdfSpooler {
    w:       BufWriter<File>,
    path:    PathBuf,
    /// Bytes handed to the writer so far. Tracked rather than queried, so
    /// [`finish_stream`](Self::finish_stream) can report a length without a syscall — and,
    /// after a flush, this *is* the file's length.
    len:     u64,
    streams: HashMap<StreamId, StreamState>,
}

impl XdfSpooler {
    /// Create `path` and write the file header.
    pub fn create(path: &Path) -> Result<Self> {
        let file = File::create(path)
            .with_context(|| format!("cannot create {}", path.display()))?;
        let mut s = XdfSpooler {
            w: BufWriter::new(file),
            path: path.to_path_buf(),
            len: 0,
            streams: HashMap::new(),
        };
        s.raw(MAGIC)?;
        let hdr = format!("<?xml version=\"1.0\"?><info><version>{VERSION}</version></info>");
        s.chunk(1, hdr.as_bytes())?;
        Ok(s)
    }

    pub fn path(&self) -> &Path { &self.path }

    /// Declare a numeric signal stream. Must precede its samples — the header is what says how
    /// to decode them, and a reader that meets samples for an unknown stream can only skip
    /// them.
    pub fn add_stream(&mut self, id: StreamId, name: &str, stream_type: &str, sfreq: f64,
                      meta: &[ChannelMeta]) -> Result<()> {
        if self.streams.contains_key(&id) { bail!("stream {id} is already open"); }
        // The channel's `<type>` is the resolved kind's own name. `ChannelKind::infer` reads
        // type hints case-insensitively, so this is exactly what `ChannelMeta::resolve` needs
        // to recover the kind when the file is reopened — pinned by
        // `every_channel_kind_round_trips`.
        let channels: String = meta.iter()
            .map(|m| format!("<channel><label>{}</label><type>{:?}</type><unit>{}</unit></channel>",
                             esc(&m.name), m.kind, esc(&m.unit)))
            .collect();
        // float32 throughout: it is what the whole pipeline carries, and unlike BDF there is
        // no grid to quantise onto, so the sample we received is the sample we store.
        let xml = format!(
            "<?xml version=\"1.0\"?><info><name>{}</name><type>{}</type>\
             <channel_count>{}</channel_count><nominal_srate>{}</nominal_srate>\
             <channel_format>float32</channel_format>\
             <desc><channels>{channels}</channels></desc></info>",
            esc(name), esc(stream_type), meta.len(), sfreq);
        self.stream_header(id, &xml)?;
        self.streams.insert(id, StreamState {
            n_ch: meta.len(), markers: false, written: 0, first: None, last: None, closed: false,
        });
        Ok(())
    }

    /// Declare a string-valued marker stream.
    ///
    /// Markers were never spooled before — they lived only on the edit overlay and survived
    /// only an explicit Save, so the recording on disk had no events in it. In the file they
    /// are a stream like any other, which is what lets pyxdf/MNE see them.
    pub fn add_marker_stream(&mut self, id: StreamId, name: &str) -> Result<()> {
        if self.streams.contains_key(&id) { bail!("stream {id} is already open"); }
        let xml = format!(
            "<?xml version=\"1.0\"?><info><name>{}</name><type>Markers</type>\
             <channel_count>1</channel_count><nominal_srate>0</nominal_srate>\
             <channel_format>string</channel_format></info>", esc(name));
        self.stream_header(id, &xml)?;
        self.streams.insert(id, StreamState {
            n_ch: 1, markers: true, written: 0, first: None, last: None, closed: false,
        });
        Ok(())
    }

    /// Append a chunk of samples: `chans` is channel-major, `ts` one timestamp per sample.
    ///
    /// `ts` must already be on the session's shared clock — see the module note on why no
    /// ClockOffset chunks accompany it.
    pub fn push(&mut self, id: StreamId, chans: &[Vec<f32>], ts: &[f64]) -> Result<()> {
        let Some(st) = self.streams.get(&id) else { bail!("stream {id} was never declared") };
        if st.closed { bail!("stream {id} is already finished") };
        if st.markers { bail!("stream {id} is a marker stream; use push_marker") };
        let n_ch = st.n_ch;
        if chans.len() != n_ch {
            bail!("stream {id}: pushed {} channels, declared {n_ch}", chans.len());
        }
        let n = ts.len();
        if n == 0 { return Ok(()); }
        if let Some(c) = chans.iter().find(|c| c.len() != n) {
            bail!("stream {id}: {} samples on a channel against {n} timestamps", c.len());
        }

        let mut c = id.to_le_bytes().to_vec();
        c.extend_from_slice(&build::varlen(n));
        for (i, &t) in ts.iter().enumerate() {
            // Always an explicit timestamp. The format allows omitting it to mean "one nominal
            // period after the last", but that is a claim about a clock we are not entitled to
            // make: what we have is when the sample actually arrived, and that is worth more
            // than the bytes it costs.
            c.push(8);
            c.extend_from_slice(&t.to_le_bytes());
            for ch in chans { c.extend_from_slice(&ch[i].to_bits().to_le_bytes()); }
        }
        self.chunk(3, &c)?;
        self.note(id, n, ts);
        Ok(())
    }

    /// Append one marker at `t` (on the session's shared clock).
    pub fn push_marker(&mut self, id: StreamId, t: f64, text: &str) -> Result<()> {
        let Some(st) = self.streams.get(&id) else { bail!("stream {id} was never declared") };
        if st.closed { bail!("stream {id} is already finished") };
        if !st.markers { bail!("stream {id} is not a marker stream") };

        let mut c = id.to_le_bytes().to_vec();
        c.extend_from_slice(&build::varlen(1));
        c.push(8);
        c.extend_from_slice(&t.to_le_bytes());
        c.extend_from_slice(&build::varlen(text.len()));
        c.extend_from_slice(text.as_bytes());
        self.chunk(3, &c)?;
        self.note(id, 1, &[t]);
        Ok(())
    }

    /// Close one stream: write its footer, flush, and report the file's length.
    ///
    /// That length is the point. Everything below it is complete and, XDF being append-only,
    /// will never be rewritten — so this stream's recording can be reopened from the prefix
    /// `[0, len)` (see [`read_prefix`](super::read_prefix)) *while its session partners keep
    /// appending past it*. That is what lets one shared file keep the per-stream Stop the
    /// per-stream BDFs used to give for free.
    pub fn finish_stream(&mut self, id: StreamId) -> Result<u64> {
        let Some(st) = self.streams.get(&id) else { bail!("stream {id} was never declared") };
        if !st.closed {
            let (n, first, last) = (st.written, st.first, st.last);
            let mut xml = format!("<?xml version=\"1.0\"?><info><sample_count>{n}</sample_count>");
            if let Some(t) = first { xml.push_str(&format!("<first_timestamp>{t}</first_timestamp>")); }
            if let Some(t) = last  { xml.push_str(&format!("<last_timestamp>{t}</last_timestamp>")); }
            xml.push_str("</info>");
            let mut c = id.to_le_bytes().to_vec();
            c.extend_from_slice(xml.as_bytes());
            self.chunk(6, &c)?;
            if let Some(st) = self.streams.get_mut(&id) { st.closed = true; }
        }
        self.w.flush().with_context(|| format!("flushing {}", self.path.display()))?;
        Ok(self.len)
    }

    /// Have every declared stream been closed?
    pub fn all_finished(&self) -> bool { self.streams.values().all(|s| s.closed) }

    /// Write footers for every stream that is still open and flush the file.
    pub fn finish_all(&mut self) -> Result<u64> {
        let ids: Vec<StreamId> = self.streams.iter()
            .filter(|(_, s)| !s.closed)
            .map(|(&id, _)| id)
            .collect();
        for id in ids {
            self.finish_stream(id)?;
        }
        self.w.flush().with_context(|| format!("flushing {}", self.path.display()))?;
        Ok(self.len)
    }

    // ── framing ───────────────────────────────────────────────────────────────

    fn stream_header(&mut self, id: StreamId, xml: &str) -> Result<()> {
        let mut c = id.to_le_bytes().to_vec();
        c.extend_from_slice(xml.as_bytes());
        self.chunk(2, &c)
    }

    fn note(&mut self, id: StreamId, n: usize, ts: &[f64]) {
        if let Some(st) = self.streams.get_mut(&id) {
            st.written += n as u64;
            if st.first.is_none() { st.first = ts.first().copied(); }
            st.last = ts.last().copied().or(st.last);
        }
    }

    fn chunk(&mut self, tag: u16, content: &[u8]) -> Result<()> {
        let framed = build::chunk(tag, content);
        self.raw(&framed)
    }

    fn raw(&mut self, b: &[u8]) -> Result<()> {
        self.w.write_all(b).with_context(|| format!("writing {}", self.path.display()))?;
        self.len += b.len() as u64;
        Ok(())
    }
}

/// Escape text for XML content.
///
/// Channel names come from devices, and a device is free to publish `A&B` or `Fp1<2>`. Left
/// raw, that produces a header our own reader then rejects as malformed — the recording would
/// be lost at the moment it is stopped.
fn esc(s: &str) -> String {
    let mut o = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '<'  => o.push_str("&lt;"),
            '>'  => o.push_str("&gt;"),
            '&'  => o.push_str("&amp;"),
            '"'  => o.push_str("&quot;"),
            '\'' => o.push_str("&apos;"),
            _    => o.push(c),
        }
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::xdf;
    use crate::io::SignalSource;
    use crate::signal::ChannelKind;

    fn tmp(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!("phasic_xdfwrite_{tag}_{}.xdf", std::process::id()))
    }

    fn eeg_meta(names: &[&str]) -> Vec<ChannelMeta> {
        names.iter().map(|n| ChannelMeta::resolve(n, "EEG", "EEG", "microvolts")).collect()
    }

    /// `[channel][sample]` ramp: sample `i` of channel `c` is `i * 10 + c`.
    fn ramp(n_ch: usize, n: usize, from: usize) -> Vec<Vec<f32>> {
        (0..n_ch).map(|c| (0..n).map(|i| ((from + i) * 10 + c) as f32).collect()).collect()
    }

    // ── round trip through the reader ─────────────────────────────────────────

    #[test]
    fn a_spooled_session_reads_back_through_the_reader() {
        // The reader is the oracle — and the conformance fixtures are the reader's oracle, so
        // agreeing with it means agreeing with the format.
        let p = tmp("roundtrip");
        {
            let mut s = XdfSpooler::create(&p).unwrap();
            s.add_stream(1, "EEG", "EEG", 100.0, &eeg_meta(&["Fp1", "Fp2"])).unwrap();
            s.add_stream(2, "ORN", "Orientation", 50.0,
                         &[ChannelMeta::resolve("ax", "Orientation", "ACC", "g")]).unwrap();
            s.add_marker_stream(3, "Markers").unwrap();

            // EEG: 100 samples at 100 Hz from t=10.
            let ts: Vec<f64> = (0..100).map(|i| 10.0 + i as f64 * 0.01).collect();
            s.push(1, &ramp(2, 100, 0), &ts).unwrap();
            // ORN: 50 samples at 50 Hz from t=12 — a late joiner, two seconds in.
            let ts2: Vec<f64> = (0..50).map(|i| 12.0 + i as f64 * 0.02).collect();
            s.push(2, &ramp(1, 50, 0), &ts2).unwrap();
            s.push_marker(3, 10.5, "cue").unwrap();
            s.push_marker(3, 13.0, "resp").unwrap();
            for id in [1, 2, 3] { s.finish_stream(id).unwrap(); }
            assert!(s.all_finished());
        }

        let f = xdf::read(&p, &[]).unwrap();
        assert_eq!(f.streams.len(), 2, "markers are not a stream to open");
        let eeg = &f.streams[0];
        assert_eq!(eeg.name(), "EEG");
        assert_eq!(eeg.channel_names(), &["Fp1", "Fp2"]);
        assert_eq!(eeg.n_samples(), 100);
        assert!((eeg.sfreq() - 100.0).abs() < 0.01, "got {}", eeg.sfreq());
        assert_eq!(eeg.read_raw(0, 3)[0], vec![0.0, 10.0, 20.0]);
        assert_eq!(eeg.read_raw(0, 3)[1], vec![1.0, 11.0, 21.0]);

        let orn = &f.streams[1];
        assert_eq!(orn.n_samples(), 50);
        assert!((orn.sfreq() - 50.0).abs() < 0.01, "got {}", orn.sfreq());
        // The 2 s stagger survives the round trip — the alignment is in the data now, with no
        // sidecar to lose.
        assert!((orn.time_origin_s() - 2.0).abs() < 1e-6, "got {}", orn.time_origin_s());

        assert_eq!(f.markers.len(), 2);
        assert_eq!(f.markers[0].text, "cue");
        assert!((f.markers[0].onset_s - 0.5).abs() < 1e-6, "got {}", f.markers[0].onset_s);
        assert_eq!(f.markers[1].text, "resp");
        assert!((f.markers[1].onset_s - 3.0).abs() < 1e-6, "got {}", f.markers[1].onset_s);
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn timestamps_survive_uncorrected() {
        // The ClockOffset trap: our timestamps are already clock-synced, so the file must
        // carry no offsets and the reader must hand back exactly what we pushed. If a
        // ClockOffset chunk ever crept in, the reader would correct twice and these would
        // drift.
        let p = tmp("noclock");
        {
            let mut s = XdfSpooler::create(&p).unwrap();
            s.add_stream(1, "A", "EEG", 100.0, &eeg_meta(&["a"])).unwrap();
            let ts: Vec<f64> = (0..200).map(|i| 5_000.0 + i as f64 * 0.01).collect();
            s.push(1, &ramp(1, 200, 0), &ts).unwrap();
            s.finish_stream(1).unwrap();
        }
        // A lone stream anchors itself, so its origin is 0 and its rate is exactly as pushed.
        let f = xdf::read(&p, &[]).unwrap();
        assert!(f.streams[0].time_origin_s().abs() < 1e-6, "got {}", f.streams[0].time_origin_s());
        assert!((f.streams[0].sfreq() - 100.0).abs() < 1e-3, "got {}", f.streams[0].sfreq());
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn channel_semantics_survive_the_round_trip() {
        // An accelerometer must come back an accelerometer, not microvolts — the header is
        // where that survives, and it is why the spooler takes ChannelMeta at all.
        let p = tmp("meta");
        {
            let mut s = XdfSpooler::create(&p).unwrap();
            let meta: Vec<ChannelMeta> = ["ax", "ay", "az"].iter()
                .map(|n| ChannelMeta::resolve(n, "Orientation", "ACC", "g")).collect();
            s.add_stream(1, "ORN", "Orientation", 50.0, &meta).unwrap();
            s.push(1, &ramp(3, 4, 0), &[0.0, 0.02, 0.04, 0.06]).unwrap();
            s.finish_stream(1).unwrap();
        }
        let f = xdf::read(&p, &[]).unwrap();
        let meta = f.streams[0].channel_meta().unwrap();
        assert!(meta.iter().all(|m| m.kind == ChannelKind::Accel), "got {:?}", meta[0].kind);
        assert!(meta.iter().all(|m| m.group == meta[0].group), "xyz must share a scale");
        assert_eq!(f.streams[0].channel_names(), &["ax", "ay", "az"]);
        let _ = std::fs::remove_file(&p);
    }

    // ── export (writer::write dispatching on .xdf) ────────────────────────────

    #[test]
    fn exporting_to_xdf_is_lossless_where_bdf_quantises() {
        // The reason an XDF source exports as XDF rather than BDF. BDF is fixed-point on a
        // 24-bit grid sized to a physical range, so a round trip through it moves every
        // sample; XDF stores the f32 it was handed.
        use crate::io::{ExportChannel, ExportData};
        let samples: Vec<f32> = (0..500).map(|i| 80.0 * (i as f32 / 10.0).sin()).collect();
        let enc = crate::io::BdfEncoding { phys_min: -375_000.0, phys_max: 375_000.0,
                                           dig_min: -8_388_608, dig_max: 8_388_607 };
        let data = ExportData {
            channels: vec![ExportChannel {
                name: "Fp1".into(), unit: "µV".into(), kind: ChannelKind::Eeg,
                samples: samples.clone(), bdf: Some(enc),
            }],
            sfreq: 100.0, samples_per_record: 100, record_duration_s: 1.0,
            start: None, n_samples: 500,
        };

        let xp = tmp("export_x");
        crate::io::writer::write(&xp, &data, &[]).unwrap();
        let back = xdf::read(&xp, &[]).unwrap();
        let got = back.streams[0].read_raw(0, 500);
        assert_eq!(got[0], samples, "an XDF export must return every sample bit-for-bit");
        let _ = std::fs::remove_file(&xp);
    }

    #[test]
    fn an_export_keeps_the_channel_semantics_it_was_given() {
        // `ExportData` carries the kind precisely so this survives: "Fp1" and "µV" do not
        // between them say EEG, so a writer that re-inferred the kind from the name would
        // record Misc and the exported file would forget what it held.
        use crate::io::{ExportChannel, ExportData};
        let data = ExportData {
            channels: vec![ExportChannel {
                name: "Fp1".into(), unit: "µV".into(), kind: ChannelKind::Eeg,
                samples: vec![1.0, 2.0, 3.0, 4.0], bdf: None,
            }, ExportChannel {
                name: "ax".into(), unit: "g".into(), kind: ChannelKind::Accel,
                samples: vec![0.1, 0.2, 0.3, 0.4], bdf: None,
            }],
            sfreq: 100.0, samples_per_record: 0, record_duration_s: 0.0,
            start: None, n_samples: 4,
        };
        let xp = tmp("export_meta");
        crate::io::writer::write(&xp, &data, &[]).unwrap();
        let meta = {
            let f = xdf::read(&xp, &[]).unwrap();
            f.streams[0].channel_meta().unwrap().to_vec()
        };
        assert_eq!(meta[0].kind, ChannelKind::Eeg, "Fp1 came back as {:?}", meta[0].kind);
        assert_eq!(meta[1].kind, ChannelKind::Accel, "ax came back as {:?}", meta[1].kind);
        assert_eq!(meta[0].unit, "µV");
        assert_eq!(meta[1].unit, "g");
        let _ = std::fs::remove_file(&xp);
    }

    #[test]
    fn an_export_carries_its_annotations_as_markers() {
        use crate::io::{Annotation, ExportChannel, ExportData};
        let data = ExportData {
            channels: vec![ExportChannel {
                name: "Fp1".into(), unit: "µV".into(), kind: ChannelKind::Eeg,
                samples: vec![0.0; 400], bdf: None,
            }],
            sfreq: 100.0, samples_per_record: 0, record_duration_s: 0.0,
            start: None, n_samples: 400,
        };
        let anns = vec![
            Annotation { onset_s: 0.5, duration_s: 0.0, text: "cue".into() },
            Annotation { onset_s: 2.5, duration_s: 0.0, text: "resp".into() },
        ];
        let xp = tmp("export_anns");
        crate::io::writer::write(&xp, &data, &anns).unwrap();
        let f = xdf::read(&xp, &[]).unwrap();
        assert_eq!(f.markers.len(), 2);
        assert_eq!(f.markers[0].text, "cue");
        assert!((f.markers[0].onset_s - 0.5).abs() < 1e-9, "got {}", f.markers[0].onset_s);
        assert!((f.markers[1].onset_s - 2.5).abs() < 1e-9, "got {}", f.markers[1].onset_s);
        let _ = std::fs::remove_file(&xp);
    }

    #[test]
    fn every_channel_kind_round_trips() {
        // We write the kind's Debug name as the channel `<type>` and rely on
        // `ChannelKind::infer` reading it back. That is a real coupling between two modules,
        // so pin it for *every* kind rather than the two the other tests happen to use — a new
        // modality whose name doesn't infer would otherwise silently record as Misc.
        use ChannelKind::*;
        for kind in [
            Eeg, Eog, Ecg, Emg, Accel, Gyro, Mag, Quat, Euler, Audio, Ppg, Eda, Resp,
            Spo2, Position, Snore, Temp, Misc,
        ] {
            let hint = format!("{kind:?}");
            let got = crate::signal::ChannelKind::infer("Eeg", &hint, "ch1");
            assert_eq!(got, kind, "the <type> we write for {kind:?} reads back as {got:?}");
        }
    }

    #[test]
    fn a_hostile_channel_name_does_not_corrupt_the_header() {
        // Devices publish what they like. Unescaped, `A&B` makes the header malformed XML and
        // the recording is lost at the moment it is stopped.
        let p = tmp("escape");
        {
            let mut s = XdfSpooler::create(&p).unwrap();
            let meta = vec![ChannelMeta::resolve("A&B<2>", "EEG", "EEG", "microvolts")];
            s.add_stream(1, "R&D <lab>", "EEG", 100.0, &meta).unwrap();
            s.push(1, &ramp(1, 2, 0), &[0.0, 0.01]).unwrap();
            s.finish_stream(1).unwrap();
        }
        let f = xdf::read(&p, &[]).unwrap();
        assert_eq!(f.streams[0].name(), "R&D <lab>");
        assert_eq!(f.streams[0].channel_names(), &["A&B<2>"]);
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn late_declared_marker_stream_round_trips_through_reader() {
        // Manual annotations created during a live recording are declared as a dedicated
        // `PhasicMarkers` stream at `stop_recording`, after signal chunks have already been
        // written.  XDF chunks are self-framing, so a late StreamHeader + Samples must read
        // back with exact session-aligned marker onsets.
        let p = tmp("late_markers");
        {
            let mut s = XdfSpooler::create(&p).unwrap();
            s.add_stream(1, "EEG", "EEG", 100.0, &eeg_meta(&["Fp1"])).unwrap();
            let ts: Vec<f64> = (0..100).map(|i| 10.0 + i as f64 * 0.01).collect();
            s.push(1, &ramp(1, 100, 0), &ts).unwrap();

            s.add_marker_stream(99, "PhasicMarkers").unwrap();
            s.push_marker(99, 10.25, "blink").unwrap();
            s.push_marker(99, 10.75, "artifact").unwrap();
            s.finish_all().unwrap();
        }
        let f = xdf::read(&p, &[]).unwrap();
        assert_eq!(f.streams.len(), 1);
        assert_eq!(f.markers.len(), 2);
        assert_eq!(f.markers[0].text, "blink");
        assert!((f.markers[0].onset_s - 0.25).abs() < 1e-6, "got {}", f.markers[0].onset_s);
        assert_eq!(f.markers[1].text, "artifact");
        assert!((f.markers[1].onset_s - 0.75).abs() < 1e-6, "got {}", f.markers[1].onset_s);
        let _ = std::fs::remove_file(&p);
    }

    // ── the prefix snapshot ───────────────────────────────────────────────────

    #[test]
    fn a_finished_stream_reopens_while_its_partner_keeps_writing() {
        // The property that lets one session file keep per-stream Stop: the file is
        // append-only, so once A's footer is flushed, everything below that length is final
        // and B's later writes cannot disturb it.
        let p = tmp("prefix");
        let mut s = XdfSpooler::create(&p).unwrap();
        s.add_stream(1, "A", "EEG", 100.0, &eeg_meta(&["a"])).unwrap();
        s.add_stream(2, "B", "EEG", 100.0, &eeg_meta(&["b"])).unwrap();
        s.push(1, &ramp(1, 10, 0), &(0..10).map(|i| i as f64 * 0.01).collect::<Vec<_>>()).unwrap();
        s.push(2, &ramp(1, 10, 0), &(0..10).map(|i| i as f64 * 0.01).collect::<Vec<_>>()).unwrap();

        // A stops; B keeps recording for another 30 samples.
        let len = s.finish_stream(1).unwrap();
        s.push(2, &ramp(1, 30, 10), &(10..40).map(|i| i as f64 * 0.01).collect::<Vec<_>>()).unwrap();
        s.finish_stream(2).unwrap();

        // The snapshot sees A whole, and B only as far as it had got.
        let snap = xdf::read_prefix(&p, len, &[1]).unwrap();
        assert_eq!(snap.streams.len(), 1);
        assert_eq!(snap.streams[0].name(), "A");
        assert_eq!(snap.streams[0].n_samples(), 10, "A must be complete in the prefix");
        assert_eq!(snap.streams[0].read_raw(0, 10)[0],
                   (0..10).map(|i| (i * 10) as f32).collect::<Vec<_>>());

        // And the finished file has all of B — the snapshot took nothing away.
        drop(s);
        let whole = xdf::read(&p, &[]).unwrap();
        let b = whole.streams.iter().find(|s| s.name() == "B").unwrap();
        assert_eq!(b.n_samples(), 40);
        assert_eq!(b.read_raw(39, 40)[0], vec![390.0]);
        let _ = std::fs::remove_file(&p);
    }

    // ── concurrency ───────────────────────────────────────────────────────────

    #[test]
    fn two_threads_can_append_to_one_session() {
        // How a real session writes: one file, one spooler, a worker thread per stream. XDF
        // tags every chunk with its stream, so interleaving needs no ordering — only that a
        // chunk lands whole.
        use std::sync::{Arc, Mutex};
        let p = tmp("threads");
        {
            let s = Arc::new(Mutex::new(XdfSpooler::create(&p).unwrap()));
            {
                let mut g = s.lock().unwrap();
                g.add_stream(1, "A", "EEG", 100.0, &eeg_meta(&["a"])).unwrap();
                g.add_stream(2, "B", "EEG", 100.0, &eeg_meta(&["b"])).unwrap();
            }
            let hs: Vec<_> = [1u32, 2].into_iter().map(|id| {
                let s = Arc::clone(&s);
                std::thread::spawn(move || {
                    for k in 0..50 {
                        let from = k * 4;
                        let ts: Vec<f64> = (from..from + 4).map(|i| i as f64 * 0.01).collect();
                        s.lock().unwrap().push(id, &ramp(1, 4, from), &ts).unwrap();
                    }
                    s.lock().unwrap().finish_stream(id).unwrap();
                })
            }).collect();
            for h in hs { h.join().unwrap(); }
        }

        let f = xdf::read(&p, &[]).unwrap();
        assert_eq!(f.streams.len(), 2);
        for s in &f.streams {
            assert_eq!(s.n_samples(), 200, "{} lost samples to interleaving", s.name());
            // Every sample attributed to the right stream, in the right order.
            assert_eq!(s.read_raw(0, 200)[0], (0..200).map(|i| (i * 10) as f32).collect::<Vec<_>>(),
                       "{} samples are wrong", s.name());
        }
        let _ = std::fs::remove_file(&p);
    }

    // ── guards ────────────────────────────────────────────────────────────────

    #[test]
    fn misuse_is_rejected_rather_than_written() {
        // A corrupt recording is worse than a failed push: it is discovered later, when the
        // data is gone.
        let p = tmp("guards");
        let mut s = XdfSpooler::create(&p).unwrap();
        s.add_stream(1, "A", "EEG", 100.0, &eeg_meta(&["a", "b"])).unwrap();
        s.add_marker_stream(2, "M").unwrap();

        assert!(s.push(9, &ramp(2, 1, 0), &[0.0]).is_err(), "undeclared stream");
        assert!(s.push(1, &ramp(1, 1, 0), &[0.0]).is_err(), "wrong channel count");
        assert!(s.push(1, &ramp(2, 2, 0), &[0.0]).is_err(), "timestamps vs samples mismatch");
        assert!(s.push(2, &ramp(1, 1, 0), &[0.0]).is_err(), "markers need push_marker");
        assert!(s.push_marker(1, 0.0, "x").is_err(), "signal stream is not a marker stream");
        assert!(s.add_stream(1, "dup", "EEG", 100.0, &eeg_meta(&["a"])).is_err(), "duplicate id");

        s.finish_stream(1).unwrap();
        assert!(s.push(1, &ramp(2, 1, 0), &[0.0]).is_err(), "pushing to a finished stream");
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn an_empty_push_is_a_no_op() {
        // A pull can legitimately return nothing; that must not write an empty chunk.
        let p = tmp("empty");
        let mut s = XdfSpooler::create(&p).unwrap();
        s.add_stream(1, "A", "EEG", 100.0, &eeg_meta(&["a"])).unwrap();
        let before = s.len;
        s.push(1, &[vec![]], &[]).unwrap();
        assert_eq!(s.len, before, "an empty push must write nothing");
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn finishing_twice_writes_one_footer() {
        // Stop and Stop-session can both land on the same stream.
        let p = tmp("twice");
        let mut s = XdfSpooler::create(&p).unwrap();
        s.add_stream(1, "A", "EEG", 100.0, &eeg_meta(&["a"])).unwrap();
        s.push(1, &ramp(1, 2, 0), &[0.0, 0.01]).unwrap();
        let a = s.finish_stream(1).unwrap();
        let b = s.finish_stream(1).unwrap();
        assert_eq!(a, b, "the second stop must not append a second footer");
        let _ = std::fs::remove_file(&p);
    }
}
