//! Live Replay engine: streams any loaded finite recording (`FiniteSource`) +
//! its annotations into a standard [`LiveRing`] / [`LiveSource`] in real time.
//!
//! Because downstream consumers only see a normal `LiveSource` (`Document::live`),
//! every live feature — sweeping oscilloscope, causal IIR filtering (`FilterState`),
//! live CAR/CSD, live ASR / rASR, live rolling spectrum, live band topomap, ecHT
//! phase tracker, and the live Riemannian BCI decoder — works identically on
//! recorded files without a physical LSL headset.
//!
//! **Scientific integrity:** Replay always streams the original **raw** samples
//! into the ring while copying compatible causal settings (`filters`, `montage`,
//! `interp`, `ch_kinds`, `channels`, `asr`) onto the replay document so causal
//! processing runs honestly on-the-fly with zero acausal look-ahead leakage.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

use eframe::egui;

use crate::data::live::{LiveRing, LiveSource, RING_SECONDS};
use crate::io::{Annotation, FiniteSource};

use super::{App, DocId, Document, Pane, PlotView};

/// Preset replay speeds offered in the live replay transport bar.
pub(crate) const REPLAY_SPEEDS: [f64; 5] = [0.25, 0.5, 1.0, 2.0, 4.0];

/// Lock-free shared control block between the UI transport bar, `Document`, and
/// the background replay feeder thread.
pub(crate) struct ReplayControl {
    paused:        AtomicBool,
    looping:       AtomicBool,
    stop:          AtomicBool,
    /// Playback speed × 100 (e.g. `100` = `1.0×`, `200` = `2.0×`).
    speed_x100:    AtomicU32,
    /// Current read position in the source recording (`0..=total_samples`).
    cursor_sample: AtomicUsize,
    /// Pending seek target (`usize::MAX` = no pending seek).
    seek_to:       AtomicUsize,
    /// Total samples in the source recording.
    pub(crate) total_samples: usize,
    /// Native sample rate of the source recording (Hz).
    pub(crate) sfreq:         f32,
}

impl ReplayControl {
    pub(crate) fn new(total_samples: usize, sfreq: f32) -> Self {
        Self {
            paused:        AtomicBool::new(false),
            looping:       AtomicBool::new(true),
            stop:          AtomicBool::new(false),
            speed_x100:    AtomicU32::new(100),
            cursor_sample: AtomicUsize::new(0),
            seek_to:       AtomicUsize::new(usize::MAX),
            total_samples,
            sfreq,
        }
    }

    pub(crate) fn is_paused(&self) -> bool { self.paused.load(Ordering::Relaxed) }
    pub(crate) fn set_paused(&self, p: bool) { self.paused.store(p, Ordering::Relaxed); }
    pub(crate) fn toggle_pause(&self) {
        let was = self.is_paused();
        // If replay finished at EOF (not looping) and user hits Play, restart from 0.
        if was && self.cursor_sample.load(Ordering::Relaxed) >= self.total_samples {
            self.request_seek(0);
        }
        self.paused.store(!was, Ordering::Relaxed);
    }

    pub(crate) fn is_looping(&self) -> bool { self.looping.load(Ordering::Relaxed) }
    pub(crate) fn toggle_loop(&self) {
        self.looping.fetch_xor(true, Ordering::Relaxed);
    }

    pub(crate) fn speed(&self) -> f64 {
        (self.speed_x100.load(Ordering::Relaxed).max(10)) as f64 / 100.0
    }
    pub(crate) fn set_speed(&self, mult: f64) {
        let v = (mult.clamp(0.1, 16.0) * 100.0).round() as u32;
        self.speed_x100.store(v.max(10), Ordering::Relaxed);
    }

    pub(crate) fn cursor_sample(&self) -> usize {
        self.cursor_sample.load(Ordering::Relaxed).min(self.total_samples)
    }

    /// `(current_s, total_s)` within the source recording.
    pub(crate) fn progress_s(&self) -> (f64, f64) {
        let fs = (self.sfreq as f64).max(1.0);
        (self.cursor_sample() as f64 / fs, self.total_samples as f64 / fs)
    }

    pub(crate) fn request_seek(&self, sample: usize) {
        self.seek_to.store(sample.min(self.total_samples), Ordering::Relaxed);
    }

    pub(crate) fn request_stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }

    pub(crate) fn is_stopped(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
    }
}

/// Active live replay session tracked by `App`.
pub(crate) struct ReplaySession {
    pub(crate) doc:     DocId,
    pub(crate) control: Arc<ReplayControl>,
    pub(crate) markers: mpsc::Receiver<(f64, String)>,
}

/// Spawn the background replay feeder pushing `~20 ms` raw chunks into `ring`
/// and emitting matching annotations onto `marker_tx` on the monotonic replay clock.
pub(crate) fn spawn_replay_worker(
    source:    Arc<dyn FiniteSource>,
    ring:      Arc<Mutex<LiveRing>>,
    mut anns:  Vec<Annotation>,
    control:   Arc<ReplayControl>,
    marker_tx: mpsc::Sender<(f64, String)>,
    ctx:       Option<egui::Context>,
) {
    anns.sort_by(|a, b| a.onset_s.total_cmp(&b.onset_s));
    let total = source.n_samples();
    let fs = (source.sfreq() as f64).max(1.0);
    // ~20 ms chunks (50 Hz cadence) so oscilloscope glide + phase dial stay butter-smooth.
    let chunk_n = ((fs * 0.020).round() as usize).clamp(1, 512);

    std::thread::spawn(move || {
        let mut cursor = 0usize;
        let mut emitted = 0usize;
        let mut ann_ptr = 0usize;
        let mut next_tick = Instant::now();

        while !control.is_stopped() {
            // Handle any pending seek immediately (even while paused).
            let req = control.seek_to.swap(usize::MAX, Ordering::Relaxed);
            if req != usize::MAX {
                cursor = req.min(total);
                control.cursor_sample.store(cursor, Ordering::Relaxed);
                let cur_s = cursor as f64 / fs;
                ann_ptr = anns.partition_point(|a| a.onset_s < cur_s);
                next_tick = Instant::now();
            }

            if control.is_paused() || total == 0 {
                std::thread::sleep(Duration::from_millis(15));
                next_tick = Instant::now();
                continue;
            }

            // End-of-file handling: wrap if looping, otherwise pause at EOF.
            if cursor >= total {
                if control.is_looping() {
                    cursor = 0;
                    ann_ptr = 0;
                    control.cursor_sample.store(0, Ordering::Relaxed);
                } else {
                    control.set_paused(true);
                    if let Some(c) = &ctx { c.request_repaint(); }
                    continue;
                }
            }

            let end = (cursor + chunk_n).min(total);
            let n_read = end - cursor;
            let raw = source.read_raw(cursor, end);

            if !raw.is_empty() && n_read > 0 {
                ring.lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(&raw);

                // Emit annotations whose source onset sits in [t0, t1), stamped onto
                // the monotonic replay timeline so markers stay aligned across loops.
                let t0 = cursor as f64 / fs;
                let t1 = end as f64 / fs;
                while ann_ptr < anns.len() && anns[ann_ptr].onset_s < t1 {
                    let a = &anns[ann_ptr];
                    if a.onset_s >= t0 {
                        let offset = (a.onset_s - t0).max(0.0);
                        let live_onset = emitted as f64 / fs + offset;
                        let _ = marker_tx.send((live_onset, a.text.clone()));
                    }
                    ann_ptr += 1;
                }

                cursor = end;
                emitted += n_read;
                control.cursor_sample.store(cursor, Ordering::Relaxed);
                if let Some(c) = &ctx { c.request_repaint(); }
            }

            // Drift-free pacing scaled by current playback speed.  Sleep in short slices
            // until `next_tick` so slow speeds (0.25× / 0.5×) pace accurately while Pause,
            // Stop, Seek, and Speed changes stay responsive within ≤ 15 ms.
            let mut speed = control.speed();
            let step_dur = Duration::from_secs_f64((n_read as f64 / fs) / speed);
            next_tick += step_dur;
            loop {
                let now = Instant::now();
                if next_tick <= now {
                    if now - next_tick > Duration::from_millis(200) {
                        // Re-anchor after a system stall rather than bursting stale history.
                        next_tick = now;
                    }
                    break;
                }
                if control.is_stopped()
                    || control.is_paused()
                    || control.seek_to.load(Ordering::Relaxed) != usize::MAX
                {
                    next_tick = now;
                    break;
                }
                let cur_speed = control.speed();
                if (cur_speed - speed).abs() > 1e-6 {
                    let rem_s = (next_tick - now).as_secs_f64() * (speed / cur_speed);
                    next_tick = now + Duration::from_secs_f64(rem_s);
                    speed = cur_speed;
                    continue;
                }
                std::thread::sleep((next_tick - now).min(Duration::from_millis(15)));
            }
        }
    });
}

impl App {
    /// Launch a **Live Replay** session from an open finite recording: streams
    /// raw samples into a fresh `LiveSource`, copies compatible causal edits
    /// (filters, montage, bad-channel interp, channel kinds/visibility, ASR/rASR
    /// settings), opens the live sweeping plot + split BCI Studio pane, and
    /// leaves the original offline document untouched.
    pub(crate) fn start_replay(&mut self, src_doc_id: DocId, ctx: &egui::Context) {
        let Some(src_doc) = self.documents.iter().find(|d| d.id == src_doc_id) else {
            return;
        };
        if src_doc.is_live() {
            return;
        }
        let Some(raw_src) = src_doc.source.clone() else {
            return;
        };
        let total = raw_src.n_samples();
        let sfreq = raw_src.sfreq();
        if total == 0 || sfreq <= 0.0 {
            self.notice = Some(("Cannot replay an empty recording".into(), Instant::now()));
            return;
        }

        let names = raw_src.channel_names().to_vec();
        let meta = if !src_doc.ch_meta.is_empty() {
            src_doc.ch_meta.clone()
        } else {
            raw_src.channel_meta().map(<[_]>::to_vec)
                .unwrap_or_else(|| names.iter().map(|n| crate::signal::ChannelMeta::resolve(n, "", "", "")).collect())
        };
        let anns = src_doc.edits.annotations_io();
        let electrodes = src_doc.electrodes.clone();
        let src_name = src_doc.file_name.clone().unwrap_or_else(|| "recording".into());

        // Copy compatible causal settings (skipping acausal ZapLine, crops, offline ICA).
        let carried_filters      = src_doc.edits.filters.clone();
        let carried_filter_scope = src_doc.edits.filter_scope;
        let carried_montage      = src_doc.edits.montage.clone();
        let carried_interp       = src_doc.edits.interp.clone();
        let carried_ch_kinds     = src_doc.edits.ch_kinds.clone();
        let carried_channels     = src_doc.edits.channels.clone();
        let carried_asr          = src_doc.edits.asr;
        let had_acausal          = src_doc.edits.zapline.is_some_and(|z| z.enabled)
            || src_doc.edits.ica.is_some()
            || !src_doc.edits.crops.is_empty();
        let has_eeg = meta.iter().any(|m| m.kind == crate::signal::ChannelKind::Eeg);

        let ring = Arc::new(Mutex::new(LiveRing::new(names, sfreq, RING_SECONDS)));
        let live_src: Arc<dyn FiniteSource> = Arc::new(LiveSource::with_meta(ring.clone(), meta.clone()));
        let control = Arc::new(ReplayControl::new(total, sfreq));

        let id = self.next_doc_id;
        self.next_doc_id += 1;
        let mut doc = Document::live(id, live_src, format!("Replay · {src_name}"));
        doc.ch_meta            = meta;
        doc.electrodes         = electrodes;
        doc.replay             = Some(control.clone());
        doc.edits.filters      = carried_filters;
        doc.edits.filter_scope = carried_filter_scope;
        doc.edits.montage      = carried_montage;
        doc.edits.interp       = carried_interp;
        doc.edits.ch_kinds     = carried_ch_kinds;
        doc.edits.channels     = carried_channels;
        doc.edits.asr          = carried_asr;
        self.documents.push(doc);

        // Close any open LSL browser modal so it doesn't float over the newly launched replay.
        self.show_lsl = false;
        self.lsl_connect_error = None;

        let (mtx, mrx) = mpsc::channel();
        spawn_replay_worker(raw_src, ring, anns, control.clone(), mtx, Some(ctx.clone()));
        self.replays.push(ReplaySession { doc: id, control, markers: mrx });

        // Open the sweeping live plot tab, and split BCI Studio right beside it when EEG is present.
        self.insert_pane(Pane::Plot(PlotView::new_replay(id)));
        if has_eeg {
            self.add_bci_pane(id);
        }

        let note = if had_acausal {
            "Live Replay started from raw samples (causal filters & montage carried over; acausal ZapLine/ICA/crops omitted)"
        } else {
            "Live Replay started — streaming raw samples causally"
        };
        self.notice = Some((note.into(), Instant::now()));
    }

    /// Drain incoming replay markers onto each replay document's annotations
    /// (direct append, keeping undo clean) and keep repainting while active.
    pub(super) fn poll_replays(&mut self, ctx: &egui::Context) {
        if self.replays.is_empty() {
            return;
        }
        // Drop any replay whose document was closed, stopping its worker thread.
        let open_ids: std::collections::HashSet<DocId> = self.documents.iter().map(|d| d.id).collect();
        self.replays.retain(|r| {
            if open_ids.contains(&r.doc) && !r.control.is_stopped() {
                true
            } else {
                r.control.request_stop();
                false
            }
        });

        let mut any_running = false;
        for r in &self.replays {
            if !r.control.is_paused() {
                any_running = true;
            }
            if let Some(doc) = self.documents.iter_mut().find(|d| d.id == r.doc) {
                while let Ok((onset, text)) = r.markers.try_recv() {
                    doc.edits.add_annotation(onset.max(0.0), text);
                }
            }
        }
        if any_running {
            ctx.request_repaint();
        }
    }

    /// Stop a live replay session cleanly and close its replay document & panes.
    pub(crate) fn stop_replay(&mut self, doc_id: DocId) -> bool {
        let Some(pos) = self.replays.iter().position(|r| r.doc == doc_id) else {
            return false;
        };
        self.replays[pos].control.request_stop();
        self.replays.remove(pos);
        self.close_document(doc_id);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::PlotCache;
    use crate::io::{ExportChannel, ExportData, SignalSource};

    struct MemTestSrc {
        names: Vec<String>,
        ch:    Vec<Vec<f32>>,
        sf:    f32,
    }
    impl SignalSource for MemTestSrc {
        fn duration_s(&self) -> f64 { self.ch[0].len() as f64 / self.sf as f64 }
        fn sfreq(&self) -> f32 { self.sf }
        fn channel_names(&self) -> &[String] { &self.names }
        fn format(&self) -> &'static str { "TEST" }
        fn start_time(&self) -> Option<String> { None }
        fn n_samples(&self) -> usize { self.ch[0].len() }
        fn read_raw(&self, i0: usize, i1: usize) -> Vec<Vec<f32>> {
            self.ch.iter().map(|c| c[i0.min(c.len())..i1.min(c.len())].to_vec()).collect()
        }
        fn window_bytes(&self, _: f64, _: f64) -> usize { 0 }
        fn decode_view_fast(&self, _: f64, _: f64, _: usize, _: Option<f64>) -> PlotCache {
            unimplemented!()
        }
    }
    impl FiniteSource for MemTestSrc {
        fn file_size(&self) -> u64 { 0 }
        fn export(&self) -> ExportData {
            ExportData {
                channels: self.names.iter().cloned().zip(self.ch.iter().cloned())
                    .map(|(name, samples)| ExportChannel {
                        name, unit: "uV".into(), kind: Default::default(), samples, bdf: None,
                    }).collect(),
                sfreq: self.sf, samples_per_record: 0, record_duration_s: 0.0,
                start: None, n_samples: self.ch[0].len(),
            }
        }
    }

    #[test]
    fn replay_worker_streams_samples_and_emits_timed_markers() {
        let sf = 200.0f32;
        let n = 40; // 0.20 s
        let src: Arc<dyn FiniteSource> = Arc::new(MemTestSrc {
            names: vec!["Cz".into(), "Pz".into()],
            ch: vec![(0..n).map(|i| i as f32).collect(), vec![1.0; n]],
            sf,
        });
        let ring = Arc::new(Mutex::new(LiveRing::new(vec!["Cz".into(), "Pz".into()], sf, 5.0)));
        let ctrl = Arc::new(ReplayControl::new(n, sf));
        ctrl.set_speed(10.0); // fast for unit test (~20 ms total)
        ctrl.toggle_loop();   // loop = false ⇒ stops at EOF
        let anns = vec![
            Annotation { onset_s: 0.05, duration_s: 0.0, text: "target".into() },
            Annotation { onset_s: 0.15, duration_s: 0.0, text: "standard".into() },
        ];
        let (tx, rx) = mpsc::channel();
        spawn_replay_worker(src, ring.clone(), anns, ctrl.clone(), tx, None);

        // Wait up to 1 s for replay to hit EOF and auto-pause.
        let start = Instant::now();
        while !ctrl.is_paused() && start.elapsed() < Duration::from_secs(1) {
            std::thread::sleep(Duration::from_millis(5));
        }
        ctrl.request_stop();

        let pushed = ring.lock().unwrap().total();
        assert_eq!(pushed, n, "all {n} raw samples should be pushed into LiveRing");
        let got: Vec<(f64, String)> = rx.try_iter().collect();
        assert_eq!(got.len(), 2, "expected both markers emitted, got {got:?}");
        assert_eq!(got[0].1, "target");
        assert!((got[0].0 - 0.05).abs() < 1e-6);
        assert_eq!(got[1].1, "standard");
        assert!((got[1].0 - 0.15).abs() < 1e-6);
    }

    #[test]
    fn replay_worker_honors_slow_speed_pacing() {
        let sf = 200.0f32;
        let n = 16; // 0.08 s (4 chunks of 20 ms); at 0.25× speed target wall time is ~320 ms.
        let src: Arc<dyn FiniteSource> = Arc::new(MemTestSrc {
            names: vec!["Cz".into()],
            ch: vec![vec![1.0; n]],
            sf,
        });
        let ring = Arc::new(Mutex::new(LiveRing::new(vec!["Cz".into()], sf, 5.0)));
        let ctrl = Arc::new(ReplayControl::new(n, sf));
        ctrl.set_speed(0.25);
        ctrl.toggle_loop(); // stop at EOF
        let (tx, _rx) = mpsc::channel();
        let start = Instant::now();
        spawn_replay_worker(src, ring.clone(), Vec::new(), ctrl.clone(), tx, None);

        while !ctrl.is_paused() && start.elapsed() < Duration::from_secs(2) {
            std::thread::sleep(Duration::from_millis(5));
        }
        let elapsed = start.elapsed();
        ctrl.request_stop();

        assert_eq!(ring.lock().unwrap().total(), n);
        assert!(
            elapsed >= Duration::from_millis(220),
            "0.25× replay of 0.08 s finished too fast: {elapsed:?}",
        );
        assert!(
            elapsed < Duration::from_secs(2),
            "0.25× replay stalled: {elapsed:?}",
        );
    }
}
