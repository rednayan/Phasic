//! Live audio-stream monitoring — play an incoming "Audio" LSL stream through the
//! speakers, alongside its plot.
//!
//! An [`AudioPlayer`] opens a `cpal` output stream whose callback pulls the newest samples
//! from the audio document's source (via the generic [`SignalSource`] interface — no
//! knowledge of the live ring's internals) and plays them at real time.  It stays a fixed
//! latency behind the write head and resyncs on drift, and resamples the stream rate to
//! the sound card's rate.  Everything is best-effort: any problem yields silence, never a
//! panic or a blocked audio thread.
//!
//! Gated behind the `audio` cargo feature (it links the system audio library).  Without
//! the feature this is a stub whose `start` returns `None`, so the app compiles and runs
//! unchanged — audio monitoring is simply unavailable.

use std::sync::Arc;

/// Whether audio playback was compiled in.
pub const AVAILABLE: bool = cfg!(feature = "audio");

/// How far (s) playback trails the live write head — a small buffer so bursty arrival and
/// clock drift don't underrun.  Also the resync target.
#[cfg(feature = "audio")]
const LATENCY_S: f64 = 0.15;

#[cfg(feature = "audio")]
pub use imp::AudioPlayer;
#[cfg(not(feature = "audio"))]
pub use stub::AudioPlayer;

#[cfg(feature = "audio")]
mod imp {
    use super::{Arc, LATENCY_S};
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

    /// Live controls the audio thread reads each callback.
    struct Shared {
        playing: AtomicBool,
        volume:  AtomicU32, // f32 bits
    }

    /// An open audio-output stream monitoring one source.  Dropping it stops playback.
    pub struct AudioPlayer {
        _stream: cpal::Stream,
        shared:  Arc<Shared>,
    }

    impl AudioPlayer {
        /// Open the default output device and start monitoring `channels` of `source`
        /// (mixed to mono), or `None` if no device / an unsupported config / a build error.
        pub fn start(
            source:   Arc<dyn crate::io::FiniteSource>,
            channels: Vec<usize>,
        ) -> Option<AudioPlayer> {
            if channels.is_empty() {
                return None;
            }
            let stream_sr = crate::io::SignalSource::sfreq(source.as_ref()) as f64;
            if stream_sr <= 0.0 {
                return None;
            }

            let host   = cpal::default_host();
            let device = host.default_output_device()?;
            let supported = device.default_output_config().ok()?;
            let sample_format = supported.sample_format();
            let config: cpal::StreamConfig = supported.into();

            let shared = Arc::new(Shared {
                playing: AtomicBool::new(true),
                volume:  AtomicU32::new(0.7f32.to_bits()),
            });

            let stream = build(&device, &config, sample_format, source, channels, stream_sr, shared.clone())?;
            stream.play().ok()?;
            Some(AudioPlayer { _stream: stream, shared })
        }

        pub fn set_playing(&self, on: bool) { self.shared.playing.store(on, Ordering::Relaxed); }
        pub fn set_volume(&self, v: f32) { self.shared.volume.store(v.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed); }
    }

    /// Build the output stream for whatever sample format the device wants, dispatching to
    /// a generic per-format writer.
    #[allow(clippy::too_many_arguments)]
    fn build(
        device: &cpal::Device,
        config: &cpal::StreamConfig,
        fmt:    cpal::SampleFormat,
        source: Arc<dyn crate::io::FiniteSource>,
        chans:  Vec<usize>,
        sr:     f64,
        shared: Arc<Shared>,
    ) -> Option<cpal::Stream> {
        use cpal::SampleFormat::*;
        let dev_ch = config.channels as usize;
        let dev_sr = config.sample_rate.0 as f64;
        let ratio  = sr / dev_sr;                 // source samples per output frame
        let mut mixer = Mixer::new(source, chans, shared, ratio, dev_ch, sr);
        let err = |e| eprintln!("[audio] stream error: {e}");
        let s = match fmt {
            F32 => device.build_output_stream(config, move |d: &mut [f32], _| mixer.fill(d), err, None),
            I16 => device.build_output_stream(config, move |d: &mut [i16], _| mixer.fill(d), err, None),
            U16 => device.build_output_stream(config, move |d: &mut [u16], _| mixer.fill(d), err, None),
            _   => device.build_output_stream(config, move |d: &mut [f32], _| mixer.fill(d), err, None),
        };
        s.ok()
    }

    /// The per-callback mixer: reads a window from the source, mixes to mono, resamples to
    /// the device rate, applies volume, and tracks the play cursor so it trails the write
    /// head by [`LATENCY_S`], resyncing on drift.
    struct Mixer {
        source: Arc<dyn crate::io::FiniteSource>,
        chans:  Vec<usize>,
        shared: Arc<Shared>,
        ratio:  f64,
        dev_ch: usize,
        latency: f64,          // samples of lag behind the write head
        cursor: f64,           // absolute source-sample position (fractional)
        started: bool,
    }

    impl Mixer {
        fn new(source: Arc<dyn crate::io::FiniteSource>, chans: Vec<usize>, shared: Arc<Shared>,
               ratio: f64, dev_ch: usize, sr: f64) -> Self {
            Self { source, chans, shared, ratio, dev_ch, latency: LATENCY_S * sr, cursor: 0.0, started: false }
        }

        fn fill<T: cpal::Sample + cpal::FromSample<f32>>(&mut self, out: &mut [T]) {
            let silence = |o: &mut [T]| o.iter_mut().for_each(|s| *s = T::from_sample(0.0f32));
            if !self.shared.playing.load(Ordering::Relaxed) {
                silence(out);
                return;
            }
            let frames = out.len() / self.dev_ch.max(1);
            let head = crate::io::SignalSource::n_samples(self.source.as_ref()) as f64;

            // Keep the cursor a latency behind the head; resync if it underran (caught up
            // to the head) or fell too far back.
            if !self.started || self.cursor > head - 1.0 || self.cursor < head - self.latency * 4.0 {
                self.cursor = (head - self.latency).max(0.0);
                self.started = true;
            }

            let start = self.cursor.floor() as usize;
            let need  = (frames as f64 * self.ratio).ceil() as usize + 2;
            let block = crate::io::SignalSource::read_raw(self.source.as_ref(), start, start + need);
            if block.is_empty() {
                silence(out);
                return;
            }
            // Mix the requested channels to mono.
            let n = block.first().map_or(0, Vec::len);
            let inv = 1.0 / self.chans.len() as f32;
            let mono: Vec<f32> = (0..n).map(|k| {
                self.chans.iter().map(|&c| block.get(c).and_then(|ch| ch.get(k)).copied().unwrap_or(0.0)).sum::<f32>() * inv
            }).collect();

            let vol   = f32::from_bits(self.shared.volume.load(Ordering::Relaxed));
            let frac0 = self.cursor - start as f64;
            for f in 0..frames {
                let p = frac0 + f as f64 * self.ratio;
                let i = p.floor() as usize;
                let fr = (p - i as f64) as f32;
                let s = match (mono.get(i), mono.get(i + 1)) {
                    (Some(&a), Some(&b)) => a * (1.0 - fr) + b * fr,
                    (Some(&a), None)     => a,
                    _                    => 0.0,
                } * vol;
                let sample = T::from_sample(s);
                for c in 0..self.dev_ch {
                    out[f * self.dev_ch + c] = sample;
                }
            }
            self.cursor += frames as f64 * self.ratio;
        }
    }
}

#[cfg(not(feature = "audio"))]
mod stub {
    use super::Arc;

    /// Stand-in when the `audio` feature is off: never starts, so playback is unavailable
    /// but every call site still compiles.
    pub struct AudioPlayer;

    impl AudioPlayer {
        pub fn start(_source: Arc<dyn crate::io::FiniteSource>, _channels: Vec<usize>) -> Option<AudioPlayer> {
            None
        }
        pub fn set_playing(&self, _on: bool) {}
        pub fn set_volume(&self, _v: f32) {}
    }
}
