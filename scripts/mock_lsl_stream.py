#!/usr/bin/env python3
"""Mock EEG + marker (+ optional audio) LSL streams for verifying g-signals live ingest.

Emits an "EEG" stream (256 channels @ 256 Hz by default, in µV) and an irregular
"Markers" stream firing a label every ~3 s, so you can watch the live follow view,
channel labels, and live annotations.  The EEG is a mix of per-channel band
oscillations (delta/theta/alpha/beta/gamma) with region-dependent amplitudes, pink
(1/f) noise, and a slowly waxing/waning alpha envelope — so every trace looks
distinct and "alive" rather than a bank of identical sines.

For ASR testing it runs in two phases: the first CALIB_SECONDS (60 s) are kept
clean so ASR can learn an uncontaminated calibration baseline, after which it
injects the artifacts ASR removes — big frontal eye-blinks, lateral EMG bursts, and
single-channel electrode pops.  Calibrate on the initial segment, enable ASR, and
watch the later bursts get reconstructed.

Channel count and sample rate are options — `-c/--channels`, `-r/--rate` (and
`--calib` for the clean window).  Up to 64 channels use the 10-10 labels below; above
that it switches to the BioSemi-style A1..H32 bank naming that high-density caps use:

    /tmp/lslenv/bin/python scripts/mock_lsl_stream.py -c 64 -r 512

Pass a local .mp3 (or .wav/.flac/.ogg) as an argument and it *also* opens a "MockAudio"
stream carrying the decoded waveform — a second, higher-rate modality to test the
multi-stream path alongside EEG:

    /tmp/lslenv/bin/python scripts/mock_lsl_stream.py ~/Music/song.mp3

Setup (once):
    python3 -m venv /tmp/lslenv
    /tmp/lslenv/bin/pip install pylsl numpy miniaudio
    # pylsl bundles a modern liblsl, so this sender is unaffected by the g-signals
    # build's vendored-liblsl issue.  miniaudio decodes mp3/wav/flac/ogg with no ffmpeg
    # or libsndfile dependency — it is only needed if you pass an audio file.

Run:
    /tmp/lslenv/bin/python scripts/mock_lsl_stream.py [-c N] [-r HZ] [audio_file]
Then in g-signals (built with `cargo run --features lsl`):
    toolbar broadcast icon  ->  Refresh  ->  Connect "MockEEG" (and/or "MockAudio").
"""
import argparse
import math
import string
import sys
import threading
import time
import numpy as np
from pylsl import StreamInfo, StreamOutlet, local_clock

SFREQ = 256.0     # default EEG rate (Hz)   — override with --rate
N_CHANS = 256     # default EEG channels    — override with --channels
BANK = 32         # channels per lettered bank in the high-density naming
# Canonical BioSemi/10-10 64-channel layout (A1..A32 then B1..B32 order).
CHANS = [
    "Fp1", "AF7", "AF3", "F1", "F3", "F5", "F7", "FT7", "FC5", "FC3", "FC1",
    "C1", "C3", "C5", "T7", "TP7", "CP5", "CP3", "CP1", "P1", "P3", "P5", "P7",
    "P9", "PO7", "PO3", "O1", "Iz", "Oz", "POz", "Pz", "CPz",
    "Fpz", "Fp2", "AF8", "AF4", "AFz", "Fz", "F2", "F4", "F6", "F8", "FT8",
    "FC6", "FC4", "FC2", "FCz", "Cz", "C2", "C4", "C6", "T8", "TP8", "CP6",
    "CP4", "CP2", "P2", "P4", "P6", "P8", "P10", "PO8", "PO4", "O2",
]

# The first CALIB_SECONDS of the EEG stream are kept deliberately clean (band
# oscillations + pink noise only) so ASR can learn an uncontaminated baseline; the
# artifacts it exists to remove — eye-blinks, EMG bursts, electrode pops — are
# injected only *after* this window.  Comfortably covers a 30–60 s calibration.
CALIB_SECONDS = 60.0

# Audio is decoded and streamed at the file's *native* sample rate and channel count
# (probed per file), so the "MockAudio" stream mirrors the source faithfully — no forced
# resample.  g-signals reads whatever rate the stream declares, so nothing downstream
# cares what it is.


def make_chans(n):
    """`n` EEG channel labels.  Up to 64 these are the canonical 10-10 names above —
    the ones the region weighting, and g-signals' topomap, actually recognise.  Beyond
    that no standard name set exists, so fall back to the lettered banks high-density
    caps ship with (A1..A32, B1..B32, … — BioSemi's 256-channel convention)."""
    if n <= len(CHANS):
        return CHANS[:n]
    return [f"{string.ascii_uppercase[i // BANK]}{i % BANK + 1}" for i in range(n)]


def make_eeg_outlet(chans, sfreq, chunk):
    info = StreamInfo("MockEEG", "EEG", len(chans), sfreq, "float32", "mockeeg-001")
    chan_desc = info.desc().append_child("channels")
    for name in chans:
        c = chan_desc.append_child("channel")
        c.append_child_value("label", name)
        c.append_child_value("unit", "microvolts")
        c.append_child_value("type", "EEG")
    return StreamOutlet(info, chunk_size=chunk, max_buffered=360)


def make_marker_outlet():
    info = StreamInfo("MockMarkers", "Markers", 1, 0.0, "string", "mockmarkers-001")
    return StreamOutlet(info)


class EegSim:
    """Vectorised, stateful pseudo-EEG generator (µV).

    Every channel gets its own jittered band frequencies, random phases and a
    region-dependent amplitude profile (posterior = strong alpha, frontal =
    stronger delta/theta), so no two traces look alike.  On top of the band
    sines we add per-sample pink (1/f) noise, a slowly waxing/waning alpha
    envelope, and the occasional big frontal eye-blink — the things that make
    real EEG look "alive" rather than a clean bank of sine waves."""

    # letter-group → anterior(+1)…posterior(-1) coordinate, drives band weights
    _AP = {"FP": 1.0, "AF": 0.8, "F": 0.55, "FT": 0.5, "FC": 0.4,
           "C": 0.0, "T": 0.0, "CP": -0.2, "TP": -0.25,
           "P": -0.6, "PO": -0.8, "O": -1.0, "I": -1.0}

    def __init__(self, chans, sfreq, calib_s=CALIB_SECONDS):
        self.sfreq = float(sfreq)
        self.n = len(chans)
        self.calib_s = float(calib_s)
        m = np.random.default_rng(7)          # fixed → stable per-channel layout
        self.rng = np.random.default_rng()    # free-running → live noise/artifacts

        y = np.array([self._ap(c, i, self.n) for i, c in enumerate(chans)])
        post = (1.0 - y) / 2.0                 # 0 frontal … 1 occipital
        front = (1.0 + y) / 2.0                # 1 frontal … 0 occipital
        self.front = front
        # lateral/temporal weighting — where EMG/muscle bursts land hardest
        self.temporal = np.array([self._temporal(c, i, self.n) for i, c in enumerate(chans)])

        jit = lambda: m.uniform(0.7, 1.3, self.n)
        pha = lambda: m.uniform(0.0, 2 * np.pi, self.n)

        # per-channel band centre frequencies (Hz)
        self.f_delta = m.uniform(1.5, 3.0, self.n)
        self.f_theta = m.uniform(4.0, 7.0, self.n)
        self.f_alpha = m.uniform(9.0, 11.5, self.n)
        self.f_beta  = m.uniform(15.0, 25.0, self.n)
        self.f_gamma = m.uniform(30.0, 45.0, self.n)
        # per-channel band amplitudes (µV), shaped by scalp region
        self.a_delta = (12.0 + 8.0 * front) * jit()
        self.a_theta = (8.0 + 6.0 * front) * jit()
        self.a_alpha = (6.0 + 22.0 * post) * jit()
        self.a_beta  = (4.0 + 3.0 * front) * jit()
        self.a_gamma = 1.5 * jit()
        # per-channel band phases
        self.p_delta, self.p_theta, self.p_alpha = pha(), pha(), pha()
        self.p_beta, self.p_gamma = pha(), pha()
        # slow alpha waxing/waning envelope (0.05–0.2 Hz)
        self.f_aenv = m.uniform(0.05, 0.2, self.n)
        self.p_aenv = pha()

        self.noise_scale = 5.0
        self.k = [np.zeros(self.n) for _ in range(7)]  # Paul-Kellet pink state
        # One artifact at a time, injected only *after* the clean calibration window
        # so ASR gets an uncontaminated baseline then clear bursts to reconstruct.
        self.art_left = 0            # samples remaining in the active artifact
        self.art_len  = 1
        self.art_kind = None         # "blink" | "muscle" | "pop"
        self.art_mask = front        # per-channel spatial weighting of the artifact
        self.art_amp  = 0.0

    @classmethod
    def _ap(cls, name, i, n):
        s = "".join(ch for ch in name if ch.isalpha()).upper().rstrip("Z")
        if s in cls._AP:
            return cls._AP[s]
        # Non-10-10 label (the A1..H32 banks): no name carries a position, so sweep the
        # index anterior→posterior.  Not a real cap geometry — just enough spatial
        # structure that the traces and artifacts don't all look alike.
        return 1.0 - 2.0 * i / max(1, n - 1)

    @staticmethod
    def _temporal(name, i, n):
        """Weight (0–1) for how strongly muscle/EMG bursts hit this electrode —
        lateral temporal/frontal sites the most, midline the least."""
        grp = "".join(c for c in name if c.isalpha()).upper().rstrip("Z")
        num = "".join(c for c in name if c.isdigit())
        if grp in ("T", "FT", "TP", "F", "FC", "C", "CP", "P", "FP", "AF", "PO", "O", "I"):
            base = 1.0 if grp in ("T", "FT", "TP") else \
                   0.5 if grp in ("F", "FC", "C", "CP", "P") else 0.2
            lat = min(int(num), 10) / 10.0 if num else 0.3   # bigger index → more lateral
            return base * (0.4 + 0.6 * lat)
        # Banked label: treat position within its bank as the lateral coordinate.
        return 0.3 + 0.7 * ((i % BANK) / (BANK - 1.0))

    def _spawn_artifact(self):
        """Pick and arm the next artifact (mutually exclusive — one at a time)."""
        kind = self.rng.choice(("blink", "muscle", "pop"), p=(0.4, 0.4, 0.2))
        self.art_kind = kind
        if kind == "blink":                       # slow, large, frontal eye-blink
            self.art_len  = max(1, int(0.30 * self.sfreq))
            self.art_mask = self.front
            self.art_amp  = self.rng.uniform(60.0, 110.0)
        elif kind == "muscle":                    # lateral EMG burst (broadband HF)
            self.art_len  = max(1, int(self.rng.uniform(0.4, 0.9) * self.sfreq))
            self.art_mask = self.temporal
            self.art_amp  = self.rng.uniform(30.0, 60.0)
        else:                                     # single-channel electrode pop
            self.art_len  = max(1, int(0.12 * self.sfreq))
            mask = np.zeros(self.n)
            mask[self.rng.integers(self.n)] = 1.0
            self.art_mask = mask
            self.art_amp  = self.rng.uniform(120.0, 200.0) * self.rng.choice((-1.0, 1.0))
        self.art_left = self.art_len

    def _apply_artifact(self, row):
        """Add the active artifact's contribution to one sample `row` (shape n)."""
        frac = (self.art_len - self.art_left) / self.art_len   # 0 → 1 over its life
        if self.art_kind == "muscle":
            # smooth on/off window × fresh broadband noise → a high-variance burst
            env = math.sin(math.pi * frac)
            row += self.art_amp * env * self.rng.standard_normal(self.n) * self.art_mask
        elif self.art_kind == "pop":
            env = math.exp(-6.0 * frac)            # sharp onset, fast decay
            row += self.art_amp * env * self.art_mask
        else:                                      # blink: smooth raised bump
            env = math.sin(math.pi * frac)
            row += self.art_amp * env * self.art_mask

    def chunk(self, n0, count):
        """Return a (count, n_chan) float32 array starting at sample index n0."""
        t = (n0 + np.arange(count)) / self.sfreq
        tt = t[:, None]                        # (count, 1) broadcasts over chans
        tau = 2 * np.pi
        aenv = 0.35 + 0.65 * 0.5 * (1 + np.sin(tau * self.f_aenv * tt + self.p_aenv))
        sig = (self.a_delta * np.sin(tau * self.f_delta * tt + self.p_delta)
               + self.a_theta * np.sin(tau * self.f_theta * tt + self.p_theta)
               + self.a_alpha * aenv * np.sin(tau * self.f_alpha * tt + self.p_alpha)
               + self.a_beta * np.sin(tau * self.f_beta * tt + self.p_beta)
               + self.a_gamma * np.sin(tau * self.f_gamma * tt + self.p_gamma))

        # per-sample pink noise + occasional frontal eye-blink (both stateful)
        k = self.k
        for j in range(count):
            w = self.rng.standard_normal(self.n)
            k[0] = 0.99886 * k[0] + w * 0.0555179
            k[1] = 0.99332 * k[1] + w * 0.0750759
            k[2] = 0.96900 * k[2] + w * 0.1538520
            k[3] = 0.86650 * k[3] + w * 0.3104856
            k[4] = 0.55000 * k[4] + w * 0.5329522
            k[5] = -0.7616 * k[5] - w * 0.0168980
            pink = k[0] + k[1] + k[2] + k[3] + k[4] + k[5] + k[6] + w * 0.5362
            k[6] = w * 0.115926
            sig[j] += pink * self.noise_scale

            # Artifacts, but only once the clean calibration window has elapsed.
            if self.art_left > 0:
                self._apply_artifact(sig[j])
                self.art_left -= 1
            elif (n0 + j) / self.sfreq >= self.calib_s and self.rng.random() < 0.0015:
                self._spawn_artifact()             # ≈ one artifact every few seconds

        return sig.astype(np.float32)


class SineSim:
    """Plain sine-wave generator (µV) — the simple counterpart to `EegSim`.

    Every channel gets a clean sine at `freq` Hz; channels are spread evenly in
    phase so a bank of them stays visually distinct rather than overlapping into
    one line.  No noise, no artifacts, no calibration phase — just a reference
    waveform for eyeballing scaling, rate, and the live sweep."""

    def __init__(self, chans, sfreq, freq, amp=20.0):
        self.sfreq = float(sfreq)
        self.n = len(chans)
        self.freq = float(freq)
        self.amp = float(amp)
        self.phase = np.linspace(0.0, 2 * np.pi, self.n, endpoint=False)  # (n,)

    def chunk(self, n0, count):
        """Return a (count, n_chan) float32 array starting at sample index n0."""
        t = (n0 + np.arange(count)) / self.sfreq
        sig = self.amp * np.sin(2 * np.pi * self.freq * t[:, None] + self.phase)
        return sig.astype(np.float32)


def stream_audio(path, stop):
    """Decode `path` and push it as the "MockAudio" LSL stream on this thread, looping
    forever (paced to real time) until `stop` is set.  Runs independently of the EEG loop
    so the two rates don't have to line up."""
    try:
        import miniaudio
    except ImportError:
        print("  [audio] miniaudio not installed — skipping audio "
              "(pip install miniaudio).", file=sys.stderr)
        return

    try:
        # Probe the file's native rate/channels, then decode to float32 at those exact
        # values so miniaudio does no resample or down-mix.
        finfo   = miniaudio.get_file_info(path)
        decoded = miniaudio.decode_file(
            path, output_format=miniaudio.SampleFormat.FLOAT32,
            nchannels=finfo.nchannels, sample_rate=finfo.sample_rate)
    except Exception as e:  # noqa: BLE001 — a mock; any decode failure just skips audio
        print(f"  [audio] could not decode {path!r}: {e}", file=sys.stderr)
        return

    sr = decoded.sample_rate
    data = np.array(decoded.samples, dtype=np.float32).reshape(-1, decoded.nchannels)
    if data.size == 0:
        print(f"  [audio] {path!r} decoded to no samples — skipping.", file=sys.stderr)
        return

    info = StreamInfo("MockAudio", "Audio", decoded.nchannels, sr, "float32", "mockaudio-001")
    chans = info.desc().append_child("channels")
    for i in range(decoded.nchannels):
        c = chans.append_child("channel")
        c.append_child_value("label", "audio" if decoded.nchannels == 1 else f"audio{i + 1}")
        c.append_child_value("unit", "au")   # normalized float samples, ~[-1, 1]
        c.append_child_value("type", "Audio")
    chunk = max(1, int(sr * 0.05))            # ~50 ms bursts
    out = StreamOutlet(info, chunk_size=chunk, max_buffered=360)

    n_total = len(data)
    secs = n_total / sr
    print(f"Streaming MockAudio ({decoded.nchannels} ch @ {sr:.0f} Hz, {secs:.1f} s, "
          f"looping) from {path}")

    t0 = local_clock()
    n = 0
    while not stop.is_set():
        i = n % n_total
        block = data[i:i + chunk]
        if len(block) < chunk:                # wraps past the end → stitch from the start
            block = np.vstack([block, data[:chunk - len(block)]])
        out.push_chunk(block.tolist())
        n += chunk
        target = t0 + n / sr
        time.sleep(max(0.0, target - local_clock()))


def parse_args():
    p = argparse.ArgumentParser(
        description="Mock EEG + marker (+ optional audio) LSL streams for g-signals.")
    p.add_argument("audio", nargs="?", metavar="AUDIO_FILE",
                   help="optional .mp3/.wav/.flac/.ogg to also stream as 'MockAudio'")
    p.add_argument("-c", "--channels", type=int, default=N_CHANS, metavar="N",
                   help=f"EEG channel count (default {N_CHANS}); <=64 uses 10-10 labels, "
                        "above that the A1..H32 banks")
    p.add_argument("-r", "--rate", type=float, default=SFREQ, metavar="HZ",
                   help=f"EEG sample rate in Hz (default {SFREQ:.0f})")
    p.add_argument("--calib", type=float, default=CALIB_SECONDS, metavar="SEC",
                   help=f"clean ASR-calibration window before artifacts start "
                        f"(default {CALIB_SECONDS:.0f})")
    p.add_argument("--sine", action="store_true",
                   help="emit plain sine waves instead of the realistic pseudo-EEG "
                        "(no noise/artifacts/calibration); rate at --sine-freq")
    p.add_argument("--sine-freq", type=float, default=10.0, metavar="HZ",
                   help="frequency of the --sine waveform in Hz (default 10)")
    a = p.parse_args()
    if a.channels < 1:
        p.error("--channels must be >= 1")
    if a.channels > BANK * len(string.ascii_uppercase):
        p.error(f"--channels must be <= {BANK * len(string.ascii_uppercase)} (A1..Z{BANK})")
    if not a.rate > 0.0:
        p.error("--rate must be > 0")
    if not a.sine_freq > 0.0:
        p.error("--sine-freq must be > 0")
    return a


def main():
    args  = parse_args()
    sfreq = args.rate
    chans = make_chans(args.channels)
    # ~40 pushes/s, whatever the rate — a realistic transport cadence, not an arbitrary
    # one.  Real amps don't push per sample: a wireless headset is bounded by its BLE
    # connection interval (7.5 ms floor, 25-50 ms typical for power), so a 250 Hz stream
    # arrives ~25-40 times a second in bursts of several samples.  The samples are still
    # exactly 1/sfreq apart and timestamped as such — only *delivery* is bursty.  This was
    # ~8/s, which is ~4x coarser than any real device and made the live sweep look far
    # jerkier than hardware would.
    chunk_n = max(1, round(sfreq / 150.0))

    eeg = make_eeg_outlet(chans, sfreq, chunk_n)
    markers = make_marker_outlet()
    sim = SineSim(chans, sfreq, args.sine_freq) if args.sine \
        else EegSim(chans, sfreq, args.calib)

    # Optional audio stream from a local file, on its own thread.
    stop = threading.Event()
    audio_thread = None
    if args.audio:
        audio_thread = threading.Thread(target=stream_audio, args=(args.audio, stop), daemon=True)
        audio_thread.start()

    print(f"Streaming MockEEG ({len(chans)} ch @ {sfreq:.0f} Hz) + MockMarkers. Ctrl-C to stop.")
    if args.sine:
        print(f"  plain {args.sine_freq:.1f} Hz sine waves (no noise/artifacts).")
    else:
        print(f"  first {args.calib:.0f}s are clean (ASR calibration); "
              f"blinks/EMG/pops start after.")

    t0 = local_clock()
    n = 0
    next_marker = t0 + 3.0
    marker_i = 0
    artifacts_live = False

    try:
        while True:
            # One chunk of chunk_n samples, each a list of len(chans) floats (µV).
            chunk = sim.chunk(n, chunk_n)
            eeg.push_chunk(chunk.tolist())
            n += chunk_n

            if not args.sine and not artifacts_live and n / sfreq >= args.calib:
                artifacts_live = True
                print(f"  calibration window over ({args.calib:.0f}s) — "
                      f"injecting artifacts now.")

            now = local_clock()
            if now >= next_marker:
                marker_i += 1
                markers.push_sample([f"stim_{marker_i}"])
                print(f"  marker stim_{marker_i}")
                next_marker += 3.0

            # Pace to real time.
            target = t0 + n / sfreq
            time.sleep(max(0.0, target - local_clock()))
    except KeyboardInterrupt:
        stop.set()
        if audio_thread is not None:
            audio_thread.join(timeout=1.0)


if __name__ == "__main__":
    main()
