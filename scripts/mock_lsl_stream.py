#!/usr/bin/env python3
"""Mock EEG + marker (+ optional audio) LSL streams for verifying g-signals live ingest.

Emits an 8-channel 256 Hz "EEG" stream of labelled sine waves + noise (in µV) and an
irregular "Markers" stream firing a label every ~3 s, so you can watch the live follow
view, channel labels, and live annotations.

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
    /tmp/lslenv/bin/python scripts/mock_lsl_stream.py [audio_file]
Then in g-signals (built with `cargo run --features lsl`):
    toolbar broadcast icon  ->  Refresh  ->  Connect "MockEEG" (and/or "MockAudio").
"""
import math
import sys
import threading
import time
import numpy as np
from pylsl import StreamInfo, StreamOutlet, local_clock

SFREQ = 256.0
CHANS = ["Fp1", "Fp2", "C3", "C4", "P7", "P8", "O1", "O2"]
CHUNK = 32  # EEG samples pushed per burst

# Audio is decoded/streamed at this rate (mono).  16 kHz mono keeps the sample volume
# modest for the live view while staying well within audible range; raise toward 44100
# and/or bump AUDIO_CH to 2 for full-fidelity stereo.
AUDIO_SR = 16000
AUDIO_CH = 1


def make_eeg_outlet():
    info = StreamInfo("MockEEG", "EEG", len(CHANS), SFREQ, "float32", "mockeeg-001")
    chans = info.desc().append_child("channels")
    for name in CHANS:
        c = chans.append_child("channel")
        c.append_child_value("label", name)
        c.append_child_value("unit", "microvolts")
        c.append_child_value("type", "EEG")
    return StreamOutlet(info, chunk_size=CHUNK, max_buffered=360)


def make_marker_outlet():
    info = StreamInfo("MockMarkers", "Markers", 1, 0.0, "string", "mockmarkers-001")
    return StreamOutlet(info)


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
        decoded = miniaudio.decode_file(
            path, output_format=miniaudio.SampleFormat.FLOAT32,
            nchannels=AUDIO_CH, sample_rate=AUDIO_SR)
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


def main():
    eeg = make_eeg_outlet()
    markers = make_marker_outlet()

    # Optional audio stream from a local file, on its own thread.
    stop = threading.Event()
    audio_thread = None
    if len(sys.argv) > 1:
        audio_thread = threading.Thread(target=stream_audio, args=(sys.argv[1], stop), daemon=True)
        audio_thread.start()

    print(f"Streaming MockEEG ({len(CHANS)} ch @ {SFREQ:.0f} Hz) + MockMarkers. Ctrl-C to stop.")

    t0 = local_clock()
    n = 0
    next_marker = t0 + 3.0
    marker_i = 0

    try:
        while True:
            # One chunk of CHUNK samples, each a list of len(CHANS) floats (µV).
            chunk = np.empty((CHUNK, len(CHANS)), dtype=np.float32)
            for j in range(CHUNK):
                t = (n + j) / SFREQ
                for ci in range(len(CHANS)):
                    freq = 8.0 + ci * 2.0            # per-channel alpha-ish tone
                    chunk[j, ci] = 30.0 * math.sin(2 * math.pi * freq * t) \
                        + np.random.randn() * 5.0    # + noise, in µV
            eeg.push_chunk(chunk.tolist())
            n += CHUNK

            now = local_clock()
            if now >= next_marker:
                marker_i += 1
                markers.push_sample([f"stim_{marker_i}"])
                print(f"  marker stim_{marker_i}")
                next_marker += 3.0

            # Pace to real time.
            target = t0 + n / SFREQ
            time.sleep(max(0.0, target - local_clock()))
    except KeyboardInterrupt:
        stop.set()
        if audio_thread is not None:
            audio_thread.join(timeout=1.0)


if __name__ == "__main__":
    main()
