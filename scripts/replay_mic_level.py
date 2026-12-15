#!/usr/bin/env python3
"""
Replay a speech WAV through the meeting pipeline as if it came from a mic at a chosen level.

The WAV is resampled to 48 kHz, scaled to an RMS of --speech-rms, and white noise
at --noise-rms is added. Then it runs the real code path, block by block:
mic leveler (as the mixer runs it) -> x0.7 mixer gain -> ChunkRecorder (pause mode, dev_config
lengths) -> the transcription gate. One line per chunk, then totals.

`ref_speech` is how much speech the same stretch of the clean WAV holds, so a chunk the gate
skipped with ref_speech >= 0.3 s is speech that would have been lost.

Usage
-----
    python scripts/replay_mic_level.py samples/benchmark_sample.wav --speech-rms 0.001 --noise-rms 0.0002
    python scripts/replay_mic_level.py samples/benchmark_sample.wav --speech-rms 0 --noise-rms 0.05
    python scripts/replay_mic_level.py samples/benchmark_sample.wav --speech-rms 0.001 --transcribe
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from app import dev_config  # noqa: E402
from app.audio_leveler import AudioLeveler, build_leveler_config  # noqa: E402
from app.capture import FRAMES_PER_READ_MEETING, MIXER_GAIN_MEETING  # noqa: E402
from app.chunk_recorder import ChunkRecorder  # noqa: E402
from app.settings import load_settings  # noqa: E402
from app.speech_detector import speech_seconds  # noqa: E402
from app.transcription import MIN_SPEECH_SEC, should_transcribe  # noqa: E402

RATE = 48000
REF_RMS = 0.05


def _load(path: str) -> np.ndarray:
    """Mono float32 at 16 kHz, scaled to an RMS of REF_RMS."""
    sr, raw = wavfile.read(path)
    x = raw.astype(np.float32)
    if np.issubdtype(raw.dtype, np.integer):
        x = x / float(np.iinfo(raw.dtype).max + 1)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if sr != 16000:
        x = resample_poly(x, 16000, sr).astype(np.float32)
    return (x * (REF_RMS / float(np.sqrt(np.mean(x * x))))).astype(np.float32)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("wav")
    parser.add_argument("--speech-rms", type=float, default=0.001, help="speech level at the mic; 0 for noise only")
    parser.add_argument("--noise-rms", type=float, default=0.0002, help="white noise added at the mic")
    parser.add_argument("--transcribe", action="store_true", help="run kept chunks through Parakeet and print the text")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    ref16 = _load(args.wav)
    if args.speech_rms <= 0:
        ref16 = np.zeros_like(ref16)
    mic = resample_poly(ref16 * (args.speech_rms / REF_RMS), 3, 1).astype(np.float32)
    mic += np.random.default_rng(args.seed).normal(0, args.noise_rms, mic.shape).astype(np.float32)

    settings = load_settings()
    leveler = AudioLeveler(build_leveler_config(settings))
    print(
        "speech_rms=%g noise_rms=%g sensitivity=%.2f leveling=%s chunks min=%.1fs max=%.1fs pause=%.2fs"
        % (args.speech_rms, args.noise_rms, leveler.cfg.input_sensitivity, leveler.cfg.enabled,
           dev_config.VAD_MIN_CHUNK_SEC, dev_config.VAD_MAX_CHUNK_SEC, dev_config.VAD_SILENCE_SEC)
    )

    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        offset = [0]

        def on_chunk(path, rms):
            _sr, data = wavfile.read(path)
            mono = data.astype(np.float32) / 32768.0
            start = offset[0]
            offset[0] += len(mono)
            keep, reason, speech_sec = should_transcribe(mono)
            ref_sec = speech_seconds(ref16[start:start + len(mono)])
            rows.append((path, keep, ref_sec))
            print(
                "chunk %2d  at %5.1fs  dur %5.2fs  rms %.5f  gain %+5.1f dB  speech %5.2fs  ref_speech %5.2fs  %s"
                % (len(rows), start / 16000, len(mono) / 16000, rms, leveler.gain_db, speech_sec, ref_sec,
                   "KEEP" if keep else "skip (%s)" % reason)
            )

        rec = ChunkRecorder(
            sample_rate=RATE, asr_sample_rate=16000, temp_dir=tmp, on_chunk_ready=on_chunk,
            use_silence_chunking=True,
            min_chunk_sec=max(0.5, dev_config.VAD_MIN_CHUNK_SEC),
            max_chunk_sec=max(dev_config.VAD_MIN_CHUNK_SEC, dev_config.VAD_MAX_CHUNK_SEC),
            silence_duration_sec=max(0.1, dev_config.VAD_SILENCE_SEC),
        )
        for i in range(0, len(mic), FRAMES_PER_READ_MEETING):
            block = leveler.process(mic[i:i + FRAMES_PER_READ_MEETING], RATE) * MIXER_GAIN_MEETING
            rec.push_stereo(np.column_stack([block, np.zeros_like(block)]).astype(np.float32))
        rec.flush()

        speech_rows = [r for r in rows if r[2] >= MIN_SPEECH_SEC]
        print(
            "TOTAL chunks=%d kept=%d speech_chunks=%d speech_kept=%d speech_missed=%d nonspeech_kept=%d final_gain=%+.1f dB"
            % (len(rows), sum(r[1] for r in rows), len(speech_rows), sum(r[1] for r in speech_rows),
               sum(not r[1] for r in speech_rows), sum(r[1] for r in rows if r[2] < MIN_SPEECH_SEC), leveler.gain_db)
        )

        if args.transcribe:
            from app.transcript_join import repair_asr_text
            from app.transcription import get_transcription_model

            model = get_transcription_model()
            texts = []
            for path, keep, _ref in rows:
                if keep:
                    result = model.recognize(path)
                    text = result if isinstance(result, str) else getattr(result, "text", str(result))
                    if text and text.strip():
                        texts.append(repair_asr_text(text.strip()))
            print("TEXT " + " ".join(texts))
    return 0


if __name__ == "__main__":
    sys.exit(main())
