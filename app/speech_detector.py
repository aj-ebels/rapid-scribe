"""
The one place that decides "is this speech?": Silero VAD (ONNX) over 16 kHz mono.

Silero scores each 32 ms frame by its shape, not its loudness, so a quiet laptop mic and a
loud speakerphone get the same answer and steady noise is not speech at any level.
One InferenceSession per process is shared; each audio stream owns a SpeechDetector
with its own recurrent state.
"""
from __future__ import annotations

import math
import os
import sys
import threading
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

SAMPLE_RATE = 16000
FRAME_SAMPLES = 512  # 32 ms at 16 kHz
CONTEXT_SAMPLES = 64  # Silero prepends the tail of the previous frame
SPEECH_PROB = 0.5
DIGITAL_SILENCE_RMS = 1e-4  # the only fixed level left: true zeros, skipped without running the model

_session = None
_session_lock = threading.Lock()
_SR = np.array(SAMPLE_RATE, dtype=np.int64)


def model_path() -> Path:
    base = getattr(sys, "_MEIPASS", None)
    if base:
        return Path(base) / "app" / "models" / "silero_vad.onnx"
    return Path(__file__).resolve().parent / "models" / "silero_vad.onnx"


def _get_session():
    global _session
    with _session_lock:
        if _session is None:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            _session = ort.InferenceSession(
                os.fspath(model_path()), sess_options=opts, providers=["CPUExecutionProvider"]
            )
        return _session


def to_16k(mono: np.ndarray, rate: int) -> np.ndarray:
    """One block of mono audio at `rate`, resampled for the detector."""
    mono = np.asarray(mono, dtype=np.float32).reshape(-1)
    if rate == SAMPLE_RATE:
        return mono
    g = math.gcd(int(rate), SAMPLE_RATE)
    return resample_poly(mono, SAMPLE_RATE // g, int(rate) // g).astype(np.float32)


class SpeechDetector:
    """Streaming speech probabilities for one continuous 16 kHz mono stream."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros(CONTEXT_SAMPLES, dtype=np.float32)
        self._leftover = np.zeros(0, dtype=np.float32)

    def feed(self, mono16k: np.ndarray) -> np.ndarray:
        """Probability per frame completed by this call; a partial frame waits for the next call."""
        x = np.concatenate([self._leftover, np.asarray(mono16k, dtype=np.float32).reshape(-1)])
        n = len(x) // FRAME_SAMPLES
        probs = np.zeros(n, dtype=np.float32)
        if n:
            session = _get_session()
            for i in range(n):
                frame = x[i * FRAME_SAMPLES:(i + 1) * FRAME_SAMPLES]
                out, self._state = session.run(
                    ["output", "stateN"],
                    {"input": np.concatenate([self._context, frame])[None, :], "state": self._state, "sr": _SR},
                )
                self._context = frame[-CONTEXT_SAMPLES:]
                probs[i] = out[0, 0]
        self._leftover = x[n * FRAME_SAMPLES:].copy()
        return probs


def measure_speech(mono16k: np.ndarray) -> tuple[float, float, float]:
    """(speech_sec, lead_sec, trail_sec) of a whole buffer: how much is speech, and how long it is
    quiet before the first speech and after the last. Scored by a fresh detector."""
    total_sec = len(mono16k) / SAMPLE_RATE
    speech = np.flatnonzero(SpeechDetector().feed(mono16k) >= SPEECH_PROB)
    if not len(speech):
        return 0.0, total_sec, total_sec
    frame_sec = FRAME_SAMPLES / SAMPLE_RATE
    return len(speech) * frame_sec, float(speech[0] * frame_sec), float(total_sec - (speech[-1] + 1) * frame_sec)


class PauseSplitter:
    """Chunk boundaries at pauses in speech. Time is counted in 16 kHz samples fed."""

    def __init__(self, min_sec: float, max_sec: float, pause_sec: float):
        self._min = int(SAMPLE_RATE * min_sec)
        self._max = int(SAMPLE_RATE * max_sec)
        self._pause = int(SAMPLE_RATE * pause_sec)
        self._detector = SpeechDetector()
        self._fed = 0
        self._quiet = 0

    def push(self, mono16k: np.ndarray) -> bool:
        """True when the chunk should end after this block: min length reached and the trailing
        non-speech is at least pause_sec, or max length reached. Counting restarts after a True."""
        for p in self._detector.feed(mono16k):
            self._quiet = 0 if p >= SPEECH_PROB else self._quiet + FRAME_SAMPLES
        self._fed += len(mono16k)
        if self._fed >= self._max or (self._fed >= self._min and self._quiet >= self._pause):
            self._fed = 0
            self._quiet = 0
            return True
        return False
