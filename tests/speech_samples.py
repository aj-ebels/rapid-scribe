"""The benchmark speech sample at any mic level, and white noise, as 16 kHz float32."""
from pathlib import Path

import numpy as np
from scipy.io import wavfile

SAMPLE = Path(__file__).resolve().parents[1] / "samples" / "benchmark_sample.wav"


def speech(speech_rms, noise_rms=0.0, seed=0):
    """benchmark_sample.wav with its speech at speech_rms, plus white noise at noise_rms."""
    sr, x = wavfile.read(SAMPLE)
    assert sr == 16000
    x = x.astype(np.float32) / 32768.0
    active = np.abs(x) > 0
    x = x * (speech_rms / float(np.sqrt(np.mean(x[active] ** 2))))
    return (x + np.random.default_rng(seed).normal(0, noise_rms, x.shape)).astype(np.float32)


def noise(rms, seconds=10.0, seed=1):
    return np.random.default_rng(seed).normal(0, rms, int(16000 * seconds)).astype(np.float32)
