"""Speech detection decides what reaches the ASR, at any mic level."""
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from app.speech_detector import speech_seconds

SAMPLE = Path(__file__).resolve().parents[1] / "samples" / "benchmark_sample.wav"


def _speech(speech_rms, noise_rms=0.0, seed=0):
    """The 16 kHz benchmark sample with its speech at speech_rms, plus white noise."""
    sr, x = wavfile.read(SAMPLE)
    assert sr == 16000
    x = x.astype(np.float32) / 32768.0
    active = np.abs(x) > 0
    x = x * (speech_rms / float(np.sqrt(np.mean(x[active] ** 2))))
    return (x + np.random.default_rng(seed).normal(0, noise_rms, x.shape)).astype(np.float32)


def _noise(rms, seconds=10.0, seed=1):
    return np.random.default_rng(seed).normal(0, rms, int(16000 * seconds)).astype(np.float32)


@pytest.mark.parametrize("speech_rms, noise_rms", [(0.05, 0.0), (0.001, 0.0002)])
def test_finds_speech_at_loud_and_quiet_levels(speech_rms, noise_rms):
    assert speech_seconds(_speech(speech_rms, noise_rms)) > 15.0


@pytest.mark.parametrize("noise_rms", [0.0005, 0.1])
def test_white_noise_is_not_speech_at_any_level(noise_rms):
    assert speech_seconds(_noise(noise_rms)) < 0.3
