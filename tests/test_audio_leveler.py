"""The mic leveler brings speech to the target level from any mic, and never boosts noise."""
import math

import numpy as np
import pytest
from scipy.signal import resample_poly

from app.audio_leveler import AudioLeveler, AudioLevelerConfig
from speech_samples import noise, speech

BLOCK = 4096  # the meeting mixer's block at 48 kHz


def _run(leveler, mono16k):
    """Feed 16 kHz audio to the leveler the way the mixer does: 48 kHz, 4096-frame blocks."""
    x = resample_poly(mono16k, 3, 1).astype(np.float32)
    return np.concatenate([leveler.process(x[i:i + BLOCK], 48000) for i in range(0, len(x), BLOCK)])


def _db(ratio):
    return 20 * math.log10(ratio)


@pytest.mark.parametrize("speech_rms", [0.001, 0.07])
def test_speech_reaches_target_and_gain_holds_through_the_silence_after(speech_rms):
    cfg = AudioLevelerConfig()
    leveler = AudioLeveler(cfg)
    clean = speech(speech_rms)
    out = _run(leveler, clean + noise(speech_rms / 5, len(clean) / 16000))
    talking = np.repeat(clean != 0, 3)
    talking[: len(talking) // 2] = False
    level = float(np.sqrt(np.mean(out[talking] ** 2)))
    assert abs(_db(level / (cfg.target_rms * cfg.input_sensitivity))) < 6.0

    gain = leveler.gain_db
    _run(leveler, noise(speech_rms / 5, 10.0))
    assert leveler.gain_db == pytest.approx(gain)


@pytest.mark.parametrize("noise_rms", [0.0005, 0.05])
def test_noise_alone_is_never_boosted(noise_rms):
    leveler = AudioLeveler(AudioLevelerConfig())
    _run(leveler, noise(noise_rms, 20.0))
    assert leveler.gain_db == 0.0
