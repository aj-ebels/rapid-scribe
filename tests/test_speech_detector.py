"""Speech detection decides what reaches the ASR, at any mic level."""
import pytest

from app.speech_detector import measure_speech
from speech_samples import noise, speech


@pytest.mark.parametrize("speech_rms, noise_rms", [(0.05, 0.0), (0.001, 0.0002)])
def test_finds_speech_at_loud_and_quiet_levels(speech_rms, noise_rms):
    assert measure_speech(speech(speech_rms, noise_rms))[0] > 15.0


@pytest.mark.parametrize("noise_rms", [0.0005, 0.1])
def test_white_noise_is_not_speech_at_any_level(noise_rms):
    assert measure_speech(noise(noise_rms))[0] < 0.3
