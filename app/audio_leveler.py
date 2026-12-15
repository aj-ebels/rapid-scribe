"""
Microphone leveling: one gain per mic stream, learned only while someone is speaking.

- The speech detector (app/speech_detector.py) marks each block as speech or not.
- On speech, the gain moves toward the one that brings the block to the target level,
  in dB, covering about 63% of the way per adapt_sec seconds of speech.
- Otherwise the gain holds, so a quiet mic keeps its boost between sentences and
  noise alone never raises it.
- A peak limiter catches what the gain pushes past the ceiling.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from . import dev_config
from .speech_detector import DIGITAL_SILENCE_RMS, SPEECH_PROB, SpeechDetector, to_16k


@dataclass
class AudioLevelerConfig:
    enabled: bool = True
    input_sensitivity: float = 0.8
    target_rms: float = 0.035
    min_gain_db: float = -12.0
    max_gain_db: float = 30.0
    adapt_sec: float = 1.0
    limiter_ceiling: float = 0.92


def build_leveler_config(settings: dict | None) -> AudioLevelerConfig:
    """Mic leveler config: on/off from dev_config.LEVELING_ENABLED, sensitivity from settings."""
    cfg = AudioLevelerConfig()
    cfg.enabled = dev_config.LEVELING_ENABLED
    sensitivity = (settings or {}).get("input_sensitivity", cfg.input_sensitivity)
    cfg.input_sensitivity = max(0.5, min(3.0, float(sensitivity)))
    return cfg


class AudioLeveler:
    def __init__(self, cfg: AudioLevelerConfig | None = None):
        self.cfg = cfg or AudioLevelerConfig()
        self._detector = SpeechDetector()
        self._gain_db = 0.0

    @property
    def gain_db(self) -> float:
        return self._gain_db

    def process(self, samples: np.ndarray, sample_rate: int) -> np.ndarray:
        """One block of mono mic audio at sample_rate, leveled and limited."""
        x = np.asarray(samples, dtype=np.float32).reshape(-1)
        if not self.cfg.enabled or x.size == 0:
            return np.clip(x, -1.0, 1.0).astype(np.float32)
        rms_in = float(np.sqrt(np.mean(x * x)))
        probs = self._detector.feed(to_16k(x, sample_rate))
        active = probs.size > 0 and float(probs.mean()) >= SPEECH_PROB and rms_in >= DIGITAL_SILENCE_RMS
        if active:
            target = self.cfg.target_rms * self.cfg.input_sensitivity
            want_db = max(self.cfg.min_gain_db, min(self.cfg.max_gain_db, 20.0 * math.log10(target / rms_in)))
            step = 1.0 - math.exp(-(x.size / sample_rate) / self.cfg.adapt_sec)
            self._gain_db += step * (want_db - self._gain_db)

        y = x * math.pow(10.0, self._gain_db / 20.0)
        return np.clip(y, -self.cfg.limiter_ceiling, self.cfg.limiter_ceiling).astype(np.float32)
