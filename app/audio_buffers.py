"""Audio helpers shared by the recorders and both meeting mixers."""
from collections import deque

import numpy as np

# Max loopback buffer: ~5 sec at 48 kHz so we stay time-aligned without unbounded growth
MAX_LOOPBACK_BUF_SAMPLES = 240000


def rms_level(samples: np.ndarray) -> float:
    """Loudness of a float32 buffer."""
    if samples is None or samples.size == 0:
        return 0.0
    buf = np.asarray(samples, dtype=np.float32)
    return float(np.sqrt(np.mean(buf * buf)))


class LoopbackBuffer:
    """System audio waiting to be mixed with the microphone. Drops the oldest when full."""

    def __init__(self):
        self._chunks = deque()
        self.samples = 0

    def clear(self):
        self._chunks.clear()
        self.samples = 0

    def append(self, chunk: np.ndarray):
        if chunk is None or chunk.size == 0:
            return
        arr = np.asarray(chunk, dtype=np.float32)
        self._chunks.append(arr)
        self.samples += arr.size
        while self.samples > MAX_LOOPBACK_BUF_SAMPLES:
            self._drop(self.samples - MAX_LOOPBACK_BUF_SAMPLES)

    def take(self, n_samples: int) -> np.ndarray:
        """The oldest n_samples, padded with silence when there are fewer."""
        out = np.zeros(max(0, n_samples), dtype=np.float32)
        written = 0
        while written < n_samples and self._chunks:
            piece = self._chunks[0][:n_samples - written]
            out[written:written + piece.size] = piece
            written += piece.size
            self._drop(piece.size)
        return out

    def _drop(self, n_samples: int):
        """Remove up to n_samples from the oldest chunk."""
        head = self._chunks.popleft()
        dropped = min(head.size, n_samples)
        if dropped < head.size:
            self._chunks.appendleft(head[dropped:])
        self.samples -= dropped
