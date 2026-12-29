"""
Meeting recorder: accumulates stereo audio (L=mic, R=loopback), cuts it into chunks at pauses in
speech (or at the maximum chunk length), saves each as a mono WAV at ASR sample rate (16 kHz),
then invokes a callback with the path.
Every chunk is written; the transcription worker decides whether it holds speech.
"""

import os
import tempfile
import threading
import uuid
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample
from .diagnostic import chunk_id, write as diag
from .speech_detector import PauseSplitter, to_16k


def _ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def _rms32(samples: np.ndarray) -> float:
    """Fast RMS for float32 audio buffers."""
    if samples is None or samples.size == 0:
        return 0.0
    buf = np.asarray(samples, dtype=np.float32)
    return float(np.sqrt(np.mean(buf * buf)))


class ChunkRecorder:
    """
    Receives stereo blocks (L=mic, R=loopback) and accumulates them until the splitter, fed the
    mono downmix, says to cut. Writes mono WAV at asr_sample_rate and invokes on_chunk_ready(path, rms).
    """

    def __init__(
        self,
        sample_rate: int,
        splitter: PauseSplitter,
        asr_sample_rate: int = 16000,
        temp_dir: str = None,
        on_chunk_ready=None,
    ):
        self.sample_rate = sample_rate
        self.asr_sample_rate = asr_sample_rate
        self.temp_dir = temp_dir or os.path.join(os.environ.get("TEMP", tempfile.gettempdir()), "MeetingsChunks")
        self.on_chunk_ready = on_chunk_ready
        self._splitter = splitter
        self._buffer = []
        self._lock = threading.Lock()
        _ensure_dir(self.temp_dir)

    def push_stereo(self, stereo_frames: np.ndarray):
        """Accept a block of stereo (frames x 2). When chunk condition is met, write WAV and callback."""
        if stereo_frames is None or stereo_frames.size == 0:
            return
        block = np.asarray(stereo_frames, dtype=np.float32)
        mono = np.mean(block, axis=1) if block.ndim == 2 else block.reshape(-1)
        chunk = None
        with self._lock:
            self._buffer.append(stereo_frames)
            if self._splitter.push(to_16k(mono, self.sample_rate)):
                chunk = self._take_buffer_locked()
        if chunk is not None:
            self._write_chunk(chunk)

    def _take_buffer_locked(self):
        """Return everything accumulated so far as one array and start over; None when empty."""
        if not self._buffer:
            return None
        chunk = np.concatenate(self._buffer, axis=0)
        self._buffer.clear()
        return chunk

    def _write_chunk(self, to_write: np.ndarray):
        """Convert to_write (stereo) to mono, resample, write WAV, invoke callback."""
        mic_rms = loop_rms = None
        # Adaptive downmix: when one side dominates, preserve the stronger source.
        if to_write.ndim == 2 and to_write.shape[1] >= 2:
            mic = to_write[:, 0].astype(np.float32)
            loopback = to_write[:, 1].astype(np.float32)
            mic_rms = _rms32(mic)
            loop_rms = _rms32(loopback)
            eps = 1e-8
            if mic_rms < eps and loop_rms < eps:
                mono = 0.5 * (mic + loopback)
            elif loop_rms < mic_rms * 0.2:
                mono = mic
            elif mic_rms < loop_rms * 0.2:
                mono = loopback
            else:
                s = mic_rms + loop_rms + eps
                mono = (mic * (mic_rms / s) + loopback * (loop_rms / s)).astype(np.float32)
        else:
            mono = np.mean(to_write, axis=1).astype(np.float32)
        if self.sample_rate != self.asr_sample_rate:
            num_out = int(len(mono) * self.asr_sample_rate / self.sample_rate)
            mono = resample(mono, num_out).astype(np.float32)
        chunk_rms = _rms32(mono)
        mono_int16 = (np.clip(mono, -1.0, 1.0) * 32767).astype(np.int16)
        wav_path = os.path.join(self.temp_dir, f"chunk_{uuid.uuid4().hex}.wav")
        try:
            wavfile.write(wav_path, self.asr_sample_rate, mono_int16)
        except Exception as e:
            diag("chunk_write_failed", chunk=chunk_id(wav_path), error=str(e))
            import logging
            logging.getLogger(__name__).exception("Failed to write chunk WAV %s: %s", wav_path, e)
            return
        diag(
            "chunk_flushed",
            chunk=chunk_id(wav_path),
            written_frames=len(to_write),
            mic_rms=round(mic_rms, 6) if mic_rms is not None else None,
            loop_rms=round(loop_rms, 6) if loop_rms is not None else None,
        )
        cb = self.on_chunk_ready
        if cb is not None:
            try:
                cb(wav_path, chunk_rms)
            except Exception as e:
                diag("on_chunk_ready_failed", chunk=chunk_id(wav_path), error=str(e))
                import logging
                logging.getLogger(__name__).exception("on_chunk_ready failed: %s", e)

    def flush(self):
        """Flush any remaining buffer as a final chunk."""
        with self._lock:
            chunk = self._take_buffer_locked()
        if chunk is not None:
            self._write_chunk(chunk)
