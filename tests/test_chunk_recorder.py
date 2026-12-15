"""Meeting-mode chunks are cut at pauses in speech, within the configured lengths, at any mic level."""
import numpy as np
import pytest
from scipy.io import wavfile
from scipy.signal import resample_poly

from app.chunk_recorder import ChunkRecorder
from speech_samples import speech


@pytest.mark.parametrize("speech_rms", [0.05, 0.001])
@pytest.mark.parametrize("min_sec, max_sec", [(5.0, 25.0), (2.0, 6.0)])
def test_chunks_fall_between_min_and_max_and_keep_all_audio(tmp_path, speech_rms, min_sec, max_sec):
    mic = resample_poly(speech(speech_rms, speech_rms / 5), 3, 1).astype(np.float32)
    written = []
    rec = ChunkRecorder(
        sample_rate=48000, asr_sample_rate=16000, temp_dir=str(tmp_path),
        on_chunk_ready=lambda path, rms: written.append(path),
        use_silence_chunking=True, min_chunk_sec=min_sec, max_chunk_sec=max_sec, silence_duration_sec=0.5,
    )
    for i in range(0, len(mic), 4096):
        block = mic[i:i + 4096]
        rec.push_stereo(np.column_stack([block * 0.7, np.zeros_like(block)]))
    rec.flush()

    seconds = [len(wavfile.read(p)[1]) / 16000 for p in written]
    assert len(seconds) >= 2
    block_sec = 4096 / 48000
    for sec in seconds[:-1]:
        assert min_sec <= sec <= max_sec + block_sec
    assert any(sec < max_sec - 1.0 for sec in seconds[:-1]), "no cut at a pause"
    assert sum(seconds) == pytest.approx(len(mic) / 48000, abs=0.01)
