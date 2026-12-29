"""The transcription gate sends speech to the ASR at any mic level, and nothing else."""
import queue

import numpy as np
import pytest
from scipy.io import wavfile

from app import transcription
from app.transcription import should_transcribe
from speech_samples import noise as _noise, speech as _speech


def test_keeps_quiet_speech():
    keep, reason, speech_sec, _lead, _trail = should_transcribe(_speech(0.001, 0.0002))
    assert (keep, reason) == (True, "speech")
    assert speech_sec > 15.0


def test_drops_loud_noise():
    keep, reason, *_ = should_transcribe(_noise(0.1))
    assert (keep, reason) == (False, "no_speech")


def test_drops_digital_silence():
    assert should_transcribe(np.zeros(16000 * 5, dtype=np.float32)) == (False, "silence", 0.0, 5.0, 5.0)


class _Model:
    def __init__(self):
        self.heard = []

    def recognize(self, path):
        self.heard.append(path)
        return "hello there"


def _wav(tmp_path, name, mono):
    path = tmp_path / name
    wavfile.write(path, 16000, (np.clip(mono, -1, 1) * 32767).astype(np.int16))
    return str(path)


def test_worker_transcribes_only_speech_and_deletes_every_chunk(tmp_path, monkeypatch):
    model = _Model()
    events = []
    monkeypatch.setattr(transcription, "get_transcription_model", lambda _id=None: model)
    monkeypatch.setattr(transcription, "diag", lambda event, **kw: events.append(event))
    chunks, texts = queue.Queue(), queue.Queue()
    speech = _wav(tmp_path, "speech.wav", _speech(0.001, 0.0002))
    noise = _wav(tmp_path, "noise.wav", _noise(0.05))
    silence = _wav(tmp_path, "silence.wav", np.zeros(16000 * 5, dtype=np.float32))
    for path in (noise, speech, silence):
        chunks.put((path, 0.0))
    stop = type("Stop", (), {"is_set": lambda self: chunks.empty()})()

    transcription.transcription_worker(chunks, texts, stop)

    assert model.heard == [speech]
    assert texts.get_nowait()[0].lower() == "hello there"
    assert "transcription_skipped_no_speech" in events and "transcription_skipped_silence" in events
    assert not any((tmp_path / n).exists() for n in ("speech.wav", "noise.wav", "silence.wav"))


def test_worker_reports_the_real_pause_in_speech(tmp_path, monkeypatch):
    """A long chunk is not a pause: only quiet audio counts, including chunks without speech."""
    monkeypatch.setattr(transcription, "get_transcription_model", lambda _id=None: _Model())
    monkeypatch.setattr(transcription, "diag", lambda *a, **k: None)
    said, quiet = _speech(0.05, 0.0)[:-16000], np.zeros(16000 * 3, dtype=np.float32)
    chunks, texts = queue.Queue(), queue.Queue()
    for i, mono in enumerate((said, said, quiet, said)):
        chunks.put((_wav(tmp_path, f"{i}.wav", mono), 0.0))
    chunks.put(transcription.EndOfRecording(1))
    chunks.put((_wav(tmp_path, "next.wav", said), 0.0))
    stop = type("Stop", (), {"is_set": lambda self: chunks.empty()})()

    transcription.transcription_worker(chunks, texts, stop)

    items = [texts.get_nowait() for _ in range(5)]
    pauses = [i[1] for i in items if isinstance(i, tuple)]
    joined = transcription.measure_speech(said)
    between = joined[1] + joined[2]
    assert pauses[1] == pytest.approx(between, abs=0.01) and between < 1.5
    assert pauses[2] == pytest.approx(between + 3.0, abs=0.01)
    assert pauses[0] >= 1.5 and pauses[3] >= 1.5  # each recording starts a new paragraph
