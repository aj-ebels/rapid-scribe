"""Stop keeps the last words: it finishes only once the final chunk's text is in the transcript."""
import queue
import threading
import time
from types import SimpleNamespace

import pytest

from app import capture, recording, transcription

from fakes import FakeApp, FakeVar


class _Root:
    """Runs after() callbacks when pumped; time between them is not simulated."""

    def __init__(self):
        self.pending = []

    def after(self, _ms, fn, *args):
        self.pending.append((fn, args))

    def pump_until(self, done, sec=5.0):
        end = time.monotonic() + sec
        while not done() and time.monotonic() < end:
            batch, self.pending = self.pending, []
            for fn, args in batch:
                fn(*args)
            time.sleep(0.002)
        assert done()


class _Recorder:
    """Holds one unsent chunk, like ChunkRecorder does when Stop is pressed mid-sentence."""

    on_chunk_ready = None

    def __init__(self, wav):
        self.wav = wav

    def flush(self):
        self.on_chunk_ready(str(self.wav), 0.1)


class _Proc:
    alive = True

    def is_alive(self):
        return self.alive


@pytest.fixture
def app():
    a = FakeApp([{"id": "A", "transcript": "", "created_at": "2026-01-01"}], shown="A")
    a.root = _Root()
    a.summarized = []
    a.summary = SimpleNamespace(
        auto_var=FakeVar(True), generate=lambda mid: a.summarized.append((mid, a.transcript.log_text()))
    )
    return a


@pytest.fixture
def wav(tmp_path):
    path = tmp_path / "last.wav"
    path.write_bytes(b"x")
    return path


@pytest.fixture
def rec(app, wav):
    """A recording in progress, with one chunk not sent yet."""
    r = app.recording
    r.running, r.session, r.meeting_id = True, 1, "A"
    r.chunk_queue, r.text_queue = queue.Queue(maxsize=1), queue.Queue()
    r.recorder = _Recorder(wav)
    r.transcription_process = _Proc()
    return r


def _worker(rec, monkeypatch):
    class _Model:
        def recognize(self, _path):
            time.sleep(0.05)
            return "final words"

    monkeypatch.setattr(transcription, "get_transcription_model", lambda _id: _Model())
    monkeypatch.setattr(transcription, "_read_chunk", lambda _p: [])
    monkeypatch.setattr(transcription, "should_transcribe", lambda _x: (True, "speech", 1.0, 0.0, 0.0))
    stop = threading.Event()
    threading.Thread(
        target=transcription.transcription_worker, args=(rec.chunk_queue, rec.text_queue, stop), daemon=True
    ).start()
    return stop


def test_last_chunk_reaches_the_transcript_and_the_summary(app, rec, wav, monkeypatch):
    rec.chunk_queue.put("/nonexistent/earlier.wav")  # queue full: the last chunk has to wait for room
    rec.start_stop()
    stop = _worker(rec, monkeypatch)
    rec.poll(1)
    assert rec.stopping
    app.root.pump_until(lambda: app.summarized)
    stop.set()
    assert app.transcript.log_text() == "final words"
    assert app.summarized == [("A", "final words")]
    assert rec.stopped and not rec.stopping and rec.meeting_id is None
    assert not wav.exists()


def test_start_is_ignored_until_the_last_text_is_in(rec):
    rec.start_stop()
    rec.start_stop()
    assert rec.stopping and not rec.running and rec.session == 1


def test_stop_finishes_when_the_worker_has_died(app, rec, wav):
    rec.chunk_queue.put("/nonexistent/earlier.wav")
    rec.transcription_process.alive = False
    rec.start_stop()
    rec.poll(1)
    app.root.pump_until(lambda: not rec.stopping)
    assert not wav.exists()  # no audio left behind


def test_stop_gives_up_at_the_deadline(app, rec, monkeypatch):
    monkeypatch.setattr(recording, "STOP_DRAIN_SEC", 0.2)
    rec.start_stop()
    rec.poll(1)
    app.root.pump_until(lambda: not rec.stopping)


def test_last_chunk_that_never_gets_room_is_deleted(tmp_path, monkeypatch):
    monkeypatch.setattr(capture, "STOP_DRAIN_SEC", 0.05)
    wav = tmp_path / "chunk.wav"
    wav.write_bytes(b"x")
    full, stop = queue.Queue(maxsize=1), threading.Event()
    full.put("busy")
    stop.set()
    capture._queue_chunk(full, stop, str(wav), 0.1)
    assert not wav.exists()


def test_meter_ignores_polls_between_audio_blocks(app, rec, monkeypatch):
    now = [100.0]
    monkeypatch.setattr(recording.time, "monotonic", lambda: now[0])
    rec.level_queue.put(0.08)
    rec.poll(1)
    now[0] += 0.05
    rec.poll(1)
    assert app.header.levels == [0.08]  # no drop to zero
    now[0] += 1.0
    rec.poll(1)
    assert app.header.levels == [0.08, 0]  # audio really stopped


def test_poll_of_an_earlier_recording_does_nothing(app, rec):
    rec.text_queue.put(("new text", 0.2))
    rec.poll(0)
    assert rec.text_queue.qsize() == 1 and not app.root.pending


def test_generated_name_goes_to_the_meeting_it_was_asked_for():
    app = FakeApp([{"id": "A", "meeting_name": "Old A"}, {"id": "B", "meeting_name": "B"}], shown="B")
    app.transcript.name_var.set("B")
    app.transcript.apply_name("A", "Budget call")
    assert app.transcript.name_var.get() == "B"
    assert [m["meeting_name"] for m in app.meetings] == ["Budget call", "B"]
    app.transcript.apply_name("B", "Hiring call")
    assert app.transcript.name_var.get() == "Hiring call"
