"""Stop keeps the last words: it finishes only once the final chunk's text is in the transcript."""
import queue
import threading
import time

import pytest

from app import capture, gui, transcription


class _Widget:
    def __init__(self):
        self.state = None

    def configure(self, **kw):
        self.state = kw.get("state", self.state)


class _Var:
    def __init__(self, value=""):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


class _Log:
    text = ""

    def get(self, _start, _end):
        return self.text

    def insert(self, _where, text):
        self.text += text

    def see(self, _where):
        pass

    def dlineinfo(self, _where):
        return (0, 0, 0, 0, 0)

    def winfo_width(self):
        return 100

    winfo_height = winfo_width


class _Root:
    """Runs after() callbacks when pumped; time between them is not simulated."""

    def __init__(self):
        self.pending = []

    def after(self, _ms, fn):
        self.pending.append(fn)
        return fn

    def after_cancel(self, fn):
        if fn in self.pending:
            self.pending.remove(fn)

    def pump_until(self, done, sec=5.0):
        end = time.monotonic() + sec
        while not done() and time.monotonic() < end:
            batch, self.pending = self.pending, []
            for fn in batch:
                fn()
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
def app(tmp_path):
    wav = tmp_path / "last.wav"
    wav.write_bytes(b"x")
    a = type("App", (), {})()
    a.root, a.log = _Root(), _Log()
    a.meetings = [{"id": "A", "transcript": "", "created_at": "2026-01-01"}]
    a.recording_meeting_id = a.current_meeting_id = "A"
    a.settings = {}
    a.running, a._stopping, a._poll_generation = True, False, 1
    a.stop_event = threading.Event()
    a.chunk_queue, a.text_queue = queue.Queue(maxsize=1), queue.Queue()
    a.level_queue = queue.Queue()
    a.volume_bar = None
    a.mixer, a.recorder, a.capture_thread, a.capture_threads = None, _Recorder(wav), None, []
    a.start_btn, a.stop_btn, a.status_var = _Widget(), None, _Var()
    a._transcript_tail = ""
    a._save_meetings_queue = queue.Queue()
    a._transcript_size = None
    a.transcription_process = _Proc()
    a.auto_generate_summary_when_stopping_var = _Var(True)
    a.summarized = []
    a._do_ai_summary = lambda mid: a.summarized.append((mid, a.log.text))
    a.wav = wav
    return a


def _worker(app, monkeypatch):
    class _Model:
        def recognize(self, _path):
            time.sleep(0.05)
            return "final words"

    monkeypatch.setattr(transcription, "get_transcription_model", lambda _id: _Model())
    monkeypatch.setattr(transcription, "_read_chunk", lambda _p: [])
    monkeypatch.setattr(transcription, "should_transcribe", lambda _x: (True, "speech", 1.0, 0.0, 0.0))
    stop = threading.Event()
    threading.Thread(
        target=transcription.transcription_worker, args=(app.chunk_queue, app.text_queue, stop), daemon=True
    ).start()
    return stop


def test_last_chunk_reaches_the_transcript_and_the_summary(app, monkeypatch):
    app.chunk_queue.put("/nonexistent/earlier.wav")  # queue full: the last chunk has to wait for room
    gui.start_stop(app)
    stop = _worker(app, monkeypatch)
    gui.poll_text_queue(app, 1)
    assert app._stopping and app.start_btn.state == "disabled"
    app.root.pump_until(lambda: app.summarized)
    stop.set()
    assert app.log.text == "final words"
    assert app.summarized == [("A", "final words")]
    assert app.status_var.get() == "Stopped"
    assert app.start_btn.state == "normal"
    assert not app._stopping and app.recording_meeting_id is None
    assert not app.wav.exists()


def test_stop_finishes_when_the_worker_has_died(app):
    app.chunk_queue.put("/nonexistent/earlier.wav")
    app.transcription_process.alive = False
    gui.start_stop(app)
    gui.poll_text_queue(app, 1)
    app.root.pump_until(lambda: not app._stopping)
    assert app.start_btn.state == "normal"
    assert not app.wav.exists()  # no audio left behind


def test_stop_gives_up_at_the_deadline(app, monkeypatch):
    monkeypatch.setattr(gui, "STOP_DRAIN_SEC", 0.2)
    gui.start_stop(app)
    gui.poll_text_queue(app, 1)
    app.root.pump_until(lambda: not app._stopping)
    assert app.start_btn.state == "normal"


def test_last_chunk_that_never_gets_room_is_deleted(tmp_path, monkeypatch):
    monkeypatch.setattr(capture, "STOP_DRAIN_SEC", 0.05)
    wav = tmp_path / "chunk.wav"
    wav.write_bytes(b"x")
    full, stop = queue.Queue(maxsize=1), threading.Event()
    full.put("busy")
    stop.set()
    capture._queue_chunk(full, stop, str(wav), 0.1)
    assert not wav.exists()


def test_meter_ignores_polls_between_audio_blocks(app, monkeypatch):
    shown, now = [], [100.0]
    app.volume_bar = type("Bar", (), {"set": lambda _self, v: shown.append(v)})()
    monkeypatch.setattr(gui.time, "monotonic", lambda: now[0])
    app.level_queue.put(0.08)
    gui.poll_text_queue(app, 1)
    now[0] += 0.05
    gui.poll_text_queue(app, 1)
    assert shown == [1.0]  # no drop to zero
    now[0] += 1.0
    gui.poll_text_queue(app, 1)
    assert shown == [1.0, 0.0]  # audio really stopped


def test_generated_name_goes_to_the_meeting_it_was_asked_for():
    a = type("App", (), {})()
    a.meetings = [{"id": "A", "meeting_name": "Old A"}, {"id": "B", "meeting_name": "B"}]
    a.current_meeting_id, a.meeting_name_var = "B", _Var("B")
    a._save_meetings_queue = queue.Queue()
    a._transcript_size = None
    a.refresh_sidebar_meetings_list = lambda: None
    gui._apply_generated_name(a, "A", "Budget call")
    assert a.meeting_name_var.get() == "B"
    assert [m["meeting_name"] for m in a.meetings] == ["Budget call", "B"]
    gui._apply_generated_name(a, "B", "Hiring call")
    assert a.meeting_name_var.get() == "Hiring call"
