"""Capture health: silence timers, the recording banner, and the logs that explain a stall."""
import queue

import numpy as np

from fakes import FakeApp

from app import capture, capture_health, chunk_recorder, diagnostic, recording
from app.capture_health import NOTICE_INFO, NOTICE_WARN, SILENCE_WARN_SEC, CaptureHealth, capture_notice
from app.ui import header

JABRA = "Echo Cancelling Speakerphone (2- Jabra Speak 750)"
SURFACE_MIC = "Surface Stereo Microphones (8- SoundWire Audio)"
SURFACE_LOOP = "Surface Omnisonic Speakers (6- SoundWire Audio) [Loopback]"


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def _run(health, clock, seconds, mic, loop, needed=4096, got=4096):
    """Feed ~0.085 s blocks (4096 frames at 48 kHz). Returns the minute stats it produced."""
    beats = []
    end = clock.t + seconds
    while clock.t < end:
        clock.t += 0.085
        beat = health.observe(mic, loop, needed, got)
        if beat is not None:
            beats.append(beat)
    return beats


def test_field_incident_warns_about_call_audio_not_the_mic():
    """After the switch: Surface mic hears faint room noise, Surface loopback hears nothing."""
    clock = Clock()
    h = CaptureHealth(clock=clock)
    h.set_devices(JABRA, JABRA + " [Loopback]")
    [beat] = _run(h, clock, 60, mic=0.02, loop=0.06)
    assert capture_notice(h.snapshot()) is None
    assert beat["loop_fill_pct"] == 0.0

    assert h.note_reopen("read_error", SURFACE_MIC, SURFACE_LOOP) is True
    kind, text = capture_notice(h.snapshot())
    assert kind == NOTICE_INFO
    assert "Surface Omnisonic Speakers" in text and "[Loopback]" not in text

    [beat] = _run(h, clock, SILENCE_WARN_SEC + 1, mic=0.0015, loop=0.0, got=0)
    kind, text = capture_notice(h.snapshot())
    assert kind == NOTICE_WARN
    assert "No call audio from Surface Omnisonic Speakers" in text
    assert "1 minute" in text

    assert beat["loop_fill_pct"] == 100.0
    assert beat["loop_db"] < -100
    assert -60 < beat["mic_db"] < -50
    assert beat["reopens"] == 1


def test_muted_mic_alone_is_not_reported():
    clock = Clock()
    h = CaptureHealth(clock=clock)
    h.set_devices(JABRA, JABRA + " [Loopback]")
    _run(h, clock, SILENCE_WARN_SEC * 2, mic=0.0, loop=0.05)
    assert capture_notice(h.snapshot()) is None


def test_in_person_meeting_with_no_call_audio_is_not_reported():
    """Field report 2026-12-09: only the Jabra mic is used; nothing plays through its speaker."""
    clock = Clock()
    h = CaptureHealth(clock=clock)
    h.set_devices(JABRA, JABRA + " [Loopback]")
    _run(h, clock, SILENCE_WARN_SEC * 5, mic=0.02, loop=0.0)
    assert capture_notice(h.snapshot()) is None
    h.note_reopen("read_error", JABRA, JABRA + " [Loopback]")
    _run(h, clock, SILENCE_WARN_SEC * 2, mic=0.02, loop=0.0)
    assert capture_notice(h.snapshot()) is None


def test_quiet_stretch_of_a_call_is_not_reported():
    clock = Clock()
    h = CaptureHealth(clock=clock)
    h.set_devices(JABRA, JABRA + " [Loopback]")
    _run(h, clock, 30, mic=0.02, loop=0.05)
    _run(h, clock, SILENCE_WARN_SEC * 2, mic=0.02, loop=0.0)
    assert capture_notice(h.snapshot()) is None


def test_call_audio_back_after_a_reopen_clears_the_warning():
    clock = Clock()
    h = CaptureHealth(clock=clock)
    h.set_devices(JABRA, JABRA + " [Loopback]")
    _run(h, clock, 30, mic=0.02, loop=0.05)
    h.note_reopen("read_error", JABRA, JABRA + " [Loopback]")
    _run(h, clock, SILENCE_WARN_SEC + 1, mic=0.02, loop=0.0)
    assert capture_notice(h.snapshot())[0] == NOTICE_WARN
    _run(h, clock, 1, mic=0.02, loop=0.05)
    _run(h, clock, SILENCE_WARN_SEC * 2, mic=0.02, loop=0.0)
    assert capture_notice(h.snapshot()) is None


def test_everything_silent_names_both_devices():
    clock = Clock()
    h = CaptureHealth(clock=clock)
    h.set_devices(SURFACE_MIC, SURFACE_LOOP)
    _run(h, clock, SILENCE_WARN_SEC * 3, mic=0.0, loop=0.0)
    kind, text = capture_notice(h.snapshot())
    assert kind == NOTICE_WARN
    assert SURFACE_MIC in text and "3 minutes" in text


def test_device_notice_names_a_speakerphone_once():
    clock = Clock()
    h = CaptureHealth(clock=clock)
    h.set_devices(SURFACE_MIC, SURFACE_LOOP)
    h.note_reopen("device_route", JABRA, JABRA + " [Loopback]")
    assert capture_notice(h.snapshot()) == (NOTICE_INFO, "Audio device changed. Now recording from %s." % JABRA)


def test_reopen_on_the_same_devices_is_not_a_device_change():
    clock = Clock()
    h = CaptureHealth(clock=clock)
    h.set_devices(JABRA, JABRA + " [Loopback]")
    assert h.note_reopen("mic_stalled", JABRA, JABRA + " [Loopback]") is False
    assert capture_notice(h.snapshot()) is None


def test_reopen_loop_on_the_same_device_still_warns():
    """A device that opens but never delivers audio reopens every few seconds; that is still silence."""
    clock = Clock()
    h = CaptureHealth(clock=clock)
    h.set_devices(JABRA, JABRA + " [Loopback]")
    while clock.t < 1000.0 + SILENCE_WARN_SEC + 1:
        clock.t += 3.0
        h.note_reopen("mic_stalled", JABRA, JABRA + " [Loopback]")
    kind, text = capture_notice(h.snapshot())
    assert kind == NOTICE_WARN
    assert JABRA in text


def test_reconnect_and_device_switch_give_a_fresh_minute():
    clock = Clock()
    h = CaptureHealth(clock=clock)
    h.set_devices(JABRA, JABRA + " [Loopback]")
    clock.t += SILENCE_WARN_SEC + 1
    h.note_reopen("user_reconnect", JABRA, JABRA + " [Loopback]")
    assert capture_notice(h.snapshot()) is None
    clock.t += SILENCE_WARN_SEC + 1
    h.note_reopen("read_error", SURFACE_MIC, SURFACE_LOOP)
    assert capture_notice(h.snapshot())[0] == NOTICE_INFO


def test_device_notice_fades():
    clock = Clock()
    h = CaptureHealth(clock=clock)
    h.set_devices(JABRA, JABRA + " [Loopback]")
    h.note_reopen("device_route", SURFACE_MIC, SURFACE_LOOP)
    _run(h, clock, capture_health.DEVICE_NOTICE_SEC + 1, mic=0.02, loop=0.05)
    assert capture_notice(h.snapshot()) is None


def test_minute_stats_once_a_minute_and_summary():
    clock = Clock()
    h = CaptureHealth(clock=clock)
    assert _run(h, clock, 30, mic=0.02, loop=0.05) == []
    assert len(_run(h, clock, 31, mic=0.02, loop=0.0)) == 1
    s = h.summary()
    assert s["duration_sec"] == 61
    assert 29 <= s["loop_silent_sec"] <= 32


class _Mixer:
    def __init__(self, snap):
        self.snap = snap
        self.reconnects = 0

    def health_snapshot(self):
        return self.snap

    def request_reconnect(self):
        self.reconnects += 1


class _Label:
    def __init__(self):
        self.text = ""

    def configure(self, **kw):
        self.text = kw.get("text", self.text)


class _Frame:
    def __init__(self):
        self.mapped = False

    def configure(self, **kw):
        pass

    def winfo_manager(self):
        return "pack" if self.mapped else ""

    def pack(self, **kw):
        self.mapped = True

    def pack_forget(self):
        self.mapped = False


def _app(snap, discreet=False):
    app = FakeApp([], shown=None)
    app.settings = {"discreet_mode": discreet}
    app.header = header.Header.__new__(header.Header)  # without building its widgets
    app.header.app, app.header.notice, app.header.frame = app, None, object()
    app.header.notice_frame, app.header.notice_label = _Frame(), _Label()
    app.recording.mixer = _Mixer(snap)
    return app


def _silent_snap(sec):
    return {"mic_name": SURFACE_MIC, "loop_name": SURFACE_LOOP, "mic_silent_sec": 0.0,
            "loop_silent_sec": sec, "loop_lost": True, "last_reopen": None, "now": 0.0}


def test_banner_shows_hides_and_logs_once_per_kind(monkeypatch):
    lines = []
    monkeypatch.setattr(header, "diag", lambda *p, **kw: lines.append(p[0]))
    app = _app(_silent_snap(61))
    app.recording.check_health(now=1.0)
    assert app.header.notice_frame.mapped
    assert "No call audio" in app.header.notice_label.text

    app.recording.mixer.snap = _silent_snap(130)
    app.recording.check_health(now=2.0)
    assert "2 minutes" in app.header.notice_label.text
    assert lines == ["capture_notice"]

    app.recording.mixer.snap = _silent_snap(0)
    app.recording.check_health(now=3.0)
    assert not app.header.notice_frame.mapped
    assert lines == ["capture_notice", "capture_notice_cleared"]


def test_banner_is_throttled(monkeypatch):
    monkeypatch.setattr(header, "diag", lambda *p, **kw: None)
    app = _app(_silent_snap(0))
    app.recording.check_health(now=1.0)
    app.recording.mixer.snap = _silent_snap(61)
    app.recording.check_health(now=1.1)
    assert not app.header.notice_frame.mapped
    app.recording.check_health(now=1.6)
    assert app.header.notice_frame.mapped


def test_banner_stays_hidden_in_incognito_but_is_logged(monkeypatch):
    lines = []
    monkeypatch.setattr(header, "diag", lambda *p, **kw: lines.append(p[0]))
    app = _app(_silent_snap(61), discreet=True)
    app.recording.check_health(now=1.0)
    assert not app.header.notice_frame.mapped
    assert lines == ["capture_notice"]


def test_reconnect_button_asks_the_mixer(monkeypatch):
    monkeypatch.setattr(recording, "diag", lambda *p, **kw: None)
    app = _app(_silent_snap(61))
    app.recording.reconnect_audio()
    assert app.recording.mixer.reconnects == 1
    assert app.header.notice_label.text == "Reconnecting audio…"


def test_chunk_log_has_separate_mic_and_loopback_levels(monkeypatch, tmp_path):
    lines = []
    monkeypatch.setattr(chunk_recorder, "diag", lambda *p, **kw: lines.append((p[0], kw)))
    rec = chunk_recorder.ChunkRecorder(sample_rate=16000, asr_sample_rate=16000, splitter=None,
                                       temp_dir=str(tmp_path))
    stereo = np.zeros((16000 * 3, 2), dtype=np.float32)
    stereo[:, 0] = 0.01
    rec._write_chunk(stereo)
    event, kw = lines[-1]
    assert event == "chunk_flushed"
    assert kw["mic_rms"] == 0.01 and kw["loop_rms"] == 0.0
    assert kw["chunk"].startswith("chunk_") and "\\" not in kw["chunk"] and "/" not in kw["chunk"]


def test_dropped_chunk_is_logged_and_deleted(monkeypatch, tmp_path):
    lines = []
    monkeypatch.setattr(capture, "diag", lambda *p, **kw: lines.append(p[0]))
    wav = tmp_path / "chunk_abc.wav"
    wav.write_bytes(b"x")
    chunk_queue = queue.Queue(maxsize=1)
    chunk_queue.put("busy")
    capture.meeting_chunk_ready(chunk_queue, str(wav), 0.1)
    assert lines == ["chunk_dropped_queue_full"]
    assert not wav.exists()


def test_start_line_says_which_version_wrote_the_log(monkeypatch, tmp_path):
    log_path = tmp_path / "diagnostic.log"
    monkeypatch.setenv("MEETINGS_DEBUG", "1")
    monkeypatch.setattr(diagnostic, "log_file_path", lambda: log_path)
    monkeypatch.setattr(diagnostic, "_ready", False)
    diagnostic.init()
    line = log_path.read_text(encoding="utf-8")
    from app import __version__
    assert "| --- start " in line
    assert "version=%r" % __version__ in line
    assert " os='" in line
