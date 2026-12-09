"""Following the Windows default: lose the headset, fall back, and come back to it.

Replays the 2026-12-07 field log: the Jabra speakerphone dropped for a moment, capture
reopened on the Surface's built-in devices and stayed there for 48 minutes.
"""
import sys
import types

import pytest

from app import default_devices
from app.default_devices import DefaultDeviceWatcher, Endpoint, HomeFollower, RouteState

JABRA = "Echo Cancelling Speakerphone (2- Jabra Speak 750)"
SURFACE_MIC = "Surface Stereo Microphones (8- SoundWire Audio)"
SURFACE_SPK = "Surface Omnisonic Speakers (6- SoundWire Audio)"

JABRA_MIC = Endpoint("{jabra-in}", JABRA)
JABRA_SPK = Endpoint("{jabra-out}", JABRA)
SURF_MIC = Endpoint("{surface-in}", SURFACE_MIC)
SURF_SPK = Endpoint("{surface-out}", SURFACE_SPK)
DESK_SPK = Endpoint("{desk-out}", "Desk Speakers")


@pytest.fixture
def diag_lines(monkeypatch):
    lines = []

    def fake(*parts, **kw):
        lines.append((parts[0], kw))

    monkeypatch.setattr(default_devices, "diag", fake)
    return lines


def test_follows_the_fallback_while_home_is_gone():
    f = HomeFollower(JABRA_SPK)
    assert f.observe(SURF_SPK, home_active=False) == SURF_SPK


def test_returns_home_even_if_windows_leaves_the_default_elsewhere():
    f = HomeFollower(JABRA_SPK)
    f.observe(SURF_SPK, home_active=False)
    assert f.observe(SURF_SPK, home_active=True) == JABRA_SPK


def test_returns_home_when_windows_switches_back_too():
    f = HomeFollower(JABRA_SPK)
    f.observe(SURF_SPK, home_active=False)
    assert f.observe(JABRA_SPK, home_active=True) == JABRA_SPK


def test_a_default_change_while_home_is_present_is_the_persons_choice():
    f = HomeFollower(JABRA_SPK)
    assert f.observe(DESK_SPK, home_active=True) == DESK_SPK
    assert f.home == DESK_SPK
    assert f.observe(DESK_SPK, home_active=True) == DESK_SPK


def test_no_home_adopts_the_first_default():
    f = HomeFollower(None)
    assert f.observe(SURF_MIC, home_active=False) == SURF_MIC
    assert f.home == SURF_MIC


class FakeReader:
    def __init__(self):
        self.defaults = {default_devices.E_CAPTURE: JABRA_MIC, default_devices.E_RENDER: JABRA_SPK}
        self.active = {JABRA_MIC.id, JABRA_SPK.id, SURF_MIC.id, SURF_SPK.id, DESK_SPK.id}

    def default(self, flow):
        return self.defaults[flow]

    def is_active(self, endpoint_id):
        return endpoint_id in self.active

    def close(self):
        pass


def _unplug_jabra(reader):
    reader.active -= {JABRA_MIC.id, JABRA_SPK.id}
    reader.defaults = {default_devices.E_CAPTURE: SURF_MIC, default_devices.E_RENDER: SURF_SPK}


def test_watcher_replays_the_field_incident(diag_lines):
    reader = FakeReader()
    w = DefaultDeviceWatcher(True, True)
    w.poll(reader)
    assert (w.state.mic, w.state.speakers) == (JABRA_MIC, JABRA_SPK)
    first = w.state.seq

    _unplug_jabra(reader)
    w.poll(reader)
    assert (w.state.mic, w.state.speakers) == (SURF_MIC, SURF_SPK)

    reader.active |= {JABRA_MIC.id, JABRA_SPK.id}
    w.poll(reader)
    assert (w.state.mic, w.state.speakers) == (JABRA_MIC, JABRA_SPK)
    assert (w.state.default_mic, w.state.default_speakers) == (SURF_MIC, SURF_SPK)
    assert w.state.seq == first + 2

    events = [e for e, _ in diag_lines]
    assert events.count("default_device_changed") == 2
    assert events.count("home_device_lost") == 2
    assert events.count("home_device_back") == 2
    assert "home_device_changed" not in events


def test_sub_poll_dropout_keeps_home_when_windows_leaves_the_default_elsewhere(diag_lines):
    """The Jabra blinked out and back between two polls; Windows left its default on the Surface."""
    reader = FakeReader()
    w = DefaultDeviceWatcher(True, True)
    w.poll(reader)
    reader.defaults = {default_devices.E_CAPTURE: SURF_MIC, default_devices.E_RENDER: SURF_SPK}
    w.note_capture_lost()
    w.poll(reader)
    assert (w.state.mic, w.state.speakers) == (JABRA_MIC, JABRA_SPK)
    assert (w.state.default_mic, w.state.default_speakers) == (SURF_MIC, SURF_SPK)
    events = [e for e, _ in diag_lines]
    assert "home_device_changed" not in events
    assert events.count("home_kept_after_dropout") == 2

    w.poll(reader)
    assert (w.state.mic, w.state.speakers) == (JABRA_MIC, JABRA_SPK)


def test_default_change_without_a_capture_error_moves_home(diag_lines):
    reader = FakeReader()
    w = DefaultDeviceWatcher(False, True)
    w.poll(reader)
    reader.defaults[default_devices.E_RENDER] = DESK_SPK
    w.poll(reader)
    assert w.state.speakers == DESK_SPK
    assert [kw["new"] for e, kw in diag_lines if e == "home_device_changed"] == ["Desk Speakers"]


def test_watcher_state_is_stable_when_nothing_changes(diag_lines):
    reader = FakeReader()
    w = DefaultDeviceWatcher(True, True)
    w.poll(reader)
    seq = w.state.seq
    w.poll(reader)
    w.poll(reader)
    assert w.state.seq == seq


def test_watcher_only_watches_the_followed_side(diag_lines):
    reader = FakeReader()
    w = DefaultDeviceWatcher(False, True)
    w.poll(reader)
    assert w.state.mic is None
    assert w.state.speakers == JABRA_SPK


def test_watcher_thread_gives_up_quietly_without_core_audio(diag_lines):
    def broken():
        raise OSError("no COM here")

    w = DefaultDeviceWatcher(True, True, reader_factory=broken)
    w.start(wait=2.0)
    w.stop()
    assert w.state is None
    assert diag_lines[0][0] == "device_watch_unavailable"


def test_core_audio_reader_refuses_off_windows():
    if sys.platform == "win32":
        pytest.skip("Windows has Core Audio")
    with pytest.raises(OSError):
        default_devices.CoreAudioReader()


WASAPI = 2
WORLD = {
    "devices": [
        {"index": 0, "name": JABRA, "hostApi": WASAPI, "maxInputChannels": 0, "defaultSampleRate": 48000},
        {"index": 1, "name": JABRA, "hostApi": WASAPI, "maxInputChannels": 1, "defaultSampleRate": 48000},
        {"index": 2, "name": SURFACE_SPK, "hostApi": WASAPI, "maxInputChannels": 0, "defaultSampleRate": 48000},
        {"index": 3, "name": SURFACE_MIC, "hostApi": WASAPI, "maxInputChannels": 2, "defaultSampleRate": 48000},
        {"index": 4, "name": JABRA + " [Loopback]", "hostApi": WASAPI, "maxInputChannels": 2,
         "defaultSampleRate": 48000, "isLoopbackDevice": True},
        {"index": 5, "name": SURFACE_SPK + " [Loopback]", "hostApi": WASAPI, "maxInputChannels": 2,
         "defaultSampleRate": 48000, "isLoopbackDevice": True},
    ],
    "default_in": 3,
    "default_out": 2,
    "opened": [],
}


class _Stream:
    def stop_stream(self):
        pass

    def close(self):
        pass


class _PyAudio:
    def get_host_api_info_by_type(self, _t):
        return {"index": WASAPI, "defaultInputDevice": WORLD["default_in"], "defaultOutputDevice": WORLD["default_out"]}

    def get_device_count(self):
        return len(WORLD["devices"])

    def get_device_info_by_index(self, i):
        return WORLD["devices"][i]

    def get_loopback_device_info_generator(self):
        return iter([d for d in WORLD["devices"] if d.get("isLoopbackDevice")])

    def open(self, **kw):
        WORLD["opened"].append(kw["input_device_index"])
        return _Stream()

    def terminate(self):
        pass


@pytest.fixture
def mixer(monkeypatch):
    pa = types.ModuleType("pyaudiowpatch")
    pa.paInt16 = 8
    pa.paWASAPI = 13
    pa.PyAudio = _PyAudio
    monkeypatch.setitem(sys.modules, "pyaudiowpatch", pa)
    import app.audio_mixer as audio_mixer
    monkeypatch.setattr(audio_mixer, "pyaudio", pa)
    lines = []
    monkeypatch.setattr(audio_mixer, "diag", lambda *p, **kw: lines.append((p[0], kw)))
    WORLD["opened"] = []
    m = audio_mixer.AudioMixer(sample_rate=48000)
    m._running = True
    m._follow_mic_default = True
    m._follow_loopback_default = True
    m._mic_name = SURFACE_MIC
    m._loopback_name = SURFACE_SPK + " [Loopback]"
    m.health.set_devices(m._mic_name, m._loopback_name)
    m.diag_lines = lines
    return m


class _Watcher:
    def __init__(self, state):
        self.state = state
        self.lost = 0

    def note_capture_lost(self):
        self.lost += 1


def test_home_back_reopens_onto_the_jabra_by_name(mixer):
    mixer._watcher = _Watcher(RouteState(1, SURF_MIC, SURF_SPK, SURF_MIC, SURF_SPK))
    mixer._check_route()
    assert WORLD["opened"] == []

    mixer._watcher.state = RouteState(2, JABRA_MIC, JABRA_SPK, SURF_MIC, SURF_SPK)
    mixer._check_route()
    assert sorted(WORLD["opened"]) == [1, 4], "expected the Jabra mic (1), not its same-named speaker (0), and its loopback (4)"
    assert mixer._route_seen == 2
    event, kw = [line for line in mixer.diag_lines if line[0] == "capture_reopened"][-1]
    assert kw["reason"] == "device_route"
    assert kw["routed"] is True
    assert kw["device_changed"] is True
    assert kw["prev_loopback"] == SURFACE_SPK + " [Loopback]"
    assert mixer.health.snapshot()["last_reopen"]["changed"] is True

    WORLD["opened"] = []
    mixer._check_route()
    assert WORLD["opened"] == []


def test_default_change_reopens_onto_the_new_default(mixer):
    mixer._mic_name, mixer._loopback_name = JABRA, JABRA + " [Loopback]"
    mixer._watcher = _Watcher(RouteState(1, JABRA_MIC, JABRA_SPK, JABRA_MIC, JABRA_SPK))
    mixer._check_route()
    mixer._watcher.state = RouteState(2, SURF_MIC, SURF_SPK, SURF_MIC, SURF_SPK)
    mixer._check_route()
    assert sorted(WORLD["opened"]) == [3, 5]
    assert mixer._mic_name == SURFACE_MIC


def test_missing_home_falls_back_to_the_default(mixer):
    ghost = Endpoint("{ghost}", "Unplugged Headset")
    mixer._watcher = _Watcher(RouteState(1, SURF_MIC, SURF_SPK, SURF_MIC, SURF_SPK))
    mixer._check_route()
    mixer._watcher.state = RouteState(2, ghost, SURF_SPK, SURF_MIC, SURF_SPK)
    mixer._check_route()
    assert sorted(WORLD["opened"]) == [3, 5]
    assert any(e == "device_route_missed" for e, _ in mixer.diag_lines)


def test_reconnect_request_reopens_without_waiting_for_cooldown(mixer, monkeypatch):
    import app.audio_mixer as audio_mixer
    reasons = []

    def reopen(self, reason="read_error"):
        reasons.append(reason)
        self._running = False
        return True

    monkeypatch.setattr(audio_mixer.AudioMixer, "_reopen_streams", reopen)
    mixer._last_reopen_attempt = 10**12
    mixer.request_reconnect()
    mixer._run_capture()
    assert reasons == ["user_reconnect"]
    assert mixer._last_reopen_attempt == 0.0


def test_failed_reopens_are_logged_sparingly(mixer):
    import app.audio_mixer as audio_mixer
    mixer._follow_mic_default = False
    mixer._mic_name = "Unplugged Headset"
    for _ in range(audio_mixer.REOPEN_FAIL_LOG_EVERY * 2):
        mixer._last_reopen_attempt = 0.0
        assert mixer._reopen_streams("read_error") is False
    failed = [kw for e, kw in mixer.diag_lines if e == "capture_reopen_failed"]
    assert [kw["attempts"] for kw in failed] == [1, audio_mixer.REOPEN_FAIL_LOG_EVERY, audio_mixer.REOPEN_FAIL_LOG_EVERY * 2]


def test_no_second_reopen_when_a_read_error_already_landed_on_the_new_default(mixer):
    """Field log 2026-12-09: the read-error reopen reached the Surface before the watcher did."""
    mixer._mic_name, mixer._loopback_name = JABRA, JABRA + " [Loopback]"
    mixer._watcher = _Watcher(RouteState(1, JABRA_MIC, JABRA_SPK, JABRA_MIC, JABRA_SPK))
    mixer._check_route()
    mixer._mic_name, mixer._loopback_name = SURFACE_MIC, SURFACE_SPK + " [Loopback]"
    mixer._watcher.state = RouteState(2, SURF_MIC, SURF_SPK, SURF_MIC, SURF_SPK)
    mixer._check_route()
    assert WORLD["opened"] == []
    assert mixer._route_seen == 2


def _use_jabra_as_default():
    WORLD["default_in"], WORLD["default_out"] = 1, 0


def _use_surface_as_default():
    WORLD["default_in"], WORLD["default_out"] = 3, 2


@pytest.fixture
def world():
    saved = ([dict(d) for d in WORLD["devices"]], WORLD["default_in"], WORLD["default_out"])
    yield WORLD
    WORLD["devices"], WORLD["default_in"], WORLD["default_out"] = saved


def _hide_jabra_from_portaudio(saved):
    """Windows says the Jabra is back, but PortAudio's device list does not have it yet."""
    WORLD["devices"] = [
        dict(d, name="(not yet listed)") if d["name"].startswith(JABRA) else d for d in saved
    ]


def test_read_error_reopen_on_the_wrong_device_is_corrected(mixer, world):
    """Dropout shorter than one poll: the reopen lands on the Surface, Windows restores the Jabra."""
    mixer._mic_name, mixer._loopback_name = JABRA, JABRA + " [Loopback]"
    mixer._watcher = _Watcher(RouteState(1, JABRA_MIC, JABRA_SPK, JABRA_MIC, JABRA_SPK))
    mixer._check_route()
    assert WORLD["opened"] == []

    _use_surface_as_default()
    assert mixer._reopen_streams("read_error") is True
    assert mixer._mic_name == SURFACE_MIC
    assert mixer._watcher.lost == 1

    _use_jabra_as_default()
    WORLD["opened"] = []
    mixer._last_reopen_attempt = 0.0
    mixer._check_route()
    assert sorted(WORLD["opened"]) == [1, 4]
    assert (mixer._mic_name, mixer._loopback_name) == (JABRA, JABRA + " [Loopback]")


def test_missed_route_is_retried_once_portaudio_lists_home(mixer, world):
    listed = [dict(d) for d in WORLD["devices"]]
    _hide_jabra_from_portaudio(listed)
    mixer._watcher = _Watcher(RouteState(1, JABRA_MIC, JABRA_SPK, SURF_MIC, SURF_SPK))
    mixer._check_route()
    assert sorted(WORLD["opened"]) == [3, 5]
    assert any(e == "device_route_missed" for e, _ in mixer.diag_lines)
    assert mixer._route_seen is None

    WORLD["devices"] = listed
    WORLD["opened"] = []
    mixer._last_reopen_attempt = 0.0
    mixer._check_route()
    assert WORLD["opened"] == [], "waits ROUTE_RETRY_SEC before trying again"

    mixer._route_retry_at = 0.0
    mixer._check_route()
    assert sorted(WORLD["opened"]) == [1, 4]
    assert mixer._route_seen == 1


def test_unreachable_home_is_tried_a_few_times_then_left_alone(mixer, world):
    import app.audio_mixer as audio_mixer
    _hide_jabra_from_portaudio([dict(d) for d in WORLD["devices"]])
    mixer._watcher = _Watcher(RouteState(1, JABRA_MIC, JABRA_SPK, SURF_MIC, SURF_SPK))
    for _ in range(audio_mixer.ROUTE_MAX_TRIES + 2):
        mixer._last_reopen_attempt = 0.0
        mixer._route_retry_at = 0.0
        mixer._check_route()
    reopens = [kw for e, kw in mixer.diag_lines if e == "capture_reopened"]
    assert len(reopens) == audio_mixer.ROUTE_MAX_TRIES
    assert [e for e, _ in mixer.diag_lines].count("device_route_gave_up") == 1
    assert mixer._route_seen == 1

    mixer._watcher.state = RouteState(2, JABRA_MIC, JABRA_SPK, JABRA_MIC, JABRA_SPK)
    mixer._last_reopen_attempt = 0.0
    mixer._check_route()
    assert len([e for e, _ in mixer.diag_lines if e == "capture_reopened"]) == audio_mixer.ROUTE_MAX_TRIES + 1, (
        "a new watcher state gets a fresh try"
    )
