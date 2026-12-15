"""Mic capture must not block, and a stall or a PortAudio error must reopen."""
import sys
import types

from app import chunk_recorder, diagnostic


def test_diagnostic_log_rotates(tmp_path):
    path = tmp_path / "diagnostic.log"
    for _ in range(4):
        path.write_bytes(b"x" * 30)
        diagnostic.rotate_log(path, max_bytes=10, backups=3)
    assert (tmp_path / "diagnostic.log.1").is_file()
    assert (tmp_path / "diagnostic.log.2").is_file()
    assert (tmp_path / "diagnostic.log.3").is_file()
    assert not (tmp_path / "diagnostic.log.4").exists()


def test_capture_diagnostics_use_the_package_import():
    assert chunk_recorder.diag is diagnostic.write


def test_run_capture_reopens_on_stall_and_on_stream_error(monkeypatch):
    """0 for >3s of fake time, then PortAudio -9999, then one full 4096-frame block."""
    pa = types.ModuleType("pyaudiowpatch")
    pa.paInt16 = 8
    monkeypatch.setitem(sys.modules, "pyaudiowpatch", pa)
    from app.audio_mixer import MIC_STALL_SEC, AudioMixer
    import app.audio_mixer as audio_mixer

    clock = {"ms": 0}

    def monotonic():
        return clock["ms"] / 1000.0

    def sleep(dt):
        clock["ms"] += int(round(dt * 1000))

    monkeypatch.setattr(audio_mixer.time, "monotonic", monotonic)
    monkeypatch.setattr(audio_mixer.time, "sleep", sleep)
    monkeypatch.setattr(audio_mixer.time, "time", monotonic)

    class Mic:
        def __init__(self):
            self.reads = []
            self.stage = "wait"

        def get_read_available(self):
            if clock["ms"] < int(MIC_STALL_SEC * 1000):
                return 0
            if self.stage == "wait":
                self.stage = "error"
                return 0
            if self.stage == "error":
                self.stage = "data"
                return -9999
            return 4096

        def read(self, n, exception_on_overflow=False):
            self.reads.append(n)
            mixer._running = False
            return b"\x00\x00" * n

    class Loop:
        def get_read_available(self):
            return 0

        def read(self, n, exception_on_overflow=False):
            raise AssertionError("loopback read")

    reasons = []

    def reopen(self, reason="read_error"):
        reasons.append(reason)
        return True

    monkeypatch.setattr(AudioMixer, "_reopen_streams", reopen)
    mic = Mic()
    mixer = AudioMixer(sample_rate=48000, frames_per_read=4096)
    mixer._running = True
    mixer._mic_stream = mic
    mixer._loopback_stream = Loop()
    mixer._mic_sample_rate = 48000
    mixer._loopback_sample_rate = 48000
    mixer._mic_channels = 1
    mixer._mic_device_index = 3
    mixer._run_capture()

    assert mic.reads == [4096]
    assert reasons[0] == "mic_stalled"
    assert "read_error" in reasons


def _mixer(monkeypatch):
    pa = types.ModuleType("pyaudiowpatch")
    pa.paInt16 = 8
    monkeypatch.setitem(sys.modules, "pyaudiowpatch", pa)
    from app.audio_mixer import AudioMixer
    return AudioMixer


def test_loopback_error_reopens(monkeypatch):
    AudioMixer = _mixer(monkeypatch)
    reasons = []

    def reopen(self, reason="read_error"):
        reasons.append(reason)
        self._running = False
        return True

    monkeypatch.setattr(AudioMixer, "_reopen_streams", reopen)

    class Mic:
        def get_read_available(self):
            return 4096

        def read(self, n, exception_on_overflow=False):
            return b"\x00\x00" * n

    class Loop:
        def get_read_available(self):
            return -9999

        def read(self, n, exception_on_overflow=False):
            raise AssertionError("loopback read")

    mixer = AudioMixer(sample_rate=48000, frames_per_read=4096)
    mixer._running = True
    mixer._mic_stream = Mic()
    mixer._loopback_stream = Loop()
    mixer._mic_sample_rate = 48000
    mixer._loopback_sample_rate = 48000
    mixer._mic_channels = 1
    mixer._run_capture()
    assert reasons == ["loopback_error"]


def test_info_named_skips_mme_duplicate_and_uses_wasapi(monkeypatch):
    AudioMixer = _mixer(monkeypatch)
    devices = [
        {"index": 1, "name": "USB Mic", "hostApi": 0, "maxInputChannels": 1},
        {"index": 8, "name": "USB Mic", "hostApi": 2, "maxInputChannels": 1},
    ]

    class Host:
        def get_device_count(self):
            return len(devices)

        def get_device_info_by_index(self, i):
            return devices[i]

        def get_loopback_device_info_generator(self):
            return iter(())

    mixer = AudioMixer(sample_rate=48000)
    assert mixer._info_named(Host(), "USB Mic", 2)["index"] == 8


def test_persistent_loopback_errors_are_logged_sparingly(monkeypatch):
    """A broken loopback during the reopen cooldown fails every block; log 1st and every 5th."""
    AudioMixer = _mixer(monkeypatch)
    import app.audio_mixer as audio_mixer
    lines = []
    monkeypatch.setattr(audio_mixer, "diag", lambda *p, **kw: lines.append((p[0], kw)))
    monkeypatch.setattr(AudioMixer, "_reopen_streams", lambda self, reason="read_error": False)
    blocks = {"n": 0}

    class Mic:
        def get_read_available(self):
            return 4096

        def read(self, n, exception_on_overflow=False):
            blocks["n"] += 1
            if blocks["n"] == 12:
                mixer._running = False
            return b"\x00\x00" * n

    class Loop:
        def get_read_available(self):
            return -9999

    mixer = AudioMixer(sample_rate=48000, frames_per_read=4096)
    mixer._running = True
    mixer._mic_stream = Mic()
    mixer._loopback_stream = Loop()
    mixer._mic_sample_rate = 48000
    mixer._loopback_sample_rate = 48000
    mixer._run_capture()
    counts = [kw["count"] for event, kw in lines if event == "capture_read_error"]
    assert counts == [1, 5, 10]


def test_loopback_error_keeps_the_mic_block(monkeypatch):
    """A failing loopback must not cost the mic audio already read, even while reopen is on cooldown."""
    AudioMixer = _mixer(monkeypatch)
    import app.audio_mixer as audio_mixer
    monkeypatch.setattr(audio_mixer, "diag", lambda *p, **kw: None)
    monkeypatch.setattr(AudioMixer, "_reopen_streams", lambda self, reason="read_error": False)
    blocks = {"read": 0}

    class Mic:
        def get_read_available(self):
            return 4096

        def read(self, n, exception_on_overflow=False):
            blocks["read"] += 1
            if blocks["read"] == 8:
                mixer._running = False
            return (b"\x10\x00" * n)

    class Loop:
        def get_read_available(self):
            return -9999

    delivered = []
    mixer = AudioMixer(sample_rate=48000, frames_per_read=4096)
    mixer.set_stereo_callback(lambda frames: delivered.append(frames))
    mixer._running = True
    mixer._mic_stream = Mic()
    mixer._loopback_stream = Loop()
    mixer._mic_sample_rate = 48000
    mixer._loopback_sample_rate = 48000
    mixer._mic_channels = 1
    mixer._loopback_channels = 2
    mixer._run_capture()
    assert len(delivered) == blocks["read"]


def test_level_meter_shows_the_leveled_mic(monkeypatch):
    """A quiet laptop mic (speech at 0.001 RMS) moves the meter once the leveler has boosted it."""
    import numpy as np
    from scipy.signal import resample_poly

    from tests.speech_samples import speech

    AudioMixer = _mixer(monkeypatch)
    x48 = resample_poly(speech(0.001, 0.0002), 3, 1).astype(np.float32)
    pcm = (np.clip(x48, -1.0, 1.0) * 32767).astype(np.int16).tobytes()

    class Mic:
        def __init__(self):
            self.pos = 0

        def get_read_available(self):
            return 4096

        def read(self, n, exception_on_overflow=False):
            data = pcm[self.pos:self.pos + 2 * n]
            self.pos += 2 * n
            if self.pos + 2 * n > len(pcm):
                mixer._running = False
            return data

    class Loop:
        def get_read_available(self):
            return 0

    levels = []
    mixer = AudioMixer(sample_rate=48000, frames_per_read=4096)
    mixer.set_level_callback(levels.append)
    mixer._running = True
    mixer._mic_stream = Mic()
    mixer._loopback_stream = Loop()
    mixer._mic_sample_rate = 48000
    mixer._loopback_sample_rate = 48000
    mixer._mic_channels = 1
    mixer._run_capture()

    settled = levels[len(levels) // 2:]
    assert max(settled) > 0.02  # raw speech peaks stay near 0.003, below the meter's 0.003 floor
