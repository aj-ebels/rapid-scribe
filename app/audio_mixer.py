"""
In-process WASAPI mic + loopback capture (PyAudioWPatch).
Single thread: the mic is polled with get_read_available and a full block is read
only when one is waiting, so a dead endpoint cannot block the thread. Loopback is drained into a
time-aligned ring buffer; each block consumes exactly the loopback samples that
correspond to that block's duration, so the loopback timeline is continuous and
transcription quality is preserved.
Output: stereo callback with Left=mic, Right=loopback at capture sample rate.
"""

import logging
import threading
import time
from collections import deque
import numpy as np
from scipy.signal import resample
from .audio_leveler import AudioLeveler, AudioLevelerConfig
from .capture_health import LOOPBACK_SUFFIX, CaptureHealth
from .default_devices import DefaultDeviceWatcher
from .diagnostic import write as diag

log = logging.getLogger(__name__)

# Max loopback buffer: ~5 sec at 48 kHz so we stay time-aligned without unbounded growth
MAX_LOOPBACK_BUF_SAMPLES = 240000
STREAM_REOPEN_COOLDOWN_SEC = 2.0
MIC_ERROR_REOPEN_THRESHOLD = 5
MIC_STALL_SEC = 3.0
REOPEN_FAIL_LOG_EVERY = 15
ROUTE_RETRY_SEC = 10.0  # wait between tries to reach a device the watcher wants but we could not open
ROUTE_MAX_TRIES = 3  # then stay put until the watcher reports something new
CAPTURE_LOST_REASONS = ("read_error", "loopback_error", "mic_stalled")

try:
    import pyaudiowpatch as pyaudio
except ImportError as e:
    raise ImportError("PyAudioWPatch is required for in-process mic+loopback. pip install pyaudiowpatch") from e

PA_FORMAT = pyaudio.paInt16


def _bytes_to_float_mono(data: bytes, channels: int) -> np.ndarray:
    """Convert raw int16 bytes to mono float32 (-1..1)."""
    arr = np.frombuffer(data, dtype=np.int16)
    if channels > 1:
        arr = arr.reshape(-1, channels).mean(axis=1)
    return (arr.astype(np.float32) / 32768.0)


def _same_name(a, b) -> bool:
    return str(a or "").strip().casefold() == str(b or "").strip().casefold()


def _rms32(samples: np.ndarray) -> float:
    """Fast RMS for float32 buffers."""
    if samples is None or samples.size == 0:
        return 0.0
    buf = np.asarray(samples, dtype=np.float32)
    return float(np.sqrt(np.mean(buf * buf)))


class AudioMixer:
    """
    Captures microphone and system loopback with PyAudioWPatch (WASAPI).
    Outputs stereo: Left = mic, Right = loopback. Fills loopback gaps with silence.
    """

    def __init__(
        self,
        sample_rate: int,
        frames_per_read: int = 4096,
        gain: float = 0.7,
        *,
        mic_gain: float | None = None,
        loopback_gain: float | None = None,
        mic_leveler_config: AudioLevelerConfig | None = None,
    ):
        self.sample_rate = sample_rate
        self.frames_per_read = frames_per_read
        self.mic_gain = float(gain if mic_gain is None else mic_gain)
        self.loopback_gain = float(gain if loopback_gain is None else loopback_gain)
        self._mic_leveler = AudioLeveler(mic_leveler_config or AudioLevelerConfig())
        self._p = None
        self._mic_stream = None
        self._loopback_stream = None
        self._mic_channels = 1
        self._loopback_channels = 1
        self._mic_sample_rate = None  # native mic rate (may differ from loopback)
        self._loopback_sample_rate = None
        self._running = False
        self._thread = None
        self._lock = threading.Lock()
        self._stereo_callback = None
        self._level_callback = None
        self._health_callback = None
        # Time-aligned loopback: samples at loopback sample rate, consumed per block
        self._loopback_buffer = deque()
        self._loopback_buffer_samples = 0
        self._mic_device_index = None
        self._loopback_device_index = None
        self._mic_name = ""
        self._loopback_name = ""
        self._follow_mic_default = False
        self._follow_loopback_default = False
        self._mic_read_errors = 0
        self._loop_read_errors = 0
        self._last_reopen_attempt = 0.0
        self._reopen_failures = 0
        self._last_error = None
        self._last_block_at = None
        self._reconnect_requested = False
        self._watcher = None
        self._route_seen = None
        self._route_seq = None
        self._route_tries = 0
        self._route_retry_at = 0.0
        self._route_missed = False
        self.health = CaptureHealth()

    def health_snapshot(self) -> dict:
        """Devices, silence timers and the last reopen, for the recording banner."""
        return self.health.snapshot()

    def request_reconnect(self):
        """Ask the capture thread to reopen both devices now (the UI's Reconnect audio)."""
        self._reconnect_requested = True

    def _close_stream(self, stream, name: str):
        if stream is None:
            return
        try:
            stream.stop_stream()
        except Exception as e:
            log.debug("%s stream stop failed: %s", name, e)
        try:
            stream.close()
        except Exception as e:
            log.debug("%s stream close failed: %s", name, e)

    def _stop_stream_only(self, stream, name: str):
        if stream is None:
            return
        try:
            stream.stop_stream()
        except Exception as e:
            log.debug("%s stream stop failed: %s", name, e)

    def _append_loopback_chunk(self, chunk: np.ndarray):
        if chunk is None or chunk.size == 0:
            return
        arr = np.asarray(chunk, dtype=np.float32)
        self._loopback_buffer.append(arr)
        self._loopback_buffer_samples += arr.size
        if self._loopback_buffer_samples <= MAX_LOOPBACK_BUF_SAMPLES:
            return
        to_drop = self._loopback_buffer_samples - MAX_LOOPBACK_BUF_SAMPLES
        while to_drop > 0 and self._loopback_buffer:
            head = self._loopback_buffer[0]
            if head.size <= to_drop:
                self._loopback_buffer.popleft()
                self._loopback_buffer_samples -= head.size
                to_drop -= head.size
            else:
                self._loopback_buffer[0] = head[to_drop:]
                self._loopback_buffer_samples -= to_drop
                to_drop = 0

    def _consume_loopback_chunk(self, n_samples: int) -> np.ndarray:
        if n_samples <= 0:
            return np.array([], dtype=np.float32)
        out = np.zeros(n_samples, dtype=np.float32)
        written = 0
        while written < n_samples and self._loopback_buffer:
            head = self._loopback_buffer[0]
            take = min(head.size, n_samples - written)
            out[written:written + take] = head[:take]
            written += take
            if take >= head.size:
                self._loopback_buffer.popleft()
            else:
                self._loopback_buffer[0] = head[take:]
            self._loopback_buffer_samples -= take
        if self._loopback_buffer_samples < 0:
            self._loopback_buffer_samples = 0
        return out

    def _info_named(self, p, name, host_api):
        """Find a WASAPI device by the name saved at Start. Never substitutes another device.

        MME and DirectSound list the same names at lower indexes, so hostApi must match.
        A speakerphone can give its speaker and its mic the same name, so only devices
        that can record are considered.
        """
        want = (name or "").strip().casefold()
        if not want:
            raise RuntimeError("Saved capture device has no name")

        def _same(info):
            return (
                info.get("hostApi") == host_api
                and int(info.get("maxInputChannels") or 0) > 0
                and str(info.get("name") or "").strip().casefold() == want
            )

        try:
            count = int(p.get_device_count())
        except Exception:
            count = 0
        for i in range(count):
            info = p.get_device_info_by_index(i)
            if _same(info):
                return info
        try:
            for info in p.get_loopback_device_info_generator():
                if _same(info):
                    return info
        except Exception:
            pass
        raise RuntimeError("Device %r is not available" % name)

    def _lookup_devices(self, p, mic_index, loop_index, *, mic_name=None, loop_name=None):
        """Resolve mic and loopback infos. None index means the current WASAPI default.

        A saved name is used after PortAudio re-init, because device indexes move.
        """
        wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI)
        host_api = wasapi_info["index"]
        if mic_name:
            mic_info = self._info_named(p, mic_name, host_api)
        else:
            if mic_index is None:
                mic_index = wasapi_info["defaultInputDevice"]
            mic_info = p.get_device_info_by_index(mic_index)
        if loop_name:
            return mic_info, self._info_named(p, loop_name, host_api)
        if loop_index is not None:
            return mic_info, p.get_device_info_by_index(loop_index)
        else:
            speakers = p.get_device_info_by_index(wasapi_info["defaultOutputDevice"])
            if speakers.get("isLoopbackDevice"):
                loop_info = speakers
            else:
                loop_info = None
                for dev in p.get_loopback_device_info_generator():
                    if speakers["name"] in dev["name"]:
                        loop_info = dev
                        break
                if loop_info is None:
                    raise RuntimeError("Default loopback device not found.")
        return mic_info, loop_info

    @staticmethod
    def _device_rate(info, fallback=48000):
        r = info.get("defaultSampleRate") or fallback
        r = int(r) if r else fallback
        return r if r > 0 else fallback

    def _open_devices(self, mic_info, loop_info, *, set_output_rate: bool):
        """Open streams. The recorder keeps the rate from the first start."""
        self._mic_channels = max(1, int(mic_info.get("maxInputChannels", 1)))
        self._loopback_channels = max(1, int(loop_info.get("maxInputChannels", 1)))
        self._mic_device_index = int(mic_info["index"])
        self._loopback_device_index = int(loop_info["index"])
        self._mic_name = str(mic_info.get("name") or "")
        self._loopback_name = str(loop_info.get("name") or "")
        self._mic_sample_rate = self._device_rate(mic_info)
        self._loopback_sample_rate = self._device_rate(loop_info)
        if set_output_rate:
            self.sample_rate = self._mic_sample_rate
        try:
            self._loopback_stream = self._p.open(
                format=PA_FORMAT,
                channels=self._loopback_channels,
                rate=self._loopback_sample_rate,
                frames_per_buffer=self.frames_per_read,
                input=True,
                input_device_index=self._loopback_device_index,
            )
        except OSError as e:
            raise RuntimeError(
                "Loopback device does not support its default rate %d Hz: %s"
                % (self._loopback_sample_rate, e)
            ) from e
        try:
            self._mic_stream = self._p.open(
                format=PA_FORMAT,
                channels=self._mic_channels,
                rate=self._mic_sample_rate,
                frames_per_buffer=self.frames_per_read,
                input=True,
                input_device_index=self._mic_device_index,
            )
        except OSError as e:
            try:
                self._loopback_stream.stop_stream()
                self._loopback_stream.close()
            except Exception:
                pass
            self._loopback_stream = None
            raise RuntimeError(
                "Microphone does not support its default rate %d Hz: %s"
                % (self._mic_sample_rate, e)
            ) from e

    def _route_names(self):
        """Names to pin for sides that follow the default but belong on their home device.

        Only set when the watcher says home is back while Windows' default is elsewhere.
        """
        st = self._watcher.state if self._watcher is not None else None
        mic_route = loop_route = None
        if st is not None:
            if self._follow_mic_default and st.mic and (st.default_mic is None or st.mic.id != st.default_mic.id):
                mic_route = st.mic.name
            if self._follow_loopback_default and st.speakers and (
                st.default_speakers is None or st.speakers.id != st.default_speakers.id
            ):
                loop_route = st.speakers.name + LOOPBACK_SUFFIX
        return st, mic_route, loop_route

    def _reopen_streams(self, reason: str = "read_error") -> bool:
        """Close and open again. Sessions on the system default resolve it fresh."""
        if not self._running:
            return False
        now = time.time()
        if now - self._last_reopen_attempt < STREAM_REOPEN_COOLDOWN_SEC:
            return False
        self._last_reopen_attempt = now
        if reason in CAPTURE_LOST_REASONS and self._watcher is not None:
            # The device may have blinked out between two watcher polls.
            self._watcher.note_capture_lost()
        prev_mic, prev_loop = self._mic_name, self._loopback_name
        gap = None if self._last_block_at is None else round(time.monotonic() - self._last_block_at, 1)
        _st, mic_route, loop_route = self._route_names()
        self._route_missed = False
        try:
            self._close_stream(self._mic_stream, "Mic")
            self._close_stream(self._loopback_stream, "Loopback")
            self._mic_stream = None
            self._loopback_stream = None
            if self._p is not None:
                try:
                    self._p.terminate()
                except Exception:
                    pass
            self._p = pyaudio.PyAudio()
            # Defaults are resolved again on the new PortAudio instance.
            # A pinned device is found by the name saved at Start; indexes move.
            pinned_mic = None if self._follow_mic_default else self._mic_name
            pinned_loop = None if self._follow_loopback_default else self._loopback_name
            try:
                mic_info, loop_info = self._lookup_devices(
                    self._p,
                    None,
                    None,
                    mic_name=mic_route or pinned_mic,
                    loop_name=loop_route or pinned_loop,
                )
            except RuntimeError as e:
                if not (mic_route or loop_route):
                    raise
                # Home is back for Windows but PortAudio does not list it (yet): use the default.
                diag("device_route_missed", mic=mic_route, loopback=loop_route, error=str(e))
                self._route_missed = True
                mic_route = loop_route = None
                mic_info, loop_info = self._lookup_devices(
                    self._p, None, None, mic_name=pinned_mic, loop_name=pinned_loop
                )
            self._open_devices(mic_info, loop_info, set_output_rate=False)
            if not self._running:
                self._close_stream(self._mic_stream, "Mic")
                self._close_stream(self._loopback_stream, "Loopback")
                self._mic_stream = None
                self._loopback_stream = None
                try:
                    self._p.terminate()
                except Exception:
                    pass
                self._p = None
                return False
            self._loopback_buffer.clear()
            self._loopback_buffer_samples = 0
            self._mic_read_errors = 0
            self._loop_read_errors = 0
            if reason != "device_route":
                # Check where this landed against the watcher's target on the next loop.
                self._route_seen = None
            failed_attempts, self._reopen_failures = self._reopen_failures, 0
            trigger, self._last_error = self._last_error, None
            changed = self.health.note_reopen(reason, self._mic_name, self._loopback_name)
            log.warning(
                "Capture reopened (%s): mic=%s (%s), loopback=%s (%s).",
                reason, self._mic_device_index, self._mic_name,
                self._loopback_device_index, self._loopback_name,
            )
            diag(
                "capture_reopened",
                reason=reason,
                mic=self._mic_device_index,
                mic_name=self._mic_name,
                loopback=self._loopback_device_index,
                loopback_name=self._loopback_name,
                device_changed=changed,
                prev_mic=prev_mic if changed else None,
                prev_loopback=prev_loop if changed else None,
                routed=bool(mic_route or loop_route),
                trigger=trigger,
                gap_sec=gap,
                failed_attempts=failed_attempts,
            )
            return True
        except Exception as e:
            self._reopen_failures += 1
            n = self._reopen_failures
            if n == 1:
                log.exception("Failed to reopen capture streams: %s", e)
            if n == 1 or n % REOPEN_FAIL_LOG_EVERY == 0:
                diag("capture_reopen_failed", reason=reason, error=str(e), attempts=n)
            return False

    def _check_route(self):
        """Reopen when what is open differs from where the watcher says we belong.

        Compares device names, not watcher sequence numbers, so a reopen that landed on the
        wrong device (a dropout shorter than one poll, or home not listed by PortAudio yet) is
        caught. A device we cannot reach is retried every ROUTE_RETRY_SEC, up to ROUTE_MAX_TRIES,
        then left alone until the watcher reports something new.
        """
        w = self._watcher
        st = w.state if w is not None else None
        if st is None or st.seq == self._route_seen:
            return
        if self._already_on(st):
            self._route_seen = st.seq
            return
        if st.seq != self._route_seq:
            self._route_seq, self._route_tries, self._route_retry_at = st.seq, 0, 0.0
        now = time.monotonic()
        if now < self._route_retry_at or time.time() - self._last_reopen_attempt < STREAM_REOPEN_COOLDOWN_SEC:
            return
        self._route_tries += 1
        # A pinned side was found by the watcher's name; an unpinned side is Windows' default
        # as of this reopen (if that moves, the watcher reports a new state). So trust success.
        if self._reopen_streams("device_route") and not self._route_missed:
            self._route_seen = st.seq
            return
        if self._route_tries >= ROUTE_MAX_TRIES:
            diag(
                "device_route_gave_up",
                tries=self._route_tries,
                want_mic=st.mic.name if st.mic else None,
                want_speakers=st.speakers.name if st.speakers else None,
                mic_name=self._mic_name,
                loopback_name=self._loopback_name,
            )
            self._route_seen = st.seq
        else:
            self._route_retry_at = now + ROUTE_RETRY_SEC

    def _already_on(self, st) -> bool:
        """True when the open devices are the ones the watcher wants (names, case-insensitive)."""
        mic_ok = st.mic is None or _same_name(st.mic.name, self._mic_name)
        loop_ok = st.speakers is None or _same_name(st.speakers.name + LOOPBACK_SUFFIX, self._loopback_name)
        return mic_ok and loop_ok

    def _note_read_error(self, side, device, count, e) -> bool:
        """Log the 1st and every MIC_ERROR_REOPEN_THRESHOLD-th failure. True for a PortAudio stream error."""
        self.health.note_read_error()
        if count == 1 or count % MIC_ERROR_REOPEN_THRESHOLD == 0:
            log.warning("%s read failed (%d): %s", side.capitalize(), count, e)
            diag(
                "capture_read_error",
                side=side,
                device=device,
                error="%s: %s" % (type(e).__name__, e),
                count=count,
            )
        return isinstance(e, OSError) and e.errno is not None and e.errno < 0

    def set_stereo_callback(self, callback):
        """Set callable(stereo_frames: np.ndarray) invoked from capture thread for each block."""
        with self._lock:
            self._stereo_callback = callback

    def set_level_callback(self, callback):
        """Set callable(rms: float) invoked from capture thread with mic RMS per block."""
        with self._lock:
            self._level_callback = callback

    def set_health_callback(self, callback):
        """Set callable(status: dict) invoked from capture thread with signal-health info."""
        with self._lock:
            self._health_callback = callback

    def _run_capture(self):
        """
        The mic read returns only when frames are already buffered, so a device
        change cannot block this thread. Loopback is drained into a buffer;
        each block consumes exactly the loopback samples for that block's duration,
        then resamples to mic length. This keeps the loopback timeline continuous
        so transcription of system audio (e.g. other participants) is usable.
        """
        last_audio = time.monotonic()
        while self._running:
            if self._reconnect_requested:
                self._reconnect_requested = False
                self._last_reopen_attempt = 0.0
                if self._reopen_streams("user_reconnect"):
                    last_audio = time.monotonic()
                continue
            self._check_route()
            if self._mic_stream is None or self._loopback_stream is None:
                if self._reopen_streams():
                    last_audio = time.monotonic()
                else:
                    time.sleep(0.2)
                continue
            try:
                avail = self._mic_stream.get_read_available()
                if avail < 0:
                    raise OSError(avail, "mic stream error %d" % avail)
                if avail < self.frames_per_read:
                    now = time.monotonic()
                    if now - last_audio >= MIC_STALL_SEC:
                        diag(
                            "capture_stalled",
                            seconds=round(now - last_audio, 1),
                            mic=self._mic_device_index,
                            mic_name=self._mic_name,
                        )
                        self._last_error = "mic: no audio for %.1fs" % (now - last_audio)
                        self._reopen_streams("mic_stalled")
                        last_audio = time.monotonic()
                    time.sleep(0.01)
                    continue
                mic_data = self._mic_stream.read(self.frames_per_read, exception_on_overflow=False)
                last_audio = time.monotonic()
                if mic_data is None or len(mic_data) == 0:
                    time.sleep(0.005)
                    continue
                mic_mono = _bytes_to_float_mono(mic_data, self._mic_channels)
                mic_rms_raw = _rms32(mic_mono)
                mic_mono, mic_stats = self._mic_leveler.process(mic_mono)
                self._mic_read_errors = 0
            except Exception as e:
                if not self._running:
                    break
                self._mic_read_errors += 1
                stream_err = self._note_read_error("mic", self._mic_name, self._mic_read_errors, e)
                self._last_error = "mic: %s: %s" % (type(e).__name__, e)
                if stream_err or self._mic_read_errors >= MIC_ERROR_REOPEN_THRESHOLD:
                    self._reopen_streams()
                time.sleep(min(0.05 * self._mic_read_errors, 0.5))
                continue
            n_native = len(mic_mono)
            if (
                n_native
                and self._mic_sample_rate
                and self.sample_rate
                and self._mic_sample_rate != self.sample_rate
            ):
                n_out = max(1, int(round(n_native * float(self.sample_rate) / float(self._mic_sample_rate))))
                mic_mono = resample(mic_mono, n_out).astype(np.float32)
            n_mic = len(mic_mono)
            mic_rms = _rms32(mic_mono)

            # Drain all available loopback into the time-aligned buffer (non-blocking)
            try:
                while True:
                    available = self._loopback_stream.get_read_available()
                    if available < 0:
                        raise OSError(available, "loopback stream error %d" % available)
                    if available <= 0:
                        break
                    to_read = min(available, self.frames_per_read * 2)
                    loopback_data = self._loopback_stream.read(to_read, exception_on_overflow=False)
                    if loopback_data is None or len(loopback_data) == 0:
                        break
                    chunk = _bytes_to_float_mono(loopback_data, self._loopback_channels)
                    self._append_loopback_chunk(chunk)
                self._loop_read_errors = 0
            except Exception as e:
                self._loop_read_errors += 1
                stream_err = self._note_read_error("loopback", self._loopback_name, self._loop_read_errors, e)
                if stream_err or self._loop_read_errors >= MIC_ERROR_REOPEN_THRESHOLD:
                    self._last_error = "loopback: %s: %s" % (type(e).__name__, e)
                    self._reopen_streams("loopback_error")
                # Keep the mic block either way; missing loopback is padded with silence.

            # Native mic length keeps the timeline right if the new device uses another rate.
            mic_rate = self._mic_sample_rate or self.sample_rate or 1
            n_loopback_needed = int(round(n_native * self._loopback_sample_rate / mic_rate))
            if n_loopback_needed <= 0:
                n_loopback_needed = n_mic
            loopback_got = min(n_loopback_needed, self._loopback_buffer_samples)
            loopback_chunk = self._consume_loopback_chunk(n_loopback_needed)
            self._last_block_at = time.monotonic()
            beat = self.health.observe(mic_rms_raw, _rms32(loopback_chunk), n_loopback_needed, loopback_got)
            if beat is not None:
                diag("capture_stats", **beat)

            # Resample loopback to output (mic) rate so we get exactly n_mic samples
            if len(loopback_chunk) != n_mic:
                loopback_mono = resample(loopback_chunk, n_mic).astype(np.float32)
            else:
                loopback_mono = loopback_chunk

            with self._lock:
                level_cb = self._level_callback
                health_cb = self._health_callback
            if level_cb is not None:
                try:
                    loopback_rms = _rms32(loopback_mono)
                    # Use raw mic RMS for the UI meter so AGC does not make silence look loud.
                    level_cb(max(mic_rms_raw, loopback_rms))
                except Exception as e:
                    log.debug("Level callback failed: %s", e)
            if health_cb is not None:
                try:
                    health_cb({
                        "source": "meeting_mic",
                        "rms_in": float(mic_stats.get("rms_in", mic_rms)),
                        "rms_out": float(mic_stats.get("rms_out", mic_rms)),
                        "noise_floor": float(mic_stats.get("noise_floor", 0.0)),
                        "threshold": float(mic_stats.get("threshold", 0.0)),
                        "gain_db": float(mic_stats.get("gain_db", 0.0)),
                        "clip_count": int(mic_stats.get("clip_count", 0)),
                        "active": bool(mic_stats.get("active", 0.0) >= 0.5),
                    })
                except Exception as e:
                    log.debug("Health callback failed: %s", e)

            stereo = np.column_stack([
                mic_mono * self.mic_gain,
                loopback_mono * self.loopback_gain,
            ]).astype(np.float32)
            with self._lock:
                cb = self._stereo_callback
            if cb is not None:
                try:
                    cb(stereo)
                except Exception as e:
                    log.exception("Stereo callback failed: %s", e)

    def start(self, loopback_device_index=None, mic_device_index=None):
        """Start capture. Uses default devices unless indices are provided."""
        if self._running:
            return
        self._follow_mic_default = mic_device_index is None
        self._follow_loopback_default = loopback_device_index is None
        self._p = pyaudio.PyAudio()
        try:
            self._p.get_host_api_info_by_type(pyaudio.paWASAPI)
        except OSError as e:
            log.exception("WASAPI not available: %s", e)
            self._p.terminate()
            self._p = None
            raise RuntimeError("WASAPI is not available on this system.") from e
        try:
            mic_info, loop_info = self._lookup_devices(self._p, mic_device_index, loopback_device_index)
            self._open_devices(mic_info, loop_info, set_output_rate=True)
        except Exception:
            try:
                self._p.terminate()
            except Exception:
                pass
            self._p = None
            self._mic_stream = None
            self._loopback_stream = None
            raise

        if self._mic_sample_rate != self.sample_rate or self._loopback_sample_rate != self.sample_rate:
            log.info(
                "Meeting capture: mic=%d Hz, loopback=%d Hz, output=%d Hz.",
                self._mic_sample_rate, self._loopback_sample_rate, self.sample_rate,
            )

        self.health = CaptureHealth()
        self.health.set_devices(self._mic_name, self._loopback_name)
        if self._follow_mic_default or self._follow_loopback_default:
            self._watcher = DefaultDeviceWatcher(self._follow_mic_default, self._follow_loopback_default)
            self._watcher.start()
        self._running = True
        self._thread = threading.Thread(target=self._run_capture, daemon=True)
        self._thread.start()
        log.debug("In-process mic+loopback capture started.")

    def stop(self):
        was_running = self._running
        self._running = False
        watcher, self._watcher = self._watcher, None
        if watcher is not None:
            watcher.stop()
        self._route_seen = None
        self._route_seq = None
        self._route_tries = 0
        self._route_retry_at = 0.0
        if was_running:
            diag("capture_summary", **self.health.summary())
        t = self._thread
        if t is not None:
            t.join(timeout=1.5)
            if t.is_alive():
                # Unblock a potentially pending read without closing handles cross-thread.
                self._stop_stream_only(self._mic_stream, "Mic")
                self._stop_stream_only(self._loopback_stream, "Loopback")
                t.join(timeout=2.5)
            if t.is_alive():
                log.warning("Capture thread did not stop cleanly; deferring stream close to avoid backend crash.")
            else:
                self._close_stream(self._mic_stream, "Mic")
                self._mic_stream = None
                self._close_stream(self._loopback_stream, "Loopback")
                self._loopback_stream = None
            self._thread = None
        else:
            self._close_stream(self._mic_stream, "Mic")
            self._mic_stream = None
            self._close_stream(self._loopback_stream, "Loopback")
            self._loopback_stream = None
        self._loopback_buffer.clear()
        self._loopback_buffer_samples = 0
        self._mic_read_errors = 0
        if self._p is not None:
            try:
                self._p.terminate()
            except Exception as e:
                log.exception("PyAudio terminate: %s", e)
            self._p = None
        log.debug("Capture stopped.")

    def is_running(self):
        return self._running
