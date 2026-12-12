"""
Follow the Windows default speaker and microphone while recording.

PortAudio reads the device list once, when it starts, so a running session cannot see
Windows move its defaults. This module asks Windows itself (Core Audio, through ctypes)
every couple of seconds, on its own thread, and publishes where each side should record.

Rules (HomeFollower):
- "home" is the device the recording started on.
- If home disappears, follow whatever Windows makes the default.
- When home comes back, return to it, even if Windows leaves the default elsewhere.
- If the default changes while home is still present, that was the person's choice:
  the new default becomes home. Unless capture lost the device since the last look: a
  dropout shorter than one poll can leave Windows' default on the fallback.

Off Windows, or if Core Audio fails, the watcher publishes nothing and capture behaves
as it did before.
"""
from __future__ import annotations

import ctypes
import sys
import threading
from dataclasses import dataclass

from .diagnostic import write as diag

E_RENDER = 0
E_CAPTURE = 1
E_MULTIMEDIA = 1  # PortAudio's WASAPI host resolves its defaults with this role
DEVICE_STATE_ACTIVE = 1
WATCH_INTERVAL_SEC = 2.0
_MAX_POLL_FAILURES = 5


@dataclass(frozen=True)
class Endpoint:
    id: str
    name: str


@dataclass(frozen=True)
class RouteState:
    """Where each side should record. None means no opinion (not followed, or unknown)."""
    seq: int
    mic: Endpoint | None
    speakers: Endpoint | None
    default_mic: Endpoint | None
    default_speakers: Endpoint | None

    @property
    def ids(self):
        return (self.mic.id if self.mic else None, self.speakers.id if self.speakers else None)


class HomeFollower:
    """Decide which endpoint a side that follows the Windows default should use."""

    def __init__(self, home: Endpoint | None):
        self.home = home
        self._last_default_id = home.id if home else None
        self._home_was_active = home is not None

    def observe(self, default: Endpoint | None, home_active: bool, capture_lost: bool = False) -> Endpoint | None:
        """capture_lost: capture hit an error since the last look, so home may have blinked out."""
        default_id = default.id if default else None
        changed = default_id != self._last_default_id
        self._last_default_id = default_id
        was_active = self._home_was_active and not capture_lost
        self._home_was_active = home_active
        if self.home is None:
            self.home = default
            self._home_was_active = default is not None
            return default
        if not home_active:
            return default
        if changed and was_active and default is not None and default.id != self.home.id:
            self.home = default
        return self.home


class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_uint32),
        ("Data2", ctypes.c_uint16),
        ("Data3", ctypes.c_uint16),
        ("Data4", ctypes.c_ubyte * 8),
    ]


class _PROPERTYKEY(ctypes.Structure):
    _fields_ = [("fmtid", _GUID), ("pid", ctypes.c_uint32)]


class _PROPVARIANT(ctypes.Structure):
    # 16 bytes on 32-bit, 24 on 64-bit; the string pointer sits after the 8-byte header.
    _fields_ = [
        ("vt", ctypes.c_ushort),
        ("reserved1", ctypes.c_ushort),
        ("reserved2", ctypes.c_ushort),
        ("reserved3", ctypes.c_ushort),
        ("ptr", ctypes.c_void_p),
        ("extra", ctypes.c_void_p),
    ]


_CLSID_MMDeviceEnumerator = "{BCDE0395-E52F-467C-8E3D-C4579291692E}"
_IID_IMMDeviceEnumerator = "{A95664D2-9614-4F35-A746-DE8DB63617E6}"
_PKEY_FRIENDLY_NAME_FMTID = "{A45C254E-DF1C-4EFD-8020-67D146A850E0}"
_PKEY_FRIENDLY_NAME_PID = 14
_CLSCTX_ALL = 23
_COINIT_MULTITHREADED = 0
_RPC_E_CHANGED_MODE = -2147417850  # 0x80010106
_VT_LPWSTR = 31
_STGM_READ = 0


def _method(ptr, index, *argtypes, restype=None):
    """Bind vtable slot `index` of COM object `ptr`."""
    if restype is None:
        restype = ctypes.HRESULT  # raises OSError on a failing HRESULT
    vtbl = ctypes.cast(ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    fn = ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(vtbl[index])
    return lambda *args: fn(ptr, *args)


def _release(ptr):
    if ptr:
        try:
            _method(ptr, 2, restype=ctypes.c_ulong)()
        except Exception:
            pass


class CoreAudioReader:
    """Read default endpoints and endpoint state. Create, use and close on one thread."""

    def __init__(self):
        if sys.platform != "win32":
            raise OSError("Core Audio is only available on Windows")
        self._ole32 = ctypes.windll.ole32
        hr = self._ole32.CoInitializeEx(None, _COINIT_MULTITHREADED)
        if hr not in (0, 1, _RPC_E_CHANGED_MODE):
            raise OSError("CoInitializeEx failed: 0x%08X" % (hr & 0xFFFFFFFF))
        self._uninit = hr in (0, 1)
        self._enum = ctypes.c_void_p()
        try:
            ctypes.oledll.ole32.CoCreateInstance(
                ctypes.byref(self._guid(_CLSID_MMDeviceEnumerator)),
                None,
                _CLSCTX_ALL,
                ctypes.byref(self._guid(_IID_IMMDeviceEnumerator)),
                ctypes.byref(self._enum),
            )
        except Exception:
            self.close()
            raise
        self._name_key = _PROPERTYKEY(self._guid(_PKEY_FRIENDLY_NAME_FMTID), _PKEY_FRIENDLY_NAME_PID)

    @staticmethod
    def _guid(text):
        g = _GUID()
        ctypes.oledll.ole32.CLSIDFromString(ctypes.c_wchar_p(text), ctypes.byref(g))
        return g

    def default(self, flow: int) -> Endpoint | None:
        dev = ctypes.c_void_p()
        try:
            _method(self._enum.value, 4, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p))(
                flow, E_MULTIMEDIA, ctypes.byref(dev)
            )
        except OSError:
            return None  # E_NOTFOUND: no device of this kind
        try:
            return Endpoint(self._id(dev.value), self._friendly_name(dev.value))
        finally:
            _release(dev.value)

    def is_active(self, endpoint_id: str) -> bool:
        dev = ctypes.c_void_p()
        try:
            _method(self._enum.value, 5, ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_void_p))(
                endpoint_id, ctypes.byref(dev)
            )
        except OSError:
            return False
        try:
            state = ctypes.c_uint32()
            _method(dev.value, 6, ctypes.POINTER(ctypes.c_uint32))(ctypes.byref(state))
            return state.value == DEVICE_STATE_ACTIVE
        except OSError:
            return False
        finally:
            _release(dev.value)

    def _id(self, dev) -> str:
        p = ctypes.c_void_p()
        _method(dev, 5, ctypes.POINTER(ctypes.c_void_p))(ctypes.byref(p))
        try:
            return ctypes.wstring_at(p.value)
        finally:
            self._ole32.CoTaskMemFree(p)

    def _friendly_name(self, dev) -> str:
        store = ctypes.c_void_p()
        try:
            _method(dev, 4, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p))(_STGM_READ, ctypes.byref(store))
        except OSError:
            return ""
        value = _PROPVARIANT()
        try:
            _method(store.value, 5, ctypes.POINTER(_PROPERTYKEY), ctypes.POINTER(_PROPVARIANT))(
                ctypes.byref(self._name_key), ctypes.byref(value)
            )
            if value.vt == _VT_LPWSTR and value.ptr:
                return ctypes.wstring_at(value.ptr)
            return ""
        except OSError:
            return ""
        finally:
            try:
                self._ole32.PropVariantClear(ctypes.byref(value))
            except Exception:
                pass
            _release(store.value)

    def close(self):
        _release(self._enum.value)
        self._enum = ctypes.c_void_p()
        if self._uninit:
            self._uninit = False
            try:
                self._ole32.CoUninitialize()
            except Exception:
                pass


def _label(endpoint: Endpoint | None):
    return endpoint.name or endpoint.id if endpoint else None


class DefaultDeviceWatcher:
    """Poll Windows defaults on a background thread and publish a RouteState."""

    def __init__(self, follow_mic: bool, follow_speakers: bool, *, interval=WATCH_INTERVAL_SEC, reader_factory=None):
        self.follow_mic = bool(follow_mic)
        self.follow_speakers = bool(follow_speakers)
        self.interval = float(interval)
        self._reader_factory = reader_factory or CoreAudioReader
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._thread = None
        self.state: RouteState | None = None
        self._mic = None
        self._speakers = None
        self._last_defaults = (None, None)
        self._last_home_active = {}
        self._lost_lock = threading.Lock()
        self._capture_lost = False

    def note_capture_lost(self):
        """Capture had a read error or stall. Called from the capture thread."""
        with self._lost_lock:
            self._capture_lost = True

    def _take_capture_lost(self) -> bool:
        with self._lost_lock:
            lost, self._capture_lost = self._capture_lost, False
        return lost

    def start(self, wait=1.0):
        self._thread = threading.Thread(target=self._run, name="default-device-watch", daemon=True)
        self._thread.start()
        self._ready.wait(wait)

    def stop(self):
        self._stop.set()
        t = self._thread
        if t is not None:
            t.join(timeout=2.0)
        self._thread = None

    def _run(self):
        try:
            reader = self._reader_factory()
        except Exception as e:
            diag("device_watch_unavailable", error=str(e))
            self._ready.set()
            return
        failures = 0
        try:
            while not self._stop.is_set():
                try:
                    self.poll(reader)
                    failures = 0
                except Exception as e:
                    failures += 1
                    if failures == 1 or failures >= _MAX_POLL_FAILURES:
                        diag("device_watch_failed", error=str(e), failures=failures)
                    if failures >= _MAX_POLL_FAILURES:
                        self.state = None
                        return
                finally:
                    self._ready.set()
                self._stop.wait(self.interval)
        finally:
            try:
                reader.close()
            except Exception:
                pass

    def poll(self, reader):
        """One look at Windows. Public so tests can drive it without a thread."""
        default_mic = reader.default(E_CAPTURE) if self.follow_mic else None
        default_speakers = reader.default(E_RENDER) if self.follow_speakers else None
        first = self.state is None
        if first:
            if self.follow_mic:
                self._mic = HomeFollower(default_mic)
            if self.follow_speakers:
                self._speakers = HomeFollower(default_speakers)
            diag(
                "device_watch_started",
                default_mic=_label(default_mic),
                default_speakers=_label(default_speakers),
            )
        else:
            self._log_default_change("input", self._last_defaults[0], default_mic)
            self._log_default_change("output", self._last_defaults[1], default_speakers)
        self._last_defaults = (default_mic, default_speakers)

        lost = self._take_capture_lost()
        mic = self._decide("input", self._mic, default_mic, reader, lost)
        speakers = self._decide("output", self._speakers, default_speakers, reader, lost)
        prev = self.state
        if (
            prev is None
            or prev.mic != mic
            or prev.speakers != speakers
            or prev.default_mic != default_mic
            or prev.default_speakers != default_speakers
        ):
            self.state = RouteState(
                seq=(prev.seq + 1) if prev else 1,
                mic=mic,
                speakers=speakers,
                default_mic=default_mic,
                default_speakers=default_speakers,
            )

    def _decide(self, flow, follower, default, reader, capture_lost=False):
        if follower is None:
            return None
        home_before = follower.home
        active = reader.is_active(home_before.id) if home_before else False
        was = self._last_home_active.get(flow)
        if home_before is not None and was is not None and was != active:
            diag("home_device_back" if active else "home_device_lost", flow=flow, device=_label(home_before))
        target = follower.observe(default, active, capture_lost)
        if follower.home is not home_before and home_before is not None and follower.home is not None:
            diag("home_device_changed", flow=flow, old=_label(home_before), new=_label(follower.home))
        elif capture_lost and active and home_before is not None and default is not None and default.id != home_before.id:
            diag("home_kept_after_dropout", flow=flow, home=_label(home_before), default=_label(default))
        self._last_home_active[flow] = (
            reader.is_active(follower.home.id) if follower.home is not home_before and follower.home else active
        )
        return target

    @staticmethod
    def _log_default_change(flow, old, new):
        if (old.id if old else None) != (new.id if new else None):
            diag("default_device_changed", flow=flow, old=_label(old), new=_label(new))
