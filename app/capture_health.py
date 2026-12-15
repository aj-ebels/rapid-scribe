"""
Capture health: per-channel signal levels, silence timers, device switches.

The mixers feed it one block at a time from the capture thread. It answers three needs:
- the UI notice ("audio device changed", "no call audio for a minute"),
- a once-a-minute `capture_stats` line in diagnostic.log, with mic and system audio
  measured separately so a log can show which side went quiet, and the mic leveler's
  gain so it shows how much boost the mic needed,
- a summary line when recording stops.
Pure logic, no audio or Tk imports, so it is easy to test.
"""
from __future__ import annotations

import math
import threading
import time

# Below this RMS (about -66 dBFS) a channel counts as silent. Room noise on a live mic is
# well above it; a disconnected or idle output's loopback is at or near digital zero.
SILENCE_RMS = 0.0005
SILENCE_WARN_SEC = 60.0
DEVICE_NOTICE_SEC = 20.0
HEARTBEAT_SEC = 60.0
NOTICE_WARN = "warn"
NOTICE_INFO = "info"
LOOPBACK_SUFFIX = " [Loopback]"


def _db(rms: float) -> float:
    return round(20.0 * math.log10(rms), 1) if rms > 1e-9 else -180.0


class _Interval:
    def __init__(self):
        self.blocks = 0
        self.mic_sq = 0.0
        self.mic_peak = 0.0
        self.loop_sq = 0.0
        self.loop_peak = 0.0
        self.loop_needed = 0
        self.loop_short = 0
        self.read_errors = 0


class CaptureHealth:
    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._lock = threading.Lock()
        now = clock()
        self.started = now
        self.mic_name = ""
        self.loop_name = ""
        self._mic_heard = now
        self._loop_heard = now
        self._beat_at = now
        self._iv = _Interval()
        self.reopens = 0
        self.device_switches = 0
        self.read_errors = 0
        self.last_reopen = None
        self._mic_silent_total = 0.0
        self._loop_silent_total = 0.0
        self._last_block_at = None
        self._mic_gain_db = 0.0
        # Call audio was playing, then capture reopened, and none has been heard since.
        # Silence alone means nothing (an in-person meeting, a quiet stretch of a call).
        self._loop_ever_heard = False
        self._loop_lost = False

    def set_devices(self, mic_name, loop_name):
        with self._lock:
            self.mic_name = str(mic_name or "")
            self.loop_name = str(loop_name or "")

    def observe(self, mic_rms, loop_rms, loop_needed=0, loop_got=0, now=None, mic_gain_db=0.0) -> dict | None:
        """One capture block, levels raw (before gain and leveling), and the mic leveler's gain.

        Returns the last interval's stats once every HEARTBEAT_SEC, otherwise None.
        """
        now = self._clock() if now is None else now
        with self._lock:
            dt = 0.0 if self._last_block_at is None else max(0.0, now - self._last_block_at)
            self._last_block_at = now
            self._mic_gain_db = float(mic_gain_db)
            if mic_rms >= SILENCE_RMS:
                self._mic_heard = now
            else:
                self._mic_silent_total += dt
            if loop_rms >= SILENCE_RMS:
                self._loop_heard = now
                self._loop_ever_heard = True
                self._loop_lost = False
            else:
                self._loop_silent_total += dt
            iv = self._iv
            iv.blocks += 1
            iv.mic_sq += mic_rms * mic_rms
            iv.mic_peak = max(iv.mic_peak, mic_rms)
            iv.loop_sq += loop_rms * loop_rms
            iv.loop_peak = max(iv.loop_peak, loop_rms)
            iv.loop_needed += max(0, int(loop_needed))
            iv.loop_short += max(0, int(loop_needed) - int(loop_got))
            if now - self._beat_at < HEARTBEAT_SEC:
                return None
            return self._beat_locked(now)

    def note_read_error(self):
        with self._lock:
            self.read_errors += 1
            self._iv.read_errors += 1

    def note_reopen(self, reason, mic_name, loop_name, now=None):
        """Streams were opened again. Returns True when either device changed."""
        now = self._clock() if now is None else now
        with self._lock:
            prev_mic, prev_loop = self.mic_name, self.loop_name
            self.mic_name = str(mic_name or "")
            self.loop_name = str(loop_name or "")
            changed = (prev_mic, prev_loop) != (self.mic_name, self.loop_name)
            self.reopens += 1
            if self._loop_ever_heard:
                self._loop_lost = True
            if changed:
                self.device_switches += 1
            if changed or reason == "user_reconnect":
                # Fresh grace for a new device or a manual reconnect. A retry on the same device
                # keeps counting, so a reopen loop that records nothing still raises the warning.
                self._mic_heard = now
                self._loop_heard = now
            self.last_reopen = {
                "reason": reason,
                "at": now,
                "changed": changed,
                "prev_mic": prev_mic,
                "prev_loop": prev_loop,
            }
            return changed

    def snapshot(self, now=None) -> dict:
        now = self._clock() if now is None else now
        with self._lock:
            return {
                "mic_name": self.mic_name,
                "loop_name": self.loop_name,
                "mic_silent_sec": max(0.0, now - self._mic_heard),
                "loop_silent_sec": max(0.0, now - self._loop_heard),
                "loop_lost": self._loop_lost,
                "reopens": self.reopens,
                "last_reopen": dict(self.last_reopen) if self.last_reopen else None,
                "now": now,
            }

    def _beat_locked(self, now) -> dict:
        iv, self._iv = self._iv, _Interval()
        self._beat_at = now
        n = max(1, iv.blocks)
        return {
            "elapsed_sec": round(now - self.started),
            "mic": self.mic_name,
            "loopback": self.loop_name,
            "blocks": iv.blocks,
            "mic_db": _db(math.sqrt(iv.mic_sq / n)),
            "mic_peak_db": _db(iv.mic_peak),
            "mic_gain_db": round(self._mic_gain_db, 1),
            "loop_db": _db(math.sqrt(iv.loop_sq / n)),
            "loop_peak_db": _db(iv.loop_peak),
            "loop_fill_pct": round(100.0 * iv.loop_short / iv.loop_needed, 1) if iv.loop_needed else 0.0,
            "mic_silent_sec": round(now - self._mic_heard),
            "loop_silent_sec": round(now - self._loop_heard),
            "read_errors": iv.read_errors,
            "reopens": self.reopens,
        }

    def summary(self, now=None) -> dict:
        now = self._clock() if now is None else now
        with self._lock:
            return {
                "duration_sec": round(now - self.started),
                "mic": self.mic_name,
                "loopback": self.loop_name,
                "reopens": self.reopens,
                "device_switches": self.device_switches,
                "read_errors": self.read_errors,
                "mic_silent_sec": round(self._mic_silent_total),
                "loop_silent_sec": round(self._loop_silent_total),
            }


def _duration(sec: float) -> str:
    minutes = int(sec // 60)
    if minutes < 1:
        return "%d seconds" % int(sec)
    return "1 minute" if minutes == 1 else "%d minutes" % minutes


def _short(name: str) -> str:
    name = (name or "").replace(LOOPBACK_SUFFIX, "").strip()
    return name or "the selected device"


def capture_notice(snap: dict | None):
    """What the recording banner should say, as (kind, text), or None for nothing.

    kind is NOTICE_INFO (device switched) or NOTICE_WARN (no audio). Mic silence alone is not
    reported: people mute their mic on purpose, and a muted headset sends zeros. Call-audio
    silence alone is not reported either (an in-person meeting has none): only when call audio
    was playing and stopped after capture reopened, or when nothing at all is heard.
    """
    if not snap:
        return None
    now = snap.get("now", 0.0)
    mic = _short(snap.get("mic_name", ""))
    loop = _short(snap.get("loop_name", ""))
    mic_quiet = snap.get("mic_silent_sec", 0.0) >= SILENCE_WARN_SEC
    loop_quiet_sec = snap.get("loop_silent_sec", 0.0)
    loop_quiet = loop_quiet_sec >= SILENCE_WARN_SEC
    if loop_quiet and (mic_quiet or snap.get("loop_lost")):
        if mic_quiet:
            return (
                NOTICE_WARN,
                "No sound from %s or %s for %s. Check that your call is using these devices, "
                "or click Reconnect audio." % (mic, loop, _duration(min(loop_quiet_sec, snap.get("mic_silent_sec", 0.0)))),
            )
        return (
            NOTICE_WARN,
            "No call audio from %s for %s. If people are still talking, the call may be playing "
            "through a different device. Click Reconnect audio, or check your sound settings." % (loop, _duration(loop_quiet_sec)),
        )
    last = snap.get("last_reopen")
    if last and last.get("changed") and now - last.get("at", 0.0) < DEVICE_NOTICE_SEC:
        devices = mic if mic == loop else "%s and %s" % (mic, loop)
        return (NOTICE_INFO, "Audio device changed. Now recording from %s." % devices)
    return None
