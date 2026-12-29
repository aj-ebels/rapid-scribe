"""
Developer switches for chunking and noise leveling.

They are not exposed in the UI; change a value here, save the file, and restart the app.
"""
from __future__ import annotations

# ── Chunking ──────────────────────────────────────────────────────────────────
# The Silero detector (app/speech_detector.py) marks each 32 ms as speech or not, at any mic
# level. Audio is cut at a pause in speech before it goes to the transcription model. The same
# values apply to the microphone, loopback and Meeting mode.
#
# VAD_MIN_CHUNK_SEC
#   Minimum audio to accumulate before a chunk can be emitted.
#   Prevents micro-chunks from very short pauses mid-sentence.
#   Example: 1.5 means "wait at least 1.5 s of speech before considering a cut."
#
# VAD_MAX_CHUNK_SEC
#   Hard cap: force-emit even if no silence has been detected yet.
#   Keeps the transcript from falling too far behind during continuous speech.
#   Example: 10.0 means "always send every 10 seconds at most."
#
# VAD_SILENCE_SEC
#   How many consecutive seconds without speech trigger the end of a chunk.
#   Shorter = more responsive cuts; longer = waits longer for a "real" pause.
#   Example: 0.45 means a 450 ms gap in speech triggers a cut.
#
VAD_MIN_CHUNK_SEC: float = 5.0
VAD_MAX_CHUNK_SEC: float = 25.0
VAD_SILENCE_SEC:   float = 0.5

# ── Noise leveling ────────────────────────────────────────────────────────────
#
#  True   Apply AudioLeveler (automatic gain control + limiter) to the microphone
#         signal before transcription. The gain adapts only while someone is speaking
#         (up to +30 dB) and holds otherwise, so quiet laptop mics are brought up and
#         background noise alone is never boosted.
#         Used for: Default input, Meeting mic channel.
#         Loopback is never leveled regardless of this setting.
#
#  False  Raw mic signal — same pipeline as the Loopback path.
#         Use this for direct A/B comparison with loopback, or when leveling
#         is making things worse (e.g., boosting background noise too aggressively).
#
LEVELING_ENABLED: bool = True
