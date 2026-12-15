"""
App settings: JSON file path, audio mode constants, load/save.
When frozen (built app), use per-user app data so settings are writable (e.g. from Program Files).
"""
import json
import os
import sys
from pathlib import Path

from .openai_models import FALLBACK_MODEL

# Project root (parent of app/) for settings.json in dev
_BASE = Path(__file__).resolve().parent.parent


def _get_settings_path():
    """Path to settings.json; use app data when running as built exe so writes always succeed."""
    if getattr(sys, "frozen", False):
        if os.name == "nt":
            base = os.environ.get("APPDATA", str(Path.home() / "AppData" / "Roaming"))
        elif sys.platform == "darwin":
            base = str(Path.home() / "Library" / "Application Support")
        else:
            base = os.environ.get("XDG_CONFIG_HOME", str(Path.home() / ".config"))
        return Path(base) / "Meetings" / "settings.json"
    return _BASE / "settings.json"


SETTINGS_FILE = _get_settings_path()

# Default transcription model (Hugging Face repo id)
DEFAULT_TRANSCRIPTION_MODEL = "istupakov/parakeet-tdt-0.6b-v2-onnx"

AUDIO_MODE_DEFAULT = "default"
AUDIO_MODE_LOOPBACK = "loopback"
AUDIO_MODE_MEETING = "meeting"


def load_settings(default_model=None):
    """Load settings from JSON. Returns dict with audio_mode, meeting_mic_device, loopback_device_index, transcription_model."""
    model = default_model or DEFAULT_TRANSCRIPTION_MODEL
    out = {
        "audio_mode": AUDIO_MODE_MEETING,
        "meeting_mic_device": None,
        "loopback_device_index": None,
        "transcription_model": model,
        # Chunking pathway, duration, VAD tuning, and leveling on/off are developer toggles
        # in app/dev_config.py. They are not stored in settings.json.
        "input_sensitivity": 0.8,
        "auto_generate_export_name": True,
        "export_prepend_meeting_date": True,
        "auto_generate_summary_when_stopping": False,
        "auto_save_delay_seconds": 1,
        "ui_scale": None,  # None = auto (DPI-based); else float 0.5–2.0 for manual scale
        "discreet_mode": False,  # quieter capture chrome (incognito)
        "transcript_columns_visible": [True, True, True, True],  # [Notes, Transcript, Summary, Ask AI]
        "openai_model_summary": FALLBACK_MODEL,
        "openai_model_ask": FALLBACK_MODEL,
        "openai_model_export": FALLBACK_MODEL,
        "openai_model_summary_explicit": False,
        "openai_model_ask_explicit": False,
        "openai_model_export_explicit": False,
    }
    if not SETTINGS_FILE.exists():
        return out
    try:
        with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            out["audio_mode"] = data.get("audio_mode", out["audio_mode"])
            out["meeting_mic_device"] = data.get("meeting_mic_device")
            out["loopback_device_index"] = data.get("loopback_device_index")
            out["transcription_model"] = data.get("transcription_model", model) or model
            # chunk_duration_sec / mic_chunking_mode / use_silence_chunking / min_chunk_sec /
            # max_chunk_sec / silence_duration_sec are now in dev_config; ignore old keys.
            # Older files also carry RMS-gate and calibration keys (min_rms_transcribe,
            # agc_*, audio_device_profiles, ...). Speech detection replaced them; they are ignored.
            if "input_sensitivity" in data and isinstance(data["input_sensitivity"], (int, float)):
                out["input_sensitivity"] = max(0.5, min(3.0, float(data["input_sensitivity"])))
            if "auto_generate_export_name" in data:
                out["auto_generate_export_name"] = bool(data["auto_generate_export_name"])
            if "export_prepend_meeting_date" in data:
                out["export_prepend_meeting_date"] = bool(data["export_prepend_meeting_date"])
            elif "export_prepend_date" in data:
                # Backward compatibility with older settings key.
                out["export_prepend_meeting_date"] = bool(data["export_prepend_date"])
            if "auto_generate_summary_when_stopping" in data:
                out["auto_generate_summary_when_stopping"] = bool(data["auto_generate_summary_when_stopping"])
            if "auto_save_delay_seconds" in data and isinstance(data["auto_save_delay_seconds"], (int, float)):
                out["auto_save_delay_seconds"] = max(1, min(30, int(float(data["auto_save_delay_seconds"]))))
            if "ui_scale" in data:
                v = data["ui_scale"]
                if v is None:
                    out["ui_scale"] = None
                elif isinstance(v, (int, float)):
                    out["ui_scale"] = max(0.5, min(2.0, float(v)))
            if "discreet_mode" in data:
                out["discreet_mode"] = bool(data["discreet_mode"])
            if "transcript_columns_visible" in data and isinstance(data["transcript_columns_visible"], list) and len(data["transcript_columns_visible"]) >= 4:
                out["transcript_columns_visible"] = [bool(data["transcript_columns_visible"][i]) for i in range(4)]
            for key in ("openai_model_summary", "openai_model_ask", "openai_model_export"):
                if key in data and isinstance(data[key], str) and data[key].strip():
                    out[key] = data[key].strip()
            for key in (
                "openai_model_summary_explicit",
                "openai_model_ask_explicit",
                "openai_model_export_explicit",
            ):
                if key in data:
                    out[key] = bool(data[key])
    except Exception:
        pass
    return out


def save_settings(settings):
    """Write settings to JSON."""
    try:
        SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
            json.dump(settings, f, indent=2)
    except Exception:
        pass
