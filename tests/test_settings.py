"""Settings files written before speech detection still load, and shed the keys it replaced."""
import json
from pathlib import Path

from app import settings
from app.audio_leveler import build_leveler_config

OLD_FILE = Path(__file__).resolve().parent / "fixtures" / "settings_with_rms_gate.json"
REMOVED = (
    "min_rms_transcribe", "audio_auto_level", "agc_target_rms", "agc_max_boost_db", "audio_expander_enabled",
    "adaptive_audio_gating", "audio_hangover_blocks", "audio_gate_hangover_chunks", "audio_device_profiles",
)


def test_old_settings_file_loads_and_keeps_what_still_applies(monkeypatch):
    monkeypatch.setattr(settings, "SETTINGS_FILE", OLD_FILE)
    loaded = settings.load_settings()
    assert loaded["input_sensitivity"] == 1.0
    assert loaded["audio_mode"] == "meeting"
    assert loaded["transcript_columns_visible"] == [True, True, True, False]
    assert not set(REMOVED) & set(loaded)
    assert build_leveler_config(loaded).input_sensitivity == 1.0


def test_saving_after_loading_an_old_file_drops_the_removed_keys(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "SETTINGS_FILE", OLD_FILE)
    loaded = settings.load_settings()
    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "settings.json")
    settings.save_settings(loaded)
    saved = json.loads((tmp_path / "settings.json").read_text(encoding="utf-8"))
    assert not set(REMOVED) & set(saved)
    assert saved["input_sensitivity"] == 1.0
