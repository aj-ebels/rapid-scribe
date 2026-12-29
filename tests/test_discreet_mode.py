"""Incognito mode and the status line."""
from app.discreet_mode import STATUS_INSTALL_MODEL, is_discreet, status_text
from app.settings import load_settings


def test_is_discreet_defaults_false():
    assert is_discreet(None) is False
    assert is_discreet({}) is False
    assert is_discreet({"discreet_mode": False}) is False
    assert is_discreet({"discreet_mode": True}) is True


def _status(**changes):
    state = dict(discreet=False, running=False, stopping=False, stopped=False, model_installed=True, capturing="Recording… (Standup)")
    return status_text(**{**state, **changes})


def test_status_line():
    assert _status() == "Ready to record & transcribe"
    assert _status(model_installed=False) == STATUS_INSTALL_MODEL
    assert _status(running=True) == "Recording… (Standup)"
    assert _status(stopping=True) == "Stopping..."
    assert _status(stopped=True) == "Stopped"


def test_status_line_is_bland_in_incognito():
    assert _status(discreet=True) == "Ready"
    assert _status(discreet=True, running=True) == "On"
    assert _status(discreet=True, stopping=True) == "Stopping..."
    assert _status(discreet=True, stopped=True) == "Stopped"


def test_load_settings_includes_discreet_mode_default(tmp_path, monkeypatch):
    monkeypatch.setattr("app.settings.SETTINGS_FILE", tmp_path / "settings.json")
    assert load_settings()["discreet_mode"] is False
