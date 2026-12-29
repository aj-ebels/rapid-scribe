"""The real window: every part is built and they work together. Needs a display."""
import json
import os
from types import SimpleNamespace

import pytest

if os.name != "nt" and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
    pytest.skip("no display", allow_module_level=True)

import customtkinter as ctk

from app import gui, meetings_storage, recording, settings
from app.ui import ai_models, model_tab, settings_tab, sidebar, theme


@pytest.fixture
def app(tmp_path, monkeypatch):
    path = tmp_path / "meetings.json"
    path.write_text(json.dumps({"meetings": [
        {"id": i, "meeting_name": f"Meeting {i}", "transcript": f"Text {i}", "updated_at": f"2026-01-0{day}", "created_at": "2026-01-01"}
        for i, day in (("A", 2), ("B", 1))
    ]}))
    monkeypatch.setattr(meetings_storage, "_get_meetings_path", lambda: path)
    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "settings.json")
    monkeypatch.setattr("app.prompts._get_user_prompts_path", lambda: tmp_path / "prompts.json")
    monkeypatch.setattr("app.openai_models.get_cache_path", lambda: tmp_path / "models.json")
    monkeypatch.setattr(settings_tab, "list_audio_devices", lambda: ([{"index": 3, "name": "Mic", "max_input_channels": 1}], None))
    monkeypatch.setattr(settings_tab, "list_loopback_devices", lambda: ([], None))
    for module in (settings_tab, ai_models):
        monkeypatch.setattr(module, "get_openai_api_key", lambda: "")
    for module in (gui, recording, model_tab):
        monkeypatch.setattr(module, "is_model_installed", lambda: True)
    monkeypatch.setattr(model_tab, "installed_model_size", lambda: "650 MB")
    monkeypatch.setattr(recording, "start_transcription_subprocess", lambda *_: SimpleNamespace(is_alive=lambda: True))
    monkeypatch.setattr(sidebar.messagebox, "askyesno", lambda *_a, **_k: True)
    root = ctk.CTk()
    window = gui.App(root, settings.load_settings())
    window.path = path
    yield window
    if window.root is not None:
        root.destroy()


def _saved(app):
    return json.loads(app.path.read_text())["meetings"]


def _close(app):
    app.close()
    app.root = None


def test_browsing_and_editing_meetings(app):
    assert app.transcript.log_text() == "Text A"
    app.sidebar.select("B")
    assert app.transcript.log_text() == "Text B"
    assert [m["id"] for m in app.meetings] == ["A", "B"]  # looking does not change the order
    app.transcript.name_var.set("Renamed")
    app.sidebar.select("A")
    assert [m["meeting_name"] for m in app.meetings] == ["Renamed", "Meeting A"]
    app.sidebar.new_meeting()
    app.transcript.notes.insert("end", "last edit")
    _close(app)
    assert [m["meeting_name"] for m in _saved(app)] == ["New Meeting", "Renamed", "Meeting A"]
    assert _saved(app)[0]["manual_notes"] == "last edit"


def test_deleting_the_last_meeting_leaves_an_empty_one(app):
    for meeting_id in ("A", "B"):
        app.sidebar.delete(meeting_id)
    assert [m["meeting_name"] for m in app.meetings] == ["New Meeting"]
    assert app.transcript.log_text() == "" and len(app.sidebar.rows) == 1


def test_recording_shows_in_the_header_and_on_its_own_meeting(app):
    app.recording.running, app.recording.meeting_id, app.recording.status = True, "A", "Recording…"
    app.header.refresh()
    app.transcript.refresh_border()
    assert app.header.status_var.get() == "Recording… (Meeting A)"
    assert app.transcript.log.cget("border_width") == 2
    app.transcript.name_var.set("Standup")
    app.sidebar.select("B")
    assert app.header.status_var.get() == "Recording… (Standup)"
    assert app.transcript.log.cget("border_width") == 0
    app.settings_tab.incognito_var.set(True)
    app.update_settings(discreet_mode=True)
    app.header.refresh()
    assert app.header.status_var.get() == "On"
    assert app.header.start_btn.cget("text") == "Stop"
    assert not app.header.level_bar.winfo_manager()


def test_button_uses_text_when_the_icons_cannot_be_loaded(app, monkeypatch):
    monkeypatch.setattr("app.ui.header.bundle_dir", lambda: app.path.parent)
    app.header._load_icons()
    app.header.refresh()
    assert app.header.start_btn.cget("text") == "Start"


def test_saved_device_is_selected_once_the_list_is_in(app):
    app.settings["meeting_mic_device"] = 3
    app.settings_tab._show_devices(app.settings_tab.mic_menu, "meeting_mic_device", [{"index": 3, "name": "Mic"}])
    assert app.settings_tab.mic_menu.get() == "3: Mic"
    app.settings_tab.mic_menu._dropdown_callback("System Default")
    assert settings.load_settings()["meeting_mic_device"] is None


def test_run_in_background_returns_to_the_ui_thread(app):
    import threading
    seen = []
    theme.run_in_background(app.root, threading.get_ident, lambda ident: (seen.append(ident != threading.get_ident()), app.root.quit()))
    app.root.after(5000, app.root.quit)
    app.root.mainloop()
    assert seen == [True]
