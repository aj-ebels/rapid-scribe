"""An interrupted save or a damaged file must never cost the user their meetings."""
import json

import pytest

from app import meetings_storage as storage


@pytest.fixture
def path(monkeypatch, tmp_path):
    p = tmp_path / "meetings.json"
    monkeypatch.setattr(storage, "_get_meetings_path", lambda: p)
    return p


def test_interrupted_save_keeps_the_previous_file(path):
    storage.save_meetings([storage.create_meeting("Kept")])
    with pytest.raises(TypeError):
        storage.save_meetings([{"id": "x", "transcript": object()}])  # fails partway through writing
    assert [m["meeting_name"] for m in storage.load_meetings()] == ["Kept"]


@pytest.mark.parametrize("content", ['{"meetings": [{"id": "a", "transc', "", '{"other": 1}'])
def test_unreadable_file_is_set_aside_not_overwritten(path, content):
    path.write_text(content, encoding="utf-8")
    seen = []
    meetings = storage.load_meetings(on_unreadable=seen.append)
    storage.ensure_at_least_one_meeting(meetings)
    storage.save_meetings(meetings)  # what startup does next
    assert len(seen) == 1
    assert seen[0].read_text(encoding="utf-8") == content
    assert len(json.loads(path.read_text(encoding="utf-8"))["meetings"]) == 1


def test_bare_list_file_still_loads(path):
    path.write_text(json.dumps([storage.create_meeting("Old format")]), encoding="utf-8")
    assert [m["meeting_name"] for m in storage.load_meetings()] == ["Old format"]
