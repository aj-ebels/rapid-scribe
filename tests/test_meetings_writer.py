"""Saving meetings: one writer thread, and the newest snapshot always wins."""
import threading

from app import meetings_storage
from app.meetings_storage import MeetingsWriter


def test_writer_skips_older_snapshots_and_writes_the_last_one_before_closing(monkeypatch):
    written, busy, go = [], threading.Event(), threading.Event()

    def save(meetings):
        busy.set()
        go.wait(5)
        written.append(meetings)

    monkeypatch.setattr(meetings_storage, "save_meetings", save)
    writer = MeetingsWriter()
    writer.save(["first"])
    assert busy.wait(5)  # the rest is queued while this one is being written
    for name in ("old", "newer", "newest"):
        writer.save([name])
    go.set()
    writer.close()
    assert written == [["first"], ["newest"]]


def test_writer_keeps_going_after_a_failed_save(monkeypatch):
    calls, failed = [], threading.Event()

    def save(meetings):
        calls.append(meetings)
        if len(calls) == 1:
            failed.set()
            raise OSError("disk full")

    monkeypatch.setattr(meetings_storage, "save_meetings", save)
    monkeypatch.setattr(meetings_storage, "diag", lambda *a, **k: None)
    writer = MeetingsWriter()
    writer.save(["first"])
    assert failed.wait(5)
    writer.save(["second"])
    writer.close()
    assert calls[-1] == ["second"]


def test_later_edits_do_not_change_a_queued_save(monkeypatch):
    written, go = [], threading.Event()
    monkeypatch.setattr(meetings_storage, "save_meetings", lambda m: (go.wait(5), written.append(m)))
    writer = MeetingsWriter()
    meetings = [{"id": "A"}]
    writer.save(meetings)
    meetings[0]["id"] = "changed"
    go.set()
    writer.close()
    assert written == [[{"id": "A"}]]
