"""Saving meetings: one writer thread, and the newest snapshot always wins."""
import queue
import threading

from app import gui


def _run_writer(monkeypatch, items, save):
    monkeypatch.setattr(gui, "save_meetings", save)
    monkeypatch.setattr(gui, "diag", lambda *a, **k: None)
    q = queue.Queue()
    for item in items:
        q.put(item)
    writer = threading.Thread(target=gui._meetings_writer, args=(q,), daemon=True)
    writer.start()
    return q, writer


def test_writer_skips_older_snapshots_and_writes_the_last_one_before_stopping(monkeypatch):
    written = []
    _q, writer = _run_writer(monkeypatch, [["old"], ["newer"], ["newest"], None], written.append)
    writer.join(timeout=5)
    assert not writer.is_alive()
    assert written == [["newest"]]


def test_writer_keeps_going_after_a_failed_save(monkeypatch):
    calls, failed = [], threading.Event()

    def save(meetings):
        calls.append(meetings)
        if len(calls) == 1:
            failed.set()
            raise OSError("disk full")

    q, writer = _run_writer(monkeypatch, [["first"]], save)
    assert failed.wait(5)
    q.put(["second"])
    q.put(None)
    writer.join(timeout=5)
    assert calls[-1] == ["second"]


def test_queued_snapshot_is_sorted_and_not_changed_by_later_edits():
    app = type("App", (), {})()
    app.meetings = [{"id": "A", "updated_at": "2026-01-01"}, {"id": "B", "updated_at": "2026-02-01"}]
    app._save_meetings_queue = queue.Queue()
    gui._queue_meetings_save(app)
    app.meetings[0]["id"] = "changed"
    assert [m["id"] for m in app._save_meetings_queue.get_nowait()] == ["B", "A"]
