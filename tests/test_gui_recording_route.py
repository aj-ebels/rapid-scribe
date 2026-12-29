"""GUI delivery uses the recording-meeting route, not whichever box is on screen."""
import queue

from app import gui


class _Log:
    def __init__(self, text):
        self.text = text

    def get(self, _start, end):
        if end == "end-1c":
            return self.text
        return self.text + "\n"

    def insert(self, _where, text):
        self.text += text

    def see(self, _where):
        pass

    def dlineinfo(self, _where):
        return (0, 0, 0, 0, 0)

    def winfo_width(self):
        return 100

    winfo_height = winfo_width

    def delete(self, _start, _end):
        self.text = ""


def _meeting(mid, transcript, name):
    return {
        "id": mid,
        "meeting_name": name,
        "transcript": transcript,
        "manual_notes": "",
        "ai_summary": "",
        "updated_at": "2026-01-01T00:00:00+00:00",
        "created_at": "2026-01-01T00:00:00+00:00",
    }


def _app():
    app = type("App", (), {})()
    app.meetings = [_meeting("A", "Hello", "Meeting A"), _meeting("B", "Notes", "Meeting B")]
    app.recording_meeting_id = "A"
    app.current_meeting_id = "B"
    app.log = _Log("Notes")
    app._transcript_tail = "o"
    app._loading_meeting = False
    app._save_meetings_queue = queue.Queue()
    app._transcript_size = None
    app.running = True
    app.settings = {"discreet_mode": False}
    return app


def test_incoming_text_is_stored_on_the_recording_meeting_while_another_is_shown():
    app = _app()
    gui._deliver_transcript_items(app, [("away", 0.2)])
    assert app.meetings[0]["transcript"] == "Hello away"
    assert app.log.text == "Notes"
    assert "away" not in app.log.text
    saved = app._save_meetings_queue.get_nowait()
    by_id = {m["id"]: m["transcript"] for m in saved}
    assert by_id["A"] == "Hello away"
    assert by_id["B"] == "Notes"
    assert gui.show_recording_border(
        running=True,
        discreet=False,
        recording_meeting_id=app.recording_meeting_id,
        shown_meeting_id=app.current_meeting_id,
    ) is False


def test_summary_copy_and_export_helper_reads_the_meeting_it_is_asked_for():
    app = _app()
    app.meetings[0]["transcript"] = "Hello away"
    # Shown meeting B: copy/export/summary of B stay on the box.
    assert gui._text_for_meeting_action(app, "B") == "Notes"
    # Auto-summary of the recording meeting reads what was saved, not the box.
    assert gui._text_for_meeting_action(app, "A") == "Hello away"


def test_text_appears_at_once_when_the_recording_meeting_is_shown_again():
    app = _app()
    app.current_meeting_id = "A"
    app.log = _Log("Hello")
    gui._deliver_transcript_items(app, [("there", 0.2), ("again.", 0.2)])
    assert app.log.text == "Hello there again."
    assert app._transcript_tail == "."
    by_id = {m["id"]: m["transcript"] for m in app.meetings}
    assert by_id["B"] == "Notes"


def test_text_for_a_deleted_recording_meeting_is_dropped():
    app = _app()
    app.recording_meeting_id = "gone"
    gui._deliver_transcript_items(app, [("orphan", 0.2)])
    assert app.log.text == "Notes"
    assert [m["transcript"] for m in app.meetings] == ["Hello", "Notes"]


def test_new_text_does_not_scroll_when_the_user_has_scrolled_up():
    app = _app()
    app.current_meeting_id = "A"
    seen = []
    app.log.see = lambda where: seen.append(where)
    app.log.dlineinfo = lambda _where: None  # the last line is out of view
    gui._deliver_transcript_items(app, [("one", 0.2)])
    assert seen == []
    app.log.dlineinfo = lambda _where: (0, 0, 0, 0, 0)
    gui._deliver_transcript_items(app, [("two", 0.2)])
    assert seen == ["end"]
    app.log.winfo_width = lambda: 50  # a resize pushed the last line out of view
    app.log.dlineinfo = lambda _where: None
    gui._deliver_transcript_items(app, [("three", 0.2)])
    assert seen == ["end", "end"]
