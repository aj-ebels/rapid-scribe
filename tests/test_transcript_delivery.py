"""New text goes to the meeting being recorded, not to whichever one is on screen."""
from fakes import FakeApp


def _app(shown="B", box="Notes"):
    app = FakeApp([{"id": "A", "transcript": "Hello"}, {"id": "B", "transcript": "Notes"}], shown=shown, box_text=box)
    app.recording.meeting_id = "A"
    app.recording.tail = "o"
    return app


def test_incoming_text_is_stored_on_the_recording_meeting_while_another_is_shown():
    app = _app()
    app.recording.deliver([("away", 0.2)])
    assert app.transcript.log_text() == "Notes"
    assert app.saved == [{"A": "Hello away", "B": "Notes"}]


def test_summary_copy_and_export_read_the_meeting_they_are_asked_for():
    app = _app(box="Notes, just edited")
    assert app.transcript.text_of("B") == "Notes, just edited"  # on screen: the box
    assert app.transcript.text_of("A") == "Hello"  # elsewhere: what was saved


def test_text_appears_at_once_when_the_recording_meeting_is_shown():
    app = _app(shown="A", box="Hello")
    app.recording.deliver([("there", 0.2), ("again.", 0.2)])
    assert app.transcript.log_text() == "Hello there again."
    assert app.recording.tail == "."
    assert app.meeting("B")["transcript"] == "Notes"


def test_text_for_a_deleted_recording_meeting_is_dropped():
    app = _app()
    app.recording.meeting_id = "gone"
    app.recording.deliver([("orphan", 0.2)])
    assert app.transcript.log_text() == "Notes"
    assert [m["transcript"] for m in app.meetings] == ["Hello", "Notes"]


def test_new_text_does_not_scroll_when_the_user_has_scrolled_up():
    app = _app(shown="A")
    log = app.transcript.log
    log.at_bottom = False
    app.recording.deliver([("one", 0.2)])
    assert log.seen == []
    log.at_bottom = True
    app.recording.deliver([("two", 0.2)])
    assert log.seen == ["end"]
    log.width, log.at_bottom = 50, False  # a resize pushed the last line out of view
    app.recording.deliver([("three", 0.2)])
    assert log.seen == ["end", "end"]
