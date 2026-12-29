"""Stand-ins for the window, so recording and saving can be tested without a display."""
from types import SimpleNamespace

from app.meetings_storage import get_meeting_by_id, sort_meetings
from app.recording import Recording
from app.ui.transcript_tab import TranscriptTab


class FakeTextbox:
    """The parts of CTkTextbox that TranscriptTab uses for the transcript."""

    def __init__(self, text=""):
        self.text = text
        self.seen = []
        self.at_bottom = True
        self.width = 100

    def get(self, _start, end):
        return self.text if end == "end-1c" else self.text + "\n"

    def insert(self, _where, text):
        self.text += text

    def see(self, where):
        self.seen.append(where)

    def dlineinfo(self, _where):
        return (0, 0, 0, 0, 0) if self.at_bottom else None

    def winfo_width(self):
        return self.width

    winfo_height = winfo_width


class FakeVar:
    def __init__(self, value=""):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


class FakeHeader:
    def __init__(self):
        self.notices = []
        self.levels = []
        self.notice_label = SimpleNamespace(configure=lambda text: setattr(self, "label", text))

    def refresh(self):
        pass

    def show_notice(self, notice):
        self.notices.append(notice)

    def show_level(self, level):
        self.levels.append(level)


class FakeApp:
    def __init__(self, meetings, shown, box_text=""):
        self.meetings = meetings
        self.current_meeting_id = shown
        self.settings = {"discreet_mode": False}
        self.saved = []  # transcripts by meeting id, for every save
        self.header = FakeHeader()
        self.sidebar = SimpleNamespace(refresh=lambda: None)
        self.transcript = TranscriptTab.__new__(TranscriptTab)  # without building its widgets
        self.transcript.app = self
        self.transcript.log = FakeTextbox(box_text)
        self.transcript.name_var = FakeVar()
        self.transcript.commit = self.transcript.schedule_save = self.transcript.refresh_border = lambda: None
        self.transcript.follow()
        self.transcript.log.seen.clear()
        self.recording = Recording(self)

    def meeting(self, meeting_id):
        return get_meeting_by_id(self.meetings, meeting_id)

    def save_meetings(self):
        sort_meetings(self.meetings)
        self.saved.append({m["id"]: m.get("transcript") for m in self.meetings})
