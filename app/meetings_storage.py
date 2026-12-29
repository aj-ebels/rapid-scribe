"""
Meeting instances: local JSON storage for meeting name, notes, transcript, summary, timestamps.
Uses same app-data directory as settings/prompts when frozen; project root in dev.
"""
import copy
import json
import os
import queue
import threading
import uuid
from datetime import date, datetime, timezone

from .diagnostic import write as diag
from .paths import user_files_dir


def _get_meetings_path():
    return user_files_dir() / "meetings.json"


def _now_iso():
    return datetime.now(timezone.utc).isoformat()


def _today_iso_date():
    return date.today().isoformat()


def normalize_meeting_date(value, fallback=None):
    """Return YYYY-MM-DD when value looks like a date/timestamp; else fallback/today."""
    if isinstance(value, str):
        v = value.strip()
        if v:
            try:
                # Preferred format: YYYY-MM-DD
                return date.fromisoformat(v).isoformat()
            except Exception:
                pass
            try:
                # Legacy/alternate format: full ISO datetime
                return datetime.fromisoformat(v.replace("Z", "+00:00")).date().isoformat()
            except Exception:
                pass
    if isinstance(fallback, str) and fallback.strip():
        try:
            return datetime.fromisoformat(fallback.replace("Z", "+00:00")).date().isoformat()
        except Exception:
            pass
    return _today_iso_date()


def _set_aside_unreadable(path):
    """Rename an unreadable meetings file so the next save cannot overwrite it. Returns the new path.

    Raises if the rename fails: not starting is better than saving an empty list over the file.
    """
    backup = path.with_name(f"meetings.unreadable-{datetime.now():%Y%m%d-%H%M%S}.json")
    os.replace(path, backup)
    return backup


def load_meetings(on_unreadable=None):
    """Load meetings from JSON. Returns list of meeting dicts sorted by updated_at descending.

    A file that cannot be read is renamed, not overwritten; on_unreadable gets its new path.
    """
    path = _get_meetings_path()
    if not path.exists():
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        meetings = data.get("meetings") if isinstance(data, dict) else data
        if not isinstance(meetings, list):
            raise ValueError("no meetings list in file")
    except Exception as e:
        backup = _set_aside_unreadable(path)
        diag("meetings_file_unreadable", error=str(e), renamed_to=backup.name)
        if on_unreadable is not None:
            on_unreadable(backup)
        return []
    meetings = [m for m in meetings if isinstance(m, dict) and m.get("id")]
    for m in meetings:
        # Backfill meeting_date for older records; prefer created_at's calendar date.
        m["meeting_date"] = normalize_meeting_date(m.get("meeting_date"), fallback=m.get("created_at"))
    sort_meetings(meetings)
    return meetings


def sort_meetings(meetings):
    """Most recently updated first, in place."""
    meetings.sort(key=lambda m: m.get("updated_at") or m.get("created_at") or "", reverse=True)


def save_meetings(meetings):
    """Persist meetings list to JSON. Written to a temp file first, so an interrupted save keeps the old file."""
    path = _get_meetings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"meetings": meetings}, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class MeetingsWriter:
    """Saves meetings on its own thread, so typing does not wait for the disk."""

    def __init__(self):
        self._queue = queue.Queue()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def save(self, meetings):
        self._queue.put(copy.deepcopy(meetings))

    def close(self):
        """Finish what is queued."""
        self._queue.put(None)
        self._thread.join(timeout=5.0)

    def _run(self):
        """Write until None arrives. When several saves are waiting, only the newest is written."""
        stop = False
        while not stop:
            waiting = [self._queue.get()]
            while not self._queue.empty():
                waiting.append(self._queue.get())
            stop = None in waiting
            snapshots = [w for w in waiting if w is not None]
            if snapshots:
                try:
                    save_meetings(snapshots[-1])
                except Exception as e:
                    diag("meetings_save_failed", error=str(e))


def create_meeting(meeting_name="New Meeting"):
    """Create a new meeting dict (does not persist). Call save_meetings after appending."""
    now = _now_iso()
    return {
        "id": str(uuid.uuid4()),
        "meeting_name": meeting_name or "New Meeting",
        "meeting_date": _today_iso_date(),
        "manual_notes": "",
        "transcript": "",
        "ai_summary": "",
        "ai_chat_messages": [],
        "created_at": now,
        "updated_at": now,
    }


def ensure_meeting_has_ai_chat_messages(meeting):
    """Ensure meeting has ai_chat_messages list. Modifies in place."""
    if "ai_chat_messages" not in meeting or not isinstance(meeting["ai_chat_messages"], list):
        meeting["ai_chat_messages"] = []


def append_ai_chat_message(meeting, role, content):
    """Append a message to the meeting's single AI chat. role is 'user' or 'assistant'. Does not persist."""
    ensure_meeting_has_ai_chat_messages(meeting)
    meeting["ai_chat_messages"].append({"role": role, "content": (content or "").strip()})
    meeting["updated_at"] = _now_iso()
    return True


def clear_ai_chat_messages(meeting):
    """Clear all messages in the meeting's AI chat. Does not persist."""
    ensure_meeting_has_ai_chat_messages(meeting)
    meeting["ai_chat_messages"].clear()
    meeting["updated_at"] = _now_iso()
    return True


def get_meeting_by_id(meetings, meeting_id):
    """Return meeting dict by id or None."""
    for m in meetings:
        if m.get("id") == meeting_id:
            return m
    return None


def update_meeting_fields(meeting, **fields):
    """Update meeting dict in place; set updated_at. Does not persist."""
    for k, v in fields.items():
        if k in ("id", "created_at"):
            continue
        meeting[k] = v
    meeting["updated_at"] = _now_iso()


def delete_meeting_by_id(meetings, meeting_id):
    """Remove meeting by id from list. Returns True if removed. Call save_meetings after."""
    for i, m in enumerate(meetings):
        if m.get("id") == meeting_id:
            meetings.pop(i)
            return True
    return False


def ensure_at_least_one_meeting(meetings):
    """If list is empty, append one 'New Meeting' and return it. Otherwise return None."""
    if not meetings:
        m = create_meeting("New Meeting")
        meetings.append(m)
        return m
    return None
