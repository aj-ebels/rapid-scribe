"""Meetings list on the left: select, add and delete."""
from tkinter import messagebox

import customtkinter as ctk

from ..meetings_storage import create_meeting, delete_meeting_by_id, ensure_at_least_one_meeting
from ..recording_route import deletion_stops_recording
from .theme import COLORS, UI_PAD, danger_button, format_iso_date, secondary_button

WIDTH = 260
COLLAPSED_WIDTH = 40


class Sidebar:
    def __init__(self, app, parent):
        self.app = app
        self.collapsed = False
        self.rows = {}  # meeting id -> its widgets, and what they show now

        self.frame = ctk.CTkFrame(parent, width=WIDTH, fg_color=COLORS["sidebar"])
        self.frame.grid(row=0, column=0, sticky="nswe", padx=(0, UI_PAD))
        self.frame.pack_propagate(False)
        self.header = ctk.CTkFrame(self.frame, fg_color="transparent")
        ctk.CTkLabel(self.header, text="Meetings", font=app.header_font).pack(side="left")
        secondary_button(self.header, text="\u00AB", width=28, height=28, corner_radius=6, command=self._toggle).pack(side="right")
        self.scroll = ctk.CTkScrollableFrame(self.frame, fg_color="transparent", corner_radius=0)
        self.scroll.grid_columnconfigure(0, weight=1)
        self.new_btn = ctk.CTkButton(self.frame, text="New Meeting", height=32, command=self.new_meeting)
        self.expand_btn = secondary_button(self.frame, text="\u00BB", width=32, height=32, corner_radius=6, command=self._toggle)
        self._show()

    def _show(self):
        for widget in self.frame.pack_slaves():
            widget.pack_forget()
        if self.collapsed:
            self.frame.configure(width=COLLAPSED_WIDTH)
            self.expand_btn.pack(fill="x", padx=4, pady=UI_PAD)
            return
        self.frame.configure(width=WIDTH)
        self.header.pack(fill="x", padx=UI_PAD, pady=(UI_PAD, 4))
        self.scroll.pack(fill="both", expand=True, padx=(UI_PAD, 4), pady=(0, UI_PAD))
        self.new_btn.pack(fill="x", padx=UI_PAD, pady=(0, UI_PAD))

    def _toggle(self):
        self.collapsed = not self.collapsed
        self._show()

    # ----- List -----

    def refresh(self):
        """Make the list match app.meetings. Only what changed is touched."""
        meetings = self.app.meetings
        for meeting_id in self.rows.keys() - {m["id"] for m in meetings}:
            self.rows.pop(meeting_id)["frame"].destroy()
        for position, meeting in enumerate(meetings):
            if meeting["id"] not in self.rows:
                self.rows[meeting["id"]] = self._add_row(meeting["id"])
            row = self.rows[meeting["id"]]
            text = self._row_text(meeting)
            if row["text"] != text:
                row["text"] = text
                row["name_label"].configure(text=text[0])
                row["date_label"].configure(text=text[1])
            if row["position"] != position:
                row["position"] = position
                row["frame"].grid(row=position, column=0, sticky="ew", pady=2)
        self._highlight_selected()

    def _row_text(self, meeting):
        """Name and date line of a row."""
        name = (meeting.get("meeting_name") or "New Meeting").strip()
        if len(name) > 28:
            name = name[:25] + "..."
        updated = format_iso_date(meeting.get("updated_at"))
        return name, f"Updated {updated}" if updated else ""

    def _add_row(self, meeting_id):
        # Without a height, rows start at CTkFrame's 200 px. Enough of them exceed X11's
        # 32767 px limit and crash the app on Linux before they shrink to fit.
        frame = ctk.CTkFrame(self.scroll, height=64, fg_color=COLORS["prompt_item_bg"], border_color=COLORS["primary_fg"], corner_radius=6, cursor="hand2")
        frame.grid_columnconfigure(0, weight=1)
        name_label = ctk.CTkLabel(frame, text="", anchor="w")
        name_label.grid(row=0, column=0, sticky="ew", padx=(UI_PAD, 4), pady=(4, 0))
        date_label = ctk.CTkLabel(frame, text="", font=self.app.tiny_font, anchor="w", text_color="gray")
        date_label.grid(row=1, column=0, sticky="ew", padx=(UI_PAD, 4), pady=(0, 4))
        danger_button(
            frame, text="\u2715", width=28, height=28, font=self.app.tiny_font, corner_radius=4,
            command=lambda: self.delete(meeting_id),
        ).grid(row=0, column=1, rowspan=2, padx=(0, 4), pady=4)
        for widget in (frame, name_label, date_label):
            widget.bind("<Button-1>", lambda _e: self.select(meeting_id))
        return {"frame": frame, "name_label": name_label, "date_label": date_label, "text": None, "position": None, "selected": False}

    def _highlight_selected(self):
        for meeting_id, row in self.rows.items():
            selected = meeting_id == self.app.current_meeting_id
            if row["selected"] != selected:
                row["selected"] = selected
                row["frame"].configure(border_width=2 if selected else 0)

    # ----- Actions -----

    def select(self, meeting_id):
        if meeting_id == self.app.current_meeting_id:
            return
        self.app.transcript.commit()
        self.app.transcript.load(self.app.meeting(meeting_id))
        self._highlight_selected()

    def new_meeting(self):
        self.app.transcript.commit()
        meeting = create_meeting()
        self.app.meetings.insert(0, meeting)
        self.app.save_meetings()
        self.app.transcript.load(meeting)
        self.refresh()

    def delete(self, meeting_id):
        app = self.app
        if not messagebox.askyesno("Delete meeting", "Delete this meeting? This cannot be undone.", parent=app.root):
            return
        if app.recording.running and deletion_stops_recording(app.recording.meeting_id, meeting_id):
            app.recording.stop()
        app.transcript.commit()
        delete_meeting_by_id(app.meetings, meeting_id)
        ensure_at_least_one_meeting(app.meetings)
        app.save_meetings()
        app.transcript.load(app.meetings[0])
        self.refresh()
