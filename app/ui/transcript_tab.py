"""Transcript tab: the meeting on screen. Loads a meeting into the boxes and saves edits back."""
from datetime import date
from tkinter import messagebox

import customtkinter as ctk

from ..ai_summary import generate_export_name
from ..api_key_storage import get_openai_api_key
from ..discreet_mode import is_discreet
from ..export_markdown import safe_file_name
from ..meetings_storage import ensure_meeting_has_ai_chat_messages, normalize_meeting_date, update_meeting_fields
from ..openai_models import resolve_model
from ..recording_route import (
    action_transcript,
    must_flush_widget_before_leave,
    show_recording_border,
    tail_after_clear,
    tail_after_show,
)
from .ask_ai import AskAI
from .export_row import ExportRow
from .find_dialog import open_find_dialog
from .summary import Summary
from .theme import UI_PAD, UI_PAD_LG, box_text, format_iso_date, run_in_background, secondary_button, set_box_text

RECORDING_BORDER = "#d66"


class TranscriptTab:
    def __init__(self, app, tab):
        self.app = app
        self.loading = False  # a meeting is being put in the boxes, so changes are not edits
        self._save_after_id = None
        self._following = True  # keep the newest transcript text in view
        self._log_size = None

        self._build_name_row(tab)
        toggles = ctk.CTkFrame(tab, fg_color="transparent")
        toggles.pack(fill="x", padx=UI_PAD_LG, pady=(UI_PAD, 4))
        self.columns_frame = ctk.CTkFrame(tab, fg_color="transparent")
        self.columns_frame.pack(fill="both", expand=True, padx=UI_PAD_LG - 8)
        self.columns = []
        self._build_notes_column()
        self._build_transcript_column()
        app.summary = Summary(app, *self._add_column("AI Summary"))
        app.ask_ai = AskAI(app, *self._add_column("Ask AI"))
        self._build_column_toggles(toggles)
        ExportRow(app, tab)

        self.name_var.trace_add("write", self._on_name_changed)
        for box in (self.notes, self.log, app.summary.box):
            box.bind("<KeyRelease>", self._on_text_edited)
            box.bind("<Control-f>", lambda _e, box=box: open_find_dialog(app.root, box))

    # ----- Building -----

    def _build_name_row(self, tab):
        app = self.app
        row = ctk.CTkFrame(tab, fg_color="transparent")
        row.pack(fill="x", padx=UI_PAD_LG, pady=(UI_PAD, 0))
        line = ctk.CTkFrame(row, fg_color="transparent")
        line.pack(anchor="w")
        ctk.CTkLabel(line, text="Meeting name:").pack(side="left", padx=(0, 4), pady=4)
        self.name_var = ctk.StringVar(value="New Meeting")
        ctk.CTkEntry(line, textvariable=self.name_var, width=280, height=28, placeholder_text="e.g. Team standup").pack(side="left", padx=4, pady=4)
        self.generate_name_btn = secondary_button(line, text="Generate name", width=100, height=28, command=self._generate_name, state="disabled")
        self.generate_name_btn.pack(side="left", padx=4, pady=4)
        ctk.CTkLabel(line, text="Meeting date:").pack(side="left", padx=(12, 4), pady=4)
        self.date_var = ctk.StringVar(value=date.today().isoformat())
        date_entry = ctk.CTkEntry(line, textvariable=self.date_var, width=120, height=28, placeholder_text="YYYY-MM-DD")
        date_entry.pack(side="left", padx=4, pady=4)
        date_entry.bind("<FocusOut>", self._on_date_entered)
        date_entry.bind("<Return>", self._on_date_entered)
        secondary_button(line, text="Today", width=64, height=28, command=self._set_date_today).pack(side="left", padx=4, pady=4)
        self.dates_var = ctk.StringVar()
        ctk.CTkLabel(row, textvariable=self.dates_var, font=app.tiny_font, text_color="gray", anchor="w").pack(anchor="w", pady=(0, 4))

    def _add_column(self, title):
        """Return (column, header, line below the header). The content goes into the column after them."""
        column = ctk.CTkFrame(self.columns_frame, width=1, height=1, fg_color="transparent")
        column.pack_propagate(False)  # equal widths, whatever is inside
        self.columns.append(column)
        header = ctk.CTkFrame(column, fg_color="transparent")
        header.pack(fill="x")
        ctk.CTkLabel(header, text=title, font=self.app.header_font, anchor="w").pack(side="left")
        sub = ctk.CTkFrame(column, height=28, fg_color="transparent")
        sub.pack_propagate(False)  # same height everywhere, so the text boxes line up
        sub.pack(fill="x", pady=(0, 8))
        return column, header, sub

    def _build_notes_column(self):
        app = self.app
        column, header, sub = self._add_column("Manual Notes")
        secondary_button(header, text="Clear", width=50, height=28, command=self._clear_notes).pack(side="right", pady=4)
        ctk.CTkLabel(sub, text="Notes will be included in the AI summary.", font=app.tiny_font, text_color="gray", anchor="w").pack(side="left")
        self.notes = ctk.CTkTextbox(column, wrap="word", font=app.mono_font, border_spacing=UI_PAD)
        self.notes.pack(fill="both", expand=True, pady=(0, UI_PAD))

    def _build_transcript_column(self):
        app = self.app
        column, header, sub = self._add_column("Transcript")
        secondary_button(header, text="Copy", width=50, height=28, command=self._copy_transcript).pack(side="left", padx=(UI_PAD, 0), pady=4)
        secondary_button(header, text="Clear", width=50, height=28, command=self._clear_transcript).pack(side="right", pady=4)
        ctk.CTkLabel(sub, text="Transcript will be included in the AI summary.", font=app.tiny_font, text_color="gray", anchor="w").pack(side="left")
        self.log = ctk.CTkTextbox(column, wrap="word", font=app.mono_font, border_spacing=UI_PAD, border_color=RECORDING_BORDER)
        self.log.pack(fill="both", expand=True, pady=(0, UI_PAD))

    def _build_column_toggles(self, row):
        """Switches to show or hide each column."""
        self.column_vars = [ctk.BooleanVar(value=shown) for shown in self.app.settings["transcript_columns_visible"]]
        for label, var in zip(["Notes", "Transcript", "Summary", "Ask AI"], self.column_vars):
            ctk.CTkSwitch(row, text=label, variable=var, command=lambda var=var: self._on_column_toggle(var)).pack(side="left", padx=(0, UI_PAD_LG), pady=2)
        self._show_columns()

    def _show_columns(self):
        for column in self.columns:
            column.pack_forget()
        for column, var in zip(self.columns, self.column_vars):
            if var.get():
                column.pack(side="left", fill="both", expand=True, padx=8)

    def _on_column_toggle(self, var):
        shown = [v.get() for v in self.column_vars]
        if not any(shown):
            var.set(True)  # keep at least one
            return
        self.app.update_settings(transcript_columns_visible=shown)
        self._show_columns()

    # ----- Loading and saving -----

    def load(self, meeting):
        """Put a meeting on screen."""
        app = self.app
        recording = app.recording
        leaving_id = app.current_meeting_id
        # Commit the box we're leaving before swapping it. Same-meeting reloads (delete
        # of another row) still commit so the recording transcript is not rewound.
        if leaving_id and (
            leaving_id != meeting["id"]
            or must_flush_widget_before_leave(recording_meeting_id=recording.meeting_id, leaving_meeting_id=leaving_id)
        ):
            self._sync()
        self.loading = True
        try:
            app.current_meeting_id = meeting["id"]
            self.name_var.set(meeting.get("meeting_name") or "New Meeting")
            self.date_var.set(normalize_meeting_date(meeting.get("meeting_date"), fallback=meeting.get("created_at")))
            self._show_dates(meeting)
            set_box_text(self.notes, meeting.get("manual_notes") or "")
            transcript = meeting.get("transcript") or ""
            set_box_text(self.log, transcript)
            recording.tail = tail_after_show(
                recording_meeting_id=recording.meeting_id, shown_transcript=transcript, recording_tail=recording.tail
            )
            if meeting["id"] == recording.meeting_id:
                self.follow()
            set_box_text(app.summary.box, meeting.get("ai_summary") or "")
            ensure_meeting_has_ai_chat_messages(meeting)
            app.ask_ai.show_messages()
            self.refresh_buttons()
            self.refresh_border()
            app.summary.refresh_border()
        finally:
            self.loading = False

    def _sync(self):
        """Copy the boxes to the meeting on screen, and save if anything changed."""
        meeting = self.app.meeting(self.app.current_meeting_id)
        if meeting is None:
            return
        shown = {
            "meeting_name": self.name_var.get().strip() or "New Meeting",
            "meeting_date": normalize_meeting_date(self.date_var.get(), fallback=meeting.get("created_at")),
            "manual_notes": box_text(self.notes),
            "transcript": self.log_text(),
            "ai_summary": box_text(self.app.summary.box),
        }
        if any(meeting.get(field) != value for field, value in shown.items()):
            update_meeting_fields(meeting, **shown)
            self.app.save_meetings()

    def commit(self):
        """Save the meeting on screen now."""
        if self._save_after_id is not None:
            self.app.root.after_cancel(self._save_after_id)
            self._save_after_id = None
        self._sync()
        self._show_dates(self.app.meeting(self.app.current_meeting_id))
        self.app.sidebar.refresh()

    def schedule_save(self):
        """Save once there have been no changes for a while."""
        if self.loading:
            return
        if self._save_after_id is not None:
            self.app.root.after_cancel(self._save_after_id)
        self._save_after_id = self.app.root.after(self.app.settings["auto_save_delay_seconds"] * 1000, self.commit)

    def _show_dates(self, meeting):
        if meeting is None:
            return
        parts = [("Meeting date", "meeting_date"), ("Created", "created_at"), ("Updated", "updated_at")]
        self.dates_var.set("  ·  ".join(f"{label}: {format_iso_date(meeting[key])}" for label, key in parts if meeting.get(key)))

    # ----- Edits -----

    def _on_name_changed(self, *_):
        self.schedule_save()
        self.app.header.refresh_status()

    def _on_text_edited(self, _event=None):
        self.schedule_save()
        self.refresh_buttons()

    def refresh_buttons(self):
        """Buttons that only work when there is text to work with."""
        self.generate_name_btn.configure(state="normal" if box_text(self.app.summary.box) else "disabled")
        self.app.ask_ai.refresh_send_button()

    def _set_date_today(self):
        self.date_var.set(date.today().isoformat())
        self.schedule_save()

    def _on_date_entered(self, _event=None):
        self.date_var.set(normalize_meeting_date(self.date_var.get()))
        self.commit()
        return "break"

    def _clear_notes(self):
        if messagebox.askyesno("Clear manual notes", "Clear all manual notes? This cannot be undone.", parent=self.app.root):
            self.notes.delete("1.0", "end")
            self._on_text_edited()

    # ----- Transcript box -----

    def log_text(self):
        """The transcript on screen, without the newline Tk always adds."""
        return self.log.get("1.0", "end-1c")

    def text_of(self, meeting_id):
        """Transcript for summary, export, copy, or Ask AI."""
        meeting = self.app.meeting(meeting_id) or {}
        return action_transcript(
            subject_meeting_id=meeting_id,
            shown_meeting_id=self.app.current_meeting_id,
            widget_text=self.log_text(),
            stored_text=meeting.get("transcript") or "",
        ).strip()

    def follow(self):
        """Show the end of the transcript, and keep showing it as new text arrives."""
        self.log.see("end")
        self._following = True
        self._log_size = None

    def append(self, text):
        """Add recorded text. The box scrolls along unless the user has scrolled up."""
        size = (self.log.winfo_width(), self.log.winfo_height())
        if self._log_size in (None, size):  # a resize can hide the last line without any scrolling
            self._following = self.log.dlineinfo("end-1c") is not None
        self._log_size = size
        self.log.insert("end", text)
        if self._following:
            self.log.see("end")

    def refresh_border(self):
        """Red outline only when the box on screen is the meeting being recorded."""
        recording = self.app.recording
        show = show_recording_border(
            running=recording.running,
            discreet=is_discreet(self.app.settings),
            recording_meeting_id=recording.meeting_id,
            shown_meeting_id=self.app.current_meeting_id,
        )
        self.log.configure(border_width=2 if show else 0)

    def _copy_transcript(self):
        text = self.text_of(self.app.current_meeting_id)
        if text:
            self.app.copy_to_clipboard(text)

    def _clear_transcript(self):
        if not messagebox.askyesno("Clear transcript", "Clear the entire transcript? This cannot be undone.", parent=self.app.root):
            return
        recording = self.app.recording
        shown_id = self.app.current_meeting_id
        self.log.delete("1.0", "end")
        tail = tail_after_clear(
            shown_meeting_id=shown_id, recording_meeting_id=recording.meeting_id, recording_tail=recording.tail
        )
        recording.tail = tail
        if recording.meeting_id == shown_id:
            recording.set_stored_transcript("", tail)
        self._on_text_edited()

    # ----- Generate name -----

    def _generate_name(self):
        api_key = get_openai_api_key()
        if not api_key:
            messagebox.showerror("API key required", "Add your OpenAI API key in Settings.", parent=self.app.root)
            return
        summary = box_text(self.app.summary.box)
        if not summary:
            return
        meeting_id = self.app.current_meeting_id
        self.generate_name_btn.configure(state="disabled")

        def work():
            return generate_export_name(api_key, summary[:250], model=resolve_model(self.app.settings, "export"))

        def done(result):
            ok, name = result
            self.refresh_buttons()
            if not ok:
                messagebox.showerror("Generate name failed", name, parent=self.app.root)
            elif name:
                self.apply_name(meeting_id, safe_file_name(name) or name)

        run_in_background(self.app.root, work, done)

    def apply_name(self, meeting_id, name):
        """Name the meeting that asked for it, which may not be on screen any more."""
        if meeting_id == self.app.current_meeting_id:
            self.name_var.set(name)
            return
        meeting = self.app.meeting(meeting_id)
        if meeting is not None:
            update_meeting_fields(meeting, meeting_name=name)
            self.app.save_meetings()
            self.app.sidebar.refresh()
