"""Export and Copy to Clipboard, below the transcript columns."""
from tkinter import filedialog, messagebox

import customtkinter as ctk

from ..export_markdown import build_clipboard_markdown, build_export_body, safe_file_name
from ..meetings_storage import normalize_meeting_date
from .theme import UI_PAD, UI_PAD_LG, box_text, secondary_button, small_checkbox


class ExportRow:
    def __init__(self, app, tab):
        self.app = app
        self._copied_after_id = None
        row = ctk.CTkFrame(tab, fg_color="transparent")
        row.pack(fill="x", pady=(UI_PAD, UI_PAD_LG), padx=UI_PAD_LG)
        self.prepend_date_var = ctk.BooleanVar(value=app.settings["export_prepend_meeting_date"])
        small_checkbox(
            row, text="Prepend meeting date to export file name", variable=self.prepend_date_var,
            command=lambda: app.update_settings(export_prepend_meeting_date=self.prepend_date_var.get()),
        ).pack(side="left", padx=8, pady=4)
        secondary_button(row, text="Export", width=64, height=28, command=self._export).pack(side="left", pady=4)
        self.copy_btn = secondary_button(row, text="Copy to Clipboard", width=148, height=28, command=self._copy)
        self.copy_btn.pack(side="left", padx=(8, 0), pady=4)

    def _content(self):
        """Summary, notes and transcript of the meeting on screen."""
        return {
            "summary": box_text(self.app.summary.box),
            "manual_notes": box_text(self.app.transcript.notes),
            "transcript": self.app.transcript.text_of(self.app.current_meeting_id),
        }

    def _meeting_date(self):
        meeting = self.app.meeting(self.app.current_meeting_id) or {}
        return normalize_meeting_date(self.app.transcript.date_var.get(), fallback=meeting.get("created_at"))

    def _export(self):
        body = build_export_body(**self._content())
        if not body:
            messagebox.showwarning("Nothing to export", "Add an AI summary, transcript, and/or manual notes first.", parent=self.app.root)
            return
        name = safe_file_name(self.app.transcript.name_var.get()) or "export"
        if self.prepend_date_var.get():
            name = f"{self._meeting_date()} {name}"
        path = filedialog.asksaveasfilename(
            parent=self.app.root, defaultextension=".md", filetypes=[("Markdown", "*.md"), ("All files", "*.*")], initialfile=f"{name}.md"
        )
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(body)
        except Exception as e:
            messagebox.showerror("Export failed", str(e), parent=self.app.root)

    def _copy(self):
        text = build_clipboard_markdown(
            meeting_name=self.app.transcript.name_var.get(),
            meeting_date=self._meeting_date(),
            prepend_date=self.prepend_date_var.get(),
            **self._content(),
        )
        if not text:
            messagebox.showwarning("Nothing to copy", "Add an AI summary, transcript, and/or manual notes first.", parent=self.app.root)
            return
        if not self.app.copy_to_clipboard(text):
            return
        self.copy_btn.configure(text="Copied")
        if self._copied_after_id is not None:
            self.app.root.after_cancel(self._copied_after_id)
        self._copied_after_id = self.app.root.after(1200, lambda: self.copy_btn.configure(text="Copy to Clipboard"))
