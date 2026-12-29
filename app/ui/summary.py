"""AI Summary column."""
from tkinter import messagebox

import customtkinter as ctk

from ..ai_summary import generate_ai_summary
from ..api_key_storage import get_openai_api_key
from ..meetings_storage import update_meeting_fields
from ..openai_models import resolve_model
from ..prompts import load_prompts
from .theme import UI_PAD, box_text, run_in_background, set_box_text, small_checkbox

GENERATING_BORDER = "#6ad"
NO_PROMPTS = "(No prompts — add in AI Prompts tab)"


class Summary:
    def __init__(self, app, column, header, sub):
        self.app = app
        self._generating_for = None  # id of the meeting being summarized

        self.prompt_var = ctk.StringVar()
        self.prompt_menu = ctk.CTkOptionMenu(header, variable=self.prompt_var)
        self.refresh_prompts()
        self.generate_btn = ctk.CTkButton(header, text="\u27f3", font=ctk.CTkFont(size=14), width=40, height=28, command=self.generate)
        self.generate_btn.pack(side="right", pady=4)
        self.prompt_menu.pack(side="left", fill="x", expand=True, padx=(UI_PAD, 4), pady=4)  # last, so it is what shrinks

        self.auto_var = ctk.BooleanVar(value=app.settings["auto_generate_summary_when_stopping"])
        small_checkbox(
            sub, text="Auto-generate after recording", variable=self.auto_var,
            command=lambda: app.update_settings(auto_generate_summary_when_stopping=self.auto_var.get()),
        ).pack(side="left")

        self.box = ctk.CTkTextbox(column, wrap="word", font=app.mono_font, border_spacing=UI_PAD, border_color=GENERATING_BORDER)
        self.box.pack(fill="both", expand=True, pady=(0, UI_PAD))

    def refresh_prompts(self):
        """Show the prompts from the AI Prompts tab in the menu."""
        names = [p.get("name", "Unnamed") for p in load_prompts()] or [NO_PROMPTS]
        self.prompt_menu.configure(values=names)
        if self.prompt_var.get() not in names:
            self.prompt_var.set(names[0])

    def refresh_border(self):
        """Blue outline only on the meeting whose summary is being generated."""
        show = self._generating_for is not None and self._generating_for == self.app.current_meeting_id
        self.box.configure(border_width=2 if show else 0)

    def generate(self, meeting_id=None):
        """Summarize a meeting, by default the one on screen."""
        app = self.app
        api_key = get_openai_api_key()
        if not api_key:
            messagebox.showerror("API key required", "Add your OpenAI API key in Settings.", parent=app.root)
            return
        prompts = load_prompts()
        if not prompts:
            messagebox.showinfo("No prompts", "Create at least one prompt in the 'AI Prompts' tab first.", parent=app.root)
            return
        prompt = next((p for p in prompts if p.get("name") == self.prompt_var.get()), None)
        if prompt is None:
            messagebox.showwarning("Select a prompt", "Choose a prompt template from the dropdown.", parent=app.root)
            return
        meeting_id = meeting_id or app.current_meeting_id
        transcript = app.transcript.text_of(meeting_id)
        if not transcript:
            messagebox.showwarning("Empty transcript", "Transcript is empty. Record or paste some text first.", parent=app.root)
            return
        if meeting_id == app.current_meeting_id:
            notes = box_text(app.transcript.notes)
        else:
            notes = (app.meeting(meeting_id).get("manual_notes") or "").strip()
        self._generating_for = meeting_id
        self.generate_btn.configure(state="disabled")
        self.refresh_border()

        def work():
            return generate_ai_summary(
                api_key, prompt["prompt"], transcript, manual_notes=notes, model=resolve_model(app.settings, "summary")
            )

        def done(result):
            ok, out = result
            self._generating_for = None
            self.refresh_border()
            self.generate_btn.configure(state="normal")
            if not ok:
                messagebox.showerror("AI Summary failed", out, parent=app.root)
                return
            meeting = app.meeting(meeting_id)
            if meeting is None:
                return  # deleted in the meantime
            update_meeting_fields(meeting, ai_summary=out)
            app.save_meetings()
            if meeting_id == app.current_meeting_id:
                set_box_text(self.box, out)
                app.transcript.refresh_buttons()
            app.sidebar.refresh()

        run_in_background(app.root, work, done)
