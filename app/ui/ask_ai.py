"""Ask AI column: one chat per meeting."""
from tkinter import messagebox

import customtkinter as ctk

from ..ai_summary import ask_meeting_ai
from ..api_key_storage import get_openai_api_key
from ..meetings_storage import append_ai_chat_message, clear_ai_chat_messages
from ..openai_models import resolve_model
from .theme import COLORS, UI_PAD, box_text, run_in_background, secondary_button, set_box_text

USER_MESSAGE_BG = ("gray85", "gray28")


class AskAI:
    def __init__(self, app, column, header, sub):
        self.app = app
        self._waiting = set()  # ids of meetings with a question still being answered
        self._sender_font = ctk.CTkFont(size=12, weight="bold")

        secondary_button(header, text="Clear", width=50, height=28, command=self._clear).pack(side="right", pady=4)
        secondary_button(header, text="Copy", width=50, height=28, command=self._copy).pack(side="right", padx=4, pady=4)
        self.hint_var = ctk.StringVar()
        ctk.CTkLabel(sub, textvariable=self.hint_var, font=app.tiny_font, text_color="gray", anchor="w").pack(side="left")
        input_row = ctk.CTkFrame(column, fg_color="transparent")
        input_row.pack(side="bottom", fill="x", pady=UI_PAD)
        self.send_btn = ctk.CTkButton(input_row, text="\u27a4", font=ctk.CTkFont(size=14), width=40, height=32, command=self.send)
        self.send_btn.pack(side="right", padx=(UI_PAD, 0))
        self.input = ctk.CTkTextbox(input_row, wrap="word", height=56)
        self.input.pack(side="left", fill="x", expand=True)
        self.input.bind("<KeyRelease>", lambda _e: self.refresh_send_button())
        self.input.bind("<Return>", self._on_return)
        self.messages = ctk.CTkScrollableFrame(column, fg_color=COLORS["textbox_bg"], corner_radius=8)
        self.messages.pack(fill="both", expand=True)

    def _meeting(self):
        return self.app.meeting(self.app.current_meeting_id)

    def _has_content(self):
        """Whether the meeting on screen has anything to ask about."""
        transcript = self.app.transcript
        return any(box_text(box) for box in (transcript.notes, transcript.log, self.app.summary.box))

    def _can_send(self):
        return bool(box_text(self.input)) and self.app.current_meeting_id not in self._waiting and self._has_content()

    def refresh_send_button(self):
        self.send_btn.configure(state="normal" if self._can_send() else "disabled")
        self.hint_var.set("Ask questions about this meeting." if self._has_content() else "Add transcript, notes, or summary to use Ask AI.")

    def show_messages(self, to_bottom=False):
        """Show the chat of the meeting on screen. Stays at the bottom if it was there."""
        canvas = self.messages._parent_canvas
        to_bottom = to_bottom or canvas.yview()[1] >= 0.999
        for widget in self.messages.winfo_children():
            widget.destroy()
        for message in self._meeting()["ai_chat_messages"]:
            self._add_message(message.get("role") or "user", (message.get("content") or "").strip())
        if self.app.current_meeting_id in self._waiting:
            ctk.CTkLabel(self.messages, text="Thinking\u2026", text_color="gray", anchor="w").pack(fill="x", padx=10, pady=4)
        if to_bottom:
            self.app.root.update_idletasks()
            self.app.root.after(10, canvas.yview_moveto, 1.0)

    def _add_message(self, role, content):
        if not content:
            return
        background = USER_MESSAGE_BG if role == "user" else COLORS["prompt_item_bg"]
        frame = ctk.CTkFrame(self.messages, fg_color=background, corner_radius=8)
        frame.pack(fill="x", pady=4)
        ctk.CTkLabel(frame, text="You" if role == "user" else "AI", font=self._sender_font, text_color=("gray50", "gray55"), anchor="w").pack(anchor="w", padx=10, pady=(8, 2))
        # Read-only textbox so user can select and copy
        lines = 1 + content.count("\n") + len(content) // 45
        text = ctk.CTkTextbox(frame, wrap="word", height=min(280, max(36, 22 * lines)), fg_color=background)
        text.pack(anchor="w", padx=10, pady=(0, 8), fill="x", expand=True)
        text.insert("1.0", content)
        text.configure(state="disabled")

    def _clear(self):
        if not messagebox.askyesno("Clear chat", "Clear all messages in this chat? This cannot be undone.", parent=self.app.root):
            return
        clear_ai_chat_messages(self._meeting())
        self.app.save_meetings()
        self.show_messages()

    def _copy(self):
        messages = [(m.get("role") or "user", (m.get("content") or "").strip()) for m in self._meeting()["ai_chat_messages"]]
        text = "\n\n".join(f"{role.capitalize()}:\n{content}" for role, content in messages if content)
        if text:
            self.app.copy_to_clipboard(text)

    def _on_return(self, _event):
        if self._can_send():
            self.send()
            return "break"
        return None

    def send(self):
        app = self.app
        api_key = get_openai_api_key()
        if not api_key:
            messagebox.showerror("API key required", "Add your OpenAI API key in Settings.", parent=app.root)
            return
        meeting = self._meeting()
        question = box_text(self.input)
        notes = box_text(app.transcript.notes)
        transcript = app.transcript.text_of(meeting["id"])
        summary = box_text(app.summary.box)
        history = [{"role": m.get("role"), "content": m.get("content")} for m in meeting["ai_chat_messages"]]

        self.input.delete("1.0", "end")
        append_ai_chat_message(meeting, "user", question)
        asked = meeting["ai_chat_messages"][-1]
        app.save_meetings()
        self._waiting.add(meeting["id"])
        self.show_messages(to_bottom=True)
        self.refresh_send_button()

        def work():
            return ask_meeting_ai(api_key, notes, transcript, summary, history, question, model=resolve_model(app.settings, "ask"))

        def done(result):
            ok, answer = result
            self._waiting.discard(meeting["id"])
            on_screen = app.current_meeting_id == meeting["id"]
            if ok:
                append_ai_chat_message(meeting, "assistant", answer)
                app.save_meetings()
            elif on_screen and not box_text(self.input):
                # Put the question back in the box, ready to send again
                meeting["ai_chat_messages"] = [m for m in meeting["ai_chat_messages"] if m is not asked]
                app.save_meetings()
                set_box_text(self.input, question)
            if on_screen:
                self.show_messages()
            self.refresh_send_button()
            if not ok:
                messagebox.showerror("Ask AI failed", answer, parent=app.root)

        run_in_background(app.root, work, done)
