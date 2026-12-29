"""AI Prompts tab: the prompt templates for summaries."""
from tkinter import messagebox

import customtkinter as ctk

from ..prompts import (
    MANUAL_NOTES_PLACEHOLDER,
    TRANSCRIPT_PLACEHOLDER,
    add_prompt,
    delete_prompt,
    get_prompt_by_id,
    load_prompts,
    update_prompt,
)
from .theme import COLORS, UI_PAD, UI_PAD_LG, box_text, danger_button, hint_label, secondary_button


class PromptsTab:
    def __init__(self, app, tab):
        self.app = app
        self._name_font = ctk.CTkFont(size=14, weight="bold")
        header = ctk.CTkFrame(tab, fg_color="transparent")
        header.pack(fill="x", padx=UI_PAD_LG, pady=(UI_PAD, 4))
        ctk.CTkButton(header, text="Add prompt", command=self._open_dialog, width=92).pack(side="right")
        hint_label(
            header,
            f"Custom prompt templates for AI Summary. Use {TRANSCRIPT_PLACEHOLDER} for the transcript and {MANUAL_NOTES_PLACEHOLDER} for manual notes from the Transcript tab.",
            wraplength=1000,
        ).pack(anchor="w", side="left", fill="x", expand=True, padx=(0, UI_PAD))
        self.list = ctk.CTkScrollableFrame(tab, fg_color="transparent")
        self.list.pack(fill="both", expand=True, padx=UI_PAD_LG, pady=UI_PAD)
        self._show_prompts()

    def _show_prompts(self):
        for widget in self.list.winfo_children():
            widget.destroy()
        prompts = load_prompts()
        if not prompts:
            ctk.CTkLabel(self.list, text="No prompts yet. Click 'Add prompt' to create one.", text_color="gray").pack(anchor="w", padx=UI_PAD, pady=8)
        for prompt in prompts:
            self._add_row(prompt)

    def _add_row(self, prompt):
        row = ctk.CTkFrame(self.list, fg_color=COLORS["prompt_item_bg"])
        row.pack(fill="x", pady=6)
        ctk.CTkLabel(row, text=prompt.get("name", "Unnamed"), font=self._name_font, anchor="w").pack(side="left", padx=(UI_PAD_LG, 8), pady=UI_PAD)
        secondary_button(row, text="Edit", width=60, height=28, command=lambda: self._open_dialog(prompt["id"])).pack(side="right", padx=4, pady=UI_PAD)
        danger_button(row, text="Delete", width=60, height=28, command=lambda: self._delete(prompt)).pack(side="right", padx=(0, UI_PAD_LG), pady=UI_PAD)

    def _on_prompts_changed(self):
        self._show_prompts()
        self.app.summary.refresh_prompts()

    def _delete(self, prompt):
        if not messagebox.askyesno("Delete prompt", f"Delete prompt '{prompt.get('name', '?')}'?", parent=self.app.root):
            return
        if delete_prompt(prompt["id"]):
            self._on_prompts_changed()
            messagebox.showinfo("Deleted", "Prompt deleted.", parent=self.app.root)

    def _open_dialog(self, prompt_id=None):
        """Add a prompt, or edit an existing one."""
        prompt = get_prompt_by_id(prompt_id) if prompt_id else None
        dialog = ctk.CTkToplevel(self.app.root)
        dialog.title("Edit prompt" if prompt else "Add prompt")
        dialog.geometry("520x520")
        dialog.transient(self.app.root)

        def grab():
            try:
                dialog.grab_set()
            except Exception:
                pass  # not visible yet, or already closed

        dialog.after(100, grab)

        ctk.CTkLabel(dialog, text="Name").pack(anchor="w", padx=UI_PAD, pady=(UI_PAD, 2))
        name_entry = ctk.CTkEntry(dialog, width=400, height=32, font=ctk.CTkFont(size=14))
        name_entry.pack(anchor="w", padx=UI_PAD, pady=(0, UI_PAD))
        ctk.CTkLabel(
            dialog, text=f"Prompt: use {TRANSCRIPT_PLACEHOLDER} for the transcript, {MANUAL_NOTES_PLACEHOLDER} for manual notes from the Transcript tab.", wraplength=400
        ).pack(padx=UI_PAD, pady=(UI_PAD, 2))
        prompt_box = ctk.CTkTextbox(dialog, width=500, height=320)
        prompt_box.pack(anchor="w", padx=UI_PAD, pady=(0, UI_PAD))
        if prompt:
            name_entry.insert(0, prompt.get("name", ""))
            prompt_box.insert("1.0", prompt.get("prompt", ""))

        def save():
            name = name_entry.get().strip()
            text = box_text(prompt_box)
            if not name:
                messagebox.showwarning("Missing name", "Please enter a name for the prompt.", parent=dialog)
                return
            if not text:
                messagebox.showwarning("Missing prompt", "Please enter the prompt text.", parent=dialog)
                return
            if TRANSCRIPT_PLACEHOLDER not in text and MANUAL_NOTES_PLACEHOLDER not in text:
                if not messagebox.askyesno("No placeholder", f"Prompt does not contain '{TRANSCRIPT_PLACEHOLDER}' or '{MANUAL_NOTES_PLACEHOLDER}'. Add at least one so content is inserted?", parent=dialog):
                    return
            if prompt:
                update_prompt(prompt_id, name, text)
            else:
                add_prompt(name, text)
            self._on_prompts_changed()
            dialog.destroy()

        buttons = ctk.CTkFrame(dialog, fg_color="transparent")
        buttons.pack(fill="x", padx=UI_PAD, pady=UI_PAD)
        ctk.CTkButton(buttons, text="Save", width=80, height=32, command=save).pack(side="left", padx=(0, UI_PAD))
        secondary_button(buttons, text="Cancel", width=80, height=32, command=dialog.destroy).pack(side="left")
