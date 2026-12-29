"""Model tab: install the transcription model, or see its size and uninstall it."""
from tkinter import messagebox

import customtkinter as ctk

from ..transcription import (
    STANDARD_MODEL_BYTES,
    STANDARD_TRANSCRIPTION_MODEL,
    download_transcription_model,
    downloaded_model_bytes,
    installed_model_size,
    is_model_installed,
    uninstall_transcription_model,
)
from .theme import COLORS, UI_PAD, UI_PAD_LG, danger_button, hint_label, run_in_background


class ModelTab:
    def __init__(self, app, tab):
        self.app = app
        self._build_install_card(tab)
        self._build_installed_card(tab)
        self._show_card()

    def _build_install_card(self, tab):
        card = self.install_card = ctk.CTkFrame(tab, fg_color=COLORS["card"], border_width=1)
        ctk.CTkLabel(card, text="Install the transcription model (required before first recording)", font=self.app.header_font).pack(anchor="w", padx=UI_PAD_LG, pady=(UI_PAD, 4))
        hint_label(card, "You only need to download it once. Size: about 650 MB.", wraplength=1000).pack(anchor="w", padx=UI_PAD_LG, pady=(0, 4))
        ctk.CTkLabel(card, text=f"Model: {STANDARD_TRANSCRIPTION_MODEL}", font=self.app.tiny_font, text_color="gray").pack(anchor="w", padx=UI_PAD_LG, pady=(0, UI_PAD))
        row = ctk.CTkFrame(card, fg_color="transparent")
        row.pack(fill="x", padx=UI_PAD_LG, pady=(0, UI_PAD))
        self.install_btn = ctk.CTkButton(row, text="Download & install", width=140, height=32, command=self.install)
        self.install_btn.pack(side="left")
        self.progress_bar = ctk.CTkProgressBar(row, width=280)  # shown while downloading
        self.progress_label = ctk.CTkLabel(row, text="", text_color="gray")

    def _build_installed_card(self, tab):
        card = self.installed_card = ctk.CTkFrame(tab, fg_color=COLORS["card"], border_width=1)
        ctk.CTkLabel(card, text="The transcription model is installed.", font=self.app.header_font).pack(anchor="w", padx=UI_PAD_LG, pady=(UI_PAD, 4))
        self.size_label = ctk.CTkLabel(card, text="", text_color="gray")
        self.size_label.pack(anchor="w", padx=UI_PAD_LG, pady=(0, UI_PAD))
        danger_button(card, text="Uninstall", width=84, height=32, command=self.uninstall).pack(anchor="w", padx=UI_PAD_LG, pady=(0, UI_PAD))

    def _show_card(self):
        """Show the install card or the installed card."""
        shown, hidden = (self.installed_card, self.install_card) if self.app.model_installed else (self.install_card, self.installed_card)
        hidden.pack_forget()
        shown.pack(fill="x", padx=UI_PAD_LG, pady=(UI_PAD, UI_PAD_LG))
        if self.app.model_installed:
            self.size_label.configure(text=f"Model: {STANDARD_TRANSCRIPTION_MODEL}  ·  Size on disk: {installed_model_size()}")

    def _on_model_changed(self):
        self.app.model_installed = is_model_installed()
        self._show_card()
        self.app.header.refresh()

    def install(self):
        self.install_btn.configure(state="disabled")
        self.progress_bar.pack(side="left", padx=UI_PAD)
        self.progress_label.pack(side="left")
        self._show_progress()

        def done(result):
            ok, error = result
            self.install_btn.configure(state="normal")
            self.progress_bar.pack_forget()
            self.progress_label.pack_forget()
            if ok:
                self._on_model_changed()
            else:
                messagebox.showerror("Install failed", error or "Download failed.", parent=self.app.root)

        run_in_background(
            self.app.root, lambda: download_transcription_model(STANDARD_TRANSCRIPTION_MODEL), done, while_waiting=self._show_progress
        )

    def _show_progress(self):
        done = min(downloaded_model_bytes(), STANDARD_MODEL_BYTES)
        self.progress_bar.set(done / STANDARD_MODEL_BYTES)
        self.progress_label.configure(text=f"{done / 1e6:.0f} of {STANDARD_MODEL_BYTES / 1e6:.0f} MB")

    def uninstall(self):
        if not messagebox.askyesno(
            "Uninstall model",
            f"Delete cached model '{STANDARD_TRANSCRIPTION_MODEL}'? This frees disk space; you can re-download from this tab later.",
            parent=self.app.root,
        ):
            return
        ok, error = uninstall_transcription_model()
        if ok:
            self._on_model_changed()
            messagebox.showinfo("Uninstalled", "Model removed from cache.", parent=self.app.root)
        else:
            messagebox.showerror("Error", error or "Failed to delete.", parent=self.app.root)
