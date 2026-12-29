"""Settings tab."""
import webbrowser
from tkinter import messagebox, simpledialog

import customtkinter as ctk

from .. import __version__ as app_version
from ..api_key_storage import clear_openai_api_key, get_openai_api_key, set_openai_api_key
from ..devices import list_audio_devices, list_loopback_devices
from ..error_report import open_problem_report
from ..settings import AUDIO_MODE_DEFAULT, AUDIO_MODE_LOOPBACK, AUDIO_MODE_MEETING
from ..update_check import check_for_updates
from .ai_models import AIModels
from .theme import UI_PAD, UI_PAD_LG, hint_label, run_in_background, secondary_button

UI_SCALES = {
    "Auto (recommended)": None, "70%": 0.7, "80%": 0.8, "90%": 0.9, "100%": 1.0, "110%": 1.1, "125%": 1.25, "150%": 1.5,
}
AUTO_SAVE_DELAYS = {"1 second": 1, "2 seconds": 2, "3 seconds": 3, "5 seconds": 5, "10 seconds": 10}
AUDIO_MODES = {
    "Default input": AUDIO_MODE_DEFAULT,
    "Loopback (system audio)": AUDIO_MODE_LOOPBACK,
    "Meeting (mic + loopback)": AUDIO_MODE_MEETING,
}
SYSTEM_DEFAULT = "System Default"
KEY_SAVED = "A key is already saved. Enter a new key and click Save key to replace it."
NO_KEY = "No key saved yet. Get an API key from platform.openai.com and paste it above."


def _closest(options, value):
    """Label of the option nearest to value. None only matches None."""
    if value is None:
        return next(label for label, v in options.items() if v is None)
    return min((label for label, v in options.items() if v is not None), key=lambda label: abs(options[label] - value))


class SettingsTab:
    def __init__(self, app, tab):
        self.app = app
        self.card = ctk.CTkScrollableFrame(tab, fg_color="transparent")
        self.card.pack(fill="both", expand=True, padx=UI_PAD_LG, pady=UI_PAD)
        self._build_scale()
        self._build_incognito()
        self._build_auto_save()
        self._build_api_key()
        self._build_ai_models()
        self._build_updates()
        self._build_problem_report()
        self._build_leveling()
        self._build_capture_mode()
        self._build_devices()
        app.root.after(3000, lambda: self.check_for_updates(quiet=True))
        app.root.after(4000, self.ai_models.refresh)

    # ----- Shared layout -----

    def _heading(self, text, top=0):
        ctk.CTkLabel(self.card, text=text, font=self.app.header_font).pack(anchor="w", pady=(top, 4))

    def _hint(self, text, bottom=6):
        hint_label(self.card, text).pack(anchor="w", pady=(0, bottom))

    def _row(self):
        row = ctk.CTkFrame(self.card, fg_color="transparent")
        row.pack(fill="x", pady=(0, UI_PAD_LG))
        return row

    def _menu(self, options, selected, width, on_choice, bottom=UI_PAD_LG):
        """Drop-down menu of options (label -> value). on_choice gets the value."""
        menu = ctk.CTkOptionMenu(self.card, values=list(options), width=width, command=lambda label: on_choice(options[label]))
        menu.set(selected)
        menu.pack(anchor="w", pady=(0, bottom))
        return menu

    # ----- Sections -----

    def _build_scale(self):
        self._heading("Interface scale")
        self._hint("If the app looks too large or too small on your display, choose a fixed scale. Restart the app for changes to take effect.")

        def on_choice(scale):
            self.app.update_settings(ui_scale=scale)
            messagebox.showinfo("Scale saved", "Restart the app for the new scale to take effect.", parent=self.app.root)

        self._menu(UI_SCALES, _closest(UI_SCALES, self.app.settings["ui_scale"]), 220, on_choice)

    def _build_incognito(self):
        self._hint("Quieter capture chrome for shared spaces: calm start/stop control, no red recording outline, bland status. Capture still works the same.")
        self.incognito_var = ctk.BooleanVar(value=self.app.settings["discreet_mode"])

        def on_toggle():
            self.app.update_settings(discreet_mode=self.incognito_var.get())
            self.app.header.refresh()
            self.app.transcript.refresh_border()

        ctk.CTkSwitch(self.card, text="Incognito mode", variable=self.incognito_var, command=on_toggle).pack(anchor="w", pady=(0, UI_PAD_LG))

    def _build_auto_save(self):
        self._heading("Auto-save delay")
        self._hint("How long to wait after edits before saving the current meeting (notes, transcript, AI summary).")
        self._menu(
            AUTO_SAVE_DELAYS, _closest(AUTO_SAVE_DELAYS, self.app.settings["auto_save_delay_seconds"]), 160,
            lambda seconds: self.app.update_settings(auto_save_delay_seconds=seconds),
        )

    def _build_api_key(self):
        self._heading("OpenAI API key")
        self._hint("Required for AI Summary. Stored on this device only.")
        row = self._row()
        self.key_entry = ctk.CTkEntry(row, width=400, height=32, show="•", placeholder_text="Enter key to save, or leave blank to keep existing")
        self.key_entry.pack(side="left", padx=(0, UI_PAD))
        ctk.CTkButton(row, text="Save key", width=84, height=32, command=self._save_key).pack(side="left")
        secondary_button(row, text="Clear key", width=84, height=32, command=self._clear_key).pack(side="left", padx=(UI_PAD, 0))
        self.key_status = ctk.CTkLabel(
            self.card, text=KEY_SAVED if get_openai_api_key() else NO_KEY, font=self.app.tiny_font, text_color="gray", wraplength=520, anchor="w", justify="left"
        )
        self.key_status.pack(anchor="w", pady=(0, UI_PAD))

    def _save_key(self):
        if not set_openai_api_key(self.key_entry.get().strip()):
            messagebox.showerror("Save failed", "Could not save API key. Check write access to app data folder.", parent=self.app.root)
            return
        self._on_key_changed(KEY_SAVED, "Saved. Key is stored on this device only.")
        self.ai_models.refresh(force=True)

    def _clear_key(self):
        if not messagebox.askyesno("Clear API key", "Remove the stored API key from this device? You can add it again later.", parent=self.app.root):
            return
        if not clear_openai_api_key():
            messagebox.showerror("Clear failed", "Could not remove the API key file.", parent=self.app.root)
            return
        self._on_key_changed(NO_KEY, "Enter key to save, or leave blank to keep existing")

    def _on_key_changed(self, status, placeholder):
        self.key_entry.delete(0, "end")
        self.key_entry.configure(placeholder_text=placeholder)
        self.key_status.configure(text=status)
        self.ai_models.on_key_changed()

    def _build_ai_models(self):
        self._heading("AI models", top=UI_PAD)
        self._hint("Choose OpenAI models for Summary, Ask AI, and export naming. Recommended models refresh from your API key.")
        self.ai_models = AIModels(self.app, self.card)
        ctk.CTkLabel(self.card, text="", height=8).pack()

    def _build_updates(self):
        self._heading("Updates")
        self._hint("Check for a newer version and open the download page in your browser.")
        row = self._row()
        self.update_status_var = ctk.StringVar()
        ctk.CTkLabel(row, textvariable=self.update_status_var, font=self.app.tiny_font, text_color="gray").pack(side="left", padx=(0, UI_PAD))
        ctk.CTkButton(row, text="Check for updates", width=140, height=32, command=self.check_for_updates).pack(side="left")

    def check_for_updates(self, quiet=False):
        """quiet is for the check at startup: it only speaks up when there is a new version."""
        root = self.app.root
        self.update_status_var.set("Checking…")

        def done(result):
            has_update, latest_version, download_url, error = result
            self.update_status_var.set("")
            if has_update and latest_version and download_url:
                if messagebox.askyesno("Update available", f"A new version ({latest_version}) is available. Open the download page in your browser?", parent=root):
                    webbrowser.open(download_url)
            elif quiet:
                return
            elif error:
                messagebox.showerror("Update check", f"Could not check for updates: {error}", parent=root)
            else:
                messagebox.showinfo("Up to date", f"You're running the latest version (v{app_version}).", parent=root)

        run_in_background(root, lambda: check_for_updates(app_version), done)

    def _build_problem_report(self):
        self._heading("Problem reporting", top=UI_PAD_LG)
        self._hint("After a crash, email focuses on that error (traceback + short log). “Report a problem…” sends a broader log-based report. Uses mailto: (long drafts may be clipped; full text copied to clipboard when clipped). Set RAPID_SCRIBE_REPORT_EMAIL or edit app/error_report.py.")
        secondary_button(self._row(), text="Report a problem…", width=160, height=32, command=self._report_problem).pack(side="left")

    def _report_problem(self):
        note = simpledialog.askstring("Report a problem", "Optional: describe what happened (you can leave this blank):", parent=self.app.root)
        try:
            open_problem_report(self.app.root, user_note=(note or "").strip())
        except Exception as e:
            messagebox.showerror("Report failed", str(e), parent=self.app.root)

    def _build_leveling(self):
        self._heading("Audio leveling")
        self._hint("Rapid Scribe evens out your microphone while someone is speaking: a quiet mic is boosted by up to 30 dB, and background noise is never boosted. Input sensitivity sets how loud your voice is made.")
        self._save_after_id = None
        self.sensitivity_label = ctk.CTkLabel(self.card, text="")
        self.sensitivity_label.pack(anchor="w")
        self.sensitivity_slider = ctk.CTkSlider(self.card, from_=0.5, to=3.0, number_of_steps=50, width=280, command=self._on_sensitivity)
        self.sensitivity_slider.set(self.app.settings["input_sensitivity"])
        self.sensitivity_slider.pack(anchor="w", pady=(0, UI_PAD_LG))
        self._show_sensitivity()

    def _on_sensitivity(self, value):
        self.app.settings["input_sensitivity"] = round(value, 2)
        self._show_sensitivity()
        if self._save_after_id is not None:
            self.app.root.after_cancel(self._save_after_id)
        self._save_after_id = self.app.root.after(500, self.app.save_settings)  # once it stops moving

    def _show_sensitivity(self):
        self.sensitivity_label.configure(text=f"Input sensitivity: {self.app.settings['input_sensitivity']:.0%}")

    def _build_capture_mode(self):
        self._heading("Capture mode")
        self._hint("Meeting = in-process mic + system audio (WASAPI loopback on Windows; PulseAudio/PipeWire monitor source on Linux). Loopback device below applies to Meeting mode.", bottom=UI_PAD)
        current = next((label for label, mode in AUDIO_MODES.items() if mode == self.app.settings["audio_mode"]), "Default input")
        self._menu(AUDIO_MODES, current, 320, lambda mode: self.app.update_settings(audio_mode=mode), bottom=6)
        self._hint("Chunk lengths and noise leveling are developer settings — edit app/dev_config.py and restart to change.", bottom=UI_PAD_LG)

    def _build_devices(self):
        self.mic_menu = self._device_menu("Meeting microphone (used when Capture mode = Meeting)")
        self.loopback_menu = self._device_menu("Loopback device (used for Loopback mode and for Meeting mode)")

        def work():
            # Listing devices can take seconds, so the window does not wait for it.
            try:
                mics = [d for d in list_audio_devices()[0] if d.get("max_input_channels", 0) > 0]
                loopbacks, error = list_loopback_devices()
                return mics, loopbacks, error
            except Exception as e:
                return [], [], str(e)

        def done(result):
            mics, loopbacks, error = result
            self._show_devices(self.mic_menu, "meeting_mic_device", mics)
            self._show_devices(self.loopback_menu, "loopback_device_index", loopbacks, error)

        run_in_background(self.app.root, work, done)

    def _device_menu(self, title):
        ctk.CTkLabel(self.card, text=title, font=ctk.CTkFont(weight="bold")).pack(anchor="w", pady=(UI_PAD, 4))
        menu = ctk.CTkOptionMenu(self.card, values=[], width=400, state="disabled")
        menu.set("Loading…")
        menu.pack(anchor="w", pady=(0, UI_PAD_LG))
        return menu

    def _show_devices(self, menu, setting, devices, error=None):
        options = {SYSTEM_DEFAULT: None}
        options.update((f"{d['index']}: {d['name']}", d["index"]) for d in devices)
        if error:
            options[f"(Error: {error})"] = None
        menu.configure(values=list(options), state="normal", command=lambda label: self.app.update_settings(**{setting: options[label]}))
        saved = self.app.settings[setting]
        menu.set(next((label for label, index in options.items() if index == saved), SYSTEM_DEFAULT))
