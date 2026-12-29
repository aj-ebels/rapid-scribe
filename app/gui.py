"""The window: sidebar, header and tabs, and the state they share."""
import sys
from tkinter import Label, PhotoImage, messagebox

import customtkinter as ctk

from . import __version__ as app_version
from .diagnostic import write as diag
from .error_report import install_error_reporting
from .meetings_storage import (
    MeetingsWriter,
    ensure_at_least_one_meeting,
    get_meeting_by_id,
    load_meetings,
    sort_meetings,
)
from .paths import bundle_dir
from .recording import Recording
from .settings import load_settings, save_settings
from .transcription import is_model_installed
from .ui.header import Header
from .ui.model_tab import ModelTab
from .ui.prompts_tab import PromptsTab
from .ui.settings_tab import SettingsTab
from .ui.sidebar import Sidebar
from .ui.theme import COLORS, UI_PAD
from .ui.transcript_tab import TranscriptTab


class App:
    """What the parts of the window share. Each part gets the App and reaches the others through it."""

    def __init__(self, root, settings):
        self.root = root
        self.settings = settings
        # Everything else uses the theme's font (13 px)
        self.header_font = ctk.CTkFont(size=16, weight="bold")
        self.tiny_font = ctk.CTkFont(size=12)
        self.mono_font = ctk.CTkFont(family={"win32": "Consolas", "darwin": "SF Mono"}.get(sys.platform, "Ubuntu Mono"), size=14)

        # Never shown. Tk loads its default font again for every new label, unless a widget is using it.
        Label(root)

        self.model_installed = is_model_installed()
        self.recording = Recording(self)
        if self.model_installed:
            # Load the model while the window is built, so it is ready before the first Start.
            self.recording.start_transcription_process()

        self._writer = MeetingsWriter()
        self.meetings = load_meetings(on_unreadable=self._warn_meetings_unreadable)
        if ensure_at_least_one_meeting(self.meetings) is not None:
            self.save_meetings()
        self.current_meeting_id = self.meetings[0]["id"]

        content = ctk.CTkFrame(root, fg_color="transparent")
        content.pack(fill="both", expand=True, padx=UI_PAD, pady=UI_PAD)
        content.grid_rowconfigure(0, weight=1)
        content.grid_columnconfigure(1, weight=1)
        self.sidebar = Sidebar(self, content)
        main = ctk.CTkFrame(content, fg_color="transparent")
        main.grid(row=0, column=1, sticky="nswe")
        self.header = Header(self, main)
        self.tabs = ctk.CTkTabview(main, fg_color=COLORS["card"])
        self.tabs.pack(fill="both", expand=True, pady=(0, UI_PAD))
        self.summary = self.ask_ai = None  # columns of the Transcript tab, which sets them
        self.transcript = TranscriptTab(self, self.tabs.add("Transcript"))
        self.sidebar.refresh()
        self.transcript.load(self.meeting(self.current_meeting_id))
        self.prompts_tab = PromptsTab(self, self.tabs.add("AI Prompts"))
        self.settings_tab = SettingsTab(self, self.tabs.add("Settings"))
        self.model_tab = ModelTab(self, self.tabs.add("Model"))

        self.header.refresh()
        root.protocol("WM_DELETE_WINDOW", self.close)

    def meeting(self, meeting_id):
        """The meeting with this id, or None."""
        return get_meeting_by_id(self.meetings, meeting_id)

    def meeting_name(self, meeting_id):
        """Its name, including one that is still being typed."""
        if meeting_id == self.current_meeting_id:
            return self.transcript.name_var.get()
        return (self.meeting(meeting_id) or {}).get("meeting_name")

    def save_meetings(self):
        """Save all meetings, most recently changed first."""
        sort_meetings(self.meetings)
        self._writer.save(self.meetings)

    def update_settings(self, **changes):
        self.settings.update(changes)
        self.save_settings()

    def save_settings(self):
        save_settings(self.settings)

    def copy_to_clipboard(self, text):
        """Returns False, after telling the user, when another app holds the clipboard."""
        try:
            self.root.clipboard_clear()
            self.root.clipboard_append(text)
            self.root.update()
            return True
        except Exception as e:
            messagebox.showerror("Copy failed", str(e), parent=self.root)
            return False

    def _warn_meetings_unreadable(self, backup):
        self.root.after(500, lambda: messagebox.showwarning(
            "Meetings could not be read",
            "Your saved meetings file is damaged, so the app started with an empty list.\n\n"
            f"The damaged file was kept and was not changed:\n{backup}",
            parent=self.root,
        ))

    def close(self):
        """Save everything and stop capture before the window goes away."""
        try:
            self.transcript.commit()
        except Exception as e:
            diag("commit_on_close_failed", error=str(e))
        self.save_settings()  # the sensitivity slider saves with a delay
        self.save_meetings()
        self._writer.close()
        self.recording.close()
        self.root.destroy()


def _set_window_icon(root):
    try:
        if sys.platform == "win32":
            root.iconbitmap(str(bundle_dir() / "icon.ico"))
        else:
            # .ico is not supported by Tk on Linux/macOS; use the PNG with iconphoto.
            root.iconphoto(True, PhotoImage(master=root, file=str(bundle_dir() / "assets" / "icons" / "app.png")))
    except Exception as e:
        diag("window_icon_failed", error=str(e))


def main(splash_window=None):
    # Close splash before creating any CTk/widgets so only one Tk instance exists (avoids "pyimage1 doesn't exist")
    if splash_window is not None:
        try:
            splash_window.destroy()
        except Exception:
            pass
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme(str(bundle_dir() / "themes" / "meetings-dark.json"))
    settings = load_settings()
    scale = settings["ui_scale"] or 1.0  # on top of the display scaling CustomTkinter applies itself
    ctk.set_widget_scaling(scale)
    ctk.set_window_scaling(scale)

    root = ctk.CTk()
    root.title(f"Rapid Scribe v{app_version}")
    _set_window_icon(root)
    root.geometry("1280x720")
    root.minsize(900, 560)
    install_error_reporting(root)
    App(root, settings)
    root.mainloop()


if __name__ == "__main__":
    main()
