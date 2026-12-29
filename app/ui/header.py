"""Top bar: status, Start/Stop button and input level, with the audio warning below it."""
import customtkinter as ctk

from ..capture_health import NOTICE_INFO, NOTICE_WARN
from ..diagnostic import write as diag
from ..discreet_mode import is_discreet, status_text
from ..paths import bundle_dir
from ..recording_route import named_capture_status
from .theme import COLORS, UI_PAD, UI_PAD_LG, secondary_button

ICON_MAX_WIDTH, ICON_MAX_HEIGHT = 120, 48
NOTICE_COLORS = {
    NOTICE_WARN: {"bg": ("#FFF4E5", "#3A2A10"), "fg": ("#7A4A00", "#F5C97A")},
    NOTICE_INFO: {"bg": ("#E8F0FE", "#17263F"), "fg": ("#1A3F8F", "#A9C4FF")},
}


class Header:
    def __init__(self, app, parent):
        self.app = app
        self.notice = None  # (kind, text) of the audio warning, or None
        self._load_icons()

        self.frame = ctk.CTkFrame(parent, fg_color=COLORS["header"], height=max(52, 2 * UI_PAD + self.icon_size[1] + 12))
        self.frame.pack(fill="x", pady=(0, UI_PAD))
        self.frame.pack_propagate(False)
        self.status_var = ctk.StringVar()
        ctk.CTkLabel(self.frame, textvariable=self.status_var, font=app.header_font).pack(side="left", padx=UI_PAD_LG, pady=UI_PAD)
        self.level_bar = ctk.CTkProgressBar(self.frame, width=72, height=5, corner_radius=3, progress_color=COLORS["primary_fg"], fg_color=("gray88", "gray28"))
        self.level_bar.set(0)
        self.start_btn = ctk.CTkButton(self.frame, text="", command=app.recording.start_stop, state="disabled")
        self.start_btn.pack(side="right", padx=UI_PAD_LG, pady=UI_PAD)

        self.notice_frame = ctk.CTkFrame(parent)
        self.notice_label = ctk.CTkLabel(self.notice_frame, text="", anchor="w", justify="left", wraplength=620)
        self.notice_label.pack(side="left", fill="x", expand=True, padx=UI_PAD, pady=8)
        secondary_button(self.notice_frame, text="Reconnect audio", width=130, height=28, command=app.recording.reconnect_audio).pack(side="right", padx=UI_PAD, pady=8)

    def _load_icons(self):
        self.record_icon = self.stop_icon = None
        self.icon_size = (0, 0)
        try:
            from PIL import Image, ImageTk

            icons = bundle_dir() / "assets" / "icons"
            images = [Image.open(icons / name).convert("RGBA") for name in ("record.png", "stop recording.png")]
            scales = [min(ICON_MAX_WIDTH / i.width, ICON_MAX_HEIGHT / i.height, 1.0) for i in images]
            size = (
                max(max(1, int(i.width * s)) for i, s in zip(images, scales)),
                max(max(1, int(i.height * s)) for i, s in zip(images, scales)),
            )
            ImageTk.PhotoImage(images[0])  # fails with some Windows and Python versions
            self.record_icon, self.stop_icon = (ctk.CTkImage(light_image=i, dark_image=i, size=size) for i in images)
            self.icon_size = size
        except Exception as e:
            # The button then says Start or Stop instead.
            diag("record_stop_icons_fallback", error=str(e))

    def refresh(self):
        """Show the current state: idle, recording or stopping, normal or incognito."""
        self.refresh_status()
        self._refresh_button()
        self._refresh_notice()
        if is_discreet(self.app.settings):
            self.level_bar.pack_forget()
        elif not self.level_bar.winfo_manager():
            self.level_bar.pack(side="right", padx=(0, UI_PAD), pady=UI_PAD, before=self.start_btn)

    def refresh_status(self):
        recording = self.app.recording
        self.status_var.set(status_text(
            discreet=is_discreet(self.app.settings),
            running=recording.running,
            stopping=recording.stopping,
            stopped=recording.stopped,
            model_installed=self.app.model_installed,
            capturing=named_capture_status(recording.status, self.app.meeting_name(recording.meeting_id)),
        ))

    def _refresh_button(self):
        recording = self.app.recording
        can_click = recording.running or (self.app.model_installed and not recording.stopping)
        self.start_btn.configure(state="normal" if can_click else "disabled")
        discreet = is_discreet(self.app.settings)
        if self.record_icon is not None and not discreet:
            self.start_btn.configure(
                image=self.stop_icon if recording.running else self.record_icon, text="",
                width=self.icon_size[0], height=self.icon_size[1], fg_color="transparent", hover_color=("gray85", "gray25"),
            )
            return
        colour = "danger" if recording.running and not discreet else "primary"
        self.start_btn.configure(
            image=None, text="Stop" if recording.running else "Start",
            width=100, height=36, font=self.app.header_font, fg_color=COLORS[colour + "_fg"], hover_color=COLORS[colour + "_hover"],
        )

    def show_level(self, level):
        """Input level. The scale starts above quiet background noise, so that does not fill the bar."""
        floor, ceiling = 0.003, 0.08
        self.level_bar.set(min(1.0, max(0.0, (level - floor) / (ceiling - floor))))

    def show_notice(self, notice):
        """notice is (kind, text) from capture_notice, or None to hide. Hidden in incognito, but still logged."""
        if notice == self.notice:
            return
        old_kind = self.notice[0] if self.notice else None
        self.notice = notice
        if notice is None:
            diag("capture_notice_cleared", kind=old_kind)
        elif notice[0] != old_kind:
            diag("capture_notice", kind=notice[0], text=notice[1])
        self._refresh_notice()

    def _refresh_notice(self):
        if self.notice is None or is_discreet(self.app.settings):
            self.notice_frame.pack_forget()
            return
        kind, text = self.notice
        self.notice_frame.configure(fg_color=NOTICE_COLORS[kind]["bg"])
        self.notice_label.configure(text=text, text_color=NOTICE_COLORS[kind]["fg"])
        if not self.notice_frame.winfo_manager():
            self.notice_frame.pack(after=self.frame, fill="x", pady=(0, UI_PAD))
