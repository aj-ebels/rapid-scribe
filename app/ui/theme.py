"""Colours, spacing and small helpers shared by every part of the window."""
import threading
from datetime import datetime

import customtkinter as ctk

UI_PAD = 12
UI_PAD_LG = 16
COLORS = {
    "sidebar": ("gray88", "gray18"),
    "card": ("gray92", "gray18"),
    "header": ("gray92", "gray18"),
    "primary_fg": ("#3B76FB", "#3B76FB"),
    "primary_hover": ("#2d65e8", "#2d65e8"),
    "danger_fg": ("#c62828", "#b71c1c"),
    "danger_hover": ("#d32f2f", "#c62828"),
    "secondary_fg": ("gray70", "gray35"),
    "secondary_hover": ("gray60", "gray45"),
    "textbox_bg": ("gray97", "gray14"),
    "prompt_item_bg": ("gray90", "gray22"),
}


def secondary_button(master, **kwargs):
    """Grey button. A plain CTkButton is the blue one; that, fonts and corners come from the theme file."""
    return ctk.CTkButton(master, fg_color=COLORS["secondary_fg"], hover_color=COLORS["secondary_hover"], **kwargs)


def danger_button(master, **kwargs):
    """Red button, for deleting."""
    return ctk.CTkButton(master, fg_color=COLORS["danger_fg"], hover_color=COLORS["danger_hover"], **kwargs)


def hint_label(master, text, wraplength=520):
    """Grey explanation under a heading."""
    return ctk.CTkLabel(master, text=text, text_color="gray", wraplength=wraplength, anchor="w", justify="left")


def small_checkbox(master, **kwargs):
    return ctk.CTkCheckBox(master, border_width=1, corner_radius=3, checkbox_width=18, checkbox_height=18, **kwargs)


def box_text(textbox):
    """Text of a text box, without surrounding blank space."""
    return textbox.get("1.0", "end").strip()


def set_box_text(textbox, text):
    textbox.delete("1.0", "end")
    textbox.insert("1.0", text)


def format_iso_date(value):
    """ISO date or timestamp for display, e.g. 'Feb 9, 2025'."""
    if not value:
        return ""
    try:
        day = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return value[:16]
    return f"{day:%b} {day.day}, {day.year}"


def run_in_background(root, work, done, while_waiting=None):
    """Call work() on another thread, then done(result) on the UI thread. while_waiting() is called until then."""
    results = []
    threading.Thread(target=lambda: results.append(work()), daemon=True).start()

    def check():
        if results:
            done(results[0])
            return
        if while_waiting is not None:
            while_waiting()
        root.after(200, check)

    root.after(200, check)
