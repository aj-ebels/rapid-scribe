"""Ctrl+F in a text box."""
from tkinter import messagebox

import customtkinter as ctk


def open_find_dialog(root, textbox):
    text = textbox._textbox  # the Tk widget: CTkTextbox does not pass on search()
    # Use a custom tag so the highlight is visible while the dialog has focus (sel is not drawn when widget loses focus)
    text.tag_configure("find_highlight", background="#2563eb", foreground="white")

    dialog = ctk.CTkToplevel(root)
    dialog.title("Find")
    dialog.transient(root)
    dialog.geometry("320x90")
    entry = ctk.CTkEntry(dialog, width=280, placeholder_text="Search…")
    entry.pack(padx=12, pady=(12, 6), fill="x")
    dialog.after(50, entry.focus_set)  # focus after dialog is shown so search field is ready for typing

    def clear_highlight():
        text.tag_remove("find_highlight", "1.0", "end")

    def find_next(_event=None):
        wanted = entry.get().strip()
        if not wanted:
            return
        clear_highlight()
        # From the cursor to the end, then from the start
        start = text.search(wanted, "insert", "end", nocase=1) or text.search(wanted, "1.0", "insert", nocase=1)
        if not start:
            messagebox.showinfo("Find", "No more matches.", parent=dialog)
            return
        end = f"{start}+{len(wanted)}c"
        text.tag_add("find_highlight", start, end)
        text.see(start)
        text.mark_set("insert", end)

    def close(_event=None):
        clear_highlight()
        dialog.destroy()

    ctk.CTkButton(dialog, text="Find next", width=90, command=find_next).pack(pady=(0, 12))
    entry.bind("<Return>", find_next)
    entry.bind("<Escape>", close)
    dialog.protocol("WM_DELETE_WINDOW", close)
