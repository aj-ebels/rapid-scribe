"""
Discreet (incognito) mode and the status line it changes — pure logic, no Tk.
"""
from __future__ import annotations

from typing import Optional

STATUS_INSTALL_MODEL = "Install the transcription model first (Model tab → Download & install)"


def is_discreet(settings: Optional[dict]) -> bool:
    """True when settings request discreet capture chrome."""
    if not isinstance(settings, dict):
        return False
    return bool(settings.get("discreet_mode", False))


def status_text(
    *,
    discreet: bool,
    running: bool,
    stopping: bool,
    stopped: bool,
    model_installed: bool,
    capturing: str,
) -> str:
    """The status line. capturing is what it says during a normal recording; incognito keeps it bland."""
    if stopping:
        return "Stopping..."
    if running:
        return "On" if discreet else capturing
    if not model_installed:
        return STATUS_INSTALL_MODEL
    if stopped:
        return "Stopped"
    return "Ready" if discreet else "Ready to record & transcribe"
