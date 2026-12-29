"""Where the app keeps its files."""
import os
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def app_data_dir():
    """Per-user folder for this app."""
    if os.name == "nt":
        base = os.environ.get("APPDATA", str(Path.home() / "AppData" / "Roaming"))
    elif sys.platform == "darwin":
        base = str(Path.home() / "Library" / "Application Support")
    else:
        base = os.environ.get("XDG_CONFIG_HOME", str(Path.home() / ".config"))
    return Path(base) / "Meetings"


def user_files_dir():
    """Folder for settings, prompts and meetings: the per-user folder, or the project when run from source."""
    return app_data_dir() if getattr(sys, "frozen", False) else _PROJECT_ROOT


def bundle_dir():
    """Folder with the files shipped with the app (themes, icons)."""
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    return _PROJECT_ROOT
