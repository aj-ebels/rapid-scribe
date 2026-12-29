"""
AI prompt templates: JSON storage, CRUD, placeholder for transcript insertion.
- Dev: read/write project prompts.json (gitignored).
- Frozen: read/write app-data prompts.json.
Either way, app/default_prompts.json is copied there on first run.
"""
import json
import uuid

from .paths import bundle_dir, user_files_dir

TRANSCRIPT_PLACEHOLDER = "{{transcript}}"
MANUAL_NOTES_PLACEHOLDER = "{{manual_notes}}"


def _get_user_prompts_path():
    return user_files_dir() / "prompts.json"


def _get_bundled_prompts_path():
    return bundle_dir() / "app" / "default_prompts.json"


def load_prompts():
    """Load prompt templates. Uses app-data file; if missing, copies bundled default then loads."""
    user_path = _get_user_prompts_path()
    default_path = _get_bundled_prompts_path()
    if user_path.exists():
        pass  # load from user path
    elif default_path.exists():
        try:
            user_path.parent.mkdir(parents=True, exist_ok=True)
            user_path.write_bytes(default_path.read_bytes())
        except Exception:
            return _load_prompts_from_path(default_path)
    else:
        return []
    return _load_prompts_from_path(user_path)


def _load_prompts_from_path(path):
    """Load prompt list from a JSON file. Returns list of dicts with id, name, prompt."""
    if not path.exists():
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_prompts(prompts):
    """Save prompt templates to the user app-data file."""
    path = _get_user_prompts_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(prompts, f, indent=2, ensure_ascii=False)


def add_prompt(name, prompt_text):
    """Add a new prompt template. Returns the new prompt dict."""
    prompts = load_prompts()
    p = {"id": str(uuid.uuid4()), "name": name, "prompt": prompt_text}
    prompts.append(p)
    save_prompts(prompts)
    return p


def update_prompt(prompt_id, name, prompt_text):
    """Update an existing prompt. Returns True if found."""
    prompts = load_prompts()
    for p in prompts:
        if p.get("id") == prompt_id:
            p["name"] = name
            p["prompt"] = prompt_text
            save_prompts(prompts)
            return True
    return False


def delete_prompt(prompt_id):
    """Delete a prompt by id. Returns True if found and deleted."""
    prompts = load_prompts()
    new_list = [p for p in prompts if p.get("id") != prompt_id]
    if len(new_list) == len(prompts):
        return False
    save_prompts(new_list)
    return True


def get_prompt_by_id(prompt_id):
    """Return prompt dict by id or None."""
    for p in load_prompts():
        if p.get("id") == prompt_id:
            return p
    return None
