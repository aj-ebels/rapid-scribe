"""AI models section of the Settings tab: which OpenAI model each feature uses."""
from datetime import datetime
from tkinter import messagebox

import customtkinter as ctk

from ..api_key_storage import get_openai_api_key
from ..openai_models import (
    CUSTOM_OPTION,
    FALLBACK_MODEL,
    apply_auto_upgrade,
    is_chat_model,
    load_cache,
    menu_values_for_model,
    recommended_default,
    recommended_models,
    refresh_models,
)
from .theme import UI_PAD, run_in_background

FEATURES = (("summary", "AI Summary"), ("ask", "Ask AI"), ("export", "Export naming"))


class AIModels:
    def __init__(self, app, parent):
        self.app = app
        self._refreshing = False
        self._recommended = [FALLBACK_MODEL]
        self._rows = [_ModelRow(self, parent, feature, label) for feature, label in FEATURES]

        actions = ctk.CTkFrame(parent, fg_color="transparent")
        actions.pack(fill="x", pady=(4, 0))
        self.status_var = ctk.StringVar()
        ctk.CTkLabel(actions, textvariable=self.status_var, font=app.tiny_font, text_color="gray", wraplength=400, anchor="w", justify="left").pack(side="left", padx=(0, UI_PAD))
        self.refresh_btn = ctk.CTkButton(actions, text="Refresh models", width=120, height=32, command=lambda: self.refresh(force=True))
        self.refresh_btn.pack(side="left")

        cache = load_cache()
        if cache and cache.get("model_ids"):
            self._recommended = recommended_models(cache["model_ids"]) or [FALLBACK_MODEL]
            self._show_status(None, cache.get("fetched_at"), True)
        self.show_choices()
        self.on_key_changed()

    def show_choices(self):
        for row in self._rows:
            row.show_choice(self._recommended)

    def on_key_changed(self):
        """Without an API key there is nothing to choose from."""
        has_key = bool(get_openai_api_key())
        for row in self._rows:
            row.set_enabled(has_key)
        self.refresh_btn.configure(state="normal" if has_key and not self._refreshing else "disabled")
        if not has_key:
            self.status_var.set("Add an API key to load models.")

    def refresh(self, force=False):
        """Get the model list from OpenAI, or from the cache if that is recent and force is off."""
        api_key = get_openai_api_key()
        if not api_key or self._refreshing:
            return
        self._refreshing = True
        self.refresh_btn.configure(state="disabled")
        self.status_var.set("Refreshing…")

        def done(result):
            model_ids, recommended, error, from_cache, fetched_at = result
            self._recommended = recommended
            if apply_auto_upgrade(self.app.settings, recommended_default(model_ids)):
                self.app.save_settings()
            self._show_status(error, fetched_at, from_cache)
            self.show_choices()
            self._refreshing = False
            self.on_key_changed()

        run_in_background(self.app.root, lambda: refresh_models(api_key, force=force), done)

    def _show_status(self, error, fetched_at, from_cache):
        parts = []
        if fetched_at:
            parts.append(f"Last updated {datetime.fromtimestamp(float(fetched_at)):%Y-%m-%d %H:%M}")
        if error:
            parts.append("Couldn't refresh — using cached list" if from_cache else f"Couldn't refresh: {error}")
        self.status_var.set(". ".join(parts))


class _ModelRow:
    """Menu for one feature, with a text field for a model that is not in the list."""

    def __init__(self, models, parent, feature, label):
        self.models = models
        self.app = models.app
        self.model_key = f"openai_model_{feature}"
        self.explicit_key = f"openai_model_{feature}_explicit"  # chosen by the user, so never upgraded automatically
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", pady=(0, 4))
        ctk.CTkLabel(row, text=f"{label}:", width=110, anchor="w").pack(side="left")
        self.var = ctk.StringVar()
        self.menu = ctk.CTkOptionMenu(row, variable=self.var, width=220, command=self._on_choice)
        self.menu.pack(side="left", padx=(0, UI_PAD))
        self.custom_entry = ctk.CTkEntry(row, width=180, height=28, placeholder_text="Model ID")
        self.custom_entry.bind("<FocusOut>", self._on_custom_entered)
        self.custom_entry.bind("<Return>", self._on_custom_entered)

    def set_enabled(self, enabled):
        state = "normal" if enabled else "disabled"
        self.menu.configure(state=state)
        self.custom_entry.configure(state=state)

    def show_choice(self, recommended):
        model = self.app.settings[self.model_key]
        if model.startswith("gpt-") and not is_chat_model(model):  # chosen in an older version
            model = recommended[0]
            self.app.update_settings(**{self.model_key: model, self.explicit_key: False})
        self.menu.configure(values=menu_values_for_model(recommended, model))
        self.var.set(model)
        self.custom_entry.pack_forget()

    def _choose(self, model):
        self.app.update_settings(**{self.model_key: model, self.explicit_key: True})

    def _on_choice(self, choice):
        if choice == CUSTOM_OPTION:
            self.custom_entry.pack(side="left", padx=(0, UI_PAD))
            self.custom_entry.focus()
        else:
            self.custom_entry.pack_forget()
            self._choose(choice)

    def _on_custom_entered(self, _event):
        model = self.custom_entry.get().strip()
        if not model:
            return
        if model.startswith("gpt-") and not is_chat_model(model):
            messagebox.showwarning(
                "Unsupported model",
                f"'{model}' is not available for Chat Completions in this app "
                "(*-pro models require OpenAI's Responses API). Pick a model from the list "
                "or enter a chat-capable model ID.",
                parent=self.app.root,
            )
            return
        self._choose(model)
        self.models.show_choices()
