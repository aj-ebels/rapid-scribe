"""A new install starts with the Call Summary prompt the README promises."""
from app import prompts


def test_first_run_gets_the_default_prompt(monkeypatch, tmp_path):
    user_file = tmp_path / "prompts.json"
    monkeypatch.setattr(prompts, "_get_user_prompts_path", lambda: user_file)
    loaded = prompts.load_prompts()
    assert loaded[0]["name"] == "Call Summary"
    assert prompts.TRANSCRIPT_PLACEHOLDER in loaded[0]["prompt"]
    assert prompts.MANUAL_NOTES_PLACEHOLDER in loaded[0]["prompt"]
    # Deleting it is respected on the next launch.
    prompts.delete_prompt(loaded[0]["id"])
    assert prompts.load_prompts() == []
