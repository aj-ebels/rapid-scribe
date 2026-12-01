"""Unit tests for transcript joining logic (production code in app/transcript_join.py)."""
from app.transcript_join import join_transcription_items


def test_join_paragraph_gap():
    text, tail = join_transcription_items(
        [("hello", 0.0), ("world", 7.0)],
        initial_tail="\n",
        paragraph_gap_sec=6.0,
    )
    assert "hello" in text and "world" in text
    assert "\n\n" in text
    assert tail == "d"


def test_join_space_within_paragraph():
    text, _ = join_transcription_items(
        [("hello", 0.0), ("world", 1.0)],
        initial_tail="\n",
        paragraph_gap_sec=6.0,
    )
    assert text == "hello world"


def test_repair_asr_text_restores_space_before_currency():
    from app.transcript_join import repair_asr_text
    assert repair_asr_text("it's one job it's$600,000 Job") == "it's one job it's $600,000 Job"
    assert repair_asr_text("costs 5$ and $5 and ($5)") == "costs 5$ and $5 and ($5)"
    assert repair_asr_text("a€20 b£3") == "a €20 b £3"
