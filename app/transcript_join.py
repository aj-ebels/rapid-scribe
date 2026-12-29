"""
Join streaming ASR segments the same way the GUI does (space vs paragraph breaks).
"""
import re

# A pause in speech this long starts a new paragraph. Pauses between sentences are mostly about a second.
PARAGRAPH_PAUSE_SEC = 1.5

# onnx-asr's detokenizer drops a space unless a word boundary follows it, so
# " $600" decodes as "$600" glued to the previous word. Restore that space.
_MISSING_CURRENCY_SPACE = re.compile(r"(?<=[A-Za-z0-9])(?=[$€£¥]\d)")


def repair_asr_text(text):
    """Fix known ASR decode artifacts (currently: missing space before a currency amount)."""
    return _MISSING_CURRENCY_SPACE.sub(" ", text)


def join_transcription_items(
    items,
    *,
    initial_tail="\n",
):
    """
    Combine items from the transcription worker into one transcript string.

    items: iterable of either (text, pause_sec) tuples or plain str (errors/status).
    Returns (combined_text, final_tail_char) where final_tail is the last character
    for continuing a session (matches gui._transcript_tail).
    """
    tail = initial_tail
    parts = []
    for item in items:
        if isinstance(item, tuple) and len(item) == 2:
            text, pause = item
            if not text:
                continue
            if not tail or tail in ("\n", " "):
                prefix = ""
            elif pause >= PARAGRAPH_PAUSE_SEC:
                prefix = "\n\n"
            else:
                prefix = " "
            segment = prefix + text
        else:
            segment = str(item)

        parts.append(segment)
        if segment:
            tail = segment[-1]

    combined = "".join(parts) if parts else ""
    return combined, tail
