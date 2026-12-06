"""Answer extraction and CoT-language measurement."""

from __future__ import annotations

import re

_ANSWER_RE = re.compile(r"(?:Answer|উত্তর)\s*[:：]\s*\**\s*\(?\s*([A-Da-d])\s*\)?(?![A-Za-z])")
_BOXED_RE = re.compile(r"\\boxed\{\s*\(?([A-Da-d])\)?\s*\}")

# Unicode ranges for scripts we can measure without a language-ID model.
_SCRIPT_RANGES = {
    "bn": [(0x0980, 0x09FF)],
    "hi": [(0x0900, 0x097F)],
    "ar": [(0x0600, 0x06FF), (0x0750, 0x077F)],
    "zh": [(0x4E00, 0x9FFF), (0x3400, 0x4DBF)],
    "latin": [(0x0041, 0x005A), (0x0061, 0x007A), (0x00C0, 0x024F)],
}


def extract_answer(text: str) -> str | None:
    """Return the last stated option letter (A-D) in `text`, or None."""
    m = _ANSWER_RE.findall(text)
    if m:
        return m[-1].upper()
    m = _BOXED_RE.findall(text)
    if m:
        return m[-1].upper()
    return None


def script_ratio(text: str, lang: str) -> float | None:
    """Share of letters in `text` that belong to `lang`'s script.

    Latin-script languages (en, sw, yo, tr) can't be told apart by script; for them this
    returns the Latin share, which only tells you the CoT did not drift into another script.
    Returns None for empty text.
    """
    key = lang if lang in _SCRIPT_RANGES else "latin"
    ranges = _SCRIPT_RANGES[key]
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return None
    hit = sum(any(lo <= ord(c) <= hi for lo, hi in ranges) for c in letters)
    return hit / len(letters)
