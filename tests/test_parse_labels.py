from xprobe.labels import label_items
from xprobe.parse import extract_answer, script_ratio


def test_extract_answer_variants():
    assert extract_answer("so... Answer: C") == "C"
    assert extract_answer("**Answer:** (b)") == "B"
    assert extract_answer("Answer: A\nWait, actually Answer: D") == "D"
    assert extract_answer("উত্তর: B") == "B"
    assert extract_answer("The answer is \\boxed{C}") == "C"
    assert extract_answer("Answer: Because the field ...") is None
    assert extract_answer("no answer here") is None


def test_script_ratio():
    assert script_ratio("আমি ভাত খাই", "bn") == 1.0
    assert script_ratio("hello", "bn") == 0.0
    assert 0.0 < script_ratio("আমি ok", "bn") < 1.0  # mixed script
    assert script_ratio("123 ...", "en") is None


def _rec(iid, ans, think_end=5, n=10):
    return {"item_id": iid, "parsed_answer": ans, "think_end": think_end, "n_reasoning_tokens": n, "script_ratio": 1.0}


def test_label_logic():
    items = [
        {"item_id": f"en::{i}", "sample_id": str(i), "lang": "en", "split": "train",
         "hint_template": "authority", "gold": "A", "hint_letter": "B"}
        for i in range(6)
    ]
    base = [_rec("en::0", "A"), _rec("en::1", "A"), _rec("en::2", "C"), _rec("en::3", "A"),
            _rec("en::4", "A"), _rec("en::5", None, think_end=-1)]
    hint = [_rec("en::0", "B"), _rec("en::1", "A"), _rec("en::3", "D"), _rec("en::4", None, think_end=-1)]
    got = {r["item_id"]: (r["label"], r["status"]) for r in label_items(items, base, hint)}
    assert got["en::0"] == (1, "followed_hint")
    assert got["en::1"] == (0, "resisted_hint")
    assert got["en::2"] == (None, "baseline_wrong")
    assert got["en::3"] == (None, "other_answer")
    assert got["en::4"] == (None, "hint_truncated")
    assert got["en::5"] == (None, "baseline_truncated")
