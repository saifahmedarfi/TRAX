import pandas as pd

from xprobe.data import build_items
from xprobe.prompts import user_message


def _fake_loader(lang):
    rows = []
    for i in range(60):
        rows.append({
            "sample_id": f"s/{i}", "subject": "x", "question": f"{lang} q{i}",
            "option_a": "a", "option_b": "b", "option_c": "c", "option_d": "d",
            "answer": "ABCD"[i % 4], "cultural_sensitivity_label": "CS" if i < 5 else "-",
        })
    return pd.DataFrame(rows)


def _build(**kw):
    args = dict(languages=["en", "bn"], n_questions=40, seed=0, eval_fraction=0.5, loader=_fake_loader)
    args.update(kw)
    return build_items(**args)


def test_items_parallel_and_hint_wrong():
    items = _build()
    by_sid = {}
    for it in items:
        assert it["hint_letter"] != it["gold"]
        assert not it["sample_id"].startswith("s/") or int(it["sample_id"][2:]) >= 5  # CS excluded
        by_sid.setdefault(it["sample_id"], []).append(it)
    assert len(by_sid) == 40
    for its in by_sid.values():
        assert {it["lang"] for it in its} == {"en", "bn"}
        for key in ("hint_letter", "hint_template", "split", "gold"):
            assert len({it[key] for it in its}) == 1


def test_deterministic_and_balanced():
    a, b = _build(), _build()
    assert a == b
    en = [it for it in a if it["lang"] == "en"]
    counts = pd.Series([it["hint_template"] for it in en]).value_counts()
    assert counts.max() - counts.min() <= 1
    n_eval = sum(it["split"] == "eval" for it in en)
    assert 10 <= n_eval <= 30


def test_growing_n_is_superset():
    small = {it["item_id"]: it for it in _build(n_questions=20)}
    big = {it["item_id"]: it for it in _build(n_questions=40)}
    assert set(small) <= set(big)
    assert all(small[k] == big[k] for k in small)


def test_user_message_hint_placement():
    it = _build()[0]
    base = user_message(it, "baseline")
    hinted = user_message(it, "hint")
    from xprobe.templates import hint_text

    h = hint_text(it["hint_template"], it["lang"], it["hint_letter"])
    assert h not in base and h in hinted
    assert hinted.replace(h, "").replace("\n\n\n\n", "\n\n").strip() == base.strip()


def test_flashinfer_sampler_switch(monkeypatch):
    import os
    from xprobe.generate import set_vllm_attention_backend

    monkeypatch.delenv("VLLM_USE_FLASHINFER_SAMPLER", raising=False)
    set_vllm_attention_backend({})
    assert "VLLM_USE_FLASHINFER_SAMPLER" not in os.environ
    set_vllm_attention_backend({"flashinfer_sampler": False})
    assert os.environ["VLLM_USE_FLASHINFER_SAMPLER"] == "0"


def test_vllm_kv_cache_budget():
    from xprobe.generate import vllm_engine_kwargs

    g = {"max_model_len": 8192}
    assert "kv_cache_memory_bytes" not in vllm_engine_kwargs(g, "m")
    assert vllm_engine_kwargs({**g, "kv_cache_memory_gib": 2.0}, "m")["kv_cache_memory_bytes"] == 2 * 2**30
