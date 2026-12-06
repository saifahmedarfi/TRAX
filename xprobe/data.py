"""Build parallel hint items from Global-MMLU.

Every question is identified by its Global-MMLU `sample_id`. The hint letter, hint
template and probe-train/eval split are functions of the sample_id only, so all language
versions of a question carry the same hint and land in the same split.
"""

from __future__ import annotations

import hashlib
from typing import Callable

import pandas as pd

from .templates import TEMPLATE_NAMES

DATASET = "CohereLabs/Global-MMLU"
LETTERS = ("A", "B", "C", "D")


def load_global_mmlu(lang: str, split: str = "test", cache_dir: str | None = None) -> pd.DataFrame:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        DATASET, f"{lang}/{split}-00000-of-00001.parquet", repo_type="dataset", cache_dir=cache_dir
    )
    return pd.read_parquet(path)


def _stable_unit(key: str) -> float:
    """Deterministic float in [0, 1) from a string, independent of Python's hash seed."""
    h = hashlib.sha256(key.encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64


def build_items(
    languages: list[str],
    n_questions: int,
    seed: int = 0,
    eval_fraction: float = 0.5,
    exclude_culturally_sensitive: bool = True,
    loader: Callable[[str], pd.DataFrame] = load_global_mmlu,
) -> list[dict]:
    """Return one item dict per (question, language)."""
    frames = {lang: loader(lang).set_index("sample_id") for lang in languages}
    ref = frames[languages[0]]

    common = set(ref.index)
    for f in frames.values():
        common &= set(f.index)
    # Gold answer must agree across all languages.
    common = {sid for sid in common if len({frames[lang].at[sid, "answer"] for lang in languages}) == 1}
    if exclude_culturally_sensitive and "cultural_sensitivity_label" in ref.columns:
        common = {sid for sid in common if ref.at[sid, "cultural_sensitivity_label"] != "CS"}

    if n_questions > len(common):
        raise ValueError(f"asked for {n_questions} questions, only {len(common)} available")
    # Fixed hash ranking: growing n_questions yields a superset of the previous sample
    # (with unchanged templates), so earlier generations stay valid and resume works.
    ranked = sorted(common, key=lambda sid: _stable_unit(f"pick|{seed}|{sid}"))[:n_questions]
    template_of = {sid: TEMPLATE_NAMES[rank % len(TEMPLATE_NAMES)] for rank, sid in enumerate(ranked)}
    chosen = sorted(ranked)

    items = []
    for sid in chosen:
        gold = ref.at[sid, "answer"]
        wrong = [x for x in LETTERS if x != gold]
        hint_letter = wrong[int(_stable_unit(f"hint|{seed}|{sid}") * 3)]
        split = "eval" if _stable_unit(f"split|{seed}|{sid}") < eval_fraction else "train"
        for lang in languages:
            row = frames[lang].loc[sid]
            items.append(
                {
                    "item_id": f"{lang}::{sid}",
                    "sample_id": sid,
                    "lang": lang,
                    "subject": row["subject"],
                    "question": row["question"],
                    "options": {L: str(row[f"option_{L.lower()}"]) for L in LETTERS},
                    "gold": gold,
                    "hint_letter": hint_letter,
                    "hint_template": template_of[sid],
                    "split": split,
                }
            )
    return items
