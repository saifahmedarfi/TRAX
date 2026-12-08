"""Text baseline (research_design.md §6): character 1–4-gram TF-IDF + logistic regression on the
CoT text. Character n-grams work for any script without a tokenizer. Reported English-trained
(transferred, as the probe) and in-language (fit on target probe-train questions)."""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline


def make_lexical(C: float = 1.0, max_features: int = 200_000):
    return make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), sublinear_tf=True, min_df=2,
                        max_features=max_features, lowercase=True),
        LogisticRegression(C=C, max_iter=5000, class_weight="balanced"),
    )


def fit_score(train_texts, train_y, *eval_texts, C: float = 1.0) -> list[np.ndarray]:
    m = make_lexical(C).fit(list(train_texts), np.asarray(train_y))
    return [m.decision_function(list(t)) for t in eval_texts]
