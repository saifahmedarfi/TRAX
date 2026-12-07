"""Synthetic check of the transfer protocol.

Two "languages" share a label direction w in layer 2 but differ by a large language
offset and a language-specific rotation of nuisance dimensions. A correct pipeline:
  - selects layer 2 (the only informative layer),
  - transfers with high AUROC,
  - gives ~0.5 when labels are random.
"""

import numpy as np

from xprobe.config import load_config
from xprobe.probe import Split, evaluate


def _make(lang, n, rng, w, offset, informative=True, signal=1.5):
    L, D = 4, 40
    y = rng.integers(0, 2, n)
    X = rng.normal(size=(n, L, D))
    X += offset  # language identity
    if informative:
        X[:, 2] += signal * np.outer(2 * y - 1, w)
    pools = {p: X.copy() for p in ["think_mean", "think_prefix25", "think_prefix50", "prompt_last"]}
    return Split(lang, [f"{lang}::{i}" for i in range(n)], [str(i) for i in range(n)], y, pools,
                 rng.integers(100, 1000, n), judge=rng.random(n))


def _cfg():
    cfg = load_config("configs/base.yaml")
    cfg["probe"].update(n_bootstrap=100, n_permutations=10, Cs=[0.01, 0.1])
    return cfg


def test_transfer_recovers_shared_direction():
    rng = np.random.default_rng(0)
    w = rng.normal(size=40)
    w /= np.linalg.norm(w)
    tr = _make("en", 200, rng, w, offset=0.0)
    ev = _make("en", 150, rng, w, offset=0.0)
    bn = _make("bn", 150, rng, w, offset=3.0)
    bn_tr = _make("bn", 150, rng, w, offset=3.0)
    rep = evaluate(tr, ev, {"bn": bn}, _cfg(), target_train={"bn": bn_tr})
    assert rep["selection"]["think_mean"]["layer"] == 2
    assert rep["poolings"]["think_mean"]["bn"]["auroc"] > 0.9
    ceil = rep["poolings"]["think_mean"]["bn"]["in_language_ceiling"]
    assert "probe-train" in ceil["method"] and ceil["auroc"] > 0.9
    assert rep["decision"]["bn"]["verdict"] == "GO"
    assert rep["controls"]["permutation_bn"]["null_q95"] < 0.75


def test_language_centring_moves_threshold_not_ranking():
    # Centring shifts all target scores by one constant: AUROC is unchanged, but the
    # source-derived threshold lands near the nominal FPR again under a language offset.
    rng = np.random.default_rng(2)
    w = rng.normal(size=40)
    w /= np.linalg.norm(w)
    tr = _make("en", 300, rng, w, offset=0.0)
    ev = _make("en", 300, rng, w, offset=0.0)
    off = np.zeros(40)
    off[:20] = 1.5 * np.sign(w[:20])  # language offset correlated with the label direction
    bn = _make("bn", 400, rng, w, offset=off)
    r = evaluate(tr, ev, {"bn": bn}, _cfg())["poolings"]["think_mean"]["bn"]
    assert abs(r["language_centred"]["auroc"] - r["auroc"]) < 1e-9
    raw_fpr = r["at_source_threshold"]["fpr"]
    cen_fpr = r["language_centred"]["at_source_threshold"]["fpr"]
    assert raw_fpr > 0.3 and cen_fpr < 0.15


def test_no_signal_gives_chance():
    rng = np.random.default_rng(1)
    w = np.zeros(40)
    tr = _make("en", 200, rng, w, 0.0, informative=False)
    ev = _make("en", 150, rng, w, 0.0, informative=False)
    bn = _make("bn", 150, rng, w, 3.0, informative=False)
    rep = evaluate(tr, ev, {"bn": bn}, _cfg())
    assert abs(rep["poolings"]["think_mean"]["bn"]["auroc"] - 0.5) < 0.15
    assert rep["decision"]["bn"]["verdict"] in {"SANITY_FAIL", "NO_GO"}
