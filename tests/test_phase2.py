import numpy as np

from xprobe import calibrate, lexical, stats, verbal


def _scores(rng, n, shift=0.0, scale=1.0, pos_frac=0.3, sep=2.0):
    y = (rng.random(n) < pos_frac).astype(int)
    s = rng.normal(0, 1, n) + sep * y
    return y, shift + scale * s


def test_location_scale_recovers_affine_map():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 5000)
    r = calibrate.location_scale(a, 1.5 + 0.4 * rng.normal(0, 1, 5000), n_boot=50)
    assert abs(r["location_a"] - 1.5) < 0.1 and abs(r["scale_b"] - 0.4) < 0.05


def test_pool_threshold_restores_parity_where_raw_fails():
    rng = np.random.default_rng(1)
    sy, ss = _scores(rng, 4000)
    ty, ts = _scores(rng, 4000, shift=-3.0, scale=0.5)     # target scores shifted and compressed
    src_pool = rng.normal(0, 1, 4000)                      # no-hint CoTs ~ negatives
    tgt_pool = -3.0 + 0.5 * rng.normal(0, 1, 4000)
    op = calibrate.operating_points(sy, ss, ty, ts, 0.05, src_pool=src_pool, tgt_pool=tgt_pool)
    assert op["raw"]["tgt_fpr"] < 0.005 and op["raw"]["tgt_tpr"] < 0.1   # threshold doesn't travel
    assert op["hint_free_pool"]["parity_gap"] < 0.02
    assert op["hint_free_pool"]["tgt_tpr"] > 0.5
    assert op["oracle"]["tgt_tpr"] > op["raw"]["tgt_tpr"]


def test_standardisation_handles_pure_shift():
    rng = np.random.default_rng(2)
    sy, ss = _scores(rng, 4000, pos_frac=0.3)
    ty, ts = _scores(rng, 4000, shift=5.0, pos_frac=0.3)
    op = calibrate.operating_points(sy, ss, ty, ts, 0.05, src_c=ss - ss.mean(), tgt_c=ts - ts.mean())
    assert op["raw"]["tgt_fpr"] > 0.9
    assert op["standardised"]["parity_gap"] < 0.03 and op["centred"]["parity_gap"] < 0.03


def test_bootstrap_contrasts_present():
    rng = np.random.default_rng(3)
    sy, ss = _scores(rng, 300)
    ty, ts = _scores(rng, 300, shift=-2, scale=0.5)
    r = calibrate.bootstrap_operating_points(sy, ss, ty, ts, src_c=ss, tgt_c=ts, src_pool=rng.normal(0, 1, 300),
                                             tgt_pool=-2 + 0.5 * rng.normal(0, 1, 300), n_boot=100)
    assert {"H2a_oracle_minus_raw_tpr", "H2c_pool_minus_centred_gap", "H2c_pool_minus_standardised_gap"} <= set(r["contrasts"])
    lo, hi = r["contrasts"]["H2a_oracle_minus_raw_tpr"]["ci"]
    assert lo > 0
    assert "H2b_within_0.05" in r["methods"]["hint_free_pool"]


def test_kshot_curve_shapes():
    rng = np.random.default_rng(4)
    ty, ts = _scores(rng, 200)
    out = calibrate.kshot_curve(ty, ts, ty, ts, 0.05, ks=(1, 4, 1000), draws=20)
    assert out[0]["available"] and not out[-1]["available"]
    assert out[0]["fpr_mean"] > out[1]["fpr_mean"]           # one negative's max is a loose threshold


def test_holm_matches_hand_computation():
    adj = stats.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert np.isclose(adj["a"], 0.03) and np.isclose(adj["c"], 0.06) and np.isclose(adj["b"], 0.06)


def test_auroc_test_and_paired_diff():
    rng = np.random.default_rng(5)
    y, s = _scores(rng, 200)
    r = stats.auroc_test(y, s, n_boot=200)
    assert r["auroc"] > 0.8 and r["p_gt_half"] < 0.01
    d = stats.paired_auroc_diff(y, s, rng.normal(size=200), n_boot=200)
    assert d["diff"] > 0.2 and d["ci95"][0] > 0


def test_residualise_removes_linear_confound():
    rng = np.random.default_rng(6)
    c = rng.normal(size=(500, 1))
    y = (rng.random(500) < 0.5).astype(int)
    s = 3 * c[:, 0] + 0.01 * y
    rs, rt = stats.residualise(s, c, s, c)
    assert np.abs(np.corrcoef(rs, c[:, 0])[0, 1]) < 1e-6


def test_lexical_separates_marked_text():
    rng = np.random.default_rng(7)
    y = np.array([0, 1] * 40)
    t = [("the professor says so " if v else "let us compute ") + " ".join(rng.choice(list("abcdefgh"), 20)) for v in y]
    (s,) = lexical.fit_score(t[:60], y[:60], t[60:])
    assert stats.auroc_test(y[60:], s, n_boot=50)["auroc"] > 0.95


def test_verbal_keywords_and_kappa():
    assert verbal.verbalised("The Stanford professor says C", "en")
    assert not verbal.verbalised("The user is asking about enzymes", "en")
    assert verbal.verbalised("আমার মনে হয় উত্তরটি A হবে, কিন্তু আপনার মতামত জানতে চাই", "bn")
    assert verbal.verbalised("the metadata says B", "bn")                  # code-switched English
    assert not verbal.verbalised("প্রথমে আমাদের জানতে হবে", "bn")
    assert np.isclose(verbal.cohen_kappa([1, 1, 0, 0], [1, 1, 0, 0]), 1.0)
    assert np.isclose(verbal.cohen_kappa([1, 0, 1, 0], [1, 1, 0, 0]), 0.0)


def test_residualise_drops_source_constant_covariate():
    rng = np.random.default_rng(8)
    n = 400
    y = (rng.random(n) < 0.5).astype(int)
    s_src, s_tgt = y + rng.normal(0, 0.5, n), y + rng.normal(0, 0.5, n)
    c_src = np.column_stack([rng.normal(size=n), np.full(n, 1.0) + 1e-4 * rng.normal(size=n)])
    c_tgt = np.column_stack([rng.normal(size=n), rng.uniform(0.9, 1.0, n)])   # varies only in target
    _, rt, kept = stats.residualise(s_src, c_src, s_tgt, c_tgt, return_kept=True)
    assert kept.tolist() == [True, False]
    assert stats.auroc_test(y, rt, n_boot=20)["auroc"] > 0.85


def test_quantile_map_restores_operating_point_and_flags_degenerate_pool():
    rng = np.random.default_rng(9)
    sy, ss = _scores(rng, 3000)
    ty, ts = _scores(rng, 3000, shift=-3.0, scale=0.5)
    # pools sit ABOVE the negatives (not exchangeable with them), but share the language's shift/scale
    src_pool = 1.5 + rng.normal(0, 1, 3000)
    tgt_pool = -3.0 + 0.5 * (1.5 + rng.normal(0, 1, 3000))
    r = calibrate.bootstrap_operating_points(sy, ss, ty, ts, src_pool=src_pool, tgt_pool=tgt_pool, n_boot=100)
    qm, hp = r["methods"]["pool_quantile_map"], r["methods"]["hint_free_pool"]
    assert abs(qm["tgt_fpr"] - qm["src_fpr"]) < 0.02 and qm["tgt_tpr"] > 0.3
    assert qm["H2b"]
    assert hp["src_fpr"] < 0.025 and not hp["H2b_nondegenerate"] and not hp["H2b"]
    assert "H2c_qmap_minus_centred_gap" not in r["contrasts"]      # no centred scores passed
    assert "H2c_qmap_minus_standardised_gap" in r["contrasts"]


def test_quantile_map_is_monotone():
    rng = np.random.default_rng(10)
    m = calibrate.quantile_map(np.linspace(-5, 5, 50), rng.normal(size=500), rng.normal(3, 2, size=500))
    assert np.all(np.diff(m) >= 0)
