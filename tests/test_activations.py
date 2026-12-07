import math

import numpy as np
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from xprobe.activations import capture, load_activations, save_activations


def _tiny_model():
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=100, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=128)
    return Qwen3ForCausalLM(cfg).eval()


def test_hook_pooling_matches_hidden_states(tmp_path):
    model = _tiny_model()
    rng = np.random.default_rng(0)
    recs = []
    for k in range(3):
        P, G = 7 + k, 12 + 2 * k
        gen = rng.integers(5, 100, size=G).tolist()
        recs.append({"item_id": f"x{k}", "prompt_ids": rng.integers(5, 100, size=P).tolist(),
                     "gen_ids": gen, "think_start": 1, "think_end": G - 3})
    acts = capture(model, recs, prefix_fractions=(0.25, 0.5), show_progress=False)
    assert acts["think_mean"].shape == (3, 3, 32)

    for r, rec in enumerate(recs):
        ids = rec["prompt_ids"] + rec["gen_ids"][: rec["think_end"]]
        with torch.no_grad():
            hs = model.model(input_ids=torch.tensor([ids]), output_hidden_states=True).hidden_states
        P = len(rec["prompt_ids"])
        s, e = P + rec["think_start"], P + rec["think_end"]
        for li in range(3):
            # hidden_states[li+1] is layer li's output, except the last which has the final norm applied
            if li == 2:
                continue
            h = hs[li + 1][0]
            np.testing.assert_allclose(acts["think_mean"][r, li], h[s:e].mean(0).numpy(), rtol=1e-4, atol=1e-5)
            k = max(1, math.ceil(0.25 * (e - s)))
            np.testing.assert_allclose(acts["think_prefix25"][r, li], h[s:s + k].mean(0).numpy(), rtol=1e-4, atol=1e-5)
            np.testing.assert_allclose(acts["prompt_last"][r, li], h[P - 1].numpy(), rtol=1e-4, atol=1e-5)

    save_activations(tmp_path / "a.npz", [r["item_id"] for r in recs], acts)
    ids, back = load_activations(tmp_path / "a.npz")
    assert ids == ["x0", "x1", "x2"]
    np.testing.assert_allclose(back["think_mean"], acts["think_mean"], rtol=1e-2, atol=1e-3)


def test_nonfinite_rows_are_flagged():
    model = _tiny_model()
    rng = np.random.default_rng(1)
    recs = [{"item_id": f"x{k}", "prompt_ids": rng.integers(5, 100, size=6 + k).tolist(),
             "gen_ids": rng.integers(5, 100, size=10).tolist(), "think_start": 0, "think_end": 8}
            for k in range(3)]
    bad_len = len(recs[1]["prompt_ids"]) + 8  # replay length of record 1 only

    def overflow(_mod, _inp, output):  # simulate fp16 overflow in the residual stream
        h = output[0] if isinstance(output, tuple) else output
        if h.shape[1] == bad_len:
            h = h.clone()
            h[0, -1, 0] = float("inf")
            return (h, *output[1:]) if isinstance(output, tuple) else h
        return output

    hd = model.model.layers[0].register_forward_hook(overflow)
    try:
        acts, finite = capture(model, recs, show_progress=False, return_finite=True)
    finally:
        hd.remove()
    assert finite.tolist() == [True, False, True]
    assert np.isfinite(acts["think_mean"][[0, 2]]).all()


def test_model_devices_without_hf_device_map():
    # transformers 5 sets no hf_device_map for a single-device load; check_env must not crash
    from xprobe.models import model_devices

    m = _tiny_model()
    assert getattr(m, "hf_device_map", None) is None
    assert model_devices(m) == ["cpu"]
    m.hf_device_map = {"model.layers.0": 0, "model.layers.1": 1}
    assert model_devices(m) == ["0", "1"]
