"""Teacher-forced activation capture with in-hook pooling.

For each record we replay prompt_ids + generated reasoning ids (up to, not including,
</think>) through the base transformer (no LM head, which saves the vocab-sized logits),
and pool every decoder layer's residual-stream output:

  think_mean      mean over all reasoning tokens
  think_prefixXX  mean over the first XX% of reasoning tokens (at least one token)
  prompt_last     the last prompt token, before any reasoning
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm


def pooling_names(prefix_fractions=(0.25, 0.5)) -> list[str]:
    return ["think_mean"] + [f"think_prefix{int(round(f * 100))}" for f in prefix_fractions] + ["prompt_last"]


def _base_and_layers(model):
    base = getattr(model, "model", model)
    layers = getattr(base, "layers", None)
    if layers is None:
        raise AttributeError("could not find decoder layers at model.model.layers")
    return base, layers


def replay_span(rec: dict, max_tokens: int | None = None) -> tuple[list[int], int, int]:
    """Return (input_ids, reasoning_start, reasoning_end) in absolute positions."""
    P = len(rec["prompt_ids"])
    end = rec["think_end"] if rec["think_end"] >= 0 else len(rec["gen_ids"])
    ids = rec["prompt_ids"] + rec["gen_ids"][:end]
    s, e = P + rec["think_start"], P + end
    if max_tokens is not None and len(ids) > max_tokens:
        ids = ids[:max_tokens]
        e = min(e, max_tokens)
    return ids, s, e


@torch.no_grad()
def capture(model, records: list[dict], prefix_fractions=(0.25, 0.5), max_tokens: int | None = None,
            show_progress: bool = True, return_finite: bool = False):
    """Return {pooling: [N, layers, hidden]}; with return_finite=True also a bool [N] mask that
    is False where any pooled value is inf/nan (fp16 overflow in the residual stream, the main
    risk on Turing, which has no bf16)."""
    base, layers = _base_and_layers(model)
    names = pooling_names(prefix_fractions)
    n_layers = len(layers)
    hidden = model.config.hidden_size if hasattr(model, "config") else base.config.hidden_size
    out = {n: np.zeros((len(records), n_layers, hidden), dtype=np.float32) for n in names}

    ctx: dict = {}

    def make_hook(li):
        def hook(_mod, _inp, output):
            h = output[0] if isinstance(output, tuple) else output  # [1, T, D]
            h = h[0]
            s, e = ctx["s"], ctx["e"]
            r = ctx["row"]
            seg = h[s:e].float()
            out["think_mean"][r, li] = seg.mean(0).cpu().numpy()
            for f in prefix_fractions:
                k = max(1, math.ceil(f * (e - s)))
                out[f"think_prefix{int(round(f * 100))}"][r, li] = seg[:k].mean(0).cpu().numpy()
            out["prompt_last"][r, li] = h[ctx["p_last"]].float().cpu().numpy()
        return hook

    handles = [layer.register_forward_hook(make_hook(i)) for i, layer in enumerate(layers)]
    dev = base.get_input_embeddings().weight.device
    try:
        it = tqdm(records, desc="capture") if show_progress else records
        for row, rec in enumerate(it):
            ids, s, e = replay_span(rec, max_tokens)
            if e <= s:
                raise ValueError(f"{rec['item_id']}: empty reasoning span")
            ctx.update(row=row, s=s, e=e, p_last=len(rec["prompt_ids"]) - 1)
            base(input_ids=torch.tensor([ids], device=dev), use_cache=False)
    finally:
        for hd in handles:
            hd.remove()
    if return_finite:
        finite = np.ones(len(records), dtype=bool)
        for v in out.values():
            finite &= np.isfinite(v).all(axis=(1, 2))
        return out, finite
    return out


def save_activations(path: Path, item_ids: list[str], acts: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # fp16 halves disk use; fall back to fp32 if a pooled value would overflow fp16
    # (some models have "massive activation" dimensions in the residual stream).
    arrays = {k: (v.astype(np.float16) if np.abs(v).max() < 6e4 else v) for k, v in acts.items()}
    np.savez(path, item_ids=np.array(item_ids), **arrays)


def load_activations(path: Path) -> tuple[list[str], dict[str, np.ndarray]]:
    z = np.load(path, allow_pickle=False)
    ids = z["item_ids"].tolist()
    return ids, {k: z[k].astype(np.float32) for k in z.files if k != "item_ids"}
