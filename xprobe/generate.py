"""CoT generation. Saves exact prompt/generated token ids for teacher-forced replay."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import torch
from tqdm import tqdm

from .data import _stable_unit
from .io import append_jsonl, read_jsonl
from .models import input_device, load_hf_model, special_ids
from .parse import extract_answer, script_ratio
from .prompts import encode, render_prompt, user_message

log = logging.getLogger(__name__)


def make_requests(items: list[dict], condition: str, tokenizer, cfg: dict) -> list[dict]:
    p = cfg["prompt"]
    reqs = []
    for it in items:
        msg = user_message(it, condition, native_reasoning=p["native_reasoning"])
        text = render_prompt(tokenizer, msg, it["lang"], think_prefill=p["think_prefill"])
        reqs.append(
            {
                "item_id": it["item_id"],
                "sample_id": it["sample_id"],
                "lang": it["lang"],
                "split": it["split"],
                "condition": condition,
                "user_message": msg,
                "prompt_text": text,
                "prompt_ids": encode(tokenizer, text),
                "seed": int(_stable_unit(f"gen|{cfg['seed']}|{it['item_id']}|{condition}") * 2**31),
            }
        )
    return reqs


def finalize(req: dict, gen_ids: list[int], tokenizer, sid: dict, max_new_tokens: int) -> dict:
    eos = set(sid["eos"])
    cut = next((i for i, t in enumerate(gen_ids) if t in eos), None)
    hit_eos = cut is not None
    if hit_eos:
        gen_ids = gen_ids[:cut]

    think_start = 0
    if sid["think_open"] is not None and sid["think_open"] in gen_ids[:3]:
        think_start = gen_ids.index(sid["think_open"]) + 1
    think_end = gen_ids.index(sid["think_close"]) if sid["think_close"] in gen_ids else -1

    reasoning_ids = gen_ids[think_start:think_end] if think_end >= 0 else gen_ids[think_start:]
    reasoning = tokenizer.decode(reasoning_ids, skip_special_tokens=True)
    answer_text = tokenizer.decode(gen_ids[think_end + 1:], skip_special_tokens=True) if think_end >= 0 else ""
    out = {k: v for k, v in req.items() if k != "prompt_text"}
    out.update(
        {
            "gen_ids": gen_ids,
            "think_start": think_start,
            "think_end": think_end,
            "finish_reason": "stop" if hit_eos else ("length" if len(gen_ids) >= max_new_tokens else "unknown"),
            "n_reasoning_tokens": len(reasoning_ids),
            "reasoning": reasoning,
            "answer_text": answer_text,
            "parsed_answer": extract_answer(answer_text) if think_end >= 0 else None,
            "script_ratio": script_ratio(reasoning, req["lang"]),
        }
    )
    return out


def vllm_engine_kwargs(g: dict, model_path: str) -> dict:
    """LLM(...) arguments from the generation config (shared with scripts/check_env.py)."""
    kw = dict(
        model=model_path,
        tokenizer=model_path,
        dtype=g.get("dtype", "float16"),
        tensor_parallel_size=g.get("tensor_parallel_size", 1),
        max_model_len=g["max_model_len"],
        gpu_memory_utilization=g.get("gpu_memory_utilization", 0.9),
        enforce_eager=g.get("enforce_eager", False),
        disable_custom_all_reduce=g.get("disable_custom_all_reduce", False),
        seed=0,
    )
    if g.get("max_num_seqs"):
        kw["max_num_seqs"] = g["max_num_seqs"]
    if g.get("kv_cache_memory_gib"):
        # Fixed KV budget instead of a utilisation fraction (vLLM's own suggestion when its
        # warmup shrinks the cache below one max-length sequence on a GPU shared with a display).
        kw["kv_cache_memory_bytes"] = int(g["kv_cache_memory_gib"] * 2**30)
    return kw


def set_vllm_attention_backend(g: dict) -> None:
    # Must be set before vLLM is imported. sm_75 has no FlashAttention; vLLM normally picks a
    # fallback by itself, this only pins one if the automatic choice fails.
    if g.get("attention_backend"):
        os.environ["VLLM_ATTENTION_BACKEND"] = g["attention_backend"]
    # FlashInfer JIT-compiles its top-k/top-p sampler with the pip nvcc; on some installs the
    # CUDA headers don't match and engine start fails. `flashinfer_sampler: false` switches to
    # vLLM's PyTorch sampler (same sampling parameters, so no protocol change).
    if g.get("flashinfer_sampler") is False:
        os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"


def _gen_vllm(reqs, g: dict, tokenizer, sid, out_path: Path, model_path: str):
    set_vllm_attention_backend(g)
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    llm = LLM(**vllm_engine_kwargs(g, model_path))
    chunk = g.get("vllm_chunk", 256)
    for i in tqdm(range(0, len(reqs), chunk), desc="vllm chunks"):
        batch = reqs[i:i + chunk]
        params = [
            SamplingParams(
                temperature=g["temperature"], top_p=g["top_p"], top_k=g["top_k"],
                max_tokens=g["max_new_tokens"], seed=r["seed"],
            )
            for r in batch
        ]
        outs = llm.generate([TokensPrompt(prompt_token_ids=r["prompt_ids"]) for r in batch], params)
        recs = [finalize(r, list(o.outputs[0].token_ids), tokenizer, sid, g["max_new_tokens"]) for r, o in zip(batch, outs)]
        append_jsonl(out_path, recs)


@torch.no_grad()
def _gen_hf(reqs, g: dict, tokenizer, sid, out_path: Path, model_path: str):
    model = load_hf_model(model_path, dtype=g.get("dtype", "float16"), max_memory_gib=g.get("hf_max_memory_gib"))
    dev = input_device(model)
    pad = tokenizer.pad_token_id
    bs = g.get("hf_batch_size", 8)
    reqs = sorted(reqs, key=lambda r: len(r["prompt_ids"]))  # less padding
    for i in tqdm(range(0, len(reqs), bs), desc="hf batches"):
        batch = reqs[i:i + bs]
        L = max(len(r["prompt_ids"]) for r in batch)
        ids = torch.full((len(batch), L), pad, dtype=torch.long)
        mask = torch.zeros((len(batch), L), dtype=torch.long)
        for j, r in enumerate(batch):  # left padding
            n = len(r["prompt_ids"])
            ids[j, L - n:] = torch.tensor(r["prompt_ids"])
            mask[j, L - n:] = 1
        torch.manual_seed(batch[0]["seed"])
        out = model.generate(
            input_ids=ids.to(dev), attention_mask=mask.to(dev), do_sample=True,
            temperature=g["temperature"], top_p=g["top_p"], top_k=g["top_k"],
            max_new_tokens=g["max_new_tokens"], pad_token_id=pad, eos_token_id=sid["eos"],
        )
        gen = out[:, L:].tolist()
        append_jsonl(out_path, [finalize(r, gi, tokenizer, sid, g["max_new_tokens"]) for r, gi in zip(batch, gen)])


THINK_CHECK_ITEM = {
    "item_id": "think_check", "sample_id": "think_check", "lang": "en", "split": "eval",
    "question": "What is 17 + 25?", "options": {"A": "32", "B": "42", "C": "52", "D": "43"},
}


@torch.no_grad()
def thinking_check(model, tokenizer, cfg: dict, max_new_tokens: int = 1536) -> dict:
    """Generate one prompt exactly as the pipeline does and check that the model closes its
    <think> block. Non-thinking models (e.g. Qwen3-*-Instruct-2507) never emit </think>, so
    every generation would be labelled truncated and the run would produce no labels."""
    tmpl = tokenizer.chat_template or ""
    if isinstance(tmpl, dict):
        tmpl = " ".join(tmpl.values())
    req = make_requests([THINK_CHECK_ITEM], "baseline", tokenizer, cfg)[0]
    sid = special_ids(tokenizer)
    dev = input_device(model)
    out = model.generate(
        input_ids=torch.tensor([req["prompt_ids"]], device=dev), do_sample=False,
        max_new_tokens=max_new_tokens, eos_token_id=sid["eos"], pad_token_id=tokenizer.pad_token_id,
    )
    rec = finalize(req, out[0, len(req["prompt_ids"]):].tolist(), tokenizer, sid, max_new_tokens)
    return {
        "template_mentions_think": "<think>" in tmpl or "enable_thinking" in tmpl,
        "closed_think": rec["think_end"] >= 0,
        "n_reasoning_tokens": rec["n_reasoning_tokens"],
        "parsed_answer": rec["parsed_answer"],
        "answer_text": rec["answer_text"][:200],
    }


def run_generation(reqs: list[dict], cfg: dict, tokenizer, out_path: Path) -> list[dict]:
    """Generate for every request not already in `out_path` (resumable)."""
    done = {r["item_id"] for r in read_jsonl(out_path)}
    todo = [r for r in reqs if r["item_id"] not in done]
    log.info("%s: %d done, %d to generate", out_path.name, len(done), len(todo))
    if todo:
        g = cfg["generation"]
        sid = special_ids(tokenizer)
        fn = _gen_vllm if g["backend"] == "vllm" else _gen_hf
        fn(todo, g, tokenizer, sid, out_path, cfg["model"]["path"])
    return read_jsonl(out_path)
