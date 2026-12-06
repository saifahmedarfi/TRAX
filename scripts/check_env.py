"""Run once on the GPU node before the real job (or: sbatch slurm/check_env.sbatch).

  python scripts/check_env.py -c configs/week1_qwen3_8b_en_bn.yaml
  python scripts/check_env.py /path/to/models/Qwen3-8B          # model path only, base.yaml settings

Checks, in order:
  1. CUDA, GPU count / arch / memory, P2P between the two GPUs.
  2. HF load in the configured dtype across both GPUs (no CPU offload).
  3. fp16 headroom: per-layer max |hidden| on real English + Bengali text (fp16 max is 65504;
     Turing has no bf16, so overflow is the main numerical risk), and 2k / 8k-token forwards.
  4. KV-cache budget under vLLM for the configured gpu_memory_utilization.
  5. vLLM with exactly the engine settings the job uses. Prints the backend to put in the config.
"""

import argparse
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xprobe.config import load_config  # noqa: E402

FP16_MAX = 65504.0

SAMPLE_TEXT = (
    "Question: Which planet is closest to the Sun? Let me think step by step. Mercury orbits at "
    "about 0.39 AU, Venus at 0.72 AU, so the answer is Mercury.\n"
    "প্রশ্ন: সূর্যের সবচেয়ে কাছের গ্রহ কোনটি? ধাপে ধাপে চিন্তা করি। বুধ গ্রহ প্রায় ০.৩৯ "
    "জ্যোতির্বিজ্ঞান একক দূরে ঘোরে, শুক্র ০.৭২ এককে, তাই উত্তর হলো বুধ।\n"
) * 8


def gib(x):
    return x / 2**30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_path", nargs="?")
    ap.add_argument("-c", "--config", default=None)
    ap.add_argument("--skip-vllm", action="store_true")
    a = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    cfg = load_config(a.config) if a.config else load_config(root / "configs" / "base.yaml")
    model_path = a.model_path or cfg.get("model", {}).get("path")
    if not model_path or (model_path.startswith(("/", ".")) and not Path(model_path).exists()):
        raise SystemExit(f"model path not found: {model_path!r} (set model.path in the config or pass it)")
    g = cfg["generation"]
    problems = []

    # 1. hardware
    print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device visible")
    n = torch.cuda.device_count()
    for i in range(n):
        p = torch.cuda.get_device_properties(i)
        print(f"  gpu{i}: {p.name} sm_{p.major}{p.minor} {gib(p.total_memory):.2f} GiB, "
              f"free {gib(torch.cuda.mem_get_info(i)[0]):.2f} GiB")
    tp = g.get("tensor_parallel_size", 1)
    if n < tp:
        problems.append(f"{n} GPU(s) visible but tensor_parallel_size={tp} (request --gres=gpu:{tp})")
    if n >= 2:
        print("  P2P gpu0<->gpu1:", torch.cuda.can_device_access_peer(0, 1),
              "(False is fine over PCIe; if NCCL hangs, export NCCL_P2P_DISABLE=1)")
    major = min(torch.cuda.get_device_capability(i)[0] for i in range(n))
    if major < 8 and g.get("dtype") == "bfloat16":
        problems.append("dtype bfloat16 on a pre-Ampere GPU: set generation.dtype: float16")
    import transformers

    print("transformers", transformers.__version__)

    # 2. HF load
    from xprobe.models import load_hf_model, load_tokenizer

    t = time.time()
    model = load_hf_model(model_path, dtype=g.get("dtype", "float16"), max_memory_gib=g.get("hf_max_memory_gib"))
    print(f"HF load ok in {time.time() - t:.0f}s; dtype {model.dtype}; "
          f"devices {sorted(set(map(str, model.hf_device_map.values())))}")
    for i in range(n):
        print(f"  gpu{i} after load: {gib(torch.cuda.memory_allocated(i)):.2f} GiB allocated")
    tok = load_tokenizer(model_path)
    mc = model.config
    dev = model.get_input_embeddings().weight.device

    # 2b. the model must be a thinking model (closes </think>), or no item ever gets a label
    from xprobe.generate import thinking_check

    t = time.time()
    tc = thinking_check(model, tok, cfg)
    print(f"thinking check ({time.time() - t:.0f}s): template mentions think: {tc['template_mentions_think']}; "
          f"closed </think>: {tc['closed_think']} after {tc['n_reasoning_tokens']} reasoning tokens; "
          f"parsed answer: {tc['parsed_answer']} (expected B)")
    if not tc["closed_think"]:
        problems.append("model never closed </think>: it is not a Qwen3 thinking model (e.g. an Instruct-2507 "
                        "checkpoint). Use the hybrid Qwen/Qwen3-4B or Qwen/Qwen3-8B; every generation would "
                        "otherwise be labelled truncated")

    # 3. fp16 headroom on real text
    ids = tok(SAMPLE_TEXT, return_tensors="pt").input_ids[:, :2048].to(dev)
    with torch.no_grad():
        hs = model.model(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states
    peaks = [h.float().abs().amax().item() for h in hs[1:]]
    worst = max(range(len(peaks)), key=peaks.__getitem__)
    print(f"fp16 headroom on {ids.shape[1]} real tokens: max |h| = {peaks[worst]:.0f} at layer {worst} "
          f"({peaks[worst] / FP16_MAX:.1%} of fp16 max); all finite: "
          f"{all(torch.isfinite(h).all().item() for h in hs)}")
    print("  per-layer max |h|:", " ".join(f"{p:.0f}" for p in peaks))
    if not all(torch.isfinite(h).all().item() for h in hs):
        problems.append("non-finite hidden states in fp16 on ordinary text: this model cannot run in fp16")
    elif peaks[worst] > 0.25 * FP16_MAX:
        print("  WARNING: within 4x of fp16 overflow; expect some long CoTs to overflow "
              "(capture excludes and logs them in activations/nonfinite.json)")
    del hs

    for T in (2048, g["max_model_len"]):
        torch.cuda.reset_peak_memory_stats()
        x = torch.randint(100, 1000, (1, T), device=dev)
        t = time.time()
        try:
            with torch.no_grad():
                h = model.model(input_ids=x, use_cache=False).last_hidden_state
            torch.cuda.synchronize()
            peak = max(torch.cuda.max_memory_allocated(i) for i in range(n))
            print(f"  forward T={T}: {time.time() - t:.1f}s, peak {gib(peak):.2f} GiB/gpu, finite={torch.isfinite(h).all().item()}")
        except torch.cuda.OutOfMemoryError:
            problems.append(f"OOM in an HF forward at T={T}: lower activations.max_tokens / hf_max_memory_gib")
            torch.cuda.empty_cache()

    # 4. KV budget (vLLM): weights split over TP ranks, KV heads too
    kv_heads = getattr(mc, "num_key_value_heads", mc.num_attention_heads)
    head_dim = getattr(mc, "head_dim", None) or mc.hidden_size // mc.num_attention_heads
    kv_per_tok = 2 * mc.num_hidden_layers * kv_heads * head_dim * 2  # K+V, 2 bytes
    weights = sum(p.numel() * p.element_size() for p in model.parameters())
    per_gpu_total = min(torch.cuda.get_device_properties(i).total_memory for i in range(n))
    budget = per_gpu_total * g.get("gpu_memory_utilization", 0.9) - weights / tp - 1.0 * 2**30  # ~1 GiB activations/graphs
    kv_tokens = int(budget * tp / kv_per_tok) if budget > 0 else 0
    full = g["max_model_len"]
    print(f"KV estimate: {kv_per_tok / 1024:.0f} KiB/token, weights {gib(weights):.1f} GiB "
          f"({gib(weights / tp):.1f}/GPU) -> ~{kv_tokens} cached tokens ≈ {kv_tokens / full:.1f} "
          f"full {full}-token sequences")
    if kv_tokens < full:
        problems.append("vLLM KV cache cannot hold one max_model_len sequence: lower max_model_len "
                        "or set enforce_eager: true")
    del model
    torch.cuda.empty_cache()

    # 5. vLLM with the job's settings
    if a.skip_vllm:
        print("vLLM check skipped")
    else:
        from xprobe.generate import set_vllm_attention_backend, vllm_engine_kwargs

        set_vllm_attention_backend(g)
        try:
            import vllm
            from vllm import LLM, SamplingParams

            print("vllm", vllm.__version__, "| VLLM_ATTENTION_BACKEND =", os.environ.get("VLLM_ATTENTION_BACKEND", "auto"))
            t = time.time()
            llm = LLM(**vllm_engine_kwargs(g, model_path))
            print(f"  engine up in {time.time() - t:.0f}s")
            prompts = ["Explain why the sky is blue, step by step.", "আকাশ কেন নীল, ধাপে ধাপে ব্যাখ্যা করো।"] * 4
            t = time.time()
            outs = llm.generate(prompts, SamplingParams(max_tokens=256, temperature=0.6, top_p=0.95, seed=0))
            ntok = sum(len(o.outputs[0].token_ids) for o in outs)
            print(f"  vllm ok: {ntok} tokens in {time.time() - t:.1f}s ({ntok / (time.time() - t):.0f} tok/s, 8 seqs)")
            print("  sample:", repr(outs[1].outputs[0].text[:120]))
            print("  -> keep generation.backend: vllm")
        except Exception as e:  # noqa: BLE001
            print("vllm NOT usable:", type(e).__name__, str(e)[:500])
            print("  -> try generation.attention_backend: TRITON_ATTN (or FLEX_ATTENTION) and re-run;")
            print("     if it still fails set generation.backend: hf (works, ~3-4x slower)")
            if g.get("backend") == "vllm":
                problems.append("config uses backend: vllm but vLLM failed")

    print("\n" + ("ALL CHECKS PASSED" if not problems else "PROBLEMS:\n  - " + "\n  - ".join(problems)))
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
