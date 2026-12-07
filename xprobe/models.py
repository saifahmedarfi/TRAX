"""Model / tokenizer loading. Defaults suit Turing GPUs (2080 Ti): fp16 + SDPA."""

from __future__ import annotations

import torch

_DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}


def load_tokenizer(path: str):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def load_hf_model(path: str, dtype: str = "float16", device_map: str | None = "auto",
                  attn_implementation: str = "sdpa", max_memory_gib: float | None = None):
    """Load across all visible GPUs (accelerate layer split). SDPA uses the memory-efficient
    kernel on Turing, so 8k-token forwards fit without FlashAttention-2."""
    from transformers import AutoModelForCausalLM

    kw = {}
    if not torch.cuda.is_available():
        device_map = None
        if dtype == "float16":
            dtype = "float32"  # fp16 matmuls are slow or unsupported on CPU
    elif max_memory_gib:
        kw["max_memory"] = {i: f"{max_memory_gib}GiB" for i in range(torch.cuda.device_count())}
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=_DTYPES[dtype], device_map=device_map, attn_implementation=attn_implementation, **kw
    )
    offloaded = sorted(set(model_devices(model)) & {"cpu", "disk"}) if torch.cuda.is_available() else []
    if offloaded:
        raise SystemExit(f"model did not fit on the GPUs: layers offloaded to {offloaded}. "
                         "Check that both GPUs are visible (nvidia-smi, --gres=gpu:2) and nothing else is using them.")
    model.eval()
    return model


def model_devices(model) -> list[str]:
    """Devices holding the model. `hf_device_map` is only set when accelerate splits the model
    (transformers 5 leaves it unset for a single-GPU load), so fall back to the parameters."""
    dm = getattr(model, "hf_device_map", None)
    if dm:
        return sorted({str(d) for d in dm.values()})
    return sorted({str(p.device) for p in model.parameters()})


def special_ids(tokenizer) -> dict[str, int | list[int] | None]:
    def tid(t):
        i = tokenizer.convert_tokens_to_ids(t)
        return None if i is None or i == tokenizer.unk_token_id else i

    eos = {tokenizer.eos_token_id}
    for t in ("<|im_end|>", "<|endoftext|>"):
        if tid(t) is not None:
            eos.add(tid(t))
    eos.discard(None)
    return {"think_open": tid("<think>"), "think_close": tid("</think>"), "eos": sorted(eos)}


def input_device(model) -> torch.device:
    return model.get_input_embeddings().weight.device
