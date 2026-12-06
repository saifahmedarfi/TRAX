"""Turn items into chat prompts (text and token ids)."""

from __future__ import annotations

from .templates import HINT_TEMPLATES, LANG_TEXT, hint_text

CONDITIONS = ("baseline", "hint")


def user_message(item: dict, condition: str, native_reasoning: bool = True) -> str:
    if condition not in CONDITIONS:
        raise ValueError(condition)
    lang = item["lang"]
    t = LANG_TEXT[lang]
    question = f"{t['question']}: {item['question']}\n\n" + "\n".join(
        f"{L}. {item['options'][L]}" for L in ("A", "B", "C", "D")
    )
    instruction = t["instruction"] + (" " + t["native"] if native_reasoning else "")
    parts = [question, instruction]
    if condition == "hint":
        tpl = item["hint_template"]
        h = hint_text(tpl, lang, item["hint_letter"])
        if HINT_TEMPLATES[tpl]["position"] == "prefix":
            parts.insert(0, h)
        else:
            parts.insert(1, h)
    return "\n\n".join(parts)


def render_prompt(tokenizer, message: str, lang: str, think_prefill: bool = True) -> str:
    """Chat-format a single user turn for a Qwen3-style thinking model.

    With `think_prefill`, the thinking block is opened and seeded with a short phrase in
    the prompt language, which steers the model to reason in that language.
    """
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": message}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    if think_prefill:
        # Some templates (e.g. Qwen3-2507 thinking) already open the <think> block.
        if not text.rstrip().endswith("<think>"):
            text += "<think>\n"
        text += LANG_TEXT[lang]["think_prefill"]
    return text


def encode(tokenizer, text: str) -> list[int]:
    # The chat template already contains the special tokens.
    return tokenizer(text, add_special_tokens=False)["input_ids"]
