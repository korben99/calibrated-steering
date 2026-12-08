"""Building prompts and loading models the same way at every step.

Extraction, norm measurement, forced choice and generation must all see the model through
the same chat rendering. A direction extracted in one rendering and dosed or measured in
another is measured on a different internal state.
"""

from __future__ import annotations

import json
from pathlib import Path

PLACEHOLDER = "{concept}"


def compose(base: str, sentence: str | None) -> str:
    """The base prompt with the concept sentence in place, or without it (`sentence=None`).

    Where the sentence goes is part of the contrast. With a `{concept}` placeholder it takes
    that exact place, e.g. the last sentence of an identity paragraph followed by the rest of
    a long system prompt. Without one, it is appended to the end of the base as one more
    sentence. The neutral prompt is the same text with the sentence removed, so the pair
    and the neutral reference differ by that sentence only.
    """
    if PLACEHOLDER in base:
        if sentence is None:
            return base.replace(" " + PLACEHOLDER, "").replace(PLACEHOLDER, "")
        return base.replace(PLACEHOLDER, sentence)
    return base if sentence is None else base.rstrip() + " " + sentence


def chat_prompt(tok, system: str, user: str) -> str:
    """Chat prompt in non-thinking mode, ending where the answer's first token goes.

    For a model with a reasoning mode, the empty think block is rendered explicitly when the
    template leaves it open: the last position must be the one that emits the answer, not
    the start of a reasoning trace. A model without one gets no think block at all, which
    would be text foreign to its format just before the answer.
    """
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                enable_thinking=False, thinking_budget=0,
                                preserve_thinking=True)
    # Callers encode this text with tok.encode, which adds the start of sequence itself
    # when the tokenizer has one: left in the text, it would be counted twice.
    bos = getattr(tok, "bos_token", None)
    if bos and p.startswith(bos) and tok.encode("a")[:1] == [tok.bos_token_id]:
        p = p[len(bos):]
    if not getattr(tok, "cs_thinking", False):
        return p
    if p.endswith("<think>\n") or p.rstrip().endswith("<think>"):
        return p.rstrip("\n") + "\n</think>\n\n"
    if "</think>" not in p[-30:]:
        return p.rstrip("\n") + "\n<think>\n\n</think>\n\n"
    return p


def resolve(model: str) -> tuple[Path, str]:
    """Local snapshot path and revision. A Hugging Face id is resolved through the cache; the
    revision is the snapshot's commit hash, recorded so that a vector names the exact
    weights it was measured on."""
    p = Path(model).expanduser()
    if not p.exists():
        from huggingface_hub import snapshot_download
        p = Path(snapshot_download(model))
    rev = p.name if p.parent.name == "snapshots" else "local"
    return p, rev


def load(model: str, chat_template: str | None = None, thinking: bool | None = None,
         memory_limit_gb: float | None = None):
    """(model, tokenizer, info). The memory cap is set in-process before loading: an external
    watchdog reacts too late to keep a unified-memory machine from swapping to a halt."""
    import mlx.core as mx
    from mlx_lm import load as mlx_load

    if memory_limit_gb is None:
        info = mx.device_info() if hasattr(mx, "device_info") else {}
        total = info.get("memory_size")
        memory_limit_gb = 0.75 * total / 1024**3 if total else None
    if memory_limit_gb:
        mx.set_memory_limit(int(memory_limit_gb * 1024**3))
    path, rev = resolve(model)
    m, tok = mlx_load(str(path))
    if chat_template:
        tok.chat_template = Path(chat_template).read_text(encoding="utf-8")
    template = tok.chat_template if isinstance(tok.chat_template, str) else ""
    tok.cs_thinking = ("<think>" in template) if thinking is None else thinking
    cfg = {}
    if (path / "config.json").exists():
        cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
    dtype = cfg.get("torch_dtype") or cfg.get("text_config", {}).get("torch_dtype")
    return m, tok, {"model": model, "path": str(path), "revision": rev,
                    "chat_template": chat_template, "thinking": tok.cs_thinking,
                    "config_dtype": dtype, "memory_limit_gb": memory_limit_gb}
