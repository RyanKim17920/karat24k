"""Scores replies of the single-turn domains math, code and if. Tool-use episodes are scored by their environment (rl/environments).

Order: remove end-of-text markers (optional), give 0 to unfinished or looping replies, then apply the reward of the item's domain.
"""
from __future__ import annotations

from rl.rewards import code, ifeval, loops, math

EOS_TEXT = ("<|endoftext|>", "<|im_end|>", "<|eot_id|>", "</s>")


def strip_markers(text: str) -> str:
    """Drop end-of-text markers (and the white space after them) from the end of a reply. The decoded reply still has the marker, and
    checks that look at the end of the text or parse all of it, such as structured outputs, always fail on it."""
    while text:
        stripped = text.rstrip()
        marker = next((m for m in EOS_TEXT if stripped.endswith(m)), None)
        if marker is None:
            break
        text = stripped[:-len(marker)]
    return text


def score_batch(items, texts, finishes, metas, strip_eos: bool) -> list[dict]:
    """One dict(reward, success, parts) per reply. finishes: "eos", "stop" or "length". metas: dict(token_ids=...), the sampled ids, used for
    an exact loop check (the text is used when they are missing). Code replies run in parallel in the sandbox.
    configs/rl_math.json and configs/rl_agentic_code.json set strip_eos to false."""
    out: list = [None] * len(items)
    code_rows = []
    for i, (item, text, finish, meta) in enumerate(zip(items, texts, finishes, metas, strict=True)):
        meta = meta or {}
        if not meta.get("math_strict", True):
            raise ValueError("only math_strict = true is supported: the answer must be in the last \\boxed{}")
        if strip_eos:
            text = strip_markers(text)
        ids = meta.get("token_ids")
        bad, reason = loops.is_degenerate(text if ids is None else ids, finish)
        if bad:
            out[i] = {"reward": 0.0, "success": False, "parts": {"degenerate": reason}}
        elif item["domain"] == "code":
            code_rows.append((i, text))
        elif item["domain"] == "math":
            out[i] = math.score(item, text)
        elif item["domain"] == "if":
            out[i] = ifeval.score(item, text)
        else:
            raise ValueError(f"unknown domain {item['domain']!r}")
    for (i, _), res in zip(code_rows, code.score_batch([items[i] for i, _ in code_rows], [t for _, t in code_rows])):
        out[i] = res
    for res in out:
        res["parts"].setdefault("degenerate", "")
    return out
