"""Chat template used by the RL pools, the sampler and the training environments.

The format has one implementation, eval/chat_format.py, so training prompts and evaluation prompts have the same token ids. This
module re-exports it and loads the repository's tokenizer on first use.
"""
from __future__ import annotations

from pathlib import Path

from eval import chat_format
from eval.chat_format import (  # noqa: F401  (re-exported)
    ASSISTANT_ID, BOS_ID, CALL_JSON, EMPTY_THINK, ENDTHINK_ID, EOS_ID, PAD_ID, PREAMBLE, ROLE_FMT, STOP_IDS, SYSTEM_ID, THINK_ID, USER_ID,
    assistant_text, call_json, clean, gen_prompt, norm_tool, parse_tool_calls, render_prompt, render_turns, set_tokenizer, split_think,
    system_turn, tool_response_turn, tools_block)

TOKENIZER_PATH = Path(__file__).resolve().parents[1] / "tokenizer" / "tokenizer.json"


def tokenizer():
    """The loaded tokenizer. set_tokenizer(path) selects another file, otherwise TOKENIZER_PATH is loaded."""
    if chat_format._TOKENIZER is None:
        set_tokenizer(TOKENIZER_PATH)
    return chat_format.tokenizer()


def encode(text: str) -> list[int]:
    return tokenizer().encode(text, add_special_tokens=False).ids


def encode_batch(texts: list[str]) -> list[list[int]]:
    return [e.ids for e in tokenizer().encode_batch(texts, add_special_tokens=False)]
