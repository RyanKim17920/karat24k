r"""Tokenizer and chat prompts.

    <|system|>\nReasoning: on|off\n[system text\n]
    <|user|>\n{text}\n
    <|assistant|>\n<think></think>\n{answer}\n      an earlier answer, without its reasoning
    <|assistant|>\n                                 generation prompt with reasoning on
    <|assistant|>\n<think></think>\n                generation prompt with reasoning off

A prompt starts with <|endoftext|>, which opens the document. eval/chat_format.py has the full format with tools. The two must give the same
text, which tests/model/test_tokenizer.py checks.
"""

import os
import re

from tokenizers import Tokenizer

from karat.config import ASSISTANT, END_OF_TEXT, END_THINK, SYSTEM, THINK, USER

STOP_IDS = (END_OF_TEXT, USER, SYSTEM, ASSISTANT)
MARKERS = ("<|system|>", "<|user|>", "<|assistant|>", "<|endoftext|>", "<think>", "</think>", "<|bos|>", "<|pad|>")


def load_tokenizer(path):
    """path: tokenizer.json, or a folder that has it directly or in tokenizer/."""
    if os.path.isdir(path):
        places = [os.path.join(path, "tokenizer.json"), os.path.join(path, "tokenizer", "tokenizer.json")]
        path = next((p for p in places if os.path.exists(p)), None)
        if path is None:
            raise FileNotFoundError(f"no tokenizer.json at {' or '.join(places)}")
    tokenizer = Tokenizer.from_file(str(path))
    # Chat markers are recognised in text. The other special tokens are not: "<|endoftext|>" in a text stays plain text.
    tokenizer.encode_special_tokens = True
    tokenizer.no_padding()
    tokenizer.no_truncation()
    markers = [tokenizer.token_to_id(t) for t in ("<|endoftext|>", "<|system|>", "<|user|>", "<|assistant|>", "<think>", "</think>")]
    if markers != [END_OF_TEXT, SYSTEM, USER, ASSISTANT, THINK, END_THINK]:
        raise ValueError(f"{path} is not the Karat tokenizer: control ids {markers}")
    return tokenizer


def clean(text):
    """Remove control markers from the text of a message, in the order of eval/chat_format.py. Repeated until nothing changes, because a
    removal can join the text around it to a new marker."""
    before = None
    while text != before:
        before = text
        for marker in MARKERS:
            text = text.replace(marker, "")
        text = re.sub(r"<\|reserved_\d+\|>", "", text)
    return text.strip()


def render_chat(messages, reasoning=True):
    """messages: [{"role": "system" | "user" | "assistant", "content": text}]. Returns the prompt text for the next assistant turn."""
    system = [f"Reasoning: {'on' if reasoning else 'off'}"]
    turns = []
    for message in messages:
        if message.get("tool_calls"):
            raise ValueError("tool calls need render_prompt in eval/chat_format.py")
        role, text = message["role"], clean(message.get("content") or "")
        if role == "system":
            system += [text] if text else []
        elif role == "user":
            turns.append(f"<|user|>\n{text}\n")
        elif role == "assistant":
            turns.append(f"<|assistant|>\n<think></think>\n{text}\n")
        else:
            raise ValueError(f"unknown role {role!r}")
    return "<|system|>\n" + "\n".join(system) + "\n" + "".join(turns) + "<|assistant|>\n" + ("" if reasoning else "<think></think>\n")


def encode_prompt(tokenizer, text):
    """<|endoftext|> followed by the token ids of `text`."""
    return [END_OF_TEXT] + tokenizer.encode(text, add_special_tokens=False).ids


def decode(tokenizer, ids):
    return tokenizer.decode(list(ids), skip_special_tokens=False)
