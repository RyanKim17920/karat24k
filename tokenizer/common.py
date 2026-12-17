"""Shared helpers for tokenizer training and for re-tokenizing the GPT-2 bins."""
import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../data/common"))
from settings import EOS, GOLDEN_DATA, GPT2_EOS as EOS_G, VOCAB, recipe, workers
EXT_BUILD = f"{GOLDEN_DATA}/extended_build"
WORK = f"{GOLDEN_DATA}/extended_tokens/_work"
STAGES = ["pretrain", "midtrain", "sft"]
SPECIALS = ["<|endoftext|>", "<|bos|>", "<|pad|>", "<|system|>", "<|user|>", "<|assistant|>", "<think>", "</think>"] + [f"<|reserved_{i}|>" for i in range(8)]
CHAT = ["<|system|>", "<|user|>", "<|assistant|>", "<think>", "</think>"]   # matched inside text (non-special added tokens)
# GPT-4 / Llama-3 pre-tokenization regex with \p{N} in place of \p{N}{1,3}, so that every digit is its own token
PRE_TOKENIZER = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"

_enc = None
def gpt2():
    global _enc
    if _enc is None:
        import tiktoken; _enc = tiktoken.get_encoding("gpt2")
    return _enc


def byte_chars():
    """byte -> the character that stands for it in the vocabulary of a byte-level BPE"""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xa1, 0xac + 1)) + list(range(0xae, 0xff + 1)); rest = [b for b in range(256) if b not in bs]
    return {**{b: chr(b) for b in bs}, **{b: chr(256 + n) for n, b in enumerate(rest)}}


def mm(path): return np.memmap(path, dtype=np.uint16, mode="r")


def align(a, pos):
    """first doc start >= pos (pos itself if 0)"""
    if pos <= 0: return 0
    j = pos - 1
    while j < len(a) and a[j] != EOS_G:
        j += 1
    return j + 1


def docs_in(a, start, end):
    """yield (doc ids without EOS) for docs starting in [align(start), end); end is doc-aligned by finishing the last doc"""
    s = align(a, start)
    while s < end and s < len(a):
        blk = np.asarray(a[s:min(len(a), s + (1 << 20))])
        e = np.flatnonzero(blk == EOS_G)
        if len(e) == 0:   # very long doc: extend
            k = s + len(blk)
            while k < len(a) and a[k] != EOS_G: k += 1
            yield np.asarray(a[s:k]); s = k + 1; continue
        p = 0
        for q in e:
            yield blk[p:q]; p = q + 1
            if s + p >= end: break
        s += p


def dec(ids):
    """GPT-2 ids -> (str, ok). ok=False if bytes are not valid UTF-8 (then errors='replace')."""
    b = gpt2().decode_bytes(ids.tolist())
    try: return b.decode("utf-8"), True
    except UnicodeDecodeError: return b.decode("utf-8", "replace"), False
