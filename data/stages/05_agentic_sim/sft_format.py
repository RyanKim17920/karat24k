"""SFT rendering of agentic_sim records: record -> segments with a loss mask -> token ids.

Record: dict(src, id, sub, sys, tools=[normalized tool], turns=[dict(role=user|assistant|tool, content, calls, think, train)], gen, lic).

    <|system|>\\nReasoning: on|off\\n{tools block}\\n                  mask 0
    <|user|>\\n{text}\\n                                            mask 0
    <|assistant|>\\n<think></think>\\n | {answer}\\n                 mask 0 | 1      reasoning off, and every turn before the last user message
    <|assistant|>\\n | <think>\\n{note}\\n</think>\\n{answer}\\n        mask 0 | 1      reasoning on, the turns after the last user message
    <|user|>\\n<tool_response>\\n{result}\\n</tool_response>\\n       mask 0
    <|endoftext|>                                                 mask 1

With reasoning on, earlier assistant turns get mask 0. A turn with train=False (the wrong call of an own-mistake step) always gets mask 0.
stop_mask then sets mask 1 on the <|user|> token that ends a supervised assistant turn, because generation stops there.

Segments are tokenized one by one. Every boundary is a special id or falls between a newline and a non-space character, where the
pre-tokenizer always splits, so the ids equal those of the whole text (check_roundtrip).
"""
import hashlib, sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from eval.chat_format import ASSISTANT_ID, CALL_JSON, ENDTHINK_ID, EOS_ID, PREAMBLE, SYSTEM_ID, THINK_ID, USER_ID, call_json, tool_py  # noqa: E402
from eval.chat_format import norm_tool as _norm_tool  # noqa: E402

TOKENIZER_PATH = REPO / "tokenizer" / "tokenizer.json"
# the wording is picked per record from a hash of its id. The first one is the wording of the RL and evaluation prompts.
PREAMBLES = [PREAMBLE, "You have access to these tools:", "Available functions (call one only if it is needed to answer):",
             "You are a helpful assistant with access to the following functions."]
NAMES = {SYSTEM_ID: "<|system|>", USER_ID: "<|user|>", ASSISTANT_ID: "<|assistant|>", THINK_ID: "<think>", ENDTHINK_ID: "</think>", EOS_ID: "<|endoftext|>"}


def norm_tool(t):
    """normalized tool without the raw parameter schemas"""
    t = _norm_tool(t)
    return dict(t, params=[{k: v for k, v in p.items() if k != "schema"} for p in t["params"]])


def system_text(rec, mode):
    key = int(hashlib.blake2b(f"{rec['src']}|{rec['id']}".encode(), digest_size=8).hexdigest(), 16)
    lines = [f"Reasoning: {mode}"]
    if rec["tools"]: lines += [PREAMBLES[key % len(PREAMBLES)], "<tools>", *[tool_py(t) for t in rec["tools"]], "</tools>", CALL_JSON]
    return "\n".join(lines)


def segments(rec, mode):
    """-> [(str | special id, mask)]. mode = on | off."""
    turns = rec["turns"]; last_user = max(i for i, t in enumerate(turns) if t["role"] == "user")
    S = [(SYSTEM_ID, 0), ("\n" + system_text(rec, mode) + "\n", 0)]
    for i, t in enumerate(turns):
        if t["role"] == "user": S += [(USER_ID, 0), ("\n" + t["content"] + "\n", 0)]; continue
        if t["role"] == "tool": S += [(USER_ID, 0), ("\n<tool_response>\n" + t["content"] + "\n</tool_response>\n", 0)]; continue
        a = "\n".join(([t["content"]] if t["content"] else []) + [call_json(c) for c in t.get("calls") or []])
        assert a, rec["id"]
        current = i > last_user; m = int(t.get("train", True) and (mode == "off" or current))
        if mode == "on" and current:
            note = (t.get("think") or "").strip()
            S += [(ASSISTANT_ID, 0), ("\n", 0), (THINK_ID, m)]
            S += [("\n" + note + "\n", m), (ENDTHINK_ID, m), ("\n" + a + "\n", m)] if note else [(ENDTHINK_ID, m), ("\n" + a + "\n", m)]
        else: S += [(ASSISTANT_ID, 0), ("\n", 0), (THINK_ID, 0), (ENDTHINK_ID, 0), ("\n", 0), (a + "\n", m)]
    return S + [(EOS_ID, 1)]


_T = None


def tok():
    global _T
    if _T is None:
        from tokenizers import Tokenizer
        _T = Tokenizer.from_file(str(TOKENIZER_PATH)); _T.encode_special_tokens = True; _T.no_padding(); _T.no_truncation()
    return _T


def encode_many(segs_list):
    """[segments] -> [(ids uint16, mask uint8)]. Fails if a text segment produces a special id."""
    enc = tok().encode_batch_fast([x for S in segs_list for x, _ in S if isinstance(x, str)], add_special_tokens=False)
    out = []; j = 0
    for S in segs_list:
        ids, mk = [], []
        for x, m in S:
            if isinstance(x, int): ids.append(x); mk.append(m); continue
            e = enc[j].ids; j += 1
            if any(z >= EOS_ID for z in e): raise ValueError("special id inside a text segment")
            ids += e; mk += [m] * len(e)
        out.append((np.asarray(ids, np.uint16), np.asarray(mk, np.uint8)))
    return out


def stop_mask(a, m):
    """mask 1 on <|user|> tokens that directly follow a supervised token other than EOS: the end of a supervised assistant turn."""
    m = m.copy(); hit = np.zeros(len(a), bool)
    hit[1:] = (a[1:] == USER_ID) & (m[:-1] == 1) & (a[:-1] != EOS_ID)
    m[hit] = 1
    return m


def check_roundtrip(segs_list, n=50):
    """number of records whose segment ids differ from the ids of the whole text"""
    bad = 0
    for S, (ids, _) in zip(segs_list[:n], encode_many(segs_list[:n])):
        txt = "".join(NAMES[x] if isinstance(x, int) else x for x, _ in S[:-1])
        bad += tok().encode(txt, add_special_tokens=False).ids + [EOS_ID] != ids.tolist()
    return bad
