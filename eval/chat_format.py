r"""Karat-24K chat format: prompt rendering, tool schemas and parsing of model output.

    <|system|>\nReasoning: on|off\n[tools block\n][system text\n]
    <|user|>\n{text}\n
    <|assistant|>\n<think></think>\n{answer}\n              history turns keep the answer behind an empty think block
    <|user|>\n<tool_response>\n{result}\n</tool_response>\n   tool results are user turns
    <|assistant|>\n                                         generation prompt, reasoning on
    <|assistant|>\n<think></think>\n                        generation prompt, reasoning off

Tools are listed as Python signatures inside <tools>...</tools>. A call is
<tool_call>{"name": ..., "arguments": {...}}</tool_call>, one block per call.
"""

import ast
import json
import re
from pathlib import Path

from karat import config

EOS_ID, BOS_ID, PAD_ID = config.END_OF_TEXT, config.BOS, config.PAD
SYSTEM_ID, USER_ID, ASSISTANT_ID = config.SYSTEM, config.USER, config.ASSISTANT
THINK_ID, ENDTHINK_ID = config.THINK, config.END_THINK
STOP_IDS = (EOS_ID, USER_ID, SYSTEM_ID)  # reported by the multi-turn environments
EVAL_STOP_IDS = (EOS_ID, USER_ID, SYSTEM_ID, ASSISTANT_ID)  # used by every evaluation in this package

MARKERS = ["<|system|>", "<|user|>", "<|assistant|>", "<|endoftext|>", "<think>", "</think>", "<|bos|>", "<|pad|>"]
ROLE_FMT = "<|{role}|>\n{content}\n"
EMPTY_THINK = "<think></think>\n"


def clean(s):
    """Removes the marker and reserved token strings from text, because chat markers in it would be encoded as control ids. Repeated until
    nothing changes, because a removal can join the text around it to a new marker. karat/tokenizer.py does the same."""
    s = "" if s is None else str(s)
    before = None
    while s != before:
        before = s
        for m in MARKERS:
            s = s.replace(m, "")
        s = re.sub(r"<\|reserved_\d+\|>", "", s)
    return s.strip()


# ------------------------------------------------------------------------------------------------ tool schemas
TMAP = {
    "string": "str",
    "integer": "int",
    "number": "float",
    "boolean": "bool",
    "array": "list",
    "object": "dict",
    "dict": "dict",
    "float": "float",
    "tuple": "tuple",
    "any": "any",
    "null": "None",
}


def _ptype(p):
    t = p.get("type", "any")
    if isinstance(t, list):
        t = "|".join(TMAP.get(str(x), str(x)) for x in t)
    t = str(t).strip()
    opt = False
    if re.search(r",\s*optional\s*$", t, re.I):
        t = re.sub(r",\s*optional\s*$", "", t, flags=re.I)
        opt = True
    t = TMAP.get(t, t)
    if t == "list" and isinstance(p.get("items"), dict) and p["items"].get("type"):
        t = f"list[{TMAP.get(str(p['items']['type']), str(p['items']['type']))}]"
    return t[:40], opt


def norm_tool(t):
    """OpenAI {"type":"function","function":{...}} | Responses-API {"type":"function","name",...} | BFCL/ToolACE {name, description, parameters}
    | xLAM/When2Call {name, description, parameters:{p: {type: "str, optional"}}} -> dict(name, desc, params=[...])."""
    if isinstance(t, str):
        t = json.loads(t)
    if "function" in t and isinstance(t["function"], dict):
        t = t["function"]
    name = str(t.get("name", "")).strip()
    if not name:
        return None
    P = t.get("parameters") if t.get("parameters") is not None else t.get("params") or {}
    if isinstance(P, str):
        try:
            P = json.loads(P)
        except Exception:
            P = {}
    props = (
        P.get("properties")
        if isinstance(P.get("properties"), dict)
        else (
            {k: v for k, v in P.items() if isinstance(v, dict)}
            if "type" not in P or not isinstance(P.get("type"), str) or P.get("type") not in ("object", "dict")
            else {}
        )
    )
    req = P.get("required") if isinstance(P.get("required"), list) else (t.get("required") if isinstance(t.get("required"), list) else None)
    params = []
    for pn, pv in (props or {}).items():
        if not isinstance(pv, dict):
            pv = {"type": str(pv)}
        ty, opt = _ptype(pv)
        hd = "default" in pv and pv["default"] not in (None, "")
        r = (pn in req) if req is not None else (not opt and not hd)
        params.append(
            dict(
                name=str(pn),
                type=ty,
                desc=clean(pv.get("description", ""))[:200],
                enum=pv.get("enum") if isinstance(pv.get("enum"), list) else None,
                default=pv.get("default"),
                has_default=hd,
                required=bool(r),
                schema=pv,
            )
        )
    return dict(name=name, desc=clean(t.get("description", t.get("doc", "")))[:400], params=params)


def _lit(x):
    return json.dumps(x, ensure_ascii=False)


def tool_py(t):
    sig = []
    for p in sorted(t["params"], key=lambda p: not p["required"]):
        ty = "|".join(_lit(e) for e in p["enum"][:12]) if p["enum"] else p["type"]
        sig.append(f"{p['name']}: {ty}" + ("" if p["required"] else f" = {_lit(p['default']) if p['has_default'] else 'None'}"))
    doc = t["desc"]
    pd = [f"{p['name']}: {p['desc']}" for p in t["params"] if p["desc"]]
    return f"{t['name']}({', '.join(sig)})\n  " + " ".join(x.rstrip(".") + "." for x in ([doc] if doc else []) + pd)


PREAMBLE = "You can call the following functions. Use them when they help; otherwise answer directly."
CALL_JSON = (
    'To call a function, reply with <tool_call>{"name": <function name>, "arguments": {<argument>: <value>}}</tool_call>, one per call.'
)


def tools_block(tools):
    """tools: list of normalized tools (norm_tool output) -> system text block."""
    return "\n".join([PREAMBLE, "<tools>", *[tool_py(t) for t in tools], "</tools>", CALL_JSON])


def call_json(c):
    return "<tool_call>" + json.dumps(dict(name=c["name"], arguments=c["arguments"]), ensure_ascii=False) + "</tool_call>"


def assistant_text(content="", calls=None):
    """The answer part of an assistant turn: text, then one <tool_call> line per call."""
    content = clean(content)
    body = "\n".join(call_json(c) for c in calls or [])
    return content + "\n" + body if content and body else content or body


# ------------------------------------------------------------------------------------------------ rendering
def flag_line(reasoning):
    return None if reasoning is None else ("Reasoning: on" if reasoning in (True, "on") else "Reasoning: off")


def system_turn(reasoning, tools=None, system=""):
    parts = [x for x in (flag_line(reasoning), tools_block(tools) if tools else None, clean(system) or None) if x]
    return ROLE_FMT.format(role="system", content="\n".join(parts)) if parts else ""


def gen_prompt(reasoning):
    return "<|assistant|>\n" + (EMPTY_THINK if reasoning in (False, "off") else "")


def tool_response_turn(content):
    return ROLE_FMT.format(role="user", content=f"<tool_response>\n{clean(content)}\n</tool_response>")


def render_turns(messages):
    """non-system messages -> text. roles: user | assistant (content, tool_calls=[{name, arguments}]) | tool (content).
    History assistant turns keep the answer only, behind an empty think block."""
    out = []
    for m in messages:
        r = m["role"]
        if r == "system":
            continue
        if r == "tool":
            out.append(tool_response_turn(m.get("content", "")))
            continue
        if r == "user":
            out.append(ROLE_FMT.format(role="user", content=clean(m.get("content", ""))))
            continue
        if r == "assistant":
            out.append(ROLE_FMT.format(role="assistant", content=EMPTY_THINK + assistant_text(m.get("content", ""), m.get("tool_calls"))))
            continue
        raise ValueError(f"unknown role {r!r}")
    return "".join(out)


def render_prompt(messages, tools=None, reasoning="on", add_generation_prompt=True):
    """messages: [{role, content, tool_calls?}] (system messages are merged into the system turn). tools: raw or normalized tool dicts.
    reasoning: "on" | "off" | None (None = omit the flag line, the learned default). Returns the prompt text ending in the generation prompt.
    """
    nt = [t if "params" in t and "desc" in t else norm_tool(t) for t in tools or []]
    nt = [t for t in nt if t]
    sys_txt = "\n".join(clean(m.get("content", "")) for m in messages if m["role"] == "system" and clean(m.get("content", "")))
    return system_turn(reasoning, nt, sys_txt) + render_turns(messages) + (gen_prompt(reasoning) if add_generation_prompt else "")


# ------------------------------------------------------------------------------------------------ parsing model output
TC = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)
PY_CALL = re.compile(r"^\s*\[.*\]\s*$", re.S)


def split_think(text):
    """-> (reasoning or None, answer). Handles '<think>…</think>' (ON) and a bare answer (OFF prompt already holds the empty block)."""
    t = text or ""
    if "</think>" in t:
        a, b = t.split("</think>", 1)
        return a.replace("<think>", "").strip(), b.strip()
    if t.lstrip().startswith("<think>"):
        return t.replace("<think>", "").strip(), ""  # unterminated reasoning: no answer
    return None, t.strip()


def _args(a):
    if isinstance(a, str):
        try:
            a = json.loads(a)
        except Exception:
            try:
                a = ast.literal_eval(a)
            except Exception:
                return None
    return a if isinstance(a, dict) else None


def parse_json_call(s):
    s = s.strip()
    o = None
    for f in (json.loads, ast.literal_eval):
        try:
            o = f(s)
            break
        except Exception:
            o = None
    if not isinstance(o, dict) or "name" not in o:
        return None
    a = _args(o.get("arguments", o.get("parameters", {})))
    return None if a is None else dict(name=str(o["name"]), arguments=a)


def parse_pythonic(s):
    """'[f(a=1), g(b="x")]' -> calls (accepted leniently)."""
    try:
        tree = ast.parse(s.strip(), mode="eval").body
    except Exception:
        return None
    if not isinstance(tree, ast.List):
        return None
    out = []
    for e in tree.elts:
        if not isinstance(e, ast.Call) or e.args:
            return None
        try:
            a = {k.arg: ast.literal_eval(k.value) for k in e.keywords}
        except Exception:
            return None
        out.append(dict(name=ast.unparse(e.func), arguments=a))
    return out or None


def parse_tool_calls(answer):
    """answer text -> (calls, n_bad_blocks, text_outside_calls). Every <tool_call> block must hold one JSON call (or a Pythonic list)."""
    calls, bad = [], 0
    for blk in TC.findall(answer or ""):
        c = parse_json_call(blk)
        if c is not None:
            calls.append(c)
            continue
        cs = parse_pythonic(blk) if PY_CALL.match(blk) else None
        if cs:
            calls.extend(cs)
        else:
            bad += 1
    rest = TC.sub("", answer or "")
    if "<tool_call>" in rest or "</tool_call>" in rest:
        bad += 1  # unbalanced tags
    return calls, bad, rest.strip()


# ------------------------------------------------------------------------------------------------ tokenizer
_TOKENIZER = None


def set_tokenizer(path):
    """Load tokenizer.json once and check the control ids. path: the file, or a folder that has it directly or in tokenizer/.
    Chat markers are recognised in text. The other special tokens are not, as in karat/tokenizer.py: "<|endoftext|>" stays plain text."""
    global _TOKENIZER
    from tokenizers import Tokenizer

    path = Path(path)
    if path.is_dir():
        path = next(
            (p for p in (path / "tokenizer.json", path / "tokenizer" / "tokenizer.json") if p.exists()),
            path / "tokenizer" / "tokenizer.json",
        )
    tok = Tokenizer.from_file(str(path))
    tok.encode_special_tokens = True
    ids = tok.encode("<|system|><|user|><|assistant|><think></think>", add_special_tokens=False).ids + [tok.token_to_id("<|endoftext|>")]
    assert ids == [SYSTEM_ID, USER_ID, ASSISTANT_ID, THINK_ID, ENDTHINK_ID, EOS_ID], ids
    _TOKENIZER = tok


def tokenizer():
    assert _TOKENIZER is not None, "call set_tokenizer(path to tokenizer.json) first"
    return _TOKENIZER


def encode(text):
    return tokenizer().encode(text, add_special_tokens=False).ids


def encode_batch(texts):
    return [e.ids for e in tokenizer().encode_batch(texts, add_special_tokens=False)]
