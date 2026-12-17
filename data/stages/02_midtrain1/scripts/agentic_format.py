"""Agentic pool: source parsers -> normalized records -> chat rendering (chat template, compact tool schemas).

Record = dict(src, id, tools=[tool] | [], sys=str | "", turns=[dict(role=user|assistant|tool, content=str, calls=[dict(name, arguments)])])
tool   = dict(name, desc, params=[dict(name, type, desc, enum, default, has_default, required)])
Rendering (one episode = one document, no EOS inside; role format "<|{role}|>\n{content}\n"):
  system    : preamble + <tools> compact schemas </tools> + call-format line (+ record sys text, e.g. a JSON schema for JSON mode)
  assistant : text, then one <tool_call>{"name": ..., "arguments": {...}}</tool_call> per call (or Pythonic [f(a=1)] inside the tags)
  tool      : rendered as a user turn holding <tool_response>...</tool_response> (no tool role token in the 32k tokenizer)
variant v (0 = the pool / decon variant) changes only surface: preamble wording, tool order, schema style (python-signature | compact JSON),
call syntax (JSON | Pythonic, ~20%), so repeated epochs in midtrain are not byte-identical."""
import ast, hashlib, json, re

MARKERS = ["<|system|>", "<|user|>", "<|assistant|>", "<|endoftext|>", "<think>", "</think>", "<|bos|>", "<|pad|>"]
ROLE_FMT = "<|{role}|>\n{content}\n"


def clean(s):
    s = "" if s is None else str(s)
    for m in MARKERS: s = s.replace(m, "")
    return re.sub(r"<\|reserved_\d+\|>", "", s).strip()


def h64(s): return hashlib.blake2b(s.encode("utf-8", "surrogatepass"), digest_size=8).hexdigest()


# ------------------------------------------------------------------------------------------------ tool schemas
TMAP = {"string": "str", "integer": "int", "number": "float", "boolean": "bool", "array": "list", "object": "dict", "dict": "dict", "float": "float",
        "tuple": "tuple", "any": "any", "null": "None"}


def _ptype(p):
    t = p.get("type", "any")
    if isinstance(t, list): t = "|".join(TMAP.get(str(x), str(x)) for x in t)
    t = str(t).strip(); opt = False
    if re.search(r",\s*optional\s*$", t, re.I): t = re.sub(r",\s*optional\s*$", "", t, flags=re.I); opt = True
    t = TMAP.get(t, t)
    if t == "list" and isinstance(p.get("items"), dict) and p["items"].get("type"): t = f"list[{TMAP.get(str(p['items']['type']), str(p['items']['type']))}]"
    return t[:40], opt


def norm_tool(t):
    """any of: OpenAI {"type":"function","function":{...}}, BFCL/ToolACE/Glaive {name, description, parameters:{properties, required}},
    xLAM/When2Call {name, description, parameters:{p: {type: "str, optional", description, default}}} (+ top-level required)."""
    if isinstance(t, str): t = json.loads(t)
    if "function" in t and isinstance(t["function"], dict): t = t["function"]
    name = str(t.get("name", "")).strip()
    if not name: return None
    P = t.get("parameters") or {}
    if isinstance(P, str):
        try: P = json.loads(P)
        except Exception: P = {}
    props = P.get("properties") if isinstance(P.get("properties"), dict) else ({k: v for k, v in P.items() if isinstance(v, dict)} if "type" not in P or not isinstance(P.get("type"), str) or P.get("type") not in ("object", "dict") else {})
    req = P.get("required") if isinstance(P.get("required"), list) else (t.get("required") if isinstance(t.get("required"), list) else None)
    params = []
    for pn, pv in (props or {}).items():
        if not isinstance(pv, dict): pv = {"type": str(pv)}
        ty, opt = _ptype(pv)
        hd = "default" in pv and pv["default"] not in (None, "")
        r = (pn in req) if req is not None else (not opt and not hd)
        params.append(dict(name=str(pn), type=ty, desc=clean(pv.get("description", ""))[:200], enum=pv.get("enum") if isinstance(pv.get("enum"), list) else None,
                           default=pv.get("default"), has_default=hd, required=bool(r)))
    return dict(name=name, desc=clean(t.get("description", ""))[:400], params=params)


def _lit(x): return json.dumps(x, ensure_ascii=False)


def tool_py(t):
    sig = []
    for p in sorted(t["params"], key=lambda p: not p["required"]):
        ty = "|".join(_lit(e) for e in p["enum"][:12]) if p["enum"] else p["type"]
        sig.append(f"{p['name']}: {ty}" + ("" if p["required"] else f" = {_lit(p['default']) if p['has_default'] else 'None'}"))
    doc = t["desc"]; pd = [f"{p['name']}: {p['desc']}" for p in t["params"] if p["desc"]]
    return f"{t['name']}({', '.join(sig)})\n  " + " ".join(x.rstrip(".") + "." for x in ([doc] if doc else []) + pd)


def tool_json(t):
    props = {}
    for p in t["params"]:
        d = {"type": p["type"]}
        if p["desc"]: d["description"] = p["desc"]
        if p["enum"]: d["enum"] = p["enum"][:12]
        if p["has_default"]: d["default"] = p["default"]
        props[p["name"]] = d
    return json.dumps(dict(name=t["name"], description=t["desc"], parameters=dict(properties=props, required=[p["name"] for p in t["params"] if p["required"]])), ensure_ascii=False)


PREAMBLE = ["You can call the following functions. Use them when they help; otherwise answer directly.",
            "You have access to these tools:",
            "Available functions (call one only if it is needed to answer):",
            "You are a helpful assistant with access to the following functions."]
CALL_JSON = 'To call a function, reply with <tool_call>{"name": <function name>, "arguments": {<argument>: <value>}}</tool_call>, one per call.'
CALL_PY = "To call functions, reply with <tool_call>[function_name(argument=value, ...)]</tool_call>."
PY_ID = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")


def call_json(c): return "<tool_call>" + json.dumps(dict(name=c["name"], arguments=c["arguments"]), ensure_ascii=False) + "</tool_call>"


def call_py(cs): return "<tool_call>[" + ", ".join(f"{c['name']}(" + ", ".join(f"{k}={_lit(v)}" for k, v in c["arguments"].items()) + ")" for c in cs) + "]</tool_call>"


def render(rec, v=0):
    """-> text. v = surface variant (0 for the pool)."""
    key = int(h64(rec["src"] + "|" + rec["id"]), 16) + 7919 * v
    tools = list(rec.get("tools") or [])
    calls_all = [c for t in rec["turns"] for c in t.get("calls") or []]
    pyok = all(PY_ID.match(c["name"]) and all(PY_ID.match(str(k)) for k in c["arguments"]) for c in calls_all) and all(isinstance(c["arguments"], dict) for c in calls_all)
    style_py_call = pyok and bool(calls_all) and (key % 5 == 0) and v > 0   # ~20% Pythonic, never in the pool variant
    out = []
    if tools or rec.get("sys"):
        sp = []
        if tools:
            if v > 0: tools = sorted(tools, key=lambda t: h64(t["name"] + str(key)))
            sch = tool_json if (v > 0 and key % 2) else tool_py
            sp += [PREAMBLE[key % len(PREAMBLE)], "<tools>", *[sch(t) for t in tools], "</tools>", CALL_PY if style_py_call else CALL_JSON]
        if rec.get("sys"): sp.append(rec["sys"])
        out.append(ROLE_FMT.format(role="system", content="\n".join(sp)))
    for t in rec["turns"]:
        if t["role"] == "tool": out.append(ROLE_FMT.format(role="user", content=f"<tool_response>\n{t['content']}\n</tool_response>")); continue
        c = t["content"]
        if t["role"] == "assistant" and t.get("think"): c = "<think>\n" + t["think"] + "\n</think>\n" + c
        if t["role"] == "assistant" and t.get("calls"):
            cs = t["calls"]; body = call_py(cs) if style_py_call else "\n".join(call_json(x) for x in cs)
            c = (c + "\n" if c else "") + body
        out.append(ROLE_FMT.format(role=t["role"], content=c))
    return "".join(out)


def _args(a):
    if isinstance(a, str):
        try: a = json.loads(a)
        except Exception:
            try: a = ast.literal_eval(a)
            except Exception: return None
    return a if isinstance(a, dict) else None


# ------------------------------------------------------------------------------------------------ source parsers
THINK = re.compile(r"<think>.*?</think>\s*", re.S)


def _loads(x):
    if isinstance(x, (list, dict)) or x is None: return x
    for f in (json.loads, ast.literal_eval):
        try: return f(x)
        except Exception: pass
    return None


def _oai_call(c):
    c = _loads(c)
    if not isinstance(c, dict): return None
    fn = c.get("function") if isinstance(c.get("function"), dict) else c
    if not fn.get("name"): return None
    a = _args(fn.get("arguments", fn.get("parameters", {})) or {})
    return None if a is None else dict(name=str(fn["name"]), arguments=a)


def src_openai_msgs(paths, name, max_chars=12000, keep_reasoning=False, row_filter=None):
    """Row = {messages: list | JSON str, tools | metadata.tools, generator?, uuid?}. Roles: system/user/assistant(+tool_calls)/tool, and
    tool_call / tool_response. <think> blocks are dropped (terse agent turns). Yields record | None | ("long", n_chars)."""
    import pyarrow.parquet as pq
    for p in paths:
        def _jl(p):
            buf = []; bad = 0
            with open(p) as fh:
                for l in fh:
                    if l.strip():
                        try: buf.append(json.loads(l))
                        except ValueError: bad += 1; continue
                    if len(buf) >= 2048: yield buf; buf = []
            if buf: yield buf
            if bad: print(f"{name}: {bad} lines of {p} are not JSON and were left out", flush=True)
        it = (b.to_pylist() for b in pq.ParquetFile(p).iter_batches(batch_size=2048)) if p.endswith(".parquet") else _jl(p)
        for rows in it:
            for x in rows:
                if row_filter == "tir_with_calls" and (x.get("subset") != "tir" or not any((m or {}).get("tool_calls") for m in (_loads(x.get("messages")) or []))): continue
                msgs = _loads(x.get("messages") if x.get("messages") is not None else x.get("conversations"))
                if not isinstance(msgs, list): yield None; continue
                meta = _loads(x.get("metadata")) or {}
                tl = _loads(x.get("tools")) or (meta.get("tools") if isinstance(meta, dict) else None) or []
                if isinstance(tl, dict): tl = [tl]
                try: tools = [t for t in (norm_tool(t) for t in tl) if t]
                except Exception: yield None; continue
                turns, sys_, ok = [], [], True
                for m in msgs:
                    r = m.get("role"); c = m.get("content") or ""
                    if isinstance(c, list): c = "".join(z.get("text", "") for z in c if isinstance(z, dict))
                    if r == "system": sys_.append(clean(c)); continue
                    if r == "user": turns.append(dict(role="user", content=clean(c))); continue
                    if r in ("tool", "tool_response", "function", "ipython"): turns.append(dict(role="tool", content=clean(c))); continue
                    if r == "tool_call":
                        cl = _oai_call(c)
                        if cl is None: ok = False; break
                        if turns and turns[-1]["role"] == "assistant": turns[-1].setdefault("calls", []).append(cl)
                        else: turns.append(dict(role="assistant", content="", calls=[cl]))
                        continue
                    if r == "assistant":
                        cs = [_oai_call(c_) for c_ in (m.get("tool_calls") or [])]
                        if any(z is None for z in cs): ok = False; break
                        txt = clean(THINK.sub("", c.replace("<think>\n</think>", "")))
                        if "<think>" in c and "</think>" not in c: ok = False; break
                        t_ = dict(role="assistant", content=txt, calls=cs)
                        if keep_reasoning and (m.get("reasoning_content") or "").strip(): t_["think"] = clean(m["reasoning_content"])
                        turns.append(t_); continue
                    ok = False; break
                if not ok or not turns: yield None; continue
                rec = dict(src=name, id=str(x.get("uuid") or x.get("id") or x.get("key") or len(turns)), tools=tools, sys="\n".join(s for s in sys_ if s), turns=turns,
                           gen=str(x.get("generator") or x.get("model") or x.get("subset_name") or ""), lic=str(x.get("license") or ""))
                n = len(rec["sys"]) + sum(len(t["content"]) + sum(len(json.dumps(c_)) for c_ in t.get("calls") or []) for t in turns) + sum(len(json.dumps(t)) for t in tools) // 2
                yield ("long", n) if n > max_chars else rec


def src_terminal_pivot(paths, name, max_chars=12000):
    """Nemotron-RL-Agentic-Terminal-Pivot-v1: rows are decision points (prefix input + expected next action) of GLM-5.1 Terminus-2 trajectories.
    Rebuild one episode per source_trajectory_uid = the longest prefix + its expected_answer as the final assistant turn."""
    best = {}
    for p in paths:
        with open(p) as fh:
            for l in fh:
                x = json.loads(l); m = x.get("metadata") or {}; u = m.get("source_trajectory_uid") or x["uuid"]; k = int(m.get("pivot_agent_turn_index") or 0)
                if u not in best or k > best[u][0]: best[u] = (k, x)
    for u, (k, x) in best.items():
        turns = [dict(role=z["role"], content=clean(z.get("content") if isinstance(z.get("content"), str) else json.dumps(z.get("content"))))
                 for z in x["responses_create_params"]["input"] if z.get("role") in ("user", "assistant")]
        turns.append(dict(role="assistant", content=clean(x["expected_answer"] if isinstance(x["expected_answer"], str) else json.dumps(x["expected_answer"]))))
        rec = dict(src=name, id=u, tools=[], sys="", turns=turns, gen=str((x.get("metadata") or {}).get("teacher_model") or ""))
        n = sum(len(t["content"]) for t in turns)
        yield ("long", n) if n > max_chars else rec
