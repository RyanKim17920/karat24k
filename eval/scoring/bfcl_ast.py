"""AST check for BFCL simple, multiple and parallel (Python categories), written after ast_checker.py of the official bfcl_eval package.

A call is correct when
  * its name equals the ground-truth name ('.' and '_' count as equal, as in BFCL for models that cannot write dots),
  * it has every parameter the schema requires and none outside the schema (see the note below), and the ground truth lists each one it has,
  * every value matches one of the possible answers. Strings are compared in lower case without " ,./-_*^", an int equals the same float,
    lists are compared element by element and dicts key by key,
  * a ground-truth parameter is only left out when "" is among its possible answers.
simple and multiple need exactly one call. parallel needs as many calls as the ground truth, matched one to one in any order.

Parsing is lenient and the same for every model: <tool_call> blocks with one JSON call, a JSON list of calls (SmolLM2) or a Pythonic
[f(a=1)] list, the <|tool_call_start|> tags of LFM2, and without any block a Pythonic list or JSON call objects anywhere in the answer.

Note: the output rows of eval.generate do not carry the tool schemas, so the two schema checks (required and unknown parameters) are
inactive, for every model in the release table. The ground truth still rejects parameters it does not list. On the gold calls of all 800
items this changes the verdict of one bfcl_simple item. Pass item["tools"] to turn the checks on.
"""

import json
import re

from eval import chat_format

_STD = re.compile(r"[ ,./\-_*^]")


def std(s):
    return _STD.sub("", str(s)).lower().replace("'", '"')


def nname(n):
    return str(n).replace(".", "_").strip()


def _json_objs(text):
    out, dec, i = [], json.JSONDecoder(), 0
    while True:
        j = text.find("{", i)
        if j < 0:
            return out
        try:
            o, k = dec.raw_decode(text[j:])
            i = j + k
            if isinstance(o, dict):
                out.append(o)
        except Exception:
            i = j + 1


def _pythonic_calls(text):
    for m in re.finditer(r"\[[^\[\]]*?\([^\n]*\)\s*\]", text, re.S):
        cs = chat_format.parse_pythonic(m.group(0))
        if cs:
            return cs
    for line in text.splitlines():  # f(a=1), g(b=2) without brackets
        line = line.strip().strip("`")
        if re.match(r"^[A-Za-z_][\w.]*\(.*\)$", line):
            cs = chat_format.parse_pythonic("[" + line + "]")
            if cs:
                return cs
    return None


def _expand_json_lists(text):
    """<tool_call>[{"name":..,"arguments":..}, ...]</tool_call> (SmolLM2 / xLAM style: one block holding a JSON LIST of calls)
    -> one <tool_call>{...}</tool_call> block per call, so the chat_format parser (one JSON call or a Pythonic list per block) accepts it.
    """

    def rep(m):
        o = None
        for b in (m.group(1), re.sub(r",\s*([\]}])", r"\1", m.group(1))):  # tolerate a trailing comma before ] / }
            try:
                o = json.loads(b)
                break
            except Exception:
                o = None
        if o is None:
            return m.group(0)
        if not isinstance(o, list) or not o or not all(isinstance(c, dict) and "name" in c for c in o):
            return m.group(0)
        return "".join("<tool_call>" + json.dumps(c, ensure_ascii=False) + "</tool_call>" for c in o)

    return chat_format.TC.sub(rep, text)


def parse_calls(answer):
    text = (answer or "").replace("<|tool_call_start|>", "<tool_call>").replace("<|tool_call_end|>", "</tool_call>")
    text = _expand_json_lists(text)
    calls, bad, _ = chat_format.parse_tool_calls(text)
    if calls:
        return calls, "tool_call"
    cs = _pythonic_calls(text)
    if cs:
        return cs, "pythonic"
    objs = []
    for o in _json_objs(text):
        if (
            "name" in o
            and ("arguments" in o or ("parameters" in o and "description" not in o))
            and isinstance(o.get("arguments", o.get("parameters")), (dict, str))
        ):  # not an echoed schema
            c = chat_format.parse_json_call(json.dumps(o))
            if c:
                objs.append(c)
        elif len(o) == 1 and isinstance(next(iter(o.values())), dict):  # {"func": {args}} (BFCL ground-truth style)
            k, v = next(iter(o.items()))
            objs.append(dict(name=k, arguments=v))
    return (objs, "json") if objs else ([], "none")


def _eq(v, p):
    if isinstance(p, bool) or isinstance(v, bool):
        return isinstance(v, bool) and isinstance(p, bool) and v == p
    if isinstance(p, (int, float)) and isinstance(v, (int, float)):
        return float(v) == float(p)
    if isinstance(p, str) and isinstance(v, str):
        return std(v) == std(p)
    if isinstance(p, (list, tuple)) and isinstance(v, (list, tuple)):
        return len(v) == len(p) and all(_eq(a, b) for a, b in zip(v, p))
    if isinstance(p, dict) and isinstance(v, dict):
        for k, pv in p.items():
            pl = pv if isinstance(pv, list) else [pv]
            if k not in v:
                if "" in pl:
                    continue
                return False
            if not any(_eq(v[k], q) for q in pl if q != ""):
                return False
        return all(k in p for k in v)
    if v is None and p is None:
        return True
    return False


def check_call(call, gt, tools):
    """call: {name, arguments}. gt: {function name: {parameter: [possible values]}}. tools: BFCL function list. -> (ok, reason)"""
    ((gname, gparams),) = gt.items()
    if nname(call.get("name")) != nname(gname):
        return False, "wrong_name"
    schema = next((t for t in tools if nname(t["name"]) == nname(gname)), None)
    args = call.get("arguments") or {}
    if not isinstance(args, dict):
        return False, "bad_args"
    props = ((schema or {}).get("parameters") or {}).get("properties") or {}
    req = ((schema or {}).get("parameters") or {}).get("required") or []
    for r in req:
        if r not in args:
            return False, f"missing_required:{r}"
    for k, v in args.items():
        if props and k not in props:
            return False, f"unexpected_param:{k}"
        if k not in gparams:
            return False, f"param_not_in_answer:{k}"
        if not any(_eq(v, q) for q in gparams[k]):
            return False, f"value:{k}"
    for k, pl in gparams.items():
        if k not in args and "" not in pl:
            return False, f"missing_optional_answer:{k}"
    return True, "ok"


def score(item, answer):
    gt = item["gold"]["ground_truth"]
    tools = item.get("tools") or []
    cat = item["task"].split("_", 1)[1]
    calls, how = parse_calls(answer)
    if cat in ("simple", "multiple"):
        if len(calls) != 1:
            return dict(correct=False, reason=f"n_calls={len(calls)}", parse=how, n_calls=len(calls))
        ok, why = check_call(calls[0], gt[0], tools)
        return dict(correct=ok, reason=why, parse=how, n_calls=1)
    if len(calls) != len(gt):
        return dict(correct=False, reason=f"n_calls={len(calls)}!={len(gt)}", parse=how, n_calls=len(calls))
    M = [[check_call(c, g, tools)[0] for g in gt] for c in calls]
    used = [False] * len(gt)

    def bt(i):
        if i == len(calls):
            return True
        for j in range(len(gt)):
            if not used[j] and M[i][j]:
                used[j] = True
                if bt(i + 1):
                    return True
                used[j] = False
        return False

    ok = bt(0)
    return dict(correct=ok, reason="ok" if ok else "no_matching", parse=how, n_calls=len(calls))
