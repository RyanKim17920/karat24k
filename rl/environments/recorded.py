"""Recorded tool episodes (domain agentic): the model must repeat the tool calls of an expert and gets the recorded tool results.

item["tools"] = [{name, description, parameters: JSON schema}], item["expected"] = {"kind": "chain" | "no_call", "steps": [...]}. A step is
    {"calls": [{name, arguments}], "outputs": [recorded result per call] | None}    the model must make exactly these calls
    {"message": text}                                                               the model must answer in text, without a call
After a matching call step the environment returns the recorded results in the order of the model's calls. outputs = None ends the
episode there, because the source has no results. The sources have no database state, so success means that every step matches.

Matching: the same calls in any order, and for each the same name and arguments. Numbers are compared by value (also inside strings),
booleans also as "true" and "false", strings without case, repeated white space and a final period, lists in order or as multisets, objects
by key. An argument may be missing, or extra, only when its value is the default of the schema, null or empty.

Reward: 1 when every step matches. Otherwise W_AST * (matched call steps / call steps) + W_NAME * (share of the expected tool names used in
the failing step), and 0 when the failing turn is malformed (a call that does not parse or breaks the schema, or an open <think>).
"""
from __future__ import annotations

import json
import math
import re

from rl import template
from rl.config import RLConfig

W_AST, W_NAME = 0.3, 0.1
MAX_TURNS, MAX_TOKENS = RLConfig.agent_max_turns, RLConfig.agent_episode_tokens      # MAX_TOKENS counts the whole context: prompt, replies and tool results
JSON_TYPES = {"string": "string", "str": "string", "integer": "integer", "int": "integer", "number": "number", "float": "number",
              "boolean": "boolean", "bool": "boolean", "array": "array", "list": "array", "tuple": "array", "object": "object",
              "dict": "object", "null": "null", "none": "null", "any": "any"}


# ------------------------------------------------------------------------------------------------ schema
def _params(tool):
    """-> (properties, required names, whether other arguments are allowed)"""
    schema = tool.get("parameters") or {}
    if isinstance(schema, str):
        try:
            schema = json.loads(schema)
        except ValueError:
            schema = {}
    props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
    required = schema.get("required") if isinstance(schema.get("required"), list) else []
    return props, required, schema.get("additionalProperties", False) not in (False, None)


def _json_types(t) -> set:
    if isinstance(t, list):
        return {x for e in t for x in _json_types(e)}
    t = re.sub(r",\s*optional\s*$", "", str(t or "any").strip().lower())
    return {JSON_TYPES.get(re.sub(r"\[.*$", "", t), "any")}


def _type_ok(v, types: set) -> bool:
    if "any" in types:
        return True
    for t in types:
        if t == "string" and isinstance(v, str):
            return True
        if t == "boolean" and (isinstance(v, bool) or (isinstance(v, str) and v.lower() in ("true", "false"))):
            return True
        if t in ("integer", "number") and not isinstance(v, bool):
            if isinstance(v, int) or (isinstance(v, float) and (t == "number" or v.is_integer())):
                return True
            if isinstance(v, str) and _number(v) is not None and (t == "number" or _number(v).is_integer()):
                return True
        if t == "array" and isinstance(v, (list, tuple)):
            return True
        if t == "object" and isinstance(v, dict):
            return True
        if t == "null" and v is None:
            return True
    return False


def validate_call(call, tools) -> str:
    """"" when the call fits the schema of its tool, else the reason."""
    tool = tools.get(call.get("name"))
    if tool is None:
        return f"unknown tool {call.get('name')!r}"
    args = call.get("arguments")
    if not isinstance(args, dict):
        return "arguments not an object"
    props, required, extra_ok = _params(tool)
    for r in required:
        if r not in args:
            return f"missing required {r!r}"
    for k, v in args.items():
        if k not in props:
            if extra_ok or not props:
                continue
            return f"unknown param {k!r}"
        spec = props[k] if isinstance(props[k], dict) else {}
        if v is None and k not in required:
            continue
        if "type" in spec and not _type_ok(v, _json_types(spec["type"])):
            return f"type {k!r}"
        if isinstance(spec.get("enum"), list) and spec["enum"] and not any(_equal(v, e) for e in spec["enum"]):
            return f"enum {k!r}"
    return ""


# ------------------------------------------------------------------------------------------------ comparison
def _number(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str) and re.fullmatch(r"\s*[-+]?(\d+(\.\d*)?|\.\d+)([eE][-+]?\d+)?\s*", v):
        return float(v)
    return None


def _as_bool(v):
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    return s == "true" if s in ("true", "false") else v


def _norm_string(s) -> str:
    return re.sub(r"\s+", " ", str(s)).strip().strip(".").casefold()


def _equal(a, b) -> bool:
    if a is None or b is None:
        return a in (None, "") and b in (None, "")
    na, nb = _number(a), _number(b)
    if na is not None and nb is not None:
        return math.isclose(na, nb, rel_tol=1e-9, abs_tol=1e-9)
    if isinstance(a, bool) or isinstance(b, bool):
        return _as_bool(a) == _as_bool(b)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return False
        if all(_equal(x, y) for x, y in zip(a, b)):
            return True
        rest = list(b)
        for x in a:
            j = next((j for j, y in enumerate(rest) if _equal(x, y)), None)
            if j is None:
                return False
            rest.pop(j)
        return True
    if (isinstance(a, str) and isinstance(b, (dict, list))) or (isinstance(b, str) and isinstance(a, (dict, list))):
        text, obj = (a, b) if isinstance(a, str) else (b, a)            # a structure that was passed as JSON text
        try:
            return _equal(json.loads(text), obj)
        except ValueError:
            return False
    return _norm_string(a) == _norm_string(b)


def call_match(expected, got, tool) -> bool:
    if expected["name"] != got.get("name"):
        return False
    want, have = expected.get("arguments") or {}, got.get("arguments") or {}
    if not isinstance(have, dict):
        return False
    props = _params(tool)[0] if tool else {}

    def may_be_missing(key, value):
        default = props[key].get("default") if isinstance(props.get(key), dict) else None
        return value in (None, "") or (default is not None and _equal(value, default))

    return (all(_equal(v, have[k]) if k in have else may_be_missing(k, v) for k, v in want.items())
            and all(k in want or may_be_missing(k, v) for k, v in have.items()))


def match_step(expected, got, tools):
    """-> (index of the model's call for each expected call, or None when they do not match, share of the expected names that were used)"""
    rest = [c.get("name") for c in got]
    hits = 0
    for e in expected:
        if e["name"] in rest:
            rest.remove(e["name"])
            hits += 1
    share = hits / max(1, len(expected))
    if len(expected) != len(got):
        return None, share
    used, order = [False] * len(got), []

    def assign(i):
        if i == len(expected):
            return True
        for j, g in enumerate(got):
            if not used[j] and call_match(expected[i], g, tools.get(expected[i]["name"])):
                used[j] = True
                order.append(j)
                if assign(i + 1):
                    return True
                used[j] = False
                order.pop()
        return False
    return (order if assign(0) else None), share


# ------------------------------------------------------------------------------------------------ environment
class RecordedEnv:
    """reset() -> context text. step(reply without its stop token) -> (text to append or None, done, info). final_reward() -> dict."""

    def __init__(self, item):
        self.item = item
        self.steps = item["expected"]["steps"]
        self.tools = {t["name"]: t for t in item.get("tools") or []}
        self.reasoning = (item.get("meta") or {}).get("reasoning", "off")
        self.reset()

    def reset(self):
        self.context = self.item.get("prompt_text") or template.render_prompt(self.item["messages"], self.item.get("tools"), self.reasoning)
        self.pos = self.turns = self.matched_call_steps = 0
        self.formatted_turns = self.n_calls = self.valid_calls = 0
        self.name_share = 0.0
        self.done = self.success = self.malformed = self.truncated = False
        return self.context

    def step(self, reply):
        if self.done:
            raise RuntimeError("the episode has ended")
        step = self.steps[self.pos]
        self.turns += 1
        _, answer = template.split_think(reply)
        open_think = self.reasoning in ("on", True) and "<think>" in (reply or "") and "</think>" not in reply
        calls, bad, rest = template.parse_tool_calls(answer)
        problems = [p for p in (validate_call(c, self.tools) for c in calls) if p]
        self.n_calls += len(calls)
        self.valid_calls += len(calls) - len(problems)
        well_formed = not bad and not open_think and not problems
        self.formatted_turns += well_formed
        info = {"step": self.pos, "format_ok": well_formed, "n_calls": len(calls), "invalid": problems}
        if "message" in step:
            return self._finish(well_formed and not calls and bool(rest.strip()), info, malformed=not well_formed)
        order, share = match_step(step["calls"], calls, self.tools) if well_formed else (None, 0.0)
        if order is None:
            self.name_share = share
            return self._finish(False, info, malformed=not well_formed)
        self.matched_call_steps += 1
        self.pos += 1
        if step.get("outputs") is None or self.pos >= len(self.steps):
            return self._finish(True, info)
        results = [None] * len(calls)
        for i, j in enumerate(order):
            results[j] = step["outputs"][i]
        obs = (("" if reply.endswith("\n") else "\n") + "".join(template.tool_response_turn(r) for r in results)
               + template.gen_prompt(self.reasoning))
        self.context += reply + obs
        info["matched"] = True
        if self.turns >= MAX_TURNS or len(template.encode(self.context)) >= MAX_TOKENS:
            self.truncated = True
            return self._finish(False, info)
        return obs, False, info

    def _finish(self, success, info, malformed=False):
        self.done, self.success, self.malformed = True, success, malformed and not success
        info.setdefault("matched", success)
        return None, True, info

    def final_reward(self):
        call_steps = sum("calls" in s for s in self.steps)
        matched = self.matched_call_steps / call_steps if call_steps else float(self.success)
        if self.success:
            reward = 1.0
        elif self.malformed:
            reward = 0.0
        else:
            reward = W_AST * matched + W_NAME * self.name_share
        parts = {"ast": matched, "name_at_fail": self.name_share, "format": self.formatted_turns / max(1, self.turns),
                 "schema": self.valid_calls / max(1, self.n_calls), "turns": self.turns, "steps": len(self.steps), "finished": self.done,
                 "truncated": self.truncated, "malformed": self.malformed, "kind": self.item["expected"]["kind"]}
        return {"reward": float(reward), "success": self.success, "parts": parts}
