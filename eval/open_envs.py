"""Two open environments behind the episode interface of the agentic simulator (SimEnv): ctx, step(text) and final_reward().

Reasoning Gym (spec["ext"] == "rgym")
    One assistant turn is the answer. It is scored by the task's own verifier in [0, 1]. success = score >= 1. The answer is taken from
    <answer> tags, else from the last \\boxed{}, else it is the whole text (as in NeMo-Gym's reasoning_gym server).
workplace_assistant (spec["ext"] == "workplace")
    Calls run on five pandas tables that are fresh for every episode (tools and verifier from NeMo-Gym, see eval/workplace.py).
    success = the episode ended with a text turn, at least one call ran without an error, and the final tables equal those of the
    ground-truth calls. An episode is cut (reward 0) when it loops, runs out of tokens or writes a malformed call.
"""

import contextlib
import hashlib
import io
import json
import re
import time

from eval import chat_format, workplace
from agentic_sim.core import canon_json
from agentic_sim.env import DUP_PEN, ERR_RESEND_PEN, MAX_TOKENS, STEP_SLACK

RG_SUFFIX = "\n\nGive only the final answer inside <answer></answer> tags."
_SCHEMA = re.compile(
    r"unexpected keyword argument|missing \d+ required (positional|keyword)|^Error executing tool '[^']+': '[^']+'$|unknown tool"
)


def _ckey(c):
    return c["name"] + "|" + canon_json(c.get("arguments"))


# ------------------------------------------------------------------------------------------------ reasoning gym
def rg_extract(text):
    """NeMo-Gym resources_servers/reasoning_gym answer extraction (<answer> tags -> last \\boxed{} -> the whole text)."""
    from reasoning_gym.utils import extract_answer

    a = extract_answer(text or "", tag_name="answer")
    if a is not None:
        return a
    b = _last_boxed(text or "")
    if b is not None:
        return b.strip()
    return (text or "").strip()


def _last_boxed(text):
    m = "\\boxed{"
    s = text.rfind(m)
    while s != -1:
        d = 0
        for i in range(s + len(m) - 1, len(text)):
            d += (text[i] == "{") - (text[i] == "}")
            if d == 0:
                return text[s + len(m) : i]
        s = text.rfind(m, 0, s)
    return None


def rg_score(spec, text):
    import reasoning_gym

    e = spec["entry"]
    a = rg_extract(text)
    try:
        return float(reasoning_gym.get_score_answer_fn(spec["task"])(answer=a, entry=e)), a
    except Exception:
        return 0.0, a


# ------------------------------------------------------------------------------------------------ workplace assistant
def wp_tools():
    return workplace.load().get_tools(["email", "calendar", "analytics", "project_management", "customer_relationship_manager"])


def wp_state_hash(env):
    import pandas as pd  # only needed for the workplace tables

    h = hashlib.blake2b(digest_size=8)
    for name, c in sorted(env["containers"].items()):
        for attr, v in sorted(vars(c).items()):
            if isinstance(v, pd.DataFrame):
                try:
                    rows = pd.util.hash_pandas_object(v, index=True)
                except TypeError:  # the model wrote a list or an object into a cell, which pandas cannot hash
                    rows = pd.util.hash_pandas_object(v.map(repr), index=True)
                h.update(f"{name}.{attr}{v.shape}".encode())
                h.update(rows.values.tobytes())
    return h.hexdigest()


def wp_call(env, name, args):
    """Same behaviour as the NeMo-Gym server route: arguments with value None are dropped, and an exception becomes the error string."""
    try:
        fn = env["functions"][name]
    except KeyError:
        return f"Error executing tool '{name}': '{name}'", True
    a = {k: v for k, v in (args or {}).items() if v is not None}
    try:
        out = fn(**a)
        return out, False
    except Exception as e:  # noqa: BLE001
        return f"Error executing tool '{name}': {e}", True


def wp_render(out):
    if isinstance(out, str):
        return out
    try:
        return json.dumps(out, ensure_ascii=False, default=str)
    except Exception:
        return str(out)


def wp_correct(calls, ground_truth):
    is_correct = workplace.load().is_correct
    pred = [dict(name=c["name"], arguments=json.dumps(c.get("arguments") or {})) for c in calls]
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            return bool(is_correct(pred, ground_truth, None))
        except Exception:
            return False


# ------------------------------------------------------------------------------------------------ env
class OpenEnv:
    def __init__(
        self,
        item,
        T=None,
        reasoning=None,
        max_tokens=MAX_TOKENS,
        count_tokens=None,
        step_slack=STEP_SLACK,
        dup_pen=DUP_PEN,
        err_resend_pen=ERR_RESEND_PEN,
    ):
        self.T = T or chat_format
        self.item = item
        self.spec = item["spec"]
        self.kind = self.spec["ext"]
        self.reasoning = reasoning or (item.get("meta") or {}).get("reasoning", "off")
        self.max_tokens, self.step_slack, self.dup_pen, self.err_resend_pen = max_tokens, step_slack, dup_pen, err_resend_pen
        self.count = count_tokens or (lambda s: len(self.T.encode(s)))
        self.step_s = []
        self.reset()

    def prompt_messages(self):
        sysm = [dict(role="system", content=self.spec["system"])] if self.spec.get("system") else []
        return sysm + [dict(role="user", content=self.spec["users"][0])]

    def reset(self):
        it = self.item
        sp = self.spec
        self.tenv = wp_tools() if self.kind == "workplace" else None
        self.ctx = (
            it["prompt_text"]
            if it.get("prompt_text") and self.reasoning == (it.get("meta") or {}).get("reasoning", "off")
            else self.T.render_prompt(self.prompt_messages(), sp.get("tools") or [], self.reasoning)
        )
        self.done = False
        self.cut = None
        self.steps = 0
        self.turns = 0
        self.answer = None
        self.attempts = 0
        self.score = 0.0
        self.calls = []
        self.ok_calls = 0
        self.n_dup = 0
        self.n_repeat_prev = 0
        self.n_err = 0
        self.n_err_resend = 0
        self.schema_err = set()
        self.seen = {}
        self.version = wp_state_hash(self.tenv) if self.tenv else "0"
        return self.ctx

    def step(self, assistant_text):
        assert not self.done, "episode finished"
        T = self.T
        self.turns += 1
        t0 = time.perf_counter()
        think, ans = T.split_think(assistant_text)
        unterminated = self.reasoning in ("on", True) and "<think>" in (assistant_text or "") and "</think>" not in assistant_text
        calls, bad, rest = T.parse_tool_calls(ans)
        info = dict(n_calls=len(calls), obs_is_env=True, stop_ids=T.STOP_IDS)
        if unterminated or (bad and self.kind != "rgym"):
            return self._end("malformed", info, t0)
        sep = "" if assistant_text.endswith("\n") else "\n"
        if self.kind == "rgym":
            self.attempts += 1
            self.answer = ans
            self.score, info["extracted"] = rg_score(self.spec, ans)
            if self.score >= 1.0 or self.attempts >= int(self.spec.get("max_attempts", 1)):
                return self._end(None, info, t0)
            obs = (
                sep
                + T.ROLE_FMT.format(role="user", content="That answer is incorrect. Try again." + RG_SUFFIX)
                + T.gen_prompt(self.reasoning)
            )
        elif calls:
            self.steps += 1
            if self.steps > self.spec["n_steps"] + self.step_slack:
                return self._end("loop", info, t0)
            outs = []
            for c in calls:
                k = _ckey(c)
                if self.calls and _ckey(self.calls[-1]) == k:
                    self.n_repeat_prev += 1
                if self.seen.get(k) == self.version:
                    self.n_dup += 1
                if k in self.schema_err:
                    self.n_err_resend += 1
                out, err = wp_call(self.tenv, c["name"], c.get("arguments"))
                txt = wp_render(out)
                (self.schema_err.add if err and _SCHEMA.search(txt) else self.schema_err.discard)(k)
                self.version = wp_state_hash(self.tenv)
                self.seen[k] = self.version
                self.calls.append(c)
                if err:
                    self.n_err += 1
                else:
                    self.ok_calls += 1
                outs.append(txt)
            obs = sep + "".join(T.tool_response_turn(o) for o in outs) + T.gen_prompt(self.reasoning)
        else:
            self.answer = rest or ans
            return self._end(None, info, t0)
        self.ctx += assistant_text + obs
        self.step_s.append(time.perf_counter() - t0)
        if self.count(self.ctx) >= self.max_tokens:
            return self._end("tokens", info, t0)
        return obs, False, info

    def _end(self, cut, info, t0=None):
        if t0 is not None:
            self.step_s.append(time.perf_counter() - t0)
        self.done = True
        self.cut = cut
        info["done"] = True
        info["cut"] = cut
        return None, True, info

    def final_reward(self):
        sp = self.spec
        finished = self.done and self.cut is None
        t0 = time.perf_counter()
        if self.kind == "rgym":
            success = bool(finished and self.score >= 1.0)
            reward = float(self.score) if finished else 0.0
            parts = dict(
                score=self.score,
                attempts=self.attempts,
                state_ok=success,
                answer_frac=float(self.score),
                grounded=True,
                n_calls=0,
                n_dup=0,
                n_err_resend=0,
                repeat_prev=0,
                dup_rate=0.0,
                errors=0,
                steps=0,
                task=sp["task"],
            )
        else:
            grounded = self.ok_calls >= 1
            correct = wp_correct(self.calls, sp["ground_truth"]) if finished else False
            success = bool(finished and grounded and correct)
            reward = (
                max(0.0, float(success) - self.dup_pen * self.n_dup - self.err_resend_pen * self.n_err_resend)
                if finished and grounded
                else 0.0
            )
            n = len(self.calls)
            parts = dict(
                state_ok=correct,
                answer_frac=float(correct),
                grounded=grounded,
                n_calls=n,
                n_dup=self.n_dup,
                n_err_resend=self.n_err_resend,
                repeat_prev=self.n_repeat_prev,
                dup_rate=self.n_dup / n if n else 0.0,
                repeat_prev_rate=self.n_repeat_prev / n if n else 0.0,
                errors=self.n_err,
                steps=self.steps,
                category=sp.get("category"),
                n_gt=len(sp["ground_truth"]),
            )
        parts.update(
            cut=self.cut or "",
            turns=self.turns,
            tier=sp["tier"],
            domain=sp["domain"],
            ext=self.kind,
            env_step_ms=1000 * sum(self.step_s) / max(1, len(self.step_s)),
            verify_ms=1000 * (time.perf_counter() - t0),
        )
        return dict(reward=float(reward), success=success, parts=parts)
