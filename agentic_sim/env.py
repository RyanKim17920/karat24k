"""Multi-turn simulator environment for RL (domain `agentic_mt`) and the held-out success metric.

Episode API:
  env = SimEnv(item); ctx = env.reset(); obs, done, info = env.step(assistant_text) ...; env.final_reward() -> dict(reward, success, parts)
  - assistant_text = decoded assistant turn WITHOUT the stop token (sampler stops on EOS / <|user|> / <|system|>).
  - A turn with >= 1 well-formed <tool_call>: every call is EXECUTED on a live Sim rebuilt from the item's seeds (deterministic); obs =
    one <tool_response> user turn per call (call order, exactly the BFCL per_call harness format) + the next generation prompt.
  - A turn without calls = the final answer for the current user turn. If more user turns remain, obs = the next <|user|> turn + gen prompt.
  - obs tokens are environment tokens (mask 0).
Reward (final_reward):
  0 if the episode was cut (step limit = loop, token budget, malformed turn: unparseable <tool_call>, unterminated <think>).
  success = final state == target state (canonical JSON, ids of newly created records abstracted) AND every goal turn's answer contains its
            key values (whole words, bare yes/no keys dropped) AND grounded (every goal turn in which the planner got >= 1 successful call
            needs >= 1 successful model call. Where the planner's turn made a call whose arguments copy a value from an earlier tool
            result, the model's turn must too. Not grounded -> reward 0).
            base = 1 if success else 0.5 * (W_STATE * state_ok + W_ANS * answer_frac) / (W_STATE + W_ANS), with W_STATE = 0 for read-only tasks
  reward = max(0, base - DUP_PEN * n_dup - ERR_RESEND_PEN * n_err_resend)
           n_dup = calls identical (name + canonical args) to an earlier call of the episode with no state change in between
                   (reading again after a change is not a duplicate)
           n_err_resend = calls identical to a call whose most recent result was a SCHEMA error (unknown tool / unexpected / missing /
                   wrong-typed / out-of-enum argument). ERR_RESEND_PEN is 0 by default and set by the RL config (agentic_mt_err_resend_pen).
  parts also carry repeat_prev (= identical to the immediately preceding call, the BFCL harness metric), n_calls, errors, steps.
`item` = {"id", "domain": "agentic_mt", "spec": episode spec (episode.py), "prompt_text"?, "meta": {"reasoning": "off", "tier": t}}.
"""
import re
from .core import canon_json, dumps
from .episode import build_sim
from .planner import copied_arg

MAX_TOKENS = 6144  # token budget of an episode: prompt, replies and tool results

DUP_PEN = 0.25
ERR_RESEND_PEN = 0.0      # set by the RL config: per resend of a call whose LAST result was a schema error
_SCHEMA_ERR = re.compile(r"^unknown function '|^arguments must be an object$|: unexpected parameter '|: missing required parameter '|: parameter '[^']+' must be |: invalid value .* for '")


def is_schema_error(res):
    """the call itself was malformed for the listed signature (unknown tool / unexpected / missing / wrong-typed / out-of-enum argument):
    resending it unchanged can never succeed, whatever the state."""
    return isinstance(res, dict) and isinstance(res.get("error"), str) and _SCHEMA_ERR.search(res["error"]) is not None


W_STATE, W_ANS = 0.6, 0.4
STEP_SLACK = 4            # allowed assistant call-turns = planner steps + STEP_SLACK (then: loop -> 0)


def _template():
    from rl import template
    return template


_NUM = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


def key_in(key, text):
    k, t = str(key).strip().lower(), (text or "").lower()
    if not k: return True
    if k in ("yes", "no"): return True                   # a bare yes/no key carries no information
    if _NUM.fullmatch(k):    # numbers: value match, ignoring list enumerators ("1." / "2)" at a line start)
        want = float(k.replace(",", ""))
        body = re.sub(r"(?m)^\s*\d+[.)]\s", " ", t)
        return any(abs(float(x.replace(",", "")) - want) < 1e-6 for x in re.findall(r"(?<![\w.])-?\d+(?:,\d{3})*(?:\.\d+)?(?![\w])", body))
    if re.fullmatch(r"[\w.\- ]+", k): return re.search(r"(?<![\w])" + re.escape(k) + r"(?![\w])", t) is not None   # word-bounded
    return k in t


def _ckey(c): return c["name"] + "|" + canon_json(c.get("arguments"))


class SimEnv:
    def __init__(self, item, T=None, reasoning=None, max_tokens=MAX_TOKENS, count_tokens=None, step_slack=STEP_SLACK, dup_pen=DUP_PEN,
                 err_resend_pen=ERR_RESEND_PEN):
        self.T = T or _template()
        self.item = item; self.spec = item["spec"]
        self.reasoning = reasoning or (item.get("meta") or {}).get("reasoning", "off")
        self.max_tokens, self.step_slack, self.dup_pen, self.err_resend_pen = max_tokens, step_slack, dup_pen, err_resend_pen
        self.count = count_tokens or (lambda s: len(self.T.encode(s)))
        self.reset()

    def prompt_messages(self): return [dict(role="user", content=self.spec["users"][0])]

    def reset(self):
        it = self.item
        self.sim = build_sim(self.spec["domains"])
        assert [t["name"] for t in self.sim.tool_schemas()] == [t["name"] for t in self.spec["tools"]], "tool surface mismatch"
        self.ctx = it["prompt_text"] if it.get("prompt_text") and self.reasoning == (it.get("meta") or {}).get("reasoning", "off") \
            else self.T.render_prompt(self.prompt_messages(), self.spec["tools"], self.reasoning)
        self.u = 0; self.answers = [None] * len(self.spec["users"])
        self.done = False; self.cut = None; self.steps = 0; self.turns = 0
        self.calls = []; self.n_dup = 0; self.n_repeat_prev = 0; self.n_err = 0; self.n_bad = 0
        self.n_err_resend = 0; self.schema_err = set()   # call keys whose most recent result was a schema error
        self.seen = {}           # call key -> sim.version when last executed
        self.ok_calls = [0] * len(self.spec["users"])   # non-error calls made per user turn (grounding)
        self.copied = [False] * len(self.spec["users"])  # a successful call whose args copy a value from an earlier tool result
        self.results = []                                 # tool result texts so far
        return self.ctx

    def step(self, assistant_text):
        assert not self.done, "episode finished"
        T = self.T; self.turns += 1
        think, ans = T.split_think(assistant_text)
        unterminated = self.reasoning in ("on", True) and "<think>" in (assistant_text or "") and "</think>" not in assistant_text
        calls, bad, rest = T.parse_tool_calls(ans)
        info = dict(user_turn=self.u, n_calls=len(calls), obs_is_env=True, stop_ids=T.STOP_IDS)
        if bad or unterminated:
            self.n_bad += 1; return self._end("malformed", info)
        sep = "" if assistant_text.endswith("\n") else "\n"
        if calls:
            self.steps += 1
            if self.steps > self.spec["n_steps"] + self.step_slack: return self._end("loop", info)
            outs = []
            for c in calls:
                k = _ckey(c)
                if self.calls and _ckey(self.calls[-1]) == k: self.n_repeat_prev += 1
                if k in self.seen and self.seen[k] == self.sim.version: self.n_dup += 1
                cp = copied_arg(c.get("arguments"), self.results)
                if k in self.schema_err: self.n_err_resend += 1
                res, _ = self.sim.call(c["name"], c.get("arguments"))
                (self.schema_err.add if is_schema_error(res) else self.schema_err.discard)(k)
                self.seen[k] = self.sim.version; self.calls.append(c)
                if isinstance(res, dict) and "error" in res: self.n_err += 1
                else:
                    self.ok_calls[self.u] += 1; self.copied[self.u] |= cp
                outs.append(dumps(res))
            self.results += outs
            obs = sep + "".join(T.tool_response_turn(o) for o in outs) + T.gen_prompt(self.reasoning)
        else:
            self.answers[self.u] = rest or ans
            self.u += 1
            if self.u >= len(self.spec["users"]): return self._end(None, info)
            obs = sep + T.ROLE_FMT.format(role="user", content=T.clean(self.spec["users"][self.u])) + T.gen_prompt(self.reasoning)
        self.ctx += assistant_text + obs
        if self.count(self.ctx) >= self.max_tokens: return self._end("tokens", info)
        return obs, False, info

    def _end(self, cut, info):
        self.done = True; self.cut = cut; info["done"] = True; info["cut"] = cut
        return None, True, info

    def final_reward(self):
        sp = self.spec
        state_ok = canon_json(self.sim.canon()) == sp["target"]
        goals = [(i, g) for i, g in enumerate(sp["goals"]) if g["kind"] != "clarify"]
        hits = [all(key_in(k, self.answers[i]) for k in g["keys"]) if self.answers[i] is not None else False for i, g in goals]
        ans_frac = sum(hits) / len(hits) if hits else 1.0
        finished = self.done and self.cut is None
        # grounding: every user turn the planner needed tools for must contain >= 1 successful call (no answer-without-looking hacks,
        # e.g. a no-op "set X to its current value" task answered blind)
        grounded = all(self.ok_calls[i] >= 1 and (self.copied[i] or not g.get("copied", False))
                       for i, g in enumerate(sp["goals"]) if g.get("ok", g.get("calls", 1)) > 0 and g["kind"] != "clarify")
        success = bool(finished and grounded and state_ok and all(hits))
        if not finished or not grounded: reward = 0.0
        else:
            ws = W_STATE if sp["mutates"] else 0.0
            base = 1.0 if success else 0.5 * (ws * state_ok + W_ANS * ans_frac) / (ws + W_ANS)
            reward = max(0.0, base - self.dup_pen * self.n_dup - self.err_resend_pen * self.n_err_resend)
        n = len(self.calls)
        parts = dict(state_ok=state_ok, grounded=grounded, answer_frac=ans_frac, n_dup=self.n_dup, n_err_resend=self.n_err_resend, repeat_prev=self.n_repeat_prev, n_calls=n,
                     dup_rate=self.n_dup / n if n else 0.0, repeat_prev_rate=self.n_repeat_prev / n if n else 0.0, errors=self.n_err, steps=self.steps,
                     turns=self.turns, cut=self.cut or "", tier=sp["tier"], user_turns_done=self.u, user_turns=len(sp["users"]), domain=sp["domain"])
        return dict(reward=float(reward), success=success, parts=parts)


def make_item(spec, T=None, reasoning="off"):
    """episode spec -> RL pool item (domain agentic_mt). T needs only render_prompt(messages, tools, reasoning)."""
    T = T or _template()
    msgs = [dict(role="user", content=spec["users"][0])]
    return dict(id=spec["id"], domain="agentic_mt", source="agentic_sim/" + spec["domain"], messages=msgs, tools=spec["tools"], spec=spec,
                prompt_text=T.render_prompt(msgs, spec["tools"], reasoning), meta=dict(reasoning=reasoning, tier=spec["tier"], env="sim",
                                                                                     n_calls=spec["n_calls"], domain=spec["domain"]))


def scripted_texts(record):
    """the planner's assistant turns of an SFT record as model texts (for tests / sanity: replaying them through SimEnv must give reward 1)."""
    T = _template(); out = []
    for t in record["turns"]:
        if t["role"] == "assistant": out.append(T.assistant_text(t.get("content", ""), t.get("calls")))
    return out
