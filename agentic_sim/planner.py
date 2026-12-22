"""Scripted planner / trajectory recorder. Task templates drive it imperatively against a LIVE Sim: every call is really executed and
the template reads the ids / values it needs from the returned result dicts (never from hidden state), so each next call's arguments
are copied from an earlier observation, which is what the SFT data is meant to teach.

Recorded turns (the record schema of the SFT data): turns = [user, assistant{calls, think}, tool, ..., assistant{content}, user, ...].
Per user turn: goal meta {user, keys (strings the final answer must contain), kind}. `think` = a short note from a template
(used only when the episode is rendered with reasoning on).
"""
import json
from .core import dumps, canon_json


def fmt(v):
    if isinstance(v, bool): return "yes" if v else "no"
    if isinstance(v, float): return f"{v:.2f}"
    return str(v)


NOTE_COPY = ["The previous result gives {kv}, so I use it in {fn}.", "From the last result: {kv}. Next call: {fn}.",
             "{kv} came back from the earlier call; passing it to {fn}.", "Using {kv} from the tool output for {fn}."]
NOTE_FIRST = ["I need to call {fn} first.", "Start with {fn}.", "First step: {fn}.", "{fn} will give me what I need."]
NOTE_ERR = ["The call failed: {err}. Fixing the arguments and retrying {fn}.", "Error: {err}. Retrying {fn} with corrected input."]
NOTE_NOCHANGE = ["Nothing changed, the state already matches. Moving on.", "That was already done; no need to repeat it."]
NOTE_DONE = ["The results answer the request, so I reply without another call.", "Everything needed is done; answering now.",
             "No further calls are needed.", "The task is complete; summarizing."]


def _scalars(o):
    if isinstance(o, dict):
        for v in o.values(): yield from _scalars(v)
    elif isinstance(o, list):
        for v in o: yield from _scalars(v)
    elif isinstance(o, (str, int, float)) and not isinstance(o, bool): yield o


def copied_arg(args, seen_results):
    """True if some argument value (str >= 3 chars with a digit or '_'/'-', or a number >= 10) occurs as a value in an earlier tool
    result: the call depends on an observation (ids, balances, paths)."""
    vals = set()
    for r in seen_results:
        try: vals.update(str(x) for x in _scalars(json.loads(r)))
        except Exception: pass
    for v in _scalars(args):
        s = str(v)
        if isinstance(v, str) and not (len(s) >= 3 and any(ch.isdigit() or ch in "_-/" for ch in s)): continue
        if isinstance(v, (int, float)) and abs(v) < 10: continue
        if s in vals: return True
    return False


class Planner:
    def __init__(self, sim, rng):
        self.sim, self.rng = sim, rng
        self.turns, self.goals = [], []
        self.seen = []            # text of all tool results so far
        self.n_calls = 0; self.n_steps = 0; self.n_errors = 0; self.n_nochange = 0
        self._last_err = None; self._last_nochange = False
        self.cache = {}          # call key -> (sim.version after the call, result)

    # ---- user / assistant text
    def user(self, text, kind="goal"):
        self.turns.append(dict(role="user", content=text)); self.goals.append(dict(user=text, keys=[], kind=kind, calls=0, ok=0, copied=False)); return self

    def _note(self, calls):
        fn = ", ".join(c["name"] for c in calls)
        if self._last_err:
            n = self.rng.choice(NOTE_ERR).format(err=self._last_err, fn=fn)
        else:
            kv = []
            blob = "\n".join(self.seen)
            for c in calls:
                for k, v in c["arguments"].items():
                    if isinstance(v, (str, int, float)) and not isinstance(v, bool) and len(str(v)) >= 2 and str(v) in blob and dumps(v) in blob:
                        kv.append(f"{k}={fmt(v)}")
            n = self.rng.choice(NOTE_COPY).format(kv=", ".join(kv[:3]), fn=fn) if kv and self.seen else self.rng.choice(NOTE_FIRST).format(fn=fn)
            if self._last_nochange: n = self.rng.choice(NOTE_NOCHANGE) + " " + n
        return n

    def _render(self, name, result):
        """text of a tool result"""
        return dumps(result)

    def _before_step(self, calls):
        """called before each step with its calls. The SFT planner puts wrong calls here."""

    def par(self, items):
        """one assistant turn with the calls in items = [(domain, key, args)] -> [result dicts]. A call identical to an earlier one with
        no state change since is NOT re-issued: its earlier result (already in context) is reused (no redundant re-reads in the data)."""
        calls = [dict(name=self.sim.name_of(d, k), arguments=dict(a)) for d, k, a in items]
        keys = [c["name"] + "|" + canon_json(c["arguments"]) for c in calls]
        new = [i for i, k in enumerate(keys) if not (k in self.cache and self.cache[k][0] == self.sim.version)]
        new = [i for j, i in enumerate(new) if keys[i] not in [keys[x] for x in new[:j]]]
        if new:
            nc = [calls[i] for i in new]
            seen0 = list(self.seen)
            self._before_step(nc)
            self.turns.append(dict(role="assistant", content="", calls=nc, think=self._note(nc)))
            self._last_err = None; self._last_nochange = False
            for i in new:
                c = calls[i]
                r, changed = self.sim.call(c["name"], c["arguments"])
                txt = self._render(c["name"], r); self.turns.append(dict(role="tool", content=txt)); self.seen.append(txt)
                self.cache[keys[i]] = (self.sim.version, r)
                if "error" in r: self._last_err = r["error"]; self.n_errors += 1
                elif self.goals:
                    self.goals[-1]["ok"] += 1
                    if copied_arg(c["arguments"], seen0): self.goals[-1]["copied"] = True   # successful call that depends on an observation
                if isinstance(r, dict) and r.get("changed") is False: self._last_nochange = True; self.n_nochange += 1
            self.n_calls += len(nc); self.n_steps += 1
            if self.goals: self.goals[-1]["calls"] += len(nc)
        return [self.cache[k][1] for k in keys]

    def call(self, _dom, _tool, **args): return self.par([(_dom, _tool, args)])[0]

    def answer(self, text, keys=()):
        th = self.rng.choice(NOTE_DONE)
        if self._last_nochange: th = self.rng.choice(NOTE_NOCHANGE) + " " + th
        if self._last_err: th = f"The tool reported: {self._last_err}. " + th
        self.turns.append(dict(role="assistant", content=text, think=th))
        self.goals[-1]["keys"] = [fmt(k) for k in keys if fmt(k) not in ("yes", "no")]   # bare yes/no would match any text
        self._last_err = None; self._last_nochange = False
        return self

    def ask(self, text):
        """clarifying question. It ends the user turn, and there is nothing to check."""
        self.turns.append(dict(role="assistant", content=text, think="The request is ambiguous; asking which one is meant."))
        self.goals[-1]["kind"] = "clarify"; self.goals[-1]["keys"] = []
        return self
