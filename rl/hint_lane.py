"""Hint lane: prompts whose probe failed every time are retried with the start of their reference solution.

An all-wrong prompt with a usable reference joins the lane and leaves the normal draws. Its group is sampled after a prefix of the
reference, rendered as the start of the model's own answer. The prefix belongs to the prompt, so it gets no loss, but the scored
text includes it. The prefix starts at hint_rho_max of the reference text. It shrinks by hint_rho_step when at least half of the
samples succeed and grows by the same step when none does. Below hint_rho_min the prompt is probed without a hint. One success
returns it to the normal draws, a failure sets the prefix back to hint_rho_min.

Math references count only from hint_math_sources (empty = all), code references only if they passed the sandbox.
"""
from __future__ import annotations

import math
import random

from rl.scheduler import Request
from rl.template import ENDTHINK_ID, THINK_ID


class HintLane:
    def __init__(self, cfg, encode, seed=0):
        self.cfg, self.encode = cfg, encode
        self.rng = random.Random(seed + 17)
        self.pool = {}                        # prompt id -> dict(item, rho)
        self.n_graduated = 0
        self._req = self._hits = self._n = 0

    def ids(self):
        return list(self.pool)

    def state_dict(self):
        return dict(rho={k: e["rho"] for k, e in self.pool.items()}, n_graduated=self.n_graduated, rng=self.rng.getstate())

    def load_state_dict(self, s, by_id):
        self.pool = {k: dict(item=by_id[k], rho=r) for k, r in s["rho"].items() if k in by_id}
        self.n_graduated = s["n_graduated"]
        self.rng.setstate(s["rng"])

    def eligible(self, item) -> bool:
        src = self.cfg.hint_math_sources
        if not item.get("ref_solution"):
            return False
        if item["domain"] == "math":
            return not src or item.get("source") in src
        if item["domain"] == "code":
            return bool((item.get("meta") or {}).get("validated"))
        return True

    def add(self, item) -> bool:
        if not self.cfg.hint or item["id"] in self.pool or not self.eligible(item):
            return False
        self.pool[item["id"]] = dict(item=item, rho=self.cfg.hint_rho_max)
        return True

    def hint_ids(self, item, rho):
        """Token ids of the answer start for a prefix of `rho` of the reference, cut at whitespace."""
        ref = item["ref_solution"]
        cut = int(rho * len(ref))
        j = max(ref.rfind("\n", 0, cut + 1), ref.rfind(" ", 0, cut + 1))
        pre = ref[: j if j > 0 else cut]
        if item["domain"] == "code":
            return [THINK_ID] + list(self.encode("\n")) + [ENDTHINK_ID] + list(self.encode("\n```python\n" + pre))
        if (item.get("meta") or {}).get("reasoning", "on") == "on":
            return [THINK_ID] + list(self.encode("\n" + pre))
        return list(self.encode(pre))

    def requests(self, quotas, prompt_ids):
        c = self.cfg
        if not c.hint or not self.pool:
            return []
        ready = sorted((k for k, e in self.pool.items() if e["rho"] < c.hint_rho_min - 1e-9), key=lambda k: self.pool[k]["rho"])
        ready = ready[: c.hint_probe_items]
        reqs = [Request(self.pool[i]["item"], prompt_ids(self.pool[i]["item"]), c.g_max, "hint_probe") for i in ready]
        probing = set(ready)
        for d, q in quotas.items():
            cands = [i for i, e in self.pool.items() if e["item"]["domain"] == d and i not in probing]
            k = int(math.floor(c.hint_frac * q + 1e-9))
            if q > 0 and cands:
                k = max(1, k)
            for iid in self.rng.sample(cands, min(k, len(cands))):
                e = self.pool[iid]
                h = self.hint_ids(e["item"], e["rho"])
                self._req += 1
                reqs.append(Request(e["item"], prompt_ids(e["item"]) + h, c.hint_g, "hint", hint_ids=h))
        return reqs

    def record_hint(self, iid, k, n):
        e, c = self.pool.get(iid), self.cfg
        if e is None or not n:
            return
        self._hits += k
        self._n += n
        if k / n >= 0.5:
            e["rho"] = round(e["rho"] - c.hint_rho_step, 6)
        elif k == 0:
            e["rho"] = round(min(c.hint_rho_max, e["rho"] + c.hint_rho_step), 6)

    def record_probe(self, iid, k) -> bool:
        if iid not in self.pool:
            return False
        if k >= self.cfg.hint_graduate_min:
            del self.pool[iid]
            self.n_graduated += 1
            return True
        self.pool[iid]["rho"] = self.cfg.hint_rho_min
        return False

    def stats(self):
        out = dict(hint_pool=len(self.pool), hint_graduated=self.n_graduated, hint_req=self._req,
                   hint_succ_rate=self._hits / self._n if self._n else None)
        self._req = self._hits = self._n = 0
        return out
