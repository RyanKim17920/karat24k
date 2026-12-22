"""Panel scores, alerts and stop rules.

The panel is a fixed set of held-out prompts per domain, sampled panel_n times every eval_every steps. The best checkpoint is the one
with the highest mean pass@max(pass_ks). Training-side values are averaged over the last ent_smooth steps and, where a rule needs a
baseline, compared with the average of the first ent_smooth steps.

Stop:
  loop_abs       share of looping or unfinished responses above loop_stop_abs for loop_stop_steps steps
  ent_collapse   mean token entropy below ent_stop_abs for ent_stop_steps steps
  reward_hack    one boxed answer is the rewarded answer of more than hack_top_share of the rewarded math prompts for hack_steps
                 steps, or more than hack_nonfinite of them are rewarded for a bare infinity, or more than hack_code_exit of the
                 rewarded programs call exit
Action:
  plateau        pass@1 of every domain and the area under the pass@k curve are flat over plateau_window steps: group size -> brorl_g
Alert (log only):
  length, loop_rate, entropy_floor, mismatch (sampler and trainer log-probs differ), val_nll (panel references become less likely)
"""
from __future__ import annotations

import math
from math import comb

from rl.domain_mix import slope


def pass_at_k(n, c, k) -> float:
    """Unbiased chance that at least one of k answers is correct, from c correct answers in n."""
    k = min(k, n)
    return 1.0 if n - c < k else 1.0 - comb(n - c, k) / comb(n, k)


def summarize_counts(counts, n, ks):
    m = max(1, len(counts))
    out = {f"p{k}": sum(pass_at_k(n, c, k) for c in counts) / m for k in ks}
    ps = [c / n for c in counts]
    mu = sum(ps) / m
    out["p1_se"] = math.sqrt(sum((p - mu) ** 2 for p in ps) / (m - 1) / m) if m > 1 else 0.0
    xs, ys = [math.log2(k) for k in ks], [out[f"p{k}"] for k in ks]
    area = sum((xs[i + 1] - xs[i]) * (ys[i] + ys[i + 1]) / 2 for i in range(len(xs) - 1))
    out["auc"] = area / (xs[-1] - xs[0]) if len(xs) > 1 else ys[0]
    return out


def event(level, rule, msg, **kw):
    return dict(level=level, rule=rule, msg=msg, **kw)


def _series(train, key):
    return [t[key] for t in train if t.get(key) is not None]


def _smooth(s, k):
    """Trailing mean over k values, starting at the first full window."""
    return [sum(s[i - k + 1: i + 1]) / k for i in range(k - 1, len(s))]


def _first_last(train, key, k):
    s = _series(train, key)
    return (sum(s[:k]) / k, sum(s[-k:]) / k) if len(s) >= 2 * k else (None, None)


def _streak(values, bad) -> int:
    n = 0
    for v in reversed(values):
        if not bad(v):
            break
        n += 1
    return n


def train_alerts(train, c):
    out = []
    b, v = _first_last(train, "resp_len", c.ent_smooth)
    if b and v < c.len_alert * b:
        out.append(event("alert", "length", f"response length {v:.1f} < {c.len_alert} x {b:.1f}"))
    b, v = _first_last(train, "loop_rate", c.ent_smooth)
    if b is not None and v > c.loop_rate_mult * max(b, c.loop_rate_floor):
        out.append(event("alert", "loop_rate", f"loop rate {v:.4f} > {c.loop_rate_mult} x {max(b, c.loop_rate_floor):.4f}"))
    ent = _smooth(_series(train, "ent_mean"), c.ent_smooth)
    below = _streak(ent, lambda x: x < c.ent_floor)
    if below == 1 or (below and below % 25 == 0):
        out.append(event("alert", "entropy_floor", f"token entropy {ent[-1]:.3f} < {c.ent_floor} for {below} steps"))
    kl = _series(train, "mismatch_kl")[-c.mismatch_steps:]
    if len(kl) == c.mismatch_steps and min(kl) > c.mismatch_kl:
        out.append(event("alert", "mismatch", f"KL(sampler || trainer) {kl[-1]:.2e} > {c.mismatch_kl} for {c.mismatch_steps} steps"))
    return out


def train_stops(train, c):
    out = []
    n = _streak(_smooth(_series(train, "loop_rate"), c.ent_smooth), lambda v: v > c.loop_stop_abs)
    if n >= c.loop_stop_steps:
        out.append(event("stop", "loop_abs", f"loop rate > {c.loop_stop_abs} for {n} steps"))
    n = _streak(_smooth(_series(train, "ent_mean"), c.ent_smooth), lambda v: v < c.ent_stop_abs)
    if n >= c.ent_stop_steps:
        out.append(event("stop", "ent_collapse", f"token entropy < {c.ent_stop_abs} for {n} steps"))
    return out + reward_hack(train, c)


def reward_hack(train, c):
    """Reads rec["hack"]: math_prompts, math_nonfinite (share of prompts), math_top, math_top_share, code_n, code_exit."""
    h = (train[-1].get("hack") if train else None) or {}
    if h.get("math_prompts", 0) >= c.hack_min_prompts and h["math_nonfinite"] > c.hack_nonfinite:
        return [event("stop", "reward_hack", f"{h['math_nonfinite']:.3f} of the rewarded math prompts answer a bare infinity")]
    if h.get("code_n", 0) >= c.hack_min_n and h["code_exit"] > c.hack_code_exit:
        return [event("stop", "reward_hack", f"{h['code_exit']:.3f} of the rewarded programs call exit")]
    n = _streak([t.get("hack") or {} for t in train],
                lambda x: x.get("math_prompts", 0) >= c.hack_min_prompts and x["math_top_share"] > c.hack_top_share)
    if n >= c.hack_steps:
        return [event("stop", "reward_hack", f"answer {h['math_top']!r} is rewarded on {h['math_top_share']:.2f} of the math prompts")]
    return []


def plateau(evals, c) -> bool:
    hi = evals[-1]["step"]
    if hi < c.plateau_window:
        return False
    window = [e for e in evals if hi - c.plateau_window <= e["step"]]
    for d in evals[-1]["domains"]:
        s = slope([(e["step"], e["domains"][d]["p1"]) for e in window])
        if s is None or s * c.plateau_window >= c.plateau_gain:
            return False
    s = slope([(e["step"], sum(v["auc"] for v in e["domains"].values()) / len(e["domains"])) for e in window])
    return s is not None and abs(s * c.plateau_window) < c.auc_flat


def eval_events(evals, c, force_g=None):
    out = []
    if not force_g and plateau(evals, c):
        out.append(event("act", "plateau", f"no gain over {c.plateau_window} steps, group size -> {c.brorl_g}", action="raise_g"))
    v = [e.get("val_nll") for e in evals]
    tail = v[1:][-c.val_nll_evals:]
    if len(tail) == c.val_nll_evals and None not in (v[0], *tail) and min(tail) - v[0] > c.val_nll_rise:
        out.append(event("alert", "val_nll", f"reference NLL {v[0]:.4f} -> {v[-1]:.4f}"))
    return out


class Monitor:
    def __init__(self, cfg):
        self.cfg = cfg
        self.evals, self.train = [], []

    def log_train(self, rec):
        self.train.append(rec)
        return [dict(e, step=rec["step"]) for e in train_alerts(self.train, self.cfg) + train_stops(self.train, self.cfg)]

    def log_eval(self, counts, step, extra=None, force_g=None):
        """counts: {domain: correct answers per panel prompt}."""
        c = self.cfg
        doms = {d: dict(summarize_counts(v, c.panel_n, c.pass_ks), n=c.panel_n, items=len(v), counts=list(v))
                for d, v in counts.items()}
        score = sum(v[f"p{max(c.pass_ks)}"] for v in doms.values()) / max(1, len(doms))
        rec = dict(step=step, domains=doms, score=score, **(extra or {}))
        self.evals.append(rec)
        return rec, [dict(e, step=step) for e in eval_events(self.evals, c, force_g)]

    def best(self):
        return max(self.evals, key=lambda e: e["score"]) if self.evals else None

    def state_dict(self):
        return dict(evals=self.evals, train=self.train)

    def load_state_dict(self, s):
        self.evals, self.train = list(s["evals"]), list(s["train"])
