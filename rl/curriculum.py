"""Difficulty-tier curriculum of the agentic_mt domain (meta.tier: 1 = 2 calls, 2 = 3 or 4, 3 = 5 to 8).

A success average per tier is updated from every training rollout, including groups that are later filtered out. Training starts at
the lowest tier. The next tier unlocks for good once the highest unlocked tier reaches `unlock` after `min_obs` rollouts. An
unlocked tier is drawn with weight 1 while its average is unknown or inside [lo, hi], and with weight `out_w` otherwise.
"""
from __future__ import annotations


class TierCurriculum:
    def __init__(self, tiers=(1, 2, 3), lo=0.2, hi=0.8, alpha=0.2, unlock=0.5, min_obs=64, out_w=0.1):
        self.tiers = sorted(int(t) for t in tiers)
        self.lo, self.hi, self.alpha, self.unlock, self.min_obs, self.out_w = lo, hi, alpha, unlock, min_obs, out_w
        self.ema = {t: None for t in self.tiers}
        self.n = {t: 0 for t in self.tiers}
        self.unlocked = self.tiers[:1]
        self.buf = {}

    @classmethod
    def from_cfg(cls, c, tiers):
        return cls(tiers, c.curriculum_lo, c.curriculum_hi, c.curriculum_alpha, c.curriculum_unlock, c.curriculum_min_obs,
                   c.curriculum_out_w)

    def observe(self, tier, success):
        k, n = self.buf.get(int(tier), (0, 0))
        self.buf[int(tier)] = (k + int(bool(success)), n + 1)

    def pop(self):
        """Counts since the last call. The trainer sums them over ranks and passes the total to update()."""
        b, self.buf = self.buf, {}
        return b

    def update(self, counts):
        """counts: {tier: (successes, rollouts)} of one step."""
        for t, (k, n) in counts.items():
            if t not in self.ema or n <= 0:
                continue
            old = self.ema[t]
            self.ema[t] = k / n if old is None else (1 - self.alpha) * old + self.alpha * k / n
            self.n[t] += n
        top = self.unlocked[-1]
        i = self.tiers.index(top)
        if i + 1 < len(self.tiers) and self.ema[top] is not None and self.n[top] >= self.min_obs and self.ema[top] >= self.unlock:
            self.unlocked = self.tiers[: i + 2]

    def weights(self):
        w = {}
        for t in self.tiers:
            if t not in self.unlocked:
                w[t] = 0.0
            elif self.ema[t] is None or self.lo <= self.ema[t] <= self.hi:
                w[t] = 1.0
            else:
                w[t] = self.out_w
        return w

    def stats(self):
        return dict(cur_ema=dict(self.ema), cur_n=dict(self.n), cur_unlocked=max(self.unlocked), cur_w=self.weights())

    def state_dict(self):
        return dict(ema=dict(self.ema), n=dict(self.n), unlocked=list(self.unlocked))

    def load_state_dict(self, s):
        self.ema.update(s["ema"])
        self.n.update(s["n"])
        self.unlocked = list(s["unlocked"])
