"""Share of each domain in a step, adjusted every `reweight_every` steps.

The target of a domain is proportional to max(slope, 0), where slope is the least-squares gain of panel pass@1 over the last
`reweight_every` steps. The new mix is (1 - momentum) * old + momentum * target, clipped to [share_floor, share_cap]. If no domain
improves, the mix only goes through the clip. A domain in which fewer than `skip_frac` of the observed prompts have a mixed outcome
is reduced to `skip_share`.
"""
from __future__ import annotations


def slope(points):
    """Least-squares slope of [(x, y), ...], or None with fewer than two distinct x."""
    pts = [(float(x), float(y)) for x, y in points]
    if len({x for x, _ in pts}) < 2:
        return None
    mx = sum(x for x, _ in pts) / len(pts)
    my = sum(y for _, y in pts) / len(pts)
    return sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x, _ in pts)


def clip_shares(shares, floor, cap):
    """Scale shares to sum 1 with floor <= share <= cap. Domains over the cap are fixed first, then those under the floor."""
    if not shares:
        return {}
    n = len(shares)
    floor, cap = min(floor, 1.0 / n), max(cap, 1.0 / n)
    w = {d: max(float(v), 0.0) for d, v in shares.items()}
    fixed = {}
    for _ in range(2 * n + 1):
        free = [d for d in w if d not in fixed]
        if not free:
            break
        rem = 1.0 - sum(fixed.values())
        s = sum(w[d] for d in free)
        alloc = {d: (rem * w[d] / s if s > 0 else rem / len(free)) for d in free}
        over = {d: cap for d in free if alloc[d] > cap + 1e-12}
        under = {d: floor for d in free if alloc[d] < floor - 1e-12}
        if not over and not under:
            fixed.update(alloc)
            break
        fixed.update(over or under)
    s = sum(fixed.values())
    return {d: fixed.get(d, 0.0) / s for d in shares}


def _with_skipped(new, skipped, skip_share):
    live = [d for d in new if d not in skipped]
    sk = [d for d in new if d in skipped]
    if not sk or not live or skip_share <= 0:
        return new
    tot = sum(new[d] for d in live) or 1.0
    out = {d: new[d] * max(0.0, 1.0 - skip_share * len(sk)) / tot for d in live}
    out.update({d: skip_share for d in sk})
    return out


def reweight(shares, slopes, momentum, floor, cap, skipped=(), skip_share=0.0):
    live = {d: v for d, v in shares.items() if d not in skipped}
    pos = {d: max(slopes.get(d) or 0.0, 0.0) for d in live}
    tot = sum(pos.values())
    if tot > 0:
        live = {d: (1 - momentum) * live[d] + momentum * pos[d] / tot for d in live}
    new = {d: 0.0 for d in shares}
    new.update(clip_shares(live, floor, cap))
    return _with_skipped(new, skipped, skip_share)


class DomainMix:
    def __init__(self, cfg, pools):
        self.cfg = cfg
        self.start = cfg.start_shares()
        self.shares = {d: v for d, v in self.start.items() if d in pools}
        self.skipped = set()

    def _apply_skip(self, feasible):
        c = self.cfg
        sk = {d for d, f in feasible.items() if f is not None and f < c.skip_frac}
        if sk == self.skipped:
            return
        self.skipped = sk
        live = {d: v for d, v in self.shares.items() if d not in sk}
        if not live:                          # never skip everything
            best = max(feasible, key=lambda d: feasible[d] or 0)
            live = {best: 1.0}
            self.skipped = set(self.shares) - {best}
        live = {d: (v if v > 0 else self.start.get(d, c.share_floor)) for d, v in live.items()}
        new = {d: 0.0 for d in self.shares}
        new.update(clip_shares(live, c.share_floor, c.share_cap))
        self.shares = _with_skipped(new, self.skipped, c.skip_share)

    def maybe_update(self, step, evals, feasible):
        """feasible: {domain: share of observed prompts with a mixed outcome, or None if too few were observed}."""
        c = self.cfg
        if step == 0 or step % c.reweight_every:
            return None
        self._apply_skip(feasible)
        slopes = {d: slope([(e["step"], e["domains"][d]["p1"]) for e in evals
                            if step - c.reweight_every <= e["step"] <= step and d in e["domains"]]) for d in self.shares}
        self.shares = reweight(self.shares, slopes, c.reweight_momentum, c.share_floor, c.share_cap, self.skipped, c.skip_share)
        return dict(step=step, shares=dict(self.shares), slopes=slopes, skipped=sorted(self.skipped), feasible=feasible)

    def state_dict(self):
        return dict(shares=self.shares, skipped=sorted(self.skipped))

    def load_state_dict(self, s):
        self.shares, self.skipped = dict(s["shares"]), set(s["skipped"])
