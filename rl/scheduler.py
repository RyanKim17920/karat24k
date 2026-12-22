"""Chooses the prompts of a step and builds the training groups.

Everything in a batch is sampled from the current weights, because no update happens while a batch is built.

RL (filter_zero_var): each step samples `probe_n` answers for new prompts. A prompt with a mixed outcome is committed: the next step
samples it again with a full group of G answers, so the training samples are always new and the probe only decides. The first step
after a start has nothing committed yet. It probes for two steps and completes its own groups at once, keeping the probe samples.
Only groups with 0 < successes < G are trained on. G aims for `g_minority` expected minority outcomes, within [g_min, g_max].
An all-wrong prompt goes to the hint lane if it is eligible. Up to replay_frac of the groups re-use recently useful prompts.

MOPD (filter_zero_var off): every probed prompt is a group of `probe_n` answers, because the teacher gives a signal either way.

Prompt draws go through a shuffled pool and accept a prompt with a probability that depends on its remembered pass rate and its
source. A prompt with a pass rate in [band_lo, band_hi] near `pass_target` is most likely. Prompts that are solved reliably retire.
"""
from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass, field


@dataclass
class Rollout:
    ids: list                                 # response tokens, including environment turns
    mask: list                                # 1.0 on generated tokens, 0.0 on environment tokens
    logp: list                                # sampler log-prob per token
    finish: str                               # eos | stop | length
    reward: float = 0.0
    success: bool = False
    parts: dict = field(default_factory=dict)
    text: str = ""
    turns: int = 1
    prompt_ids: list = None                   # set when the environment supplies the prompt


@dataclass
class Request:
    item: dict
    prompt_ids: list
    n: int
    tag: str = "probe"                        # probe | commit | carry | replay | hint | hint_probe | panel
    hint_ids: list = field(default_factory=list)   # already part of prompt_ids, scored as part of the response


@dataclass
class Group:
    item: dict
    prompt_ids: list
    rollouts: list
    source: str = "main"                      # main | replay | hint

    @property
    def domain(self):
        return self.item["domain"]

    @property
    def G(self):
        return len(self.rollouts)


def keep_group(rollouts) -> bool:
    return 0 < sum(r.success for r in rollouts) < len(rollouts)


def adaptive_g(p, g_min, g_max, minority, force_g=None) -> int:
    if force_g:
        return int(force_g)
    m = min(p, 1.0 - p)
    return g_max if m <= 0 else int(max(g_min, min(g_max, math.ceil(minority / m - 1e-9))))


def quotas_from_shares(shares, total) -> dict:
    """Largest-remainder rounding of shares * total."""
    s = sum(v for v in shares.values() if v > 0) or 1.0
    raw = {d: total * max(v, 0) / s for d, v in shares.items()}
    q = {d: int(math.floor(v)) for d, v in raw.items()}
    for d in sorted(raw, key=lambda d: raw[d] - q[d], reverse=True)[: total - sum(q.values())]:
        q[d] += 1
    return q


def source_keys(item):
    m, src = item.get("meta") or {}, item.get("source")
    return f"{src}@{m.get('test_format')}", f"{src}@{m.get('difficulty')}", src


class Scheduler:
    def __init__(self, cfg, pools, encode, seed=0):
        self.cfg = cfg
        self.pools = {d: list(v) for d, v in pools.items()}
        self.by_id = {it["id"]: it for v in self.pools.values() for it in v}
        self.encode = encode
        self.rng = random.Random(seed)
        self.post = {}                        # id -> Beta posterior [a, b]
        self.last_mixed = {}                  # id -> did the latest observation have a mixed outcome
        self.solved = set()                   # ids whose latest observation was all correct
        self.mem = {}                         # id -> [average pass rate, observations, all-correct streak]
        self.retired = set()
        self.bucket = {}                      # source bucket -> [successes, samples]
        self.replay = {d: deque(maxlen=cfg.replay_buffer) for d in self.pools}
        self.order = {d: [] for d in self.pools}
        self.cursor = {d: 0 for d in self.pools}
        self.epoch = {d: 0 for d in self.pools}
        self.carry = []                       # ids committed by the last step
        self.force_g = None
        self.cur_step = 0
        self.curriculum, self.tier_domain, self.tier_pools = None, None, {}
        self._prompt_cache = {}

    # ---- state
    _PLAIN = ("post", "last_mixed", "mem", "bucket", "order", "cursor", "epoch", "carry", "force_g")

    def state_dict(self):
        return dict({k: getattr(self, k) for k in self._PLAIN}, rng=self.rng.getstate(), solved=sorted(self.solved),
                    retired=sorted(self.retired), replay={d: list(q) for d, q in self.replay.items()})

    def load_state_dict(self, s):
        for k in self._PLAIN:
            setattr(self, k, s[k])
        self.rng.setstate(s["rng"])
        self.solved, self.retired = set(s["solved"]), set(s["retired"])
        for d, ids in s["replay"].items():
            self.replay[d] = deque(ids, maxlen=self.cfg.replay_buffer)

    # ---- observations
    def p_mean(self, iid):
        a, b = self.post.get(iid, (self.cfg.prior_a, self.cfg.prior_b))
        return a / (a + b)

    def g_for(self, iid):
        c = self.cfg
        return adaptive_g(self.p_mean(iid), c.g_min, c.g_max, c.g_minority, self.force_g)

    def observe(self, iid, k, n):
        """Record k successes in n samples. Older evidence decays, because the policy changes."""
        c = self.cfg
        a, b = self.post.get(iid, (c.prior_a, c.prior_b))
        a, b = c.prior_a + c.refresh_decay * (a - c.prior_a), c.prior_b + c.refresh_decay * (b - c.prior_b)
        self.post[iid] = [a + k, b + n - k]
        full = n >= c.probe_n
        if k < n:
            self.solved.discard(iid)
        elif full:
            self.solved.add(iid)
        if n <= 0:
            return
        avg, seen, streak = self.mem.get(iid, (k / n, 0, 0))
        if seen:
            avg = (1 - c.pm_beta) * avg + c.pm_beta * k / n
        seen += 1
        streak = (streak + full) if k == n else 0
        self.mem[iid] = [avg, seen, streak]
        if streak >= c.retire_allcorrect or (c.retire_pass > 0 and seen >= 2 and avg >= c.retire_pass):
            self.retired.add(iid)
        bk = self.bucket.setdefault(self._bucket_key(iid), [0, 0])
        bk[0] += k
        bk[1] += n

    def _bucket_key(self, iid):
        it = self.by_id[iid]
        m = it.get("meta") or {}
        return f"{it['domain']}|{it.get('source')}|{m.get('grade', m.get('difficulty', ''))}"

    def feasible_frac(self, domain):
        """Share of the observed prompts whose latest observation was mixed, or None if too few were observed."""
        obs = [self.last_mixed[it["id"]] for it in self.pools[domain] if it["id"] in self.last_mixed]
        return sum(obs) / len(obs) if len(obs) >= self.cfg.skip_min_observed else None

    def pool_stats(self, domain):
        ids = {it["id"] for it in self.pools[domain]}
        est = [self.mem[i][0] for i in ids if i in self.mem]
        return dict(pool=len(ids), feasible=self.feasible_frac(domain), seen=len(est), solved=len(self.solved & ids),
                    retired=len(self.retired & ids), inband=sum(self.cfg.band_lo <= p <= self.cfg.band_hi for p in est))

    # ---- draws
    def prompt_ids(self, item):
        if item["id"] not in self._prompt_cache:
            self._prompt_cache[item["id"]] = list(self.encode(item["prompt_text"]))
        return self._prompt_cache[item["id"]]

    def scheduled(self, v):
        if isinstance(v, (list, tuple)):
            a, b, n = float(v[0]), float(v[1]), max(1, int(v[2]))
            return a + (b - a) * min(1.0, self.cur_step / n)
        return float(v)

    def _in_sources(self, iid, table):
        it = self.by_id[iid]
        return any(k in table.get(it["domain"], ()) for k in source_keys(it))

    def _source_weight(self, iid):
        it = self.by_id[iid]
        table = self.cfg.src_weight.get(it["domain"], {})
        return next((float(table[k]) for k in source_keys(it) if k in table), 1.0)

    def accept_p(self, iid):
        c = self.cfg
        if iid in self.retired:
            return 0.0
        if iid in self.mem:
            p = self.mem[iid][0]
            if p < c.band_lo:
                return c.w_allwrong
            if p > c.band_hi:
                return c.w_high
            if not c.pass_target:
                return 1.0
            return max(c.target_floor, 1.0 - abs(p - self.scheduled(c.pass_target)) / 0.5)
        k, n = self.bucket.get(self._bucket_key(iid), (0, 0))
        p = k / n if n >= c.bucket_min_obs else 0.5
        mixed = 1.0 - p ** 4 - (1.0 - p) ** 4     # chance that 4 samples are mixed, 0.875 at p = 0.5
        return min(1.0, max(c.explore_floor, mixed / 0.875))

    def set_curriculum(self, domain, curriculum):
        """Draw `domain` through per-tier orders, with the tier picked by curriculum.weights()."""
        self.curriculum, self.tier_domain = curriculum, domain
        for it in self.pools[domain]:
            self.tier_pools.setdefault(int((it.get("meta") or {}).get("tier", 1)), []).append(it)
        for t in self.tier_pools:
            key = f"{domain}#t{t}"
            self.order[key], self.cursor[key], self.epoch[key] = [], 0, 0

    def _draw(self, domain, k, exclude):
        if domain != self.tier_domain:
            return self._draw_from(domain, self.pools[domain], k, exclude)
        out = []
        for _ in range(k):
            w = self.curriculum.weights()
            tiers = [t for t in sorted(self.tier_pools) if w[t] > 0]
            first = self.rng.choices(tiers, weights=[w[t] for t in tiers])[0]
            for t in [first] + tiers:             # another unlocked tier if this one has nothing left
                got = self._draw_from(f"{domain}#t{t}", self.tier_pools[t], 1, exclude)
                if got:
                    break
            if not got:
                break
            out += got
        return out

    def _draw_from(self, key, pool, k, exclude):
        c, out = self.cfg, []
        dom = pool[0]["domain"]
        cap, floor = c.easy_cap.get(dom), c.hard_floor.get(dom)
        max_easy = None if cap is None else int(math.floor(self.scheduled(cap) * k + 1e-9))
        max_soft = None if floor is None else k - int(math.ceil(self.scheduled(floor) * k - 1e-9))
        n_easy = n_soft = tries = 0
        left_easy, left_soft = [], []
        while len(out) < k and tries < 2 * len(pool) + k:
            tries += 1
            if self.cursor[key] >= len(self.order[key]):
                self.order[key] = [it["id"] for it in pool]
                self.rng.shuffle(self.order[key])
                self.cursor[key] = 0
                self.epoch[key] += 1
            iid = self.order[key][self.cursor[key]]
            self.cursor[key] += 1
            if iid in exclude:
                continue
            settled = iid in self.solved or not c.abandon_p <= self.p_mean(iid) <= 1 - c.abandon_p
            if settled and self.epoch[key] % 3:   # looked at again in every third pass, because the policy changes
                continue
            if self.rng.random() >= self.accept_p(iid):
                continue
            w = self._source_weight(iid)
            if w < 1.0 and self.rng.random() >= w:
                continue
            easy = max_easy is not None and self._in_sources(iid, c.easy_src)
            hard = self._in_sources(iid, c.hard_src)
            if easy and n_easy >= max_easy:
                left_easy.append(iid)
                continue
            if max_soft is not None and not hard and n_soft >= max_soft:
                left_soft.append(iid)
                continue
            n_easy += easy
            n_soft += not hard
            out.append(self.by_id[iid])
            exclude.add(iid)
        for iid in left_soft + left_easy:         # too few hard prompts found: fill up, easy ones last
            if len(out) >= k:
                break
            if iid not in exclude:
                out.append(self.by_id[iid])
                exclude.add(iid)
        return out

    def _mixed_yield(self, d):
        seen = [self.last_mixed[it["id"]] for it in self.pools[d] if it["id"] in self.last_mixed]
        if len(seen) < 20:
            return self.cfg.probe_yield0
        seen = seen[-2000:]
        return max(0.05, sum(seen) / len(seen))

    def _probes(self, need, used):
        """Probe requests, oversampled because only mixed prompts become groups."""
        c, reqs = self.cfg, []
        total = sum(v for v in need.values() if v > 0)
        for d, k in need.items():
            if k <= 0:
                continue
            n = int(min(math.ceil(k / max(self._mixed_yield(d), 1.0 / c.oversample_cap)), c.oversample_cap * k))
            if c.max_call_samples:
                n = min(n, max(1, int(c.max_call_samples * k / total) // c.probe_n))
            reqs += [Request(it, self.prompt_ids(it), c.probe_n) for it in self._draw(d, n, used)]
        return reqs

    def _remember(self, d, iid):
        if self.p_mean(iid) > self.cfg.retire_p or iid in self.solved or iid in self.retired:
            return
        if iid in self.replay[d]:
            self.replay[d].remove(iid)
        self.replay[d].append(iid)

    # ---- batch
    def build_batch(self, step, quotas, rollout_fn, hint_lane=None):
        """rollout_fn(requests) -> scored rollouts per request. Returns (groups, stats)."""
        self.cur_step = step
        groups = {d: [] for d in quotas}
        st = dict(probed=0, committed=0, abandoned=0, dropped=0, rollouts=0, replay_groups=0, hint_groups=0, hint_added=0,
                  graduated=0, short=0)
        build = self._build_filtered if self.cfg.filter_zero_var else self._build_all
        build(quotas, rollout_fn, hint_lane, groups, st)
        batch = []
        for d, gs in groups.items():
            gs = sorted(gs, key=lambda g: g.source == "main")[: quotas[d]] if len(gs) > quotas[d] else gs
            st["short"] += max(0, quotas[d] - len(gs))
            batch += gs
        self.rng.shuffle(batch)
        return batch, st

    def _build_all(self, quotas, rollout_fn, _hint_lane, groups, st):
        used = set()
        for _ in range(self.cfg.max_rounds):
            reqs = self._probes({d: quotas[d] - len(groups[d]) for d in quotas}, used)
            if not reqs:
                break
            for rq, ro in zip(reqs, rollout_fn(reqs)):
                iid, d = rq.item["id"], rq.item["domain"]
                st["probed"] += 1
                st["rollouts"] += len(ro)
                self.observe(iid, sum(r.success for r in ro), len(ro))
                self.last_mixed[iid] = keep_group(ro) or self.last_mixed.get(iid, False)
                groups[d].append(Group(rq.item, rq.prompt_ids, ro))

    def _build_filtered(self, quotas, rollout_fn, hint_lane, groups, st):
        c = self.cfg
        used = set(hint_lane.ids()) if hint_lane else set()
        reqs = []
        for d, q in quotas.items():
            avail = [i for i in self.replay[d] if i not in used]
            n = min(len(avail), int(math.floor(c.replay_frac * q + 1e-9)))
            for iid in self.rng.sample(avail, n) if n > 0 else []:
                used.add(iid)
                reqs.append(Request(self.by_id[iid], self.prompt_ids(self.by_id[iid]), self.g_for(iid), "replay"))
        if hint_lane:
            reqs += hint_lane.requests(quotas, self.prompt_ids)
        carried, self.carry = self.carry, []
        for iid in carried:
            if iid not in used:
                used.add(iid)
                reqs.append(Request(self.by_id[iid], self.prompt_ids(self.by_id[iid]), self.g_for(iid), "carry"))
        reqs += self._probes({d: q if carried else 2 * q for d, q in quotas.items()}, used)
        follow = []                               # (request for the missing samples, probe samples)
        for rq, ro in zip(reqs, rollout_fn(reqs)) if reqs else []:
            iid, d, k = rq.item["id"], rq.item["domain"], sum(r.success for r in ro)
            st["rollouts"] += len(ro)
            if rq.tag == "hint":
                if keep_group(ro):
                    groups[d].append(Group(rq.item, rq.prompt_ids, ro, "hint"))
                    st["hint_groups"] += 1
                hint_lane.record_hint(iid, k, len(ro))
                continue
            self.observe(iid, k, len(ro))
            if rq.tag == "probe":
                st["probed"] += 1
                self.last_mixed[iid] = keep_group(ro)
                if not keep_group(ro):
                    st["abandoned"] += 1
                    if k == 0 and hint_lane and hint_lane.add(rq.item):
                        st["hint_added"] += 1
                    continue
                st["committed"] += 1
                missing = self.g_for(iid) - len(ro)
                if missing > 0:
                    follow.append((Request(rq.item, rq.prompt_ids, missing, "commit"), ro))
                else:
                    groups[d].append(Group(rq.item, rq.prompt_ids, ro))
                    self._remember(d, iid)
                continue
            if rq.tag == "hint_probe":
                st["graduated"] += hint_lane.record_probe(iid, k)
            self.last_mixed[iid] = keep_group(ro) or (len(ro) < c.g_max and self.last_mixed.get(iid, False))
            if keep_group(ro):
                groups[d].append(Group(rq.item, rq.prompt_ids, ro, "replay" if rq.tag == "replay" else "main"))
                st["replay_groups"] += rq.tag == "replay"
                self._remember(d, iid)
            else:
                st["dropped"] += 1
        if carried:
            self.carry = [rq.item["id"] for rq, _ in follow]
            return
        left, now = {d: quotas[d] - len(groups[d]) for d in quotas}, []
        for rq, probe in follow:
            d = rq.item["domain"]
            if left[d] > 0:
                left[d] -= 1
                now.append((rq, probe))
            else:
                self.carry.append(rq.item["id"])
        for (rq, probe), ro in zip(now, rollout_fn([rq for rq, _ in now])) if now else []:
            iid, d = rq.item["id"], rq.item["domain"]
            st["rollouts"] += len(ro)
            self.observe(iid, sum(r.success for r in ro), len(ro))
            groups[d].append(Group(rq.item, rq.prompt_ids, probe + ro))
            self.last_mixed[iid] = True
            self._remember(d, iid)
