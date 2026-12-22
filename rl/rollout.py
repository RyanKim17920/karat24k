"""Samples and scores the requests of the scheduler.

Single-turn prompts of all domains share one sampling call. Episodes of the agentic domains run turn by turn, all of them together:
sample a turn, pass it to the environment, append the observation with mask 0, continue. An unfinished response or episode that hits the
trainer's own token or turn limit gets reward 0. Recorded episodes (domain agentic) end earlier, at 4,096 context tokens (prompt included)
or 8 turns, inside RecordedEnv, and keep their partial reward.

An episode starts from the context of its environment. A hint in Request.prompt_ids therefore has no effect in the agentic domains.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Callable

from rl.config import ENV_DOMAINS
from rl.scheduler import Rollout


@dataclass
class Tasks:
    """What the trainer needs to know about the tasks. Tests replace it."""
    score_batch: Callable                     # (items, texts, finishes, metas, strip_eos) -> [dict(reward, success, parts)]
    make_env: Callable                        # (item, err_resend_pen) -> environment with reset, step and final_reward
    last_boxed: Callable                      # text -> content of the last \boxed{}, or None
    stop_ids: tuple = ()                      # tokens that end an agentic turn besides end-of-text

    @classmethod
    def default(cls):
        from rl.environments import make_env
        from rl.rewards.dispatch import score_batch
        from rl.rewards.math import last_boxed
        from rl.template import STOP_IDS
        return cls(score_batch, make_env, last_boxed, tuple(STOP_IDS))


_EXIT = re.compile(r"\b(?:sys\.exit|os\._exit|quit\s*\(|exit\s*\()")
_INFINITY = re.compile(r"^[+-]?(?:\\infty|\\infinity|inf(?:inity)?|oo|\\text\{inf(?:inity)?\})$", re.I)     # intervals do not match


class RewardSigns:
    """Signs of reward hacking in the rewarded single-turn samples of a step, read by monitor.reward_hack. Math is counted per prompt,
    because all rewarded samples of one prompt share its answer."""

    def __init__(self):
        self.answers, self.infinite = {}, set()      # boxed answer -> prompt ids, ids with a bare infinity as rewarded answer
        self.code_n = self.code_exit = 0

    def add(self, item, text, last_boxed):
        if item["domain"] == "math":
            answer = (last_boxed(text) or "").strip().replace(" ", "")
            self.answers.setdefault(answer, set()).add(item["id"])
            if _INFINITY.search(answer):
                self.infinite.add(item["id"])
        elif item["domain"] == "code":
            self.code_n += 1
            self.code_exit += bool(_EXIT.search(text))

    @staticmethod
    def merge(parts):
        answers = {}
        for p in parts:
            for a, ids in p.answers.items():
                answers.setdefault(a, set()).update(ids)
        n = len(set().union(*answers.values()))
        top = max(answers, key=lambda a: len(answers[a]), default="")
        code_n = sum(p.code_n for p in parts)
        return dict(math_prompts=n, math_nonfinite=len(set().union(*(p.infinite for p in parts))) / n if n else 0.0, math_top=top[:40],
                    math_top_share=len(answers[top]) / n if n else 0.0, code_n=code_n,
                    code_exit=sum(p.code_exit for p in parts) / code_n if code_n else 0.0)


@dataclass
class _Episode:
    request: int                              # index in the list of requests
    env: object
    prompt_ids: list
    ids: list = field(default_factory=list)
    mask: list = field(default_factory=list)
    logp: list = field(default_factory=list)
    finish: str = "eos"
    done: bool = False
    turns: int = 0
    text: str = ""                            # last turn

    def end(self, finish="eos"):
        self.done, self.finish = True, finish

    def extend(self, ids, logp, mask):
        self.ids += ids
        self.logp += logp
        self.mask += [mask] * len(ids)


class Roller:
    """Calling it with a list of requests returns the scored rollouts of each request."""

    def __init__(self, cfg, policy, tasks, encode_prompt, rank=0):
        self.cfg, self.policy, self.tasks, self.encode_prompt, self.rank = cfg, policy, tasks, encode_prompt, rank
        self.step = 0
        self.calls = 0                        # sampling calls so far, part of the seed
        self.curriculum = None                # observes the training episodes of agentic_mt
        self.signs = RewardSigns()
        self.t_sample = self.t_score = 0.0

    def take_signs(self):
        signs, self.signs = self.signs, RewardSigns()
        return signs

    def _sample(self, prompts, n, max_new, stop_ids=()):
        c, t0 = self.cfg, time.time()
        self.calls += 1
        seed = (c.seed * 1_000_003 + self.step * 10_007 + self.calls + self.rank * 7_919_993) % 2 ** 31
        out = self.policy.sample(prompts, n, max_new, seed, stop_ids=stop_ids, temperature=c.temperature, rows=c.sample_rows,
                                 cache_gb=c.cache_gb)
        self.t_sample += time.time() - t0
        return out

    def __call__(self, requests):
        out = [None] * len(requests)
        for run, want_env in ((self._single_turn, False), (self._episodes, True)):
            at = [i for i, rq in enumerate(requests) if (rq.item["domain"] in ENV_DOMAINS) == want_env]
            if at:
                for i, rollouts in zip(at, run([requests[i] for i in at])):
                    out[i] = rollouts
        return out

    # ---- single turn
    def _single_turn(self, requests):
        c = self.cfg
        sampled = self._sample([rq.prompt_ids for rq in requests], [rq.n for rq in requests],
                               [c.max_new[rq.item["domain"]] for rq in requests])
        out = [[Rollout(s["ids"], [1.0] * len(s["ids"]), s["logp"], s["finish"], text=self.policy.decode(list(rq.hint_ids) + s["ids"]))
                for s in samples] for rq, samples in zip(requests, sampled)]
        t0, flat = time.time(), [(rq, r) for rq, rollouts in zip(requests, out) for r in rollouts]
        scores = self.tasks.score_batch([rq.item for rq, _ in flat], [r.text for _, r in flat], [r.finish for _, r in flat],
                                        [dict(token_ids=r.ids, math_strict=c.math_strict) for _, r in flat], c.strip_eos)
        self.t_score += time.time() - t0
        for (rq, r), score in zip(flat, scores):
            _set_score(r, score)
            if rq.tag != "panel" and r.reward > 0:
                self.signs.add(rq.item, r.text, self.tasks.last_boxed)
        return out

    # ---- episodes
    def _limits(self, domain):
        """(tokens per turn, tokens per episode including observations, turns)"""
        c = self.cfg
        if domain == "agentic_mt":
            return c.max_new[domain], c.agentic_mt_episode_tokens, c.agentic_mt_max_turns
        return c.max_new[domain], c.agent_episode_tokens, c.agent_max_turns

    def _episodes(self, requests):
        episodes = []
        for q, rq in enumerate(requests):
            for _ in range(rq.n):
                env = self.tasks.make_env(rq.item, self.cfg.agentic_mt_err_resend_pen)
                episodes.append(_Episode(q, env, self.encode_prompt(env.reset())))
        limits = [self._limits(rq.item["domain"]) for rq in requests]
        first = True
        while True:
            live = []
            for e in (e for e in episodes if not e.done):
                per_turn, per_episode, turns = limits[e.request]
                budget = min(per_turn, per_episode - len(e.ids))
                if e.turns >= turns or budget <= 0:
                    e.end("length")
                else:
                    live.append((e, budget))
            if not live:
                break
            for e, s in self._sample_turn(live, shared=first):
                self._advance(e, s, requests[e.request].item["domain"], limits[e.request][1])
            first = False
        out = [[] for _ in requests]
        for e in episodes:
            r = Rollout(e.ids, e.mask, e.logp, e.finish, text=e.text, turns=e.turns, prompt_ids=e.prompt_ids)
            _set_score(r, dict(reward=0.0, success=False) if e.finish == "length" else e.env.final_reward())
            out[e.request].append(r)
        if self.curriculum is not None:
            for rq, rollouts in zip(requests, out):
                if rq.item["domain"] == "agentic_mt" and rq.tag != "panel":
                    for r in rollouts:
                        self.curriculum.observe(rq.item["meta"]["tier"], r.success)
        return out

    def _sample_turn(self, live, shared):
        """[(episode, sample)]. In the first turn the episodes of a request have the same context, so they share one prompt."""
        groups = {}
        for k, (e, budget) in enumerate(live):
            groups.setdefault(e.request if shared else k, []).append((e, budget))
        groups = list(groups.values())
        sampled = self._sample([g[0][0].prompt_ids + g[0][0].ids for g in groups], [len(g) for g in groups], [g[0][1] for g in groups],
                               self.tasks.stop_ids)
        return [(e, s) for g, samples in zip(groups, sampled) for (e, _), s in zip(g, samples)]

    def _advance(self, e, s, domain, per_episode):
        ids, logp = list(s["ids"]), list(s["logp"])
        if s["finish"] == "stop":             # the role marker is part of the next observation
            ids, logp = ids[:-1], logp[:-1]
        e.extend(ids, logp, 1.0)
        e.turns += 1
        ended_by_eos = domain == "agentic_mt" and s["finish"] == "eos"      # this environment expects the text without the end token
        e.text = self.policy.decode(ids[:-1] if ended_by_eos else ids)
        if s["finish"] == "length":
            return e.end("length")
        observation, done, _ = e.env.step(e.text)
        if done or observation is None:
            return e.end()
        new = self.policy.encode(observation)
        if len(e.ids) + len(new) >= per_episode:
            return e.end("length")
        e.extend(new, [0.0] * len(new), 0.0)


def _set_score(r, score):
    r.parts = dict(score.get("parts") or {})
    r.reward, r.success = (0.0, False) if r.finish == "length" else (float(score["reward"]), bool(score["success"]))
