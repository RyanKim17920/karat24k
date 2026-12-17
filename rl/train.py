"""On-policy RL with the RLOO advantage (leave-one-out baseline). Run it with scripts/rl_joint.sh, rl_math.sh or rl_agentic_code.sh.

One step:
  1. The domain mix and groups_per_step give the number of prompts per domain (rl/domain_mix.py).
  2. The scheduler picks prompts, samples and scores them with the current weights and builds the groups (rl/scheduler.py).
  3. Loss: advantage times log-prob, averaged over all generated tokens of the step (rl/losses.py).
  4. Gradient clipping and one AdamW step. The samples are not used again.
Every eval_every steps the held-out panel is sampled and the weights are saved (rl/monitor.py has the rules that act on the results).

With several processes each one samples and trains on its part of the prompts. The loss is divided by the token count of all processes, so
the sum of the gradients is the gradient of the whole batch.

Files in out_dir:
    config.json                   resolved config
    rolling.pt                    full state, overwritten every ckpt_every steps. A restart continues from it
    panel/step_<N>.pt, final.pt   weights in the training dtype
    logs/*.jsonl                  train, panel, panel_counts, events, pool, episodes. After a crash, the steps since the last
                                  rolling.pt appear twice
    STOPPED                       written when a stop rule ended the run. A restart then does nothing
SIGTERM, SIGUSR1 or a file SAVE_AND_EXIT in out_dir saves rolling.pt after the current step and ends the run with exit code 0.
"""
from __future__ import annotations

import json
import os
import re
import signal
import sys
import time
import zlib
from dataclasses import dataclass

import torch

from karat import checkpoint
from rl.config import build_config
from rl.curriculum import TierCurriculum
from rl.distributed import Dist, shard_quotas
from rl.domain_mix import DomainMix
from rl.hint_lane import HintLane
from rl.losses import rloo_advantages, rloo_token_loss
from rl.monitor import Monitor
from rl.rollout import RewardSigns, Roller, Tasks
from rl.sampler import chunks, load_policy
from rl.scheduler import Request, Scheduler, quotas_from_shares

PANEL_CHUNK = 64                              # panel prompts per sampling call


def flip_mode(item, share):
    """Render a fixed share of the prompts (chosen by a hash of the id) in the other reasoning mode."""
    from rl.template import EMPTY_THINK
    if zlib.crc32(item["id"].encode()) % 10000 >= share * 10000:
        return item
    text, meta = item["prompt_text"], dict(item.get("meta") or {})
    if meta.get("reasoning", "on") == "on":
        text, meta["reasoning"] = text.replace("Reasoning: on", "Reasoning: off", 1), "off"
        if not text.endswith(EMPTY_THINK):
            text += EMPTY_THINK
    else:
        text, meta["reasoning"] = text.replace("Reasoning: off", "Reasoning: on", 1).removesuffix(EMPTY_THINK), "on"
    return dict(item, prompt_text=text, meta=meta)


def read_pools(cfg):
    """({domain: train items}, {domain: panel items})"""
    out = []
    for split in ("train", "panel"):
        pools = {}
        for d in cfg.domains:
            with open(os.path.join(cfg.domain_pools.get(d) or os.path.join(cfg.pools_dir, d), f"{split}.jsonl")) as f:
                pools[d] = [dict(json.loads(line), domain=d) for line in f if line.strip()]
        out.append(pools)
    return tuple(out)


def prepare_pools(cfg, train, panel):
    tiers = set(cfg.agentic_mt_tiers)

    def prepare(pools):
        out = {}
        for d in cfg.domains:
            items = pools[d]
            if d == "agentic_mt":
                items = [it for it in items if it["meta"]["tier"] in tiers]
            if cfg.mode_flip.get(d, 0) > 0:
                items = [flip_mode(it, cfg.mode_flip[d]) for it in items]
            if not items:
                raise ValueError(f"no prompts for domain {d}")
            out[d] = items
        return out

    return prepare(train), {d: items[: cfg.panel_items] for d, items in prepare(panel).items()}


@dataclass
class Row:
    """One rollout of the training batch."""
    domain: str
    prompt_ids: list
    ids: list
    mask: list
    sampler_logp: list
    advantage: float


def build_rows(batch):
    rows = []
    for g in batch:
        advantages = rloo_advantages([r.reward for r in g.rollouts]).tolist()
        rows += [Row(g.domain, r.prompt_ids or g.prompt_ids, r.ids, r.mask, r.logp, a)
                 for r, a in zip(g.rollouts, advantages) if sum(r.mask) > 0]
    return rows


def add_counts(dicts):
    """Sum {key: number} or {key: {key: number}} over dicts."""
    out = {}
    for d in dicts:
        for k, v in d.items():
            out[k] = add_counts([out.get(k, {}), v]) if isinstance(v, dict) else out.get(k, 0) + v
    return out


class Trainer:
    def __init__(self, cfg, policy=None, pools=None, tasks=None):
        self.cfg, self.D = cfg, Dist(cfg.device)
        self.policy = policy or load_policy(cfg.init_ckpt, cfg.model_config, self.D.device, getattr(torch, cfg.dtype))
        self.model = self.policy.model
        self.D.bcast_params(self.model)
        if cfg.freeze_ngram:
            frozen = [p for name, p in self.model.named_parameters() if re.search(cfg.freeze_regex, name)]
            if not frozen:
                raise ValueError(f"freeze_regex {cfg.freeze_regex!r} matches no parameter of the model")
            for p in frozen:
                p.requires_grad_(False)
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(self.params, lr=cfg.lr, betas=cfg.betas, weight_decay=cfg.weight_decay)
        self.train_pools, self.panel = prepare_pools(cfg, *(pools or read_pools(cfg)))
        seed = cfg.seed + 1009 * self.D.rank
        self.sched = Scheduler(cfg, self.train_pools, self._encode_prompt, seed)
        self.hint = HintLane(cfg, self.policy.encode, seed) if cfg.hint else None
        self.mix = DomainMix(cfg, self.train_pools)
        self.monitor = Monitor(cfg)
        self.roller = Roller(cfg, self.policy, tasks or Tasks.default(), self._encode_prompt, self.D.rank)
        self.curriculum = None
        if cfg.curriculum and "agentic_mt" in self.train_pools:
            self.curriculum = TierCurriculum.from_cfg(cfg, {it["meta"]["tier"] for it in self.train_pools["agentic_mt"]})
            self.sched.set_curriculum("agentic_mt", self.curriculum)
            self.roller.curriculum = self.curriculum
        self.step, self.stop, self.interrupted = 0, None, False
        if self.D.main:
            os.makedirs(self._path("logs"), exist_ok=True)
            with open(self._path("config.json"), "w") as f:
                json.dump({**cfg.to_dict(), "world": self.D.world}, f, indent=1)
        self.D.barrier()

    def _path(self, *parts):
        return os.path.join(self.cfg.out_dir, *parts)

    def _encode_prompt(self, text):
        return ([self.policy.eos] if self.cfg.prompt_eos_prefix else []) + list(self.policy.encode(text))

    def _log(self, name, rec):
        if self.D.main:
            with open(self._path("logs", f"{name}.jsonl"), "a") as f:
                f.write(json.dumps(rec) + "\n")

    def _print(self, text):
        if self.D.main:
            print(text, flush=True)

    # ---- checkpoints
    def save_rolling(self):
        """One file for all processes, so that the weights and the prompt statistics always belong to the same step."""
        ranks = self.D.gather(dict(sched=self.sched.state_dict(), hint=self.hint and self.hint.state_dict(), calls=self.roller.calls))
        if self.D.main:
            checkpoint.write(dict(model=self.model.state_dict(), opt=self.opt.state_dict(), step=self.step, mix=self.mix.state_dict(),
                                  monitor=self.monitor.state_dict(), curriculum=self.curriculum and self.curriculum.state_dict(),
                                  ranks=ranks), self._path("rolling.pt"))
        self.D.barrier()

    def resume(self) -> bool:
        state = checkpoint.load_rolling(self._path("rolling.pt"), self.D.rank, self.D.world)
        if state is None:
            return False
        self.model.load_state_dict(state["model"])
        self.opt.load_state_dict(state["opt"])
        self.step = state["step"]
        self.mix.load_state_dict(state["mix"])
        self.monitor.load_state_dict(state["monitor"])
        if self.curriculum:
            self.curriculum.load_state_dict(state["curriculum"])
        ranks = state["ranks"]
        if len(ranks) != self.D.world:
            self._print(f"warning: rolling.pt was saved by {len(ranks)} processes, now there are {self.D.world}. "
                        "The prompt statistics of some processes are lost or start empty")
        if self.D.rank < len(ranks):
            mine = ranks[self.D.rank]
            self.sched.load_state_dict(mine["sched"])
            if self.hint:
                self.hint.load_state_dict(mine["hint"], self.sched.by_id)
            self.roller.calls = mine["calls"]
        self._print(f"resumed at step {self.step}")
        return True

    def _save_weights(self, *name):
        if self.D.main:
            checkpoint.write(dict(model=self.model.state_dict(), step=self.step), self._path(*name))

    # ---- panel
    def panel_eval(self):
        c, D, t0 = self.cfg, self.D, time.time()
        counts, sums = {d: [] for d in self.panel}, dict(rollouts=0, tokens=0, unfinished=0)
        for d, items in self.panel.items():
            mine = range(D.rank, len(items), D.world)
            for start in range(0, len(mine), PANEL_CHUNK):
                part = mine[start: start + PANEL_CHUNK]
                requests = [Request(items[i], self.sched.prompt_ids(items[i]), c.panel_n, "panel") for i in part]
                for i, rollouts in zip(part, self.roller(requests)):
                    counts[d].append((i, sum(r.success for r in rollouts)))
                    for k, v in rollout_sums(rollouts).items():
                        if k in sums:
                            sums[k] += v
        parts = D.gather((counts, sums, self._reference_nll()))
        rec = events = None
        if D.main:
            counts = {d: [k for _, k in sorted(x for p in parts for x in p[0][d])] for d in self.panel}
            sums, nll = add_counts(p[1] for p in parts), add_counts(p[2] for p in parts)
            extra = dict(panel_len=sums["tokens"] / sums["rollouts"], panel_loop_rate=sums["unfinished"] / sums["rollouts"],
                         val_nll=nll["nll"] / nll["tokens"] if nll["tokens"] else None, panel_s=time.time() - t0)
            rec, events = self.monitor.log_eval(counts, self.step, extra, self.sched.force_g)
        rec, events = D.bcast((rec, events))
        if c.ddp_param_check:
            with torch.no_grad():
                sums = D.gather(sum(float(p.double().sum()) for p in self.params))
            if max(sums) != min(sums):
                events.append(dict(level="alert", rule="param_drift", step=self.step, msg=f"parameter sums differ by {max(sums) - min(sums):.2e}"))
                D.bcast_params(self.model)
        self._log("panel", dict(rec, domains={d: {k: v for k, v in x.items() if k != "counts"} for d, x in rec["domains"].items()}))
        self._log("panel_counts", dict(step=self.step, n=c.panel_n, domains={
            d: dict(ids=[it["id"] for it in self.panel[d]], counts=x["counts"]) for d, x in rec["domains"].items()}))
        self._save_weights("panel", f"step_{self.step:06d}.pt")
        top = f"p{max(c.pass_ks)}"
        self._print(f"[panel {self.step}] " + " ".join(f"{d} p1={x['p1']:.3f} {top}={x[top]:.3f}" for d, x in rec["domains"].items()))
        self._handle(events)

    def _reference_nll(self):
        """Summed negative log-prob of the reference solutions in this process's part of the panel, and their token count."""
        seqs, starts = [], []
        for items in self.panel.values():
            for it in items[self.D.rank:: self.D.world]:
                ref = self.policy.encode(it["ref_solution"]) if it.get("ref_solution") else None
                if ref:
                    prompt = self.sched.prompt_ids(it)
                    seqs.append(prompt + list(ref))
                    starts.append(len(prompt))
        logps = self.policy.token_logprobs(seqs, starts)
        return dict(nll=-sum(float(lp.sum()) for lp in logps), tokens=sum(len(lp) for lp in logps))

    # ---- training step
    needs_forward = staticmethod(lambda row: row.advantage != 0)     # other rows have no gradient, but count as tokens

    def loss(self, rows, logps, masks, ntok):
        """(loss, {name: {key: number}} to be summed over the step)"""
        return rloo_token_loss(logps, [r.advantage for r in rows], masks, ntok), {}

    def loss_metrics(self, sums) -> dict:
        return {}

    def backward(self, rows, ntok) -> dict:
        """Accumulate the gradient of this process's rows in micro-batches. Returns summed metrics."""
        rows = sorted((r for r in rows if self.needs_forward(r)), key=lambda r: len(r.prompt_ids) + len(r.ids))
        total = dict(loss=0.0, kl=0.0, ent=0.0, trained_tokens=0)
        for part in chunks([len(r.prompt_ids) + len(r.ids) for r in rows], self.cfg.train_tokens_per_mb):
            mb = [rows[i] for i in part]
            logps, ents = self.policy.token_logprobs([r.prompt_ids + r.ids for r in mb], [len(r.prompt_ids) for r in mb], grad=True,
                                                     entropy=True)
            masks = [torch.tensor(r.mask, device=lp.device) for r, lp in zip(mb, logps)]
            loss, extra = self.loss(mb, logps, masks, ntok)
            loss.backward()
            sums = dict(loss=float(loss.detach()), kl=0.0, ent=0.0, trained_tokens=0, **extra)
            for r, lp, ent, m in zip(mb, logps, ents, masks):
                sums["kl"] += float(((torch.tensor(r.sampler_logp, device=lp.device) - lp.detach()) * m).sum())
                sums["ent"] += float((ent * m).sum())
                sums["trained_tokens"] += int(m.sum())
            total = add_counts([total, sums])
        return total

    def train_step(self) -> dict:
        c, D, t0 = self.cfg, self.D, time.time()
        self.roller.step, self.roller.t_sample, self.roller.t_score = self.step, 0.0, 0.0
        quotas = quotas_from_shares(self.mix.shares, c.groups_per_step)
        batch, stats = self.sched.build_batch(self.step, shard_quotas(quotas, D.rank, D.world), self.roller, self.hint)
        curriculum = self._update_curriculum()
        rows, t1 = build_rows(batch), time.time()
        ntok = D.sum(sum(sum(r.mask) for r in rows))
        rec = dict(step=self.step + 1, quotas=quotas, groups=int(D.sum(len(batch))), ntok=ntok, skipped=ntok == 0, lr=None, grad_norm=None)
        sums = {}
        if ntok:
            self.opt.zero_grad(set_to_none=True)
            sums = self.backward(rows, ntok)
            D.sum_grads(self.params)
            rec["lr"] = c.lr * min(1.0, (self.step + 1) / max(1, c.warmup_steps))
            for group in self.opt.param_groups:
                group["lr"] = rec["lr"]
            rec["grad_norm"] = float(torch.nn.utils.clip_grad_norm_(self.params, c.grad_clip))
            self.opt.step()
        self._log_episodes(batch)
        domains = {}
        for g in batch:
            domains[g.domain] = add_counts([domains.get(g.domain, {}), dict(groups=1), rollout_sums(g.rollouts)])
        parts = D.gather(dict(sched=stats, sums=sums, domains=domains, signs=self.roller.take_signs(), largest=max((g.G for g in batch), default=0),
                              t=dict(t_rollout=t1 - t0, t_train=time.time() - t1, t_sample=self.roller.t_sample, t_score=self.roller.t_score)))
        rec.update(add_counts(p["sched"] for p in parts))
        rec.update(self.hint.stats() if self.hint else {}, **curriculum)                    # hint statistics of process 0
        rec.update({k: max(p["t"][k] for p in parts) for k in parts[0]["t"]}, t_step=time.time() - t0)
        rec.update(hack=RewardSigns.merge([p["signs"] for p in parts]), force_g=self.sched.force_g, G_max=max(p["largest"] for p in parts))
        rec.update(_rollout_metrics(add_counts(p["domains"] for p in parts)))
        sums = add_counts(p["sums"] for p in parts)
        if sums:
            n = max(1, sums["trained_tokens"])
            rec.update(loss=sums["loss"], mismatch_kl=sums["kl"] / n, ent_mean=sums["ent"] / n, **self.loss_metrics(sums))
        return rec

    def _update_curriculum(self):
        """Every process gets the success counts of all processes, so the tiers unlock at the same step everywhere."""
        if not self.curriculum:
            return {}
        total = {}
        for part in self.D.gather(self.curriculum.pop()):
            for tier, (k, n) in part.items():
                k0, n0 = total.get(tier, (0, 0))
                total[tier] = (k0 + k, n0 + n)
        self.curriculum.update(total)
        return self.curriculum.stats()

    def _log_episodes(self, batch):
        """A few decoded agentic episodes per step, for reading."""
        shown = [(g, r) for g in batch if g.domain in ("agentic", "agentic_mt") for r in g.rollouts[:2]][: self.cfg.dump_episodes]
        for g, r in shown if self.D.main else []:
            self._log("episodes", dict(step=self.step + 1, id=g.item["id"], domain=g.domain, reward=r.reward, success=r.success,
                                       finish=r.finish, turns=r.turns, prompt_end=self.policy.decode(r.prompt_ids[-400:]),
                                       response=self.policy.decode(r.ids)))

    # ---- run
    def _handle(self, events):
        for e in events:
            self._log("events", e)
            self._print(f"[{e['level']}] step {self.step} {e['rule']}: {e['msg']}")
            if e.get("action") == "raise_g":
                self.sched.force_g = self.cfg.brorl_g
            elif e["level"] == "stop" and self.stop is None:
                self.stop = e

    def _update_mix(self):
        pools = self.D.gather({d: self.sched.pool_stats(d) for d in self.train_pools})
        if self.step % self.cfg.pool_log_every == 0:
            self._log("pool", dict(step=self.step, ranks=pools))
        if self.D.main:
            feasible = {}
            for d in self.train_pools:
                known = [p[d]["feasible"] for p in pools if p[d]["feasible"] is not None]
                feasible[d] = sum(known) / len(known) if known else None
            change = self.mix.maybe_update(self.step, self.monitor.evals, feasible)
            if change:
                self._log("events", dict(change, level="info", rule="domain_mix"))
        self.mix.load_state_dict(self.D.bcast(self.mix.state_dict()))

    def run(self):
        c, D = self.cfg, self.D
        if D.bcast(os.path.exists(self._path("STOPPED"))):
            self._print("this run was ended by a stop rule, see STOPPED")
            return
        resumed = self.resume()
        flag = self._path("SAVE_AND_EXIT")
        for s in (signal.SIGTERM, signal.SIGUSR1):
            signal.signal(s, lambda *_: setattr(self, "interrupted", True))
        self._print(f"{D.world} processes, {sum(p.numel() for p in self.params):,} trainable parameters, prompts "
                    f"{ {d: len(v) for d, v in self.train_pools.items()} }, shares {self.mix.shares}")
        if not resumed and not c.skip_panel0:
            self.panel_eval()
        while self.step < c.steps and self.stop is None:
            rec = self.train_step()
            self.step += 1
            self._log("train", rec)
            if self.step % c.log_every == 0:
                self._print(f"[step {self.step}] " + " ".join(
                    f"{k}={rec[k]:.4g}" for k in ("groups", "reward", "loss", "ent_mean", "resp_len", "loop_rate", "mismatch_kl", "grad_norm", "t_step")
                    if rec.get(k) is not None))
            self._handle(D.bcast(self.monitor.log_train(rec) if D.main else None))
            self._update_mix()
            if self.step % c.eval_every == 0 or self.step == c.steps:
                self.panel_eval()
            leave = D.any(self.interrupted or os.path.exists(flag))
            if leave or self.stop or self.step % c.ckpt_every == 0 or self.step == c.steps:
                self.save_rolling()
            if leave and D.main and os.path.exists(flag):
                os.remove(flag)
            if leave and self.step < c.steps and self.stop is None:
                self._print(f"saved at step {self.step}, run the same command again to continue")
                return
        self._save_weights("final.pt")
        if D.main and self.stop:
            with open(self._path("STOPPED"), "w") as f:
                json.dump(dict(self.stop, best_panel=(self.monitor.best() or {}).get("step")), f)
        self._print(f"finished at step {self.step}")


def rollout_sums(rollouts) -> dict:
    return dict(rollouts=len(rollouts), reward=sum(r.reward for r in rollouts), succ=sum(r.success for r in rollouts),
                tokens=sum(sum(r.mask) for r in rollouts),
                unfinished=sum(r.finish == "length" or bool(r.parts.get("degenerate")) for r in rollouts))


def _rollout_metrics(domains) -> dict:
    """Means over the rollouts of the training groups, in total and per domain."""
    def means(x):
        n = max(1, x["rollouts"])
        return dict(reward=x["reward"] / n, succ=x["succ"] / n, resp_len=x["tokens"] / n, loop_rate=x["unfinished"] / n)

    if not domains:
        return {}
    total = add_counts(domains.values())
    return dict(means(total), G_mean=total["rollouts"] / total["groups"], domains={d: dict(means(x), groups=x["groups"]) for d, x in domains.items()})


def main(trainer=Trainer):
    trainer(build_config(sys.argv[1:])).run()
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
