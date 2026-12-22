"""Multi-teacher on-policy distillation (MOPD), the last stage of the release. Run it with scripts/mopd.sh.

The student samples and is trained toward one frozen teacher per prompt, through the log-probs of the sampled tokens (rl/losses.py). The
domain of the prompt selects the teacher. A fixed share of the prompts in mopd_anchor_domains is trained toward the anchor checkpoint
instead, which keeps the student close to the model before RL. Sampling, panel, checkpoints and logs are those of rl/train.py. Rewards are
measured but not trained on.
"""
from __future__ import annotations

import copy
import zlib

from karat.checkpoint import load_weights
from rl.losses import mopd_token_loss
from rl.train import Trainer, main


def in_anchor_share(prompt_ids, share) -> bool:
    """The same answer for a prompt in every step and process."""
    return zlib.crc32(",".join(map(str, prompt_ids)).encode()) / 2 ** 32 < share


class MOPDTrainer(Trainer):
    def __init__(self, cfg, policy=None, pools=None, tasks=None):
        super().__init__(cfg, policy, pools, tasks)
        missing = sorted(set(self.train_pools) - set(cfg.teachers))
        if missing:
            raise ValueError(f"no teacher for {missing}")
        if cfg.mopd_anchor_frac > 0 and not cfg.mopd_anchor:
            raise ValueError("mopd_anchor_frac needs mopd_anchor")
        # One teacher module whose weights are exchanged, because all checkpoints have the student's architecture.
        self.teacher = self.policy.with_model(copy.deepcopy(self.model).requires_grad_(False))
        paths = {cfg.teachers[d] for d in self.train_pools} | ({cfg.mopd_anchor} if cfg.mopd_anchor_frac > 0 else set())
        self.teacher_weights, self.loaded = {}, None
        for path in sorted(paths):
            load_weights(self.teacher.model, path)
            self.teacher_weights[path] = {k: v.clone() for k, v in self.teacher.model.state_dict().items()}

    needs_forward = staticmethod(lambda row: True)

    def route(self, row):
        """(name in the logs, checkpoint of the teacher)"""
        c = self.cfg
        if row.domain in c.mopd_anchor_domains and in_anchor_share(row.prompt_ids, c.mopd_anchor_frac):
            return f"{row.domain}_anchor", c.mopd_anchor
        return row.domain, c.teachers[row.domain]

    def teacher_logps(self, rows, paths):
        out = [None] * len(rows)
        for path in sorted(set(paths)):
            if path != self.loaded:
                self.teacher.model.load_state_dict(self.teacher_weights[path])
                self.loaded = path
            at = [i for i, p in enumerate(paths) if p == path]
            logps = self.teacher.token_logprobs([rows[i].prompt_ids + rows[i].ids for i in at], [len(rows[i].prompt_ids) for i in at])
            for i, lp in zip(at, logps):
                out[i] = lp
        return out

    def loss(self, rows, logps, masks, ntok):
        c = self.cfg
        names, paths = zip(*map(self.route, rows))
        targets = self.teacher_logps(rows, paths)
        total, stats = 0.0, {}
        for name in sorted(set(names)):
            at = [i for i, n in enumerate(names) if n == name]
            part, stats[name] = mopd_token_loss([logps[i] for i in at], [targets[i] for i in at], [masks[i] for i in at], ntok,
                                                c.mopd_kl_weight, c.mopd_adv_clip)
            total = total + part
        return total, dict(mopd=stats)

    def loss_metrics(self, sums):
        """Reverse KL per token (estimated on the samples), its mean absolute log-ratio and the share of clipped tokens."""
        total = {k: sum(x[k] for x in sums["mopd"].values()) for k in ("kl", "kl_abs", "clipped", "tok")}
        return dict(mopd_kl=total["kl"] / total["tok"], mopd_abs_logratio=total["kl_abs"] / total["tok"],
                    mopd_clip_frac=total["clipped"] / total["tok"],
                    mopd_kl_by_domain={d: x["kl"] / x["tok"] for d, x in sorted(sums["mopd"].items())})


if __name__ == "__main__":
    main(MOPDTrainer)
