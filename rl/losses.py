"""Advantages and token-level losses for RLOO and for multi-teacher on-policy distillation (MOPD).

RLOO:  A_i  = r_i - mean of the other rewards in the group
       loss = - sum_i A_i sum_t m_it log p(y_it) / sum_it m_it
MOPD:  a_t  = clip(log p_teacher(y_t) - log p_student(y_t), -c, c), without gradient
       loss = - w_kl sum_it a_it m_it log p_student(y_it) / sum_it m_it
The expected gradient of the MOPD loss on the student's own samples is the gradient of the per-token reverse KL
KL(student || teacher), up to the clip.

The samples come from the current weights and each batch is used for one update, so there is no importance ratio. m is 1 on
generated tokens and 0 on environment tokens. Pass `ntok`, the token count of the whole step over all ranks, so that the losses of
micro-batches and ranks add up to the loss of the full batch.
"""
from __future__ import annotations

import torch


def rloo_advantages(rewards) -> torch.Tensor:
    r = torch.as_tensor(rewards, dtype=torch.float64).flatten()
    G = r.numel()
    if G < 2:
        return torch.zeros(G)
    return ((r * G - r.sum()) / (G - 1)).float()


def _check(logps, other, name):
    if not logps:
        raise ValueError("empty batch")
    if len(other) != len(logps):
        raise ValueError(f"{len(other)} {name} for {len(logps)} sequences")


def rloo_token_loss(logps, adv, masks, ntok=None):
    """logps: list of [T_i] response log-probs with gradient. adv: one advantage per sequence. masks: list of [T_i] in {0, 1}."""
    _check(logps, adv, "advantages")
    _check(logps, masks, "masks")
    num = sum(float(a) * (lp.float() * m).sum() for lp, a, m in zip(logps, adv, masks))
    denom = float(ntok) if ntok is not None else float(sum(m.sum() for m in masks))
    if denom <= 0:
        raise ValueError("no unmasked tokens")
    return -num / denom


def mopd_token_loss(logps, teacher_logps, masks, ntok=None, w_kl=1.0, clip=5.0):
    """Returns (loss, stats). stats are sums over masked tokens: kl = log p_student - log p_teacher, kl_abs, clipped, tok."""
    _check(logps, teacher_logps, "teacher sequences")
    _check(logps, masks, "masks")
    num, stats = 0.0, dict(kl=0.0, kl_abs=0.0, clipped=0, tok=0.0)
    for lp, tl, m in zip(logps, teacher_logps, masks):
        if tl.shape != lp.shape:
            raise ValueError(f"teacher {tuple(tl.shape)} vs student {tuple(lp.shape)}")
        raw = tl.detach().float() - lp.detach().float()
        a = raw.clamp(-clip, clip) if clip > 0 else raw
        num = num + w_kl * (a * m * lp.float()).sum()
        on = m > 0
        stats["kl"] -= float(raw[on].sum())
        stats["kl_abs"] += float(raw[on].abs().sum())
        stats["clipped"] += int((raw != a)[on].sum())
        stats["tok"] += float(m.sum())
    denom = float(ntok) if ntok is not None else stats["tok"]
    if denom <= 0:
        raise ValueError("no unmasked tokens")
    return -num / denom, stats
