# The method is that of Copy-Paste Language Models (arXiv 2610.19247). The copy slot in the padding rows, the query gain, the sink key
# and the ramp follow pull request 379 of modded-nanogpt (https://github.com/KellerJordan/modded-nanogpt), MIT License,
# Copyright (c) 2024 Keller Jordan. License text: third_party/modded-nanogpt-LICENSE.
# MODIFIED: own PyTorch code, with a bonus for matching n-grams.
"""Copy head: mixes the language model's distribution with a pointer over earlier tokens of the same document.

The output row `copy_id` holds c(x), the probability of copying. A pointer attends to earlier positions, with a bonus when the last one, two
or three tokens before that position match the current context, and with a learned sink that takes mass away from copying:

    p(y) = (1 - lambda) p_LM(y | not copy) + lambda p_pointer(y),    lambda = c(x) (1 - sink mass)

Position j proposes token j itself. It matches order 1 when token j-1 equals the current token, and so on.

At the start of pretraining a ramp r < 1 (karat/schedule.py) multiplies both c(x) and the sink's weight exp(sink score).

The pointer scores are a T x T matrix. They are computed in plain PyTorch, in blocks of rows that are recomputed in the backward pass. The
released run used fused GPU kernels for the same maths, which are faster.
The parameters sit directly on the model, in the order in which optimizer states and EMA lists are indexed. Functions here take the model
as `m`.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

IGNORE = -100
MASKED = -1e9
MAX_PROB = 1 - 1e-6
BLOCK_ELEMENTS = 2**26  # pointer scores per block of rows


def add_parameters(m, cfg):
    m.copy_query_gain = nn.Parameter(torch.empty(1))
    m.copy_sink_key = nn.Parameter(torch.empty(cfg.copy_dim))
    m.copy_match_bonus = nn.Parameter(torch.empty(3))  # extra score for a match of order 1, 2, 3


def add_projections(m, cfg):
    """Separate from add_parameters because the model registers these modules later, and that order is fixed."""
    m.copy_query = nn.Linear(cfg.dim, cfg.copy_dim, bias=False)
    m.copy_key = nn.Linear(cfg.dim, cfg.copy_dim, bias=False)


@torch.no_grad()
def reset_parameters(m, gen):
    for layer in (m.copy_query, m.copy_key):
        layer.weight.copy_(torch.empty(layer.weight.shape).normal_(0.0, 0.02, generator=gen))
    m.copy_query_gain.fill_(1.0)
    m.copy_sink_key.zero_()
    m.copy_match_bonus.zero_()


class Pointer:
    """Scores of the positions that each query may copy from.

    queries: [B, Q] indices into the T steps of h, default all of them. Cached steps are keys only.
    """

    def __init__(self, m, h, idx, docs, ramp=1.0, cache=None, queries=None):
        q, k = m.copy_query(h if queries is None else _take(h, queries)).float(), m.copy_key(h).float()
        dim = (q.shape[-1],)
        self.scale = q.shape[-1] ** -0.5
        with torch.autocast(h.device.type, enabled=False):
            q = F.rms_norm(q, dim, eps=1e-6) * m.copy_query_gain.float()
            ramp = ramp if torch.is_tensor(ramp) else torch.full((), ramp, device=h.device)  # no copy from the CPU, for CUDA graphs
            self.log_ramp = ramp.to(h.device, torch.float32).clamp(1e-6, 1.0).log()
            self.sink = (q @ m.copy_sink_key.float()) * self.scale + self.log_ramp
            k = F.rms_norm(k, dim, eps=1e-6).to(torch.bfloat16)
        self.q, self.beta = q.to(torch.bfloat16), m.copy_match_bonus.float()
        self.k = k if cache is None else cache.append("copy.k", k)
        self.tokens = idx if cache is None else cache.append("copy.tokens", idx)
        self.all_ids = docs.all_ids
        self.ids, self.row = (x if queries is None else x.gather(1, queries) for x in (docs.ids, docs.row))

    def blocks(self, width=1):
        """(start, stop) of the query blocks, small enough for tensors of max(S, width) columns."""
        B, S = self.tokens.shape
        Q = self.q.shape[1]
        size = max(1, BLOCK_ELEMENTS // (B * max(S, width)))
        return [(start, min(Q, start + size)) for start in range(0, Q, size)]

    def scores(self, start, stop):
        """Scores [B, stop - start, S] of the queries start..stop over all positions, MASKED where copying is not allowed."""
        row = self.row[:, start:stop]
        S = self.tokens.shape[1]
        with torch.autocast(self.q.device.type, enabled=False):
            s = (self.q[:, start:stop].float() @ self.k.float().transpose(1, 2)) * self.scale
            match, order = True, 0
            for lag in range(3):  # does token (j - 1 - lag) equal token (i - lag)?
                key = F.pad(self.tokens, (lag + 1, 0), value=-1)[:, :S]
                query = F.pad(self.tokens, (lag, 0), value=-1).gather(1, row.clamp_max(S - 1))  # only idle cache rows reach S
                match = match & (key[:, None, :] == query[:, :, None])
                order = order + match.long()
            s = s + F.pad(self.beta.cumsum(0), (1, 0))[order]
            allowed = (torch.arange(S, device=s.device) < row[:, :, None]) & (self.ids[:, start:stop, None] == self.all_ids[:, None, :])
            return torch.where(allowed, s, MASKED)

    def target_mass(self, start, stop, targets):
        """logsumexp of the scores over all positions and over the positions that hold the target."""
        s = self.scores(start, stop)
        hit = self.tokens[:, None, :] == targets[:, start:stop, None]
        return torch.logsumexp(s, -1), torch.logsumexp(torch.where(hit, s, MASKED), -1)


def _take(x, index):
    """x [B, T, D] at the steps index [B, Q]."""
    return x.gather(1, index[..., None].expand(-1, -1, x.shape[-1]))


def _lm_terms(m, cfg, h):
    """(logits, log normaliser without the copy row, log c), in float32."""
    logits = (h @ m.wte.weight.T).float()
    total = torch.logsumexp(logits, -1)
    log_c = logits[..., cfg.copy_id] - total
    return logits, total + torch.log1p(-log_c.exp().clamp_max(MAX_PROB)), log_c


def _distribution(cfg, pointer, lm_terms, start, stop):
    """log p(v) [B, stop - start, vocab_size] for a block of queries. The copy row is -inf."""
    logits, norm, log_c = (x[:, start:stop] for x in lm_terms)
    s = pointer.scores(start, stop)
    everything = torch.logsumexp(s, -1)
    with_sink = torch.logaddexp(everything, pointer.sink[:, start:stop])
    log_rc = pointer.log_ramp + log_c
    lam = (log_rc + everything - with_sink).exp().clamp_max(MAX_PROB)
    tokens = pointer.tokens[:, None, :].expand(s.shape)
    mass = torch.zeros_like(logits).scatter_add_(2, tokens, (s - with_sink[..., None]).exp())
    out = torch.logaddexp((torch.log1p(-lam) - norm)[..., None] + logits, log_rc[..., None] + mass.log())
    out[..., cfg.copy_id] = -math.inf
    return out


def token_logprobs(m, cfg, h, idx, targets, docs, ramp=1.0, entropy=False):
    """log p(target) [B, T] in float32, 0 where the target is IGNORE. With entropy=True also the entropy in nats, without gradient."""
    lm_terms = _lm_terms(m, cfg, h)
    logits, norm, log_c = lm_terms
    log_lm = logits.gather(-1, targets.clamp_min(0)[..., None]).squeeze(-1) - norm
    pointer, parts = Pointer(m, h, idx, docs, ramp), []
    for start, stop in pointer.blocks():
        args = (start, stop, targets)
        parts.append(checkpoint(pointer.target_mass, *args, use_reentrant=False) if torch.is_grad_enabled() else pointer.target_mass(*args))
    everything, on_target = (torch.cat(x, 1) for x in zip(*parts))
    with_sink = torch.logaddexp(everything, pointer.sink)
    log_rc = pointer.log_ramp + log_c
    lam = (log_rc + everything - with_sink).exp().clamp_max(MAX_PROB)
    log_p = torch.logaddexp(torch.log1p(-lam) + log_lm, log_rc + on_target - with_sink)
    log_p = torch.where(targets != IGNORE, log_p, 0.0)
    if not entropy:
        return log_p
    with torch.no_grad():
        parts = []
        for block in pointer.blocks(cfg.vocab_size):
            d = _distribution(cfg, pointer, lm_terms, *block)
            parts.append(-(d.exp() * d.clamp_min(MASKED)).sum(-1))
    return log_p, torch.cat(parts, 1)


def log_probs(m, cfg, h, idx, docs, cache=None, queries=None):
    """log p(v) for every token v, [B, T, vocab_size] in float32, or [B, Q, vocab_size] at the steps `queries` [B, Q]."""
    pointer = Pointer(m, h, idx, docs, cache=cache, queries=queries)
    lm_terms = _lm_terms(m, cfg, h if queries is None else _take(h, queries))
    return torch.cat([_distribution(cfg, pointer, lm_terms, *block) for block in pointer.blocks(cfg.vocab_size)], 1)
