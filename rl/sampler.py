"""Sampling with cached decoding, and per-token log-probs of given sequences.

Both use the output distribution the model is trained with, the mixture of the language model and the copy head. The model provides
token_logprobs, cache_row_bytes, new_cache, prefill and decode_step.

sample() decodes `rows` sequences at once. When a sequence ends, its row is refilled with the next one while the others continue.
Samples of the same prompt share one prefill.
"""
from __future__ import annotations

import contextlib
import dataclasses
from collections import deque

import torch

from karat.config import KaratConfig
from rl.config import RLConfig

# The long-context setting of the last midtraining stage and of SFT. RL and distillation keep it for every length.
FORWARD = dict(rope_scale=KaratConfig.rope_scale, ssmax_pos=KaratConfig.ssmax_pos, loop_k=2)
PAD_MULTIPLE = 128
MAX_FORWARD_TOKENS = 65536                    # padded tokens per forward pass without gradient
REFILL_EVERY = 8                              # decoding steps between checks for finished rows


class Policy:
    def __init__(self, model, encode, decode, eos):
        self.model, self.encode, self.decode, self.eos = model, encode, decode, eos

    @property
    def device(self):
        return next(self.model.parameters()).device

    def with_model(self, model):
        return Policy(model, self.encode, self.decode, self.eos)

    def sample(self, *args, **kw):
        return sample(self, *args, **kw)

    def token_logprobs(self, *args, **kw):
        return token_logprobs(self, *args, **kw)


def load_policy(checkpoint, model_config, device, dtype=torch.float32):
    from karat.checkpoint import load_weights
    from karat.model import Karat
    from karat.tokenizer import decode
    from rl import template
    model = Karat(dataclasses.replace(KaratConfig.from_json(model_config), loop=True))
    load_weights(model, checkpoint)
    tokenizer = template.tokenizer()
    return Policy(model.to(device, dtype), template.encode, lambda ids: decode(tokenizer, ids), template.EOS_ID)


def _autocast(device):
    return torch.autocast("cuda", torch.bfloat16) if device.type == "cuda" else contextlib.nullcontext()


def _padded(n):
    return -(-n // PAD_MULTIPLE) * PAD_MULTIPLE


def _pad(seqs, eos, device):
    """Right-pad with end-of-text tokens. Each one starts a new document, so the padding cannot influence the sequence."""
    x = torch.full((len(seqs), _padded(max(map(len, seqs)))), eos, dtype=torch.long)
    for row, s in zip(x, seqs):
        row[: len(s)] = torch.tensor(s, dtype=torch.long)
    return x.to(device)


def chunks(lengths, max_tokens):
    """Split range(len(lengths)) into consecutive runs whose padded size stays within max_tokens (at least one entry each)."""
    start, longest = 0, 0
    for i, n in enumerate(lengths):
        longest = max(longest, n)
        if i > start and _padded(longest) * (i + 1 - start) > max_tokens:
            yield range(start, i)
            start, longest = i, n
    if lengths:
        yield range(start, len(lengths))


def token_logprobs(policy, seqs, prompt_lens, grad=False, entropy=False):
    """Log-prob of every token of seqs[i][prompt_lens[i]:], as a list of float32 tensors. With entropy=True also the entropy of the
    distribution at each of these positions. With grad=True the whole batch is one forward pass."""
    if any(not 1 <= p < len(s) for s, p in zip(seqs, prompt_lens)):
        raise ValueError("every sequence needs a prompt and at least one more token")
    out, ents = [], []
    device = policy.device
    for part in chunks([len(s) for s in seqs], float("inf") if grad else MAX_FORWARD_TOKENS):
        x = _pad([seqs[i] for i in part], policy.eos, device)
        y = torch.full_like(x, -100)
        for row, i in enumerate(part):
            y[row, prompt_lens[i] - 1: len(seqs[i]) - 1] = x[row, prompt_lens[i]: len(seqs[i])]
        with torch.set_grad_enabled(grad), _autocast(device):
            res = policy.model.token_logprobs(x, y, doc_ids=torch.cumsum(x == policy.eos, 1), entropy=entropy, **FORWARD)
        logp, ent = res if entropy else (res, None)
        for row, i in enumerate(part):
            span = slice(prompt_lens[i] - 1, len(seqs[i]) - 1)
            out.append(logp[row, span])
            if entropy:
                ents.append(ent[row, span])
    return (out, ents) if entropy else out


def _draw(logp, temperature, generator):
    """One token per row and its log-prob at temperature 1. Temperature 0 is greedy."""
    if temperature <= 0:
        y = logp.argmax(-1)
    else:
        w = ((logp - logp.amax(-1, keepdim=True)) / temperature).exp()
        y = (w / torch.empty_like(w).exponential_(generator=generator)).argmax(-1)     # equals a categorical draw
    return y, logp.gather(-1, y[:, None])[:, 0]


@torch.no_grad()
def sample(policy, prompts, n, max_new, seed, stop_ids=(), temperature=1.0, rows=RLConfig.sample_rows, cache_gb=RLConfig.cache_gb):
    """n[i] samples of at most max_new[i] tokens for each prompt (token ids).

    Returns a list per prompt of dict(ids, logp, finish). finish is "eos", "stop" (a token of stop_ids) or "length". The final
    end-of-text or stop token is part of ids, because it is trained on. `cache_gb` limits the rows for long sequences.
    """
    if not len(prompts) == len(n) == len(max_new) or not all(prompts) or min(max_new, default=1) < 1:
        raise ValueError("need one count and one positive token limit per non-empty prompt")
    out = [[None] * k for k in n]
    order = sorted(range(len(prompts)), key=lambda i: (-max_new[i], -len(prompts[i])))     # longest budget first
    queue = deque((i, j) for i in order for j in range(n[i]))
    if not queue:
        return out
    model, device = policy.model, policy.device
    used = [i for i in order if n[i]]
    max_len, width = _padded(max(len(prompts[i]) + max_new[i] for i in used)), max(max_new[i] for i in used)     # padded prompts fit
    R = min(rows, len(queue), max(1, int(cache_gb * 1e9 // model.cache_row_bytes(max_len))))
    with _autocast(device):
        cache = model.new_cache(R, max_len, **FORWARD)
    generator = torch.Generator(device=device).manual_seed(int(seed))
    stops = torch.tensor(sorted({policy.eos, *stop_ids}), device=device)
    every = torch.arange(R, device=device)
    ids = torch.zeros(R, width, dtype=torch.long, device=device)
    logps = torch.zeros(R, width, device=device)
    count, limit = torch.zeros(R, dtype=torch.long, device=device), torch.ones(R, dtype=torch.long, device=device)
    live = torch.zeros(R, dtype=torch.bool, device=device)
    token, logp = torch.zeros(R, dtype=torch.long, device=device), torch.zeros(R, device=device)     # drawn, not yet recorded
    job, size = [None] * R, [0] * R           # size: upper bound of the tokens a row holds

    def refill(free):
        take = [(r, queue.popleft()) for r in free[: len(queue)]]
        by_prompt = {}
        for r, (i, j) in take:
            job[r], size[r] = (i, j), len(prompts[i])
            by_prompt.setdefault(i, []).append(r)
        todo = list(by_prompt)
        for part in chunks([len(prompts[i]) for i in todo], MAX_FORWARD_TOKENS):
            batch = [todo[k] for k in part]
            targets = [torch.tensor(by_prompt[i], device=device) for i in batch]
            with _autocast(device):
                dist = model.prefill(cache, _pad([prompts[i] for i in batch], policy.eos, device), [len(prompts[i]) for i in batch],
                                     targets)
            rs = torch.cat(targets)
            token[rs], logp[rs] = _draw(dist, temperature, generator)
            count[rs], live[rs] = 0, True
            limit[rs] = torch.tensor([max_new[i] for i in batch for _ in by_prompt[i]], device=device)

    def harvest():
        ended = [r for r, on in enumerate(live.tolist()) if not on and job[r] is not None]
        if not ended:
            return
        lengths = count[ended].tolist()
        for r, k, t, lp in zip(ended, lengths, ids[ended].tolist(), logps[ended].tolist()):
            (i, j), job[r] = job[r], None
            last = t[k - 1]
            finish = "eos" if last == policy.eos else "stop" if last in stop_ids else "length"
            out[i][j] = dict(ids=t[:k], logp=lp[:k], finish=finish)

    refill(list(range(R)))
    step = 0
    while True:
        at = count.clamp_max(width - 1)
        ids[every, at] = torch.where(live, token, ids[every, at])
        logps[every, at] = torch.where(live, logp, logps[every, at])
        count += live
        live &= ~torch.isin(token, stops) & (count < limit)
        step += 1
        if step % REFILL_EVERY == 0:
            harvest()
            free = [r for r in range(R) if job[r] is None]
            if not queue and len(free) == R:
                return out
        else:
            free = []
        size = [s + 1 for s in size]
        window = min(max_len, max((size[r] for r in range(R) if job[r] is not None), default=1))
        if len(free) < R:
            with _autocast(device):
                dist = model.decode_step(cache, token, live, window)
            token, logp = _draw(dist, temperature, generator)
        if queue and len(free) >= min(max(1, R // 8), len(queue)):
            refill(free)


@torch.no_grad()
def check_cached_decoding(policy, seqs, prompt_lens):
    """Largest difference between the log-probs of cached decoding and of the full forward pass, on the given tokens."""
    model, device, worst = policy.model, policy.device, 0.0
    full = token_logprobs(policy, seqs, prompt_lens)
    with _autocast(device):
        cache = model.new_cache(len(seqs), _padded(max(map(len, seqs))), **FORWARD)
        dist = model.prefill(cache, _pad([s[:p] for s, p in zip(seqs, prompt_lens)], policy.eos, device), list(prompt_lens),
                             [torch.tensor([r], device=device) for r in range(len(seqs))])
        for t in range(max(map(len, full))):
            on = [r for r in range(len(seqs)) if t < len(full[r])]
            fed = torch.tensor([s[p + t] if p + t < len(s) else policy.eos for s, p in zip(seqs, prompt_lens)], device=device)
            for r in on:
                worst = max(worst, abs(float(dist[r, fed[r]]) - float(full[r][t])))
            live = torch.tensor([p + t + 1 < len(s) for s, p in zip(seqs, prompt_lens)], device=device)
            if live.any():
                window = max(p + t + 1 for s, p in zip(seqs, prompt_lens) if p + t + 1 < len(s))
                dist = model.decode_step(cache, fed, live, window)
    return worst
