"""A small model with the decoding interface of karat.model.Karat, and small tasks, for CPU tests of the RL code.

The model has one attention layer with document masking, positions that restart in each document, and a copy head, so that cached decoding
has the same kinds of state to carry as the real model. A response succeeds if its first character is in the answer of the prompt.
"""
import random
import string
from types import SimpleNamespace

import torch
import torch.nn as nn

from rl.config import build_config
from rl.rollout import Tasks
from rl.sampler import Policy

CHARS = string.ascii_lowercase + string.digits + " :?#"
EOS, VOCAB = 0, 1 + len(CHARS)


def encode(text):
    return [CHARS.index(c) + 1 for c in text if c in CHARS]


def decode(ids):
    return "".join(CHARS[i - 1] for i in ids if 0 < i < VOCAB)


class TinyModel(nn.Module):
    def __init__(self, dim=24, seed=0):
        super().__init__()
        self.dim = dim
        self.embed = nn.Embedding(VOCAB, dim)
        self.ngram_table_0 = nn.Parameter(torch.empty(VOCAB, dim))      # named like an n-gram table, so the trainer freezes it
        self.qkv = nn.Linear(dim, 3 * dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))
        self.head = nn.Linear(dim, VOCAB)
        self.gate = nn.Linear(dim, 1)
        self.register_buffer("freq", torch.linspace(0.1, 2.0, dim))
        generator = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(torch.randn(p.shape, generator=generator) * 0.3)

    def _inputs(self, ids, position):
        x = self.embed(ids) + self.ngram_table_0[ids] + torch.sin((position[..., None] + 1) * self.freq)
        return (x, *self.qkv(x).chunk(3, -1))

    def _mixture(self, x, q, keys, values, tokens, mask):
        """x, q [B, Q, D], keys and values [B, K, D], tokens [B, K], mask [B, Q, K] -> log-probs [B, Q, V]"""
        w = (q @ keys.transpose(1, 2) / self.dim ** 0.5).masked_fill(~mask, -1e9).softmax(-1)
        x = x + w @ values
        x = x + self.mlp(x)
        lam = torch.sigmoid(self.gate(x))
        copied = torch.zeros(*x.shape[:2], VOCAB).scatter_add(2, tokens[:, None].expand_as(w), w)
        return ((1 - lam) * self.head(x).softmax(-1) + lam * copied).clamp_min(1e-30).log()

    def _full(self, idx):
        idx = idx.clamp_max(VOCAB - 1)                                # the control tokens of hints share the last embedding
        B, T = idx.shape
        at = torch.arange(T).expand(B, T)
        start = torch.where(idx == EOS, at, 0).cummax(1).values
        doc = torch.cumsum(idx == EOS, 1)
        mask = (doc[:, None] == doc[:, :, None]) & (at[:, None] <= at[:, :, None])
        x, q, k, v = self._inputs(idx, at - start)
        return self._mixture(x, q, k, v, idx, mask), (k, v, start)

    def token_logprobs(self, idx, targets, doc_ids=None, entropy=False, **_):
        logp = self._full(idx)[0]
        out = logp.gather(-1, targets.clamp_min(0)[..., None])[..., 0]
        return (out, -(logp.exp() * logp).sum(-1).detach()) if entropy else out

    def cache_row_bytes(self, max_len):
        return max_len * (2 * self.dim * 4 + 8)

    def new_cache(self, rows, max_len, **_):
        return SimpleNamespace(k=torch.zeros(rows, max_len, self.dim), v=torch.zeros(rows, max_len, self.dim), length=torch.zeros(rows).long(),
                               tokens=torch.zeros(rows, max_len).long(), start=torch.zeros(rows).long())

    def prefill(self, cache, idx, lengths, rows):
        logp, (k, v, start) = self._full(idx)
        idx, out = idx.clamp_max(VOCAB - 1), []
        for u, (n, rs) in enumerate(zip(lengths, rows)):
            cache.k[rs, :n], cache.v[rs, :n], cache.tokens[rs, :n] = k[u, :n], v[u, :n], idx[u, :n]
            cache.length[rs], cache.start[rs] = n, start[u, n - 1]
            out.append(logp[u, n - 1].expand(len(rs), -1))
        return torch.cat(out)

    def decode_step(self, cache, tokens, live, window):
        on = live.nonzero()[:, 0]
        at, ids = cache.length[on], tokens[on]
        assert not len(on) or int(at.max()) < window <= cache.k.shape[1]
        cache.start[on] = torch.where(ids == EOS, at, cache.start[on])
        x, q, k, v = self._inputs(ids[:, None], (at - cache.start[on])[:, None])
        cache.k[on, at], cache.v[on, at], cache.tokens[on, at], cache.length[on] = k[:, 0], v[:, 0], ids, at + 1
        where = torch.arange(window)
        mask = (where <= at[:, None]) & (where >= cache.start[on][:, None])
        out = torch.full((len(tokens), VOCAB), float("nan"))          # a caller that reads an idle row fails
        out[on] = self._mixture(x, q, cache.k[on, :window], cache.v[on, :window], cache.tokens[on, :window], mask[:, None])[:, 0]
        return out


def policy(seed=0):
    return Policy(TinyModel(seed=seed), encode, decode, EOS)


def pools(domains, n_train=200, n_panel=12, seed=0):
    rng = random.Random(seed)
    train, panel = {}, {}
    for domain in domains:
        for split, n, out in (("train", n_train, train), ("panel", n_panel, panel)):
            out[domain] = []
            for i in range(n):
                k = rng.choice([0, 2, 6, 12, 20, 30])
                answer = "".join(rng.sample(CHARS[:36], k))
                out[domain].append(dict(id=f"{domain}-{split}-{i}", domain=domain, source="tiny", prompt_text=f"{domain} {i}:", answer=answer,
                                        ref_solution=f"{rng.choice(CHARS[:36])}x yz", meta=dict(tier=1 + i % 3, validated=True, reasoning="off")))
    return train, panel


def score_batch(items, texts, finishes, metas, strip_eos):
    ok = [f != "length" and t[:1] != "" and t[0] in it["answer"] for it, t, f in zip(items, texts, finishes)]
    return [dict(reward=float(o), success=o, parts={}) for o in ok]


class Env:
    """Two turns: an observation after the first answer, then the second answer is scored."""

    def __init__(self, item, err_resend_pen=0.0):
        self.item, self.turn, self.last = item, 0, ""

    def reset(self):
        return self.item["prompt_text"]

    def step(self, text):
        self.turn, self.last = self.turn + 1, text
        return (None, True, {}) if self.turn == 2 else (" ok:", False, {})

    def final_reward(self):
        ok = self.last[:1] != "" and self.last[0] in self.item["answer"]
        return dict(reward=float(ok), success=ok, parts={})


def tasks():
    return Tasks(score_batch, Env, lambda text: text[:1])


def config(out_dir, **kw):
    base = dict(out_dir=str(out_dir), device="cpu", steps=4, groups_per_step=8, lr=3e-3, warmup_steps=2, panel_n=4, pass_ks=(1, 4), eval_every=2,
                skip_panel0=False, ckpt_every=2, train_tokens_per_mb=1024, sample_rows=32, agent_episode_tokens=24, agent_max_turns=3,
                agentic_mt_episode_tokens=24, agentic_mt_max_turns=3, max_new={"math": 6, "code": 6, "if": 6, "agentic": 4, "agentic_mt": 4},
                ent_stop_abs=0.0, hack_min_prompts=10 ** 6, curriculum_min_obs=16)
    return build_config([], **{**base, **kw})


def trainer(cls, out_dir, seed=0, **kw):
    cfg = config(out_dir, **kw)
    return cls(cfg, policy(seed), pools(cfg.domains), tasks())
