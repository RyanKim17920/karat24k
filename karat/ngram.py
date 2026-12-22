# The row and sign hashes are adapted from modded-nanogpt (https://github.com/KellerJordan/modded-nanogpt), MIT License,
# Copyright (c) 2024 Keller Jordan. License text: third_party/modded-nanogpt-LICENSE.
# The gate and the convolution in inject are adapted from DeepSeek Engram (https://github.com/deepseek-ai/Engram), Apache License 2.0,
# Copyright (c) 2023 DeepSeek. License text: third_party/Engram-LICENSE.
# MODIFIED: two hash heads, a bigram decoder and a trigram term. There is one gate per token and no hyper-connections.
"""Hashed bigram tables and their injection into the residual stream.

Two hash heads look up the pair (x_{t-1}, x_t) in two zero-initialised tables of 32-dimensional rows. Each row is multiplied
by a second, independently hashed +-1 pattern, which separates pairs that collide in the row hash. The 64-dimensional
result is projected to the model width, once linearly and once by a small MLP. Another MLP over the bigram vectors of t and t-1 makes
the sum depend on the trigram. `inject` adds it to the input of one block behind a gate that compares it with the residual stream, and
adds a short causal convolution of the gated result.

A third table gives every token a value embedding (stored with 128 dimensions, projected to 768) that some attention layers add to
their values.

The parameters sit directly on the model, in the order in which optimizer states and EMA lists are indexed. Functions here take the model
as `m`.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from karat.cache import with_history
from karat.kda import shift_in_document

SIGN_ROWS = 8192
CONV_TAPS = 4
CONV_DILATION = 2
INIT_SEED_OFFSET = 20920  # separates these random draws from those of the other parameters
VALUE_GATE_INPUTS = 12  # the gates read the first 12 dimensions of the layer input
# Hash multipliers for (x_t, x_{t-1}), one pair per head. Changing them invalidates every trained table.
ROW_HASH = ((36313, 27191), (42665, 15673))
SIGN_HASH = ((48271, 30011), (21011, 46589))


def add_parameters(m, cfg):
    D, w = cfg.dim, cfg.ngram_heads * cfg.ngram_head_dim

    def param(name, *shape):
        setattr(m, name, nn.Parameter(torch.empty(*shape)))

    for head in range(cfg.ngram_heads):
        param(table_name(head), cfg.ngram_rows + 2 * head, cfg.ngram_head_dim)
    m.register_buffer("ngram_sign", torch.empty(SIGN_ROWS, w))
    param("ngram_bigram_proj", w, D)  # linear projection of the bigram vector
    param("ngram_trigram_mlp_gate", 2 * w, 4 * w)  # MLP over the bigram vectors of t and t-1
    param("ngram_trigram_mlp_up", 2 * w, 4 * w)
    param("ngram_trigram_mlp_down", 4 * w, w)
    param("ngram_trigram_proj", w, D)
    param("ngram_bigram_mlp_gate", w, cfg.ngram_decoder_dim)  # MLP over the bigram vector of t
    param("ngram_bigram_mlp_up", w, cfg.ngram_decoder_dim)
    param("ngram_bigram_mlp_down", cfg.ngram_decoder_dim, D)
    param("ngram_inject_scale", 1)
    param("ngram_inject_query_gain", D)
    param("ngram_inject_key_gain", D)
    param("ngram_inject_key_proj", D, D)
    param("ngram_inject_conv", D, CONV_TAPS)
    param("ngram_inject_conv_gain", D)


def add_value_embedding(m, cfg):
    """The table and the per-head gates of the layers that use it."""
    m.value_embed_table = nn.Parameter(torch.empty(cfg.vocab_size, cfg.value_embed_dim))
    m.value_embed_gate = nn.Parameter(torch.empty(len(cfg.value_embed_layers), cfg.heads, VALUE_GATE_INPUTS))


def add_value_projection(m, cfg):
    """Separate from add_value_embedding because the model registers it later, and that order is fixed."""
    m.value_embed_proj = nn.Parameter(torch.empty(cfg.value_embed_dim, cfg.heads * cfg.head_dim))


def value_embedding(m, idx):
    return F.embedding(idx, m.value_embed_table) @ m.value_embed_proj


def table_name(head):
    return f"ngram_table_{head}"


@torch.no_grad()
def reset_parameters(m, cfg, seed):
    gen = torch.Generator().manual_seed(seed + INIT_SEED_OFFSET)
    for head in range(cfg.ngram_heads):
        getattr(m, table_name(head)).zero_()
    for p in (m.ngram_bigram_proj, m.ngram_trigram_mlp_gate, m.ngram_trigram_mlp_up, m.ngram_trigram_mlp_down, m.ngram_trigram_proj,
              m.ngram_bigram_mlp_gate, m.ngram_bigram_mlp_up):  # this order decides which random numbers each matrix gets
        p.copy_(orthogonal(*p.shape, gen))
    m.ngram_bigram_mlp_down.zero_()
    m.ngram_inject_scale.fill_(cfg.ngram_scale_init)
    for gain in (m.ngram_inject_query_gain, m.ngram_inject_key_gain, m.ngram_inject_conv_gain):
        gain.fill_(1.0)
    m.ngram_inject_key_proj.copy_(torch.eye(cfg.dim))
    m.ngram_inject_conv.zero_()
    m.ngram_sign.copy_(torch.randint(0, 2, m.ngram_sign.shape, generator=gen) * 2 - 1)
    m.value_embed_table.copy_(torch.empty(m.value_embed_table.shape).normal_(0.0, 0.02, generator=gen))
    m.value_embed_gate.zero_()
    m.value_embed_proj.copy_(orthogonal(*m.value_embed_proj.shape, gen))


def orthogonal(rows, cols, gen):
    """Orthonormal columns when rows > cols, else orthonormal rows scaled by sqrt(cols / rows)."""
    if rows > cols:
        return torch.linalg.qr(torch.randn(rows, cols, generator=gen))[0]
    return torch.linalg.qr(torch.randn(cols, rows, generator=gen))[0].T * math.sqrt(cols / rows)


def cache_bytes(cfg):
    """Size of what lookup and inject remember per row: a token, a vector pair and the inputs of the convolution, with document ids."""
    return 8 + 4 * (cfg.ngram_heads * cfg.ngram_head_dim + 1) + (CONV_TAPS - 1) * CONV_DILATION * 4 * (cfg.dim + 1)


def hash_pairs(idx, multipliers):
    """XOR of c_j * x_{t-j} in wrapping int32 arithmetic, for t >= 1. idx: [B, T] int32. Returns [B, T - 1]."""
    return torch.bitwise_xor(multipliers[0] * idx[:, 1:], multipliers[1] * idx[:, :-1])


def lookup(m, cfg, idx, docs, cache=None):
    """n-gram embedding [B, T, D] of a token batch. Pairs that span a document start use a fixed row per table."""
    idx, ids, skip = with_history(cache, "ngram.tokens", idx.to(torch.int32), docs.ids, 1)
    no_pair = F.pad(ids[:, 1:] != ids[:, :-1], (1, 0), value=True)
    heads = []
    for head in range(cfg.ngram_heads):
        table = getattr(m, table_name(head))
        unused_row = table.shape[0] - 1
        row = F.pad(torch.remainder(hash_pairs(idx, ROW_HASH[head]), unused_row), (1, 0)).masked_fill(no_pair, unused_row)
        sign = F.pad(torch.bitwise_and(hash_pairs(idx, SIGN_HASH[head]), SIGN_ROWS - 1), (1, 0)).masked_fill(no_pair, 0)
        d = cfg.ngram_head_dim
        heads.append(F.embedding(row.long(), table) * m.ngram_sign[:, head * d : (head + 1) * d][sign.long()])
    c = torch.cat(heads, -1)[:, skip:]
    e = c @ m.ngram_bigram_proj
    e = e + (F.silu(c @ m.ngram_bigram_mlp_gate) * (c @ m.ngram_bigram_mlp_up)) @ m.ngram_bigram_mlp_down
    c_hist, ids, skip = with_history(cache, "ngram.vectors", c, docs.ids, 1)
    pair = torch.cat([c, shift_in_document(c_hist, 1, ids)[:, skip:]], -1)
    return e + ((F.silu(pair @ m.ngram_trigram_mlp_gate) * (pair @ m.ngram_trigram_mlp_up)) @ m.ngram_trigram_mlp_down) @ m.ngram_trigram_proj


def inject(m, cfg, x, e, docs, cache=None):
    """x + g * e' + SiLU(conv(g * e')), with g a scalar gate per token from the match between x and e' = scale * e."""
    D = (cfg.dim,)
    e = (m.ngram_inject_scale * e).float()
    query = F.rms_norm(x.float(), D, m.ngram_inject_query_gain, eps=1e-6)
    key = F.rms_norm(e @ m.ngram_inject_key_proj, D, m.ngram_inject_key_gain, eps=1e-6)
    score = (query * key).sum(-1, keepdim=True) / math.sqrt(cfg.dim)
    score = score.sign() * score.abs().clamp_min(1e-6).sqrt()
    e = torch.sigmoid(score) * e
    z = F.rms_norm(e, D, m.ngram_inject_conv_gain, eps=1e-6)
    z, ids, skip = with_history(cache, "ngram.conv", z, docs.ids, (CONV_TAPS - 1) * CONV_DILATION)
    conv = sum(shift_in_document(z, (CONV_TAPS - 1 - j) * CONV_DILATION, ids) * m.ngram_inject_conv[:, j] for j in range(CONV_TAPS))
    return x + (e + F.silu(conv[:, skip:])).to(x.dtype)
