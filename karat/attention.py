# The QK-norm and the value embedding with its gate follow modded-nanogpt (https://github.com/KellerJordan/modded-nanogpt), MIT License,
# Copyright (c) 2024 Keller Jordan. License text: third_party/modded-nanogpt-LICENSE.
# MODIFIED: own PyTorch code. The papers behind the other parts are listed in THIRD_PARTY_NOTICES.md.
"""Softmax attention within documents, with partial RoPE, QK-norm, SSMax, value embedding, exclusive self-attention and an output gate.

Two implementations with the same result:
    under torch.compile on a GPU (train.py)   flex_attention with a block-sparse mask, which costs almost no memory
    everywhere else                           scaled_dot_product_attention with a dense mask of T x T bytes per row, 1 GB at T = 32,768
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.flex_attention import _create_sparse_block_from_block_mask, flex_attention

MASK_BLOCK = 128  # block size of flex_attention's masks


def use_flex(x):
    return x.is_cuda and torch.compiler.is_compiling()


def document_block_mask(ids):
    """BlockMask of (key <= query) & (same document) for non-decreasing ids [B, T], found from the first and last id of every block."""
    T = ids.shape[1]
    starts = torch.arange(0, T, MASK_BLOCK, device=ids.device)
    first, last = ids[:, starts], ids[:, (starts + MASK_BLOCK - 1).clamp_max(T - 1)]
    query, key = starts[:, None], starts[None, :]
    some = (key <= query) & (last[:, None, :] >= first[:, :, None])
    full = (key < query) & (first[:, None, :] == last[:, :, None]) & (query + MASK_BLOCK <= T)
    # A private function. The same tables, computed here and given to BlockMask.from_kv_blocks, led to wrong attention without an error
    # inside torch.compile (torch 2.15, H100). The cause is not known. tests/model/test_compiled.py checks for it.
    return _create_sparse_block_from_block_mask(tuple(kind[:, None].to(torch.int8) for kind in (some & ~full, full)),
                                                lambda b, h, q, k: (q >= k) & (ids[b, q] == ids[b, k]), (T, T), MASK_BLOCK, MASK_BLOCK)


class Documents:
    """Document layout of a batch, shared by all layers.

    ids         [B, T] document index, non-decreasing along the row. 0 only before the first document start of a row
    starts      [B, T] True at the first token of a document that begins in the row
    row         [B, T] position in the row
    position    [B, T] the n - 1 of SSMax's log n: `row`, or the position in the document
    all_ids     [B, S] ids including the cached steps (S = T without a cache)
    """

    def __init__(self, ids, ssmax_pos, cache=None):
        B, T = ids.shape
        device = ids.device
        self.ids, self.all_ids = ids, ids
        if cache is None:
            self.row, before = torch.arange(T, device=device).expand(B, T), 0
            previous = F.pad(ids, (1, 0))[:, :T]
        else:
            self.row, before = cache.position, cache.tails.get("documents.first", 0)
            previous = cache.with_tail("documents.ids", ids, 1)[:, :T]
            self.all_ids = cache.append("documents.ids", ids)
        self.starts = ids != previous
        self.position = self.row
        if ssmax_pos == "doc":
            first = torch.where(self.starts, self.row, before).cummax(1).values
            self.position = self.row - first
            if cache is not None:
                cache.with_tail("documents.first", first, 1)
        self.mask = self.block_mask = None
        if cache is None and use_flex(ids):
            self.block_mask = document_block_mask(ids)
        else:
            causal = torch.arange(self.all_ids.shape[1], device=device) <= self.row[:, :, None]
            self.mask = (causal & (ids[:, :, None] == self.all_ids[:, None, :]))[:, None]


def rope_tables(position, cfg, scale):
    """cos and sin [B, 1, T, rope_dims / 2]. NTK scaling divides the lowest used frequency by `scale` and keeps the highest."""
    base = 10000.0 * float(scale) ** (cfg.head_dim / (cfg.rope_dims - 2))
    freq = 1.0 / (base ** (torch.arange(0, cfg.rope_dims, 2, device=position.device).float() / cfg.head_dim))
    angle = position[:, None, :, None].float() * freq
    return angle.cos(), angle.sin()


def apply_rope(x, cos, sin):
    """Rotate the first dimensions of x [B, H, T, K] as interleaved pairs and leave the rest."""
    n = 2 * cos.shape[-1]
    a, b = x[..., :n:2], x[..., 1:n:2]
    return torch.cat([torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2), x[..., n:]], -1)


def remove_own_value(y, v, eps=1e-6):
    """Exclusive self-attention (XSA): the part of the output that is parallel to the token's own value is taken out."""
    y32, unit = y.float(), v.float()
    unit = unit / unit.norm(dim=-1, keepdim=True).clamp_min(eps)
    return (y32 - (y32 * unit).sum(-1, keepdim=True) * unit).to(y.dtype)


class SoftmaxAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.H, self.K = cfg.heads, cfg.head_dim
        D, W = cfg.dim, cfg.heads * cfg.head_dim
        self.ssmax_scale = nn.Parameter(torch.empty(self.H))  # SSMax scale per head
        self.query_norm_gain = nn.Parameter(torch.empty(self.K))  # QK-norm gains, shared by the heads
        self.key_norm_gain = nn.Parameter(torch.empty(self.K))
        self.qkv = nn.Linear(D, 3 * W, bias=False)
        self.proj = nn.Linear(W, D, bias=False)
        self.output_gate = nn.Linear(D, W, bias=False)

    @torch.no_grad()
    def reset_parameters(self, n_layers, gen):
        for layer, std in ((self.qkv, 0.02), (self.proj, 0.02 / math.sqrt(2 * n_layers)), (self.output_gate, 0.02)):
            layer.weight.copy_(torch.empty(layer.weight.shape).normal_(0.0, std, generator=gen))
        self.ssmax_scale.fill_(1024 / math.lgamma(1025))  # 1 / mean of log n over a context of 1024
        self.query_norm_gain.fill_(1.0)
        self.key_norm_gain.fill_(1.0)

    def forward(self, xq, xk, xv, docs, rope, value_embed=None, cache=None, name=""):
        """xq, xk, xv: [B, T, D], the normalised inputs of the three projections. `name` is this layer's key in the cache."""
        B, T, _ = xq.shape
        q, k, v = (F.linear(x, w).view(B, T, self.H, self.K).transpose(1, 2) for x, w in zip((xq, xk, xv), self.qkv.weight.chunk(3)))
        if value_embed is not None:
            table_row, gate_weight = value_embed
            gate = torch.sigmoid(F.linear(xv[..., : gate_weight.shape[1]], gate_weight.to(xv.dtype)))
            v = (v + gate.transpose(1, 2)[..., None] * table_row.view(B, T, self.H, self.K).transpose(1, 2).to(gate.dtype)).to(v.dtype)
        q = apply_rope(F.rms_norm(q.float(), (self.K,), self.query_norm_gain.float(), eps=1e-6), *rope)
        k = apply_rope(F.rms_norm(k.float(), (self.K,), self.key_norm_gain.float(), eps=1e-6), *rope)
        log_n = torch.log(docs.position.float() + 1)  # SSMax: the logits grow with the number of visible tokens
        q = q * (self.ssmax_scale.float()[:, None] * log_n[:, None, :])[..., None]
        y = remove_own_value(self._attend(q.to(v.dtype), k.to(v.dtype), v, docs, cache, name), v)
        y = y.transpose(1, 2).reshape(B, T, -1)
        return self.proj(y * torch.sigmoid(self.output_gate(xq)))

    @staticmethod
    def _attend(q, k, v, docs, cache, name):
        if docs.block_mask is not None:
            return flex_attention(q, k, v, block_mask=docs.block_mask)
        if cache is not None:
            k, v = (cache.append(f"{name}.{key}", x.transpose(1, 2)).transpose(1, 2) for key, x in (("k", k), ("v", v)))
        return F.scaled_dot_product_attention(q, k, v, attn_mask=docs.mask)
