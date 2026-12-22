# KimiDeltaAttention and delta_attention_reference are adapted from
# flash-linear-attention (https://github.com/fla-org/flash-linear-attention), MIT License,
# Copyright (c) 2023-2026 Songlin Yang, Yu Zhang, Zhiyuan Li.
# License text: third_party/flash-linear-attention-LICENSE.
# MODIFIED: rewritten for this model, with document starts, a decoding cache and a choice between two implementations.
"""Kimi Delta Attention (KDA) token mixer.

Per head, the layer keeps a K x V state S and for every token t computes

    S <- diag(exp(g_t)) S                       per-channel decay, g_t <= 0
    S <- S + beta_t k_t (v_t - S^T k_t)^T       delta-rule write
    o_t = scale * S^T q_t                       read

with L2-normalised q and k. `delta_attention` evaluates this in chunks of 64 tokens, with the GPU kernel in `karat/kernels` or in
plain PyTorch. The environment variable KARAT_KDA chooses:
    auto    (default) the kernel on GPUs of compute capability 9.x (H100, H200, GH200) with triton and tilelang installed. Every other
            GPU runs the PyTorch version, with one warning. The kernel needs about 226 KB of shared memory per thread block. An RTX 4090
            has about 100 KB, so the kernel does not compile there.
    kernel  the kernel on every GPU, without the checks
    torch   always the PyTorch version
Errors from the kernel itself are never caught. The CPU always runs the PyTorch version.

The two are not bit-identical:
  * the kernel stores its intermediate factors in bfloat16, the PyTorch version works in float32,
  * the kernel clamps the log-decay at -10 between tokens of the same 16-token block. A document start uses a log-decay
    of -60, so when a document starts inside such a block, up to exp(-10) = 4.5e-5 of the previous document's weight
    remains for the rest of that block. The PyTorch version has no clamp. All released checkpoints were trained with
    the kernel.
Decoding with a cache always uses the PyTorch version, because the kernel does not return the final state.
"""

import functools
import importlib.util
import math
import os
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

from karat.cache import with_history

CHUNK = 64
CONV_WIDTH = 4
DOC_START_LOG_DECAY = -60.0
KERNEL_CAPABILITY = 9
KERNEL_WIDTH = 128  # head width the kernel is written for
L2_EPS = 1e-6


def kernel_problem(capability, missing):
    """Why the kernel cannot be used on a GPU of this compute capability (major, minor) with these packages missing, or None."""
    if capability[0] != KERNEL_CAPABILITY:
        return f"it is only supported on GPUs of compute capability {KERNEL_CAPABILITY}.x (H100 class), this one has {'.'.join(map(str, capability))}"
    if missing:
        return f"{' and '.join(missing)} {'is' if len(missing) == 1 else 'are'} not installed"
    return None


@functools.cache
def _choose_kernel():
    setting = os.getenv("KARAT_KDA", "auto")
    if setting not in ("auto", "kernel", "torch"):
        raise ValueError(f"KARAT_KDA must be auto, kernel or torch, not {setting!r}")
    if setting != "auto":
        return setting == "kernel"
    missing = [name for name in ("triton", "tilelang") if importlib.util.find_spec(name) is None]
    problem = kernel_problem(torch.cuda.get_device_capability(), missing)
    if problem:
        warnings.warn(f"Kimi Delta Attention runs in plain PyTorch, which is slower and needs more memory. The GPU kernel is not used: "
                      f"{problem}. Set KARAT_KDA=torch to silence this, or KARAT_KDA=kernel to force the kernel.", stacklevel=2)
    return not problem


@torch.compiler.assume_constant_result  # torch.compile calls this instead of tracing it
def use_gpu_kernel():
    """Whether inputs on a GPU go through the kernel. Decided once per process."""
    return _choose_kernel()


def delta_attention(q, k, v, log_decay, beta):
    """q, k, v, log_decay: [B, T, H, K]. beta: [B, T, H] in (0, 1). Returns [B, T, H, K]."""
    if not (q.is_cuda and q.shape[-1] == KERNEL_WIDTH and use_gpu_kernel()):
        return delta_attention_reference(q, k, v, log_decay, beta)[0]
    from karat.kernels import chunk_kda
    T = q.shape[1]
    pad = -T % CHUNK
    if pad:  # the layer is causal, so padding on the right does not change the first T outputs
        q, k, v, log_decay = (F.pad(x, (0, 0, 0, 0, 0, pad)) for x in (q, k, v, log_decay))
        beta = F.pad(beta, (0, 0, 0, pad))
    return chunk_kda(q, k, v, log_decay, beta)[:, :T]


def delta_attention_reference(q, k, v, log_decay, beta, state=None):
    """Plain PyTorch version of the kernel, differentiable through autograd. Returns (output, state [B, H, K, K] after the last token)."""
    B, T, H, K = q.shape
    scale = K**-0.5
    dtype = v.dtype
    q, k = (_l2_normalize(x.float()).transpose(1, 2) for x in (q, k))
    v, g = (x.float().transpose(1, 2) for x in (v, log_decay))
    beta = beta.float().transpose(1, 2)
    eye = torch.eye(CHUNK, device=q.device)
    not_past = torch.ones(CHUNK, CHUNK, dtype=torch.bool, device=q.device).triu(1)[..., None]

    if state is None:
        state = q.new_zeros(B, H, K, v.shape[-1])
    outs = []
    for start in range(0, T, CHUNK):
        qc, kc, vc, gc, bc = (x[:, :, start : start + CHUNK] for x in (q, k, v, g, beta))
        n = gc.shape[-2]
        G = gc.cumsum(-2)
        # decay[i, j, c] = exp(g_{j+1} + ... + g_i) for i >= j, else 0
        decay = (G[..., :, None, :] - G[..., None, :, :]).masked_fill(not_past[:n, :n], -math.inf).exp()
        qk = scale * torch.einsum("bhic,bhjc,bhijc->bhij", qc, kc, decay)
        kk = torch.einsum("bhic,bhjc,bhijc->bhij", kc, kc, decay).tril(-1)
        # The writes u_i = beta_i (v_i - S_{i-1}^T k_i) of a chunk solve (I + diag(beta) kk) u = diag(beta) (v - k' S)
        from_state = torch.einsum("bhic,bhcv->bhiv", kc * G.exp(), state)
        writes = torch.linalg.solve_triangular(eye[:n, :n] + bc[..., None] * kk, bc[..., None] * (vc - from_state), upper=False)
        outs.append(scale * torch.einsum("bhic,bhcv->bhiv", qc * G.exp(), state) + qk @ writes)
        last = G[..., -1:, :]
        state = last.exp().transpose(-1, -2) * state + (kc * (last - G).exp()).transpose(-1, -2) @ writes
    return torch.cat(outs, 2).transpose(1, 2).to(dtype), state


def delta_attention_step(q, k, v, log_decay, beta, state):
    """delta_attention_reference for a single token (T = 1): the recurrence in the module docstring, without the chunk algebra."""
    dtype = v.dtype
    q, k = (_l2_normalize(x[:, 0].float()) for x in (q, k))  # [B, H, K]
    state = log_decay[:, 0].float().exp()[..., None] * state
    write = beta[:, 0].float()[..., None] * (v[:, 0].float() - (k[..., None] * state).sum(-2))
    state = state + k[..., None] * write[..., None, :]
    out = q.shape[-1] ** -0.5 * (q[..., None] * state).sum(-2)
    return out[:, None].to(dtype), state


def _l2_normalize(x):
    return x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + L2_EPS)


def causal_conv_silu(x, taps, doc_ids, skip=0):
    """SiLU of a causal depthwise convolution. x: [B, T, C]. taps: [C, 1, W], last tap = current token.

    Taps never reach into an earlier document (`doc_ids`: [B, T]). The first `skip` steps are history and are left out of the result.
    """
    width = taps.shape[-1]
    if skip == width - 1 and x.shape[1] == width:  # decoding: x is the window of the one new token
        same = (doc_ids == doc_ids[:, -1:])[..., None]
        return F.silu((x.float() * same * taps[:, 0].float().T).sum(1, keepdim=True)).to(x.dtype)
    out = 0
    for lag in range(width):
        out = out + shift_in_document(x.float(), lag, doc_ids) * taps[:, 0, width - 1 - lag].float()
    return F.silu(out[:, skip:]).to(x.dtype)


def shift_in_document(x, lag, doc_ids):
    """x[t - lag], or 0 where t - lag is before the sequence or in another document."""
    if lag == 0:
        return x
    T = x.shape[1]
    same = F.pad(doc_ids, (lag, 0), value=-1)[:, :T] == doc_ids
    return F.pad(x, (0, 0, lag, 0))[:, :T] * same[..., None].to(x.dtype)


class KimiDeltaAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        D, H, K = cfg.dim, cfg.kda_heads, cfg.kda_head_dim
        self.H, self.K = H, K
        self.qkv = nn.Linear(D, 3 * H * K, bias=False)
        self.decay_down = nn.Linear(D, K, bias=False)  # low-rank decay projection, decay_up(decay_down(x))
        self.decay_up = nn.Linear(K, H * K, bias=False)
        self.write_strength = nn.Linear(D, H, bias=False)  # beta, one per head
        self.output_gate_down = nn.Linear(D, K, bias=False)  # low-rank output gate, output_gate_up(output_gate_down(x))
        self.output_gate_up = nn.Linear(K, H * K, bias=True)
        self.proj = nn.Linear(H * K, D, bias=False)
        self.short_conv = nn.Parameter(torch.empty(3 * H * K, 1, CONV_WIDTH))  # short convolution over q | k | v
        self.log_decay_rate = nn.Parameter(torch.empty(H))  # one per head
        self.decay_bias = nn.Parameter(torch.empty(H * K))  # one per channel
        self.output_norm_gain = nn.Parameter(torch.empty(K))  # output RMSNorm gain, shared by the heads

    @torch.no_grad()
    def reset_parameters(self, n_layers, generator=None):
        def normal_(p, std=0.02):
            p.copy_(torch.empty(p.shape).normal_(0.0, std, generator=generator))

        for layer in (self.qkv, self.decay_down, self.decay_up, self.write_strength, self.output_gate_down, self.output_gate_up):
            normal_(layer.weight)
        self.output_gate_up.bias.zero_()
        normal_(self.proj.weight, 0.02 / math.sqrt(2 * n_layers))
        normal_(self.short_conv)
        self.log_decay_rate.copy_(torch.empty(self.H).uniform_(1, 16, generator=generator).log())
        lo, hi = math.log(0.001), math.log(0.1)
        dt = torch.exp(torch.rand(self.H * self.K, generator=generator) * (hi - lo) + lo).clamp_min(1e-4)
        self.decay_bias.copy_(dt + torch.log(-torch.expm1(-dt)))  # inverse softplus
        self.output_norm_gain.fill_(1.0)

    def forward(self, xq, xk, xv, docs, value_embed=None, cache=None, name=""):
        """xq, xk, xv: [B, T, D], the normalised inputs of the three projections. Gates read xq. `name` is this layer's key in the cache."""
        B, T, _ = xq.shape
        H, K = self.H, self.K
        wq, wk, wv = self.qkv.weight.chunk(3)
        qkv = torch.cat([F.linear(xq, wq), F.linear(xk, wk), F.linear(xv, wv)], -1)
        qkv, ids, skip = with_history(cache, name + ".conv", qkv, docs.ids, CONV_WIDTH - 1)
        qkv = causal_conv_silu(qkv, self.short_conv, ids, skip)
        q, k, v = (z.reshape(B, T, H, K).to(torch.bfloat16) for z in qkv.chunk(3, -1))
        if value_embed is not None:
            table_row, gate_weight = value_embed
            gate = torch.sigmoid(F.linear(xq[..., : gate_weight.shape[1]], gate_weight[:H].to(xq.dtype)))
            v = v + gate[..., None].to(v.dtype) * table_row.reshape(B, T, H, K).to(v.dtype)

        rate = self.log_decay_rate.float().exp().view(H, 1)
        log_decay = -rate * F.softplus(
            self.decay_up(self.decay_down(xq)).float().view(B, T, H, K) + self.decay_bias.float().view(H, K)
        )
        # clear the state at the first token of every document
        log_decay = log_decay.masked_fill(docs.starts[:, :, None, None], DOC_START_LOG_DECAY)
        beta = torch.sigmoid(self.write_strength(xq).float())

        if cache is None:
            out = delta_attention(q, k, v, log_decay, beta)
        else:
            # a token without decay and without write leaves the state as it is
            log_decay = log_decay.masked_fill(~cache.valid[:, :, None, None], 0.0)
            beta = beta.masked_fill(~cache.valid[:, :, None], 0.0)
            step = delta_attention_step if T == 1 and name in cache.states else delta_attention_reference
            out, cache.states[name] = step(q, k, v, log_decay, beta, cache.states.get(name))
        out = out.float()
        out = out * torch.rsqrt(out.pow(2).mean(-1, keepdim=True) + 1e-5) * self.output_norm_gain.float()
        out = out * torch.sigmoid(self.output_gate_up(self.output_gate_down(xq)).view(B, T, H, K).float())
        return self.proj(out.reshape(B, T, H * K).to(qkv.dtype))
