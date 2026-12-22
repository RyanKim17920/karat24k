# Follows the kernel interface of FlashQLA (https://github.com/QwenLM/FlashQLA), MIT License,
# Copyright (c) 2026 The Qwen team, Alibaba Group.
# License text: third_party/FlashQLA-LICENSE.
# Also follows the KDA operator of flash-linear-attention (https://github.com/fla-org/flash-linear-attention), MIT License,
# Copyright (c) 2023-2026 Songlin Yang, Yu Zhang, Zhiyuan Li.
# License text: third_party/flash-linear-attention-LICENSE.
# MODIFIED: joins the four kernels of this folder into one operator.
"""GPU kernels for Kimi Delta Attention. Needs a GPU of compute capability 9.x (developed on H100), triton and tilelang.

Forward and backward are registered as PyTorch operators, so that torch.compile treats them as single operations. With an ordinary
autograd.Function it would have to leave the graph at every layer. The code around the kernel would then run uncompiled, including
flex_attention, which would build dense T x T score matrices.
"""

import torch
from torch import Tensor

from .chunk_backward import chunk_backward
from .intra_forward import intra_forward
from .recurrent_backward import recurrent_backward
from .recurrent_forward import recurrent_forward

CHUNK = 64


@torch.library.custom_op("karat::kda_forward", mutates_args=())
def _forward(q: Tensor, k: Tensor, v: Tensor, g: Tensor, beta: Tensor) -> tuple[
    Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor
]:
    """The output, then the intermediate results that the backward pass needs: h, G, Aqk, Ainv, qg, kg, kd, egl, q, k, q_rstd, k_rstd."""
    G, Aqk, Ainv, qg, kg, kd, egl, q, k, q_rstd, k_rstd = intra_forward(q, k, g, beta, q.shape[-1] ** -0.5)
    o, h = recurrent_forward(qg, kg, kd, v, Ainv, Aqk, egl, beta)
    return o, h, G, Aqk, Ainv, qg, kg, kd, egl, q, k, q_rstd, k_rstd


@_forward.register_fake
def _forward_shapes(q, k, v, g, beta):
    B, T, H, K = q.shape
    chunks, pair = T // CHUNK, (B, T, H, CHUNK)
    return (v.new_empty(v.shape), v.new_empty(B, chunks, H, K, v.shape[-1]), g.new_empty(g.shape), q.new_empty(pair), q.new_empty(pair),
            q.new_empty(q.shape), q.new_empty(q.shape), q.new_empty(q.shape), g.new_empty(B, chunks, H, K), q.new_empty(q.shape),
            q.new_empty(q.shape), g.new_empty(B, T, H), g.new_empty(B, T, H))


@torch.library.custom_op("karat::kda_backward", mutates_args=())
def _backward(
    do: Tensor, v: Tensor, beta: Tensor, h: Tensor, G: Tensor, Aqk: Tensor, Ainv: Tensor, qg: Tensor, kg: Tensor, kd: Tensor, egl: Tensor,
    q: Tensor, k: Tensor, q_rstd: Tensor, k_rstd: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Gradients of q, k, v, g and beta."""
    do = do.contiguous()
    dh, dv = recurrent_backward(qg, kg, kd, do, Ainv, Aqk, egl, beta)
    dq, dk, dg, db = chunk_backward(q, k, G, kg, kd, v, do, dv, Ainv, Aqk, egl, beta, h, dh, q.shape[-1] ** -0.5, q_rstd, k_rstd)
    return dq, dk, dv, dg, db.to(beta.dtype)


@_backward.register_fake
def _backward_shapes(do, v, beta, h, G, Aqk, Ainv, qg, kg, kd, egl, q, k, q_rstd, k_rstd):
    return tuple(torch.empty_like(x) for x in (q, k, v, G, beta))


def _save(ctx, inputs, output):
    _, _, v, _, beta = inputs
    ctx.save_for_backward(v, beta, *output[1:])


_forward.register_autograd(lambda ctx, do, *unused: _backward(do, *ctx.saved_tensors), setup_context=_save)


def chunk_kda(q, k, v, log_decay, beta):
    """q, k, v: [B, T, H, 128] bfloat16, T a multiple of 64. q and k are L2-normalised inside.

    log_decay: [B, T, H, 128] float32, <= 0. beta: [B, T, H] float32 in (0, 1). Returns [B, T, H, 128].
    """
    return _forward(*(x.contiguous() for x in (q, k, v, log_decay, beta)))[0]
