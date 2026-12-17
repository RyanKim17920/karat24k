# Adapted from the Gated DeltaNet backward kernel of FlashQLA (https://github.com/QwenLM/FlashQLA), MIT License,
# Copyright (c) 2026 The Qwen team, Alibaba Group.
# License text: third_party/FlashQLA-LICENSE.
# MODIFIED: the decay is per channel, and only the recurrence over the state gradient is kept here.
"""Backward recurrence of the KDA state gradient over 64-token chunks (TileLang).

From the last chunk to the first: dVn = Aqk^T dO + kd dS, dW = (Ainv diag(beta))^T dVn, which is the gradient of v, and
dS <- diag(egl) dS + qg^T dO - kg^T dW.
"""

import tilelang
import tilelang.language as T
import torch


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True})
def tl_kda_dhu(H, DK, DV, BV, chunk_size, qkva_dtype, b_dtype, threads=256, num_stages=2):
    accum_dtype = "float32"
    batch_size = T.dynamic("batch_size")
    num_tokens = T.dynamic("num_tokens")
    num_chunks = T.dynamic("num_chunks")
    block_S = chunk_size
    q_shape = (batch_size, num_tokens, H, DK)
    v_shape = (batch_size, num_tokens, H, DV)
    a_shape = (batch_size, num_tokens, H, chunk_size)
    b_shape = (batch_size, num_tokens, H)
    e_shape = (batch_size, num_chunks, H, DK)
    h_shape = (batch_size, num_chunks, H, DK, DV)
    NV = DV // BV

    @T.prim_func
    def kda_dhu(
        qg: T.Tensor(q_shape, dtype=qkva_dtype),
        kg: T.Tensor(q_shape, dtype=qkva_dtype),
        kd: T.Tensor(q_shape, dtype=qkva_dtype),
        do: T.Tensor(v_shape, dtype=qkva_dtype),
        a: T.Tensor(a_shape, dtype=qkva_dtype),
        aqk: T.Tensor(a_shape, dtype=qkva_dtype),
        egl: T.Tensor(e_shape, dtype=accum_dtype),
        b: T.Tensor(b_shape, dtype=b_dtype),
        dh: T.Tensor(h_shape, dtype=qkva_dtype),
        dv: T.Tensor(v_shape, dtype=qkva_dtype),
    ):
        with T.Kernel(batch_size * H * NV, threads=threads) as (bid,):
            bbh, bv = bid // NV, bid % NV
            bb, bh = bbh // H, bbh % H
            v0 = bv * BV
            num_iters = T.ceildiv(num_tokens, block_S)

            qg_s = T.alloc_shared((block_S, DK), dtype=qkva_dtype)
            kg_s = T.alloc_shared((block_S, DK), dtype=qkva_dtype)
            kd_s = T.alloc_shared((block_S, DK), dtype=qkva_dtype)
            do_s = T.alloc_shared((block_S, BV), dtype=qkva_dtype)
            a_s = T.alloc_shared((block_S, block_S), dtype=qkva_dtype)
            ab_s = T.alloc_shared((block_S, block_S), dtype=qkva_dtype)
            aqk_s = T.alloc_shared((block_S, block_S), dtype=qkva_dtype)
            dvn_s = T.alloc_shared((block_S, BV), dtype=qkva_dtype)
            ndw_s = T.alloc_shared((block_S, BV), dtype=qkva_dtype)
            dS_s = T.alloc_shared((DK, BV), dtype=qkva_dtype)
            e_s = T.alloc_shared((DK,), dtype=accum_dtype)
            b_s = T.alloc_shared((block_S,), dtype=accum_dtype)

            dS_f = T.alloc_fragment((DK, BV), dtype=accum_dtype)
            t_f = T.alloc_fragment((block_S, BV), dtype=accum_dtype)
            p_f = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)

            T.clear(dS_f)

            for i_s in T.Pipelined(num_iters, num_stages=num_stages):
                c = num_iters - 1 - i_s
                left = c * block_S
                T.copy(qg[bb, left:left + block_S, bh, 0:DK], qg_s)
                T.copy(kg[bb, left:left + block_S, bh, 0:DK], kg_s)
                T.copy(kd[bb, left:left + block_S, bh, 0:DK], kd_s)
                T.copy(do[bb, left:left + block_S, bh, v0:v0 + BV], do_s)
                T.copy(a[bb, left:left + block_S, bh, 0:block_S], a_s)
                T.copy(aqk[bb, left:left + block_S, bh, 0:block_S], aqk_s)
                for j_k in T.Parallel(DK):
                    e_s[j_k] = egl[bb, c, bh, j_k]
                for j_s in T.Parallel(block_S):
                    b_s[j_s] = b[bb, left + j_s, bh]
                T.copy(dS_f, dS_s)
                T.copy(dS_s, dh[bb, c, bh, 0:DK, v0:v0 + BV])
                for j_s, j_t in T.Parallel(block_S, block_S):
                    p_f[j_s, j_t] = a_s[j_s, j_t] * b_s[j_t]
                T.copy(p_f, ab_s)
                # dVn = Aqk^T dO + kd dS
                T.gemm(aqk_s, do_s, t_f, transpose_A=True, clear_accum=True)
                T.gemm(kd_s, dS_s, t_f, clear_accum=False)
                T.copy(t_f, dvn_s)
                # dW = Ab^T dVn
                T.gemm(ab_s, dvn_s, t_f, transpose_A=True, clear_accum=True)
                T.copy(t_f, dv[bb, left:left + block_S, bh, v0:v0 + BV])
                for j_s, j_v in T.Parallel(block_S, BV):
                    t_f[j_s, j_v] = -t_f[j_s, j_v]
                T.copy(t_f, ndw_s)
                # dS <- egl * dS + qg^T dO - kg^T dW
                for j_k, j_v in T.Parallel(DK, BV):
                    dS_f[j_k, j_v] = dS_f[j_k, j_v] * e_s[j_k]
                T.gemm(qg_s, do_s, dS_f, transpose_A=True, clear_accum=False)
                T.gemm(kg_s, ndw_s, dS_f, transpose_A=True, clear_accum=False)

    return kda_dhu


def recurrent_backward(qg, kg, kd, do, Ainv, Aqk, egl, beta):
    """Returns the state gradient seen by every chunk, dh [B, T / 64, H, K, V], and the gradient of v."""
    B, Tn, H, K = kg.shape
    V = do.shape[-1]
    dh = torch.empty(B, Tn // 64, H, K, V, dtype=kg.dtype, device=kg.device)
    dv = torch.empty_like(do)
    kernel = tl_kda_dhu(H, K, V, 64, 64, kg.dtype, beta.dtype, threads=128, num_stages=2)
    kernel(qg, kg, kd, do, Ainv, Aqk, egl, beta, dh, dv)
    return dh, dv
