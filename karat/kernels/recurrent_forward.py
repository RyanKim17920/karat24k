# Adapted from the Gated DeltaNet forward kernel of FlashQLA (https://github.com/QwenLM/FlashQLA), MIT License,
# Copyright (c) 2026 The Qwen team, Alibaba Group.
# License text: third_party/FlashQLA-LICENSE.
# MODIFIED: the decay is per channel, so the gated factors and the score matrix are inputs.
"""KDA recurrence over 64-token chunks (TileLang).

Per chunk, with the factors of intra_forward.py: W = V - kg S, Vd = Ainv diag(beta) W, O = qg S + Aqk Vd,
S <- diag(egl) S + kd^T Vd. Differences from the Gated DeltaNet kernel it comes from: the decay is per channel, so the gated
factors and the score matrix Aqk are inputs instead of being formed in the kernel.
"""

import tilelang
import tilelang.language as T
import torch


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True})
def tl_kda_fwd(H, DK, DV, chunk_size, accum_dtype, qkva_dtype, b_dtype, o_dtype, h_dtype, block_DV=128, NS=2):
    batch_size = T.dynamic("batch_size")
    num_tokens = T.dynamic("num_tokens")
    num_chunks = T.dynamic("num_chunks")
    block_S = chunk_size
    q_shape = (batch_size, num_tokens, H, DK)
    v_shape = (batch_size, num_tokens, H, DV)
    a_shape = (batch_size, num_tokens, H, chunk_size)
    b_shape = (batch_size, num_tokens, H)
    e_shape = (batch_size, num_chunks, H, DK)
    h_shape = (batch_size, T.dynamic("num_chunks_h"), H, DK, DV)

    @T.prim_func
    def kda_fwd(
        qg: T.Tensor(q_shape, dtype=qkva_dtype),
        kg: T.Tensor(q_shape, dtype=qkva_dtype),
        kd: T.Tensor(q_shape, dtype=qkva_dtype),
        v: T.Tensor(v_shape, dtype=qkva_dtype),
        a: T.Tensor(a_shape, dtype=qkva_dtype),
        aqk: T.Tensor(a_shape, dtype=qkva_dtype),
        egl: T.Tensor(e_shape, dtype=accum_dtype),
        b: T.Tensor(b_shape, dtype=b_dtype),
        o: T.Tensor(v_shape, dtype=o_dtype),
        h: T.Tensor(h_shape, dtype=h_dtype),
    ):
        with T.Kernel(T.ceildiv(DV, block_DV) * batch_size * H, threads=512) as (bbhv,):
            bbh, bv = bbhv // T.ceildiv(DV, block_DV), bbhv % T.ceildiv(DV, block_DV)
            bb, bh = bbh // H, bbh % H
            DV_start = bv * block_DV
            DV_end = (bv + 1) * block_DV
            num_iters = T.ceildiv(num_tokens, block_S)

            q_shared = T.alloc_shared((NS, block_S, DK), dtype=qkva_dtype)
            k_shared = T.alloc_shared((NS, block_S, DK), dtype=qkva_dtype)
            kd_shared = T.alloc_shared((NS, block_S, DK), dtype=qkva_dtype)
            v_shared = T.alloc_shared((NS, block_S, block_DV), dtype=qkva_dtype)
            a_shared = T.alloc_shared((NS, block_S, block_S), dtype=qkva_dtype)
            p_shared = T.alloc_shared((NS, block_S, block_S), dtype=qkva_dtype)
            e_shared = T.alloc_shared((NS, DK), dtype=accum_dtype, scope="shared")
            b_shared = T.alloc_shared((NS, block_S), dtype=accum_dtype, scope="shared")

            o_shared = T.alloc_shared((block_S, block_DV), dtype=o_dtype)
            h_shared = T.alloc_shared((DK, block_DV), dtype=qkva_dtype)
            vd_shared = T.alloc_shared((block_S, block_DV), dtype=qkva_dtype)

            h_fragment = T.alloc_fragment((DK, block_DV), dtype=accum_dtype)
            o_fragment = T.alloc_fragment((block_S, block_DV), dtype=accum_dtype)
            v_fragment = T.alloc_fragment((block_S, block_DV), dtype=accum_dtype)
            u_fragment = T.alloc_fragment((block_S, block_DV), dtype=accum_dtype)
            a_fragment = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)

            data_is_ready = T.alloc_barrier(arrive_count=[96] * NS)
            data_is_free = T.alloc_barrier(arrive_count=[384] * NS)
            bar_o = T.alloc_barrier(arrive_count=128)
            bar_0 = T.alloc_barrier(arrive_count=416)
            bar_1 = T.alloc_barrier(arrive_count=256)
            bar_3 = T.alloc_barrier(arrive_count=128)
            bar_4 = T.alloc_barrier(arrive_count=128)
            bar_5 = T.alloc_barrier(arrive_count=416)

            T.use_swizzle(10)
            tx = T.get_thread_binding()

            if tx < 128:
                T.set_max_nreg(160, 1)
                T.clear(h_fragment)
                for i_s in T.serial(num_iters):
                    T.barrier_wait(data_is_ready[i_s % NS], (i_s // NS) % 2)
                    T.barrier_arrive(bar_0)
                    T.barrier_wait(bar_0, i_s % 2)
                    T.copy(h_fragment, h_shared)
                    T.fence_proxy_async()
                    T.barrier_arrive(bar_1)
                    T.barrier_wait(bar_1, i_s % 2)
                    # S = diag(2^gl) S
                    for j_k, j_v in T.Parallel(DK, block_DV):
                        h_fragment[j_k, j_v] *= e_shared[i_s % NS, j_k]
                    T.barrier_arrive(bar_5)
                    T.barrier_wait(bar_5, i_s % 2)
                    # S += Kd^T @ Vd
                    T.gemm(kd_shared[i_s % NS, :, :], vd_shared, h_fragment, transpose_A=True, clear_accum=False)
                    T.barrier_arrive(data_is_free[i_s % NS])
            elif tx < 256:
                T.set_max_nreg(128, 1)
                for i_s in T.serial(num_iters):
                    T.barrier_wait(data_is_ready[i_s % NS], (i_s // NS) % 2)
                    T.barrier_arrive(bar_0)
                    T.barrier_wait(bar_0, i_s % 2)
                    T.barrier_arrive(bar_1)
                    T.barrier_wait(bar_1, i_s % 2)
                    # U = Kg @ S
                    T.gemm(k_shared[i_s % NS, :, :], h_shared, u_fragment, clear_accum=True)
                    # W = V - U
                    for j_s, j_v in T.Parallel(block_S, block_DV):
                        u_fragment[j_s, j_v] = v_shared[i_s % NS, j_s, j_v] - u_fragment[j_s, j_v]
                    for j_s, j_v in T.Parallel(block_S, block_DV):
                        v_shared[i_s % NS, j_s, j_v] = u_fragment[j_s, j_v]
                    T.fence_proxy_async()
                    T.barrier_wait(bar_3, i_s % 2)
                    # Vd = (Ainv diag(b)) @ W
                    T.gemm(a_shared[i_s % NS, :, :], v_shared[i_s % NS, :, :], v_fragment, clear_accum=True)
                    T.copy(v_fragment, vd_shared)
                    T.fence_proxy_async()
                    T.barrier_arrive(bar_4)
                    T.barrier_arrive(bar_5)
                    T.barrier_wait(bar_5, i_s % 2)
                    T.barrier_arrive(data_is_free[i_s % NS])

            elif tx < 384:
                T.set_max_nreg(128, 1)
                for i_s in T.serial(num_iters):
                    T.barrier_wait(data_is_ready[i_s % NS], (i_s // NS) % 2)
                    T.barrier_arrive(bar_0)
                    T.barrier_wait(bar_0, i_s % 2)
                    # Ab = Ainv * b (column scale)
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        a_fragment[j_s, j_t] = a_shared[i_s % NS, j_s, j_t] * b_shared[i_s % NS, j_t]
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        a_shared[i_s % NS, j_s, j_t] = a_fragment[j_s, j_t]
                    T.fence_proxy_async()
                    T.barrier_wait(bar_1, i_s % 2)
                    # O = Qg @ S
                    T.gemm(q_shared[i_s % NS, :, :], h_shared, o_fragment, clear_accum=True)
                    T.barrier_arrive(bar_3)
                    T.barrier_wait(bar_4, i_s % 2)
                    # O += Aqk @ Vd
                    T.gemm(p_shared[i_s % NS, :, :], vd_shared, o_fragment, clear_accum=False)
                    T.barrier_arrive(bar_5)
                    T.barrier_wait(bar_5, i_s % 2)
                    T.copy(o_fragment, o_shared)
                    T.barrier_arrive(data_is_free[i_s % NS])
                T.barrier_arrive(bar_o)

            else:
                T.set_max_nreg(32, 0)
                if tx < 384 + 32:
                    for i_s in T.serial(num_iters):
                        T.barrier_wait(data_is_free[i_s % NS], (i_s // NS + 1) % 2)
                        left = i_s * block_S
                        right = left + block_S
                        T.tma_copy(qg[bb, left:right, bh, 0:DK], q_shared[i_s % NS, :, :], barrier=data_is_ready[i_s % NS])
                        T.tma_copy(kg[bb, left:right, bh, 0:DK], k_shared[i_s % NS, :, :], barrier=data_is_ready[i_s % NS])
                        T.tma_copy(kd[bb, left:right, bh, 0:DK], kd_shared[i_s % NS, :, :], barrier=data_is_ready[i_s % NS])
                        T.barrier_arrive(data_is_ready[i_s % NS])
                elif tx < 384 + 64:
                    for i_s in T.serial(num_iters):
                        T.barrier_wait(data_is_free[i_s % NS], (i_s // NS + 1) % 2)
                        left = i_s * block_S
                        right = left + block_S
                        T.tma_copy(v[bb, left:right, bh, DV_start:DV_end], v_shared[i_s % NS, :, :], barrier=data_is_ready[i_s % NS])
                        for j_s in T.Parallel(block_S):
                            b_shared[i_s % NS, j_s] = b[bb, left + j_s, bh]
                        T.barrier_arrive(data_is_ready[i_s % NS])
                elif tx < 384 + 96:
                    for i_s in T.serial(num_iters):
                        T.barrier_wait(data_is_free[i_s % NS], (i_s // NS + 1) % 2)
                        left = i_s * block_S
                        right = left + block_S
                        T.tma_copy(a[bb, left:right, bh, 0:block_S], a_shared[i_s % NS, :, :], barrier=data_is_ready[i_s % NS])
                        T.tma_copy(aqk[bb, left:right, bh, 0:block_S], p_shared[i_s % NS, :, :], barrier=data_is_ready[i_s % NS])
                        for j_k in T.Parallel(DK):
                            e_shared[i_s % NS, j_k] = egl[bb, i_s, bh, j_k]
                        T.barrier_arrive(data_is_ready[i_s % NS])
                else:
                    for i_s in T.serial(num_iters):
                        right = i_s * block_S
                        left = right - block_S
                        T.barrier_arrive(bar_0)
                        T.barrier_wait(bar_0, i_s % 2)
                        if i_s > 0:
                            T.copy(o_shared, o[bb, left:right, bh, DV_start:DV_end])
                        T.barrier_arrive(bar_5)
                        T.barrier_wait(bar_1, i_s % 2)
                        T.copy(h_shared, h[bb, i_s, bh, 0:DK, DV_start:DV_end])
                    T.barrier_wait(bar_o, 0)
                    for j_s, j_v in T.Parallel(block_S, block_DV):
                        o[bb, (num_iters - 1) * block_S + j_s, bh, DV_start + j_v] = o_shared[j_s, j_v]

    return kda_fwd


def recurrent_forward(qg, kg, kd, v, Ainv, Aqk, egl, beta):
    """Returns the output o [B, T, H, V] and the state before every chunk, h [B, T / 64, H, K, V]."""
    B, Tn, H, K = kg.shape
    V = v.shape[-1]
    block_DV = 128 if V <= 128 else 64
    if B * H * (V // block_DV) < 92:  # few independent rows: split V for more thread blocks
        block_DV = max(32, block_DV // 2)
    o = torch.empty_like(v)
    h = torch.empty(B, Tn // 64, H, K, V, dtype=kg.dtype, device=kg.device)
    kernel = tl_kda_fwd(H, K, V, 64, "float32", kg.dtype, beta.dtype, o.dtype, h.dtype, block_DV=block_DV, NS=2)
    kernel(qg, kg, kd, v, Ainv, Aqk, egl, beta, o, h)
    return o, h
