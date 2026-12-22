# Adapted from FlashQLA (https://github.com/QwenLM/FlashQLA), MIT License,
# Copyright (c) 2026 The Qwen team, Alibaba Group.
# License text: third_party/FlashQLA-LICENSE.
# The gradients of the chunk-local factors follow the KDA kernels of
# flash-linear-attention (https://github.com/fla-org/flash-linear-attention), MIT License,
# Copyright (c) 2023-2026 Songlin Yang, Yu Zhang, Zhiyuan Li.
# License text: third_party/flash-linear-attention-LICENSE.
# MODIFIED: the decay is per channel, and the backward pass of a whole chunk runs in one kernel.
"""Chunk-parallel part of the KDA backward pass (TileLang), one thread block per chunk and head, K = V = 128.

Phase 1 recomputes W, Vn and dVn from the stored states and forms the gradients of the factors of intra_forward.py:
  dAqk = scale dO Vn^T, dAb = dVn W^T, M = -(Ainv^T (dAb diag(beta)) Ainv^T) strictly below the diagonal,
  dqg = dO S^T, dkg = -dW S^T, dkd = Vn dS^T, dG_last = egl rowsum(S dS).
Phase 2 chains them back to q, k, g and beta with the same 16 x 16 blocks, references and clamp as intra_forward.py.
"""

import tilelang
import tilelang.language as T
import torch

from .intra_forward import CLAMP_LOG2


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
                            tilelang.PassConfigKey.TL_ENABLE_AGGRESSIVE_SHARED_MEMORY_MERGE: True})
def tl_kda_bwd_fused(H, DK, DV, scale, bf, b_dtype, h_dtype, out_dtype, threads=512, PADF=4, PADB=8, PADA=4):
    f32 = "float32"
    batch_size = T.dynamic("batch_size")
    num_tokens = T.dynamic("num_tokens")
    num_chunks = T.dynamic("num_chunks")
    BT = 64
    block_S = BT
    q_shape = (batch_size, num_tokens, H, DK)
    v_shape = (batch_size, num_tokens, H, DV)
    a_shape = (batch_size, num_tokens, H, BT)
    b_shape = (batch_size, num_tokens, H)
    e_shape = (batch_size, num_chunks, H, DK)
    h_shape = (batch_size, num_chunks, H, DK, DV)
    CL = CLAMP_LOG2

    @T.prim_func
    def kda_bwd_fused(
        q: T.Tensor(q_shape, dtype=bf),
        k: T.Tensor(q_shape, dtype=bf),
        G: T.Tensor(q_shape, dtype=f32),
        kg: T.Tensor(q_shape, dtype=bf),
        kd: T.Tensor(q_shape, dtype=bf),
        v: T.Tensor(v_shape, dtype=bf),
        do: T.Tensor(v_shape, dtype=bf),
        dv: T.Tensor(v_shape, dtype=bf),
        a: T.Tensor(a_shape, dtype=bf),
        aqk: T.Tensor(a_shape, dtype=bf),
        egl: T.Tensor(e_shape, dtype=f32),
        beta: T.Tensor(b_shape, dtype=b_dtype),
        h: T.Tensor(h_shape, dtype=h_dtype),
        dh: T.Tensor(h_shape, dtype=bf),
        dq: T.Tensor(q_shape, dtype=out_dtype),
        dk: T.Tensor(q_shape, dtype=out_dtype),
        dg: T.Tensor(q_shape, dtype=f32),
        db: T.Tensor(b_shape, dtype=f32),
        qr: T.Tensor(b_shape, dtype=f32),
        kr: T.Tensor(b_shape, dtype=f32),
    ):
        with T.Kernel(num_chunks, batch_size * H, threads=threads) as (c, bbh):
            bb, bh = bbh // H, bbh % H
            t0 = c * BT
            left = t0
            rq_s = T.alloc_shared((BT,), f32)
            rk_s = T.alloc_shared((BT,), f32)

            # ---------------- phase-1 buffers
            kg_s = T.alloc_shared((block_S, DK), dtype=bf)
            kd_s = T.alloc_shared((block_S, DK), dtype=bf)
            w_s = T.alloc_shared((block_S, DV), dtype=bf)
            do_s = T.alloc_shared((block_S, DV), dtype=bf)
            vn_s = T.alloc_shared((block_S, DV), dtype=bf)
            dvn_s = T.alloc_shared((block_S, DV), dtype=bf)
            dw_s = T.alloc_shared((block_S, DV), dtype=bf)
            a_s = T.alloc_shared((block_S, block_S), dtype=bf)
            ai_s = T.alloc_shared((block_S, block_S), dtype=bf)
            t_s = T.alloc_shared((block_S, block_S), dtype=bf)
            aqk_s = T.alloc_shared((block_S, block_S), dtype=bf)
            S_s = T.alloc_shared((DK, DV), dtype=bf)
            dS_s = T.alloc_shared((DK, DV), dtype=bf)
            e_s = T.alloc_shared((DK,), dtype=f32)
            b_s = T.alloc_shared((block_S,), dtype=f32)
            dbA_s = T.alloc_shared((block_S,), dtype=f32)
            gl_s = T.alloc_shared((DK,), dtype=f32)
            # ---------------- phase-2 buffers
            q_s = T.alloc_shared((BT, DK + PADB), bf)
            k_s = T.alloc_shared((BT, DK + PADB), bf)
            G_s = T.alloc_shared((BT, DK + PADF), f32)
            X_s = T.alloc_shared((BT, BT + PADA), f32)
            M_s = T.alloc_shared((BT, BT + PADA), f32)
            Xd_s = T.alloc_shared((BT, BT), bf)
            Md_s = T.alloc_shared((BT, BT), bf)
            D1_s = T.alloc_shared((BT, DK), bf)
            D2_s = T.alloc_shared((BT, DK), bf)
            Xb_s = T.alloc_shared((BT, BT), "float16")
            Mb_s = T.alloc_shared((BT, BT), "float16")
            O1_s = T.alloc_shared((BT, DK), "float16")
            sc_s = T.alloc_shared((4,), f32)
            r_s = T.alloc_shared((4, DK), f32)
            e2_s = T.alloc_shared((4, DK), f32)
            gm_s = T.alloc_shared((4, DK), f32)
            Gc_s = T.alloc_shared((BT, DK + PADF), f32)

            r_f = T.alloc_fragment((DK, DV), dtype=f32)
            r_v = T.alloc_fragment((DK,), dtype=f32)
            c_v = T.alloc_fragment((block_S,), dtype=f32)
            c2_v = T.alloc_fragment((block_S,), dtype=f32)
            m1_f = T.alloc_fragment((1,), dtype=f32)
            q_f = T.alloc_fragment((block_S, block_S), dtype=f32)
            t_f = T.alloc_fragment((block_S, DV), dtype=f32)
            p_f = T.alloc_fragment((block_S, block_S), dtype=f32)
            dq_f = T.alloc_fragment((BT, DK), f32)
            dk_f = T.alloc_fragment((BT, DK), f32)
            dG_f = T.alloc_fragment((BT, DK), f32)
            yq_f = T.alloc_fragment((BT, DK), f32)
            yk_f = T.alloc_fragment((BT, DK), f32)
            z_f = T.alloc_fragment((BT, DK), f32)
            v_f = T.alloc_fragment((DK,), f32)
            u_f = T.alloc_fragment((BT,), f32)

            # ======================= phase 1 =======================
            T.copy(kg[bb, left:left + block_S, bh, 0:DK], kg_s)
            T.copy(kd[bb, left:left + block_S, bh, 0:DK], kd_s)
            T.copy(v[bb, left:left + block_S, bh, 0:DV], w_s)
            T.copy(do[bb, left:left + block_S, bh, 0:DV], do_s)
            T.copy(dv[bb, left:left + block_S, bh, 0:DV], dw_s)
            T.copy(a[bb, left:left + block_S, bh, 0:block_S], a_s)
            T.copy(a[bb, left:left + block_S, bh, 0:block_S], ai_s)
            T.copy(aqk[bb, left:left + block_S, bh, 0:block_S], aqk_s)
            T.copy(h[bb, c, bh, 0:DK, 0:DV], S_s)
            T.copy(dh[bb, c, bh, 0:DK, 0:DV], dS_s)
            for j_k in T.Parallel(DK):
                e_s[j_k] = egl[bb, c, bh, j_k]
            for j_s in T.Parallel(block_S):
                b_s[j_s] = beta[bb, left + j_s, bh]
            for j_s, j_t in T.Parallel(block_S, block_S):
                p_f[j_s, j_t] = a_s[j_s, j_t] * b_s[j_t]
            T.copy(p_f, a_s)
            T.gemm(kg_s, S_s, t_f, clear_accum=True)
            for j_s, j_v in T.Parallel(block_S, DV):
                t_f[j_s, j_v] = w_s[j_s, j_v] - t_f[j_s, j_v]
            T.copy(t_f, w_s)
            T.gemm(a_s, w_s, t_f, clear_accum=True)
            T.copy(t_f, vn_s)
            T.gemm(aqk_s, do_s, t_f, transpose_A=True, clear_accum=True)
            T.gemm(kd_s, dS_s, t_f, clear_accum=False)
            T.copy(t_f, dvn_s)
            # dAqk (w.r.t. unscaled Aqk) -> X_s
            T.gemm(do_s, vn_s, p_f, transpose_B=True, clear_accum=True)
            for j_s, j_t in T.Parallel(block_S, block_S):
                X_s[j_s, j_t] = T.if_then_else(j_s >= j_t, p_f[j_s, j_t] * scale, 0)
            # dAb -> dbA, M -> M_s
            T.gemm(dvn_s, w_s, p_f, transpose_B=True, clear_accum=True)
            for j_s, j_t in T.Parallel(block_S, block_S):
                p_f[j_s, j_t] = T.if_then_else(j_s >= j_t, p_f[j_s, j_t], 0)
            for j_s, j_t in T.Parallel(block_S, block_S):
                q_f[j_s, j_t] = p_f[j_s, j_t] * ai_s[j_s, j_t]
            T.reduce_sum(q_f, c_v, dim=0, clear=True)
            for j_t in T.Parallel(block_S):
                dbA_s[j_t] = c_v[j_t]
            for j_s, j_t in T.Parallel(block_S, block_S):
                t_s[j_s, j_t] = p_f[j_s, j_t] * b_s[j_t]
            T.gemm(ai_s, t_s, p_f, transpose_A=True, clear_accum=True)
            T.copy(p_f, t_s)
            T.gemm(t_s, ai_s, p_f, transpose_B=True, clear_accum=True)
            for j_s, j_t in T.Parallel(block_S, block_S):
                M_s[j_s, j_t] = T.if_then_else(j_s > j_t, -p_f[j_s, j_t], 0)
            for j_s, j_t in T.Parallel(block_S, block_S):
                q_f[j_s, j_t] = X_s[j_s, j_t]
            T.reduce_absmax(q_f, c2_v, dim=1, clear=True)
            T.reduce_max(c2_v, m1_f, dim=0, clear=True)
            sc_s[0] = T.exp2(T.ceil(T.log2(T.max(m1_f[0], 1e-30))))
            sc_s[2] = T.exp2(-T.ceil(T.log2(T.max(m1_f[0], 1e-30))))
            for j_s, j_t in T.Parallel(block_S, block_S):
                q_f[j_s, j_t] = M_s[j_s, j_t]
            T.reduce_absmax(q_f, c2_v, dim=1, clear=True)
            T.reduce_max(c2_v, m1_f, dim=0, clear=True)
            sc_s[1] = T.exp2(T.ceil(T.log2(T.max(m1_f[0], 1e-30))))
            sc_s[3] = T.exp2(-T.ceil(T.log2(T.max(m1_f[0], 1e-30))))
            # dqg, dkg, dkd
            T.gemm(do_s, S_s, dq_f, transpose_B=True, clear_accum=True)
            T.gemm(dw_s, S_s, dk_f, transpose_B=True, clear_accum=True)
            T.gemm(vn_s, dS_s, yq_f, transpose_B=True, clear_accum=True)
            # dgl_s = egl * rowsum(S * dS)
            for j_k, j_v in T.Parallel(DK, DV):
                r_f[j_k, j_v] = S_s[j_k, j_v] * dS_s[j_k, j_v]
            T.reduce_sum(r_f, r_v, dim=1, clear=True)
            for j_k in T.Parallel(DK):
                gl_s[j_k] = r_v[j_k] * e_s[j_k]
            # ======================= phase 2 =======================
            T.copy(q[bb, t0:t0 + BT, bh, 0:DK], q_s[:, 0:DK])
            T.copy(k[bb, t0:t0 + BT, bh, 0:DK], k_s[:, 0:DK])
            T.copy(G[bb, t0:t0 + BT, bh, 0:DK], G_s[:, 0:DK])
            for R, kk in T.Parallel(4, DK):
                r_s[R, kk] = G_s[16 * R, kk]
                e2_s[R, kk] = G_s[16 * R + 15, kk]
            for R, kk in T.Parallel(4, DK):
                Gc_s[16 * R, kk] = 0.0
            for s_ in T.serial(1, 16):
                for R, kk in T.Parallel(4, DK):
                    Gc_s[16 * R + s_, kk] = Gc_s[16 * R + s_ - 1, kk] + T.max(G_s[16 * R + s_, kk] - G_s[16 * R + s_ - 1, kk], CL)
            for R, kk in T.Parallel(4, DK):
                gm_s[R, kk] = Gc_s[16 * R + 8, kk]
            # inter part: dq_f = dqg, dk_f = dW S^T (dkg = -dk_f), yq_f = dkd
            for i, kk in T.Parallel(BT, DK):
                dq_f[i, kk] = dq_f[i, kk] * T.exp2(G_s[i, kk]) * scale
                dk_f[i, kk] = -dk_f[i, kk] * T.exp2(G_s[i, kk])
                yq_f[i, kk] = yq_f[i, kk] * T.exp2(e2_s[3, kk] - G_s[i, kk])
                dG_f[i, kk] = dq_f[i, kk] * q_s[i, kk] + (dk_f[i, kk] - yq_f[i, kk]) * k_s[i, kk]
                dk_f[i, kk] = dk_f[i, kk] + yq_f[i, kk]
                yq_f[i, kk] = yq_f[i, kk] * k_s[i, kk]
            T.reduce_sum(yq_f, v_f, dim=0, clear=True)
            for kk in T.Parallel(DK):
                gl_s[kk] = v_f[kk] + gl_s[kk]
            # ---------------- left off-diagonal (rows of block R, keys < 16R; ref G[16R])
            T.clear(yq_f)
            T.clear(yk_f)
            for R in T.serial(1, 4):
                for j, kk in T.Parallel(BT, DK):
                    O1_s[j, kk] = T.if_then_else(j < 16 * R, k_s[j, kk] * T.exp2(r_s[R, kk] - G_s[j, kk]), 0.0)
                for i, j in T.Parallel(BT, BT):
                    Xb_s[i, j] = T.if_then_else((i // 16 == R) and (j < 16 * R), X_s[i, j] * sc_s[2], 0.0)
                    Mb_s[i, j] = T.if_then_else((i // 16 == R) and (j < 16 * R), M_s[i, j] * sc_s[3], 0.0)
                T.gemm(Xb_s, O1_s, yq_f, clear_accum=False)
                T.gemm(Mb_s, O1_s, yk_f, clear_accum=False)
            for i, kk in T.Parallel(BT, DK):
                yq_f[i, kk] = yq_f[i, kk] * T.exp2(G_s[i, kk] - r_s[i // 16, kk]) * sc_s[0]
                yk_f[i, kk] = yk_f[i, kk] * T.exp2(G_s[i, kk] - r_s[i // 16, kk]) * sc_s[1]
                dq_f[i, kk] = dq_f[i, kk] + yq_f[i, kk] + X_s[i, i] * k_s[i, kk]
                dG_f[i, kk] = dG_f[i, kk] + yq_f[i, kk] * q_s[i, kk] + yk_f[i, kk] * b_s[i] * k_s[i, kk]
                dk_f[i, kk] = dk_f[i, kk] + yk_f[i, kk] * b_s[i] + X_s[i, i] * q_s[i, kk]
                z_f[i, kk] = yk_f[i, kk] * k_s[i, kk]
            # ---------------- right off-diagonal (keys of block J, partners > block J; ref G[16J+15])
            T.clear(yq_f)
            T.clear(yk_f)
            for J in T.serial(0, 3):
                for i, kk in T.Parallel(BT, DK):
                    O1_s[i, kk] = T.if_then_else(i >= 16 * (J + 1), q_s[i, kk] * T.exp2(G_s[i, kk] - e2_s[J, kk]), 0.0)
                for i, j in T.Parallel(BT, BT):
                    Xb_s[i, j] = T.if_then_else((j // 16 == J) and (i >= 16 * (J + 1)), X_s[i, j] * sc_s[2], 0.0)
                    Mb_s[i, j] = T.if_then_else((j // 16 == J) and (i >= 16 * (J + 1)), M_s[i, j] * sc_s[3], 0.0)
                T.gemm(Xb_s, O1_s, yq_f, transpose_A=True, clear_accum=False)
                for i, kk in T.Parallel(BT, DK):
                    O1_s[i, kk] = T.if_then_else(i >= 16 * (J + 1),
                                                 k_s[i, kk] * b_s[i] * T.exp2(G_s[i, kk] - e2_s[J, kk]), 0.0)
                T.gemm(Mb_s, O1_s, yk_f, transpose_A=True, clear_accum=False)
            for j, kk in T.Parallel(BT, DK):
                yq_f[j, kk] = T.if_then_else(j < 48, (yq_f[j, kk] * sc_s[0] + yk_f[j, kk] * sc_s[1]) * T.exp2(e2_s[j // 16, kk] - G_s[j, kk]), 0.0)
                dk_f[j, kk] = dk_f[j, kk] + yq_f[j, kk]
                dG_f[j, kk] = dG_f[j, kk] - yq_f[j, kk] * k_s[j, kk]
            # ---------------- diagonal blocks (clamped mid-row ref), hi/lo bf16 split of the dense operand
            for i, kk in T.Parallel(BT, DK):
                Gc_s[i, kk] = T.exp2(Gc_s[i, kk] - gm_s[i // 16, kk])          # Gc_s := e_lo
            for i, j in T.Parallel(BT, BT):
                Xd_s[i, j] = T.if_then_else((i // 16 == j // 16) and (i > j), X_s[i, j], 0.0)
                Md_s[i, j] = T.if_then_else((i // 16 == j // 16) and (i > j), M_s[i, j], 0.0)
            for j, kk in T.Parallel(BT, DK):
                D1_s[j, kk] = k_s[j, kk] / Gc_s[j, kk]
                D2_s[j, kk] = k_s[j, kk] / Gc_s[j, kk] - T.cast(D1_s[j, kk], f32)
            T.gemm(Xd_s, D1_s, yq_f, clear_accum=True)
            T.gemm(Xd_s, D2_s, yq_f, clear_accum=False)
            T.gemm(Md_s, D1_s, yk_f, clear_accum=True)
            T.gemm(Md_s, D2_s, yk_f, clear_accum=False)
            for i, kk in T.Parallel(BT, DK):
                yq_f[i, kk] = yq_f[i, kk] * Gc_s[i, kk]
                yk_f[i, kk] = yk_f[i, kk] * Gc_s[i, kk]
                dq_f[i, kk] = dq_f[i, kk] + yq_f[i, kk]
                dG_f[i, kk] = dG_f[i, kk] + yq_f[i, kk] * q_s[i, kk] + yk_f[i, kk] * b_s[i] * k_s[i, kk]
                dk_f[i, kk] = dk_f[i, kk] + yk_f[i, kk] * b_s[i]
                z_f[i, kk] = z_f[i, kk] + yk_f[i, kk] * k_s[i, kk]
            T.reduce_sum(z_f, u_f, dim=1, clear=True)
            for i in T.Parallel(BT):
                db[bb, t0 + i, bh] = u_f[i] + dbA_s[i]
            for i, kk in T.Parallel(BT, DK):
                D1_s[i, kk] = q_s[i, kk] * Gc_s[i, kk]
                D2_s[i, kk] = q_s[i, kk] * Gc_s[i, kk] - T.cast(D1_s[i, kk], f32)
            T.gemm(Xd_s, D1_s, yq_f, transpose_A=True, clear_accum=True)
            T.gemm(Xd_s, D2_s, yq_f, transpose_A=True, clear_accum=False)
            for i, kk in T.Parallel(BT, DK):
                D1_s[i, kk] = k_s[i, kk] * b_s[i] * Gc_s[i, kk]
                D2_s[i, kk] = k_s[i, kk] * b_s[i] * Gc_s[i, kk] - T.cast(D1_s[i, kk], f32)
            T.gemm(Md_s, D1_s, yq_f, transpose_A=True, clear_accum=False)
            T.gemm(Md_s, D2_s, yq_f, transpose_A=True, clear_accum=False)
            for j, kk in T.Parallel(BT, DK):
                yq_f[j, kk] = yq_f[j, kk] / Gc_s[j, kk]
                dk_f[j, kk] = dk_f[j, kk] + yq_f[j, kk]
                dG_f[j, kk] = dG_f[j, kk] - yq_f[j, kk] * k_s[j, kk]
            # ---------------- outputs
            # fused l2norm backward: dx = (dy - (dy . y) y) * rstd   (y = normalised q / k)
            for i in T.Parallel(BT):
                rq_s[i] = qr[bb, t0 + i, bh]
                rk_s[i] = kr[bb, t0 + i, bh]
            for i, kk in T.Parallel(BT, DK):
                z_f[i, kk] = dq_f[i, kk] * q_s[i, kk]
            T.reduce_sum(z_f, u_f, dim=1, clear=True)
            for i, kk in T.Parallel(BT, DK):
                dq_f[i, kk] = (dq_f[i, kk] - u_f[i] * q_s[i, kk]) * rq_s[i]
            for i, kk in T.Parallel(BT, DK):
                z_f[i, kk] = dk_f[i, kk] * k_s[i, kk]
            T.reduce_sum(z_f, u_f, dim=1, clear=True)
            for i, kk in T.Parallel(BT, DK):
                dk_f[i, kk] = (dk_f[i, kk] - u_f[i] * k_s[i, kk]) * rk_s[i]
            T.copy(dq_f, dq[bb, t0:t0 + BT, bh, 0:DK])
            T.copy(dk_f, dk[bb, t0:t0 + BT, bh, 0:DK])
            T.copy(dG_f, Gc_s[:, 0:DK])
            T.cumsum(Gc_s, dim=0, reverse=True)
            for i, kk in T.Parallel(BT, DK):
                dg[bb, t0 + i, bh, kk] = Gc_s[i, kk] + gl_s[kk]

    return kda_bwd_fused


def chunk_backward(q, k, G, kg, kd, v, do, dv, Ainv, Aqk, egl, beta, h, dh, scale, q_rstd, k_rstd):
    """q, k: the normalised inputs. Returns the gradients of the unnormalised q and k, of g and of beta."""
    B, Tn, H, K = k.shape
    V = v.shape[-1]
    assert K == V == 128
    f32 = dict(dtype=torch.float32, device=k.device)
    dq, dk = torch.empty_like(q), torch.empty_like(k)
    dg = torch.empty(B, Tn, H, K, **f32)
    db = torch.empty(B, Tn, H, **f32)
    kernel = tl_kda_bwd_fused(H, K, V, float(scale), k.dtype, beta.dtype, h.dtype, q.dtype)
    kernel(q, k, G, kg, kd, v, do, dv, Ainv, Aqk, egl, beta, h, dh, dq, dk, dg, db, q_rstd, k_rstd)
    return dq, dk, dg, db
