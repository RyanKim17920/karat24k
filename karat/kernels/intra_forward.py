# Adapted from the KDA kernels of flash-linear-attention (https://github.com/fla-org/flash-linear-attention), MIT License,
# Copyright (c) 2023-2026 Songlin Yang, Yu Zhang, Zhiyuan Li.
# License text: third_party/flash-linear-attention-LICENSE.
# MODIFIED: rewritten for 64-token chunks, with the sum of the log decay computed in the same kernel.
"""Chunk-local factors of the KDA forward pass (Triton).

For every 64-token chunk and head, with G the running sum of the log2 decay inside the chunk:
  qg = scale q 2^G, kg = k 2^G, kd = k 2^(G_last - G), egl = 2^G_last
  Aqk[i, j] = scale sum_c q[i, c] k[j, c] 2^(G[i, c] - G[j, c])   for i >= j
  Ainv = (I + diag(beta) Lraw)^-1, Lraw = the same product of k with itself for i > j
The 64 x 64 matrices are built from 16 x 16 blocks. Off-diagonal blocks use G at the last key of the block as reference, so
every factor is at most 1. Diagonal blocks use the middle row as reference and clamp each step of the log decay at -10 to
keep the factors finite. That clamp only matters when a document starts inside the block (see karat/kda.py).
"""

import torch
import triton
import triton.language as tl

CLAMP_LOG2 = -10.0 * 1.4426950408889634


@triton.jit
def _prepare_kernel(q, k, g, G, qg, kg, kd, egl, qn, kn, qr, kr, scale, T, NT, H: tl.constexpr, K: tl.constexpr,
                    BK: tl.constexpr):
    i_t, i_kb, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_b, i_h = i_bh // H, i_bh % H
    o_r = tl.arange(0, 64)
    o_k = i_kb * BK + tl.arange(0, BK)
    p = (i_b * T * H + i_h) * K + (i_t * 64 + o_r)[:, None] * (H * K) + o_k[None, :]
    b_G = tl.cumsum(tl.load(g + p).to(tl.float32) * 1.4426950408889634, 0)
    gl = tl.sum(tl.where((o_r == 63)[:, None], b_G, 0.), 0)
    e = tl.exp2(b_G)
    b_q = tl.load(q + p).to(tl.float32)
    b_k = tl.load(k + p).to(tl.float32)
    # L2-normalise q and k over the head dimension (BK == K)
    rq = 1.0 / tl.sqrt(tl.sum(b_q * b_q, 1) + 1e-6)
    rk = 1.0 / tl.sqrt(tl.sum(b_k * b_k, 1) + 1e-6)
    b_q = (b_q * rq[:, None]).to(qn.dtype.element_ty)
    b_k = (b_k * rk[:, None]).to(kn.dtype.element_ty)
    tl.store(qn + p, b_q)
    tl.store(kn + p, b_k)
    pr = (i_b * T + i_t * 64 + o_r) * H + i_h
    tl.store(qr + pr, rq)
    tl.store(kr + pr, rk)
    b_q = b_q.to(tl.float32)
    b_k = b_k.to(tl.float32)
    tl.store(G + p, b_G)
    tl.store(qg + p, (b_q * e * scale).to(qg.dtype.element_ty))
    tl.store(kg + p, (b_k * e).to(kg.dtype.element_ty))
    tl.store(kd + p, (b_k * tl.exp2(gl[None, :] - b_G)).to(kd.dtype.element_ty))
    tl.store(egl + ((i_b * NT + i_t) * H + i_h) * K + o_k, tl.exp2(gl))


@triton.jit
def _offdiag_pair(b_qR, b_kR, b_GR, kEtJ, bJ, aq, ak):
    F = tl.exp2(b_GR - bJ[None, :])
    aq = tl.dot(b_qR * F, kEtJ, aq, input_precision="tf32")
    ak = tl.dot(b_kR * F, kEtJ, ak, input_precision="tf32")
    return aq, ak


@triton.jit
def _diagonal_kernel(q, k, G, beta, Aqk, L, scale, T, H: tl.constexpr, K: tl.constexpr, BK: tl.constexpr,
                    CLAMP: tl.constexpr):
    """diagonal 16x16 blocks of Aqk (scaled, i>=j) and L (= b * Lraw, i>j); zero above the diagonal block."""
    i_tI, i_bh = tl.program_id(0), tl.program_id(1)
    i_t, I = i_tI // 4, i_tI % 4
    i_b, i_h = i_bh // H, i_bh % H
    HK: tl.constexpr = H * K
    HA: tl.constexpr = H * 64
    o_i = tl.arange(0, 16)
    tI = i_t * 64 + 16 * I
    rowK = (i_b * T * H + i_h) * K
    aq = tl.zeros([16, 16], dtype=tl.float32)
    ak = tl.zeros([16, 16], dtype=tl.float32)
    for i_k in tl.static_range(K // BK):
        o_k = i_k * BK + tl.arange(0, BK)
        p = rowK + (tI + o_i)[:, None] * HK + o_k[None, :]
        b_q = tl.load(q + p).to(tl.float32)
        b_k = tl.load(k + p).to(tl.float32)
        b_G = tl.load(G + p)
        b_Gp = tl.load(G + p - HK, mask=(o_i > 0)[:, None], other=0.)
        b_Gc = tl.cumsum(tl.where((o_i > 0)[:, None], tl.maximum(b_G - b_Gp, CLAMP), 0.), 0)
        gm = tl.sum(tl.where((o_i == 8)[:, None], b_Gc, 0.), 0)
        e_lo = tl.exp2(b_Gc - gm[None, :])
        kh = tl.trans(b_k * tl.exp2(gm[None, :] - b_Gc))
        aq = tl.dot(b_q * e_lo, kh, aq, input_precision="tf32x3")
        ak = tl.dot(b_k * e_lo, kh, ak, input_precision="tf32x3")
    b_b = tl.load(beta + (i_b * T + tI + o_i) * H + i_h).to(tl.float32)
    pa = (i_b * T * H + i_h) * 64 + (tI + o_i)[:, None] * HA + (16 * I + o_i)[None, :]
    tl.store(Aqk + pa, tl.where(o_i[:, None] >= o_i[None, :], aq * scale, 0.).to(Aqk.dtype.element_ty))
    tl.store(L + pa, tl.where(o_i[:, None] > o_i[None, :], ak * b_b[:, None], 0.))
    zb = tl.zeros([16, 16], dtype=Aqk.dtype.element_ty)
    for J in range(I + 1, 4):
        tl.store(Aqk + pa + 16 * (J - I), zb)


@triton.jit
def _offdiagonal_kernel(q, k, G, beta, Aqk, L, scale, T, H: tl.constexpr, K: tl.constexpr, BK: tl.constexpr):
    """off-diagonal 16x16 block pairs (R > J) of Aqk and L, key-block reference b_J = G[16J+15]."""
    i_t, i_bh = tl.program_id(0), tl.program_id(1)
    i_b, i_h = i_bh // H, i_bh % H
    HK: tl.constexpr = H * K
    HA: tl.constexpr = H * 64
    t0 = i_t * 64
    o_i = tl.arange(0, 16)
    rowK = (i_b * T * H + i_h) * K
    z = tl.zeros([16, 16], dtype=tl.float32)
    q10, q20, q21, q30, q31, q32 = z, z, z, z, z, z
    k10, k20, k21, k30, k31, k32 = z, z, z, z, z, z
    for i_k in tl.static_range(K // BK):
        o_k = i_k * BK + tl.arange(0, BK)
        p0 = rowK + (t0 + o_i)[:, None] * HK + o_k[None, :]
        b0 = tl.load(G + rowK + (t0 + 15) * HK + o_k)
        b1 = tl.load(G + rowK + (t0 + 31) * HK + o_k)
        b2 = tl.load(G + rowK + (t0 + 47) * HK + o_k)
        kE0 = tl.trans(tl.load(k + p0).to(tl.float32) * tl.exp2(b0[None, :] - tl.load(G + p0)))
        p1 = p0 + 16 * HK
        kE1 = tl.trans(tl.load(k + p1).to(tl.float32) * tl.exp2(b1[None, :] - tl.load(G + p1)))
        p2 = p0 + 32 * HK
        kE2 = tl.trans(tl.load(k + p2).to(tl.float32) * tl.exp2(b2[None, :] - tl.load(G + p2)))
        a1 = tl.load(q + p1).to(tl.float32)
        c1 = tl.load(k + p1).to(tl.float32)
        G1 = tl.load(G + p1)
        q10, k10 = _offdiag_pair(a1, c1, G1, kE0, b0, q10, k10)
        a2 = tl.load(q + p2).to(tl.float32)
        c2 = tl.load(k + p2).to(tl.float32)
        G2 = tl.load(G + p2)
        q20, k20 = _offdiag_pair(a2, c2, G2, kE0, b0, q20, k20)
        q21, k21 = _offdiag_pair(a2, c2, G2, kE1, b1, q21, k21)
        p3 = p0 + 48 * HK
        a3 = tl.load(q + p3).to(tl.float32)
        c3 = tl.load(k + p3).to(tl.float32)
        G3 = tl.load(G + p3)
        q30, k30 = _offdiag_pair(a3, c3, G3, kE0, b0, q30, k30)
        q31, k31 = _offdiag_pair(a3, c3, G3, kE1, b1, q31, k31)
        q32, k32 = _offdiag_pair(a3, c3, G3, kE2, b2, q32, k32)
    pa0 = (i_b * T * H + i_h) * 64 + (t0 + o_i)[:, None] * HA + o_i[None, :]
    pb = beta + (i_b * T + t0 + o_i) * H + i_h
    bb1 = tl.load(pb + 16 * H).to(tl.float32)[:, None]
    bb2 = tl.load(pb + 32 * H).to(tl.float32)[:, None]
    bb3 = tl.load(pb + 48 * H).to(tl.float32)[:, None]
    dt = Aqk.dtype.element_ty
    tl.store(Aqk + pa0 + 16 * HA, (q10 * scale).to(dt))
    tl.store(Aqk + pa0 + 32 * HA, (q20 * scale).to(dt))
    tl.store(Aqk + pa0 + 32 * HA + 16, (q21 * scale).to(dt))
    tl.store(Aqk + pa0 + 48 * HA, (q30 * scale).to(dt))
    tl.store(Aqk + pa0 + 48 * HA + 16, (q31 * scale).to(dt))
    tl.store(Aqk + pa0 + 48 * HA + 32, (q32 * scale).to(dt))
    tl.store(L + pa0 + 16 * HA, k10 * bb1)
    tl.store(L + pa0 + 32 * HA, k20 * bb2)
    tl.store(L + pa0 + 32 * HA + 16, k21 * bb2)
    tl.store(L + pa0 + 48 * HA, k30 * bb3)
    tl.store(L + pa0 + 48 * HA + 16, k31 * bb3)
    tl.store(L + pa0 + 48 * HA + 32, k32 * bb3)


@triton.jit
def _invert_unit_lower(Lp, o_i, HA: tl.constexpr):
    """(I + Ld)^-1 for a strictly-lower 16x16 block Ld stored at Lp (row stride HA)."""
    m_lt = o_i[:, None] > o_i[None, :]
    N = -tl.where(m_lt, tl.load(Lp + o_i[:, None] * HA + o_i[None, :]), 0.)
    A = N
    for i in range(2, 16):
        rw = tl.sum(tl.where((o_i == i)[:, None], N, 0.), 0)
        rw += tl.sum(rw[:, None] * A, 0)
        A = tl.where((o_i == i)[:, None], rw[None, :], A)
    return A + (o_i[:, None] == o_i[None, :]).to(tl.float32)


@triton.jit
def _inverse_kernel(L, Ainv, T, H: tl.constexpr):
    i_t, i_bh = tl.program_id(0), tl.program_id(1)
    i_b, i_h = i_bh // H, i_bh % H
    BT: tl.constexpr = 64
    HA: tl.constexpr = H * BT
    o_i = tl.arange(0, 16)
    pa0 = (i_b * T * H + i_h) * BT + (i_t * BT + o_i)[:, None] * HA + o_i[None, :]
    pa1 = pa0 + 16 * HA
    pa2 = pa0 + 32 * HA
    pa3 = pa0 + 48 * HA
    r0 = (i_b * T * H + i_h) * BT + (i_t * BT) * HA
    A00 = _invert_unit_lower(L + r0, o_i, HA)
    A11 = _invert_unit_lower(L + r0 + 16 * HA + 16, o_i, HA)
    A22 = _invert_unit_lower(L + r0 + 32 * HA + 32, o_i, HA)
    A33 = _invert_unit_lower(L + r0 + 48 * HA + 48, o_i, HA)
    L10 = tl.load(L + pa1)
    L20 = tl.load(L + pa2)
    L21 = tl.load(L + pa2 + 16)
    L30 = tl.load(L + pa3)
    L31 = tl.load(L + pa3 + 16)
    L32 = tl.load(L + pa3 + 32)
    A10 = -tl.dot(tl.dot(A11, L10, input_precision="tf32"), A00, input_precision="tf32")
    A21 = -tl.dot(tl.dot(A22, L21, input_precision="tf32"), A11, input_precision="tf32")
    A20 = -tl.dot(A22, tl.dot(L20, A00, input_precision="tf32") + tl.dot(L21, A10, input_precision="tf32"),
                  input_precision="tf32")
    A32 = -tl.dot(tl.dot(A33, L32, input_precision="tf32"), A22, input_precision="tf32")
    A31 = -tl.dot(A33, tl.dot(L31, A11, input_precision="tf32") + tl.dot(L32, A21, input_precision="tf32"),
                  input_precision="tf32")
    A30 = -tl.dot(A33, tl.dot(L30, A00, input_precision="tf32") + tl.dot(L31, A10, input_precision="tf32") +
                  tl.dot(L32, A20, input_precision="tf32"), input_precision="tf32")
    dt = Ainv.dtype.element_ty
    zb = tl.zeros([16, 16], dtype=dt)
    tl.store(Ainv + pa0, A00.to(dt))
    tl.store(Ainv + pa0 + 16, zb)
    tl.store(Ainv + pa0 + 32, zb)
    tl.store(Ainv + pa0 + 48, zb)
    tl.store(Ainv + pa1, A10.to(dt))
    tl.store(Ainv + pa1 + 16, A11.to(dt))
    tl.store(Ainv + pa1 + 32, zb)
    tl.store(Ainv + pa1 + 48, zb)
    tl.store(Ainv + pa2, A20.to(dt))
    tl.store(Ainv + pa2 + 16, A21.to(dt))
    tl.store(Ainv + pa2 + 32, A22.to(dt))
    tl.store(Ainv + pa2 + 48, zb)
    tl.store(Ainv + pa3, A30.to(dt))
    tl.store(Ainv + pa3 + 16, A31.to(dt))
    tl.store(Ainv + pa3 + 32, A32.to(dt))
    tl.store(Ainv + pa3 + 48, A33.to(dt))


def intra_forward(q, k, g, beta, scale):
    """q, k: [B, T, H, K] bfloat16, not normalised. g: log decay, float32. beta: [B, T, H].

    Returns G, Aqk, Ainv, qg, kg, kd, egl, and the normalised q and k with their inverse norms.
    """
    B, T, H, K = k.shape
    assert T % 64 == 0
    NT = T // 64
    dev = k.device
    f32 = dict(dtype=torch.float32, device=dev)
    G = torch.empty(B, T, H, K, **f32)
    Aqk = torch.empty(B, T, H, 64, dtype=k.dtype, device=dev)
    L = torch.empty(B, T, H, 64, **f32)
    Ainv = torch.empty(B, T, H, 64, dtype=k.dtype, device=dev)
    qg, kg, kd = torch.empty_like(q), torch.empty_like(k), torch.empty_like(k)
    egl = torch.empty(B, NT, H, K, **f32)
    qn, kn = torch.empty_like(q), torch.empty_like(k)
    qr = torch.empty(B, T, H, **f32)
    kr = torch.empty_like(qr)
    _prepare_kernel[(NT, 1, B * H)](q, k, g, G, qg, kg, kd, egl, qn, kn, qr, kr, scale, T, NT, H=H, K=K, BK=K, num_warps=8)
    _diagonal_kernel[(NT * 4, B * H)](qn, kn, G, beta, Aqk, L, scale, T, H=H, K=K, BK=64, CLAMP=CLAMP_LOG2, num_warps=1)
    _offdiagonal_kernel[(NT, B * H)](qn, kn, G, beta, Aqk, L, scale, T, H=H, K=K, BK=32, num_warps=1)
    _inverse_kernel[(NT, B * H)](L, Ainv, T, H=H, num_warps=1)
    return G, Aqk, Ainv, qg, kg, kd, egl, qn, kn, qr, kr
