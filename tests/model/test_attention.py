"""Softmax attention: masks, positions, and the layer against a loop over the tokens."""

import math

import pytest
import torch
from tiny_karat import SMALL, build, tokens
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

from karat.attention import Documents, apply_rope, document_block_mask, rope_tables
from karat.config import KaratConfig


def test_dense_mask_and_positions():
    docs = Documents(torch.tensor([[0, 0, 1, 1, 1], [1, 2, 2, 2, 3]]), "doc")
    assert docs.position.tolist() == [[0, 1, 0, 1, 2], [0, 0, 1, 2, 0]]
    assert docs.starts.tolist() == [[False, False, True, False, False], [True, True, False, False, True]]
    assert docs.mask[0, 0].int().tolist() == [[1, 0, 0, 0, 0], [1, 1, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 1, 1, 0], [0, 0, 1, 1, 1]]
    assert Documents(docs.ids, "row").position.tolist() == [[0, 1, 2, 3, 4]] * 2


@pytest.mark.filterwarnings("ignore:flex_attention called without torch.compile")
@pytest.mark.parametrize("length", [77, 128, 130, 640])
@pytest.mark.parametrize("rate", [0.0, 0.005, 0.1])
def test_block_mask_equals_the_one_of_pytorch(length, rate):
    gen = torch.Generator().manual_seed(length)
    ids = (torch.rand(2, length, generator=gen) < rate).cumsum(1)
    ours = document_block_mask(ids)
    theirs = create_block_mask(lambda b, h, q, k: (q >= k) & (ids[b, q] == ids[b, k]), 2, None, length, length, device="cpu")
    for count, index in (("kv_num_blocks", "kv_indices"), ("full_kv_num_blocks", "full_kv_indices")):
        n = getattr(ours, count)
        assert torch.equal(n, getattr(theirs, count))
        used = torch.arange(getattr(ours, index).shape[-1]) < n[..., None]
        assert torch.equal(getattr(ours, index)[used], getattr(theirs, index)[used])
    q, k, v = (torch.randn(2, 2, length, 8, generator=gen) for _ in range(3))
    dense = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=Documents(ids, "row").mask)
    assert torch.allclose(flex_attention(q, k, v, block_mask=ours), dense, atol=1e-5)


def test_rope_frequencies():
    """NTK scaling keeps the highest frequency and divides the lowest one by the scale."""
    cfg, one = KaratConfig(**SMALL), torch.ones(1, 1, dtype=torch.long)
    plain, scaled = (torch.atan2(*reversed(rope_tables(one, cfg, s)))[0, 0, 0] for s in (1.0, 32.0))
    assert torch.allclose(plain, 10000.0 ** (-torch.arange(0, 8, 2) / 16))
    ratio = plain / scaled
    assert ratio[0].item() == pytest.approx(1) and ratio[-1].item() == pytest.approx(32, rel=1e-4)
    x = torch.randn(1, 1, 1, 16)
    y = apply_rope(x, *rope_tables(one, cfg, 1.0))
    assert torch.equal(y[..., 8:], x[..., 8:]) and y.norm().item() == pytest.approx(x.norm().item(), rel=1e-5)
    assert not torch.allclose(y[..., :8], x[..., :8])


def test_layer_against_a_loop_over_tokens():
    model = build()
    layer, cfg, docs = model.blocks[2].attn, model.cfg, Documents(torch.tensor([[0] * 5 + [1] * 7]), "doc")
    gen = torch.Generator().manual_seed(0)
    xq, xk, xv, table = (torch.randn(1, 12, 32, generator=gen) for _ in range(4))
    gates = model.value_embed_gate[1]
    cos, sin = rope_tables(docs.row, cfg, 32.0)
    out = layer(xq, xk, xv, docs, (cos, sin), value_embed=(table, gates))

    def project(x, part, h):
        return x[0] @ layer.qkv.weight.chunk(3)[part].T[:, 16 * h : 16 * (h + 1)]

    def norm(x, gain):
        return x / (x.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt() * gain

    heads = []
    for h in range(2):
        q = apply_rope(norm(project(xq, 0, h), layer.query_norm_gain)[None, None], cos, sin)[0, 0]
        k = apply_rope(norm(project(xk, 1, h), layer.key_norm_gain)[None, None], cos, sin)[0, 0]
        gate = torch.sigmoid(xv[0, :, :12] @ gates[h])
        v = project(xv, 2, h) + gate[:, None] * table[0, :, 16 * h : 16 * (h + 1)]
        rows = []
        for t in range(12):
            start = 0 if t < 5 else 5
            scale = layer.ssmax_scale[h] * math.log(t - start + 1) / 4
            y = (scale * (k[start : t + 1] @ q[t])).softmax(0) @ v[start : t + 1]
            unit = v[t] / v[t].norm()
            rows.append(y - (y @ unit) * unit)  # exclusive self-attention
        heads.append(torch.stack(rows))
    expected = layer.proj(torch.cat(heads, -1) * torch.sigmoid(layer.output_gate(xq[0])))
    assert torch.allclose(out[0], expected, atol=1e-4)


def test_attention_is_causal_inside_the_model():
    """Softmax layers only: the mask must hide later tokens even when they are copies of visible ones."""
    model, idx = build(softmax_layers=tuple(range(6))), tokens(1, 40)
    a = model(idx)
    idx[0, 30:] = idx[0, 1:11]
    assert torch.allclose(model(idx)[0, :30, :-1], a[0, :30, :-1], atol=1e-5)
