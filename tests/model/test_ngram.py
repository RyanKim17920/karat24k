"""Hashed n-gram embeddings: the lookup against a loop in Python integers, document starts, and the injection."""

import pytest
import torch
from tiny_karat import build, tokens

from karat import ngram
from karat.attention import Documents


def int32(x):
    return (x + 2**31) % 2**32 - 2**31


def reference_lookup(m, text, ids):
    """Bigram vectors of one row, computed token by token."""
    rows = []
    for t, token in enumerate(text):
        heads = []
        for head in range(2):
            table = getattr(m, ngram.table_name(head))
            if t == 0 or ids[t] != ids[t - 1]:
                row, sign = len(table) - 1, 0
            else:
                (a, b), (c, d) = ngram.ROW_HASH[head], ngram.SIGN_HASH[head]
                row = (int32(a * token) ^ int32(b * text[t - 1])) % (len(table) - 1)
                sign = (int32(c * token) ^ int32(d * text[t - 1])) & (ngram.SIGN_ROWS - 1)
            heads.append(table[row] * m.ngram_sign[sign, 4 * head : 4 * head + 4])
        rows.append(torch.cat(heads))
    return torch.stack(rows)


def documents(m, idx):
    return Documents(torch.cumsum((idx == m.cfg.doc_end_id).int(), 1), "doc")


def test_lookup_against_a_loop():
    m = build(vocab_size=32768, doc_end_id=32752, copy_id=32767)
    idx = torch.randint(0, 32752, (1, 60), generator=torch.Generator().manual_seed(0))  # large ids, so that the products overflow int32
    idx[0, [0, 20, 21]] = 32752
    docs = documents(m, idx)
    ids = docs.ids[0].tolist()
    c = reference_lookup(m, idx[0].tolist(), ids)
    silu = torch.nn.functional.silu
    e = c @ m.ngram_bigram_proj + (silu(c @ m.ngram_bigram_mlp_gate) * (c @ m.ngram_bigram_mlp_up)) @ m.ngram_bigram_mlp_down
    before = torch.stack([c[t - 1] if t and ids[t] == ids[t - 1] else torch.zeros(8) for t in range(60)])
    pair = torch.cat([c, before], -1)
    e = e + ((silu(pair @ m.ngram_trigram_mlp_gate) * (pair @ m.ngram_trigram_mlp_up)) @ m.ngram_trigram_mlp_down) @ m.ngram_trigram_proj
    assert torch.allclose(ngram.lookup(m, m.cfg, idx, docs)[0], e, atol=1e-5)


def test_lookup_reads_three_tokens_and_not_across_documents():
    m, idx = build(), tokens(1, 30, documents=0)
    idx[0, 15] = m.cfg.doc_end_id

    def changed(position):
        other = idx.clone()
        other[0, position] = (other[0, position] + 1) % 12
        a, b = (ngram.lookup(m, m.cfg, x, documents(m, x))[0] for x in (idx, other))
        return [t for t in range(30) if not torch.equal(a[t], b[t])]

    assert changed(5) == [5, 6, 7]
    assert changed(14) == [14]
    assert changed(13) == [13, 14]


def test_injection_against_the_formula():
    m, gen = build(), torch.Generator().manual_seed(3)
    x, e = torch.randn(1, 25, 32, generator=gen), torch.randn(1, 25, 32, generator=gen)
    docs = Documents(torch.tensor([[0] * 12 + [1] * 13]), "doc")

    def norm(z, gain):
        return z / (z.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt() * gain

    scaled = m.ngram_inject_scale * e[0]
    match = (norm(x[0], m.ngram_inject_query_gain) * norm(scaled @ m.ngram_inject_key_proj, m.ngram_inject_key_gain)).sum(-1) / 32**0.5
    gated = torch.sigmoid(match.sign() * match.abs().clamp_min(1e-6).sqrt())[:, None] * scaled
    z = norm(gated, m.ngram_inject_conv_gain)
    expected = []
    for t in range(25):
        start = 0 if t < 12 else 12
        conv = sum((z[t - 2 * lag] * m.ngram_inject_conv[:, 3 - lag] for lag in range(4) if t - 2 * lag >= start), torch.zeros(32))
        expected.append(x[0, t] + gated[t] + torch.nn.functional.silu(conv))
    assert torch.allclose(ngram.inject(m, m.cfg, x, e, docs)[0], torch.stack(expected), atol=1e-5)


def test_injection_changes_the_output_and_new_tables_are_zero():
    m, idx = build(), tokens(1, 30)
    a = m(idx)
    m.ngram_inject_scale.zero_()
    assert not torch.allclose(m(idx)[..., :-1], a[..., :-1], atol=1e-3)
    m.reset_parameters(0)
    assert not m.ngram_table_0.any() and not m.ngram_table_1.any() and set(m.ngram_sign.unique().tolist()) == {-1.0, 1.0}
    assert m.ngram_inject_scale.item() == pytest.approx(0.1)
