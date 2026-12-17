"""A very small Karat model with non-zero parameters, for CPU tests of the model code."""

import torch

from karat.config import KaratConfig
from karat.model import Karat
from karat.optim import TABLE_PREFIX

VOCAB, DOC = 64, 60  # DOC opens a document, the last id is the copy row
SMALL = dict(vocab_size=VOCAB, doc_end_id=DOC, copy_id=VOCAB - 1, dim=32, mlp_widths=(48, 40, 48, 40, 48, 40), softmax_layers=(2, 4), heads=2,
             head_dim=16, rope_dims=8, kda_heads=1, kda_head_dim=32, value_embed_dim=8, value_embed_layers=(1, 2, 4), ngram_head_dim=4,
             ngram_rows=512, ngram_decoder_dim=16, copy_dim=8, read_rank=4, read_groups=2, read_chunks=((1, 2), (3, 6)), loop_first=2, loop_last=3)


def build(seed=0, **changes):
    """A model whose parameters are all non-zero. The normal init has many zeros, which would hide whole branches from a test."""
    torch.manual_seed(seed)
    model = Karat(KaratConfig(**{**SMALL, **changes}))
    with torch.no_grad():
        for name, p in model.named_parameters():
            std = 1.0 if name.startswith(TABLE_PREFIX) else 0.02 if name.endswith("log_decay_rate") else 0.1
            p.add_(torch.randn(p.shape) * std)
    return model.eval().requires_grad_(False)


def tokens(rows, length, seed=0, documents=0.05):
    """Random ids from a small alphabet, so that n-gram matches occur. Every row opens with a document start."""
    gen = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, 12, (rows, length), generator=gen)
    idx[torch.rand(rows, length, generator=gen) < documents] = DOC
    idx[:, 0] = DOC
    return idx


def gap(a, b):
    """Largest difference of two log-probability tensors, without the copy row (-inf in both)."""
    assert a.shape == b.shape and torch.isneginf(a[..., -1]).all() and torch.isneginf(b[..., -1]).all()
    return (a[..., :-1] - b[..., :-1]).abs().max().item()
