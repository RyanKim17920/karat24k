"""torch.compile on a GPU must give the result of the eager code. The block mask of flex_attention is only used there."""
import pytest
import torch

from karat.attention import Documents, SoftmaxAttention, rope_tables
from karat.config import KaratConfig


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_compiled_softmax_attention_equals_eager():
    cfg = KaratConfig()
    gen = torch.Generator().manual_seed(0)
    layer = SoftmaxAttention(cfg)
    layer.reset_parameters(cfg.n_layers, gen)
    layer = layer.cuda()
    x = torch.randn(2, 1024, cfg.dim, generator=gen).cuda()
    starts = torch.zeros(2, 1024, dtype=torch.int32, device="cuda")
    starts[0, [0, 37, 500]] = 1
    starts[1, 300] = 1

    def forward(x, starts):
        docs = Documents(starts.cumsum(1, dtype=torch.int32), "row")
        return layer(x, x, x, docs, rope_tables(docs.row, cfg, 1.0))

    results = []
    for f in (forward, torch.compile(forward)):
        layer.zero_grad()
        out = f(x, starts)
        out.square().sum().backward()
        results.append([out.detach()] + [p.grad.clone() for p in layer.parameters()])
    for eager, compiled in zip(*results):
        assert (eager - compiled).norm() <= 1e-4 * eager.norm()
