"""Depth reads against a direct sum over the block outputs."""

import torch
from tiny_karat import build


def read(head, features, items):
    """sum over items of coefficient * item, per group of channels."""
    c = head(features).view(*features.shape[:2], len(items), 2, 1)
    return sum(c[:, :, j] * item.view(*item.shape[:2], 2, -1) for j, item in enumerate(items)).flatten(-2)


def test_reads_against_the_definition():
    """A read sees the embedding, one summary per finished chunk, and the last three entries."""
    model, gen = build(), torch.Generator().manual_seed(0)
    reads, outputs = model.depth_reads, [torch.randn(2, 5, 32, generator=gen).bfloat16().float() for _ in range(7)]
    state = reads.start(outputs[0])
    for x in outputs[1:]:
        reads.push(x, state)

    def summary(chunk, first, last):
        return sum((reads.chunk_weights[chunk][j - first][:, None] * outputs[j].view(2, 5, 2, 16)).flatten(-2) for j in range(first, last + 1))

    # chunks (1, 2) and (3, 6), window 3: entries 4, 5 and 6 are read directly, entry 3 is the only one in the second summary
    items = [outputs[0], summary(0, 1, 2), summary(1, 3, 3), *outputs[4:]]
    x = outputs[-1]
    hidden = torch.nn.functional.gelu(reads.reader_proj[6](x / (x.pow(2).mean(-1, keepdim=True) + 1e-5).sqrt()))
    assert torch.allclose(reads.final_read(x, state).float(), read(reads.query_mlp_heads[12], hidden, items), atol=2e-2)


def test_heads_of_a_block_and_of_the_second_pass():
    model, gen = build(), torch.Generator().manual_seed(1)
    reads, outputs = model.depth_reads, [torch.randn(1, 4, 32, generator=gen).bfloat16().float() for _ in range(5)]
    state = reads.start(outputs[0])
    for x in outputs[1:3]:
        reads.push(x, state)
    x = outputs[2]  # the input of block 2, which sees entries 0, 1 and 2
    hidden = torch.nn.functional.gelu(reads.reader_proj[2](x / (x.pow(2).mean(-1, keepdim=True) + 1e-5).sqrt()))
    attention, mlp = hidden.chunk(2, -1)
    heads = (reads.query_mlp_heads[4], reads.key_heads[2], reads.value_heads[2], reads.query_mlp_heads[5])  # query, key, value, MLP
    plain = [read(head, z, outputs[:3]) for head, z in zip(heads, (attention, attention, attention, mlp))]
    for got, expected in zip(reads.block_reads(2, x, state), plain):
        assert torch.allclose(got.float(), expected, atol=2e-2)
    again = reads.block_reads(2, x, state, model.loop.read_heads[0], outputs)  # plus all outputs of the first pass
    for got, expected, head, z in zip(again, plain, model.loop.read_heads[0], (attention, attention, attention, mlp)):
        assert torch.allclose(got.float(), expected + read(head, z, outputs), atol=3e-2)
