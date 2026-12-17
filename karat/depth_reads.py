"""Depth reads: every block also reads a learned mix of the outputs of earlier blocks.

A block has four readers (query, key, value and MLP input) and the output head has one. With e_0 the token embedding and e_j the output of
block j - 1, the reader of block l sees

    e_0,   one running summary per finished chunk of older outputs,   e_{l-2}, e_{l-1}, e_l.

A small network on the block input gives one coefficient per token, item and group of 64 channels. The read is the weighted sum of the items
and is added to the reader's input. The coefficient heads start at zero, so a new model starts without depth reads.

`LoopReads` belongs to the second pass over the looped blocks. There every reader also sees all outputs of the first pass.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ReadState:
    """Block outputs e_0, e_1, ... in bfloat16 and the running chunk summaries. `copy` is shallow, tensors are never changed in place."""

    def __init__(self, entries, sums):
        self.entries, self.sums = entries, sums

    def copy(self):
        return ReadState(list(self.entries), list(self.sums))


def weighted_sum(coefficients, items):
    """sum_j c_j e_j in float32, rounded once to bfloat16. coefficients: [..., B, T, items * groups]. items: list of [B, T, D]."""
    c = coefficients.float().unflatten(-1, (len(items), -1))
    groups = c.shape[-1]
    if c.shape[-3] == 1:  # decoding: a few large operations instead of several per item. For long inputs this would cost memory
        stacked = torch.stack(items, -2).float().unflatten(-1, (groups, -1))
        return (c[..., None] * stacked).sum(-3).flatten(-2).to(torch.bfloat16)
    total = 0
    for j, item in enumerate(items):  # elementwise, because autocast would run an einsum in bfloat16
        total = total + c[..., j, :, None] * item.float().unflatten(-1, (groups, -1))
    return total.flatten(-2).to(torch.bfloat16)


class DepthReads(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_layers, self.groups, self.rank = cfg.n_layers, cfg.read_groups, cfg.read_rank
        self.window, self.chunks = cfg.read_window, cfg.read_chunks
        L, G, R = self.n_layers, self.groups, self.rank
        last_summarised = L - self.window  # younger entries are never summarised
        self.chunk_weights = nn.ParameterList(nn.Parameter(torch.empty(min(b, last_summarised) - a + 1, G)) for a, b in self.chunks)
        items = [len(self._plan(block)) * G for block in range(L + 1)]
        self.reader_proj = nn.ModuleList(nn.Linear(cfg.dim, 2 * R if block < L else R) for block in range(L + 1))
        # query and MLP input of every block in turn, then the final read
        self.query_mlp_heads = nn.ModuleList(nn.Linear(R, items[site // 2]) for site in range(2 * L + 1))
        self.value_heads = nn.ModuleList(nn.Linear(R, items[block]) for block in range(L))
        self.key_heads = nn.ModuleList(nn.Linear(R, items[block]) for block in range(L))

    @torch.no_grad()
    def reset_parameters(self, gen):
        for p, (a, b) in zip(self.chunk_weights, self.chunks):
            p.fill_(1.0 / (b - a + 1))
        for layer in self.reader_proj:
            layer.weight.copy_(torch.empty(layer.weight.shape).normal_(0.0, 0.02, generator=gen))
            layer.bias.zero_()
        for head in (*self.query_mlp_heads, *self.value_heads, *self.key_heads):
            head.weight.zero_()
            head.bias.zero_()

    def _plan(self, block):
        """Items visible to `block` (n_layers = the final read), as ("entry", j) or ("chunk", k)."""
        chunks = [("chunk", k) for k, (a, b) in enumerate(self.chunks) if b <= block and a <= block - self.window]
        return [("entry", 0)] + chunks + [("entry", j) for j in range(max(1, block - self.window + 1), block + 1)]

    def _items(self, block, state):
        return [state.entries[j] if kind == "entry" else state.sums[j].to(torch.bfloat16) for kind, j in self._plan(block)]

    def start(self, x):
        return ReadState([x.to(torch.bfloat16)], [None] * len(self.chunks))

    def push(self, x, state):
        """Record the output of the next block. The entry that leaves the window goes into the summary of its chunk."""
        state.entries.append(x.to(torch.bfloat16))
        j = len(state.entries) - 1 - self.window
        if j >= 1:
            k = next(k for k, (a, b) in enumerate(self.chunks) if a <= j <= b)
            weight = self.chunk_weights[k][j - self.chunks[k][0]].float()[:, None]
            term = (weight * state.entries[j].float().unflatten(-1, (self.groups, -1))).flatten(-2)
            state.sums[k] = term if state.sums[k] is None else state.sums[k] + term

    def features(self, block, x):
        return F.gelu(self.reader_proj[block](F.rms_norm(x, (x.shape[-1],), eps=1e-5)))

    def block_reads(self, block, x, state, loop_heads=None, first_pass=None):
        """Reads of the query, key, value and MLP input. loop_heads: four linear layers over the first-pass entries."""
        h = self.features(block, x)
        attn, mlp = h[..., : self.rank], h[..., self.rank :]
        items = self._items(block, state)
        heads = (self.query_mlp_heads[2 * block], self.key_heads[block], self.value_heads[block], self.query_mlp_heads[2 * block + 1])
        inputs = (attn, attn, attn, mlp)
        if x.shape[1] == 1:  # decoding: the four readers at once
            reads = weighted_sum(torch.stack([head(z) for head, z in zip(heads, inputs)]), items)
            if loop_heads is not None:
                reads = reads + weighted_sum(torch.stack([head(z) for head, z in zip(loop_heads, inputs)]), first_pass)
            return reads.unbind()
        reads = [weighted_sum(head(z), items) for head, z in zip(heads, inputs)]
        if loop_heads is not None:
            reads = [r + weighted_sum(head(z), first_pass) for r, head, z in zip(reads, loop_heads, inputs)]
        return reads

    def final_read(self, x, state):
        return weighted_sum(self.query_mlp_heads[2 * self.n_layers](self.features(self.n_layers, x)), self._items(self.n_layers, state))


class LoopReads(nn.Module):
    """Parameters of the second pass: the gate that mixes its block outputs into the first pass, and its extra depth reads."""

    def __init__(self, cfg):
        super().__init__()
        entries = cfg.loop_last + 2  # e_0 and the outputs of blocks 0..loop_last
        blocks = cfg.loop_last - cfg.loop_first + 1
        self.gate = nn.Parameter(torch.empty(1, cfg.dim))
        self.read_heads = nn.ModuleList(
            nn.ModuleList(nn.Linear(cfg.read_rank, entries * cfg.read_groups) for _ in range(4)) for _ in range(blocks)
        )

    @torch.no_grad()
    def reset_parameters(self):
        for p in self.parameters():
            p.zero_()
