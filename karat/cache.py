"""Decoding cache: what the layers remember about earlier tokens, for rows that can have different lengths.

One step processes a block of tokens [R, T] in which `valid` marks the real ones. They are a prefix of every row, so right padding and idle
rows are both just invalid tokens. Layers use three kinds of storage:
    append       every step of a tensor, written at each row's own position
    with_tail    only the last n steps
    states       whatever a layer keeps itself (the KDA state)
"""

import torch


class Cache:
    def __init__(self, rows, max_len, device, options=None):
        self.max_len, self.device = max_len, device
        self.options = options or {}  # forward options that every step must share
        self.length = torch.zeros(rows, dtype=torch.long, device=device)  # tokens held per row
        self.steps, self.tails, self.states = {}, {}, {}

    def begin(self, valid, window):
        """Start a step. window: upper bound of every row's length after it, key tensors are cut there."""
        self.valid, self.window = valid, window
        self.count = valid.sum(1)
        self.position = self.length[:, None] + torch.arange(valid.shape[1], device=self.device)

    def end(self):
        self.length = self.length + self.count

    def append(self, name, x):
        """Write x [R, T, ...] behind the earlier steps of each row. Returns [R, window, ...], where steps after a row's end are arbitrary."""
        if name not in self.steps:
            self.steps[name] = x.new_zeros(x.shape[0], self.max_len, *x.shape[2:])
        rows = torch.arange(x.shape[0], device=self.device)[:, None]
        # an invalid token may land behind the end of its row, where the next valid one overwrites it
        self.steps[name][rows, self.position.clamp_max(self.max_len - 1)] = x
        return self.steps[name][:, : self.window]

    def with_tail(self, name, x, n, fill=0):
        """x [R, T, ...] behind the n steps before it, with `fill` where there were none. Remembers the last n valid steps."""
        before = self.tails.get(name)
        if before is None:
            before = x.new_full((x.shape[0], n, *x.shape[2:]), fill)
        out = torch.cat([before, x], 1)
        rows = torch.arange(x.shape[0], device=self.device)[:, None]
        self.tails[name] = out[rows, self.count[:, None] + torch.arange(n, device=self.device)]
        return out

    def copy_rows(self, other, source, target):
        """Replace the rows `target` by the rows `source` of another cache."""
        rows = len(self.length)
        for mine, theirs in ((self.steps, other.steps), (self.tails, other.tails), (self.states, other.states)):
            for name, t in theirs.items():
                if name not in mine:
                    shape = (self.max_len, *t.shape[2:]) if mine is self.steps else t.shape[1:]
                    mine[name] = t.new_zeros(rows, *shape)
                if mine is self.steps:
                    mine[name][target, : t.shape[1]] = t[source]
                else:
                    mine[name][target] = t[source]
        self.length[target] = other.length[source]


def with_history(cache, name, x, doc_ids, n):
    """(x, doc_ids, skip): both tensors with n steps of history in front when there is a cache. skip = steps to drop from results."""
    if cache is None:
        return x, doc_ids, 0
    return cache.with_tail(name, x, n), cache.with_tail(name + ".ids", doc_ids, n, fill=-1), n
