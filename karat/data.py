"""Token files and batches.

A token file is a flat array of little-endian uint16 ids. Documents are separated by the end-of-document token. Window i at context L covers
tokens [i L, i L + L], so the targets are the inputs shifted by one. A mask file holds one uint8 per token, and a token is a training target
only where its mask is 1.
"""

import os

import numpy as np
import torch

from karat.config import END_OF_TEXT as DOC_END

IGNORE = -100


def document_ids(tokens):
    """Document index of every position in its row. The separator opens the next document."""
    return torch.cumsum((tokens == DOC_END).to(torch.int32), 1, dtype=torch.int32)


def num_windows(path, seq_len):
    """Full windows in a token file (two extra tokens are reserved at the end, as in the released run)."""
    return (os.path.getsize(path) // 2 - 2) // seq_len


def window_order(order, seed, population, draws, seq_len, in_file):
    """Window indices in training order.

    order "file":                            0, 1, 2, ...
    order "permutation", population "drawn": a permutation of the first `draws` windows
    order "permutation", population "file":  the first `draws` entries of a permutation of all windows, seeded with seed + seq_len
    """
    if draws > in_file:
        raise ValueError(f"{draws:,} windows of {seq_len} tokens needed, the file holds {in_file:,}. Data is never repeated.")
    if order == "file":
        return np.arange(draws)
    if order != "permutation":
        raise ValueError(f"unknown order {order}")
    if population == "drawn":
        return np.random.default_rng(seed).permutation(draws)
    if population == "file":
        return np.random.default_rng(seed + seq_len).permutation(in_file)[:draws]
    raise ValueError(f"unknown order_population {population}")


def micro_batches(tokens_per_step, micro_tokens, seq_len, world):
    """(windows per step, windows per rank, windows per forward pass)."""
    rows = tokens_per_step // seq_len
    if rows % world:
        raise ValueError(f"{rows} windows per step cannot be split over {world} processes")
    per_rank = rows // world
    micro = min(per_rank, max(1, micro_tokens // seq_len))
    if per_rank % micro:
        raise ValueError(f"{per_rank} windows per process cannot be split into micro-batches of {micro}")
    return rows, per_rank, micro


class Segment:
    """The windows of one context segment."""

    def __init__(self, seg, cfg, data_dir, rank=0, world=1):
        self.seq_len = seg["seq_len"]
        self.rope_scale = seg["global_rope_scale"]
        self.ssmax_pos = seg["ssmax_pos"]
        path = os.path.join(data_dir, seg["file"])
        self.rows, self.per_rank, self.micro = micro_batches(cfg["tokens_per_step"], cfg["micro_tokens"], self.seq_len, world)
        self.rank, self.world = rank, world
        self.tokens = np.memmap(path, dtype="<u2", mode="r")
        self.mask = None
        if "mask_file" in seg:
            self.mask = np.memmap(os.path.join(data_dir, seg["mask_file"]), dtype=np.uint8, mode="r")
            if len(self.mask) != len(self.tokens):
                raise ValueError(f"{seg['mask_file']} has {len(self.mask):,} entries, {seg['file']} has {len(self.tokens):,} tokens")
        data = cfg["data"]
        self.order = window_order(data["order"], data.get("order_seed", 0), data.get("order_population"),
                                  seg["steps"] * self.rows, self.seq_len, num_windows(path, self.seq_len))

    def _windows(self, array, index):
        return np.stack([array[i * self.seq_len:(i + 1) * self.seq_len + 1] for i in index])

    def batch(self, local_step):
        """This rank's (inputs, targets) and the number of targets in the global batch. Masked targets are -100."""
        index = self.order[local_step * self.rows:(local_step + 1) * self.rows]
        mine = index[self.rank * self.per_rank:(self.rank + 1) * self.per_rank]
        window = torch.from_numpy(self._windows(self.tokens, mine).astype(np.int64))
        inputs, targets = window[:, :-1], window[:, 1:].clone()
        if self.mask is None:
            return inputs, targets, targets.numel() * self.world
        mask = self._windows(self.mask, index)[:, 1:] != 0
        own = mask[self.rank * self.per_rank:(self.rank + 1) * self.per_rank]
        targets[torch.from_numpy(~own)] = IGNORE
        return inputs, targets, int(mask.sum())


def micro_weight(targets, global_targets, world):
    """Loss weight that turns per-micro-batch means, averaged over ranks, into the mean over all targets of the global batch.

    A micro-batch without any target returns weight 0. One dummy target keeps its mean finite, and the zero weight removes its gradient.
    """
    count = int((targets != IGNORE).sum())
    if count == 0:
        targets = targets.clone()
        targets[0, 0] = 0
    return targets, count * world / max(1, global_targets)
