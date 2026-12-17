"""Process group helpers. With one process every method returns its input."""
from __future__ import annotations

import os
from datetime import timedelta

import torch
import torch.distributed as dist
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors


class Dist:
    def __init__(self, device):
        self.world = int(os.environ.get("WORLD_SIZE", "1"))
        self.rank = int(os.environ.get("RANK", "0"))
        self.local = int(os.environ.get("LOCAL_RANK", "0"))
        self.on = self.world > 1
        self.main = self.rank == 0
        cuda = str(device).startswith("cuda")
        self.device = f"cuda:{self.local}" if cuda else "cpu"
        if cuda:
            torch.cuda.set_device(self.local)
        if self.on and not dist.is_initialized():
            # Ranks finish their rollouts at different times, so a collective can wait for many minutes.
            dist.init_process_group("nccl" if cuda else "gloo", timeout=timedelta(hours=3))

    def gather(self, obj):
        if not self.on:
            return [obj]
        out = [None] * self.world
        dist.all_gather_object(out, obj)
        return out

    def bcast(self, obj):
        if not self.on:
            return obj
        box = [obj if self.main else None]
        dist.broadcast_object_list(box, src=0)
        return box[0]

    def _reduce(self, x, op):
        if not self.on:
            return float(x)
        t = torch.tensor(float(x), dtype=torch.float64, device=self.device)
        dist.all_reduce(t, op=op)
        return float(t)

    def sum(self, x):
        return self._reduce(x, dist.ReduceOp.SUM)

    def any(self, flag) -> bool:
        return self._reduce(bool(flag), dist.ReduceOp.MAX) > 0

    def sum_grads(self, params, bucket=1 << 26):
        """Sum the gradients over ranks. A missing gradient counts as zero."""
        if not self.on:
            return
        cur, n = [], 0
        for p in list(params) + [None]:
            if p is not None:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                cur.append(p.grad)
                n += p.numel()
            if cur and (p is None or n >= bucket):
                flat = _flatten_dense_tensors(cur)
                dist.all_reduce(flat)
                for g, f in zip(cur, _unflatten_dense_tensors(flat, cur)):
                    g.copy_(f)
                cur, n = [], 0

    @torch.no_grad()
    def bcast_params(self, model):
        if self.on:
            for t in model.state_dict().values():
                dist.broadcast(t, 0)

    def barrier(self):
        if self.on:
            dist.barrier()


def shard_quotas(quotas, rank, world) -> dict:
    """This rank's part of the per-domain group quotas. The remainder rotates over ranks, and the parts add up to the total."""
    return {d: q // world + ((rank - j) % world < q % world) for j, (d, q) in enumerate(sorted(quotas.items()))}
