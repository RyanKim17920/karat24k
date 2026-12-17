# orthogonalize is adapted from Muon (https://github.com/KellerJordan/Muon), MIT License, Copyright (c) 2024 Keller Jordan.
# License text: third_party/Muon-LICENSE.
# The hyperball step of MuonH is adapted from NVIDIA Emerging-Optimizers (https://github.com/NVIDIA-NeMo/Emerging-Optimizers),
# Apache License 2.0, Copyright (c) 2025 and 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# License text: third_party/Emerging-Optimizers-LICENSE.
# MODIFIED: the matrices are updated in batches, each keeps its own initial norm, and the work is divided between processes.
"""Optimizers: MuonH for the backbone matrices, AdamW for everything else.

MuonH is Muon with a hyperball constraint (arXiv 2606.16899). For every matrix W with initial Frobenius norm R:

    M <- b M + (1 - b) G                   momentum
    U <- msign((1 - b) G + b M)            Nesterov direction, orthogonalised with five Newton-Schulz steps in bfloat16
    W <- R normalize(W - lr R normalize(U))

The fixed norm replaces weight decay.
"""

import math

import torch
import torch.distributed as dist
import torch.nn as nn

NEWTON_SCHULZ = (3.4445, -4.7750, 2.0315)
TABLE_PREFIX = ("ngram_table_", "value_embed_table")  # hashed n-gram tables and the value-embedding table
LOOP_PREFIX = "loop."                                 # loop gate and read heads
READ_PREFIX = "depth_reads."                          # all depth-read parameters


def orthogonalize(g, steps=5, eps=1e-7):
    """Approximate matrix sign of each matrix in a batch, computed and returned in bfloat16."""
    a, b, c = NEWTON_SCHULZ
    x = g.bfloat16()
    tall = x.size(-2) > x.size(-1)
    if tall:
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        s = x @ x.mT
        x = a * x + (b * s + c * s @ s) @ x
    return x.mT if tall else x


class MuonH(torch.optim.Optimizer):
    """MuonH. With several processes the Newton-Schulz work is divided between them.

    Every process updates the momentum of every matrix, so the state dict of any single process is complete and can be loaded with a
    different number of processes. Each matrix update runs on one process, and an all-gather distributes the results.
    Gradients must already be identical on all processes.
    """

    def __init__(self, params, lr, momentum=0.95, ns_steps=5, eps=1e-15):
        super().__init__(params, dict(lr=lr, momentum=momentum, ns_steps=ns_steps, eps=eps))
        self._owners = {}
        for group in self.param_groups:
            for p in group["params"]:
                if p.dim() != 2:
                    raise ValueError("MuonH takes matrices only")
                radius = torch.linalg.vector_norm(p.detach(), dtype=torch.float32)
                if not radius.item() > eps:
                    raise ValueError("a zero matrix has no hyperball, give it to AdamW")
                self.state[p] = {"momentum_buffer": torch.zeros_like(p), "radius": radius.to(p.dtype)}

    def _split(self, key, params, world):
        """Greedy balance of the Newton-Schulz cost (rows^2 * cols) over processes."""
        if key not in self._owners:
            cost = [min(p.shape) ** 2 * max(p.shape) for p in params]
            load, owned = [0] * world, [[] for _ in range(world)]
            for i in sorted(range(len(params)), key=lambda i: (-cost[i], i)):
                r = min(range(world), key=lambda r: (load[r], r))
                owned[r].append(i)
                load[r] += cost[i]
            self._owners[key] = [sorted(o) for o in owned]
        return self._owners[key]

    @torch.no_grad()
    def step(self, closure=None):
        world = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        rank = dist.get_rank() if world > 1 else 0
        for gi, group in enumerate(self.param_groups):
            params = [p for p in group["params"] if p.grad is not None]
            if not params:
                continue
            torch._foreach_lerp_([self.state[p]["momentum_buffer"] for p in params], [p.grad for p in params], 1 - group["momentum"])
            owned = self._split((gi, len(params), world), params, world)
            self._update([params[i] for i in owned[rank]], group)
            if world > 1:
                self._exchange(params, owned, rank, world)

    def _update(self, params, group):
        buckets = {}
        for p in params:
            buckets.setdefault(tuple(p.shape), []).append(p)
        for same in buckets.values():
            direction = torch.stack([p.grad.lerp(self.state[p]["momentum_buffer"], group["momentum"]) for p in same])
            for p, u in zip(same, orthogonalize(direction, group["ns_steps"]).unbind(0)):
                u, radius = u.to(p.dtype), self.state[p]["radius"]
                p.add_(u * (radius / torch.linalg.vector_norm(u).clamp_min(group["eps"])), alpha=-group["lr"])
                p.mul_(radius / torch.linalg.vector_norm(p).clamp_min(group["eps"]))

    @staticmethod
    def _exchange(params, owned, rank, world):
        sizes = [sum(params[i].numel() for i in o) for o in owned]
        width, like = max(sizes), params[0]
        flat = torch.zeros(width, dtype=like.dtype, device=like.device)
        if owned[rank]:
            flat[:sizes[rank]] = torch.cat([params[i].reshape(-1) for i in owned[rank]])
        everything = [torch.empty_like(flat) for _ in range(world)]
        dist.all_gather(everything, flat)
        for r in range(world):
            if r == rank or not owned[r]:
                continue
            parts = everything[r][:sizes[r]].split([params[i].numel() for i in owned[r]])
            for i, part in zip(owned[r], parts):
                params[i].copy_(part.view_as(params[i]))


def split_parameters(model):
    """Parameter lists per optimizer, each in named_parameters() order.

    muon:     non-zero weights of the linear layers inside the blocks
    decay:    other tensors with two or more dimensions
    no_decay: vectors, scalars and all depth-read parameters
    tables:   n-gram tables and the value-embedding table
    loop:     loop gate and read heads

    Call this on a freshly initialised model. Zero-initialised matrices cannot live on a hyperball, so the split depends on the init.
    """
    linear = {id(m.weight) for name, m in model.named_modules() if name.startswith("blocks.") and isinstance(m, nn.Linear)}
    out = {"muon": [], "decay": [], "no_decay": [], "tables": [], "loop": []}
    for name, p in model.named_parameters():
        if name.startswith(LOOP_PREFIX):
            kind = "loop"
        elif name.startswith(TABLE_PREFIX):
            kind = "tables"
        elif id(p) in linear and torch.linalg.vector_norm(p.detach(), dtype=torch.float32) > 0:
            kind = "muon"
        elif p.dim() >= 2 and not name.startswith(READ_PREFIX):
            kind = "decay"
        else:
            kind = "no_decay"
        out[kind].append((name, p))
    return out


class KaratOptimizer:
    """AdamW, MuonH, the n-gram AdamW and (when the model has a loop) the loop AdamW behind one interface.

    The state dict is {"optimizers": [adamw, muonh, ngram, loop]}, the layout of the released full checkpoints.
    """

    def __init__(self, model, opt):
        split = {kind: [p for _, p in named] for kind, named in split_parameters(model).items()}
        lr, betas = opt["adamw_lr"], tuple(opt["adamw_betas"])
        self.optimizers = [
            torch.optim.AdamW([{"params": split["decay"], "weight_decay": opt["weight_decay"]},
                               {"params": split["no_decay"], "weight_decay": 0.0}], lr=lr, betas=betas, fused=True),
            MuonH([{"params": split["muon"]}], lr=opt["muon_lr"], momentum=opt["muon_momentum"], ns_steps=opt["muon_ns_steps"]),
            torch.optim.AdamW([{"params": split["tables"], "weight_decay": opt["ngram_weight_decay"]}], lr=lr,
                              betas=tuple(opt["ngram_betas"]), fused=True),
        ]
        self.multipliers = [1.0, opt["muon_lr"] / lr, 1.0]
        if split["loop"]:
            self.optimizers.append(torch.optim.AdamW([{"params": split["loop"], "weight_decay": 0.0}], lr=lr, betas=betas, fused=True))
            self.multipliers.append(opt["loop_lr_mult"])

    def set_lr(self, lr):
        """Set the AdamW learning rate. The other optimizers follow at fixed ratios."""
        for optimizer, mult in zip(self.optimizers, self.multipliers):
            for group in optimizer.param_groups:
                group["lr"] = lr * mult

    def step(self):
        for optimizer in self.optimizers:
            optimizer.step()

    def zero_grad(self):
        for optimizer in self.optimizers:
            optimizer.zero_grad(set_to_none=True)

    def state_dict(self):
        return {"optimizers": [optimizer.state_dict() for optimizer in self.optimizers]}

    def load_state_dict(self, state, allow_fresh_loop=False):
        """Load optimizer state. Hyperparameters always come from the stage config, not from the checkpoint.

        allow_fresh_loop: accept a state saved before the loop existed and leave the loop AdamW empty.
        """
        saved = state["optimizers"]
        fresh = len(self.optimizers) - len(saved)
        if fresh and not (allow_fresh_loop and fresh == 1):
            raise ValueError(f"checkpoint holds {len(saved)} optimizer states, the model needs {len(self.optimizers)}")
        for optimizer, part in zip(self.optimizers, saved):
            hyper = [{k: v for k, v in group.items() if k != "params"} for group in optimizer.param_groups]
            optimizer.load_state_dict(part)
            for group, values in zip(optimizer.param_groups, hyper):
                params = group["params"]
                group.clear()
                group.update(values, params=params)
            expected = sum(len(group["params"]) for group in optimizer.param_groups)
            if len(optimizer.state) != expected:
                raise ValueError(f"optimizer state covers {len(optimizer.state)} of {expected} tensors")


@torch.no_grad()
def average_table_gradients(tables, world):
    """Average n-gram table gradients over processes, sending only the rows that any process touched."""
    for p in tables:
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        touched = p.grad.ne(0).any(1).to(torch.uint8)
        dist.all_reduce(touched, op=dist.ReduceOp.MAX)
        rows = touched.nonzero().squeeze(1)
        values = p.grad.index_select(0, rows)
        dist.all_reduce(values)
        p.grad.index_copy_(0, rows, values.div_(world))


class Guards:
    """Keeps the KDA decay rates and SSMax scales from running away.

    Parameters whose name contains one of `slow_params` keep only `slow_lr_mult` of each update. The KDA log decay rates are also clamped to
    an absolute ceiling, and from midtrain1 on to `kda_relative_cap` times their largest value at the start of that stage.
    """

    def __init__(self, model, cfg, caps=None):
        named = list(model.named_parameters())
        self.slow = [p for name, p in named if any(key in name for key in cfg["slow_params"])]
        unused = [key for key in cfg["slow_params"] if not any(key in name for name, _ in named)]
        if unused:
            raise ValueError(f"slow_params {unused} match no parameter of the model")
        self.mult = cfg["slow_lr_mult"]
        self.log_rates = {name: p for name, p in named if name.endswith(".log_decay_rate")}
        self.ceiling = math.log(cfg["kda_decay_max"])
        self.log_factor = math.log(cfg["kda_relative_cap"])
        self.source, self.caps = cfg["kda_cap_source"], caps
        if self.source not in ("off", "bind", "inherit"):
            raise ValueError(f"unknown kda_cap_source {self.source}")
        if self.source == "inherit" and caps is None:
            raise ValueError("this stage needs the KDA caps of midtrain1 (in its full checkpoint, or --kda-caps)")
        if caps is not None and set(caps) != set(self.log_rates):
            raise ValueError("the KDA caps do not match the model's KDA layers")

    @torch.no_grad()
    def before_step(self):
        self.before = [p.detach().clone() for p in self.slow]

    @torch.no_grad()
    def after_step(self):
        for p, old in zip(self.slow, self.before):
            p.lerp_(old, 1.0 - self.mult)
        self.before = None
        if self.source == "bind" and self.caps is None:
            self.caps = {name: float(p.float().max()) + self.log_factor for name, p in self.log_rates.items()}
        for name, p in self.log_rates.items():
            p.clamp_(max=self.ceiling)
            if self.source != "off":
                p.clamp_(max=self.caps[name])
