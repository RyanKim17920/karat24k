"""Validation loss and the gate that stops a run when it gets worse."""

import os

import numpy as np
import torch
import torch.distributed as dist

from karat.checkpoint import swapped
from karat.data import document_ids


def spread_windows(path, tokens, seq_len, rank=0, world=1):
    """This rank's share of `tokens // seq_len` windows spaced evenly over a token file, as int64 [n, seq_len + 1]."""
    data = np.memmap(path, dtype="<u2", mode="r")
    available = (len(data) - 1) // seq_len
    if available < 1:
        raise ValueError(f"{path} is shorter than one validation window")
    count = max(1, min(tokens // seq_len, available))
    index = sorted(set(np.linspace(0, available - 1, count).round().astype(np.int64).tolist()))[rank::world]
    rows = [data[i * seq_len:(i + 1) * seq_len + 1] for i in index]
    return torch.from_numpy(np.stack(rows).astype(np.int64) if rows else np.zeros((0, seq_len + 1), np.int64))


class Validator:
    """Mean NLL per token on fixed windows, for the raw weights and the EMA."""

    def __init__(self, cfg, data_dir, rank, world, device):
        self.windows = spread_windows(os.path.join(data_dir, cfg["file"]), cfg["tokens"], cfg["seq_len"], rank, world)
        self.batch_size, self.world, self.device = cfg["batch_size"], world, device

    @torch.no_grad()
    def _nll(self, model, forward):
        total = torch.zeros(2, dtype=torch.float64, device=self.device)
        for i in range(0, len(self.windows), self.batch_size):
            window = self.windows[i:i + self.batch_size].to(self.device)
            inputs, targets = window[:, :-1], window[:, 1:]
            total[0] += forward(model, inputs, targets, document_ids(inputs)).double() * targets.numel()
            total[1] += targets.numel()
        if self.world > 1:
            dist.all_reduce(total)
        return (total[0] / total[1]).item()

    def __call__(self, model, ema, forward):
        """{"raw": ..., "ema": ... or None}. `forward(model, inputs, targets, doc_ids)` returns the mean NLL."""
        was_training = model.training
        model.eval()
        try:
            raw = self._nll(model, forward)
            if ema is None:
                return {"raw": raw, "ema": None}
            with swapped(model.parameters(), ema):
                return {"raw": raw, "ema": self._nll(model, forward)}
        finally:
            model.train(was_training)


class Gate:
    """Decides when a run has gone wrong. Both checks return a message when the run should stop, else None.

    Validation, `consecutive` rows in a row above reference + margin:
        running_min   raw loss against the lowest raw loss so far
        switch_ema    EMA loss against its value at the first row of the stage
        fixed_raw     raw loss against its value at the first row of the stage
    Gradient norm: more than grad_norm_rate of the last grad_norm_window steps above grad_norm_limit.
    """

    def __init__(self, cfg):
        if cfg["mode"] not in ("running_min", "switch_ema", "fixed_raw"):
            raise ValueError(f"unknown gate mode {cfg['mode']}")
        self.cfg, self.reference, self.hits, self.norms = cfg, None, 0, []

    def state_dict(self):
        return {"reference": self.reference, "hits": self.hits, "norms": list(self.norms)}

    def load_state_dict(self, state):
        self.reference, self.hits, self.norms = state["reference"], state["hits"], list(state["norms"])

    def validation(self, step, losses):
        if step < self.cfg["first_step"]:
            return None
        value = losses["raw"]
        if self.cfg["mode"] == "switch_ema" and losses["ema"] is not None:
            value = losses["ema"]
        if self.reference is None:
            self.reference = value
            return None
        reference = self.reference
        # written as "not <=" so that a NaN loss counts as a hit
        self.hits = self.hits + 1 if not value <= reference + self.cfg["margin"] else 0
        if self.cfg["mode"] == "running_min":
            self.reference = min(reference, value)
        if self.hits < self.cfg["consecutive"]:
            return None
        return f"validation loss {value:.4f} above {reference:.4f} + {self.cfg['margin']:g} on {self.hits} consecutive rows"

    def grad_norm(self, step, norm):
        if step < self.cfg["first_step"]:
            return None
        self.norms = (self.norms + [int(norm > self.cfg["grad_norm_limit"])])[-self.cfg["grad_norm_window"]:]
        if len(self.norms) < self.cfg["grad_norm_window"]:
            return None
        rate = sum(self.norms) / len(self.norms)
        if rate <= self.cfg["grad_norm_rate"]:
            return None
        return f"gradient norm above {self.cfg['grad_norm_limit']:g} on {rate:.1%} of the last {len(self.norms)} steps"
