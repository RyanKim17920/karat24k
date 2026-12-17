"""Saving, resuming and the exponential moving average (EMA) of the weights.

Files of a stage, all under RUN_DIR/<stage>/:
    rolling.pt                         full state, overwritten during training, removed at the end
    final_full.pt                      full state after the last step, the input of the next stage
    final_raw.pt, final_ema.pt         weights only, bfloat16
    keep/step_<N>/{raw,ema,full}.pt    periodic copies

A full state is a dict with `model`, `opt`, `ema` (list in named_parameters() order, or None), `step` and, in files written by train.py,
`run`, `caps` and `gate`. The released state_full.pt files have the first four, which is all that the next stage needs.
"""

import json
import os

import torch
import torch.distributed as dist

from karat.optim import LOOP_PREFIX


def read(path, map_location="cpu"):
    """torch.load that never runs code from the file."""
    return torch.load(path, map_location=map_location, weights_only=True, mmap=map_location == "cpu")


def write(obj, path):
    """Save atomically: a killed process never leaves a partial file under the final name."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_weights(model, path):
    """Load a weights-only or full checkpoint strictly. bfloat16 tensors are converted to the dtype of the model."""
    if str(path).endswith(".safetensors"):
        from safetensors.torch import load_file
        state = load_file(path)
    else:
        state = read(path)
        if isinstance(state.get("model"), dict):
            state = state["model"]
    state = {name.removeprefix("module.").removeprefix("_orig_mod."): t for name, t in state.items()}
    model.load_state_dict(state, strict=True)


def weights(model, ema=None):
    """The model state dict in bfloat16 on the CPU, with the EMA in place of the parameters when it is given."""
    swap = {} if ema is None else {id(p): e for p, e in zip(model.parameters(), ema)}
    out = {}
    for name, t in model.state_dict(keep_vars=True).items():
        t = swap.get(id(t), t).detach()
        out[name] = (t.to(torch.bfloat16) if t.is_floating_point() else t).cpu()
    return out


def full_state(model, opt, ema, step, run, caps, gate):
    return {"model": model.state_dict(), "opt": opt.state_dict(), "ema": ema, "step": step, "run": run, "caps": caps, "gate": gate}


def load_rolling(path, rank, world):
    """rolling.pt, or None. If some nodes cannot see the file, rank 0 sends its copy."""
    have = os.path.exists(path)
    if world == 1:
        return read(path) if have else None
    flags = [None] * world
    dist.all_gather_object(flags, have)
    if not any(flags):
        return None
    if all(flags):
        return read(path)
    if not flags[0]:
        raise SystemExit(f"{path} exists on some nodes but not on rank 0. Copy it to every node or delete it.")
    box = [read(path) if rank == 0 else None]
    dist.broadcast_object_list(box, src=0)
    return box[0]


def restore(model, opt, state, device):
    """Load a full state of the same stage. Returns the EMA."""
    model.load_state_dict(state["model"], strict=True)
    opt.load_state_dict(state["opt"])
    return None if state["ema"] is None else [e.to(device, torch.float32) for e in state["ema"]]


def start_from(model, opt, state, ema_mode, device):
    """Start a stage from the final full state of the previous one. Returns the EMA (None unless ema_mode is "continue").

    When the loop is new, its parameters keep their init, its optimizer starts empty, and the EMA starts at the init.
    """
    names = [name for name, _ in model.named_parameters()]
    loop = {name for name in model.state_dict() if name.startswith(LOOP_PREFIX)}
    adds_loop = bool(loop) and not any(name.startswith(LOOP_PREFIX) for name in state["model"])
    missing, unexpected = model.load_state_dict(state["model"], strict=False)
    if unexpected or set(missing) != (loop if adds_loop else set()):
        raise ValueError(f"checkpoint does not match the model: missing {sorted(missing)[:5]}, unexpected {sorted(unexpected)[:5]}")
    opt.load_state_dict(state["opt"], allow_fresh_loop=adds_loop)
    if ema_mode != "continue":
        return None
    if state["ema"] is None:
        raise ValueError("this stage continues the EMA, but the checkpoint has none")
    saved = iter(state["ema"])
    ema = [p.detach().float().clone() if adds_loop and name.startswith(LOOP_PREFIX) else next(saved).to(device, torch.float32)
           for name, p in zip(names, model.parameters())]
    if next(saved, None) is not None or any(e.shape != p.shape for e, p in zip(ema, model.parameters())):
        raise ValueError("the EMA in the checkpoint does not match the model")
    return ema


def read_caps(state, path=None):
    """KDA caps from a JSON file ({"caps": {name: value}}) or from a full state. None when neither has them."""
    if path:
        with open(path) as f:
            return json.load(f)["caps"]
    return state.get("caps")


@torch.no_grad()
def update_ema(ema, params, beta):
    """ema <- beta ema + (1 - beta) params. A missing EMA starts as a copy of the current weights."""
    current = [p.detach().float() for p in params]
    if ema is None:
        return [p.clone() for p in current]
    torch._foreach_lerp_(ema, current, 1 - beta)
    return ema


class swapped:
    """Context manager that runs its body with the EMA weights in the model."""

    def __init__(self, params, ema):
        self.params, self.ema = list(params), ema

    @torch.no_grad()
    def __enter__(self):
        self.raw = [p.detach().clone() for p in self.params]
        for p, e in zip(self.params, self.ema):
            p.copy_(e)

    @torch.no_grad()
    def __exit__(self, *exc):
        for p, r in zip(self.params, self.raw):
            p.copy_(r)
        self.raw = None
