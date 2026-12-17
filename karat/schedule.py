"""Stage configs and everything that is a pure function of the step: learning rate, context segment, copy-head ramp."""

import math
import tomllib
from bisect import bisect_right
from dataclasses import dataclass
from itertools import accumulate

REQUIRED = ("name", "seed", "tokens_per_step", "micro_tokens", "loop", "copy_ramp_steps", "segments", "data", "optimizer",
            "schedule", "ema", "guards", "validation", "gate", "checkpoint")


def load_stage(path):
    """Read a stage config (configs/*.toml) and check the parts that would otherwise fail late."""
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    missing = [key for key in REQUIRED if key not in cfg]
    if missing:
        raise ValueError(f"{path}: missing {', '.join(missing)}")
    for seg in cfg["segments"]:
        if cfg["tokens_per_step"] % seg["seq_len"]:
            raise ValueError(f"{path}: tokens_per_step is not a multiple of seq_len {seg['seq_len']}")
        if seg["steps"] < 1:
            raise ValueError(f"{path}: every segment needs at least one step")
        if seg["ssmax_pos"] not in ("row", "doc"):
            raise ValueError(f"{path}: ssmax_pos must be row or doc")
    if cfg["ema"]["mode"] not in ("off", "fresh", "continue"):
        raise ValueError(f"{path}: ema.mode must be off, fresh or continue")
    return cfg


def total_steps(cfg):
    return sum(seg["steps"] for seg in cfg["segments"])


def decay_factor(p, shape):
    """1 at p = 0, 0 at p = 1."""
    if shape == "linear":
        return 1 - p
    if shape == "1-sqrt":
        return 1 - math.sqrt(p)
    raise ValueError(f"unknown decay_shape {shape}")


def learning_rate(step, peak, steps, sched):
    """Learning rate of a 0-indexed step: linear warmup, constant, then decay from `peak` to `end_factor * peak`.

    The decay ends one step after the last one, unless `end_on_last_step` is set, in which case the last step runs at the end value.
    """
    if step < sched["warmup_steps"]:
        return peak * (step + 1) / sched["warmup_steps"]
    start = sched["decay_start_step"]
    if step < start:
        return peak
    end = steps - 1 if sched["end_on_last_step"] else steps
    factor = decay_factor((step - start) / max(1, end - start), sched["decay_shape"])
    return peak * (sched["end_factor"] + (1 - sched["end_factor"]) * factor)


def copy_ramp(step, ramp_steps):
    """Multiplier of the copy probability and of the copy head's sink weight, 1 once `ramp_steps` have passed (or when it is 0)."""
    return min(1.0, (step + 1) / max(1.0, ramp_steps)) if ramp_steps > 0 else 1.0


@dataclass(frozen=True)
class Position:
    segment: int       # index into cfg["segments"]
    local_step: int    # step inside that segment


class SegmentMap:
    """Maps a step to its context segment. Segments run one after the other without mixing."""

    def __init__(self, segments):
        self.ends = list(accumulate(seg["steps"] for seg in segments))

    def __call__(self, step):
        if not 0 <= step < self.ends[-1]:
            raise IndexError(step)
        i = bisect_right(self.ends, step)
        return Position(i, step - (self.ends[i - 1] if i else 0))
