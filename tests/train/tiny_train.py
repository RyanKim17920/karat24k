"""A small Karat model, small token files and short stage configs, so that the training code can be tested on a CPU."""

import copy
import json
import os
import pathlib

import numpy as np

from karat import schedule
from karat.data import DOC_END

ROOT = pathlib.Path(__file__).resolve().parents[2]
STAGES = ("pretrain", "midtrain1", "midtrain2_s1", "midtrain2_s2", "sft")
MODEL = dict(dim=32, mlp_widths=[48, 40, 48, 40, 48, 40], softmax_layers=[2, 4], heads=2, head_dim=16, rope_dims=8, kda_heads=1,
             kda_head_dim=32, value_embed_dim=8, value_embed_layers=[1, 2, 4], ngram_heads=2, ngram_head_dim=4, ngram_rows=512,
             ngram_decoder_dim=16, copy_dim=8, read_rank=4, read_groups=2, read_chunks=[[1, 2], [3, 6]], loop_first=2, loop_last=3)
TOKENS_PER_STEP = 512


def stage(name):
    """The shipped config of a stage."""
    return schedule.load_stage(ROOT / "configs" / f"{name}.toml")


def short_stage(name):
    """The shipped config with tiny contexts, files and intervals. Everything else (optimizer, guards, EMA mode, gate mode) is kept."""
    cfg = copy.deepcopy(stage(name))
    lengths, steps = {"pretrain": ([64], [8]), "midtrain1": ([128], [8]), "midtrain2_s1": ([64, 128], [3, 5]),
                      "midtrain2_s2": ([64, 128, 256], [2, 2, 2]), "sft": ([128], [6])}[name]
    cfg.update(tokens_per_step=TOKENS_PER_STEP, micro_tokens=128)
    for seg, length, count in zip(cfg["segments"], lengths, steps):
        seg.update(seq_len=length, steps=count)
    if name == "pretrain":
        cfg["copy_ramp_steps"] = 4
        cfg["schedule"].update(warmup_steps=3, decay_start_step=8)
    if name == "sft":
        cfg["schedule"]["decay_start_step"] = 4
    cfg["validation"].update(tokens=256, seq_len=64, batch_size=2, every_steps=3)
    cfg["gate"]["margin"] = 100.0
    cfg["gate"]["grad_norm_limit"] = 1e9
    cfg["checkpoint"].update(keep_every_steps=4, log_every_steps=1)
    return cfg


def to_toml(cfg):
    """Enough of TOML for the stage configs. JSON literals of strings, numbers, booleans and flat lists are valid TOML."""
    lines = [f"{k} = {json.dumps(v)}" for k, v in cfg.items() if not isinstance(v, dict) and k != "segments"]
    for seg in cfg["segments"]:
        lines += ["[[segments]]"] + [f"{k} = {json.dumps(v)}" for k, v in seg.items()]
    for k, v in cfg.items():
        if isinstance(v, dict):
            lines += [f"[{k}]"] + [f"{a} = {json.dumps(b)}" for a, b in v.items()]
    return "\n".join(lines) + "\n"


def write_tokens(path, count, rng):
    """Repetitive text with document separators, so that a short run has something to learn."""
    tokens = (np.cumsum(rng.integers(0, 3, count)) % 50 + 100).astype("<u2")
    tokens[rng.random(count) < 0.02] = DOC_END
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tokens.tofile(path)


def workspace(folder):
    """Write the data, the model config and the stage configs below `folder`. Returns {stage: config path}."""
    rng, configs = np.random.default_rng(0), {}
    write_tokens(folder / "data" / "pretrain" / "val.bin", 64 * 8 + 1, rng)
    for name in STAGES:
        cfg = short_stage(name)
        for seg in cfg["segments"]:
            count = (seg["steps"] + 1) * TOKENS_PER_STEP + 2
            write_tokens(folder / "data" / seg["file"], count, rng)
            if "mask_file" in seg:
                (rng.random(count) < 0.4).astype(np.uint8).tofile(folder / "data" / seg["mask_file"])
        configs[name] = folder / f"{name}.toml"
        configs[name].write_text(to_toml(cfg))
    (folder / "model.json").write_text(json.dumps(MODEL))
    return configs


def arguments(folder, config, runs, *extra):
    return [str(config), "--data-dir", str(folder / "data"), "--run-dir", str(runs), "--model-config", str(folder / "model.json"), *extra]


def log(runs, name):
    """The rows of log.jsonl."""
    return [json.loads(line) for line in (runs / name / "log.jsonl").read_text().splitlines()]
