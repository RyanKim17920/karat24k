"""Configuration of the RL and MOPD trainers.

Defaults are the values of configs/rl_joint.json. The shipped configs list every value explicitly. `--config file.json` loads a
config and `--name value` overrides one field (dicts and lists as JSON). Environment variables such as $RUN_DIR are expanded in
paths. The resolved config is written to <out_dir>/config.json.

Schedules are either a number or [start, end, steps], which moves linearly from start to end and then stays.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
from dataclasses import dataclass, field

DOMAINS = ("math", "code", "agentic", "if", "agentic_mt")
ENV_DOMAINS = ("agentic", "agentic_mt")       # multi-turn episodes, the rest is single-turn


def _d(**kw):
    return field(default_factory=lambda: dict(kw))


@dataclass
class RLConfig:
    # paths
    init_ckpt: str = ""
    model_config: str = "configs/model.json"
    out_dir: str = ""
    pools_dir: str = ""                       # <pools_dir>/<domain>/{train,panel}.jsonl
    domain_pools: dict = _d()                 # {domain: directory} overrides pools_dir/<domain>
    domains: tuple = DOMAINS
    device: str = "cuda"
    dtype: str = "float32"
    seed: int = 1234
    prompt_eos_prefix: bool = True            # documents start after an end-of-text token in training, so prompts do too

    # optimisation: one AdamW step per on-policy batch
    steps: int = 75
    groups_per_step: int = 128                # prompts per step, over all ranks
    lr: float = 3.75e-7
    warmup_steps: int = 5
    betas: tuple = (0.9, 0.99)
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    freeze_ngram: bool = True
    freeze_regex: str = "ngram_table_"         # parameters kept frozen when freeze_ngram is set (the n-gram tables)
    train_tokens_per_mb: int = 8192           # padded tokens per micro-batch

    # sampling
    temperature: float = 1.0
    max_new: dict = _d(math=4096, code=4096, agentic=1024, agentic_mt=1024, **{"if": 5632})   # per turn for the agentic domains
    agent_episode_tokens: int = 4096
    agent_max_turns: int = 8
    agentic_mt_episode_tokens: int = 6144
    agentic_mt_max_turns: int = 14
    agentic_mt_tiers: tuple = (1, 2, 3)
    agentic_mt_share: float = 0.15            # start share of agentic_mt, taken evenly from the other domains
    agentic_mt_err_resend_pen: float = 0.25   # reward penalty for resending a call whose last result was a schema error
    sample_rows: int = 256                    # rows decoded together
    cache_gb: float = 60.0                    # memory for the decoding cache, lowers the number of rows for long sequences
    max_call_samples: int = 1600              # cap on probe samples per sampling call and rank

    # group building (rl/scheduler.py)
    filter_zero_var: bool = True              # RL: train only on groups with 0 < successes < G. MOPD: keep every group
    probe_n: int = 4
    g_min: int = 8
    g_max: int = 16
    g_minority: float = 2.0                   # G is chosen so that this many minority outcomes are expected
    abandon_p: float = 0.03
    prior_a: float = 1.0
    prior_b: float = 1.0
    max_rounds: int = 1                       # probe rounds per step when every group is kept
    oversample_cap: float = 8.0
    probe_yield0: float = 0.15                # assumed share of mixed probes before 20 prompts were observed
    replay_frac: float = 0.25                 # share of groups that re-use recently useful prompts (with new samples)
    replay_buffer: int = 2048
    retire_p: float = 0.9
    refresh_decay: float = 0.5                # decay of a prompt's posterior before each new observation

    # prompt selection
    mode_flip: dict = _d()                    # {domain: share of prompts re-rendered in the other reasoning mode}
    src_weight: dict = _d()                   # {domain: {source key: draw weight}}, key = source@test_format, source@difficulty or source
    pm_beta: float = 0.5                      # weight of a new observation in a prompt's pass-rate average
    retire_allcorrect: int = 2                # all-correct observations in a row before a prompt is retired
    retire_pass: float = 0.9                  # also retire above this average after two observations
    band_lo: float = 0.1
    band_hi: float = 0.9
    w_allwrong: float = 0.1                   # draw weight below band_lo
    w_high: float = 0.05                      # draw weight above band_hi
    explore_floor: float = 0.25               # minimum draw weight of unseen prompts
    bucket_min_obs: int = 16
    pass_target: list = field(default_factory=list)   # schedule of the preferred pass rate
    target_floor: float = 0.3
    hard_floor: dict = _d()                   # {domain: schedule of the minimum share of hard sources}
    hard_src: dict = _d()
    easy_cap: dict = _d()                     # {domain: schedule of the maximum share of easy sources}
    easy_src: dict = _d()

    # hint lane (rl/hint_lane.py)
    hint: bool = True
    hint_frac: float = 0.125
    hint_rho_max: float = 0.6
    hint_rho_min: float = 0.3
    hint_rho_step: float = 0.15
    hint_math_sources: tuple = ("",)
    hint_g: int = 8
    hint_probe_items: int = 16
    hint_graduate_min: int = 1

    # domain mix (rl/domain_mix.py)
    domain_init: dict = _d(agentic=0.3, math=0.35, code=0.35)
    if_share: float = 0.2                     # start share of the if domain, taken evenly from the other domains
    reweight_every: int = 50
    reweight_momentum: float = 0.5
    share_floor: float = 0.15
    share_cap: float = 0.6
    skip_frac: float = 0.0
    skip_min_observed: int = 200
    skip_share: float = 0.05

    # rewards
    math_strict: bool = True                  # only the last \\boxed{} counts
    strip_eos: bool = True                    # remove end-of-text markers before scoring

    # tier curriculum of agentic_mt (rl/curriculum.py)
    curriculum: bool = True
    curriculum_lo: float = 0.2
    curriculum_hi: float = 0.8
    curriculum_alpha: float = 0.2
    curriculum_unlock: float = 0.5
    curriculum_min_obs: int = 64
    curriculum_out_w: float = 0.1

    # panel evaluation and stop rules (rl/monitor.py)
    eval_every: int = 25
    skip_panel0: bool = True                  # no panel evaluation before the first step
    panel_items: int = 100
    panel_n: int = 16
    pass_ks: tuple = (1, 4, 16)
    ent_smooth: int = 5
    len_alert: float = 0.75
    plateau_window: int = 100
    plateau_gain: float = 0.005
    auc_flat: float = 0.005
    brorl_g: int = 16                         # group size after a plateau (broader exploration, as in BroRL)
    val_nll_rise: float = 0.05
    val_nll_evals: int = 2
    ent_floor: float = 0.35
    loop_rate_mult: float = 2.0
    loop_rate_floor: float = 0.01
    loop_stop_abs: float = 0.3
    loop_stop_steps: int = 20
    ent_stop_abs: float = 0.15
    ent_stop_steps: int = 20
    hack_top_share: float = 0.25
    hack_min_n: int = 32
    hack_min_prompts: int = 12
    hack_steps: int = 3
    hack_nonfinite: float = 0.1
    hack_code_exit: float = 0.1
    mismatch_kl: float = 1e-3
    mismatch_steps: int = 3

    # MOPD (rl/mopd.py)
    teachers: dict = _d()                     # {domain: checkpoint}
    mopd_kl_weight: float = 1.0
    mopd_adv_clip: float = 5.0
    mopd_anchor: str = ""                     # checkpoint that a fixed share of prompts is distilled toward instead of the teacher
    mopd_anchor_frac: float = 0.0
    mopd_anchor_domains: tuple = ("",)

    # checkpoints and logs
    ckpt_every: int = 5
    log_every: int = 1
    pool_log_every: int = 1
    dump_episodes: int = 4
    ddp_param_check: bool = True

    def start_shares(self) -> dict:
        """domain_init with the if and agentic_mt shares carved out, restricted to `domains` and normalised."""
        base = {d: float(v) for d, v in self.domain_init.items()}
        total = sum(base.values()) or 1.0
        use_if = "if" in self.domains
        full = {d: (1.0 - (self.if_share if use_if else 0.0)) * v / total for d, v in base.items()}
        if use_if:
            full["if"] = self.if_share
        if "agentic_mt" in self.domains:
            full = {d: (1.0 - self.agentic_mt_share) * v for d, v in full.items()}
            full["agentic_mt"] = self.agentic_mt_share
        sub = {d: full.get(d, 0.0) for d in self.domains}
        if set(full) <= set(self.domains):
            return sub
        total = sum(sub.values())
        return {d: v / total if total > 0 else 1.0 / len(sub) for d, v in sub.items()}

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def _expand(v):
    if isinstance(v, str):
        out = os.path.expandvars(v)
        if out.startswith("$"):
            raise ValueError(f"environment variable not set in {v!r}")
        return out
    if isinstance(v, dict):
        return {k: _expand(x) for k, x in v.items()}
    return v


PATH_FIELDS = ("init_ckpt", "model_config", "out_dir", "pools_dir", "domain_pools", "teachers", "mopd_anchor")


def _coerce(name, default, v):
    if isinstance(default, bool):
        return v if isinstance(v, bool) else str(v).lower() in ("1", "true", "yes", "on")
    if isinstance(default, (dict, list)):
        v = json.loads(v) if isinstance(v, str) else v
        return dict(v) if isinstance(default, dict) else list(v)
    if isinstance(default, tuple):
        if isinstance(v, str):
            v = json.loads(v) if v.strip().startswith("[") else v.split(",")
        return tuple(type(default[0])(x) for x in v if x != "")
    if isinstance(default, int):
        return int(float(v))
    return type(default)(v)


def build_config(argv=None, **overrides) -> RLConfig:
    fields = {f.name: f for f in dataclasses.fields(RLConfig)}
    defaults = RLConfig()
    ap = argparse.ArgumentParser(description="Karat-24K RL")
    ap.add_argument("--config", default="")
    for name in fields:
        ap.add_argument(f"--{name}")
    args = vars(ap.parse_args(argv or []))
    values = {}
    path = args.pop("config")
    if path:
        with open(path) as f:
            values.update(json.load(f))
    values.pop("world", None)                 # recorded in <out_dir>/config.json for information
    values.update(overrides)
    values.update({k: v for k, v in args.items() if v is not None})
    unknown = sorted(set(values) - set(fields))
    if unknown:
        raise ValueError(f"unknown config fields: {unknown}")
    cfg = RLConfig()
    for name, v in values.items():
        setattr(cfg, name, _coerce(name, getattr(defaults, name), v))
    for name in PATH_FIELDS:
        setattr(cfg, name, _expand(getattr(cfg, name)))
    cfg.hint_math_sources = tuple(x for x in cfg.hint_math_sources if x)
    cfg.mopd_anchor_domains = tuple(x for x in cfg.mopd_anchor_domains if x)
    if not 1 <= cfg.groups_per_step <= 4096:
        raise ValueError(f"groups_per_step={cfg.groups_per_step} is outside [1, 4096]")
    return cfg
