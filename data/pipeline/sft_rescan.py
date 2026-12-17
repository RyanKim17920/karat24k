#!/usr/bin/env python
"""Residual check of the filtered SFT set: write the GPT-2 extended_build/sft train.bin minus contam/sft_decon/remove.npz docs to
gpt2/sft_residual/train.bin, run the same decontam (bench_math) as a dry run -> contam/sft_residual/decide_dry.json (would-remove must be 0), delete the copy."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
os.environ["BENCH"] = f"{POOL_BUILD}/contam/bench_math.pkl"
s, e = doc_bounds(f"{EXT_BUILD}/sft/train.bin"); a = mm(f"{EXT_BUILD}/sft/train.bin"); rd = np.load(f"{POOL_BUILD}/contam/sft_decon/remove.npz")["doc"]
keep = np.ones(len(s), bool); keep[rd] = False; ks = np.flatnonzero(keep); od = f"{POOL_BUILD}/gpt2/sft_residual"; os.makedirs(od, exist_ok=True); p = f"{od}/train.bin"
with open(p, "wb") as f:
    for i in range(0, len(ks), 200000):
        b = ks[i:i + 200000]; f.write(np.asarray(a[np.concatenate([np.arange(s[d], e[d]) for d in b])]).tobytes())
import decon_rules
decon_rules.scan("sft_residual", p, workers("DEFAULT_WORKERS_SCAN") - 2); decon_rules.decide("sft_residual", p, dry=True)
D = json.load(open(f"{POOL_BUILD}/contam/sft_residual/decide_dry.json")); os.remove(p)
try: os.remove(f"{POOL_BUILD}/contam/sft_residual/hits.npz")
except OSError: pass
status(f"sft residual rescan: docs {D['docs']:,} would-remove {D['removed_docs']} {D['removed_by_rule']}")
