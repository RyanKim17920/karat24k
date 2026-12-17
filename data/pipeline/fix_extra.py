#!/usr/bin/env python
"""Map docs removed by `decon.py final <outdir> <stage>_sel` (output-doc order of the assembled selection) back to pool doc ids and ADD them to
contam/<stage>_extra.npz {pool name: doc ids}; select_mix.py then excludes them and refills from the same source. Needed because selection-time
additions (midtrain web replay from the pretrain pool) were decontaminated under pretrain rules/item-dirtiness only.
Usage: python fix_extra.py <stage> [name of the decon.py final pass, default <stage>_sel]"""
import collections, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
st = sys.argv[1]; sel = sys.argv[2] if len(sys.argv) > 2 else f"{st}_sel"; P = np.load(f"{POOL_BUILD}/plans/{st}.npz"); PJ = json.load(open(f"{POOL_BUILD}/plans/{st}.json"))
rd = np.load(f"{POOL_BUILD}/contam/{sel}/remove.npz")["doc"]; xp = f"{POOL_BUILD}/contam/{st}_extra.npz"
have = dict(np.load(xp)) if os.path.exists(xp) else {}; new = {}
for i, pool in enumerate(PJ["streams"]):
    d = P["doc"][rd][P["stream"][rd] == i]; new[pool] = np.unique(np.concatenate([have.get(pool, np.zeros(0, np.int64)), d]))
np.savez(xp, **new)
by = collections.Counter(PJ["src_names"][s] for s in P["src"][rd]); lab = collections.Counter()
for l in open(f"{POOL_BUILD}/contam/{sel}/removed.jsonl"): x = json.loads(l); lab[(PJ["src_names"][P["src"][x["doc"]]], x["rule"] + ":" + x["source_guess"], x["benchmark"])] += 1
J = dict(stage=st, removed_docs=int(len(rd)), removed_tokens=int(P["ntok"][rd].sum()), by_source=dict(by), by_source_rule_benchmark={" | ".join(k): v for k, v in lab.items()},
         extra_total={k: int(len(v)) for k, v in new.items()})
jdump(J, f"{POOL_BUILD}/contam/{sel}_extra.json"); status(f"fix_extra {st}: {len(rd)} selection docs removed by final decon, by source {dict(by)}")
print(json.dumps(J, indent=1))
