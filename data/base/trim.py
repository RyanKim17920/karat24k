#!/usr/bin/env python
"""Cut the bucketed per-source outputs of prep_hq.py to the target mix shares (pretrain, midtrain).

Every bucket of a source is cut at the same token fraction keep/total (at a doc boundary), so the kept docs stay spread over all
buckets (mix.py then gives every prefix of train.bin the target shares). For the hq_pretrain web block the NEXT slice of each bucket
(docs NOT in hq_pretrain, same sources) becomes midtrain/_src/replay_<source>/ = the midtrain "web replay" (fresh docs, same
distribution; disjoint from hq_pretrain). The rest is truncated away.
Idempotent: a source whose stats.json already has "trim" is skipped.  Usage: python trim.py hq|midtrain
"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../common"))
from settings import GOLDEN_DATA, GPT2_EOS as EOS, recipe
import numpy as np

G = f"{GOLDEN_DATA}/base_build"; HQ = f"{G}/hq_pretrain"; MT = f"{G}/midtrain"
RECIPE = recipe(os.path.dirname(os.path.abspath(__file__)))
# pretrain (~16.4B): web block 54% (fwedu4 + dclm + finepdfs ~10% + stackv2 code ~5%), FinePhrase 24%, SYNTH 10%, FineMath 10%, Cosmo ~2.5%
PLAN_HQ = [(s, x["keep"], x["midtrain_replay"]) for s, x in RECIPE["trim_pretrain"].items()]
# midtrain (~5B): replay 25% (1.25B, above) + 3.75B. ("fill", n, [srcs]) = what is left of the total n after srcs, which are cut first
PLAN_MT = [(s, ("fill", x["total"], x["minus"]) if isinstance(x, dict) else x) for s, x in RECIPE["trim_midtrain"].items()]


def cut_source(root, s, keep_t, tail_t=0, tail_dir=None):
    sp = f"{root}/{s}/stats.json"; st = json.load(open(sp))
    if "trim" in st: print(s, "already trimmed", st["trim"], flush=True); return st["train_tokens"]
    K = st["buckets"]; paths = [f"{root}/_src/{s}/b{k:03d}.bin" for k in range(K)]
    tot = sum(os.path.getsize(p) // 2 for p in paths)
    assert tot == st["train_tokens"], f"{s}: bucket tokens {tot} != stats {st['train_tokens']}"
    keep_t = min(int(keep_t), tot); tail_t = min(int(tail_t), tot - keep_t); kept = tail = 0
    if tail_t: os.makedirs(f"{tail_dir}/_src/replay_{s}", exist_ok=True); os.makedirs(f"{tail_dir}/replay_{s}", exist_ok=True)
    for k, p in enumerate(paths):
        a = np.fromfile(p, dtype=np.uint16); n = len(a); ends = np.flatnonzero(a == EOS) + 1

        def cut_at(x):   # first doc end >= x tokens (x <= 0 -> 0)
            if x <= 0 or len(ends) == 0: return 0
            return int(ends[min(np.searchsorted(ends, x), len(ends) - 1)])
        c1 = cut_at(round(n * keep_t / tot)); c2 = cut_at(c1 + round(n * tail_t / tot)) if tail_t else c1
        if tail_t: a[c1:c2].tofile(f"{tail_dir}/_src/replay_{s}/b{k:03d}.bin")
        del a
        os.truncate(p, c1 * 2); kept += c1; tail += c2 - c1
    st["trim"] = dict(before=tot, kept=kept, target=keep_t, replay_to_midtrain=tail)
    st["train_tokens"] = kept; st["budget_met"] = kept >= 0.98 * keep_t
    json.dump(st, open(sp + ".tmp", "w"), indent=1); os.replace(sp + ".tmp", sp)
    if tail_t:
        json.dump(dict(source=f"replay_{s}", repo=st["repo"], licence=st["licence"], buckets=K, train_tokens=tail, docs_dropped_filter=0,
                       note=f"midtrain web replay: {s} docs of the same sources/filters as hq_pretrain/{s}, disjoint from it", files=st["files"],
                       budget_met=True), open(f"{tail_dir}/replay_{s}/stats.json", "w"), indent=1)
    print(f"{root.rsplit('/',1)[-1]}/{s}: {tot/1e9:.3f}B -> kept {kept/1e9:.3f}B (target {keep_t/1e9:.3f}){f', replay {tail/1e9:.3f}B' if tail_t else ''}", flush=True)
    return kept


def main():
    which = sys.argv[1]
    if which == "hq":
        for s, keep, tail in PLAN_HQ: cut_source(HQ, s, keep, tail, MT)
    else:
        got = {}
        for s, tgt in PLAN_MT:
            if isinstance(tgt, tuple): tgt = max(0, tgt[1] - sum(got[x] for x in tgt[2]))
            got[s] = cut_source(MT, s, tgt)


if __name__ == "__main__":
    main()
