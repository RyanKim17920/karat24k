#!/usr/bin/env python3
"""Write $SFT_FULL/MANIFEST.json from the outputs of parse.py and build.py. Run it after `build.py pack` and before build_rebalanced.py, which reads
packing.src_names, packing.main_windows, sources.<name>.block and the block shares. The shares are rounded to two decimals, and build_rebalanced.py
computes its token budgets from the rounded values, so the rounding is part of the recipe.
Usage: SFT_RECS=<dir> SFT_WORK=<dir> SFT_FULL=<dir> TOKJ=<json> manifest.py"""
import collections
import json

import numpy as np

import build as BL
import chat_records as K
from settings import VOCAB


def row_stats(counts):
    """counts of parse.py, split into the identity scrub and the row filters"""
    scrub = {k: v for k, v in counts.items() if k.startswith(("sys_rewritten", "drop_identity", "drop_persona", "kept_persona"))}
    filters = {k: v for k, v in counts.items() if k.startswith(("drop_rl", "drop_partition", "drop_midtrain", "drop_len", "drop_format", "drop_special"))}
    return dict(parse_rows=counts.get("rows"), parse_kept=counts.get("kept"), identity_scrub=scrub, row_filters=filters)


def main():
    PJ = json.load(open(f"{BL.BD}/pack.json")); PL = json.load(open(f"{BL.BD}/plan.json")); D = np.load(f"{BL.OUT}/train_docs.npy"); names = PJ["src_names"]
    lens = D["len"].astype(np.int64); n = len(names)
    tok = [int(lens[D["src"] == i].sum()) for i in range(n)]; on = [int(lens[(D["src"] == i) & (D["mode"] == 1)].sum()) for i in range(n)]
    docs = np.bincount(D["src"], minlength=n).tolist(); T = sum(tok); src = {}; blk = collections.Counter()
    for i, name in enumerate(names):
        st = json.load(open(f"{BL.RECS}/{name}/stats.json")); block, budget, policy = BL.CFG[name][:3]; blk[block] += tok[i]
        src[name] = dict(block=block, train_tokens=tok[i], pct=round(100 * tok[i] / T, 3), docs=docs[i], on_token_frac=round(on[i] / max(1, tok[i]), 3),
                         repo=st["repo"], generator=st["gen"], era=st["era"], license=st["lic"], budget=budget, policy=policy,
                         selection=PL["stats"][name], **row_stats(st["counts"]))
    M = dict(name="sft_full", vocab=VOCAB, ids=dict(eos=K.EOS, pad=K.PAD, system=K.SYS, user=K.USR, assistant=K.AST, think=K.TH, end_think=K.ETH),
             seq_len=BL.WIN, packing=PJ, train_tokens_real=T, blocks={k: dict(tokens=v, pct=round(100 * v / T, 2)) for k, v in blk.most_common()},
             sources=src, flag_omit_prob=PL["flag_omit_prob"])
    json.dump(M, open(f"{BL.OUT}/MANIFEST.json", "w"), indent=1); print(json.dumps(M["blocks"], indent=1))


if __name__ == "__main__":
    main()
