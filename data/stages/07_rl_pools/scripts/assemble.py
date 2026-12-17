#!/usr/bin/env python3
"""Last step: write the released pools $RL_OUT/<domain>/{train,panel}.jsonl.
  1. copy the first pools without the items listed in removed_ids.json (overlap with the SFT data, the midtrain-2 data or evaluation sets, see README.md)
  2. append the backfill to the train files of math, code and agentic. The panels and the IF pool have no backfill.
Lines are copied unchanged and keep their order. At the end the keys of all prompts must equal data/common/rl_ukeys.npy."""
import json, os, sys
import numpy as np
from backfill import ORDER as BACKFILL
from common import DOMAINS, FINAL, FIRST, OUT, STAGE_DIR, UKEYS_FIRST, UKEYS_RELEASE, jl_read


def lines(path):
    with open(path, "rb") as f: yield from f


def main():
    removed = set(json.load(open(f"{STAGE_DIR}/removed_ids.json"))["removed_ids"]); dropped = 0
    for dom in DOMAINS:
        os.makedirs(f"{OUT}/{dom}", exist_ok=True)
        for split in ("train", "panel"):
            path = f"{OUT}/{dom}/{split}.jsonl"; n = 0
            with open(path + ".tmp", "wb") as out:
                for line in lines(f"{FIRST}/{dom}/{split}.jsonl"):
                    if json.loads(line)["id"] in removed: dropped += 1
                    else: out.write(line); n += 1
                if split == "train" and dom in BACKFILL:
                    for line in lines(f"{FINAL}/{dom}.jsonl"): out.write(line); n += 1
            os.replace(path + ".tmp", path); print(dom, split, n, flush=True)
    if dropped != len(removed): sys.exit(f"{dropped} items removed, but the list has {len(removed)}")

    # the key file also holds the prompts of removed items, so no training corpus uses them
    keys = set(np.load(UKEYS_FIRST).tolist())
    for dom in BACKFILL:
        for it in jl_read(f"{FINAL}/{dom}.jsonl"): keys.add(it["ukey"]); keys.update(it["meta"]["alt_ukeys"])
    if keys != set(np.load(UKEYS_RELEASE).tolist()): sys.exit("the prompt keys differ from data/common/rl_ukeys.npy")


if __name__ == "__main__":
    main()
