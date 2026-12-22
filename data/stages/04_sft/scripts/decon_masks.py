#!/usr/bin/env python3
"""Unpack the stored decontamination masks: decon_masks.py <decon_keep_masks.npz> <out dir> <source> ...
Writes <out dir>/<source>/keep.npy (first pass) and keep_x.npy (second pass, code and agentic benchmarks), bool, one entry per parsed record
in file order. Sources without a mask (karat_identity) are skipped. README.md describes the rules behind the masks."""
import os
import sys

import numpy as np

npz, out, sources = sys.argv[1], sys.argv[2], sys.argv[3:]
Z = np.load(npz, allow_pickle=False); n = 0
for s in sources:
    for key, name in (("keep", "keep"), ("keepx", "keep_x")):
        if f"{s}__{key}" not in Z.files: continue
        os.makedirs(f"{out}/{s}", exist_ok=True); n += 1
        np.save(f"{out}/{s}/{name}.npy", np.unpackbits(Z[f"{s}__{key}"])[:int(Z[f"{s}__{key}_n"])].astype(bool))
print("unpacked", n, "masks ->", out)
