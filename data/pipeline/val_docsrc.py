#!/usr/bin/env python
"""Write <out>/val_docsrc.npy (uint8 source id per val.bin doc, same id space as train_docsrc.npy = mix.json src_names, extended by mix.json
val_src_names for val-only sources) for final_build/{pretrain,midtrain}. val.bin is NOT changed.
Recovery is exact: extended_build <stage>/val.bin = base build <stage>/val.bin (= the per-source val.bin files base_build/hq_pretrain|midtrain/<src>/val.bin
concatenated in mix.json source order; checked byte-identical) + the fiction val docs; the 32k val.bin keeps that doc order (assemble.py)."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
O = f"{GOLDEN_DATA}/final_build"
CFG = {"pretrain": ("hq_pretrain", "fiction", {}),
       "midtrain": ("midtrain", "fiction_mt", {"tinymath": "d_tinymath", "cranemath": "d_cranemath", "rcqa": "d_rcqa", "flan": "d_flan", "omr_mt": "omr4k"})}
for st, (base, fic, ren) in CFG.items():
    X = json.load(open(f"{O}/{st}/mix.json")); names = list(X["src_names"]); srcs = json.load(open(f"{G}/{base}/mix.json"))["sources"]
    parts = [(s, f"{G}/{base}/{s}/val.bin") for s in srcs if os.path.exists(f"{G}/{base}/{s}/val.bin")]
    cat = np.concatenate([np.fromfile(p, dtype=np.uint16) for _, p in parts]); gv = np.fromfile(f"{EXT_BUILD}/{st}/val.bin", dtype=np.uint16)
    assert np.array_equal(cat, gv[:len(cat)]), st
    lab = []
    for s, p in parts: lab += [s] * int((np.fromfile(p, dtype=np.uint16) == EOS).sum())
    lab += [fic] * int((gv[len(cat):] == EOS).sum())
    vn = list(names); ids = []
    for s in lab:
        n = ren.get(s, s)
        if n not in vn: vn.append(n)
        ids.append(vn.index(n))
    val32 = np.fromfile(f"{O}/{st}/val.bin", dtype=np.uint16); ndoc = int((val32 == X["eos_id"]).sum())
    assert ndoc == len(ids) == int((gv == EOS).sum()), (st, ndoc, len(ids))
    np.save(f"{O}/{st}/val_docsrc.npy", np.array(ids, np.uint8))
    X["val_src_names"] = vn
    X["val_docsrc_note"] = "val_docsrc.npy: uint8 per val.bin doc, index into val_src_names (= src_names + val-only sources)"
    jdump(X, f"{O}/{st}/mix.json")
    from collections import Counter
    c = Counter(vn[i] for i in ids); status(f"val_docsrc {st}: {len(ids):,} docs {dict(c)}"); print(st, dict(c))
