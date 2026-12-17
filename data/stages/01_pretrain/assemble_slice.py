#!/usr/bin/env python
"""Re-run the final assembly (data/pipeline/assemble.py, unchanged code) on a slice of a plan and compare bytes with the released file.

  python assemble_slice.py <stage: pretrain_release|midtrain_release> <tokenizer.json> <reference outdir with train.bin/val.bin> <workdir>
        [--docs N (first N plan docs; 0 = all = full re-assembly)] [--val] [--nproc 16]
Reads the plan plans/<stage>.npz + .json and the merged pools under $POOL_ROOT (default $GOLDEN_DATA/pool_build), the GPT-2 val bins named in
the plan json (found under $GOLDEN_DATA by their extended_build/ suffix), and writes <workdir>/train_head.bin (+ val.bin with --val).
Prints JSON: tokens written, sha256, and whether they equal the same-length prefix of <reference>/train.bin (resp. the whole val.bin)."""
import argparse, hashlib, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, f"{REPO}/data/pipeline")
import numpy as np
import assemble as A
from common import POOL_BUILD, POOLS, GOLDEN_DATA, doc_bounds

ap = argparse.ArgumentParser(); ap.add_argument("stage"); ap.add_argument("tokenizer"); ap.add_argument("ref"); ap.add_argument("work")
ap.add_argument("--docs", type=int, default=200000); ap.add_argument("--val", action="store_true"); ap.add_argument("--nproc", type=int, default=16)
a = ap.parse_args(); os.makedirs(a.work, exist_ok=True)
P = np.load(f"{POOL_BUILD}/plans/{a.stage}.npz"); PJ = json.load(open(f"{POOL_BUILD}/plans/{a.stage}.json"))
if a.stage.startswith("midtrain"):   # == assemble.py --special-map fim (as run for the release midtrain)
    for k, v in A.FIM_MAP.items(): A._SMAP[k] = v
    A._SMAP_SRC.update(i for i, n in enumerate(PJ["src_names"]) if "fim" in n)
pools = [f"{POOLS}/{s}/pool.bin" for s in PJ["streams"]]; starts = [np.load(f"{POOLS}/{s}/index.npz")["start"] for s in PJ["streams"]]
n = len(P["doc"]) if a.docs <= 0 else min(a.docs, len(P["doc"]))
st, dc, nt, sr = P["stream"][:n], P["doc"][:n], P["ntok"][:n], P["src"][:n]
beg = np.zeros(n, np.int64)
for i in range(len(pools)): beg[st == i] = starts[i][dc[st == i]]
R = dict(stage=a.stage, plan_docs_total=int(len(P["doc"])), docs=int(n), gpt2_tokens=int(nt.sum()))


def cmp(path, ref, whole, step=1 << 27):   # chunked: the full pretrain file is 77 GB
    x = np.memmap(path, np.uint16, mode="r"); r = np.memmap(ref, np.uint16, mode="r"); h = hashlib.sha256()
    eq = len(x) <= len(r) and (not whole or len(x) == len(r))
    for i in range(0, len(x), step):
        rb = np.asarray(r[i:min(i + step, len(x))]); h.update(rb.tobytes())
        if eq and not np.array_equal(np.asarray(x[i:i + step]), rb): eq = False
    return dict(tokens=int(len(x)), ref_tokens=int(len(r)), equal=bool(eq), ref_prefix_sha256=h.hexdigest())


tr, L = A.write((st, beg, nt, sr), f"{a.work}/train_head.bin", a.nproc, a.tokenizer, "<|endoftext|>", pools, "train")
R["train_head"] = dict(tr, **cmp(f"{a.work}/train_head.bin", f"{a.ref}/train.bin", n == len(P["doc"])))
if a.val:
    VS, VB, VN, vp = [], [], [], []
    for vi, p in enumerate(PJ["val"]):
        p = f"{GOLDEN_DATA}/extended_build/" + p.split("/extended_build/", 1)[1]; s, e = doc_bounds(p); vp.append(p); VS.append(np.full(len(s), vi)); VB.append(s); VN.append(e - s)
    va, _ = A.write((np.concatenate(VS), np.concatenate(VB), np.concatenate(VN)), f"{a.work}/val.bin", a.nproc, a.tokenizer, "<|endoftext|>", vp, "val")
    R["val"] = dict(va, **cmp(f"{a.work}/val.bin", f"{a.ref}/val.bin", True))
R["status"] = "REPRODUCED-EXACT" if R["train_head"]["equal"] and (not a.val or R["val"]["equal"]) else "MISMATCH"
print(json.dumps(R, indent=1))
