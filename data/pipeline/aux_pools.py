#!/usr/bin/env python
"""Pool step 0. extended_build is the extended build of Stage 0:
  forbid   -> pools/forbid.npy: sorted unique doc hashes (prep_hq.doc_hash) of every doc in extended_build midtrain + sft train and every val bin
              (extended_build pretrain/midtrain/sft val, base decay val, fineweb-edu-100bt val). merge.py drops pool docs with these hashes, so the
              pretrain pool shares no doc with the midtrain/SFT data of the extended build or any val set.
  fiction  -> pools/pretrain/_src/fiction/: the extended_build PRETRAIN fiction docs (PG-19 + Gutenberg supplement, LAMBADA-filtered; stage0_fiction.py),
              recovered exactly from extended_build/pretrain/train.bin: stage0_assemble.py inserted fiction doc j at output doc index slots[j] + j with
              slots = sort(default_rng(seed).integers(0, Nd + 1, Nf)), seed = assemble_seed of data/base/recipe.json. Checked: token total and doc count equal extended_build mix.json.
  fiction_mt -> the same for extended_build MIDTRAIN fiction (book-disjoint from pretrain) -> pools/midtrain/_src/fiction_mt/.
  forbid_mt  -> pools/forbid_mt.npy, the forbid set of the midtrain pool. Needs the pretrain plan (select_mix.py pretrain).
Usage: python aux_pools.py forbid|forbid_mt|fiction|fiction_mt ...
"""
import json, os, sys, time
import numpy as np
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

HASH_BINS = [f"{EXT_BUILD}/midtrain/train.bin", f"{EXT_BUILD}/sft/train.bin", f"{EXT_BUILD}/pretrain/val.bin", f"{EXT_BUILD}/midtrain/val.bin", f"{EXT_BUILD}/sft/val.bin",
             f"{G}/decay/val.bin", f"{GOLDEN_DATA}/fineweb-edu-100bt/val.bin"]


def need(files):
    """A missing file would leave its documents out of the forbid set, and they could then enter the pools."""
    missing = [p for p in files if not os.path.exists(p)]
    if missing: raise SystemExit("missing input of the forbid set: " + ", ".join(missing))
    return files


def forbid():
    import ext_forbid as F
    t0 = time.time(); H, info = [], {}
    with Pool(workers()) as pool:
        for p in need(HASH_BINS):
            h, n = F.run(pool, F.hash_job, p, 50000); H.append(h); info[p] = dict(docs=n)
            print(f"hash {p}: {n:,} docs; {time.time()-t0:.0f}s", flush=True)
    f = np.unique(np.concatenate(H)); os.makedirs(POOLS, exist_ok=True); np.save(f"{POOLS}/forbid.npy", f)
    jdump(dict(files=info, forbid=int(len(f)), wall_s=round(time.time() - t0)), f"{POOLS}/forbid.json")
    status(f"forbid set: {len(f):,} doc hashes (extended_build midtrain+sft train, all val bins)"); print("DONE forbid", len(f), flush=True)


def forbid_mt():
    """midtrain forbid = val bins + extended_build sft train + every doc of the first PRETRAIN plan (pretrain/midtrain disjoint)."""
    import ext_forbid as F
    t0 = time.time(); H, info = [], {}
    with Pool(workers()) as pool:
        for p in need(HASH_BINS[1:]):
            h, n = F.run(pool, F.hash_job, p, 50000); H.append(h); info[p] = dict(docs=n)
    P = np.load(f"{POOL_BUILD}/plans/pretrain.npz"); I = np.load(f"{POOLS}/pretrain/index.npz")
    H.append(I["h"][P["doc"][P["stream"] == 0]]); info["first pretrain plan"] = dict(docs=int((P["stream"] == 0).sum()))
    f = np.unique(np.concatenate(H)); np.save(f"{POOLS}/forbid_mt.npy", f)
    jdump(dict(files=info, forbid=int(len(f)), wall_s=round(time.time() - t0)), f"{POOLS}/forbid_mt.json")
    status(f"forbid_mt: {len(f):,} hashes (val + sft train + first pretrain plan)"); print("DONE forbid_mt", len(f), flush=True)


def fiction(stage):
    which, outstage, name = ("pretrain", "pretrain", "fiction") if stage == "fiction" else ("midtrain", "midtrain", "fiction_mt"); seed = recipe(f"{GOLDEN_REPO}/data/base")["assemble_seed"][which]
    t0 = time.time(); J = json.load(open(f"{EXT_BUILD}/{which}/mix.json")); Nf, Ft = J["fiction"]["docs"], J["fiction"]["tokens"]
    p = f"{EXT_BUILD}/{which}/train.bin"; s, e = doc_bounds(p); Ndoc = len(s); Nd = Ndoc - Nf
    assert Ndoc == J["train_docs"], (Ndoc, J["train_docs"])
    slots = np.sort(np.random.default_rng(seed).integers(0, Nd + 1, Nf)); idx = slots + np.arange(Nf)
    ln = e[idx] - s[idx]; print(f"[{name}] docs {Ndoc:,} fiction {Nf:,} tokens {int(ln.sum()):,} (expect {Ft:,}) max len {ln.max()} mean {ln.mean():.0f}", flush=True)
    assert int(ln.sum()) == Ft, "fiction recovery mismatch"
    a = mm(p); K = 32; bd = f"{POOLS}/{outstage}/_src/{name}"; od = f"{POOLS}/{outstage}/{name}"; os.makedirs(bd, exist_ok=True); os.makedirs(od, exist_ok=True)
    rng = np.random.default_rng(97 + seed); ks = rng.integers(0, K, Nf); bt = [0] * K; bdoc = [0] * K
    fb = [open(f"{bd}/b{k:03d}.bin", "wb") for k in range(K)]; fm = [open(f"{bd}/b{k:03d}.meta", "wb") for k in range(K)]
    for j in range(Nf):
        d = np.asarray(a[s[idx[j]]:e[idx[j]]]); assert d[-1] == EOS
        k = int(ks[j]); d.tofile(fb[k]); np.array([(doc_hash(d), j, 0)], META).tofile(fm[k]); bt[k] += len(d); bdoc[k] += 1
    for f in fb + fm: f.close()
    # val: the fiction val docs are the tail of extended_build <which>/val.bin (kept as part of that val set; nothing to do)
    st = dict(stage=outstage, source=name, repo="deepmind/pg19 (emozilla/pg19) + sedthh/gutenberg_english", licence="public domain (US); Apache-2.0 / MIT dataset licences",
              note=f"extended_build {which} fiction docs (stage0_fiction.py: PG-19 + Gutenberg fiction, LAMBADA-filtered, <=16384-token chunks), recovered from extended_build/{which}/train.bin",
              budget=Ft, buckets=K, train_tokens=int(ln.sum()), docs_kept=Nf, bucket_tokens=bt, bucket_docs=bdoc, budget_met=True, files=[], tags={"0": int(ln.sum())},
              wall_s=round(time.time() - t0))
    jdump(st, f"{od}/stats.json"); status(f"pool {outstage}/{name}: {Ft:,} tokens, {Nf:,} docs recovered from extended_build {which} (exact)")
    print("DONE", name, flush=True)


if __name__ == "__main__":
    for c in sys.argv[1:]: forbid() if c == "forbid" else forbid_mt() if c == "forbid_mt" else fiction(c)
