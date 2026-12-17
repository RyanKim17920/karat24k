#!/usr/bin/env python
"""Pool step 2: merge the per-source bucketed pools of a stage into ONE shuffled pool file.

  python merge.py <stage>      -> pools/<stage>/pool.bin (GPT-2 ids, EOS after every doc) + pools/<stage>/index.npz + merge.json
For bucket k = 0..K-1: the k-th bucket of every source is loaded, docs whose hash is in pools/forbid.npy are dropped (extended_build midtrain + sft train
+ all val docs), the remaining docs of all sources are permuted uniformly (seeded) and appended; CROSS-SOURCE exact dedup = the
ext_xdedup.py rule (doc hash of the GPT-2 ids incl. EOS; the first copy in the shuffled order is kept, later copies dropped), across all buckets.
Since every doc went to a uniformly random bucket, pool.bin is a uniform random doc order; select_mix.py keeps a subset in this order.
index.npz: per pool doc: src (index into merge.json sources), tag (sub-source id, e.g. code language), rank (position in the source's read order;
select_mix.py fills each source quota by ascending rank = the files reused from the base build and its extension first), ntok (incl. EOS), h (hash), start (token offset).
Bucket files are deleted as they are consumed, so an interrupted merge needs them again: it stops and names the pools to rebuild.
"""
import json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

from pool import CFG as _PC
ORDER = {"pretrain": ["fwedu4", "dclm", "finepdfs", "stackv2", "finephrase", "synth", "finemath4", "cosmo2", "fiction"]}
ORDER["midtrain"] = list(_PC["midtrain"]) + ["fiction_mt"]
ORDER["pretrain_code_extra"] = ["stackv2"]
ORDER["midtrain_mc"] = ["mc_flash", "mc_synth"]
FORBID = {"pretrain": "forbid.npy", "midtrain": "forbid_mt.npy", "pretrain_code_extra": "forbid.npy", "midtrain_mc": "forbid_mt.npy"}   # forbid_mt: val + sft train + every doc in the first PRETRAIN plan (aux_pools.py forbid_mt)


def main(stage):
    t0 = time.time(); R = f"{POOLS}/{stage}"; srcs = [s for s in ORDER[stage] if os.path.exists(f"{R}/{s}/stats.json")]
    missing = [s for s in ORDER[stage] if s not in srcs]; assert not missing, missing
    ST = {s: json.load(open(f"{R}/{s}/stats.json")) for s in srcs}; K = max(x["buckets"] for x in ST.values())
    gone = [s for s in srcs if not all(os.path.exists(f"{R}/_src/{s}/b{k:03d}{ext}") for k in range(ST[s]["buckets"]) for ext in (".bin", ".meta"))]
    if gone: sys.exit(f"merge {stage}: an earlier merge already used bucket files of {' '.join(gone)}. Build these pools again "
                      "(pool.py with --fresh, aux_pools.py for the fiction), then merge")
    forbid = np.load(f"{POOLS}/{FORBID[stage]}")
    print(f"[merge {stage}] sources {srcs} buckets {K} forbid {len(forbid):,}", flush=True)
    seen = set(); out = open(f"{R}/pool.bin.part", "wb"); IDX = []; pos = 0
    acc = {s: dict(docs_in=0, tok_in=0, forbid_docs=0, forbid_tok=0, xdup_docs=0, xdup_tok=0, docs=0, tok=0) for s in srcs}
    for k in range(K):
        A, M, S = [], [], []
        for si, s in enumerate(srcs):
            pb = f"{R}/_src/{s}/b{k:03d}.bin"
            if k >= ST[s]["buckets"]: continue
            a = np.fromfile(pb, dtype=np.uint16); m = np.fromfile(pb[:-4] + ".meta", dtype=META)
            e = np.flatnonzero(a == EOS) + 1; assert len(e) == len(m) and (len(a) == 0 or e[-1] == len(a)), (s, k)
            A.append(a); M.append(m); S.append(np.full(len(m), si, np.uint8))
        a = np.concatenate(A); m = np.concatenate(M); src = np.concatenate(S); del A
        e = np.flatnonzero(a == EOS) + 1; s0 = np.r_[0, e[:-1]]; n = e - s0
        bad = in_sorted(m["h"], forbid)
        perm = np.random.default_rng(1_000_003 * (k + 1) + STAGE_SEED[stage]).permutation(len(m))
        keep = []
        hs = m["h"].tolist()
        for i in perm.tolist():
            sn = srcs[src[i]]; c = acc[sn]; c["docs_in"] += 1; c["tok_in"] += int(n[i])
            if bad[i]: c["forbid_docs"] += 1; c["forbid_tok"] += int(n[i]); continue
            if hs[i] in seen: c["xdup_docs"] += 1; c["xdup_tok"] += int(n[i]); continue
            seen.add(hs[i]); keep.append(i); c["docs"] += 1; c["tok"] += int(n[i])
        keep = np.array(keep, np.int64)
        if len(keep):
            ln = n[keep]; ia = np.repeat(s0[keep] - np.r_[0, np.cumsum(ln)[:-1]], ln) + np.arange(int(ln.sum()))
            oa = a[ia]; assert oa[-1] == EOS; out.write(memoryview(oa))
            IDX.append(dict(src=src[keep], tag=m["tag"][keep], rank=m["rank"][keep], ntok=ln.astype(np.uint32), h=m["h"][keep],
                            start=(pos + np.r_[0, np.cumsum(ln)[:-1]]).astype(np.int64)))
            pos += int(ln.sum())
        out.flush(); os.fsync(out.fileno())
        for s in srcs:
            for ext in (".bin", ".meta"):
                if k < ST[s]["buckets"]: os.remove(f"{R}/_src/{s}/b{k:03d}{ext}")
        print(f"[merge {stage}] bucket {k}/{K}: docs {len(m):,} kept {len(keep):,}; pool {pos/1e9:.3f}B; {time.time()-t0:.0f}s", flush=True)
        del a, m, src
    out.close(); os.replace(f"{R}/pool.bin.part", f"{R}/pool.bin")
    I = {f: np.concatenate([x[f] for x in IDX]) for f in IDX[0]}
    np.savez(f"{R}/index.npz", **I)
    np.save(f"{R}/docsrc.npy", I["src"])   # per pool doc source id (decon_rules DOCSRC)
    tags = {}
    for si, s in enumerate(srcs):
        sel = I["src"] == si; tags[s] = {str(int(t)): int(I["ntok"][sel & (I["tag"] == t)].sum()) for t in np.unique(I["tag"][sel])}
    J = dict(stage=stage, sources=srcs, tokens=pos, docs=int(len(I["h"])), per_source=acc, per_source_tags=tags, forbid_hashes=int(len(forbid)),
             note="tokens incl. EOS; forbid = extended_build midtrain+sft train + all val docs; xdup = cross-source exact dup (first copy in shuffled order kept)",
             wall_s=round(time.time() - t0))
    jdump(J, f"{R}/merge.json")
    for s in srcs:
        try: os.rmdir(f"{R}/_src/{s}")
        except OSError: pass
    status(f"merge {stage}: pool {pos/1e9:.3f}B tokens, {J['docs']:,} docs; per source kept " + ", ".join(f"{s} {acc[s]['tok']/1e9:.2f}B" for s in srcs))
    print("MERGE DONE", json.dumps(J), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
