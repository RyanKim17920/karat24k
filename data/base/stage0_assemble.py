#!/usr/bin/env python
"""Extended build (extended_build) step 3: final bins = base + extension bins minus decontam-removed docs (+ fiction for pretrain/midtrain).

pretrain: $GOLDEN_DATA/base_build/hq_pretrain_ext/train.bin  - _work/contam/pretrain_ext/remove.npz  + _work/fiction/pt.bin
midtrain: $GOLDEN_DATA/base_build/midtrain_ext/train.bin     - _work/contam/midtrain_ext/remove.npz  + _work/fiction/mt.bin
sft:      $GOLDEN_DATA/base_build/sft/{train,train_mask}.bin - _work/contam/sft/remove.npz         (no fiction)
Order: the surviving docs keep their (already uniformly shuffled) order; the fiction docs (chunk order already shuffled) are
inserted at uniformly random doc slots (sorted uniform draws over the kept-doc count) = a uniform random interleave, so every
prefix of train.bin carries ~the target fiction share (the same property mix.py gives the other sources).
SFT keeps the instruct -> reasoning grouping: the group boundary moves by the tokens removed before it (mix.json groups updated).
val.bin: base + extension val.bin (+ fiction val_pt / val_mt for pretrain/midtrain); sft val/val_mask copied unchanged.
Usage: python stage0_assemble.py pretrain|midtrain|sft
"""
import hashlib, json, os, shutil, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../common"))
from settings import GOLDEN_DATA, GPT2_EOS as EOS, recipe
import numpy as np

G = f"{GOLDEN_DATA}/base_build"; O = f"{GOLDEN_DATA}/extended_build"; W = f"{O}/_work"
SEED = recipe(os.path.dirname(os.path.abspath(__file__)))["assemble_seed"]
CFG = {"pretrain": dict(src=f"{G}/hq_pretrain_ext", rm=f"{W}/contam/pretrain_ext/remove.npz", fic=f"{W}/fiction/pt.bin", fval=f"{W}/fiction/val_pt.bin", seed=SEED["pretrain"]),
       "midtrain": dict(src=f"{G}/midtrain_ext", rm=f"{W}/contam/midtrain_ext/remove.npz", fic=f"{W}/fiction/mt.bin", fval=f"{W}/fiction/val_mt.bin", seed=SEED["midtrain"]),
       "sft": dict(src=f"{G}/sft", rm=f"{W}/contam/sft/remove.npz", fic=None, fval=None, seed=SEED["sft"])}
STEP = 1 << 27


def main():
    which = sys.argv[1]; C = CFG[which]; t0 = time.time(); od = f"{O}/{which}"; os.makedirs(od, exist_ok=True)
    a = np.memmap(f"{C['src']}/train.bin", dtype=np.uint16, mode="r"); N = len(a)
    m = np.memmap(f"{C['src']}/train_mask.bin", dtype=np.uint8, mode="r") if which == "sft" else None
    R = np.load(C["rm"]); rs, re_ = R["start"].astype(np.int64), R["end"].astype(np.int64)   # removed docs [start, end) sorted
    assert np.all(rs[1:] >= re_[:-1]) and (len(rs) == 0 or re_[-1] <= N)
    assert all(int(a[x - 1]) == EOS for x in re_) and all(x == 0 or int(a[x - 1]) == EOS for x in rs)
    # kept ranges = complement of removed docs
    ks = np.r_[0, re_]; ke = np.r_[rs, N]; keep = ke > ks; ks, ke = ks[keep], ke[keep]
    removed_tok = int((re_ - rs).sum())
    # doc ends of the source (exclusive) -> kept doc ends
    ends = []
    for lo in range(0, N, STEP): ends.append(np.flatnonzero(np.asarray(a[lo:lo + STEP]) == EOS) + lo + 1)
    ends = np.concatenate(ends); isrm = np.zeros(len(ends), bool)
    if len(rs): isrm[np.searchsorted(ends, re_)] = True   # end of removed doc
    kept_ends = ends[~isrm]; Nd = len(kept_ends)
    print(f"[{which}] src tokens {N:,} docs {len(ends):,}; removed docs {int(isrm.sum()):,} tokens {removed_tok:,} {time.time()-t0:.0f}s", flush=True)
    # fiction docs + insertion slots
    if C["fic"]:
        F = np.fromfile(C["fic"], dtype=np.uint16); fe = np.flatnonzero(F == EOS) + 1; fs = np.r_[0, fe[:-1]]; Nf = len(fe)
        slots = np.sort(np.random.default_rng(C["seed"]).integers(0, Nd + 1, Nf))   # fiction doc j goes after kept doc slots[j]-1
        bpos = np.where(slots > 0, kept_ends[np.maximum(slots - 1, 0)], 0)          # source token position to insert at
    else:
        F = None; Nf = 0; bpos = np.zeros(0, np.int64)
    fo = open(f"{od}/train.bin.part", "wb"); H = hashlib.sha256(); fm = Hm = None; nmask = 0
    if m is not None: fm = open(f"{od}/train_mask.bin.part", "wb"); Hm = hashlib.sha256()
    written = 0; fpos = np.zeros(Nf, np.int64)

    def put(lo, hi):   # copy source tokens [lo, hi) minus removed ranges
        nonlocal written, nmask
        i = np.searchsorted(ke, lo, "right")
        while i < len(ks) and ks[i] < hi:
            s, e = max(lo, ks[i]), min(hi, ke[i])
            for x in range(s, e, STEP):
                y = min(e, x + STEP); b = np.asarray(a[x:y]); fo.write(memoryview(b)); H.update(memoryview(b)); written += len(b)
                if m is not None:
                    bm = np.asarray(m[x:y]); fm.write(memoryview(bm)); Hm.update(memoryview(bm)); nmask += int(bm.sum())
            i += 1
    cur = 0
    for j in range(Nf):
        p = int(bpos[j])
        if p > cur: put(cur, p); cur = p
        fpos[j] = written; b = F[fs[j]:fe[j]]; fo.write(memoryview(b)); H.update(memoryview(b)); written += len(b)
        if j % 50000 == 0: print(f"[{which}] fiction {j:,}/{Nf:,} written {written/1e9:.2f}B {time.time()-t0:.0f}s", flush=True)
    put(cur, N)
    fo.close()
    if fm: fm.close()
    exp = N - removed_tok + (len(F) if F is not None else 0)
    assert written == exp, (written, exp)
    os.replace(f"{od}/train.bin.part", f"{od}/train.bin")
    if Nf: np.savez(f"{W}/fiction_pos_{which}.npz", pos=fpos, len=(fe - fs))   # output offsets of the fiction docs (verify only)
    if fm: os.replace(f"{od}/train_mask.bin.part", f"{od}/train_mask.bin")
    # val
    with open(f"{od}/val.bin.part", "wb") as f:
        f.write(open(f"{C['src']}/val.bin", "rb").read())
        if C["fval"]: f.write(open(C["fval"], "rb").read())
    os.replace(f"{od}/val.bin.part", f"{od}/val.bin")
    if which == "sft": shutil.copyfile(f"{C['src']}/val_mask.bin", f"{od}/val_mask.bin")
    src_mix = json.load(open(f"{C['src']}/mix.json"))
    J = dict(which=f"extended_build/{which}", written=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), train_tokens=written, train_docs=Nd + Nf,
             sha256={"train.bin": H.hexdigest()}, source_sha256=src_mix["sha256"]["train.bin"],
             decontam=dict(removed_docs=int(isrm.sum()), removed_tokens=removed_tok),
             val_tokens=os.path.getsize(f"{od}/val.bin") // 2)
    if F is not None:
        J["fiction"] = dict(tokens=int(len(F)), docs=int(Nf), share=round(len(F) / written, 5), insertion="uniform random doc slots (sorted uniform draws), seed %d" % C["seed"],
                            val_tokens=os.path.getsize(C["fval"]) // 2)
        J["non_fiction_tokens"] = written - int(len(F))
    if which == "sft":
        J["sha256"]["train_mask.bin"] = Hm.hexdigest(); J["train_masked"] = nmask; J["mask_frac"] = nmask / written; J["sources"] = src_mix["sources"]
        gs = []
        for g in src_mix["groups"]:
            sh = lambda x: int(x - (re_[re_ <= x] - rs[re_ <= x]).sum())   # removed docs never straddle the boundary (it is a doc boundary)
            gs.append(dict(group=g["group"], sources=g["sources"], start_token=sh(g["start_token"]), end_token=sh(g["end_token"])))
        assert gs[-1]["end_token"] == written
        J["groups"] = gs
        ep = src_mix["epoch_plan"]["phase_tokens_planned"] / written
        J["epoch_plan"] = dict(phase_tokens_planned=src_mix["epoch_plan"]["phase_tokens_planned"], pool_tokens=written, epochs=round(ep, 3),
                               note=f"pool < planned phase: the run repeats the pool ~{ep:.2f}x" if ep > 1 else "single pass",
                               reasoning_share=round((gs[-1]["end_token"] - gs[-1]["start_token"]) / written, 4))
        J["buckets"] = src_mix.get("buckets"); J["per_source_train_tokens_before_decontam"] = src_mix["per_source_train_tokens"]
    else:
        J["ext_source_mix"] = {k: src_mix[k] for k in ("train_tokens", "train_docs", "prefix", "extension") if k in src_mix}
    json.dump(J, open(f"{od}/mix.json", "w"), indent=1); print("ASSEMBLE DONE", json.dumps(J), flush=True)


if __name__ == "__main__":
    main()
