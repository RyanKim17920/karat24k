#!/usr/bin/env python
"""Document-level shuffle of the bucketed per-source outputs of prep_hq.py / prep_sft.py into one train.bin (+ train_mask.bin).

Every doc was sent by the prep job to a uniformly random bucket k; here, for k = 0..K-1, the docs of bucket k from ALL sources are
concatenated, permuted uniformly, and appended -> a uniform random document order across sources. Docs are delimited by EOS 50256
(encode_ordinary never emits 50256, so every 50256 is a doc end). Bucket files are deleted as soon as they are consumed, to save disk.
val.bin (+ val_mask.bin) = per-source val files concatenated (whole docs, never in train).
Usage: python mix.py hq|midtrain|sft
"""
import hashlib, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../common"))
from settings import GOLDEN_DATA, GPT2_EOS as EOS, recipe
import numpy as np

RECIPE = recipe(os.path.dirname(os.path.abspath(__file__))); SRC = RECIPE["mix_sources"]
CFG = {"hq": dict(root=f"{GOLDEN_DATA}/base_build/hq_pretrain", sources=SRC["pretrain"], mask=False),
       "midtrain": dict(root=f"{GOLDEN_DATA}/base_build/midtrain", sources=SRC["midtrain"], mask=False),
       # SFT: two halves written in order (the run walks the bin sequentially): instruct first, then reasoning; each half shuffled on its own
       "sft": dict(root=f"{GOLDEN_DATA}/base_build/sft", sources=[s for g in SRC["sft"].values() for s in g], mask=True,
                   groups=list(SRC["sft"].values()), group_names=list(SRC["sft"]),
                   phase_tokens=RECIPE["sft_phase_tokens"])}   # planned SFT tokens, used only for the epoch_plan note


def main():
    which = sys.argv[1]; C = CFG[which]; R = C["root"]; t0 = time.time()
    st = {s: json.load(open(f"{R}/{s}/stats.json")) for s in C["sources"] if os.path.exists(f"{R}/{s}/stats.json")}
    missing = [s for s in C["sources"] if s not in st]; print("sources:", list(st), "missing:", missing, flush=True)
    assert not missing, f"missing sources {missing}"
    K = max(int(x.get("buckets", 16 if C["mask"] else 32)) for x in st.values())
    out = {"train.bin": f"{R}/train.bin"}
    if C["mask"]: out["train_mask.bin"] = f"{R}/train_mask.bin"
    fo = {k: open(p + ".part", "wb") for k, p in out.items()}; H = {k: hashlib.sha256() for k in out}
    ntok = ndocs = nmask = 0; groups = C.get("groups", [C["sources"]]); bounds = []
    for gi, grp in enumerate(groups):
        gsrc = [s for s in grp if s in st]; bounds.append(dict(group=(C.get("group_names") or ["all"])[gi], sources=gsrc, start_token=ntok))
        for k in range(K):
            toks, masks = [], []
            for s in gsrc:
                p = f"{R}/_src/{s}/b{k:03d}.bin"
                if os.path.exists(p):
                    toks.append(np.fromfile(p, dtype=np.uint16))
                    if C["mask"]: masks.append(np.fromfile(p[:-4] + ".mask", dtype=np.uint8)); assert len(masks[-1]) == len(toks[-1]), p
            if not toks: continue
            a = np.concatenate(toks); del toks
            m = np.concatenate(masks) if C["mask"] else None; masks = None
            assert len(a) == 0 or a[-1] == EOS, f"bucket {k} does not end in EOS"
            ends = np.flatnonzero(a == EOS) + 1; starts = np.concatenate([[0], ends[:-1]])
            perm = np.random.default_rng(1_000_003 * (k + 1) + 7 * gi + (7 if C["mask"] else 0)).permutation(len(ends))
            ia = np.concatenate([np.arange(starts[i], ends[i]) for i in perm]) if len(perm) else np.zeros(0, np.int64)
            oa = a[ia]; fo["train.bin"].write(memoryview(oa)); H["train.bin"].update(memoryview(oa))
            if C["mask"]:
                om = m[ia]; fo["train_mask.bin"].write(memoryview(om)); H["train_mask.bin"].update(memoryview(om)); nmask += int(om.sum())
                assert (om[oa == EOS] == 1).all(), "EOS with mask 0"
            ntok += len(oa); ndocs += len(perm)
            for f in fo.values(): f.flush(); os.fsync(f.fileno())
            for s in gsrc:   # consumed -> delete
                for ext in (".bin", ".mask"):
                    p = f"{R}/_src/{s}/b{k:03d}{ext}"
                    if os.path.exists(p): os.remove(p)
            print(f"group {gi} bucket {k}/{K}: {len(oa)/1e6:.1f}M tok {len(perm)} docs; total {ntok/1e9:.3f}B; {time.time()-t0:.0f}s", flush=True)
            del a, m, ia, oa
    for f in fo.values(): f.close()
    exp = sum(x["train_tokens"] for x in st.values())
    assert ntok == exp, f"token count mismatch {ntok} != {exp}"
    for k, p in out.items(): os.replace(p + ".part", p)
    for name in ["val.bin"] + (["val_mask.bin"] if C["mask"] else []):
        vs = [f"{R}/{s}/{name}" for s in st if os.path.exists(f"{R}/{s}/{name}")]
        if not vs: continue
        with open(f"{R}/{name}.part", "wb") as f:
            for v in vs: f.write(open(v, "rb").read())
        os.replace(f"{R}/{name}.part", f"{R}/{name}")
    J = dict(which=which, written=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), sources=list(st), train_tokens=ntok, train_docs=ndocs,
             sha256={k: H[k].hexdigest() for k in out}, per_source_train_tokens={s: x["train_tokens"] for s, x in st.items()},
             val_tokens=os.path.getsize(f"{R}/val.bin") // 2 if os.path.exists(f"{R}/val.bin") else 0, buckets=K, wall_s=round(time.time() - t0))
    for i, b in enumerate(bounds): b["end_token"] = bounds[i + 1]["start_token"] if i + 1 < len(bounds) else ntok
    J["groups"] = bounds
    if C.get("phase_tokens"):
        ep = C["phase_tokens"] / ntok
        J["epoch_plan"] = dict(phase_tokens_planned=C["phase_tokens"], pool_tokens=ntok, epochs=round(ep, 3),
                               note=("pool >= planned phase: single pass, no repeats" if ep <= 1 else
                                     f"pool < planned phase: the run repeats the pool ~{ep:.2f}x"))
        if len(bounds) > 1:
            J["epoch_plan"]["reasoning_share"] = round((bounds[-1]["end_token"] - bounds[-1]["start_token"]) / ntok, 4)
    if C["mask"]: J["train_masked"] = nmask; J["mask_frac"] = nmask / ntok
    json.dump(J, open(f"{R}/mix.json", "w"), indent=1); print("MIX DONE", json.dumps(J), flush=True)
    for s in st:   # remove the (now empty) bucket dirs
        try: os.rmdir(f"{R}/_src/{s}")
        except OSError: pass
    try: os.rmdir(f"{R}/_src")
    except OSError: pass


if __name__ == "__main__":
    main()
