#!/usr/bin/env python
"""Extension steps 2-3: trim the extension buckets to the base mix shares, then write hq_pretrain_ext/ and midtrain_ext/ = base train.bin (byte-exact
PREFIX) + a doc-shuffled extension of NEW docs (prep_hq.py --ext: exact doc-hash dedup vs every train/val bin of the base build).
The base build is base_build/{hq_pretrain,midtrain,sft,decay}, written by the step `base` of data/build_stage0.sh.

  python ext_build.py trim     # ext_work/hq (+ web-replay tails -> ext_work/mt), then ext_work/mt
  python ext_build.py mix hq   # -> $GOLDEN_DATA/base_build/hq_pretrain_ext/{train.bin,val.bin,mix.json}
  python ext_build.py mix mt   # -> $GOLDEN_DATA/base_build/midtrain_ext/{train.bin,val.bin,mix.json}
Targets: extended_total of recipe.json, in total tokens; extension = target - base, split by the base per-source shares
(midtrain fill pairs: numina_mt+tinygsm, short reasoning st2_mt+omr_mt+nemo_off -> st2_mt, omr_mt, then nemo_on_mt / omr_tir_mt fill
because NuminaMath key%2==0, OMR cot and Nemotron reasoning=off are exhausted by the base build).
val.bin = the base val.bin (the extension's docs are disjoint from it).
"""
import hashlib, json, os, shutil, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../common"))
from settings import GOLDEN_DATA, GPT2_EOS as EOS, recipe
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trim import cut_source

G = f"{GOLDEN_DATA}/base_build"; W = f"{G}/ext_work"
RECIPE = recipe(os.path.dirname(os.path.abspath(__file__))); TOTAL = RECIPE["extended_total"]
HQ_TOTAL, MT_TOTAL = TOTAL["pretrain"], TOTAL["midtrain"]
HQ_SRC, MT_SRC = RECIPE["mix_sources"]["pretrain"], RECIPE["mix_sources"]["midtrain_extension"]
CFG = {"hq": dict(root=f"{W}/hq", base=f"{G}/hq_pretrain", out=f"{G}/hq_pretrain_ext", sources=HQ_SRC),
       "mt": dict(root=f"{W}/mt", base=f"{G}/midtrain", out=f"{G}/midtrain_ext", sources=MT_SRC)}


def base_mix(d): return json.load(open(f"{d}/mix.json"))


def trim():
    H, M = base_mix(f"{G}/hq_pretrain"), base_mix(f"{G}/midtrain"); hv, mv = H["per_source_train_tokens"], M["per_source_train_tokens"]
    ext_hq = HQ_TOTAL - H["train_tokens"]; r_mt = (MT_TOTAL - M["train_tokens"]) / M["train_tokens"]
    plan = {"hq_ext_total": ext_hq, "mt_ratio": r_mt, "got": {}, "target": {}}
    for s in HQ_SRC:
        keep = ext_hq * hv[s] / H["train_tokens"]; tail = r_mt * mv.get(f"replay_{s}", 0)
        plan["target"][s] = keep; plan["target"][f"replay_{s}"] = tail
        plan["got"][s] = cut_source(f"{W}/hq", s, keep, tail, f"{W}/mt")
        plan["got"][f"replay_{s}"] = json.load(open(f"{W}/mt/replay_{s}/stats.json"))["train_tokens"] if tail else 0   # written by cut_source
    R = f"{W}/mt"; got = plan["got"]

    def cut(s, t):
        plan["target"][s] = t; got[s] = cut_source(R, s, t)
    for s in ["synth_mt", "finephrase_mt", "tinymath", "cranemath", "rcqa", "flan"]: cut(s, r_mt * mv[s])
    pair = r_mt * (mv["numina_mt"] + mv["tinygsm"]); cut("numina_mt", r_mt * mv["numina_mt"]); cut("tinygsm", max(0, pair - got["numina_mt"]))
    short = r_mt * (mv["st2_mt"] + mv["omr_mt"] + mv["nemo_off"]); cut("st2_mt", r_mt * mv["st2_mt"]); cut("omr_mt", r_mt * mv["omr_mt"])
    rest = max(0, short - got["st2_mt"] - got["omr_mt"]); cut("nemo_on_mt", rest / 2)
    cut("omr_tir_mt", max(0, rest - got["nemo_on_mt"]))
    if got["omr_tir_mt"] < rest - got["nemo_on_mt"] - 1e6:
        print("WARNING short-reasoning fill short by", (rest - got["nemo_on_mt"] - got["omr_tir_mt"]) / 1e9, "B", flush=True)
    plan["short"] = {k: v for k, v in got.items() if v < 0.98 * plan["target"].get(k, 0)}
    json.dump(plan, open(f"{W}/trim_plan.json", "w"), indent=1); print("TRIM DONE", json.dumps(plan), flush=True)


def mix(which):
    C = CFG[which]; R = C["root"]; t0 = time.time(); os.makedirs(C["out"], exist_ok=True)
    st = {s: json.load(open(f"{R}/{s}/stats.json")) for s in C["sources"]}
    st = {s: x for s, x in st.items() if x["train_tokens"] > 0}
    print("sources:", {s: x["train_tokens"] for s, x in st.items()}, flush=True)
    K = max(int(x.get("buckets", 32)) for x in st.values())
    B = base_mix(C["base"]); base_bin = f"{C['base']}/train.bin"; base_n = os.path.getsize(base_bin) // 2
    assert base_n == B["train_tokens"], "base train.bin size != base mix.json"
    out = f"{C['out']}/train.bin"; H = hashlib.sha256(); Hp = hashlib.sha256()
    with open(out + ".part", "wb") as fo:
        with open(base_bin, "rb") as fi:   # 1) byte-exact base prefix
            while True:
                b = fi.read(1 << 26)
                if not b: break
                fo.write(b); H.update(b); Hp.update(b)
        assert Hp.hexdigest() == B["sha256"]["train.bin"], "base prefix sha256 mismatch"
        print(f"prefix copied ({base_n/1e9:.3f}B tok) sha ok; {time.time()-t0:.0f}s", flush=True)
        ntok = ndocs = 0
        for k in range(K):   # 2) extension: bucket k of every source, docs permuted uniformly (= uniform doc shuffle across sources)
            toks = [np.fromfile(p, dtype=np.uint16) for p in (f"{R}/_src/{s}/b{k:03d}.bin" for s in st) if os.path.exists(p)]
            if not toks: continue
            a = np.concatenate(toks); del toks
            assert len(a) == 0 or a[-1] == EOS, f"bucket {k} does not end in EOS"
            ends = np.flatnonzero(a == EOS) + 1; starts = np.concatenate([[0], ends[:-1]])
            perm = np.random.default_rng(2_000_003 * (k + 1) + (11 if which == "mt" else 5)).permutation(len(ends))
            oa = a[np.concatenate([np.arange(starts[i], ends[i]) for i in perm])]
            fo.write(memoryview(oa)); H.update(memoryview(oa)); fo.flush(); os.fsync(fo.fileno())
            ntok += len(oa); ndocs += len(perm)
            for s in st:
                p = f"{R}/_src/{s}/b{k:03d}.bin"
                if os.path.exists(p): os.remove(p)
            print(f"bucket {k}/{K}: {len(oa)/1e6:.1f}M tok; ext {ntok/1e9:.3f}B; {time.time()-t0:.0f}s", flush=True)
            del a, oa
    exp = sum(x["train_tokens"] for x in st.values()); assert ntok == exp, f"ext tokens {ntok} != {exp}"
    os.replace(out + ".part", out); shutil.copyfile(f"{C['base']}/val.bin", f"{C['out']}/val.bin")
    base_ps = B["per_source_train_tokens"]; ext = {s: x["train_tokens"] for s, x in st.items()}; tot = base_n + ntok
    allsrc = list(dict.fromkeys(list(base_ps) + list(ext)))
    J = dict(which=f"{which}_ext", written=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), train_tokens=tot, train_docs=B["train_docs"] + ndocs,
             sha256={"train.bin": H.hexdigest()},
             prefix=dict(file=base_bin, tokens=base_n, docs=B["train_docs"], sha256=B["sha256"]["train.bin"],
                         note="train.bin[:prefix.tokens] is byte-identical to the base train.bin: a run planned on the base build sees the same first tokens"),
             extension=dict(start_token=base_n, tokens=ntok, docs=ndocs, per_source_train_tokens=ext,
                            note="NEW docs only: exact doc-hash dedup vs base hq_pretrain/midtrain/sft train + all val bins (ext_forbid.py)"),
             per_source_train_tokens={s: base_ps.get(s, 0) + ext.get(s, 0) for s in allsrc},
             per_source_share={s: round((base_ps.get(s, 0) + ext.get(s, 0)) / tot, 4) for s in allsrc},
             val_tokens=os.path.getsize(f"{C['out']}/val.bin") // 2, val_note="= the base val.bin (extension docs are disjoint from it)", buckets=K,
             wall_s=round(time.time() - t0))
    json.dump(J, open(f"{C['out']}/mix.json", "w"), indent=1); print("MIX DONE", json.dumps(J), flush=True)
    for s in st:
        shutil.copyfile(f"{R}/{s}/stats.json", f"{C['out']}/stats_ext_{s}.json")
        try: os.rmdir(f"{R}/_src/{s}")
        except OSError: pass


if __name__ == "__main__":
    trim() if sys.argv[1] == "trim" else mix(sys.argv[2])
