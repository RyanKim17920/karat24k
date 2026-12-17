#!/usr/bin/env python
"""Extension step 0: the exact-dedup sets the extension is built against (run once).

forbid.npy   sorted unique uint64 = prep_hq.doc_hash of every doc (tokens incl. its EOS) in the base hq_pretrain + midtrain train bins and in
             every val bin (hq_pretrain, midtrain, sft, decay, main FineWeb-Edu val) + sft train. An extension doc whose hash is here is dropped,
             so the extension never repeats a base doc and never contains a val doc.
sft_keys.npy sorted unique uint64 = prep_hq.ukey of the FIRST user turn of every sft train/val example (same regex as mt_keys.py). New
             midtrain chat docs with such a prompt are dropped -> midtrain_ext stays prompt-disjoint from sft/.
Usage: python ext_forbid.py   -> $GOLDEN_DATA/base_build/ext_work/{forbid.npy,sft_keys.npy,forbid.json}
"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../common"))
from settings import GOLDEN_DATA, GPT2_EOS as EOS, workers
import numpy as np
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prep_hq import doc_hash, ukey, USER_RE, EXT_W

G = f"{GOLDEN_DATA}/base_build"
HASH_BINS = [f"{G}/hq_pretrain/train.bin", f"{G}/midtrain/train.bin", f"{G}/sft/train.bin", f"{G}/hq_pretrain/val.bin", f"{G}/midtrain/val.bin",
             f"{G}/sft/val.bin", f"{G}/decay/val.bin", f"{GOLDEN_DATA}/fineweb-edu-100bt/val.bin"]
KEY_BINS = [f"{G}/sft/train.bin", f"{G}/sft/val.bin"]
_a = {}; _enc = None


def mm(p):
    if p not in _a: _a[p] = np.memmap(p, dtype=np.uint16, mode="r")
    return _a[p]


def hash_job(args):
    p, s, e = args; a = mm(p)
    return np.array([doc_hash(a[x:y]) for x, y in zip(s, e)], np.uint64)


def key_job(args):
    global _enc
    if _enc is None:
        import tiktoken; _enc = tiktoken.get_encoding("gpt2")
    p, s, e = args; a = mm(p); out = []
    for x, y in zip(s, e):
        m = USER_RE.search(_enc.decode(a[x:min(y - 1, x + 4096)].tolist()))
        if m: out.append(ukey(m.group(1)))
    return np.array(out, np.uint64)


def bounds(p):
    a = mm(p); n = len(a); ends = []
    for lo in range(0, n, 1 << 28): ends.append(np.flatnonzero(a[lo:lo + (1 << 28)] == EOS) + lo + 1)
    e = np.concatenate(ends); assert e[-1] == n, f"{p} does not end in EOS"
    return np.concatenate([[0], e[:-1]]), e


def run(pool, fn, p, step):
    s, e = bounds(p)
    return np.concatenate(list(pool.imap(fn, [(p, s[i:i + step], e[i:i + step]) for i in range(0, len(s), step)], chunksize=2))), len(s)


def main():
    os.makedirs(EXT_W, exist_ok=True); t0 = time.time(); H, Kk, info = [], [], {}
    with Pool(workers()) as pool:
        for p in HASH_BINS:
            h, n = run(pool, hash_job, p, 50000); H.append(h); info[p] = dict(docs=n, unique=int(len(np.unique(h))))
            print(f"hash {p}: {n:,} docs; {time.time()-t0:.0f}s", flush=True)
        for p in KEY_BINS:
            k, n = run(pool, key_job, p, 5000); Kk.append(k); info[p + ":keys"] = dict(docs=n, keyed=int(len(k)))
            print(f"keys {p}: {len(k):,}/{n:,}; {time.time()-t0:.0f}s", flush=True)
    f = np.unique(np.concatenate(H)); k = np.unique(np.concatenate(Kk))
    np.save(f"{EXT_W}/forbid.npy", f); np.save(f"{EXT_W}/sft_keys.npy", k)
    json.dump(dict(files=info, forbid=int(len(f)), sft_keys=int(len(k)), wall_s=round(time.time() - t0)), open(f"{EXT_W}/forbid.json", "w"), indent=1)
    print("DONE forbid", len(f), "sft_keys", len(k), flush=True)


if __name__ == "__main__":
    main()
