#!/usr/bin/env python
"""Write the midtrain1 32k train.bin / train_docsrc.npy / val.bin from the PUBLIC base (golden-data midtrain) + the plan (plan.py)
+ the agentic pool records. Documents are tokenized one by one, so every kept doc is copied as its slice of midtrain/train.bin,
and every inserted doc is agentic_format.render(record, variant) encoded with the 32k tokenizer (encode_special_tokens=True,
add_special_tokens=False, encode_batch_fast) + EOS 32752 (the FIM special map applies only to d_fim docs, which are all copied).
val.bin / val_docsrc.npy = midtrain copies.
  python assemble.py --base <midtrain> --plan <plan out> --pool <agentic_all dir> --tok <tokenizer.json> --out <dir> [--nproc 16]"""
import argparse, hashlib, json, os, shutil, sys, time
os.environ.setdefault("RAYON_NUM_THREADS", "1"); os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../common"))
import agentic_format as F
from settings import EOS as EOS32, workers

_T = None; TOKP = None


def _init(tokp):
    global _T
    from tokenizers import Tokenizer
    _T = Tokenizer.from_file(tokp); _T.encode_special_tokens = True; _T.no_padding(); _T.no_truncation(); assert _T.token_to_id("<|endoftext|>") == EOS32


def _work(texts):
    return [np.asarray(e.ids + [EOS32], np.uint16) for e in _T.encode_batch_fast(texts, add_special_tokens=False)]


def bounds32(a):
    n = len(a); e = []
    for lo in range(0, n, 1 << 28): e.append(np.flatnonzero(np.asarray(a[lo:lo + (1 << 28)]) == EOS32) + lo + 1)
    e = np.concatenate(e); assert e[-1] == n; return e


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--base", required=True); ap.add_argument("--plan", required=True); ap.add_argument("--pool", required=True)
    ap.add_argument("--tok", required=True); ap.add_argument("--out", required=True); ap.add_argument("--nproc", type=int, default=workers()); a = ap.parse_args(); t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    O = np.load(f"{a.plan}/origin.npy"); L = np.load(f"{a.plan}/len32.npy"); SRC = np.load(f"{a.plan}/src.npy")
    ins = [json.loads(l) for l in open(f"{a.plan}/docs.jsonl")]; need = {d["rec"] for d in ins}
    recs = {}
    with open(f"{a.pool}/records.jsonl") as f:
        for k, l in enumerate(f):
            if k in need: recs[k] = json.loads(l)
    texts = [F.render(recs[d["rec"]], d["variant"]) for d in ins]; del recs
    print(f"rendered {len(texts):,} inserted docs {time.time()-t0:.0f}s", flush=True)
    ch = [texts[i:i + 2048] for i in range(0, len(texts), 2048)]; tok = []
    with Pool(a.nproc, initializer=_init, initargs=(a.tok,)) as p:
        for r in p.imap(_work, ch, chunksize=1): tok += r
    del texts
    bad = sum(len(t) != d["n_tok32k"] for t, d in zip(tok, ins)); print(f"tokenized {time.time()-t0:.0f}s; length mismatches vs plan: {bad}", flush=True); assert bad == 0
    base = np.memmap(f"{a.base}/train.bin", dtype=np.uint16, mode="r"); E = bounds32(base); S0 = np.r_[0, E[:-1]]
    print(f"base bounds {len(E):,} docs {time.time()-t0:.0f}s", flush=True)
    H = hashlib.sha256(); n = 0
    pos = O >= 0; brk = np.ones(len(O), bool); brk[1:] = ~(pos[1:] & pos[:-1] & (O[1:] == O[:-1] + 1)); starts = np.flatnonzero(brk); ends = np.r_[starts[1:], len(O)]
    with open(f"{a.out}/train.bin.part", "wb") as fo:
        for i0, i1 in zip(starts.tolist(), ends.tolist()):
            o = int(O[i0])
            if o >= 0:
                lo, hi = int(S0[o]), int(E[int(O[i1 - 1])])
                for c in range(lo, hi, 1 << 27):
                    b = np.asarray(base[c:min(hi, c + (1 << 27))]).tobytes(); fo.write(b); H.update(b); n += len(b) // 2
            else:
                assert i1 - i0 == 1; b = tok[-1 - o].tobytes(); assert len(b) // 2 == int(L[i0]); fo.write(b); H.update(b); n += len(b) // 2
    os.replace(f"{a.out}/train.bin.part", f"{a.out}/train.bin"); np.save(f"{a.out}/train_docsrc.npy", SRC)
    for f in ("val.bin", "val_docsrc.npy", "fim_map.json"): shutil.copyfile(f"{a.base}/{f}", f"{a.out}/{f}")
    J = dict(train_tokens=n, train_docs=int(len(O)), train_sha256=H.hexdigest(), len32_sum=int(L.sum()), wall_s=round(time.time() - t0))
    json.dump(J, open(f"{a.out}/assemble.json", "w"), indent=1); print(json.dumps(J, indent=1), flush=True)


if __name__ == "__main__":
    main()
