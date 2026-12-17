#!/usr/bin/env python
"""Prompt keys of the chat-formatted MIDTRAIN sources, so prep_sft.py can drop SFT examples whose prompt is already in midtrain/.

Reads midtrain/_src/<src>/b*.bin + midtrain/<src>/val.bin (run BEFORE trim.py: the superset is deduped against, conservative),
decodes the first <= 4096 tokens of every doc, takes the FIRST user turn (`<|user|>\\n...\\n<|assistant|>`), key = prep_hq.ukey(text).
Writes $GOLDEN_DATA/base_build/midtrain/prompt_keys.npy (uint64, unique) + prompt_keys.json (counts).
Flan / Dolmino / FinePhrase / SYNTH-free-text docs are not chat-formatted -> not keyed.
"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../common"))
from settings import GOLDEN_DATA, GPT2_EOS as EOS, workers
import numpy as np
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prep_hq import ukey, USER_RE

MT = f"{GOLDEN_DATA}/base_build/midtrain"
SRCS = ["numina_mt", "tinygsm", "nemo_off", "st2_mt", "omr_mt", "synth_mt"]
_enc = None


def keys(docs):
    global _enc
    if _enc is None:
        import tiktoken; _enc = tiktoken.get_encoding("gpt2")
    out = []
    for d in docs:
        m = USER_RE.search(_enc.decode(d.tolist()))
        if m: out.append(ukey(m.group(1)))
    return out


def main():
    t0 = time.time(); allk = set(); cnt = {}
    with Pool(workers()) as pool:
        for s in SRCS:
            fs = sorted(f"{MT}/_src/{s}/{f}" for f in os.listdir(f"{MT}/_src/{s}") if f.endswith(".bin")) + [f"{MT}/{s}/val.bin"]
            n = 0
            for p in fs:
                a = np.fromfile(p, dtype=np.uint16); ends = np.flatnonzero(a == EOS) + 1; st = np.concatenate([[0], ends[:-1]])
                docs = [a[x:min(y - 1, x + 4096)] for x, y in zip(st, ends)]
                for part in pool.imap(keys, [docs[i:i + 2000] for i in range(0, len(docs), 2000)], chunksize=4):
                    allk.update(part); n += len(part)
            cnt[s] = n; print(f"{s}: {n:,} keyed docs from {len(fs)} files; {time.time()-t0:.0f}s", flush=True)
    np.save(f"{MT}/prompt_keys.npy", np.fromiter(allk, np.uint64, len(allk)))
    json.dump(dict(per_source_docs=cnt, unique_keys=len(allk), sources=SRCS), open(f"{MT}/prompt_keys.json", "w"), indent=1)
    print("DONE", len(allk), "unique keys", flush=True)


if __name__ == "__main__":
    main()
