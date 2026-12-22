#!/usr/bin/env python
"""Tokenize a clean agentic pool (records.jsonl, render variant v) with the 32k tokenizer into the midtrain bin format:
flat uint16, EOS 32752 after every doc, no header; docsrc.npy (uint8, names = merge.json sources); stats.json (tokens/docs per source).
Each record is re-rendered from its structured form (agentic_format.render) -> v=0 reproduces the decontaminated pool text byte for byte (checked).
Usage: python tok32k.py <clean pool> <outdir> [--variants 0,1,2,3]"""
import argparse, collections, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../common"))
import agentic_format as F
from settings import END_THINK, EOS
R = os.environ["AGENTIC_WORK"]; TOKJ = os.environ["TOKJ"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("pool"); ap.add_argument("outdir"); ap.add_argument("--variants", default="0"); a = ap.parse_args()
    from tokenizers import Tokenizer
    import tiktoken
    T = Tokenizer.from_file(TOKJ); T.encode_special_tokens = True; T.no_padding(); T.no_truncation(); assert T.token_to_id("<|endoftext|>") == EOS
    g2 = tiktoken.get_encoding("gpt2"); pd = f"{R}/pools/{a.pool}"; names = json.load(open(f"{pd}/merge.json"))["sources"]
    recs = [json.loads(l) for l in open(f"{pd}/records.jsonl")]; pool = np.fromfile(f"{pd}/pool.bin", np.uint16); I = np.load(f"{pd}/index.npz")
    os.makedirs(a.outdir, exist_ok=True); vs = [int(x) for x in a.variants.split(",")]; S = {}
    for v in vs:
        txt = [F.render(r, v) for r in recs]
        if v == 0:   # the pool text that went through decon must be reproduced exactly
            bad = sum(g2.decode(pool[I["start"][d]:I["start"][d] + I["ntok"][d] - 1].tolist()) != txt[d] for d in range(0, len(recs), max(1, len(recs) // 3000)))
            assert bad == 0, f"variant 0 does not reproduce the decontaminated pool text ({bad} mismatches)"
        out, ln = [], np.zeros(len(recs), np.int64)
        for i in range(0, len(txt), 4096):
            for k, e in enumerate(T.encode_batch_fast(txt[i:i + 4096], add_special_tokens=False)): out.append(np.asarray(e.ids + [EOS], np.uint16)); ln[i + k] = len(e.ids) + 1
        arr = np.concatenate(out); assert arr.max() <= END_THINK and arr[-1] == EOS
        arr.tofile(f"{a.outdir}/v{v}.bin"); np.save(f"{a.outdir}/v{v}_len.npy", ln)
        src = np.array([names.index(r["src"]) for r in recs], np.uint8); np.save(f"{a.outdir}/docsrc.npy", src)
        per = collections.defaultdict(lambda: dict(docs=0, tokens=0))
        for r, l in zip(recs, ln): per[r["src"]]["docs"] += 1; per[r["src"]]["tokens"] += int(l)
        S[f"v{v}"] = dict(tokens=int(len(arr)), docs=len(recs), max_len=int(ln.max()), over_2048=int((ln > 2048).sum()), per_source=dict(per))
        print(v, json.dumps(S[f"v{v}"]), flush=True)
    json.dump(dict(pool=a.pool, tokenizer=TOKJ, eos_id=EOS, dtype="uint16", variants=S), open(f"{a.outdir}/stats.json", "w"), indent=1)


if __name__ == "__main__":
    main()
