#!/usr/bin/env python
"""Extension step 3b: CROSS-source exact dedup of the extensions (prep_hq --ext dedups vs the base build and within one source only; FineWeb-Edu / DCLM /
FinePDFs and the replay slices share identical CommonCrawl docs). Order: hq_pretrain_ext extension first (keep the first copy), then
midtrain_ext extension (drop any doc already in the hq extension or earlier in itself). The base prefix is never touched.
In place: kept docs are compacted toward the front (write offset <= read offset), the file is truncated, sha256 + mix.json updated
(extension.xdedup records what was removed; per-source token counts stay the pre-xdedup prep counts).  Usage: python ext_xdedup.py
"""
import hashlib, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../common"))
from settings import GOLDEN_DATA
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prep_hq import doc_hash
from ext_forbid import bounds

G = f"{GOLDEN_DATA}/base_build"


def main():
    import tiktoken; enc = tiktoken.get_encoding("gpt2")
    seen = set(); t0 = time.time()
    for name in ("hq_pretrain_ext", "midtrain_ext"):
        d = f"{G}/{name}"; p = f"{d}/train.bin"; J = json.load(open(f"{d}/mix.json")); P = J["prefix"]
        s, e = bounds(p); x = int(np.searchsorted(s, P["tokens"])); assert s[x] == P["tokens"]
        if "xdedup" in J["extension"]:   # rerun: only re-collect this extension's hashes
            a = np.memmap(p, dtype=np.uint16, mode="r"); seen.update(doc_hash(a[s[i]:e[i]]) for i in range(x, len(s)))
            print(name, "already done", J["extension"]["xdedup"], flush=True); continue
        a = np.memmap(p, dtype=np.uint16, mode="r+"); w = P["tokens"]; drop_docs = drop_tok = 0; samples = []
        for i in range(x, len(s)):
            lo, hi = int(s[i]), int(e[i]); doc = np.array(a[lo:hi]); h = doc_hash(doc)
            if h in seen:
                drop_docs += 1; drop_tok += hi - lo
                if len(samples) < 6 and drop_docs % 5000 == 1: samples.append(enc.decode(doc[:-1][:40].tolist()))
                continue
            seen.add(h)
            if w != lo: a[w:w + hi - lo] = doc
            w += hi - lo
            if (i - x) % 2_000_000 == 0: print(f"{name} doc {i-x:,}/{len(s)-x:,} dropped {drop_docs:,} ({drop_tok/1e6:.1f}M tok); {time.time()-t0:.0f}s", flush=True)
        a.flush(); del a
        os.truncate(p, 2 * w)
        hsh = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 26), b""): hsh.update(b)
        E = J["extension"]; E["xdedup"] = dict(docs_removed=drop_docs, tokens_removed=drop_tok, order="hq_pretrain_ext ext first, then midtrain_ext ext",
                                               sample_removed=samples, note="per_source_* counts are pre-xdedup prep counts")
        E["tokens"] -= drop_tok; E["docs"] -= drop_docs; J["train_tokens"] = w; J["train_docs"] -= drop_docs; J["sha256"]["train.bin"] = hsh.hexdigest()
        json.dump(J, open(f"{d}/mix.json.tmp", "w"), indent=1); os.replace(f"{d}/mix.json.tmp", f"{d}/mix.json")
        print(name, "XDEDUP", json.dumps(E["xdedup"]), "tokens", w, "sha", J["sha256"]["train.bin"], flush=True)


if __name__ == "__main__":
    main()
