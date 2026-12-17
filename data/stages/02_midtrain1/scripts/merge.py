#!/usr/bin/env python
"""Merge clean per-source pools (pools/src_<name>_clean) into pools/<out> with cross-source exact dedup (variant-0 text hash, registry prio order).
Usage: python merge.py <out> <src> ..."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agentic_format as F
from sources import ORDER, REG
R = os.environ["AGENTIC_WORK"]


def main():
    out = sys.argv[1]; names = sorted(sys.argv[2:], key=lambda n: REG[n]["prio"]); od = f"{R}/pools/{out}"; os.makedirs(od, exist_ok=True)
    seen = set(); chunks = []; starts = []; ntok = []; n32 = []; src = []; pos = 0; S = {}
    with open(f"{od}/records.jsonl", "w") as fr:
        for n in names:
            pd = f"{R}/pools/src_{n}_clean"
            pool = np.fromfile(f"{pd}/pool.bin", np.uint16); I = np.load(f"{pd}/index.npz"); k = dup = 0
            recs = [json.loads(l) for l in open(f"{pd}/records.jsonl")]
            for d, r in enumerate(recs):
                h = F.h64(F.render(r, 0))
                if h in seen: dup += 1; continue
                seen.add(h); s0, nt = int(I["start"][d]), int(I["ntok"][d]); chunks.append(pool[s0:s0 + nt]); starts.append(pos); ntok.append(nt); n32.append(int(I["n32"][d])); pos += nt
                src.append(ORDER.index(n)); r.update(doc=len(starts) - 1, src_pool=f"src_{n}_clean", src_doc=d); fr.write(json.dumps(r, ensure_ascii=False) + "\n"); k += 1
            S[n] = dict(docs=k, tok32k=int(sum(n32[-k:])) if k else 0, cross_source_dups=dup, generator=REG[n]["generator"], gen_dates=REG[n].get("gen_dates"), license=REG[n]["license"])
            print(n, S[n], flush=True)
    np.concatenate(chunks).tofile(f"{od}/pool.bin"); np.savez(f"{od}/index.npz", start=np.array(starts, np.int64), ntok=np.array(ntok, np.int64), n32=np.array(n32, np.int64))
    np.save(f"{od}/docsrc.npy", np.array(src, np.uint8)); json.dump(dict(sources=ORDER), open(f"{od}/merge.json", "w"))
    json.dump(dict(out=out, per_source=S, docs=len(starts), tok32k=int(sum(n32))), open(f"{od}/stats.json", "w"), indent=1)


if __name__ == "__main__":
    main()
