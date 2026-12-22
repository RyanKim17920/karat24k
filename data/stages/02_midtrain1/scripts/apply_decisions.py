#!/usr/bin/env python
"""Write the clean per-source pool pools/src_<name>_clean from the raw pool pools/src_<name> and a STORED decontamination decision
(decisions/removed_raw_<name>.npy = raw-pool doc ids removed by decon_agentic.py, i.e. the `doc` field of contam/src_<name>_removed_agentic.jsonl).
decon_agentic.py writes its clean pool with the same function. Use this script instead of
re-running the decontamination rules, which needs bench_math.pkl, bench_agentic.pkl and MiniLM, and whose embedding rule is a float threshold.
  AGENTIC_WORK=<root> python apply_decisions.py <name> <removed_raw.npy>"""
import json, os, sys
import numpy as np
R = os.environ["AGENTIC_WORK"]


def write_clean(raw, clean, rem):
    """copy pools/<raw> to pools/<clean> without the documents in the set rem"""
    od = f"{R}/pools/{raw}"; pool = np.fromfile(f"{od}/pool.bin", np.uint16); I = np.load(f"{od}/index.npz"); st, nt, n32 = I["start"], I["ntok"], I["n32"]; ends = st + nt
    recs = [json.loads(l) for l in open(f"{od}/records.jsonl")]; N = len(recs)
    keep = np.array([d not in rem for d in range(N)])
    cd = f"{R}/pools/{clean}"; os.makedirs(cd, exist_ok=True); kd = np.flatnonzero(keep)
    np.concatenate([pool[st[d]:ends[d]] for d in kd]).tofile(f"{cd}/pool.bin"); nt2 = nt[kd]; st2 = np.r_[0, np.cumsum(nt2)[:-1]]
    np.savez(f"{cd}/index.npz", start=st2.astype(np.int64), ntok=nt2.astype(np.int64), n32=n32[kd].astype(np.int64)); np.save(f"{cd}/docsrc.npy", np.load(f"{od}/docsrc.npy")[kd])
    json.dump(json.load(open(f"{od}/merge.json")), open(f"{cd}/merge.json", "w"))
    with open(f"{cd}/records.jsonl", "w") as f:
        for new, d in enumerate(kd): f.write(json.dumps(dict(recs[d], doc=int(new), raw_doc=int(d)), ensure_ascii=False) + "\n")
    print(raw, "docs", N, "removed", len(rem), "kept", len(kd), flush=True)


if __name__ == "__main__":
    write_clean(f"src_{sys.argv[1]}", f"src_{sys.argv[1]}_clean", set(np.load(sys.argv[2]).tolist()))
