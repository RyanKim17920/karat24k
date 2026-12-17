#!/usr/bin/env python
"""Compare a per-source pool rebuilt from a fresh public download (pool_pinned.py) with the released build.

  python compare_pool.py <rebuilt pool root> <reference pool root> <stage> <source>   (prints JSON)

The per-source bucket files (pools/<stage>/_src/<source>/b*.bin) were consumed (deleted) by merge.py, so the reference is
 (1) pools/<stage>/<source>/stats.json of the released build: rows/docs/dups, per-file token counts, per-bucket token and doc counts, and
 (2) the merged pool pools/<stage>/{pool.bin,index.npz,merge.json}: every doc of this source that survived the forbid filter and the
     cross-source dedup is stored there with its rank (= position in the source read order) and hash.
Check: every rebuilt doc (by rank) is either (a) in the merged pool with identical bytes (blake2b of its GPT-2 ids recomputed from pool.bin
and compared with the rebuilt bucket bytes), or (b) dropped by merge.py for a recorded reason (hash in forbid set / cross-source dup); the
counts of (b) must equal merge.json per_source[source] forbid_docs / xdup_docs. Bucket assignment is checked through the per-bucket counts."""
import hashlib, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../common"))
from settings import GPT2_EOS as EOS
META = np.dtype([("h", "<u8"), ("rank", "<u4"), ("tag", "u1")])
NEW, REF, stage, src = sys.argv[1:5]
sn, sr = json.load(open(f"{NEW}/pools/{stage}/{src}/stats.json")), json.load(open(f"{REF}/pools/{stage}/{src}/stats.json"))
R = {"stage": stage, "source": src}
keys = ["rows_seen", "docs_kept", "docs_dropped_filter", "docs_dropped_len", "docs_dropped_dup", "train_tokens", "bucket_tokens", "bucket_docs",
        "files_reused_first", "sibling_files_skipped", "candidate_files", "groups", "tags", "budget_met"]
R["stats_equal"] = {k: sn.get(k) == sr.get(k) for k in keys}
R["files_equal"] = [(a["file"], a["train_tokens"]) for a in sn["files"]] == [(b["file"], b["train_tokens"]) for b in sr["files"]]
R["counts"] = {"rebuilt": {k: sn.get(k) for k in ("rows_seen", "docs_kept", "docs_dropped_dup", "train_tokens")},
               "reference": {k: sr.get(k) for k in ("rows_seen", "docs_kept", "docs_dropped_dup", "train_tokens")}}
# rebuilt docs, by rank
K = sn["buckets"]; A, M, B = [], [], []
H = hashlib.sha256()
for k in range(K):
    a = np.fromfile(f"{NEW}/pools/{stage}/_src/{src}/b{k:03d}.bin", np.uint16); m = np.fromfile(f"{NEW}/pools/{stage}/_src/{src}/b{k:03d}.meta", META)
    e = np.flatnonzero(a == EOS) + 1; assert len(e) == len(m)
    A.append(a); M.append(m); B.append(np.full(len(m), k, np.int16)); H.update(a.tobytes())
R["rebuilt_buckets_sha256_concat"] = H.hexdigest()
off = np.cumsum([0] + [len(a) for a in A]); a = np.concatenate(A); m = np.concatenate(M); bk = np.concatenate(B)
starts = np.concatenate([np.r_[0, np.flatnonzero(x == EOS)[:-1] + 1] + o for x, o in zip(A, off[:-1])]); ends = np.r_[starts[1:], len(a)]
# reference merged pool
P = f"{REF}/pools/{stage}"; J = json.load(open(f"{P}/merge.json")); si = J["sources"].index(src); I = np.load(f"{P}/index.npz")
sel = np.flatnonzero(I["src"] == si); pool = np.memmap(f"{P}/pool.bin", np.uint16, mode="r")
rk, h, st, nt = I["rank"][sel], I["h"][sel], I["start"][sel], I["ntok"][sel]
r2i = {int(r): i for i, r in enumerate(m["rank"].tolist())}
bad_hash = bad_bytes = missing = 0; o = np.argsort(st); in_pool = np.zeros(len(m), bool)
for j in o.tolist():
    i = r2i.get(int(rk[j]))
    if i is None: missing += 1; continue
    in_pool[i] = True
    x = np.asarray(pool[st[j]:st[j] + nt[j]])
    if int(m["h"][i]) != int(h[j]): bad_hash += 1
    if not np.array_equal(x, a[starts[i]:ends[i]]): bad_bytes += 1
forbid = np.load(f"{REF}/pools/{J.get('forbid_file', {'pretrain': 'forbid.npy', 'pretrain_code_extra': 'forbid.npy'}.get(stage, 'forbid_mt.npy'))}")
fb = np.isin(m["h"], forbid)
not_in = ~in_pool
pj = J["per_source"][src]
R["merged_pool_check"] = dict(pool_docs_of_source=int(len(sel)), matched_by_rank=int(len(sel) - missing), rank_missing_in_rebuild=missing,
                              hash_mismatch=bad_hash, byte_mismatch=bad_bytes, rebuilt_docs_not_in_pool=int(not_in.sum()),
                              of_which_forbidden=int((not_in & fb).sum()), forbidden_but_in_pool=int((in_pool & fb).sum()),
                              reference_forbid_docs=pj["forbid_docs"], reference_xdup_docs=pj["xdup_docs"],
                              tokens_in_pool_rebuilt=int((ends - starts)[in_pool].sum()), tokens_in_pool_reference=int(nt.sum()))
c = R["merged_pool_check"]
exact = all(R["stats_equal"].values()) and R["files_equal"] and missing == 0 and bad_hash == 0 and bad_bytes == 0 and \
        c["of_which_forbidden"] == pj["forbid_docs"] and c["rebuilt_docs_not_in_pool"] == pj["forbid_docs"] + pj["xdup_docs"]
R["status"] = "REPRODUCED-EXACT" if exact else "MISMATCH"
print(json.dumps(R, indent=1))
