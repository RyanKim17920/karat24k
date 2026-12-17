#!/usr/bin/env python
"""The midtrain1 plan: which document of the golden-data midtrain set, or which inserted (record, variant), sits at each row, and the source id of each row.
The base gives the source ids (train_docsrc.npy), the document lengths (EOS boundaries of train.bin) and the source names (mix.json).
Agentic records are inserted up to a cap, the same number of tokens of generated documents (GEN) is removed, and single documents are swapped
until the length is exactly that of the base. The order of the random draws fixes the output.
Inputs: --base <midtrain dir> --pool <agentic_all dir with records.jsonl> --lens <dir with v{0..3}_len.npy (tok32k.py)>
        --exclude decisions/excl_doc.npy --exclude-rec decisions/excl_rec.npy --seed, --keep-frac, --epochs (recipe.json) --out <dir>
Writes <out>/: origin.npy (int64 per row: base doc id >= 0, or -1 - inserted doc), len32.npy, src.npy (uint8 = train_docsrc.npy),
              docs.jsonl (inserted docs: rec, src, id, variant, n_tok32k), swap.json"""
import argparse, collections, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../common"))
from settings import EOS as EOS32

MIB_TOK = 524288; GEN = ("synth_gen", "finephrase_mt")


def bounds32(p):
    a = np.memmap(p, dtype=np.uint16, mode="r"); n = len(a); e = []
    for lo in range(0, n, 1 << 28): e.append(np.flatnonzero(np.asarray(a[lo:lo + (1 << 28)]) == EOS32) + lo + 1)
    e = np.concatenate(e); assert e[-1] == n; return n, e


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--base", required=True); ap.add_argument("--pool", required=True); ap.add_argument("--lens", required=True)
    ap.add_argument("--epochs", type=int, required=True); ap.add_argument("--exclude", default=""); ap.add_argument("--exclude-rec", default="")
    ap.add_argument("--seed", type=int, required=True); ap.add_argument("--keep-frac", type=float, required=True); ap.add_argument("--out", required=True); a = ap.parse_args(); t0 = time.time()
    M = json.load(open(f"{a.base}/mix.json")); SRC = np.load(f"{a.base}/train_docsrc.npy")
    mt, E = bounds32(f"{a.base}/train.bin"); N = len(E); assert N == len(SRC) == M["train"]["docs"], (N, len(SRC))
    S0 = np.r_[0, E[:-1]]; L32 = E - S0
    last_step = ((mt - 2) // 2048) // 256 - 1; need2 = last_step * 524288 + 2
    i_pre = int(np.searchsorted(E, MIB_TOK, "left")); A32 = int(E[i_pre])
    j_suf = int(np.searchsorted(E, need2 - MIB_TOK, "right")); B32 = int(S0[j_suf])
    assert A32 <= MIB_TOK + 200000 and B32 <= need2 - MIB_TOK and i_pre < j_suf
    names = list(M["src_names"]); gid = [names.index(g) for g in GEN]
    recs = [json.loads(l) for l in open(f"{a.pool}/records.jsonl")]
    lens = {v: np.load(f"{a.lens}/v{v}_len.npy") for v in range(a.epochs) if os.path.exists(f"{a.lens}/v{v}_len.npy")}
    assert set(lens) == set(range(a.epochs)), f"need variants 0..{a.epochs-1} in {a.lens}"
    ins = []
    xrec = set(np.load(a.exclude_rec).tolist()) if a.exclude_rec else set()
    for e in range(a.epochs):
        for k in range(len(recs)):
            if k in xrec: continue
            v = e if lens[e][k] <= 2048 else 0; ins.append((k, v, int(lens[v][k]), e))
    gtok0 = {g: int(L32[SRC == names.index(g)].sum()) for g in GEN}; cap = int((1 - a.keep_frac) * sum(gtok0.values()))
    rng0 = np.random.default_rng(a.seed + 1); by_ep = [[x for x in ins if x[3] == e] for e in range(a.epochs)]
    ins2, acc = [], 0
    for e in range(a.epochs):
        for j in rng0.permutation(len(by_ep[e])):
            x = by_ep[e][j]
            if acc + x[2] > cap: continue
            ins2.append(x); acc += x[2]
    ins_avail = sum(x[2] for x in ins); ins = [x[:3] for x in ins2]
    T_ins = sum(x[2] for x in ins)
    print(f"cap {cap:,} (keep {a.keep_frac} of {sum(gtok0.values()):,}); available {ins_avail:,} over {a.epochs} epochs; inserted {T_ins:,}", flush=True)
    rng = np.random.default_rng(a.seed); interior = np.arange(i_pre + 1, j_suf)
    excl = set(np.load(a.exclude).tolist()) if a.exclude else set()
    gtok = {g: int(L32[SRC == i].sum()) for g, i in zip(GEN, gid)}; quota = {g: T_ins * gtok[g] / sum(gtok.values()) for g in GEN}
    removed = set(int(d) for d in excl if i_pre < d < j_suf); rem_tok = collections.Counter(); rem_doc = collections.Counter()
    for d in removed: rem_tok["excluded_by_rescan"] += int(L32[d]); rem_doc["excluded_by_rescan"] += 1
    assert all(not (d <= i_pre or d >= j_suf) for d in excl)
    pools_of = {}
    for g, i in zip(GEN, gid):
        cand = interior[SRC[interior] == i]; cand = cand[rng.permutation(len(cand))]; acc = 0; k = 0
        while acc < quota[g] and k < len(cand):
            d = int(cand[k]); k += 1
            if d in removed: continue
            removed.add(d); acc += int(L32[d]); rem_tok[g] += int(L32[d]); rem_doc[g] += 1
        pools_of[g] = cand[k:]
    gap = sum(int(L32[d]) for d in removed) - T_ins
    bylen = collections.defaultdict(list)
    for d in sorted(removed - excl): bylen[int(L32[d])].append(d)
    restored = []; avail = None
    while gap != 0:
        if gap < 0:
            g = GEN[0] if len(pools_of[GEN[0]]) else GEN[1]; d = int(pools_of[g][0]); pools_of[g] = pools_of[g][1:]
            if d in removed: continue
            removed.add(d); rem_tok[g] += int(L32[d]); rem_doc[g] += 1; bylen[int(L32[d])].append(d); gap += int(L32[d]); continue
        if bylen.get(gap):
            d = bylen[gap].pop(); removed.discard(d); restored.append(d); g = names[SRC[d]]; rem_tok[g] -= int(L32[d]); rem_doc[g] -= 1; gap = 0; break
        if avail is None:
            avail = collections.defaultdict(list)
            for g in GEN:
                for d in pools_of[g].tolist():
                    if d not in removed: avail[int(L32[d])].append(d)
        sw = None
        for x in sorted(l for l, v in bylen.items() if v and l > gap):
            lst = avail.get(x - gap)
            while lst and lst[-1] in removed: lst.pop()
            if lst: sw = (x, lst.pop()); break
        if sw is not None:
            x, d2 = sw; d = bylen[x].pop(); removed.discard(d); restored.append(d); g = names[SRC[d]]; rem_tok[g] -= x; rem_doc[g] -= 1
            removed.add(d2); g2n = names[SRC[d2]]; rem_tok[g2n] += int(L32[d2]); rem_doc[g2n] += 1; gap = 0; break
        ls = [l for l, v in bylen.items() if v and l < gap]
        if not ls: raise SystemExit(f"cannot fit gap {gap}")
        l = max(ls); d = bylen[l].pop(); removed.discard(d); restored.append(d); g = names[SRC[d]]; rem_tok[g] -= l; rem_doc[g] -= 1; gap -= l
    keep_int = np.array([d for d in interior if d not in removed], np.int64)
    assert int(L32[keep_int].sum()) + T_ins == B32 - A32, "interior length mismatch"
    agsrc = sorted({recs[k]["src"] for k, _, _ in ins}); new_names = names + [f"ag_{s}" for s in agsrc]; assert len(new_names) < 256
    ag_src = np.array([len(names) + agsrc.index(recs[k]["src"]) for k, _, _ in ins], np.uint8)
    os.makedirs(a.out, exist_ok=True)
    with open(f"{a.out}/docs.jsonl", "w") as f:
        for i, (k, v, l) in enumerate(ins): f.write(json.dumps(dict(doc=i, rec=k, src=recs[k]["src"], id=recs[k]["id"], variant=v, n_tok32k=l)) + "\n")
    # ---- random positions for the inserted docs
    nI = len(ins); slots = np.sort(rng.integers(0, len(keep_int) + 1, nI)); perm = rng.permutation(nI)
    n_int = len(keep_int) + nI; is_ag = np.zeros(n_int, bool); ag_pos = slots + np.arange(nI); is_ag[ag_pos] = True
    suf = np.arange(j_suf, N); pre = np.arange(0, i_pre + 1)
    om = np.empty(n_int, np.int64); om[~is_ag] = keep_int; om[is_ag] = -1 - perm
    np.save(f"{a.out}/origin.npy", np.concatenate([pre, om, suf]))
    mid32 = np.empty(n_int, np.int64); mid32[~is_ag] = L32[keep_int]; mid32[is_ag] = np.array([x[2] for x in ins], np.int64)[perm]
    np.save(f"{a.out}/len32.npy", np.concatenate([L32[pre], mid32, L32[suf]]))
    msrc = np.empty(n_int, np.uint8); msrc[~is_ag] = SRC[keep_int]; msrc[is_ag] = ag_src[perm]
    np.save(f"{a.out}/src.npy", np.concatenate([SRC[pre], msrc, SRC[suf]]).astype(np.uint8))
    sw = dict(midtrain_tok32k=int(mt), last_step=int(last_step), need2=int(need2), fixed_prefix_docs=int(i_pre + 1), A32=A32, fixed_suffix_from_doc=int(j_suf), B32=B32,
              interior_tok32k=int(B32 - A32), epochs=a.epochs, inserted_docs=nI, inserted_tok32k=int(T_ins), inserted_share=round(T_ins / mt, 5), cap_tok32k=cap, available_tok32k_all_epochs=int(ins_avail), keep_frac=a.keep_frac,
              inserted_by_source={s: int(sum(l for k, v, l in ins if recs[k]["src"] == s)) for s in agsrc},
              removed_tok32k=dict(rem_tok), removed_docs=dict(rem_doc), restored_docs=len(restored), excluded_by_rescan=len(excl), excluded_records=len(xrec), seed=a.seed)
    json.dump(dict(src_names=new_names, plan_docs=int(N - (j_suf - i_pre - 1) + n_int), swap=sw), open(f"{a.out}/swap.json", "w"), indent=1)
    print(json.dumps(sw, indent=1), f"{time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
