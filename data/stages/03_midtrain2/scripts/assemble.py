#!/usr/bin/env python
"""Build the midtrain-2 files of one stage from the source pools.

    assemble.py plan  --stage 1 --out DIR --pools DIR     choose documents and pack them into rows  -> work/plan.npz, work/plan.json
    assemble.py prune --stage 1 ...                       drop the documents of inputs/removals_s1 and pack again, same documents per file
    assemble.py write --stage 1 ...                       tokenize                                   -> train_<T>.bin, val.bin, *_docsrc.npy, *_docs.npz

Stage 1 writes train_2k and train_4k to DIR/midtrain2_s1, stage 2 writes train_8k, train_16k and train_32k to DIR/midtrain2_s2. Stage 2 reads the
plan and the validation documents of stage 1, so stage 1 comes first and its val.bin must be written before stage 2 is planned.

A pool is a folder with pool.bin (GPT-2 ids), index.npz (start, ntok, n32, key, tag per document), stats.json, removals/*.npy and
remove_docs.npy. n32 is the length in tokens of this repository's tokenizer, EOS included. "<pool>@<label>" in a composition is a subset of a
pool, by tag or by length.

Selection, per entry of the composition. Candidates are the documents of the pool without
  - the removals of removed(),
  - documents whose prompt is an RL prompt (pools with key_kind ukey, keys in data/common/rl_ukeys.npy),
  - documents already taken by an earlier entry of the same kgroup (pools that were cut from the same file),
  - every validation document of the two holdout mixes in inputs/, and in stage 2 those of stage 1.
With "fresh", documents that stage 1 trains on are left out too, if enough others remain. Then a random subset up to the token target is taken.
Pools without such validation documents get their own, in the order of a hash.

Packing. Every row has exactly T tokens and holds whole documents, each ending in EOS. A row is opened with the longest remaining document and
filled with the longest one that fits. The rest is EOS. Rows and the documents inside a row are shuffled. A file is rows x T tokens plus 2
EOS, so windows of T + 2 tokens at stride T never cut a document.

*_docsrc.npy holds the source of each document: its index in "pools" of plan.json, or 255 for the EOS run that fills a row."""
import argparse, bisect, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; INPUTS = HERE.parent / "inputs"; DATA = HERE.parents[2]; sys.path.insert(0, str(DATA / "common"))
from settings import EOS, WINDOW  # noqa: E402

FILL = 255                                                                            # source id of the EOS run that fills a row
FILES = {1: {"2k": 2048, "4k": 4096}, 2: {"8k": 8192, "16k": 16384, "32k": WINDOW}}  # file -> row length T
MAXLEN = {1: 4096, 2: WINDOW}                                                         # longest document, unless the composition sets maxlen
# Removal files per pool. remove_docs.npy is another, stricter benchmark filter. It is only counted (restored_vs_strict).
POOL_REMOVALS = {n: p["removals"] for n, p in json.load(open(HERE.parent / "sources.lock.json"))["pools"].items()}


def base(name): return name.split("@")[0]


def pool_removals(pools, name):
    """the removal files of a pool. All that sources.lock.json lists must exist: without one, removed documents would come back."""
    files = [Path(pools, name, "removals", f) for f in POOL_REMOVALS[name]]; missing = [str(f) for f in files if not f.exists()]
    if missing: sys.exit(f"pool {name}: removal files listed in sources.lock.json are missing: " + " ".join(missing))
    return files


def removed(pools, name, removal_dirs):
    """ids of the documents of a pool that its own filters or one of the recorded decontamination passes removed"""
    n = base(name); parts = pool_removals(pools, n) + [f for d in removal_dirs for f in sorted(d.glob(f"{n}.*.npy"))]
    return np.unique(np.concatenate([np.load(f) for f in parts])).astype(np.int64) if parts else np.zeros(0, np.int64)


def order_hash(key, start): return int.from_bytes(hashlib.blake2b(f"{key}:{start}".encode(), digest_size=8).digest(), "little")


def stage_dir(out, stage): return Path(out, f"midtrain2_s{stage}")


def heldout_docs(a):
    """pool -> validation documents of the two holdout mixes and, in stage 2, of stage 1"""
    sets = [(json.load(open(INPUTS / m / "pools.json")), INPUTS / m / "val_docs.npz") for m in ("holdout_mix_a", "holdout_mix_b")]
    if a.stage == 2: s1 = stage_dir(a.out, 1); sets.append((json.load(open(s1 / "work/plan.json"))["pools"], s1 / "val_docs.npz"))
    out = {}
    for names, path in sets:
        Z = np.load(path)
        for p, d in zip(Z["pid"], Z["doc"]):
            if p != FILL: out.setdefault(base(names[int(p)]), set()).add(int(d))
    return {k: np.asarray(sorted(v), np.int64) for k, v in out.items()}


def stage1_docs(a):
    """pool -> documents that stage 1 trains on"""
    work = stage_dir(a.out, 1) / "work"; names = json.load(open(work / "plan.json"))["pools"]; Z = np.load(work / "plan.npz"); out = {}
    for f in FILES[1]:
        pid, doc = Z[f"{f}_pid"], Z[f"{f}_doc"]
        for p in np.unique(pid[pid != FILL]):
            b = base(names[int(p)]); out[b] = np.union1d(out.get(b, np.zeros(0, np.int64)), doc[pid == p].astype(np.int64))
    return out


# ------------------------------------------------------------------------------------------------ plan
def plan(a):
    C = json.load(open(INPUTS / f"composition_s{a.stage}.json")); P = C["pools"]; names = sorted(P); assert len(names) < FILL
    assert all(base(n) == P[n].get("base", n) for n in names)
    rng = np.random.default_rng(C["seed"]); none = np.zeros(0, np.int64)
    dirs = [INPUTS / "holdout_mix_b/removals"] + ([INPUTS / "removals_s1"] if a.stage == 2 else [])
    held = heldout_docs(a); s1_used = stage1_docs(a) if a.stage == 2 else {}
    rl_keys = np.load(a.rl_ukeys).astype(np.uint64); assert len(rl_keys)
    index = {b: dict(np.load(Path(a.pools, b, "index.npz"))) for b in {base(n) for n in names}}
    stats = {b: json.load(open(Path(a.pools, b, "stats.json"))) for b in index}

    def has_tag(n):
        tag = index[base(n)]["tag"]
        return np.isin(tag, [stats[base(n)]["tags"].index(t) for t in P[n]["tags"]]) if P[n].get("tags") else np.ones(len(tag), bool)

    def fits(n):
        n32 = index[base(n)]["n32"]
        return (n32 <= P[n].get("maxlen", MAXLEN[a.stage])) & (n32 >= P[n].get("minlen", 0))

    # keys held out in a sibling pool of the kgroup: the same source document must not train from there
    held_keys = {}
    for n in names:
        g = P[n].get("kgroup")
        if g and base(n) in held: held_keys[g] = np.union1d(held_keys.get(g, np.zeros(0, np.uint64)), index[base(n)]["key"][held[base(n)]].astype(np.uint64))
    # effective target = what the pool can give. A token target far above the pool size means "the whole pool".
    eff = {}
    for n in names:
        ok = has_tag(n) & fits(n); ok[removed(a.pools, n, dirs)] = False
        eff[n] = min(P[n]["tokens"], P[n]["max_epochs"] * int(index[base(n)]["n32"][ok].sum()))
    eff_total = sum(eff.values())

    taken, sel, val, info = {}, [], [], {}
    for pid, n in enumerate(names):
        b, g, I, S = base(n), P[n].get("kgroup"), index[base(n)], stats[base(n)]; n32 = I["n32"].astype(np.int64); own = held.get(b, none)
        ok = has_tag(n); rem = removed(a.pools, n, dirs); ok[rem] = False; n_dup = n_rl = n_s1 = 0
        if g in taken: dup = np.isin(I["key"], taken[g]) & ok; n_dup = int(dup.sum()); ok &= ~dup
        if g in held_keys:
            mine = np.zeros(len(n32), bool); mine[own] = True
            dup = np.isin(I["key"], held_keys[g]) & ok & ~mine; n_dup += int(dup.sum()); ok &= ~dup
        if S.get("key_kind") == "ukey": rl = np.isin(I["key"], rl_keys) & ok; n_rl = int(rl.sum()); ok &= ~rl
        ok &= fits(n)   # after the key filters, so their counts in plan.json include documents of any length
        if P[n].get("fresh"):
            fresh = ok.copy(); fresh[s1_used.get(b, none)] = False
            if int(n32[fresh].sum()) >= P[n]["tokens"] * 1.05: n_s1 = int((ok & ~fresh).sum()); ok = fresh
        cand = np.flatnonzero(ok); hv = np.array([order_hash(int(I["key"][i]), int(I["start"][i])) for i in cand], np.uint64)
        order = cand[np.argsort(hv, kind="stable")]
        if g: taken[g] = np.union1d(taken.get(g, np.zeros(0, np.uint64)), I["key"][cand].astype(np.uint64))
        if b in held: vd = np.sort(np.intersect1d(own, cand)); rest_docs = order[~np.isin(order, own)]
        else:
            quota = min(C["val_tokens"] * eff[n] / eff_total, 0.04 * n32[cand].sum())
            nv = min(int(np.searchsorted(np.cumsum(n32[order]), quota)) + (quota > 0), len(order) // 20) if len(order) >= 20 else 0
            vd = np.sort(order[:nv]); rest_docs = order[nv:]
        tr = np.sort(rest_docs); avail = int(n32[tr].sum()); target = P[n]["tokens"]
        if target > avail * P[n]["max_epochs"]: target = avail * P[n]["max_epochs"]; print(f"{n}: target above the pool size, capped at {target:.4g} tokens")
        full = int(target // avail) if avail else 0
        perm = tr[rng.permutation(len(tr))]; k = int(np.searchsorted(np.cumsum(n32[perm]), target - full * avail))
        pk = np.concatenate([np.tile(tr, full), np.sort(perm[:k])]).astype(np.int64)
        sel.append(np.stack([np.full(len(pk), pid), pk, n32[pk]], 1)); val.append(np.stack([np.full(len(vd), pid), vd, n32[vd]], 1))
        strict = np.load(f) if (f := Path(a.pools, b, "remove_docs.npy")).exists() else none; back = np.setdiff1d(strict, rem)
        info[n] = dict(block=S["block"], docs_pool=len(n32), removed_decon_filters=len(rem), removed_rl_ukeys=n_rl, val_docs=len(vd), val_tokens=int(n32[vd].sum()),
                       available_tokens=avail, target_tokens=int(P[n]["tokens"]), selected_tokens=int(n32[pk].sum()), selected_docs=len(pk),
                       epochs=round(float(n32[pk].sum()) / max(avail, 1), 4), unique_docs=len(np.unique(pk)),
                       restored_vs_strict=dict(docs=len(back), tok32k=int(n32[back].sum()), strict_removed_docs=len(strict)),
                       holdout_block=C["blocks"].get(n, S["block"]), base=b, tags=P[n].get("tags"), removed_kgroup_dup=n_dup)
        if a.stage == 2: info[n].update(removed_s1_used=n_s1, minlen=P[n].get("minlen", 0), maxlen=P[n].get("maxlen", MAXLEN[2]))
        print(n, json.dumps(info[n]), flush=True)
    A = np.concatenate(sel).astype(np.int64); V = np.concatenate(val).astype(np.int64); L = FILES[a.stage]
    part = assign_files(A, list(L.values()), C["stage_frac"], rng); rows = {f: pack(A[part == i], T, rng) for i, (f, T) in enumerate(L.items())}
    J = dict(composition=C, pools=names, pool_base={n: base(n) for n in names}, info=info,
             stage_doc_tokens={f: int(A[part == i, 2].sum()) for i, f in enumerate(L)}, **totals(rows, V, L))
    save_plan(a, rows, V, J)


def totals(rows, V, L):
    tok = {f: int(R["len"].sum()) for f, R in rows.items()}
    return dict(phase_tokens=tok, phase_pad_tokens={f: int(R["len"][R["pid"] == FILL].sum()) for f, R in rows.items()},
                phase_rows={f: tok[f] // L[f] for f in rows}, val_tokens=int(V[:, 2].sum()), val_docs=len(V))


def save_plan(a, rows, V, J):
    work = stage_dir(a.out, a.stage) / "work"; work.mkdir(parents=True, exist_ok=True)
    np.savez(work / "plan.npz", **{f"{f}_{k}": v for f, R in rows.items() for k, v in R.items()}, val=V)
    with open(work / "plan.json", "w") as f: json.dump(J, f, indent=1)
    print({k: J[k] for k in ("phase_tokens", "phase_pad_tokens", "phase_rows", "val_tokens", "val_docs")}, flush=True)


def assign_files(A, Ls, frac, rng):
    """File index per row of A (pool, document, length). frac = token share per file. Length classes are placed longest first. A document can go
    to any file whose row length holds it, with a probability proportional to what that file still needs. So short documents of every pool are spread over
    all files. Documents of 4k to 16k tokens stay out of the 32k file: its rows hold one document above 16k, filled up with short ones."""
    frac = np.asarray(frac, float); assert len(frac) == len(Ls) and abs(frac.sum() - 1) < 1e-6
    Ls = np.array(Ls); left = frac * float(A[:, 2].sum()); out = np.full(len(A), -1, np.int64); edges = [0, *Ls]; last = len(Ls) - 1
    for c in range(last, -1, -1):
        idx = np.flatnonzero((A[:, 2] > edges[c]) & (A[:, 2] <= edges[c + 1]))
        if not len(idx): continue
        files = np.arange(c, len(Ls))
        if 0 < c < last and Ls[c] > 4096: files = files[files != last]
        w = np.clip(left[files], 0, None); need = float(A[idx, 2].sum())
        assert w.sum() >= need * 0.999 or c == 0, f"the files cannot hold the documents up to {Ls[c]} tokens: {need:.4g} needed, {w.sum():.4g} left"
        pick = files[rng.choice(len(files), size=len(idx), p=w / w.sum())]; out[idx] = pick
        for s in files: left[s] -= float(A[idx[pick == s], 2].sum())
    assert (out >= 0).all()
    return out


def pack(A, T, rng):
    """documents (pool, document, length) -> shuffled rows of T tokens as flat arrays pid, doc, len, with pid FILL for the fill of a row"""
    A = A[rng.permutation(len(A))]; L = A[:, 2]; by_len = {}
    for i in np.argsort(-L, kind="stable"): by_len.setdefault(int(L[i]), []).append(int(i))
    keys = sorted(by_len); flat = []; bounds = [0]
    while keys:
        free = T; members = []
        while (j := bisect.bisect_right(keys, free) - 1) >= 0:
            n = keys[j]; members.append(by_len[n].pop()); free -= n
            if not by_len[n]: del by_len[n]; keys.pop(j)
        flat += [tuple(A[members[q]]) for q in rng.permutation(len(members))]
        if free: flat.append((FILL, -1, free))
        bounds.append(len(flat))
    order = rng.permutation(len(bounds) - 1); F = np.array(flat, np.int64).reshape(-1, 3)
    F = F[np.concatenate([np.arange(bounds[r], bounds[r + 1]) for r in order])] if len(order) else F
    assert F[:, 2].sum() == len(order) * T
    return dict(pid=F[:, 0].copy(), doc=F[:, 1].copy(), len=F[:, 2].copy())


# ------------------------------------------------------------------------------------------------ prune
def prune(a):
    work = stage_dir(a.out, a.stage) / "work"; J = json.load(open(work / "plan.json")); Z = np.load(work / "plan.npz"); L = FILES[a.stage]
    assert "prunes" not in J, "this plan is already pruned, run plan again first"
    rng = np.random.default_rng(J["composition"]["seed"] + 1); names = J["pools"]
    dirs = [INPUTS / "holdout_mix_b/removals"] + [INPUTS / f"removals_s{s}" for s in range(1, a.stage + 1)]
    rem = {i: set(removed(a.pools, n, dirs).tolist()) for i, n in enumerate(names)}; rows, dropped = {}, {}
    for f, T in L.items():
        pid, doc, ln = (Z[f"{f}_{k}"] for k in ("pid", "doc", "len")); real = pid != FILL
        keep = np.array([p != FILL and int(d) not in rem[int(p)] for p, d in zip(pid, doc)], bool)
        dropped[f] = int((real & ~keep).sum()); rows[f] = pack(np.stack([pid[keep], doc[keep], ln[keep]], 1), T, rng)
    V = Z["val"]; keep = np.array([int(d) not in rem[int(p)] for p, d, _ in V], bool); dropped["val"] = int((~keep).sum()); V = V[keep]
    for i, n in enumerate(names):
        J["info"][n]["selected_tokens"] = sum(int(R["len"][R["pid"] == i].sum()) for R in rows.values())
        J["info"][n]["selected_docs"] = int(sum((R["pid"] == i).sum() for R in rows.values()))
    J.update(totals(rows, V, L)); J["prunes"] = [dropped]; print("dropped", dropped); save_plan(a, rows, V, J)


# ------------------------------------------------------------------------------------------------ write
def _init(pools, names, tokenizer):
    global _T, _G, _P
    import tiktoken
    from tokenizers import Tokenizer
    _T = Tokenizer.from_file(tokenizer); _T.encode_special_tokens = True; _T.no_padding(); _T.no_truncation(); _G = tiktoken.get_encoding("gpt2"); _P = []
    for n in names:
        I = np.load(Path(pools, base(n), "index.npz")); _P.append((np.memmap(Path(pools, base(n), "pool.bin"), np.uint16, "r"), I["start"], I["ntok"]))


def _write_docs(job):
    """decode the GPT-2 ids of some documents, encode them with the tokenizer and write them at their place in the file"""
    path, o, docs = job; out = np.memmap(path, np.uint16, "r+"); text = []
    for p, d, _ in docs:
        if p != FILL: ids, start, ntok = _P[p]; text.append(_G.decode(ids[start[d]:start[d] + ntok[d] - 1].tolist()))
    enc = iter(_T.encode_batch_fast(text, add_special_tokens=False))
    for p, d, n in docs:   # the file is filled with EOS, so EOS runs and the EOS after a document are already there
        if p != FILL:
            ids = next(enc).ids; assert len(ids) + 1 == n, f"pool {p}, document {d}: {len(ids) + 1} tokens, the index says {n}"
            out[o:o + n - 1] = ids
        o += n
    out.flush(); return len(docs)


def write(a):
    from multiprocessing import Pool
    out = stage_dir(a.out, a.stage); names = json.load(open(out / "work/plan.json"))["pools"]; Z = np.load(out / "work/plan.npz")
    with Pool(a.nproc, initializer=_init, initargs=(a.pools, names, str(a.tokenizer))) as pool:
        for f in a.files or [*FILES[a.stage], "val"]:
            R = Z["val"] if f == "val" else np.stack([Z[f"{f}_{k}"] for k in ("pid", "doc", "len")], 1); t0 = time.time()
            stem = "val" if f == "val" else f"train_{f}"; n = int(R[:, 2].sum()) + (0 if f == "val" else 2); path = out / f"{stem}.bin"
            np.memmap(path, np.uint16, "w+", shape=(n,))[:] = EOS
            off = np.r_[0, np.cumsum(R[:, 2])]
            # every job writes at its own offset, so the number of workers does not change the file
            for _ in pool.imap_unordered(_write_docs, [(path, int(off[s]), R[s:s + 4000]) for s in range(0, len(R), 4000)]): pass
            np.save(out / f"{stem}_docsrc.npy", R[:, 0].astype(np.uint8)); np.savez(out / f"{stem}_docs.npz", pid=R[:, 0], doc=R[:, 1], len=R[:, 2])
            print(f"{path}: {n:,} tokens, {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["plan", "prune", "write"]); ap.add_argument("--stage", type=int, choices=[1, 2], required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--pools", required=True); ap.add_argument("--nproc", type=int, default=os.cpu_count())
    ap.add_argument("--files", nargs="*", metavar="F", help="write only these, for example: val 2k")
    ap.add_argument("--rl-ukeys", default=DATA / "common/rl_ukeys.npy"); ap.add_argument("--tokenizer", default=DATA.parent / "tokenizer/tokenizer.json")
    a = ap.parse_args(); dict(plan=plan, prune=prune, write=write)[a.step](a)


if __name__ == "__main__": main()
