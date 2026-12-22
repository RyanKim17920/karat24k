#!/usr/bin/env python3
"""Build the packed SFT pool (sft_full, 6.19B tokens) from the parsed records.
  index <src...> : per source, one row per record in file order: ukey, pkey (key of all user turns), n_on, n_off (tokens per mode), think,
                   tools, keep (both decontamination masks) -> $SFT_WORK/index/<src>.npz
  select         : RL keys again ($RL_UKEYS, the later and larger set), val split (bits of ukey above 20, modulo 100 == 0), prompt dedup across
                   sources (priority = CFG order), token budget per source, mode, pair and flag-omission policy, weighted sample of the tail
                   (last 10%) -> $SFT_WORK/build/plan.npz and plan.json
  render         : tokenize every planned document (chat_records) -> $SFT_WORK/build/shards/*.npz
  pack           : best-fit decreasing into 32,768-token windows (documents whole, <|pad|> 32754 with mask 0), shuffled main windows, then
                   shuffled tail windows -> $SFT_FULL/{train,val}.bin, *_mask.bin, *_docs.npy (window, offset, len, src, mode, flag) and pack.json
Usage: SFT_RECS=<dir> SFT_WORK=<dir> SFT_FULL=<dir> RL_UKEYS=<npy> TOKJ=<json> build.py index <src>... | select | render | pack | sources"""
import bisect
import collections
import glob
import hashlib
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../common"))
import chat_records as K
from settings import WINDOW as WIN, recipe, workers

RECIPE = recipe(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); SELECT = RECIPE["select"]; SEED = SELECT["seed"]; NPROC = workers()
RECS, WORK, OUT = os.environ.get("SFT_RECS", ""), os.environ.get("SFT_WORK", ""), os.environ.get("SFT_FULL", "")
IDX, DEC, BD = f"{WORK}/index", f"{WORK}/decon", f"{WORK}/build"
# name: block, budget tokens (None = all), policy, flag-default (mode a doc may omit its flag for; None = never omit), p_pair, maxlen.
# The order is the priority of the prompt dedup.
CFG = {n: (s["block"], s["tokens"], s["policy"], s["flag_default"], s["pair_share"], s["max_tokens"] or WIN) for n, s in RECIPE["sources"].items()}
OLDER_GENERATORS = {"sci_so", "compprog"}  # generator older than 2026: tail weight 1, like the pub_* sources
DROP = {"pub_oci", "qcn_code", "minimax_code"}  # selected, then removed: they still take part in the random draws and the prompt dedup
TAILW = SELECT["tail_weight"]["block"]  # tail weights: these blocks first, then the sources of 2026, then the rest
VAL_CAP = SELECT["val_token_cap"]
EPOCH2 = {"math_v4_cot", "sci_vendor", "if_chat_v4", "chat_v4"}  # may use their documents twice to reach the budget
# Prompts shared on purpose: tool-use form of the math_v4_cot problems, no-think twins of pub_st2_think, non-thinking twins of glm52_think
NODEDUP = {"math_v4_tir", "pub_st2_instruct", "glm52_code"}
MAXREP = SELECT["answers_per_prompt"]["default"]  # responses kept per prompt within one source
MAXREP_SRC = SELECT["answers_per_prompt"]["source"]  # cc_human: one submission per language


def h64(s): return int.from_bytes(hashlib.blake2b(s.encode("utf-8", "replace"), digest_size=8).digest(), "little")


def files_of(src): return sorted(glob.glob(f"{RECS}/{src}/p*.jsonl"))


# ------------------------------------------------------------------------------------------------ index
def _index_file(args):
    src, f = args; U, P, NO, NF, TH, NT, GM = [], [], [], [], [], [], []
    with open(f) as fh:
        for l in fh:
            r = json.loads(l); m = r["meta"]; us = [t["content"] for t in r["turns"] if t["role"] == "user"]
            U.append(int(m["ukey"])); P.append(h64("\x1f".join(us))); NO.append(m["n32_on"]); NF.append(m["n32_off"]); TH.append(m["think"]); NT.append(bool(r.get("tools")))
            GM.append({"on": 1, "off": 0}.get(m.get("mode"), -1) * 3 + {"on": 1, "off": 0, None: 2}.get(m.get("flag"), 2) if "mode" in m else -1)
    return f, np.array(U, np.uint64), np.array(P, np.uint64), np.array(NO, np.int32), np.array(NF, np.int32), np.array(TH, bool), np.array(NT, bool), np.array(GM, np.int8)


def index(srcs):
    os.makedirs(IDX, exist_ok=True)
    with Pool(NPROC) as pool:
        for src in srcs:
            fs = files_of(src); parts = pool.map(_index_file, [(src, f) for f in fs])
            cat = lambda k: np.concatenate([p[k] for p in parts]) if parts else np.zeros(0)
            fid = np.concatenate([np.full(len(p[1]), i, np.int32) for i, p in enumerate(parts)]); line = np.concatenate([np.arange(len(p[1]), dtype=np.int32) for p in parts])
            keep = np.ones(len(fid), bool)
            for m in () if src == "karat_identity" else ("keep", "keep_x"):  # the handwritten identity set has no masks
                k = np.load(f"{DEC}/{src}/{m}.npy"); assert len(k) == len(fid), (src, m, "mask and records differ", len(k), len(fid)); keep &= k
            np.savez(f"{IDX}/{src}.npz", ukey=cat(1), pkey=cat(2), n_on=cat(3), n_off=cat(4), think=cat(5), tools=cat(6), given=cat(7), fid=fid, line=line, keep=keep)
            print(f"[index] {src}: {len(fid):,} recs, keep {keep.sum():,}, tok_on {cat(3).sum()/1e9:.3f}B tok_off {cat(4).sum()/1e9:.3f}B", flush=True)


# ------------------------------------------------------------------------------------------------ select
def select():
    import rl_holdout as RL
    K.check_rl_keys(RL)
    rng = np.random.default_rng(SEED); rlk = RL.rl_ukeys(); seen = {}; rep = collections.Counter(); rows = []; stats = {}; gflag = {}
    for src, (blk, bud, pol, fdef, ppair, maxlen) in CFG.items():
        Z = dict(np.load(f"{IDX}/{src}.npz")); n = len(Z["fid"]); C = collections.Counter(); C["recs"] = n   # dict: NpzFile re-reads the array on every access
        ok = Z["keep"].copy(); C["drop_decon"] = int((~ok).sum())
        if rlk:
            rl = np.array([int(u) in rlk for u in Z["ukey"]]); C["drop_rl_keys"] = int((rl & ok).sum()); ok &= ~rl
        L = np.maximum(Z["n_on"], Z["n_off"]); lo = L > maxlen; C["drop_len_cap"] = int((lo & ok).sum()); ok &= ~lo
        isval = ((Z["ukey"] >> np.uint64(20)) % np.uint64(100)) == 0   # not ukey % 100: the partition and the RL hold-out already use ukey % 4 and % 50
        order = rng.permutation(n); tok = 0; vtok = 0; okl = ok.tolist(); pkl = Z["pkey"].tolist(); thl = Z["think"].tolist(); nonl = Z["n_on"].tolist(); noffl = Z["n_off"].tolist()
        fidl = Z["fid"].tolist(); linel = Z["line"].tolist(); vall = isval.tolist(); gl = Z["given"].tolist(); mrep = MAXREP_SRC.get(src, MAXREP)
        for i in order:
            if not okl[i]: continue
            pk = pkl[i] if src not in NODEDUP else (pkl[i], src)
            if pk in seen and seen[pk] != src: C["drop_dup_xsource"] += 1; continue
            if pk in seen and src != "karat_identity":
                rep[pk] += 1
                if rep[pk] > mrep: C["drop_rep_within_source"] += 1; continue
            th = thl[i]; u = rng.random()
            if pol == "given": g_ = gl[i]; modes = ["on" if g_ // 3 == 1 else "off"]; gflag[(src, fidl[i], linel[i])] = ["off", "on", "none"][g_ % 3]
            elif pol == "on": modes = ["on" if th else "off"]
            elif pol == "off": modes = ["off"]
            elif pol == "on_pairoff": modes = (["on", "off"] if u < ppair and noffl[i] <= 4096 else ["on"]) if th else ["off"]
            elif pol in ("mix50", "mix40"):
                pon = 0.5 if pol == "mix50" else 0.4; m0 = "on" if (th and u < pon) else "off"
                modes = [m0, "off" if m0 == "on" else "on"] if (th and rng.random() < ppair) else [m0]
            elif pol == "off_pairon": modes = ["off", "on"] if (th and u < ppair) else ["off"]
            ln = [noffl[i] if m == "off" else nonl[i] for m in modes]
            if vall[i]:
                if vtok < VAL_CAP:
                    for m, l_ in zip(modes, ln): rows.append((src, fidl[i], linel[i], m, "val", l_, pkl[i])); vtok += l_
                    seen.setdefault(pk, src)
                else: C["drop_val_prompt"] += 1
                continue
            if bud is not None and tok >= bud: C["unused_over_budget"] += 1; continue
            seen.setdefault(pk, src)
            for m, l_ in zip(modes, ln): rows.append((src, fidl[i], linel[i], m, "train", l_, pkl[i])); tok += l_
            C["prompts"] += 1; C["paired_prompts"] += len(modes) > 1
        if src in EPOCH2 and bud is not None and tok < bud:   # source exhausted: second pass over its own train documents
            mine = [r for r in rows if r[0] == src and r[4] == "train"]; e2 = 0
            for j in rng.permutation(len(mine)):
                if tok >= bud: break
                rows.append(mine[j]); tok += mine[j][5]; e2 += mine[j][5]
            C["epoch2_tok"] = e2
        C["train_tok"] = tok; C["val_tok"] = vtok
        avail = int(np.where(ok & ~isval, L, 0).sum()); C["avail_tok_max_mode"] = avail
        stats[src] = dict(C); print(f"[select] {src:18s} {blk:10s} train {tok/1e9:.3f}B (budget {bud/1e9 if bud else 'all'}) val {vtok/1e6:.1f}M avail~{avail/1e9:.3f}B {dict(C)}", flush=True)
    # flags: default per doc = its mode; omit for a share of all train docs, only where the doc's mode == the source's flag-default
    rows = [r for r in rows if r[0] not in DROP]
    for d_ in DROP: stats.setdefault(d_, {})["dropped_from_mix"] = True
    assert max(map(len, CFG)) <= 20, "the plan cuts source names at 20 characters"
    R = np.array(rows, dtype=[("src", "U20"), ("fid", "i4"), ("line", "i4"), ("mode", "U5"), ("split", "U5"), ("len", "i4"), ("pkey", "u8")])
    ntr = int((R["split"] == "train").sum())
    elig = np.array([CFG[s][3] is not None and m == CFG[s][3] for s, m in zip(R["src"], R["mode"])]) & (R["split"] == "train")
    pomit = min(1.0, SELECT["flag_omission_share"] * ntr / max(1, elig.sum())); omit = elig & (rng.random(len(R)) < pomit)
    # pairs must carry flags (both modes of a prompt shown explicitly)
    mm = collections.defaultdict(set)
    for pk_, m_ in zip(R["pkey"].tolist(), R["mode"].tolist()): mm[pk_].add(m_)
    paired = np.array([len(mm[pk_]) > 1 for pk_ in R["pkey"].tolist()])
    omit &= ~paired
    flag = np.where(omit, "none", R["mode"]).astype("U5")
    for j, (s, f, l) in enumerate(zip(R["src"], R["fid"], R["line"])):
        if s == "karat_identity": flag[j] = gflag[(s, int(f), int(l))]
    # tail: weighted sample without replacement of train docs, a share of the train tokens
    tr = np.flatnonzero(R["split"] == "train"); W = SELECT["tail_weight"]
    w = np.array([TAILW.get(CFG[s][0], W["source_of_2026"] if not s.startswith("pub_") and s not in OLDER_GENERATORS else W["other"]) for s in R["src"][tr]])
    g = rng.gumbel(size=len(tr)) + np.log(w); o = tr[np.argsort(-g)]; cs = np.cumsum(R["len"][o]); tail = np.zeros(len(R), bool); tail[o[cs <= SELECT["tail_share"] * R["len"][tr].sum()]] = True
    os.makedirs(BD, exist_ok=True)
    np.savez(f"{BD}/plan.npz", plan=R, flag=flag, tail=tail)
    json.dump(dict(stats=stats, cfg={k: list(v) for k, v in CFG.items()}, flag_omit_prob=pomit, docs=len(R), train_docs=ntr), open(f"{BD}/plan.json", "w"), indent=1)
    summarize(R, flag, tail)


def summarize(R, flag, tail):
    tr = R["split"] == "train"; T = R["len"][tr].sum(); blk = collections.Counter(); src = collections.Counter()
    for s, l in zip(R["src"][tr], R["len"][tr]): blk[CFG[s][0]] += int(l); src[s] += int(l)
    print("TOTAL train tokens", f"{T/1e9:.3f}B docs {tr.sum():,}", flush=True)
    for b, v in blk.most_common(): print(f"  {b:12s} {v/1e9:.3f}B {100*v/T:.1f}%")
    on = (R["mode"] == "on") & tr; print(f"  ON by docs {on.sum()/tr.sum():.3f}  ON by tokens {R['len'][on].sum()/T:.3f}  no-flag docs {(flag[tr]=='none').mean():.3f}  tail tok {R['len'][tail].sum()/T:.3f}")
    k = collections.defaultdict(set)
    for pk_, m_, sp in zip(R["pkey"].tolist(), R["mode"].tolist(), R["split"].tolist()):
        if sp == "train": k[pk_].add(m_)
    print(f"  prompts {len(k):,} in both modes {sum(len(v) > 1 for v in k.values()):,} ({sum(len(v) > 1 for v in k.values())/len(k):.3f})", flush=True)


# ------------------------------------------------------------------------------------------------ render
def _render(args):
    src, fpath, items, sid = args   # items: [(plan row idx, line, mode, flag)]
    want = collections.defaultdict(list)
    for j, line, mode, flag in items: want[line].append((j, mode, flag))
    segs, idx = [], []
    with open(fpath) as fh:
        for ln, l in enumerate(fh):
            if ln not in want: continue
            r = json.loads(l)
            for j, mode, flag in want[ln]:
                fl = None if flag == "none" else flag
                S = K.segments(r, mode, fl); assert S is not None, (src, ln); segs.append(S); idx.append(j)
    enc = K.encode_many(segs)
    ids = np.concatenate([e[0] for e in enc]) if enc else np.zeros(0, np.uint16); mk = np.concatenate([e[1] for e in enc]) if enc else np.zeros(0, np.uint8)
    lens = np.array([len(e[0]) for e in enc], np.int64)
    out = f"{BD}/shards/{sid}.npz"; np.savez(out, ids=ids, mask=mk, lens=lens, idx=np.array(idx, np.int64)); return out, int(lens.sum()), len(idx)


def render():
    Z = np.load(f"{BD}/plan.npz"); R = Z["plan"]; flag = Z["flag"]; os.makedirs(f"{BD}/shards", exist_ok=True)
    for f in glob.glob(f"{BD}/shards/*.npz"): os.remove(f)
    jobs = collections.defaultdict(list)
    for j, (s, fid, line, mode) in enumerate(zip(R["src"], R["fid"], R["line"], R["mode"])): jobs[(s, int(fid))].append((j, int(line), str(mode), str(flag[j])))
    tasks = []; sid = 0
    for (s, fid), it in jobs.items():
        fs = files_of(s)
        for k in range(0, len(it), 20000): tasks.append((s, fs[fid], it[k:k + 20000], f"s{sid:05d}")); sid += 1
    t0 = time.time(); tot = 0
    with Pool(NPROC) as pool:
        for i, (o, n, d) in enumerate(pool.imap_unordered(_render, tasks)):
            tot += n
            if i % 50 == 0: print(f"[render] {i+1}/{len(tasks)} {tot/1e9:.3f}B {time.time()-t0:.0f}s", flush=True)
    print(f"[render] DONE {tot:,} tokens {time.time()-t0:.0f}s", flush=True)


# ------------------------------------------------------------------------------------------------ pack
def ffd(lens):
    """best-fit decreasing -> window id per doc"""
    order = np.argsort(-lens, kind="stable"); win = np.zeros(len(lens), np.int64); caps = []; ids = []; rem = []   # caps sorted ascending (remaining, wid)
    for d in order:
        L = int(lens[d]); k = bisect.bisect_left(caps, (L, -1))
        if k < len(caps):
            c, w = caps.pop(k); win[d] = w; c -= L; rem[w] = c
            if c > 0: bisect.insort(caps, (c, w))
        else:
            w = len(rem); rem.append(WIN - L); win[d] = w
            if WIN - L > 0: bisect.insort(caps, (WIN - L, w))
    return win, len(rem)


def pack():
    Z = np.load(f"{BD}/plan.npz"); R = Z["plan"]; flag = Z["flag"]; tail = Z["tail"]; t0 = time.time()
    N = len(R); lens = np.zeros(N, np.int64); where = [None] * N; shards = sorted(glob.glob(f"{BD}/shards/*.npz")); data = []
    for si, f in enumerate(shards):
        S = np.load(f); off = np.r_[0, np.cumsum(S["lens"])[:-1]]; data.append((S["ids"], S["mask"]))
        for j, o, l in zip(S["idx"], off, S["lens"]): lens[j] = l; where[j] = (si, int(o))
    assert all(w is not None for w in where), "unrendered docs"
    assert lens.max() <= WIN, lens.max()
    srcs = list(CFG); sid = np.array([srcs.index(s) for s in R["src"]], np.uint8)
    modes = {"on": 1, "off": 0}; fl = {"on": 1, "off": 0, "none": 2}
    os.makedirs(OUT, exist_ok=True); rng = np.random.default_rng(SEED + 1)
    # ---- train
    tr = np.flatnonzero(R["split"] == "train"); parts = [("main", tr[~tail[tr]]), ("tail", tr[tail[tr]])]
    wins = []
    for name, docs in parts:
        w, nw = ffd(lens[docs]); perm = rng.permutation(nw); wins.append((docs, perm[w], nw))
    NW = sum(x[2] for x in wins)
    tb = np.memmap(f"{OUT}/train.bin", dtype=np.uint16, mode="w+", shape=(NW * WIN,)); tm = np.memmap(f"{OUT}/train_mask.bin", dtype=np.uint8, mode="w+", shape=(NW * WIN,))
    tb[:] = K.PAD; tm[:] = 0
    DOC = []; base = 0
    for docs, wid, nw in wins:
        fill = np.zeros(nw, np.int64)
        for d, w in zip(docs, wid):
            si, o = where[d]; L = int(lens[d]); p = (base + int(w)) * WIN + int(fill[w])
            tb[p:p + L] = data[si][0][o:o + L]; tm[p:p + L] = data[si][1][o:o + L]
            DOC.append((base + int(w), int(fill[w]), L, sid[d], modes.get(str(R["mode"][d]), 9), fl.get(str(flag[d]), 3))); fill[w] += L
        base += nw
    tb.flush(); tm.flush()
    DOC = np.array(sorted(DOC), dtype=[("window", "i8"), ("offset", "i4"), ("len", "i4"), ("src", "u1"), ("mode", "u1"), ("flag", "u1")])
    np.save(f"{OUT}/train_docs.npy", DOC)
    # ---- val (unpacked, EOS-separated docs; same doc table)
    va = np.flatnonzero(R["split"] == "val"); va = va[np.argsort(sid[va], kind="stable")]
    vb = np.concatenate([data[where[d][0]][0][where[d][1]:where[d][1] + lens[d]] for d in va]); vm = np.concatenate([data[where[d][0]][1][where[d][1]:where[d][1] + lens[d]] for d in va])
    vb.tofile(f"{OUT}/val.bin"); vm.tofile(f"{OUT}/val_mask.bin")
    VD = np.array([(0, int(o), int(lens[d]), sid[d], modes.get(str(R["mode"][d]), 9), fl.get(str(flag[d]), 3)) for d, o in zip(va, np.r_[0, np.cumsum(lens[va])[:-1]])], dtype=DOC.dtype)
    np.save(f"{OUT}/val_docs.npy", VD)
    meta = dict(windows=NW, main_windows=wins[0][2], tail_windows=wins[1][2], train_slots=NW * WIN, train_tokens_real=int(DOC["len"].sum()),
                fill_rate=float(DOC["len"].sum() / (NW * WIN)), val_tokens=int(len(vb)), val_docs=int(len(va)), src_names=srcs, wall_s=round(time.time() - t0))
    json.dump(meta, open(f"{BD}/pack.json", "w"), indent=1); print("PACK", json.dumps(meta), flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "sources": print(" ".join(CFG))
    elif cmd == "index": index(sys.argv[2:])
    elif cmd == "select": select()
    elif cmd == "render": render()
    elif cmd == "pack": pack()
