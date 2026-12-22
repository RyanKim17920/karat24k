#!/usr/bin/env python3
"""Rebalance the sft_full documents and add 3% pretraining replay.

Shares of real tokens, sft_full -> this mix: reasoning 43.56% -> 20%, replay 0 -> 3%, agentic unchanged (14.60%). Chat (with identity), if, code
and short_math are scaled up by one common factor to fill the rest. Documents are copied verbatim (tokens and loss mask) from the MAIN windows of
sft_full only. Replay documents are EOS-delimited documents of the pretraining stream from token 30e9 on (fetch_replay.py), with loss on every
token except the first. Packing: shuffled documents, first fit over the last 64 open windows, pad tail with mask 0, then a shuffle of the windows.
Usage: SFT_FULL=<dir> REPLAY=<output of fetch_replay.py> build_rebalanced.py <out_dir>      (windows, seed and shares: recipe.json)"""
import json
import os
import shutil
import sys
import time

import numpy as np

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../common"))
from settings import EOS, PAD, WINDOW as L, recipe

SRC, REPLAY = os.environ["SFT_FULL"], os.environ["REPLAY"]
OUT = sys.argv[1]; RECIPE = recipe(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))["rebalance"]; NW, SEED = RECIPE["windows"], RECIPE["seed"]
t0 = time.time(); rng = np.random.default_rng(SEED)
M = json.load(open(f"{SRC}/MANIFEST.json")); names = M["packing"]["src_names"]; main_w = M["packing"]["main_windows"]
blk_of = {i: ("chat" if M["sources"][n]["block"] == "identity" else M["sources"][n]["block"]) for i, n in enumerate(names)}
cur = {b: v["pct"] / 100 for b, v in M["blocks"].items()}; cur["chat"] += cur.pop("identity")
tgt = dict(RECIPE["shares"], agentic=cur["agentic"])
up = ("chat", "if", "code", "short_math"); f = (1 - sum(tgt.values())) / sum(cur[b] for b in up)
tgt.update({b: cur[b] * f for b in up}); assert abs(sum(tgt.values()) - 1) < 1e-9
budget = NW * L * RECIPE["overfill"]   # real tokens (a little under the slot count: packing waste)
print(f"[sft_rebalanced] current {json.dumps({k: round(v, 4) for k, v in cur.items()})}\n[sft_rebalanced] target  {json.dumps({k: round(v, 4) for k, v in tgt.items()})} (scale x{f:.4f}) | {NW} windows, budget {budget / 1e6:.1f}M tok", flush=True)

D = np.load(f"{SRC}/train_docs.npy"); D = D[D["window"] < main_w]
tok = np.memmap(f"{SRC}/train.bin", dtype=np.uint16, mode="r"); msk = np.memmap(f"{SRC}/train_mask.bin", dtype=np.uint8, mode="r")
docblk = np.array([blk_of[int(s)] for s in range(len(names))], dtype=object)[D["src"]]
sel = []   # (kind, start, len, src, mode, flag): kind 0 = sft doc, 1 = replay doc
for b in ("reasoning", "agentic", "chat", "if", "code", "short_math"):
    idx = np.where(docblk == b)[0]; idx = idx[rng.permutation(len(idx))]
    cs = np.cumsum(D["len"][idx].astype(np.int64)); n = int(np.searchsorted(cs, tgt[b] * budget)) + 1
    take = idx[:n]
    for i in take: sel.append((0, int(D["window"][i]) * L + int(D["offset"][i]), int(D["len"][i]), int(D["src"][i]), int(D["mode"][i]), int(D["flag"][i])))
    print(f"[sft_rebalanced] {b:10s} {n:7d} docs {int(cs[min(n, len(cs)) - 1]) / 1e6:8.1f}M tok (of {len(idx)} docs / {int(cs[-1]) / 1e6:.0f}M available)", flush=True)
need = int(tgt["replay"] * budget); got = 0; nrep = 0; skip = 0
pt = np.fromfile(REPLAY, dtype=np.uint16, count=4 * need); assert len(pt) == 4 * need, (REPLAY, "too short", len(pt), 4 * need)
e = np.where(pt == EOS)[0]; prev = 0
assert len(e) > 100, "no EOS in the replay chunk"
for x in e[1:]:   # start after the first EOS: docs = (prev EOS, this EOS]
    a_ = int(e[0]) + 1 if prev == 0 else prev; ln = int(x) + 1 - a_; prev = int(x) + 1
    if ln > L - 1 or ln < 16: skip += 1; continue
    sel.append((1, a_, ln, 255, 0, 0)); got += ln; nrep += 1
    if got >= need: break
assert got >= need, (got, need)
print(f"[sft_rebalanced] replay     {nrep:7d} docs {got / 1e6:8.1f}M tok ({skip} docs skipped: > window or < 16 tok)", flush=True)

order = rng.permutation(len(sel)); fill = []; wdocs = []; openw = []   # first fit over the last 64 open windows
for i in order:
    ln = sel[i][2]; placed = False
    for w in openw:
        if fill[w] + ln <= L: wdocs[w].append(i); fill[w] += ln; placed = True; break
    if not placed:
        fill.append(ln); wdocs.append([i]); openw.append(len(fill) - 1)
        if len(openw) > 64: openw.pop(0)
    openw = [w for w in openw if L - fill[w] >= 16]
nw_all = len(fill); print(f"[sft_rebalanced] packed into {nw_all} windows (fill {sum(fill) / (nw_all * L):.5f}); keeping {min(NW, nw_all)} of them, chosen at random", flush=True)
assert nw_all >= NW - 50, f"only {nw_all} windows packed (< {NW})"
wo = rng.permutation(nw_all)[:min(NW, nw_all)]; NWo = len(wo)
os.makedirs(OUT, exist_ok=True)
T = np.full(NWo * L, PAD, dtype=np.uint16); K = np.zeros(NWo * L, dtype=np.uint8); docs = []; btok = {}
for k, w in enumerate(wo):
    o = 0
    for i in wdocs[w]:
        kind, st, ln, src, mode, flag = sel[i]; g = k * L + o
        if kind == 0: T[g:g + ln] = tok[st:st + ln]; K[g:g + ln] = msk[st:st + ln]; b = blk_of[src]
        else: T[g:g + ln] = pt[st:st + ln]; K[g + 1:g + ln] = 1; b = "replay"
        assert T[g + ln - 1] == EOS and (T[g:g + ln - 1] != EOS).all(), (kind, st, ln)
        docs.append((k, o, ln, src, mode, flag)); btok[b] = btok.get(b, 0) + ln; o += ln
T.tofile(f"{OUT}/train.bin"); K.tofile(f"{OUT}/train_mask.bin")
Dn = np.array(docs, dtype=D.dtype); np.save(f"{OUT}/train_docs.npy", Dn)
for fn in ("val.bin", "val_mask.bin", "val_docs.npy"):
    shutil.copyfile(f"{SRC}/{fn}", f"{OUT}/{fn}")
real = int(sum(btok.values()))
M2 = dict(name="sft_full rebalanced + 3% pretraining replay", seq_len=L, ids=M["ids"], sources=M["sources"], train_tokens_real=real,
          packing=dict(windows=NWo, train_slots=NWo * L, train_tokens_real=real, fill_rate=real / (NWo * L), src_names=names + ["pretrain_replay(src=255)"]),
          blocks={b: dict(tokens=int(v), pct=round(100 * v / real, 2)) for b, v in sorted(btok.items(), key=lambda z: -z[1])},
          replay=dict(docs=nrep, tokens=got), target_shares=tgt, seed=SEED, mask_share=float(K.mean()))
json.dump(M2, open(f"{OUT}/MANIFEST.json", "w"), indent=1)
print(f"[sft_rebalanced] wrote {OUT}: {NWo} windows, real {real / 1e6:.1f}M tok, mask-1 share {K.mean():.4f} | blocks {json.dumps(M2['blocks'])} | {time.time() - t0:.0f}s", flush=True)
