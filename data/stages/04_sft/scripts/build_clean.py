#!/usr/bin/env python3
"""Final SFT mix: the rebalanced mix without defective documents, plus the tool-use simulator episodes.

  audit <dir> <tag> : for every SUPERVISED <think> (32758, mask 1) of a packed SFT folder:
            a  no </think> (32759) before the next role token, EOS or document end
            b  no answer after </think> (empty or whitespace only before the next <|user|> or EOS), or a document without a supervised EOS at its end
            c  document cut by packing: crosses a window boundary, does not end in EOS, or has an EOS before its end
            d  reasoning block > 8000 tokens
            e  (reported, not dropped) degenerate reasoning: distinct 8-gram ratio < 0.25 over the last 1024 tokens of a block of >= 1024 tokens
          A thinking document has at least one supervised, non-empty <think> block. c and the EOS part of b are checked for every document.
          -> $SFT_WORK/clean/audit_<tag>.json and audit_<tag>_flags.npy (bits a=1 b=2 c=4 d=8 e=16)
  build : documents of the rebalanced mix without a, b, c or d, packed again first fit (last 64 open windows) in their order, pad tail with mask 0,
          replay documents last inside a window, plus every simulator window verbatim. All windows are shuffled together. Then the <|user|> token
          after a supervised turn becomes a training target in all windows (stop_rule), so that the model learns to end its turn.
  check : audit of the output: sizes, documents contiguous, inside windows and ending in a supervised EOS, mask 0 on padding, no supervised turn
          followed by an unsupervised <|user|>, and a, b, c, d == 0. Exits 1 if a check fails.
Usage: SFT_REBALANCED=<dir> AGENTIC_SIM_SFT=<agentic_sim/sft> SFT_OUT=<dir> SFT_WORK=<dir> TOKJ=<json> build_clean.py audit <dir> <tag> | build | check"""
import json
import os
import shutil
import sys
import time

import numpy as np

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../common"))
from settings import ASSISTANT as AST, END_THINK as ETH, EOS, PAD, SYSTEM as SYS, THINK as TH, USER as USR, WINDOW as L, recipe

SFT_REBALANCED, SIM, OUT, TOKJ = (os.environ[k] for k in ("SFT_REBALANCED", "AGENTIC_SIM_SFT", "SFT_OUT", "TOKJ")); BD = f"{os.environ['SFT_WORK']}/clean"
RECIPE = recipe(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))["clean"]; MAX_THINK = RECIPE["max_think_tokens"]; SEED = RECIPE["seed"]
FA, FB, FC, FD, FE = 1, 2, 4, 8, 16


def pct(x, qs=(50, 90, 99)):
    x = np.asarray(x)
    return {f"p{q}": int(np.percentile(x, q)) for q in qs} | {"mean": round(float(x.mean()), 1), "max": int(x.max()), "n": int(len(x))} if len(x) else {"n": 0}


def audit_arrays(T, K, D):
    """-> flags (uint8 per doc), think_tot (int64 per doc: total supervised reasoning tokens), think_max, is_think_doc (bool), block-level arrays."""
    t0 = time.time(); nd = len(D)
    ds = D["window"].astype(np.int64) * L + D["offset"].astype(np.int64); de = ds + D["len"].astype(np.int64)
    flags = np.zeros(nd, np.uint8)
    # ---- c: structure (inside window, contiguous, ends in EOS, no inner EOS)
    cross = (D["offset"].astype(np.int64) + D["len"]) > L
    flags[cross] |= FC
    order_ok = np.all(np.diff(ds) > 0)
    overlap = np.zeros(nd, bool); overlap[1:] = ds[1:] < de[:-1]; flags[overlap] |= FC
    last = np.asarray(T[de - 1]); lastm = np.asarray(K[de - 1])
    flags[last != EOS] |= FC
    flags[(last == EOS) & (lastm != 1)] |= FB          # does not end in a SUPERVISED EOS
    # ---- special-token events
    sp = []; ch = 1 << 27
    for i in range(0, len(T), ch):
        x = np.asarray(T[i:i + ch]); sp.append(np.flatnonzero(np.isin(x, [EOS, SYS, USR, AST, TH, ETH])) + i)
    idx = np.concatenate(sp); tk = np.asarray(T[idx]); mk = np.asarray(K[idx])
    doc = np.searchsorted(ds, idx, "right") - 1
    indoc = (doc >= 0) & (idx < de[np.maximum(doc, 0)])
    idx, tk, mk, doc = idx[indoc], tk[indoc], mk[indoc], doc[indoc]
    print(f"[audit] {len(idx):,} special events, {time.time() - t0:.0f}s")
    # inner EOS: an EOS event that is not its doc's last token
    ie = (tk == EOS) & (idx != de[doc] - 1); flags[np.unique(doc[ie])] |= FC
    # ---- supervised <think> blocks
    th = np.flatnonzero((tk == TH) & (mk == 1)); nb = len(th)
    nx = th + 1; has_nx = nx < len(idx)
    nxs = np.where(has_nx, np.minimum(nx, len(idx) - 1), 0)
    bdoc = doc[th]; same_doc = has_nx & (doc[nxs] == bdoc); closed = same_doc & (tk[nxs] == ETH)
    rlen = np.where(same_doc, idx[nxs], de[bdoc]) - idx[th] - 1
    nonempty = rlen > 0
    # a: unterminated (a non-empty block whose next special is not </think>, or none in the doc)
    ua = ~closed
    flags[np.unique(bdoc[ua])] |= FA
    # answer after </think>: span to the next special in the same doc (USR = next turn / tool response, EOS = doc end)
    an = nxs + 1; has_an = closed & (an < len(idx))
    ans = np.where(has_an, np.minimum(an, len(idx) - 1), 0)
    a_ok_end = has_an & (doc[ans] == bdoc) & np.isin(tk[ans], [USR, EOS])
    alen = np.where(a_ok_end, idx[ans] - idx[nxs] - 1, -1)
    bad_b = closed & nonempty & (alen <= 0)
    # whitespace-only short answers
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(TOKJ)
    short = np.flatnonzero(closed & nonempty & (alen > 0) & (alen <= 8))
    ws = np.zeros(nb, bool)
    for j in short:
        s = int(idx[nxs[j]]) + 1; e = int(idx[ans[j]])
        if tok.decode(np.asarray(T[s:e]).tolist(), skip_special_tokens=False).strip() == "": ws[j] = True
    bad_b |= ws
    flags[np.unique(bdoc[bad_b])] |= FB
    # d: long blocks
    flags[np.unique(bdoc[nonempty & (rlen > MAX_THINK)])] |= FD
    # e: degenerate tail (info)
    big = np.flatnonzero(closed & (rlen >= 1024)); degen = np.zeros(nb, bool); P = np.uint64(1000003)
    for j in big:
        e = int(idx[nxs[j]]); x = np.asarray(T[e - 1024:e]).astype(np.uint64)
        h = x[:-7].copy()
        for k in range(1, 8): h = h * P + x[k:len(x) - 7 + k]
        if len(np.unique(h)) / len(h) < 0.25: degen[j] = True
    flags[np.unique(bdoc[degen])] |= FE
    think_doc = np.zeros(nd, bool); think_doc[bdoc[nonempty | ua]] = True
    tt = np.zeros(nd, np.int64); np.add.at(tt, bdoc[nonempty], rlen[nonempty])
    tm = np.zeros(nd, np.int64); np.maximum.at(tm, bdoc[nonempty], rlen[nonempty])
    print(f"[audit] {nb:,} supervised <think> blocks ({int(nonempty.sum()):,} non-empty), {int(think_doc.sum()):,} thinking-on docs, {time.time() - t0:.0f}s")
    blocks = dict(n=nb, nonempty=int(nonempty.sum()), unterminated=int(ua.sum()), no_answer=int((closed & nonempty & (alen <= 0)).sum()),
                  ws_answer=int(ws.sum()), over_max=int((nonempty & (rlen > MAX_THINK)).sum()), degenerate_tail=int(degen.sum()), order_ok=bool(order_ok))
    return flags, tt, tm, think_doc, blocks


def report(flags, tt, tm, think_doc, D, names, blocks):
    srcn = lambda s: "pretrain_replay" if s == 255 else names[s]
    R = dict(max_think=MAX_THINK, blocks=blocks, docs=int(len(D)), thinking_on_docs=int(think_doc.sum()), per_category={}, per_source={})
    drop = (flags & (FA | FB | FC | FD)) > 0
    for nm, b in (("a_unterminated", FA), ("b_no_answer_or_eos", FB), ("c_cut_by_packing", FC), ("d_think_gt_max", FD), ("e_degenerate_tail_info", FE)):
        f = (flags & b) > 0
        R["per_category"][nm] = dict(docs=int(f.sum()), thinking_docs=int((f & think_doc).sum()), tokens=int(D["len"][f].sum()))
    R["per_category"]["DROP(a|b|c|d)"] = dict(docs=int(drop.sum()), thinking_docs=int((drop & think_doc).sum()), tokens=int(D["len"][drop].sum()))
    for s in np.unique(D["src"]):
        m = D["src"] == s; td = m & think_doc
        R["per_source"][srcn(int(s))] = dict(docs=int(m.sum()), tokens=int(D["len"][m].sum()), thinking_docs=int(td.sum()),
                                             a=int((m & ((flags & FA) > 0)).sum()), b=int((m & ((flags & FB) > 0)).sum()), c=int((m & ((flags & FC) > 0)).sum()),
                                             d=int((m & ((flags & FD) > 0)).sum()), e_info=int((m & ((flags & FE) > 0)).sum()),
                                             drop_docs=int((m & drop).sum()), drop_tokens=int(D["len"][m & drop].sum()),
                                             think_tokens_p50_p90_p99=pct(tt[td]) if td.any() else None)
    kept = think_doc & ~drop
    R["kept_thinking_docs"] = int(kept.sum())
    R["reasoning_len_kept_doc_total"] = pct(tt[kept]); R["reasoning_len_kept_doc_maxblock"] = pct(tm[kept])
    R["reasoning_len_all_thinking_docs_before"] = pct(tt[think_doc])
    return R


def load_dir(d):
    T = np.memmap(f"{d}/train.bin", dtype=np.uint16, mode="r"); K = np.memmap(f"{d}/train_mask.bin", dtype=np.uint8, mode="r")
    D = np.load(f"{d}/train_docs.npy"); return T, K, D


def cmd_audit(d, tag):
    t0 = time.time(); os.makedirs(BD, exist_ok=True)
    T, K, D = load_dir(d)
    T = np.asarray(T); K = np.asarray(K)
    M = json.load(open(f"{d}/MANIFEST.json")) if os.path.exists(f"{d}/MANIFEST.json") else None
    names = M["packing"]["src_names"] if M else [f"source_{i}" for i in range(256)]  # the simulator folder has no MANIFEST.json
    flags, tt, tm, think_doc, blocks = audit_arrays(T, K, D)
    R = report(flags, tt, tm, think_doc, D, names, blocks); R.update(wall_s=round(time.time() - t0))
    np.save(f"{BD}/audit_{tag}_flags.npy", flags)
    json.dump(R, open(f"{BD}/audit_{tag}.json", "w"), indent=1)
    print(json.dumps(R, indent=1), flush=True)


def stop_rule(x, m):
    hit = (x[1:] == USR) & (m[:-1] == 1) & (x[:-1] != EOS)
    m[1:][hit] = 1; return int(hit.sum())


def cmd_build():
    t0 = time.time(); rng = np.random.default_rng(SEED)
    M = json.load(open(f"{SFT_REBALANCED}/MANIFEST.json")); names = list(M["packing"]["src_names"])
    T, K, D = load_dir(SFT_REBALANCED); T = np.asarray(T); K = np.asarray(K)
    flags = np.load(f"{BD}/audit_mix_flags.npy"); assert len(flags) == len(D)
    keep = (flags & (FA | FB | FC | FD)) == 0
    KD = D[keep]; print(f"[build] mix docs {len(D):,} -> kept {len(KD):,} (dropped {int((~keep).sum()):,}, {int(D['len'][~keep].sum()) / 1e6:.1f}M tok)", flush=True)
    # first-fit over the last 64 open windows, original doc order
    fill = []; wdocs = []; openw = []
    lens = KD["len"].astype(np.int64)
    for i in range(len(KD)):
        ln = int(lens[i]); placed = False
        for w in openw:
            if fill[w] + ln <= L: wdocs[w].append(i); fill[w] += ln; placed = True; break
        if not placed:
            fill.append(ln); wdocs.append([i]); openw.append(len(fill) - 1)
            if len(openw) > 64: openw.pop(0)
        openw = [w for w in openw if L - fill[w] >= 16]
    NM = len(fill); print(f"[build] re-packed into {NM:,} windows (fill {sum(fill) / (NM * L):.5f}) {time.time() - t0:.0f}s", flush=True)
    TV, KV, DV = load_dir(SIM); NV = len(TV) // L; assert len(TV) == len(KV) == NV * L and int(DV["window"].max()) == NV - 1
    sim_flags = np.load(f"{BD}/audit_simulator_flags.npy"); assert len(sim_flags) == len(DV); assert ((sim_flags & (FA | FB | FC | FD)) == 0).all(), "flagged simulator documents"
    N = NM + NV; perm = rng.permutation(N)   # out position k holds source window perm[k]: < NM = clean mix window, else simulator window perm[k] - NM
    os.makedirs(OUT, exist_ok=True)
    ob = np.memmap(f"{OUT}/train.bin", dtype=np.uint16, mode="w+", shape=(N * L,)); om = np.memmap(f"{OUT}/train_mask.bin", dtype=np.uint8, mode="w+", shape=(N * L,))
    ds = KD["window"].astype(np.int64) * L + KD["offset"].astype(np.int64)
    sim_s = np.searchsorted(DV["window"], np.arange(NV + 1))
    docs = []; st_mix = 0; st_rep = 0; st_sim = 0; sim_has = 0; btok = {}
    blk_of = {i: (M["sources"][n]["block"] if n in M["sources"] else "replay") for i, n in enumerate(names)}
    blk_of = {i: ("chat" if b == "identity" else b) for i, b in blk_of.items()}; blk_of[255] = "replay"
    for k, s in enumerate(perm):
        x = np.full(L, PAD, np.uint16); m = np.zeros(L, np.uint8)
        if s < NM:
            ws = sorted(wdocs[s], key=lambda i: KD["src"][i] == 255)   # SFT docs first, replay docs after (stable)
            o = 0; rep_spans = []
            for i in ws:
                ln = int(lens[i]); g = int(ds[i]); x[o:o + ln] = T[g:g + ln]; m[o:o + ln] = K[g:g + ln]
                d = KD[i]; docs.append((k, o, ln, int(d["src"]), int(d["mode"]), int(d["flag"])))
                b = blk_of[int(d["src"])]; btok[b] = btok.get(b, 0) + ln
                if int(d["src"]) == 255: rep_spans.append((o, o + ln))
                o += ln
            m0 = m.copy(); n = stop_rule(x, m); st_mix += n
            for a_, b_ in rep_spans: st_rep += int((m[a_:b_] != m0[a_:b_]).sum())
        else:
            j = int(s - NM); x[:] = TV[j * L:(j + 1) * L]; m[:] = KV[j * L:(j + 1) * L]
            hit = (x[1:] == USR) & (m[:-1] == 1) & (x[:-1] != EOS); sim_has += int((hit & (m[1:] == 1)).sum())
            st_sim += stop_rule(x, m)
            for d in DV[sim_s[j]:sim_s[j + 1]]: docs.append((k, int(d["offset"]), int(d["len"]), len(names), int(d["mode"]), int(d["flag"])))
            btok["agentic_sim"] = btok.get("agentic_sim", 0) + int(DV["len"][sim_s[j]:sim_s[j + 1]].sum())
        ob[k * L:(k + 1) * L] = x; om[k * L:(k + 1) * L] = m
        if k % 10000 == 0: print(f"[build] window {k:,}/{N:,} {time.time() - t0:.0f}s", flush=True)
    ob.flush(); om.flush(); del ob, om
    Dn = np.array(docs, dtype=D.dtype); Dn = Dn[np.lexsort((Dn["offset"], Dn["window"]))]; np.save(f"{OUT}/train_docs.npy", Dn)
    for fn in ("val.bin", "val_mask.bin", "val_docs.npy"):
        shutil.copyfile(f"{SFT_REBALANCED}/{fn}", f"{OUT}/{fn}")
    real = int(Dn["len"].sum())
    A = json.load(open(f"{BD}/audit_mix.json")); AV = json.load(open(f"{BD}/audit_simulator.json")); vt = int(DV["len"].sum())
    M2 = dict(name="sft", seq_len=L, ids=M["ids"], train_tokens_real=real,
              packing=dict(windows=N, train_slots=N * L, train_tokens_real=real, fill_rate=real / (N * L), src_names=names + ["agentic_sim"]),
              blocks={b: dict(tokens=int(v), pct=round(100 * v / real, 2)) for b, v in sorted(btok.items(), key=lambda z: -z[1])},
              sources=dict(M["sources"], agentic_sim=dict(block="agentic_sim", train_tokens=vt, pct=round(100 * vt / real, 3), docs=int(len(DV)), windows=NV)))
    dropped_src = {}
    for s, c in zip(*np.unique(D["src"][~keep], return_counts=True)): dropped_src["pretrain_replay" if s == 255 else names[s]] = int(c)
    M2["clean"] = dict(
        seed=SEED, max_think=MAX_THINK, mix_docs=int(len(D)), mix_docs_kept=int(keep.sum()), mix_docs_dropped=int((~keep).sum()),
        mix_tokens_dropped=int(D["len"][~keep].sum()), dropped_per_source=dropped_src, audit_mix=A["per_category"], audit_simulator=AV["per_category"],
        mix_windows=NM, sim_windows=NV, mix_fill=sum(fill) / (NM * L), token_share=dict(mix_clean=(real - vt) / real, agentic_sim=vt / real),
        stop_mask=dict(added_mix=st_mix, added_in_replay_docs=st_rep, added_simulator=st_sim, sim_already_supervised=sim_has))
    json.dump(M2, open(f"{OUT}/MANIFEST.json", "w"), indent=1)
    print(json.dumps(M2["clean"], indent=1), f"\n[build] {N:,} windows, {real / 1e9:.3f}B real tok, {time.time() - t0:.0f}s", flush=True)


def cmd_check():
    t0 = time.time(); M = json.load(open(f"{OUT}/MANIFEST.json")); W = int(M["packing"]["windows"]); R = {}; fails = []
    need = lambda c, msg: c or fails.append(msg)
    need(os.path.getsize(f"{OUT}/train.bin") == W * L * 2, "train.bin size"); need(os.path.getsize(f"{OUT}/train_mask.bin") == W * L, "mask size")
    for fn in ("val.bin", "val_mask.bin"): need(os.path.exists(f"{OUT}/{fn}"), fn)
    need(M["ids"]["eos"] == EOS and M["ids"]["think"] == TH and M["ids"]["end_think"] == ETH and M["seq_len"] == L, "ids/seq_len")
    T, K, D = load_dir(OUT); T = np.asarray(T); K = np.asarray(K)
    need(int(K.max()) <= 1, "mask values")
    ds = D["window"].astype(np.int64) * L + D["offset"].astype(np.int64); de = ds + D["len"]
    inside = np.zeros(len(T) + 1, np.int8); np.add.at(inside, ds, 1); np.add.at(inside, de, -1); inside = np.cumsum(inside[:-1], dtype=np.int8) > 0
    R["pad_tokens"] = int((T == PAD).sum()); R["pad_mask1"] = int(K[T == PAD].sum()); need(R["pad_mask1"] == 0, "mask 1 on PAD")
    R["outside_docs_not_pad"] = int((T[~inside] != PAD).sum()); R["outside_docs_mask1"] = int(K[~inside].sum())
    need(R["outside_docs_not_pad"] == 0 and R["outside_docs_mask1"] == 0, "non-pad / mask outside docs")
    R["docs"] = int(len(D)); R["eos_total"] = int((T == EOS).sum()); need(R["eos_total"] == len(D), "EOS count != docs")
    R["docs_end_eos"] = int((T[de - 1] == EOS).sum()); R["docs_end_eos_mask1"] = int(((T[de - 1] == EOS) & (K[de - 1] == 1)).sum())
    need(R["docs_end_eos_mask1"] == len(D), "docs not ending in supervised EOS")
    R["docs_cross_window"] = int(((D["offset"].astype(np.int64) + D["len"]) > L).sum()); need(R["docs_cross_window"] == 0, "doc crosses window")
    R["docs_overlap"] = int((ds[1:] < de[:-1]).sum()); need(R["docs_overlap"] == 0, "overlap")
    R["docs_start_window"] = int((ds // L != (de - 1) // L).sum())
    # stop masks: supervised token followed by an unsupervised <|user|> (same doc) = 0
    x0, x1, m0, m1 = T[:-1], T[1:], K[:-1], K[1:]
    R["supervised_user_stops"] = int(((x1 == USR) & (m1 == 1)).sum())
    R["unsupervised_stop_after_supervised"] = int(((x1 == USR) & (m0 == 1) & (x0 != EOS) & (m1 == 0)).sum()); need(R["unsupervised_stop_after_supervised"] == 0, "stop mask missing")
    R["window_start_spill_mask1"] = int((K.reshape(W, L)[:, :2] == 1).any(1).sum())
    R["mask1_share"] = round(float(K.mean()), 4)
    flags, tt, tm, think_doc, blocks = audit_arrays(T, K, D)
    R["reaudit_abcd_docs"] = int(((flags & (FA | FB | FC | FD)) > 0).sum()); need(R["reaudit_abcd_docs"] == 0, "re-audit flags")
    R["reaudit_e_info_docs"] = int(((flags & FE) > 0).sum()); R["reaudit_blocks"] = blocks
    R["fails"] = fails; R["ok"] = not fails; R["wall_s"] = round(time.time() - t0)
    json.dump(R, open(f"{BD}/self_audit.json", "w"), indent=1); print(json.dumps(R, indent=1), flush=True)
    M["clean"]["self_audit"] = R; json.dump(M, open(f"{OUT}/MANIFEST.json", "w"), indent=1)
    sys.exit(0 if not fails else 1)


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "audit": cmd_audit(sys.argv[2], sys.argv[3])
    elif c == "build": cmd_build()
    elif c == "check": cmd_check()
