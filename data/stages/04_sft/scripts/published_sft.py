#!/usr/bin/env python3
"""Records of the published SFT set (golden-data sft/train.bin, 32k ids, already decontaminated): decode every document back to turns
(lossless, byte-level BPE without normalizer), attribute it to its source with the prompt keys of data/base/prep_sft.py ($PREP_SFT/<src>/keys.npy,
key = blake2b-8 of the mode letter + user turns), then apply the filters of parse.py. The blocks of 20,000 documents are written in the order of
published_sft_block_order.json, because the released build wrote them in completion order and later steps depend on the record order.
Output: $SFT_RECS/pub_<src>/p000.jsonl and stats.json.
Usage: PUBLISHED_SFT_BIN=<train.bin> PREP_SFT=<dir> (and the variables of parse.py) published_sft.py <published_sft_block_order.json> [--nproc N]"""
import argparse
import collections
import hashlib
import json
import multiprocessing
import os
import time

import numpy as np

import chat_records as K
import parse as P
from settings import workers

BIN, PREP, RECS = os.environ["PUBLISHED_SFT_BIN"], os.environ["PREP_SFT"], P.RECS
STEP = 20000
# The order sets the priority when two sources share a prompt key. dolci, tulu3 and smolsmol are not in the final mix but still claim their keys.
SRCS = ["st2_instruct", "dolci", "tulu3", "smolsmol", "omi2", "oci", "st2_think", "numina_sft", "omr_sft"]
META = {
    "st2_instruct": dict(repo="HuggingFaceTB/smoltalk2 (SFT no_think subsets, prompt-hash 3/4)", gen="Qwen3-32B etc. (2025)", era=2025, lic="Apache-2.0 (per-subset upstream licences)"),
    "dolci": dict(repo="allenai/Dolci-Instruct-SFT", gen="mixed (2025)", era=2025, lic="ODC-BY-1.0 (mixture; per-subset upstream licences)"),
    "tulu3": dict(repo="allenai/tulu-3-sft-mixture", gen="GPT-4o etc. (2024)", era=2024, lic="ODC-BY-1.0 (mixture; some subsets non-commercial)"),
    "smolsmol": dict(repo="HuggingFaceTB/smol-smoltalk", gen="(2024)", era=2024, lic="Apache-2.0"),
    "omi2": dict(repo="nvidia/OpenMathInstruct-2", gen="Llama-3.1-405B (2024)", era=2024, lic="CC-BY-4.0"),
    "oci": dict(repo="nvidia/OpenCodeInstruct", gen="Qwen2.5-Coder (2025)", era=2025, lic="CC-BY-4.0", rl="OpenCodeInstruct"),
    "st2_think": dict(repo="HuggingFaceTB/smoltalk2 (SFT think subsets)", gen="Qwen3-32B / QwQ (2025)", era=2025, lic="Apache-2.0 (per-subset upstream licences)"),
    "numina_sft": dict(repo="project-numina/NuminaMath-1.5 (prompt-hash half)", gen="human + GPT-4o", era=2024, lic="Apache-2.0"),
    "omr_sft": dict(repo="nvidia/OpenMathReasoning cot (prompt-hash half)", gen="DeepSeek-R1 (2025)", era=2025, lic="CC-BY-4.0"),
}
KEY2SRC = STARTS = ENDS = None  # set in main(), inherited by the forked workers


def pkey(think, users): return int.from_bytes(hashlib.blake2b((("T" if think else "N") + "\x1f".join(users)).encode("utf-8", "replace"), digest_size=8).digest(), "little")


def doc_rec(ids, T):
    """32k ids of one doc (without EOS) -> (record, think flag) | None"""
    roles = {K.SYS: "system", K.USR: "user", K.AST: "assistant"}
    pos = [i for i, x in enumerate(ids) if x in roles] + [len(ids)]
    if not pos or pos[0] != 0: return None
    sys_, turns, users, think = "", [], [], False
    for a, b in zip(pos[:-1], pos[1:]):
        r = roles[ids[a]]; txt = T.decode(ids[a + 1:b], skip_special_tokens=False)
        if not txt.startswith("\n") or not txt.endswith("\n"): return None
        c = txt[1:-1]
        if r == "system": sys_ = c; continue
        if r == "user": turns.append(dict(role="user", content=c)); users.append(c); continue
        th = None; m = P.THINK_RE.match(c)
        if m: th = m.group(1).strip(); c = c[m.end():]; think = True
        if "<think>" in c or "</think>" in c: return None
        turns.append(dict(role="assistant", content=c.strip(), think=th or None, calls=[]))
    return dict(sys=sys_, tools=[], turns=turns, gen="", lic=""), think, users


def work(lo):
    """-> (block number, {source: records}, {source: counts})"""
    hi = min(lo + STEP, len(ENDS))
    T = K.tok(); a = np.memmap(BIN, dtype=np.uint16, mode="r"); out = collections.defaultdict(list); C = collections.defaultdict(collections.Counter)
    for d in range(lo, hi):
        ids = np.asarray(a[STARTS[d]:ENDS[d] - 1]).tolist()
        x = doc_rec(ids, T)
        if x is None: C["?"]["drop_format"] += 1; continue
        r, think, users = x; src = KEY2SRC.get(pkey(think, users))
        if src is None: C["?"]["unattributed"] += 1; continue
        C[src]["rows"] += 1
        m = META[src]; r.update(src="pub_" + src, id=f"doc{d}", sub=src, gen=m["gen"], lic=m["lic"])
        r = P.process(r, dict(rl=m.get("rl")), C[src])
        if r is not None: out[src].append(r)
    return lo // STEP, dict(out), dict(C)


def in_order(results, order, n_blocks):
    """yield (records, counts) in the recorded block order. Blocks without kept documents are absent from it and follow in index order."""
    want = list(order) + sorted(set(range(n_blocks)) - set(order)); buf = {}; k = 0
    for j, o, c in results:
        buf[j] = (o, c)
        while k < len(want) and want[k] in buf: yield buf.pop(want[k]); k += 1
    assert not buf and k == len(want), ("blocks left over", sorted(buf)[:5], k, len(want))


def main():
    global KEY2SRC, STARTS, ENDS
    ap = argparse.ArgumentParser(); ap.add_argument("order"); ap.add_argument("--nproc", type=int, default=workers()); a = ap.parse_args()
    K.check_rl_keys(P.RL)
    t0 = time.time(); KEY2SRC = {}; order = json.load(open(a.order))["block_order"]
    for s in SRCS:
        for k in np.load(f"{PREP}/{s}/keys.npy", allow_pickle=False).tolist(): KEY2SRC.setdefault(int(k), s)
    print("keys", len(KEY2SRC), f"{time.time()-t0:.0f}s", flush=True)
    ids = np.memmap(BIN, dtype=np.uint16, mode="r")
    ENDS = np.concatenate([np.flatnonzero(np.asarray(ids[lo:lo + (1 << 28)]) == K.EOS) + lo + 1 for lo in range(0, len(ids), 1 << 28)])
    STARTS = np.r_[0, ENDS[:-1]]; jobs = range(0, len(ENDS), STEP); print("docs", len(ENDS), flush=True)
    for s in SRCS: os.makedirs(f"{RECS}/pub_{s}", exist_ok=True)
    fo = {s: open(f"{RECS}/pub_{s}/p000.jsonl", "w") for s in SRCS}; CC = collections.defaultdict(collections.Counter)
    with multiprocessing.get_context("fork").Pool(a.nproc) as pool:
        for i, (out, C) in enumerate(in_order(pool.imap_unordered(work, jobs), order, len(jobs))):
            for s, rs in out.items():
                for r in rs: fo[s].write(json.dumps(r, ensure_ascii=False) + "\n")
            for s, c in C.items(): CC[s].update(c)
            if i % 20 == 0: print(f"{i+1}/{len(jobs)} {time.time()-t0:.0f}s", {s: CC[s]["kept"] for s in SRCS}, flush=True)
    for f in fo.values(): f.close()
    for s in SRCS:
        st = dict(name="pub_" + s, **META[s], counts=dict(CC[s]), tok_max_mode=CC[s]["kept_tok_on"], wall_s=round(time.time() - t0))
        json.dump(st, open(f"{RECS}/pub_{s}/stats.json", "w"), indent=1)
    print("DONE", json.dumps({s: dict(c) for s, c in CC.items()}), flush=True)


if __name__ == "__main__":
    main()
