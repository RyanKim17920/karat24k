#!/usr/bin/env python
"""Estimate the share of letter-labelled multiple-choice tokens in a stage plan (uniform random doc sample, GPT-2 tokens) and the
answer-letter distribution, per source.  Usage: python mc_scan.py <plan stage> [n_sample]  -> contam/mc_scan_<stage>.json"""
import collections, json, os, sys
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import mcfmt

BUDGET_S = 1200   # seconds. After that the estimate uses the documents seen so far (this is a report, no data depends on it)
_A = _ENC = None


def init(pools):
    global _A, _ENC
    import tiktoken; _ENC = tiktoken.get_encoding("gpt2"); _A = [mm(p) for p in pools]


def work(rows):
    out = []
    for p, s, n, src in rows:
        t = _ENC.decode(np.asarray(_A[p][s:s + min(n - 1, 4000)]).tolist()); mc = mcfmt.is_letter_mc(t); L = None
        if mc:
            m = mcfmt.ANS_LETTER.search(t); L = m.group(1).upper() if m else None
        out.append((src, n, mc, L))
    return out


def main():
    st = sys.argv[1]; ns = int(sys.argv[2]) if len(sys.argv) > 2 else 400000
    P = np.load(f"{POOL_BUILD}/plans/{st}.npz"); PJ = json.load(open(f"{POOL_BUILD}/plans/{st}.json")); names = PJ["src_names"]
    starts = [np.load(f"{POOLS}/{p}/index.npz")["start"] for p in PJ["streams"]]
    pick = np.sort(np.random.default_rng(5).choice(len(P["doc"]), min(ns, len(P["doc"])), replace=False))
    rows = [(int(P["stream"][j]), int(starts[P["stream"][j]][P["doc"][j]]), int(P["ntok"][j]), int(P["src"][j])) for j in pick]
    tok = collections.Counter(); mct = collections.Counter(); let = collections.defaultdict(collections.Counter)
    import time, signal; t0 = time.time(); done = 0
    class Budget(Exception): pass
    def _alarm(*_): raise Budget()
    signal.signal(signal.SIGALRM, _alarm); signal.alarm(BUDGET_S)   # a stuck worker cannot hold the run
    pool = Pool(workers(), initializer=init, initargs=([f"{POOLS}/{p}/pool.bin" for p in PJ["streams"]],))
    try:
        for part in pool.imap_unordered(work, [rows[i:i + 500] for i in range(0, len(rows), 500)]):
            done += len(part)
            for src, n, mc, L in part:
                tok[names[src]] += n
                if mc: mct[names[src]] += n; let[names[src]][L] += 1
    except Budget: print(f"time budget hit after {done:,} docs", flush=True)
    finally: signal.alarm(0); pool.terminate()
    T = max(sum(tok.values()), 1); M = sum(mct.values()); allL = collections.Counter()
    for c in let.values(): allL.update(c)
    J = dict(stage=st, sampled_docs=done, sampled_tokens=T, letter_mc_token_share=M / T,
             per_source={s: dict(mc_token_share_of_source=mct[s] / tok[s], share_of_stage=mct[s] / T, answer_letters=dict(let[s])) for s in tok if mct[s]},
             answer_letters_all=dict(allL), note="GPT-2 tokens; heuristic = >=3 consecutive A./B./C.-labelled lines + an answer-letter statement")
    jdump(J, f"{POOL_BUILD}/contam/mc_scan_{st}.json"); status(f"mc_scan {st}: letter-MC token share {M/T:.4f}; letters {dict(allL)}")
    print(json.dumps(J, indent=1))


if __name__ == "__main__":
    main()
