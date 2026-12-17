#!/usr/bin/env python
"""Full decontam item set = bench_code.pkl (10 lm-eval tasks + HumanEval/MBPP/MultiPL-E) + MATH benchmarks, same n-gram rules
(GPT-2 tokens with leading space; 13-grams, 8-gram fallback; template filter >1% of a benchmark's items):
  gsm8k   : openai/gsm8k main TEST (1,319) -> 2 items per problem: [question + final answer] and [solution text, <<calc>> annotations removed]
  math    : EleutherAI/hendrycks_math TEST, 7 subjects (5,000): problem + boxed final answer; ctx = solution (reported only)
  math500 : HuggingFaceH4/MATH-500 (500, a subset of the MATH test) as its own task so its rates are reported separately
GSM-Symbolic is NOT added: its 100 instances per template share >1% of grams (the template filter would drop them) and its templates are
GSM8K TEST questions, which the gsm8k items already cover.  Output: $GOLDEN_DATA/pool_build/contam/bench_math.pkl"""
import os, pickle, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../common"))
from settings import GOLDEN_DATA, GOLDEN_REPO
import numpy as np
sys.path.insert(0, f"{GOLDEN_REPO}/data/contam")
os.environ["HF_DATASETS_OFFLINE"] = "0"
import datasets
from build_bench import ngram_hashes, TOK

SUBJ = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus"]


def boxed(s):
    i = s.rfind("\\boxed")
    if i < 0: i = s.rfind("\\fbox")
    if i < 0: return ""
    j = s.find("{", i); d = 0
    for k in range(j, len(s)):
        d += s[k] == "{"; d -= s[k] == "}"
        if d == 0: return s[j + 1:k]
    return ""


def items():
    T = {}; g = []
    d = datasets.load_dataset("openai/gsm8k", "main", split="test")
    for i, x in enumerate(d):
        sol, ans = x["answer"].split("####"); g.append(dict(id=len(g), nid=f"gsm8k/{i}/qa", q=x["question"] + " " + ans.strip(), c=""))
    for i, x in enumerate(d):
        sol = re.sub(r"<<[^>]*>>", "", x["answer"].split("####")[0]); g.append(dict(id=len(g), nid=f"gsm8k/{i}/sol", q=sol, c=""))
    T["gsm8k"] = g; m = []
    for s in SUBJ:
        for i, x in enumerate(datasets.load_dataset("EleutherAI/hendrycks_math", s, split="test")):
            m.append(dict(id=len(m), nid=f"math/{s}/{i}", q=x["problem"] + " " + boxed(x["solution"]), c=x["solution"]))
    T["math"] = m
    d = datasets.load_dataset("HuggingFaceH4/MATH-500", split="test")
    T["math500"] = [dict(id=i, nid=x["unique_id"], q=x["problem"] + " " + x["answer"], c=x["solution"]) for i, x in enumerate(d)]
    return T


def main():
    B = pickle.load(open(f"{GOLDEN_DATA}/pool_build/contam/bench_code.pkl", "rb")); T = items(); print({k: len(v) for k, v in T.items()}, flush=True)
    tasks = list(B["tasks"]); its_all = dict(B["items"]); G = {n: [B["grams"][n]] for n in B["grams"]}
    for tn, its in T.items():
        ti = len(tasks); tasks.append(tn); its_all[tn] = its; per = {13: [], 8: []}
        assert ti < 16 and len(its) < (1 << 14), (ti, len(its))
        for it in its:
            it["qt"] = TOK(it["q"]); it["ct"] = TOK(it["c"]); nq = len(it["qt"]); it["qn"] = 13 if nq >= 13 else (8 if nq >= 8 else 0)
            for f, toks, n in ((0, it["qt"], it["qn"]), (1, it["ct"], 13 if len(it["ct"]) >= 13 else 0)):
                if not n: continue
                h = ngram_hashes(toks, n)
                per[n].append(np.stack([h, np.full(len(h), ti, np.uint64), np.full(len(h), it["id"], np.uint64), np.full(len(h), f, np.uint64), np.arange(len(h), dtype=np.uint64)], 1))
        thr = max(2, int(np.ceil(0.01 * len(its))))
        for n in (13, 8):
            if not per[n]: continue
            A = np.concatenate(per[n]); ui = np.unique(A[:, [0, 2]], axis=0); hh, cnt = np.unique(ui[:, 0], return_counts=True); bad = hh[cnt > thr]
            keep = ~np.isin(A[:, 0], bad); G.setdefault(n, []).append(A[keep]); print(f"{tn} n={n}: grams {len(A):,} template-dropped {len(bad):,}", flush=True)
        qn = np.array([x["qn"] for x in its]); print(f"{tn}: items {len(its)} q13 {np.mean(qn == 13):.3f} q8 {np.mean(qn == 8):.3f} unchecked {np.mean(qn == 0):.3f}", flush=True)
    pickle.dump(dict(tasks=tasks, items=its_all, grams={n: np.concatenate(v) for n, v in G.items()}, P=B["P"]), open(f"{GOLDEN_DATA}/pool_build/contam/bench_math.pkl", "wb"))
    print("DONE", tasks, flush=True)


if __name__ == "__main__":
    main()
