#!/usr/bin/env python
"""First decontam item set = contam/out/bench.pkl (10 lm-eval tasks, unchanged) + CODE benchmarks, same n-gram rules
(GPT-2 tokens with a leading space; 13-grams, 8-gram fallback for 8-12-token queries; template filter = gram in >1% of a benchmark's items).
  humaneval : openai/openai_humaneval test (164), query = prompt + canonical_solution
  mbpp      : google-research-datasets/mbpp `full`, ALL splits (train/validation/test/prompt = 974 problems; few-shot prompts come from the
              prompt split), query = text + code (+ test_list)
  multiple  : nuprl/MultiPL-E humaneval-<L> + mbpp-<L> test, L in {cpp, cs, go, java, js, rs, sh, ts, php, rb, swift, scala, lua, r, jl}
              (MultiPL-E has no canonical solutions: query = the translated prompt = signature + docstring/comments)
Output: $GOLDEN_DATA/pool_build/contam/bench_code.pkl (same schema as bench.pkl)."""
import os, pickle, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../common"))
from settings import GOLDEN_DATA, GOLDEN_REPO
import numpy as np

sys.path.insert(0, f"{GOLDEN_REPO}/data/contam")
os.environ["HF_DATASETS_OFFLINE"] = "0"
import datasets
from build_bench import ngram_hashes, TOK

MPL = ["cpp", "cs", "go", "java", "js", "rs", "sh", "ts", "php", "rb", "swift", "scala", "lua", "r", "jl"]
OUT = f"{GOLDEN_DATA}/pool_build/contam/bench_code.pkl"


def code_items():
    T = {}
    d = datasets.load_dataset("openai/openai_humaneval", split="test")
    T["humaneval"] = [dict(id=i, nid=x["task_id"], q=x["prompt"] + x["canonical_solution"], c="") for i, x in enumerate(d)]
    mb = []
    for sp in ("test", "train", "validation", "prompt"):
        for x in datasets.load_dataset("google-research-datasets/mbpp", "full", split=sp):
            mb.append(dict(id=len(mb), nid=f"mbpp/{x['task_id']}", split=sp, q=x["text"] + "\n" + x["code"] + "\n" + "\n".join(x["test_list"]), c=""))
    T["mbpp"] = mb
    me = []
    for L in MPL:
        for b in ("humaneval", "mbpp"):
            d = datasets.load_dataset("nuprl/MultiPL-E", f"{b}-{L}", split="test")
            for x in d: me.append(dict(id=len(me), nid=f"{b}-{L}/{x['name']}", q=x["prompt"], c=""))
    T["multiple"] = me
    return T


def main():
    B = pickle.load(open(f"{GOLDEN_REPO}/data/contam/out/bench.pkl", "rb"))
    T = code_items(); print({k: len(v) for k, v in T.items()}, flush=True)
    tasks = list(B["tasks"]); items = dict(B["items"]); G = {n: [B["grams"][n]] for n in B["grams"]}
    for tn, its in T.items():
        ti = len(tasks); tasks.append(tn); items[tn] = its; per = {13: [], 8: []}
        assert ti < 16 and len(its) < (1 << 14)
        for it in its:
            it["qt"] = TOK(it["q"]); it["ct"] = []; nq = len(it["qt"]); it["qn"] = 13 if nq >= 13 else (8 if nq >= 8 else 0)
            if not it["qn"]: continue
            h = ngram_hashes(it["qt"], it["qn"])
            per[it["qn"]].append(np.stack([h, np.full(len(h), ti, np.uint64), np.full(len(h), it["id"], np.uint64), np.zeros(len(h), np.uint64), np.arange(len(h), dtype=np.uint64)], 1))
        thr = max(2, int(np.ceil(0.01 * len(its))))
        for n in (13, 8):
            if not per[n]: continue
            A = np.concatenate(per[n]); ui = np.unique(A[:, [0, 2]], axis=0); hh, cnt = np.unique(ui[:, 0], return_counts=True); bad = hh[cnt > thr]
            keep = ~np.isin(A[:, 0], bad); G.setdefault(n, []).append(A[keep])
            print(f"{tn} n={n}: grams {len(A):,} template-dropped hashes {len(bad):,} rows dropped {(~keep).sum():,}", flush=True)
        qn = np.array([x["qn"] for x in its]); print(f"{tn}: items {len(its)} q13 {np.mean(qn == 13):.3f} mean q tok {np.mean([len(x['qt']) for x in its]):.0f}", flush=True)
    grams = {n: np.concatenate(v) for n, v in G.items()}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    pickle.dump(dict(tasks=tasks, items=items, grams=grams, P=B["P"]), open(OUT, "wb")); print("DONE", tasks, {n: len(a) for n, a in grams.items()}, flush=True)


if __name__ == "__main__":
    main()
