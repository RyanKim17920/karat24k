#!/usr/bin/env python
"""Item sets for SFT = bench_math.pkl and bench_agentic.pkl + more benchmarks (same schema / GPT-2 hashing / template filter as bench_math.py + bench_agentic.py).
  bench_full.pkl          = bench_math.pkl + gsm_symbolic (apple/GSM-Symbolic main+p1+p2) + arithmark3 (AxiomicLabs/Arithmark-3.0)
  bench_agentic_full.pkl  = agentic/bench_agentic.pkl + if_multiif (facebook/Multi-IF, English rows, every turn's prompt)
  short_exact_full.json   = agentic short_exact.json + normalized <8-token queries of the added items
  if_templates_full.json  = copy of agentic if_templates.json (no template is added)
The rows of the base tables stay as they are, and the rows of the added tasks come after them."""
import csv, json, os, pickle, re, shutil, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pins
from build_bench import ngram_hashes, TOK, P

OUT = os.environ["DECON_OUT"]; DL = pins.HF
BASE_TABLE = f"{OUT}/bench_math.pkl"; BASE_AGENTIC = f"{OUT}/agentic"
ARITH = f"{pins.HF}/AxiomicLabs__Arithmark-3.0/arithmark-3.jsonl"
norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s.lower())).strip()   # == bench_agentic.norm


def jl(p):
    with open(p, encoding="utf-8-sig") as f: return [json.loads(l) for l in f if l.strip()]


def gsm_symbolic():
    its = []
    for cfg in ("main", "p1", "p2"):
        for x in jl(f"{DL}/apple__GSM-Symbolic/{cfg}/test.jsonl"):
            ans = x["answer"].split("####")[-1].strip()   # like bench_math gsm8k /qa: question + final answer
            its.append(dict(id=len(its), nid=f"gsm_symbolic/{cfg}/{x['id']}/{x['instance']}", q=x["question"] + " " + ans, c=""))
    return its


def arithmark3():
    its = []
    for ln, x in enumerate(jl(ARITH), 1):
        ctx = x.get("ctx") or (x["ctx_a"] + " " + x.get("ctx_b", "")); gold = x["endings"][int(x["label"])]
        its.append(dict(id=len(its), nid=f"arithmark3/{x.get('ind', ln)}", q=ctx.strip() + " " + gold.strip(), c=""))   # hellaswag-style: context + gold ending
    return its


def multiif():
    csv.field_size_limit(10 ** 9); its = []; seen = {}; ndup = 0
    for r in csv.DictReader(open(f"{DL}/facebook__Multi-IF/multiIF_20241018.csv", encoding="utf-8")):
        if r["language"] != "English": continue
        for k in (1, 2, 3):
            raw = r.get(f"turn_{k}_prompt")
            if not raw or not raw.strip(): continue
            m = json.loads(raw); q = m["content"] if isinstance(m, dict) else str(m)
            key = norm(q)
            if not key: continue
            if key in seen: ndup += 1; continue      # exact (normalized) duplicate prompt across rows: one item, first nid kept
            seen[key] = 1; its.append(dict(id=len(its), nid=f"multiif/{r['key']}/t{k}", q=q, c=""))
    print(f"multiif: {len(its)} unique prompts, {ndup} exact duplicates collapsed", flush=True)
    return its


def extend(B, T, short, maxtasks=32):
    """append tasks T={name: items} to a decon_rules-format bench dict B; returns a new dict. Same per-task logic as bench_math.py/bench_agentic.py."""
    tasks = list(B["tasks"]); items = dict(B["items"]); G = {n: [B["grams"][n]] for n in B["grams"]}
    for tn, its in T.items():
        assert tn not in tasks
        ti = len(tasks); tasks.append(tn); items[tn] = its; per = {13: [], 8: []}
        assert ti < maxtasks and len(its) < (1 << 14), (tn, ti, len(its))
        for it in its:
            it["qt"] = TOK(it["q"]); it["ct"] = TOK(it["c"]); nq = len(it["qt"]); it["qn"] = 13 if nq >= 13 else (8 if nq >= 8 else 0)
            if it["qn"] == 0 and it["q"].strip(): short.setdefault(norm(it["q"]), []).append(it["nid"])
            for f, toks, n in ((0, it["qt"], it["qn"]), (1, it["ct"], 13 if len(it["ct"]) >= 13 else 0)):
                if not n: continue
                h = ngram_hashes(toks, n)
                per[n].append(np.stack([h, np.full(len(h), ti, np.uint64), np.full(len(h), it["id"], np.uint64), np.full(len(h), f, np.uint64), np.arange(len(h), dtype=np.uint64)], 1))
        thr = max(2, int(np.ceil(0.01 * len(its))))
        for n in (13, 8):
            if not per[n]: continue
            A = np.concatenate(per[n]); ui = np.unique(A[:, [0, 2]], axis=0); hh, cnt = np.unique(ui[:, 0], return_counts=True); bad = hh[cnt > thr]
            keep = ~np.isin(A[:, 0], bad); G.setdefault(n, []).append(A[keep]); print(f"{tn} n={n}: grams {len(A):,} template-dropped hashes {len(bad):,} (thr>{thr}) kept rows {keep.sum():,}", flush=True)
        qn = np.array([x["qn"] for x in its]); print(f"{tn}: items {len(its)} q13 {np.mean(qn == 13):.3f} q8 {np.mean(qn == 8):.3f} unchecked(<8 tok) {np.mean(qn == 0):.3f} ({(qn == 0).sum()})", flush=True)
    return dict(tasks=tasks, items=items, grams={n: np.concatenate(v) for n, v in G.items()}, P=B["P"])


def dump(obj, path):
    pickle.dump(obj, open(path + ".tmp", "wb")); os.replace(path + ".tmp", path)


def main():
    B = pickle.load(open(BASE_TABLE, "rb")); assert int(B["P"]) == int(P)
    short = {}
    N = extend(B, {"gsm_symbolic": gsm_symbolic(), "arithmark3": arithmark3()}, short)
    dump(N, f"{OUT}/bench_full.pkl"); print("bench_full tasks", N["tasks"], flush=True); del N, B
    A = pickle.load(open(f"{BASE_AGENTIC}/bench_agentic.pkl", "rb")); assert int(A["P"]) == int(P)
    short_agentic = {}
    NA = extend(A, {"if_multiif": multiif()}, short_agentic)
    dump(NA, f"{OUT}/bench_agentic_full.pkl"); print("bench_agentic_full tasks", NA["tasks"], flush=True)
    base = json.load(open(f"{BASE_AGENTIC}/short_exact.json")); u = {k: list(v) for k, v in base.items()}
    for src in (short, short_agentic):
        for k, v in src.items(): u.setdefault(k, []); u[k] += [x for x in v if x not in u[k]]
    json.dump(u, open(f"{OUT}/short_exact_full.json", "w")); print(f"short_exact_full: base {len(base)} + added {len(u) - len(base)} = {len(u)}", flush=True)
    shutil.copy(f"{BASE_AGENTIC}/if_templates.json", f"{OUT}/if_templates_full.json"); print("DONE", flush=True)


if __name__ == "__main__":
    main()
