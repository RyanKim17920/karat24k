#!/usr/bin/env python
"""Item sets for midtrain 2 (adds the benches missing from bench_math / bench_agentic: GSM-Symbolic, ArithMark-3, Multi-IF;
plus SIQA / CSQA / HellaSwag tables for the ATOMIC / ConceptNet / WikiHow overlap filters).
decon_rules packs the task id in 4 bits and bench_math already has 16 tasks, so the new math items are a SECOND decon_rules item set:
  midtrain2_bench/bench_midtrain2_extra.pkl   tasks gsmsym_qa, gsmsym_sol (apple/GSM-Symbolic main+p1+p2 test, 12,500 problems: question+answer / solution),
                         arithmark3 (AxiomicLabs/Arithmark-3.0, 1,000: ctx + gold ending), siqa (social_i_qa validation: context+question+answer),
                         csqa (commonsense_qa validation+test: question [+ answer])  -- same n-gram rules as bench_math (13/8-grams, template >1%)
  midtrain2_bench/bench_agentic_full.pkl  = agentic/bench_agentic.pkl + multi_if (facebook/Multi-IF, every turn prompt)
  midtrain2_bench/hellaswag_titles.json  normalized WikiHow titles of every HellaSwag row (train/val/test; ctx "[header]" + activity_label)
  midtrain2_bench/siqa_contexts.json     SIQA (train/val) contexts, for the ATOMIC event overlap filter
  midtrain2_bench/csqa_pairs.json        CSQA (train/val/test) question_concept + choices (+ answer), for the OMCS overlap filter
  midtrain2_bench/skeletons.json         ArithMark-3 / GSM-Symbolic / GSM8K-test item skeletons (numbers -> #, names -> N) for the template check"""
import csv, json, os, pickle, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pins
from build_bench import ngram_hashes, TOK
import pyarrow.parquet as pq

OUT = os.environ["DECON_OUT"] + "/midtrain2_bench"; os.makedirs(OUT, exist_ok=True)
csv.field_size_limit(1 << 30)


def jl(p): return [json.loads(l) for l in open(p) if l.strip()]
def hf(repo, f): return f"{pins.hfdir(repo)}/{f}"
def pqrows(repo, f): return pq.read_table(hf(repo, f)).to_pylist()
def norm(s): return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s.lower())).strip()


def add_grams(tn, its, ti, G):
    per = {13: [], 8: []}
    for it in its:
        it["qt"] = TOK(it["q"]); it["ct"] = TOK(it.get("c", "")); nq = len(it["qt"]); it["qn"] = 13 if nq >= 13 else (8 if nq >= 8 else 0)
        for f, toks, n in ((0, it["qt"], it["qn"]), (1, it["ct"], 13 if len(it["ct"]) >= 13 else 0)):
            if not n: continue
            h = ngram_hashes(toks, n)
            per[n].append(np.stack([h, np.full(len(h), ti, np.uint64), np.full(len(h), it["id"], np.uint64), np.full(len(h), f, np.uint64), np.arange(len(h), dtype=np.uint64)], 1))
    thr = max(2, int(np.ceil(0.01 * len(its))))
    for n in (13, 8):
        if not per[n]: continue
        A = np.concatenate(per[n]); ui = np.unique(A[:, [0, 2]], axis=0); hh, cnt = np.unique(ui[:, 0], return_counts=True); bad = hh[cnt > thr]
        G.setdefault(n, []).append(A[~np.isin(A[:, 0], bad)]); print(f"{tn} n={n}: grams {len(A):,} template-dropped {len(bad):,}", flush=True)
    qn = np.array([x["qn"] for x in its]); print(f"{tn}: items {len(its)} q13 {np.mean(qn == 13):.3f} q8 {np.mean(qn == 8):.3f} unchecked {np.mean(qn == 0):.3f}", flush=True)


NAME_RE = re.compile(r"\b[A-Z][a-z]+\b")


def skeleton(s):   # template skeleton: numbers -> #, capitalised words (names, sentence starts) -> N, lowercase, punctuation dropped
    s = re.sub(r"\d[\d,]*(?:\.\d+)?", " # ", s); s = NAME_RE.sub(" N ", s); return " ".join(norm(s).split())


def main():
    T = {}; SK = {}
    # GSM-Symbolic (CC-BY-NC-ND: used only as a decontam reference, never as training data)
    gq, gs = [], []
    for cfg in ("main", "p1", "p2"):
        for i, x in enumerate(jl(hf("apple/GSM-Symbolic", f"{cfg}/test.jsonl"))):
            sol, ans = x["answer"].split("####"); nid = f"gsmsym/{cfg}/{x.get('id', i)}/{x.get('instance', i)}"
            gq.append(dict(id=len(gq), nid=nid + "/qa", q=x["question"] + " " + ans.strip(), c=""))
            gs.append(dict(id=len(gs), nid=nid + "/sol", q=re.sub(r"<<[^>]*>>", "", sol), c=""))
            SK.setdefault("gsm_symbolic", []).append(skeleton(x["question"]))
    T["gsmsym_qa"] = gq; T["gsmsym_sol"] = gs
    am = jl(f"{pins.HF}/AxiomicLabs__Arithmark-3.0/arithmark-3.jsonl")
    T["arithmark3"] = [dict(id=i, nid=f"arithmark3/{x['ind']}", q=x["ctx"] + x["endings"][int(x["label"])], c="") for i, x in enumerate(am)]
    SK["arithmark3"] = [skeleton(x["ctx"] + x["endings"][int(x["label"])]) for x in am]
    SK["arithmark3_cat"] = [x["activity_label"] for x in am]
    import datasets
    datasets.load_dataset = lambda p, n=None, split=None: pins.load(p, n, split=split)
    si = {sp: list(datasets.load_dataset("social_i_qa", split=sp)) for sp in ("train", "validation")}
    T["siqa"] = [dict(id=i, nid=f"siqa/val/{i}", q=f"{x['context']} {x['question']} {x['answer' + 'ABC'[int(x['label']) - 1]]}", c="") for i, x in enumerate(si["validation"])]
    cs = {sp: pqrows("tau/commonsense_qa", f) for sp, f in (("train", "data/train-00000-of-00001.parquet"), ("validation", "data/validation-00000-of-00001.parquet"), ("test", "data/test-00000-of-00001.parquet"))}
    T["csqa"] = []
    for sp in ("validation", "test"):
        for x in cs[sp]:
            a = x["choices"]["text"][x["choices"]["label"].index(x["answerKey"])] if x.get("answerKey") else ""
            T["csqa"].append(dict(id=len(T["csqa"]), nid=f"csqa/{sp}/{x['id']}", q=(x["question"] + " " + a).strip(), c=""))
    B0 = pickle.load(open(os.environ["DECON_OUT"] + "/bench_math.pkl", "rb")); tasks = []; items = {}; G = {}
    for tn, its in T.items():
        ti = len(tasks); tasks.append(tn); items[tn] = its; assert ti < 16 and len(its) < (1 << 14), (tn, len(its)); add_grams(tn, its, ti, G)
    pickle.dump(dict(tasks=tasks, items=items, grams={n: np.concatenate(v) for n, v in G.items()}, P=B0["P"]), open(f"{OUT}/bench_midtrain2_extra.pkl", "wb"))
    # agentic + Multi-IF (CC-BY-NC-2.0: reference only)
    BA = pickle.load(open(os.environ["DECON_OUT"] + "/agentic/bench_agentic.pkl", "rb")); mi = []
    with open(hf("facebook/Multi-IF", "multiIF_20241018.csv"), newline="") as f:
        for r in csv.DictReader(f):
            for k in sorted(c for c in r if re.fullmatch(r"turn_\d+_prompt", c)):
                v = r[k]
                if not v or not v.strip(): continue
                try: v = json.loads(v); v = v.get("content", "") if isinstance(v, dict) else str(v)
                except Exception: pass
                if v.strip(): mi.append(dict(id=len(mi), nid=f"multi_if/{r.get('key', '')}/{k}", q=v, c=""))
    tasks = list(BA["tasks"]); items = dict(BA["items"]); G = {n: [A] for n, A in BA["grams"].items()}
    ti = len(tasks); tasks.append("multi_if"); items["multi_if"] = mi; assert ti < 16 and len(mi) < (1 << 14), len(mi); add_grams("multi_if", mi, ti, G)
    pickle.dump(dict(tasks=tasks, items=items, grams={n: np.concatenate(v) for n, v in G.items()}, P=BA["P"]), open(f"{OUT}/bench_agentic_full.pkl", "wb"))
    json.dump([dict(nid=x["nid"], q=x["q"]) for x in mi], open(f"{OUT}/multi_if_prompts.json", "w"))
    # HellaSwag WikiHow titles (all splits)
    titles = set(); labels = set(); nwh = 0
    for sp in ("train", "validation", "test"):
        for x in pqrows("Rowan/hellaswag", f"data/{sp}-00000-of-00001.parquet"):
            if not str(x.get("source_id", "")).startswith("wikihow"): continue
            nwh += 1; labels.add(x["activity_label"])
            m = re.search(r"\[header\]\s*(.*?)\s*(?:\[|$)", x["ctx"])
            t = m.group(1) if m else x["activity_label"]
            titles.add(norm(re.sub(r"^how to\s+", "", t.lower())))
    json.dump(dict(n_wikihow_rows=nwh, titles=sorted(titles), activity_labels=sorted(labels)), open(f"{OUT}/hellaswag_titles.json", "w"))
    json.dump(dict(train=[x["context"] for x in si["train"]], validation=[x["context"] for x in si["validation"]]), open(f"{OUT}/siqa_contexts.json", "w"))
    cp = []
    for sp, rows in cs.items():
        for x in rows:
            a = x["choices"]["text"][x["choices"]["label"].index(x["answerKey"])] if x.get("answerKey") else None
            cp.append(dict(split=sp, concept=x["question_concept"], choices=x["choices"]["text"], answer=a, q=x["question"]))
    json.dump(cp, open(f"{OUT}/csqa_pairs.json", "w"))
    g8 = datasets.load_dataset("openai/gsm8k", "main", split="test"); SK["gsm8k"] = [skeleton(x["question"]) for x in g8]
    json.dump(SK, open(f"{OUT}/skeletons.json", "w"))
    print("DONE", {k: len(v) for k, v in T.items()}, "multi_if", len(mi), "hs titles", len(titles), "wikihow rows", nwh, flush=True)


if __name__ == "__main__":
    main()
