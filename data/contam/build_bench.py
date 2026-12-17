#!/usr/bin/env python
"""Build benchmark items (exact lm-eval 0.4.9.1 splits/fields) + n-gram hash tables for contamination scanning.

Per item:
  query = the eval question + the gold answer text (what a model could memorise)
  ctx   = support / passage (SciQ support, BoolQ passage), else empty
Tokenised with tiktoken gpt2 encode_ordinary, with a leading space (mid-document form).
n-grams: 13-grams for any field with >=13 tokens; 8-grams for queries with 8..12 tokens (short-item fallback);
queries <8 tokens are 'unchecked'. Template filter: drop a gram that occurs in >1% of a benchmark's items.
Output: out/bench.pkl  {tasks: {task: [item dicts]}, grams: {n: uint64 array, columns hash, task, item, field, pos}}
"""
import os, pickle, re
import numpy as np
import tiktoken
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
import datasets

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
P = np.uint64(0x9E3779B97F4A7C15)   # odd multiplier; hash = sum (tok+1) * P^(n-1-j) mod 2^64
enc = tiktoken.get_encoding("gpt2")
TOK = lambda s: enc.encode_ordinary(" " + s.strip()) if s and s.strip() else []


def ngram_hashes(toks, n):
    t = np.asarray(toks, np.uint64) + np.uint64(1)
    L = len(t) - n + 1
    if L <= 0: return np.zeros(0, np.uint64)
    h = np.zeros(L, np.uint64)
    with np.errstate(over="ignore"):
        for j in range(n): h = h * P + t[j:j + L]
    return h


def hs_pre(text):  # lm-eval hellaswag utils.preprocess
    text = text.strip().replace(" [title]", ". "); text = re.sub("\\[.*?\\]", "", text); return text.replace("  ", " ")


def load(path, name=None, split=None):
    return datasets.load_dataset(path, name, split=split)


def build():
    T = {}
    d = load("sciq", split="test")
    T["sciq"] = [dict(id=i, nid=str(i), q=f"{x['question']} {x['correct_answer']}", c=x["support"].lstrip()) for i, x in enumerate(d)]
    for tn, cfg in [("arc_easy", "ARC-Easy"), ("arc_challenge", "ARC-Challenge")]:
        d = load("allenai/ai2_arc", cfg, split="test")
        T[tn] = [dict(id=i, nid=x["id"], q=f"{x['question']} {x['choices']['text'][x['choices']['label'].index(x['answerKey'])]}", c="") for i, x in enumerate(d)]
    d = load("openbookqa", "main", split="test")
    T["openbookqa"] = [dict(id=i, nid=x["id"], q=f"{x['question_stem']} {x['choices']['text'][x['choices']['label'].index(x['answerKey'].lstrip())]}", c="") for i, x in enumerate(d)]
    d = load("baber/piqa", split="validation")
    T["piqa"] = [dict(id=i, nid=str(i), q=f"{x['goal']} {[x['sol1'], x['sol2']][int(x['label'])]}", c="") for i, x in enumerate(d)]
    d = load("Rowan/hellaswag", split="validation")
    T["hellaswag"] = [dict(id=i, nid=str(x["ind"]), q=hs_pre(x["activity_label"] + ": " + x["ctx_a"] + " " + x["ctx_b"].capitalize()) + " " + hs_pre(x["endings"][int(x["label"])]), c="") for i, x in enumerate(d)]
    d = load("winogrande", "winogrande_xl", split="validation")
    T["winogrande"] = [dict(id=i, nid=str(i), q=x["sentence"].replace("_", x["option" + x["answer"]]), c="") for i, x in enumerate(d)]
    d = load("super_glue", "boolq", split="validation")
    T["boolq"] = [dict(id=i, nid=str(x["idx"]), q=f"{x['question']}? {['no', 'yes'][int(x['label'])]}", c=x["passage"]) for i, x in enumerate(d)]
    d = load("EleutherAI/lambada_openai", "default", split="test")
    T["lambada_openai"] = [dict(id=i, nid=str(i), q=x["text"], c="") for i, x in enumerate(d)]
    # mmlu: lm-eval runs one task per subject; id = (subject, index within subject test split)
    cfgs = sorted(datasets.get_dataset_config_names("cais/mmlu")) if os.environ.get("HF_DATASETS_OFFLINE") != "1" else None
    if not cfgs:
        root = os.path.join(os.environ["HF_HOME"], "datasets", "cais___mmlu")
        cfgs = sorted(os.listdir(root))
    cfgs = [c for c in cfgs if c not in ("all", "auxiliary_train")]
    mm = []
    for s in cfgs:
        d = load("cais/mmlu", s, split="test")
        for i, x in enumerate(d):
            mm.append(dict(id=len(mm), nid=f"{s}/{i}", subject=s, sidx=i, q=f"{x['question'].strip()} {x['choices'][int(x['answer'])]}", c=""))
    T["mmlu"] = mm
    print({k: len(v) for k, v in T.items()}, "mmlu subjects", len(cfgs), flush=True)

    tasks = list(T); G = {13: [], 8: []}
    for ti, tn in enumerate(tasks):
        items = T[tn]; per = {13: [], 8: []}
        for it in items:
            it["qt"] = TOK(it["q"]); it["ct"] = TOK(it["c"])
            nq = len(it["qt"]); it["qn"] = 13 if nq >= 13 else (8 if nq >= 8 else 0)
            for f, toks, n in ((0, it["qt"], it["qn"]), (1, it["ct"], 13 if len(it["ct"]) >= 13 else 0)):
                if not n: continue
                h = ngram_hashes(toks, n)
                per[n].append(np.stack([h, np.full(len(h), ti, np.uint64), np.full(len(h), it["id"], np.uint64),
                                        np.full(len(h), f, np.uint64), np.arange(len(h), dtype=np.uint64)], 1))
        # template filter: grams in >1% of this benchmark's items
        thr = max(2, int(np.ceil(0.01 * len(items))))
        for n in (13, 8):
            if not per[n]: continue
            A = np.concatenate(per[n])
            # count distinct items per hash
            ui = np.unique(A[:, [0, 2]], axis=0)
            hh, cnt = np.unique(ui[:, 0], return_counts=True)
            bad = hh[cnt > thr]
            keep = ~np.isin(A[:, 0], bad)
            print(f"{tn} n={n}: grams {len(A):,} unique {len(hh):,} template-dropped hashes {len(bad):,} (thr>{thr} items) rows dropped {(~keep).sum():,}", flush=True)
            G[n].append(A[keep])
            for it in items: it.setdefault(f"tmpl{n}", set())
            badset = set(bad.tolist())
            for it in items:
                for f, toks in ((0, it["qt"]), (1, it["ct"])):
                    nn = it["qn"] if f == 0 else 13
                    if nn != n or len(toks) < n: continue
                    h = ngram_hashes(toks, n)
                    for p in np.flatnonzero(np.isin(h, list(badset))) if badset else []:
                        it[f"tmpl{n}"].add((f, int(p)))
    grams = {n: np.concatenate(G[n]) for n in G if G[n]}
    os.makedirs(OUT, exist_ok=True)
    pickle.dump(dict(tasks=tasks, items=T, grams=grams, P=int(P)), open(f"{OUT}/bench.pkl", "wb"))
    for n, A in grams.items(): print(f"n={n}: {len(A):,} rows, {len(np.unique(A[:, 0])):,} unique hashes", flush=True)
    for tn in tasks:
        it = T[tn]; qn = np.array([x["qn"] for x in it])
        print(f"{tn}: items {len(it)} q13 {np.mean(qn == 13):.3f} q8 {np.mean(qn == 8):.3f} unchecked {np.mean(qn == 0):.3f} "
              f"mean q tok {np.mean([len(x['qt']) for x in it]):.1f} ctx {np.mean([len(x['ct']) for x in it]):.1f}", flush=True)


if __name__ == "__main__":
    build()
