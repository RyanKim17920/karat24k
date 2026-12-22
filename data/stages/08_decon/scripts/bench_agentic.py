#!/usr/bin/env python
"""Agentic/IF decontam item set (decon_rules format; same n-gram rules as bench_math.py: GPT-2 tokens with leading space, 13-grams, 8-gram fallback for
8-12-token queries, <8 unchecked [-> exact-match table], template filter = gram in >1% of a benchmark's items dropped).
Official sources (pins.py): BFCL v4 (gorilla bfcl_eval/data) + BFCL v3 files (last pre-rename commit), tau2-bench (airline/retail/telecom tasks,
policies, tech-support docs, DB records), IFEval (google/IFEval), IFBench (allenai/IFBench data/IFBench_test.jsonl + HF IFBench_multi-turn).
Outputs ($DECON_OUT/agentic/):  bench_agentic.pkl (decon_rules: tasks/items/grams/P)  sigs.json (bfcl_tool/tau2_tool: tool signatures)  ref_texts.json (references of the rule embedding)
                   short_exact.json (normalized <8-token queries)  if_templates.json (IFBench 58 + IFEval 25 constraint description templates)"""
import ast, glob, json, os, pickle, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pins
from build_bench import ngram_hashes, TOK, P

G = pins.GIT; HF = pins.HF; OUT = os.environ["DECON_OUT"] + "/agentic"
BF4 = f"{G}/gorilla/berkeley-function-call-leaderboard/bfcl_eval/data"; BF3 = f"{G}/bfcl_v3/berkeley-function-call-leaderboard/data"
TAU = f"{G}/tau2-bench/data/tau2/domains"; TAUS = f"{G}/tau2-bench/src/tau2/domains"


def jl(p):
    with open(p) as f: return [json.loads(l) for l in f if l.strip()]


def norm(s): return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s.lower())).strip()


def bfcl_items():
    T = {"bfcl_nonlive": [], "bfcl_live": [], "bfcl_multiturn": [], "bfcl_agentic": []}; seen = set(); funcs = []
    files = sorted(glob.glob(f"{BF4}/BFCL_v4_*.json")) + sorted(glob.glob(f"{BF3}/BFCL_v3_*.json"))
    for p in files:
        b = os.path.basename(p)
        if "format_sensitivity" in b: continue
        cat = "bfcl_multiturn" if "multi_turn" in b else "bfcl_live" if "_live_" in b else "bfcl_agentic" if ("web_search" in b or "memory" in b) else "bfcl_nonlive"
        for x in jl(p):
            q = " ".join(m["content"] for turn in x.get("question", []) for m in (turn if isinstance(turn, list) else [turn]) if isinstance(m, dict) and m.get("role") == "user")
            fs = x.get("function") or []; funcs += fs
            key = (cat, norm(q))
            if not q.strip() or key in seen: continue
            seen.add(key); T[cat].append(dict(id=len(T[cat]), nid=f"{b.replace('.json','')}/{x['id']}", q=q, c=" ".join(str(f.get("description", "")) for f in fs)))
    for p in sorted(glob.glob(f"{BF4}/memory_prereq_conversation/*.json")):
        for x in jl(p):
            q = " ".join(m["content"] for turn in x.get("question", []) for m in (turn if isinstance(turn, list) else [turn]) if isinstance(m, dict) and m.get("role") == "user")
            if q.strip(): T["bfcl_agentic"].append(dict(id=len(T["bfcl_agentic"]), nid=f"memory_prereq/{os.path.basename(p)}/{x.get('id')}", q=q, c=""))
    mt = {}
    for p in sorted(glob.glob(f"{BF4}/multi_turn_func_doc/*.json")):
        fs = jl(p); funcs += fs; mt[os.path.basename(p)[:-5]] = " ".join(f"{f['name']}: {f.get('description','')}" for f in fs)
    return T, funcs, mt


def tau_tools():
    sig = []
    for d in ("airline", "retail", "telecom"):
        for f in ("tools.py", "user_tools.py"):
            p = f"{TAUS}/{d}/{f}"
            if f == "user_tools.py" and not os.path.exists(p): continue   # only some domains have tools for the user
            for n in ast.walk(ast.parse(open(p).read())):
                if isinstance(n, ast.FunctionDef) and any("is_tool" in ast.unparse(dc) for dc in n.decorator_list):
                    sig.append(dict(name=n.name, params=sorted(a.arg for a in n.args.args + n.args.kwonlyargs if a.arg != "self"), domain=d, file=f,
                                    desc=(ast.get_docstring(n) or "")[:300]))
    return sig


def chunks(text, n=200):
    t = TOK(text); out = []
    import tiktoken; e = tiktoken.get_encoding("gpt2")
    for i in range(0, len(t), n): out.append(e.decode(t[i:i + n]).strip())
    return [c for c in out if c]


def tau_items():
    T = {}; refs = []
    for d in ("airline", "retail", "telecom"):
        its = []; tasks = json.load(open(f"{TAU}/{d}/tasks.json"))
        for x in tasks:
            ins = (x.get("user_scenario") or {}).get("instructions") or {}
            q = " ".join(str(ins.get(k) or "") for k in ("reason_for_call", "known_info", "unknown_info", "task_instructions")) if isinstance(ins, dict) else str(ins)
            its.append(dict(id=len(its), nid=f"tau2/{d}/task/{x['id']}", q=q, c=str((x.get("description") or {}).get("purpose") or "")))
            refs.append(dict(kind=f"tau2_{d}_task", text=q[:1500]))
        for md in sorted(glob.glob(f"{TAU}/{d}/*.md")) + sorted(glob.glob(f"{TAU}/{d}/workflows/**/*.md", recursive=True)):
            for k, c in enumerate(chunks(open(md).read())):
                its.append(dict(id=len(its), nid=f"tau2/{d}/{os.path.relpath(md, TAU)}#{k}", q=c, c="")); refs.append(dict(kind=f"tau2_{d}_policy", text=c))
        # DB seed records (names / ids / addresses), ~200-token chunks, capped (decon_rules: < 16384 items per task)
        dbp = f"{TAU}/{d}/db.json"
        if os.path.exists(dbp):   # telecom keeps its records in db.toml, which is not read
            db = json.load(open(dbp)); recs = []
            for tab, rows in db.items():
                if isinstance(rows, dict):
                    for k, v in rows.items(): recs.append(f"{tab} {k} " + json.dumps(v, ensure_ascii=False))
            cap = 15000 - len(its); step = max(1, len(recs) // max(cap, 1) + 1); buf = ""
            for r in recs:
                buf += " " + r
                if len(buf) > 900: its.append(dict(id=len(its), nid=f"tau2/{d}/db#{len(its)}", q=buf[:1200], c="")); buf = ""
                if len(its) >= 16000: break
        T[f"tau2_{d}"] = its[:16000]
    return T, refs


def if_items():
    T = {}; ife = jl(f"{HF}/google__IFEval/ifeval_input_data.jsonl")
    T["ifeval"] = [dict(id=i, nid=f"ifeval/{x['key']}", q=x["prompt"], c="") for i, x in enumerate(ife)]
    ifb = jl(f"{G}/IFBench/data/IFBench_test.jsonl")
    T["ifbench"] = [dict(id=i, nid=f"ifbench/{x['key']}", q=x["prompt"], c="") for i, x in enumerate(ifb)]
    import pyarrow.parquet as pq; mt = []
    for p in sorted(glob.glob(f"{HF}/allenai__IFBench_multi-turn/*/*.parquet")):
        for x in pq.read_table(p).to_pylist():
            msgs = x.get("messages") or []   # test input = the prior turns (user + assistant) + the final constraint prompt
            q = " ".join(str(m.get("content", "")) for m in msgs if isinstance(m, dict)) + " " + str(x.get("prompt") or "")
            if q.strip(): mt.append(dict(id=len(mt), nid=f"ifbench_mt/{os.path.basename(os.path.dirname(p))}/{x.get('key', len(mt))}", q=q, c=""))
    T["ifbench_mt"] = mt
    return T


def if_templates():
    out = {}
    for name, p in (("ifbench", f"{G}/IFBench/ifbench/instructions.py"), ("ifeval", f"{G}/ifeval_gr/instruction_following_eval/instructions.py")):
        pats, skipped = [], 0
        for n in ast.walk(ast.parse(open(p).read())):
            if isinstance(n, ast.Assign) and any(ast.unparse(t).endswith("_description_pattern") for t in n.targets):
                try: pats.append(ast.literal_eval(n.value))
                except Exception: skipped += 1
        out[name] = dict(patterns=sorted(set(pats)), n=len(set(pats)), non_literal_skipped=skipped)
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    B0 = pickle.load(open(os.environ["DECON_OUT"] + "/bench_math.pkl", "rb")); assert int(B0["P"]) == int(P)
    TB, funcs, mtdesc = bfcl_items(); TT, refs = tau_items(); TI = if_items()
    T = {**TB, **TT, **TI}; tasks = []; items = {}; G_ = {13: [], 8: []}; short = {}
    for tn, its in T.items():
        ti = len(tasks); tasks.append(tn); items[tn] = its; per = {13: [], 8: []}
        assert ti < 16 and len(its) < (1 << 14), (tn, ti, len(its))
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
            keep = ~np.isin(A[:, 0], bad); G_[n].append(A[keep]); print(f"{tn} n={n}: grams {len(A):,} template-dropped {len(bad):,}", flush=True)
        qn = np.array([x["qn"] for x in its]); print(f"{tn}: items {len(its)} q13 {np.mean(qn == 13):.3f} q8 {np.mean(qn == 8):.3f} unchecked {np.mean(qn == 0):.3f}", flush=True)
    pickle.dump(dict(tasks=tasks, items=items, grams={n: np.concatenate(v) for n, v in G_.items() if v}, P=B0["P"]), open(f"{OUT}/bench_agentic.pkl", "wb"))
    bsig = [dict(name=f["name"], params=sorted((f.get("parameters") or {}).get("properties", {}).keys()) if isinstance((f.get("parameters") or {}).get("properties"), dict) else [], src="bfcl")
            for f in funcs if isinstance(f, dict) and f.get("name")]
    uniq = {(s["name"], tuple(s["params"]), s["src"]): s for s in bsig}
    json.dump(dict(bfcl=list(uniq.values()), tau2=tau_tools()), open(f"{OUT}/sigs.json", "w"))
    refs += [dict(kind="bfcl_multiturn_class", text=f"{k}: {v}"[:1500]) for k, v in mtdesc.items()]
    json.dump(refs, open(f"{OUT}/ref_texts.json", "w")); json.dump(short, open(f"{OUT}/short_exact.json", "w"))
    json.dump(if_templates(), open(f"{OUT}/if_templates.json", "w"), indent=1)
    S = dict(tasks={tn: len(v) for tn, v in items.items()}, bfcl_sigs=len(uniq), tau2_sigs=len(tau_tools()), refs=len(refs), short_exact=len(short))
    json.dump(S, open(f"{OUT}/bench_stats.json", "w"), indent=1); print("DONE", S, flush=True)


if __name__ == "__main__":
    main()
