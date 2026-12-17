#!/usr/bin/env python
"""Item sets for the code and tool-use sources of SFT. Same schema / GPT-2 hashing / template filter as build_full_tables.py
(extend() is imported from it); NEW tasks only, in separate pickles, so bench_full.pkl and bench_agentic_full.pkl do not change:
  bench_code_extra.pkl : livecodebench (code_generation_lite test..test6 = release_v1..v6, unique question_id; query = statement + starter code)
                        bigcodebench (v0.1.4, 1,140 tasks x 2 items: complete_prompt + canonical_solution, instruct_prompt)
                        humanevalplus (prompt + canonical_solution), mbppplus (prompt + code + test_list)
  bench_agentic_extra.pkl  : when2call (test mcq + llm_judge, unique normalized question)
  short_exact_extra.json : normalized <8-token queries of the new items (rule short_query);  sigs_w2c.json : When2Call tool signatures"""
import glob, json, os, sys
import numpy as np
import pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pins
from build_bench import P
from build_full_tables import extend, dump, norm, jl

OUT = os.environ["DECON_OUT"]; DL = pins.HF


def pqrows(p): return pq.read_table(p).to_pylist()


def lcb():
    its = []; seen = set()
    for x in jl(f"{DL}/livecodebench__code_generation_lite/problems.jsonl"):
        if x["question_id"] in seen: continue
        seen.add(x["question_id"]); q = (x["question_content"] or "").strip()
        if x.get("starter_code"): q += "\n" + x["starter_code"]
        its.append(dict(id=len(its), nid=f"lcb/{x['platform']}/{x['question_id']}", q=q, c=""))
    return its


def bcb():
    its = []; seen = set()
    for f in sorted(glob.glob(f"{DL}/bigcode__bigcodebench/data/v0.1.4-*.parquet")):
        for x in pqrows(f):
            if x["task_id"] in seen: continue
            seen.add(x["task_id"])
            its.append(dict(id=len(its), nid=f"bcb/{x['task_id']}/complete", q=x["complete_prompt"] + x["canonical_solution"], c=""))
            its.append(dict(id=len(its), nid=f"bcb/{x['task_id']}/instruct", q=x["instruct_prompt"], c=""))
    return its


def heplus():
    return [dict(id=i, nid=f"heplus/{x['task_id']}", q=x["prompt"] + x["canonical_solution"], c="") for i, x in
            enumerate(pqrows(glob.glob(f"{DL}/evalplus__humanevalplus/data/*.parquet")[0]))]


def mbppplus():
    out = []
    for i, x in enumerate(pqrows(glob.glob(f"{DL}/evalplus__mbppplus/data/*.parquet")[0])):
        out.append(dict(id=i, nid=f"mbppplus/{x['task_id']}", q=x["prompt"] + "\n" + x["code"] + "\n" + "\n".join(x.get("test_list") or []), c=""))
    return out


def when2call():
    its = []; seen = set(); sigs = []; sseen = set()
    for fn in ("when2call_test_mcq.jsonl", "when2call_test_llm_judge.jsonl"):
        for x in jl(f"{DL}/nvidia__When2Call/test/{fn}"):
            q = x["question"]; k = norm(q)
            if k and k not in seen: seen.add(k); its.append(dict(id=len(its), nid=f"when2call/{fn.split('_')[2].split('.')[0]}/{x['uuid']}", q=q, c=""))
            for t in x.get("tools") or []:
                t = json.loads(t) if isinstance(t, str) else t
                ps = sorted(((t.get("parameters") or {}).get("properties") or {}).keys()); key = (t.get("name"), tuple(ps))
                if t.get("name") and key not in sseen: sseen.add(key); sigs.append(dict(name=t["name"], params=ps, src="when2call"))
    return its, sigs


def main():
    empty = lambda: dict(tasks=[], items={}, grams={13: np.zeros((0, 5), np.uint64), 8: np.zeros((0, 5), np.uint64)}, P=P)
    short = {}
    T = {"livecodebench": lcb(), "bigcodebench": bcb(), "humanevalplus": heplus(), "mbppplus": mbppplus()}
    for k, v in T.items(): print(k, len(v), "items", flush=True)
    N = extend(empty(), T, short); dump(N, f"{OUT}/bench_code_extra.pkl"); print("bench_code_extra", N["tasks"], {n: len(a) for n, a in N["grams"].items()}, flush=True)
    w, sigs = when2call(); print("when2call", len(w), "items", len(sigs), "tool sigs", flush=True)
    A = extend(empty(), {"when2call": w}, short); dump(A, f"{OUT}/bench_agentic_extra.pkl"); print("bench_agentic_extra", A["tasks"], {n: len(a) for n, a in A["grams"].items()}, flush=True)
    json.dump(short, open(f"{OUT}/short_exact_extra.json", "w")); json.dump(dict(when2call=sigs), open(f"{OUT}/sigs_w2c.json", "w"))
    print("short_exact_extra", len(short), "DONE", flush=True)


if __name__ == "__main__":
    main()
