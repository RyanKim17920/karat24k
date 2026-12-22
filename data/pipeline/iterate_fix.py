#!/usr/bin/env python
"""Make a stage's FINAL selection clean under the full bench_math item set by iterating
   GPT-2 assembly -> decon.py final (non-dry) -> fix_extra -> select   until a pass removes 0 docs
(refills come from the same sources by rank and can match a test item themselves, so the one pass of math_fix.py is not enough).
The last pass (0 removals on the assembled final selection) is the final rescan -> contam/<st>_final/decide_dry.json + <st>_mathfix.json.
Then 32k assembly (+FIM map for midtrain), verify, delete GPT-2 bins.   Usage: python iterate_fix.py <stage> [max_iter=6]

run_all.sh runs it after `math_fix.py pretrain_release` and `math_fix.py midtrain_release --force`. Removed documents per pass in the
release build: pretrain_release 8, 0. midtrain_release 636, 3, 1, 0."""
import json, os, shutil, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from common import run_step as run


def main():
    st = sys.argv[1]; mx = int(sys.argv[2]) if len(sys.argv) > 2 else 6; G2 = f"{POOL_BUILD}/gpt2/{st}"; hist = []
    if st == "midtrain_release": run("select_mix.py", st)   # pretrain_release plan may have changed -> replay / pretrain-dup exclusions recomputed
    for i in range(1, mx + 1):
        run("assemble.py", st, "gpt2", G2); nm = f"{st}_iter{i}"
        run("decon.py", "final", G2, nm, BENCH_MATH)
        D = json.load(open(f"{POOL_BUILD}/contam/{nm}/decide.json")); hist.append(dict(iter=i, removed=D["removed_docs"], tokens=D["removed_tokens"], by_rule=D["removed_by_rule"]))
        try: os.remove(f"{POOL_BUILD}/contam/{nm}/hits.npz")
        except OSError: pass
        status(f"iterate_fix {st} pass {i}: removed {D['removed_docs']} docs {D['removed_by_rule']}")
        if D["removed_docs"] == 0: break
        run("fix_extra.py", st, nm); run("select_mix.py", st)
    else:
        raise SystemExit(f"{st}: still removing after {mx} passes")
    os.makedirs(f"{POOL_BUILD}/contam/{st}_final", exist_ok=True); shutil.copyfile(f"{POOL_BUILD}/contam/{nm}/decide.json", f"{POOL_BUILD}/contam/{st}_final/decide_dry.json")
    run("verify_stage.py", G2)
    mf = json.load(open(f"{POOL_BUILD}/contam/{st}_mathfix.json")); mf.update(iterations=hist, final_rescan_removed=D["removed_docs"], final_rescan_name=nm,
                                                                    math_tables={b: D["tables"][b] for b in ("gsm8k", "math", "math500")})
    jdump(mf, f"{POOL_BUILD}/contam/{st}_mathfix.json")
    assemble_final(st)
    run("cleanup_gpt2.py", st)


if __name__ == "__main__":
    main()
