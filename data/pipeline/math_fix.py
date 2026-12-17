#!/usr/bin/env python
"""Math-benchmark decontam pass on a FINAL stage (pretrain_release / midtrain_release), bench_math.pkl (adds GSM8K / MATH / MATH-500, rule math_benchmark).
  python math_fix.py <stage> [--force]
1. GPT-2 assembly of the current plan -> gpt2/<stage>
2. decon.py final (bench_math) -> contam/<stage>_mathsel (non-dry: what would be removed, with sources via fix_extra)
3. if anything is removed (or --force, e.g. midtrain after pretrain changed): fix_extra -> select -> GPT-2 assembly -> verify -> rescan
   <stage>_final (bench_math) -> 32k assembly (+FIM map for midtrain) -> verify
   else: the mathsel pass (0 removals on the final selection with the full item set) IS the rescan; it is copied to <stage>_final.
4. delete the GPT-2 bins if the final rescan is 0.  Writes contam/<stage>_mathfix.json."""
import json, os, shutil, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from common import run_step as run


def main():
    st = sys.argv[1]; force = "--force" in sys.argv
    if st == "midtrain_release" and os.path.exists(f"{POOL_BUILD}/contam/pretrain_release_mathfix.json") and json.load(open(f"{POOL_BUILD}/contam/pretrain_release_mathfix.json"))["rebuilt"]:
        force = True   # pretrain_release plan changed -> midtrain_release replay / pretrain-dup exclusion must be recomputed
    G2 = f"{POOL_BUILD}/gpt2/{st}"
    run("assemble.py", st, "gpt2", G2)
    run("decon.py", "final", G2, f"{st}_mathsel", BENCH_MATH)
    D = json.load(open(f"{POOL_BUILD}/contam/{st}_mathsel/decide.json")); rep = dict(stage=st, mathsel_removed=D["removed_docs"], mathsel_by_rule=D["removed_by_rule"], forced=force)
    if D["removed_docs"] or force:
        if D["removed_docs"]: run("fix_extra.py", st, f"{st}_mathsel")
        run("select_mix.py", st); run("assemble.py", st, "gpt2", G2); run("verify_stage.py", G2)
        run("decon.py", "rescan", G2, f"{st}_final", BENCH_MATH)
        assemble_final(st); rep["rebuilt"] = True
    else:
        os.makedirs(f"{POOL_BUILD}/contam/{st}_final", exist_ok=True); shutil.copyfile(f"{POOL_BUILD}/contam/{st}_mathsel/decide.json", f"{POOL_BUILD}/contam/{st}_final/decide_dry.json"); rep["rebuilt"] = False
    R = json.load(open(f"{POOL_BUILD}/contam/{st}_final/decide_dry.json")); rep["final_rescan_removed"] = R["removed_docs"]
    rep["math_tables"] = {b: R["tables"][b] for b in ("gsm8k", "math", "math500")}
    jdump(rep, f"{POOL_BUILD}/contam/{st}_mathfix.json"); status(f"math_fix {st}: mathsel removed {D['removed_docs']} {D['removed_by_rule']}; rebuilt {rep['rebuilt']}; final rescan {R['removed_docs']}")
    run("cleanup_gpt2.py", st)


if __name__ == "__main__":
    main()
