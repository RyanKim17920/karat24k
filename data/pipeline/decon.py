#!/usr/bin/env python
"""Decontamination driver (decon_rules.py = stage0_contam.py rules + code benchmarks + the two code rules).
  python decon.py pool <stage>            -> scan + decide on pools/<stage>/pool.bin; contam/<stage>/{hits.npz,decide.json,remove.npz,removed.jsonl}
  python decon.py final <outdir> <name>   -> same rules on the assembled selection, writes remove.npz (selection-time additions, e.g. replay)
  python decon.py rescan <outdir> <name>  -> residual check on an assembled GPT-2 stage (decide --dry: would-be removals must be 0)
  python decon.py sft <gpt2 bin> <name> [dry]  -> same rules on an SFT bin
A last argument bench=<pkl> replaces the item table."""
import json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

CODE = {"stackv2", "code_extra_stackv2", "d_cranecode", "d_fim", "d_code_meta", "d_ot2_code", "replay_stackv2"}


def main():
    for x in list(sys.argv):   # optional trailing bench=<pkl> (math items) -> decon_rules BENCH
        if x.startswith("bench="): os.environ["BENCH"] = x.split("=", 1)[1]; sys.argv.remove(x)
    if sys.argv[1] == "sft":   # chat only, so there are no code-source ids
        import decon_rules
        path, name = sys.argv[2], sys.argv[3]; dry = len(sys.argv) > 4
        decon_rules.scan(name, path, workers("DEFAULT_WORKERS_SCAN") - 2)
        decon_rules.decide(name, path, dry=dry)
        D = json.load(open(f"{POOL_BUILD}/contam/{name}/decide{'_dry' if dry else ''}.json"))
        status(f"decontam SFT {name}: docs {D['docs']:,}, remove {D['removed_docs']:,} ({D['removed_tokens']:,} tok) by rule {D['removed_by_rule']}"); return
    if sys.argv[1] == "pool":
        st = sys.argv[2]; J = json.load(open(f"{POOLS}/{st}/merge.json")); names = J["sources"]
        os.environ["DOCSRC"] = f"{POOLS}/{st}/docsrc.npy"; path = f"{POOLS}/{st}/pool.bin"; name = st; dry = False
    else:   # rescan = dry; final = non-dry decide on the assembled GPT-2 selection (remove.npz in output-doc order -> fix_extra.py)
        od, name = sys.argv[2], sys.argv[3]; J = json.load(open(f"{od}/mix.json")); names = J["src_names"]
        os.environ["DOCSRC"] = f"{od}/train_docsrc.npy"; path = f"{od}/train.bin"; dry = sys.argv[1] == "rescan"
    os.environ["CODE_SRC_IDS"] = ",".join(str(i) for i, n in enumerate(names) if n in CODE)
    print("code source ids", os.environ["CODE_SRC_IDS"], [n for n in names if n in CODE], flush=True)
    import decon_rules
    decon_rules.scan(name, path, workers("DEFAULT_WORKERS_SCAN") - 2)
    decon_rules.decide(name, path, dry=dry)
    J2 = json.load(open(f"{POOL_BUILD}/contam/{name}/decide{'_dry' if dry else ''}.json"))
    status(f"decontam {'RESCAN ' if dry else ''}{name}: docs {J2['docs']:,}, removed/would-remove {J2['removed_docs']:,} docs ({J2['removed_tokens']:,} tok) by rule {J2['removed_by_rule']}")


if __name__ == "__main__":
    main()
