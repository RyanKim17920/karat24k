#!/usr/bin/env python
"""Delete the GPT-2 assembly bins of a stage once its residual rescan found 0 would-remove docs (mix.json/verify.json/docsrc kept)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
for st in sys.argv[1:]:
    D = json.load(open(f"{POOL_BUILD}/contam/{st}_final/decide_dry.json"))
    if D["removed_docs"] != 0: print(st, "rescan would remove", D["removed_docs"], "- NOT deleting"); continue
    for f in ("train.bin", "val.bin"):
        p = f"{POOL_BUILD}/gpt2/{st}/{f}"
        if os.path.exists(p): os.remove(p); print("deleted", p)
    status(f"{st}: rescan 0 -> deleted gpt2/{st} bins")
