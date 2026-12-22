#!/usr/bin/env python
"""Append DATA_READY to STATUS.md iff every check passes: verify all_pass for pretrain/midtrain/sft, final rescans 0 (first item set and
bench_math math pass) for pretrain_release/midtrain_release, SFT decide with bench_math applied (removed docs filtered)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
O = f"{GOLDEN_DATA}/final_build"; L = lambda p: json.load(open(p)) if os.path.exists(p) else None
chk = {}
for s in ("pretrain", "midtrain"): chk[f"verify_{s}"] = bool((L(f"{O}/{s}/verify.json") or {}).get("all_pass"))
chk["verify_sft"] = bool((L(f"{O}/sft/verify.json") or {}).get("all_pass"))
for st in ("pretrain_release", "midtrain_release"):
    mf = L(f"{POOL_BUILD}/contam/{st}_mathfix.json") or {}; chk[f"{st}_final_rescan_0"] = mf.get("final_rescan_removed") == 0
sm = L(f"{O}/sft/mix.json") or {}; sd = L(f"{POOL_BUILD}/contam/sft_decon/decide.json") or {}
chk["sft_filtered"] = sm.get("decontam_release", {}).get("removed_docs") == sd.get("removed_docs")
chk["sft_final_rescan_0"] = (L(f"{POOL_BUILD}/contam/sft_residual/decide_dry.json") or {}).get("removed_docs") == 0
print(json.dumps(chk, indent=1))
if all(chk.values()):
    with open(f"{POOL_BUILD}/STATUS.md", "a") as f: f.write("DATA_READY\n")
    print("DATA_READY")
else: status(f"ready: NOT ready {chk}"); sys.exit(1)
