#!/usr/bin/env python
"""Re-run the selection step (data/pipeline/select_mix.py, unchanged code) from the merged pools + decontamination removals and compare the
resulting plan with the plan the release was assembled from.

  POOL_ROOT=<scratch pool_build root whose pools/ and contam/ are (links to) the build's> GOLDEN_DATA=<data root> \
  python select_check.py <stage> <reference plans dir>
np.savez embeds a zip timestamp, so the arrays (stream, doc, src, ntok) are compared, not the .npz bytes; the plan json is compared minus wall_s."""
import json, os, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
st, ref = sys.argv[1], sys.argv[2]; POOL_BUILD = os.environ["POOL_ROOT"]
subprocess.run([sys.executable, f"{REPO}/data/pipeline/select_mix.py", st], check=True, stdout=subprocess.DEVNULL)
a, b = np.load(f"{POOL_BUILD}/plans/{st}.npz"), np.load(f"{ref}/{st}.npz")
ja, jb = json.load(open(f"{POOL_BUILD}/plans/{st}.json")), json.load(open(f"{ref}/{st}.json"))
for j in (ja, jb): j.pop("wall_s", None)
R = dict(stage=st, arrays_equal={k: bool(np.array_equal(a[k], b[k])) for k in b.files}, json_equal=ja == jb,
         json_diff_keys=sorted(k for k in set(ja) | set(jb) if ja.get(k) != jb.get(k)), plan_docs=int(len(a["doc"])), plan_tokens_gpt2=int(a["ntok"].sum()))
R["status"] = "REPRODUCED-EXACT" if all(R["arrays_equal"].values()) and R["json_equal"] else "MISMATCH"
print(json.dumps(R, indent=1))
