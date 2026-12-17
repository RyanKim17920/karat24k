#!/bin/bash
# Midtrain-2 token files of both stages from the 35 source pools, then compare every file with expected.json.
# usage: DATA_DIR=<dir> POOLS=<dir with the source pools> [SAMPLE=1] [PY=python] [NPROC=16] bash build.sh
#   writes $DATA_DIR/midtrain2_s1  train_2k.bin, train_4k.bin              read by configs/midtrain2_s1.toml
#          $DATA_DIR/midtrain2_s2  train_8k.bin, train_16k.bin, train_32k.bin   read by configs/midtrain2_s2.toml
#          and in both folders val.bin, *_docsrc.npy, *_docs.npz and work/plan.{npz,json}
#   SAMPLE=1 : plan both stages but write only the validation files. Needs the same pools.
# Most of the pools cannot be rebuilt from this repository. README.md says which ones can.
# Linux with about 120 GB RAM, no GPU and no download. Python with numpy 2.2.6, tokenizers 0.22.2 and tiktoken 0.12.0.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); REPO=$(cd "$HERE/../../.." && pwd)
. "$HERE/../../common/settings.sh"
: "${DATA_DIR:?set DATA_DIR=<data dir>}" "${POOLS:?set POOLS=<dir with the source pools>}"
PY=${PY:-python}; NPROC=${NPROC:-$DEFAULT_WORKERS_STAGE}; SAMPLE=${SAMPLE:-0}
mkdir -p "$DATA_DIR"; DATA_DIR=$(cd "$DATA_DIR" && pwd); POOLS=$(cd "$POOLS" && pwd)
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false

# the tokenizer must be the recorded one, and every pool must be there
"$PY" - "$REPO/tokenizer/tokenizer.json" "$HERE/sources.lock.json" "$POOLS" <<'PYEOF'
import hashlib, json, os, sys
tok, lock, pools = sys.argv[1:]; L = json.load(open(lock))
got = hashlib.sha256(open(tok, "rb").read()).hexdigest()
if got != L["tokenizer"]["sha256"]: sys.exit(f"sha256 mismatch for {tok}: {got}")
need = lambda p: ["pool.bin", "index.npz", "stats.json"] + [f"removals/{f}" for f in L["pools"][p]["removals"]]
missing = [p for p in L["pools"] if not all(os.path.isfile(os.path.join(pools, p, f)) for f in need(p))]
if missing: sys.exit(f"{len(missing)} of {len(L['pools'])} pools are missing or incomplete in {pools}: " + " ".join(missing) + ". README.md describes them.")
PYEOF

for stage in 1 2; do   # stage 2 reads the plan and the validation documents of stage 1
  args=(--stage "$stage" --out "$DATA_DIR" --pools "$POOLS" --nproc "$NPROC"); files=()
  if [ "$SAMPLE" = 1 ]; then files=(--files val); fi
  echo "=== stage $stage"
  "$PY" "$HERE/scripts/assemble.py" plan "${args[@]}"
  "$PY" "$HERE/scripts/assemble.py" prune "${args[@]}"
  "$PY" "$HERE/scripts/assemble.py" write "${args[@]}" ${files[@]+"${files[@]}"}
done

EXPECTED=$HERE/expected.json
if [ "$SAMPLE" = 1 ]; then   # compare only the plans and the validation files
  mkdir -p "$DATA_DIR/_work/03_midtrain2"; EXPECTED=$DATA_DIR/_work/03_midtrain2/expected_sample.json
  "$PY" - "$HERE/expected.json" "$EXPECTED" <<'PYEOF'
import json, sys
o = json.load(open(sys.argv[1]))["outputs"]
keep = {k: v for k, v in o.items() if "/work/plan." in k or k.split("/")[-1].startswith("val")}
json.dump(dict(outputs=keep), open(sys.argv[2], "w"))
PYEOF
fi
"$PY" "$HERE/../../check_outputs.py" "$DATA_DIR" "$EXPECTED"
