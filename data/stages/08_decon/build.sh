#!/bin/bash
# Benchmark item tables for decontamination, from pinned public upstreams.
#   DATA_DIR=<dir> [DECON_SRC=<download dir>] [SAMPLE=1] [STEPS=fetch,bench0,code,math,agentic,full,extra,midtrain2] [PY=python] bash build.sh
# Writes $DATA_DIR/decon, where stages 02 and 07 look for it. Downloads go to $DECON_SRC (default $DATA_DIR/_src/08_decon).
# SAMPLE=1 : skip the 4.5 GB LiveCodeBench download and stop after bench_math.pkl and agentic/, the tables that stage 02 uses.
# One CPU machine with internet access: 8 cores, about 30 GB RAM, about 10 minutes.
# Python 3.10 with datasets 4.8.5, huggingface_hub 0.36.2, numpy 2.2.6, tiktoken 0.12.0, pyarrow 25.0.1.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); S=$HERE/scripts; PY=${PY:-python}; SAMPLE=${SAMPLE:-0}
: "${DATA_DIR:?set DATA_DIR=<data dir>}"; mkdir -p "$DATA_DIR/decon"; DATA_DIR=$(cd "$DATA_DIR" && pwd)
export DECON_OUT=$DATA_DIR/decon DECON_SRC=${DECON_SRC:-$DATA_DIR/_src/08_decon}; mkdir -p "$DECON_SRC"
# all caches live in $DECON_SRC, so that no unpinned copy is read
export HF_HUB_CACHE=$DECON_SRC/hub HF_DATASETS_CACHE=$DECON_SRC/datasets TIKTOKEN_CACHE_DIR=$DECON_SRC/tiktoken
export HF_DATASETS_OFFLINE=0 HF_HUB_OFFLINE=0 PYTHONUNBUFFERED=1
STEPS=${STEPS:-fetch,bench0,code,math,agentic,full,extra,midtrain2}
if [ "$SAMPLE" = 1 ]; then STEPS=fetch,bench0,code,math,agentic; fi

step() {   # step <name> <script> [args]: run the script if <name> is in $STEPS
  if [[ ",$STEPS," != *",$1,"* ]]; then return 0; fi
  echo "=== $1"; local f=$2; shift 2; "$PY" -I "$S/$f" "$@"
}
if [ "$SAMPLE" = 1 ]; then step fetch fetch_sources.py --skip-lcb; else step fetch fetch_sources.py; fi
step bench0    build_bench.py         # bench.pkl: 10 lm-eval tasks
step code      bench_code.py          # bench_code.pkl: + HumanEval, MBPP, MultiPL-E
step math      bench_math.py          # bench_math.pkl: + GSM8K, MATH, MATH-500
step agentic   bench_agentic.py       # agentic/: BFCL, tau2-bench, IFEval, IFBench
step full      build_full_tables.py   # bench_full.pkl, bench_agentic_full.pkl, short_exact_full.json, if_templates_full.json
step extra     build_extra_tables.py  # bench_code_extra.pkl, bench_agentic_extra.pkl, short_exact_extra.json, sigs_w2c.json
step midtrain2 bench_midtrain2.py     # midtrain2_bench/

# compare with the expected sizes and hashes (with SAMPLE=1 only the files built so far)
EXPECTED=$HERE/expected.json
if [ "$SAMPLE" = 1 ]; then
  EXPECTED=$DECON_OUT/expected_sample.json
  "$PY" - "$HERE/expected.json" "$EXPECTED" <<'EOF'
import json, sys
o = json.load(open(sys.argv[1]))["outputs"]
keep = {k: v for k, v in o.items() if k.startswith("agentic/") or k in ("bench.pkl", "bench_code.pkl", "bench_math.pkl")}
json.dump(dict(outputs=keep), open(sys.argv[2], "w"))
EOF
fi
"$PY" "$HERE/../../check_outputs.py" "$DECON_OUT" "$EXPECTED"
