#!/bin/bash
# RL prompt pools (math, code, IF, agentic) from public sources. README.md explains the steps.
# usage: DATA_DIR=<dir> [DECON_OUT=<output of stage 08>] [STEPS="first backfill assemble check"] [PY=python3] [NPROC=8] bash build.sh
#        DATA_DIR=<dir> SAMPLE=1 bash build.sh
#   writes $DATA_DIR/rl/<domain>/{train,panel}.jsonl and $DATA_DIR/rl/rl_ukeys.pre_backfill.npy, and compares them with expected.json.
#   Downloads go to $RL_DL (87 GB) and intermediate files to $RL_WORK. Both can be deleted afterwards.
#   DECON_OUT (default $DATA_DIR/decon) must hold bench_math.pkl, agentic/bench_agentic.pkl, agentic/sigs.json and agentic/if_templates.json (stage 08 with SAMPLE=1 is enough).
#   SAMPLE=1 : read and render ten small sources (0.2 GB) and compare those files with expected_work.json. Needs no DECON_OUT.
# Python 3.12 with numpy 2.2.6, pyarrow 24.0.0, tokenizers 0.22.2, huggingface_hub 0.36.2, math-verify and sympy.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); S=$HERE/scripts; PY=${PY:-python3}
. "$HERE/../../common/settings.sh"
: "${DATA_DIR:?set DATA_DIR=<output dir>}"; mkdir -p "$DATA_DIR"; DATA_DIR=$(cd "$DATA_DIR" && pwd)
export RL_OUT=$DATA_DIR/rl RL_DL=${RL_DL:-$DATA_DIR/_src/07_rl_pools} RL_WORK=${RL_WORK:-$DATA_DIR/_work/07_rl_pools} NPROC=${NPROC:-$DEFAULT_WORKERS}
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=true
mkdir -p "$RL_OUT" "$RL_DL" "$RL_WORK"
CHECK=$HERE/../../check_outputs.py

if [ "${SAMPLE:-0}" = 1 ]; then
  FIRST="gsm8k openthink libremath rl_math_v2"; BACKFILL="cascade polaris acereason deepscaler synth_apigen xlam_irrel"
  # shellcheck disable=SC2086
  { $PY "$S/fetch_sources.py" "$HERE/sources.lock.json" "$RL_DL" $FIRST $BACKFILL
    $PY "$S/build_sources.py" $FIRST; $PY "$S/finalize.py" prep $FIRST
    $PY "$S/backfill_sources.py" $BACKFILL; $PY "$S/backfill.py" prep $BACKFILL; }
  $PY - "$HERE/expected_work.json" "$RL_WORK/expected_sample.json" $FIRST $BACKFILL <<'EOF'
import json, sys
src, dst, *names = sys.argv[1:]; o = json.load(open(src))["outputs"]
keep = {k: v for k, v in o.items() if "stage/" in k and k.split("/")[-1].split(".")[0] in names}
json.dump(dict(outputs=keep), open(dst, "w"))
EOF
  $PY "$CHECK" "$RL_WORK" "$RL_WORK/expected_sample.json"; echo "SAMPLE done"; exit 0
fi

DECON_OUT=${DECON_OUT:-$DATA_DIR/decon}
[ -s "$DECON_OUT/bench_math.pkl" ] || { echo "no bench_math.pkl in DECON_OUT=$DECON_OUT, run stage 08 first"; exit 3; }
DECON_OUT=$(cd "$DECON_OUT" && pwd); export DECON_OUT
STEPS=${STEPS:-first backfill assemble check}
has() { [[ " $STEPS " == *" $1 "* ]]; }

if has first; then                        # the pools of 2026-12-05 -> $RL_WORK/first and rl_ukeys.pre_backfill.npy
  $PY "$S/fetch_sources.py" "$HERE/sources.lock.json" "$RL_DL" first
  $PY "$S/build_sources.py"
  $PY "$S/finalize.py" prep
  $PY "$S/decon.py"
  $PY "$S/finalize.py" final
  cmp "$RL_OUT/rl_ukeys.pre_backfill.npy" "$HERE/../../common/rl_ukeys.pre_backfill.npy"     # the pinned copy that stage 04 reads
fi
if has backfill; then                     # the sources added on 2026-12-08 -> $RL_WORK/backfill/final
  $PY "$S/fetch_sources.py" "$HERE/sources.lock.json" "$RL_DL" backfill
  $PY "$S/backfill_sources.py"
  $PY "$S/backfill.py" prep
  $PY "$S/backfill.py" filter
  $PY "$S/backfill.py" select
fi
if has assemble; then $PY "$S/assemble.py"; fi
if has check; then $PY "$CHECK" "$RL_OUT" "$HERE/expected.json"; fi
