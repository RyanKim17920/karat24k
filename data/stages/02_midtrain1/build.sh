#!/bin/bash
# Midtrain-1 data (midtrain1) from public sources.  Usage:  DATA_DIR=<dir> [SAMPLE=1] [DECON_RERUN=1] bash build.sh
# Output: $DATA_DIR/midtrain1 (train.bin is read by configs/midtrain1.toml). Downloads go to $DATA_DIR/_src/02_midtrain1 and intermediate
# files to $DATA_DIR/_work/02_midtrain1. Both can be deleted afterwards.
# One CPU machine: 16 CPUs, about 110 GB RAM, about 60 GB disk plus 20 GB for the base. Python needs numpy 2.2.6, pyarrow,
# tokenizers 0.22.2, tiktoken 0.12.0 and huggingface_hub (DECON_RERUN=1 also needs torch, transformers, datasets and the all-MiniLM-L6-v2 model in the HF cache).
#   SAMPLE=1      : only the 3 small sources (ukisai_qwen38_agent, nemotron_terminal_pivot, nemotron_math_v4_tir): raw and clean pools,
#                   checked against expected.json. No assembly.
#   DECON_RERUN=1 : re-run the decontamination rules instead of applying decisions/removed_raw_*.npy. Needs the output of 08_decon
#                   in $DECON_OUT (default $DATA_DIR/decon).
#   NPROC         : worker processes (default 16)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); SC=$HERE/scripts; DATA=$(cd "$HERE/../.." && pwd); PY=${PY:-python}
. "$DATA/common/settings.sh"
: "${DATA_DIR:?set DATA_DIR=<data dir>}"; mkdir -p "$DATA_DIR"; DATA_DIR=$(cd "$DATA_DIR" && pwd)
DL=$DATA_DIR/_src/02_midtrain1; W=$DATA_DIR/_work/02_midtrain1; OUT_DIR=$DATA_DIR/midtrain1; DECON_OUT=${DECON_OUT:-$DATA_DIR/decon}
export NPROC=${NPROC:-$DEFAULT_WORKERS_STAGE} PYTHONUNBUFFERED=1 RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-$DEFAULT_WORKERS_STAGE} TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
export AGENTIC_DOWNLOADS=$DL/hf AGENTIC_WORK=$W/root TOKJ=$DL/golden-data/tokenizer/tokenizer.json
recipe() { $PY "$DATA/common/json_value.py" "$HERE/recipe.json" "$1"; }
SRCS_ALL=$(recipe sources); EPOCHS=$(recipe epochs); SEED=$(recipe seed); KEEP=$(recipe keep_share)
SRCS=${SAMPLE:+ukisai_qwen38_agent nemotron_terminal_pivot nemotron_math_v4_tir}; SRCS=${SRCS:-$SRCS_ALL}
mkdir -p "$AGENTIC_WORK/pools" "$AGENTIC_WORK/contam"

# 1. public base (golden-data midtrain) and tokenizer, pinned. SAMPLE=1 needs only the tokenizer.
BASE=(midtrain/{train.bin,train_docsrc.npy,val.bin,val_docsrc.npy,mix.json,fim_map.json}); [ -z "${SAMPLE:-}" ] || BASE=()
$PY "$DATA/common/golden_data.py" "$DL/golden-data" ${BASE[@]+"${BASE[@]}"} tokenizer/tokenizer.json
[ -n "${SAMPLE:-}" ] || $PY "$DATA/check_outputs.py" "$DL/golden-data" "$HERE/sources.lock.json" base midtrain/train.bin

# 2. agentic sources at pinned revisions (sha256-checked)
$PY "$SC/download_pinned.py" "$HERE/sources.lock.json" "$AGENTIC_DOWNLOADS" $SRCS

# 3. per source: raw pool (rendered, at most 2048 tokens) -> clean pool (stored decontamination decisions, or re-run)
for X in $SRCS; do
  N=src_$X; $PY "$SC/build_pool.py" "$X"
  if [ "${DECON_RERUN:-0}" = 1 ]; then
    [ -s "$DECON_OUT/bench_math.pkl" ] || { echo "no bench_math.pkl in DECON_OUT=$DECON_OUT, run stage 08 first"; exit 3; }
    POOL_ROOT=$AGENTIC_WORK DECON_ROOT=$AGENTIC_WORK $PY "$DATA/pipeline/decon.py" pool "$N" bench="$DECON_OUT/bench_math.pkl"
    DECON_ROOT=$AGENTIC_WORK BENCH=$DECON_OUT/agentic/bench_agentic.pkl $PY "$SC/scan_agentic.py" "${N}_agentic" "$AGENTIC_WORK/pools/$N/pool.bin"
    AGENTIC_BENCH=$DECON_OUT/agentic PYTHONPATH=$DATA/contam $PY "$SC/decon_agentic.py" "$N" "${N}_clean"
  else
    $PY "$SC/apply_decisions.py" "$X" "$HERE/decisions/removed_raw_$X.npy"
  fi
done
if [ -n "${SAMPLE:-}" ]; then $PY "$SC/check_pools.py" "$HERE/expected.json" "$AGENTIC_WORK/pools" $SRCS; echo "SAMPLE done"; exit 0; fi

# 4. merge (priority order, cross-source exact dedup) -> pools/agentic_all, then 32k lengths of one render variant per epoch
$PY "$SC/merge.py" agentic_all $SRCS_ALL
$PY "$SC/check_pools.py" "$HERE/expected.json" "$AGENTIC_WORK/pools" $SRCS_ALL --merged
$PY "$SC/tok32k.py" agentic_all "$W/tok32k_agentic_all" --variants "$(seq 0 $((EPOCHS - 1)) | paste -sd, -)"

# 5. plan (seed, kept share and epochs from recipe.json, stored exclusions of the final rescan) and 32k assembly on top of the public base
$PY "$SC/plan.py" --base "$DL/golden-data/midtrain" --pool "$AGENTIC_WORK/pools/agentic_all" --lens "$W/tok32k_agentic_all" \
    --exclude "$HERE/decisions/excl_doc.npy" --exclude-rec "$HERE/decisions/excl_rec.npy" --seed "$SEED" --keep-frac "$KEEP" --epochs "$EPOCHS" --out "$W/plan"
$PY "$SC/assemble.py" --base "$DL/golden-data/midtrain" --plan "$W/plan" --pool "$AGENTIC_WORK/pools/agentic_all" --tok "$TOKJ" --out "$OUT_DIR"
$PY "$SC/gen_used_ids.py" "$W/plan/docs.jsonl" "$OUT_DIR/midtrain1_used_ids.json"   # records that stages 04 and 07 must not reuse
$PY "$DATA/check_outputs.py" "$OUT_DIR" "$HERE/expected.json"
echo "midtrain1 rebuilt in $OUT_DIR"
