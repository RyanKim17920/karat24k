#!/usr/bin/env bash
# data/stages/01_pretrain/build.sh -- golden-data pretrain + midtrain token bins, pinned to public upstreams.
#
# usage: DATA_DIR=<dir> [SAMPLE=1|0] [REF=<data root of an existing build>] [GOLDEN_DATA=<scratch dir>] [PY=python] [NPROC=16] bash data/stages/01_pretrain/build.sh
#
#   SAMPLE=1 (default) -- verification mode, ~3 CPU-hours, needs REF (a data root holding pool_build/{pools,contam,plans},
#            final_build/, extended_build/{pretrain,midtrain}/val.bin, first_selection/*/mix.json, extended_tokens/tokenizer/tokenizer.json):
#     1. pools   : rebuild the pretrain/cosmo2 and midtrain/d_progverif source pools from a FRESH public download at the pinned commits
#                  (pool_pinned.py) and check them doc-by-doc against REF's merged pools (compare_pool.py)
#     2. decon   : re-run pool decontamination of pretrain_code_extra, midtrain_mc and pretrain from REF's merged pools (decon_check.sh,
#                  MODE=pool = the rule the release build used for pool decontam) and compare remove.npz
#     3. select  : re-run select_mix.py pretrain_release / midtrain_release from REF's pools + decontam decisions, then compare the plans (select_check.py)
#     4. assemble: re-run the final 32k assembly on the first 300,000 plan docs + the full val set of both stages and compare bytes
#                  with REF's final_build/{pretrain,midtrain} (assemble_slice.py)
#   SAMPLE=0 -- full rebuild: data/run_all.sh with every HF access pinned (pin/sitecustomize.py). The prerequisites are listed below,
#            and decon_pool_rule.patch is the one rule switch needed to get the release bytes (README.md "Recipe", step 3).
#            Scratch goes to $GOLDEN_DATA (default $DATA_DIR/_work/golden_data). At the end $DATA_DIR/pretrain/{train,val}.bin link to the result.
# The published files are much easier to get with download.sh. SAMPLE=1 writes only to $DATA_DIR/_work/01_pretrain.
# Expected results: expected.json. Requirements: requirements/data.txt venv. CPU only.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$HERE/../../common/settings.sh"
REPO=$(cd "$HERE/../../.." && pwd)
: "${DATA_DIR:?set DATA_DIR=<data dir>}"; W=$DATA_DIR/_work/01_pretrain; mkdir -p "$W"; DATA_DIR=$(cd "$DATA_DIR" && pwd); W=$(cd "$W" && pwd)
SAMPLE=${SAMPLE:-1}; PY=${PY:-python}; NPROC=${NPROC:-$DEFAULT_WORKERS_STAGE}
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false NPROC
export TIKTOKEN_CACHE_DIR=${TIKTOKEN_CACHE_DIR:-$W/tiktoken_cache}; mkdir -p "$TIKTOKEN_CACHE_DIR"
export SOURCES_LOCK=$HERE/sources.lock.json

if [ "$SAMPLE" = 1 ]; then
  : "${REF:?SAMPLE=1 compares against an existing build: set REF=<data root>}"
  TOK=${TOK:-$REF/extended_tokens/tokenizer/tokenizer.json}
  # 1. fresh public download -> per-source pools (GPT-2 ids, 32 random buckets), compared with the release build's merged pool
  for ss in "pretrain cosmo2" "midtrain d_progverif"; do
    set -- $ss
    GOLDEN_DATA=$HERE/file_lists POOL_ROOT=$W/pool_build "$PY" "$HERE/pool_pinned.py" "$1" "$2" --nproc "$POOL_WORKERS" --fresh   # 32 = the build value: pool.py interleaves docs over nproc workers, so nproc fixes doc order + buckets
    "$PY" "$HERE/compare_pool.py" "$W/pool_build" "$REF/pool_build" "$1" "$2" | tee "$W/compare_pool_$2.json"
  done
  # 2. pool decontamination (the document rules, benchmark table bench_code.pkl) -> remove.npz identical
  REF_POOLS=$REF/pool_build WORK=$W MODE=pool PY=$PY bash "$HERE/decon_check.sh" pretrain_code_extra midtrain_mc pretrain | tee "$W/decon_check.log"
  # 3. selection -> plans identical (pretrain_release first: midtrain_release reads its plan)
  S=$W/sel/pool_build; mkdir -p "$S/plans"; ln -sfn "$REF/pool_build/pools" "$S/pools"; ln -sfn "$REF/pool_build/contam" "$S/contam"
  for st in pretrain_release midtrain_release; do
    GOLDEN_DATA=$REF POOL_ROOT=$S "$PY" "$HERE/select_check.py" $st "$REF/pool_build/plans" | tee "$W/select_$st.json"
  done
  # 4. final assembly (32k tokenizer, FIM sentinel map for midtrain) on a slice -> bytes identical to the released bins
  for st in pretrain midtrain; do
    GOLDEN_DATA=$REF POOL_ROOT=$REF/pool_build "$PY" "$HERE/assemble_slice.py" ${st}_release "$TOK" "$REF/final_build/$st" "$W/assemble_$st" \
      --docs 300000 --val --nproc "$NPROC" | tee "$W/assemble_$st.json"
  done
  # every check prints its own report, and the run fails if one of them found a difference
  if grep -lE '"status": "MISMATCH"|"equal": false' "$W"/{compare_pool_,select_,assemble_}*.json "$W/decon_check.log"; then echo "differences found in the files above"; exit 2; fi
  exit 0
fi

# ---------------- SAMPLE=0: full rebuild ----------------
# Stage 0 prerequisites must already be under $GOLDEN_DATA (data/README.md "Stage 0"): extended_build/ (GPT-2 bins: val docs,
# SFT set, fiction, forbid set), base_build/{decay/val.bin, hq_pretrain, midtrain, ext_work/sft_keys.npy, ...}, fineweb-edu-100bt/val.bin
# (not published, see data/README.md), extended_tokens/tokenizer/tokenizer.json (= golden-data tokenizer/tokenizer.json),
# data/contam/out/bench.pkl. To reproduce the release bytes the pool decontamination must use task_format without its exception: run_all.sh is executed
# with a patched copy of data/pipeline (decon_pool_rule.patch) for stages pools..select_first + code_mc, and with the unpatched
# pipeline from select_final on (see README.md "Recipe", step 3).
export GOLDEN_DATA=${GOLDEN_DATA:-$DATA_DIR/$DEFAULT_GOLDEN_SUBDIR}; mkdir -p "$GOLDEN_DATA"; GOLDEN_DATA=$(cd "$GOLDEN_DATA" && pwd)
export PYTHONPATH=$HERE/pin${PYTHONPATH:+:$PYTHONPATH} NPROC
export TOK=${TOK:-$GOLDEN_DATA/extended_tokens/tokenizer/tokenizer.json}
PATCHED=$GOLDEN_DATA/_repo_pool_rule; rm -rf "$PATCHED"; mkdir -p "$PATCHED/data"; cp -r "$REPO/data/pipeline" "$REPO/data/base" "$REPO/data/common" "$PATCHED/data/"; cp "$REPO/data/run_all.sh" "$PATCHED/data/"
ln -sfn "$REPO/data/contam" "$PATCHED/data/contam"; ln -sfn "$REPO/tokenizer" "$PATCHED/tokenizer"
(cd "$PATCHED/data/pipeline" && patch -p1 < "$HERE/decon_pool_rule.patch")
GOLDEN_REPO=$PATCHED PY=$PY bash "$PATCHED/data/run_all.sh" prereq pools merge decon select_first assemble_first code_mc
GOLDEN_REPO=$REPO PY=$PY bash "$REPO/data/run_all.sh" select_final math iterate val
"$PY" "$HERE/../../check_outputs.py" "$GOLDEN_DATA/final_build" "$HERE/expected.json" | tee "$W/check_outputs.json"
# the configs read $DATA_DIR/pretrain
mkdir -p "$DATA_DIR/pretrain"; for f in train.bin val.bin; do ln -sfn "$GOLDEN_DATA/final_build/pretrain/$f" "$DATA_DIR/pretrain/$f"; done
