#!/usr/bin/env bash
# data/run_all.sh -- build the published golden-data files end to end, in the exact order of the release build.
# Every step is a plain `python <script> <args>` on one CPU machine (the build used 32 cores and 200 GB RAM per step, and pools
# plus decontamination need about 2 TB of scratch under $GOLDEN_DATA).
#
# usage: bash data/run_all.sh [stage ...]        (default: every stage below, in order; each stage is resumable)
#   stages: prereq pools merge decon select_first assemble_first code_mc select_final math iterate sft val ready
# env:    GOLDEN_DATA (data root, default ./data_cache)  PY (python of a requirements/data.txt venv)  TOK (tokenizer.json)
#         NPROC (worker processes, default 32). pool.py always runs with 32 workers, because it interleaves documents over its
#         workers and that number therefore fixes the document order.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$HERE/common/settings.sh"
GOLDEN_DATA=${GOLDEN_DATA:-$DEFAULT_GOLDEN_DATA}; mkdir -p "$GOLDEN_DATA"; GOLDEN_DATA=$(cd "$GOLDEN_DATA" && pwd)   # absolute, because the steps run in data/pipeline
export GOLDEN_DATA NPROC=${NPROC:-$DEFAULT_WORKERS_FULL} HF_HOME=${HF_HOME:-$GOLDEN_DATA/hf_home}   # the decontamination reads the dataset cache of build_stage0.sh bench
export GOLDEN_REPO=${GOLDEN_REPO:-$(dirname "$HERE")}
PY=${PY:-python}
TOK=${TOK:-$GOLDEN_REPO/tokenizer/tokenizer.json}
export TIKTOKEN_CACHE_DIR=${TIKTOKEN_CACHE_DIR:-$GOLDEN_DATA/base_build/tiktoken_cache} PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
POOL_BUILD=$GOLDEN_DATA/pool_build; FIRST_SEL=$GOLDEN_DATA/first_selection; O=$GOLDEN_DATA/final_build
FIM="--special-map fim"
cd "$HERE/pipeline"
run() { echo "=== $(date -u +%F' '%T) $*"; "$PY" "$@" < /dev/null; }

PRETRAIN_SRC="fwedu4 finemath4 synth finephrase cosmo2 dclm finepdfs stackv2"
MIDTRAIN_SRC="d_cranemath d_math_meta d_progverif d_omr_full omr4k d_tinymath d_cranecode d_code_meta d_ot2_code d_nemo_qa synth_qa d_math
  d_megamatt numina_mt tinygsm d_fim d_flashcards d_rcqa d_flan st2_mt nemo_on4k synth_gen finephrase_mt"

# 0. prerequisites: the extended build of Stage 0 (GPT-2 bins under $GOLDEN_DATA/extended_build: its val docs, SFT set and fiction are
#    reused), the validation files and prompt keys of the base build, and the data/contam benchmark tables. See data/README.md "Stage 0".
#    This only checks that they exist, so that a missing file is found before hours of work.
prereq() {
  local miss=0
  for f in "$GOLDEN_DATA"/extended_build/{pretrain,midtrain,sft}/{train,val}.bin "$GOLDEN_DATA"/base_build/{decay/val.bin,ext_work/sft_keys.npy} \
           "$GOLDEN_DATA"/base_build/{hq_pretrain,midtrain}/mix.json "$GOLDEN_DATA/fineweb-edu-100bt/val.bin" \
           "$GOLDEN_DATA"/extended_tokens/{sft/train.bin,sft/mix.json,tokenizer/tokenizer.json} "$GOLDEN_REPO/data/contam/out/bench.pkl" "$TOK"; do
    [ -e "$f" ] || { echo "missing prerequisite: $f"; miss=1; }; done
  [ $miss = 0 ] || { echo "build Stage 0 first (data/README.md)"; exit 3; }
}
# 1. per-source document pools (GPT-2 ids, tokenizer-independent), forbid set, fiction recovered from the extended build
pools() {
  run aux_pools.py forbid fiction fiction_mt
  for s in $PRETRAIN_SRC; do run pool.py pretrain "$s" --nproc "$POOL_WORKERS"; done
  for s in $MIDTRAIN_SRC; do run pool.py midtrain "$s" --nproc "$POOL_WORKERS"; done
}
# 2. drop forbidden docs, shuffle, cross-source exact dedup. The midtrain pool is merged in the next stage, because its forbid set
#    (forbid_mt) holds the documents of the pretrain plan, which needs the decontaminated pretrain pool.
merge() { run merge.py pretrain; }
# 3. benchmark item tables (+ code benchmarks) and pool decontamination (the document rules); decon_test.py stops the build if it fails
decon() {
  run bench_code.py; run decon_test.py; run decon.py pool pretrain; run select_mix.py pretrain
  run aux_pools.py forbid_mt; run merge.py midtrain; run decon.py pool midtrain
}
# 4-5. first selection + assembly (the final selection is set relative to these 32k shares), GPT-2 copy for the residual rescan
select_first() { run select_mix.py pretrain; run select_mix.py midtrain; }
assemble_first() {
  for st in pretrain midtrain; do
    x=""; [ $st = midtrain ] && x=$FIM
    run assemble.py $st "$TOK" "$FIRST_SEL/$st" $x; run verify_stage.py "$FIRST_SEL/$st"
    run assemble.py $st gpt2 "$POOL_BUILD/gpt2/$st"; run verify_stage.py "$POOL_BUILD/gpt2/$st"
    run decon.py final "$POOL_BUILD/gpt2/$st" ${st}_sel; run fix_extra.py $st; run select_mix.py $st     # selection-time additions (replay)
    run assemble.py $st gpt2 "$POOL_BUILD/gpt2/$st"; run decon.py rescan "$POOL_BUILD/gpt2/$st" ${st}_final            # must be 0
    run assemble.py $st "$TOK" "$FIRST_SEL/$st" $x; run verify_stage.py "$FIRST_SEL/$st"; run cleanup_gpt2.py $st
  done
}
# 6. additions: extra Stack-v2-edu code pool (code -> 14% of pretrain) and the letter-format multiple-choice midtrain block
code_mc() {
  run pool.py pretrain_code_extra stackv2 --nproc "$POOL_WORKERS"; run merge.py pretrain_code_extra; run decon.py pool pretrain_code_extra
  run mc_scan.py midtrain
  run pool.py midtrain_mc mc_flash --nproc "$POOL_WORKERS"; run pool.py midtrain_mc mc_synth --nproc "$POOL_WORKERS"
  run merge.py midtrain_mc; run decon.py pool midtrain_mc
}
# 7. final selection (stages pretrain_release / midtrain_release) with the same select -> final decon -> refill -> rescan loop, 32k assembly
select_final() {
  for st in pretrain_release midtrain_release; do
    out=$O/${st%_release}; x=""; [ $st = midtrain_release ] && x=$FIM
    run select_mix.py $st; run assemble.py $st gpt2 "$POOL_BUILD/gpt2/$st"
    run decon.py final "$POOL_BUILD/gpt2/$st" ${st}_sel; run fix_extra.py $st; run select_mix.py $st
    run assemble.py $st gpt2 "$POOL_BUILD/gpt2/$st"; run verify_stage.py "$POOL_BUILD/gpt2/$st"; run decon.py rescan "$POOL_BUILD/gpt2/$st" ${st}_final
    run assemble.py $st "$TOK" "$out" $x; run verify_stage.py "$out"; run cleanup_gpt2.py $st
  done
  run mc_scan.py midtrain_release
}
# 8. math decontamination (GSM8K / MATH / MATH-500, rule math_benchmark) on the final pretrain and midtrain selections
math() { run bench_math.py; run math_fix.py pretrain_release; run math_fix.py midtrain_release --force; }
# 8b. math_fix.py makes one pass, and the documents it refills from can match a test item themselves. Repeat decontamination and refill
#     until a pass removes nothing (release build: 8, 0 for pretrain and 636, 3, 1, 0 for midtrain), then assemble with the 32k tokenizer.
iterate() { run iterate_fix.py pretrain_release; run iterate_fix.py midtrain_release; }
# 9. SFT: decontaminate the SFT set of the extended build with the full item set, filter the 32k copy, residual rescan (must be 0)
sft() { run decon.py sft "$GOLDEN_DATA/extended_build/sft/train.bin" sft_decon "bench=$POOL_BUILD/contam/bench_math.pkl"; run sft_filter.py; run sft_rescan.py; }
# 10. per-doc source ids of the val sets
val() { run val_docsrc.py; }
# 11. readiness gate (appends DATA_READY to $GOLDEN_DATA/pool_build/STATUS.md only if every check passes)
ready() { run ready.py; }

STAGES=${*:-prereq pools merge decon select_first assemble_first code_mc select_final math iterate sft val ready}
for s in $STAGES; do echo "##### stage $s"; $s; done
