#!/usr/bin/env bash
# data/build_stage0.sh -- Stage 0 of the data build: the base build (GPT-2 ids) and the extended build (base + extension, folder extended_build).
# The published files take their validation docs, SFT set and fiction docs from it, plus the 32k re-tokenization and the decontamination tables.
# Most users do NOT need this: the training runs only need the published files. The full Stage 0 needs one file that is not published
# and that no script here builds: a FineWeb-Edu validation file, $GOLDEN_DATA/fineweb-edu-100bt/val.bin (step main).
# Only `base`, which also writes the PREP_SFT folder, and `bench` run without it. CPU only (32 cores, 200 GB RAM per step, several TB of scratch).
#
# usage: bash data/build_stage0.sh [step ...]   steps: main bench base ext final retok   (default: all, in this order)
# env:   GOLDEN_DATA (default ./data_cache), PY (python of a requirements/data.txt venv)
#        HF_HOME (default $GOLDEN_DATA/hf_home: bench fills its dataset cache, and the later decontamination steps read it offline)
# This is a recipe, not a byte-exact replay. The per-source budgets are in base/recipe.json, but the release passed its own --budget values to
# the ext sources and its own --val_tokens values to the base sources, and neither was recorded. Its downloads were not pinned
# either, so the revisions in stages/01_pretrain/sources.lock.json are partly inferred from dates.
set -euo pipefail
STEPS="main bench base ext final retok"
for s in $*; do   # before anything is created
  case $s in -h|--help) sed -n '2,/^set /{/^#/s/^# \{0,1\}//p;}' "${BASH_SOURCE[0]}"; exit 0 ;; esac
  case " $STEPS " in *" $s "*) ;; *) echo "unknown step: $s. Steps: $STEPS" >&2; exit 2 ;; esac
done
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); REPO=$(dirname "$HERE")
. "$HERE/common/settings.sh"
GOLDEN_DATA=${GOLDEN_DATA:-$DEFAULT_GOLDEN_DATA}; mkdir -p "$GOLDEN_DATA"; GOLDEN_DATA=$(cd "$GOLDEN_DATA" && pwd)
export GOLDEN_DATA NPROC=${NPROC:-$DEFAULT_WORKERS_FULL} GOLDEN_REPO=$REPO PYTHONUNBUFFERED=1
export HF_HOME=${HF_HOME:-$GOLDEN_DATA/hf_home}; mkdir -p "$HF_HOME"
export TIKTOKEN_CACHE_DIR=${TIKTOKEN_CACHE_DIR:-$GOLDEN_DATA/base_build/tiktoken_cache}
PY=${PY:-python}
run() { echo "=== $(date -u +%F' '%T) $*"; "$PY" "$@" < /dev/null; }
# pin <key> ...: a value of base/sources.lock.json
pin() { "$PY" "$HERE/common/json_value.py" "$HERE/base/sources.lock.json" "$@"; }
# srcs <module> <expression>: source names from a table in data/base. The replay_* sources are written by trim.py, not downloaded.
srcs() { "$PY" -c "import sys; sys.path.insert(0, '$HERE/base'); import $1 as m; print(' '.join(s for s in $2 if not s.startswith('replay_')))"; }

# FineWeb-Edu validation file (GPT-2 ids): only its doc hashes are needed (forbid sets). This step checks for it.
main() { local f="$GOLDEN_DATA/fineweb-edu-100bt/val.bin"
  [ -f "$f" ] || { echo "missing $f: this file is not published and no script here builds it (data/README.md \"Stage 0\")" >&2; exit 3; }; }
# base build: decay sources, high-quality pretrain + midtrain sources, SFT (assistant masks), trim to the mix shares, shuffle, verify
# NPROC=$PREP_WORKERS in base and ext: the prep scripts interleave documents over their workers, so this number fixes the document order.
base() { cd "$HERE/base"; local NPROC=$PREP_WORKERS s
  for s in $(srcs prep_decay m.SOURCES); do run prep_decay.py "$s"; done; run build_manifest.py --skip_main_hash
  for s in $(srcs mix "m.CFG['hq']['sources'] + m.CFG['midtrain']['sources']"); do run prep_hq.py "$s"; done
  run mt_keys.py; run prep_sft.py
  run trim.py hq; run trim.py midtrain; run mix.py hq; run mix.py midtrain; run mix.py sft; run verify_hq_sft.py; }
# extension: new docs only (exact doc-hash dedup vs every base train/val bin), base prefix kept byte-exact
ext() { cd "$HERE/base"; local NPROC=$PREP_WORKERS s
  run ext_forbid.py; for s in $(srcs ext_build "m.HQ_SRC + m.MT_SRC"); do run prep_hq.py "$s" --ext --val_tokens 0; done
  run ext_build.py trim; run ext_build.py mix hq; run ext_build.py mix mt; run ext_xdedup.py; run ext_verify.py; }
# extended build: fiction, decontamination (task_format and quiz_page), assembly, verification
final() { cd "$HERE/base"
  hf download "$(pin pg19 repo)" --repo-type dataset --revision "$(pin pg19 revision)" --include "data/*" > /dev/null   # stage0_fiction.py reads it from the HF cache
  run stage0_fiction.py
  G=$GOLDEN_DATA/base_build
  for nb in "pretrain_ext $G/hq_pretrain_ext/train.bin" "midtrain_ext $G/midtrain_ext/train.bin" "sft $G/sft/train.bin"; do
    set -- $nb; run stage0_contam.py scan "$1" "$2"; run stage0_contam.py decide "$1" "$2"; done
  for st in pretrain midtrain sft; do run stage0_assemble.py $st; done; run stage0_verify.py; }
# 32k re-tokenization of the extended build (tokenizer/tokenizer.json) -> extended_tokens/
retok() { cd "$REPO/tokenizer"
  mkdir -p "$GOLDEN_DATA"/extended_tokens/{tokenizer,_work}; cp tokenizer.json "$GOLDEN_DATA/extended_tokens/tokenizer/"
  local f=(pretrain/train pretrain/val midtrain/train midtrain/val sft/train sft/val)
  run retok.py "${f[@]}"; run verify_tok.py "${f[@]}"; run verify_badutf8.py "${f[@]}"; run manifest_tok.py; }
# benchmark item / n-gram tables used by every decontamination step
bench() { cd "$REPO/data/contam"; HF_DATASETS_OFFLINE=0 run build_bench.py; }

for s in ${*:-$STEPS}; do echo "##### stage0: $s"; $s; done
echo "Stage 0 done. Next: bash data/run_all.sh"
