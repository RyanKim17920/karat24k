#!/bin/bash
# SFT data from public sources: parsed records -> sft_full (6.19B tokens) -> rebalanced mix with 3% replay -> final mix with the simulator episodes.
# Usage:  DATA_DIR=<dir> [SAMPLE=1] [STEPS="fetch parse ..."] bash build.sh
# Output: $DATA_DIR/sft (read by configs/sft.toml). Everything else goes to $DATA_DIR/sft_work (about 400 GB for a full build).
# One CPU machine with about 100 GB RAM. README.md lists the Python packages.
#   SAMPLE=1      only openthink, libremath, finance and the identity set, records compared with expected.json. Needs no other stage.
#   STEPS         default, in this order: fetch parse published ident decon budget rebalance clean verify
#   NPROC         worker processes (default 16)
#   Inputs from other stages, sha256-checked before use:
#   TOKJ          tokenizer.json (default: the copy in this repository)
#   USED_IDS      midtrain1_used_ids.json, written by stage 02 (default $DATA_DIR/midtrain1/midtrain1_used_ids.json)
#   PREP_SFT      folder with <source>/keys.npy, written by data/base/prep_sft.py (no recorded hash).
#                 Default $GOLDEN_DATA/base_build/sft, with $GOLDEN_DATA = $DATA_DIR/_work/golden_data unless it is set
#   RL_UKEYS_PRE  keys of the first RL pools (default data/common/rl_ukeys.pre_backfill.npy)
#   RL_KEYS       keys of all RL prompts (default data/common/rl_ukeys.npy)
#   AGENTIC_SIM_SFT         simulator SFT bins, written by stage 05 (default $DATA_DIR/agentic_sim/sft)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); SC=$HERE/scripts; DATA=$(cd "$HERE/../.." && pwd); PY=${PY:-python}
. "$DATA/common/settings.sh"
: "${DATA_DIR:?set DATA_DIR=<data dir>}"; mkdir -p "$DATA_DIR/sft_work/src"; DATA_DIR=$(cd "$DATA_DIR" && pwd); SAMPLE=${SAMPLE:-0}
export NPROC=${NPROC:-$DEFAULT_WORKERS_STAGE} PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export TOKJ=${TOKJ:-$DATA/../tokenizer/tokenizer.json} USED_IDS=${USED_IDS:-$DATA_DIR/midtrain1/midtrain1_used_ids.json}
PREP_SFT=${PREP_SFT:-${GOLDEN_DATA:-$DATA_DIR/$DEFAULT_GOLDEN_SUBDIR}/base_build/sft}
RL_UKEYS_PRE=${RL_UKEYS_PRE:-$DATA/common/rl_ukeys.pre_backfill.npy}; RL_KEYS=${RL_KEYS:-$DATA/common/rl_ukeys.npy}; AGENTIC_SIM_SFT=${AGENTIC_SIM_SFT:-$DATA_DIR/agentic_sim/sft}
W=$DATA_DIR/sft_work; GD=$W/src/golden-data
recipe() { $PY "$DATA/common/json_value.py" "$HERE/recipe.json" "$@"; }
export SFT_WORK=$W SFT_SRC=$W/src SFT_RECS=$W/recs SFT_FULL=$W/sft_full SFT_OUT=$DATA_DIR/sft SFT_REBALANCED=$W/sft_rebalanced AGENTIC_SIM_SFT RL_UKEYS=
# The build parsed its sources at two dates. EARLY ran before any RL key file existed, LATE with the keys of the first RL pools.
EARLY=$(recipe parse before_rl_keys); LATE=$(recipe parse after_rl_keys)
DEFAULT="fetch parse published ident decon budget rebalance clean verify"
if [ "$SAMPLE" = 1 ]; then EARLY="openthink libremath finance"; LATE=; DEFAULT="fetch parse ident verify"; fi
input() { $PY "$SC/check.py" input "$1" "$2"; }
input TOKJ "$TOKJ"

for step in ${STEPS:-$DEFAULT}; do echo "=== $step $(date -u)"; case $step in
fetch)   $PY "$SC/fetch_sources.py" "$SFT_SRC" $EARLY $LATE ;;
parse)   if [ "$SAMPLE" != 1 ]; then input USED_IDS "$USED_IDS"; input RL_UKEYS_PRE "$RL_UKEYS_PRE"; fi
         for s in $EARLY; do RL_UKEYS= $PY "$SC/parse.py" "$s"; done
         for s in $LATE; do RL_UKEYS=$RL_UKEYS_PRE $PY "$SC/parse.py" "$s"; done ;;
published) [ -d "$PREP_SFT" ] || { echo "no folder PREP_SFT=$PREP_SFT, it is the output of data/base/prep_sft.py (Stage 0 in data/README.md)"; exit 3; }
         $PY "$DATA/common/golden_data.py" "$GD" sft/train.bin
         $PY "$DATA/check_outputs.py" "$GD" "$HERE/sources.lock.json" golden_data sft/train.bin
         PUBLISHED_SFT_BIN=$GD/sft/train.bin PREP_SFT=$PREP_SFT RL_UKEYS= $PY "$SC/published_sft.py" "$HERE/published_sft_block_order.json" ;;
ident)   $PY "$SC/make_ident.py" ;;
decon)   $PY "$SC/decon_masks.py" "$HERE/decon_keep_masks.npz" "$W/decon" $($PY "$SC/build.py" sources) ;;
budget)  input RL_UKEYS "$RL_KEYS"; export RL_UKEYS=$RL_KEYS
         $PY "$SC/build.py" index $($PY "$SC/build.py" sources)
         for c in select render pack; do $PY "$SC/build.py" $c; done
         $PY "$SC/manifest.py" ;;   # build_rebalanced.py reads the shares that it writes
rebalance) mkdir -p "$W/src/replay"; [ -s "$W/src/replay/tok30e9.bin" ] || $PY "$SC/fetch_replay.py" "$W/src/replay/tok30e9.bin"
         REPLAY=$W/src/replay/tok30e9.bin $PY "$SC/build_rebalanced.py" "$SFT_REBALANCED" ;;
clean)   for f in train.bin train_mask.bin train_docs.npy; do input "agentic_sim/sft/$f" "$AGENTIC_SIM_SFT/$f"; done
         $PY "$SC/build_clean.py" audit "$SFT_REBALANCED" mix; $PY "$SC/build_clean.py" audit "$AGENTIC_SIM_SFT" simulator
         $PY "$SC/build_clean.py" build; $PY "$SC/build_clean.py" check ;;
verify)  if [ "$SAMPLE" = 1 ]; then $PY "$SC/check.py" outputs "$DATA_DIR" sft_work/recs/{openthink,libremath,finance,karat_identity}/
         else $PY "$DATA/check_outputs.py" "$DATA_DIR" "$HERE/expected.json"; fi ;;
*)       echo "unknown step $step"; exit 2 ;;
esac; done
echo DONE
