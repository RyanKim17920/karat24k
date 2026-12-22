#!/usr/bin/env bash
# Run the data stages in order, so that every file lands in $DATA_DIR where the training and RL configs read it.
# usage: DATA_DIR=<dir> POOLS=<midtrain-2 source pools> bash data/build_all.sh [step ...]
#   steps, in the default order: pretrain decon midtrain1 midtrain2 rl_first agentic_sim sft rl environments
#   not in the default:          pretrain_full (rebuild the pretraining files instead of downloading them, needs Stage 0)
# env:   POOLS        needed by midtrain2, see data/stages/03_midtrain2/README.md
#        PREP_SFT     needed by sft, the base_build/sft folder that Stage 0 writes (default $GOLDEN_DATA/base_build/sft)
#        GOLDEN_DATA  data root of Stage 0 and pretrain_full (default $DATA_DIR/_work/golden_data)
#        PY, PY312    python of a requirements/data.txt environment (default python), and the Python 3.12 of stages 05, 06 and 07 (default python3.12)
#        NPROC        worker processes. Each stage has its own default
#        DRY_RUN=1    print the commands without running them
# A failed stage stops the run. To continue, name the remaining steps. data/README.md lists what cannot be rebuilt.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); ST=$HERE/stages
. "$HERE/common/settings.sh"
DEFAULT="pretrain decon midtrain1 midtrain2 rl_first agentic_sim sft rl environments"
usage() { sed -n '2,13s/^# \{0,1\}//p' "${BASH_SOURCE[0]}"; }
case ${1:-} in -h|--help) usage; exit 0 ;; esac
read -ra steps <<< "${*:-$DEFAULT}"
for s in "${steps[@]}"; do
  case " $DEFAULT pretrain_full " in *" $s "*) ;; *) echo "unknown step $s" >&2; usage >&2; exit 64 ;; esac
done
: "${DATA_DIR:?set DATA_DIR=<data dir>}"; DRY_RUN=${DRY_RUN:-0}
PY=${PY:-python}; PY312=${PY312:-python3.12}
if [ "$DRY_RUN" != 1 ]; then mkdir -p "$DATA_DIR"; DATA_DIR=$(cd "$DATA_DIR" && pwd); fi
export DATA_DIR GOLDEN_DATA=${GOLDEN_DATA:-$DATA_DIR/$DEFAULT_GOLDEN_SUBDIR}
export PREP_SFT=${PREP_SFT:-$GOLDEN_DATA/base_build/sft}
unset SAMPLE STEPS FILES   # these belong to single stages

# inputs that no step here writes: stop now and not after hours of work
for s in "${steps[@]}"; do
  why=
  case $s in
    midtrain2) [ -d "${POOLS:-}" ] || why="POOLS is not a folder. It holds the source pools of stage 03 (data/stages/03_midtrain2/README.md)" ;;
    sft)       [ -d "$PREP_SFT" ] || why="PREP_SFT=$PREP_SFT is not a folder. Stage 0 writes it (data/README.md)" ;;
  esac
  if [ -n "$why" ]; then echo "step $s: $why" >&2; [ "$DRY_RUN" = 1 ] || exit 3; fi
done

run() {   # run <python> [NAME=value ...] <script in stages/>
  local py=$1; shift; local script=${*: -1}; set -- "${@:1:$#-1}"
  echo "=== $(date -u +%F' '%T) PY=$py $* bash data/stages/$script"
  if [ "$DRY_RUN" != 1 ]; then env PY="$py" "$@" bash "$ST/$script" < /dev/null; fi
}
for s in "${steps[@]}"; do
  case $s in
    pretrain)      run "$PY" 01_pretrain/download.sh ;;
    pretrain_full) run "$PY" SAMPLE=0 01_pretrain/build.sh ;;
    decon)         run "$PY" 08_decon/build.sh ;;
    midtrain1)     run "$PY" 02_midtrain1/build.sh ;;
    midtrain2)     run "$PY" 03_midtrain2/build.sh ;;
    rl_first)      run "$PY312" STEPS=first 07_rl_pools/build.sh ;;                      # the first pools. `rl` continues from them
    agentic_sim)   run "$PY312" 05_agentic_sim/build.sh ;;
    sft)           run "$PY" 04_sft/build.sh ;;
    rl)            run "$PY312" "STEPS=backfill assemble check" 07_rl_pools/build.sh ;;  # continues from rl_first
    environments)  run "$PY312" 06_environments/build.sh ;;
  esac
done
echo "done: ${steps[*]}"
