#!/usr/bin/env bash
# The whole training chain, one stage after the other:
#   pretrain midtrain1 midtrain2_s1 midtrain2_s2 sft rl_joint rl_math rl_agentic_code mopd
#   scripts/run_all.sh [--from STAGE] [--to STAGE]
# Finished stages are skipped and an interrupted stage resumes, so the same command continues the chain. It ends at the first stage that does
# not finish, with the exit code of that stage (scripts/supervise.sh).
# The variables are those of scripts/launch.sh, except that the RL stages ignore NGPU:
#   RL_NGPU     GPUs for rl_joint, rl_math and rl_agentic_code (default 2, as in the release)
#   MOPD_NGPU   GPUs for mopd (default 4, as in the release)
# With several nodes, the RL stages run on node 0 only. The three RL stages do not depend on each other, so they can also be started by hand at
# the same time on different GPUs (CUDA_VISIBLE_DEVICES).
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
stages=(pretrain midtrain1 midtrain2_s1 midtrain2_s2 sft rl_joint rl_math rl_agentic_code mopd)
first=pretrain last=mopd

usage() {
  echo "usage: scripts/run_all.sh [--from STAGE] [--to STAGE], with STAGE one of: ${stages[*]}" >&2
  exit 64
}
index() {
  local i
  for i in "${!stages[@]}"; do
    [ "${stages[$i]}" = "$1" ] && echo "$i" && return
  done
  return 1
}
while [ $# -gt 0 ]; do
  case $1 in
    --from) first=${2:-}; shift ;;
    --to) last=${2:-}; shift ;;
    *) usage ;;
  esac
  shift || usage
done
begin=$(index "$first") && end=$(index "$last") && [ "$begin" -le "$end" ] || usage
: "${DATA_DIR:?set DATA_DIR}" "${RUN_DIR:?set RUN_DIR}"

for stage in "${stages[@]:$begin:$((end - begin + 1))}"; do
  case $stage in
    rl_*) final=final.pt gpus=${RL_NGPU:-2} ;;
    mopd) final=final.pt gpus=${MOPD_NGPU:-4} ;;
    *) final=final_full.pt gpus=${NGPU:-} ;;
  esac
  if [ "$final" = final.pt ] && [ "${NODE_RANK:-0}" -ne 0 ]; then
    echo "$stage runs on node 0 only"
    continue
  fi
  # An RL stage writes its final file also when a stop rule ends it early.
  if [ -f "$RUN_DIR/$stage/$final" ] && [ ! -f "$RUN_DIR/$stage/STOPPED" ]; then
    echo "$stage is already finished"
    continue
  fi
  echo "starting $stage"
  # In the background, so that a signal to this script reaches the launcher of the stage.
  NGPU=$gpus "$here/$stage.sh" &
  pid=$!
  trap 'kill -TERM "$pid" 2>/dev/null' INT TERM USR1
  wait "$pid"
  status=$?
  while kill -0 "$pid" 2>/dev/null; do
    wait "$pid"
    status=$?
  done
  if [ "$status" -ne 0 ]; then
    echo "$stage did not finish (exit code $status)" >&2
    exit "$status"
  fi
done
