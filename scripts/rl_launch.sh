#!/usr/bin/env bash
# Run one RL or MOPD stage with torchrun on one machine.
#   scripts/rl_launch.sh rl.train|rl.mopd configs/rl_joint.json [--name value ...]
# Variables:
#   DATA_DIR, RUN_DIR   prompt pools and outputs
#   NGPU                number of GPUs
#   RETRIES             restarts from rolling.pt after a crash (default 2)
# How to stop a run, and the exit codes: scripts/supervise.sh. Exit code 2 means that the reward checks failed.
# Do not use --out_dir here, the script expects the folder $RUN_DIR/STAGE.
# The code rewards run programs written by the model. See rl/rewards/ for the sandbox, and use a disposable machine or container without
# credentials.
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/supervise.sh
module=${1:?usage: scripts/rl_launch.sh rl.train|rl.mopd configs/STAGE.json}
config=${2:?usage: scripts/rl_launch.sh rl.train|rl.mopd configs/STAGE.json}
shift 2
export DATA_DIR=${DATA_DIR:?set DATA_DIR} RUN_DIR=${RUN_DIR:?set RUN_DIR}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}

if ! python -m rl.rewards.preflight --config "$config" "$@"; then
  echo "the reward checks failed, not starting" >&2
  exit 2
fi
supervise "$RUN_DIR/$(basename "$config" .json)" final.pt \
  --standalone --nproc_per_node="${NGPU:?set NGPU}" --max_restarts=0 -m "$module" --config "$config" "$@"
