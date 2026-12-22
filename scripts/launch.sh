#!/usr/bin/env bash
# Run train.py for one stage with torchrun, on one node or several.
#   scripts/launch.sh configs/pretrain.toml [train.py options]
# Variables:
#   DATA_DIR, RUN_DIR         token files and outputs. Several nodes must share RUN_DIR
#   NGPU                      GPUs per node (default: all visible)
#   NNODES, NODE_RANK         number of nodes and index of this node (default 1 and 0)
#   MASTER_ADDR, MASTER_PORT  address of node 0, needed when NNODES > 1
#   KDA_CAPS                  file for --kda-caps. Set it to configs/kda_caps.json when the chain starts from a published state_full.pt of
#                             midtrain1 or later, because these files hold no caps. Without it, the next stage stops with an error
#   RETRIES                   restarts from rolling.pt after a crash (default 2)
# With several nodes, run the same command on every node with its own NODE_RANK.
# How to stop a run, and the exit codes: scripts/supervise.sh. Do not use --run-dir here, the script expects the folder $RUN_DIR/STAGE.
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/supervise.sh
config=${1:?usage: scripts/launch.sh configs/STAGE.toml}
shift
export DATA_DIR=${DATA_DIR:?set DATA_DIR} RUN_DIR=${RUN_DIR:?set RUN_DIR}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
# 8 x 4,096 tokens ran out of memory on an 80 GB H100 without this, through fragmentation
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
NGPU=${NGPU:-$(python -c 'import torch; print(torch.cuda.device_count())')}
NNODES=${NNODES:-1}
if [ "$NNODES" -gt 1 ]; then
  rendezvous=(--nnodes="$NNODES" --node_rank="${NODE_RANK:?set NODE_RANK}" --master_addr="${MASTER_ADDR:?set MASTER_ADDR}"
              --master_port="${MASTER_PORT:-29500}")
else
  rendezvous=(--standalone)
fi
supervise "$RUN_DIR/$(basename "$config" .toml)" final_full.pt \
  "${rendezvous[@]}" --nproc_per_node="$NGPU" --max_restarts=0 train.py "$config" ${KDA_CAPS:+--kda-caps "$KDA_CAPS"} "$@"
