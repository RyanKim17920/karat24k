#!/usr/bin/env bash
# Distillation of the RL models into the release model. Run sft, rl_joint, rl_math and rl_agentic_code first.
# The variables are listed in scripts/rl_launch.sh.
# The release used 4 GPUs. The config has the number of steps.
export NGPU=${NGPU:-4}
exec "$(dirname "$0")/rl_launch.sh" rl.mopd configs/mopd.json "$@"
