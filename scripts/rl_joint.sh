#!/usr/bin/env bash
# RL on all domains, starting from the SFT model. The result is the student of MOPD and its teacher for instruction following.
# The variables are listed in scripts/rl_launch.sh.
# The release used 2 GPUs. The config has the number of steps.
export NGPU=${NGPU:-2}
exec "$(dirname "$0")/rl_launch.sh" rl.train configs/rl_joint.json "$@"
