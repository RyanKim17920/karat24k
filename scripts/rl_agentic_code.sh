#!/usr/bin/env bash
# RL on code and tool use, starting from the SFT model. Code and tool-use teacher of MOPD. The variables are listed in scripts/rl_launch.sh.
# The release used 2 GPUs. The config has the number of steps.
export NGPU=${NGPU:-2}
exec "$(dirname "$0")/rl_launch.sh" rl.train configs/rl_agentic_code.json "$@"
