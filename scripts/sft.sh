#!/usr/bin/env bash
# Run the sft stage. The variables are listed in scripts/launch.sh.
exec "$(dirname "$0")/launch.sh" configs/sft.toml "$@"
