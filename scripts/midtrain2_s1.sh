#!/usr/bin/env bash
# Run the midtrain2_s1 stage. The variables are listed in scripts/launch.sh.
exec "$(dirname "$0")/launch.sh" configs/midtrain2_s1.toml "$@"
