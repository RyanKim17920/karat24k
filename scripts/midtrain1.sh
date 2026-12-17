#!/usr/bin/env bash
# Run the midtrain1 stage. The variables are listed in scripts/launch.sh.
exec "$(dirname "$0")/launch.sh" configs/midtrain1.toml "$@"
