# Sourced by launch.sh and rl_launch.sh. Runs torchrun, restarts it after a crash and turns signals into a clean stop.
#
#   supervise OUT FINAL TORCHRUN_ARGUMENT...
# OUT is the output folder of the stage, FINAL the file in it that exists once the stage is finished.
# Returns 0 finished, 1 failed RETRIES + 1 times, 3 ended by a gate or stop rule (see OUT/STOPPED), 4 saved before the end.
#
# Ctrl-C, SIGTERM or SIGUSR1 to the launcher, or a file OUT/SAVE_AND_EXIT, make the run save after the current steps and exit. The same
# command continues it.
supervise() {
  local out=$1 final=$2 attempt pid status
  shift 2
  stopping=
  rm -f "$out/SAVE_AND_EXIT"
  trap 'stopping=1; mkdir -p "'"$out"'" && touch "'"$out"'/SAVE_AND_EXIT"' INT TERM USR1
  for attempt in $(seq 0 "${RETRIES:-2}"); do
    # A new session keeps Ctrl-C away from the workers, because torchrun kills them 30 seconds after a signal.
    python -c 'import os, sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' torchrun "$@" &
    pid=$!
    wait "$pid"
    status=$?
    while kill -0 "$pid" 2>/dev/null; do  # a signal ended the wait, the run is still going
      wait "$pid"
      status=$?
    done
    if [ -f "$out/STOPPED" ]; then
      echo "$out was ended by a gate or stop rule: $(cat "$out/STOPPED")" >&2
      return 3
    fi
    if [ "$status" -eq 0 ]; then
      [ -z "$stopping" ] && [ -f "$out/$final" ] && return 0
      echo "$out was saved before its end. Run the same command to continue." >&2
      return 4
    fi
    [ -n "$stopping" ] && return 1
    echo "$out: torchrun exited with status $status (attempt $attempt)" >&2
  done
  return 1
}
