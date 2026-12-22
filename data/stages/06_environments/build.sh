#!/bin/bash
# Build the two held-out environment sets of the release evaluation (Reasoning Gym and workplace_assistant).
# usage: DATA_DIR=<dir> [PY=python3.12] bash build.sh
#   writes $DATA_DIR/environments/{rg_heldout_600,wp_heldout}.jsonl and compares them with expected.json. Needs uv, curl and internet access.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
DATA_DIR=${DATA_DIR:?set DATA_DIR=<data dir>}; PY=${PY:-python3.12}
WORK=$DATA_DIR/_work/06_environments; VENV=$WORK/venv
mkdir -p "$WORK"

[ -x "$VENV/bin/python" ] || uv venv -q --python "$PY" "$VENV"
uv pip install -q --python "$VENV/bin/python" --no-deps -r "$HERE/requirements.lock.txt"   # every time, so that an interrupted install is completed

LOCK=$HERE/sources.lock.json; pin() { "$VENV/bin/python" "$HERE/../../common/json_value.py" "$LOCK" workplace_assistant "$1"; }
curl -fsSL -o "$WORK/validation.jsonl" "https://huggingface.co/datasets/$(pin repo)/resolve/$(pin revision)/validation.jsonl"
"$VENV/bin/python" "$HERE/../../check_outputs.py" "$WORK" "$LOCK" workplace_assistant

PYTHONHASHSEED=0 "$VENV/bin/python" "$HERE/build_heldout.py" "$WORK/validation.jsonl" "$DATA_DIR/environments"
"$VENV/bin/python" "$HERE/../../check_outputs.py" "$DATA_DIR/environments" "$HERE/expected.json"
