#!/usr/bin/env bash
# Download the published pretraining files to where the training configs read them, and check size and sha256.
# usage: DATA_DIR=<dir> [FILES="train.bin val.bin"] [PY=python] bash data/stages/01_pretrain/download.sh
#   writes $DATA_DIR/pretrain/{train,val}.bin (76.65 GB and 34 MB). FILES=val.bin fetches only the small validation file.
# Needs huggingface_hub. Files that are already in place are not downloaded again, but they are checked again.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
: "${DATA_DIR:?set DATA_DIR=<data dir>}"; PY=${PY:-python}; FILES=${FILES:-train.bin val.bin}
SRC=$DATA_DIR/_src/01_pretrain; mkdir -p "$DATA_DIR/pretrain" "$SRC"
for f in $FILES; do
  case $f in train.bin|val.bin) ;; *) echo "unknown file $f, use train.bin or val.bin"; exit 64 ;; esac
  [ -e "$DATA_DIR/pretrain/$f" ] && continue
  "$PY" "$HERE/../../common/golden_data.py" "$SRC" "pretrain/$f"
  mv "$SRC/pretrain/$f" "$DATA_DIR/pretrain/$f"
done
"$PY" - "$HERE/expected.json" "$SRC/expected.json" $FILES <<'EOF'
import json, sys
src, dst, *files = sys.argv[1:]; o = json.load(open(src))["outputs"]
json.dump(dict(outputs={f"pretrain/{f}": o[f"pretrain/{f}"] for f in files}), open(dst, "w"))
EOF
"$PY" "$HERE/../../check_outputs.py" "$DATA_DIR" "$SRC/expected.json"
